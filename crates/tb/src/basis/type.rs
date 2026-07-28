//! Basis set type definition
//!
//! Reference: tblite/src/tblite/basis/type.f90 (basis_type)

use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use std::collections::{HashMap, HashSet};

use crate::basis::slater::slater_to_gaussian;
use crate::xtb::gfn2_basis_data as gfn2;

/// Contracted Gaussian Type Orbital (CGTO)
///
/// Reference: tblite/src/tblite/basis/cgto.f90 (cgto_type)
#[derive(Debug, Clone, PartialEq)]
pub struct Cgto {
    /// Angular momentum (0=s, 1=p, 2=d, etc.)
    pub angular: usize,
    /// Number of primitive Gaussians
    pub nprim: usize,
    /// Exponents (alpha)
    pub exponents: Vec<Real>,
    /// Contraction coefficients
    pub coefficients: Vec<Real>,
    /// Shell polynomial coefficient (gamma) for CEH Hamiltonian
    pub gamma: Real,
}

impl Default for Cgto {
    fn default() -> Self {
        Self {
            angular: 0,
            nprim: 0,
            exponents: Vec::new(),
            coefficients: Vec::new(),
            gamma: 0.0,
        }
    }
}

impl Cgto {
    /// Normalizes CGTO coefficients
    pub fn normalize(&mut self) {
        // Overlap-based normalization of contracted primitives.
        let mut norm: Real = 0.0;
        let l = self.angular as Real;
        for i in 0..self.nprim {
            for j in 0..self.nprim {
                let ai = self.exponents[i];
                let aj = self.exponents[j];
                let cij = self.coefficients[i] * self.coefficients[j];
                let sij = (2.0 * (ai * aj).sqrt() / (ai + aj)).powf(l + 1.5);
                norm += cij * sij;
            }
        }
        if norm > 0.0 {
            let factor = 1.0 / norm.sqrt();
            for c in &mut self.coefficients {
                *c *= factor;
            }
        }
    }
}

/// Shell containing Gaussian basis functions
#[derive(Debug, Clone)]
pub struct Shell {
    /// Contracted Gaussian Type Orbital for this shell
    pub cgto: Cgto,
    /// AO offset of this shell in the global basis ordering
    pub ao_offset: usize,
    /// Number of basis functions in this shell
    pub nfunc: usize,
}

impl Shell {
    /// Create new shell from CGTO
    pub fn new(cgto: Cgto, ao_offset: usize, nfunc: usize) -> Self {
        Self {
            cgto,
            ao_offset,
            nfunc,
        }
    }

    /// Return an upper-bound estimate for shell integral magnitude
    pub fn max_integral(&self) -> f64 {
        if self.nfunc == 0 {
            0.0
        } else {
            self.cgto
                .coefficients
                .iter()
                .map(|&c| c.abs())
                .sum::<Real>()
                * self.nfunc as Real
        }
    }

    /// Return AO indices for all basis functions in this shell
    pub fn functions(&self) -> Vec<BasisFunction> {
        (0..self.nfunc)
            .map(|i| BasisFunction {
                index: self.ao_offset + i,
            })
            .collect()
    }
}

/// Basis function representation
#[derive(Debug, Clone, Copy)]
pub struct BasisFunction {
    /// Index of basis function in AO list
    pub index: usize,
}

/// Basis set information
///
/// Reference: tblite/src/tblite/basis/type.f90 (basis_type)
#[derive(Debug, Clone, PartialEq)]
pub struct BasisSet {
    /// Maximum angular momentum
    pub maxl: usize,
    /// Total number of shells
    pub nsh: usize,
    /// Total number of atomic orbitals
    pub nao: usize,
    /// Integral cutoff
    pub intcut: Real,
    /// Smallest primitive exponent
    pub min_alpha: Real,

    // Index mappings
    /// Number of shells per species `[ntyp]`.
    pub nsh_id: Vec<usize>,
    /// Number of shells per atom `[nat]`.
    pub nsh_at: Vec<usize>,
    /// Number of AOs per shell `[nsh]`.
    pub nao_sh: Vec<usize>,
    /// AO offset per shell `[nsh]`.
    pub iao_sh: Vec<usize>,
    /// Shell offset per atom `[nat]`.
    pub ish_at: Vec<usize>,
    /// Atomic number of each atom `[nat]`.
    pub atomic_numbers: Vec<usize>,
    /// Basis type index for each atom `[nat]`.
    pub atom_types: Vec<usize>,

    // Shell mappings
    /// Shell type index (into `nsh_id` / `cgtos`) for each shell
    pub sh2type: Vec<usize>,

    // Mappings
    /// AO to atom mapping `[nao]`.
    pub ao2at: Vec<usize>,
    /// AO to shell mapping `[nao]`.
    pub ao2sh: Vec<usize>,
    /// Shell to atom mapping `[nsh]`.
    pub sh2at: Vec<usize>,

    /// CGTOs per shell and species [mshell, ntyp]
    pub cgtos: Vec<Vec<Cgto>>,
}

const MIN_INTCUT: Real = 5.0;
const MAX_INTCUT: Real = 25.0;
const MIN_ACCURACY: Real = 1.0e3;
const MAX_ACCURACY: Real = 1.0e-4;
const MAX_CUTOFF: Real = 40.0;

fn clip(val: Real, min_val: Real, max_val: Real) -> Real {
    val.max(min_val).min(max_val)
}

fn integral_cutoff(acc: Real) -> Real {
    clip(
        MAX_INTCUT - 10.0 * clip(acc, MIN_ACCURACY, MAX_ACCURACY).log10(),
        MIN_INTCUT,
        MAX_INTCUT,
    )
}

fn basis_cutoff(intcut: Real, min_alpha: Real) -> Real {
    if !intcut.is_finite() || min_alpha <= 0.0 {
        return 0.0;
    }
    (2.0 * intcut / min_alpha).sqrt().min(MAX_CUTOFF)
}

impl Default for BasisSet {
    fn default() -> Self {
        Self {
            maxl: 0,
            nsh: 0,
            nao: 0,
            intcut: 1e-10,
            min_alpha: 0.1,
            nsh_id: Vec::new(),
            nsh_at: Vec::new(),
            nao_sh: Vec::new(),
            iao_sh: Vec::new(),
            ish_at: Vec::new(),
            atomic_numbers: Vec::new(),
            atom_types: Vec::new(),
            sh2type: Vec::new(),
            ao2at: Vec::new(),
            ao2sh: Vec::new(),
            sh2at: Vec::new(),
            cgtos: Vec::new(),
        }
    }
}

impl BasisSet {
    /// Return the contracted Gaussian descriptor owned by a global shell.
    ///
    /// This centralizes the upstream `[local shell, element type]` storage
    /// mapping used by integral-independent output backends.
    pub fn shell_cgto(&self, shell: usize) -> Result<&Cgto> {
        let atom = *self.sh2at.get(shell).ok_or_else(|| {
            Error::InvalidInput(format!("basis shell index {shell} is out of range"))
        })?;
        let shell_start = *self.ish_at.get(atom).ok_or_else(|| {
            Error::InvalidInput(format!("basis is missing shell offset for atom {atom}"))
        })?;
        let local_shell = shell.checked_sub(shell_start).ok_or_else(|| {
            Error::InvalidInput(format!(
                "basis shell {shell} precedes atom {atom} shell offset {shell_start}"
            ))
        })?;
        let shell_type = *self.sh2type.get(shell).ok_or_else(|| {
            Error::InvalidInput(format!("basis is missing shell type for shell {shell}"))
        })?;
        let ntypes = self.nsh_id.len();
        if ntypes == 0 {
            return Err(Error::InvalidInput(
                "basis contains no element types".to_string(),
            ));
        }
        let cgto_index = local_shell
            .checked_mul(ntypes)
            .and_then(|index| index.checked_add(shell_type))
            .ok_or_else(|| Error::InvalidInput("basis CGTO index overflow".to_string()))?;
        self.cgtos
            .get(cgto_index)
            .and_then(|entries| entries.first())
            .ok_or_else(|| {
                Error::InvalidInput(format!("basis is missing CGTO data for shell {shell}"))
            })
    }

    /// Get size of basis set (number of atomic orbitals)
    pub fn size(&self) -> usize {
        self.nao
    }

    /// Create a basis set from atom-specific contracted Gaussian shells.
    ///
    /// This is used for atom-in-molecule adaptive bases such as q-vSZP, where
    /// two atoms of the same element can have different contraction
    /// coefficients. Each atom is therefore represented as its own basis type.
    pub fn from_atom_cgtos(structure: &Structure, atom_cgtos: Vec<Vec<Cgto>>) -> Result<Self> {
        if structure.natoms != structure.elements.len() {
            return Err(Error::InvalidInput(
                "BasisSet structure atom count does not match element count".to_string(),
            ));
        }
        if atom_cgtos.len() != structure.natoms {
            return Err(Error::InvalidInput(format!(
                "BasisSet atom-specific CGTO input needs {} atoms, got {}",
                structure.natoms,
                atom_cgtos.len()
            )));
        }

        let ntyp = structure.natoms;
        if ntyp == 0 {
            return Err(Error::InvalidInput(
                "BasisSet atom-specific CGTO input must contain at least one atom".to_string(),
            ));
        }

        let mut nsh_id = vec![0; ntyp];
        let mut nsh_at = vec![0; ntyp];
        let mut atomic_numbers = Vec::with_capacity(ntyp);
        let atom_types = (0..ntyp).collect::<Vec<_>>();
        let mut maxl = 0;
        let mut min_alpha = Real::INFINITY;
        let mut mshell = 0;

        for (iat, shells) in atom_cgtos.iter().enumerate() {
            if shells.is_empty() {
                return Err(Error::InvalidInput(format!(
                    "BasisSet atom {iat} has no CGTO shells"
                )));
            }
            let atomic_number = structure.elements[iat].atomic_number() as usize;
            if atomic_number == 0 {
                return Err(Error::InvalidInput(format!(
                    "BasisSet atom {iat} has invalid atomic number 0"
                )));
            }
            atomic_numbers.push(atomic_number);
            nsh_id[iat] = shells.len();
            nsh_at[iat] = shells.len();
            mshell = mshell.max(shells.len());

            for (ish, cgto) in shells.iter().enumerate() {
                if cgto.nprim == 0
                    || cgto.exponents.len() != cgto.nprim
                    || cgto.coefficients.len() != cgto.nprim
                {
                    return Err(Error::InvalidInput(format!(
                        "BasisSet atom {iat} shell {ish} has inconsistent primitive data"
                    )));
                }
                maxl = maxl.max(cgto.angular);
                for (iprim, &alpha) in cgto.exponents.iter().enumerate() {
                    if alpha <= 0.0 || !alpha.is_finite() {
                        return Err(Error::InvalidInput(format!(
                            "BasisSet atom {iat} shell {ish} primitive {iprim} has invalid exponent {alpha}"
                        )));
                    }
                    min_alpha = min_alpha.min(alpha);
                }
                if !cgto
                    .coefficients
                    .iter()
                    .all(|coefficient| coefficient.is_finite())
                {
                    return Err(Error::InvalidInput(format!(
                        "BasisSet atom {iat} shell {ish} has non-finite coefficients"
                    )));
                }
            }
        }

        let mut cgtos = vec![vec![]; mshell * ntyp];
        for (iat, shells) in atom_cgtos.into_iter().enumerate() {
            for (ish, cgto) in shells.into_iter().enumerate() {
                cgtos[ish * ntyp + iat].push(cgto);
            }
        }

        let nsh = nsh_at.iter().sum();
        let mut basis = Self {
            maxl,
            nsh,
            nao: 0,
            intcut: integral_cutoff(1.0),
            min_alpha,
            nsh_id,
            nsh_at,
            nao_sh: vec![0; nsh],
            iao_sh: vec![0; nsh],
            ish_at: vec![0; ntyp],
            atomic_numbers,
            atom_types,
            sh2type: vec![0; nsh],
            ao2at: vec![],
            ao2sh: vec![],
            sh2at: vec![0; nsh],
            cgtos,
        };

        let mut shell_offset = 0;
        for iat in 0..ntyp {
            basis.ish_at[iat] = shell_offset;
            for ish in 0..basis.nsh_at[iat] {
                let global_shell = shell_offset + ish;
                basis.sh2at[global_shell] = iat;
                basis.sh2type[global_shell] = basis.atom_types[iat];
                let cgto = basis.cgto_by_type(ish, basis.atom_types[iat]);
                basis.nao_sh[global_shell] = 2 * cgto.angular + 1;
            }
            shell_offset += basis.nsh_at[iat];
        }

        basis.nao = basis.nao_sh.iter().sum();
        basis.ao2sh.resize(basis.nao, 0);
        basis.ao2at.resize(basis.nao, 0);
        let mut ao_offset = 0;
        for ish in 0..basis.nsh {
            basis.iao_sh[ish] = ao_offset;
            for iao in 0..basis.nao_sh[ish] {
                basis.ao2sh[ao_offset + iao] = ish;
                basis.ao2at[ao_offset + iao] = basis.sh2at[ish];
            }
            ao_offset += basis.nao_sh[ish];
        }

        Ok(basis)
    }

    /// Create GFN2-xTB basis set
    ///
    /// Reference: tblite/src/tblite/xtb/gfn2.f90
    pub fn new_gfn2(structure: &Structure) -> Result<Self> {
        let mut atom_types = Vec::with_capacity(structure.natoms);
        let mut atomic_numbers = Vec::with_capacity(structure.natoms);

        // Collect unique element types
        let mut unique_elements = Vec::new();
        let mut unique_set = HashSet::new();
        for &element in &structure.elements {
            let z = element.atomic_number() as usize;
            if z > gfn2::MAX_ELEM {
                return Err(Error::InvalidInput(format!(
                    "Element with atomic number {} > {} (Radon) not supported by GFN2",
                    z,
                    gfn2::MAX_ELEM
                )));
            }
            if unique_set.insert(z) {
                unique_elements.push(z);
            }
        }
        let ntyp = unique_elements.len();
        let mut z_to_idx = HashMap::new();
        for (idx, &z) in unique_elements.iter().enumerate() {
            z_to_idx.insert(z, idx);
        }

        // Initialize nsh_id and cgtos
        let mshell = gfn2::MAX_SHELL;
        let mut nsh_id = vec![0; ntyp];
        let mut cgtos = vec![vec![]; mshell * ntyp];
        let mut maxl = 0;
        let mut min_alpha = Real::INFINITY;
        let intcut = integral_cutoff(1.0);

        for isp in 0..ntyp {
            let z = unique_elements[isp];
            let nshell = gfn2::NSHELL[z];
            nsh_id[isp] = nshell;

            for ish in 0..nshell {
                let n = gfn2::PRINCIPAL_QN[z][ish];
                let l = gfn2::ANG_SHELL[z][ish];
                let nprim = gfn2::NPRIM[z][ish];
                let zeta = gfn2::ZETA[z][ish];

                if nprim == 0 {
                    return Err(Error::InvalidInput(format!(
                        "no primitives provided for shell {ish} of element {z}"
                    )));
                }

                let (exponents, coefficients) = slater_to_gaussian(zeta, n, l, nprim, true)?;
                let min_alpha_shell = exponents.iter().copied().min_by(|a, b| a.total_cmp(b));
                if let Some(alpha) = min_alpha_shell {
                    min_alpha = min_alpha.min(alpha);
                }
                let cgto = Cgto {
                    angular: l,
                    nprim,
                    exponents,
                    coefficients,
                    gamma: 0.0,
                };

                if l > maxl {
                    maxl = l;
                }

                cgtos[ish * ntyp + isp].push(cgto);
            }
        }

        // Now build all basis set index arrays - following tblite/src/tblite/basis/type.f90
        let mut basis = Self {
            maxl,
            nsh: 0,
            nao: 0,
            intcut,
            min_alpha,
            nsh_id,
            nsh_at: vec![],
            nao_sh: vec![],
            iao_sh: vec![],
            ish_at: vec![],
            atomic_numbers: Vec::new(),
            atom_types: Vec::new(),
            sh2type: vec![],
            ao2at: vec![],
            ao2sh: vec![],
            sh2at: vec![],
            cgtos,
        };

        // Number of shells per atom
        basis.nsh_at.resize(structure.natoms, 0);
        for iat in 0..structure.natoms {
            let z = structure.elements[iat].atomic_number() as usize;
            let isp = *z_to_idx.get(&z).unwrap();
            basis.nsh_at[iat] = basis.nsh_id[isp];
            atom_types.push(isp);
            atomic_numbers.push(z);
        }

        basis.atom_types = atom_types;
        basis.atomic_numbers = atomic_numbers;

        // Total number of shells
        basis.nsh = basis.nsh_at.iter().sum();
        basis.ish_at.resize(structure.natoms, 0);
        basis.sh2at.resize(basis.nsh, 0);
        basis.sh2type.resize(basis.nsh, 0);
        let mut ii = 0;
        for iat in 0..structure.natoms {
            basis.ish_at[iat] = ii;
            let nsh = basis.nsh_at[iat];
            for ish in 0..nsh {
                basis.sh2at[ii + ish] = iat;
                basis.sh2type[ii + ish] = basis.atom_types[iat];
            }
            ii += nsh;
        }

        // Number of AOs per shell (2l + 1)
        basis.nao_sh.resize(basis.nsh, 0);
        for iat in 0..structure.natoms {
            let z = structure.elements[iat].atomic_number() as usize;
            let isp = z_to_idx.get(&z).unwrap();
            let is = basis.ish_at[iat];

            for ish in 0..basis.nsh_id[*isp] {
                let l = gfn2::ANG_SHELL[z][ish];
                basis.nao_sh[is + ish] = 2 * l + 1;
            }
        }

        // Total number of AOs
        basis.nao = basis.nao_sh.iter().sum();
        basis.iao_sh.resize(basis.nsh, 0);
        basis.ao2sh.resize(basis.nao, 0);
        basis.ao2at.resize(basis.nao, 0);
        ii = 0;
        for ish in 0..basis.nsh {
            basis.iao_sh[ish] = ii;
            let nao = basis.nao_sh[ish];

            for iao in 0..nao {
                basis.ao2sh[ii + iao] = ish;
                basis.ao2at[ii + iao] = basis.sh2at[ish];
            }
            ii += nao;
        }

        Ok(basis)
    }

    /// Compute real-space cutoff from integral screening threshold.
    /// Returns `sqrt(2*intcut/min_alpha)` clipped to 40.0.
    pub fn realspace_cutoff(&self, acc: Option<Real>) -> Real {
        match acc {
            Some(acc) => basis_cutoff(integral_cutoff(acc), self.min_alpha),
            None => basis_cutoff(self.intcut, self.min_alpha),
        }
    }

    /// Create GFN1-xTB basis set
    pub fn new_gfn1(structure: &Structure) -> Result<Self> {
        // GFN1 uses the same minimal CGTO contraction set as GFN2 in this phase.
        // The Hamiltonian/interaction parameterization diverges later in the stack.
        Self::new_gfn2(structure)
    }

    /// Get number of atomic orbitals
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// Get number of shells
    pub fn nsh(&self) -> usize {
        self.nsh
    }

    /// Get maximum number of shells per element
    pub fn max_shell_per_element(&self) -> usize {
        self.maxl + 1 // s, p, d... up to maxl
    }

    /// Get shells on a specific atom (iat is 0-based)
    pub fn get_atom_shells(&self, iat: usize) -> Vec<Shell> {
        if iat >= self.ish_at.len() {
            return Vec::new();
        }

        let is = self.ish_at[iat];
        let nsh = self.nsh_at[iat];
        let ntyp = self.nsh_id.len();

        (0..nsh)
            .filter_map(|ish| {
                let i = is + ish;
                let shell_type = self.sh2type.get(i).copied()?;
                let cgto = self.cgtos.get(ish * ntyp + shell_type)?.first()?.clone();
                let ao_offset = self.iao_sh.get(i).copied()?;
                let nfunc = self.nao_sh.get(i).copied()?;

                Some(Shell::new(cgto, ao_offset, nfunc))
            })
            .collect()
    }

    fn cgto_by_type(&self, ish: usize, shell_type: usize) -> &Cgto {
        let ntypes = self.nsh_id.len();
        let idx = if ntypes == 0 {
            0
        } else {
            ish.saturating_mul(ntypes).saturating_add(shell_type)
        };

        self.cgtos
            .get(idx)
            .and_then(|cgto_list| cgto_list.first())
            .unwrap_or_else(|| {
                panic!("BasisSet has no CGTO data for shell {ish} and shell type {shell_type}")
            })
    }
}

impl crate::integral::overlap::Basis for BasisSet {
    fn nao(&self) -> usize {
        self.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        self.nsh_id.get(izp).copied().unwrap_or(0)
    }

    fn nsh_at(&self, iat: usize) -> usize {
        self.nsh_at.get(iat).copied().unwrap_or(0)
    }

    fn ish_at(&self, iat: usize) -> usize {
        self.ish_at.get(iat).copied().unwrap_or(0)
    }

    fn sh2type(&self, ish: usize) -> usize {
        self.sh2type.get(ish).copied().unwrap_or(0)
    }

    fn iao_sh(&self, ish: usize) -> usize {
        self.iao_sh.get(ish).copied().unwrap_or(0)
    }

    fn cgto(&self, ish: usize, ishell: usize) -> &Cgto {
        self.cgto_by_type(ish, ishell)
    }

    fn intcut(&self) -> Real {
        self.intcut
    }

    fn cutoff(&self) -> Real {
        self.realspace_cutoff(None)
    }
}

impl crate::integral::kinetic::Basis for BasisSet {
    fn nao(&self) -> usize {
        self.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        self.nsh_id.get(izp).copied().unwrap_or(0)
    }

    fn nsh_at(&self, iat: usize) -> usize {
        self.nsh_at.get(iat).copied().unwrap_or(0)
    }

    fn ish_at(&self, iat: usize) -> usize {
        self.ish_at.get(iat).copied().unwrap_or(0)
    }

    fn sh2type(&self, ish: usize) -> usize {
        self.sh2type.get(ish).copied().unwrap_or(0)
    }

    fn iao_sh(&self, ish: usize) -> usize {
        self.iao_sh.get(ish).copied().unwrap_or(0)
    }

    fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
        self.cgto_by_type(ish, izp)
    }

    fn intcut(&self) -> Real {
        self.intcut
    }

    fn cutoff(&self) -> Real {
        self.realspace_cutoff(None)
    }
}

impl crate::integral::dipole::Basis for BasisSet {
    fn nao(&self) -> usize {
        self.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        self.nsh_id.get(izp).copied().unwrap_or(0)
    }

    fn nsh_at(&self, iat: usize) -> usize {
        self.nsh_at.get(iat).copied().unwrap_or(0)
    }

    fn ish_at(&self, iat: usize) -> usize {
        self.ish_at.get(iat).copied().unwrap_or(0)
    }

    fn sh2type(&self, ish: usize) -> usize {
        self.sh2type.get(ish).copied().unwrap_or(0)
    }

    fn iao_sh(&self, ish: usize) -> usize {
        self.iao_sh.get(ish).copied().unwrap_or(0)
    }

    fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
        self.cgto_by_type(ish, izp)
    }

    fn intcut(&self) -> Real {
        self.intcut
    }

    fn cutoff(&self) -> Real {
        self.realspace_cutoff(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;

    #[test]
    fn test_gfn2_basis_h2o() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.75, 0.0, 0.0),
            Point3::new(0.5, 0.5, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        assert_eq!(
            basis.nao, 6,
            "Water molecule H2O should have 6 atomic orbitals in GFN2 minimal basis (H:1s, H:1s, O:2s+2p)"
        );
        println!("BasisSet nao: {}", basis.nao);
        println!("BasisSet nsh: {}", basis.nsh);
        println!("BasisSet nsh_id: {:?}", basis.nsh_id);
        println!("BasisSet cgtos len: {}", basis.cgtos.len());
        println!("BasisSet cgtos: {:?}", basis.cgtos);
        for i in 0..basis.cgtos.len() {
            println!("cgtos[{}]: {:?}", i, &basis.cgtos[i]);
        }
    }

    #[test]
    fn test_gfn1_aliases_gfn2() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.75, 0.0, 0.0),
            Point3::new(0.5, 0.5, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let gfn1 = BasisSet::new_gfn1(&structure).unwrap();
        let gfn2 = BasisSet::new_gfn2(&structure).unwrap();

        assert_eq!(gfn1.nao, gfn2.nao);
        assert_eq!(gfn1.nsh, gfn2.nsh);
        assert_eq!(gfn1.nsh_id, gfn2.nsh_id);
        assert_eq!(gfn1.ao2sh.len(), gfn2.ao2sh.len());
    }

    #[test]
    fn test_get_atom_shells_returns_global_indices() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.75, 0.0, 0.0),
            Point3::new(0.5, 0.5, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let oxygen_shells = basis.get_atom_shells(2);
        let oxygen_bf_indices: Vec<usize> = oxygen_shells
            .iter()
            .flat_map(|shell| shell.functions().into_iter().map(|bf| bf.index))
            .collect();

        assert_eq!(oxygen_shells.len(), 2);
        assert_eq!(oxygen_bf_indices, vec![2, 3, 4, 5]);
    }

    #[test]
    fn test_cgto_normalization() {
        let mut cgto = Cgto {
            angular: 0,
            nprim: 3,
            exponents: vec![1.0, 0.5, 0.2],
            coefficients: vec![0.1, 0.5, 0.4],
            gamma: 0.0,
        };
        cgto.normalize();
        assert_eq!(cgto.coefficients.len(), 3);
        let sum_sq = cgto.coefficients.iter().map(|&c| c * c).sum::<f64>();
        assert!(
            sum_sq.is_finite() && sum_sq > 0.0,
            "Normalized coefficients must remain finite and non-zero"
        );
    }
}

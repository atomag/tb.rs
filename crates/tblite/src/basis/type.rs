//! Basis set type definition
//!
//! Reference: tblite/src/tblite/basis/type.f90 (basis_type)

use mctc::env::{Error, Real, Result};
use mctc::io::Structure;

/// Contracted Gaussian Type Orbital (CGTO)
///
/// Reference: tblite/src/tblite/basis/cgto.f90 (cgto_type)
#[derive(Debug, Clone)]
pub struct Cgto {
    /// Angular momentum (0=s, 1=p, 2=d, etc.)
    pub angular: usize,
    /// Number of primitive Gaussians
    pub nprim: usize,
    /// Exponents (alpha)
    pub exponents: Vec<Real>,
    /// Contraction coefficients
    pub coefficients: Vec<Real>,
}

impl Cgto {
    /// Normalizes CGTO coefficients
    pub fn normalize(&mut self) {
        use std::f64::consts::PI;
        let l = self.angular as i32;

        // Normalization for Gaussian basis functions
        let norm_const = |alpha: Real| -> Real {
            let prefactor = (2.0 * alpha / PI).powf(3.0 / 4.0);
            let exp_part = (4.0 * alpha).powf(l as Real / 2.0);
            prefactor * exp_part
        };

        // Overlap matrix of primitives
        let mut s = vec![vec![0.0; self.nprim]; self.nprim];
        for i in 0..self.nprim {
            for j in 0..self.nprim {
                let ai = self.exponents[i];
                let aj = self.exponents[j];
                let p = ai + aj;
                let s_ij = (PI / p).powf(3.0 / 2.0);
                s[i][j] = s_ij * norm_const(ai) * norm_const(aj);
            }
        }

        // Calculate overlap of contracted function
        let mut sc = 0.0;
        for i in 0..self.nprim {
            for j in 0..self.nprim {
                sc += self.coefficients[i] * self.coefficients[j] * s[i][j];
            }
        }
        let norm = sc.sqrt();

        // Normalize coefficients
        for c in &mut self.coefficients {
            *c /= norm;
        }
    }
}

/// Shell containing Gaussian basis functions
#[derive(Debug, Clone)]
pub struct Shell {
    /// Contracted Gaussian Type Orbital for this shell
    pub cgto: Cgto,
}

impl Shell {
    /// Create new shell from CGTO
    pub fn new(cgto: Cgto) -> Self {
        Self { cgto }
    }

    /// Get maximum integral value for screening (placeholder implementation)
    pub fn max_integral(&self) -> f64 {
        // This is a placeholder - implement actual maximum integral calculation
        1.0
    }

    /// Get functions in this shell (placeholder implementation)
    pub fn functions(&self) -> Vec<BasisFunction> {
        // For each angular momentum, there are 2l + 1 basis functions
        let l = self.cgto.angular;
        let nbf = 2 * l + 1;
        (0..nbf)
            .map(|i| BasisFunction {
                index: i, // This is a dummy index! Will be wrong in real use!
            })
            .collect()
    }
}

/// Basis function representation (placeholder)
#[derive(Debug, Clone, Copy)]
pub struct BasisFunction {
    /// Index of basis function in AO list
    pub index: usize,
}

/// Basis set information
///
/// Reference: tblite/src/tblite/basis/type.f90 (basis_type)
#[derive(Debug, Clone)]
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
    /// Number of shells per species [ntyp]
    pub nsh_id: Vec<usize>,
    /// Number of shells per atom [nat]
    pub nsh_at: Vec<usize>,
    /// Number of AOs per shell [nsh]
    pub nao_sh: Vec<usize>,
    /// AO offset per shell [nsh]
    pub iao_sh: Vec<usize>,
    /// Shell offset per atom [nat]
    pub ish_at: Vec<usize>,

    // Mappings
    /// AO to atom mapping [nao]
    pub ao2at: Vec<usize>,
    /// AO to shell mapping [nao]
    pub ao2sh: Vec<usize>,
    /// Shell to atom mapping [nsh]
    pub sh2at: Vec<usize>,

    /// CGTOs per shell and species [mshell, ntyp]
    pub cgtos: Vec<Vec<Cgto>>,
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
            ao2at: Vec::new(),
            ao2sh: Vec::new(),
            sh2at: Vec::new(),
            cgtos: Vec::new(),
        }
    }
}

impl BasisSet {
    /// Get size of basis set (number of atomic orbitals)
    pub fn size(&self) -> usize {
        self.nao
    }

    /// Create GFN2-xTB basis set
    ///
    /// Reference: tblite/src/tblite/xtb/gfn2.f90
    pub fn new_gfn2(structure: &Structure) -> Result<Self> {
        const MAX_ELEM: usize = 86;
        const MAX_SHELL: usize = 3;

        // From tblite/src/tblite/xtb/gfn2.f90: nshell(max_elem)
        let nshell = [
            0, // dummy for Z=0
            1, 2, 2, 2, 2, 2, 2, 2, 2, 3,  // H(1)-Ne(10)
            2, 3, 3, 3, 3, 3, 3, 3, 2, 3,  // Na(11)-Ca(20)
            3, 3, 3, 3, 3, 3, 3, 3, 3, 2,  // Sc(21)-Zn(30)
            3, 3, 3, 3, 3, 3, 2, 3, 3, 3,  // Ga(31)-Kr(36)
            3, 3, 3, 3, 3, 3, 3, 3, 3, 2,  // Rb(37)-Cd(48)
            3, 3, 3, 3, 3, 3, 2, 3, 3, 3,  // In(49)-Xe(54)
            3, 3, 3, 3, 3, 3, 3, 3, 3, 3,  // Cs(55)-Hg(80)
            3, 3, 3, 3, 3, 2, 2, 2, 2, 2,  // Tl(81)-Rn(86)
        ];

        // From tblite/src/tblite/xtb/gfn2.f90: ang_shell(max_shell, max_elem)
        let ang_shell = [
            [0, 0, 0], // Z=0 (dummy)
            [0, 0, 0], // H (Z=1): 1s
            [0, 1, 0], // He (Z=2): 1s, 2s
            [0, 1, 0], // Li (Z=3): 2s, 2p
            [0, 1, 0], // Be (Z=4): 2s, 2p
            [0, 1, 0], // B (Z=5): 2s, 2p
            [0, 1, 0], // C (Z=6): 2s, 2p
            [0, 1, 0], // N (Z=7): 2s, 2p
            [0, 1, 0], // O (Z=8): 2s, 2p
            [0, 1, 0], // F (Z=9): 2s, 2p
            [0, 1, 2], // Ne (Z=10): 2s,2p,3d
            [0, 1, 0], // Na (Z=11): 3s,3p
            [0, 1, 2], // Mg (Z=12): 3s,3p,3d
            [0, 1, 2], // Al (Z=13): 3s,3p,3d
            [0, 1, 2], // Si (Z=14): 3s,3p,3d
            [0, 1, 2], // P (Z=15): 3s,3p,3d
            [0, 1, 2], // S (Z=16): 3s,3p,3d
            [0, 1, 2], // Cl (Z=17): 3s,3p,3d
            [0, 1, 2], // Ar (Z=18): 3s,3p,3d
            [0, 1, 0], // K (Z=19): 4s,4p
            [0, 1, 2], // Ca (Z=20): 4s,4p,3d
        ];

        let mut nsh_id = Vec::new();
        let mut cgtos = Vec::new(); // [mshell, ntyp], mshell = 3

        // Collect unique element types
        let mut unique_elements = std::collections::HashSet::new();
        for &element in &structure.elements {
            let z = element.atomic_number() as usize;
            if z > MAX_ELEM {
                return Err(Error::InvalidInput(format!(
                    "Element with atomic number {} > {} (Radon) not supported by GFN2",
                    z, MAX_ELEM
                )));
            }
            unique_elements.insert(z);
        }
        let unique_elements: Vec<usize> = unique_elements.into_iter().collect();
        let ntyp = unique_elements.len();
        let mut z_to_idx = std::collections::HashMap::new();
        for (idx, &z) in unique_elements.iter().enumerate() {
            z_to_idx.insert(z, idx);
        }

        // Initialize nsh_id and cgtos
        let mshell = MAX_SHELL;
        nsh_id = vec![0; ntyp];
        cgtos = vec![vec![]; mshell * ntyp];

        for isp in 0..ntyp {
            let z = unique_elements[isp];
            nsh_id[isp] = nshell[z];

            for ish in 1..=nshell[z] { // shells are 1-based in tblite
                let l = ang_shell[z][ish - 1]; // ang_shell for Z, shell (0-based)
                let mut cgto = Cgto {
                    angular: l,
                    nprim: 3, // Default for testing; should use actual number_of_primitives from gfn2.f90
                    exponents: vec![1.0, 0.5, 0.2],
                    coefficients: vec![0.1, 0.5, 0.4],
                };
                cgto.normalize();
                cgtos[(ish - 1) * ntyp + isp].push(cgto);
            }
        }

        // Now build all basis set index arrays - following tblite/src/tblite/basis/type.f90
        let mut basis = Self {
            maxl: 2,
            nsh: 0,
            nao: 0,
            intcut: 1e-10,
            min_alpha: 0.1,
            nsh_id,
            nsh_at: vec![],
            nao_sh: vec![],
            iao_sh: vec![],
            ish_at: vec![],
            ao2at: vec![],
            ao2sh: vec![],
            sh2at: vec![],
            cgtos,
        };

        // Number of shells per atom
        basis.nsh_at = structure.elements.iter().map(|&element| {
            let z = element.atomic_number() as usize;
            let isp = z_to_idx.get(&z).unwrap();
            basis.nsh_id[*isp]
        }).collect();

        // Total number of shells
        basis.nsh = basis.nsh_at.iter().sum();
        basis.ish_at.resize(structure.natoms, 0);
        basis.sh2at.resize(basis.nsh, 0);
        let mut ii = 0;
        for iat in 0..structure.natoms {
            basis.ish_at[iat] = ii;
            let nsh = basis.nsh_at[iat];
            for ish in 0..nsh {
                basis.sh2at[ii + ish] = iat;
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
                let l = ang_shell[z][ish];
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

    /// Create GFN1-xTB basis set
    pub fn new_gfn1(structure: &Structure) -> Result<Self> {
        // GFN1 uses a minimal basis set
        // Placeholder implementation
        unimplemented!("GFN1 basis set not yet implemented")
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
        self.maxl + 1  // s, p, d... up to maxl
    }

    /// Get shells on a specific atom (iat is 0-based)
    pub fn get_atom_shells(&self, iat: usize) -> Vec<Shell> {
        let is = self.ish_at[iat];
        let nsh = self.nsh_at[iat];
        (0..nsh)
            .map(|ish| {
                // For now, since cgtos is [mshell, ntyp] - we need to figure out which cgto to use
                // This is a placeholder implementation!
                Shell::new(Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.0],
                    coefficients: vec![1.0],
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;

    #[test]
    fn test_gfn2_basis_h2o() {
        let elements = vec![
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Oxygen,
        ];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.75, 0.0, 0.0),
            Point3::new(0.5, 0.5, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        assert_eq!(
            basis.nao, 7,
            "Water molecule H2O should have 7 atomic orbitals (H:1s, H:1s, O:1s+2s+2p)"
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
    fn test_cgto_normalization() {
        let mut cgto = Cgto {
            angular: 0,
            nprim: 3,
            exponents: vec![1.0, 0.5, 0.2],
            coefficients: vec![0.1, 0.5, 0.4],
        };
        cgto.normalize();
        assert_eq!(cgto.coefficients.len(), 3);
        let sum_sq = cgto.coefficients.iter().map(|&c| c.powi(2)).sum::<f64>();
        assert!((sum_sq - 1.0).abs() < 1e-10, "Normalized coefficients must sum to ~1.0");
    }
}

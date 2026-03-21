//! Core Hamiltonian (H0) implementation
//!
//! Reference: tblite/src/tblite/xtb/h0.f90
//!
//! This module implements the tight-binding Hamiltonian parameters
//! and construction for GFN methods.

use crate::adjlist::AdjacencyList;
use crate::basis::BasisSet;
use crate::cutoff::get_lattice_points_cutoff;
use crate::integral::multipole::{multipole_cgto_into, MultipoleCgtoWorkspace};
use crate::integral::multipole_grad::{multipole_grad_cgto_h0_into, MultipoleGradH0Workspace};
use crate::integral::overlap::overlap_cgto;
use crate::xtb::gfn2::Gfn2Parameters;
use crate::xtb::spec::{BondType, HamiltonianSpec};
use mctc::data::atomic_radius;
use mctc::env::{Error, Real, Result};
use mctc::io::{Element, PeriodicBoundary, Structure};
use ndarray::{Array1, Array2, Array4};
use std::time::{Duration, Instant};

/// Multipole integral bundle used by Hamiltonian assembly.
#[derive(Debug, Clone)]
pub struct HamiltonianIntegrals {
    /// Overlap matrix
    pub overlap: Array2<Real>,
    /// Dipole integrals [x, y, z]
    pub dipole: [Array2<Real>; 3],
    /// Quadrupole integrals [xx, xy, xz, yy, yz, zz]
    pub quadrupole: [Array2<Real>; 6],
}

/// Result of a concrete Hamiltonian assembly.
#[derive(Debug, Clone)]
pub struct HamiltonianAssembly {
    /// Assembled Hamiltonian matrix.
    pub hamiltonian: Array2<Real>,
}

/// Core Hamiltonian containing TB parameters
///
/// Reference: tblite/src/tblite/xtb/h0.f90 (tb_hamiltonian type)
#[derive(Debug, Clone)]
pub struct CoreHamiltonian {
    /// Internal method tag for behavior that differs by xTB flavor.
    method: CoreMethod,

    /// Number of unique element types
    pub ntyp: usize,
    /// Maximum number of shells per element
    pub mshell: usize,
    /// Mapping from Element to type index
    pub element_map: Vec<Element>,

    // Self-energy (atomic levels)
    /// Self-energy for each shell and element type [mshell, ntyp]
    pub selfenergy: Array2<Real>,

    // CN-dependent shifts
    /// Coordination number shift [mshell, ntyp]
    pub kcn: Array2<Real>,
    /// Energy shift for EN-weighted CN [mshell, ntyp]
    pub kcn_en: Array2<Real>,

    // Charge-dependent shifts
    /// First-order charge shift [mshell, ntyp]
    pub kq1: Array2<Real>,
    /// Second-order charge shift [mshell, ntyp]
    pub kq2: Array2<Real>,

    // Hamiltonian scaling
    /// Off-diagonal scaling [mshell, mshell, ntyp, ntyp]
    pub hscale: Array4<Real>,
    /// Distance scaling polynomial [mshell, ntyp]
    pub shpoly: Array2<Real>,

    // Atomic radii
    /// Atomic radii for each element type [ntyp]
    pub rad: Array1<Real>,

    // Reference occupations
    /// Reference occupation for each shell [mshell, ntyp]
    pub refocc: Array2<Real>,

    // Diatomic scaling (sigma, pi, delta)
    /// Sigma scaling [ntyp, ntyp]
    pub ksig: Array2<Real>,
    /// Pi scaling [ntyp, ntyp]
    pub kpi: Array2<Real>,
    /// Delta scaling [ntyp, ntyp]
    pub kdel: Array2<Real>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoreMethod {
    Gfn2,
    Gfn1,
    Ipea1,
}

fn shell_cutoff_radius(atomic_number: usize) -> Real {
    // Match the Fortran tb_h0spec default, which sources radii from get_atomic_rad.
    let radius = atomic_radius(atomic_number);
    if radius > 0.0 {
        radius
    } else {
        5.0
    }
}

impl CoreHamiltonian {
    /// Create a new GFN2-xTB Hamiltonian
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `basis` - Basis set
    pub fn new_gfn2(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        // Get unique element types
        let unique_elements = get_unique_elements(structure);
        let ntyp = unique_elements.len().max(1);
        let mshell = basis.max_shell_per_element();

        let params = Gfn2Parameters::default();

        // Allocate arrays
        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let kcn_en = Array2::zeros((mshell, ntyp));
        let mut kq1 = Array2::zeros((mshell, ntyp));
        let mut kq2 = Array2::zeros((mshell, ntyp));
        let mut hscale = Array4::zeros((mshell, mshell, ntyp, ntyp));
        let mut shpoly = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let mut ksig = Array2::ones((ntyp, ntyp));
        let mut kpi = Array2::ones((ntyp, ntyp));
        let mut kdel = Array2::ones((ntyp, ntyp));

        // Populate parameters from Gfn2Parameters
        for (type_idx, &element) in unique_elements.iter().enumerate() {
            let z = element.atomic_number() as usize;
            rad[[type_idx]] = shell_cutoff_radius(z);

            // Populate selfenergy
            for shell in 0..mshell {
                if shell < params.selfenergy[z].len() {
                    selfenergy[[shell, type_idx]] = params.selfenergy[z][shell];
                }
            }

            // Populate kcn
            for shell in 0..mshell {
                let idx = shell * ntyp + type_idx;
                let ang = basis
                    .cgtos
                    .get(idx)
                    .and_then(|shells| shells.first())
                    .map(|cgto| cgto.angular);
                if let Some(ang) = ang {
                    if shell < basis.nsh_id[type_idx] && ang < params.kcn[z].len() {
                        kcn[[shell, type_idx]] = params.kcn[z][ang];
                    }
                }
            }

            // Populate kq1 and kq2 (charge shifts)
            for shell in 0..mshell {
                if shell < params.kq1[z].len() {
                    kq1[[shell, type_idx]] = params.kq1[z][shell];
                }
                if shell < params.kq2[z].len() {
                    kq2[[shell, type_idx]] = params.kq2[z][shell];
                }
            }

            // Populate shpoly
            for shell in 0..mshell {
                let idx = shell * ntyp + type_idx;
                let ang = basis
                    .cgtos
                    .get(idx)
                    .and_then(|shells| shells.first())
                    .map(|cgto| cgto.angular);
                if let Some(ang) = ang {
                    if shell < basis.nsh_id[type_idx] && ang < params.shpoly[z].len() {
                        shpoly[[shell, type_idx]] = params.shpoly[z][ang];
                    }
                }
            }

            // Populate refocc
            for shell in 0..mshell {
                let idx = shell * ntyp + type_idx;
                let ang = basis
                    .cgtos
                    .get(idx)
                    .and_then(|shells| shells.first())
                    .map(|cgto| cgto.angular);
                if let Some(ang) = ang {
                    if shell < basis.nsh_id[type_idx] && ang < params.refocc[z].len() {
                        refocc[[shell, type_idx]] = params.refocc[z][ang];
                    }
                }
            }

            // Populate hscale (element-element specific)
            for (other_type_idx, &other_element) in unique_elements.iter().enumerate() {
                let other_z = other_element.atomic_number() as usize;

                for shell_i in 0..mshell {
                    for shell_j in 0..mshell {
                        if shell_i < params.hscale[z][other_z].len()
                            && shell_j < params.hscale[z][other_z][shell_i].len()
                        {
                            hscale[[shell_i, shell_j, type_idx, other_type_idx]] =
                                params.hscale[z][other_z][shell_i][shell_j];
                        }
                    }
                }

                // Populate diatomic scaling
                ksig[[type_idx, other_type_idx]] = params.ksig[z][other_z];
                kpi[[type_idx, other_type_idx]] = params.kpi[z][other_z];
                kdel[[type_idx, other_type_idx]] = params.kdel[z][other_z];
            }
        }

        Ok(Self {
            method: CoreMethod::Gfn2,
            ntyp,
            mshell,
            element_map: unique_elements,
            selfenergy,
            kcn,
            kcn_en,
            kq1,
            kq2,
            hscale,
            shpoly,
            rad,
            refocc,
            ksig,
            kpi,
            kdel,
        })
    }

    /// Create a new GFN1-xTB Hamiltonian
    pub fn new_gfn1(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        use crate::xtb::gfn1::Gfn1Parameters;

        // Get unique element types
        let unique_elements = get_unique_elements(structure);
        let ntyp = unique_elements.len().max(1);
        let mshell = basis.max_shell_per_element();

        let params = Gfn1Parameters::default();

        // Allocate arrays
        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let kcn_en = Array2::zeros((mshell, ntyp));
        let mut kq1 = Array2::zeros((mshell, ntyp));
        let mut kq2 = Array2::zeros((mshell, ntyp));
        let mut hscale = Array4::zeros((mshell, mshell, ntyp, ntyp));
        let mut shpoly = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let mut ksig = Array2::ones((ntyp, ntyp));
        let mut kpi = Array2::ones((ntyp, ntyp));
        let mut kdel = Array2::ones((ntyp, ntyp));

        // Populate parameters from Gfn1Parameters
        for (type_idx, &element) in unique_elements.iter().enumerate() {
            let z = element.atomic_number() as usize;
            rad[[type_idx]] = shell_cutoff_radius(z);

            // Populate selfenergy
            for shell in 0..mshell {
                if shell < params.selfenergy[z].len() {
                    selfenergy[[shell, type_idx]] = params.selfenergy[z][shell];
                }
            }

            // Populate kcn
            for shell in 0..mshell {
                if shell < params.kcn[z].len() {
                    kcn[[shell, type_idx]] = params.kcn[z][shell];
                }
            }

            // Populate kq1 and kq2 (charge shifts)
            for shell in 0..mshell {
                if shell < params.kq1[z].len() {
                    kq1[[shell, type_idx]] = params.kq1[z][shell];
                }
                if shell < params.kq2[z].len() {
                    kq2[[shell, type_idx]] = params.kq2[z][shell];
                }
            }

            // Populate shpoly
            for shell in 0..mshell {
                if shell < params.shpoly[z].len() {
                    shpoly[[shell, type_idx]] = params.shpoly[z][shell];
                }
            }

            // Populate refocc
            for shell in 0..mshell {
                if shell < params.refocc[z].len() {
                    refocc[[shell, type_idx]] = params.refocc[z][shell];
                }
            }

            // Populate hscale (element-element specific)
            for (other_type_idx, &other_element) in unique_elements.iter().enumerate() {
                let other_z = other_element.atomic_number() as usize;

                for shell_i in 0..mshell {
                    for shell_j in 0..mshell {
                        if shell_i < params.hscale[z][other_z].len()
                            && shell_j < params.hscale[z][other_z][shell_i].len()
                        {
                            hscale[[shell_i, shell_j, type_idx, other_type_idx]] =
                                params.hscale[z][other_z][shell_i][shell_j];
                        }
                    }
                }

                // Populate diatomic scaling
                ksig[[type_idx, other_type_idx]] = params.ksig[z][other_z];
                kpi[[type_idx, other_type_idx]] = params.kpi[z][other_z];
                kdel[[type_idx, other_type_idx]] = params.kdel[z][other_z];
            }
        }

        Ok(Self {
            method: CoreMethod::Gfn1,
            ntyp,
            mshell,
            element_map: unique_elements,
            selfenergy,
            kcn,
            kcn_en,
            kq1,
            kq2,
            hscale,
            shpoly,
            rad,
            refocc,
            ksig,
            kpi,
            kdel,
        })
    }

    /// Create a new IPEA1-xTB Hamiltonian
    pub fn new_ipea1(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        use crate::xtb::ipea1::Ipea1Parameters;

        // Get unique element types
        let unique_elements = get_unique_elements(structure);
        let ntyp = unique_elements.len().max(1);
        let mshell = basis.max_shell_per_element();

        let params = Ipea1Parameters::default();

        // Allocate arrays
        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let kcn_en = Array2::zeros((mshell, ntyp));
        let mut kq1 = Array2::zeros((mshell, ntyp));
        let mut kq2 = Array2::zeros((mshell, ntyp));
        let mut hscale = Array4::zeros((mshell, mshell, ntyp, ntyp));
        let mut shpoly = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let mut ksig = Array2::ones((ntyp, ntyp));
        let mut kpi = Array2::ones((ntyp, ntyp));
        let mut kdel = Array2::ones((ntyp, ntyp));

        // Populate parameters from Ipea1Parameters
        for (type_idx, &element) in unique_elements.iter().enumerate() {
            let z = element.atomic_number() as usize;
            rad[[type_idx]] = shell_cutoff_radius(z);

            // Populate selfenergy
            for shell in 0..mshell {
                if shell < params.selfenergy[z].len() {
                    selfenergy[[shell, type_idx]] = params.selfenergy[z][shell];
                }
            }

            // Populate kcn
            for shell in 0..mshell {
                if shell < params.kcn[z].len() {
                    kcn[[shell, type_idx]] = params.kcn[z][shell];
                }
            }

            // Populate kq1 and kq2 (charge shifts)
            for shell in 0..mshell {
                if shell < params.kq1[z].len() {
                    kq1[[shell, type_idx]] = params.kq1[z][shell];
                }
                if shell < params.kq2[z].len() {
                    kq2[[shell, type_idx]] = params.kq2[z][shell];
                }
            }

            // Populate shpoly
            for shell in 0..mshell {
                if shell < params.shpoly[z].len() {
                    shpoly[[shell, type_idx]] = params.shpoly[z][shell];
                }
            }

            // Populate refocc
            for shell in 0..mshell {
                if shell < params.refocc[z].len() {
                    refocc[[shell, type_idx]] = params.refocc[z][shell];
                }
            }

            // Populate hscale (element-element specific)
            for (other_type_idx, &other_element) in unique_elements.iter().enumerate() {
                let other_z = other_element.atomic_number() as usize;

                for shell_i in 0..mshell {
                    for shell_j in 0..mshell {
                        if shell_i < params.hscale[z][other_z].len()
                            && shell_j < params.hscale[z][other_z][shell_i].len()
                        {
                            hscale[[shell_i, shell_j, type_idx, other_type_idx]] =
                                params.hscale[z][other_z][shell_i][shell_j];
                        }
                    }
                }

                // Populate diatomic scaling
                ksig[[type_idx, other_type_idx]] = params.ksig[z][other_z];
                kpi[[type_idx, other_type_idx]] = params.kpi[z][other_z];
                kdel[[type_idx, other_type_idx]] = params.kdel[z][other_z];
            }
        }

        Ok(Self {
            method: CoreMethod::Ipea1,
            ntyp,
            mshell,
            element_map: unique_elements,
            selfenergy,
            kcn,
            kcn_en,
            kq1,
            kq2,
            hscale,
            shpoly,
            rad,
            refocc,
            ksig,
            kpi,
            kdel,
        })
    }

    /// Returns true when this Hamiltonian was constructed from GFN2 parameters.
    pub fn is_gfn2(&self) -> bool {
        matches!(self.method, CoreMethod::Gfn2)
    }

    /// Build Hamiltonian matrix from overlap and parameters
    pub fn build_hamiltonian(
        &self,
        overlap: &Array2<Real>,
        species: &[Element],
        shell_offsets: &[usize],
    ) -> Array2<Real> {
        let mut hamiltonian = overlap.clone();

        // Apply diagonal scaling
        for i in 0..species.len() {
            let element_i = species[i];
            let type_i = self
                .element_map
                .iter()
                .position(|&e| e == element_i)
                .unwrap_or(0);
            let shell_start = shell_offsets[i];
            let shell_end = shell_offsets[i + 1];

            for ish in 0..(shell_end - shell_start) {
                let diag_index = shell_start + ish;
                let selfenergy = self.get_selfenergy(type_i, ish);
                hamiltonian[[diag_index, diag_index]] = selfenergy;
            }
        }

        // Apply off-diagonal scaling
        for i in 0..species.len() {
            let element_i = species[i];
            let type_i = self
                .element_map
                .iter()
                .position(|&e| e == element_i)
                .unwrap_or(0);
            let shell_start_i = shell_offsets[i];
            let shell_end_i = shell_offsets[i + 1];

            for j in (i + 1)..species.len() {
                let element_j = species[j];
                let type_j = self
                    .element_map
                    .iter()
                    .position(|&e| e == element_j)
                    .unwrap_or(0);
                let shell_start_j = shell_offsets[j];
                let shell_end_j = shell_offsets[j + 1];

                for ish in 0..(shell_end_i - shell_start_i) {
                    let si = shell_start_i + ish;
                    for jsh in 0..(shell_end_j - shell_start_j) {
                        let sj = shell_start_j + jsh;

                        let hscale = self.get_hscale(type_i, type_j, ish, jsh);
                        hamiltonian[[si, sj]] = hscale * overlap[[si, sj]];
                        hamiltonian[[sj, si]] = hamiltonian[[si, sj]];
                    }
                }
            }
        }

        hamiltonian
    }

    /// Get shell self-energy in batch form (Fortran-style), optionally including
    /// CN/EN and charge dependent terms and their first derivatives.
    pub fn get_selfenergy_batch(
        &self,
        elements: &[Element],
        shells: &[usize],
        cn: Option<&[Real]>,
        en: Option<&[Real]>,
        q: Option<&[Real]>,
        mut dsedcn: Option<&mut [Real]>,
        mut dsedq: Option<&mut [Real]>,
    ) -> Vec<Real> {
        let n = elements
            .len()
            .min(shells.len())
            .min(cn.map_or(usize::MAX, |v| v.len()))
            .min(en.map_or(usize::MAX, |v| v.len()))
            .min(q.map_or(usize::MAX, |v| v.len()));

        let mut values = vec![0.0; n];
        if let Some(out) = dsedcn.as_deref_mut() {
            for v in out.iter_mut().take(n) {
                *v = 0.0;
            }
        }
        if let Some(out) = dsedq.as_deref_mut() {
            for v in out.iter_mut().take(n) {
                *v = 0.0;
            }
        }

        for i in 0..n {
            let et = self
                .element_map
                .iter()
                .position(|&e| e == elements[i])
                .unwrap_or(0);
            let sh = shells[i];
            if et >= self.ntyp || sh >= self.mshell {
                continue;
            }

            let mut value = self.selfenergy[[sh, et]];
            let mut d_cn = 0.0;
            let mut d_q = 0.0;

            if let Some(cn_vals) = cn {
                let cn_i = cn_vals[i];
                value -= self.kcn[[sh, et]] * cn_i;
                d_cn -= self.kcn[[sh, et]];

                if let Some(en_vals) = en {
                    let en_i = en_vals[i];
                    value -= self.kcn_en[[sh, et]] * cn_i * en_i;
                    d_cn -= self.kcn_en[[sh, et]] * en_i;
                }
            }

            if let Some(q_vals) = q {
                let q_i = q_vals[i];
                value -= self.kq1[[sh, et]] * q_i + self.kq2[[sh, et]] * q_i * q_i;
                d_q -= self.kq1[[sh, et]] + 2.0 * self.kq2[[sh, et]] * q_i;
            }

            values[i] = value;
            if let Some(out) = dsedcn.as_deref_mut() {
                if i < out.len() {
                    out[i] = d_cn;
                }
            }
            if let Some(out) = dsedq.as_deref_mut() {
                if i < out.len() {
                    out[i] = d_q;
                }
            }
        }

        values
    }

    /// Assemble a Hamiltonian matrix from an optional base matrix and multipole
    /// integrals. Off-diagonal shell couplings are built from overlap, hscale and
    /// shell-distance scaling.
    pub fn assemble_hamiltonian(
        &self,
        base: Option<&Array2<Real>>,
        integrals: HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<HamiltonianAssembly> {
        self.assemble_hamiltonian_with_shell_selfenergy(base, integrals, structure, basis, None)
    }

    /// Assemble a Hamiltonian matrix while optionally overriding per-shell self energies.
    /// When `shell_selfenergy` is provided, it must be sized as `basis.nsh` and indexed by
    /// global shell id (`ish`).
    pub fn assemble_hamiltonian_with_shell_selfenergy(
        &self,
        base: Option<&Array2<Real>>,
        integrals: HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<HamiltonianAssembly> {
        self.assemble_hamiltonian_with_shell_selfenergy_ref(
            base,
            &integrals,
            structure,
            basis,
            shell_selfenergy,
        )
    }

    pub(crate) fn assemble_hamiltonian_with_shell_selfenergy_ref(
        &self,
        base: Option<&Array2<Real>>,
        integrals: &HamiltonianIntegrals,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<HamiltonianAssembly> {
        let nao = basis.nao();
        if integrals.overlap.nrows() != nao || integrals.overlap.ncols() != nao {
            return Err(Error::InvalidInput(format!(
                "overlap dimensions {}x{} do not match basis nao {}",
                integrals.overlap.nrows(),
                integrals.overlap.ncols(),
                nao
            )));
        }
        for (idx, dip) in integrals.dipole.iter().enumerate() {
            if dip.nrows() != nao || dip.ncols() != nao {
                return Err(Error::InvalidInput(format!(
                    "dipole component {} dimensions {}x{} do not match basis nao {}",
                    idx,
                    dip.nrows(),
                    dip.ncols(),
                    nao
                )));
            }
        }
        for (idx, quad) in integrals.quadrupole.iter().enumerate() {
            if quad.nrows() != nao || quad.ncols() != nao {
                return Err(Error::InvalidInput(format!(
                    "quadrupole component {} dimensions {}x{} do not match basis nao {}",
                    idx,
                    quad.nrows(),
                    quad.ncols(),
                    nao
                )));
            }
        }

        let shell_selfenergy = if let Some(se) = shell_selfenergy {
            if se.len() != basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "shell_selfenergy length {} does not match basis shells {}",
                    se.len(),
                    basis.nsh
                )));
            }
            Some(se)
        } else {
            None
        };

        let mut hamiltonian = if let Some(base_h) = base {
            if base_h.nrows() != nao || base_h.ncols() != nao {
                return Err(Error::InvalidInput(format!(
                    "base Hamiltonian dimensions {}x{} do not match basis nao {}",
                    base_h.nrows(),
                    base_h.ncols(),
                    nao
                )));
            }
            base_h.clone()
        } else {
            Array2::zeros((nao, nao))
        };

        let cutoff = basis.realspace_cutoff(None);
        let cutoff2 = cutoff * cutoff;
        let translations = lattice_translations_for_cutoff(structure, cutoff)?;
        let ntyp_basis = basis.nsh_id.len().max(1);

        // Fortran-style AO Hamiltonian assembly:
        // hij = 0.5 * (self_i + self_j) * hscale * shpoly    for inter-atomic terms
        // hij = 0.5 * (self_i + self_j)                      for onsite terms
        // H(mu,nu) += S(mu,nu) * hij
        for iat in 0..structure.natoms {
            let element_i = structure.elements[iat];
            let type_i = self
                .element_map
                .iter()
                .position(|&e| e == element_i)
                .unwrap_or(0);
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            let pos_i = structure.positions[iat];

            for jat in 0..structure.natoms {
                let element_j = structure.elements[jat];
                let type_j = self
                    .element_map
                    .iter()
                    .position(|&e| e == element_j)
                    .unwrap_or(0);
                let js = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let pos_j = structure.positions[jat];

                for tr in &translations {
                    let dx = pos_i.x - pos_j.x - tr[0];
                    let dy = pos_i.y - pos_j.y - tr[1];
                    let dz = pos_i.z - pos_j.z - tr[2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 > cutoff2 {
                        continue;
                    }
                    let distance = r2.sqrt();
                    let rvec = [dx, dy, dz];

                    // In periodic systems, only (i == j, T = 0) is onsite.
                    // Self-image terms (i == j, T != 0) are interatomic.
                    let is_onsite = iat == jat
                        && tr[0].abs() < 1.0e-12
                        && tr[1].abs() < 1.0e-12
                        && tr[2].abs() < 1.0e-12;

                    for local_ish in 0..nsh_i {
                        let ish = is + local_ish;
                        let iao_i = basis.iao_sh[ish];
                        let nao_i = basis.nao_sh[ish];
                        let se_i = shell_selfenergy
                            .map(|se| se[ish])
                            .unwrap_or_else(|| self.get_selfenergy(type_i, local_ish));
                        let ish_type = basis.sh2type[ish];
                        let idx_i = local_ish * ntyp_basis + ish_type;
                        let cgto_i =
                            basis
                                .cgtos
                                .get(idx_i)
                                .and_then(|shells| shells.first())
                                .ok_or_else(|| {
                                    Error::InvalidInput(format!(
                                        "missing CGTO for shell i: atom={iat} shell={local_ish} type={ish_type}"
                                    ))
                                })?;

                        for local_jsh in 0..nsh_j {
                            let jsh = js + local_jsh;
                            let iao_j = basis.iao_sh[jsh];
                            let nao_j = basis.nao_sh[jsh];
                            let se_j = shell_selfenergy
                                .map(|se| se[jsh])
                                .unwrap_or_else(|| self.get_selfenergy(type_j, local_jsh));
                            let jsh_type = basis.sh2type[jsh];
                            let idx_j = local_jsh * ntyp_basis + jsh_type;
                            let cgto_j = basis
                                .cgtos
                                .get(idx_j)
                                .and_then(|shells| shells.first())
                                .ok_or_else(|| {
                                    Error::InvalidInput(format!(
                                        "missing CGTO for shell j: atom={jat} shell={local_jsh} type={jsh_type}"
                                    ))
                                })?;

                            let mut hij = 0.5 * (se_i + se_j);

                            if !is_onsite {
                                // Fortran orientation for H(row=j,col=i):
                                // hscale(jsh, ish, jzp, izp)
                                let hscale = self.get_hscale(type_j, type_i, local_jsh, local_ish);
                                let shpoly_i = self.get_shpoly(type_i, local_ish);
                                let shpoly_j = self.get_shpoly(type_j, local_jsh);
                                let rad_i = self.rad[type_i];
                                let rad_j = self.rad[type_j];
                                let rad_sum = (rad_i + rad_j).max(1.0e-12);
                                // Fortran: rr = sqrt(sqrt(r2) / (rad_i + rad_j)) = sqrt(r / (rad_i + rad_j))
                                let rr = (distance / rad_sum).max(0.0).sqrt();
                                let shpoly = (1.0 + shpoly_i * rr) * (1.0 + shpoly_j * rr);
                                hij *= hscale * shpoly;
                            }

                            if hij == 0.0 {
                                continue;
                            }

                            let s = overlap_cgto(cgto_j, cgto_i, r2, &rvec, basis.intcut);
                            for mu in 0..nao_i {
                                for nu in 0..nao_j {
                                    let row = iao_j + nu;
                                    let col = iao_i + mu;
                                    hamiltonian[[row, col]] += hij * s[[nu, mu]];
                                }
                            }
                        }
                    }
                }
            }
        }

        // Keep numerical symmetry robust against roundoff.
        hamiltonian = (&hamiltonian + &hamiltonian.t()) * 0.5;

        Ok(HamiltonianAssembly { hamiltonian })
    }

    /// Build overlap, dipole, quadrupole and H0 together in one forward traversal.
    ///
    /// This mirrors tblite's `get_hamiltonian` structure:
    /// - offsite shell pairs over an adjacency list
    /// - onsite shell pairs in a dedicated zero-vector pass
    pub(crate) fn build_integrals_and_hamiltonian_fused(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_selfenergy: Option<&[Real]>,
    ) -> Result<(HamiltonianIntegrals, Array2<Real>)> {
        if let Some(se) = shell_selfenergy {
            if se.len() != basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "shell_selfenergy length {} does not match basis shells {}",
                    se.len(),
                    basis.nsh
                )));
            }
        }

        let nao = basis.nao();
        let mut overlap = Array2::zeros((nao, nao));
        let mut dipole = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        let mut quadrupole = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        let mut hamiltonian = Array2::zeros((nao, nao));

        let cutoff = basis.realspace_cutoff(None);
        let translations_vec = lattice_translations_for_cutoff(structure, cutoff)?;
        let mut translations = Array2::zeros((3, translations_vec.len().max(1)));
        for (itr, tr) in translations_vec.iter().enumerate() {
            translations[[0, itr]] = tr[0];
            translations[[1, itr]] = tr[1];
            translations[[2, itr]] = tr[2];
        }
        let adjacency = AdjacencyList::from_structure_with_cartesian_translations(
            structure,
            &translations,
            cutoff,
            false,
        );

        let mut atom_type_indices = Vec::new();
        prepare_atom_type_indices(structure, self, &mut atom_type_indices)?;
        let mut shell_cgto_indices = Vec::new();
        prepare_shell_cgto_indices(basis, &mut shell_cgto_indices)?;
        let mut multipole_workspace = MultipoleCgtoWorkspace::default();

        let nat = structure.natoms;

        // Offsite terms: neighbor-list traversal, including periodic self-images (iat == jat, T != 0).
        for iat in 0..nat {
            let type_i = atom_type_indices[iat];
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            let pos_i = structure.positions[iat];
            let start = adjacency.inl()[iat];
            let end = adjacency.inl()[iat + 1];

            for idx in start..end {
                let jat = adjacency.nlat()[idx];
                let itr = adjacency.nltr()[idx];
                let type_j = atom_type_indices[jat];
                let js = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let pos_j = structure.positions[jat];
                let vec = [
                    pos_i.x - pos_j.x - translations[[0, itr]],
                    pos_i.y - pos_j.y - translations[[1, itr]],
                    pos_i.z - pos_j.z - translations[[2, itr]],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                if r2 <= Real::EPSILON {
                    continue;
                }
                let distance = r2.sqrt();
                let rr = (distance / (self.rad[type_j] + self.rad[type_i]).max(1.0e-12))
                    .max(0.0)
                    .sqrt();

                for local_ish in 0..nsh_i {
                    let ish = is + local_ish;
                    let iao_i = basis.iao_sh[ish];
                    let se_i = shell_selfenergy
                        .map(|se| se[ish])
                        .unwrap_or_else(|| self.get_selfenergy(type_i, local_ish));
                    let idx_i = shell_cgto_indices[ish];
                    let cgto_i = basis
                        .cgtos
                        .get(idx_i)
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing CGTO for shell i: atom={iat} shell={local_ish} idx={idx_i}"
                            ))
                        })?;
                    let shpoly_i = 1.0 + self.get_shpoly(type_i, local_ish) * rr;

                    for local_jsh in 0..nsh_j {
                        let jsh = js + local_jsh;
                        let iao_j = basis.iao_sh[jsh];
                        let se_j = shell_selfenergy
                            .map(|se| se[jsh])
                            .unwrap_or_else(|| self.get_selfenergy(type_j, local_jsh));
                        let idx_j = shell_cgto_indices[jsh];
                        let cgto_j = basis
                            .cgtos
                            .get(idx_j)
                            .and_then(|shells| shells.first())
                            .ok_or_else(|| {
                                Error::InvalidInput(format!(
                                    "missing CGTO for shell j: atom={jat} shell={local_jsh} idx={idx_j}"
                                ))
                            })?;

                        let hscale = self.get_hscale(type_j, type_i, local_jsh, local_ish);
                        let shpoly_j = 1.0 + self.get_shpoly(type_j, local_jsh) * rr;
                        let hij = 0.5 * (se_i + se_j) * hscale * shpoly_i * shpoly_j;
                        if hij == 0.0 {
                            continue;
                        }

                        multipole_cgto_into(
                            cgto_j,
                            cgto_i,
                            r2,
                            &vec,
                            basis.intcut,
                            &mut multipole_workspace,
                        );
                        let s_block = &multipole_workspace.overlap;
                        let d_block = &multipole_workspace.dipole;
                        let q_block = &multipole_workspace.quadrupole;
                        let (nao_j, nao_i) = s_block.dim();

                        for mu in 0..nao_i {
                            for nu in 0..nao_j {
                                let row = iao_j + nu;
                                let col = iao_i + mu;
                                let s = s_block[[nu, mu]];
                                overlap[[row, col]] += s;
                                hamiltonian[[row, col]] += hij * s;

                                let di = [
                                    d_block[0][[nu, mu]],
                                    d_block[1][[nu, mu]],
                                    d_block[2][[nu, mu]],
                                ];
                                let qi = [
                                    q_block[0][[nu, mu]],
                                    q_block[1][[nu, mu]],
                                    q_block[2][[nu, mu]],
                                    q_block[3][[nu, mu]],
                                    q_block[4][[nu, mu]],
                                    q_block[5][[nu, mu]],
                                ];
                                for k in 0..3 {
                                    dipole[k][[row, col]] += di[k];
                                }
                                for k in 0..6 {
                                    quadrupole[k][[row, col]] += qi[k];
                                }

                                if iat != jat {
                                    let (dj, qj) = shift_operator_values(&vec, s, &di, &qi);
                                    overlap[[col, row]] += s;
                                    hamiltonian[[col, row]] += hij * s;
                                    for k in 0..3 {
                                        dipole[k][[col, row]] += dj[k];
                                    }
                                    for k in 0..6 {
                                        quadrupole[k][[col, row]] += qj[k];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Onsite terms: (i == j, T = 0), no hscale/shpoly factors.
        let vec0 = [0.0, 0.0, 0.0];
        for iat in 0..nat {
            let type_i = atom_type_indices[iat];
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let iao_i = basis.iao_sh[ish];
                let se_i = shell_selfenergy
                    .map(|se| se[ish])
                    .unwrap_or_else(|| self.get_selfenergy(type_i, local_ish));
                let idx_i = shell_cgto_indices[ish];
                let cgto_i = basis
                    .cgtos
                    .get(idx_i)
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing onsite CGTO for shell i: atom={iat} shell={local_ish} idx={idx_i}"
                        ))
                    })?;

                for local_jsh in 0..nsh_i {
                    let jsh = is + local_jsh;
                    let iao_j = basis.iao_sh[jsh];
                    let se_j = shell_selfenergy
                        .map(|se| se[jsh])
                        .unwrap_or_else(|| self.get_selfenergy(type_i, local_jsh));
                    let idx_j = shell_cgto_indices[jsh];
                    let cgto_j = basis
                        .cgtos
                        .get(idx_j)
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing onsite CGTO for shell j: atom={iat} shell={local_jsh} idx={idx_j}"
                            ))
                        })?;

                    let hij = 0.5 * (se_i + se_j);
                    if hij == 0.0 {
                        continue;
                    }

                    multipole_cgto_into(
                        cgto_j,
                        cgto_i,
                        0.0,
                        &vec0,
                        basis.intcut,
                        &mut multipole_workspace,
                    );
                    let s_block = &multipole_workspace.overlap;
                    let d_block = &multipole_workspace.dipole;
                    let q_block = &multipole_workspace.quadrupole;
                    let (nao_j, nao_i) = s_block.dim();
                    for mu in 0..nao_i {
                        for nu in 0..nao_j {
                            let row = iao_j + nu;
                            let col = iao_i + mu;
                            let s = s_block[[nu, mu]];
                            overlap[[row, col]] += s;
                            hamiltonian[[row, col]] += hij * s;
                            for k in 0..3 {
                                dipole[k][[row, col]] += d_block[k][[nu, mu]];
                            }
                            for k in 0..6 {
                                quadrupole[k][[row, col]] += q_block[k][[nu, mu]];
                            }
                        }
                    }
                }
            }
        }

        hamiltonian = (&hamiltonian + &hamiltonian.t()) * 0.5;
        Ok((
            HamiltonianIntegrals {
                overlap,
                dipole,
                quadrupole,
            },
            hamiltonian,
        ))
    }

    /// Get self-energy for shell
    pub fn get_selfenergy(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.selfenergy[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Apply coordination number shift
    pub fn apply_cn_shift(&self, element_type: usize, shell: usize, cn: Real) -> Real {
        // CN-dependent energy shift
        if element_type < self.ntyp && shell < self.mshell {
            self.kcn[[shell, element_type]] * cn
        } else {
            0.0
        }
    }

    /// Apply EN-weighted coordination number shift
    pub fn apply_cn_en_shift(&self, element_type: usize, shell: usize, cn: Real, en: Real) -> Real {
        // EN-weighted CN-dependent energy shift
        if element_type < self.ntyp && shell < self.mshell {
            self.kcn_en[[shell, element_type]] * cn * en
        } else {
            0.0
        }
    }

    /// Apply charge-dependent shift
    pub fn apply_charge_shift(&self, element_type: usize, shell: usize, q: Real) -> Real {
        // First-order charge shift: kq1 * q
        // Second-order: kq2 * q^2
        if element_type < self.ntyp && shell < self.mshell {
            self.kq1[[shell, element_type]] * q + self.kq2[[shell, element_type]] * q * q
        } else {
            0.0
        }
    }

    /// Get Hamiltonian scaling factor
    pub fn get_hscale(
        &self,
        element_i: usize,
        element_j: usize,
        shell_i: usize,
        shell_j: usize,
    ) -> Real {
        if shell_i < self.mshell
            && shell_j < self.mshell
            && element_i < self.ntyp
            && element_j < self.ntyp
        {
            self.hscale[[shell_i, shell_j, element_i, element_j]]
        } else {
            0.0
        }
    }

    /// Get shell polynomial (distance scaling)
    pub fn get_shpoly(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.shpoly[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Get reference occupation
    pub fn get_reference_occ(&self, element_type: usize, shell: usize) -> Real {
        if element_type < self.ntyp && shell < self.mshell {
            self.refocc[[shell, element_type]]
        } else {
            0.0
        }
    }

    /// Get diatomic scaling factors
    pub fn get_diatomic_scale(
        &self,
        element_i: usize,
        element_j: usize,
        bond_type: crate::xtb::spec::BondType,
    ) -> Real {
        if element_i >= self.ntyp || element_j >= self.ntyp {
            return 1.0;
        }
        match bond_type {
            crate::xtb::spec::BondType::Sigma => self.ksig[[element_i, element_j]],
            crate::xtb::spec::BondType::Pi => self.kpi[[element_i, element_j]],
            crate::xtb::spec::BondType::Delta => self.kdel[[element_i, element_j]],
        }
    }

    /// Compute Hamiltonian gradient and stress tensor
    ///
    /// This computes:
    /// - Electronic gradient: dE/dr
    /// - Electronic stress tensor: dE/depsilon
    ///
    /// Reference: tblite/src/tblite/xtb/h0.f90::get_hamiltonian_gradient
    pub fn get_hamiltonian_gradient(
        &self,
        structure: &Structure,
        context: &HamiltonianDerivativeContext,
        basis: &BasisSet,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &crate::scf::potential::Potential,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<HamiltonianGradientResult> {
        let nat = structure.natoms;
        let mut gradient = Array2::zeros((nat, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut d_edcn = Array1::zeros(nat);
        self.get_hamiltonian_gradient_into(
            structure,
            context,
            basis,
            spin_inputs,
            pot,
            shell_selfenergy,
            dsedcn,
            &mut d_edcn,
            &mut gradient,
            &mut sigma,
            workspace,
        )?;
        Ok(HamiltonianGradientResult {
            gradient,
            sigma,
            d_edcn,
        })
    }

    pub fn get_hamiltonian_gradient_into(
        &self,
        structure: &Structure,
        context: &HamiltonianDerivativeContext,
        basis: &BasisSet,
        spin_inputs: &HamiltonianSpinInputs<'_>,
        pot: &crate::scf::potential::Potential,
        shell_selfenergy: &[Real],
        dsedcn: &[Real],
        d_edcn: &mut Array1<Real>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
        workspace: &mut HamiltonianGradientWorkspace,
    ) -> Result<()> {
        let nat = structure.natoms;
        if gradient.dim() != (nat, 3) {
            return Err(Error::InvalidInput(format!(
                "gradient buffer has shape {:?}, expected ({nat}, 3)",
                gradient.dim()
            )));
        }
        if sigma.dim() != (3, 3) {
            return Err(Error::InvalidInput(format!(
                "sigma buffer has shape {:?}, expected (3, 3)",
                sigma.dim()
            )));
        }
        if d_edcn.len() != nat {
            return Err(Error::InvalidInput(format!(
                "d_edcn buffer has length {}, expected {nat}",
                d_edcn.len()
            )));
        }
        d_edcn.fill(0.0);
        let nspin = spin_inputs.nspin_channels();
        let mut timing = H0GradientTimingSummary::from_env();
        let total_started = timing.as_ref().map(|_| Instant::now());
        if pot.nspin == 0 {
            return Err(Error::InvalidInput(
                "missing potential channels for Hamiltonian gradient".to_string(),
            ));
        }

        if shell_selfenergy.len() != basis.nsh || dsedcn.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "shell derivative inputs do not match basis shells: selfenergy={} dsedcn={} nsh={}",
                shell_selfenergy.len(),
                dsedcn.len(),
                basis.nsh
            )));
        }

        let prep_started = timing.as_ref().map(|_| Instant::now());
        prepare_atom_type_indices(structure, self, &mut workspace.atom_type_indices)?;
        prepare_shell_cgto_indices(basis, &mut workspace.shell_cgto_indices)?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), prep_started) {
            stats.preparation_time += started.elapsed();
        }

        for iat in 0..nat {
            let type_i = workspace.atom_type_indices[iat];
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            let pos_i = structure.positions[iat];
            let start = context.adjacency.inl()[iat];
            let end = context.adjacency.inl()[iat + 1];

            for idx in start..end {
                let jat = context.adjacency.nlat()[idx];
                let itr = context.adjacency.nltr()[idx];
                if iat == jat {
                    continue;
                }
                let type_j = workspace.atom_type_indices[jat];
                let js = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let pos_j = structure.positions[jat];
                let vec = [
                    pos_i.x - pos_j.x - context.translations[[0, itr]],
                    pos_i.y - pos_j.y - context.translations[[1, itr]],
                    pos_i.z - pos_j.z - context.translations[[2, itr]],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                if r2 <= Real::EPSILON {
                    continue;
                }

                let rr = ((r2.sqrt()) / (self.rad[type_j] + self.rad[type_i]).max(1.0e-12)).sqrt();

                for local_ish in 0..nsh_i {
                    let ish = is + local_ish;
                    let ii = basis.iao_sh[ish];
                    let nao_i = basis.nao_sh[ish];
                    let cgto_i = basis
                        .cgtos
                        .get(workspace.shell_cgto_indices[ish])
                        .and_then(|shells| shells.first())
                        .expect("validated shell-to-CGTO mapping for shell i");
                    let shpolyi = 1.0 + self.get_shpoly(type_i, local_ish) * rr;

                    for local_jsh in 0..nsh_j {
                        let jsh = js + local_jsh;
                        let jj = basis.iao_sh[jsh];
                        let nao_j = basis.nao_sh[jsh];
                        let cgto_j = basis
                            .cgtos
                            .get(workspace.shell_cgto_indices[jsh])
                            .and_then(|shells| shells.first())
                            .expect("validated shell-to-CGTO mapping for shell j");

                        if let Some(stats) = timing.as_mut() {
                            stats.shell_pairs += 1;
                        }
                        let kernel_started = timing.as_ref().map(|_| Instant::now());
                        multipole_grad_cgto_h0_into(
                            cgto_j,
                            cgto_i,
                            r2,
                            &vec,
                            basis.intcut,
                            &mut workspace.multipole_grad,
                        );
                        if let (Some(stats), Some(started)) = (timing.as_mut(), kernel_started) {
                            stats.kernel_calls += 1;
                            stats.kernel_time += started.elapsed();
                        }
                        let stmp = &workspace.multipole_grad.stmp;
                        let dstmp = &workspace.multipole_grad.dstmp;
                        let ddtmpi = &workspace.multipole_grad.ddtmpi;
                        let ddtmpj = &workspace.multipole_grad.ddtmpj;
                        let dqtmpi = &workspace.multipole_grad.dqtmpi;
                        let dqtmpj = &workspace.multipole_grad.dqtmpj;

                        let shpolyj = 1.0 + self.get_shpoly(type_j, local_jsh) * rr;
                        let shpoly = shpolyi * shpolyj;
                        let dshpoly = (shpolyi * self.get_shpoly(type_j, local_jsh)
                            + shpolyj * self.get_shpoly(type_i, local_ish))
                            * 0.5
                            * rr
                            / r2;
                        let dsv_scale = if shpoly.abs() > 1.0e-16 {
                            dshpoly / shpoly
                        } else {
                            0.0
                        };
                        let dsv = [dsv_scale * vec[0], dsv_scale * vec[1], dsv_scale * vec[2]];

                        let hscale = self.get_hscale(type_j, type_i, local_jsh, local_ish);
                        let hs = hscale * shpoly;
                        let hij = 0.5 * (shell_selfenergy[ish] + shell_selfenergy[jsh]) * hs;
                        let dhdcni = dsedcn[ish] * hs;
                        let dhdcnj = dsedcn[jsh] * hs;

                        let mut d_g = [0.0; 3];
                        let mut dcni = 0.0;
                        let mut dcnj = 0.0;
                        let contraction_started = timing.as_ref().map(|_| Instant::now());

                        for iao in 0..nao_i {
                            for jao in 0..nao_j {
                                let row = jj + jao;
                                let col = ii + iao;

                                for spin in 0..nspin.min(pot.nspin) {
                                    let pij = if spin == 0 {
                                        spin_inputs.charge_density[[row, col]]
                                    } else {
                                        spin_inputs.magnet_density.expect(
                                            "magnet density requested for unrestricted inputs",
                                        )[[row, col]]
                                    };
                                    let sval = -pij * (pot.vao[[row, spin]] + pot.vao[[col, spin]]);
                                    for dir in 0..3 {
                                        d_g[dir] += sval * dstmp[dir][[jao, iao]];
                                    }
                                }

                                let pij = spin_inputs.charge_density[[row, col]];
                                let hpij = pij * hij;
                                let sval = 2.0 * hpij - 2.0 * spin_inputs.charge_xmat[[row, col]];

                                for dir in 0..3 {
                                    let mut dd_i = 0.0;
                                    let mut dd_j = 0.0;
                                    for comp in 0..3 {
                                        dd_i +=
                                            ddtmpi[dir][comp][[jao, iao]] * pot.vdp[[comp, iat, 0]];
                                        dd_j +=
                                            ddtmpj[dir][comp][[jao, iao]] * pot.vdp[[comp, jat, 0]];
                                    }
                                    let mut dq_i = 0.0;
                                    let mut dq_j = 0.0;
                                    for comp in 0..6 {
                                        dq_i +=
                                            dqtmpi[dir][comp][[jao, iao]] * pot.vqp[[comp, iat, 0]];
                                        dq_j +=
                                            dqtmpj[dir][comp][[jao, iao]] * pot.vqp[[comp, jat, 0]];
                                    }
                                    d_g[dir] += sval * dstmp[dir][[jao, iao]]
                                        + 2.0 * hpij * stmp[[jao, iao]] * dsv[dir]
                                        - pij * dd_i
                                        - pij * dd_j
                                        - pij * dq_i
                                        - pij * dq_j;
                                }

                                dcni += dhdcni * pij * stmp[[jao, iao]];
                                dcnj += dhdcnj * pij * stmp[[jao, iao]];
                            }
                        }
                        if let (Some(stats), Some(started)) = (timing.as_mut(), contraction_started)
                        {
                            stats.contraction_time += started.elapsed();
                        }

                        d_edcn[iat] += dcni;
                        d_edcn[jat] += dcnj;
                        for dir in 0..3 {
                            gradient[[iat, dir]] += d_g[dir];
                            gradient[[jat, dir]] -= d_g[dir];
                        }
                        for row in 0..3 {
                            for col in 0..3 {
                                sigma[[row, col]] +=
                                    0.5 * (vec[row] * d_g[col] + d_g[row] * vec[col]);
                            }
                        }
                    }
                }
            }
        }

        for iat in 0..nat {
            let is = basis.ish_at[iat];
            for local_ish in 0..basis.nsh_at[iat] {
                let ish = is + local_ish;
                let ii = basis.iao_sh[ish];
                let mut dcni = 0.0;
                for iao in 0..basis.nao_sh[ish] {
                    dcni += dsedcn[ish] * spin_inputs.charge_density[[ii + iao, ii + iao]];
                }
                d_edcn[iat] += dcni;
            }
        }

        if let (Some(stats), Some(started)) = (timing.as_mut(), total_started) {
            stats.total_time = started.elapsed();
            stats.emit();
        }

        Ok(())
    }
}

/// Spin-resolved density/X-matrix views for Hamiltonian derivatives.
#[derive(Debug, Clone, Copy)]
pub struct HamiltonianSpinInputs<'a> {
    pub charge_density: &'a Array2<Real>,
    pub magnet_density: Option<&'a Array2<Real>>,
    pub charge_xmat: &'a Array2<Real>,
}

impl<'a> HamiltonianSpinInputs<'a> {
    pub fn restricted(density: &'a Array2<Real>, xmat: &'a Array2<Real>) -> Self {
        Self {
            charge_density: density,
            magnet_density: None,
            charge_xmat: xmat,
        }
    }

    pub fn unrestricted(
        charge_density: &'a Array2<Real>,
        magnet_density: &'a Array2<Real>,
        charge_xmat: &'a Array2<Real>,
    ) -> Self {
        Self {
            charge_density,
            magnet_density: Some(magnet_density),
            charge_xmat,
        }
    }

    #[inline]
    pub(crate) fn nspin_channels(&self) -> usize {
        if self.magnet_density.is_some() {
            2
        } else {
            1
        }
    }
}

/// Reusable scratch for Hamiltonian-gradient kernel and loop metadata.
#[derive(Debug, Clone, Default)]
pub struct HamiltonianGradientWorkspace {
    pub multipole_grad: MultipoleGradH0Workspace,
    atom_type_indices: Vec<usize>,
    shell_cgto_indices: Vec<usize>,
}

#[derive(Debug, Default, Clone)]
struct H0GradientTimingSummary {
    total_time: Duration,
    preparation_time: Duration,
    kernel_time: Duration,
    contraction_time: Duration,
    shell_pairs: usize,
    kernel_calls: usize,
}

impl H0GradientTimingSummary {
    fn from_env() -> Option<Self> {
        std::env::var_os("CTB_DEBUG_H0_TIMING").map(|_| Self::default())
    }

    fn emit(&self) {
        eprintln!(
            "DBG_H0_TIMING total_ms={:.3} shell_pairs={} kernel_calls={}",
            1_000.0 * self.total_time.as_secs_f64(),
            self.shell_pairs,
            self.kernel_calls
        );
        eprintln!(
            "DBG_H0_BUCKET name=prepare total_ms={:.3}",
            1_000.0 * self.preparation_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_BUCKET name=kernel total_ms={:.3}",
            1_000.0 * self.kernel_time.as_secs_f64()
        );
        eprintln!(
            "DBG_H0_BUCKET name=contraction total_ms={:.3}",
            1_000.0 * self.contraction_time.as_secs_f64()
        );
    }
}

fn prepare_atom_type_indices(
    structure: &Structure,
    h0: &CoreHamiltonian,
    out: &mut Vec<usize>,
) -> Result<()> {
    out.clear();
    out.reserve(structure.natoms);
    for iat in 0..structure.natoms {
        let elem = structure.elements[iat];
        let Some(type_idx) = h0.element_map.iter().position(|&e| e == elem) else {
            return Err(Error::InvalidInput(format!(
                "missing element mapping for atom {iat} ({elem:?}) in Hamiltonian gradient"
            )));
        };
        out.push(type_idx);
    }
    Ok(())
}

fn prepare_shell_cgto_indices(basis: &BasisSet, out: &mut Vec<usize>) -> Result<()> {
    out.resize(basis.nsh, usize::MAX);
    let ntyp_basis = basis.nsh_id.len().max(1);

    for iat in 0..basis.nsh_at.len() {
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let sh_type = basis.sh2type[ish];
            let idx = local_ish * ntyp_basis + sh_type;
            let Some(cgto_vec) = basis.cgtos.get(idx) else {
                return Err(Error::InvalidInput(format!(
                    "missing CGTO index for shell {ish}: local_shell={local_ish} shell_type={sh_type} idx={idx}"
                )));
            };
            if cgto_vec.is_empty() {
                return Err(Error::InvalidInput(format!(
                    "empty CGTO vector for shell {ish}: local_shell={local_ish} shell_type={sh_type} idx={idx}"
                )));
            }
            out[ish] = idx;
        }
    }
    if let Some((ish, _)) = out.iter().enumerate().find(|(_, idx)| **idx == usize::MAX) {
        return Err(Error::InvalidInput(format!(
            "incomplete shell-to-CGTO map: shell {ish} was not assigned"
        )));
    }
    Ok(())
}

/// Result from Hamiltonian gradient calculation
#[derive(Debug, Clone)]
pub struct HamiltonianGradientResult {
    /// Electronic gradient [natoms, 3]
    pub gradient: Array2<Real>,
    /// Electronic stress tensor [3, 3]
    pub sigma: Array2<Real>,
    /// Derivative of the electronic energy with respect to coordination number [natoms]
    pub d_edcn: Array1<Real>,
}

/// Driver-owned periodic traversal objects for the H0 derivative path.
#[derive(Debug, Clone)]
pub struct HamiltonianDerivativeContext {
    /// Cartesian lattice translation vectors [3, ntrans].
    pub translations: Array2<Real>,
    /// Reduced CSR adjacency map referencing `translations`.
    pub adjacency: AdjacencyList,
}

pub(crate) fn build_hamiltonian_derivative_context(
    structure: &Structure,
    basis: &BasisSet,
    accuracy: Real,
) -> Result<HamiltonianDerivativeContext> {
    let cutoff = basis.realspace_cutoff(Some(accuracy));
    build_hamiltonian_derivative_context_with_cutoff(structure, cutoff)
}

pub(crate) fn build_hamiltonian_derivative_context_with_cutoff(
    structure: &Structure,
    cutoff: Real,
) -> Result<HamiltonianDerivativeContext> {
    let translations = if let Some(ref lattice) = structure.lattice {
        let periodic = periodic_flags(structure.periodic);
        let mut lattice_arr = Array2::zeros((3, 3));
        for row in 0..3 {
            for col in 0..3 {
                lattice_arr[[row, col]] = lattice.vectors[(row, col)];
            }
        }
        get_lattice_points_cutoff(&periodic, lattice_arr.view(), cutoff)?
    } else {
        let mut trans = Array2::zeros((3, 1));
        trans[[0, 0]] = 0.0;
        trans[[1, 0]] = 0.0;
        trans[[2, 0]] = 0.0;
        trans
    };

    let adjacency = AdjacencyList::from_structure_with_cartesian_translations(
        structure,
        &translations,
        cutoff,
        false,
    );

    Ok(HamiltonianDerivativeContext {
        translations,
        adjacency,
    })
}

fn shift_operator_values(
    vec: &[Real; 3],
    s: Real,
    di: &[Real; 3],
    qi: &[Real; 6],
) -> ([Real; 3], [Real; 6]) {
    let dj = [di[0] + vec[0] * s, di[1] + vec[1] * s, di[2] + vec[2] * s];

    let qxx = 2.0 * vec[0] * di[0] + vec[0] * vec[0] * s;
    let qyy = 2.0 * vec[1] * di[1] + vec[1] * vec[1] * s;
    let qzz = 2.0 * vec[2] * di[2] + vec[2] * vec[2] * s;
    let qxy = vec[0] * di[1] + vec[1] * di[0] + vec[0] * vec[1] * s;
    let qxz = vec[0] * di[2] + vec[2] * di[0] + vec[0] * vec[2] * s;
    let qyz = vec[1] * di[2] + vec[2] * di[1] + vec[1] * vec[2] * s;
    let tr = 0.5 * (qxx + qyy + qzz);

    // Internal order: [xx, xy, xz, yy, yz, zz].
    let qj = [
        qi[0] + 1.5 * qxx - tr,
        qi[1] + 1.5 * qxy,
        qi[2] + 1.5 * qxz,
        qi[3] + 1.5 * qyy - tr,
        qi[4] + 1.5 * qyz,
        qi[5] + 1.5 * qzz - tr,
    ];

    (dj, qj)
}

/// Get unique elements from structure
fn get_unique_elements(structure: &Structure) -> Vec<mctc::io::Element> {
    let mut unique = Vec::new();
    for &element in &structure.elements {
        if !unique.contains(&element) {
            unique.push(element);
        }
    }
    unique
}

fn periodic_flags(periodic: PeriodicBoundary) -> [bool; 3] {
    match periodic {
        PeriodicBoundary::None => [false, false, false],
        PeriodicBoundary::Chain => [true, false, false],
        PeriodicBoundary::Slab => [true, true, false],
        PeriodicBoundary::Bulk => [true, true, true],
    }
}

fn lattice_translations_for_cutoff(structure: &Structure, cutoff: Real) -> Result<Vec<[Real; 3]>> {
    let Some(lattice) = structure.lattice.as_ref() else {
        return Ok(vec![[0.0, 0.0, 0.0]]);
    };

    let periodic = periodic_flags(structure.periodic);
    if !periodic.iter().any(|&p| p) {
        return Ok(vec![[0.0, 0.0, 0.0]]);
    }

    let lat = Array2::from_shape_vec(
        (3, 3),
        vec![
            lattice.vectors[(0, 0)],
            lattice.vectors[(0, 1)],
            lattice.vectors[(0, 2)],
            lattice.vectors[(1, 0)],
            lattice.vectors[(1, 1)],
            lattice.vectors[(1, 2)],
            lattice.vectors[(2, 0)],
            lattice.vectors[(2, 1)],
            lattice.vectors[(2, 2)],
        ],
    )
    .map_err(|e| {
        Error::InvalidInput(format!("invalid lattice shape for translation setup: {e}"))
    })?;

    let trans = get_lattice_points_cutoff(&periodic, lat.view(), cutoff)?;
    let mut out = Vec::with_capacity(trans.ncols());
    for i in 0..trans.ncols() {
        out.push([trans[[0, i]], trans[[1, i]], trans[[2, i]]]);
    }
    Ok(out)
}

impl HamiltonianSpec for CoreHamiltonian {
    fn get_selfenergy(&self, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        self.get_selfenergy(element_type, shell) as f64
    }

    fn get_cnshift(&self, cn: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        self.apply_cn_shift(element_type, shell, cn as Real) as f64
    }

    fn get_cnenshift(&self, cn: f64, en: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        self.apply_cn_en_shift(element_type, shell, cn as Real, en as Real) as f64
    }

    fn get_q1shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        if element_type < self.ntyp && shell < self.mshell {
            self.kq1[[shell, element_type]] as f64 * q
        } else {
            0.0
        }
    }

    fn get_q2shift(&self, q: f64, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        if element_type < self.ntyp && shell < self.mshell {
            self.kq2[[shell, element_type]] as f64 * q * q
        } else {
            0.0
        }
    }

    fn get_hscale(
        &self,
        element_i: Element,
        element_j: Element,
        shell_i: usize,
        shell_j: usize,
    ) -> f64 {
        let type_i = self
            .element_map
            .iter()
            .position(|&e| e == element_i)
            .unwrap_or(0);
        let type_j = self
            .element_map
            .iter()
            .position(|&e| e == element_j)
            .unwrap_or(0);
        self.get_hscale(type_i, type_j, shell_i, shell_j) as f64
    }

    fn get_shpoly(&self, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        self.get_shpoly(element_type, shell) as f64
    }

    fn get_reference_occ(&self, element: Element, shell: usize) -> f64 {
        let element_type = self
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        self.get_reference_occ(element_type, shell) as f64
    }

    fn get_diat_scale(&self, element_i: Element, element_j: Element, bond_type: BondType) -> f64 {
        let type_i = self
            .element_map
            .iter()
            .position(|&e| e == element_i)
            .unwrap_or(0);
        let type_j = self
            .element_map
            .iter()
            .position(|&e| e == element_j)
            .unwrap_or(0);
        self.get_diatomic_scale(type_i, type_j, bond_type) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::iterator::build_integral_bundle_for_structure;
    use crate::scf::potential::Potential;
    use crate::xtb::gfn2::Gfn2Parameters;
    use mctc::data::atomic_radius;
    use mctc::io::{read_structure, CoordinateUnit, Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    use ndarray::Array2;

    #[test]
    fn test_hamiltonian_creation() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        assert_eq!(h0.element_map.len(), 1);
        assert_eq!(h0.element_map[0], Element::Hydrogen);
        assert_eq!(h0.selfenergy.nrows(), 1);
    }

    #[test]
    fn test_gfn2_rad_matches_atomic_radius_table() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        for (type_idx, element) in h0.element_map.iter().enumerate() {
            let z = element.atomic_number() as usize;
            assert!((h0.rad[type_idx] - atomic_radius(z)).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_gfn2_shell_parameter_mapping_uses_angular_momentum() {
        // Mn has local shell order (d, s, p), i.e. l=(2,0,1).
        let structure =
            Structure::new(vec![Element::Manganese], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let params = Gfn2Parameters::default();
        let z = Element::Manganese.atomic_number() as usize;
        let type_idx = h0
            .element_map
            .iter()
            .position(|&e| e == Element::Manganese)
            .unwrap();
        let nsh = basis.nsh_id[type_idx];
        let ntyp = basis.nsh_id.len();

        for shell in 0..nsh {
            let idx = shell * ntyp + type_idx;
            let l = basis.cgtos[idx][0].angular;
            assert!((h0.kcn[[shell, type_idx]] - params.kcn[z][l]).abs() < 1.0e-12);
            assert!((h0.shpoly[[shell, type_idx]] - params.shpoly[z][l]).abs() < 1.0e-12);
            assert!((h0.refocc[[shell, type_idx]] - params.refocc[z][l]).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_selfenergy() {
        let mut h0 =
            CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
        h0.selfenergy[[0, 0]] = -10.0;
        h0.element_map = vec![Element::Hydrogen];
        let h0: &dyn HamiltonianSpec = &h0;
        assert_eq!(h0.get_selfenergy(Element::Hydrogen, 0), -10.0);
    }

    #[test]
    fn test_cn_shift() {
        let mut h0 =
            CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
        h0.kcn[[0, 0]] = 2.5;
        h0.element_map = vec![Element::Hydrogen];
        let h0: &dyn HamiltonianSpec = &h0;
        assert_eq!(h0.get_cnshift(4.0, Element::Hydrogen, 0), 10.0);
    }

    #[test]
    fn test_charge_shift() {
        let mut h0 =
            CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
        h0.kq1[[0, 0]] = 1.0;
        h0.kq2[[0, 0]] = 0.5;
        h0.element_map = vec![Element::Hydrogen];
        let h0: &dyn HamiltonianSpec = &h0;
        assert_eq!(h0.get_q1shift(2.0, Element::Hydrogen, 0), 2.0);
        assert_eq!(h0.get_q2shift(2.0, Element::Hydrogen, 0), 2.0);
    }

    #[test]
    fn test_unique_elements_preserves_first_seen_order() {
        let structure = Structure::new(
            vec![
                Element::Oxygen,
                Element::Hydrogen,
                Element::Oxygen,
                Element::Carbon,
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.8, 0.0, 0.0),
                Point3::new(-0.8, 0.0, 0.0),
                Point3::new(0.0, 1.2, 0.0),
            ],
        )
        .unwrap();

        let unique = get_unique_elements(&structure);
        assert_eq!(
            unique,
            vec![Element::Oxygen, Element::Hydrogen, Element::Carbon]
        );
    }

    #[test]
    fn test_selfenergy_batch_with_derivatives() {
        let mut h0 =
            CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
        h0.element_map = vec![Element::Hydrogen];
        h0.selfenergy[[0, 0]] = -0.5;
        h0.kcn[[0, 0]] = 0.2;
        h0.kcn_en[[0, 0]] = 0.3;
        h0.kq1[[0, 0]] = 0.4;
        h0.kq2[[0, 0]] = 0.5;

        let mut dsedcn = vec![0.0];
        let mut dsedq = vec![0.0];
        let values = h0.get_selfenergy_batch(
            &[Element::Hydrogen],
            &[0],
            Some(&[2.0]),
            Some(&[1.5]),
            Some(&[0.1]),
            Some(&mut dsedcn),
            Some(&mut dsedq),
        );

        let expected = -0.5 - 0.2 * 2.0 - 0.3 * 2.0 * 1.5 - 0.4 * 0.1 - 0.5 * 0.1 * 0.1;
        assert!((values[0] - expected).abs() < 1e-12);
        assert!((dsedcn[0] - (-0.2 - 0.3 * 1.5)).abs() < 1e-12);
        assert!((dsedq[0] - (-0.4 - 2.0 * 0.5 * 0.1)).abs() < 1e-12);
    }

    #[test]
    fn test_assemble_hamiltonian_applies_selfenergy_and_distance_scaling() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();

        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.selfenergy[[0, 0]] = 1.25;
        h0.hscale[[0, 0, 0, 0]] = 1.8;
        h0.shpoly[[0, 0]] = 0.4;
        // Set radii for the test (Array1 type)
        h0.rad = Array1::from_elem(h0.ntyp, 1.0);

        let mut overlap = Array2::eye(nao);
        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");
        overlap[[ao0, ao1]] = 0.2;
        overlap[[ao1, ao0]] = 0.2;

        let zeros = Array2::zeros((nao, nao));
        let assembly = h0
            .assemble_hamiltonian(
                None,
                HamiltonianIntegrals {
                    overlap: overlap.clone(),
                    dipole: [zeros.clone(), zeros.clone(), zeros.clone()],
                    quadrupole: [
                        zeros.clone(),
                        zeros.clone(),
                        zeros.clone(),
                        zeros.clone(),
                        zeros.clone(),
                        zeros.clone(),
                    ],
                },
                &structure,
                &basis,
            )
            .unwrap();

        let onsite_overlap_0 = overlap_cgto(
            basis.cgtos[0].first().unwrap(),
            basis.cgtos[0].first().unwrap(),
            0.0,
            &[0.0, 0.0, 0.0],
            basis.intcut,
        )[[0, 0]];
        let onsite_overlap_1 = overlap_cgto(
            basis.cgtos[0].first().unwrap(),
            basis.cgtos[0].first().unwrap(),
            0.0,
            &[0.0, 0.0, 0.0],
            basis.intcut,
        )[[0, 0]];
        assert!((assembly.hamiltonian[[ao0, ao0]] - 1.25 * onsite_overlap_0).abs() < 1e-12);
        assert!((assembly.hamiltonian[[ao1, ao1]] - 1.25 * onsite_overlap_1).abs() < 1e-12);

        // Fortran-accurate shell coupling:
        // rr = sqrt(r / (rad_i + rad_j)) = sqrt(2.0 / (1.0 + 1.0)) = 1.0
        // shpoly = (1 + 0.4*1)^2 = 1.96
        // hij = 0.5*(se_i+se_j) * hscale * shpoly = 1.25 * 1.8 * 1.96 = 4.41
        let distance = (structure.positions[0] - structure.positions[1]).norm();
        let rr = (distance / (1.0 + 1.0)).sqrt(); // rad_i = 1.0, rad_j = 1.0
        let shpoly_i = 0.4;
        let shpoly_j = 0.4;
        let shpoly = (1.0 + shpoly_i * rr) * (1.0 + shpoly_j * rr);
        let expected_hij = 0.5 * (1.25 + 1.25) * 1.8 * shpoly;
        let offdiag_overlap = overlap_cgto(
            basis.cgtos[0].first().unwrap(),
            basis.cgtos[0].first().unwrap(),
            distance * distance,
            &[distance, 0.0, 0.0],
            basis.intcut,
        )[[0, 0]];
        let expected_offdiag = expected_hij * offdiag_overlap;
        assert!((assembly.hamiltonian[[ao0, ao1]] - expected_offdiag).abs() < 1e-12);
        assert!((assembly.hamiltonian[[ao1, ao0]] - expected_offdiag).abs() < 1e-12);
    }

    #[test]
    fn test_hamiltonian_derivative_context_preserves_column_lattice_vectors() {
        let structure = Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)])
            .unwrap()
            .with_lattice(
                Lattice::new(Matrix3::new(2.0, 0.5, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0)),
                PeriodicBoundary::Bulk,
            );

        let ctx = build_hamiltonian_derivative_context_with_cutoff(&structure, 2.2).unwrap();
        let mut has_pos_a = false;
        let mut has_neg_a = false;
        let mut has_wrong_a = false;
        for itr in 0..ctx.translations.ncols() {
            let tx = ctx.translations[[0, itr]];
            let ty = ctx.translations[[1, itr]];
            let tz = ctx.translations[[2, itr]];
            has_pos_a |= (tx - 2.0).abs() < 1.0e-12 && ty.abs() < 1.0e-12 && tz.abs() < 1.0e-12;
            has_neg_a |= (tx + 2.0).abs() < 1.0e-12 && ty.abs() < 1.0e-12 && tz.abs() < 1.0e-12;
            has_wrong_a |=
                (tx - 2.0).abs() < 1.0e-12 && (ty - 0.5).abs() < 1.0e-12 && tz.abs() < 1.0e-12;
        }
        assert!(has_pos_a);
        assert!(has_neg_a);
        assert!(!has_wrong_a);
    }

    #[test]
    fn test_hamiltonian_gradient_into_matches_wrapper() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let context = build_hamiltonian_derivative_context_with_cutoff(
            &structure,
            basis.realspace_cutoff(None),
        )
        .unwrap();
        let mut density = Array2::zeros((basis.nao, basis.nao));
        let mut xmat = Array2::zeros((basis.nao, basis.nao));
        density[[0, 0]] = 1.0;
        density[[0, 1]] = 0.25;
        density[[1, 0]] = 0.25;
        xmat[[0, 0]] = 0.5;
        let spin_inputs = HamiltonianSpinInputs::restricted(&density, &xmat);
        let potential = Potential::new(&structure, &basis, 1, false);
        let shell_selfenergy = vec![0.0; basis.nsh];
        let dsedcn = vec![0.0; basis.nsh];

        let mut wrapper_workspace = HamiltonianGradientWorkspace::default();
        let wrapper = h0
            .get_hamiltonian_gradient(
                &structure,
                &context,
                &basis,
                &spin_inputs,
                &potential,
                &shell_selfenergy,
                &dsedcn,
                &mut wrapper_workspace,
            )
            .unwrap();

        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut d_edcn = Array1::zeros(structure.natoms);
        let mut into_workspace = HamiltonianGradientWorkspace::default();
        h0.get_hamiltonian_gradient_into(
            &structure,
            &context,
            &basis,
            &spin_inputs,
            &potential,
            &shell_selfenergy,
            &dsedcn,
            &mut d_edcn,
            &mut gradient,
            &mut sigma,
            &mut into_workspace,
        )
        .unwrap();

        assert_eq!(gradient, wrapper.gradient);
        assert_eq!(sigma, wrapper.sigma);
        assert_eq!(d_edcn, wrapper.d_edcn);
    }

    #[test]
    fn test_fused_geometry_builder_matches_legacy_nonperiodic_path() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let legacy_integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let legacy_h0 = h0
            .assemble_hamiltonian_with_shell_selfenergy_ref(
                None,
                &legacy_integrals,
                &structure,
                &basis,
                None,
            )
            .unwrap()
            .hamiltonian;

        let (fused_integrals, fused_h0) = h0
            .build_integrals_and_hamiltonian_fused(&structure, &basis, None)
            .unwrap();

        let max_abs_diff = |a: &Array2<Real>, b: &Array2<Real>| -> Real {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, Real::max)
        };

        assert!(max_abs_diff(&legacy_integrals.overlap, &fused_integrals.overlap) < 1.0e-10);
        for k in 0..3 {
            assert!(
                max_abs_diff(&legacy_integrals.dipole[k], &fused_integrals.dipole[k]) < 1.0e-10
            );
        }
        for k in 0..6 {
            assert!(
                max_abs_diff(
                    &legacy_integrals.quadrupole[k],
                    &fused_integrals.quadrupole[k]
                ) < 1.0e-10
            );
        }
        assert!(max_abs_diff(&legacy_h0, &fused_h0) < 1.0e-10);
    }

    #[test]
    fn test_fused_geometry_builder_matches_legacy_tio2_periodic_path() {
        let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let legacy_integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let legacy_h0 = h0
            .assemble_hamiltonian_with_shell_selfenergy_ref(
                None,
                &legacy_integrals,
                &structure,
                &basis,
                None,
            )
            .unwrap()
            .hamiltonian;

        let (fused_integrals, fused_h0) = h0
            .build_integrals_and_hamiltonian_fused(&structure, &basis, None)
            .unwrap();

        let max_abs_diff = |a: &Array2<Real>, b: &Array2<Real>| -> Real {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, Real::max)
        };

        let overlap_diff = max_abs_diff(&legacy_integrals.overlap, &fused_integrals.overlap);
        let h0_diff = max_abs_diff(&legacy_h0, &fused_h0);
        eprintln!("TiO2 periodic fused diff overlap={overlap_diff:.16e} h0={h0_diff:.16e}");
        assert!(overlap_diff < 1.0e-10);
        for k in 0..3 {
            let diff = max_abs_diff(&legacy_integrals.dipole[k], &fused_integrals.dipole[k]);
            eprintln!("TiO2 periodic fused dipole[{k}] diff={diff:.16e}");
            assert!(diff < 1.0e-10);
        }
        for k in 0..6 {
            let diff = max_abs_diff(
                &legacy_integrals.quadrupole[k],
                &fused_integrals.quadrupole[k],
            );
            eprintln!("TiO2 periodic fused quadrupole[{k}] diff={diff:.16e}");
            assert!(diff < 1.0e-10);
        }
        assert!(h0_diff < 1.0e-10);
    }
}

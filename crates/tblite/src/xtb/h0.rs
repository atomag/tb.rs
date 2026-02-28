//! Core Hamiltonian (H0) implementation
//!
//! Reference: tblite/src/tblite/xtb/h0.f90
//!
//! This module implements the tight-binding Hamiltonian parameters
//! and construction for GFN methods.

use crate::basis::BasisSet;
use crate::xtb::gfn2::Gfn2Parameters;
use crate::xtb::spec::{BondType, HamiltonianSpec};
use mctc::env::{Error, Real, Result};
use mctc::io::{Element, Structure};
use ndarray::{Array1, Array2, Array4};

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
    /// Integrals used for the assembly.
    pub integrals: HamiltonianIntegrals,
}

/// Core Hamiltonian containing TB parameters
///
/// Reference: tblite/src/tblite/xtb/h0.f90 (tb_hamiltonian type)
#[derive(Debug, Clone)]
pub struct CoreHamiltonian {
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
        let mut kcn_en = Array2::zeros((mshell, ntyp));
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
        let mut kcn_en = Array2::zeros((mshell, ntyp));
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
        let mut kcn_en = Array2::zeros((mshell, ntyp));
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
                value += self.kcn[[sh, et]] * cn_i;
                d_cn += self.kcn[[sh, et]];

                if let Some(en_vals) = en {
                    let en_i = en_vals[i];
                    value += self.kcn_en[[sh, et]] * cn_i * en_i;
                    d_cn += self.kcn_en[[sh, et]] * en_i;
                }
            }

            if let Some(q_vals) = q {
                let q_i = q_vals[i];
                value += self.kq1[[sh, et]] * q_i + self.kq2[[sh, et]] * q_i * q_i;
                d_q += self.kq1[[sh, et]] + 2.0 * self.kq2[[sh, et]] * q_i;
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

        // Diagonal shell self-energies.
        for iat in 0..structure.natoms {
            let element_i = structure.elements[iat];
            let type_i = self
                .element_map
                .iter()
                .position(|&e| e == element_i)
                .unwrap_or(0);
            let is = basis.ish_at[iat];
            let nsh = basis.nsh_at[iat];
            for local_ish in 0..nsh {
                let ish = is + local_ish;
                let iao = basis.iao_sh[ish];
                let nao_sh = basis.nao_sh[ish];
                let shift = self.get_selfenergy(type_i, local_ish);
                if shift == 0.0 {
                    continue;
                }
                for mu in iao..(iao + nao_sh) {
                    hamiltonian[[mu, mu]] += shift;
                }
            }
        }

        // Off-diagonal shell couplings from overlap, hscale and shell-distance scaling.
        for iat in 0..structure.natoms {
            let element_i = structure.elements[iat];
            let type_i = self
                .element_map
                .iter()
                .position(|&e| e == element_i)
                .unwrap_or(0);
            let is = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];

            for jat in (iat + 1)..structure.natoms {
                let element_j = structure.elements[jat];
                let type_j = self
                    .element_map
                    .iter()
                    .position(|&e| e == element_j)
                    .unwrap_or(0);
                let js = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];

                let rij = structure.positions[iat] - structure.positions[jat];
                let distance = rij.norm();

                for local_ish in 0..nsh_i {
                    let ish = is + local_ish;
                    let iao_i = basis.iao_sh[ish];
                    let nao_i = basis.nao_sh[ish];

                    for local_jsh in 0..nsh_j {
                        let jsh = js + local_jsh;
                        let iao_j = basis.iao_sh[jsh];
                        let nao_j = basis.nao_sh[jsh];

                        let hscale = self.get_hscale(type_i, type_j, local_ish, local_jsh);
                        let shpoly_i = self.get_shpoly(type_i, local_ish);
                        let shpoly_j = self.get_shpoly(type_j, local_jsh);
                        let distance_scale = 1.0 + 0.5 * (shpoly_i + shpoly_j) * distance;
                        let scale = hscale * distance_scale;

                        for mu in 0..nao_i {
                            for nu in 0..nao_j {
                                let a = iao_i + mu;
                                let b = iao_j + nu;
                                let hij = scale * integrals.overlap[[a, b]];
                                hamiltonian[[a, b]] = hij;
                                hamiltonian[[b, a]] = hij;
                            }
                        }
                    }
                }
            }
        }

        Ok(HamiltonianAssembly {
            hamiltonian,
            integrals,
        })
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
    use mctc::io::Element;
    use nalgebra::Point3;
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

        let expected = -0.5 + 0.2 * 2.0 + 0.3 * 2.0 * 1.5 + 0.4 * 0.1 + 0.5 * 0.1 * 0.1;
        assert!((values[0] - expected).abs() < 1e-12);
        assert!((dsedcn[0] - (0.2 + 0.3 * 1.5)).abs() < 1e-12);
        assert!((dsedq[0] - (0.4 + 2.0 * 0.5 * 0.1)).abs() < 1e-12);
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

        assert!((assembly.hamiltonian[[ao0, ao0]] - 1.25).abs() < 1e-12);
        assert!((assembly.hamiltonian[[ao1, ao1]] - 1.25).abs() < 1e-12);

        let distance = (structure.positions[0] - structure.positions[1]).norm();
        let expected_scale = 1.8 * (1.0 + 0.5 * (0.4 + 0.4) * distance);
        let expected_offdiag = expected_scale * overlap[[ao0, ao1]];
        assert!((assembly.hamiltonian[[ao0, ao1]] - expected_offdiag).abs() < 1e-12);
        assert!((assembly.hamiltonian[[ao1, ao0]] - expected_offdiag).abs() < 1e-12);
    }
}

//! D4 dispersion model implementation
//!
//! Reference: dftd4/src/dftd4/model.f90
//!
//! This module defines the D4Model struct, which calculates atomic polarizabilities
//! and dispersion coefficients (C6, C8) based on coordination numbers and partial charges.

use crate::model::d4srev::{dzeta_tanh, zeta_tanh};
use crate::model::r#type::DispersionModel;
use crate::param::elements::{get_effective_charge, get_hardness, get_r4r2_val};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray;

/// D4 charge model options
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum D4QMod {
    /// Electronegativity equilibration charges (EEQ)
    Eeq,
    /// GFN2-xTB Mulliken partial charges
    Gfn2,
    /// Bond-Capacity Electronegativity equilibration charges (EEQBC)
    EeqBc,
    /// g-xTB self-consistent DFT-revD4 Mulliken charges with tanh polarizability scaling
    Gxtb,
}

/// D4 dispersion model
#[derive(Debug)]
pub struct D4Model {
    /// Number of atoms coupled by pairwise parameters
    pub ncoup: usize,
    /// Reference charge/polarizability scaling family.
    pub qmod: D4QMod,
    /// Charge scaling height
    pub ga: Real,
    /// Charge scaling steepness
    pub gc: Real,
    /// Weighting factor for CN interpolation
    pub wf: Real,
    /// Unique element atomic numbers in the order used for internal arrays
    pub unique_vec: Vec<u8>,
    /// Covalent radii for coordination number
    pub rcov: Vec<Real>,
    /// Electronegativity
    pub en: Vec<Real>,
    /// Effective nuclear charges
    pub zeff: Vec<Real>,
    /// Chemical hardness
    pub eta: Vec<Real>,
    /// Expectation values for C8 extrapolation
    pub r4r2: Vec<Real>,
    /// Number of reference systems per element (Fortran: ref(:))
    pub ref_count: Vec<usize>,
    /// Number of Gaussian weights for each reference
    pub ngw: Vec<Vec<usize>>,
    /// Reference coordination numbers [mref, nid] (Fortran order)
    pub cn: Vec<Vec<Real>>,
    /// Reference partial charges [mref, nid] (Fortran order)
    pub q: Vec<Vec<Real>>,
    /// Reference dynamic polarizabilities (`aiw[23][nref][nid]`) (Fortran order)
    pub aiw: Vec<Vec<Vec<Real>>>,
    /// Reference C6 coefficients `[isp][jsp][iref][jref]` (Fortran: c6(iref,jref,isp,jsp))
    pub c6: Vec<Vec<Vec<Vec<Real>>>>,
}

impl D4Model {
    /// Default maximum charge scaling height
    pub const GA_DEFAULT: Real = 3.0;
    /// Default charge scaling steepness
    pub const GC_DEFAULT: Real = 2.0;
    /// Default weighting factor for coordination number interpolation
    pub const WF_DEFAULT: Real = 6.0;

    /// Create a new D4 model instance from a molecular structure
    pub fn new(structure: &Structure, qmod: Option<D4QMod>) -> Self {
        let qmod = qmod.unwrap_or(D4QMod::Eeq);

        // Match mctc-lib/tblite species IDs: first appearance order, not sorted order.
        let mut unique_vec = Vec::new();
        for atomic_num in structure.elements.iter().map(|e| e.atomic_number()) {
            if !unique_vec.contains(&atomic_num) {
                unique_vec.push(atomic_num);
            }
        }
        let nid = unique_vec.len();

        // Initialize fields - using Fortran-compatible names
        let mut model = Self {
            ncoup: 1,
            qmod,
            ga: Self::GA_DEFAULT,
            gc: Self::GC_DEFAULT,
            wf: Self::WF_DEFAULT,
            unique_vec: unique_vec.clone(),
            rcov: Vec::with_capacity(nid),
            en: Vec::with_capacity(nid),
            zeff: Vec::with_capacity(nid),
            eta: Vec::with_capacity(nid),
            r4r2: Vec::with_capacity(nid),
            ref_count: Vec::with_capacity(nid),
            ngw: Vec::with_capacity(nid),
            cn: Vec::with_capacity(nid),
            q: Vec::with_capacity(nid),
            aiw: Vec::with_capacity(nid),
            c6: Vec::with_capacity(nid),
        };

        // Load element parameters for each unique element
        for &atomic_num in &unique_vec {
            // Load atomic data from param module
            // Fortran dftd4 parity: get_covalent_rad = (4/3) * covalent_radius_2009.
            let rcov = (4.0 / 3.0) * mctc::data::covalent_radius_full(atomic_num as usize);
            let en = mctc::data::electronegativity(atomic_num as usize);
            let zeff = get_effective_charge(atomic_num as usize);
            let eta = get_hardness(atomic_num as usize);
            let r4r2 = get_r4r2_val(atomic_num as usize);

            model.rcov.push(rcov);
            model.en.push(en);
            model.zeff.push(zeff);
            model.eta.push(eta);
            model.r4r2.push(r4r2);

            // Load reference data count
            let nref = reference::get_nref(atomic_num);
            model.ref_count.push(nref);

            // Load Gaussian weights first (needed for later)
            let mut ngw = vec![0; nref];
            reference::set_refgw(&mut ngw, atomic_num);
            model.ngw.push(ngw);
        }

        // Calculate mref = max(ref_count)
        let mref = if model.ref_count.is_empty() {
            0
        } else {
            model
                .ref_count
                .iter()
                .copied()
                .max()
                .expect("nonempty D4 species table must have a maximum")
        };

        // Allocate Fortran-style arrays: [mref, nid]
        model.cn = vec![vec![0.0; nid]; mref];
        model.q = vec![vec![0.0; nid]; mref];
        model.aiw = vec![vec![vec![0.0; nid]; mref]; 23];

        // Load reference data for each unique element
        for (isp, &atomic_num) in unique_vec.iter().enumerate() {
            let nref = model.ref_count[isp];

            // Temporary arrays for this element
            let mut cn_tmp = vec![0.0; nref];
            let mut q_tmp = vec![0.0; nref];
            let mut aiw_tmp = vec![vec![0.0; 23]; nref];

            // Load reference coordination numbers
            reference::set_refcn(&mut cn_tmp, atomic_num);
            for iref in 0..nref {
                model.cn[iref][isp] = cn_tmp[iref];
            }

            // Load reference charges and polarizabilities based on selected charge model
            match qmod {
                D4QMod::Gfn2 => {
                    reference::set_refq_gfn2(&mut q_tmp, atomic_num);
                    reference::set_refalpha_gfn2(&mut aiw_tmp, model.ga, model.gc, atomic_num);
                }
                D4QMod::EeqBc => {
                    reference::set_refq_eeqbc(&mut q_tmp, atomic_num);
                    reference::set_refalpha_eeqbc(&mut aiw_tmp, model.ga, model.gc, atomic_num);
                }
                D4QMod::Gxtb => {
                    reference::set_refq_gxtb(&mut q_tmp, atomic_num);
                    reference::set_refalpha_gxtb(&mut aiw_tmp, atomic_num);
                }
                D4QMod::Eeq => {
                    reference::set_refq_eeq(&mut q_tmp, atomic_num);
                    reference::set_refalpha_eeq(&mut aiw_tmp, model.ga, model.gc, atomic_num);
                }
            }

            // Store in Fortran order
            for iref in 0..nref {
                model.q[iref][isp] = q_tmp[iref];
                for k in 0..23 {
                    model.aiw[k][iref][isp] = aiw_tmp[iref][k];
                }
            }
        }

        // Pre-calculate C6 coefficients for all element pairs in Fortran order
        model.precompute_c6_fortran(mref, nid);

        model
    }

    /// Pre-compute C6 coefficients for all reference pairs (Fortran order)
    ///
    /// Fortran: c6(jref, iref, jsp, isp)
    /// Rust: c6[isp][jsp][iref][jref] (transposed to match Rust's [][] indexing)
    ///
    /// Actually stored as: c6[mref][mref][nid][nid] in Fortran
    /// We'll store as: Vec<Vec<Vec<Vec<Real>>>> where first index is isp
    fn precompute_c6_fortran(&mut self, mref: usize, nid: usize) {
        let thopi = 3.0 / std::f64::consts::PI;

        // Initialize C6 array in Fortran order: c6[iref][jref][isp][jsp]
        // Wait, no: Fortran is c6(jref, iref, jsp, isp)
        // Let's make it [isp][jsp][iref][jref] for easier Rust access
        self.c6 = vec![vec![vec![vec![0.0; mref]; mref]; nid]; nid];

        for isp in 0..nid {
            let nref_i = self.ref_count[isp];
            for jsp in 0..nid {
                let nref_j = self.ref_count[jsp];

                for iref in 0..nref_i {
                    for jref in 0..nref_j {
                        // Calculate C6 via Casimir-Polder integral
                        let mut pol_product = [0.0; 23];
                        for k in 0..23 {
                            pol_product[k] = self.aiw[k][iref][isp] * self.aiw[k][jref][jsp];
                        }
                        let c6_val = thopi * trapzd(&pol_product);

                        // Store in both orders for symmetry
                        self.c6[isp][jsp][iref][jref] = c6_val;
                        self.c6[jsp][isp][jref][iref] = c6_val;
                    }
                }
            }
        }
    }

    /// Charge-dependent scaling of a reference polarizability and its
    /// derivative with respect to the molecular atom charge.
    ///
    /// Standard D4 variants use the historical effective-charge shift
    /// `q -> q + Z_eff`.  The g-xTB DFT-revD4 branch follows the SI
    /// tanh-ratio directly in Mulliken charge space.
    fn charge_scaling(&self, species_idx: usize, iref: usize, q_atom: Real) -> (Real, Real) {
        if self.qmod == D4QMod::Gxtb {
            let element_idx = self.unique_vec[species_idx] as usize - 1;
            let [aa, ba, ca, da] = crate::model::d4srev_data::TANH_PARAMS[element_idx];
            let q_ref = self.q[iref][species_idx];
            let z = zeta_tanh(aa, ba, ca, da, q_ref, q_atom);
            let dz = dzeta_tanh(aa, ba, ca, da, q_ref, q_atom);
            (z, dz)
        } else {
            let zi = self.zeff[species_idx];
            let gi = self.eta[species_idx] * self.gc;
            let q_ref = self.q[iref][species_idx] + zi;
            let q_mod = q_atom + zi;
            (
                zeta(self.ga, gi, q_ref, q_mod),
                dzeta(self.ga, gi, q_ref, q_mod),
            )
        }
    }

    //==========================================================================
    // Fortran-compatible methods for tblite integration
    //==========================================================================

    /// Get maximum reference count across all elements
    pub fn get_max_ref(&self) -> usize {
        if self.ref_count.is_empty() {
            0
        } else {
            self.ref_count
                .iter()
                .copied()
                .max()
                .expect("nonempty D4 species table must have a maximum")
        }
    }

    /// Get number of references for a specific element index
    pub fn get_ref_count(&self, element_idx: usize) -> usize {
        self.ref_count[element_idx]
    }

    /// Get reference C6 coefficient (Fortran-compatible)
    ///
    /// Fortran: c6(iref, jref, isp, jsp)
    ///
    /// Note: The Fortran code in d4.f90 uses:
    ///   dispmat(iref, iat, jref, jat) = dE * disp%c6(iref, jref, izp, jzp)
    ///
    /// So we need to store in the order: `[isp][jsp][iref][jref]`
    pub fn get_c6_ref(&self, isp: usize, jsp: usize, iref: usize, jref: usize) -> Real {
        self.c6[isp][jsp][iref][jref]
    }

    /// Generate weights for all reference systems (Fortran-compatible)
    ///
    /// Reference: dftd4/model.f90::weight_references
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `cn` - Coordination numbers `[nat]`
    /// * `q` - Atomic charges `[nat]`
    /// * `gwvec` - Output: weighted references `[mref, nat]`
    /// * `gwdcn` - Output (optional): derivative w.r.t. CN `[mref, nat]`
    /// * `gwdq` - Output (optional): derivative w.r.t. charge `[mref, nat]`
    pub fn weight_references(
        &self,
        structure: &Structure,
        cn: &[Real],
        q: &[Real],
        gwvec: &mut ndarray::Array2<Real>,
        gwdcn: Option<&mut ndarray::Array2<Real>>,
        gwdq: Option<&mut ndarray::Array2<Real>>,
    ) {
        let nat = structure.natoms;
        let mref = gwvec.nrows();
        assert_eq!(cn.len(), nat, "D4 weights need one CN per atom");
        assert_eq!(q.len(), nat, "D4 weights need one charge per atom");
        assert_eq!(
            gwvec.ncols(),
            nat,
            "D4 weight output has the wrong atom count"
        );
        assert!(
            mref >= self.get_max_ref(),
            "D4 weight output has too few reference rows"
        );
        assert_eq!(
            gwdcn.is_some(),
            gwdq.is_some(),
            "D4 weight derivatives must be requested together"
        );

        // Get element indices in the same first-appearance species order used at construction.
        let element_indices = self.element_indices(structure);

        if let (Some(gwdcn), Some(gwdq)) = (gwdcn, gwdq) {
            assert_eq!(
                gwdcn.dim(),
                gwvec.dim(),
                "D4 CN-weight derivative output has the wrong shape"
            );
            assert_eq!(
                gwdq.dim(),
                gwvec.dim(),
                "D4 charge-weight derivative output has the wrong shape"
            );
            // Full calculation with derivatives
            gwvec.fill(0.0);
            gwdcn.fill(0.0);
            gwdq.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];

                let mut norm = 0.0;
                let mut dnorm = 0.0;

                // First pass: compute norm
                let nref_i = self.ref_count[izp];
                for iref in 0..nref_i {
                    let ngw_i = self.ngw[izp][iref];
                    for igw in 1..=ngw_i {
                        let wf = (igw as Real) * self.wf;
                        let cn_ref = self.cn[iref][izp];
                        let gw = weight_cn(wf, cn[iat], cn_ref);
                        norm += gw;
                        dnorm += 2.0 * wf * (cn_ref - cn[iat]) * gw;
                    }
                }

                norm = 1.0 / norm;

                // Second pass: compute weights
                for iref in 0..nref_i {
                    let ngw_i = self.ngw[izp][iref];
                    let mut expw = 0.0;
                    let mut expd = 0.0;

                    for igw in 1..=ngw_i {
                        let wf = (igw as Real) * self.wf;
                        let cn_ref = self.cn[iref][izp];
                        let gw = weight_cn(wf, cn[iat], cn_ref);
                        expw += gw;
                        expd += 2.0 * wf * (cn_ref - cn[iat]) * gw;
                    }

                    let mut gwk = expw * norm;

                    if !gwk.is_finite() {
                        // Find reference with max CN
                        let mut maxcn: Real = 0.0;
                        let nref = self.ref_count[izp];
                        for jref in 0..nref {
                            maxcn = maxcn.max(self.cn[jref][izp]);
                        }
                        if (maxcn - self.cn[iref][izp]).abs() < 1e-12 {
                            gwk = 1.0;
                        } else {
                            gwk = 0.0;
                        }
                    }

                    let mut dgwk = norm * (expd - expw * dnorm * norm);
                    if !dgwk.is_finite() {
                        dgwk = 0.0;
                    }

                    // Apply charge scaling.  g-xTB DFT-revD4 uses the SI tanh
                    // scaling directly in Mulliken charge space.
                    let (z, dz) = self.charge_scaling(izp, iref, q[iat]);

                    gwvec[[iref, iat]] = gwk * z;
                    gwdcn[[iref, iat]] = dgwk * z;
                    gwdq[[iref, iat]] = gwk * dz;
                }
            }
        } else {
            // Just compute gwvec without derivatives
            gwvec.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];

                let mut norm = 0.0;

                // First pass: compute norm
                let nref_i = self.ref_count[izp];
                for iref in 0..nref_i {
                    let ngw_i = self.ngw[izp][iref];
                    for igw in 1..=ngw_i {
                        let wf = (igw as Real) * self.wf;
                        let cn_ref = self.cn[iref][izp];
                        norm += weight_cn(wf, cn[iat], cn_ref);
                    }
                }

                norm = 1.0 / norm;

                // Second pass: compute weights
                for iref in 0..nref_i {
                    let ngw_i = self.ngw[izp][iref];
                    let mut expw = 0.0;

                    for igw in 1..=ngw_i {
                        let wf = (igw as Real) * self.wf;
                        let cn_ref = self.cn[iref][izp];
                        expw += weight_cn(wf, cn[iat], cn_ref);
                    }

                    let mut gwk = expw * norm;

                    if !gwk.is_finite() {
                        // Find reference with max CN
                        let mut maxcn: Real = 0.0;
                        let nref = self.ref_count[izp];
                        for jref in 0..nref {
                            maxcn = maxcn.max(self.cn[jref][izp]);
                        }
                        if (maxcn - self.cn[iref][izp]).abs() < 1e-12 {
                            gwk = 1.0;
                        } else {
                            gwk = 0.0;
                        }
                    }

                    // Apply charge scaling.
                    let (z, _) = self.charge_scaling(izp, iref, q[iat]);

                    gwvec[[iref, iat]] = gwk * z;
                }
            }
        }
    }

    /// Calculate atomic C6 coefficients from reference weights
    ///
    /// Reference: dftd4/model.f90::get_atomic_c6
    pub fn get_atomic_c6(
        &self,
        structure: &Structure,
        gwvec: &ndarray::Array2<Real>,
        gwdcn: Option<&ndarray::Array2<Real>>,
        gwdq: Option<&ndarray::Array2<Real>>,
        c6: &mut ndarray::Array2<Real>,
        dc6dcn: Option<&mut ndarray::Array2<Real>>,
        dc6dq: Option<&mut ndarray::Array2<Real>>,
    ) {
        let nat = structure.natoms;
        let element_indices = self.element_indices(structure);
        assert_eq!(
            gwvec.ncols(),
            nat,
            "D4 C6 weights have the wrong atom count"
        );
        assert_eq!(c6.dim(), (nat, nat), "D4 C6 output has the wrong shape");
        let derivatives = [
            gwdcn.is_some(),
            gwdq.is_some(),
            dc6dcn.is_some(),
            dc6dq.is_some(),
        ];
        assert!(
            derivatives.iter().all(|&present| present == derivatives[0]),
            "D4 C6 derivatives must be supplied as a complete set"
        );

        if let (Some(gwdcn), Some(gwdq), Some(dc6dcn), Some(dc6dq)) = (gwdcn, gwdq, dc6dcn, dc6dq) {
            c6.fill(0.0);
            dc6dcn.fill(0.0);
            dc6dq.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];
                let nref_i = self.ref_count[izp];

                for jat in 0..=iat {
                    let jzp = element_indices[jat];
                    let nref_j = self.ref_count[jzp];

                    let mut dc6_val = 0.0;
                    let mut dc6dcni_val = 0.0;
                    let mut dc6dcnj_val = 0.0;
                    let mut dc6dqi_val = 0.0;
                    let mut dc6dqj_val = 0.0;

                    for iref in 0..nref_i {
                        for jref in 0..nref_j {
                            let refc6 = self.c6[izp][jzp][iref][jref];
                            let gw_i = gwvec[[iref, iat]];
                            let gw_j = gwvec[[jref, jat]];

                            dc6_val += gw_i * gw_j * refc6;
                            dc6dcni_val += gwdcn[[iref, iat]] * gw_j * refc6;
                            dc6dcnj_val += gw_i * gwdcn[[jref, jat]] * refc6;
                            dc6dqi_val += gwdq[[iref, iat]] * gw_j * refc6;
                            dc6dqj_val += gw_i * gwdq[[jref, jat]] * refc6;
                        }
                    }

                    c6[[iat, jat]] = dc6_val;
                    c6[[jat, iat]] = dc6_val;
                    dc6dcn[[iat, jat]] = dc6dcni_val;
                    dc6dcn[[jat, iat]] = dc6dcnj_val;
                    dc6dq[[iat, jat]] = dc6dqi_val;
                    dc6dq[[jat, iat]] = dc6dqj_val;
                }
            }
        } else {
            c6.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];
                let nref_i = self.ref_count[izp];

                for jat in 0..=iat {
                    let jzp = element_indices[jat];
                    let nref_j = self.ref_count[jzp];

                    let mut dc6_val = 0.0;

                    for iref in 0..nref_i {
                        for jref in 0..nref_j {
                            let refc6 = self.c6[izp][jzp][iref][jref];
                            dc6_val += gwvec[[iref, iat]] * gwvec[[jref, jat]] * refc6;
                        }
                    }

                    c6[[iat, jat]] = dc6_val;
                    c6[[jat, iat]] = dc6_val;
                }
            }
        }
    }

    /// Calculate atomic polarizabilities from coordination numbers and partial charges
    ///
    /// This computes the static polarizability for each atom by weighting
    /// reference polarizabilities based on coordination number and charge.
    pub fn get_polarizabilities(
        &self,
        structure: &Structure,
        coordination_numbers: &[Real],
        charges: &[Real],
    ) -> Vec<Real> {
        let nat = structure.natoms;
        let mut alpha = vec![0.0; nat];

        // Get mref and allocate arrays
        let mref = self.get_max_ref();
        let mut gwvec = ndarray::Array2::zeros((mref, nat));

        // First compute reference weights
        self.weight_references(
            structure,
            coordination_numbers,
            charges,
            &mut gwvec,
            None,
            None,
        );

        // Build element index mapping
        let element_indices = self.element_indices(structure);
        // Calculate polarizabilities for each atom
        for iat in 0..nat {
            let izp = element_indices[iat];
            let nref_i = self.ref_count[izp];

            for iref in 0..nref_i {
                // aiw[0][iref][izp] is the static polarizability (frequency = 0)
                alpha[iat] += gwvec[[iref, iat]] * self.aiw[0][iref][izp];
            }
        }

        alpha
    }

    /// Calculate C6 dispersion coefficients from coordination numbers and partial charges
    ///
    /// This computes the C6 coefficient for each atom pair by weighting
    /// reference C6 coefficients based on coordination number and charge.
    pub fn get_c6_coefficients(
        &self,
        structure: &Structure,
        coordination_numbers: &[Real],
        charges: &[Real],
    ) -> Vec<Vec<Real>> {
        let nat = structure.natoms;
        let mut c6 = vec![vec![0.0; nat]; nat];

        // Get mref and allocate arrays
        let mref = self.get_max_ref();
        let mut gwvec = ndarray::Array2::zeros((mref, nat));
        let mut c6_arr = ndarray::Array2::zeros((nat, nat));

        // First compute reference weights
        self.weight_references(
            structure,
            coordination_numbers,
            charges,
            &mut gwvec,
            None,
            None,
        );

        // Then compute atomic C6
        self.get_atomic_c6(structure, &gwvec, None, None, &mut c6_arr, None, None);

        // Convert to Vec<Vec<Real>>
        for iat in 0..nat {
            for jat in 0..nat {
                c6[iat][jat] = c6_arr[[iat, jat]];
            }
        }

        c6
    }

    /// Calculate C8 dispersion coefficients from coordination numbers and partial charges
    ///
    /// C8 coefficients are calculated from C6 using the relation:
    /// C8 = 3.0 * C6 * sqrt(Q_i * Q_j)
    /// where Q = 0.5 * sqrt(Z) * r4r2
    pub fn get_c8_coefficients(
        &self,
        structure: &Structure,
        coordination_numbers: &[Real],
        charges: &[Real],
    ) -> Vec<Vec<Real>> {
        let nat = structure.natoms;
        let mut c8 = vec![vec![0.0; nat]; nat];

        // First compute C6 coefficients
        let c6 = self.get_c6_coefficients(structure, coordination_numbers, charges);

        // Use the model's internal element ordering to keep C8 deterministic
        // and consistent with all other reference-indexed arrays.
        let element_indices = self.element_indices(structure);

        // Calculate Q values for all atoms (0.5 * sqrt(Z) * r4r2)
        let mut q_values = vec![0.0; nat];
        for iat in 0..nat {
            let izp = element_indices[iat];
            let zeff_sqrt = self.zeff[izp].sqrt();
            q_values[iat] = 0.5 * zeff_sqrt * self.r4r2[izp];
        }

        // Calculate C8 from C6 using the relation C8_ij = 3 * C6_ij * sqrt(Q_i * Q_j)
        for iat in 0..nat {
            for jat in 0..nat {
                let q_ij = (q_values[iat] * q_values[jat]).sqrt();
                c8[iat][jat] = 3.0 * c6[iat][jat] * q_ij;
            }
        }

        c8
    }
}

impl DispersionModel for D4Model {
    fn ncoup(&self) -> usize {
        self.ncoup
    }

    fn unique_vec(&self) -> &[u8] {
        &self.unique_vec
    }

    fn rcov(&self) -> &[Real] {
        &self.rcov
    }

    fn en(&self) -> &[Real] {
        &self.en
    }

    fn r4r2(&self) -> &[Real] {
        &self.r4r2
    }

    fn get_max_ref(&self) -> usize {
        self.get_max_ref()
    }

    fn get_ref_count(&self, element_idx: usize) -> usize {
        self.get_ref_count(element_idx)
    }

    fn get_c6_ref(&self, isp: usize, jsp: usize, iref: usize, jref: usize) -> Real {
        self.get_c6_ref(isp, jsp, iref, jref)
    }

    fn weight_references(
        &self,
        structure: &Structure,
        cn: &[Real],
        q: &[Real],
        gwvec: &mut ndarray::Array3<Real>,
        gwdcn: Option<&mut ndarray::Array3<Real>>,
        gwdq: Option<&mut ndarray::Array3<Real>>,
    ) {
        let nat = structure.natoms;
        let mref = gwvec.shape()[0];
        assert_eq!(cn.len(), nat, "D4 weights need one CN per atom");
        assert_eq!(q.len(), nat, "D4 weights need one charge per atom");
        assert_eq!(
            gwvec.dim(),
            (mref, nat, 1),
            "D4 weight output has the wrong shape"
        );
        assert!(
            mref >= self.get_max_ref(),
            "D4 weight output has too few reference rows"
        );
        assert_eq!(
            gwdcn.is_some(),
            gwdq.is_some(),
            "D4 weight derivatives must be requested together"
        );
        let element_indices = self.element_indices(structure);

        if let (Some(gwdcn), Some(gwdq)) = (gwdcn, gwdq) {
            gwvec.fill(0.0);
            gwdcn.fill(0.0);
            gwdq.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];

                let mut norm = 0.0;
                let mut dnorm = 0.0;
                let nref_i = self.ref_count[izp];

                for iref in 0..nref_i {
                    let ngw_i = self.ngw[izp][iref];
                    for igw in 1..=ngw_i {
                        let wf = (igw as Real) * self.wf;
                        let cn_ref = self.cn[iref][izp];
                        let gw = weight_cn(wf, cn[iat], cn_ref);
                        norm += gw;
                        dnorm += 2.0 * wf * (cn_ref - cn[iat]) * gw;
                    }
                }

                norm = 1.0 / norm;

                for iref in 0..nref_i {
                    let ngw_i = self.ngw[izp][iref];
                    let mut expw = 0.0;
                    let mut expd = 0.0;

                    for igw in 1..=ngw_i {
                        let wf = (igw as Real) * self.wf;
                        let cn_ref = self.cn[iref][izp];
                        let gw = weight_cn(wf, cn[iat], cn_ref);
                        expw += gw;
                        expd += 2.0 * wf * (cn_ref - cn[iat]) * gw;
                    }

                    let mut gwk = expw * norm;
                    if !gwk.is_finite() {
                        let mut maxcn: Real = 0.0;
                        for jref in 0..nref_i {
                            maxcn = maxcn.max(self.cn[jref][izp]);
                        }
                        gwk = if (maxcn - self.cn[iref][izp]).abs() < 1e-12 {
                            1.0
                        } else {
                            0.0
                        };
                    }

                    let (z, dz) = self.charge_scaling(izp, iref, q[iat]);

                    gwvec[[iref, iat, 0]] = gwk * z;
                    gwdq[[iref, iat, 0]] = gwk * dz;

                    let mut dgwk = norm * (expd - expw * dnorm * norm);
                    if !dgwk.is_finite() {
                        dgwk = 0.0;
                    }
                    gwdcn[[iref, iat, 0]] = dgwk * z;
                }
            }
        } else {
            gwvec.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];

                let mut norm = 0.0;
                let nref_i = self.ref_count[izp];

                for iref in 0..nref_i {
                    let ngw_i = self.ngw[izp][iref];
                    for igw in 1..=ngw_i {
                        let wf = (igw as Real) * self.wf;
                        let cn_ref = self.cn[iref][izp];
                        norm += weight_cn(wf, cn[iat], cn_ref);
                    }
                }

                norm = 1.0 / norm;

                for iref in 0..nref_i {
                    let ngw_i = self.ngw[izp][iref];
                    let mut expw = 0.0;

                    for igw in 1..=ngw_i {
                        let wf = (igw as Real) * self.wf;
                        let cn_ref = self.cn[iref][izp];
                        expw += weight_cn(wf, cn[iat], cn_ref);
                    }

                    let mut gwk = expw * norm;
                    if !gwk.is_finite() {
                        let mut maxcn: Real = 0.0;
                        for jref in 0..nref_i {
                            maxcn = maxcn.max(self.cn[jref][izp]);
                        }
                        gwk = if (maxcn - self.cn[iref][izp]).abs() < 1e-12 {
                            1.0
                        } else {
                            0.0
                        };
                    }

                    let (z, _) = self.charge_scaling(izp, iref, q[iat]);

                    gwvec[[iref, iat, 0]] = gwk * z;
                }
            }
        }
    }

    fn get_atomic_c6(
        &self,
        structure: &Structure,
        gwvec: &ndarray::Array3<Real>,
        gwdcn: Option<&ndarray::Array3<Real>>,
        gwdq: Option<&ndarray::Array3<Real>>,
        c6: &mut ndarray::Array2<Real>,
        dc6dcn: Option<&mut ndarray::Array2<Real>>,
        dc6dq: Option<&mut ndarray::Array2<Real>>,
    ) {
        let nat = structure.natoms;
        let element_indices = self.element_indices(structure);
        assert_eq!(
            gwvec.shape()[1],
            nat,
            "D4 C6 weights have the wrong atom count"
        );
        assert_eq!(
            gwvec.shape()[2],
            1,
            "D4 C6 weights have the wrong coupling count"
        );
        assert_eq!(c6.dim(), (nat, nat), "D4 C6 output has the wrong shape");
        let derivatives = [
            gwdcn.is_some(),
            gwdq.is_some(),
            dc6dcn.is_some(),
            dc6dq.is_some(),
        ];
        assert!(
            derivatives.iter().all(|&present| present == derivatives[0]),
            "D4 C6 derivatives must be supplied as a complete set"
        );

        if let (Some(gwdcn), Some(gwdq), Some(dc6dcn), Some(dc6dq)) = (gwdcn, gwdq, dc6dcn, dc6dq) {
            c6.fill(0.0);
            dc6dcn.fill(0.0);
            dc6dq.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];
                let nref_i = self.ref_count[izp];

                for jat in 0..=iat {
                    let jzp = element_indices[jat];
                    let nref_j = self.ref_count[jzp];

                    let mut dc6_val = 0.0;
                    let mut dc6dcni_val = 0.0;
                    let mut dc6dcnj_val = 0.0;
                    let mut dc6dqi_val = 0.0;
                    let mut dc6dqj_val = 0.0;

                    for iref in 0..nref_i {
                        for jref in 0..nref_j {
                            let refc6 = self.c6[izp][jzp][iref][jref];
                            let gw_i = gwvec[[iref, iat, 0]];
                            let gw_j = gwvec[[jref, jat, 0]];

                            dc6_val += gw_i * gw_j * refc6;
                            dc6dcni_val += gwdcn[[iref, iat, 0]] * gw_j * refc6;
                            dc6dcnj_val += gw_i * gwdcn[[jref, jat, 0]] * refc6;
                            dc6dqi_val += gwdq[[iref, iat, 0]] * gw_j * refc6;
                            dc6dqj_val += gw_i * gwdq[[jref, jat, 0]] * refc6;
                        }
                    }

                    c6[[iat, jat]] = dc6_val;
                    c6[[jat, iat]] = dc6_val;
                    dc6dcn[[iat, jat]] = dc6dcni_val;
                    dc6dcn[[jat, iat]] = dc6dcnj_val;
                    dc6dq[[iat, jat]] = dc6dqi_val;
                    dc6dq[[jat, iat]] = dc6dqj_val;
                }
            }
        } else {
            c6.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];
                let nref_i = self.ref_count[izp];

                for jat in 0..=iat {
                    let jzp = element_indices[jat];
                    let nref_j = self.ref_count[jzp];

                    let mut dc6_val = 0.0;
                    for iref in 0..nref_i {
                        for jref in 0..nref_j {
                            let refc6 = self.c6[izp][jzp][iref][jref];
                            dc6_val += gwvec[[iref, iat, 0]] * gwvec[[jref, jat, 0]] * refc6;
                        }
                    }

                    c6[[iat, jat]] = dc6_val;
                    c6[[jat, iat]] = dc6_val;
                }
            }
        }
    }
}

//==========================================================================
// Fortran-compatible helper functions (direct translation)
//==========================================================================

/// Weighting function for coordination number interpolation
///
/// Fortran: weight_cn(wf, cn, cnref)
///
/// Formula: exp(-wf * (cn - cnref)^2)
pub fn weight_cn(wf: Real, cn: Real, cnref: Real) -> Real {
    (-wf * (cn - cnref).powi(2)).exp()
}

/// Charge scaling function
///
/// Fortran: zeta(a, c, qref, qmod)
///
/// # Arguments
/// * `a` - Charge scaling height (ga)
/// * `c` - Charge scaling steepness (gc)
/// * `qref` - Reference charge (+ zeff)
/// * `qmod` - Model/actual charge (+ zeff)
pub fn zeta(a: Real, c: Real, qref: Real, qmod: Real) -> Real {
    if qmod < 0.0 {
        a.exp()
    } else {
        let exp_term = (c * (1.0 - qref / qmod)).exp();
        (a * (1.0 - exp_term)).exp()
    }
}

/// Derivative of charge scaling function w.r.t. charge
///
/// Fortran: dzeta(a, c, qref, qmod)
pub fn dzeta(a: Real, c: Real, qref: Real, qmod: Real) -> Real {
    if qmod < 0.0 {
        0.0
    } else {
        let exp_term = (c * (1.0 - qref / qmod)).exp();
        -a * c * exp_term * zeta(a, c, qref, qmod) * qref / (qmod * qmod)
    }
}

/// Numerical Casimir-Polder integration (trapezoidal rule)
///
/// Fortran: trapzd(pol)
pub fn trapzd(pol: &[Real; 23]) -> Real {
    let weights = trapzd_weights();
    pol.iter().zip(weights.iter()).map(|(p, w)| p * w).sum()
}

/// Trapezoidal integration weights
fn trapzd_weights() -> [Real; 23] {
    let freq = FREQ;
    let mut weights = [0.0; 23];
    weights[0] = 0.5 * (freq[1] - freq[0]);
    for i in 1..22 {
        weights[i] = 0.5 * ((freq[i] - freq[i - 1]) + (freq[i + 1] - freq[i]));
    }
    weights[22] = 0.5 * (freq[22] - freq[21]);
    weights
}

/// Frequency points for Casimir-Polder integration (Fortran order)
const FREQ: [Real; 23] = [
    0.000001, 0.050000, 0.100000, 0.200000, 0.300000, 0.400000, 0.500000, 0.600000, 0.700000,
    0.800000, 0.900000, 1.000000, 1.200000, 1.400000, 1.600000, 1.800000, 2.000000, 2.500000,
    3.000000, 4.000000, 5.000000, 7.500000, 10.00000,
];

/// Reference data module for D4 model
///
/// This module contains the reference data for the D4 dispersion model,
/// including reference coordination numbers, charges, and polarizabilities.
pub mod reference {
    use mctc::env::Real;

    use crate::model::d4srev_data;
    use crate::param::elements::{get_effective_charge, get_hardness};
    use crate::reference_data::{
        ALPHAIW, ASCALE, CLSH, CLSQ, HCOUNT, REFCN, REFCOVCN, REFH, REFN, REFQ, REFSYS, SECAIW,
        SSCALE,
    };

    use super::{zeta, zeta_tanh};

    #[inline]
    fn required_atomic_num(atomic_num: u8) -> usize {
        let num = atomic_num as usize;
        assert!(
            num > 0 && num < REFN.len(),
            "D4 reference data do not cover atomic number {atomic_num}"
        );
        num
    }

    /// Get the number of reference systems for a given element
    pub fn get_nref(atomic_num: u8) -> usize {
        REFN[required_atomic_num(atomic_num)]
    }

    /// Set reference coordination numbers (Fortran: refcovcn)
    pub fn set_refcn(cn: &mut [Real], atomic_num: u8) {
        cn.fill(0.0);
        let num = required_atomic_num(atomic_num);
        let nref = get_nref(atomic_num);
        assert!(cn.len() >= nref, "D4 reference-CN output is too short");
        for ir in 1..=nref {
            cn[ir - 1] = REFCOVCN[ir][num];
        }
    }

    /// Set number of gaussian weights (Fortran: set_refgw_num)
    pub fn set_refgw(ngw: &mut [usize], atomic_num: u8) {
        ngw.fill(1);
        let num = required_atomic_num(atomic_num);
        let nref = get_nref(atomic_num);
        assert!(ngw.len() >= nref, "D4 Gaussian-weight output is too short");
        if nref == 0 {
            return;
        }

        const MAX_CN: usize = 19;
        let mut cnc = [0usize; MAX_CN + 1];
        cnc[0] = 1;

        for ir in 1..=nref {
            let icn = REFCN[ir][num].round().clamp(0.0, MAX_CN as Real) as usize;
            cnc[icn] += 1;
        }

        for ir in 1..=nref {
            let icn = REFCN[ir][num].round().clamp(0.0, MAX_CN as Real) as usize;
            let c = cnc[icn];
            ngw[ir - 1] = c * (c + 1) / 2;
        }
    }

    /// Set reference charges for EEQ model (Fortran: clsq)
    pub fn set_refq_eeq(q: &mut [Real], atomic_num: u8) {
        q.fill(0.0);
        let num = required_atomic_num(atomic_num);
        let nref = get_nref(atomic_num);
        assert!(q.len() >= nref, "D4 reference-charge output is too short");
        for ir in 1..=nref {
            q[ir - 1] = CLSQ[ir][num];
        }
    }

    /// Set reference charges for GFN2 model (Fortran: refq)
    pub fn set_refq_gfn2(q: &mut [Real], atomic_num: u8) {
        q.fill(0.0);
        let num = required_atomic_num(atomic_num);
        let nref = get_nref(atomic_num);
        assert!(q.len() >= nref, "D4 reference-charge output is too short");
        for ir in 1..=nref {
            q[ir - 1] = REFQ[ir][num];
        }
    }

    /// EEQBC uses the same reference-charge table as EEQ.
    pub fn set_refq_eeqbc(q: &mut [Real], atomic_num: u8) {
        set_refq_eeq(q, atomic_num);
    }

    /// Set g-xTB DFT-revD4 reference charges (Fortran: set_refq_gxtb_num).
    pub fn set_refq_gxtb(q: &mut [Real], atomic_num: u8) {
        q.fill(0.0);
        let num = required_atomic_num(atomic_num);
        assert!(
            num <= d4srev_data::SUPPORTED_MAX_ELEM,
            "g-xTB D4S-rev reference charges do not cover atomic number {atomic_num}"
        );
        let element_idx = num - 1;
        let nref = get_nref(atomic_num);
        assert_eq!(
            d4srev_data::REFN[element_idx],
            nref,
            "g-xTB D4S-rev reference-count tables disagree"
        );
        assert!(
            q.len() >= nref,
            "g-xTB D4S-rev reference-charge output is too short"
        );
        q[..nref].copy_from_slice(&d4srev_data::GXTBQ[element_idx][..nref]);
    }

    /// Set reference polarizabilities for EEQ model (Fortran: set_refalpha_eeq_num)
    pub fn set_refalpha_eeq(alpha: &mut [Vec<Real>], ga: Real, gc: Real, atomic_num: u8) {
        for row in alpha.iter_mut() {
            for v in row.iter_mut() {
                *v = 0.0;
            }
        }

        let num = required_atomic_num(atomic_num);
        let nref = get_nref(atomic_num);
        assert!(
            alpha.len() >= nref && alpha.iter().take(nref).all(|row| row.len() >= 23),
            "D4 reference-polarizability output has the wrong shape"
        );

        for ir in 1..=nref {
            let isec = REFSYS[ir][num];
            if isec == 0 {
                continue;
            }

            let iz = get_effective_charge(isec);
            let hard = get_hardness(isec);
            let qmod = CLSH[ir][num] + iz;

            let z = zeta(ga, hard * gc, iz, qmod);
            let sec_scale = SSCALE[isec];
            let ascale = ASCALE[ir][num];
            let hcount = HCOUNT[ir][num];

            for k in 0..23 {
                let aiw = sec_scale * SECAIW[k][isec] * z;
                let val = ascale * (ALPHAIW[k][ir][num] - hcount * aiw);
                alpha[ir - 1][k] = val.max(0.0);
            }
        }
    }

    /// Set reference polarizabilities for GFN2 model (Fortran: set_refalpha_gfn2_num)
    pub fn set_refalpha_gfn2(alpha: &mut [Vec<Real>], ga: Real, gc: Real, atomic_num: u8) {
        for row in alpha.iter_mut() {
            for v in row.iter_mut() {
                *v = 0.0;
            }
        }

        let num = required_atomic_num(atomic_num);
        let nref = get_nref(atomic_num);
        assert!(
            alpha.len() >= nref && alpha.iter().take(nref).all(|row| row.len() >= 23),
            "D4 reference-polarizability output has the wrong shape"
        );

        for ir in 1..=nref {
            let isec = REFSYS[ir][num];
            if isec == 0 {
                continue;
            }

            let iz = get_effective_charge(isec);
            let hard = get_hardness(isec);
            let qmod = REFH[ir][num] + iz;

            let z = zeta(ga, hard * gc, iz, qmod);
            let sec_scale = SSCALE[isec];
            let ascale = ASCALE[ir][num];
            let hcount = HCOUNT[ir][num];

            for k in 0..23 {
                let aiw = sec_scale * SECAIW[k][isec] * z;
                let val = ascale * (ALPHAIW[k][ir][num] - hcount * aiw);
                alpha[ir - 1][k] = val.max(0.0);
            }
        }
    }

    /// Set g-xTB DFT-revD4 reference polarizabilities
    /// (Fortran: set_refalpha_gxtb_num).
    pub fn set_refalpha_gxtb(alpha: &mut [Vec<Real>], atomic_num: u8) {
        for row in alpha.iter_mut() {
            for v in row.iter_mut() {
                *v = 0.0;
            }
        }

        let num = required_atomic_num(atomic_num);
        assert!(
            num <= d4srev_data::SUPPORTED_MAX_ELEM,
            "g-xTB D4S-rev reference polarizabilities do not cover atomic number {atomic_num}"
        );
        let element_idx = num - 1;
        let nref = get_nref(atomic_num);
        assert_eq!(
            d4srev_data::REFN[element_idx],
            nref,
            "g-xTB D4S-rev reference-count tables disagree"
        );
        assert!(
            alpha.len() >= nref && alpha.iter().take(nref).all(|row| row.len() >= 23),
            "g-xTB D4S-rev reference-polarizability output has the wrong shape"
        );

        for ir in 1..=nref {
            let isec = REFSYS[ir][num];
            if isec == 0 {
                continue;
            }
            assert!(
                isec <= d4srev_data::SUPPORTED_MAX_ELEM,
                "g-xTB D4S-rev secondary reference is out of range"
            );

            let secondary_idx = isec - 1;
            let [aa, ba, ca, da] = d4srev_data::TANH_PARAMS[secondary_idx];
            let z = zeta_tanh(aa, ba, ca, da, 0.0, d4srev_data::GXTBH[element_idx][ir - 1]);
            let sec_scale = SSCALE[isec];
            let ascale = ASCALE[ir][num];
            let hcount = HCOUNT[ir][num];

            for k in 0..23 {
                let aiw = sec_scale * SECAIW[k][isec] * z;
                let val = ascale * (ALPHAIW[k][ir][num] - hcount * aiw);
                alpha[ir - 1][k] = val.max(0.0);
            }
        }
    }

    /// EEQBC uses the same reference-polarizability table as EEQ.
    pub fn set_refalpha_eeqbc(alpha: &mut [Vec<Real>], ga: Real, gc: Real, atomic_num: u8) {
        set_refalpha_eeq(alpha, ga, gc, atomic_num);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;

    #[test]
    fn test_zeta_function() {
        // Test zeta function for positive charges
        let ga = 3.0;
        let gc = 2.0;
        let qref = 0.0;
        let qmod = 0.5;
        let result = zeta(ga, gc, qref, qmod);
        assert!(result.is_finite());
        assert!(result > 0.0);

        // Test zeta function for negative charges (should return exp(ga))
        let qmod = -0.5;
        let result = zeta(ga, gc, qref, qmod);
        assert!((result - ga.exp()).abs() < 1e-10);
    }

    #[test]
    fn test_dzeta_function() {
        // Test derivative of zeta function
        let ga = 3.0;
        let gc = 2.0;
        let qref = 0.0;
        let qmod = 0.5;

        let result = dzeta(ga, gc, qref, qmod);
        // Derivative should be negative for positive charges
        assert!(result <= 0.0);

        // For negative charges, derivative should be 0
        let qmod = -0.5;
        let result = dzeta(ga, gc, qref, qmod);
        assert!(result.abs() < 1e-10);
    }

    #[test]
    fn test_weight_cn() {
        // Test weight function for matching CN
        let wf = 6.0;
        let cn = 2.0;
        let ref_cn = 2.0;
        let result = weight_cn(wf, cn, ref_cn);
        assert!((result - 1.0).abs() < 1e-10);

        // Test weight function for different CN
        let ref_cn = 3.0;
        let result = weight_cn(wf, cn, ref_cn);
        assert!(result < 1.0);
        assert!(result > 0.0);

        // Test that weight decreases with increasing difference
        let ref_cn_far = 5.0;
        let result_far = weight_cn(wf, cn, ref_cn_far);
        assert!(result_far < result);
    }

    #[test]
    fn test_trapzd_weights() {
        let weights = trapzd_weights();

        // Check that weights are positive
        for w in &weights {
            assert!(*w > 0.0);
        }

        // Check sum is approximately equal to the integration range (10.0 - 0.000001)
        let sum: Real = weights.iter().sum::<Real>();
        assert!((sum - 10.0).abs() < 0.1);
    }

    #[test]
    fn test_new_model() {
        // Test creating a new D4 model
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let model = D4Model::new(&structure, Some(D4QMod::Eeq));

        assert_eq!(model.ncoup, 1);
        assert!((model.ga - D4Model::GA_DEFAULT).abs() < 1e-10);
        assert!((model.gc - D4Model::GC_DEFAULT).abs() < 1e-10);
        assert!((model.wf - D4Model::WF_DEFAULT).abs() < 1e-10);
    }

    #[test]
    fn test_trapzd_integration() {
        // Test trapezoidal integration with constant function
        let pol = [1.0; 23];
        let result = trapzd(&pol);
        // Integral of 1 from 0 to 10 should be approximately 10
        assert!(result > 9.0);
        assert!(result < 11.0);

        // Test with zero function
        let pol_zero = [0.0; 23];
        let result_zero = trapzd(&pol_zero);
        assert!(result_zero.abs() < 1e-10);
    }

    #[test]
    fn test_get_nref() {
        // Test number of references for common elements (from tblite/dftd4 tables)
        assert_eq!(reference::get_nref(1), 2); // H
        assert_eq!(reference::get_nref(6), 7); // C
        assert_eq!(reference::get_nref(8), 4); // O
    }

    #[test]
    fn test_get_polarizabilities() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let model = D4Model::new(&structure, Some(D4QMod::Eeq));

        let cn = vec![1.0, 1.0];
        let charges = vec![0.0, 0.0];

        let alpha = model.get_polarizabilities(&structure, &cn, &charges);

        // Polarizabilities should be positive and finite
        for a in &alpha {
            assert!(a.is_finite());
            assert!(*a > 0.0);
        }
    }

    #[test]
    fn test_unique_vec_preserves_first_species_appearance() {
        let elements = vec![
            Element::Lanthanum,
            Element::Chlorine,
            Element::Chlorine,
            Element::Lanthanum,
        ];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
            Point3::new(0.0, 0.0, 1.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let model = D4Model::new(&structure, Some(D4QMod::Gfn2));

        assert_eq!(model.unique_vec, vec![57, 17]);

        let element_indices = model.element_indices(&structure);
        assert_eq!(element_indices, vec![0, 1, 1, 0]);
    }

    #[test]
    fn test_get_c6_coefficients() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let model = D4Model::new(&structure, Some(D4QMod::Eeq));

        let cn = vec![1.0, 1.0];
        let charges = vec![0.0, 0.0];

        let c6 = model.get_c6_coefficients(&structure, &cn, &charges);

        // C6 coefficients should be positive and finite
        for i in 0..c6.len() {
            for j in 0..c6[i].len() {
                assert!(c6[i][j].is_finite());
                assert!(c6[i][j] > 0.0);
            }
        }

        // C6 matrix should be symmetric
        for i in 0..c6.len() {
            for j in 0..c6.len() {
                assert!((c6[i][j] - c6[j][i]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_get_c8_coefficients() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let model = D4Model::new(&structure, Some(D4QMod::Eeq));

        let cn = vec![1.0, 1.0];
        let charges = vec![0.0, 0.0];

        let c6 = model.get_c6_coefficients(&structure, &cn, &charges);
        let c8 = model.get_c8_coefficients(&structure, &cn, &charges);

        // C8 coefficients should be positive and finite
        for i in 0..c8.len() {
            for j in 0..c8[i].len() {
                assert!(c8[i][j].is_finite());
                assert!(c8[i][j] > 0.0);
            }
        }

        // C8 matrix should be symmetric
        for i in 0..c8.len() {
            for j in 0..c8.len() {
                assert!((c8[i][j] - c8[j][i]).abs() < 1e-10);
            }
        }

        // Test that C8 = 3*C6*sqrt(Q*Q) relation approximately holds
        // Q = 0.5 * sqrt(Z) * r4r2 for each element
        let q_h = 0.5 * (1.0f64).sqrt() * model.r4r2[0];
        let expected_ratio = 3.0 * (q_h * q_h).sqrt();

        for i in 0..c6.len() {
            for j in 0..c6.len() {
                if c6[i][j] > 1e-10 {
                    let ratio = c8[i][j] / c6[i][j];
                    assert!(
                        (ratio - expected_ratio).abs() < 1.0,
                        "C8/C6 ratio {} differs from expected {} for pair ({}, {})",
                        ratio,
                        expected_ratio,
                        i,
                        j
                    );
                }
            }
        }
    }

    #[test]
    fn test_c6_c8_consistency() {
        // Test that C8 coefficients are consistently derived from C6
        // on a per-pair basis:
        //   C8_ij/C6_ij = 3 * sqrt(Q_i * Q_j)
        //   Q_i = 0.5 * sqrt(zeff_i) * r4r2_i
        let elements = vec![
            Element::Carbon,
            Element::Oxygen,
            Element::Hydrogen,
            Element::Hydrogen,
        ];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),   // C
            Point3::new(1.2, 0.0, 0.0),   // O
            Point3::new(-0.5, 0.9, 0.0),  // H
            Point3::new(-0.5, -0.9, 0.0), // H
        ];
        let structure = Structure::new(elements, positions).unwrap();
        let model = D4Model::new(&structure, Some(D4QMod::Eeq));

        // Approximate coordination numbers for formaldehyde
        let cn = vec![3.0, 1.0, 1.0, 1.0]; // C: bonded to O, 2H; O: bonded to C; H: bonded to C
        let charges = vec![0.0, 0.0, 0.0, 0.0];

        let c6 = model.get_c6_coefficients(&structure, &cn, &charges);
        let c8 = model.get_c8_coefficients(&structure, &cn, &charges);

        let element_indices = model.element_indices(&structure);

        // Verify consistency with the defining per-pair relation.
        for i in 0..c6.len() {
            for j in 0..c6.len() {
                if c6[i][j] > 1e-10 {
                    let ratio = c8[i][j] / c6[i][j];
                    assert!(ratio.is_finite());
                    assert!(ratio > 0.0);
                    let izp = element_indices[i];
                    let jzp = element_indices[j];
                    let qi = 0.5 * model.zeff[izp].sqrt() * model.r4r2[izp];
                    let qj = 0.5 * model.zeff[jzp].sqrt() * model.r4r2[jzp];
                    let expected_ratio = 3.0 * (qi * qj).sqrt();
                    assert!(
                        (ratio - expected_ratio).abs() < 1.0e-10,
                        "Ratio {} differs from expected {} for pair ({}, {})",
                        ratio,
                        expected_ratio,
                        i,
                        j
                    );
                }
            }
        }
    }
}

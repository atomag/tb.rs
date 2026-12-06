//! g-xTB DFT-revD4 model implementation.
//!
//! g-xTB SI Sec. 1.17 defines DFT-revD4 as the D4S-like dispersion model
//! used by g-xTB.  The closed x64 objects provide the reference tables and
//! confirm that the charge-dependent polarizability scaling is the SI Eq. 167
//! tanh ratio, with the derivative in Eq. 175.

use super::rev_data as data;
use crate::{precompute_reference_c6, weight_cn, DispersionModel, Real, Structure};
use ndarray::{Array2, Array3};
#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
thread_local! {
    static PARTNER_SPECIES_WEIGHT_EVALUATIONS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
fn reset_partner_species_weight_evaluation_count_for_tests() {
    PARTNER_SPECIES_WEIGHT_EVALUATIONS.with(|count| count.set(0));
}

#[cfg(test)]
fn partner_species_weight_evaluation_count_for_tests() -> usize {
    PARTNER_SPECIES_WEIGHT_EVALUATIONS.with(Cell::get)
}

#[inline]
fn record_partner_species_weight_evaluation() {
    #[cfg(test)]
    PARTNER_SPECIES_WEIGHT_EVALUATIONS.with(|count| count.set(count.get() + 1));
}

/// g-xTB DFT-revD4 model to evaluate C6 coefficients.
#[derive(Debug)]
pub struct RevD4Model {
    /// Number of atoms coupled by pairwise parameters.
    pub ncoup: usize,
    /// Pairwise weighting factors for CN interpolation.
    pub wf: Vec<Vec<Real>>,
    /// Unique element atomic numbers in first-appearance order.
    pub unique_vec: Vec<u8>,
    /// DFT-revD4 covalent radii for coordination number.
    pub rcov: Vec<Real>,
    /// Pauling electronegativity.
    pub en: Vec<Real>,
    /// Expectation values for C8 extrapolation.
    pub r4r2: Vec<Real>,
    /// Per-element tanh charge-scaling parameters `[A, B, C, D]`.
    pub tanh_params: Vec<[Real; 4]>,
    /// Number of reference systems per element.
    pub ref_count: Vec<usize>,
    /// Number of Gaussian weights for each reference.
    pub ngw: Vec<Vec<usize>>,
    /// Reference coordination numbers [mref, nid] (Fortran order).
    pub cn: Vec<Vec<Real>>,
    /// g-xTB reference partial charges [mref, nid] (Fortran order).
    pub q: Vec<Vec<Real>>,
    /// Reference dynamic polarizabilities (`aiw[23][nref][nid]`) (Fortran order).
    pub aiw: Vec<Vec<Vec<Real>>>,
    /// Reference C6 coefficients `[isp][jsp][iref][jref]`.
    pub c6: Vec<Vec<Vec<Vec<Real>>>>,
}

impl RevD4Model {
    /// Construct the g-xTB DFT-revD4 reference model for a molecular structure.
    ///
    /// The implementation follows the released `dftd4_model_d4srev` data contract and
    /// g-xTB SI Eqs. 165, 167, and 175.
    pub fn new(structure: &Structure) -> Self {
        let mut unique_vec = Vec::new();
        for element in &structure.elements {
            let atomic_number = element.atomic_number();
            validate_atomic_number(atomic_number, element.symbol());
            if !unique_vec.contains(&atomic_number) {
                unique_vec.push(atomic_number);
            }
        }

        let nid = unique_vec.len();
        let mut rcov = Vec::with_capacity(nid);
        let mut en = Vec::with_capacity(nid);
        let mut r4r2 = Vec::with_capacity(nid);
        let mut tanh_params = Vec::with_capacity(nid);
        let mut ref_count = Vec::with_capacity(nid);
        let mut ngw = Vec::with_capacity(nid);

        for &atomic_number in &unique_vec {
            let element_idx = element_index(atomic_number);
            rcov.push((4.0 / 3.0) * data::COVALENT_RAD_2009[element_idx]);
            en.push(data::PAULING_EN[element_idx]);
            // The stored table is the raw <r4>/<r2> value.  The model keeps
            // dftd4's transformed radius sqrt(0.5 * raw * sqrt(Z)), which is
            // what get_2b_rdamp/get_3b_rdamp contract pairwise.
            r4r2.push(
                (0.5 * data::R4_OVER_R2[element_idx] * (atomic_number as Real).sqrt()).sqrt(),
            );
            tanh_params.push(data::TANH_PARAMS[element_idx]);

            let nref = data::REFN[element_idx];
            ref_count.push(nref);
            ngw.push(set_refgw_gxtb(element_idx, nref));
        }

        let mref = if ref_count.is_empty() {
            0
        } else {
            ref_count
                .iter()
                .copied()
                .max()
                .expect("nonempty DFT-revD4 species table must have a maximum")
        };
        let mut cn = vec![vec![0.0; nid]; mref];
        let mut q = vec![vec![0.0; nid]; mref];
        let mut aiw = vec![vec![vec![0.0; nid]; mref]; data::N_FREQ];

        for (isp, &atomic_number) in unique_vec.iter().enumerate() {
            let element_idx = element_index(atomic_number);
            let nref = ref_count[isp];

            for iref in 0..nref {
                cn[iref][isp] = data::REFCOVCN[element_idx][iref];
                q[iref][isp] = data::GXTBQ[element_idx][iref];
            }
            set_refalpha_gxtb(&mut aiw, isp, element_idx, nref);
        }

        let mut wf = vec![vec![0.0; nid]; nid];
        for (isp, &atomic_i) in unique_vec.iter().enumerate() {
            for (jsp, &atomic_j) in unique_vec.iter().enumerate() {
                wf[isp][jsp] = crate::data::wfpair::get_wfpair_val(atomic_i.into(), atomic_j.into());
            }
        }

        let c6 = precompute_reference_c6(&aiw, &ref_count);

        Self {
            ncoup: structure.natoms,
            wf,
            unique_vec,
            rcov,
            en,
            r4r2,
            tanh_params,
            ref_count,
            ngw,
            cn,
            q,
            aiw,
            c6,
        }
    }

    /// Return the maximum reference count across all elements.
    pub fn max_reference_count(&self) -> usize {
        if self.ref_count.is_empty() {
            0
        } else {
            self.ref_count
                .iter()
                .copied()
                .max()
                .expect("nonempty DFT-revD4 species table must have a maximum")
        }
    }

    /// Return the reference count for a species index.
    pub fn reference_count(&self, element_idx: usize) -> usize {
        self.ref_count[element_idx]
    }

    /// Return one reference C6 coefficient.
    pub fn reference_c6(&self, isp: usize, jsp: usize, iref: usize, jref: usize) -> Real {
        self.c6[isp][jsp][iref][jref]
    }

    /// Calculate atomic polarizabilities from pairwise DFT-revD4 reference weights.
    pub fn polarizabilities(
        &self,
        structure: &Structure,
        coordination_numbers: &[Real],
        charges: &[Real],
    ) -> Vec<Real> {
        let nat = structure.natoms;
        let mref = self.max_reference_count();
        let mut gwvec = Array3::zeros((mref, nat, nat));
        self.fill_reference_weights(
            structure,
            coordination_numbers,
            charges,
            &mut gwvec,
            None,
            None,
        );

        let element_indices = self.element_indices(structure);
        let mut alpha = vec![0.0; nat];
        for iat in 0..nat {
            let izp = element_indices[iat];
            let nref_i = self.ref_count[izp];
            for iref in 0..nref_i {
                alpha[iat] += gwvec[[iref, iat, iat]] * self.aiw[0][iref][izp];
            }
        }
        alpha
    }
}

impl DispersionModel for RevD4Model {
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

    fn c8_extrapolation_factor(&self, element_idx: usize) -> Real {
        0.5 * (self.unique_vec[element_idx] as Real).sqrt() * self.r4r2[element_idx]
    }

    fn max_reference_count(&self) -> usize {
        self.max_reference_count()
    }

    fn reference_count(&self, element_idx: usize) -> usize {
        self.reference_count(element_idx)
    }

    fn reference_c6(&self, isp: usize, jsp: usize, iref: usize, jref: usize) -> Real {
        self.reference_c6(isp, jsp, iref, jref)
    }

    fn reference_polarizability(
        &self,
        frequency_idx: usize,
        reference_idx: usize,
        element_idx: usize,
    ) -> Real {
        self.aiw[frequency_idx][reference_idx][element_idx]
    }

    fn fill_reference_weights(
        &self,
        structure: &Structure,
        cn: &[Real],
        q: &[Real],
        gwvec: &mut Array3<Real>,
        gwdcn: Option<&mut Array3<Real>>,
        gwdq: Option<&mut Array3<Real>>,
    ) {
        let nat = structure.natoms;
        let mref = gwvec.shape()[0];
        assert_eq!(cn.len(), nat, "DFT-revD4 weights need one CN per atom");
        assert_eq!(q.len(), nat, "DFT-revD4 weights need one charge per atom");
        assert_eq!(
            gwvec.dim(),
            (mref, nat, nat),
            "DFT-revD4 weight output has the wrong shape"
        );
        assert!(
            mref >= self.max_reference_count(),
            "DFT-revD4 weight output has too few reference rows"
        );
        assert_eq!(
            gwdcn.is_some(),
            gwdq.is_some(),
            "DFT-revD4 weight derivatives must be requested together"
        );
        let element_indices = self.element_indices(structure);
        let nid = self.unique_vec.len();

        if let (Some(gwdcn), Some(gwdq)) = (gwdcn, gwdq) {
            assert_eq!(
                gwdcn.dim(),
                gwvec.dim(),
                "DFT-revD4 CN-weight derivative output has the wrong shape"
            );
            assert_eq!(
                gwdq.dim(),
                gwvec.dim(),
                "DFT-revD4 charge-weight derivative output has the wrong shape"
            );
            gwvec.fill(0.0);
            gwdcn.fill(0.0);
            gwdq.fill(0.0);

            let mut species_weights = vec![0.0; mref * nid];
            let mut species_dcn = vec![0.0; mref * nid];
            let mut species_dq = vec![0.0; mref * nid];
            let mut charge_scale = vec![0.0; mref];
            let mut charge_derivative = vec![0.0; mref];

            for iat in 0..nat {
                let izp = element_indices[iat];
                let nref_i = self.ref_count[izp];
                let output_refs = nref_i;
                let [aa, ba, ca, da] = self.tanh_params[izp];
                let q_mod = q[iat];

                // SI Eq. 167 and Eq. 175: DFT-revD4 scales directly in
                // partial-charge space, without the standard D4 zeff shift.
                for iref in 0..output_refs {
                    let q_ref = self.q[iref][izp];
                    charge_scale[iref] = zeta_tanh(aa, ba, ca, da, q_ref, q_mod);
                    charge_derivative[iref] = dzeta_tanh(aa, ba, ca, da, q_ref, q_mod);
                }

                if nref_i == 1 {
                    // SI Eq. 165: with one reference, the normalized CN
                    // weight is identically one and its CN derivative is
                    // identically zero. It is also independent of partner
                    // species, so evaluate it once for this center atom.
                    record_partner_species_weight_evaluation();
                    for jzp in 0..nid {
                        species_weights[jzp] = charge_scale[0];
                        species_dcn[jzp] = 0.0;
                        species_dq[jzp] = charge_derivative[0];
                    }
                } else {
                    for jzp in 0..nid {
                        record_partner_species_weight_evaluation();
                        let mut norm = 0.0;
                        let mut dnorm = 0.0;

                        for iref in 0..nref_i {
                            let ngw_i = self.ngw[izp][iref];
                            for igw in 1..=ngw_i {
                                let wf = (igw as Real) * self.wf[izp][jzp];
                                let cn_ref = self.cn[iref][izp];
                                let gw = weight_cn(wf, cn[iat], cn_ref);
                                norm += gw;
                                dnorm += 2.0 * wf * (cn_ref - cn[iat]) * gw;
                            }
                        }
                        norm = 1.0 / norm;

                        for iref in 0..output_refs {
                            let ngw_i = self.ngw[izp][iref];
                            let mut expw = 0.0;
                            let mut expd = 0.0;

                            for igw in 1..=ngw_i {
                                let wf = (igw as Real) * self.wf[izp][jzp];
                                let cn_ref = self.cn[iref][izp];
                                let gw = weight_cn(wf, cn[iat], cn_ref);
                                expw += gw;
                                expd += 2.0 * wf * (cn_ref - cn[iat]) * gw;
                            }

                            let mut gwk = expw * norm;
                            if !gwk.is_finite() {
                                gwk = max_cn_reference_weight(iref, nref_i, &self.cn, izp);
                            }
                            let slot = iref * nid + jzp;
                            species_weights[slot] = gwk * charge_scale[iref];
                            species_dq[slot] = gwk * charge_derivative[iref];

                            let mut dgwk = norm * (expd - expw * dnorm * norm);
                            if !dgwk.is_finite() {
                                dgwk = 0.0;
                            }
                            species_dcn[slot] = dgwk * charge_scale[iref];
                        }
                    }
                }

                // For fixed (reference, center), `jat` is contiguous in the
                // output. Expand the species table in that order so the
                // mandatory O(natom²) writes stay linear.
                for iref in 0..output_refs {
                    let species_row = iref * nid;
                    for jat in 0..nat {
                        let slot = species_row + element_indices[jat];
                        gwvec[[iref, iat, jat]] = species_weights[slot];
                        gwdcn[[iref, iat, jat]] = species_dcn[slot];
                        gwdq[[iref, iat, jat]] = species_dq[slot];
                    }
                }
            }
        } else {
            gwvec.fill(0.0);

            let mut species_weights = vec![0.0; mref * nid];
            let mut charge_scale = vec![0.0; mref];

            for iat in 0..nat {
                let izp = element_indices[iat];
                let nref_i = self.ref_count[izp];
                let output_refs = nref_i;
                let [aa, ba, ca, da] = self.tanh_params[izp];
                let q_mod = q[iat];

                // SI Eq. 167: direct DFT-revD4 partial-charge scaling.
                for iref in 0..output_refs {
                    charge_scale[iref] = zeta_tanh(aa, ba, ca, da, self.q[iref][izp], q_mod);
                }

                if nref_i == 1 {
                    record_partner_species_weight_evaluation();
                    for jzp in 0..nid {
                        species_weights[jzp] = charge_scale[0];
                    }
                } else {
                    for jzp in 0..nid {
                        record_partner_species_weight_evaluation();
                        let mut norm = 0.0;

                        for iref in 0..nref_i {
                            let ngw_i = self.ngw[izp][iref];
                            for igw in 1..=ngw_i {
                                let wf = (igw as Real) * self.wf[izp][jzp];
                                let cn_ref = self.cn[iref][izp];
                                norm += weight_cn(wf, cn[iat], cn_ref);
                            }
                        }
                        norm = 1.0 / norm;

                        for iref in 0..output_refs {
                            let ngw_i = self.ngw[izp][iref];
                            let mut expw = 0.0;

                            for igw in 1..=ngw_i {
                                let wf = (igw as Real) * self.wf[izp][jzp];
                                let cn_ref = self.cn[iref][izp];
                                expw += weight_cn(wf, cn[iat], cn_ref);
                            }

                            let mut gwk = expw * norm;
                            if !gwk.is_finite() {
                                gwk = max_cn_reference_weight(iref, nref_i, &self.cn, izp);
                            }
                            species_weights[iref * nid + jzp] = gwk * charge_scale[iref];
                        }
                    }
                }

                for iref in 0..output_refs {
                    let species_row = iref * nid;
                    for jat in 0..nat {
                        gwvec[[iref, iat, jat]] =
                            species_weights[species_row + element_indices[jat]];
                    }
                }
            }
        }
    }

    fn fill_atomic_c6(
        &self,
        structure: &Structure,
        gwvec: &Array3<Real>,
        gwdcn: Option<&Array3<Real>>,
        gwdq: Option<&Array3<Real>>,
        c6: &mut Array2<Real>,
        dc6dcn: Option<&mut Array2<Real>>,
        dc6dq: Option<&mut Array2<Real>>,
    ) {
        let nat = structure.natoms;
        let element_indices = self.element_indices(structure);
        assert_eq!(
            gwvec.dim().1,
            nat,
            "DFT-revD4 C6 weights have the wrong center-atom count"
        );
        assert_eq!(
            gwvec.dim().2,
            nat,
            "DFT-revD4 C6 weights have the wrong partner-atom count"
        );
        assert_eq!(
            c6.dim(),
            (nat, nat),
            "DFT-revD4 C6 output has the wrong shape"
        );
        let derivatives = [
            gwdcn.is_some(),
            gwdq.is_some(),
            dc6dcn.is_some(),
            dc6dq.is_some(),
        ];
        assert!(
            derivatives.iter().all(|&present| present == derivatives[0]),
            "DFT-revD4 C6 derivatives must be supplied as a complete set"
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
                            let gw_i = gwvec[[iref, iat, jat]];
                            let gw_j = gwvec[[jref, jat, iat]];

                            dc6_val += gw_i * gw_j * refc6;
                            dc6dcni_val += gwdcn[[iref, iat, jat]] * gw_j * refc6;
                            dc6dcnj_val += gw_i * gwdcn[[jref, jat, iat]] * refc6;
                            dc6dqi_val += gwdq[[iref, iat, jat]] * gw_j * refc6;
                            dc6dqj_val += gw_i * gwdq[[jref, jat, iat]] * refc6;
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
                            dc6_val += gwvec[[iref, iat, jat]] * gwvec[[jref, jat, iat]] * refc6;
                        }
                    }

                    c6[[iat, jat]] = dc6_val;
                    c6[[jat, iat]] = dc6_val;
                }
            }
        }
    }
}

/// SI Eq. 167 and decompiled `dftd4_model_utils::zeta_tanh`.
pub fn zeta_tanh(aa: Real, ba: Real, ca: Real, da: Real, qref: Real, qmod: Real) -> Real {
    let numerator = charge_numerator([aa, ba, ca, da], qmod);
    let denominator = charge_numerator([aa, ba, ca, da], qref);
    numerator / denominator
}

/// Charge-dependent numerator of the SI Eq. 167 reference scaling factor.
#[inline]
pub fn charge_numerator([a, b, c, d]: [Real; 4], q: Real) -> Real {
    a + b * (c * q + d).tanh()
}

/// SI Eq. 175 derivative of [`zeta_tanh`] with respect to `qmod`.
pub fn dzeta_tanh(aa: Real, ba: Real, ca: Real, da: Real, qref: Real, qmod: Real) -> Real {
    let denominator = charge_numerator([aa, ba, ca, da], qref);
    let sech = 1.0 / (ca * qmod + da).cosh();
    ba * ca * sech * sech / denominator
}

fn validate_atomic_number(atomic_number: u8, symbol: &str) {
    if atomic_number == 0 || atomic_number as usize > data::SUPPORTED_MAX_ELEM {
        panic!(
            "g-xTB DFT-revD4 supports elements 1..={}, got '{}' (Z={})",
            data::SUPPORTED_MAX_ELEM,
            symbol,
            atomic_number
        );
    }
}

#[inline]
fn element_index(atomic_number: u8) -> usize {
    atomic_number as usize - 1
}

fn set_refgw_gxtb(element_idx: usize, nref: usize) -> Vec<usize> {
    let mut cn_count = [0usize; 20];
    cn_count[0] = 1;

    for iref in 0..nref {
        let icn = data::REFCN[element_idx][iref].round() as isize;
        assert!(
            (0..cn_count.len() as isize).contains(&icn),
            "g-xTB DFT-revD4 reference CN index is out of range"
        );
        let icn = icn as usize;
        cn_count[icn] += 1;
    }

    let mut ngw = vec![0; nref];
    for iref in 0..nref {
        let icn = data::REFCN[element_idx][iref].round() as isize;
        assert!(
            (0..cn_count.len() as isize).contains(&icn),
            "g-xTB DFT-revD4 reference CN index is out of range"
        );
        let icn = icn as usize;
        let count = cn_count[icn];
        ngw[iref] = count * (count + 1) / 2;
    }
    ngw
}

fn set_refalpha_gxtb(
    aiw: &mut [Vec<Vec<Real>>],
    species_idx: usize,
    element_idx: usize,
    nref: usize,
) {
    for iref in 0..nref {
        let secondary_system = data::REFSYS[element_idx][iref];
        if secondary_system == 0 {
            continue;
        }
        let secondary_idx = secondary_system - 1;
        let [aa, ba, ca, da] = data::TANH_PARAMS[secondary_idx];

        // The closed x64 `set_refalpha_gxtb_num_` calls Eq. 167 with qref=0
        // and qmod=`GXTBH` for the secondary hydrogen-removal correction.
        let z = zeta_tanh(aa, ba, ca, da, 0.0, data::GXTBH[element_idx][iref]);
        let sec_scale = data::SSCALE[secondary_idx];
        let ascale = data::ASCALE[element_idx][iref];
        let hcount = data::HCOUNT[element_idx][iref];

        let reference = crate::reference_data::alpha_row(element_idx + 1, iref);
        for (k, aiw_k) in aiw.iter_mut().enumerate().take(data::N_FREQ) {
            let secondary_aiw = sec_scale * data::SECAIW[secondary_idx][k] * z;
            let val = ascale * (reference[k] - hcount * secondary_aiw);
            aiw_k[iref][species_idx] = val.max(0.0);
        }
    }
}

fn max_cn_reference_weight(iref: usize, nref: usize, cn: &[Vec<Real>], element_idx: usize) -> Real {
    let mut maxcn: Real = 0.0;
    for jref in 0..nref {
        maxcn = maxcn.max(cn[jref][element_idx]);
    }
    if (maxcn - cn[iref][element_idx]).abs() < 1e-12 {
        1.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Element, Point3, Structure};

    fn water() -> Structure {
        Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.8, 0.0, 0.0),
                Point3::new(-1.8, 0.0, 0.0),
            ],
        )
        .unwrap()
    }

    fn assert_equal_hydrogen_partner_slices(values: &Array3<Real>) {
        for iref in 0..values.shape()[0] {
            for iat in 0..values.shape()[1] {
                assert_eq!(
                    values[[iref, iat, 1]].to_bits(),
                    values[[iref, iat, 2]].to_bits(),
                    "equal partner species must receive bitwise-identical values"
                );
            }
        }
    }

    #[test]
    fn reference_weights_evaluate_once_per_center_and_partner_species() {
        let structure = water();
        let model = RevD4Model::new(&structure);
        let cn = [1.9971068948466963, 0.9985534474233482, 0.9985534474233482];
        let q = [-0.6553084518194194, 0.3276542259097073, 0.32765422590970616];
        let mut weights = Array3::zeros((model.max_reference_count(), 3, 3));

        reset_partner_species_weight_evaluation_count_for_tests();
        model.fill_reference_weights(&structure, &cn, &q, &mut weights, None, None);

        assert_eq!(
            partner_species_weight_evaluation_count_for_tests(),
            structure.natoms * model.unique_vec.len()
        );
        assert_equal_hydrogen_partner_slices(&weights);
    }

    #[test]
    fn reference_weight_derivatives_reuse_partner_species_results() {
        let structure = water();
        let model = RevD4Model::new(&structure);
        let cn = [1.9971068948466963, 0.9985534474233482, 0.9985534474233482];
        let q = [-0.6553084518194194, 0.3276542259097073, 0.32765422590970616];
        let mut weights = Array3::zeros((model.max_reference_count(), 3, 3));
        let mut dcn = Array3::zeros((model.max_reference_count(), 3, 3));
        let mut dq = Array3::zeros((model.max_reference_count(), 3, 3));

        reset_partner_species_weight_evaluation_count_for_tests();
        model.fill_reference_weights(
            &structure,
            &cn,
            &q,
            &mut weights,
            Some(&mut dcn),
            Some(&mut dq),
        );

        assert_eq!(
            partner_species_weight_evaluation_count_for_tests(),
            structure.natoms * model.unique_vec.len()
        );
        assert_equal_hydrogen_partner_slices(&weights);
        assert_equal_hydrogen_partner_slices(&dcn);
        assert_equal_hydrogen_partner_slices(&dq);
    }

    #[test]
    fn single_reference_centers_skip_partner_species_evaluations() {
        let structure = Structure::new(
            vec![Element::Cerium, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(4.0, 0.0, 0.0)],
        )
        .unwrap();
        let model = RevD4Model::new(&structure);
        assert_eq!(model.ref_count, vec![1, 4]);
        let cn = [12.755732583861244, 3.905264172164327];
        let q = [0.0, 0.0];
        let mut weights = Array3::zeros((model.max_reference_count(), 2, 2));

        reset_partner_species_weight_evaluation_count_for_tests();
        model.fill_reference_weights(&structure, &cn, &q, &mut weights, None, None);

        assert_eq!(
            partner_species_weight_evaluation_count_for_tests(),
            1 + model.unique_vec.len(),
            "Ce is partner-independent; multi-reference O still evaluates each species"
        );
        assert_eq!(weights[[0, 0, 0]].to_bits(), weights[[0, 0, 1]].to_bits());
    }
}

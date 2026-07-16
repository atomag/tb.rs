//! g-xTB D4S-rev dispersion model implementation.
//!
//! g-xTB SI Sec. 1.17 defines DFT-revD4 as the D4S-like dispersion model
//! used by g-xTB.  The closed x64 objects provide the reference tables and
//! confirm that the charge-dependent polarizability scaling is the SI Eq. 167
//! tanh ratio, with the derivative in Eq. 175.

use crate::model::d4::{trapzd, weight_cn};
use crate::model::d4srev_data;
use crate::model::r#type::DispersionModel;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, Array3};

/// g-xTB D4S-rev dispersion model to evaluate C6 coefficients.
#[derive(Debug)]
pub struct GxtbD4SRevModel {
    /// Number of atoms coupled by pairwise parameters.
    pub ncoup: usize,
    /// Pairwise weighting factors for CN interpolation.
    pub wf: Vec<Vec<Real>>,
    /// Unique element atomic numbers in first-appearance order.
    pub unique_vec: Vec<u8>,
    /// D4S-rev covalent radii for coordination number.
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
    /// Reference dynamic polarizabilities (aiw[23][nref][nid]) (Fortran order).
    pub aiw: Vec<Vec<Vec<Real>>>,
    /// Reference C6 coefficients [isp][jsp][iref][jref].
    pub c6: Vec<Vec<Vec<Vec<Real>>>>,
}

impl GxtbD4SRevModel {
    /// Create the g-xTB D4S-rev reference model for a structure.
    pub fn new(structure: &Structure) -> Self {
        Self::new_d4srev_model(structure)
    }

    /// Create the g-xTB D4S-rev reference model for a structure.
    ///
    /// Reference: closed x64 `dftd4_model_d4srev::new_d4srev_model`.
    pub fn new_d4srev_model(structure: &Structure) -> Self {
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
            rcov.push((4.0 / 3.0) * d4srev_data::COVALENT_RAD_2009[element_idx]);
            en.push(d4srev_data::PAULING_EN[element_idx]);
            // The stored table is the raw <r4>/<r2> value.  The model keeps
            // dftd4's transformed radius sqrt(0.5 * raw * sqrt(Z)), which is
            // what get_2b_rdamp/get_3b_rdamp contract pairwise.
            r4r2.push(
                (0.5 * d4srev_data::R4_OVER_R2[element_idx] * (atomic_number as Real).sqrt())
                    .sqrt(),
            );
            tanh_params.push(d4srev_data::TANH_PARAMS[element_idx]);

            let nref = d4srev_data::REFN[element_idx];
            ref_count.push(nref);
            ngw.push(set_refgw_gxtb(element_idx, nref));
        }

        let mref = *ref_count.iter().max().unwrap_or(&1);
        let mut cn = vec![vec![0.0; nid]; mref];
        let mut q = vec![vec![0.0; nid]; mref];
        let mut aiw = vec![vec![vec![0.0; nid]; mref]; d4srev_data::N_FREQ];

        for (isp, &atomic_number) in unique_vec.iter().enumerate() {
            let element_idx = element_index(atomic_number);
            let nref = ref_count[isp];

            for iref in 0..nref {
                cn[iref][isp] = d4srev_data::REFCOVCN[element_idx][iref];
                q[iref][isp] = d4srev_data::GXTBQ[element_idx][iref];
            }
            set_refalpha_gxtb(&mut aiw, isp, element_idx, nref);
        }

        let mut wf = vec![vec![0.0; nid]; nid];
        for (isp, &atomic_i) in unique_vec.iter().enumerate() {
            let idx_i = element_index(atomic_i);
            for (jsp, &atomic_j) in unique_vec.iter().enumerate() {
                let idx_j = element_index(atomic_j);
                wf[isp][jsp] = d4srev_data::WEIGHT_FACTORS[idx_i][idx_j];
            }
        }

        let mut c6 = Vec::new();
        precompute_c6_fortran(&mut c6, &aiw, &ref_count, mref, nid);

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

    /// Get maximum reference count across all elements.
    pub fn get_max_ref(&self) -> usize {
        *self.ref_count.iter().max().unwrap_or(&1)
    }

    /// Get number of references for a specific element index.
    pub fn get_ref_count(&self, element_idx: usize) -> usize {
        if element_idx < self.ref_count.len() {
            self.ref_count[element_idx]
        } else {
            0
        }
    }

    /// Get reference C6 coefficient.
    pub fn get_c6_ref(&self, isp: usize, jsp: usize, iref: usize, jref: usize) -> Real {
        if isp < self.c6.len()
            && jsp < self.c6[isp].len()
            && iref < self.c6[isp][jsp].len()
            && jref < self.c6[isp][jsp][iref].len()
        {
            self.c6[isp][jsp][iref][jref]
        } else {
            0.0
        }
    }

    /// Calculate atomic polarizabilities from pairwise D4S-rev reference weights.
    pub fn get_polarizabilities(
        &self,
        structure: &Structure,
        coordination_numbers: &[Real],
        charges: &[Real],
    ) -> Vec<Real> {
        let nat = structure.natoms;
        let mref = self.get_max_ref();
        let mut gwvec = Array3::zeros((mref, nat, nat));
        self.weight_references(
            structure,
            coordination_numbers,
            charges,
            &mut gwvec,
            None,
            None,
        );

        let (_, element_indices) = self.get_element_indices_arrays(structure);
        let mut alpha = vec![0.0; nat];
        for iat in 0..nat {
            let izp = element_indices[iat];
            let nref_i = self.ref_count[izp];
            for iref in 0..nref_i.min(mref) {
                alpha[iat] += gwvec[[iref, iat, iat]] * self.aiw[0][iref][izp];
            }
        }
        alpha
    }

    fn get_element_indices_arrays(&self, structure: &Structure) -> (Vec<u8>, Vec<usize>) {
        let element_indices = structure
            .elements
            .iter()
            .map(|e| {
                self.unique_vec
                    .iter()
                    .position(|&x| x == e.atomic_number())
                    .unwrap_or(0)
            })
            .collect();

        (self.unique_vec.clone(), element_indices)
    }
}

impl DispersionModel for GxtbD4SRevModel {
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
        gwvec: &mut Array3<Real>,
        gwdcn: Option<&mut Array3<Real>>,
        gwdq: Option<&mut Array3<Real>>,
    ) {
        let nat = structure.natoms;
        let mref = gwvec.shape()[0];
        let (unique_vec, element_indices) = self.get_element_indices_arrays(structure);
        let nid = unique_vec.len();

        if gwdcn.is_some() && gwdq.is_some() {
            let gwdcn = gwdcn.unwrap();
            let gwdq = gwdq.unwrap();

            gwvec.fill(0.0);
            gwdcn.fill(0.0);
            gwdq.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];
                if izp >= nid {
                    continue;
                }

                for jat in 0..nat {
                    let jzp = element_indices[jat];
                    let nref_i = self.ref_count[izp];
                    if nref_i == 1 {
                        // SI Eq. 165: with one reference, the normalized CN
                        // weight is identically one and its CN derivative is
                        // identically zero.  Evaluate that identity directly;
                        // forming exp/sum(exp) at large CN otherwise turns an
                        // exact cancellation into a large roundoff artifact.
                        let [aa, ba, ca, da] = self.tanh_params[izp];
                        let q_ref = self.q[0][izp];
                        let q_mod = q[iat];
                        gwvec[[0, iat, jat]] = zeta_tanh(aa, ba, ca, da, q_ref, q_mod);
                        gwdq[[0, iat, jat]] = dzeta_tanh(aa, ba, ca, da, q_ref, q_mod);
                        gwdcn[[0, iat, jat]] = 0.0;
                        continue;
                    }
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

                    for iref in 0..nref_i.min(mref) {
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

                        // SI Eq. 167 and Eq. 175: D4S-rev uses direct tanh
                        // scaling in partial-charge space, not the D4 zeff shift.
                        let [aa, ba, ca, da] = self.tanh_params[izp];
                        let q_ref = self.q[iref][izp];
                        let q_mod = q[iat];
                        let z = zeta_tanh(aa, ba, ca, da, q_ref, q_mod);
                        let dz = dzeta_tanh(aa, ba, ca, da, q_ref, q_mod);

                        gwvec[[iref, iat, jat]] = gwk * z;
                        gwdq[[iref, iat, jat]] = gwk * dz;

                        let mut dgwk = norm * (expd - expw * dnorm * norm);
                        if !dgwk.is_finite() {
                            dgwk = 0.0;
                        }
                        gwdcn[[iref, iat, jat]] = dgwk * z;
                    }
                }
            }
        } else {
            gwvec.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];
                if izp >= nid {
                    continue;
                }

                for jat in 0..nat {
                    let jzp = element_indices[jat];
                    let nref_i = self.ref_count[izp];
                    if nref_i == 1 {
                        let [aa, ba, ca, da] = self.tanh_params[izp];
                        let q_ref = self.q[0][izp];
                        gwvec[[0, iat, jat]] = zeta_tanh(aa, ba, ca, da, q_ref, q[iat]);
                        continue;
                    }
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

                    for iref in 0..nref_i.min(mref) {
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

                        let [aa, ba, ca, da] = self.tanh_params[izp];
                        let q_ref = self.q[iref][izp];
                        let q_mod = q[iat];
                        gwvec[[iref, iat, jat]] = gwk * zeta_tanh(aa, ba, ca, da, q_ref, q_mod);
                    }
                }
            }
        }
    }

    fn get_atomic_c6(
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
        let (unique_vec, element_indices) = self.get_element_indices_arrays(structure);
        let nid = unique_vec.len();

        if gwdcn.is_some() && gwdq.is_some() && dc6dcn.is_some() && dc6dq.is_some() {
            let gwdcn = gwdcn.unwrap();
            let gwdq = gwdq.unwrap();
            let dc6dcn = dc6dcn.unwrap();
            let dc6dq = dc6dq.unwrap();

            c6.fill(0.0);
            dc6dcn.fill(0.0);
            dc6dq.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];
                if izp >= nid {
                    continue;
                }
                let nref_i = self.ref_count[izp];

                for jat in 0..=iat {
                    let jzp = element_indices[jat];
                    if jzp >= nid {
                        continue;
                    }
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
                if izp >= nid {
                    continue;
                }
                let nref_i = self.ref_count[izp];

                for jat in 0..=iat {
                    let jzp = element_indices[jat];
                    if jzp >= nid {
                        continue;
                    }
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
    let numerator = aa + ba * (ca * qmod + da).tanh();
    let denominator = aa + ba * (ca * qref + da).tanh();
    numerator / denominator
}

/// SI Eq. 175 derivative of [`zeta_tanh`] with respect to `qmod`.
pub fn dzeta_tanh(aa: Real, ba: Real, ca: Real, da: Real, qref: Real, qmod: Real) -> Real {
    let denominator = aa + ba * (ca * qref + da).tanh();
    let sech = 1.0 / (ca * qmod + da).cosh();
    ba * ca * sech * sech / denominator
}

fn validate_atomic_number(atomic_number: u8, symbol: &str) {
    if atomic_number == 0 || atomic_number as usize > d4srev_data::SUPPORTED_MAX_ELEM {
        panic!(
            "g-xTB D4S-rev supports elements 1..={}, got '{}' (Z={})",
            d4srev_data::SUPPORTED_MAX_ELEM,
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
        let icn = d4srev_data::REFCN[element_idx][iref].round() as isize;
        let icn = icn.clamp(0, (cn_count.len() - 1) as isize) as usize;
        cn_count[icn] += 1;
    }

    let mut ngw = vec![0; nref];
    for iref in 0..nref {
        let icn = d4srev_data::REFCN[element_idx][iref].round() as isize;
        let icn = icn.clamp(0, (cn_count.len() - 1) as isize) as usize;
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
        let secondary_system = d4srev_data::REFSYS[element_idx][iref];
        if secondary_system == 0 {
            continue;
        }
        let secondary_idx = secondary_system - 1;
        let [aa, ba, ca, da] = d4srev_data::TANH_PARAMS[secondary_idx];

        // The closed x64 `set_refalpha_gxtb_num_` calls Eq. 167 with qref=0
        // and qmod=`GXTBH` for the secondary hydrogen-removal correction.
        let z = zeta_tanh(aa, ba, ca, da, 0.0, d4srev_data::GXTBH[element_idx][iref]);
        let sec_scale = d4srev_data::SSCALE[secondary_idx];
        let ascale = d4srev_data::ASCALE[element_idx][iref];
        let hcount = d4srev_data::HCOUNT[element_idx][iref];

        for (k, aiw_k) in aiw.iter_mut().enumerate().take(d4srev_data::N_FREQ) {
            let secondary_aiw = sec_scale * d4srev_data::SECAIW[secondary_idx][k] * z;
            let val =
                ascale * (d4srev_data::ALPHAIW[element_idx][iref][k] - hcount * secondary_aiw);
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

fn precompute_c6_fortran(
    c6: &mut Vec<Vec<Vec<Vec<Real>>>>,
    aiw: &[Vec<Vec<Real>>],
    ref_count: &[usize],
    mref: usize,
    nid: usize,
) {
    let thopi = 3.0 / std::f64::consts::PI;
    *c6 = vec![vec![vec![vec![0.0; mref]; mref]; nid]; nid];

    for isp in 0..nid {
        let nref_i = ref_count[isp];
        for jsp in 0..nid {
            let nref_j = ref_count[jsp];
            for iref in 0..nref_i {
                for jref in 0..nref_j {
                    let mut pol_product = [0.0; d4srev_data::N_FREQ];
                    for k in 0..d4srev_data::N_FREQ {
                        pol_product[k] = aiw[k][iref][isp] * aiw[k][jref][jsp];
                    }
                    let c6_val = thopi * trapzd(&pol_product);
                    c6[isp][jsp][iref][jref] = c6_val;
                    c6[jsp][isp][jref][iref] = c6_val;
                }
            }
        }
    }
}

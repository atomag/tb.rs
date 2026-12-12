//! g-xTB DFT-revD4 model implementation.
//!
//! g-xTB SI Sec. 1.17 defines DFT-revD4 as the D4S-like dispersion model
//! used by g-xTB.  The closed x64 objects provide the reference tables and
//! confirm that the charge-dependent polarizability scaling is the SI Eq. 167
//! tanh ratio, with the derivative in Eq. 175.

use super::common::ReferenceFloat;
use super::rev_data as data;
use crate::d4::{precompute_reference_c6, DispersionModel, Real, Structure};
use ndarray::{Array2, Array3};

const MAX_STACK_REF: usize = 64;

mod resident;
pub use resident::ResidentReferences;

#[inline]
fn record_partner_species_weight_evaluation() {}

/// g-xTB DFT-revD4 model to evaluate C6 coefficients.
#[derive(Debug)]
pub struct RevD4Model {
    /// Number of atoms coupled by pairwise parameters.
    pub ncoup: usize,
    /// Maximum reference count across all unique species.
    pub mref: usize,
    /// Pairwise weighting factors for CN interpolation, flat `[isp * nsp + jsp]`.
    pub wf: Vec<Real>,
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
    /// Number of Gaussian weights for each reference, flat `[isp * mref + iref]`.
    pub ngw: Vec<usize>,
    /// Reference coordination numbers, flat `[isp * mref + iref]`.
    pub cn: Vec<Real>,
    /// g-xTB reference partial charges, flat `[isp * mref + iref]`.
    pub q: Vec<Real>,
    /// Reference dynamic polarizabilities, flat `[(isp * mref + iref) * 23 + freq]`.
    pub aiw: Vec<Real>,
    /// Reference C6 coefficients, flat `((isp * nsp + jsp) * mref + iref) * mref + jref`.
    pub c6: Vec<Real>,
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

        for &atomic_number in &unique_vec {
            let element_idx = element_index(atomic_number);
            rcov.push(CN_RADII[element_idx]);
            en.push(data::PAULING_EN[element_idx]);
            // The stored table is the raw <r4>/<r2> value.  The model keeps
            // dftd4's transformed radius sqrt(0.5 * raw * sqrt(Z)), which is
            // what get_2b_rdamp/get_3b_rdamp contract pairwise.
            r4r2.push(
                (0.5 * data::R4_OVER_R2[element_idx] * (atomic_number as Real).sqrt()).sqrt(),
            );
            tanh_params.push(data::TANH_PARAMS[element_idx]);
            ref_count.push(data::REFN[element_idx]);
        }

        let mref = ref_count.iter().copied().max().unwrap_or(0);
        let mut ngw = vec![0usize; nid * mref];
        let mut cn = vec![0.0; nid * mref];
        let mut q = vec![0.0; nid * mref];
        let mut aiw = vec![0.0; nid * mref * data::N_FREQ];

        for (isp, &atomic_number) in unique_vec.iter().enumerate() {
            let element_idx = element_index(atomic_number);
            let nref = ref_count[isp];
            let base = isp * mref;

            ngw[base..base + nref].copy_from_slice(&GAUSSIAN_COUNTS[element_idx][..nref]);
            for iref in 0..nref {
                cn[base + iref] = data::REFCOVCN[element_idx][iref];
                q[base + iref] = data::GXTBQ[element_idx][iref];
            }
            set_refalpha_gxtb(&mut aiw[base * data::N_FREQ..], element_idx, nref);
        }

        let mut wf = vec![0.0; nid * nid];
        for (isp, &atomic_i) in unique_vec.iter().enumerate() {
            for (jsp, &atomic_j) in unique_vec.iter().enumerate() {
                wf[isp * nid + jsp] =
                    crate::d4::data::wfpair::get_wfpair_val(atomic_i.into(), atomic_j.into());
            }
        }

        let c6 = precompute_reference_c6(&aiw, &ref_count, mref);

        Self {
            ncoup: structure.natoms,
            mref,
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
    #[inline]
    pub fn max_reference_count(&self) -> usize {
        self.mref
    }

    /// Return the reference count for a species index.
    #[inline]
    pub fn reference_count(&self, element_idx: usize) -> usize {
        self.ref_count[element_idx]
    }

    /// Flat contiguous `mref x mref` row-major reference C6 block for species pair `(isp, jsp)`.
    #[inline]
    pub fn c6_block(&self, isp: usize, jsp: usize) -> &[Real] {
        let nsp = self.unique_vec.len();
        let stride = self.mref * self.mref;
        let base = (isp * nsp + jsp) * stride;
        &self.c6[base..base + stride]
    }

    /// Reference coordination number for species `isp` and reference `iref`.
    #[inline]
    pub fn ref_cn(&self, isp: usize, iref: usize) -> Real {
        self.cn[isp * self.mref + iref]
    }

    /// Reference partial charge for species `isp` and reference `iref`.
    #[inline]
    pub fn ref_q(&self, isp: usize, iref: usize) -> Real {
        self.q[isp * self.mref + iref]
    }

    /// Gaussian multiplicity for species `isp` and reference `iref`.
    #[inline]
    pub fn ref_ngw(&self, isp: usize, iref: usize) -> usize {
        self.ngw[isp * self.mref + iref]
    }

    /// Pairwise CN-interpolation weighting factor for species pair `(isp, jsp)`.
    #[inline]
    pub fn ref_wf(&self, isp: usize, jsp: usize) -> Real {
        self.wf[isp * self.unique_vec.len() + jsp]
    }

    /// Return one reference C6 coefficient.
    #[inline]
    pub fn reference_c6(&self, isp: usize, jsp: usize, iref: usize, jref: usize) -> Real {
        let nsp = self.unique_vec.len();
        let mref = self.mref;
        self.c6[((isp * nsp + jsp) * mref + iref) * mref + jref]
    }

    /// Contract per-atom contiguous reference weights `wi` and `wj` against the
    /// `(isp, jsp)` reference C6 block.
    #[inline]
    pub fn pair_c6_flat(&self, isp: usize, jsp: usize, wi: &[Real], wj: &[Real]) -> Real {
        let ni = self.ref_count[isp];
        let nj = self.ref_count[jsp];
        let mref = self.mref;
        let block = self.c6_block(isp, jsp);
        let wj = &wj[..nj];
        let mut c6 = 0.0;
        for iref in 0..ni {
            let row = &block[iref * mref..iref * mref + nj];
            let mut sw = 0.0;
            for jref in 0..nj {
                sw += row[jref] * wj[jref];
            }
            c6 += wi[iref] * sw;
        }
        c6
    }

    /// Contract per-atom contiguous reference weights `(wi, wj)` and derivatives
    /// `(di, dj)` against the `(isp, jsp)` reference C6 block, returning
    /// `(c6, sum di*wj*C, sum wi*dj*C)`.
    #[inline]
    pub fn pair_c6_deriv_flat(
        &self,
        isp: usize,
        jsp: usize,
        wi: &[Real],
        di: &[Real],
        wj: &[Real],
        dj: &[Real],
    ) -> (Real, Real, Real) {
        let ni = self.ref_count[isp];
        let nj = self.ref_count[jsp];
        let mref = self.mref;
        let block = self.c6_block(isp, jsp);
        let wj = &wj[..nj];
        let dj = &dj[..nj];
        let mut c6 = 0.0;
        let mut dci = 0.0;
        let mut dcj = 0.0;
        for iref in 0..ni {
            let row = &block[iref * mref..iref * mref + nj];
            let mut sw = 0.0;
            let mut sd = 0.0;
            for jref in 0..nj {
                let c = row[jref];
                sw += c * wj[jref];
                sd += c * dj[jref];
            }
            let w_i = wi[iref];
            c6 += w_i * sw;
            dci += di[iref] * sw;
            dcj += w_i * sd;
        }
        (c6, dci, dcj)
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
                alpha[iat] += gwvec[[iref, iat, iat]] * self.reference_polarizability(0, iref, izp);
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

    fn c6_block(&self, isp: usize, jsp: usize) -> &[Real] {
        self.c6_block(isp, jsp)
    }

    fn ref_cn(&self, isp: usize, iref: usize) -> Real {
        self.ref_cn(isp, iref)
    }

    fn ref_q(&self, isp: usize, iref: usize) -> Real {
        self.ref_q(isp, iref)
    }

    fn ref_ngw(&self, isp: usize, iref: usize) -> usize {
        self.ref_ngw(isp, iref)
    }

    fn ref_wf(&self, isp: usize, jsp: usize) -> Real {
        self.ref_wf(isp, jsp)
    }

    fn reference_polarizability(
        &self,
        frequency_idx: usize,
        reference_idx: usize,
        element_idx: usize,
    ) -> Real {
        self.aiw[(element_idx * self.mref + reference_idx) * data::N_FREQ + frequency_idx]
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
        let n_buf = self.mref;

        let mut expw_stack = [0.0; MAX_STACK_REF];
        let mut expd_stack = [0.0; MAX_STACK_REF];
        let mut heap = if n_buf > MAX_STACK_REF {
            vec![0.0; 2 * n_buf]
        } else {
            Vec::new()
        };
        let (expw_buf, expd_buf) = if n_buf <= MAX_STACK_REF {
            (&mut expw_stack[..n_buf], &mut expd_stack[..n_buf])
        } else {
            heap.split_at_mut(n_buf)
        };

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
                let base = izp * self.mref;
                let cn_refs = &self.cn[base..base + nref_i];
                let q_refs = &self.q[base..base + nref_i];
                let ngw_refs = &self.ngw[base..base + nref_i];
                let params = self.tanh_params[izp];
                let [_, ba, ca, da] = params;
                let q_mod = q[iat];

                // SI Eq. 167 and Eq. 175: evaluate q_mod numerator and derivative once per atom.
                let arg_mod = ca * q_mod + da;
                let num_mod = charge_numerator(params, q_mod);
                let sech = 1.0 / arg_mod.cosh();
                let dnum_mod = ba * ca * sech * sech;
                for iref in 0..nref_i {
                    let inv_denom = 1.0 / charge_numerator(params, q_refs[iref]);
                    charge_scale[iref] = num_mod * inv_denom;
                    charge_derivative[iref] = dnum_mod * inv_denom;
                }

                if nref_i == 1 {
                    record_partner_species_weight_evaluation();
                    for jzp in 0..nid {
                        species_weights[jzp] = charge_scale[0];
                        species_dcn[jzp] = 0.0;
                        species_dq[jzp] = charge_derivative[0];
                    }
                } else {
                    for jzp in 0..nid {
                        record_partner_species_weight_evaluation();
                        let wf0 = self.ref_wf(izp, jzp);
                        let mut norm = 0.0;
                        let mut dnorm = 0.0;

                        for iref in 0..nref_i {
                            let ngw_i = ngw_refs[iref];
                            let cn_ref = cn_refs[iref];
                            let diff = cn[iat] - cn_ref;
                            let wf_d2 = wf0 * diff * diff;
                            let mut expw = 0.0;
                            let mut expk = 0.0;
                            if ngw_i >= 1 {
                                let q_step = (-wf_d2).exp();
                                let mut gk = q_step;
                                expw = gk;
                                expk = gk;
                                for igw in 2..=ngw_i {
                                    gk *= q_step;
                                    expw += gk;
                                    expk += (igw as Real) * gk;
                                }
                            }
                            expw_buf[iref] = expw;
                            let expd = 2.0 * wf0 * (cn_ref - cn[iat]) * expk;
                            expd_buf[iref] = expd;
                            norm += expw;
                            dnorm += expd;
                        }
                        let inv_norm = 1.0 / norm;

                        for iref in 0..nref_i {
                            let mut gwk = expw_buf[iref] * inv_norm;
                            if !gwk.is_finite() {
                                gwk = max_cn_reference_weight(iref, cn_refs);
                            }
                            let slot = iref * nid + jzp;
                            species_weights[slot] = gwk * charge_scale[iref];
                            species_dq[slot] = gwk * charge_derivative[iref];

                            let mut dgwk = inv_norm * (expd_buf[iref] - gwk * dnorm);
                            if !dgwk.is_finite() {
                                dgwk = 0.0;
                            }
                            species_dcn[slot] = dgwk * charge_scale[iref];
                        }
                    }
                }

                for iref in 0..nref_i {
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
                let base = izp * self.mref;
                let cn_refs = &self.cn[base..base + nref_i];
                let q_refs = &self.q[base..base + nref_i];
                let ngw_refs = &self.ngw[base..base + nref_i];
                let params = self.tanh_params[izp];
                let num_mod = charge_numerator(params, q[iat]);

                for iref in 0..nref_i {
                    charge_scale[iref] = num_mod / charge_numerator(params, q_refs[iref]);
                }

                if nref_i == 1 {
                    record_partner_species_weight_evaluation();
                    for jzp in 0..nid {
                        species_weights[jzp] = charge_scale[0];
                    }
                } else {
                    for jzp in 0..nid {
                        record_partner_species_weight_evaluation();
                        let wf0 = self.ref_wf(izp, jzp);
                        let mut norm = 0.0;

                        for iref in 0..nref_i {
                            let ngw_i = ngw_refs[iref];
                            let cn_ref = cn_refs[iref];
                            let diff = cn[iat] - cn_ref;
                            let wf_d2 = wf0 * diff * diff;
                            let mut expw = 0.0;
                            if ngw_i >= 1 {
                                let q_step = (-wf_d2).exp();
                                let mut gk = q_step;
                                expw = gk;
                                for _ in 2..=ngw_i {
                                    gk *= q_step;
                                    expw += gk;
                                }
                            }
                            expw_buf[iref] = expw;
                            norm += expw;
                        }
                        let inv_norm = 1.0 / norm;

                        for iref in 0..nref_i {
                            let mut gwk = expw_buf[iref] * inv_norm;
                            if !gwk.is_finite() {
                                gwk = max_cn_reference_weight(iref, cn_refs);
                            }
                            species_weights[iref * nid + jzp] = gwk * charge_scale[iref];
                        }
                    }
                }

                for iref in 0..nref_i {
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
        let mref = self.mref;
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
                    let block = self.c6_block(izp, jzp);
                    let mut dc6_val = 0.0;
                    let mut dc6dcni_val = 0.0;
                    let mut dc6dcnj_val = 0.0;
                    let mut dc6dqi_val = 0.0;
                    let mut dc6dqj_val = 0.0;

                    for iref in 0..nref_i {
                        let row = &block[iref * mref..iref * mref + nref_j];
                        let mut sw_j = 0.0;
                        let mut sdcn_j = 0.0;
                        let mut sdq_j = 0.0;
                        for jref in 0..nref_j {
                            let refc6 = row[jref];
                            sw_j += refc6 * gwvec[[jref, jat, iat]];
                            sdcn_j += refc6 * gwdcn[[jref, jat, iat]];
                            sdq_j += refc6 * gwdq[[jref, jat, iat]];
                        }
                        let gw_i = gwvec[[iref, iat, jat]];
                        dc6_val += gw_i * sw_j;
                        dc6dcni_val += gwdcn[[iref, iat, jat]] * sw_j;
                        dc6dcnj_val += gw_i * sdcn_j;
                        dc6dqi_val += gwdq[[iref, iat, jat]] * sw_j;
                        dc6dqj_val += gw_i * sdq_j;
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
                    let block = self.c6_block(izp, jzp);
                    let mut dc6_val = 0.0;

                    for iref in 0..nref_i {
                        let row = &block[iref * mref..iref * mref + nref_j];
                        let mut sw_j = 0.0;
                        for jref in 0..nref_j {
                            sw_j += row[jref] * gwvec[[jref, jat, iat]];
                        }
                        dc6_val += gwvec[[iref, iat, jat]] * sw_j;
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

// Keep the original rounding of each immutable radius and CN bin before narrowing.
static CN_RADII: [Real; data::SUPPORTED_MAX_ELEM] = {
    let mut radii = data::COVALENT_RAD_2009;
    let mut i = 0;
    while i < radii.len() {
        radii[i] *= 4.0 / 3.0;
        i += 1;
    }
    radii
};

static GAUSSIAN_COUNTS: [[usize; data::MAX_REF]; data::SUPPORTED_MAX_ELEM] = {
    let mut rows = [[0; data::MAX_REF]; data::SUPPORTED_MAX_ELEM];
    let mut i = 0;
    while i < rows.len() {
        let mut counts = [0; 20];
        counts[0] = 1;
        let mut r = 0;
        while r < data::REFN[i] {
            let cn = data::REFCN[i][r];
            assert!(cn > -0.5 && cn < 19.5);
            let base = cn as usize;
            let bin = base + (cn >= base as Real + 0.5) as usize;
            rows[i][r] = bin;
            counts[bin] += 1;
            r += 1;
        }
        r = 0;
        while r < data::REFN[i] {
            let count = counts[rows[i][r]];
            rows[i][r] = count * (count + 1) / 2;
            r += 1;
        }
        i += 1;
    }
    rows
};

fn set_refalpha_gxtb<T: ReferenceFloat>(
    aiw: &mut [T],
    element_idx: usize,
    nref: usize,
) {
    for iref in 0..nref {
        let secondary_system = data::REFSYS[element_idx][iref];
        if secondary_system == 0 {
            continue;
        }
        let secondary_idx = secondary_system - 1;
        let [aa, ba, ca, da] = data::TANH_PARAMS[secondary_idx].map(T::load);

        // The closed x64 `set_refalpha_gxtb_num_` calls Eq. 167 with qref=0
        // and qmod=`GXTBH` for the secondary hydrogen-removal correction.
        let numerator = |q: T| aa + ba * (ca * q + da).tanh();
        let z = numerator(T::load(data::GXTBH[element_idx][iref])) / numerator(T::zero());
        let sec_scale = T::load(data::SSCALE[secondary_idx]);
        let ascale = T::load(data::ASCALE[element_idx][iref]);
        let hcount = T::load(data::HCOUNT[element_idx][iref]);

        let reference = crate::d4::reference_data::alpha_row(element_idx + 1, iref);
        let dst = &mut aiw[iref * data::N_FREQ..][..data::N_FREQ];
        for k in 0..data::N_FREQ {
            let secondary_aiw = sec_scale * T::load(data::SECAIW[secondary_idx][k]) * z;
            let val = ascale * (T::load(reference[k]) - hcount * secondary_aiw);
            dst[k] = val.max(T::zero());
        }
    }
}

fn max_cn_reference_weight(iref: usize, cn_refs: &[Real]) -> Real {
    let mut maxcn: Real = 0.0;
    for &c in cn_refs {
        maxcn = maxcn.max(c);
    }
    if (maxcn - cn_refs[iref]).abs() < 1e-12 {
        1.0
    } else {
        0.0
    }
}

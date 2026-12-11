//! D4S dispersion model implementation.
//!
//! Mirror of `dftd4/src/dftd4/model/d4s.f90`.

use crate::d4::data::wfpair::get_wfpair_val;
use crate::d4::model::d4::{zeta, zeta_dzeta, D4Model, D4QMod};
use crate::d4::model::r#type::DispersionModel;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, Array3};

const MAX_STACK_REF: usize = 64;

/// D4S dispersion model to evaluate C6 coefficients.
#[derive(Debug)]
pub struct D4SModel {
    /// Number of atoms coupled by pairwise parameters.
    pub ncoup: usize,
    /// Charge scaling height.
    pub ga: Real,
    /// Charge scaling steepness.
    pub gc: Real,
    /// Maximum reference count across all unique species.
    pub mref: usize,
    /// Pairwise weighting factors for CN interpolation, flat `[isp * nsp + jsp]`.
    pub wf: Vec<Real>,
    /// Unique element atomic numbers in the order used for internal arrays.
    pub unique_vec: Vec<u8>,
    /// Covalent radii for coordination number.
    pub rcov: Vec<Real>,
    /// Electronegativity.
    pub en: Vec<Real>,
    /// Effective nuclear charges.
    pub zeff: Vec<Real>,
    /// Chemical hardness.
    pub eta: Vec<Real>,
    /// Expectation values for C8 extrapolation.
    pub r4r2: Vec<Real>,
    /// Number of reference systems per element (Fortran: ref(:)).
    pub ref_count: Vec<usize>,
    /// Number of Gaussian weights for each reference, flat `[isp * mref + iref]`.
    pub ngw: Vec<usize>,
    /// Reference coordination numbers, flat `[isp * mref + iref]`.
    pub cn: Vec<Real>,
    /// Reference partial charges, flat `[isp * mref + iref]`.
    pub q: Vec<Real>,
    /// Reference dynamic polarizabilities, flat `[(isp * mref + iref) * 23 + freq]`.
    pub aiw: Vec<Real>,
    /// Reference C6 coefficients, flat `((isp * nsp + jsp) * mref + iref) * mref + jref`.
    pub c6: Vec<Real>,
}

impl D4SModel {
    /// Default maximum charge scaling height.
    pub const GA_DEFAULT: Real = 3.0;
    /// Default charge scaling steepness.
    pub const GC_DEFAULT: Real = 2.0;

    /// Create a D4S model with an explicit charge-scaling family.
    pub fn new(structure: &Structure, qmod: D4QMod) -> Self {
        for element in &structure.elements {
            let atomic_number = element.atomic_number();
            if atomic_number > 103 && atomic_number < 112 {
                panic!(
                    "Structure contains unsupported element '{}'",
                    element.symbol()
                );
            }
        }

        let base = D4Model::new(structure, qmod);

        let nid = base.unique_vec.len();
        let mut wf = vec![0.0; nid * nid];
        for isp in 0..nid {
            let izp = base.unique_vec[isp] as usize;
            for jsp in 0..nid {
                let jzp = base.unique_vec[jsp] as usize;
                wf[isp * nid + jsp] = get_wfpair_val(izp, jzp);
            }
        }

        Self {
            ncoup: structure.natoms,
            ga: base.ga,
            gc: base.gc,
            mref: base.mref,
            wf,
            unique_vec: base.unique_vec,
            rcov: base.rcov,
            en: base.en,
            zeff: base.zeff,
            eta: base.eta,
            r4r2: base.r4r2,
            ref_count: base.ref_count,
            ngw: base.ngw,
            cn: base.cn,
            q: base.q,
            aiw: base.aiw,
            c6: base.c6,
        }
    }

    /// Get maximum reference count across all elements.
    #[inline]
    pub fn max_reference_count(&self) -> usize {
        self.mref
    }

    /// Get number of references for a specific element index.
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

    /// Get reference C6 coefficient.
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
}

impl DispersionModel for D4SModel {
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
        0.5 * self.zeff[element_idx].sqrt() * self.r4r2[element_idx]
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
        self.aiw[(element_idx * self.mref + reference_idx) * 23 + frequency_idx]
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
        assert_eq!(cn.len(), nat, "D4S weights need one CN per atom");
        assert_eq!(q.len(), nat, "D4S weights need one charge per atom");
        assert_eq!(
            gwvec.dim(),
            (mref, nat, nat),
            "D4S weight output has the wrong shape"
        );
        assert!(
            mref >= self.max_reference_count(),
            "D4S weight output has too few reference rows"
        );
        assert_eq!(
            gwdcn.is_some(),
            gwdq.is_some(),
            "D4S weight derivatives must be requested together"
        );
        let element_indices = self.element_indices(structure);
        let nid = self.unique_vec.len();
        let n_buf = self.mref;

        let mut expw_stack = [0.0; MAX_STACK_REF];
        let mut expd_stack = [0.0; MAX_STACK_REF];
        let mut z_stack = [0.0; MAX_STACK_REF];
        let mut dz_stack = [0.0; MAX_STACK_REF];
        let mut heap = if n_buf > MAX_STACK_REF {
            vec![0.0; 4 * n_buf]
        } else {
            Vec::new()
        };
        let (expw_buf, expd_buf, z_buf, dz_buf) = if n_buf <= MAX_STACK_REF {
            (
                &mut expw_stack[..n_buf],
                &mut expd_stack[..n_buf],
                &mut z_stack[..n_buf],
                &mut dz_stack[..n_buf],
            )
        } else {
            let (a, rest) = heap.split_at_mut(n_buf);
            let (b, rest) = rest.split_at_mut(n_buf);
            let (c, d) = rest.split_at_mut(n_buf);
            (a, b, c, d)
        };

        if let (Some(gwdcn), Some(gwdq)) = (gwdcn, gwdq) {
            assert_eq!(
                gwdcn.dim(),
                gwvec.dim(),
                "D4S CN-weight derivative output has the wrong shape"
            );
            assert_eq!(
                gwdq.dim(),
                gwvec.dim(),
                "D4S charge-weight derivative output has the wrong shape"
            );
            gwvec.fill(0.0);
            gwdcn.fill(0.0);
            gwdq.fill(0.0);

            let mut sp_w = vec![0.0; mref * nid];
            let mut sp_dcn = vec![0.0; mref * nid];
            let mut sp_dq = vec![0.0; mref * nid];

            for iat in 0..nat {
                let izp = element_indices[iat];
                let nref_i = self.ref_count[izp];
                let base = izp * self.mref;
                let cn_refs = &self.cn[base..base + nref_i];
                let q_refs = &self.q[base..base + nref_i];
                let ngw_refs = &self.ngw[base..base + nref_i];
                let zi = self.zeff[izp];
                let gi = self.eta[izp] * self.gc;
                let q_mod = q[iat] + zi;

                for iref in 0..nref_i {
                    let (z, dz) = zeta_dzeta(self.ga, gi, q_refs[iref] + zi, q_mod);
                    z_buf[iref] = z;
                    dz_buf[iref] = dz;
                }

                let mut maxcn_cached: Option<Real> = None;
                for jzp in 0..nid {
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
                            let maxcn = *maxcn_cached.get_or_insert_with(|| {
                                cn_refs.iter().copied().fold(0.0_f64, Real::max)
                            });
                            gwk = if (maxcn - cn_refs[iref]).abs() < 1e-12 {
                                1.0
                            } else {
                                0.0
                            };
                        }

                        let slot = iref * nid + jzp;
                        sp_w[slot] = gwk * z_buf[iref];
                        sp_dq[slot] = gwk * dz_buf[iref];

                        let mut dgwk = inv_norm * (expd_buf[iref] - gwk * dnorm);
                        if !dgwk.is_finite() {
                            dgwk = 0.0;
                        }
                        sp_dcn[slot] = dgwk * z_buf[iref];
                    }
                }

                for iref in 0..nref_i {
                    let row = iref * nid;
                    for jat in 0..nat {
                        let slot = row + element_indices[jat];
                        gwvec[[iref, iat, jat]] = sp_w[slot];
                        gwdcn[[iref, iat, jat]] = sp_dcn[slot];
                        gwdq[[iref, iat, jat]] = sp_dq[slot];
                    }
                }
            }
        } else {
            gwvec.fill(0.0);
            let mut sp_w = vec![0.0; mref * nid];

            for iat in 0..nat {
                let izp = element_indices[iat];
                let nref_i = self.ref_count[izp];
                let base = izp * self.mref;
                let cn_refs = &self.cn[base..base + nref_i];
                let q_refs = &self.q[base..base + nref_i];
                let ngw_refs = &self.ngw[base..base + nref_i];
                let zi = self.zeff[izp];
                let gi = self.eta[izp] * self.gc;
                let q_mod = q[iat] + zi;

                for iref in 0..nref_i {
                    z_buf[iref] = zeta(self.ga, gi, q_refs[iref] + zi, q_mod);
                }

                let mut maxcn_cached: Option<Real> = None;
                for jzp in 0..nid {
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
                            let maxcn = *maxcn_cached.get_or_insert_with(|| {
                                cn_refs.iter().copied().fold(0.0_f64, Real::max)
                            });
                            gwk = if (maxcn - cn_refs[iref]).abs() < 1e-12 {
                                1.0
                            } else {
                                0.0
                            };
                        }
                        sp_w[iref * nid + jzp] = gwk * z_buf[iref];
                    }
                }

                for iref in 0..nref_i {
                    let row = iref * nid;
                    for jat in 0..nat {
                        gwvec[[iref, iat, jat]] = sp_w[row + element_indices[jat]];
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
            "D4S C6 weights have the wrong center-atom count"
        );
        assert_eq!(
            gwvec.dim().2,
            nat,
            "D4S C6 weights have the wrong partner-atom count"
        );
        assert_eq!(c6.dim(), (nat, nat), "D4S C6 output has the wrong shape");
        let derivatives = [
            gwdcn.is_some(),
            gwdq.is_some(),
            dc6dcn.is_some(),
            dc6dq.is_some(),
        ];
        assert!(
            derivatives.iter().all(|&present| present == derivatives[0]),
            "D4S C6 derivatives must be supplied as a complete set"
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

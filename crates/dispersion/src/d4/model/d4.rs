//! D4 dispersion model implementation
//!
//! Reference: dftd4/src/dftd4/model.f90
//!
//! This module defines the D4Model struct, which calculates atomic polarizabilities
//! and dispersion coefficients (C6, C8) based on coordination numbers and partial charges.

use crate::d4::model::r#type::DispersionModel;
use crate::d4::param::elements::{get_effective_charge, get_hardness, get_r4r2_val};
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
    /// Maximum reference count across all unique species.
    pub mref: usize,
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

const MAX_STACK_REF: usize = 64;

impl D4Model {
    /// Default maximum charge scaling height
    pub const GA_DEFAULT: Real = 3.0;
    /// Default charge scaling steepness
    pub const GC_DEFAULT: Real = 2.0;
    /// Default weighting factor for coordination number interpolation
    pub const WF_DEFAULT: Real = 6.0;

    /// Create a D4 model with an explicit charge-scaling family and default `(ga, gc, wf)`.
    pub fn new(structure: &Structure, qmod: D4QMod) -> Self {
        Self::with_scaling(structure, qmod, Self::GA_DEFAULT, Self::GC_DEFAULT, Self::WF_DEFAULT)
    }

    /// Create a D4 model with explicit `(ga, gc, wf)` charge-scaling and CN-weighting parameters
    /// (for example `ga = 2.0, gc = 1.0, wf = 6.0` for `r2SCAN-3c`).
    pub fn with_scaling(
        structure: &Structure,
        qmod: D4QMod,
        ga: Real,
        gc: Real,
        wf: Real,
    ) -> Self {
        // Match mctc-lib/tblite species IDs: first appearance order, not sorted order.
        let mut unique_vec = Vec::new();
        for atomic_num in structure.elements.iter().map(|e| e.atomic_number()) {
            if !unique_vec.contains(&atomic_num) {
                unique_vec.push(atomic_num);
            }
        }
        let nid = unique_vec.len();

        let mut rcov = Vec::with_capacity(nid);
        let mut en = Vec::with_capacity(nid);
        let mut zeff = Vec::with_capacity(nid);
        let mut eta = Vec::with_capacity(nid);
        let mut r4r2 = Vec::with_capacity(nid);
        let mut ref_count = Vec::with_capacity(nid);

        for &atomic_num in &unique_vec {
            // Fortran dftd4 parity: get_covalent_rad = (4/3) * covalent_radius_2009.
            rcov.push((4.0 / 3.0) * mctc::data::covalent_radius_full(atomic_num as usize));
            en.push(mctc::data::electronegativity(atomic_num as usize));
            zeff.push(get_effective_charge(atomic_num as usize));
            eta.push(get_hardness(atomic_num as usize));
            r4r2.push(get_r4r2_val(atomic_num as usize));
            ref_count.push(reference::reference_count_for_element(atomic_num));
        }

        let mref = ref_count.iter().copied().max().unwrap_or(0);
        let mut ngw = vec![0usize; nid * mref];
        let mut cn = vec![0.0; nid * mref];
        let mut q = vec![0.0; nid * mref];
        let mut aiw = vec![0.0; nid * mref * 23];

        for (isp, &atomic_num) in unique_vec.iter().enumerate() {
            let nref = ref_count[isp];
            let base = isp * mref;

            reference::set_refgw(&mut ngw[base..base + nref], atomic_num);
            reference::set_refcn(&mut cn[base..base + nref], atomic_num);

            let mut aiw_tmp = vec![vec![0.0; 23]; nref];
            match qmod {
                D4QMod::Gfn2 => {
                    reference::set_refq_gfn2(&mut q[base..base + nref], atomic_num);
                    reference::set_refalpha_gfn2(&mut aiw_tmp, ga, gc, atomic_num);
                }
                D4QMod::EeqBc => {
                    reference::set_refq_eeqbc(&mut q[base..base + nref], atomic_num);
                    reference::set_refalpha_eeqbc(&mut aiw_tmp, ga, gc, atomic_num);
                }
                D4QMod::Eeq => {
                    reference::set_refq_eeq(&mut q[base..base + nref], atomic_num);
                    reference::set_refalpha_eeq(&mut aiw_tmp, ga, gc, atomic_num);
                }
            }

            for iref in 0..nref {
                let dst = &mut aiw[(base + iref) * 23..][..23];
                dst.copy_from_slice(&aiw_tmp[iref][..23]);
            }
        }

        let c6 = super::common::precompute_reference_c6(&aiw, &ref_count, mref);

        Self {
            ncoup: 1,
            qmod,
            ga,
            gc,
            wf,
            mref,
            unique_vec,
            rcov,
            en,
            zeff,
            eta,
            r4r2,
            ref_count,
            ngw,
            cn,
            q,
            aiw,
            c6,
        }
    }

    //==========================================================================
    // Fortran-compatible and flat-layout methods
    //==========================================================================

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

    /// CN-interpolation weighting factor for species pair `(isp, jsp)`.
    #[inline]
    pub fn ref_wf(&self, _isp: usize, _jsp: usize) -> Real {
        self.wf
    }

    /// Get reference C6 coefficient (Fortran-compatible).
    #[inline]
    pub fn reference_c6(&self, isp: usize, jsp: usize, iref: usize, jref: usize) -> Real {
        let nsp = self.unique_vec.len();
        let mref = self.mref;
        self.c6[((isp * nsp + jsp) * mref + iref) * mref + jref]
    }

    /// Evaluate single-atom reference weights (and optionally CN and/or charge
    /// derivatives) in a single pass over Gaussians with zero heap allocation
    /// for `mref <= 64`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_atom_weights<const NEED_DCN: bool, const NEED_DQ: bool>(
        &self,
        izp: usize,
        cn_i: Real,
        q_i: Real,
        expw_buf: &mut [Real],
        expd_buf: &mut [Real],
        gw_out: &mut [Real],
        dgwdcn_out: &mut [Real],
        dgwdq_out: &mut [Real],
    ) {
        let nref_i = self.ref_count[izp];
        let base = izp * self.mref;
        let cn_refs = &self.cn[base..base + nref_i];
        let q_refs = &self.q[base..base + nref_i];
        let ngw_refs = &self.ngw[base..base + nref_i];

        let wf0 = self.wf;
        let mut max_arg = f64::NEG_INFINITY;
        for iref in 0..nref_i {
            let ngw_i = ngw_refs[iref];
            if ngw_i == 0 {
                continue;
            }
            let diff = cn_i - cn_refs[iref];
            let k_max = if wf0 >= 0.0 { 1.0 } else { ngw_i as Real };
            max_arg = max_arg.max(-k_max * wf0 * diff * diff);
        }

        let mut norm = 0.0;
        let mut dnorm = 0.0;

        for iref in 0..nref_i {
            let ngw_i = ngw_refs[iref];
            let cn_ref = cn_refs[iref];
            let diff = cn_i - cn_ref;
            let wf_d2 = wf0 * diff * diff;

            let mut expw = 0.0;
            let mut expk = 0.0;
            if ngw_i >= 1 {
                let mut gk = (-wf_d2 - max_arg).exp();
                expw = gk;
                if NEED_DCN {
                    expk = gk;
                }
                if ngw_i > 1 {
                    let q_step = (-wf_d2).exp();
                    for igw in 2..=ngw_i {
                        gk *= q_step;
                        expw += gk;
                        if NEED_DCN {
                            expk += (igw as Real) * gk;
                        }
                    }
                }
            }

            expw_buf[iref] = expw;
            norm += expw;
            if NEED_DCN {
                let expd = 2.0 * wf0 * (cn_ref - cn_i) * expk;
                expd_buf[iref] = expd;
                dnorm += expd;
            }
        }

        let inv_norm = 1.0 / norm;
        let zi = self.zeff[izp];
        let gi = self.eta[izp] * self.gc;
        let q_mod = q_i + zi;
        let mut maxcn_cached: Option<Real> = None;

        for iref in 0..nref_i {
            let mut gwk = expw_buf[iref] * inv_norm;
            if !gwk.is_finite() {
                let maxcn = *maxcn_cached
                    .get_or_insert_with(|| cn_refs.iter().copied().fold(0.0_f64, Real::max));
                gwk = if (maxcn - cn_refs[iref]).abs() < 1e-12 {
                    1.0
                } else {
                    0.0
                };
            }

            let q_ref = q_refs[iref] + zi;
            let (z, dz) = if NEED_DQ {
                zeta_dzeta(self.ga, gi, q_ref, q_mod)
            } else {
                (zeta(self.ga, gi, q_ref, q_mod), 0.0)
            };

            gw_out[iref] = gwk * z;
            if NEED_DQ {
                dgwdq_out[iref] = gwk * dz;
            }
            if NEED_DCN {
                let mut dgwk = inv_norm * (expd_buf[iref] - gwk * dnorm);
                if !dgwk.is_finite() {
                    dgwk = 0.0;
                }
                dgwdcn_out[iref] = dgwk * z;
            }
        }
    }

    /// Compute contiguous per-atom reference weights `gw` (and independently optional
    /// CN derivatives `dgwdcn` and charge derivatives `dgwdq`).
    ///
    /// Each atom `i` occupies contiguous slice `[i * mref .. (i + 1) * mref]`, with
    /// trailing slots `nref_i..mref` zero-filled.
    pub fn weight_references_flat(
        &self,
        element_indices: &[usize],
        cn: &[Real],
        q: &[Real],
        gw: &mut [Real],
        dgwdcn: Option<&mut [Real]>,
        dgwdq: Option<&mut [Real]>,
    ) {
        let nat = element_indices.len();
        let mref = self.mref;
        let expected = nat * mref;
        assert_eq!(cn.len(), nat, "D4 weights need one CN per atom");
        assert_eq!(q.len(), nat, "D4 weights need one charge per atom");
        assert_eq!(
            gw.len(),
            expected,
            "D4 flat weight output has the wrong length"
        );
        if let Some(ref d) = dgwdcn {
            assert_eq!(
                d.len(),
                expected,
                "D4 flat CN-derivative output has the wrong length"
            );
        }
        if let Some(ref d) = dgwdq {
            assert_eq!(
                d.len(),
                expected,
                "D4 flat charge-derivative output has the wrong length"
            );
        }
        if nat == 0 || mref == 0 {
            return;
        }

        let mut expw_stack = [0.0; MAX_STACK_REF];
        let mut expd_stack = [0.0; MAX_STACK_REF];
        let mut expw_heap = if mref > MAX_STACK_REF {
            vec![0.0; mref]
        } else {
            Vec::new()
        };
        let mut expd_heap = if mref > MAX_STACK_REF {
            vec![0.0; mref]
        } else {
            Vec::new()
        };
        let expw_buf = if mref <= MAX_STACK_REF {
            &mut expw_stack[..mref]
        } else {
            &mut expw_heap[..]
        };
        let expd_buf = if mref <= MAX_STACK_REF {
            &mut expd_stack[..mref]
        } else {
            &mut expd_heap[..]
        };

        match (dgwdcn, dgwdq) {
            (Some(dcn), Some(dq)) => {
                for iat in 0..nat {
                    let izp = element_indices[iat];
                    let nref_i = self.ref_count[izp];
                    let off = iat * mref;
                    self.eval_atom_weights::<true, true>(
                        izp,
                        cn[iat],
                        q[iat],
                        expw_buf,
                        expd_buf,
                        &mut gw[off..off + nref_i],
                        &mut dcn[off..off + nref_i],
                        &mut dq[off..off + nref_i],
                    );
                    if nref_i < mref {
                        gw[off + nref_i..off + mref].fill(0.0);
                        dcn[off + nref_i..off + mref].fill(0.0);
                        dq[off + nref_i..off + mref].fill(0.0);
                    }
                }
            }
            (Some(dcn), None) => {
                for iat in 0..nat {
                    let izp = element_indices[iat];
                    let nref_i = self.ref_count[izp];
                    let off = iat * mref;
                    self.eval_atom_weights::<true, false>(
                        izp,
                        cn[iat],
                        q[iat],
                        expw_buf,
                        expd_buf,
                        &mut gw[off..off + nref_i],
                        &mut dcn[off..off + nref_i],
                        &mut [],
                    );
                    if nref_i < mref {
                        gw[off + nref_i..off + mref].fill(0.0);
                        dcn[off + nref_i..off + mref].fill(0.0);
                    }
                }
            }
            (None, Some(dq)) => {
                for iat in 0..nat {
                    let izp = element_indices[iat];
                    let nref_i = self.ref_count[izp];
                    let off = iat * mref;
                    self.eval_atom_weights::<false, true>(
                        izp,
                        cn[iat],
                        q[iat],
                        expw_buf,
                        expd_buf,
                        &mut gw[off..off + nref_i],
                        &mut [],
                        &mut dq[off..off + nref_i],
                    );
                    if nref_i < mref {
                        gw[off + nref_i..off + mref].fill(0.0);
                        dq[off + nref_i..off + mref].fill(0.0);
                    }
                }
            }
            (None, None) => {
                for iat in 0..nat {
                    let izp = element_indices[iat];
                    let nref_i = self.ref_count[izp];
                    let off = iat * mref;
                    self.eval_atom_weights::<false, false>(
                        izp,
                        cn[iat],
                        q[iat],
                        expw_buf,
                        expd_buf,
                        &mut gw[off..off + nref_i],
                        &mut [],
                        &mut [],
                    );
                    if nref_i < mref {
                        gw[off + nref_i..off + mref].fill(0.0);
                    }
                }
            }
        }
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
            mref >= self.max_reference_count(),
            "D4 weight output has too few reference rows"
        );
        assert_eq!(
            gwdcn.is_some(),
            gwdq.is_some(),
            "D4 weight derivatives must be requested together"
        );
        let element_indices = self.element_indices(structure);
        let n_buf = self.mref;

        let mut expw_stack = [0.0; MAX_STACK_REF];
        let mut expd_stack = [0.0; MAX_STACK_REF];
        let mut gw_stack = [0.0; MAX_STACK_REF];
        let mut dcn_stack = [0.0; MAX_STACK_REF];
        let mut dq_stack = [0.0; MAX_STACK_REF];

        let mut heap = if n_buf > MAX_STACK_REF {
            vec![0.0; 5 * n_buf]
        } else {
            Vec::new()
        };

        let (expw_buf, expd_buf, gw_buf, dcn_buf, dq_buf) = if n_buf <= MAX_STACK_REF {
            (
                &mut expw_stack[..n_buf],
                &mut expd_stack[..n_buf],
                &mut gw_stack[..n_buf],
                &mut dcn_stack[..n_buf],
                &mut dq_stack[..n_buf],
            )
        } else {
            let (a, rest) = heap.split_at_mut(n_buf);
            let (b, rest) = rest.split_at_mut(n_buf);
            let (c, rest) = rest.split_at_mut(n_buf);
            let (d, e) = rest.split_at_mut(n_buf);
            (a, b, c, d, e)
        };

        if let (Some(gwdcn), Some(gwdq)) = (gwdcn, gwdq) {
            gwvec.fill(0.0);
            gwdcn.fill(0.0);
            gwdq.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];
                let nref_i = self.ref_count[izp];
                self.eval_atom_weights::<true, true>(
                    izp,
                    cn[iat],
                    q[iat],
                    expw_buf,
                    expd_buf,
                    &mut gw_buf[..nref_i],
                    &mut dcn_buf[..nref_i],
                    &mut dq_buf[..nref_i],
                );
                for iref in 0..nref_i {
                    gwvec[[iref, iat, 0]] = gw_buf[iref];
                    gwdcn[[iref, iat, 0]] = dcn_buf[iref];
                    gwdq[[iref, iat, 0]] = dq_buf[iref];
                }
            }
        } else {
            gwvec.fill(0.0);

            for iat in 0..nat {
                let izp = element_indices[iat];
                let nref_i = self.ref_count[izp];
                self.eval_atom_weights::<false, false>(
                    izp,
                    cn[iat],
                    q[iat],
                    expw_buf,
                    expd_buf,
                    &mut gw_buf[..nref_i],
                    dcn_buf,
                    dq_buf,
                );
                for iref in 0..nref_i {
                    gwvec[[iref, iat, 0]] = gw_buf[iref];
                }
            }
        }
    }

    fn fill_atomic_c6(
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
        let mref = self.mref;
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
                            sw_j += refc6 * gwvec[[jref, jat, 0]];
                            sdcn_j += refc6 * gwdcn[[jref, jat, 0]];
                            sdq_j += refc6 * gwdq[[jref, jat, 0]];
                        }
                        let gw_i = gwvec[[iref, iat, 0]];
                        dc6_val += gw_i * sw_j;
                        dc6dcni_val += gwdcn[[iref, iat, 0]] * sw_j;
                        dc6dcnj_val += gw_i * sdcn_j;
                        dc6dqi_val += gwdq[[iref, iat, 0]] * sw_j;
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
                            sw_j += row[jref] * gwvec[[jref, jat, 0]];
                        }
                        dc6_val += gwvec[[iref, iat, 0]] * sw_j;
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
#[inline]
pub fn weight_cn(wf: Real, cn: Real, cnref: Real) -> Real {
    (-wf * (cn - cnref).powi(2)).exp()
}

/// Charge scaling function and its derivative with respect to `qmod` in a single
/// evaluation using only 2 `exp()` calls and 1 division (instead of 4 `exp()`
/// calls and 3 divisions).
#[inline]
pub fn zeta_dzeta(a: Real, c: Real, qref: Real, qmod: Real) -> (Real, Real) {
    if qmod <= 0.0 {
        (a.exp(), 0.0)
    } else {
        let inv_q = 1.0 / qmod;
        let r = qref * inv_q;
        let exp_term = (c * (1.0 - r)).exp();
        let z = (a * (1.0 - exp_term)).exp();
        let dz = -a * c * exp_term * z * r * inv_q;
        (z, dz)
    }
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
#[inline]
pub fn zeta(a: Real, c: Real, qref: Real, qmod: Real) -> Real {
    if qmod <= 0.0 {
        a.exp()
    } else {
        let exp_term = (c * (1.0 - qref / qmod)).exp();
        (a * (1.0 - exp_term)).exp()
    }
}

/// Derivative of charge scaling function w.r.t. charge
///
/// Fortran: dzeta(a, c, qref, qmod)
#[inline]
pub fn dzeta(a: Real, c: Real, qref: Real, qmod: Real) -> Real {
    zeta_dzeta(a, c, qref, qmod).1
}

/// Numerical Casimir-Polder integration (trapezoidal rule)
///
/// Fortran: trapzd(pol)
#[inline]
pub fn trapzd(pol: &[Real; 23]) -> Real {
    let mut sum = 0.0;
    for i in 0..23 {
        sum += pol[i] * TRAPZD_WEIGHTS[i];
    }
    sum
}

/// Precomputed trapezoidal integration weights for `FREQ`.
const TRAPZD_WEIGHTS: [Real; 23] = {
    let mut weights = [0.0; 23];
    weights[0] = 0.5 * (FREQ[1] - FREQ[0]);
    let mut i = 1;
    while i < 22 {
        weights[i] = 0.5 * ((FREQ[i] - FREQ[i - 1]) + (FREQ[i + 1] - FREQ[i]));
        i += 1;
    }
    weights[22] = 0.5 * (FREQ[22] - FREQ[21]);
    weights
};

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

    use crate::d4::param::elements::{get_effective_charge, get_hardness};
    use crate::d4::reference_data::{
        alpha_row, ASCALE, CLSH, CLSQ, HCOUNT, REFCN, REFCOVCN, REFH, REFN, REFQ, REFSYS, SECAIW,
        SSCALE,
    };

    use super::zeta;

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
    pub fn reference_count_for_element(atomic_num: u8) -> usize {
        REFN[required_atomic_num(atomic_num)]
    }

    /// Set reference coordination numbers (Fortran: refcovcn)
    pub fn set_refcn(cn: &mut [Real], atomic_num: u8) {
        cn.fill(0.0);
        let num = required_atomic_num(atomic_num);
        let nref = reference_count_for_element(atomic_num);
        assert!(cn.len() >= nref, "D4 reference-CN output is too short");
        for ir in 1..=nref {
            cn[ir - 1] = REFCOVCN[ir][num];
        }
    }

    /// Set number of gaussian weights (Fortran: set_refgw_num)
    pub fn set_refgw(ngw: &mut [usize], atomic_num: u8) {
        ngw.fill(1);
        let num = required_atomic_num(atomic_num);
        let nref = reference_count_for_element(atomic_num);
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
        let nref = reference_count_for_element(atomic_num);
        assert!(q.len() >= nref, "D4 reference-charge output is too short");
        for ir in 1..=nref {
            q[ir - 1] = CLSQ[ir][num];
        }
    }

    /// Set reference charges for GFN2 model (Fortran: refq)
    pub fn set_refq_gfn2(q: &mut [Real], atomic_num: u8) {
        q.fill(0.0);
        let num = required_atomic_num(atomic_num);
        let nref = reference_count_for_element(atomic_num);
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
    /// Set reference polarizabilities for EEQ model (Fortran: set_refalpha_eeq_num)
    pub fn set_refalpha_eeq(alpha: &mut [Vec<Real>], ga: Real, gc: Real, atomic_num: u8) {
        for row in alpha.iter_mut() {
            for v in row.iter_mut() {
                *v = 0.0;
            }
        }

        let num = required_atomic_num(atomic_num);
        let nref = reference_count_for_element(atomic_num);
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

            let reference = alpha_row(num, ir - 1);
            for k in 0..23 {
                let aiw = sec_scale * SECAIW[k][isec] * z;
                let val = ascale * (reference[k] - hcount * aiw);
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
        let nref = reference_count_for_element(atomic_num);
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

            let reference = alpha_row(num, ir - 1);
            for k in 0..23 {
                let aiw = sec_scale * SECAIW[k][isec] * z;
                let val = ascale * (reference[k] - hcount * aiw);
                alpha[ir - 1][k] = val.max(0.0);
            }
        }
    }

    /// Set g-xTB DFT-revD4 reference polarizabilities
    /// (Fortran: set_refalpha_gxtb_num).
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
        let model = D4Model::new(&structure, D4QMod::Eeq);

        // Approximate coordination numbers for formaldehyde
        let cn = vec![3.0, 1.0, 1.0, 1.0]; // C: bonded to O, 2H; O: bonded to C; H: bonded to C
        let charges = vec![0.0, 0.0, 0.0, 0.0];

        let c6 = model.c6_coefficients(&structure, &cn, &charges);
        let c8 = model.c8_coefficients(&structure, &cn, &charges);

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

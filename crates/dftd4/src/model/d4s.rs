//! D4S dispersion model implementation.
//!
//! Mirror of `dftd4/src/dftd4/model/d4s.f90`.

use crate::data::wfpair::get_wfpair_val;
use crate::model::d4::{dzeta, reference, trapzd, weight_cn, zeta, D4Model, D4QMod};
use crate::model::r#type::DispersionModel;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, Array3};

/// D4S dispersion model to evaluate C6 coefficients.
#[derive(Debug)]
pub struct D4SModel {
    /// Number of atoms coupled by pairwise parameters.
    pub ncoup: usize,
    /// Charge scaling height.
    pub ga: Real,
    /// Charge scaling steepness.
    pub gc: Real,
    /// Pairwise weighting factors for CN interpolation.
    pub wf: Vec<Vec<Real>>,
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
    /// Number of Gaussian weights for each reference.
    pub ngw: Vec<Vec<usize>>,
    /// Reference coordination numbers [mref, nid] (Fortran order).
    pub cn: Vec<Vec<Real>>,
    /// Reference partial charges [mref, nid] (Fortran order).
    pub q: Vec<Vec<Real>>,
    /// Reference dynamic polarizabilities (`aiw[23][nref][nid]`) (Fortran order).
    pub aiw: Vec<Vec<Vec<Real>>>,
    /// Reference C6 coefficients `[isp][jsp][iref][jref]`.
    pub c6: Vec<Vec<Vec<Vec<Real>>>>,
}

impl D4SModel {
    /// Default maximum charge scaling height.
    pub const GA_DEFAULT: Real = 3.0;
    /// Default charge scaling steepness.
    pub const GC_DEFAULT: Real = 2.0;

    /// Create new D4S dispersion model from molecular structure input.
    pub fn new(structure: &Structure, qmod: Option<D4QMod>) -> Self {
        Self::new_d4s_model(structure, None, None, qmod)
    }

    /// Create new D4S dispersion model from molecular structure input.
    ///
    /// Reference: `dftd4/model/d4s.f90::new_d4s_model`.
    pub fn new_d4s_model(
        structure: &Structure,
        ga: Option<Real>,
        gc: Option<Real>,
        qmod: Option<D4QMod>,
    ) -> Self {
        for element in &structure.elements {
            let atomic_number = element.atomic_number();
            if atomic_number > 103 && atomic_number < 112 {
                panic!(
                    "Structure contains unsupported element '{}'",
                    element.symbol()
                );
            }
        }

        let mut base = D4Model::new(structure, qmod);
        base.ga = ga.unwrap_or(Self::GA_DEFAULT);
        base.gc = gc.unwrap_or(Self::GC_DEFAULT);

        let nid = base.unique_vec.len();
        let mut wf = vec![vec![0.0; nid]; nid];
        for isp in 0..nid {
            let izp = base.unique_vec[isp] as usize;
            for jsp in 0..nid {
                let jzp = base.unique_vec[jsp] as usize;
                wf[isp][jsp] = get_wfpair_val(izp, jzp);
            }
        }

        // Rebuild reference charges/polarizabilities when custom ga/gc are used.
        if ga.is_some() || gc.is_some() {
            let qmod = qmod.unwrap_or(D4QMod::Eeq);
            let mref = base.get_max_ref();
            base.q = vec![vec![0.0; nid]; mref];
            base.aiw = vec![vec![vec![0.0; nid]; mref]; 23];
            for (isp, &atomic_num) in base.unique_vec.iter().enumerate() {
                let nref = base.ref_count[isp];
                let mut q_tmp = vec![0.0; nref];
                let mut aiw_tmp = vec![vec![0.0; 23]; nref];
                match qmod {
                    D4QMod::Gfn2 => {
                        reference::set_refq_gfn2(&mut q_tmp, atomic_num);
                        reference::set_refalpha_gfn2(&mut aiw_tmp, base.ga, base.gc, atomic_num);
                    }
                    D4QMod::EeqBc => {
                        reference::set_refq_eeqbc(&mut q_tmp, atomic_num);
                        reference::set_refalpha_eeqbc(&mut aiw_tmp, base.ga, base.gc, atomic_num);
                    }
                    D4QMod::Gxtb => {
                        reference::set_refq_gxtb(&mut q_tmp, atomic_num);
                        reference::set_refalpha_gxtb(&mut aiw_tmp, atomic_num);
                    }
                    D4QMod::Eeq => {
                        reference::set_refq_eeq(&mut q_tmp, atomic_num);
                        reference::set_refalpha_eeq(&mut aiw_tmp, base.ga, base.gc, atomic_num);
                    }
                }
                for iref in 0..nref {
                    base.q[iref][isp] = q_tmp[iref];
                    for k in 0..23 {
                        base.aiw[k][iref][isp] = aiw_tmp[iref][k];
                    }
                }
            }
            precompute_c6_fortran(&mut base.c6, &base.aiw, &base.ref_count, mref, nid);
        }

        Self {
            ncoup: structure.natoms,
            ga: base.ga,
            gc: base.gc,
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
    pub fn get_max_ref(&self) -> usize {
        if self.ref_count.is_empty() {
            0
        } else {
            self.ref_count
                .iter()
                .copied()
                .max()
                .expect("nonempty D4S species table must have a maximum")
        }
    }

    /// Get number of references for a specific element index.
    pub fn get_ref_count(&self, element_idx: usize) -> usize {
        self.ref_count[element_idx]
    }

    /// Get reference C6 coefficient.
    pub fn get_c6_ref(&self, isp: usize, jsp: usize, iref: usize, jref: usize) -> Real {
        self.c6[isp][jsp][iref][jref]
    }

    /// Calculate atomic polarizabilities from pairwise D4S reference weights.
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
        assert_eq!(cn.len(), nat, "D4S weights need one CN per atom");
        assert_eq!(q.len(), nat, "D4S weights need one charge per atom");
        assert_eq!(
            gwvec.dim(),
            (mref, nat, nat),
            "D4S weight output has the wrong shape"
        );
        assert!(
            mref >= self.get_max_ref(),
            "D4S weight output has too few reference rows"
        );
        assert_eq!(
            gwdcn.is_some(),
            gwdq.is_some(),
            "D4S weight derivatives must be requested together"
        );
        let element_indices = self.element_indices(structure);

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

            for iat in 0..nat {
                let izp = element_indices[iat];
                let zi = self.zeff[izp];
                let gi = self.eta[izp] * self.gc;

                for jat in 0..nat {
                    let jzp = element_indices[jat];
                    let mut norm = 0.0;
                    let mut dnorm = 0.0;
                    let nref_i = self.ref_count[izp];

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

                    for iref in 0..nref_i {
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

                        let q_ref = self.q[iref][izp] + zi;
                        let q_mod = q[iat] + zi;
                        let z = zeta(self.ga, gi, q_ref, q_mod);
                        let dz = dzeta(self.ga, gi, q_ref, q_mod);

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
                let zi = self.zeff[izp];
                let gi = self.eta[izp] * self.gc;

                for jat in 0..nat {
                    let jzp = element_indices[jat];
                    let mut norm = 0.0;
                    let nref_i = self.ref_count[izp];

                    for iref in 0..nref_i {
                        let ngw_i = self.ngw[izp][iref];
                        for igw in 1..=ngw_i {
                            let wf = (igw as Real) * self.wf[izp][jzp];
                            let cn_ref = self.cn[iref][izp];
                            norm += weight_cn(wf, cn[iat], cn_ref);
                        }
                    }
                    norm = 1.0 / norm;

                    for iref in 0..nref_i {
                        let ngw_i = self.ngw[izp][iref];
                        let mut expw = 0.0;

                        for igw in 1..=ngw_i {
                            let wf = (igw as Real) * self.wf[izp][jzp];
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

                        let q_ref = self.q[iref][izp] + zi;
                        let q_mod = q[iat] + zi;
                        gwvec[[iref, iat, jat]] = gwk * zeta(self.ga, gi, q_ref, q_mod);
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
        let element_indices = self.element_indices(structure);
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
                    let mut pol_product = [0.0; 23];
                    for k in 0..23 {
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

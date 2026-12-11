//! D4S dispersion model implementation.
//!
//! Mirror of `dftd4/src/dftd4/model/d4s.f90`.

use crate::d4::data::wfpair::get_wfpair_val;
use crate::d4::model::d4::{dzeta, weight_cn, zeta, D4Model, D4QMod};
use crate::d4::model::r#type::DispersionModel;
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
        let mut wf = vec![vec![0.0; nid]; nid];
        for isp in 0..nid {
            let izp = base.unique_vec[isp] as usize;
            for jsp in 0..nid {
                let jzp = base.unique_vec[jsp] as usize;
                wf[isp][jsp] = get_wfpair_val(izp, jzp);
            }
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
    pub fn max_reference_count(&self) -> usize {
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
    pub fn reference_count(&self, element_idx: usize) -> usize {
        self.ref_count[element_idx]
    }

    /// Get reference C6 coefficient.
    pub fn reference_c6(&self, isp: usize, jsp: usize, iref: usize, jref: usize) -> Real {
        self.c6[isp][jsp][iref][jref]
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

                        let mut dgwk = norm * (expd - gwk * dnorm);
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

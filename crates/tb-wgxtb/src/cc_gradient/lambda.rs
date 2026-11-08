// SPDX-License-Identifier: MPL-2.0
//! Lambda-CCSD(T) equations with an arbitrary amplitude-derivative source.
//!
//! The equations follow `pyscf/cc/rccsd_lambda.py` and `pyscf/cc/ccsd_t_lambda_slow.py`.
//! The lambda-independent terms of the equations (the "source", `dF/dt`) are explicit
//! inputs instead of the hard-wired unit CCSD energy source. See the module docs of
//! [`super`] for the l-space source convention.

use super::{invalid, Real};
use crate::ccsd::{CcDiis, Rccsd, RccsdAmplitudes, RccsdEris};
use ndarray::{Array2, Array4, ArrayView2, ArrayViewMut2};
use tb_core::error::Result;

#[inline]
fn gemm_view(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) -> std::result::Result<(), String> {
    ndarray::linalg::general_mat_mul(alpha, &a, &b, beta, &mut c);
    Ok(())
}
/// Spatial-orbital Restricted CCSD de-excitation amplitudes $(\lambda_1, \lambda_2)$.
#[derive(Debug, Clone)]
pub struct RccsdLambdaAmplitudes {
    /// Singles $\lambda_i^a$ of shape `(nocc, nvir)`.
    pub l1: Array2<Real>,
    /// Doubles $\lambda_{ij}^{ab}$ of shape `(nocc, nocc, nvir, nvir)`.
    pub l2: Array4<Real>,
}

/// Precomputed $(T_1, T_2)$-dependent intermediates for the Restricted CCSD $\Lambda$ equations
/// (`pyscf/cc/rccsd_lambda.py::make_intermediates`).
#[derive(Debug, Clone)]
pub struct RccsdLambdaIntermediates {
    /// Virtual-virtual intermediate `v1` of shape `(nvir, nvir)`.
    pub v1: Array2<Real>,
    /// Occupied-occupied intermediate `v2` of shape `(nocc, nocc)`.
    pub v2: Array2<Real>,
    /// Virtual-occupied intermediate `w3` of shape `(nvir, nocc)`.
    pub w3: Array2<Real>,
    /// Occupied-virtual intermediate `v4` of shape `(nocc, nvir)`.
    pub v4: Array2<Real>,
    /// 4-occupied intermediate `woooo` of shape `(nocc, nocc, nocc, nocc)`.
    pub woooo: Array4<Real>,
    /// Combined `2 * wOVvo + woVVo` intermediate of shape `(nocc, nvir, nvir, nocc)`.
    pub wovvo: Array4<Real>,
    /// `woVVo` intermediate of shape `(nocc, nvir, nvir, nocc)`.
    pub wovvo_alt: Array4<Real>,
    /// `woovo` intermediate of shape `(nocc, nocc, nvir, nocc)`.
    pub woovo: Array4<Real>,
    /// `wvvvo` intermediate of shape `(nvir, nvir, nvir, nocc)`.
    pub wvvvo: Array4<Real>,
    /// Pre-transposed 4-virtual integral matrix `vvvv_cd_ab[c * nvir + d, a * nvir + b] = vvvv[a, c, b, d]`.
    pub vvvv_cd_ab: Array2<Real>,
    /// Pre-transposed `ovvv_ck_ab[c * nocc + k, a * nvir + b] = ovvv[k, b, c, a]`.
    pub ovvv_ck_ab: Array2<Real>,
    /// Pre-transposed `ovov_kl_ab[k * nocc + l, a * nvir + b] = ovov[k, a, l, b]`.
    pub ovov_kl_ab: Array2<Real>,
    /// Pre-transposed `woooo_ij_kl[i * nocc + j, k * nocc + l] = woooo[i, k, j, l]`.
    pub woooo_ij_kl: Array2<Real>,
    /// Pre-transposed `wovvo_kc_jb[k * nvir + c, j * nvir + b] = wovvo[j, b, c, k]`.
    pub wovvo_kc_jb: Array2<Real>,
    /// Pre-transposed `wovvo_alt_kc_jb[k * nvir + c, j * nvir + b] = wovvo_alt[j, b, c, k]`.
    pub wovvo_alt_kc_jb: Array2<Real>,
    /// Optional additive perturbative triples `(T)` contribution to $\lambda_1$.
    pub l1_t: Option<Array2<Real>>,
    /// Optional additive perturbative triples `(T)` contribution to $\lambda_2$.
    pub l2_t: Option<Array4<Real>>,
}

/// Build the Restricted CCSD $\Lambda$-equation intermediates
/// (`pyscf/cc/rccsd_lambda.py::make_intermediates`).
pub fn make_lambda_intermediates(
    eris: &RccsdEris,
    amps: &RccsdAmplitudes,
) -> RccsdLambdaIntermediates {
    let t1 = &amps.t1;
    let t2 = &amps.t2;
    let nocc = eris.nocc;
    let nvir = eris.nvir;

    let foo = eris.fock.slice(ndarray::s![0..nocc, 0..nocc]);
    let fov = eris.fock.slice(ndarray::s![0..nocc, nocc..nocc + nvir]);
    let fvo = eris.fock.slice(ndarray::s![nocc..nocc + nvir, 0..nocc]);
    let fvv = eris
        .fock
        .slice(ndarray::s![nocc..nocc + nvir, nocc..nocc + nvir]);

    // tau[i, j, a, b] = t2[i, j, a, b] + t1[i, a] * t1[j, b]
    let tau = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
        t2[[i, j, a, b]] + t1[[i, a]] * t1[[j, b]]
    });
    // theta[i, j, a, b] = 2 * t2[i, j, a, b] - t2[i, j, b, a]
    let theta = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
        2.0 * t2[[i, j, a, b]] - t2[[i, j, b, a]]
    });

    // ovov1[i, a, j, b] = 2 * ovov[i, a, j, b] - ovov[i, b, j, a]
    let ovov1 = Array4::from_shape_fn((nocc, nvir, nocc, nvir), |(i, a, j, b)| {
        2.0 * eris.ovov[[i, a, j, b]] - eris.ovov[[i, b, j, a]]
    });
    // ovoo1[i, a, j, k] = 2 * ovoo[i, a, j, k] - ovoo[j, a, i, k]
    let ovoo1 = Array4::from_shape_fn((nocc, nvir, nocc, nocc), |(i, a, j, k)| {
        2.0 * eris.ovoo[[i, a, j, k]] - eris.ovoo[[j, a, i, k]]
    });
    // ovvv1[i, a, b, c] = 2 * ovvv[i, a, b, c] - ovvv[i, c, b, a]
    let ovvv1 = Array4::from_shape_fn((nocc, nvir, nvir, nvir), |(i, a, b, c)| {
        2.0 * eris.ovvv[[i, a, b, c]] - eris.ovvv[[i, c, b, a]]
    });

    // v1[b, a] = fvv[b, a] - sum_j fov[j, a] * t1[j, b] - sum_{j,k,c} ovov1[j, a, k, c] * tau[j, k, b, c]
    //          + sum_{j,c} ovvv1[j, c, b, a] * t1[j, c]
    let mut v1 = fvv.to_owned();
    for b in 0..nvir {
        for a in 0..nvir {
            let mut acc = 0.0;
            for j in 0..nocc {
                acc -= fov[[j, a]] * t1[[j, b]];
                for c in 0..nvir {
                    acc += ovvv1[[j, c, b, a]] * t1[[j, c]];
                }
                for k in 0..nocc {
                    for c in 0..nvir {
                        acc -= ovov1[[j, a, k, c]] * tau[[j, k, b, c]];
                    }
                }
            }
            v1[[b, a]] += acc;
        }
    }

    // v2[i, j] = foo[i, j] + sum_b fov[i, b] * t1[j, b]
    //          + sum_{k,b,c} ovov1[i, b, k, c] * tau[j, k, b, c]
    //          + sum_{k,b} ovoo1[k, b, i, j] * t1[k, b]
    let mut v2 = foo.to_owned();
    for i in 0..nocc {
        for j in 0..nocc {
            let mut acc = 0.0;
            for b in 0..nvir {
                acc += fov[[i, b]] * t1[[j, b]];
            }
            for k in 0..nocc {
                for b in 0..nvir {
                    acc += ovoo1[[k, b, i, j]] * t1[[k, b]];
                    for c in 0..nvir {
                        acc += ovov1[[i, b, k, c]] * tau[[j, k, b, c]];
                    }
                }
            }
            v2[[i, j]] += acc;
        }
    }

    // v4[j, b] = fov[j, b] + sum_{k,c} ovov1[j, b, k, c] * t1[k, c]
    let mut v4 = fov.to_owned();
    for j in 0..nocc {
        for b in 0..nvir {
            let mut acc = 0.0;
            for k in 0..nocc {
                for c in 0..nvir {
                    acc += ovov1[[j, b, k, c]] * t1[[k, c]];
                }
            }
            v4[[j, b]] += acc;
        }
    }

    // v5[b, j] = fvo[b, j] + sum_{k,c} fov[k, c] * (2 * t2[j, k, b, c] - t2[j, k, c, b])
    //          + sum_{k,c} v4[k, c] * t1[k, b] * t1[j, c]
    //          - sum_{k,l,c} ovoo1[l, c, k, j] * t2[k, l, b, c]
    //          + sum_{k,c,d} ovvv1[k, d, b, c] * t2[j, k, c, d]
    let mut v5 = fvo.to_owned();
    for b in 0..nvir {
        for j in 0..nocc {
            let mut acc = 0.0;
            for k in 0..nocc {
                let mut v4_t1 = 0.0;
                for c in 0..nvir {
                    acc += fov[[k, c]] * theta[[j, k, b, c]];
                    v4_t1 += v4[[k, c]] * t1[[j, c]];
                }
                acc += v4_t1 * t1[[k, b]];
                for l in 0..nocc {
                    for c in 0..nvir {
                        acc -= ovoo1[[l, c, k, j]] * t2[[k, l, b, c]];
                    }
                }
                for c in 0..nvir {
                    for d in 0..nvir {
                        acc += ovvv1[[k, d, b, c]] * t2[[j, k, c, d]];
                    }
                }
            }
            v5[[b, j]] += acc;
        }
    }

    // woooo[i, k, j, l] = oooo[i, k, j, l]
    //                   + sum_c ovoo[i, c, j, l] * t1[k, c]
    //                   + sum_c ovoo[j, c, i, k] * t1[l, c]
    //                   + sum_{c,d} ovov[i, c, j, d] * tau[k, l, c, d]
    let mut woooo = eris.oooo.clone();
    for i in 0..nocc {
        for k in 0..nocc {
            for j in 0..nocc {
                for l in 0..nocc {
                    let mut acc = 0.0;
                    for c in 0..nvir {
                        acc += eris.ovoo[[i, c, j, l]] * t1[[k, c]];
                        acc += eris.ovoo[[j, c, i, k]] * t1[[l, c]];
                        for d in 0..nvir {
                            acc += eris.ovov[[i, c, j, d]] * tau[[k, l, c, d]];
                        }
                    }
                    woooo[[i, k, j, l]] += acc;
                }
            }
        }
    }

    // v4OVvo[j, b, c, k] = ovvo[j, b, c, k]
    //                    + sum_{l,d} ovov1[l, d, j, b] * t2[k, l, c, d]
    //                    - sum_{l,d} ovov[l, d, j, b] * t2[k, l, d, c]
    // v4oVVo[j, b, c, k] = -oovv[j, k, c, b]
    //                    + sum_{l,d} ovov[j, d, l, b] * t2[k, l, d, c]
    let mut v4_ovvo_cap = Array4::<Real>::zeros((nocc, nvir, nvir, nocc));
    let mut v4_ovvo_alt = Array4::<Real>::zeros((nocc, nvir, nvir, nocc));
    for j in 0..nocc {
        for b in 0..nvir {
            for c in 0..nvir {
                for k in 0..nocc {
                    let mut acc1 = eris.ovvo[[j, b, c, k]];
                    let mut acc2 = -eris.oovv[[j, k, c, b]];
                    for l in 0..nocc {
                        for d in 0..nvir {
                            acc1 += ovov1[[l, d, j, b]] * t2[[k, l, c, d]]
                                - eris.ovov[[l, d, j, b]] * t2[[k, l, d, c]];
                            acc2 += eris.ovov[[j, d, l, b]] * t2[[k, l, d, c]];
                        }
                    }
                    v4_ovvo_cap[[j, b, c, k]] = acc1;
                    v4_ovvo_alt[[j, b, c, k]] = acc2;
                }
            }
        }
    }

    let v4_ovvo = Array4::from_shape_fn((nocc, nvir, nvir, nocc), |(j, b, c, k)| {
        2.0 * v4_ovvo_cap[[j, b, c, k]] + v4_ovvo_alt[[j, b, c, k]]
    });

    // w3[c, k] = sum_{j,b} v4_ovvo[j, b, c, k] * t1[j, b]
    let mut w3 = Array2::<Real>::zeros((nvir, nocc));
    for c in 0..nvir {
        for k in 0..nocc {
            let mut acc = 0.0;
            for j in 0..nocc {
                for b in 0..nvir {
                    acc += v4_ovvo[[j, b, c, k]] * t1[[j, b]];
                }
            }
            w3[[c, k]] = acc;
        }
    }

    // woovo:
    //   woovo0[i, j, c, k] = sum_b v4_ovvo[i, b, c, k] * t1[j, b]
    //   woovo[i, j, c, k] = woovo0[i, j, c, k] - woovo0[i, k, c, j]
    //                     + sum_b (v4_ovvo_cap[i, b, c, j] - v4_ovvo_alt[i, b, c, j]) * t1[k, b]
    //                     + ovoo1[k, c, j, i]
    //                     + sum_{l,b} ovoo1[l, b, i, j] * theta[k, l, c, b]
    //                     - sum_{l,b} ovoo1[l, b, i, k] * t2[j, l, c, b]
    //                     - sum_{l,b} ovoo1[i, b, l, k] * t2[l, j, c, b]
    //                     + sum_{d,b} ovvv1[i, d, c, b] * tau[j, k, d, b]
    let mut woovo0 = Array4::<Real>::zeros((nocc, nocc, nvir, nocc));
    for i in 0..nocc {
        for j in 0..nocc {
            for c in 0..nvir {
                for k in 0..nocc {
                    let mut acc = 0.0;
                    for b in 0..nvir {
                        acc += v4_ovvo[[i, b, c, k]] * t1[[j, b]];
                    }
                    woovo0[[i, j, c, k]] = acc;
                }
            }
        }
    }
    let mut woovo = Array4::<Real>::zeros((nocc, nocc, nvir, nocc));
    for i in 0..nocc {
        for j in 0..nocc {
            for c in 0..nvir {
                for k in 0..nocc {
                    let mut acc = woovo0[[i, j, c, k]] - woovo0[[i, k, c, j]] + ovoo1[[k, c, j, i]];
                    for b in 0..nvir {
                        acc += (v4_ovvo_cap[[i, b, c, j]] - v4_ovvo_alt[[i, b, c, j]]) * t1[[k, b]];
                    }
                    for l in 0..nocc {
                        for b in 0..nvir {
                            acc += ovoo1[[l, b, i, j]] * theta[[k, l, c, b]];
                            acc -= ovoo1[[l, b, i, k]] * t2[[j, l, c, b]];
                            acc -= ovoo1[[i, b, l, k]] * t2[[l, j, c, b]];
                        }
                    }
                    for d in 0..nvir {
                        for b in 0..nvir {
                            acc += ovvv1[[i, d, c, b]] * tau[[j, k, d, b]];
                        }
                    }
                    woovo[[i, j, c, k]] = acc;
                }
            }
        }
    }

    // wvvvo:
    //   wvvvo0[b, a, c, k] = sum_j v4_ovvo[j, a, c, k] * t1[j, b]
    //   tmp[c, a, b, j] = sum_{k,d} ovvv1[k, d, c, a] * theta[j, k, b, d]
    //   wvvvo[b, a, c, k] = wvvvo0[b, a, c, k] - wvvvo0[c, a, b, k]
    //                     + sum_j (v4_ovvo_cap[j, a, b, k] - v4_ovvo_alt[j, a, b, k]) * t1[j, c]
    //                     - sum_{j,l} ovoo1[l, a, j, k] * tau[j, l, c, b]
    //                     + 1.5 * sum_{j,d} eris.ovvv[j, a, c, d] * t2[j, k, b, d]
    //                     - tmp[b, a, c, k] + 0.5 * tmp[c, a, b, k]
    //                     - ovvv1[k, c, a, b]
    let mut wvvvo0 = Array4::<Real>::zeros((nvir, nvir, nvir, nocc));
    for b in 0..nvir {
        for a in 0..nvir {
            for c in 0..nvir {
                for k in 0..nocc {
                    let mut acc0 = 0.0;
                    for j in 0..nocc {
                        acc0 += v4_ovvo[[j, a, c, k]] * t1[[j, b]];
                    }
                    wvvvo0[[b, a, c, k]] = acc0;
                }
            }
        }
    }

    let ov = nocc * nvir;
    let vv = nvir * nvir;
    let mut tmp_vvvo = Array4::<Real>::zeros((nvir, nvir, nvir, nocc));
    let mut ovvv_t2_ac_bk = Array2::<Real>::zeros((vv, ov));
    if nocc > 0 && nvir > 0 {
        let mut theta_jd_ck = Array2::<Real>::zeros((ov, ov));
        let mut t2_jd_bk = Array2::<Real>::zeros((ov, ov));
        for j in 0..nocc {
            for d in 0..nvir {
                let jd = j * nvir + d;
                for c in 0..nvir {
                    for k in 0..nocc {
                        let ck = c * nocc + k;
                        theta_jd_ck[[jd, ck]] = theta[[k, j, c, d]];
                        t2_jd_bk[[jd, ck]] = t2[[j, k, c, d]];
                    }
                }
            }
        }
        let ovvv1_2d = ovvv1.view().into_shape_with_order((ov, vv)).unwrap();
        let mut tmp_vvvo_2d = tmp_vvvo.view_mut().into_shape_with_order((vv, ov)).unwrap();
        let _ = gemm_view(
            1.0,
            ovvv1_2d.t(),
            theta_jd_ck.view(),
            0.0,
            tmp_vvvo_2d.view_mut(),
        );

        let mut ovvv_ac_jd = Array2::<Real>::zeros((vv, ov));
        for j in 0..nocc {
            for a in 0..nvir {
                for c in 0..nvir {
                    let ac = a * nvir + c;
                    for d in 0..nvir {
                        ovvv_ac_jd[[ac, j * nvir + d]] = eris.ovvv[[j, a, c, d]];
                    }
                }
            }
        }
        let _ = gemm_view(
            1.5,
            ovvv_ac_jd.view(),
            t2_jd_bk.view(),
            0.0,
            ovvv_t2_ac_bk.view_mut(),
        );
    }

    let mut wvvvo = Array4::<Real>::zeros((nvir, nvir, nvir, nocc));
    for b in 0..nvir {
        for a in 0..nvir {
            for c in 0..nvir {
                let ac = a * nvir + c;
                for k in 0..nocc {
                    let bk = b * nocc + k;
                    let mut acc =
                        wvvvo0[[b, a, c, k]] - wvvvo0[[c, a, b, k]] - tmp_vvvo[[b, a, c, k]]
                            + 0.5 * tmp_vvvo[[c, a, b, k]]
                            - ovvv1[[k, c, a, b]]
                            + ovvv_t2_ac_bk[[ac, bk]];
                    for j in 0..nocc {
                        acc += (v4_ovvo_cap[[j, a, b, k]] - v4_ovvo_alt[[j, a, b, k]]) * t1[[j, c]];
                        for l in 0..nocc {
                            acc -= ovoo1[[l, a, j, k]] * tau[[j, l, c, b]];
                        }
                    }
                    wvvvo[[b, a, c, k]] = acc;
                }
            }
        }
    }

    // wOVvo and woVVo updates:
    //   wOVvo[j, b, c, k] = v4_ovvo_cap[j, b, c, k]
    //                     - sum_{l,d} ovov[j, b, l, d] * t1[k, d] * t1[l, c]
    //                     - sum_l ovoo[j, b, l, k] * t1[l, c]
    //                     + sum_d ovvv[j, b, c, d] * t1[k, d]
    //   woVVo[j, b, c, k] = v4_ovvo_alt[j, b, c, k]
    //                     + sum_{l,d} ovov[j, d, l, b] * t1[k, d] * t1[l, c]
    //                     + sum_l ovoo[l, b, j, k] * t1[l, c]
    //                     - sum_d ovvv[j, d, c, b] * t1[k, d]
    let mut w_ovvo_cap = v4_ovvo_cap;
    let mut w_ovvo_alt = v4_ovvo_alt;
    for j in 0..nocc {
        for b in 0..nvir {
            for c in 0..nvir {
                for k in 0..nocc {
                    let mut add1 = 0.0;
                    let mut add2 = 0.0;
                    for l in 0..nocc {
                        let t1_lc = t1[[l, c]];
                        add1 -= eris.ovoo[[j, b, l, k]] * t1_lc;
                        add2 += eris.ovoo[[l, b, j, k]] * t1_lc;
                        for d in 0..nvir {
                            let t1_kd_lc = t1[[k, d]] * t1_lc;
                            add1 -= eris.ovov[[j, b, l, d]] * t1_kd_lc;
                            add2 += eris.ovov[[j, d, l, b]] * t1_kd_lc;
                        }
                    }
                    for d in 0..nvir {
                        let t1_kd = t1[[k, d]];
                        add1 += eris.ovvv[[j, b, c, d]] * t1_kd;
                        add2 -= eris.ovvv[[j, d, c, b]] * t1_kd;
                    }
                    w_ovvo_cap[[j, b, c, k]] += add1;
                    w_ovvo_alt[[j, b, c, k]] += add2;
                }
            }
        }
    }
    let wovvo = Array4::from_shape_fn((nocc, nvir, nvir, nocc), |(j, b, c, k)| {
        2.0 * w_ovvo_cap[[j, b, c, k]] + w_ovvo_alt[[j, b, c, k]]
    });

    // w3 += v5 + einsum('cb,jb->cj', v1, t1) - einsum('jk,jb->bk', v2, t1)
    for c in 0..nvir {
        for j in 0..nocc {
            let mut acc = v5[[c, j]];
            for b in 0..nvir {
                acc += v1[[c, b]] * t1[[j, b]];
            }
            for k in 0..nocc {
                acc -= v2[[k, j]] * t1[[k, c]];
            }
            w3[[c, j]] += acc;
        }
    }

    let o2 = nocc * nocc;
    let mut vvvv_cd_ab = if eris.vvvv.is_empty() {
        Array2::<Real>::zeros((0, 0))
    } else {
        Array2::<Real>::zeros((vv, vv))
    };
    if !eris.vvvv.is_empty() {
        for c in 0..nvir {
            for d in 0..nvir {
                let cd = c * nvir + d;
                for a in 0..nvir {
                    for b in 0..nvir {
                        vvvv_cd_ab[[cd, a * nvir + b]] = eris.vvvv[[a, c, b, d]];
                    }
                }
            }
        }
    }
    let mut ovvv_ck_ab = Array2::<Real>::zeros((ov, vv));
    for c in 0..nvir {
        for k in 0..nocc {
            let ck = c * nocc + k;
            for a in 0..nvir {
                for b in 0..nvir {
                    ovvv_ck_ab[[ck, a * nvir + b]] = eris.ovvv[[k, b, c, a]];
                }
            }
        }
    }
    let mut ovov_kl_ab = Array2::<Real>::zeros((o2, vv));
    let mut woooo_ij_kl = Array2::<Real>::zeros((o2, o2));
    for i in 0..nocc {
        for j in 0..nocc {
            let ij = i * nocc + j;
            for a in 0..nvir {
                for b in 0..nvir {
                    ovov_kl_ab[[ij, a * nvir + b]] = eris.ovov[[i, a, j, b]];
                }
            }
            for k in 0..nocc {
                for l in 0..nocc {
                    woooo_ij_kl[[ij, k * nocc + l]] = woooo[[i, k, j, l]];
                }
            }
        }
    }
    let mut wovvo_kc_jb = Array2::<Real>::zeros((ov, ov));
    let mut wovvo_alt_kc_jb = Array2::<Real>::zeros((ov, ov));
    for k in 0..nocc {
        for c in 0..nvir {
            let kc = k * nvir + c;
            for j in 0..nocc {
                for b in 0..nvir {
                    let jb = j * nvir + b;
                    wovvo_kc_jb[[kc, jb]] = wovvo[[j, b, c, k]];
                    wovvo_alt_kc_jb[[kc, jb]] = w_ovvo_alt[[j, b, c, k]];
                }
            }
        }
    }

    RccsdLambdaIntermediates {
        v1,
        v2,
        w3,
        v4,
        woooo,
        wovvo,
        wovvo_alt: w_ovvo_alt,
        woovo,
        wvvvo,
        vvvv_cd_ab,
        ovvv_ck_ab,
        ovov_kl_ab,
        woooo_ij_kl,
        wovvo_kc_jb,
        wovvo_alt_kc_jb,
        l1_t: None,
        l2_t: None,
    }
}
/// Compute the additive `CCSD(T)` $\Lambda$-equation intermediates `(l1_t, l2_t)`
/// (`pyscf/cc/ccsd_t_lambda_slow.py::make_intermediates`).
pub fn rccsd_t_lambda_extra(
    eris: &RccsdEris,
    amps: &RccsdAmplitudes,
) -> Result<(Array2<Real>, Array4<Real>)> {
    let nocc = eris.nocc;
    let nvir = eris.nvir;
    if nocc == 0 || nvir == 0 {
        return Ok((
            Array2::zeros((nocc, nvir)),
            Array4::zeros((nocc, nocc, nvir, nvir)),
        ));
    }

    let t1 = &amps.t1;
    let t2 = &amps.t2;
    let fov = eris.fock.slice(ndarray::s![0..nocc, nocc..nocc + nvir]);
    let fvo = eris.fock.slice(ndarray::s![nocc..nocc + nvir, 0..nocc]);
    let eia = Array2::from_shape_fn((nocc, nvir), |(i, a)| {
        eris.mo_energy[i] - eris.mo_energy[nocc + a]
    });

    // Precompute w0_raw(i, j, k, a, b, c) = sum_f ovvv[i, a, f, b] * t2[k, j, c, f]
    //                                     - sum_m ovoo[i, a, j, m] * t2[m, k, b, c]
    let v2 = nvir * nvir;
    let v3 = v2 * nvir;
    let o2 = nocc * nocc;
    let o3 = o2 * nocc;

    let mut ovvv_iab_f = Array2::<Real>::zeros((nocc * v2, nvir));
    for i in 0..nocc {
        for a in 0..nvir {
            for b in 0..nvir {
                let row = (i * nvir + a) * nvir + b;
                for f in 0..nvir {
                    ovvv_iab_f[[row, f]] = eris.ovvv[[i, a, f, b]];
                }
            }
        }
    }
    let mut t2_f_jkc = Array2::<Real>::zeros((nvir, o2 * nvir));
    for f in 0..nvir {
        for j in 0..nocc {
            for k in 0..nocc {
                for c in 0..nvir {
                    let col = (j * nocc + k) * nvir + c;
                    t2_f_jkc[[f, col]] = t2[[k, j, c, f]];
                }
            }
        }
    }
    let mut term1 = Array2::<Real>::zeros((nocc * v2, o2 * nvir));
    gemm_view(
        1.0,
        ovvv_iab_f.view(),
        t2_f_jkc.view(),
        0.0,
        term1.view_mut(),
    )
    .map_err(|e| invalid(format!("rccsd_t_lambda_extra GEMM 1: {e}")))?;

    let mut ovoo_iaj_m = Array2::<Real>::zeros((o2 * nvir, nocc));
    for i in 0..nocc {
        for j in 0..nocc {
            for a in 0..nvir {
                let row = (i * nocc + j) * nvir + a;
                for m in 0..nocc {
                    ovoo_iaj_m[[row, m]] = eris.ovoo[[i, a, j, m]];
                }
            }
        }
    }
    let mut t2_m_kbc = Array2::<Real>::zeros((nocc, nocc * v2));
    for m in 0..nocc {
        for k in 0..nocc {
            for b in 0..nvir {
                for c in 0..nvir {
                    let col = (k * nvir + b) * nvir + c;
                    t2_m_kbc[[m, col]] = t2[[m, k, b, c]];
                }
            }
        }
    }
    let mut term2 = Array2::<Real>::zeros((o2 * nvir, nocc * v2));
    gemm_view(
        1.0,
        ovoo_iaj_m.view(),
        t2_m_kbc.view(),
        0.0,
        term2.view_mut(),
    )
    .map_err(|e| invalid(format!("rccsd_t_lambda_extra GEMM 2: {e}")))?;

    let mut w0 = vec![0.0; o3 * v3];
    let mut v0 = vec![0.0; o3 * v3];
    for i in 0..nocc {
        for j in 0..nocc {
            for k in 0..nocc {
                let ijk = (i * nocc + j) * nocc + k;
                let jk = j * nocc + k;
                let ij = i * nocc + j;
                for a in 0..nvir {
                    let e_ia = eia[[i, a]];
                    let iab_base = (i * nvir + a) * nvir;
                    let ija = ij * nvir + a;
                    for b in 0..nvir {
                        let e_ijab = e_ia + eia[[j, b]];
                        let row1 = iab_base + b;
                        let g_iajb = eris.ovov[[i, a, j, b]];
                        let t2_ijab = t2[[i, j, a, b]];
                        let kb_base = (k * nvir + b) * nvir;
                        let abc_base = ijk * v3 + (a * nvir + b) * nvir;
                        for c in 0..nvir {
                            let d3 = e_ijab + eia[[k, c]];
                            let raw_w = term1[[row1, jk * nvir + c]] - term2[[ija, kb_base + c]];
                            let raw_v = g_iajb * t1[[k, c]] + fvo[[c, k]] * t2_ijab;
                            w0[abc_base + c] = raw_w / d3;
                            v0[abc_base + c] = raw_v / d3;
                        }
                    }
                }
            }
        }
    }
    drop(term1);
    drop(term2);

    // Apply p6:
    // p6(t)[i,j,k,a,b,c] = t[i,j,k,a,b,c] + t[i,k,j,a,c,b]
    //                    + t[j,i,k,b,a,c] + t[j,k,i,b,c,a]
    //                    + t[k,i,j,c,a,b] + t[k,j,i,c,b,a]
    let p6 = |src: &[Real]| -> Vec<Real> {
        let mut dst = vec![0.0; o3 * v3];
        for i in 0..nocc {
            for j in 0..nocc {
                for k in 0..nocc {
                    let ijk = ((i * nocc + j) * nocc + k) * v3;
                    let ikj = ((i * nocc + k) * nocc + j) * v3;
                    let jik = ((j * nocc + i) * nocc + k) * v3;
                    let jki = ((j * nocc + k) * nocc + i) * v3;
                    let kij = ((k * nocc + i) * nocc + j) * v3;
                    let kji = ((k * nocc + j) * nocc + i) * v3;
                    for a in 0..nvir {
                        for b in 0..nvir {
                            for c in 0..nvir {
                                let abc = (a * nvir + b) * nvir + c;
                                let acb = (a * nvir + c) * nvir + b;
                                let bac = (b * nvir + a) * nvir + c;
                                let bca = (b * nvir + c) * nvir + a;
                                let cab = (c * nvir + a) * nvir + b;
                                let cba = (c * nvir + b) * nvir + a;
                                dst[ijk + abc] = src[ijk + abc]
                                    + src[ikj + acb]
                                    + src[jik + bac]
                                    + src[jki + bca]
                                    + src[kij + cab]
                                    + src[kji + cba];
                            }
                        }
                    }
                }
            }
        }
        dst
    };

    let w = p6(&w0);
    drop(w0);
    let v = p6(&v0);
    drop(v0);

    // l1_t[i, a] = 0.5 / eia[i, a] * sum_{j,k,b,c} eris.ovov[j, b, k, c] * r6(w)[i, j, k, a, b, c]
    let mut l1_t = Array2::<Real>::zeros((nocc, nvir));
    for i in 0..nocc {
        for a in 0..nvir {
            let mut acc = 0.0;
            for j in 0..nocc {
                for k in 0..nocc {
                    let ijk = ((i * nocc + j) * nocc + k) * v3;
                    for b in 0..nvir {
                        for c in 0..nvir {
                            let abc = (a * nvir + b) * nvir + c;
                            let bca = (b * nvir + c) * nvir + a;
                            let cab = (c * nvir + a) * nvir + b;
                            let cba = (c * nvir + b) * nvir + a;
                            let acb = (a * nvir + c) * nvir + b;
                            let bac = (b * nvir + a) * nvir + c;
                            let r6_val = 4.0 * w[ijk + abc] + w[ijk + bca] + w[ijk + cab]
                                - 2.0 * w[ijk + cba]
                                - 2.0 * w[ijk + acb]
                                - 2.0 * w[ijk + bac];
                            acc += eris.ovov[[j, b, k, c]] * r6_val;
                        }
                    }
                }
            }
            l1_t[[i, a]] = 0.5 * acc / eia[[i, a]];
        }
    }

    // m = as_r6(2 * w + 0.5 * v), rw = as_r6(w)
    // where as_r6(x)[i,j,k,a,b,c] = 2 * x[i,j,k,a,b,c] - x[i,j,k,c,b,a] - x[i,j,k,a,c,b]
    let mut m_vec = vec![0.0; o3 * v3];
    let mut rw_vec = vec![0.0; o3 * v3];
    for ijk in 0..o3 {
        let base = ijk * v3;
        for a in 0..nvir {
            for b in 0..nvir {
                for c in 0..nvir {
                    let abc = base + (a * nvir + b) * nvir + c;
                    let cba = base + (c * nvir + b) * nvir + a;
                    let acb = base + (a * nvir + c) * nvir + b;
                    let w_abc = w[abc];
                    let w_cba = w[cba];
                    let w_acb = w[acb];
                    let rw_val = 2.0 * w_abc - w_cba - w_acb;
                    let rv_val = 2.0 * v[abc] - v[cba] - v[acb];
                    rw_vec[abc] = rw_val;
                    m_vec[abc] = 2.0 * rw_val + 0.5 * rv_val;
                }
            }
        }
    }
    drop(w);
    drop(v);

    // joovv[i, j, a, b] = sum_{k,e,f} eris.ovvv[k, f, b, e] * m[i, j, k, a, e, f]
    //                   - sum_{m,n,c} eris.ovoo[n, c, m, j] * m[i, m, n, a, b, c]
    let mut joovv = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
    {
        // First term: for each (i, j, a), sum_{k,e,f} m[i, j, k, a, e, f] * ovvv[k, f, b, e]
        let mut ovvv_kef_b = Array2::<Real>::zeros((nocc * v2, nvir));
        for k in 0..nocc {
            for e in 0..nvir {
                for f in 0..nvir {
                    let row = (k * nvir + e) * nvir + f;
                    for b in 0..nvir {
                        ovvv_kef_b[[row, b]] = eris.ovvv[[k, f, b, e]];
                    }
                }
            }
        }
        let mut m_ija_kef = Array2::<Real>::zeros((o2 * nvir, nocc * v2));
        for i in 0..nocc {
            for j in 0..nocc {
                let ij = i * nocc + j;
                for a in 0..nvir {
                    let row = ij * nvir + a;
                    for k in 0..nocc {
                        let ijk_a = ((ij * nocc + k) * nvir + a) * v2;
                        let col_k = k * v2;
                        for ef in 0..v2 {
                            m_ija_kef[[row, col_k + ef]] = m_vec[ijk_a + ef];
                        }
                    }
                }
            }
        }
        let mut joovv_2d = joovv
            .view_mut()
            .into_shape_with_order((o2 * nvir, nvir))
            .unwrap();
        gemm_view(
            1.0,
            m_ija_kef.view(),
            ovvv_kef_b.view(),
            0.0,
            joovv_2d.view_mut(),
        )
        .map_err(|e| invalid(format!("rccsd_t_lambda_extra GEMM 3: {e}")))?;
    }

    // Second term: - sum_{m,n,c} eris.ovoo[n, c, m, j] * m[i, m, n, a, b, c]
    for i in 0..nocc {
        for m in 0..nocc {
            for n in 0..nocc {
                let imn = ((i * nocc + m) * nocc + n) * v3;
                for c in 0..nvir {
                    for a in 0..nvir {
                        for b in 0..nvir {
                            let m_val = m_vec[imn + (a * nvir + b) * nvir + c];
                            for j in 0..nocc {
                                joovv[[i, j, a, b]] -= eris.ovoo[[n, c, m, j]] * m_val;
                            }
                        }
                    }
                }
            }
        }
    }
    drop(m_vec);

    // Symmetrize joovv = joovv + joovv.transpose(1, 0, 3, 2) and add fov * rw
    let mut l2_t = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
    for i in 0..nocc {
        for j in 0..nocc {
            let ij = i * nocc + j;
            for a in 0..nvir {
                for b in 0..nvir {
                    let ab = (a * nvir + b) * nvir;
                    let mut val = joovv[[i, j, a, b]] + joovv[[j, i, b, a]];
                    for k in 0..nocc {
                        let ijk_ab = (ij * nocc + k) * v3 + ab;
                        for c in 0..nvir {
                            val += fov[[k, c]] * rw_vec[ijk_ab + c];
                        }
                    }
                    l2_t[[i, j, a, b]] = val / (eia[[i, a]] + eia[[j, b]]);
                }
            }
        }
    }

    Ok((l1_t, l2_t))
}
/// Perform one Restricted CCSD $\Lambda$ update step $(\lambda_1, \lambda_2) \to (\lambda_1^{\text{new}}, \lambda_2^{\text{new}})$
/// (`pyscf/cc/rccsd_lambda.py::update_lambda` and `pyscf/cc/ccsd_t_lambda_slow.py::update_lambda`).
pub fn update_lambda(
    eris: &RccsdEris,
    amps: &RccsdAmplitudes,
    lambda: &RccsdLambdaAmplitudes,
    imds: &RccsdLambdaIntermediates,
    level_shift: Real,
    source: &LambdaSource,
) -> Result<RccsdLambdaAmplitudes> {
    let t1 = &amps.t1;
    let t2 = &amps.t2;
    let l1 = &lambda.l1;
    let l2 = &lambda.l2;
    let nocc = eris.nocc;
    let nvir = eris.nvir;

    let mut l1new = Array2::<Real>::zeros((nocc, nvir));
    // tau[i, j, a, b] = t2[i, j, a, b] + t1[i, a] * t1[j, b]
    let tau = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
        t2[[i, j, a, b]] + t1[[i, a]] * t1[[j, b]]
    });
    // theta[i, j, a, b] = 2 * t2[i, j, a, b] - t2[i, j, b, a]
    let theta = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
        2.0 * t2[[i, j, a, b]] - t2[[i, j, b, a]]
    });

    // mvv[b, a] = sum_{k,l,c} l2[k, l, c, a] * theta[k, l, c, b]
    let mut mvv = Array2::<Real>::zeros((nvir, nvir));
    for b in 0..nvir {
        for a in 0..nvir {
            let mut acc = 0.0;
            for k in 0..nocc {
                for l in 0..nocc {
                    for c in 0..nvir {
                        acc += l2[[k, l, c, a]] * theta[[k, l, c, b]];
                    }
                }
            }
            mvv[[b, a]] = acc;
        }
    }

    // moo[i, j] = sum_{k,c,d} l2[k, i, c, d] * theta[k, j, c, d]
    let mut moo = Array2::<Real>::zeros((nocc, nocc));
    for i in 0..nocc {
        for j in 0..nocc {
            let mut acc = 0.0;
            for k in 0..nocc {
                for c in 0..nvir {
                    for d in 0..nvir {
                        acc += l2[[k, i, c, d]] * theta[[k, j, c, d]];
                    }
                }
            }
            moo[[i, j]] = acc;
        }
    }

    // mvv1[b, c] = sum_j l1[j, c] * t1[j, b] + mvv[b, c]
    let mut mvv1 = mvv.clone();
    for b in 0..nvir {
        for c in 0..nvir {
            for j in 0..nocc {
                mvv1[[b, c]] += l1[[j, c]] * t1[[j, b]];
            }
        }
    }

    // moo1[i, k] = sum_c l1[i, c] * t1[k, c] + moo[i, k]
    let mut moo1 = moo.clone();
    for i in 0..nocc {
        for k in 0..nocc {
            for c in 0..nvir {
                moo1[[i, k]] += l1[[i, c]] * t1[[k, c]];
            }
        }
    }

    // m3[i, j, a, b] = 0.5 * (sum_{c,d} l2[i, j, c, d] * vvvv[a, c, b, d]
    //                       + sum_{k,l} l2[k, l, a, b] * imds.woooo[i, k, j, l]
    //                       + sum_{k,l,c,d} ovov[k, a, l, b] * l2[i, j, c, d] * tau[k, l, c, d])
    //                - sum_{k,c,d} ovvv[k, b, c, a] * l2[i, j, c, d] * t1[k, d]
    let o2 = nocc * nocc;
    let v2 = nvir * nvir;
    let ov = nocc * nvir;
    let mut m3 = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
    if nocc > 0 && nvir > 0 {
        let l2_2d = l2.view().into_shape_with_order((o2, v2)).unwrap();
        let tau_2d = tau.view().into_shape_with_order((o2, v2)).unwrap();
        let mut l2tau_2d = Array2::<Real>::zeros((o2, o2));
        gemm_view(1.0, l2_2d, tau_2d.t(), 0.0, l2tau_2d.view_mut())
            .map_err(|e| invalid(format!("update_lambda l2tau GEMM: {e}")))?;

        let l2_3d = l2.view().into_shape_with_order((o2 * nvir, nvir)).unwrap();
        let mut l2t1_2d = Array2::<Real>::zeros((o2 * nvir, nocc));
        gemm_view(1.0, l2_3d, t1.t(), 0.0, l2t1_2d.view_mut())
            .map_err(|e| invalid(format!("update_lambda l2t1 GEMM: {e}")))?;
        let l2t1_o2_ov = l2t1_2d.view().into_shape_with_order((o2, ov)).unwrap();

        if imds.vvvv_cd_ab.is_empty() {
            return Err(invalid("update_lambda requires the pre-transposed vvvv intermediate"));
        } else {
            let mut m3_2d = m3.view_mut().into_shape_with_order((o2, v2)).unwrap();
            gemm_view(0.5, l2_2d, imds.vvvv_cd_ab.view(), 0.0, m3_2d.view_mut())
                .map_err(|e| invalid(format!("update_lambda vvvv GEMM: {e}")))?;
        }
        let mut m3_2d = m3.view_mut().into_shape_with_order((o2, v2)).unwrap();
        gemm_view(0.5, imds.woooo_ij_kl.view(), l2_2d, 1.0, m3_2d.view_mut())
            .map_err(|e| invalid(format!("update_lambda woooo GEMM: {e}")))?;
        gemm_view(
            0.5,
            l2tau_2d.view(),
            imds.ovov_kl_ab.view(),
            1.0,
            m3_2d.view_mut(),
        )
        .map_err(|e| invalid(format!("update_lambda ovov GEMM: {e}")))?;
        gemm_view(
            -1.0,
            l2t1_o2_ov,
            imds.ovvv_ck_ab.view(),
            1.0,
            m3_2d.view_mut(),
        )
        .map_err(|e| invalid(format!("update_lambda ovvv GEMM: {e}")))?;
    }

    // l2new initialization and linear contractions
    let mut l2new = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
    for i in 0..nocc {
        for j in 0..nocc {
            for a in 0..nvir {
                for b in 0..nvir {
                    let mut acc = 0.5 * source.s2[[i, j, a, b]]
                        + m3[[i, j, a, b]]
                        + l1[[i, a]] * imds.v4[[j, b]];
                    for c in 0..nvir {
                        acc += l2[[i, j, a, c]] * imds.v1[[c, b]];
                        acc -= mvv1[[c, a]] * eris.ovov[[i, c, j, b]];
                        acc += l1[[j, c]] * eris.ovvv[[i, a, c, b]];
                    }
                    for k in 0..nocc {
                        acc -= l2[[i, k, a, b]] * imds.v2[[j, k]];
                        acc -= moo1[[i, k]] * eris.ovov[[k, a, j, b]];
                        acc -= l1[[k, a]] * eris.ovoo[[j, b, i, k]];
                    }
                    l2new[[i, j, a, b]] = acc;
                }
            }
        }
    }

    // Ring contractions on l2new via GEMM:
    if nocc > 0 && nvir > 0 {
        let mut l2th_ia_kc = Array2::<Real>::zeros((ov, ov));
        let mut l2_ia_kc = Array2::<Real>::zeros((ov, ov));
        for i in 0..nocc {
            for a in 0..nvir {
                let ia = i * nvir + a;
                for k in 0..nocc {
                    for c in 0..nvir {
                        let kc = k * nvir + c;
                        let l_ikac = l2[[i, k, a, c]];
                        let l_ikca = l2[[i, k, c, a]];
                        l2th_ia_kc[[ia, kc]] = 2.0 * l_ikac - l_ikca;
                        l2_ia_kc[[ia, kc]] = l_ikca;
                    }
                }
            }
        }
        let mut ring_th = Array2::<Real>::zeros((ov, ov));
        let mut ring_alt = Array2::<Real>::zeros((ov, ov));
        gemm_view(
            1.0,
            l2th_ia_kc.view(),
            imds.wovvo_kc_jb.view(),
            0.0,
            ring_th.view_mut(),
        )
        .map_err(|e| invalid(format!("update_lambda ring_th GEMM: {e}")))?;
        gemm_view(
            1.0,
            l2_ia_kc.view(),
            imds.wovvo_alt_kc_jb.view(),
            0.0,
            ring_alt.view_mut(),
        )
        .map_err(|e| invalid(format!("update_lambda ring_alt GEMM: {e}")))?;

        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    let ia = i * nvir + a;
                    let ja = j * nvir + a;
                    for b in 0..nvir {
                        let jb = j * nvir + b;
                        let ib = i * nvir + b;
                        l2new[[i, j, a, b]] +=
                            0.5 * ring_th[[ia, jb]] + 0.5 * ring_alt[[ia, jb]] + ring_alt[[ja, ib]];
                    }
                }
            }
        }
    }

    // tmp[j, b] = t1[j, b] + sum_{k,c} l1[k, c] * theta[k, j, c, b]
    //           - sum_d mvv1[b, d] * t1[j, d] - sum_l moo[l, j] * t1[l, b]
    let mut tmp_ov = Array2::<Real>::zeros((nocc, nvir));
    for j in 0..nocc {
        for b in 0..nvir {
            let mut acc = 0.0;
            for k in 0..nocc {
                acc -= moo[[k, j]] * t1[[k, b]];
                for c in 0..nvir {
                    acc += l1[[k, c]] * theta[[k, j, c, b]];
                }
            }
            for d in 0..nvir {
                acc -= mvv1[[b, d]] * t1[[j, d]];
            }
            tmp_ov[[j, b]] += acc;
        }
    }

    // Assemble l1new
    for i in 0..nocc {
        for a in 0..nvir {
            let mut acc = source.s1[[i, a]];
            for k in 0..nocc {
                acc -= moo[[i, k]] * imds.v4[[k, a]];
                acc -= l1[[k, a]] * imds.v2[[i, k]];
            }
            for c in 0..nvir {
                acc -= mvv[[c, a]] * imds.v4[[i, c]];
                acc += l1[[i, c]] * imds.v1[[c, a]];
            }
            for j in 0..nocc {
                for b in 0..nvir {
                    let ovov1_jbia = 2.0 * eris.ovov[[j, b, i, a]] - eris.ovov[[j, a, i, b]];
                    acc += ovov1_jbia * tmp_ov[[j, b]];
                    acc += (2.0 * m3[[i, j, a, b]] + 2.0 * m3[[j, i, b, a]]
                        - m3[[i, j, b, a]]
                        - m3[[j, i, a, b]])
                        * t1[[j, b]];
                    acc += l1[[j, b]] * (2.0 * eris.ovvo[[i, a, b, j]] - eris.oovv[[i, j, b, a]]);
                    acc += (2.0 * l2[[i, j, a, b]] - l2[[i, j, b, a]]) * imds.w3[[b, j]];
                }
            }
            for b in 0..nvir {
                for c in 0..nvir {
                    acc += (2.0 * eris.ovvv[[i, a, c, b]] - eris.ovvv[[i, b, c, a]]) * mvv1[[b, c]];
                }
            }
            for k in 0..nocc {
                for j in 0..nocc {
                    acc -= (2.0 * eris.ovoo[[i, a, j, k]] - eris.ovoo[[j, a, i, k]]) * moo1[[k, j]];
                }
            }
            for j in 0..nocc {
                for b in 0..nvir {
                    for c in 0..nvir {
                        acc -= l2[[i, j, b, c]] * imds.wvvvo[[b, a, c, j]];
                    }
                }
            }
            for k in 0..nocc {
                for j in 0..nocc {
                    for c in 0..nvir {
                        acc -= l2[[k, j, c, a]] * imds.woovo[[i, j, c, k]];
                    }
                }
            }
            l1new[[i, a]] = acc;
        }
    }

    // Divide by orbital energy denominators and add l1, l2 (plus optional CCSD(T) l1_t, l2_t)
    let eia = Array2::from_shape_fn((nocc, nvir), |(i, a)| {
        eris.fock[[i, i]] - (eris.fock[[nocc + a, nocc + a]] + level_shift)
    });
    for i in 0..nocc {
        for a in 0..nvir {
            l1new[[i, a]] = l1new[[i, a]] / eia[[i, a]] + l1[[i, a]];
        }
    }
    if let Some(l1_t) = &imds.l1_t {
        l1new += l1_t;
    }

    let mut l2_out = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
    for i in 0..nocc {
        for j in 0..nocc {
            for a in 0..nvir {
                for b in 0..nvir {
                    let sym = l2new[[i, j, a, b]] + l2new[[j, i, b, a]];
                    l2_out[[i, j, a, b]] = sym / (eia[[i, a]] + eia[[j, b]]) + l2[[i, j, a, b]];
                }
            }
        }
    }
    if let Some(l2_t) = &imds.l2_t {
        l2_out += l2_t;
    }

    Ok(RccsdLambdaAmplitudes {
        l1: l1new,
        l2: l2_out,
    })
}

/// lambda-independent terms ("source") of the Lambda equations in pyscf's l-space.
///
/// With `y1 = dF/dt1` and `y2 = dF/dt2` (all `ijab` independent, then symmetrized under
/// `(ij,ab) -> (ji,ba)`), the l-space source is `s1 = y1 / 2` and `s2 = theta^{-1}(y2)` with
/// `theta^{-1}(y) = (2 y + y^{(ab)}) / 3`; the unit CCSD energy gives
/// `s1 = f_ov + ovov1 . t1`, `s2 = (ia|jb)`. Only the part of `s2` symmetric under
/// `(ij,ab) -> (ji,ba)` is used.
#[derive(Debug, Clone)]
pub struct LambdaSource {
    /// Singles source `(nocc, nvir)`.
    pub s1: Array2<Real>,
    /// Doubles source `(nocc, nocc, nvir, nvir)`.
    pub s2: Array4<Real>,
}

impl LambdaSource {
    /// Zero source.
    pub fn zeros(nocc: usize, nvir: usize) -> Self {
        Self {
            s1: Array2::zeros((nocc, nvir)),
            s2: Array4::zeros((nocc, nocc, nvir, nvir)),
        }
    }

    /// Source of the unit CCSD correlation energy (`pyscf` hard-wired source).
    pub fn unit_ccsd(eris: &RccsdEris, amps: &RccsdAmplitudes) -> Self {
        let (nocc, nvir) = amps.t1.dim();
        let fov = eris.fock.slice(ndarray::s![0..nocc, nocc..nocc + nvir]);
        let mut out = Self::zeros(nocc, nvir);
        for i in 0..nocc {
            for a in 0..nvir {
                let mut acc = fov[[i, a]];
                for j in 0..nocc {
                    for b in 0..nvir {
                        acc += (2.0 * eris.ovov[[j, b, i, a]] - eris.ovov[[j, a, i, b]])
                            * amps.t1[[j, b]];
                    }
                }
                out.s1[[i, a]] = acc;
            }
        }
        out.s2.assign(&eris.ovov.view().permuted_axes([0, 2, 1, 3]));
        out
    }

    /// Build the l-space source from the amplitude derivatives `y1 = dF/dt1`, `y2 = dF/dt2`.
    pub fn from_amplitude_derivative(y1: &Array2<Real>, y2: &Array4<Real>) -> Self {
        let (nocc, nvir) = y1.dim();
        let s2 = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
            (2.0 * y2[[i, j, a, b]] + y2[[i, j, b, a]]) / 3.0
        });
        Self { s1: y1.mapv(|v| 0.5 * v), s2 }
    }

    /// `self += w * other`.
    pub fn add_scaled(&mut self, w: Real, other: &Self) {
        self.s1.scaled_add(w, &other.s1);
        self.s2.scaled_add(w, &other.s2);
    }

    /// Source of the perturbative-triples energy `E_T` (weight 1), from the pyscf
    /// `ccsd_t_lambda_slow` additive terms: `s1 = e_ia l1_t`, `s2 = (e_ia + e_jb) l2_t`.
    pub fn triples(eris: &RccsdEris, amps: &RccsdAmplitudes) -> Result<Self> {
        let (nocc, nvir) = amps.t1.dim();
        let mut out = Self::zeros(nocc, nvir);
        if nocc <= 1 || nvir == 0 {
            return Ok(out);
        }
        let (l1_t, l2_t) = rccsd_t_lambda_extra(eris, amps)?;
        let eia = |i: usize, a: usize| eris.mo_energy[i] - eris.mo_energy[nocc + a];
        for i in 0..nocc {
            for a in 0..nvir {
                out.s1[[i, a]] = eia(i, a) * l1_t[[i, a]];
                for j in 0..nocc {
                    for b in 0..nvir {
                        out.s2[[i, j, a, b]] = (eia(i, a) + eia(j, b)) * l2_t[[i, j, a, b]];
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Settings of the Lambda solve.
#[derive(Debug, Clone, Copy)]
pub struct LambdaSettings {
    /// Maximum iterations.
    pub max_cycles: usize,
    /// `||l_new - l_old||_2` convergence threshold.
    pub conv_tol_norml: Real,
    /// DIIS subspace size (0 disables DIIS).
    pub diis_space: usize,
    /// Denominator level shift (does not change the fixed point).
    pub level_shift: Real,
}

impl Default for LambdaSettings {
    fn default() -> Self {
        Self { max_cycles: 200, conv_tol_norml: 1e-11, diis_space: 8, level_shift: 0.0 }
    }
}

/// Result of a Lambda solve.
#[derive(Debug, Clone)]
pub struct RccsdLambdaResult {
    /// Whether the iteration converged.
    pub converged: bool,
    /// Iterations used.
    pub cycles: usize,
    /// Final update norm.
    pub norm_l: Real,
    /// Converged `(l1, l2)`.
    pub lambda: RccsdLambdaAmplitudes,
}

/// Solve the Lambda equations `A(l) + source = 0` by the pyscf fixed-point iteration with DIIS.
pub fn solve_lambda_with_source(
    solver: &Rccsd,
    amps: &RccsdAmplitudes,
    source: &LambdaSource,
    settings: LambdaSettings,
) -> Result<RccsdLambdaResult> {
    let imds = make_lambda_intermediates(&solver.eris, amps);
    let mut lambda = RccsdLambdaAmplitudes { l1: amps.t1.clone(), l2: amps.t2.clone() };
    let mut diis = (settings.diis_space > 0).then(|| CcDiis::new(settings.diis_space));
    let (mut converged, mut cycles, mut norm_l) = (false, 0usize, Real::INFINITY);
    for istep in 0..settings.max_cycles {
        let next = update_lambda(&solver.eris, amps, &lambda, &imds, settings.level_shift, source)?;
        let vec_old = Rccsd::amplitudes_to_vector(&RccsdAmplitudes { t1: lambda.l1.clone(), t2: lambda.l2.clone() });
        let mut vec_new = Rccsd::amplitudes_to_vector(&RccsdAmplitudes { t1: next.l1.clone(), t2: next.l2.clone() });
        norm_l = vec_new.iter().zip(&vec_old).map(|(a, b)| (a - b) * (a - b)).sum::<Real>().sqrt();
        if !norm_l.is_finite() {
            return Err(invalid("RCCSD lambda iteration produced non-finite norm"));
        }
        lambda = next;
        if let Some(d) = diis.as_mut() {
            d.update(&mut vec_new)?;
            let u = solver.vector_to_amplitudes(&vec_new)?;
            lambda = RccsdLambdaAmplitudes { l1: u.t1, l2: u.t2 };
        }
        cycles = istep + 1;
        if norm_l < settings.conv_tol_norml {
            converged = true;
            break;
        }
    }
    Ok(RccsdLambdaResult { converged, cycles, norm_l, lambda })
}

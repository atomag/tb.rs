// SPDX-License-Identifier: MPL-2.0
//! Raw (reference-undressed) CCSD and CCSD(T) density intermediates.
//!
//! The equations follow `pyscf/cc/ccsd_rdm.py` and `pyscf/cc/ccsd_t_rdm_slow.py`; the unit tests of
//! [`super`] validate them against finite differences of the converged energy.

use super::lambda::RccsdLambdaAmplitudes;
use super::{invalid, Real};
use crate::ccsd::{RccsdAmplitudes, RccsdEris};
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
/// One-particle density matrix intermediates `(doo, dov, dvo, dvv)` in active MO basis
/// (`pyscf/cc/ccsd_rdm.py::_gamma1_intermediates`).
#[derive(Debug, Clone)]
pub struct RccsdGamma1 {
    /// Occupied-occupied block `doo` of shape `(nocc, nocc)`.
    pub doo: Array2<Real>,
    /// Occupied-virtual block `dov` of shape `(nocc, nvir)`.
    pub dov: Array2<Real>,
    /// Virtual-occupied block `dvo` of shape `(nvir, nocc)`.
    pub dvo: Array2<Real>,
    /// Virtual-virtual block `dvv` of shape `(nvir, nvir)`.
    pub dvv: Array2<Real>,
}

/// Two-particle density matrix intermediates in Chemist's notation in active MO basis
/// (`pyscf/cc/ccsd_rdm.py::_gamma2_intermediates`).
#[derive(Debug, Clone)]
pub struct RccsdGamma2 {
    /// `(nocc, nvir, nocc, nvir)` block.
    pub dovov: Array4<Real>,
    /// `(nvir, nvir, nvir, nvir)` block.
    pub dvvvv: Array4<Real>,
    /// `(nocc, nocc, nocc, nocc)` block.
    pub doooo: Array4<Real>,
    /// `(nocc, nocc, nvir, nvir)` block.
    pub doovv: Array4<Real>,
    /// `(nocc, nvir, nvir, nocc)` block.
    pub dovvo: Array4<Real>,
    /// `(nocc, nvir, nvir, nvir)` block.
    pub dovvv: Array4<Real>,
    /// `(nocc, nocc, nocc, nvir)` block.
    pub dooov: Array4<Real>,
}

/// Compute Restricted CCSD 1-RDM intermediates `(doo, dov, dvo, dvv)`
/// (`pyscf/cc/ccsd_rdm.py::_gamma1_intermediates`).
pub fn rccsd_gamma1_intermediates(
    amps: &RccsdAmplitudes,
    lambda: &RccsdLambdaAmplitudes,
) -> RccsdGamma1 {
    let t1 = &amps.t1;
    let t2 = &amps.t2;
    let l1 = &lambda.l1;
    let l2 = &lambda.l2;
    let (nocc, nvir) = t1.dim();

    let theta = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
        2.0 * t2[[i, j, a, b]] - t2[[i, j, b, a]]
    });

    // doo[i, j] = - sum_a t1[j, a] * l1[i, a] - sum_{k,a,b} theta[j, k, a, b] * l2[i, k, a, b]
    let mut doo = Array2::<Real>::zeros((nocc, nocc));
    for i in 0..nocc {
        for j in 0..nocc {
            let mut acc = 0.0;
            for a in 0..nvir {
                acc -= t1[[j, a]] * l1[[i, a]];
            }
            for k in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        acc -= theta[[j, k, a, b]] * l2[[i, k, a, b]];
                    }
                }
            }
            doo[[i, j]] = acc;
        }
    }

    // dvv[a, b] = sum_i t1[i, a] * l1[i, b] + sum_{j,i,c} theta[j, i, c, a] * l2[j, i, c, b]
    let mut dvv = Array2::<Real>::zeros((nvir, nvir));
    for a in 0..nvir {
        for b in 0..nvir {
            let mut acc = 0.0;
            for i in 0..nocc {
                acc += t1[[i, a]] * l1[[i, b]];
            }
            for j in 0..nocc {
                for i in 0..nocc {
                    for c in 0..nvir {
                        acc += theta[[j, i, c, a]] * l2[[j, i, c, b]];
                    }
                }
            }
            dvv[[a, b]] = acc;
        }
    }

    // xtv[i, m] = sum_e t1[i, e] * l1[m, e]
    // xt1[m, i] = sum_{n,e,f} l2[m, n, e, f] * theta[i, n, e, f]
    // xt2[e, a] = sum_{m,n,f} l2[m, n, a, f] * theta[m, n, e, f]
    let mut xtv = Array2::<Real>::zeros((nocc, nocc));
    let mut xt1 = Array2::<Real>::zeros((nocc, nocc));
    for i in 0..nocc {
        for m in 0..nocc {
            let mut acc_v = 0.0;
            for e in 0..nvir {
                acc_v += t1[[i, e]] * l1[[m, e]];
            }
            xtv[[i, m]] = acc_v;

            let mut acc_1 = 0.0;
            for n in 0..nocc {
                for e in 0..nvir {
                    for f in 0..nvir {
                        acc_1 += l2[[m, n, e, f]] * theta[[i, n, e, f]];
                    }
                }
            }
            xt1[[m, i]] = acc_1;
        }
    }

    let mut xt2 = Array2::<Real>::zeros((nvir, nvir));
    for e in 0..nvir {
        for a in 0..nvir {
            let mut acc = 0.0;
            for m in 0..nocc {
                for n in 0..nocc {
                    for f in 0..nvir {
                        acc += l2[[m, n, a, f]] * theta[[m, n, e, f]];
                    }
                }
            }
            xt2[[e, a]] = acc;
        }
    }

    // dvo[a, i] = t1[i, a] - sum_m xtv[i, m] * t1[m, a]
    //           + sum_{m,e} theta[i, m, a, e] * l1[m, e]
    //           - sum_m xt1[m, i] * t1[m, a]
    //           - sum_e t1[i, e] * xt2[e, a]
    let mut dvo = Array2::<Real>::zeros((nvir, nocc));
    for a in 0..nvir {
        for i in 0..nocc {
            let mut acc = t1[[i, a]];
            for m in 0..nocc {
                acc -= (xtv[[i, m]] + xt1[[m, i]]) * t1[[m, a]];
                for e in 0..nvir {
                    acc += theta[[i, m, a, e]] * l1[[m, e]];
                }
            }
            for e in 0..nvir {
                acc -= t1[[i, e]] * xt2[[a, e]];
            }
            dvo[[a, i]] = acc;
        }
    }

    RccsdGamma1 {
        doo,
        dov: l1.clone(),
        dvo,
        dvv,
    }
}

/// Compute Restricted CCSD 2-RDM intermediates in Chemist's notation
/// (`pyscf/cc/ccsd_rdm.py::_gamma2_outcore`).
pub fn rccsd_gamma2_intermediates(
    amps: &RccsdAmplitudes,
    lambda: &RccsdLambdaAmplitudes,
) -> RccsdGamma2 {
    let t1 = &amps.t1;
    let t2 = &amps.t2;
    let l1 = &lambda.l1;
    let l2 = &lambda.l2;
    let (nocc, nvir) = t1.dim();

    let theta = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
        2.0 * t2[[i, j, a, b]] - t2[[i, j, b, a]]
    });
    let tau = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
        t2[[i, j, a, b]] + t1[[i, a]] * t1[[j, b]]
    });

    // pvOOv[a, i, j, b] = sum_{k,c} l2[i, k, c, a] * t2[j, k, c, b]
    // pvoOV[a, i, j, b] = - sum_{k,c} l2[i, k, c, a] * t2[j, k, b, c]
    //                   + sum_{k,c} l2[i, k, a, c] * theta[j, k, b, c]
    let mut p_voov_alt = Array4::<Real>::zeros((nvir, nocc, nocc, nvir));
    let mut p_voov_cap = Array4::<Real>::zeros((nvir, nocc, nocc, nvir));
    for a in 0..nvir {
        for i in 0..nocc {
            for j in 0..nocc {
                for b in 0..nvir {
                    let mut acc_alt = 0.0;
                    let mut acc_cap = 0.0;
                    for k in 0..nocc {
                        for c in 0..nvir {
                            acc_alt += l2[[i, k, c, a]] * t2[[j, k, c, b]];
                            acc_cap += -l2[[i, k, c, a]] * t2[[j, k, b, c]]
                                + l2[[i, k, a, c]] * theta[[j, k, b, c]];
                        }
                    }
                    p_voov_alt[[a, i, j, b]] = acc_alt;
                    p_voov_cap[[a, i, j, b]] = acc_cap;
                }
            }
        }
    }

    // moo[j, l] = sum_d (2 * pvOOv[d, l, j, d] + pvoOV[d, l, j, d])
    let mut moo = Array2::<Real>::zeros((nocc, nocc));
    for j in 0..nocc {
        for l in 0..nocc {
            let mut acc = 0.0;
            for d in 0..nvir {
                acc += 2.0 * p_voov_alt[[d, l, j, d]] + p_voov_cap[[d, l, j, d]];
            }
            moo[[j, l]] = acc;
        }
    }

    // mvv[d, b] = sum_l (2 * pvOOv[b, l, l, d] + pvoOV[b, l, l, d])
    let mut mvv = Array2::<Real>::zeros((nvir, nvir));
    for d in 0..nvir {
        for b in 0..nvir {
            let mut acc = 0.0;
            for l in 0..nocc {
                acc += 2.0 * p_voov_alt[[b, l, l, d]] + p_voov_cap[[b, l, l, d]];
            }
            mvv[[d, b]] = acc;
        }
    }

    // mia[i, a] = sum_{k,c} l1[k, c] * (2 * t2[i, k, a, c] - t2[i, k, c, a])
    let mut mia = Array2::<Real>::zeros((nocc, nvir));
    for i in 0..nocc {
        for a in 0..nvir {
            let mut acc = 0.0;
            for k in 0..nocc {
                for c in 0..nvir {
                    acc += l1[[k, c]] * theta[[i, k, a, c]];
                }
            }
            mia[[i, a]] = acc;
        }
    }

    // mab[c, b] = sum_k l1[k, c] * t1[k, b]
    let mut mab = Array2::<Real>::zeros((nvir, nvir));
    for c in 0..nvir {
        for b in 0..nvir {
            let mut acc = 0.0;
            for k in 0..nocc {
                acc += l1[[k, c]] * t1[[k, b]];
            }
            mab[[c, b]] = acc;
        }
    }

    // mij[j, k] = sum_c l1[k, c] * t1[j, c] + 0.5 * moo[j, k]
    let mut mij = Array2::<Real>::zeros((nocc, nocc));
    for j in 0..nocc {
        for k in 0..nocc {
            let mut acc = 0.5 * moo[[j, k]];
            for c in 0..nvir {
                acc += l1[[k, c]] * t1[[j, c]];
            }
            mij[[j, k]] = acc;
        }
    }

    // goooo[i, j, k, l] = 0.5 * sum_{a,b} tau[i, j, a, b] * l2[k, l, a, b]
    // doooo = 2 * goooo.transpose(0, 2, 1, 3) - goooo.transpose(0, 3, 1, 2)
    let mut goooo = Array4::<Real>::zeros((nocc, nocc, nocc, nocc));
    for i in 0..nocc {
        for j in 0..nocc {
            for k in 0..nocc {
                for l in 0..nocc {
                    let mut acc = 0.0;
                    for a in 0..nvir {
                        for b in 0..nvir {
                            acc += tau[[i, j, a, b]] * l2[[k, l, a, b]];
                        }
                    }
                    goooo[[i, j, k, l]] = 0.5 * acc;
                }
            }
        }
    }
    let doooo = Array4::from_shape_fn((nocc, nocc, nocc, nocc), |(i, k, j, l)| {
        2.0 * goooo[[i, j, k, l]] - goooo[[i, j, l, k]]
    });

    // gooov[j, k, i, a]:
    //   sum_c t1[k, c] * pvOOv[c, i, j, a]
    // - sum_c t1[j, c] * pvoOV[c, i, k, a]
    // - 0.5 * moo[j, i] * t1[k, a]
    // + 2.0 * sum_l t1[l, a] * goooo[j, k, i, l]
    // - sum_b l1[i, b] * tau[j, k, b, a]
    // - sum_b l2[j, k, b, a] * t1[i, b]
    // dooov = 2 * gooov.transpose(0, 2, 1, 3) - gooov.transpose(1, 2, 0, 3)
    let mut gooov = Array4::<Real>::zeros((nocc, nocc, nocc, nvir));
    for j in 0..nocc {
        for k in 0..nocc {
            for i in 0..nocc {
                for a in 0..nvir {
                    let mut acc = -0.5 * moo[[j, i]] * t1[[k, a]];
                    for c in 0..nvir {
                        acc += t1[[k, c]] * p_voov_alt[[c, i, j, a]];
                        acc -= t1[[j, c]] * p_voov_cap[[c, i, k, a]];
                        acc -= l1[[i, c]] * tau[[j, k, c, a]];
                        acc -= l2[[j, k, c, a]] * t1[[i, c]];
                    }
                    for l in 0..nocc {
                        acc += 2.0 * t1[[l, a]] * goooo[[j, k, i, l]];
                    }
                    gooov[[j, k, i, a]] = acc;
                }
            }
        }
    }
    let dooov = Array4::from_shape_fn((nocc, nocc, nocc, nvir), |(j, i, k, a)| {
        2.0 * gooov[[j, k, i, a]] - gooov[[k, j, i, a]]
    });

    // Pass 2: goovv, dovvo, doovv, dovov
    let mut goovv = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));
    let mut dovvo = Array4::<Real>::zeros((nocc, nvir, nvir, nocc));
    let mut doovv = Array4::<Real>::zeros((nocc, nocc, nvir, nvir));

    // tau_half[i, j, a, b] = t1[i, a] * t1[j, b] + 0.5 * t2[i, j, a, b]
    let tau_half = Array4::from_shape_fn((nocc, nocc, nvir, nvir), |(i, j, a, b)| {
        t1[[i, a]] * t1[[j, b]] + 0.5 * t2[[i, j, a, b]]
    });

    for i in 0..nocc {
        for j in 0..nocc {
            for a in 0..nvir {
                for b in 0..nvir {
                    let mut acc =
                        mia[[i, a]] * t1[[j, b]] + 0.5 * tau[[i, j, a, b]] + 0.5 * l2[[i, j, a, b]];
                    for k in 0..nocc {
                        acc -= mij[[j, k]] * tau[[i, k, a, b]];
                        for l in 0..nocc {
                            acc += goooo[[i, j, k, l]] * tau[[k, l, a, b]];
                        }
                    }
                    for c in 0..nvir {
                        acc -= mab[[c, b]] * t2[[i, j, a, c]];
                        acc -= 0.5 * mvv[[b, c]] * tau[[i, j, a, c]];
                    }
                    for l in 0..nocc {
                        for d in 0..nvir {
                            acc += p_voov_alt[[d, l, i, b]] * tau_half[[j, l, d, a]];
                            acc -= p_voov_cap[[d, l, i, a]] * tau_half[[j, l, d, b]];
                            acc += (p_voov_cap[[d, l, i, a]] + 0.5 * p_voov_alt[[d, l, i, a]])
                                * t2[[j, l, b, d]];
                        }
                    }
                    goovv[[i, j, a, b]] = acc;

                    // gOvvO[i, a, b, j] = pvOOv[a, i, j, b] + sum_{k,c} l2[k, i, a, c] * t1[j, c] * t1[k, b]
                    // govVO[i, a, b, j] = l1[i, a] * t1[j, b] + pvoOV[a, i, j, b] - sum_{k,c} l2[i, k, a, c] * t1[j, c] * t1[k, b]
                    let mut g_ovvo_alt = p_voov_alt[[a, i, j, b]];
                    let mut g_ovvo_cap = l1[[i, a]] * t1[[j, b]] + p_voov_cap[[a, i, j, b]];
                    for k in 0..nocc {
                        let t1_kb = t1[[k, b]];
                        for c in 0..nvir {
                            let t1_jc_kb = t1[[j, c]] * t1_kb;
                            g_ovvo_alt += l2[[k, i, a, c]] * t1_jc_kb;
                            g_ovvo_cap -= l2[[i, k, a, c]] * t1_jc_kb;
                        }
                    }
                    dovvo[[i, a, b, j]] = 2.0 * g_ovvo_cap + g_ovvo_alt;
                    // doovv = (-2*gOvvO - govVO).transpose(3, 0, 1, 2) -> doovv[j, i, a, b]
                    doovv[[j, i, a, b]] = -2.0 * g_ovvo_alt - g_ovvo_cap;
                }
            }
        }
    }

    let dovov = Array4::from_shape_fn((nocc, nvir, nocc, nvir), |(i, a, j, b)| {
        2.0 * goovv[[i, j, a, b]] - goovv[[j, i, a, b]]
    });

    // Pass 3: gvvvv, dvvvv, dovvv
    // gvvvv[a, b, c, d] = sum_{i,j} l2[i, j, a, b] * tau[i, j, c, d]
    let o2 = nocc * nocc;
    let v2 = nvir * nvir;
    let mut gvvvv = Array4::<Real>::zeros((nvir, nvir, nvir, nvir));
    if o2 > 0 && v2 > 0 {
        let l2_2d = l2.view().into_shape_with_order((o2, v2)).unwrap();
        let tau_2d = tau.view().into_shape_with_order((o2, v2)).unwrap();
        let mut gvvvv_2d = gvvvv.view_mut().into_shape_with_order((v2, v2)).unwrap();
        let _ = gemm_view(1.0, l2_2d.t(), tau_2d, 0.0, gvvvv_2d.view_mut());
    }

    // dvvvv[a, c, b, d] = gvvvv[a, b, c, d] - 0.5 * gvvvv[a, b, d, c]
    let dvvvv = Array4::from_shape_fn((nvir, nvir, nvir, nvir), |(a, c, b, d)| {
        gvvvv[[a, b, c, d]] - 0.5 * gvvvv[[a, b, d, c]]
    });

    // gvovv[a, i, b, c]:
    //   - sum_d gvvvv[a, d, b, c] * t1[i, d]
    //   + sum_k pvoOV[a, k, i, c] * t1[k, b]
    //   - sum_k pvOOv[a, k, i, b] * t1[k, c]
    //   + sum_j l1[j, a] * tau[j, i, b, c]
    //   + 0.5 * mvv[b, a] * t1[i, c]
    //   + sum_j t1[j, a] * l2[j, i, b, c]
    // dovvv = 2 * gvovv.transpose(1, 3, 0, 2) - gvovv.transpose(1, 2, 0, 3)
    let mut gvovv = Array4::<Real>::zeros((nvir, nocc, nvir, nvir));
    for a in 0..nvir {
        for i in 0..nocc {
            for b in 0..nvir {
                for c in 0..nvir {
                    let mut acc = 0.5 * mvv[[b, a]] * t1[[i, c]];
                    for d in 0..nvir {
                        acc -= gvvvv[[a, d, b, c]] * t1[[i, d]];
                    }
                    for k in 0..nocc {
                        acc += p_voov_cap[[a, k, i, c]] * t1[[k, b]];
                        acc -= p_voov_alt[[a, k, i, b]] * t1[[k, c]];
                        acc += l1[[k, a]] * tau[[k, i, b, c]];
                        acc += t1[[k, a]] * l2[[k, i, b, c]];
                    }
                    gvovv[[a, i, b, c]] = acc;
                }
            }
        }
    }

    let dovvv = Array4::from_shape_fn((nocc, nvir, nvir, nvir), |(i, c, a, b)| {
        2.0 * gvovv[[a, i, b, c]] - gvovv[[a, i, c, b]]
    });

    RccsdGamma2 {
        dovov,
        dvvvv,
        doooo,
        doovv,
        dovvo,
        dovvv,
        dooov,
    }
}

/// Helper to build the 6-index triples vectors `(w, v)` for `RCCSD(T)` RDM intermediates.
fn rccsd_t_wv_vectors(eris: &RccsdEris, amps: &RccsdAmplitudes) -> Result<(Vec<Real>, Vec<Real>)> {
    let nocc = eris.nocc;
    let nvir = eris.nvir;
    let v2 = nvir * nvir;
    let v3 = v2 * nvir;
    let o2 = nocc * nocc;
    let o3 = o2 * nocc;
    if nocc == 0 || nvir == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let t1 = &amps.t1;
    let t2 = &amps.t2;
    let fvo = eris.fock.slice(ndarray::s![nocc..nocc + nvir, 0..nocc]);
    let eia = Array2::from_shape_fn((nocc, nvir), |(i, a)| {
        eris.mo_energy[i] - eris.mo_energy[nocc + a]
    });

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
    .map_err(|e| invalid(format!("rccsd_t_wv_vectors GEMM 1: {e}")))?;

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
    .map_err(|e| invalid(format!("rccsd_t_wv_vectors GEMM 2: {e}")))?;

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
    Ok((w, v))
}

#[inline]
fn r6_at(src: &[Real], base: usize, nvir: usize, a: usize, b: usize, c: usize) -> Real {
    let abc = (a * nvir + b) * nvir + c;
    let bca = (b * nvir + c) * nvir + a;
    let cab = (c * nvir + a) * nvir + b;
    let cba = (c * nvir + b) * nvir + a;
    let acb = (a * nvir + c) * nvir + b;
    let bac = (b * nvir + a) * nvir + c;
    4.0 * src[base + abc] + src[base + bca] + src[base + cab]
        - 2.0 * src[base + cba]
        - 2.0 * src[base + acb]
        - 2.0 * src[base + bac]
}

/// Compute Restricted `CCSD(T)` 1-RDM intermediates `(doo, dov, dvo, dvv)`
/// (`pyscf/cc/ccsd_t_rdm_slow.py::_gamma1_intermediates`).
///
/// When `for_grad` is `false`, only the diagonal elements of `goo` and `gvv` are added so
/// `Tr(H * dm1) + 0.5 * Tr(ERI * dm2)` reproduces the `CCSD(T)` total energy; when `for_grad`
/// is `true`, the full `goo` and `gvv` matrices are included for analytical nuclear gradients.
pub fn rccsd_t_gamma1_intermediates(
    eris: &RccsdEris,
    amps: &RccsdAmplitudes,
    lambda: &RccsdLambdaAmplitudes,
    for_grad: bool,
) -> Result<RccsdGamma1> {
    let moments = density_moments(eris, amps)?;
    Ok(gamma1_moments(eris, amps, lambda, for_grad, &moments)?.0)
}

fn gamma1_moments(
    eris: &RccsdEris,
    amps: &RccsdAmplitudes,
    lambda: &RccsdLambdaAmplitudes,
    for_grad: bool,
    moments: &(Vec<Real>, Vec<Real>, Vec<Real>),
) -> Result<(RccsdGamma1, RccsdGamma1)> {
    let mut g1 = rccsd_gamma1_intermediates(amps, lambda);
    let base = g1.clone();
    let nocc = eris.nocc;
    let nvir = eris.nvir;
    if nocc == 0 || nvir == 0 {
        return Ok((g1.clone(), g1));
    }

    let (w, v, rw) = moments;
    let v3 = nvir * nvir * nvir;
    let o3 = nocc * nocc * nocc;
    let mut wv = vec![0.0; o3 * v3];
    for ijk in 0..o3 {
        let base = ijk * v3;
        for a in 0..nvir {
            for b in 0..nvir {
                for c in 0..nvir {
                    let abc = base + (a * nvir + b) * nvir + c;
                    wv[abc] = w[abc] + 0.5 * v[abc];
                }
            }
        }
    }

    // goo = einsum('iklabc,jklabc->ij', wv, rw)
    let mut goo = Array2::<Real>::zeros((nocc, nocc));
    let kl_v3 = nocc * nocc * v3;
    let wv_o = ndarray::ArrayView2::from_shape((nocc, kl_v3), &wv).unwrap();
    let rw_o = ndarray::ArrayView2::from_shape((nocc, kl_v3), &rw).unwrap();
    gemm_view(1.0, wv_o, rw_o.t(), 0.0, goo.view_mut())
        .map_err(|e| invalid(format!("rccsd_t_gamma1 goo GEMM: {e}")))?;

    // gvv = einsum('ijkacd,ijkbcd->ab', wv, rw)
    let mut gvv = Array2::<Real>::zeros((nvir, nvir));
    let v2 = nvir * nvir;
    for ijk in 0..o3 {
        let base = ijk * v3;
        let wv_blk = ndarray::ArrayView2::from_shape((nvir, v2), &wv[base..base + v3]).unwrap();
        let rw_blk = ndarray::ArrayView2::from_shape((nvir, v2), &rw[base..base + v3]).unwrap();
        gemm_view(1.0, wv_blk, rw_blk.t(), 1.0, gvv.view_mut())
            .map_err(|e| invalid(format!("rccsd_t_gamma1 gvv GEMM: {e}")))?;
    }

    if !for_grad {
        for i in 0..nocc {
            g1.doo[[i, i]] -= 0.5 * goo[[i, i]];
        }
        for a in 0..nvir {
            g1.dvv[[a, a]] += 0.5 * gvv[[a, a]];
        }
    } else {
        g1.doo -= &(&goo * 0.5);
        g1.dvv += &(&gvv * 0.5);
    }

    // dvo += 0.5 * einsum('ijab,ijkabc->ck', t2, rw)
    let t2 = &amps.t2;
    for i in 0..nocc {
        for j in 0..nocc {
            let ij = i * nocc + j;
            for k in 0..nocc {
                let ijk = (ij * nocc + k) * v3;
                for a in 0..nvir {
                    for b in 0..nvir {
                        let t2_val = 0.5 * t2[[i, j, a, b]];
                        let ab = (a * nvir + b) * nvir;
                        for c in 0..nvir {
                            g1.dvo[[c, k]] += t2_val * rw[ijk + ab + c];
                        }
                    }
                }
            }
        }
    }

    let mut analysis = g1.clone();
    if for_grad {
        for (dst, src) in [
            (&mut analysis.doo, &base.doo),
            (&mut analysis.dvv, &base.dvv),
        ] {
            for ((i, j), value) in dst.indexed_iter_mut() {
                if i != j {
                    *value = src[[i, j]];
                }
            }
        }
    }
    Ok((g1, analysis))
}

fn density_moments(
    eris: &RccsdEris,
    amps: &RccsdAmplitudes,
) -> Result<(Vec<Real>, Vec<Real>, Vec<Real>)> {
    let (w, v) = rccsd_t_wv_vectors(eris, amps)?;
    let n = eris.nvir;
    let mut rw = vec![0.0; w.len()];
    for ijk in 0..eris.nocc.pow(3) {
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    let base = ijk * n.pow(3);
                    rw[base + (a * n + b) * n + c] = r6_at(&w, base, n, a, b, c);
                }
            }
        }
    }
    Ok((w, v, rw))
}

/// Build both density intermediates from one set of triples moments.
pub fn rccsd_t_gamma_intermediates(
    eris: &RccsdEris,
    amps: &RccsdAmplitudes,
    lambda: &RccsdLambdaAmplitudes,
    for_grad: bool,
) -> Result<(RccsdGamma1, RccsdGamma2)> {
    let moments = density_moments(eris, amps)?;
    Ok((
        gamma1_moments(eris, amps, lambda, for_grad, &moments)?.0,
        gamma2_moments(eris, amps, lambda, &moments)?,
    ))
}

/// Compute Restricted `CCSD(T)` 2-RDM intermediates in Chemist's notation
/// (`pyscf/cc/ccsd_t_rdm_slow.py::_gamma2_intermediates`).
pub fn rccsd_t_gamma2_intermediates(
    eris: &RccsdEris,
    amps: &RccsdAmplitudes,
    lambda: &RccsdLambdaAmplitudes,
) -> Result<RccsdGamma2> {
    let moments = density_moments(eris, amps)?;
    gamma2_moments(eris, amps, lambda, &moments)
}

fn gamma2_moments(
    eris: &RccsdEris,
    amps: &RccsdAmplitudes,
    lambda: &RccsdLambdaAmplitudes,
    moments: &(Vec<Real>, Vec<Real>, Vec<Real>),
) -> Result<RccsdGamma2> {
    let mut g2 = rccsd_gamma2_intermediates(amps, lambda);
    let nocc = eris.nocc;
    let nvir = eris.nvir;
    if nocc == 0 || nvir == 0 {
        return Ok(g2);
    }

    let (_, v, rw) = moments;
    let v2 = nvir * nvir;
    let v3 = v2 * nvir;
    let o3 = nocc * nocc * nocc;
    let mut rwv = vec![0.0; o3 * v3];
    for ijk in 0..o3 {
        let base = ijk * v3;
        for a in 0..nvir {
            for b in 0..nvir {
                for c in 0..nvir {
                    let abc = base + (a * nvir + b) * nvir + c;
                    let r_w = rw[abc];
                    let r_v = r6_at(&v, base, nvir, a, b, c);
                    rwv[abc] = 2.0 * r_w + 0.5 * r_v;
                }
            }
        }
    }

    let t1 = &amps.t1;
    let t2 = &amps.t2;

    // dovov += 0.5 * einsum('kc,ijkabc->iajb', t1, rw)
    for i in 0..nocc {
        for j in 0..nocc {
            let ij = i * nocc + j;
            for k in 0..nocc {
                let ijk = (ij * nocc + k) * v3;
                for a in 0..nvir {
                    for b in 0..nvir {
                        let ab = (a * nvir + b) * nvir;
                        let mut acc = 0.0;
                        for c in 0..nvir {
                            acc += t1[[k, c]] * rw[ijk + ab + c];
                        }
                        g2.dovov[[i, a, j, b]] += 0.5 * acc;
                    }
                }
            }
        }
    }

    // dooov -= einsum('mkbc,ijkabc->jmia', t2, rwv)
    for i in 0..nocc {
        for j in 0..nocc {
            for k in 0..nocc {
                let ijk = ((i * nocc + j) * nocc + k) * v3;
                for a in 0..nvir {
                    let a_base = ijk + a * v2;
                    for m in 0..nocc {
                        let mut acc = 0.0;
                        for bc in 0..v2 {
                            let b = bc / nvir;
                            let c = bc % nvir;
                            acc += t2[[m, k, b, c]] * rwv[a_base + bc];
                        }
                        g2.dooov[[j, m, i, a]] -= acc;
                    }
                }
            }
        }
    }

    // dovvv += einsum('kjcf,ijkabc->iafb', t2, rwv)
    for i in 0..nocc {
        for j in 0..nocc {
            for k in 0..nocc {
                let ijk = ((i * nocc + j) * nocc + k) * v3;
                for a in 0..nvir {
                    for b in 0..nvir {
                        let ab = ijk + (a * nvir + b) * nvir;
                        for f in 0..nvir {
                            let mut acc = 0.0;
                            for c in 0..nvir {
                                acc += t2[[k, j, c, f]] * rwv[ab + c];
                            }
                            g2.dovvv[[i, a, f, b]] += acc;
                        }
                    }
                }
            }
        }
    }

    Ok(g2)
}

// ---------------------------------------------------------------------------
// Assembly helpers (new code)
// ---------------------------------------------------------------------------

impl RccsdGamma1 {
    /// Zero intermediates.
    pub fn zeros(nocc: usize, nvir: usize) -> Self {
        Self {
            doo: Array2::zeros((nocc, nocc)),
            dov: Array2::zeros((nocc, nvir)),
            dvo: Array2::zeros((nvir, nocc)),
            dvv: Array2::zeros((nvir, nvir)),
        }
    }

    /// `self += w * other`.
    pub fn add_scaled(&mut self, w: Real, other: &Self) {
        self.doo.scaled_add(w, &other.doo);
        self.dov.scaled_add(w, &other.dov);
        self.dvo.scaled_add(w, &other.dvo);
        self.dvv.scaled_add(w, &other.dvv);
    }
}

impl RccsdGamma2 {
    /// Zero intermediates.
    pub fn zeros(nocc: usize, nvir: usize) -> Self {
        Self {
            dovov: Array4::zeros((nocc, nvir, nocc, nvir)),
            dvvvv: Array4::zeros((nvir, nvir, nvir, nvir)),
            doooo: Array4::zeros((nocc, nocc, nocc, nocc)),
            doovv: Array4::zeros((nocc, nocc, nvir, nvir)),
            dovvo: Array4::zeros((nocc, nvir, nvir, nocc)),
            dovvv: Array4::zeros((nocc, nvir, nvir, nvir)),
            dooov: Array4::zeros((nocc, nocc, nocc, nvir)),
        }
    }

    /// `self += w * other`.
    pub fn add_scaled(&mut self, w: Real, other: &Self) {
        self.dovov.scaled_add(w, &other.dovov);
        self.dvvvv.scaled_add(w, &other.dvvvv);
        self.doooo.scaled_add(w, &other.doooo);
        self.doovv.scaled_add(w, &other.doovv);
        self.dovvo.scaled_add(w, &other.dovvo);
        self.dovvv.scaled_add(w, &other.dovvv);
        self.dooov.scaled_add(w, &other.dooov);
    }
}

/// Explicit (lambda-independent) perturbative-triples contribution to the raw densities, for the
/// unit-weight `E_T`: the `(T)` densities with `lambda = 0` minus the CCSD ones with `lambda = 0`.
/// Only the diagonal of the `(T)` oo/vv 1-RDM blocks is included (`for_grad = false`): off-diagonal
/// Fock entries are not inputs of the diagonal pseudo-Fock model.
pub fn triples_explicit_densities(
    eris: &RccsdEris,
    amps: &RccsdAmplitudes,
) -> Result<(RccsdGamma1, RccsdGamma2)> {
    let (nocc, nvir) = amps.t1.dim();
    if nocc <= 1 || nvir == 0 {
        return Ok((RccsdGamma1::zeros(nocc, nvir), RccsdGamma2::zeros(nocc, nvir)));
    }
    let zero = RccsdLambdaAmplitudes {
        l1: Array2::zeros((nocc, nvir)),
        l2: Array4::zeros((nocc, nocc, nvir, nvir)),
    };
    let moments = density_moments(eris, amps)?;
    let (mut g1, _) = gamma1_moments(eris, amps, &zero, false, &moments)?;
    let mut g2 = gamma2_moments(eris, amps, &zero, &moments)?;
    g1.add_scaled(-1.0, &rccsd_gamma1_intermediates(amps, &zero));
    g2.add_scaled(-1.0, &rccsd_gamma2_intermediates(amps, &zero));
    Ok((g1, g2))
}

/// Symmetric `(nmo, nmo)` 1-RDM-like matrix `dm1[p, q]` such that `dE = sum_pq dm1[p,q] df[p,q]`
/// for a symmetric Fock-like perturbation (`pyscf` `_make_rdm1` without the reference part).
pub fn gamma1_to_dm1(d1: &RccsdGamma1) -> Array2<Real> {
    let (nocc, nvir) = d1.dov.dim();
    let n = nocc + nvir;
    let mut dm1 = Array2::<Real>::zeros((n, n));
    for i in 0..nocc {
        for j in 0..nocc {
            dm1[[i, j]] = d1.doo[[i, j]] + d1.doo[[j, i]];
        }
        for a in 0..nvir {
            let val = d1.dov[[i, a]] + d1.dvo[[a, i]];
            dm1[[i, nocc + a]] = val;
            dm1[[nocc + a, i]] = val;
        }
    }
    for a in 0..nvir {
        for b in 0..nvir {
            dm1[[nocc + a, nocc + b]] = d1.dvv[[a, b]] + d1.dvv[[b, a]];
        }
    }
    dm1
}

/// Spin-traced 2-RDM-like tensor in chemist order from the raw intermediates (`pyscf`
/// `_make_rdm2` WITHOUT the `dm1`/reference dressing): `dE = 1/2 sum dm2[pqrs] (pq|rs)` at fixed Fock.
pub fn gamma2_to_dm2_chem(d2: &RccsdGamma2) -> Array4<Real> {
    let (nocc, nvir) = (d2.dovov.dim().0, d2.dovov.dim().1);
    let n = nocc + nvir;
    let mut dm2 = Array4::<Real>::zeros((n, n, n, n));
    for i in 0..nocc {
        for a in 0..nvir {
            for j in 0..nocc {
                for b in 0..nvir {
                    let val = d2.dovov[[i, a, j, b]] + d2.dovov[[j, b, i, a]];
                    dm2[[i, nocc + a, j, nocc + b]] = val;
                    dm2[[nocc + a, i, nocc + b, j]] = val;
                }
            }
        }
    }
    for i in 0..nocc {
        for j in 0..nocc {
            for a in 0..nvir {
                for b in 0..nvir {
                    let val = d2.doovv[[i, j, a, b]] + d2.doovv[[j, i, b, a]];
                    dm2[[i, j, nocc + a, nocc + b]] = val;
                    dm2[[nocc + a, nocc + b, i, j]] = val;
                }
            }
        }
    }
    for i in 0..nocc {
        for a in 0..nvir {
            for b in 0..nvir {
                for j in 0..nocc {
                    let val = d2.dovvo[[i, a, b, j]] + d2.dovvo[[j, b, a, i]];
                    dm2[[i, nocc + a, nocc + b, j]] = val;
                    dm2[[nocc + a, i, j, nocc + b]] = val;
                }
            }
        }
    }
    for a in 0..nvir {
        for b in 0..nvir {
            for c in 0..nvir {
                for d in 0..nvir {
                    dm2[[nocc + a, nocc + b, nocc + c, nocc + d]] =
                        2.0 * (d2.dvvvv[[a, b, c, d]] + d2.dvvvv[[b, a, d, c]]);
                }
            }
        }
    }
    for i in 0..nocc {
        for j in 0..nocc {
            for k in 0..nocc {
                for l in 0..nocc {
                    dm2[[i, j, k, l]] = 2.0 * (d2.doooo[[i, j, k, l]] + d2.doooo[[j, i, l, k]]);
                }
            }
        }
    }
    for i in 0..nocc {
        for a in 0..nvir {
            for b in 0..nvir {
                for c in 0..nvir {
                    let val = d2.dovvv[[i, a, b, c]];
                    dm2[[i, nocc + a, nocc + b, nocc + c]] = val;
                    dm2[[nocc + b, nocc + c, i, nocc + a]] = val;
                    dm2[[nocc + c, nocc + b, nocc + a, i]] = val;
                    dm2[[nocc + a, i, nocc + c, nocc + b]] = val;
                }
            }
        }
    }
    for i in 0..nocc {
        for j in 0..nocc {
            for k in 0..nocc {
                for a in 0..nvir {
                    let val = d2.dooov[[i, j, k, a]];
                    dm2[[i, j, k, nocc + a]] = val;
                    dm2[[k, nocc + a, i, j]] = val;
                    dm2[[j, i, nocc + a, k]] = val;
                    dm2[[nocc + a, k, j, i]] = val;
                }
            }
        }
    }
    Array4::from_shape_fn((n, n, n, n), |(p, q, r, s)| dm2[[q, p, s, r]])
}

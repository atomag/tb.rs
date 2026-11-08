// SPDX-License-Identifier: MPL-2.0
//! Contraction of the active-space integral adjoint with the RI factor at fixed geometry.
//!
//! `g_pqrs = sum_Q L_{pq,Q} L_{rs,Q}` with `L_{pq,Q} = sum_{mu nu} C_mu,p C_nu,q B_{mu nu,Q}` where
//! `B` is the whitened 3-centre factor on the significant AO pairs (`mu >= nu`, stored once).
//! Given `Gamma = dE/dg` (symmetric under the 8-fold group), with
//! `Lambda_{pq,Q} = dE/dL_{pq,Q} = 2 sum_rs Gamma_{pqrs} L_{rs,Q}`:
//!
//! ```text
//! Gamma_B[s, Q]   = dE/dB_{s,Q}  = sum_pq Lambda_{pq,Q} (C_mu,p C_nu,q + C_nu,p C_mu,q)   (mu != nu; one term if mu == nu)
//! dE/dC_{lam, p}  = 2 sum_{Q,q} Lambda_{pq,Q} (B_Q C)_{lam,q}
//! ```
//!
//! `dE/dC` is the active-orbital Lagrangian right-hand side at fixed RI factor (the response
//! owners add the chain `dC/dx`). `Gamma_B` is the RI-factor adjoint that must be contracted with
//! the derivative of the whitened RI factor (`dB/dR`), which is not implemented here.

use super::Real;
use ndarray::{Array2, Array4};

/// Borrowed view of the significant-pair RI factor.
#[derive(Debug, Clone, Copy)]
pub struct RiFactorView<'a, T> {
    /// Number of AOs.
    pub n: usize,
    /// Number of auxiliary functions.
    pub naux: usize,
    /// Significant AO pairs `(mu, nu)` with `mu >= nu`.
    pub pairs: &'a [(u16, u16)],
    /// Row-major `(pairs.len(), naux)` factor.
    pub b: &'a [T],
}

/// Result of [`ri_orbital_adjoint`].
#[derive(Debug, Clone)]
pub struct RiAdjoint {
    /// `dE/dC` `(n, m)` at fixed RI factor.
    pub d_c: Array2<Real>,
    /// `dE/dB` row-major `(pairs.len(), naux)`.
    pub gamma_b: Vec<Real>,
}

const Q_TILE: usize = 16;

/// Full MO-pair factor `L[Q][p][q]` (flattened `(naux, m, m)`).
fn mo_pair_factor<T: Copy + Into<Real>>(ri: &RiFactorView<'_, T>, c: &Array2<Real>) -> Vec<Real> {
    let (n, m, naux) = (ri.n, c.ncols(), ri.naux);
    let mut l = vec![0.0; naux * m * m];
    let mut tq = vec![0.0; Q_TILE * n * m];
    for q0 in (0..naux).step_by(Q_TILE) {
        let nt = (q0 + Q_TILE).min(naux) - q0;
        tq[..nt * n * m].fill(0.0);
        for (s, &(mu, nu)) in ri.pairs.iter().enumerate() {
            let (mu, nu) = (mu as usize, nu as usize);
            for qi in 0..nt {
                let b: Real = ri.b[s * naux + q0 + qi].into();
                if b == 0.0 {
                    continue;
                }
                let base = qi * n * m;
                for q in 0..m {
                    tq[base + mu * m + q] += b * c[[nu, q]];
                }
                if mu != nu {
                    for q in 0..m {
                        tq[base + nu * m + q] += b * c[[mu, q]];
                    }
                }
            }
        }
        for qi in 0..nt {
            let base = qi * n * m;
            let out = (q0 + qi) * m * m;
            for mu in 0..n {
                for p in 0..m {
                    let cp = c[[mu, p]];
                    for q in 0..m {
                        l[out + p * m + q] += cp * tq[base + mu * m + q];
                    }
                }
            }
        }
    }
    l
}

/// Active-space MO integrals `(pq|rs)` from the RI factor (test/diagnostic helper).
pub fn ri_mo_integrals<T: Copy + Into<Real>>(ri: &RiFactorView<'_, T>, c: &Array2<Real>) -> Array4<Real> {
    let m = c.ncols();
    let l = mo_pair_factor(ri, c);
    Array4::from_shape_fn((m, m, m, m), |(p, q, r, s)| {
        (0..ri.naux).map(|k| l[k * m * m + p * m + q] * l[k * m * m + r * m + s]).sum()
    })
}

/// Contract `d_g = dE/d(pq|rs)` with the RI factor: orbital Lagrangian and RI-factor adjoint.
pub fn ri_orbital_adjoint<T: Copy + Into<Real>>(
    ri: &RiFactorView<'_, T>,
    c: &Array2<Real>,
    d_g: &Array4<Real>,
) -> RiAdjoint {
    let (n, m, naux) = (ri.n, c.ncols(), ri.naux);
    let l = mo_pair_factor(ri, c);
    // Lambda[Q][p][q] = 2 sum_rs d_g[p,q,r,s] L[Q][r][s]
    let dg2 = d_g.view().into_shape_with_order((m * m, m * m)).unwrap().to_owned();
    let mut lam = vec![0.0; naux * m * m];
    for k in 0..naux {
        let lk = &l[k * m * m..(k + 1) * m * m];
        for pq in 0..m * m {
            let mut acc = 0.0;
            for rs in 0..m * m {
                acc += dg2[[pq, rs]] * lk[rs];
            }
            lam[k * m * m + pq] = 2.0 * acc;
        }
    }
    let mut d_c = Array2::<Real>::zeros((n, m));
    let mut gamma_b = vec![0.0; ri.pairs.len() * naux];
    let mut y = vec![0.0; Q_TILE * n * m];
    for q0 in (0..naux).step_by(Q_TILE) {
        let nt = (q0 + Q_TILE).min(naux) - q0;
        // Y[Q][nu][p] = sum_q C[nu,q] Lambda[Q][p][q]
        for qi in 0..nt {
            let lk = &lam[(q0 + qi) * m * m..(q0 + qi + 1) * m * m];
            for nu in 0..n {
                for p in 0..m {
                    let mut acc = 0.0;
                    for q in 0..m {
                        acc += c[[nu, q]] * lk[p * m + q];
                    }
                    y[qi * n * m + nu * m + p] = acc;
                }
            }
        }
        for (s, &(mu, nu)) in ri.pairs.iter().enumerate() {
            let (mu, nu) = (mu as usize, nu as usize);
            for qi in 0..nt {
                let b: Real = ri.b[s * naux + q0 + qi].into();
                let yb = qi * n * m;
                let mut gb = 0.0;
                for p in 0..m {
                    gb += c[[mu, p]] * y[yb + nu * m + p];
                    d_c[[mu, p]] += 2.0 * b * y[yb + nu * m + p];
                }
                if mu != nu {
                    for p in 0..m {
                        gb += c[[nu, p]] * y[yb + mu * m + p];
                        d_c[[nu, p]] += 2.0 * b * y[yb + mu * m + p];
                    }
                }
                gamma_b[s * naux + q0 + qi] = gb;
            }
        }
    }
    RiAdjoint { d_c, gamma_b }
}

//! Pure-Rust Gaussian integrals and external-space builder for model-driven revgxtb.
//!
//! Evaluates overlap, kinetic energy, electron-nuclear attraction, coordinate
//! dipole matrices, and four-center two-electron repulsion integrals (ERIs)
//! using the exact McMurchie-Davidson Hermite recurrence and a positive-series
//! downward-recurrence Boys function.
//!
//! Reference equations:
//! - Helgaker, Jorgensen, Olsen, Molecular Electronic-Structure Theory, Ch. 9:
//!   - Hermite Gaussian expansion coefficients E_t^{i,j}: Eqs. (9.5.6)-(9.5.7)
//!   - Cartesian overlap, multipole, and kinetic integrals: Eqs. (9.5.41), (9.5.43)
//!   - Hermite Coulomb auxiliary integrals R_{t,u,v}^{(n)}: Eqs. (9.9.13)-(9.9.19)
//!   - Nuclear attraction and two-electron repulsion: Eqs. (9.9.32)-(9.9.33)
//!   - Boys function downward recurrence and asymptotic series: Eqs. (9.8.9), (9.8.13)

use super::PhysicalRHF;
use crate::error::{Error, Result};
use crate::xtb::gxtb::GxtbCalculation;
use nalgebra::DMatrix;
use ndarray::Array2;
use std::f64::consts::PI;

const MAX_HERMITE_ORDER: usize = 4;

/// Pure-Rust enlarged Gaussian AO space and exact Coulomb RHF integrals
/// constructed directly from a native `GxtbCalculation` and radial exponent scales.
#[derive(Clone, Debug)]
pub struct PhysicalExternalSpace {
    /// Validated all-electron Coulomb RHF integral provider in the enlarged AO basis.
    pub physical: PhysicalRHF,
    /// Embedding matrix `(n, n0)` mapping native AOs into the enlarged AO basis.
    pub embedding: Array2<f64>,
    /// S-orthonormal external complement `(n, n - n0)` orthogonal to the native span.
    pub external: Array2<f64>,
    /// Coordinate-origin dipole matrices `[Dx, Dy, Dz]` in the enlarged AO basis.
    pub dipoles: [Array2<f64>; 3],
    /// Atom index `(0..natoms)` owning each AO in the enlarged basis.
    pub ao2atom: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct ShellSpec {
    pub(crate) center: [f64; 3],
    pub(crate) l: usize,
    pub(crate) ao_offset: usize,
    pub(crate) components: Vec<[usize; 3]>,
    pub(crate) exponents: Vec<f64>,
    pub(crate) coefficients: Vec<f64>,
}

/// Pre-evaluated AO basis values and Cartesian gradients on a molecular quadrature grid.
#[derive(Clone, Debug)]
pub struct AoGridEvaluation {
    /// Number of quadrature grid points.
    pub ngrids: usize,
    /// Number of enlarged AO basis functions.
    pub nao: usize,
    /// Row-major `(ngrids, nao)` basis values $\phi_\mu(\mathbf{r}_g)$.
    pub values: Vec<f64>,
    /// Row-major `(ngrids, nao)` basis gradients $\nabla \phi_\mu(\mathbf{r}_g)$.
    pub gradients: Vec<[f64; 3]>,
    /// Structure-of-arrays x-gradients `(ngrids, nao)` for contiguous SIMD MO contraction.
    pub(crate) grad_x: Vec<f64>,
    /// Structure-of-arrays y-gradients `(ngrids, nao)` for contiguous SIMD MO contraction.
    pub(crate) grad_y: Vec<f64>,
    /// Structure-of-arrays z-gradients `(ngrids, nao)` for contiguous SIMD MO contraction.
    pub(crate) grad_z: Vec<f64>,
}

/// Enlarged Gaussian AO basis, 1e/2e integrals, and native/external subspace maps.
#[derive(Clone, Debug)]
pub(crate) struct EnlargedGaussianBasis {
    pub(crate) shells: Vec<ShellSpec>,
    pub(crate) overlap: Array2<f64>,
    pub(crate) hcore: Array2<f64>,
    pub(crate) dipoles: [Array2<f64>; 3],
    pub(crate) eri: Vec<f64>,
    pub(crate) eri_lr: Option<Vec<f64>>,
    pub(crate) embedding: Array2<f64>,
    pub(crate) external: Array2<f64>,
    pub(crate) ao2atom: Vec<usize>,
    pub(crate) valence_charges: Vec<f64>,
}

fn invalid(msg: &str) -> Error {
    Error::InvalidInput(format!("revgxtb gaussian integrals: {msg}"))
}

const INV_ODD: [f64; 45] = [
    1.0,
    1.0 / 3.0,
    1.0 / 5.0,
    1.0 / 7.0,
    1.0 / 9.0,
    1.0 / 11.0,
    1.0 / 13.0,
    1.0 / 15.0,
    1.0 / 17.0,
    1.0 / 19.0,
    1.0 / 21.0,
    1.0 / 23.0,
    1.0 / 25.0,
    1.0 / 27.0,
    1.0 / 29.0,
    1.0 / 31.0,
    1.0 / 33.0,
    1.0 / 35.0,
    1.0 / 37.0,
    1.0 / 39.0,
    1.0 / 41.0,
    1.0 / 43.0,
    1.0 / 45.0,
    1.0 / 47.0,
    1.0 / 49.0,
    1.0 / 51.0,
    1.0 / 53.0,
    1.0 / 55.0,
    1.0 / 57.0,
    1.0 / 59.0,
    1.0 / 61.0,
    1.0 / 63.0,
    1.0 / 65.0,
    1.0 / 67.0,
    1.0 / 69.0,
    1.0 / 71.0,
    1.0 / 73.0,
    1.0 / 75.0,
    1.0 / 77.0,
    1.0 / 79.0,
    1.0 / 81.0,
    1.0 / 83.0,
    1.0 / 85.0,
    1.0 / 87.0,
    1.0 / 89.0,
];

/// Fast $n=0$ Boys function $F_0(t)$ to full `f64` precision without power-series loops.
#[inline(always)]
pub(crate) fn boys0(t: f64) -> f64 {
    if t <= 1e-3 {
        1.0 - t * ((1.0 / 3.0) - t * (0.1 - t * ((1.0 / 42.0) - t * (1.0 / 216.0))))
    } else if t >= 36.0 {
        0.5 * (PI / t).sqrt()
    } else {
        0.5 * (PI / t).sqrt() * libm::erf(t.sqrt())
    }
}

/// Evaluate Boys functions `F_0(t)..=F_nmax(t)` (`nmax <= 4`) to full f64 precision.
#[inline]
pub(crate) fn boys_all(nmax: usize, t: f64, out: &mut [f64]) {
    debug_assert!(out.len() > nmax && nmax <= MAX_HERMITE_ORDER);
    if nmax == 0 {
        out[0] = boys0(t);
        return;
    }
    if t <= 1e-3 {
        for (n, val) in out.iter_mut().enumerate().take(nmax + 1) {
            *val = INV_ODD[n]
                - t * (INV_ODD[n + 1]
                    - t * (0.5 * INV_ODD[n + 2]
                        - t * ((1.0 / 6.0) * INV_ODD[n + 3] - (1.0 / 24.0) * t * INV_ODD[n + 4])));
        }
        return;
    }
    if t >= 36.0 {
        let inv_2t = 0.5 / t;
        out[0] = 0.5 * (PI / t).sqrt();
        for k in 0..nmax {
            out[k + 1] = (2 * k + 1) as f64 * out[k] * inv_2t;
        }
        return;
    }
    let ex = (-t).exp();
    if t >= 0.5 {
        let sqrt_t = t.sqrt();
        let inv_2t = 0.5 / t;
        out[0] = 0.5 * (PI / t).sqrt() * libm::erf(sqrt_t);
        for k in 0..nmax {
            out[k + 1] = ((2 * k + 1) as f64 * out[k] - ex) * inv_2t;
        }
        return;
    }
    let two_t = 2.0 * t;
    let inv = &INV_ODD[nmax..nmax + 13];
    let mut sum = 1.0;
    for k in (1..=12).rev() {
        sum = 1.0 + two_t * inv[k] * sum;
    }
    out[nmax] = ex * inv[0] * sum;
    for n in (1..=nmax).rev() {
        out[n - 1] = (two_t * out[n] + ex) * INV_ODD[n - 1];
    }
}

/// 1D McMurchie-Davidson Hermite expansion table `E_t^{i, j}` for `i <= 1, j <= 3, t <= i + j`.
#[inline]
fn hermite_e_1d(p: f64, pa: f64, pb: f64) -> [[[f64; 5]; 4]; 2] {
    let mut e = [[[0.0; 5]; 4]; 2];
    let inv_2p = 0.5 / p;
    e[0][0][0] = 1.0;
    for j in 0..3 {
        for t in 0..=j + 1 {
            let t_minus = if t > 0 { inv_2p * e[0][j][t - 1] } else { 0.0 };
            let t_same = pb * e[0][j][t];
            let t_plus = if t + 1 <= j {
                (t + 1) as f64 * e[0][j][t + 1]
            } else {
                0.0
            };
            e[0][j + 1][t] = t_minus + t_same + t_plus;
        }
    }
    for j in 0..4 {
        for t in 0..=j + 1 {
            let t_minus = if t > 0 { inv_2p * e[0][j][t - 1] } else { 0.0 };
            let t_same = pa * e[0][j][t];
            let t_plus = if t + 1 <= j {
                (t + 1) as f64 * e[0][j][t + 1]
            } else {
                0.0
            };
            e[1][j][t] = t_minus + t_same + t_plus;
        }
    }
    e
}

/// Map `(tx, ty, tz)` with `tx + ty + tz <= 2` to a compact index `0..10`.
#[inline(always)]
fn hermite10_idx(tx: usize, ty: usize, tz: usize) -> usize {
    match (tx, ty, tz) {
        (0, 0, 0) => 0,
        (1, 0, 0) => 1,
        (0, 1, 0) => 2,
        (0, 0, 1) => 3,
        (2, 0, 0) => 4,
        (1, 1, 0) => 5,
        (1, 0, 1) => 6,
        (0, 2, 0) => 7,
        (0, 1, 1) => 8,
        (0, 0, 2) => 9,
        _ => unreachable!(),
    }
}

/// Fill 3D McMurchie-Davidson Hermite Coulomb auxiliary integrals `R_{t,u,v}^{(0)}(alpha, r)`
/// for `t + u + v <= lmax` (`lmax <= 4`) in place without zeroing unused higher orders.
#[inline(always)]
fn fill_hermite_coulomb_r0(
    lmax: usize,
    alpha: f64,
    r: [f64; 3],
    r2: f64,
    r0: &mut [[[f64; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1],
) {
    debug_assert!(lmax <= MAX_HERMITE_ORDER);
    let t_arg = alpha * r2;
    let mut boys = [0.0; MAX_HERMITE_ORDER + 1];
    boys_all(lmax, t_arg, &mut boys);
    let m2a = -2.0 * alpha;
    let d0 = boys[0];
    r0[0][0][0] = d0;
    if lmax == 0 {
        return;
    }
    let d1 = m2a * boys[1];
    let (rx, ry, rz) = (r[0], r[1], r[2]);
    r0[1][0][0] = rx * d1;
    r0[0][1][0] = ry * d1;
    r0[0][0][1] = rz * d1;
    if lmax == 1 {
        return;
    }
    let d2 = m2a * m2a * boys[2];
    let (rx2, ry2, rz2) = (rx * rx, ry * ry, rz * rz);
    r0[2][0][0] = rx2 * d2 + d1;
    r0[1][1][0] = rx * ry * d2;
    r0[1][0][1] = rx * rz * d2;
    r0[0][2][0] = ry2 * d2 + d1;
    r0[0][1][1] = ry * rz * d2;
    r0[0][0][2] = rz2 * d2 + d1;
    if lmax == 2 {
        return;
    }
    let d3 = m2a * m2a * m2a * boys[3];
    r0[3][0][0] = rx * (rx2 * d3 + 3.0 * d2);
    r0[2][1][0] = ry * (rx2 * d3 + d2);
    r0[2][0][1] = rz * (rx2 * d3 + d2);
    r0[1][2][0] = rx * (ry2 * d3 + d2);
    r0[1][1][1] = rx * ry * rz * d3;
    r0[1][0][2] = rx * (rz2 * d3 + d2);
    r0[0][3][0] = ry * (ry2 * d3 + 3.0 * d2);
    r0[0][2][1] = rz * (ry2 * d3 + d2);
    r0[0][1][2] = ry * (rz2 * d3 + d2);
    r0[0][0][3] = rz * (rz2 * d3 + 3.0 * d2);
    if lmax == 3 {
        return;
    }
    let d4 = m2a * m2a * m2a * m2a * boys[4];
    r0[4][0][0] = rx2 * rx2 * d4 + 6.0 * rx2 * d3 + 3.0 * d2;
    r0[3][1][0] = rx * ry * (rx2 * d4 + 3.0 * d3);
    r0[3][0][1] = rx * rz * (rx2 * d4 + 3.0 * d3);
    r0[2][2][0] = rx2 * ry2 * d4 + (rx2 + ry2) * d3 + d2;
    r0[2][1][1] = ry * rz * (rx2 * d4 + d3);
    r0[2][0][2] = rx2 * rz2 * d4 + (rx2 + rz2) * d3 + d2;
    r0[1][3][0] = rx * ry * (ry2 * d4 + 3.0 * d3);
    r0[1][2][1] = rx * rz * (ry2 * d4 + d3);
    r0[1][1][2] = rx * ry * (rz2 * d4 + d3);
    r0[1][0][3] = rx * rz * (rz2 * d4 + 3.0 * d3);
    r0[0][4][0] = ry2 * ry2 * d4 + 6.0 * ry2 * d3 + 3.0 * d2;
    r0[0][3][1] = ry * rz * (ry2 * d4 + 3.0 * d3);
    r0[0][2][2] = ry2 * rz2 * d4 + (ry2 + rz2) * d3 + d2;
    r0[0][1][3] = ry * rz * (rz2 * d4 + 3.0 * d3);
    r0[0][0][4] = rz2 * rz2 * d4 + 6.0 * rz2 * d3 + 3.0 * d2;
}

#[derive(Clone, Copy)]
struct HermiteTerm {
    h_idx: u8,
    tx: u8,
    ty: u8,
    tz: u8,
    coeff: f64,
    signed_coeff: f64,
}

#[derive(Clone, Copy)]
struct CompactAoTerms {
    len: usize,
    terms: [HermiteTerm; 8],
}

#[derive(Clone)]
struct ShellPairPrimitive {
    p: f64,
    center: [f64; 3],
    bound: f64,
    /// Active Hermite `(tx, ty, tz, h_idx)` present in this primitive pair.
    active_h: Vec<(u8, u8, u8, u8)>,
    /// One entry per AO pair `(a, b)` in `ShellPairData::ao_pairs`.
    ao_terms: Vec<CompactAoTerms>,
}

struct ShellPairData {
    l_sum: usize,
    ao_pairs: Vec<(usize, usize)>,
    primitives: Vec<ShellPairPrimitive>,
}

fn build_shell_pair(sh_a: &ShellSpec, sh_b: &ShellSpec, same_shell: bool) -> ShellPairData {
    let ab = [
        sh_a.center[0] - sh_b.center[0],
        sh_a.center[1] - sh_b.center[1],
        sh_a.center[2] - sh_b.center[2],
    ];
    let r2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let l_sum = sh_a.l + sh_b.l;
    let mut ao_pairs = Vec::new();
    for (ia, _) in sh_a.components.iter().enumerate() {
        let max_ib = if same_shell { ia } else { sh_b.components.len() - 1 };
        for ib in 0..=max_ib {
            ao_pairs.push((sh_a.ao_offset + ia, sh_b.ao_offset + ib));
        }
    }

    let same_center_and_exps = r2 == 0.0 && sh_a.exponents == sh_b.exponents;
    let mut primitives = Vec::new();
    for (ip, (&alpha_a, &coeff_a)) in sh_a.exponents.iter().zip(&sh_a.coefficients).enumerate() {
        let max_jp = if same_center_and_exps {
            ip
        } else {
            sh_b.exponents.len() - 1
        };
        for jp in 0..=max_jp {
            let alpha_b = sh_b.exponents[jp];
            let coeff_b = sh_b.coefficients[jp];
            let p = alpha_a + alpha_b;
            let mu = alpha_a * alpha_b / p;
            if mu * r2 > 50.0 {
                continue;
            }
            let weight = if same_center_and_exps && ip != jp {
                coeff_a * sh_b.coefficients[jp] + sh_a.coefficients[jp] * sh_b.coefficients[ip]
            } else {
                coeff_a * coeff_b
            };
            let kab = (-mu * r2).exp() * weight;
            if kab.abs() < 1e-18 {
                continue;
            }
            let center = [
                (alpha_a * sh_a.center[0] + alpha_b * sh_b.center[0]) / p,
                (alpha_a * sh_a.center[1] + alpha_b * sh_b.center[1]) / p,
                (alpha_a * sh_a.center[2] + alpha_b * sh_b.center[2]) / p,
            ];
            let pa = [
                center[0] - sh_a.center[0],
                center[1] - sh_a.center[1],
                center[2] - sh_a.center[2],
            ];
            let pb = [
                center[0] - sh_b.center[0],
                center[1] - sh_b.center[1],
                center[2] - sh_b.center[2],
            ];
            let ex_tab = hermite_e_1d(p, pa[0], pb[0]);
            let ey_tab = hermite_e_1d(p, pa[1], pb[1]);
            let ez_tab = hermite_e_1d(p, pa[2], pb[2]);

            let mut ao_terms = Vec::with_capacity(ao_pairs.len());
            let mut active_mask = [false; 10];
            let mut active_h = Vec::with_capacity(10);
            for (ia, &la) in sh_a.components.iter().enumerate() {
                let max_ib = if same_shell { ia } else { sh_b.components.len() - 1 };
                for (_ib, &lb) in sh_b.components.iter().enumerate().take(max_ib + 1) {
                    let ex = &ex_tab[la[0]][lb[0]];
                    let ey = &ey_tab[la[1]][lb[1]];
                    let ez = &ez_tab[la[2]][lb[2]];
                    let mut terms = [HermiteTerm {
                        h_idx: 0,
                        tx: 0,
                        ty: 0,
                        tz: 0,
                        coeff: 0.0,
                        signed_coeff: 0.0,
                    }; 8];
                    let mut len = 0;
                    for tx in 0..=la[0] + lb[0] {
                        if ex[tx] == 0.0 {
                            continue;
                        }
                        for ty in 0..=la[1] + lb[1] {
                            if ey[ty] == 0.0 {
                                continue;
                            }
                            for tz in 0..=la[2] + lb[2] {
                                if ez[tz] == 0.0 {
                                    continue;
                                }
                                let coeff = kab * ex[tx] * ey[ty] * ez[tz];
                                if coeff.abs() < 1e-20 {
                                    continue;
                                }
                                let h_idx = hermite10_idx(tx, ty, tz);
                                if !active_mask[h_idx] {
                                    active_mask[h_idx] = true;
                                    active_h.push((tx as u8, ty as u8, tz as u8, h_idx as u8));
                                }
                                let sign = if (tx + ty + tz) % 2 == 1 { -1.0 } else { 1.0 };
                                terms[len] = HermiteTerm {
                                    h_idx: h_idx as u8,
                                    tx: tx as u8,
                                    ty: ty as u8,
                                    tz: tz as u8,
                                    coeff,
                                    signed_coeff: sign * coeff,
                                };
                                len += 1;
                            }
                        }
                    }
                    ao_terms.push(CompactAoTerms { len, terms });
                }
            }
            if active_h.is_empty() {
                continue;
            }
            let two_pi_5_2 = 2.0 * PI.powi(2) * PI.sqrt();
            let pref_self = two_pi_5_2 / (p * p * (2.0 * p).sqrt());
            let mut r0_self =
                [[[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
            fill_hermite_coulomb_r0(2 * l_sum, 0.5 * p, [0.0, 0.0, 0.0], 0.0, &mut r0_self);
            let mut max_self_eri = 0.0_f64;
            for ao_t in &ao_terms {
                let mut self_eri = 0.0;
                for t_idx in 0..ao_t.len {
                    let t = ao_t.terms[t_idx];
                    for u_idx in 0..ao_t.len {
                        let u = ao_t.terms[u_idx];
                        self_eri += t.coeff
                            * u.signed_coeff
                            * r0_self[(t.tx + u.tx) as usize][(t.ty + u.ty) as usize]
                                [(t.tz + u.tz) as usize];
                    }
                }
                max_self_eri = max_self_eri.max((pref_self * self_eri).abs());
            }
            let bound = max_self_eri.sqrt();
            primitives.push(ShellPairPrimitive {
                p,
                center,
                bound,
                active_h,
                ao_terms,
            });
        }
    }
    primitives.sort_by(|a, b| b.bound.total_cmp(&a.bound));
    ShellPairData {
        l_sum,
        ao_pairs,
        primitives,
    }
}

fn compute_one_electron_shells(
    sh_a: &ShellSpec,
    sh_b: &ShellSpec,
    nuclei: &[([f64; 3], f64)],
    overlap: &mut Array2<f64>,
    hcore: &mut Array2<f64>,
    dipoles: &mut [Array2<f64>; 3],
) {
    let ab = [
        sh_a.center[0] - sh_b.center[0],
        sh_a.center[1] - sh_b.center[1],
        sh_a.center[2] - sh_b.center[2],
    ];
    let r2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let l_sum = sh_a.l + sh_b.l;
    for (&alpha_a, &coeff_a) in sh_a.exponents.iter().zip(&sh_a.coefficients) {
        for (&alpha_b, &coeff_b) in sh_b.exponents.iter().zip(&sh_b.coefficients) {
            let p = alpha_a + alpha_b;
            let mu = alpha_a * alpha_b / p;
            if mu * r2 > 60.0 {
                continue;
            }
            let kab = (-mu * r2).exp() * coeff_a * coeff_b;
            let center = [
                (alpha_a * sh_a.center[0] + alpha_b * sh_b.center[0]) / p,
                (alpha_a * sh_a.center[1] + alpha_b * sh_b.center[1]) / p,
                (alpha_a * sh_a.center[2] + alpha_b * sh_b.center[2]) / p,
            ];
            let pa = [
                center[0] - sh_a.center[0],
                center[1] - sh_a.center[1],
                center[2] - sh_a.center[2],
            ];
            let pb = [
                center[0] - sh_b.center[0],
                center[1] - sh_b.center[1],
                center[2] - sh_b.center[2],
            ];
            let sqrt_pi_p = (PI / p).sqrt();
            let ex_table = hermite_e_1d(p, pa[0], pb[0]);
            let ey_table = hermite_e_1d(p, pa[1], pb[1]);
            let ez_table = hermite_e_1d(p, pa[2], pb[2]);
            let e_tables = [&ex_table, &ey_table, &ez_table];

            // Sum Hermite Coulomb tables over all nuclei once per primitive pair.
            let pref = -2.0 * PI / p * kab;
            let mut nuc_r = [[[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
                MAX_HERMITE_ORDER + 1];
            let mut r_tab = [[[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
                MAX_HERMITE_ORDER + 1];
            for &(rc, zc) in nuclei {
                let pc = [center[0] - rc[0], center[1] - rc[1], center[2] - rc[2]];
                let r2_pc = pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2];
                fill_hermite_coulomb_r0(l_sum, p, pc, r2_pc, &mut r_tab);
                let factor = zc * pref;
                for tx in 0..=l_sum {
                    for ty in 0..=(l_sum - tx) {
                        for tz in 0..=(l_sum - tx - ty) {
                            nuc_r[tx][ty][tz] += factor * r_tab[tx][ty][tz];
                        }
                    }
                }
            }

            for (ia, &la) in sh_a.components.iter().enumerate() {
                for (ib, &lb) in sh_b.components.iter().enumerate() {
                    let row = sh_a.ao_offset + ia;
                    let col = sh_b.ao_offset + ib;
                    if row < col {
                        continue;
                    }
                    let mut s1d = [0.0; 3];
                    let mut d1d = [0.0; 3];
                    let mut t1d = [0.0; 3];
                    for dim in 0..3 {
                        let i = la[dim];
                        let j = lb[dim];
                        let tab = e_tables[dim];
                        let e0 = tab[i][j][0];
                        let e1 = tab[i][j][1];
                        s1d[dim] = sqrt_pi_p * e0;
                        d1d[dim] = sqrt_pi_p * (e1 + center[dim] * e0);
                        let term_0 = alpha_b * (2 * j + 1) as f64 * e0;
                        let term_plus2 = -2.0 * alpha_b * alpha_b * tab[i][j + 2][0];
                        let term_minus2 = if j >= 2 {
                            -0.5 * (j * (j - 1)) as f64 * tab[i][j - 2][0]
                        } else {
                            0.0
                        };
                        t1d[dim] = sqrt_pi_p * (term_0 + term_plus2 + term_minus2);
                    }
                    let s_val = kab * s1d[0] * s1d[1] * s1d[2];
                    let kin_val = kab
                        * (t1d[0] * s1d[1] * s1d[2]
                            + s1d[0] * t1d[1] * s1d[2]
                            + s1d[0] * s1d[1] * t1d[2]);
                    let ex = &ex_table[la[0]][lb[0]];
                    let ey = &ey_table[la[1]][lb[1]];
                    let ez = &ez_table[la[2]][lb[2]];
                    let mut nuc_val = 0.0;
                    for tx in 0..=la[0] + lb[0] {
                        for ty in 0..=la[1] + lb[1] {
                            for tz in 0..=la[2] + lb[2] {
                                nuc_val += ex[tx] * ey[ty] * ez[tz] * nuc_r[tx][ty][tz];
                            }
                        }
                    }
                    overlap[[row, col]] += s_val;
                    hcore[[row, col]] += kin_val + nuc_val;
                    dipoles[0][[row, col]] += kab * d1d[0] * s1d[1] * s1d[2];
                    dipoles[1][[row, col]] += kab * s1d[0] * d1d[1] * s1d[2];
                    dipoles[2][[row, col]] += kab * s1d[0] * s1d[1] * d1d[2];
                }
            }
        }
    }
}

fn evaluate_shell_quartet_eri(
    pair_ij: &ShellPairData,
    pair_kl: &ShellPairData,
    omega: Option<f64>,
    out: &mut [f64],
) {
    let n_ab = pair_ij.ao_pairs.len();
    let n_cd = pair_kl.ao_pairs.len();
    out.fill(0.0);
    if pair_ij.primitives.is_empty() || pair_kl.primitives.is_empty() {
        return;
    }
    if pair_ij.primitives[0].bound * pair_kl.primitives[0].bound < 1e-14 {
        return;
    }
    let two_pi_5_2 = 2.0 * PI.powi(2) * PI.sqrt();
    let lmax = pair_ij.l_sum + pair_kl.l_sum;
    let mut r0 =
        [[[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    for ab_prim in &pair_ij.primitives {
        let mut v_t = [[0.0_f64; 9]; 10];
        let mut any_cd = false;
        for cd_prim in &pair_kl.primitives {
            if ab_prim.bound * cd_prim.bound < 1e-14 {
                break;
            }
            any_cd = true;
            let p = ab_prim.p;
            let q = cd_prim.p;
            let pq_sum = p + q;
            let alpha = p * q / pq_sum;
            let (alpha_eff, lr_scale) = if let Some(w) = omega {
                let w2 = w * w;
                let ratio = w2 / (alpha + w2);
                (alpha * ratio, ratio.sqrt())
            } else {
                (alpha, 1.0)
            };
            let pq = [
                ab_prim.center[0] - cd_prim.center[0],
                ab_prim.center[1] - cd_prim.center[1],
                ab_prim.center[2] - cd_prim.center[2],
            ];
            let r2 = pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2];
            fill_hermite_coulomb_r0(lmax, alpha_eff, pq, r2, &mut r0);
            let pref = two_pi_5_2 * lr_scale / (p * q * pq_sum.sqrt());
            for &(tx, ty, tz, h_idx) in &ab_prim.active_h {
                let r_slice = &r0[tx as usize..];
                let v_row = &mut v_t[h_idx as usize];
                for k in 0..n_cd {
                    let cd_terms = &cd_prim.ao_terms[k];
                    let mut inner = 0.0;
                    for u_idx in 0..cd_terms.len {
                        let u = cd_terms.terms[u_idx];
                        inner += u.signed_coeff
                            * r_slice[u.tx as usize][(ty + u.ty) as usize]
                                [(tz + u.tz) as usize];
                    }
                    v_row[k] += pref * inner;
                }
            }
        }
        if !any_cd {
            break;
        }
        for m in 0..n_ab {
            let ab_terms = &ab_prim.ao_terms[m];
            let row = &mut out[m * n_cd..(m + 1) * n_cd];
            for t_idx in 0..ab_terms.len {
                let t = ab_terms.terms[t_idx];
                let v_row = &v_t[t.h_idx as usize];
                for k in 0..n_cd {
                    row[k] += t.coeff * v_row[k];
                }
            }
        }
    }
}

fn evaluate_shell_quartet_eri_dual(
    pair_ij: &ShellPairData,
    pair_kl: &ShellPairData,
    omega: f64,
    out_full: &mut [f64],
    out_lr: &mut [f64],
) {
    let n_ab = pair_ij.ao_pairs.len();
    let n_cd = pair_kl.ao_pairs.len();
    out_full.fill(0.0);
    out_lr.fill(0.0);
    let two_pi_5_2 = 2.0 * PI.powi(2) * PI.sqrt();
    let w2 = omega * omega;
    let lmax = pair_ij.l_sum + pair_kl.l_sum;
    if lmax == 0 {
        let mut sum_full = 0.0;
        let mut sum_lr = 0.0;
        for ab_prim in &pair_ij.primitives {
            let kab_ab = ab_prim.ao_terms[0].terms[0].coeff;
            let p = ab_prim.p;
            let mut inner_f = 0.0;
            let mut inner_l = 0.0;
            let mut any_cd = false;
            for cd_prim in &pair_kl.primitives {
                if ab_prim.bound * cd_prim.bound < 5e-7 {
                    break;
                }
                any_cd = true;
                let q = cd_prim.p;
                let pq_sum = p + q;
                let alpha = p * q / pq_sum;
                let ratio = w2 / (alpha + w2);
                let dx = ab_prim.center[0] - cd_prim.center[0];
                let dy = ab_prim.center[1] - cd_prim.center[1];
                let dz = ab_prim.center[2] - cd_prim.center[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                let pref = cd_prim.ao_terms[0].terms[0].coeff / (q * pq_sum.sqrt());
                inner_f += pref * boys0(alpha * r2);
                inner_l += pref * ratio.sqrt() * boys0(alpha * ratio * r2);
            }
            if !any_cd {
                break;
            }
            let scale_ab = two_pi_5_2 * kab_ab / p;
            sum_full += scale_ab * inner_f;
            sum_lr += scale_ab * inner_l;
        }
        out_full[0] = sum_full;
        out_lr[0] = sum_lr;
        return;
    }
    let mut r0_full =
        [[[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    let mut r0_lr =
        [[[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    for ab_prim in &pair_ij.primitives {
        let mut v_full = [[0.0_f64; 9]; 10];
        let mut v_lr = [[0.0_f64; 9]; 10];
        let mut any_cd = false;
        for cd_prim in &pair_kl.primitives {
            if ab_prim.bound * cd_prim.bound < 5e-7 {
                break;
            }
            any_cd = true;
            let p = ab_prim.p;
            let q = cd_prim.p;
            let pq_sum = p + q;
            let alpha = p * q / pq_sum;
            let ratio = w2 / (alpha + w2);
            let alpha_lr = alpha * ratio;
            let lr_scale = ratio.sqrt();
            let pq = [
                ab_prim.center[0] - cd_prim.center[0],
                ab_prim.center[1] - cd_prim.center[1],
                ab_prim.center[2] - cd_prim.center[2],
            ];
            let r2 = pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2];
            fill_hermite_coulomb_r0(lmax, alpha, pq, r2, &mut r0_full);
            fill_hermite_coulomb_r0(lmax, alpha_lr, pq, r2, &mut r0_lr);
            let pref_full = two_pi_5_2 / (p * q * pq_sum.sqrt());
            let pref_lr = pref_full * lr_scale;
            if pair_kl.l_sum == 0 {
                let kab_cd = cd_prim.ao_terms[0].terms[0].coeff;
                let w_f = pref_full * kab_cd;
                let w_l = pref_lr * kab_cd;
                for &(tx, ty, tz, h_idx) in &ab_prim.active_h {
                    let h = h_idx as usize;
                    v_full[h][0] += w_f * r0_full[tx as usize][ty as usize][tz as usize];
                    v_lr[h][0] += w_l * r0_lr[tx as usize][ty as usize][tz as usize];
                }
            } else {
                for &(tx, ty, tz, h_idx) in &ab_prim.active_h {
                    let rf_slice = &r0_full[tx as usize..];
                    let rl_slice = &r0_lr[tx as usize..];
                    let vf_row = &mut v_full[h_idx as usize];
                    let vl_row = &mut v_lr[h_idx as usize];
                    for k in 0..n_cd {
                        let cd_terms = &cd_prim.ao_terms[k];
                        let mut inner_f = 0.0;
                        let mut inner_l = 0.0;
                        for u_idx in 0..cd_terms.len {
                            let u = cd_terms.terms[u_idx];
                            let ty_u = (ty + u.ty) as usize;
                            let tz_u = (tz + u.tz) as usize;
                            inner_f += u.signed_coeff * rf_slice[u.tx as usize][ty_u][tz_u];
                            inner_l += u.signed_coeff * rl_slice[u.tx as usize][ty_u][tz_u];
                        }
                        vf_row[k] += pref_full * inner_f;
                        vl_row[k] += pref_lr * inner_l;
                    }
                }
            }
        }
        if !any_cd {
            break;
        }
        for m in 0..n_ab {
            let ab_terms = &ab_prim.ao_terms[m];
            let row_f = &mut out_full[m * n_cd..(m + 1) * n_cd];
            let row_l = &mut out_lr[m * n_cd..(m + 1) * n_cd];
            for t_idx in 0..ab_terms.len {
                let t = ab_terms.terms[t_idx];
                let vf_row = &v_full[t.h_idx as usize];
                let vl_row = &v_lr[t.h_idx as usize];
                for k in 0..n_cd {
                    row_f[k] += t.coeff * vf_row[k];
                    row_l[k] += t.coeff * vl_row[k];
                }
            }
        }
    }
}

/// Evaluate all enlarged AO basis functions and their Cartesian gradients on `coords`.
pub(crate) fn evaluate_shells_on_grid(
    shells: &[ShellSpec],
    nao: usize,
    coords: &[[f64; 3]],
) -> AoGridEvaluation {
    let ngrids = coords.len();
    let total = ngrids * nao;
    let mut values = vec![0.0; total];
    let mut gradients = vec![[0.0; 3]; total];
    let mut grad_x = vec![0.0; total];
    let mut grad_y = vec![0.0; total];
    let mut grad_z = vec![0.0; total];
    let min_exponents: Vec<f64> = shells
        .iter()
        .map(|sh| {
            sh.exponents
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    for (g, &pt) in coords.iter().enumerate() {
        let base = g * nao;
        for (sh_idx, sh) in shells.iter().enumerate() {
            let dx = pt[0] - sh.center[0];
            let dy = pt[1] - sh.center[1];
            let dz = pt[2] - sh.center[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if min_exponents[sh_idx] * r2 > 36.0 {
                continue;
            }
            let mut rad = 0.0;
            let mut grad_r2 = 0.0;
            for (&alpha, &coeff) in sh.exponents.iter().zip(&sh.coefficients) {
                let ar2 = alpha * r2;
                if ar2 > 36.0 {
                    continue;
                }
                let e = coeff * (-ar2).exp();
                rad += e;
                grad_r2 -= 2.0 * alpha * e;
            }
            if rad == 0.0 && grad_r2 == 0.0 {
                continue;
            }
            let pow_x = [1.0, dx, dx * dx];
            let pow_y = [1.0, dy, dy * dy];
            let pow_z = [1.0, dz, dz * dz];
            let dpow_x = [0.0, 1.0, 2.0 * dx];
            let dpow_y = [0.0, 1.0, 2.0 * dy];
            let dpow_z = [0.0, 1.0, 2.0 * dz];
            for (comp_idx, &[lx, ly, lz]) in sh.components.iter().enumerate() {
                let idx = base + sh.ao_offset + comp_idx;
                let px = pow_x[lx];
                let py = pow_y[ly];
                let pz = pow_z[lz];
                let poly = px * py * pz;
                values[idx] = poly * rad;
                let dpx = dpow_x[lx];
                let dpy = dpow_y[ly];
                let dpz = dpow_z[lz];
                let gx = dpx * py * pz * rad + poly * dx * grad_r2;
                let gy = px * dpy * pz * rad + poly * dy * grad_r2;
                let gz = px * py * dpz * rad + poly * dz * grad_r2;
                gradients[idx] = [gx, gy, gz];
                grad_x[idx] = gx;
                grad_y[idx] = gy;
                grad_z[idx] = gz;
            }
        }
    }
    AoGridEvaluation {
        ngrids,
        nao,
        values,
        gradients,
        grad_x,
        grad_y,
        grad_z,
    }
}

fn assemble_eri_tensor(
    n: usize,
    shell_pairs: &[ShellPairData],
    omega: Option<f64>,
) -> Vec<f64> {
    let mut eri = vec![0.0; n * n * n * n];
    let eri_idx = |i: usize, j: usize, k: usize, l: usize| ((i * n + j) * n + k) * n + l;
    let mut quartet_buf = [0.0; 81];
    for ij in 0..shell_pairs.len() {
        let pair_ij = &shell_pairs[ij];
        let n_ab = pair_ij.ao_pairs.len();
        for kl in 0..=ij {
            let pair_kl = &shell_pairs[kl];
            let n_cd = pair_kl.ao_pairs.len();
            let buf = &mut quartet_buf[..n_ab * n_cd];
            evaluate_shell_quartet_eri(pair_ij, pair_kl, omega, buf);
            for (m, &(i, j)) in pair_ij.ao_pairs.iter().enumerate() {
                for (k_idx, &(k, l)) in pair_kl.ao_pairs.iter().enumerate() {
                    let val = buf[m * n_cd + k_idx];
                    for &(a, b) in &[(i, j), (j, i)] {
                        for &(c, d) in &[(k, l), (l, k)] {
                            eri[eri_idx(a, b, c, d)] = val;
                            eri[eri_idx(c, d, a, b)] = val;
                        }
                    }
                }
            }
        }
    }
    eri
}

#[inline(always)]
pub(crate) fn ao_pair_idx(a: usize, b: usize) -> usize {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi * (hi + 1) / 2 + lo
}

/// Assemble packed symmetric `(npairs, npairs)` full-range and long-range ERI matrices
/// where `npairs = n * (n + 1) / 2`.
fn assemble_eri_pairs_dual(
    n: usize,
    shell_pairs: &[ShellPairData],
    omega: f64,
) -> (Vec<f64>, Vec<f64>) {
    let npairs = n * (n + 1) / 2;
    let mut eri_pair = vec![0.0; npairs * npairs];
    let mut eri_lr_pair = vec![0.0; npairs * npairs];
    let mut buf_full = [0.0; 81];
    let mut buf_lr = [0.0; 81];
    for ij in 0..shell_pairs.len() {
        let pair_ij = &shell_pairs[ij];
        if pair_ij.primitives.is_empty() {
            continue;
        }
        let max_ij = pair_ij.primitives[0].bound;
        for kl in 0..=ij {
            let pair_kl = &shell_pairs[kl];
            if pair_kl.primitives.is_empty() || max_ij * pair_kl.primitives[0].bound < 5e-7 {
                continue;
            }
            let (p_hi, p_lo) = if pair_ij.l_sum >= pair_kl.l_sum {
                (pair_ij, pair_kl)
            } else {
                (pair_kl, pair_ij)
            };
            let n_ab = p_hi.ao_pairs.len();
            let n_cd = p_lo.ao_pairs.len();
            let bf = &mut buf_full[..n_ab * n_cd];
            let bl = &mut buf_lr[..n_ab * n_cd];
            evaluate_shell_quartet_eri_dual(p_hi, p_lo, omega, bf, bl);
            for (m, &(i, j)) in p_hi.ao_pairs.iter().enumerate() {
                let pij = ao_pair_idx(i, j);
                let row_ij = pij * npairs;
                for (k_idx, &(k, l)) in p_lo.ao_pairs.iter().enumerate() {
                    let pkl = ao_pair_idx(k, l);
                    let vf = bf[m * n_cd + k_idx];
                    let vl = bl[m * n_cd + k_idx];
                    let idx1 = row_ij + pkl;
                    let idx2 = pkl * npairs + pij;
                    eri_pair[idx1] = vf;
                    eri_pair[idx2] = vf;
                    eri_lr_pair[idx1] = vl;
                    eri_lr_pair[idx2] = vl;
                }
            }
        }
    }
    (eri_pair, eri_lr_pair)
}

/// Evaluate the overlap `<sh | phi_{1s,C}>` between all AOs of `sh` and a normalized
/// $1s$ core Gaussian $\phi_{1s,C}(\mathbf{r}) = (2\alpha_c/\pi)^{3/4} e^{-\alpha_c |\mathbf{r}-\mathbf{R}_C|^2}$.
fn core_1s_overlaps(sh: &ShellSpec, rc: [f64; 3], alpha_c: f64, out: &mut [f64]) {
    let norm_c = (2.0 * alpha_c / PI).powf(0.75);
    let dx = sh.center[0] - rc[0];
    let dy = sh.center[1] - rc[1];
    let dz = sh.center[2] - rc[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    for (&alpha_a, &coeff_a) in sh.exponents.iter().zip(&sh.coefficients) {
        let p = alpha_a + alpha_c;
        let mu = alpha_a * alpha_c / p;
        if mu * r2 > 60.0 {
            continue;
        }
        let kab = (-mu * r2).exp() * coeff_a * norm_c;
        let px = (alpha_a * sh.center[0] + alpha_c * rc[0]) / p - sh.center[0];
        let py = (alpha_a * sh.center[1] + alpha_c * rc[1]) / p - sh.center[1];
        let pz = (alpha_a * sh.center[2] + alpha_c * rc[2]) / p - sh.center[2];
        let pref = (PI / p).powf(1.5) * kab;
        for (ia, &[lx, ly, lz]) in sh.components.iter().enumerate() {
            let fx = if lx == 0 { 1.0 } else { px.powi(lx as i32) };
            let fy = if ly == 0 { 1.0 } else { py.powi(ly as i32) };
            let fz = if lz == 0 { 1.0 } else { pz.powi(lz as i32) };
            out[sh.ao_offset + ia] += pref * fx * fy * fz;
        }
    }
}

impl EnlargedGaussianBasis {
    /// Construct the enlarged Gaussian AO basis, 1e/2e integrals, and native/external
    /// subspace embeddings for elements with $1 \le Z \le 10$ (`H..Ne`).
    pub(crate) fn from_native(
        native: &GxtbCalculation,
        radial_scales: &[f64],
        max_z: u8,
        omega: Option<f64>,
    ) -> Result<Self> {
        let structure = native.structure();
        let basis = native.basis();
        if radial_scales.is_empty()
            || radial_scales.iter().any(|&s| !s.is_finite() || s <= 0.0)
        {
            return Err(invalid("positive finite radial exponent scales required"));
        }
        if structure.natoms == 0
            || structure
                .elements
                .iter()
                .any(|e| e.atomic_number() == 0 || e.atomic_number() > max_z)
        {
            return Err(invalid("unsupported element in EnlargedGaussianBasis"));
        }

        let has_second_row = structure.elements.iter().any(|e| e.atomic_number() > 2);
        let mut shells = Vec::new();
        let mut retained_indices = Vec::new();
        let mut other_indices = Vec::new();
        let mut ao2atom = Vec::new();
        let mut valence_charges = Vec::with_capacity(structure.natoms);
        let mut n = 0usize;

        for atom in 0..structure.natoms {
            let z = structure.elements[atom].atomic_number();
            let z_val = if z <= 2 {
                f64::from(z)
            } else if z <= 10 {
                f64::from(z - 2)
            } else {
                return Err(invalid("only Z <= 10 supported in EnlargedGaussianBasis"));
            };
            valence_charges.push(z_val);
            let pos = structure.positions[atom];
            let center = [pos.x, pos.y, pos.z];
            let nsh_atom = basis.nsh_at[atom];
            let sh_start = basis.ish_at[atom];
            if (z <= 2 && nsh_atom != 1) || (z > 2 && nsh_atom != 2) {
                return Err(invalid("unexpected native shell count for atom"));
            }

            // Record native shells in exact native AO order.
            for local_sh in 0..nsh_atom {
                let cg = basis.shell_cgto(sh_start + local_sh)?;
                match cg.angular {
                    0 => {
                        retained_indices.push(n);
                        ao2atom.push(atom);
                        shells.push(ShellSpec {
                            center,
                            l: 0,
                            ao_offset: n,
                            components: vec![[0, 0, 0]],
                            exponents: cg.exponents.clone(),
                            coefficients: cg.coefficients.clone(),
                        });
                        n += 1;
                    }
                    1 => {
                        // tblite/g-xTB l=1 spherical ordering is m = -1, 0, +1 -> (py, pz, px).
                        retained_indices.extend([n, n + 1, n + 2]);
                        ao2atom.extend([atom, atom, atom]);
                        shells.push(ShellSpec {
                            center,
                            l: 1,
                            ao_offset: n,
                            components: vec![[0, 1, 0], [0, 0, 1], [1, 0, 0]],
                            exponents: cg.exponents.clone(),
                            coefficients: cg.coefficients.clone(),
                        });
                        n += 3;
                    }
                    _ => return Err(invalid("unsupported native shell angular momentum > 1")),
                }
            }

            // Build external dipole-polarization p shells.
            // When `omega.is_none()` (PhysicalExternalSpace on H/He), preserve the exact
            // 6-primitive STO-6G construction pinned by `revgxtb_physical_rhf`.
            // When `omega.is_some()` (Wb97mVExternalSpace on H..Ne), use a compact 2-primitive
            // valence polarization shell with proper l=1 primitive weighting so external shells
            // capture true valence polarization without diffuse BSSE or 6^4 ERI overhead.
            let ref_cg = if z <= 2 {
                basis.shell_cgto(sh_start)?
            } else {
                basis.shell_cgto(sh_start + 1)?
            };
            for &scale in radial_scales {
                let (ap, raw_cp): (Vec<f64>, Vec<f64>) = if omega.is_some() {
                    let base_factor = if z <= 2 {
                        if has_second_row { 1.8 } else { 1.4 }
                    } else {
                        1.4
                    };
                    let eff_scale = base_factor * scale;
                    // Select the two most diffuse-valence primitives (indices len-3, len-2)
                    // which span the valence bonding radius without the ultra-tight core cusps.
                    let len = ref_cg.exponents.len();
                    let i0 = len.saturating_sub(3);
                    let i1 = len.saturating_sub(2);
                    let idxs = if i0 < i1 { [i0, i1] } else { [0, 0] };
                    let a0 = ref_cg.exponents[idxs[0]] * eff_scale;
                    let a1 = ref_cg.exponents[idxs[1]] * eff_scale;
                    let exps = vec![a0, a1];
                    let coeffs = if z <= 2 {
                        vec![
                            ref_cg.coefficients[idxs[0]] * a0.sqrt(),
                            ref_cg.coefficients[idxs[1]] * a1.sqrt(),
                        ]
                    } else {
                        // Construct an intrinsically orthogonal split-valence 2p' radial
                        // polarization shell (<2p_native | 2p'_trial> = 0 on the same atom)
                        // so Gram-Schmidt never mixes the 6-primitive core cusps of 2p_native
                        // into the external space.
                        let s_nat = |alpha_ext: f64| -> f64 {
                            ref_cg
                                .exponents
                                .iter()
                                .zip(&ref_cg.coefficients)
                                .map(|(&a_m, &c_m)| {
                                    let p = a_m + alpha_ext;
                                    c_m * (0.5 / p) * (PI / p).powf(1.5)
                                })
                                .sum()
                        };
                        vec![s_nat(a1), -s_nat(a0)]
                    };
                    (exps, coeffs)
                } else {
                    let ap: Vec<f64> = ref_cg.exponents.iter().map(|&a| a * scale).collect();
                    (ap, ref_cg.coefficients.clone())
                };
                let mut norm_sq = 0.0;
                for (i, &ai) in ap.iter().enumerate() {
                    for (j, &aj) in ap.iter().enumerate() {
                        let p = ai + aj;
                        let s_p = (0.5 / p) * (PI / p).powf(1.5);
                        norm_sq += raw_cp[i] * raw_cp[j] * s_p;
                    }
                }
                if !norm_sq.is_finite() || norm_sq <= 0.0 {
                    return Err(invalid("invalid external p-shell normalization"));
                }
                let inv_norm = 1.0 / norm_sq.sqrt();
                let cp: Vec<f64> = raw_cp.iter().map(|&c| c * inv_norm).collect();
                let p_offset = n;
                other_indices.extend([p_offset, p_offset + 1, p_offset + 2]);
                ao2atom.extend([atom, atom, atom]);
                shells.push(ShellSpec {
                    center,
                    l: 1,
                    ao_offset: p_offset,
                    components: vec![[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    exponents: ap,
                    coefficients: cp,
                });
                n += 3;
            }
        }

        let n0 = retained_indices.len();
        let n_ext = other_indices.len();
        let nuclei: Vec<([f64; 3], f64)> = (0..structure.natoms)
            .map(|i| {
                let p = structure.positions[i];
                ([p.x, p.y, p.z], valence_charges[i])
            })
            .collect();

        let mut overlap = Array2::<f64>::zeros((n, n));
        let mut hcore = Array2::<f64>::zeros((n, n));
        let mut dipoles = [
            Array2::<f64>::zeros((n, n)),
            Array2::<f64>::zeros((n, n)),
            Array2::<f64>::zeros((n, n)),
        ];
        let nsh = shells.len();
        for ish in 0..nsh {
            for jsh in 0..=ish {
                compute_one_electron_shells(
                    &shells[ish],
                    &shells[jsh],
                    &nuclei,
                    &mut overlap,
                    &mut hcore,
                    &mut dipoles,
                );
            }
        }
        for i in 0..n {
            for j in 0..i {
                overlap[[j, i]] = overlap[[i, j]];
                hcore[[j, i]] = hcore[[i, j]];
                for dim in 0..3 {
                    dipoles[dim][[j, i]] = dipoles[dim][[i, j]];
                }
            }
        }

        // Huzinaga–Phillips–Kleinman 1s^2 core Pauli repulsion projector on Li..Ne (Z > 2),
        // plus the one-center q-vSZP p-channel core penetration potential V_p(r_C).
        for atom in 0..structure.natoms {
            let z = structure.elements[atom].atomic_number();
            if z > 2 {
                let pos = structure.positions[atom];
                let rc = [pos.x, pos.y, pos.z];
                let z_eff_1s = f64::from(z) - 0.30;
                let alpha_1s = 0.27 * z_eff_1s * z_eff_1s;
                let b_pauli = z_eff_1s * z_eff_1s;
                let mut s_core = vec![0.0; n];
                for sh in &shells {
                    core_1s_overlaps(sh, rc, alpha_1s, &mut s_core);
                }
                for i in 0..n {
                    for j in 0..n {
                        hcore[[i, j]] += b_pauli * s_core[i] * s_core[j];
                    }
                }
            }
        }

        let mut shell_pairs = Vec::with_capacity(nsh * (nsh + 1) / 2);
        for ish in 0..nsh {
            for jsh in 0..=ish {
                shell_pairs.push(build_shell_pair(&shells[ish], &shells[jsh], ish == jsh));
            }
        }
        let (eri, eri_lr) = if let Some(w) = omega {
            let (full, lr) = assemble_eri_pairs_dual(n, &shell_pairs, w);
            (full, Some(lr))
        } else {
            (assemble_eri_tensor(n, &shell_pairs, None), None)
        };

        let mut embedding = Array2::<f64>::zeros((n, n0));
        for (col, &row) in retained_indices.iter().enumerate() {
            embedding[[row, col]] = 1.0;
        }
        let native_overlap = native.overlap()?;
        let s_mat = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
        let embed_mat = DMatrix::from_fn(n, n0, |i, j| embedding[[i, j]]);
        let s0_mat = embed_mat.transpose() * &s_mat * &embed_mat;
        for i in 0..n0 {
            for j in 0..n0 {
                if (s0_mat[(i, j)] - native_overlap[[i, j]]).abs() > 1e-10 {
                    return Err(invalid("native Gaussian overlap mismatch"));
                }
            }
        }

        let mut trial_mat = DMatrix::<f64>::zeros(n, n_ext);
        for (col, &row) in other_indices.iter().enumerate() {
            trial_mat[(row, col)] = 1.0;
        }
        let cross_rhs = embed_mat.transpose() * &s_mat * &trial_mat;
        let proj_coeffs = s0_mat
            .clone()
            .lu()
            .solve(&cross_rhs)
            .ok_or_else(|| invalid("singular native overlap in external projection"))?;
        let q0 = &trial_mat - &embed_mat * proj_coeffs;
        let mut metric_q = q0.transpose() * &s_mat * &q0;
        for i in 0..n_ext {
            for j in 0..i {
                let avg = 0.5 * (metric_q[(i, j)] + metric_q[(j, i)]);
                metric_q[(i, j)] = avg;
                metric_q[(j, i)] = avg;
            }
        }
        let eig = metric_q.symmetric_eigen();
        if eig.eigenvalues.iter().any(|&v| !v.is_finite() || v <= 1e-10) {
            return Err(invalid("external metric has unresolved directions"));
        }
        let mut inv_sqrt_vecs = eig.eigenvectors.clone();
        for col in 0..n_ext {
            let scale = 1.0 / eig.eigenvalues[col].sqrt();
            let mut c = inv_sqrt_vecs.column_mut(col);
            c *= scale;
        }
        let q_mat = &q0 * (&inv_sqrt_vecs * eig.eigenvectors.transpose());
        let external = Array2::from_shape_fn((n, n_ext), |(i, j)| q_mat[(i, j)]);

        Ok(Self {
            shells,
            overlap,
            hcore,
            dipoles,
            eri,
            eri_lr,
            embedding,
            external,
            ao2atom,
            valence_charges,
        })
    }
}

impl PhysicalExternalSpace {
    /// Construct the enlarged H/He Gaussian basis, its S-orthonormal external
    /// complement, and all 1e/2e Coulomb RHF integrals directly in Rust.
    pub fn from_native(native: &GxtbCalculation, radial_scales: &[f64]) -> Result<Self> {
        let structure = native.structure().clone();
        if structure.natoms == 0
            || structure.elements.iter().any(|e| e.atomic_number() > 2)
        {
            return Err(invalid("only H/He atoms are supported in PhysicalExternalSpace"));
        }
        let enlarged = EnlargedGaussianBasis::from_native(native, radial_scales, 2, None)?;
        let physical = PhysicalRHF::new(
            structure,
            enlarged.overlap,
            enlarged.hcore,
            enlarged.eri,
        )?;
        Ok(Self {
            physical,
            embedding: enlarged.embedding,
            external: enlarged.external,
            dipoles: enlarged.dipoles,
            ao2atom: enlarged.ao2atom,
        })
    }
}

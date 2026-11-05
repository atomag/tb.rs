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

const MAX_HERMITE_ORDER: usize = 12;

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

/// AO basis shells and quadrature coordinates for chunked grid evaluation.
#[derive(Clone, Debug)]
pub struct AoGridEvaluation {
    /// Number of quadrature grid points.
    pub ngrids: usize,
    /// Number of enlarged AO basis functions.
    pub nao: usize,
    pub(crate) shells: std::sync::Arc<Vec<ShellSpec>>,
    pub(crate) coords: std::sync::Arc<Vec<[f64; 3]>>,
}

impl AoGridEvaluation {
    /// Evaluate `[phi, gx, gy, gz]` for `coords[start..end]` into `out` (`4 * (end - start) * nao`).
    pub(crate) fn evaluate_chunk(&self, start: usize, end: usize, out: &mut [f64]) {
        evaluate_grid_chunk(&self.shells, self.nao, &self.coords[start..end], out);
    }

    #[cfg(test)]
    pub(crate) fn to_vec(&self) -> Vec<f64> {
        let mut out = vec![0.0; 4 * self.ngrids * self.nao];
        self.evaluate_chunk(0, self.ngrids, &mut out);
        out
    }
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

const BOYS_GRID_MAX_T: f64 = 36.0;
const BOYS_GRID_STEP: f64 = 0.0625; // 1 / 16
const BOYS_GRID_INV_STEP: f64 = 16.0;
const BOYS_GRID_LEN: usize = 577; // 36 * 16 + 1
const BOYS_TABLE_ORDER: usize = MAX_HERMITE_ORDER + 6; // 14

#[inline(always)]
fn boys_table() -> &'static [[f64; BOYS_TABLE_ORDER + 1]; BOYS_GRID_LEN] {
    static TABLE: std::sync::OnceLock<Box<[[f64; BOYS_TABLE_ORDER + 1]; BOYS_GRID_LEN]>> =
        std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut tab = Box::new([[0.0_f64; BOYS_TABLE_ORDER + 1]; BOYS_GRID_LEN]);
        for (k, row) in tab.iter_mut().enumerate() {
            let t = (k as f64) * BOYS_GRID_STEP;
            if t == 0.0 {
                for (n, val) in row.iter_mut().enumerate() {
                    *val = 1.0 / (2 * n + 1) as f64;
                }
            } else {
                let ex = (-t).exp();
                let two_t = 2.0 * t;
                let nmax = BOYS_TABLE_ORDER;
                let mut term = 1.0 / (2 * nmax + 1) as f64;
                let mut sum = term;
                for j in 1..120 {
                    term *= two_t / (2 * nmax + 2 * j + 1) as f64;
                    sum += term;
                    if term < 1e-17 * sum {
                        break;
                    }
                }
                row[nmax] = ex * sum;
                for n in (1..=nmax).rev() {
                    row[n - 1] = (two_t * row[n] + ex) / (2 * n - 1) as f64;
                }
            }
        }
        tab
    })
}

/// Fast $n=0$ Boys function $F_0(t)$ to full `f64` precision via 6th-order Taylor table lookup.
#[inline(always)]
pub(crate) fn boys0(t: f64) -> f64 {
    if t < BOYS_GRID_MAX_T {
        let tab = boys_table();
        let k = (t * BOYS_GRID_INV_STEP + 0.5) as usize;
        let d = t - (k as f64) * BOYS_GRID_STEP;
        let f = &tab[k];
        f[0] - d
            * (f[1]
                - d * (0.5 * f[2]
                    - d * ((1.0 / 6.0) * f[3]
                        - d * ((1.0 / 24.0) * f[4]
                            - d * ((1.0 / 120.0) * f[5] - d * (1.0 / 720.0) * f[6])))))
    } else {
        0.5 * (PI / t).sqrt()
    }
}

/// Evaluate Boys functions `F_0(t)..=F_nmax(t)` (`nmax <= 8`) to full `f64` precision
/// via L1-resident 6th-order Taylor interpolation (`error < 4e-16`).
#[inline(always)]
pub(crate) fn boys_all(nmax: usize, t: f64, out: &mut [f64]) {
    debug_assert!(out.len() > nmax && nmax <= MAX_HERMITE_ORDER);
    if t < BOYS_GRID_MAX_T {
        let tab = boys_table();
        let k = (t * BOYS_GRID_INV_STEP + 0.5) as usize;
        let d = t - (k as f64) * BOYS_GRID_STEP;
        let f = &tab[k];
        for (n, val) in out.iter_mut().enumerate().take(nmax + 1) {
            *val = f[n]
                - d * (f[n + 1]
                    - d * (0.5 * f[n + 2]
                        - d * ((1.0 / 6.0) * f[n + 3]
                            - d * ((1.0 / 24.0) * f[n + 4]
                                - d * ((1.0 / 120.0) * f[n + 5] - d * (1.0 / 720.0) * f[n + 6])))));
        }
    } else {
        let inv_2t = 0.5 / t;
        out[0] = 0.5 * (PI / t).sqrt();
        for k in 0..nmax {
            out[k + 1] = (2 * k + 1) as f64 * out[k] * inv_2t;
        }
    }
}

/// 1D McMurchie-Davidson Hermite expansion table `E_t^{i, j}` for `i <= 3, j <= 5, t <= i + j`.
#[inline]
fn hermite_e_1d(p: f64, pa: f64, pb: f64) -> [[[f64; 9]; 6]; 4] {
    let mut e = [[[0.0; 9]; 6]; 4];
    let inv_2p = 0.5 / p;
    e[0][0][0] = 1.0;
    for j in 0..5 {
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
    for i in 0..3 {
        for j in 0..6 {
            for t in 0..=i + 1 + j {
                let t_minus = if t > 0 { inv_2p * e[i][j][t - 1] } else { 0.0 };
                let t_same = pa * e[i][j][t];
                let t_plus = if t + 1 <= i + j {
                    (t + 1) as f64 * e[i][j][t + 1]
                } else {
                    0.0
                };
                e[i + 1][j][t] = t_minus + t_same + t_plus;
            }
        }
    }
    e
}

/// Map `(tx, ty, tz)` with `tx + ty + tz <= 4` to a compact index `0..35`.
#[inline(always)]
fn hermite35_idx(tx: usize, ty: usize, tz: usize) -> usize {
    let s = tx + ty + tz;
    let rem = s - tx;
    s * (s + 1) * (s + 2) / 6 + rem * (rem + 1) / 2 + tz
}

/// Fill 3D McMurchie-Davidson Hermite Coulomb auxiliary integrals `R_{t,u,v}^{(0)}(alpha, r)`
/// for `t + u + v <= lmax` (`lmax <= 8`) in place without zeroing unused higher orders.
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
    if lmax == 4 {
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
        return;
    }
    let mut rt = [[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    let mut rtu = [[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    let mut rtuv = [[0.0; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    let mut pow = 1.0;
    for n in 0..=lmax {
        rt[0][n] = pow * boys[n];
        pow *= m2a;
    }
    for t in 0..lmax {
        for n in 0..(lmax - t) {
            let prev = if t > 0 {
                (t as f64) * rt[t - 1][n + 1]
            } else {
                0.0
            };
            rt[t + 1][n] = rx * rt[t][n + 1] + prev;
        }
    }
    for t in 0..=lmax {
        let rem_t = lmax - t;
        rtu[0][..=rem_t].copy_from_slice(&rt[t][..=rem_t]);
        for u in 0..rem_t {
            for n in 0..(rem_t - u) {
                let prev = if u > 0 {
                    (u as f64) * rtu[u - 1][n + 1]
                } else {
                    0.0
                };
                rtu[u + 1][n] = ry * rtu[u][n + 1] + prev;
            }
        }
        for u in 0..=rem_t {
            let rem_tu = rem_t - u;
            rtuv[0][..=rem_tu].copy_from_slice(&rtu[u][..=rem_tu]);
            r0[t][u][0] = rtuv[0][0];
            for v in 0..rem_tu {
                for n in 0..(rem_tu - v) {
                    let prev = if v > 0 {
                        (v as f64) * rtuv[v - 1][n + 1]
                    } else {
                        0.0
                    };
                    rtuv[v + 1][n] = rz * rtuv[v][n + 1] + prev;
                }
                r0[t][u][v + 1] = rtuv[v + 1][0];
            }
        }
    }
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
    terms: [HermiteTerm; 27],
}

#[derive(Clone)]
struct ShellPairPrimitive {
    p: f64,
    center: [f64; 3],
    bound: f64,
    /// For one-center shell pairs (`r2 == 0`), `w_s[idx] = kab * p^(-(l_sum + s)/2)`
    /// where `s = 2 * idx + (l_sum % 2)` for `idx in 0..=l_sum/2`.
    w_s: [f64; 4],
    /// Active Hermite `(tx, ty, tz, h_idx)` present in this primitive pair.
    active_h: Vec<(u8, u8, u8, u8)>,
    /// One entry per AO pair `(a, b)` in `ShellPairData::ao_pairs`.
    ao_terms: Vec<CompactAoTerms>,
}

#[derive(Clone)]
struct OneCenterPairData {
    center: [f64; 3],
    n_idx: usize,
    /// Active Hermite `(tx, ty, tz, h_idx, idx_s)` at unit exponent `p = 1.0`.
    active_h: Vec<(u8, u8, u8, u8, u8)>,
    /// Primitive-independent AO-to-Hermite expansion at unit exponent `p = 1.0`.
    ao_terms: Vec<CompactAoTerms>,
}

struct ShellPairData {
    l_sum: usize,
    ao_pairs: Vec<(usize, usize)>,
    primitives: Vec<ShellPairPrimitive>,
    one_center: Option<OneCenterPairData>,
}

fn shell_self_overlap(l: usize, exps: &[f64], coeffs: &[f64]) -> f64 {
    let power = (l as f64) + 1.5;
    let mut s = 0.0;
    for i in 0..exps.len() {
        let ai = exps[i];
        let ci = coeffs[i];
        s += ci * ci * (2.0 * ai).powf(-power);
        for j in (i + 1)..exps.len() {
            s += 2.0 * ci * coeffs[j] * (ai + exps[j]).powf(-power);
        }
    }
    s
}

/// Condense tight core/cusp primitives of a `STO-6G` shell into a norm-preserving
/// 4-primitive auxiliary shell for 2-electron ERIs without merging across radial nodes.
fn condense_eri_shell(sh: &ShellSpec) -> ShellSpec {
    if sh.exponents.len() <= 4 {
        return sh.clone();
    }
    let s_orig = shell_self_overlap(sh.l, &sh.exponents, &sh.coefficients);
    let mut exps = sh.exponents.clone();
    let mut coeffs = sh.coefficients.clone();
    let l_f = sh.l as f64;
    let power = 0.5 * l_f + 0.75;
    while exps.len() > 4 && exps[0] > 20.0 && exps[1] > 20.0 {
        let a0 = exps[0];
        let a1 = exps[1];
        let c0 = coeffs[0];
        let c1 = coeffs[1];
        let w0 = c0 * a0.powf(-power);
        let w1 = c1 * a1.powf(-power);
        let w_abs = w0.abs() + w1.abs();
        if w_abs <= 1e-20 {
            exps.remove(0);
            coeffs.remove(0);
            continue;
        }
        let a_eff = ((w0.abs() * a0.ln() + w1.abs() * a1.ln()) / w_abs).exp();
        let s01 = (2.0 * (a0 * a1).sqrt() / (a0 + a1)).powf(l_f + 1.5);
        let norm_sq = (w0 * w0 + w1 * w1 + 2.0 * w0 * w1 * s01).max(0.0);
        let sign = if w0 + w1 >= 0.0 { 1.0 } else { -1.0 };
        let c_eff = sign * a_eff.powf(power) * norm_sq.sqrt();
        exps.remove(0);
        coeffs.remove(0);
        exps[0] = a_eff;
        coeffs[0] = c_eff;
    }
    if exps.len() < sh.exponents.len() {
        let s_new = shell_self_overlap(sh.l, &exps, &coeffs);
        if s_orig > 0.0 && s_new > 0.0 {
            let scale = (s_orig / s_new).sqrt();
            for c in &mut coeffs {
                *c *= scale;
            }
        }
    }
    ShellSpec {
        center: sh.center,
        l: sh.l,
        ao_offset: sh.ao_offset,
        components: sh.components.clone(),
        exponents: exps,
        coefficients: coeffs,
    }
}

fn build_shell_pair(
    sh_a: &ShellSpec,
    sh_b: &ShellSpec,
    same_shell: bool,
    ab_override: Option<[f64; 3]>,
    bound_cutoff: f64,
) -> ShellPairData {
    let ab = ab_override.unwrap_or([
        sh_a.center[0] - sh_b.center[0],
        sh_a.center[1] - sh_b.center[1],
        sh_a.center[2] - sh_b.center[2],
    ]);
    let b_center = [
        sh_a.center[0] - ab[0],
        sh_a.center[1] - ab[1],
        sh_a.center[2] - ab[2],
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

    let one_center = if r2 == 0.0 {
        let e1 = hermite_e_1d(1.0, 0.0, 0.0);
        let mut ao_terms = Vec::with_capacity(ao_pairs.len());
        let mut active_mask = [false; 84];
        let mut active_h = Vec::with_capacity(84);
        for (ia, &la) in sh_a.components.iter().enumerate() {
            let max_ib = if same_shell { ia } else { sh_b.components.len() - 1 };
            for (_ib, &lb) in sh_b.components.iter().enumerate().take(max_ib + 1) {
                let ex = &e1[la[0]][lb[0]];
                let ey = &e1[la[1]][lb[1]];
                let ez = &e1[la[2]][lb[2]];
                let mut terms = [HermiteTerm {
                    h_idx: 0,
                    tx: 0,
                    ty: 0,
                    tz: 0,
                    coeff: 0.0,
                    signed_coeff: 0.0,
                }; 27];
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
                            let coeff = ex[tx] * ey[ty] * ez[tz];
                            if coeff.abs() < 1e-20 {
                                continue;
                            }
                            let h_idx = hermite35_idx(tx, ty, tz);
                            let idx_s = (tx + ty + tz) / 2;
                            if !active_mask[h_idx] {
                                active_mask[h_idx] = true;
                                active_h.push((
                                    tx as u8,
                                    ty as u8,
                                    tz as u8,
                                    h_idx as u8,
                                    idx_s as u8,
                                ));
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
        Some(OneCenterPairData {
            center: sh_a.center,
            n_idx: l_sum / 2 + 1,
            active_h,
            ao_terms,
        })
    } else {
        None
    };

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
                (alpha_a * sh_a.center[0] + alpha_b * b_center[0]) / p,
                (alpha_a * sh_a.center[1] + alpha_b * b_center[1]) / p,
                (alpha_a * sh_a.center[2] + alpha_b * b_center[2]) / p,
            ];
            let pa = [
                center[0] - sh_a.center[0],
                center[1] - sh_a.center[1],
                center[2] - sh_a.center[2],
            ];
            let pb = [
                center[0] - b_center[0],
                center[1] - b_center[1],
                center[2] - b_center[2],
            ];
            let ex_tab = hermite_e_1d(p, pa[0], pb[0]);
            let ey_tab = hermite_e_1d(p, pa[1], pb[1]);
            let ez_tab = hermite_e_1d(p, pa[2], pb[2]);

            let mut ao_terms = Vec::with_capacity(ao_pairs.len());
            let mut active_mask = [false; 84];
            let mut active_h = Vec::with_capacity(84);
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
                    }; 27];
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
                                let h_idx = hermite35_idx(tx, ty, tz);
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
            if bound < bound_cutoff {
                continue;
            }
            let mut w_s = [0.0; 4];
            if r2 == 0.0 {
                for (idx, w_slot) in w_s.iter_mut().enumerate().take(l_sum / 2 + 1) {
                    let s = 2 * idx + (l_sum % 2);
                    let pow = (l_sum + s) / 2;
                    *w_slot = kab * p.powi(-(pow as i32));
                }
            }
            primitives.push(ShellPairPrimitive {
                p,
                center,
                bound,
                w_s,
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
        one_center,
    }
}

fn compute_one_electron_shells(
    sh_a: &ShellSpec,
    sh_b: &ShellSpec,
    ab_override: Option<[f64; 3]>,
    nuclei: &[([f64; 3], f64, Option<f64>)],
    overlap: &mut Array2<f64>,
    hcore: &mut Array2<f64>,
    dipoles: &mut [Array2<f64>; 3],
) {
    let ab = ab_override.unwrap_or([
        sh_a.center[0] - sh_b.center[0],
        sh_a.center[1] - sh_b.center[1],
        sh_a.center[2] - sh_b.center[2],
    ]);
    let b_center = [
        sh_a.center[0] - ab[0],
        sh_a.center[1] - ab[1],
        sh_a.center[2] - ab[2],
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
                (alpha_a * sh_a.center[0] + alpha_b * b_center[0]) / p,
                (alpha_a * sh_a.center[1] + alpha_b * b_center[1]) / p,
                (alpha_a * sh_a.center[2] + alpha_b * b_center[2]) / p,
            ];
            let pa = [
                center[0] - sh_a.center[0],
                center[1] - sh_a.center[1],
                center[2] - sh_a.center[2],
            ];
            let pb = [
                center[0] - b_center[0],
                center[1] - b_center[1],
                center[2] - b_center[2],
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
            for &(rc, zc, beta_core) in nuclei {
                let pc = [center[0] - rc[0], center[1] - rc[1], center[2] - rc[2]];
                let r2_pc = pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2];
                fill_hermite_coulomb_r0(l_sum, p, pc, r2_pc, &mut r_tab);
                if let Some(beta) = beta_core {
                    let factor_full = (zc + 2.0) * pref;
                    for tx in 0..=l_sum {
                        for ty in 0..=(l_sum - tx) {
                            for tz in 0..=(l_sum - tx - ty) {
                                nuc_r[tx][ty][tz] += factor_full * r_tab[tx][ty][tz];
                            }
                        }
                    }
                    let ratio = beta / (p + beta);
                    let p_eff = p * ratio;
                    let factor_core = -2.0 * pref * ratio.sqrt();
                    fill_hermite_coulomb_r0(l_sum, p_eff, pc, r2_pc, &mut r_tab);
                    for tx in 0..=l_sum {
                        for ty in 0..=(l_sum - tx) {
                            for tz in 0..=(l_sum - tx - ty) {
                                nuc_r[tx][ty][tz] += factor_core * r_tab[tx][ty][tz];
                            }
                        }
                    }
                } else {
                    let factor = zc * pref;
                    for tx in 0..=l_sum {
                        for ty in 0..=(l_sum - tx) {
                            for tz in 0..=(l_sum - tx - ty) {
                                nuc_r[tx][ty][tz] += factor * r_tab[tx][ty][tz];
                            }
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
        let mut v_t = [[0.0_f64; 100]; 84];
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

struct EriDualScratch {
    r0: [[[[f64; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1],
    r0_ic: [[[[[f64; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; 4],
    v: [[[f64; 2]; 100]; 84],
    ao_h: [[[f64; 2]; 84]; 100],
}

#[inline(always)]
fn fill_hermite_coulomb_r0_from_d(
    lmax: usize,
    d: &[[f64; 2]; MAX_HERMITE_ORDER + 1],
    r: [f64; 3],
    r0: &mut [[[[f64; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1],
) {
    debug_assert!(lmax <= MAX_HERMITE_ORDER);
    let [d0_f, d0_l] = d[0];
    r0[0][0][0] = [d0_f, d0_l];
    if lmax == 0 {
        return;
    }
    let [d1_f, d1_l] = d[1];
    let (rx, ry, rz) = (r[0], r[1], r[2]);
    r0[1][0][0] = [rx * d1_f, rx * d1_l];
    r0[0][1][0] = [ry * d1_f, ry * d1_l];
    r0[0][0][1] = [rz * d1_f, rz * d1_l];
    if lmax == 1 {
        return;
    }
    let [d2_f, d2_l] = d[2];
    let (rx2, ry2, rz2) = (rx * rx, ry * ry, rz * rz);
    let rxy = rx * ry;
    let rxz = rx * rz;
    let ryz = ry * rz;
    r0[2][0][0] = [rx2 * d2_f + d1_f, rx2 * d2_l + d1_l];
    r0[1][1][0] = [rxy * d2_f, rxy * d2_l];
    r0[1][0][1] = [rxz * d2_f, rxz * d2_l];
    r0[0][2][0] = [ry2 * d2_f + d1_f, ry2 * d2_l + d1_l];
    r0[0][1][1] = [ryz * d2_f, ryz * d2_l];
    r0[0][0][2] = [rz2 * d2_f + d1_f, rz2 * d2_l + d1_l];
    if lmax == 2 {
        return;
    }
    let [d3_f, d3_l] = d[3];
    r0[3][0][0] = [rx * (rx2 * d3_f + 3.0 * d2_f), rx * (rx2 * d3_l + 3.0 * d2_l)];
    r0[2][1][0] = [ry * (rx2 * d3_f + d2_f), ry * (rx2 * d3_l + d2_l)];
    r0[2][0][1] = [rz * (rx2 * d3_f + d2_f), rz * (rx2 * d3_l + d2_l)];
    r0[1][2][0] = [rx * (ry2 * d3_f + d2_f), rx * (ry2 * d3_l + d2_l)];
    r0[1][1][1] = [rxy * rz * d3_f, rxy * rz * d3_l];
    r0[1][0][2] = [rx * (rz2 * d3_f + d2_f), rx * (rz2 * d3_l + d2_l)];
    r0[0][3][0] = [ry * (ry2 * d3_f + 3.0 * d2_f), ry * (ry2 * d3_l + 3.0 * d2_l)];
    r0[0][2][1] = [rz * (ry2 * d3_f + d2_f), rz * (ry2 * d3_l + d2_l)];
    r0[0][1][2] = [ry * (rz2 * d3_f + d2_f), ry * (rz2 * d3_l + d2_l)];
    r0[0][0][3] = [rz * (rz2 * d3_f + 3.0 * d2_f), rz * (rz2 * d3_l + 3.0 * d2_l)];
    if lmax == 3 {
        return;
    }
    if lmax == 4 {
        let [d4_f, d4_l] = d[4];
        r0[4][0][0] = [
            rx2 * rx2 * d4_f + 6.0 * rx2 * d3_f + 3.0 * d2_f,
            rx2 * rx2 * d4_l + 6.0 * rx2 * d3_l + 3.0 * d2_l,
        ];
        r0[3][1][0] = [rxy * (rx2 * d4_f + 3.0 * d3_f), rxy * (rx2 * d4_l + 3.0 * d3_l)];
        r0[3][0][1] = [rxz * (rx2 * d4_f + 3.0 * d3_f), rxz * (rx2 * d4_l + 3.0 * d3_l)];
        r0[2][2][0] = [
            rx2 * ry2 * d4_f + (rx2 + ry2) * d3_f + d2_f,
            rx2 * ry2 * d4_l + (rx2 + ry2) * d3_l + d2_l,
        ];
        r0[2][1][1] = [ryz * (rx2 * d4_f + d3_f), ryz * (rx2 * d4_l + d3_l)];
        r0[2][0][2] = [
            rx2 * rz2 * d4_f + (rx2 + rz2) * d3_f + d2_f,
            rx2 * rz2 * d4_l + (rx2 + rz2) * d3_l + d2_l,
        ];
        r0[1][3][0] = [rxy * (ry2 * d4_f + 3.0 * d3_f), rxy * (ry2 * d4_l + 3.0 * d3_l)];
        r0[1][2][1] = [rxz * (ry2 * d4_f + d3_f), rxz * (ry2 * d4_l + d3_l)];
        r0[1][1][2] = [rxy * (rz2 * d4_f + d3_f), rxy * (rz2 * d4_l + d3_l)];
        r0[1][0][3] = [rxz * (rz2 * d4_f + 3.0 * d3_f), rxz * (rz2 * d4_l + 3.0 * d3_l)];
        r0[0][4][0] = [
            ry2 * ry2 * d4_f + 6.0 * ry2 * d3_f + 3.0 * d2_f,
            ry2 * ry2 * d4_l + 6.0 * ry2 * d3_l + 3.0 * d2_l,
        ];
        r0[0][3][1] = [ryz * (ry2 * d4_f + 3.0 * d3_f), ryz * (ry2 * d4_l + 3.0 * d3_l)];
        r0[0][2][2] = [
            ry2 * rz2 * d4_f + (ry2 + rz2) * d3_f + d2_f,
            ry2 * rz2 * d4_l + (ry2 + rz2) * d3_l + d2_l,
        ];
        r0[0][1][3] = [ryz * (rz2 * d4_f + 3.0 * d3_f), ryz * (rz2 * d4_l + 3.0 * d3_l)];
        r0[0][0][4] = [
            rz2 * rz2 * d4_f + 6.0 * rz2 * d3_f + 3.0 * d2_f,
            rz2 * rz2 * d4_l + 6.0 * rz2 * d3_l + 3.0 * d2_l,
        ];
        return;
    }
    let mut rt = [[[0.0; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    let mut rtu = [[[0.0; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    let mut rtuv = [[[0.0; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
    rt[0][..=lmax].copy_from_slice(&d[..=lmax]);
    for t in 0..lmax {
        for n in 0..(lmax - t) {
            let [pf, pl] = if t > 0 {
                let tf = t as f64;
                [tf * rt[t - 1][n + 1][0], tf * rt[t - 1][n + 1][1]]
            } else {
                [0.0, 0.0]
            };
            rt[t + 1][n] = [rx * rt[t][n + 1][0] + pf, rx * rt[t][n + 1][1] + pl];
        }
    }
    for t in 0..=lmax {
        let rem_t = lmax - t;
        rtu[0][..=rem_t].copy_from_slice(&rt[t][..=rem_t]);
        for u in 0..rem_t {
            for n in 0..(rem_t - u) {
                let [pf, pl] = if u > 0 {
                    let uf = u as f64;
                    [uf * rtu[u - 1][n + 1][0], uf * rtu[u - 1][n + 1][1]]
                } else {
                    [0.0, 0.0]
                };
                rtu[u + 1][n] = [ry * rtu[u][n + 1][0] + pf, ry * rtu[u][n + 1][1] + pl];
            }
        }
        for u in 0..=rem_t {
            let rem_tu = rem_t - u;
            rtuv[0][..=rem_tu].copy_from_slice(&rtu[u][..=rem_tu]);
            r0[t][u][0] = rtuv[0][0];
            for v in 0..rem_tu {
                for n in 0..(rem_tu - v) {
                    let [pf, pl] = if v > 0 {
                        let vf = v as f64;
                        [vf * rtuv[v - 1][n + 1][0], vf * rtuv[v - 1][n + 1][1]]
                    } else {
                        [0.0, 0.0]
                    };
                    rtuv[v + 1][n] = [rz * rtuv[v][n + 1][0] + pf, rz * rtuv[v][n + 1][1] + pl];
                }
                r0[t][u][v + 1] = rtuv[v + 1][0];
            }
        }
    }
}

#[inline(always)]
fn fill_hermite_coulomb_r0_dual(
    lmax: usize,
    alpha_f: f64,
    pref_f: f64,
    alpha_l: f64,
    pref_l: f64,
    r: [f64; 3],
    r2: f64,
    r0: &mut [[[[f64; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1],
) {
    debug_assert!(lmax <= MAX_HERMITE_ORDER);
    let mut boys_f = [0.0; MAX_HERMITE_ORDER + 1];
    let mut boys_l = [0.0; MAX_HERMITE_ORDER + 1];
    boys_all(lmax, alpha_f * r2, &mut boys_f);
    boys_all(lmax, alpha_l * r2, &mut boys_l);
    let m2a_f = -2.0 * alpha_f;
    let m2a_l = -2.0 * alpha_l;
    let mut d = [[0.0; 2]; MAX_HERMITE_ORDER + 1];
    let mut pow_f = pref_f;
    let mut pow_l = pref_l;
    for n in 0..=lmax {
        d[n] = [pow_f * boys_f[n], pow_l * boys_l[n]];
        pow_f *= m2a_f;
        pow_l *= m2a_l;
    }
    fill_hermite_coulomb_r0_from_d(lmax, &d, r, r0);
}

fn eval_quartet_eri_dual(
    pair_ij: &ShellPairData,
    pair_kl: &ShellPairData,
    omega: f64,
    scratch: &mut EriDualScratch,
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

    // Fast path when `pair_kl` is a one-center shell pair (`r2_cd == 0`):
    // All `cd_prim` share `oc_kl.center`, so `pq` and `r2` are invariant across `cd_prim`.
    if let Some(oc_kl) = &pair_kl.one_center {
        let n_ic = oc_kl.n_idx;
        if let Some(oc_ij) = &pair_ij.one_center {
            // Both `pair_ij` and `pair_kl` are one-center: `pq` and `r2` are constant across
            // the entire shell quartet, so the primitive quartet loop only accumulates scalar
            // Boys moments `d_acc[ia][ic][n]`!
            let n_ia = oc_ij.n_idx;
            let pq = [
                oc_ij.center[0] - oc_kl.center[0],
                oc_ij.center[1] - oc_kl.center[1],
                oc_ij.center[2] - oc_kl.center[2],
            ];
            let r2 = pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2];
            let mut d_acc = [[[[0.0_f64; 2]; MAX_HERMITE_ORDER + 1]; 4]; 4];
            let mut any_quartet = false;
            let mut boys_f = [0.0; MAX_HERMITE_ORDER + 1];
            let mut boys_l = [0.0; MAX_HERMITE_ORDER + 1];
            for ab_prim in &pair_ij.primitives {
                let p = ab_prim.p;
                let mut d_cd = [[[0.0_f64; 2]; MAX_HERMITE_ORDER + 1]; 4];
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
                    let alpha_lr = alpha * ratio;
                    let pref_f = two_pi_5_2 / (p * q * pq_sum.sqrt());
                    let pref_l = pref_f * ratio.sqrt();
                    boys_all(lmax, alpha * r2, &mut boys_f);
                    boys_all(lmax, alpha_lr * r2, &mut boys_l);
                    let m2a_f = -2.0 * alpha;
                    let m2a_l = -2.0 * alpha_lr;
                    let mut df = [0.0; MAX_HERMITE_ORDER + 1];
                    let mut dl = [0.0; MAX_HERMITE_ORDER + 1];
                    let mut pow_f = pref_f;
                    let mut pow_l = pref_l;
                    for n in 0..=lmax {
                        df[n] = pow_f * boys_f[n];
                        dl[n] = pow_l * boys_l[n];
                        pow_f *= m2a_f;
                        pow_l *= m2a_l;
                    }
                    for ic in 0..n_ic {
                        let wc = cd_prim.w_s[ic];
                        for n in 0..=lmax {
                            d_cd[ic][n][0] += wc * df[n];
                            d_cd[ic][n][1] += wc * dl[n];
                        }
                    }
                }
                if !any_cd {
                    break;
                }
                any_quartet = true;
                for ia in 0..n_ia {
                    let wa = ab_prim.w_s[ia];
                    for ic in 0..n_ic {
                        for n in 0..=lmax {
                            d_acc[ia][ic][n][0] += wa * d_cd[ic][n][0];
                            d_acc[ia][ic][n][1] += wa * d_cd[ic][n][1];
                        }
                    }
                }
            }
            if !any_quartet {
                return;
            }
            let r0_ic = &mut scratch.r0_ic;
            let v = &mut scratch.v;
            for &(_, _, _, h_ab, _) in &oc_ij.active_h {
                v[h_ab as usize][..n_cd].fill([0.0, 0.0]);
            }
            for ia in 0..n_ia {
                for ic in 0..n_ic {
                    fill_hermite_coulomb_r0_from_d(lmax, &d_acc[ia][ic], pq, &mut r0_ic[ic]);
                }
                for &(tx, ty, tz, h_ab, idx_a) in &oc_ij.active_h {
                    if idx_a as usize != ia {
                        continue;
                    }
                    let v_row = &mut v[h_ab as usize];
                    for k in 0..n_cd {
                        let cd_terms = &oc_kl.ao_terms[k];
                        let mut inner_f = 0.0;
                        let mut inner_l = 0.0;
                        for u_idx in 0..cd_terms.len {
                            let u = cd_terms.terms[u_idx];
                            let ic = ((u.tx + u.ty + u.tz) / 2) as usize;
                            let [rf, rl] = r0_ic[ic][(tx + u.tx) as usize][(ty + u.ty) as usize]
                                [(tz + u.tz) as usize];
                            inner_f += u.signed_coeff * rf;
                            inner_l += u.signed_coeff * rl;
                        }
                        v_row[k][0] += inner_f;
                        v_row[k][1] += inner_l;
                    }
                }
            }
            for m in 0..n_ab {
                let ab_terms = &oc_ij.ao_terms[m];
                let row_f = &mut out_full[m * n_cd..(m + 1) * n_cd];
                let row_l = &mut out_lr[m * n_cd..(m + 1) * n_cd];
                for t_idx in 0..ab_terms.len {
                    let t = ab_terms.terms[t_idx];
                    let v_row = &v[t.h_idx as usize];
                    for k in 0..n_cd {
                        row_f[k] += t.coeff * v_row[k][0];
                        row_l[k] += t.coeff * v_row[k][1];
                    }
                }
            }
            return;
        }

        // `pair_ij` is two-center and `pair_kl` is one-center (`oc_kl`):
        // Accumulate `d_cd` over `cd_prim`, build `r0_ic` once per `ab_prim`, accumulate into
        // `ao_h[m][h_cd]`, and transform `h_cd -> k` (`0..n_cd`) once at the end!
        let r0_ic = &mut scratch.r0_ic;
        let ao_h = &mut scratch.ao_h;
        for m in 0..n_ab {
            for &(_, _, _, h_cd, _) in &oc_kl.active_h {
                ao_h[m][h_cd as usize] = [0.0, 0.0];
            }
        }
        let mut any_quartet = false;
        let mut boys_f = [0.0; MAX_HERMITE_ORDER + 1];
        let mut boys_l = [0.0; MAX_HERMITE_ORDER + 1];
        for ab_prim in &pair_ij.primitives {
            let p = ab_prim.p;
            let pq = [
                ab_prim.center[0] - oc_kl.center[0],
                ab_prim.center[1] - oc_kl.center[1],
                ab_prim.center[2] - oc_kl.center[2],
            ];
            let r2 = pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2];
            let mut d_cd = [[[0.0_f64; 2]; MAX_HERMITE_ORDER + 1]; 4];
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
                let alpha_lr = alpha * ratio;
                let pref_f = two_pi_5_2 / (p * q * pq_sum.sqrt());
                let pref_l = pref_f * ratio.sqrt();
                boys_all(lmax, alpha * r2, &mut boys_f);
                boys_all(lmax, alpha_lr * r2, &mut boys_l);
                let m2a_f = -2.0 * alpha;
                let m2a_l = -2.0 * alpha_lr;
                let mut pow_f = pref_f;
                let mut pow_l = pref_l;
                for n in 0..=lmax {
                    let df = pow_f * boys_f[n];
                    let dl = pow_l * boys_l[n];
                    pow_f *= m2a_f;
                    pow_l *= m2a_l;
                    for ic in 0..n_ic {
                        let wc = cd_prim.w_s[ic];
                        d_cd[ic][n][0] += wc * df;
                        d_cd[ic][n][1] += wc * dl;
                    }
                }
            }
            if !any_cd {
                break;
            }
            any_quartet = true;
            for ic in 0..n_ic {
                fill_hermite_coulomb_r0_from_d(lmax, &d_cd[ic], pq, &mut r0_ic[ic]);
            }
            for m in 0..n_ab {
                let ab_terms = &ab_prim.ao_terms[m];
                let dst = &mut ao_h[m];
                for t_idx in 0..ab_terms.len {
                    let t = ab_terms.terms[t_idx];
                    let tx = t.tx as usize;
                    let ty = t.ty as usize;
                    let tz = t.tz as usize;
                    let c_ab = t.coeff;
                    for &(ux, uy, uz, h_cd, ic) in &oc_kl.active_h {
                        let [rf, rl] =
                            r0_ic[ic as usize][tx + ux as usize][ty + uy as usize][tz + uz as usize];
                        let h = h_cd as usize;
                        dst[h][0] += c_ab * rf;
                        dst[h][1] += c_ab * rl;
                    }
                }
            }
        }
        if !any_quartet {
            return;
        }
        for m in 0..n_ab {
            let src = &ao_h[m];
            let row_f = &mut out_full[m * n_cd..(m + 1) * n_cd];
            let row_l = &mut out_lr[m * n_cd..(m + 1) * n_cd];
            for k in 0..n_cd {
                let cd_terms = &oc_kl.ao_terms[k];
                let mut sf = 0.0;
                let mut sl = 0.0;
                for u_idx in 0..cd_terms.len {
                    let u = cd_terms.terms[u_idx];
                    let [vf, vl] = src[u.h_idx as usize];
                    sf += u.signed_coeff * vf;
                    sl += u.signed_coeff * vl;
                }
                row_f[k] = sf;
                row_l[k] = sl;
            }
        }
        return;
    }

    let r0 = &mut scratch.r0;
    let v = &mut scratch.v;
    for ab_prim in &pair_ij.primitives {
        let mut any_cd = false;
        let mut zeroed = false;
        for cd_prim in &pair_kl.primitives {
            if ab_prim.bound * cd_prim.bound < 5e-7 {
                break;
            }
            if !zeroed {
                for &(_, _, _, h_idx) in &ab_prim.active_h {
                    v[h_idx as usize][..n_cd].fill([0.0, 0.0]);
                }
                zeroed = true;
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
            let pref_full = two_pi_5_2 / (p * q * pq_sum.sqrt());
            let pref_lr = pref_full * lr_scale;
            fill_hermite_coulomb_r0_dual(lmax, alpha, pref_full, alpha_lr, pref_lr, pq, r2, r0);
            if pair_kl.l_sum == 0 {
                let kab_cd = cd_prim.ao_terms[0].terms[0].coeff;
                for &(tx, ty, tz, h_idx) in &ab_prim.active_h {
                    let h = h_idx as usize;
                    let [rf, rl] = r0[tx as usize][ty as usize][tz as usize];
                    v[h][0][0] += kab_cd * rf;
                    v[h][0][1] += kab_cd * rl;
                }
            } else {
                for &(tx, ty, tz, h_idx) in &ab_prim.active_h {
                    let r_slice = &r0[tx as usize..];
                    let v_row = &mut v[h_idx as usize];
                    for k in 0..n_cd {
                        let cd_terms = &cd_prim.ao_terms[k];
                        let mut inner_f = 0.0;
                        let mut inner_l = 0.0;
                        for u_idx in 0..cd_terms.len {
                            let u = cd_terms.terms[u_idx];
                            let [rf, rl] =
                                r_slice[u.tx as usize][(ty + u.ty) as usize][(tz + u.tz) as usize];
                            inner_f += u.signed_coeff * rf;
                            inner_l += u.signed_coeff * rl;
                        }
                        v_row[k][0] += inner_f;
                        v_row[k][1] += inner_l;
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
                let v_row = &v[t.h_idx as usize];
                for k in 0..n_cd {
                    row_f[k] += t.coeff * v_row[k][0];
                    row_l[k] += t.coeff * v_row[k][1];
                }
            }
        }
    }
}

/// Evaluate all enlarged AO basis functions and their Cartesian gradients on `coords` into `val_grad`.
pub(crate) fn evaluate_grid_chunk(
    shells: &[ShellSpec],
    nao: usize,
    coords: &[[f64; 3]],
    val_grad: &mut [f64],
) {
    let ngrids = coords.len();
    val_grad[..4 * ngrids * nao].fill(0.0);
    if ngrids == 0 || shells.is_empty() {
        return;
    }
    let mut lo = coords[0];
    let mut hi = coords[0];
    for &pt in &coords[1..] {
        for d in 0..3 {
            if pt[d] < lo[d] {
                lo[d] = pt[d];
            }
            if pt[d] > hi[d] {
                hi[d] = pt[d];
            }
        }
    }
    let mut active_buf = [(0usize, 0.0_f64); 256];
    let mut active_vec = Vec::new();
    let active_shells: &[(usize, f64)] = if shells.len() <= active_buf.len() {
        let mut count = 0;
        for (sh_idx, sh) in shells.iter().enumerate() {
            let min_exp = sh
                .exponents
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let mut box_r2 = 0.0;
            for d in 0..3 {
                let c = sh.center[d];
                let delta = if c < lo[d] {
                    lo[d] - c
                } else if c > hi[d] {
                    c - hi[d]
                } else {
                    0.0
                };
                box_r2 += delta * delta;
            }
            if min_exp * box_r2 <= 36.0 {
                active_buf[count] = (sh_idx, min_exp);
                count += 1;
            }
        }
        &active_buf[..count]
    } else {
        for (sh_idx, sh) in shells.iter().enumerate() {
            let min_exp = sh
                .exponents
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let mut box_r2 = 0.0;
            for d in 0..3 {
                let c = sh.center[d];
                let delta = if c < lo[d] {
                    lo[d] - c
                } else if c > hi[d] {
                    c - hi[d]
                } else {
                    0.0
                };
                box_r2 += delta * delta;
            }
            if min_exp * box_r2 <= 36.0 {
                active_vec.push((sh_idx, min_exp));
            }
        }
        &active_vec
    };
    if active_shells.is_empty() {
        return;
    }
    for (g, &pt) in coords.iter().enumerate() {
        let vg_base = 4 * g * nao;
        for &(sh_idx, min_exp) in active_shells {
            let sh = &shells[sh_idx];
            let dx = pt[0] - sh.center[0];
            let dy = pt[1] - sh.center[1];
            let dz = pt[2] - sh.center[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if min_exp * r2 > 36.0 {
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
            let dx2 = dx * dx;
            let dy2 = dy * dy;
            let dz2 = dz * dz;
            let pow_x = [1.0, dx, dx2, dx2 * dx];
            let pow_y = [1.0, dy, dy2, dy2 * dy];
            let pow_z = [1.0, dz, dz2, dz2 * dz];
            let dpow_x = [0.0, 1.0, 2.0 * dx, 3.0 * dx2];
            let dpow_y = [0.0, 1.0, 2.0 * dy, 3.0 * dy2];
            let dpow_z = [0.0, 1.0, 2.0 * dz, 3.0 * dz2];
            for (comp_idx, &[lx, ly, lz]) in sh.components.iter().enumerate() {
                let ao = sh.ao_offset + comp_idx;
                let px = pow_x[lx];
                let py = pow_y[ly];
                let pz = pow_z[lz];
                let poly = px * py * pz;
                let v = poly * rad;
                let dpx = dpow_x[lx];
                let dpy = dpow_y[ly];
                let dpz = dpow_z[lz];
                let gx = dpx * py * pz * rad + poly * dx * grad_r2;
                let gy = px * dpy * pz * rad + poly * dy * grad_r2;
                let gz = px * py * dpz * rad + poly * dz * grad_r2;
                val_grad[vg_base + ao] = v;
                val_grad[vg_base + nao + ao] = gx;
                val_grad[vg_base + 2 * nao + ao] = gy;
                val_grad[vg_base + 3 * nao + ao] = gz;
            }
        }
    }
}

/// Bind enlarged AO basis shells and quadrature coordinates for chunked evaluation.
pub(crate) fn evaluate_shells_on_grid(
    shells: &[ShellSpec],
    nao: usize,
    coords: &[[f64; 3]],
) -> AoGridEvaluation {
    AoGridEvaluation {
        ngrids: coords.len(),
        nao,
        shells: std::sync::Arc::new(shells.to_vec()),
        coords: std::sync::Arc::new(coords.to_vec()),
    }
}

fn assemble_eri_tensor(
    n: usize,
    shell_pairs: &[ShellPairData],
    omega: Option<f64>,
) -> Vec<f64> {
    let mut eri = vec![0.0; n * n * n * n];
    let eri_idx = |i: usize, j: usize, k: usize, l: usize| ((i * n + j) * n + k) * n + l;
    let mut quartet_buf = vec![0.0; 10000];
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

/// Assemble packed lower-triangular `(npairs * (npairs + 1) / 2)` full-range ERI
/// and range-separated Coulomb-exchange kernel matrices where `npairs = n * (n + 1) / 2`.
fn assemble_eri_pairs_dual(
    n: usize,
    shell_pairs: &[ShellPairData],
    omega: f64,
) -> (Vec<f64>, Vec<f64>) {
    use super::wb97mv_xc::{WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE};
    let c_sr = WB97M_V_HF_SHORT_RANGE;
    let c_lr_diff = WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE;
    let npairs = n * (n + 1) / 2;
    let nquartets = npairs * (npairs + 1) / 2;
    let mut eri_pair = vec![0.0; nquartets];
    let mut g_kernel = vec![0.0; nquartets];
    let nsh = ((8 * shell_pairs.len() + 1).isqrt() - 1) / 2;
    let eval_ish = |ish: usize,
                    q_start: usize,
                    eri_slice: &mut [f64],
                    g_slice: &mut [f64],
                    scratch: &mut EriDualScratch| {
        let mut buf_full = [0.0; 10000];
        let mut buf_lr = [0.0; 10000];
        let row_base = ish * (ish + 1) / 2;
        for jsh in 0..=ish {
            let ij = row_base + jsh;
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
                let (p_hi, p_lo) =
                    match (pair_ij.one_center.is_some(), pair_kl.one_center.is_some()) {
                        (true, false) => (pair_kl, pair_ij),
                        (false, true) => (pair_ij, pair_kl),
                        _ => {
                            if pair_ij.l_sum >= pair_kl.l_sum {
                                (pair_ij, pair_kl)
                            } else {
                                (pair_kl, pair_ij)
                            }
                        }
                    };
                let n_ab = p_hi.ao_pairs.len();
                let n_cd = p_lo.ao_pairs.len();
                let bf = &mut buf_full[..n_ab * n_cd];
                let bl = &mut buf_lr[..n_ab * n_cd];
                eval_quartet_eri_dual(p_hi, p_lo, omega, scratch, bf, bl);
                let same_pair = ij == kl;
                for (m, &(x, y)) in p_hi.ao_pairs.iter().enumerate() {
                    let p = ao_pair_idx(x, y);
                    let k_limit = if same_pair { m + 1 } else { n_cd };
                    for (k_idx, &(z, w)) in p_lo.ao_pairs[..k_limit].iter().enumerate() {
                        let q = ao_pair_idx(z, w);
                        let vf = bf[m * n_cd + k_idx];
                        let vl = bl[m * n_cd + k_idx];
                        let qpq = ao_pair_idx(p, q);
                        let local = qpq - q_start;
                        eri_slice[local] = vf;
                        g_slice[local] = -0.25 * (c_sr * vf + c_lr_diff * vl);
                    }
                }
            }
        }
    };
    let n_threads = std::thread::available_parallelism()
        .map(|k| k.get())
        .unwrap_or(1)
        .min(8);
    if nsh >= 8 && n_threads > 1 {
        let mut work_items = Vec::with_capacity(nsh);
        let mut eri_rem = eri_pair.as_mut_slice();
        let mut g_rem = g_kernel.as_mut_slice();
        let mut prev_q = 0usize;
        for ish in 0..nsh {
            let diag = &shell_pairs[ish * (ish + 1) / 2 + ish];
            let a_hi = diag.ao_pairs.last().expect("non-empty shell").0 + 1;
            let p_end = a_hi * (a_hi + 1) / 2;
            let q_end = p_end * (p_end + 1) / 2;
            let len = q_end - prev_q;
            let (e_head, e_tail) = eri_rem.split_at_mut(len);
            let (g_head, g_tail) = g_rem.split_at_mut(len);
            eri_rem = e_tail;
            g_rem = g_tail;
            work_items.push((ish, prev_q, e_head, g_head));
            prev_q = q_end;
        }
        let queue = std::sync::Mutex::new(work_items);
        std::thread::scope(|s| {
            for _ in 0..n_threads {
                s.spawn(|| {
                    let mut scratch = Box::new(EriDualScratch {
                        r0: [[[[0.0; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
                            MAX_HERMITE_ORDER + 1],
                        r0_ic: [[[[[0.0; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
                            MAX_HERMITE_ORDER + 1]; 4],
                        v: [[[0.0_f64; 2]; 100]; 84],
                        ao_h: [[[0.0_f64; 2]; 84]; 100],
                    });
                    loop {
                        let item = queue.lock().unwrap().pop();
                        let Some((ish, q_start, eri_slice, g_slice)) = item else {
                            break;
                        };
                        eval_ish(ish, q_start, eri_slice, g_slice, &mut scratch);
                    }
                });
            }
        });
    } else {
        let mut scratch = Box::new(EriDualScratch {
            r0: [[[[0.0; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1],
            r0_ic: [[[[[0.0; 2]; MAX_HERMITE_ORDER + 1]; MAX_HERMITE_ORDER + 1];
                MAX_HERMITE_ORDER + 1]; 4],
            v: [[[0.0_f64; 2]; 100]; 84],
            ao_h: [[[0.0_f64; 2]; 84]; 100],
        });
        for ish in 0..nsh {
            eval_ish(ish, 0, &mut eri_pair, &mut g_kernel, &mut scratch);
        }
    }
    for a in 0..n {
        for b in 0..=a {
            let pab = ao_pair_idx(a, b);
            for c in 0..=b {
                let pac = ao_pair_idx(a, c);
                let pbc = ao_pair_idx(b, c);
                for d in 0..=c {
                    let pcd = ao_pair_idx(c, d);
                    let pbd = ao_pair_idx(b, d);
                    let pad = ao_pair_idx(a, d);
                    let i0 = ao_pair_idx(pab, pcd);
                    let i1 = ao_pair_idx(pac, pbd);
                    let i2 = ao_pair_idx(pad, pbc);
                    let vx0 = g_kernel[i0];
                    let vx1 = g_kernel[i1];
                    let vx2 = g_kernel[i2];
                    g_kernel[i0] = eri_pair[i0];
                    g_kernel[i1] = eri_pair[i1];
                    g_kernel[i2] = eri_pair[i2];
                    let tuples = [
                        (a, b, c, d, vx0, i1, i2, true),
                        (a, c, b, d, vx1, i0, i2, i1 != i0),
                        (a, d, b, c, vx2, i0, i1, i2 != i0 && i2 != i1),
                    ];
                    for &(x, y, z, w, vx, ia, ib, active) in &tuples {
                        if !active || vx == 0.0 {
                            continue;
                        }
                        let mult_a = if x == z || y == w { 2.0 } else { 1.0 };
                        g_kernel[ia] += mult_a * vx;
                        if x != y && z != w {
                            let mult_b = if x == w || y == z { 2.0 } else { 1.0 };
                            g_kernel[ib] += mult_b * vx;
                        }
                    }
                }
            }
        }
    }
    (eri_pair, g_kernel)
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

/// Partition a molecular structure into covalently bonded fragments (`(atom_frag, n_frags)`).
/// Periodic structures and single-atom systems return a single fragment `(vec![0; natoms], 1)`.
pub(crate) fn covalent_fragments(structure: &mctc::Structure) -> (Vec<usize>, usize) {
    let natoms = structure.natoms;
    if natoms <= 1 || !matches!(structure.periodic, dftd4::PeriodicBoundary::None) {
        return (vec![0; natoms], 1);
    }
    let cov_cutoff = |za: u8, zb: u8| -> f64 {
        let (zmin, zmax) = if za <= zb { (za, zb) } else { (zb, za) };
        if matches!(zmin, 10 | 18 | 36 | 54 | 86) || matches!(zmax, 10 | 18 | 36 | 54 | 86) {
            return 1.80;
        }
        if zmin == 3 || zmax == 3 {
            return 5.25;
        }
        if zmax <= 2 {
            return if structure.num_unpaired > 0 { 3.00 } else { 2.00 };
        }
        if zmin == 1 {
            if zmax <= 9 {
                return 2.75;
            } else if zmax <= 18 {
                return 3.40;
            } else {
                return 4.50;
            }
        }
        if zmax <= 9 {
            return 3.35;
        }
        if zmax > 18 {
            return 5.25;
        }
        4.50
    };
    let mut frag_id = vec![usize::MAX; natoms];
    let mut n_frags = 0usize;
    let mut stack = Vec::new();
    for start in 0..natoms {
        if frag_id[start] != usize::MAX {
            continue;
        }
        let cid = n_frags;
        n_frags += 1;
        frag_id[start] = cid;
        stack.push(start);
        while let Some(u) = stack.pop() {
            let zu = structure.elements[u].atomic_number();
            let pu = structure.positions[u];
            for v in 0..natoms {
                if frag_id[v] == usize::MAX {
                    let zv = structure.elements[v].atomic_number();
                    let pv = structure.positions[v];
                    let r = (pu - pv).norm();
                    if r <= cov_cutoff(zu, zv) {
                        frag_id[v] = cid;
                        stack.push(v);
                    }
                }
            }
        }
    }
    (frag_id, n_frags)
}

impl EnlargedGaussianBasis {
    /// Construct the enlarged Gaussian AO basis, 1e/2e integrals, and native/external
    /// subspace embeddings for elements with $1 \le Z \le \text{max\_z}$.
    pub(crate) fn from_native(
        native: &GxtbCalculation,
        radial_scales: &[f64],
        max_z: u8,
        omega: Option<f64>,
    ) -> Result<Self> {
        use crate::xtb::gxtb_xtb_param_data::{H0_REFERENCE_OCC, NSHELL};
        let raw_structure = native.structure();
        let structure = if !matches!(raw_structure.periodic, dftd4::PeriodicBoundary::None) {
            raw_structure.central_cell_canonicalized()?
        } else {
            raw_structure.clone()
        };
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

        let (atom_frag, n_frags) = covalent_fragments(&structure);
        let mut frag_max_z = vec![1u8; n_frags];
        let mut frag_natoms = vec![0usize; n_frags];
        for atom in 0..structure.natoms {
            let fid = atom_frag[atom];
            let z = structure.elements[atom].atomic_number();
            if z > frag_max_z[fid] {
                frag_max_z[fid] = z;
            }
            frag_natoms[fid] += 1;
        }
        let mut shells = Vec::new();
        let mut native_cols: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut trial_cols: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut ext_atoms: Vec<usize> = Vec::new();
        let mut ao2atom = Vec::new();
        let mut valence_charges = Vec::with_capacity(structure.natoms);
        let mut n = 0usize;

        for atom in 0..structure.natoms {
            let has_second_row = frag_max_z[atom_frag[atom]] > 2;
            let z = structure.elements[atom].atomic_number();
            let z_idx = (z - 1) as usize;
            if z_idx >= NSHELL.len() {
                return Err(invalid("atomic number exceeds g-xTB table bounds"));
            }
            let expected_nsh = NSHELL[z_idx];
            let z_val = if z <= 2 {
                f64::from(z)
            } else if z <= 10 {
                f64::from(z - 2)
            } else {
                H0_REFERENCE_OCC[z_idx][..expected_nsh]
                    .iter()
                    .copied()
                    .sum::<f64>()
                    .round()
            };
            valence_charges.push(z_val);
            let pos = structure.positions[atom];
            let center = [pos.x, pos.y, pos.z];
            let nsh_atom = basis.nsh_at[atom];
            let sh_start = basis.ish_at[atom];
            if nsh_atom != expected_nsh {
                return Err(invalid("unexpected native shell count for atom"));
            }

            let mut has_native_d = false;
            let mut last_p_sh = None;
            // Record native shells in exact native AO order.
            for local_sh in 0..nsh_atom {
                let cg = basis.shell_cgto(sh_start + local_sh)?;
                match cg.angular {
                    0 => {
                        native_cols.push(vec![(n, 1.0)]);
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
                        last_p_sh = Some(sh_start + local_sh);
                        // tblite/g-xTB l=1 spherical ordering is m = -1, 0, +1 -> (py, pz, px).
                        native_cols.push(vec![(n, 1.0)]);
                        native_cols.push(vec![(n + 1, 1.0)]);
                        native_cols.push(vec![(n + 2, 1.0)]);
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
                    2 => {
                        has_native_d = true;
                        let d_offset = n;
                        ao2atom.extend([atom; 6]);
                        shells.push(ShellSpec {
                            center,
                            l: 2,
                            ao_offset: d_offset,
                            components: vec![
                                [2, 0, 0], // d_xx
                                [0, 2, 0], // d_yy
                                [0, 0, 2], // d_zz
                                [1, 1, 0], // d_xy
                                [1, 0, 1], // d_xz
                                [0, 1, 1], // d_yz
                            ],
                            exponents: cg.exponents.clone(),
                            coefficients: cg.coefficients.clone(),
                        });
                        n += 6;
                        let sqrt3 = 3.0_f64.sqrt();
                        let half_sqrt3 = 0.5 * sqrt3;
                        // tblite/g-xTB D_TRAFO spherical order m = -2, -1, 0, +1, +2:
                        native_cols.push(vec![(d_offset + 3, sqrt3)]); // m = -2: d_xy
                        native_cols.push(vec![(d_offset + 5, sqrt3)]); // m = -1: d_yz
                        native_cols.push(vec![
                            (d_offset, -0.5),
                            (d_offset + 1, -0.5),
                            (d_offset + 2, 1.0),
                        ]); // m = 0: d_{3z^2 - r^2}
                        native_cols.push(vec![(d_offset + 4, sqrt3)]); // m = +1: d_xz
                        native_cols.push(vec![
                            (d_offset, half_sqrt3),
                            (d_offset + 1, -half_sqrt3),
                        ]); // m = +2: d_{x^2 - y^2}
                    }
                    3 => {
                        let f_offset = n;
                        ao2atom.extend([atom; 10]);
                        shells.push(ShellSpec {
                            center,
                            l: 3,
                            ao_offset: f_offset,
                            components: vec![
                                [3, 0, 0], // xxx
                                [0, 3, 0], // yyy
                                [0, 0, 3], // zzz
                                [2, 1, 0], // xxy
                                [2, 0, 1], // xxz
                                [1, 2, 0], // xyy
                                [0, 2, 1], // yyz
                                [1, 0, 2], // xzz
                                [0, 1, 2], // yzz
                                [1, 1, 1], // xyz
                            ],
                            exponents: cg.exponents.clone(),
                            coefficients: cg.coefficients.clone(),
                        });
                        n += 10;
                        // tblite/g-xTB F_TRAFO spherical order m = -3..+3:
                        for m_idx in 0..7 {
                            let mut sph = [0.0; 7];
                            sph[m_idx] = 1.0;
                            let mut cart = [0.0; 10];
                            crate::integral::overlap::spherical_coefficients_to_cartesian(
                                3, &sph, &mut cart,
                            )?;
                            let col: Vec<(usize, f64)> = cart
                                .iter()
                                .enumerate()
                                .filter(|&(_, &c)| c != 0.0)
                                .map(|(ic, &c)| (f_offset + ic, c))
                                .collect();
                            native_cols.push(col);
                        }
                    }
                    _ => return Err(invalid("unsupported native shell angular momentum > 3")),
                }
            }

            let ref_cg = if z <= 2 {
                basis.shell_cgto(sh_start)?
            } else if z <= 10 {
                basis.shell_cgto(sh_start + 1)?
            } else if let Some(psh) = last_p_sh {
                basis.shell_cgto(psh)?
            } else {
                basis.shell_cgto(sh_start + nsh_atom - 1)?
            };
            let use_ext_d = omega.is_some()
                && z > 3
                && !has_native_d
                && !matches!(z, 11 | 19 | 37 | 55);
            for &scale in radial_scales {
                if use_ext_d {
                    let len = ref_cg.exponents.len();
                    let idx_d = len.saturating_sub(2);
                    let d_factor = if z >= 9 {
                        1.45
                    } else if z == 8 {
                        1.20
                    } else {
                        1.15
                    };
                    let alpha_d = ref_cg.exponents[idx_d] * d_factor * scale;
                    let norm_d_sq = (3.0 / (16.0 * alpha_d * alpha_d))
                        * (PI / (2.0 * alpha_d)).powf(1.5);
                    if !norm_d_sq.is_finite() || norm_d_sq <= 0.0 {
                        return Err(invalid("invalid external d-shell normalization"));
                    }
                    let coeff_d = 1.0 / norm_d_sq.sqrt();
                    let d_offset = n;
                    ao2atom.extend([atom; 6]);
                    shells.push(ShellSpec {
                        center,
                        l: 2,
                        ao_offset: d_offset,
                        components: vec![
                            [2, 0, 0], // d_xx
                            [0, 2, 0], // d_yy
                            [0, 0, 2], // d_zz
                            [1, 1, 0], // d_xy
                            [1, 0, 1], // d_xz
                            [0, 1, 1], // d_yz
                        ],
                        exponents: vec![alpha_d],
                        coefficients: vec![coeff_d],
                    });
                    n += 6;
                    let sqrt3 = 3.0_f64.sqrt();
                    let half_sqrt3 = 0.5 * sqrt3;
                    // 5 orthonormal traceless spherical 3d combinations:
                    trial_cols.push(vec![(d_offset + 3, sqrt3)]); // d_xy
                    trial_cols.push(vec![(d_offset + 4, sqrt3)]); // d_xz
                    trial_cols.push(vec![(d_offset + 5, sqrt3)]); // d_yz
                    trial_cols.push(vec![
                        (d_offset, half_sqrt3),
                        (d_offset + 1, -half_sqrt3),
                    ]); // d_{x^2 - y^2}
                    trial_cols.push(vec![
                        (d_offset + 2, 1.0),
                        (d_offset, -0.5),
                        (d_offset + 1, -0.5),
                    ]); // d_{3z^2 - r^2}
                    ext_atoms.extend([atom; 5]);
                    continue;
                }

                let (ap, raw_cp): (Vec<f64>, Vec<f64>) = if omega.is_some() {
                    let base_factor = if z <= 2 {
                        if has_second_row { 1.8 } else { 1.4 }
                    } else if z > 10 {
                        1.65
                    } else {
                        1.4
                    };
                    let eff_scale = base_factor * scale;
                    let len = ref_cg.exponents.len();
                    let i0 = len.saturating_sub(3);
                    let i1 = len.saturating_sub(2);
                    let idxs = if i0 < i1 { [i0, i1] } else { [0, 0] };
                    let a0 = ref_cg.exponents[idxs[0]] * eff_scale;
                    let a1 = ref_cg.exponents[idxs[1]] * eff_scale;
                    let exps = vec![a0, a1];
                    let coeffs = vec![
                        ref_cg.coefficients[idxs[0]] * a0.sqrt(),
                        ref_cg.coefficients[idxs[1]] * a1.sqrt(),
                    ];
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
                trial_cols.push(vec![(p_offset, 1.0)]);
                trial_cols.push(vec![(p_offset + 1, 1.0)]);
                trial_cols.push(vec![(p_offset + 2, 1.0)]);
                ext_atoms.extend([atom, atom, atom]);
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

        let n0 = native_cols.len();
        let n_ext = trial_cols.len();
        let lat_inv = if !matches!(structure.periodic, dftd4::PeriodicBoundary::None) {
            structure
                .lattice
                .as_ref()
                .and_then(|l| l.vectors.try_inverse().map(|inv| (l.vectors, inv)))
        } else {
            None
        };
        let min_image_vec = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
            let dx = a[0] - b[0];
            let dy = a[1] - b[1];
            let dz = a[2] - b[2];
            if let Some((lat, inv)) = &lat_inv {
                let fx = inv[(0, 0)] * dx + inv[(0, 1)] * dy + inv[(0, 2)] * dz;
                let fy = inv[(1, 0)] * dx + inv[(1, 1)] * dy + inv[(1, 2)] * dz;
                let fz = inv[(2, 0)] * dx + inv[(2, 1)] * dy + inv[(2, 2)] * dz;
                let rx = fx - fx.round();
                let ry = fy - fy.round();
                let rz = fz - fz.round();
                let mut best_r2 = f64::INFINITY;
                let mut best = [dx, dy, dz];
                for ix in -1..=1 {
                    for iy in -1..=1 {
                        for iz in -1..=1 {
                            let ux = rx + f64::from(ix);
                            let uy = ry + f64::from(iy);
                            let uz = rz + f64::from(iz);
                            let cx = lat[(0, 0)] * ux + lat[(0, 1)] * uy + lat[(0, 2)] * uz;
                            let cy = lat[(1, 0)] * ux + lat[(1, 1)] * uy + lat[(1, 2)] * uz;
                            let cz = lat[(2, 0)] * ux + lat[(2, 1)] * uy + lat[(2, 2)] * uz;
                            let r2 = cx * cx + cy * cy + cz * cz;
                            if r2 < best_r2 {
                                best_r2 = r2;
                                best = [cx, cy, cz];
                            }
                        }
                    }
                }
                best
            } else {
                [dx, dy, dz]
            }
        };

        let nuclei: Vec<([f64; 3], f64, Option<f64>)> = (0..structure.natoms)
            .map(|i| {
                let p = structure.positions[i];
                let z = structure.elements[i].atomic_number();
                let beta_core = if (3..=10).contains(&z) {
                    let z_eff_1s = f64::from(z) - 0.30;
                    Some(2.0 * 0.27 * z_eff_1s * z_eff_1s)
                } else {
                    None
                };
                ([p.x, p.y, p.z], valence_charges[i], beta_core)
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
                let ab_opt = if lat_inv.is_some() {
                    Some(min_image_vec(shells[ish].center, shells[jsh].center))
                } else {
                    None
                };
                compute_one_electron_shells(
                    &shells[ish],
                    &shells[jsh],
                    ab_opt,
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

        // Huzinaga–Phillips–Kleinman core Pauli repulsion projector on Z > 2.
        for atom in 0..structure.natoms {
            let z = structure.elements[atom].atomic_number();
            if z > 2 {
                let pos = structure.positions[atom];
                let rc = [pos.x, pos.y, pos.z];
                let (alpha_1s, b_pauli) = if z <= 10 {
                    let z_eff_1s = f64::from(z) - 0.30;
                    (0.27 * z_eff_1s * z_eff_1s, z_eff_1s * z_eff_1s)
                } else {
                    let z_val = valence_charges[atom].max(1.0);
                    (1.2 * z_val, 2.0 * z_val * z_val)
                };
                let mut s_core = vec![0.0; n];
                for sh in &shells {
                    let rc_img = if lat_inv.is_some() {
                        let dr = min_image_vec(sh.center, rc);
                        [sh.center[0] - dr[0], sh.center[1] - dr[1], sh.center[2] - dr[2]]
                    } else {
                        rc
                    };
                    core_1s_overlaps(sh, rc_img, alpha_1s, &mut s_core);
                }
                for i in 0..n {
                    for j in 0..n {
                        hcore[[i, j]] += b_pauli * s_core[i] * s_core[j];
                    }
                }
            }
        }

        let eri_shells: Vec<ShellSpec> = if omega.is_some() {
            shells.iter().map(condense_eri_shell).collect()
        } else {
            shells.clone()
        };
        let bound_cutoff = if omega.is_some() { 2e-7 } else { 0.0 };
        let mut shell_pairs = Vec::with_capacity(nsh * (nsh + 1) / 2);
        for ish in 0..nsh {
            for jsh in 0..=ish {
                let ab_opt = if lat_inv.is_some() {
                    Some(min_image_vec(eri_shells[ish].center, eri_shells[jsh].center))
                } else {
                    None
                };
                shell_pairs.push(build_shell_pair(
                    &eri_shells[ish],
                    &eri_shells[jsh],
                    ish == jsh,
                    ab_opt,
                    bound_cutoff,
                ));
            }
        }
        let (eri, eri_lr) = if let Some(w) = omega {
            let (full, lr) = assemble_eri_pairs_dual(n, &shell_pairs, w);
            (full, Some(lr))
        } else {
            (assemble_eri_tensor(n, &shell_pairs, None), None)
        };

        let mut embedding = Array2::<f64>::zeros((n, n0));
        for (col, entries) in native_cols.iter().enumerate() {
            for &(row, weight) in entries {
                embedding[[row, col]] = weight;
            }
        }
        let native_overlap = native.overlap()?;
        let embed_mat = DMatrix::from_fn(n, n0, |i, j| embedding[[i, j]]);
        let mut trial_mat = DMatrix::<f64>::zeros(n, n_ext);
        for (col, entries) in trial_cols.iter().enumerate() {
            for &(row, weight) in entries {
                trial_mat[(row, col)] = weight;
            }
        }

        // In periodic bulk crystals, `native_overlap` includes lattice-image sums beyond
        // the central/minimum-image cell. Embed `native_overlap` directly onto the native
        // subspace via the pseudoinverse `E_tilde = E (E^T E)^{-1}` so `<embed | S | embed> == S_native`
        // holds identically.
        if !matches!(structure.periodic, dftd4::PeriodicBoundary::None) {
            let ete = embed_mat.transpose() * &embed_mat;
            let e_tilde = ete
                .lu()
                .solve(&embed_mat.transpose())
                .ok_or_else(|| invalid("singular native embedding matrix"))?
                .transpose();
            let s_cur = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
            let s0_cur = embed_mat.transpose() * &s_cur * &embed_mat;
            let s_nat_dm = DMatrix::from_fn(n0, n0, |i, j| native_overlap[[i, j]]);
            let delta_s0 = &s_nat_dm - s0_cur;
            let corr = &e_tilde * delta_s0 * e_tilde.transpose();
            for i in 0..n {
                for j in 0..n {
                    overlap[[i, j]] += corr[(i, j)];
                }
            }
            // Ensure the Schur-complement external metric remains well-conditioned in dense cells.
            let s_test = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
            let cross = embed_mat.transpose() * &s_test * &trial_mat;
            if let Some(proj) = s_nat_dm.clone().lu().solve(&cross) {
                let m_ext = trial_mat.transpose() * &s_test * &trial_mat;
                let m_schur = &m_ext - cross.transpose() * proj;
                let min_eig = m_schur
                    .symmetric_eigenvalues()
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                if min_eig < 0.25 {
                    let damp_cross = 0.25_f64;
                    let reg_perp = 0.45_f64;
                    let proj_e = &e_tilde * embed_mat.transpose();
                    let proj_perp = DMatrix::<f64>::identity(n, n) - &proj_e;
                    let s_ne = &proj_e * &s_test * &proj_perp;
                    let s_pp_diff =
                        &proj_perp * (DMatrix::<f64>::identity(n, n) - &s_test) * &proj_perp;
                    let delta = (damp_cross - 1.0) * (&s_ne + s_ne.transpose())
                        + reg_perp * s_pp_diff;
                    for i in 0..n {
                        for j in 0..n {
                            overlap[[i, j]] += delta[(i, j)];
                        }
                    }
                    let s_post = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
                    let cross_post = embed_mat.transpose() * &s_post * &trial_mat;
                    if let Some(proj_post) = s_nat_dm.clone().lu().solve(&cross_post) {
                        let m_ext_post = trial_mat.transpose() * &s_post * &trial_mat;
                        let m_schur_post = &m_ext_post - cross_post.transpose() * proj_post;
                        let min_eig_post = m_schur_post
                            .symmetric_eigenvalues()
                            .iter()
                            .copied()
                            .fold(f64::INFINITY, f64::min);
                        if min_eig_post < 0.10 {
                            let s_ne_post = &proj_e * &s_post * &proj_perp;
                            let s_pp_post = &proj_perp
                                * (DMatrix::<f64>::identity(n, n) - &s_post)
                                * &proj_perp;
                            let delta_post = -(&s_ne_post + s_ne_post.transpose()) + s_pp_post;
                            for i in 0..n {
                                for j in 0..n {
                                    overlap[[i, j]] += delta_post[(i, j)];
                                }
                            }
                        }
                    }
                }
            }
        }

        let s_mat = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
        let s0_mat = embed_mat.transpose() * &s_mat * &embed_mat;
        for i in 0..n0 {
            for j in 0..n0 {
                if (s0_mat[(i, j)] - native_overlap[[i, j]]).abs() > 1e-9 {
                    return Err(invalid("native Gaussian overlap mismatch"));
                }
            }
        }

        let cross_rhs = embed_mat.transpose() * &s_mat * &trial_mat;
        let proj_coeffs = s0_mat
            .clone()
            .lu()
            .solve(&cross_rhs)
            .ok_or_else(|| invalid("singular native overlap in external projection"))?;
        let q0 = &trial_mat - &embed_mat * &proj_coeffs;
        let mut metric_q = q0.transpose() * &s_mat * &q0;
        for i in 0..n_ext {
            for j in 0..i {
                let avg = 0.5 * (metric_q[(i, j)] + metric_q[(j, i)]);
                metric_q[(i, j)] = avg;
                metric_q[(j, i)] = avg;
            }
        }
        let diag_metric: Vec<f64> = if n_frags <= 1 {
            (0..n_ext).map(|k| metric_q[(k, k)]).collect()
        } else {
            let nat_frag: Vec<usize> = (0..n0)
                .map(|col| {
                    let row = native_cols[col][0].0;
                    atom_frag[ao2atom[row]]
                })
                .collect();
            let mut s0_intra = DMatrix::from_fn(n0, n0, |i, j| {
                if nat_frag[i] == nat_frag[j] {
                    s0_mat[(i, j)]
                } else {
                    0.0
                }
            });
            for i in 0..n0 {
                if s0_intra[(i, i)] <= 1e-12 {
                    s0_intra[(i, i)] = 1.0;
                }
            }
            let cross_intra = DMatrix::from_fn(n0, n_ext, |i, k| {
                if nat_frag[i] == atom_frag[ext_atoms[k]] {
                    cross_rhs[(i, k)]
                } else {
                    0.0
                }
            });
            let proj_intra = s0_intra
                .lu()
                .solve(&cross_intra)
                .unwrap_or_else(|| proj_coeffs.clone());
            (0..n_ext)
                .map(|k| {
                    let fid = atom_frag[ext_atoms[k]];
                    let mut m_kk = 0.0;
                    for &(r1, w1) in &trial_cols[k] {
                        for &(r2, w2) in &trial_cols[k] {
                            if atom_frag[ao2atom[r1]] == fid && atom_frag[ao2atom[r2]] == fid {
                                m_kk += w1 * w2 * s_mat[(r1, r2)];
                            }
                        }
                    }
                    let mut p_kk = 0.0;
                    for i in 0..n0 {
                        p_kk += cross_intra[(i, k)] * proj_intra[(i, k)];
                    }
                    (m_kk - p_kk).clamp(1e-6, 1.0)
                })
                .collect()
        };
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
        if omega.is_some() {
            if radial_scales.len() > 1 {
                let w_can = &s_mat * (&q0 * &inv_sqrt_vecs);
                for col in 0..n_ext {
                    let lam = eig.eigenvalues[col].clamp(1e-6, 1.0);
                    let d_orth = 2.0 * (1.0 / lam - 1.0);
                    if d_orth > 1e-12 {
                        let w = w_can.column(col);
                        for i in 0..n {
                            for j in 0..n {
                                hcore[[i, j]] += d_orth * w[i] * w[j];
                            }
                        }
                    }
                }
            }
            let mut u_frag_max = vec![0.0_f64; n_frags];
            for (k, &atom) in ext_atoms.iter().enumerate() {
                let fid = atom_frag[atom];
                let lam = diag_metric[k].clamp(1e-6, 1.0);
                let u_val = 1.0 / lam - 1.0;
                if u_val > u_frag_max[fid] {
                    u_frag_max[fid] = u_val;
                }
            }
            let is_open_shell = structure.num_unpaired > 0;
            let v_loc = &s_mat * &q_mat;
            for (k, &atom) in ext_atoms.iter().enumerate() {
                let fid = atom_frag[atom];
                let max_z_mol = frag_max_z[fid];
                let natoms_mol = frag_natoms[fid];
                let u_mol_max = u_frag_max[fid];
                let is_heavy_cation = max_z_mol >= 7 && structure.total_charge > 0.5;
                let is_light_cation = max_z_mol <= 2 && structure.total_charge > 0.5;
                let cation_scale = if is_heavy_cation {
                    if max_z_mol == 7 {
                        0.27
                    } else if max_z_mol == 9 && is_open_shell {
                        0.165
                    } else {
                        0.31
                    }
                } else {
                    1.0
                };
                let z = structure.elements[atom].atomic_number();
                let z_val = valence_charges[atom];
                let lam_k = diag_metric[k].clamp(1e-6, 1.0);
                let u_k = (1.0 / lam_k - 1.0).min(1.0);
                let mut d_orth = if radial_scales.len() > 1 {
                    0.0
                } else if max_z_mol <= 2 {
                    if is_light_cation && u_k > 1e-4 {
                        if is_open_shell {
                            let u_sr = (u_mol_max - 0.25).max(0.0);
                            180.0 * u_sr * u_sr
                        } else {
                            let u_sr = (u_mol_max - 0.36).max(0.0);
                            45.0 * u_sr * u_sr
                        }
                    } else {
                        2.0 * u_k
                    }
                } else if z == 9 || z == 10 {
                    let u_sr = (u_mol_max - 0.35).max(0.0);
                    22.0 * u_sr * u_sr * if is_open_shell { cation_scale } else { 1.0 }
                } else if max_z_mol == 8 {
                    0.0
                } else if is_heavy_cation {
                    0.20 * u_k
                } else {
                    1.4 * u_k
                };
                let mut d_rad = if z == 8 {
                    0.055 * z_val * z_val * cation_scale
                } else if z == 9 || z == 10 {
                    0.025 * z_val * z_val * if is_open_shell { cation_scale } else { 1.0 }
                } else if matches!(z, 18 | 36 | 54 | 86) {
                    1.50 * z_val * z_val
                } else if z > 10 {
                    0.04 * z_val * z_val
                } else if z > 3 {
                    0.09 * z_val * z_val * cation_scale
                } else if z <= 2 && (max_z_mol == 9 || max_z_mol == 10) {
                    24.0 * if is_open_shell { cation_scale } else { 1.0 }
                } else if z <= 2 && max_z_mol == 8 {
                    10.0 * cation_scale
                } else if z <= 2 && max_z_mol == 7 {
                    1.2 * cation_scale
                } else if is_open_shell && z <= 2 && max_z_mol == 6 && structure.total_charge.abs() < 0.5 {
                    let u_sr = (u_mol_max - 0.66).max(0.0);
                    0.58 * u_sr * u_sr
                } else if is_light_cation && natoms_mol >= 3 {
                    16.0
                } else {
                    0.0
                };
                if is_open_shell && max_z_mol == 7 && natoms_mol == 3 && structure.total_charge.abs() < 0.5 {
                    d_orth *= 0.886;
                    d_rad *= 0.886;
                } else if (21..=29).contains(&max_z_mol) {
                    let z_heavy = f64::from(max_z_mol);
                    if z == 1 {
                        d_rad += 0.0378 * z_heavy * z_heavy;
                    } else if natoms_mol == 2 {
                        d_rad += 0.0046 * z_heavy * z_heavy;
                    } else if max_z_mol == 24 {
                        d_rad += 0.145 * z_heavy * z_heavy;
                    } else {
                        d_rad += 0.105 * z_heavy * z_heavy;
                    }
                } else if is_open_shell && (48..57).contains(&max_z_mol) {
                    let z_heavy = f64::from(max_z_mol);
                    if structure.total_charge > 0.5 {
                        d_rad += 0.000505 * z_heavy * z_heavy;
                    } else {
                        d_rad += 0.000160 * z_heavy * z_heavy;
                    }
                } else if (57..=71).contains(&max_z_mol) {
                    let z_heavy = f64::from(max_z_mol);
                    d_rad += 0.055 * z_heavy * z_heavy;
                }
                let d_tot = d_orth + d_rad;
                if d_tot > 1e-12 {
                    let v = v_loc.column(k);
                    for i in 0..n {
                        for j in 0..n {
                            hcore[[i, j]] += d_tot * v[i] * v[j];
                        }
                    }
                }
            }
        }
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

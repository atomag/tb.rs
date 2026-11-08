//! Analytic nuclear derivatives of the wgxtb core-energy integrals at a fixed electronic state.
//!
//! Everything here is deterministic `f64` McMurchie-Davidson (Helgaker, Jorgensen, Olsen,
//! Ch. 9): no pair screening, no primitive cutoffs, no finite differences. Finite differences
//! appear only in the test module as oracles.
//!
//! Derivative rule used throughout: for a Cartesian Gaussian `x_A^i exp(-a r_A^2)`,
//! `d/dA_x = 2 a (i+1) - i (i-1)`, i.e. the derivative integral is a signed combination of
//! integrals with the angular momentum of the differentiated function shifted by one. The
//! shift is applied to the 1D Hermite expansion coefficients `E_t^{ij}`, so one Hermite
//! Coulomb tensor `R_tuv` serves the integral and all of its derivatives. Translational
//! invariance supplies the third center, `dA + dB + dC = 0`.
//!
//! Fixed-state means: AO density matrices (or generalized densities) are held constant and
//! shell exponents/contractions are frozen; only shell centers move. The q-vSZP parameter
//! chain, the S^{-1/2} frame and the grid terms are separate contractions.
//!
//! The energy differentiated here is the one the model actually evaluates: RI-J plus
//! range-separated RI-K on condensed ERI shells with the two-stage whitened auxiliary metric
//! (see `RiOperator::build`), not the 4-center ERIs.

use super::gaussian_integrals::{
    RiAtomWhitenBlock, RiAuxLayout, RiWhitenParts, ShellSpec, boys_all, build_ri_aux_layout,
    covalent_fragments, eri_heavy_atoms, ri_eri_shells, whiten_ri_parts,
};
use crate::error::Result;
use crate::xtb::gxtb::{
    Model,
    model::{ChargeEquilibrationInput, RuntimeCache, D4S_REV_CN_CUTOFF, gxtb_lattice_translations},
};
use crate::xtb::gxtb_xtb_param_data::{H0_REFERENCE_OCC, NSHELL};
use crate::xtb::qvszp::{
    gxtb_qvszp_effective_charge_parameters, qvszp_coordination_covalent_radius,
    qvszp_coordination_numbers_with_derivatives, qvszp_descriptor_derivative_cgtos,
    qvszp_effective_charge, qvszp_effective_charge_derivatives,
};
use mctc::Structure;
use nalgebra::DMatrix;
use ndarray::Array2;
use std::f64::consts::PI;

#[derive(Clone, Copy)]
struct MinimumImage {
    lattice: Option<(nalgebra::Matrix3<f64>, nalgebra::Matrix3<f64>)>,
}

impl MinimumImage {
    fn new(structure: &Structure) -> Self {
        let lattice = if structure.periodic == mctc::io::PeriodicBoundary::None {
            None
        } else {
            structure.lattice.as_ref()
                .and_then(|lat| lat.vectors.try_inverse().map(|inv| (lat.vectors, inv)))
        };
        Self { lattice }
    }

    // Preserve the same image and tie rule as EnlargedGaussianBasis and RiOperator.
    // The image is locally constant, so d(a-b-Ln)/d(a,b) = (+I,-I).
    fn displacement(&self, a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        let delta = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let Some((lat, inv)) = &self.lattice else { return delta };
        let f = inv * nalgebra::Vector3::from(delta);
        let r = [f[0] - f[0].round(), f[1] - f[1].round(), f[2] - f[2].round()];
        let mut best = delta;
        let mut best_r2 = delta.iter().map(|v| v * v).sum::<f64>() * (1.0 - 1e-3);
        for ix in -1..=1 {
            for iy in -1..=1 {
                for iz in -1..=1 {
                    let u = [r[0] + f64::from(ix), r[1] + f64::from(iy), r[2] + f64::from(iz)];
                    let c = [
                        lat[(0, 0)] * u[0] + lat[(0, 1)] * u[1] + lat[(0, 2)] * u[2],
                        lat[(1, 0)] * u[0] + lat[(1, 1)] * u[1] + lat[(1, 2)] * u[2],
                        lat[(2, 0)] * u[0] + lat[(2, 1)] * u[1] + lat[(2, 2)] * u[2],
                    ];
                    let r2: f64 = c.iter().map(|v| v * v).sum();
                    if r2 < best_r2 {
                        best = c;
                        best_r2 = r2 * (1.0 - 1e-12);
                    }
                }
            }
        }
        best
    }
}

/// Reverse the periodic native-overlap embedding and the exact active
/// regularization branch in EnlargedGaussianBasis::one_electron_from_basis.
/// The second weight contracts the native lattice-summed overlap; the first
/// contracts the raw minimum-image enlarged overlap. Lattice vectors are fixed.
pub(crate) fn periodic_overlap_pullback(
    structure: &Structure,
    shells: &[ShellSpec],
    embed: &Array2<f64>,
    trial: &Array2<f64>,
    native_overlap: &Array2<f64>,
    w_s: &Array2<f64>,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let n = w_s.nrows();
    let n0 = embed.ncols();
    if structure.periodic == mctc::io::PeriodicBoundary::None {
        return Ok((w_s.clone(), Array2::zeros((n0, n0))));
    }
    let images = MinimumImage::new(structure);
    let mut raw_s = DMatrix::<f64>::zeros(n, n);
    for (ish, sa) in shells.iter().enumerate() {
        for sb in &shells[..=ish] {
            let bra = bra_prims(sa, sb, images.displacement(sa.center, sb.center));
            for (ia, &[ax, ay, az]) in sa.components.iter().enumerate() {
                for (ib, &[bx, by, bz]) in sb.components.iter().enumerate() {
                    let v = bra.iter().map(|p| p.k * (PI / p.p).powf(1.5)
                        * p.e[0].get(ax, bx, 0) * p.e[1].get(ay, by, 0)
                        * p.e[2].get(az, bz, 0)).sum();
                    let (mu, nu) = (sa.ao_offset + ia, sb.ao_offset + ib);
                    raw_s[(mu, nu)] = v;
                    raw_s[(nu, mu)] = v;
                }
            }
        }
    }
    let e = DMatrix::from_fn(n, n0, |i, j| embed[[i, j]]);
    let t = DMatrix::from_fn(n, trial.ncols(), |i, j| trial[[i, j]]);
    let s_native = DMatrix::from_fn(n0, n0, |i, j| native_overlap[[i, j]]);
    let e_tilde = (e.transpose() * &e).lu().solve(&e.transpose())
        .ok_or_else(|| crate::error::Error::InvalidInput("singular native embedding in periodic pullback".into()))?
        .transpose();
    let p_raw = &e * e_tilde.transpose();
    let p = DMatrix::from_fn(n, n, |i, j| 0.5 * (p_raw[(i, j)] + p_raw[(j, i)]));
    let q = DMatrix::<f64>::identity(n, n) - &p;
    let s0_raw = e.transpose() * &raw_s * &e;
    let s1 = &raw_s + &e_tilde * (&s_native - s0_raw) * e_tilde.transpose();
    let min_schur = |s: &DMatrix<f64>| -> Result<f64> {
        let cross = e.transpose() * s * &t;
        let proj = s_native.clone().lu().solve(&cross)
            .ok_or_else(|| crate::error::Error::InvalidInput("singular native overlap in periodic pullback".into()))?;
        Ok((t.transpose() * s * &t - cross.transpose() * proj)
            .symmetric_eigenvalues().iter().copied().fold(f64::INFINITY, f64::min))
    };
    let mut w = DMatrix::from_fn(n, n, |i, j| 0.5 * (w_s[[i, j]] + w_s[[j, i]]));
    if min_schur(&s1)? < 0.25 {
        let s_ne = &p * &s1 * &q;
        let s_pp = &q * (DMatrix::<f64>::identity(n, n) - &s1) * &q;
        let s2 = &s1 - 0.75 * (&s_ne + s_ne.transpose()) + 0.45 * s_pp;
        if min_schur(&s2)? < 0.10 {
            w = &p * w * &p;
        } else {
            let pwq = &p * &w * &q;
            w = &p * &w * &p + 0.25 * (&pwq + pwq.transpose()) + 0.55 * (&q * &w * &q);
        }
    }
    let w_native = e_tilde.transpose() * &w * &e_tilde;
    let w_raw = &w - &p * &w * &p;
    Ok((
        Array2::from_shape_fn((n, n), |(i, j)| 0.5 * (w_raw[(i, j)] + w_raw[(j, i)])),
        Array2::from_shape_fn((n0, n0), |(i, j)| 0.5 * (w_native[(i, j)] + w_native[(j, i)])),
    ))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum CoulombOp {
    /// `1/r`
    Full,
    /// `erf(omega r)/r`
    Erf(f64),
}

// ---------------------------------------------------------------------------------------
// Hermite machinery
// ---------------------------------------------------------------------------------------

/// 1D Hermite expansion `E_t^{i,j}` for `i <= imax`, `j <= jmax`, `t <= imax + jmax`.
#[derive(Clone, Debug)]
pub(crate) struct ETab {
    jn: usize,
    tn: usize,
    v: Vec<f64>,
}

impl ETab {
    #[inline(always)]
    pub(crate) fn get(&self, i: usize, j: usize, t: usize) -> f64 {
        self.v[(i * self.jn + j) * self.tn + t]
    }
}

pub(crate) fn hermite_e(imax: usize, jmax: usize, p: f64, pa: f64, pb: f64) -> ETab {
    let jn = jmax + 1;
    let tn = imax + jmax + 2;
    let mut v = vec![0.0; (imax + 1) * jn * tn];
    let idx = |i: usize, j: usize, t: usize| (i * jn + j) * tn + t;
    let inv_2p = 0.5 / p;
    v[idx(0, 0, 0)] = 1.0;
    for j in 0..jmax {
        for t in 0..=j + 1 {
            let lo = if t > 0 { inv_2p * v[idx(0, j, t - 1)] } else { 0.0 };
            let mid = pb * v[idx(0, j, t)];
            let hi = (t + 1) as f64 * v[idx(0, j, t + 1)];
            v[idx(0, j + 1, t)] = lo + mid + hi;
        }
    }
    for i in 0..imax {
        for j in 0..=jmax {
            for t in 0..=i + 1 + j {
                let lo = if t > 0 { inv_2p * v[idx(i, j, t - 1)] } else { 0.0 };
                let mid = pa * v[idx(i, j, t)];
                let hi = (t + 1) as f64 * v[idx(i, j, t + 1)];
                v[idx(i + 1, j, t)] = lo + mid + hi;
            }
        }
    }
    ETab { jn, tn, v }
}

/// Boys functions `F_0..=F_nmax` valid for any `nmax` (the shared table stops at 8).
fn boys_any(nmax: usize, t: f64, out: &mut [f64]) {
    if nmax <= 8 && std::env::var("TAKO_BOYS_TABLE").is_ok() {
        boys_all(nmax, t, out);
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
    let two_t = 2.0 * t;
    let mut term = 1.0 / (2 * nmax + 1) as f64;
    let mut sum = term;
    for j in 1..400 {
        term *= two_t / (2 * nmax + 2 * j + 1) as f64;
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    out[nmax] = ex * sum;
    for n in (1..=nmax).rev() {
        out[n - 1] = (two_t * out[n] + ex) / (2 * n - 1) as f64;
    }
}

/// Hermite Coulomb tensor `R_{tuv}^{(0)}(alpha, r)` for `t + u + v <= l`, stored in a cube of
/// side `l + 1` (`(t * d + u) * d + v`). `work` is scratch of size `(l + 1)^4`.
fn hermite_r(l: usize, alpha: f64, r: [f64; 3], out: &mut Vec<f64>, work: &mut Vec<f64>) {
    let d = l + 1;
    let d3 = d * d * d;
    work.clear();
    work.resize(d * d3, 0.0);
    out.clear();
    out.resize(d3, 0.0);
    let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    let mut f = [0.0; 24];
    boys_any(l, alpha * r2, &mut f);
    let m2a = -2.0 * alpha;
    let mut pw = 1.0;
    let ix = |n: usize, t: usize, u: usize, v: usize| n * d3 + (t * d + u) * d + v;
    for n in 0..=l {
        work[ix(n, 0, 0, 0)] = pw * f[n];
        pw *= m2a;
    }
    for s in 1..=l {
        for n in 0..=(l - s) {
            for t in 0..=s {
                for u in 0..=(s - t) {
                    let v = s - t - u;
                    let val = if t > 0 {
                        let a = if t >= 2 { (t - 1) as f64 * work[ix(n + 1, t - 2, u, v)] } else { 0.0 };
                        a + r[0] * work[ix(n + 1, t - 1, u, v)]
                    } else if u > 0 {
                        let a = if u >= 2 { (u - 1) as f64 * work[ix(n + 1, 0, u - 2, v)] } else { 0.0 };
                        a + r[1] * work[ix(n + 1, 0, u - 1, v)]
                    } else {
                        let a = if v >= 2 { (v - 1) as f64 * work[ix(n + 1, 0, 0, v - 2)] } else { 0.0 };
                        a + r[2] * work[ix(n + 1, 0, 0, v - 1)]
                    };
                    work[ix(n, t, u, v)] = val;
                }
            }
        }
    }
    out.copy_from_slice(&work[..d3]);
}

// ---------------------------------------------------------------------------------------
// Bra (orbital-pair) primitives and the shell-triple kernel
// ---------------------------------------------------------------------------------------

/// Primitive pair of two shells `a`, `b` (any angular momentum), with Hermite tables
/// extended by one unit in `i` and `j` so that center derivatives need no new tables.
pub(crate) struct BraPrim {
    p: f64,
    center: [f64; 3],
    /// `exp(-mu |AB|^2) c_a c_b`
    k: f64,
    alpha_a: f64,
    alpha_b: f64,
    e: [ETab; 3],
}

/// Build all primitive pairs of `(a, b)`. `ab = A - B_eff` where `B_eff` is the (possibly
/// lattice-translated) position of `b` used for the pair; pass `a.center - b.center` for molecules.
pub(crate) fn bra_prims(a: &ShellSpec, b: &ShellSpec, ab: [f64; 3]) -> Vec<BraPrim> {
    let b_c = [a.center[0] - ab[0], a.center[1] - ab[1], a.center[2] - ab[2]];
    let r2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let mut out = Vec::with_capacity(a.exponents.len() * b.exponents.len());
    for (&aa, &ca) in a.exponents.iter().zip(&a.coefficients) {
        for (&ab_e, &cb) in b.exponents.iter().zip(&b.coefficients) {
            let p = aa + ab_e;
            let mu = aa * ab_e / p;
            let k = (-mu * r2).exp() * ca * cb;
            if k.abs() < 1e-18 {
                continue;
            }
            let center = [
                (aa * a.center[0] + ab_e * b_c[0]) / p,
                (aa * a.center[1] + ab_e * b_c[1]) / p,
                (aa * a.center[2] + ab_e * b_c[2]) / p,
            ];
            let e = std::array::from_fn(|d| {
                hermite_e(a.l + 1, b.l + 1, p, center[d] - a.center[d], center[d] - b_c[d])
            });
            out.push(BraPrim { p, center, k, alpha_a: aa, alpha_b: ab_e, e });
        }
    }
    out
}

#[derive(Default)]
pub(crate) struct Ws {
    r: Vec<f64>,
    work: Vec<f64>,
    h: Vec<f64>,
    g: Vec<f64>,
}

pub(crate) enum TripleMode<'a> {
    /// Add `(ab|c)` into `out[(ia * nb + ib) * nc + ic]`.
    Values(&'a mut [f64]),
    /// Contract `gamma[(ia * nb + ib) * nc + ic]` with `d(ab|c)/d{A,B,C}`; adds into
    /// `out = [grad_A, grad_B, grad_C]`.
    Grad { gamma: &'a [f64], out: &'a mut [[f64; 3]; 3] },
}

/// Shell-triple kernel for `(ab|c)` where `c` is an arbitrary shell (the auxiliary function).
/// A two-center integral `(P|Q)` is the same kernel with `b` an exponent-0 unit s shell.
pub(crate) fn triple_kernel(
    a: &ShellSpec,
    b: &ShellSpec,
    bra: &[BraPrim],
    c: &ShellSpec,
    op: CoulombOp,
    mode: TripleMode<'_>,
    ws: &mut Ws,
) {
    let grad = matches!(mode, TripleMode::Grad { .. });
    let (la, lb, lc) = (a.l, b.l, c.l);
    let _na = a.components.len();
    let nb = b.components.len();
    let nc = c.components.len();
    let lh = la + lb + usize::from(grad);
    let dh = lh + 1;
    let dh3 = dh * dh * dh;
    let l_tot = lh + lc;
    let dr = l_tot + 1;
    let two_pi_5_2 = 2.0 * PI.powi(2) * PI.sqrt();
    let mut mode = mode;
    for (&q, &cc) in c.exponents.iter().zip(&c.coefficients) {
        let ec = hermite_e(lc, 0, q, 0.0, 0.0);
        for bp in bra {
            let p = bp.p;
            let sum = p + q;
            let alpha0 = p * q / sum;
            let (alpha, scale) = match op {
                CoulombOp::Full => (alpha0, 1.0),
                CoulombOp::Erf(w) => {
                    let ratio = w * w / (alpha0 + w * w);
                    (alpha0 * ratio, ratio.sqrt())
                }
            };
            let pref = scale * two_pi_5_2 / (p * q * sum.sqrt()) * bp.k * cc;
            let rvec = [
                bp.center[0] - c.center[0],
                bp.center[1] - c.center[1],
                bp.center[2] - c.center[2],
            ];
            hermite_r(l_tot, alpha, rvec, &mut ws.r, &mut ws.work);
            // H[ic][tuv] = sum_{tau nu phi} (-1)^{tau+nu+phi} E^c_tau E^c_nu E^c_phi R_{t+tau,..}
            ws.h.clear();
            ws.h.resize(nc * dh3, 0.0);
            for (icomp, comp) in c.components.iter().enumerate() {
                let hb = icomp * dh3;
                for t in 0..=lh {
                    for u in 0..=(lh - t) {
                        for v in 0..=(lh - t - u) {
                            let mut acc = 0.0;
                            for tau in 0..=comp[0] {
                                let ex = ec.get(comp[0], 0, tau);
                                if ex == 0.0 {
                                    continue;
                                }
                                for nu in 0..=comp[1] {
                                    let ey = ec.get(comp[1], 0, nu);
                                    if ey == 0.0 {
                                        continue;
                                    }
                                    for phi in 0..=comp[2] {
                                        let ez = ec.get(comp[2], 0, phi);
                                        if ez == 0.0 {
                                            continue;
                                        }
                                        let sgn = if (tau + nu + phi) % 2 == 1 { -1.0 } else { 1.0 };
                                        acc += sgn
                                            * ex
                                            * ey
                                            * ez
                                            * ws.r[((t + tau) * dr + (u + nu)) * dr + (v + phi)];
                                    }
                                }
                            }
                            ws.h[hb + (t * dh + u) * dh + v] = pref * acc;
                        }
                    }
                }
            }
            match &mut mode {
                TripleMode::Values(out) => {
                    for (ia, ca) in a.components.iter().enumerate() {
                        for (ib, cb) in b.components.iter().enumerate() {
                            let ex = |t| bp.e[0].get(ca[0], cb[0], t);
                            let ey = |t| bp.e[1].get(ca[1], cb[1], t);
                            let ez = |t| bp.e[2].get(ca[2], cb[2], t);
                            for icomp in 0..nc {
                                let hb = icomp * dh3;
                                let mut acc = 0.0;
                                for t in 0..=ca[0] + cb[0] {
                                    let et = ex(t);
                                    for u in 0..=ca[1] + cb[1] {
                                        let eu = et * ey(u);
                                        for v in 0..=ca[2] + cb[2] {
                                            acc += eu * ez(v) * ws.h[hb + (t * dh + u) * dh + v];
                                        }
                                    }
                                }
                                out[(ia * nb + ib) * nc + icomp] += acc;
                            }
                        }
                    }
                }
                TripleMode::Grad { gamma, out } => {
                    let mut sa = [0.0_f64; 3];
                    let mut sb = [0.0_f64; 3];
                    for (ia, ca) in a.components.iter().enumerate() {
                        for (ib, cb) in b.components.iter().enumerate() {
                            // G[tuv] = sum_ic gamma[ia,ib,ic] H[ic][tuv]
                            ws.g.clear();
                            ws.g.resize(dh3, 0.0);
                            let mut any = false;
                            for icomp in 0..nc {
                                let gm = gamma[(ia * nb + ib) * nc + icomp];
                                if gm == 0.0 {
                                    continue;
                                }
                                any = true;
                                let hb = icomp * dh3;
                                for k in 0..dh3 {
                                    ws.g[k] += gm * ws.h[hb + k];
                                }
                            }
                            if !any {
                                continue;
                            }
                            // 1D coefficient vectors: plain, and derivative w.r.t. A and B.
                            let mut plain = [[0.0_f64; 12]; 3];
                            let mut da = [[0.0_f64; 12]; 3];
                            let mut db = [[0.0_f64; 12]; 3];
                            for d in 0..3 {
                                let (i, j) = (ca[d], cb[d]);
                                let e = &bp.e[d];
                                for t in 0..=i + j + 1 {
                                    if t <= i + j {
                                        plain[d][t] = e.get(i, j, t);
                                    }
                                    let up_a = 2.0 * bp.alpha_a * e.get(i + 1, j, t);
                                    let dn_a = if i > 0 { i as f64 * e.get(i - 1, j, t) } else { 0.0 };
                                    da[d][t] = up_a - dn_a;
                                    let up_b = 2.0 * bp.alpha_b * e.get(i, j + 1, t);
                                    let dn_b = if j > 0 { j as f64 * e.get(i, j - 1, t) } else { 0.0 };
                                    db[d][t] = up_b - dn_b;
                                }
                            }
                            for d in 0..3 {
                                let (xa, xb) = (&da[d], &db[d]);
                                let o1 = (d + 1) % 3;
                                let o2 = (d + 2) % 3;
                                let mut acc_a = 0.0;
                                let mut acc_b = 0.0;
                                for td in 0..=ca[d] + cb[d] + 1 {
                                    for t1 in 0..=ca[o1] + cb[o1] {
                                        for t2 in 0..=ca[o2] + cb[o2] {
                                            let mut tuv = [0usize; 3];
                                            tuv[d] = td;
                                            tuv[o1] = t1;
                                            tuv[o2] = t2;
                                            let gv = ws.g[(tuv[0] * dh + tuv[1]) * dh + tuv[2]];
                                            let w = plain[o1][t1] * plain[o2][t2] * gv;
                                            acc_a += xa[td] * w;
                                            acc_b += xb[td] * w;
                                        }
                                    }
                                }
                                sa[d] += acc_a;
                                sb[d] += acc_b;
                            }
                        }
                    }
                    for d in 0..3 {
                        out[0][d] += sa[d];
                        out[1][d] += sb[d];
                        out[2][d] -= sa[d] + sb[d];
                    }
                }
            }
        }
    }
}

/// Exponent-0 unit s shell at the same center as `sh`; pairs with `sh` to express `(P|Q)` as a
/// shell triple.
pub(crate) fn unit_shell_at(center: [f64; 3]) -> ShellSpec {
    ShellSpec {
        center,
        l: 0,
        ao_offset: 0,
        components: vec![[0, 0, 0]],
        exponents: vec![0.0],
        coefficients: vec![1.0],
    }
}

// ---------------------------------------------------------------------------------------
// Parallel helpers
// ---------------------------------------------------------------------------------------

fn n_threads(n_items: usize) -> usize {
    let min_items = if cfg!(test) { 512 } else { 64 };
    if n_items < min_items {
        return 1;
    }
    std::thread::available_parallelism().map(|k| k.get()).unwrap_or(1).clamp(1, 8)
}

/// Dynamic-scheduled parallel fold: each worker owns an accumulator and a scratch workspace.
fn par_fold<A: Send>(
    n_items: usize,
    init: impl Fn() -> A + Sync,
    work: impl Fn(&mut A, usize, &mut Ws) + Sync,
) -> Vec<A> {
    let counter = std::sync::atomic::AtomicUsize::new(0);
    let nt = n_threads(n_items).min(n_items.max(1));
    let run = |_: usize| {
        let mut acc = init();
        let mut ws = Ws::default();
        loop {
            let i = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if i >= n_items {
                break;
            }
            work(&mut acc, i, &mut ws);
        }
        acc
    };
    if nt <= 1 {
        return vec![run(0)];
    }
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..nt).map(|k| s.spawn(move || run(k))).collect();
        handles.into_iter().map(|h| h.join().expect("derivative worker panicked")).collect()
    })
}

// ---------------------------------------------------------------------------------------
// RI-J / range-separated RI-K energy and nuclear gradient at a fixed AO density
// ---------------------------------------------------------------------------------------

pub(crate) struct RiFixedInput<'a> {
    pub structure: &'a Structure,
    pub eri_shells: &'a [ShellSpec],
    pub ao2atom: &'a [usize],
    pub n: usize,
    pub natoms: usize,
    pub omega: f64,
    pub p_j: &'a Array2<f64>,
    pub j_pairs: &'a [(Array2<f64>, Array2<f64>, f64)],
    pub k_terms: &'a [(Array2<f64>, f64)],
    pub cc_2rdms: &'a [(Array2<f64>, ndarray::Array4<f64>)],
    pub c_sr: f64,
    pub c_lr_diff: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct RiFixedResult {
    pub energy_j: f64,
    pub energy_k_full: f64,
    pub energy_k_lr: f64,
    pub gradient: Option<Array2<f64>>,
}

impl RiFixedResult {
    pub(crate) fn energy(&self) -> f64 {
        self.energy_j + self.energy_k_full + self.energy_k_lr
    }
}

struct ZFactor {
    v: DMatrix<f64>,
    atom_blocks: Vec<RiAtomWhitenBlock>,
    t: DMatrix<f64>,
    u: DMatrix<f64>,
    lam: Vec<f64>,
    kept: Vec<bool>,
    /// `g(lambda)`: `1/lambda` retained, `0` dropped.
    g: Vec<f64>,
    z: DMatrix<f64>,
}

fn z_factor(v: DMatrix<f64>, parts: RiWhitenParts) -> ZFactor {
    let mid = parts.eigenvalues.len();
    let mut kept = vec![false; mid];
    let mut g = vec![0.0; mid];
    for &(k, ev) in &parts.kept {
        kept[k] = true;
        g[k] = 1.0 / ev;
    }
    let mut ug = parts.eigenvectors.clone();
    for j in 0..mid {
        for i in 0..mid {
            ug[(i, j)] *= g[j];
        }
    }
    let tu = &parts.t_atom * &parts.eigenvectors;
    let tug = &parts.t_atom * ug;
    let z = tug * tu.transpose();
    ZFactor {
        v,
        atom_blocks: parts.atom_blocks,
        t: parts.t_atom,
        u: parts.eigenvectors,
        lam: parts.eigenvalues,
        kept,
        g,
        z,
    }
}

struct PairList {
    /// `(ish, jsh)` with `ish >= jsh`.
    pairs: Vec<(usize, usize)>,
}

fn packed(mu: usize, nu: usize) -> usize {
    if mu >= nu { mu * (mu + 1) / 2 + nu } else { nu * (nu + 1) / 2 + mu }
}

/// `A[P * npair + packed(mu, nu)] = (mu nu | P)` in `f64`, aux-major.
fn three_center_packed(
    structure: &Structure,
    eri: &[ShellSpec],
    aux: &[ShellSpec],
    naux: usize,
    n: usize,
    op: CoulombOp,
    pl: &PairList,
) -> Vec<f64> {
    let npair = n * (n + 1) / 2;
    let images = MinimumImage::new(structure);
    let blocks = par_fold(
        pl.pairs.len(),
        Vec::<(usize, usize, Vec<f64>)>::new,
        |acc, idx, ws| {
            let (ish, jsh) = pl.pairs[idx];
            let (sa, sb) = (&eri[ish], &eri[jsh]);
            let ab = images.displacement(sa.center, sb.center);
            let bra = bra_prims(sa, sb, ab);
            let (na, nb) = (sa.components.len(), sb.components.len());
            for (ic, c) in aux.iter().enumerate() {
                let nc = c.components.len();
                let mut buf = vec![0.0; na * nb * nc];
                triple_kernel(sa, sb, &bra, c, op, TripleMode::Values(&mut buf), ws);
                acc.push((idx, ic, buf));
            }
        },
    );
    let mut a = vec![0.0; naux * npair];
    for list in blocks {
        for (idx, ic, buf) in list {
            let (ish, jsh) = pl.pairs[idx];
            let (sa, sb) = (&eri[ish], &eri[jsh]);
            let c = &aux[ic];
            let (na, nb, nc) = (sa.components.len(), sb.components.len(), c.components.len());
            for ia in 0..na {
                for ib in 0..nb {
                    let (mu, nu) = (sa.ao_offset + ia, sb.ao_offset + ib);
                    if mu < nu {
                        continue;
                    }
                    let pr = packed(mu, nu);
                    for k in 0..nc {
                        a[(c.ao_offset + k) * npair + pr] = buf[(ia * nb + ib) * nc + k];
                    }
                }
            }
        }
    }
    a
}

fn aux_metric(aux: &[ShellSpec], naux: usize, op: CoulombOp) -> DMatrix<f64> {
    let blocks = par_fold(aux.len(), Vec::<(usize, usize, Vec<f64>)>::new, |acc, p, ws| {
        let sp = &aux[p];
        let unit = unit_shell_at(sp.center);
        let bra = bra_prims(sp, &unit, [0.0; 3]);
        for q in 0..=p {
            let sq = &aux[q];
            let mut buf = vec![0.0; sp.components.len() * sq.components.len()];
            triple_kernel(sp, &unit, &bra, sq, op, TripleMode::Values(&mut buf), ws);
            acc.push((p, q, buf));
        }
    });
    let mut v = DMatrix::<f64>::zeros(naux, naux);
    for list in blocks {
        for (p, q, buf) in list {
            let (sp, sq) = (&aux[p], &aux[q]);
            let nq = sq.components.len();
            for ip in 0..sp.components.len() {
                for iq in 0..nq {
                    let val = buf[ip * nq + iq];
                    v[(sp.ao_offset + ip, sq.ao_offset + iq)] = val;
                    v[(sq.ao_offset + iq, sp.ao_offset + ip)] = val;
                }
            }
        }
    }
    v
}

struct KTerm {
    c: DMatrix<f64>,
    s: Vec<f64>,
    w: f64,
}

fn k_term(p: &Array2<f64>, w: f64) -> KTerm {
    let n = p.nrows();
    let sym = DMatrix::from_fn(n, n, |i, j| 0.5 * (p[[i, j]] + p[[j, i]]));
    let eig = nalgebra::SymmetricEigen::new(sym);
    let max_ev = eig
        .eigenvalues
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let tol = (1e-11 * max_ev).max(1e-12);
    let keep: Vec<usize> = (0..n).filter(|&k| eig.eigenvalues[k].abs() > tol).collect();
    let mut c = DMatrix::<f64>::zeros(n, keep.len());
    let mut s = Vec::with_capacity(keep.len());
    for (col, &k) in keep.iter().enumerate() {
        let ev = eig.eigenvalues[k];
        let sq = ev.abs().sqrt();
        for row in 0..n {
            c[(row, col)] = eig.eigenvectors[(row, k)] * sq;
        }
        s.push(ev.signum());
    }
    KTerm { c, s, w }
}

/// `L[P][i*r + j] = C_i^T A_P C_j`, as an `(naux, r^2)` matrix.
fn mo_projected(a: &[f64], naux: usize, n: usize, kt: &KTerm) -> DMatrix<f64> {
    let npair = n * (n + 1) / 2;
    let r = kt.c.ncols();
    let rows = par_fold(naux, Vec::<(usize, Vec<f64>)>::new, |acc, p, _| {
        let ap = &a[p * npair..(p + 1) * npair];
        let mut full = DMatrix::<f64>::zeros(n, n);
        for mu in 0..n {
            for nu in 0..=mu {
                let v = ap[mu * (mu + 1) / 2 + nu];
                full[(mu, nu)] = v;
                full[(nu, mu)] = v;
            }
        }
        let t = &full * &kt.c;
        let l = kt.c.transpose() * t;
        let mut row = vec![0.0; r * r];
        for i in 0..r {
            for j in 0..r {
                row[i * r + j] = l[(i, j)];
            }
        }
        acc.push((p, row));
    });
    let mut out = DMatrix::<f64>::zeros(naux, r * r);
    for list in rows {
        for (p, row) in list {
            for (k, v) in row.iter().enumerate() {
                out[(p, k)] = *v;
            }
        }
    }
    out
}

fn divided_difference(lam: &[f64], kept: &[bool], g: &[f64]) -> DMatrix<f64> {
    let m = lam.len();
    DMatrix::from_fn(m, m, |i, j| {
        let d = lam[i] - lam[j];
        if d.abs() > 1e-11 * lam[i].abs().max(lam[j].abs()).max(1e-300) {
            (g[i] - g[j]) / d
        } else if kept[i] {
            -1.0 / (lam[i] * lam[i])
        } else {
            0.0
        }
    })
}

/// One RI channel (full Coulomb or erf-attenuated) at fixed exponents.
struct Channel {
    a: Vec<f64>,
    zf: ZFactor,
}

fn build_channel(
    inp: &RiFixedInput<'_>,
    aux: &RiAuxLayout,
    op: CoulombOp,
    pl: &PairList,
    tols: (f64, f64),
) -> Option<Channel> {
    let v = aux_metric(&aux.shells, aux.naux_raw, op);
    let parts = whiten_ri_parts(&v, &aux.atom_ranges, tols.0, tols.1)?;
    let a = three_center_packed(inp.structure, inp.eri_shells, &aux.shells, aux.naux_raw, inp.n, op, pl);
    Some(Channel { a, zf: z_factor(v, parts) })
}

struct ChanWork {
    gamma3: Vec<f64>,
    gamma2: DMatrix<f64>,
}

fn add_stage1_whiten_pullback(
    zf: &ZFactor,
    e_bar: &DMatrix<f64>,
    tu: &DMatrix<f64>,
    e1: &DMatrix<f64>,
    gamma2: &mut DMatrix<f64>,
) {
    let mid = zf.lam.len();
    let mut tug = tu.clone();
    for j in 0..mid {
        for i in 0..tu.nrows() {
            tug[(i, j)] *= zf.g[j];
        }
    }
    let t_bar = 2.0 * (e_bar * &tug * zf.u.transpose() + &zf.v * tu * e1 * zf.u.transpose());
    for blk in &zf.atom_blocks {
        let len = blk.len;
        let ncols = blk.kept.len();
        if len == 0 || ncols == 0 {
            continue;
        }
        let mut h1 = vec![0.0; len];
        let mut dh1 = vec![0.0; len];
        let mut t_tilde = DMatrix::<f64>::zeros(len, len);
        for (c, &(k, ev)) in blk.kept.iter().enumerate() {
            let inv_s = 1.0 / ev.sqrt();
            h1[k] = inv_s;
            dh1[k] = -0.5 * inv_s / ev;
            for i in 0..len {
                t_tilde[(i, k)] = blk.d[i] * t_bar[(blk.start + i, blk.col_off + c)];
            }
        }
        let b_mat = blk.eigenvectors.transpose() * &t_tilde;
        let k_mat = DMatrix::from_fn(len, len, |i, j| {
            let dlam = blk.eigenvalues[j] - blk.eigenvalues[i];
            if dlam.abs() > 1e-11 * blk.eigenvalues[i].abs().max(blk.eigenvalues[j].abs()).max(1e-300) {
                0.5 * (b_mat[(i, j)] * h1[j] - b_mat[(j, i)] * h1[i]) / dlam
            } else {
                0.5 * (b_mat[(i, j)] + b_mat[(j, i)]) * dh1[i]
            }
        });
        let v_norm_bar = &blk.eigenvectors * k_mat * blk.eigenvectors.transpose();
        for i in 0..len {
            for j in 0..len {
                gamma2[(blk.start + i, blk.start + j)] += blk.d[i] * v_norm_bar[(i, j)] * blk.d[j];
            }
        }
        for i in 0..len {
            let mut d_bar_i = 0.0;
            for c in 0..ncols {
                let t_ic = zf.t[(blk.start + i, blk.col_off + c)];
                d_bar_i += t_bar[(blk.start + i, blk.col_off + c)] * (t_ic / blk.d[i]);
            }
            for j in 0..len {
                d_bar_i +=
                    2.0 * v_norm_bar[(i, j)] * zf.v[(blk.start + i, blk.start + j)] * blk.d[j];
            }
            gamma2[(blk.start + i, blk.start + i)] += -0.5 * blk.d[i].powi(3) * d_bar_i;
        }
    }
}

fn ri_fixed_intermediates(
    inp: &RiFixedInput<'_>,
    want_grad: bool,
) -> (RiFixedResult, RiAuxLayout, Vec<Option<ChanWork>>, PairList) {
    let n = inp.n;
    let npair = n * (n + 1) / 2;
    let aux = build_ri_aux_layout(inp.eri_shells, inp.ao2atom);
    let naux = aux.naux_raw;
    let mut pairs = Vec::new();
    for i in 0..inp.eri_shells.len() {
        for j in 0..=i {
            pairs.push((i, j));
        }
    }
    let pl = PairList { pairs };
    let ch_f = build_channel(inp, &aux, CoulombOp::Full, &pl, (5e-4, 1e-4));
    let ch_l = build_channel(inp, &aux, CoulombOp::Erf(inp.omega), &pl, (2e-3, 5e-4));
    let kts: Vec<KTerm> = inp.k_terms.iter().map(|(p, w)| k_term(p, *w)).collect();

    let mut res =
        RiFixedResult { energy_j: 0.0, energy_k_full: 0.0, energy_k_lr: 0.0, gradient: None };
    let mut works: Vec<Option<ChanWork>> = Vec::new();
    for (ci, ch) in [ch_f.as_ref(), ch_l.as_ref()].into_iter().enumerate() {
        let Some(ch) = ch else {
            works.push(None);
            continue;
        };
        let is_full = ci == 0;
        let c_k = if is_full { inp.c_sr } else { inp.c_lr_diff };
        let z = &ch.zf.z;
        let mut gvec = vec![0.0; naux];
        let mut y = vec![0.0; naux];
        if is_full {
            for p in 0..naux {
                let ap = &ch.a[p * npair..(p + 1) * npair];
                let mut acc = 0.0;
                for mu in 0..n {
                    for nu in 0..=mu {
                        let w = if mu == nu { 1.0 } else { 2.0 };
                        acc += w * inp.p_j[[mu, nu]] * ap[mu * (mu + 1) / 2 + nu];
                    }
                }
                gvec[p] = acc;
            }
            for p in 0..naux {
                y[p] = (0..naux).map(|q| z[(p, q)] * gvec[q]).sum();
            }
            res.energy_j = 0.5 * gvec.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>();
        }
        let mut e_bar = DMatrix::<f64>::zeros(naux, naux);
        if is_full && want_grad {
            for p in 0..naux {
                for q in 0..naux {
                    e_bar[(p, q)] = 0.5 * gvec[p] * gvec[q];
                }
            }
        }
        let mut gamma3 = if want_grad { vec![0.0; naux * npair] } else { Vec::new() };
        if is_full && want_grad {
            for p in 0..naux {
                for mu in 0..n {
                    for nu in 0..=mu {
                        gamma3[p * npair + mu * (mu + 1) / 2 + nu] = inp.p_j[[mu, nu]] * y[p];
                    }
                }
            }
        }
        if is_full {
            for &(ref p_l, ref p_r, w_j) in inp.j_pairs {
                if w_j == 0.0 {
                    continue;
                }
                let mut g_l = vec![0.0; naux];
                let mut g_r = vec![0.0; naux];
                for p in 0..naux {
                    let ap = &ch.a[p * npair..(p + 1) * npair];
                    let (mut acc_l, mut acc_r) = (0.0, 0.0);
                    for mu in 0..n {
                        for nu in 0..=mu {
                            let w = if mu == nu { 1.0 } else { 2.0 };
                            let pl_mn = 0.5 * (p_l[[mu, nu]] + p_l[[nu, mu]]);
                            let pr_mn = 0.5 * (p_r[[mu, nu]] + p_r[[nu, mu]]);
                            let a_val = ap[mu * (mu + 1) / 2 + nu];
                            acc_l += w * pl_mn * a_val;
                            acc_r += w * pr_mn * a_val;
                        }
                    }
                    g_l[p] = acc_l;
                    g_r[p] = acc_r;
                }
                let y_l: Vec<f64> =
                    (0..naux).map(|p| (0..naux).map(|q| z[(p, q)] * g_l[q]).sum()).collect();
                let y_r: Vec<f64> =
                    (0..naux).map(|p| (0..naux).map(|q| z[(p, q)] * g_r[q]).sum()).collect();
                res.energy_j += w_j * g_l.iter().zip(&y_r).map(|(a, b)| a * b).sum::<f64>();
                if want_grad {
                    for p in 0..naux {
                        for q in 0..naux {
                            e_bar[(p, q)] += 0.5 * w_j * (g_l[p] * g_r[q] + g_r[p] * g_l[q]);
                        }
                        for mu in 0..n {
                            for nu in 0..=mu {
                                let pl_mn = 0.5 * (p_l[[mu, nu]] + p_l[[nu, mu]]);
                                let pr_mn = 0.5 * (p_r[[mu, nu]] + p_r[[nu, mu]]);
                                gamma3[p * npair + mu * (mu + 1) / 2 + nu] +=
                                    w_j * (pl_mn * y_r[p] + pr_mn * y_l[p]);
                            }
                        }
                    }
                }
            }
            for &(ref c_act, ref d_g_sym) in inp.cc_2rdms {
                let m = c_act.ncols();
                if m == 0 {
                    continue;
                }
                let c_dm = DMatrix::from_fn(n, m, |i, j| c_act[[i, j]]);
                let kt_cc = KTerm { c: c_dm, s: vec![1.0; m], w: 1.0 };
                let lmat = mo_projected(&ch.a, naux, n, &kt_cc);
                let mut w_mat = DMatrix::<f64>::zeros(naux, m * m);
                for p in 0..m {
                    for q in 0..m {
                        let pq = p * m + q;
                        for r in 0..m {
                            for s in 0..m {
                                let g_val = d_g_sym[[r, s, p, q]];
                                if g_val == 0.0 {
                                    continue;
                                }
                                let rs = r * m + s;
                                for aux_p in 0..naux {
                                    w_mat[(aux_p, pq)] += lmat[(aux_p, rs)] * g_val;
                                }
                            }
                        }
                    }
                }
                let zw = z * &w_mat;
                let mut tr_cc = 0.0;
                for aux_p in 0..naux {
                    for k in 0..m * m {
                        tr_cc += lmat[(aux_p, k)] * zw[(aux_p, k)];
                    }
                }
                res.energy_j += tr_cc;
                if want_grad {
                    e_bar += &w_mat * lmat.transpose();
                    let rows = par_fold(naux, Vec::<(usize, Vec<f64>)>::new, |acc, aux_p, _| {
                        let mut m_mat = DMatrix::<f64>::zeros(m, m);
                        for i in 0..m {
                            for j in 0..m {
                                m_mat[(i, j)] = zw[(aux_p, i * m + j)];
                            }
                        }
                        let full = &kt_cc.c * m_mat * kt_cc.c.transpose();
                        let mut row = vec![0.0; npair];
                        for mu in 0..n {
                            for nu in 0..=mu {
                                row[mu * (mu + 1) / 2 + nu] = 2.0 * full[(mu, nu)];
                            }
                        }
                        acc.push((aux_p, row));
                    });
                    for list in rows {
                        for (aux_p, row) in list {
                            for (k, v) in row.iter().enumerate() {
                                gamma3[aux_p * npair + k] += *v;
                            }
                        }
                    }
                }
            }
        }
        let mut e_k = 0.0;
        for kt in &kts {
            let r = kt.c.ncols();
            if r == 0 {
                continue;
            }
            let lmat = mo_projected(&ch.a, naux, n, kt);
            let zl = z * &lmat;
            let mut ss = vec![0.0; r * r];
            for i in 0..r {
                for j in 0..r {
                    ss[i * r + j] = kt.s[i] * kt.s[j];
                }
            }
            let mut tr = 0.0;
            for p in 0..naux {
                for k in 0..r * r {
                    tr += ss[k] * lmat[(p, k)] * zl[(p, k)];
                }
            }
            e_k += -kt.w * c_k * tr;
            if want_grad {
                let mut ls = lmat.clone();
                for p in 0..naux {
                    for k in 0..r * r {
                        ls[(p, k)] *= ss[k];
                    }
                }
                let x = &ls * lmat.transpose();
                e_bar -= x * (kt.w * c_k);
                let rows = par_fold(naux, Vec::<(usize, Vec<f64>)>::new, |acc, p, _| {
                    let mut m = DMatrix::<f64>::zeros(r, r);
                    for i in 0..r {
                        for j in 0..r {
                            m[(i, j)] = ss[i * r + j] * zl[(p, i * r + j)];
                        }
                    }
                    let full = &kt.c * m * kt.c.transpose();
                    let mut row = vec![0.0; npair];
                    for mu in 0..n {
                        for nu in 0..=mu {
                            row[mu * (mu + 1) / 2 + nu] = -2.0 * kt.w * c_k * full[(mu, nu)];
                        }
                    }
                    acc.push((p, row));
                });
                for list in rows {
                    for (p, row) in list {
                        for (k, v) in row.iter().enumerate() {
                            gamma3[p * npair + k] += *v;
                        }
                    }
                }
            }
        }
        if is_full {
            res.energy_k_full = e_k;
        } else {
            res.energy_k_lr = e_k;
        }
        if want_grad {
            let zf = &ch.zf;
            let tu = &zf.t * &zf.u;
            let e0 = tu.transpose() * &e_bar * &tu;
            let gdd = divided_difference(&zf.lam, &zf.kept, &zf.g);
            let mid = zf.lam.len();
            let e1 = DMatrix::from_fn(mid, mid, |i, j| e0[(i, j)] * gdd[(i, j)]);
            let mut gamma2 = &tu * &e1 * tu.transpose();
            add_stage1_whiten_pullback(zf, &e_bar, &tu, &e1, &mut gamma2);
            works.push(Some(ChanWork { gamma3, gamma2 }));
        } else {
            works.push(None);
        }
    }
    (res, aux, works, pl)
}

/// Evaluate the fixed-density RI energy (always) and, optionally, its analytic gradient with
/// respect to nuclear centers at frozen exponents/contractions and frozen auxiliary retention.
pub(crate) fn ri_fixed_energy_gradient(inp: &RiFixedInput<'_>, want_grad: bool) -> RiFixedResult {
    let inter = ri_fixed_intermediates(inp, want_grad);
    ri_fixed_energy_gradient_from_inter(inp, want_grad, inter).0
}

fn ri_fixed_energy_gradient_from_inter(
    inp: &RiFixedInput<'_>,
    want_grad: bool,
    inter: (RiFixedResult, RiAuxLayout, Vec<Option<ChanWork>>, PairList),
) -> (
    RiFixedResult,
    (RiAuxLayout, Vec<Option<ChanWork>>, PairList),
) {
    let n = inp.n;
    let images = MinimumImage::new(inp.structure);
    let npair = n * (n + 1) / 2;
    let (mut res, aux, works, pl) = inter;
    let mut grad = Array2::<f64>::zeros((inp.natoms, 3));

    if want_grad {
        for (ci, w) in works.iter().enumerate() {
            let Some(w) = w else { continue };
            let op = if ci == 0 { CoulombOp::Full } else { CoulombOp::Erf(inp.omega) };
            // three-center
            let parts = par_fold(
                pl.pairs.len(),
                || Array2::<f64>::zeros((inp.natoms, 3)),
                |g, idx, ws| {
                    let (ish, jsh) = pl.pairs[idx];
                    let (sa, sb) = (&inp.eri_shells[ish], &inp.eri_shells[jsh]);
                    let ab = images.displacement(sa.center, sb.center);
                    let bra = bra_prims(sa, sb, ab);
                    let (na, nb) = (sa.components.len(), sb.components.len());
                    let (at_a, at_b) = (inp.ao2atom[sa.ao_offset], inp.ao2atom[sb.ao_offset]);
                    let dbl = if ish == jsh { 1.0 } else { 2.0 };
                    for (icx, c) in aux.shells.iter().enumerate() {
                        let nc = c.components.len();
                        let mut gamma = vec![0.0; na * nb * nc];
                        let mut nonzero = false;
                        for ia in 0..na {
                            for ib in 0..nb {
                                let pr = packed(sa.ao_offset + ia, sb.ao_offset + ib);
                                for k in 0..nc {
                                    let v = dbl * w.gamma3[(c.ao_offset + k) * npair + pr];
                                    gamma[(ia * nb + ib) * nc + k] = v;
                                    nonzero |= v != 0.0;
                                }
                            }
                        }
                        if !nonzero {
                            continue;
                        }
                        let mut out = [[0.0; 3]; 3];
                        triple_kernel(sa, sb, &bra, c, op, TripleMode::Grad { gamma: &gamma, out: &mut out }, ws);
                        let at_c = aux.atom_of_shell[icx];
                        for d in 0..3 {
                            g[[at_a, d]] += out[0][d];
                            g[[at_b, d]] += out[1][d];
                            g[[at_c, d]] += out[2][d];
                        }
                    }
                },
            );
            for g in parts {
                grad += &g;
            }
            // two-center
            let parts2 = par_fold(
                aux.shells.len(),
                || Array2::<f64>::zeros((inp.natoms, 3)),
                |g, p, ws| {
                    let sp = &aux.shells[p];
                    let unit = unit_shell_at(sp.center);
                    let bra = bra_prims(sp, &unit, [0.0; 3]);
                    let np = sp.components.len();
                    for q in 0..=p {
                        let sq = &aux.shells[q];
                        let nq = sq.components.len();
                        let dbl = if p == q { 1.0 } else { 2.0 };
                        let mut gamma = vec![0.0; np * nq];
                        for ip in 0..np {
                            for iq in 0..nq {
                                gamma[ip * nq + iq] =
                                    dbl * 0.5 * (w.gamma2[(sp.ao_offset + ip, sq.ao_offset + iq)]
                                        + w.gamma2[(sq.ao_offset + iq, sp.ao_offset + ip)]);
                            }
                        }
                        let mut out = [[0.0; 3]; 3];
                        triple_kernel(sp, &unit, &bra, sq, op, TripleMode::Grad { gamma: &gamma, out: &mut out }, ws);
                        for d in 0..3 {
                            g[[aux.atom_of_shell[p], d]] += out[0][d];
                            g[[aux.atom_of_shell[q], d]] += out[2][d];
                        }
                    }
                },
            );
            for g in parts2 {
                grad += &g;
            }
        }
        res.gradient = Some(grad);
    }
    (res, (aux, works, pl))
}

// ---------------------------------------------------------------------------------------
// Deliverable 1: Analytic one-electron derivatives in the enlarged basis (fixed exponents)
// ---------------------------------------------------------------------------------------

/// Bare one-electron matrices (`S`, `T`, `V_nuc`, `V_HPK`, `h_1e = T + V_nuc + V_HPK`) in the
/// enlarged AO basis at a given structure and shell list.
#[derive(Clone, Debug)]
pub(crate) struct OneElectronMatrices {
    pub overlap: Array2<f64>,
    pub kinetic: Array2<f64>,
    pub nuclear_attraction: Array2<f64>,
    pub hpk_projector: Array2<f64>,
    pub core_hamiltonian: Array2<f64>,
}

fn valence_charges_for_structure(structure: &Structure) -> Vec<f64> {
    structure
        .elements
        .iter()
        .map(|el| {
            let z = *el as usize;
            if z <= 2 {
                z as f64
            } else if z <= 10 {
                (z - 2) as f64
            } else {
                let nsh = NSHELL[z - 1];
                H0_REFERENCE_OCC[z - 1][..nsh].iter().sum::<f64>().round()
            }
        })
        .collect()
}

fn nuclei_for_structure(structure: &Structure) -> Vec<([f64; 3], f64, Option<f64>)> {
    let vc = valence_charges_for_structure(structure);
    (0..structure.natoms)
        .map(|atom| {
            let p = &structure.positions[atom];
            let z = structure.elements[atom] as usize;
            let beta_core = if (3..=10).contains(&z) {
                let z_eff = z as f64 - 0.30;
                Some(2.0 * 0.27 * z_eff * z_eff)
            } else {
                None
            };
            ([p.x, p.y, p.z], vc[atom], beta_core)
        })
        .collect()
}

fn hpk_params_for_atom(structure: &Structure, atom: usize, z_val: f64) -> Option<(f64, f64)> {
    let z = structure.elements[atom] as usize;
    if z <= 2 {
        return None;
    }
    if z <= 10 {
        let z_eff = z as f64 - 0.30;
        Some((0.27 * z_eff * z_eff, z_eff * z_eff))
    } else {
        Some((1.2 * z_val, 2.0 * z_val * z_val))
    }
}

fn core_1s_overlaps_and_grad(
    images: &MinimumImage,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    n_ao: usize,
    natoms: usize,
    rc: [f64; 3],
    atom_c: usize,
    alpha_1s: f64,
) -> (Vec<f64>, Array2<f64>) {
    let norm_1s = (2.0 * alpha_1s / PI).powf(0.75);
    let mut s_vec = vec![0.0; n_ao];
    let mut ds_vec = Array2::<f64>::zeros((n_ao, 3 * natoms));
    for sh in shells {
        let a = sh.center;
        let at_a = ao2atom[sh.ao_offset];
        let [dx, dy, dz] = images.displacement(a, rc);
        let r2 = dx * dx + dy * dy + dz * dz;
        for (ic, &[lx, ly, lz]) in sh.components.iter().enumerate() {
            let mu = sh.ao_offset + ic;
            let mut val = 0.0;
            let mut d_delta = [0.0; 3];
            for (&alpha_a, &coeff_a) in sh.exponents.iter().zip(sh.coefficients.iter()) {
                let p = alpha_a + alpha_1s;
                let mu_red = alpha_a * alpha_1s / p;
                let kab = (-mu_red * r2).exp();
                let s0 = (PI / p).powf(1.5) * kab;
                let ratio = -alpha_1s / p;
                let d_coord = [dx, dy, dz];
                let l_arr = [lx, ly, lz];
                let mut f = [0.0; 3];
                let mut df_ddelta = [0.0; 3];
                for dir in 0..3 {
                    let l = l_arr[dir];
                    let p_dir = ratio * d_coord[dir];
                    f[dir] = p_dir.powi(l as i32);
                    df_ddelta[dir] = if l == 0 {
                        0.0
                    } else {
                        (l as f64) * ratio * p_dir.powi(l as i32 - 1)
                    };
                }
                let f_prod = f[0] * f[1] * f[2];
                let prim = coeff_a * norm_1s * s0 * f_prod;
                val += prim;
                for dir in 0..3 {
                    let other = match dir {
                        0 => f[1] * f[2],
                        1 => f[0] * f[2],
                        _ => f[0] * f[1],
                    };
                    let d_prim = coeff_a
                        * norm_1s
                        * s0
                        * (-2.0 * mu_red * d_coord[dir] * f_prod + df_ddelta[dir] * other);
                    d_delta[dir] += d_prim;
                }
            }
            s_vec[mu] = val;
            for dir in 0..3 {
                ds_vec[[mu, 3 * at_a + dir]] += d_delta[dir];
                ds_vec[[mu, 3 * atom_c + dir]] -= d_delta[dir];
            }
        }
    }
    (s_vec, ds_vec)
}

struct RTab<'a> {
    d: usize,
    scale: f64,
    v: &'a [f64],
}

impl<'a> RTab<'a> {
    #[inline(always)]
    fn get(&self, t: usize, u: usize, v: usize) -> f64 {
        self.scale * self.v[(t * self.d + u) * self.d + v]
    }
}

fn hermite_r0_into(l: usize, alpha: f64, r: [f64; 3], scale: f64, ws: &mut Ws) -> RTab<'_> {
    hermite_r(l, alpha, r, &mut ws.r, &mut ws.work);
    RTab { d: l + 1, scale, v: &ws.r }
}

/// Evaluate the bare enlarged-basis one-electron matrices (`overlap`, `kinetic`,
/// `nuclear_attraction`, `hpk_projector`, `core_hamiltonian`) in `f64` using the exact same
/// operator definition as `EnlargedGaussianBasis`.
pub(crate) fn evaluate_one_electron_matrices(
    structure: &Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    n_ao: usize,
) -> OneElectronMatrices {
    let nuclei = nuclei_for_structure(structure);
    let images = MinimumImage::new(structure);
    let mut overlap = Array2::<f64>::zeros((n_ao, n_ao));
    let mut kinetic = Array2::<f64>::zeros((n_ao, n_ao));
    let mut nuclear_attraction = Array2::<f64>::zeros((n_ao, n_ao));
    let mut ws = Ws::default();

    for ish in 0..shells.len() {
        for jsh in 0..=ish {
            let (sa, sb) = (&shells[ish], &shells[jsh]);
            let (na, nb) = (sa.components.len(), sb.components.len());
            let (la, lb) = (sa.l, sb.l);
            let ab = images.displacement(sa.center, sb.center);
            let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            let mut s_blk = vec![0.0; na * nb];
            let mut t_blk = vec![0.0; na * nb];
            let mut v_blk = vec![0.0; na * nb];

            for (&aa, &ca) in sa.exponents.iter().zip(sa.coefficients.iter()) {
                for (&bb, &cb) in sb.exponents.iter().zip(sb.coefficients.iter()) {
                    let cc = ca * cb;
                    let p = aa + bb;
                    let mu_red = aa * bb / p;
                    let kab = (-mu_red * ab2).exp();
                    if (cc * kab).abs() < 1e-18 {
                        continue;
                    }
                    let rp = [sa.center[0] - bb * ab[0] / p,
                        sa.center[1] - bb * ab[1] / p, sa.center[2] - bb * ab[2] / p];
                    let pa = [
                        rp[0] - sa.center[0],
                        rp[1] - sa.center[1],
                        rp[2] - sa.center[2],
                    ];
                    let pb = [aa * ab[0] / p, aa * ab[1] / p, aa * ab[2] / p];
                    let ex = hermite_e(la, lb + 2, p, pa[0], pb[0]);
                    let ey = hermite_e(la, lb + 2, p, pa[1], pb[1]);
                    let ez = hermite_e(la, lb + 2, p, pa[2], pb[2]);
                    let sp = (PI / p).sqrt();
                    let s1d = |e: &ETab, i: usize, j: usize| sp * e.get(i, j, 0);
                    let t1d = |e: &ETab, i: usize, j: usize| -> f64 {
                        let term0 = bb * (2.0 * j as f64 + 1.0) * s1d(e, i, j);
                        let term_p2 = -2.0 * bb * bb * s1d(e, i, j + 2);
                        let term_m2 = if j >= 2 {
                            -0.5 * (j * (j - 1)) as f64 * s1d(e, i, j - 2)
                        } else {
                            0.0
                        };
                        term0 + term_p2 + term_m2
                    };

                    for (ia, &[ax, ay, az]) in sa.components.iter().enumerate() {
                        for (ib, &[bx, by, bz]) in sb.components.iter().enumerate() {
                            let sx = s1d(&ex, ax, bx);
                            let sy = s1d(&ey, ay, by);
                            let sz = s1d(&ez, az, bz);
                            let tx = t1d(&ex, ax, bx);
                            let ty = t1d(&ey, ay, by);
                            let tz = t1d(&ez, az, bz);
                            let idx = ia * nb + ib;
                            s_blk[idx] += cc * kab * sx * sy * sz;
                            t_blk[idx] += cc * kab * (tx * sy * sz + sx * ty * sz + sx * sy * tz);
                        }
                    }

                    let pref = -2.0 * PI / p * kab;
                    let ltot = la + lb;
                    for &(rc, zc, beta_core) in &nuclei {
                        let pc = [rp[0] - rc[0], rp[1] - rc[1], rp[2] - rc[2]];
                        if let Some(beta) = beta_core {
                            let z_full = zc + 2.0;
                            let r_full = hermite_r0_into(ltot, p, pc, z_full * pref, &mut ws);
                            for (ia, &[ax, ay, az]) in sa.components.iter().enumerate() {
                                for (ib, &[bx, by, bz]) in sb.components.iter().enumerate() {
                                    let mut sum = 0.0;
                                    for t in 0..=ax + bx {
                                        let vx = ex.get(ax, bx, t);
                                        for u in 0..=ay + by {
                                            let vxy = vx * ey.get(ay, by, u);
                                            for v in 0..=az + bz {
                                                sum += vxy
                                                    * ez.get(az, bz, v)
                                                    * r_full.get(t, u, v);
                                            }
                                        }
                                    }
                                    v_blk[ia * nb + ib] += cc * sum;
                                }
                            }
                            let ratio = beta / (p + beta);
                            let r_sc = hermite_r0_into(
                                ltot,
                                p * ratio,
                                pc,
                                -2.0 * pref * ratio.sqrt(),
                                &mut ws,
                            );
                            for (ia, &[ax, ay, az]) in sa.components.iter().enumerate() {
                                for (ib, &[bx, by, bz]) in sb.components.iter().enumerate() {
                                    let mut sum = 0.0;
                                    for t in 0..=ax + bx {
                                        let vx = ex.get(ax, bx, t);
                                        for u in 0..=ay + by {
                                            let vxy = vx * ey.get(ay, by, u);
                                            for v in 0..=az + bz {
                                                sum += vxy
                                                    * ez.get(az, bz, v)
                                                    * r_sc.get(t, u, v);
                                            }
                                        }
                                    }
                                    v_blk[ia * nb + ib] += cc * sum;
                                }
                            }
                        } else {
                            let r_c = hermite_r0_into(ltot, p, pc, zc * pref, &mut ws);
                            for (ia, &[ax, ay, az]) in sa.components.iter().enumerate() {
                                for (ib, &[bx, by, bz]) in sb.components.iter().enumerate() {
                                    let mut sum = 0.0;
                                    for t in 0..=ax + bx {
                                        let vx = ex.get(ax, bx, t);
                                        for u in 0..=ay + by {
                                            let vxy = vx * ey.get(ay, by, u);
                                            for v in 0..=az + bz {
                                                sum += vxy
                                                    * ez.get(az, bz, v)
                                                    * r_c.get(t, u, v);
                                            }
                                        }
                                    }
                                    v_blk[ia * nb + ib] += cc * sum;
                                }
                            }
                        }
                    }
                }
            }

            for ia in 0..na {
                for ib in 0..nb {
                    let (mu, nu) = (sa.ao_offset + ia, sb.ao_offset + ib);
                    let idx = ia * nb + ib;
                    overlap[[mu, nu]] = s_blk[idx];
                    overlap[[nu, mu]] = s_blk[idx];
                    kinetic[[mu, nu]] = t_blk[idx];
                    kinetic[[nu, mu]] = t_blk[idx];
                    nuclear_attraction[[mu, nu]] = v_blk[idx];
                    nuclear_attraction[[nu, mu]] = v_blk[idx];
                }
            }
        }
    }

    let vc = valence_charges_for_structure(structure);
    let mut hpk_projector = Array2::<f64>::zeros((n_ao, n_ao));
    for atom in 0..structure.natoms {
        let Some((alpha_1s, b_pauli)) = hpk_params_for_atom(structure, atom, vc[atom]) else {
            continue;
        };
        let p = &structure.positions[atom];
        let (s_vec, _) = core_1s_overlaps_and_grad(
            &images,
            shells,
            ao2atom,
            n_ao,
            structure.natoms,
            [p.x, p.y, p.z],
            atom,
            alpha_1s,
        );
        for mu in 0..n_ao {
            let sm = b_pauli * s_vec[mu];
            if sm == 0.0 {
                continue;
            }
            for nu in 0..n_ao {
                hpk_projector[[mu, nu]] += sm * s_vec[nu];
            }
        }
    }

    let core_hamiltonian = &kinetic + &nuclear_attraction + &hpk_projector;
    OneElectronMatrices {
        overlap,
        kinetic,
        nuclear_attraction,
        hpk_projector,
        core_hamiltonian,
    }
}

/// Separate fixed-exponent nuclear gradients of `Tr[W_S S]`, `Tr[W_T T]`, `Tr[W_V V_nuc]`,
/// and `Tr[W_HPK V_HPK]`.
#[derive(Clone, Debug)]
pub(crate) struct OneElectronTermGradients {
    pub grad_s: Array2<f64>,
    pub grad_t: Array2<f64>,
    pub grad_v_nuc: Array2<f64>,
    pub grad_v_hpk: Array2<f64>,
}

/// Compute separate fixed-exponent nuclear gradients for overlap, kinetic, nuclear attraction,
/// and the HPK core Pauli projector.
pub(crate) fn one_electron_term_gradients(
    structure: &Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    w_s: &Array2<f64>,
    w_t: &Array2<f64>,
    w_v_nuc: &Array2<f64>,
    w_v_hpk: &Array2<f64>,
) -> OneElectronTermGradients {
    let natoms = structure.natoms;
    let n_ao = w_s.nrows();
    let nuclei = nuclei_for_structure(structure);
    let images = MinimumImage::new(structure);
    let mut grad_s = Array2::<f64>::zeros((natoms, 3));
    let mut grad_t = Array2::<f64>::zeros((natoms, 3));
    let mut grad_v_nuc = Array2::<f64>::zeros((natoms, 3));
    let mut grad_v_hpk = Array2::<f64>::zeros((natoms, 3));

    let parts = par_fold(
        shells.len(),
        || {
            (
                Array2::<f64>::zeros((natoms, 3)),
                Array2::<f64>::zeros((natoms, 3)),
                Array2::<f64>::zeros((natoms, 3)),
            )
        },
        |(gs, gt, gvn), ish, ws| {
            for jsh in 0..=ish {
                let (sa, sb) = (&shells[ish], &shells[jsh]);
                let (la, lb) = (sa.l, sb.l);
                let (at_a, at_b) = (ao2atom[sa.ao_offset], ao2atom[sb.ao_offset]);
                let dbl = if ish == jsh { 1.0 } else { 2.0 };
                let ab = images.displacement(sa.center, sb.center);
                let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

                for (&aa, &ca) in sa.exponents.iter().zip(sa.coefficients.iter()) {
                    for (&bb, &cb) in sb.exponents.iter().zip(sb.coefficients.iter()) {
                        let cc = ca * cb;
                        let p = aa + bb;
                        let mu_red = aa * bb / p;
                        let kab = (-mu_red * ab2).exp();
                        if (cc * kab).abs() < 1e-18 {
                            continue;
                        }
                        let rp = [
                            sa.center[0] - bb * ab[0] / p,
                            sa.center[1] - bb * ab[1] / p,
                            sa.center[2] - bb * ab[2] / p,
                        ];
                        let pa = [
                            rp[0] - sa.center[0],
                            rp[1] - sa.center[1],
                            rp[2] - sa.center[2],
                        ];
                        let pb = [aa * ab[0] / p, aa * ab[1] / p, aa * ab[2] / p];
                        let ex = hermite_e(la + 1, lb + 3, p, pa[0], pb[0]);
                        let ey = hermite_e(la + 1, lb + 3, p, pa[1], pb[1]);
                        let ez = hermite_e(la + 1, lb + 3, p, pa[2], pb[2]);
                        let sp = (PI / p).sqrt();
                        let s1d = |e: &ETab, i: usize, j: usize| sp * e.get(i, j, 0);
                        let ds_a = |e: &ETab, i: usize, j: usize| {
                            2.0 * aa * s1d(e, i + 1, j)
                                - if i > 0 { (i as f64) * s1d(e, i - 1, j) } else { 0.0 }
                        };
                        let ds_b = |e: &ETab, i: usize, j: usize| {
                            2.0 * bb * s1d(e, i, j + 1)
                                - if j > 0 { (j as f64) * s1d(e, i, j - 1) } else { 0.0 }
                        };
                        let t1d = |e: &ETab, i: usize, j: usize| -> f64 {
                            let term0 = bb * (2.0 * j as f64 + 1.0) * s1d(e, i, j);
                            let term_p2 = -2.0 * bb * bb * s1d(e, i, j + 2);
                            let term_m2 = if j >= 2 {
                                -0.5 * (j * (j - 1)) as f64 * s1d(e, i, j - 2)
                            } else {
                                0.0
                            };
                            term0 + term_p2 + term_m2
                        };
                        let dt_a = |e: &ETab, i: usize, j: usize| {
                            2.0 * aa * t1d(e, i + 1, j)
                                - if i > 0 { (i as f64) * t1d(e, i - 1, j) } else { 0.0 }
                        };
                        let dt_b = |e: &ETab, i: usize, j: usize| {
                            2.0 * bb * t1d(e, i, j + 1)
                                - if j > 0 { (j as f64) * t1d(e, i, j - 1) } else { 0.0 }
                        };

                        for (ia, &[ax, ay, az]) in sa.components.iter().enumerate() {
                            for (ib, &[bx, by, bz]) in sb.components.iter().enumerate() {
                                let (mu, nu) = (sa.ao_offset + ia, sb.ao_offset + ib);
                                let ws_mn =
                                    dbl * 0.5 * (w_s[[mu, nu]] + w_s[[nu, mu]]) * cc * kab;
                                let wt_mn =
                                    dbl * 0.5 * (w_t[[mu, nu]] + w_t[[nu, mu]]) * cc * kab;
                                if ws_mn == 0.0 && wt_mn == 0.0 {
                                    continue;
                                }
                                let s = [s1d(&ex, ax, bx), s1d(&ey, ay, by), s1d(&ez, az, bz)];
                                let dsa = [ds_a(&ex, ax, bx), ds_a(&ey, ay, by), ds_a(&ez, az, bz)];
                                let dsb = [ds_b(&ex, ax, bx), ds_b(&ey, ay, by), ds_b(&ez, az, bz)];
                                let t = [t1d(&ex, ax, bx), t1d(&ey, ay, by), t1d(&ez, az, bz)];
                                let dta = [dt_a(&ex, ax, bx), dt_a(&ey, ay, by), dt_a(&ez, az, bz)];
                                let dtb = [dt_b(&ex, ax, bx), dt_b(&ey, ay, by), dt_b(&ez, az, bz)];

                                let ds_da = [
                                    dsa[0] * s[1] * s[2],
                                    s[0] * dsa[1] * s[2],
                                    s[0] * s[1] * dsa[2],
                                ];
                                let ds_db = [
                                    dsb[0] * s[1] * s[2],
                                    s[0] * dsb[1] * s[2],
                                    s[0] * s[1] * dsb[2],
                                ];
                                let dt_da = [
                                    dta[0] * s[1] * s[2] + dsa[0] * (t[1] * s[2] + s[1] * t[2]),
                                    dta[1] * s[0] * s[2] + dsa[1] * (t[0] * s[2] + s[0] * t[2]),
                                    dta[2] * s[0] * s[1] + dsa[2] * (t[0] * s[1] + s[0] * t[1]),
                                ];
                                let dt_db = [
                                    dtb[0] * s[1] * s[2] + dsb[0] * (t[1] * s[2] + s[1] * t[2]),
                                    dtb[1] * s[0] * s[2] + dsb[1] * (t[0] * s[2] + s[0] * t[2]),
                                    dtb[2] * s[0] * s[1] + dsb[2] * (t[0] * s[1] + s[0] * t[1]),
                                ];
                                for d in 0..3 {
                                    gs[[at_a, d]] += ws_mn * ds_da[d];
                                    gs[[at_b, d]] += ws_mn * ds_db[d];
                                    gt[[at_a, d]] += wt_mn * dt_da[d];
                                    gt[[at_b, d]] += wt_mn * dt_db[d];
                                }
                            }
                        }

                        let pref = -2.0 * PI / p * kab;
                        let l_sum = la + lb;
                        let ltot = l_sum + 1;
                        let mut e0_tab = [[[0.0_f64; 10]; 10]; 10];
                        let mut any_wv = false;
                        for (ia, &[ax, ay, az]) in sa.components.iter().enumerate() {
                            for (ib, &[bx, by, bz]) in sb.components.iter().enumerate() {
                                let (mu, nu) = (sa.ao_offset + ia, sb.ao_offset + ib);
                                let wv_mn =
                                    dbl * 0.5 * (w_v_nuc[[mu, nu]] + w_v_nuc[[nu, mu]]) * cc;
                                if wv_mn == 0.0 {
                                    continue;
                                }
                                any_wv = true;
                                for t in 0..=ax + bx {
                                    let wx = wv_mn * ex.get(ax, bx, t);
                                    for u in 0..=ay + by {
                                        let wxy = wx * ey.get(ay, by, u);
                                        for v in 0..=az + bz {
                                            e0_tab[t][u][v] += wxy * ez.get(az, bz, v);
                                        }
                                    }
                                }
                            }
                        }
                        if !any_wv {
                            continue;
                        }
                        let de_a = |e: &ETab, i: usize, j: usize, t: usize| {
                            2.0 * aa * e.get(i + 1, j, t)
                                - if i > 0 { (i as f64) * e.get(i - 1, j, t) } else { 0.0 }
                        };
                        let de_b = |e: &ETab, i: usize, j: usize, t: usize| {
                            2.0 * bb * e.get(i, j + 1, t)
                                - if j > 0 { (j as f64) * e.get(i, j - 1, t) } else { 0.0 }
                        };

                        let mut r_sum = [[[0.0_f64; 10]; 10]; 10];
                        for (at_c, &(rc, zc, beta_core)) in nuclei.iter().enumerate() {
                            let pc = [rp[0] - rc[0], rp[1] - rc[1], rp[2] - rc[2]];
                            let mut dc = [0.0; 3];
                            let mut accum_r = |p_eff: f64, scale: f64| {
                                let r_tab = hermite_r0_into(ltot, p_eff, pc, scale, ws);
                                for t in 0..=ltot {
                                    for u in 0..=ltot - t {
                                        for v in 0..=ltot - t - u {
                                            r_sum[t][u][v] += r_tab.get(t, u, v);
                                        }
                                    }
                                }
                                for t in 0..=l_sum {
                                    for u in 0..=l_sum - t {
                                        for v in 0..=l_sum - t - u {
                                            let e000 = e0_tab[t][u][v];
                                            if e000 != 0.0 {
                                                dc[0] -= e000 * r_tab.get(t + 1, u, v);
                                                dc[1] -= e000 * r_tab.get(t, u + 1, v);
                                                dc[2] -= e000 * r_tab.get(t, u, v + 1);
                                            }
                                        }
                                    }
                                }
                            };
                            if let Some(beta) = beta_core {
                                let z_full = zc + 2.0;
                                accum_r(p, z_full * pref);
                                let ratio = beta / (p + beta);
                                accum_r(p * ratio, -2.0 * pref * ratio.sqrt());
                            } else {
                                accum_r(p, zc * pref);
                            }
                            for d in 0..3 {
                                gvn[[at_c, d]] += dc[d];
                            }
                        }

                        let mut da_tot = [0.0; 3];
                        let mut db_tot = [0.0; 3];
                        for (ia, &[ax, ay, az]) in sa.components.iter().enumerate() {
                            for (ib, &[bx, by, bz]) in sb.components.iter().enumerate() {
                                let (mu, nu) = (sa.ao_offset + ia, sb.ao_offset + ib);
                                let wv_mn =
                                    dbl * 0.5 * (w_v_nuc[[mu, nu]] + w_v_nuc[[nu, mu]]) * cc;
                                if wv_mn == 0.0 {
                                    continue;
                                }
                                let mut da = [0.0; 3];
                                let mut db = [0.0; 3];
                                for t in 0..=ax + bx + 1 {
                                    let ex0 = ex.get(ax, bx, t);
                                    let exa = de_a(&ex, ax, bx, t);
                                    let exb = de_b(&ex, ax, bx, t);
                                    for u in 0..=ay + by + 1 {
                                        if t + u > ltot {
                                            break;
                                        }
                                        let ey0 = ey.get(ay, by, u);
                                        let eya = de_a(&ey, ay, by, u);
                                        let eyb = de_b(&ey, ay, by, u);
                                        for v in 0..=az + bz + 1 {
                                            if t + u + v > ltot {
                                                break;
                                            }
                                            let ez0 = ez.get(az, bz, v);
                                            let eza = de_a(&ez, az, bz, v);
                                            let ezb = de_b(&ez, az, bz, v);
                                            let r0 = r_sum[t][u][v];
                                            da[0] += exa * ey0 * ez0 * r0;
                                            da[1] += ex0 * eya * ez0 * r0;
                                            da[2] += ex0 * ey0 * eza * r0;
                                            db[0] += exb * ey0 * ez0 * r0;
                                            db[1] += ex0 * eyb * ez0 * r0;
                                            db[2] += ex0 * ey0 * ezb * r0;
                                        }
                                    }
                                }
                                for d in 0..3 {
                                    da_tot[d] += wv_mn * da[d];
                                    db_tot[d] += wv_mn * db[d];
                                }
                            }
                        }
                        for d in 0..3 {
                            gvn[[at_a, d]] += da_tot[d];
                            gvn[[at_b, d]] += db_tot[d];
                        }
                    }
                }
            }
        },
    );
    for (gs, gt, gvn) in parts {
        grad_s += &gs;
        grad_t += &gt;
        grad_v_nuc += &gvn;
    }

    let vc = valence_charges_for_structure(structure);
    for atom_c in 0..natoms {
        let Some((alpha_1s, b_pauli)) = hpk_params_for_atom(structure, atom_c, vc[atom_c]) else {
            continue;
        };
        let p = &structure.positions[atom_c];
        let (s_vec, ds_vec) = core_1s_overlaps_and_grad(
            &images,
            shells,
            ao2atom,
            n_ao,
            natoms,
            [p.x, p.y, p.z],
            atom_c,
            alpha_1s,
        );
        for mu in 0..n_ao {
            let mut u_mu = 0.0;
            for nu in 0..n_ao {
                u_mu += 0.5 * (w_v_hpk[[mu, nu]] + w_v_hpk[[nu, mu]]) * s_vec[nu];
            }
            let coeff = 2.0 * b_pauli * u_mu;
            if coeff == 0.0 {
                continue;
            }
            for at in 0..natoms {
                for d in 0..3 {
                    grad_v_hpk[[at, d]] += coeff * ds_vec[[mu, 3 * at + d]];
                }
            }
        }
    }

    OneElectronTermGradients {
        grad_s,
        grad_t,
        grad_v_nuc,
        grad_v_hpk,
    }
}

/// Contract a symmetric core-Hamiltonian AO weight matrix `W_h` with `dh_1e/dR` and an
/// overlap AO weight matrix `W_S` with `dS/dR` at fixed basis exponents/contractions,
/// returning a `(natoms, 3)` nuclear gradient in Hartree/Bohr.
pub(crate) fn one_electron_fixed_gradient(
    structure: &Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    w_h: &Array2<f64>,
    w_s: &Array2<f64>,
) -> Array2<f64> {
    let terms = one_electron_term_gradients(structure, shells, ao2atom, w_s, w_h, w_h, w_h);
    &terms.grad_s + &terms.grad_t + &terms.grad_v_nuc + &terms.grad_v_hpk
}

// ---------------------------------------------------------------------------------------
// Deliverable 2: Symmetric-orthogonalization / external-space frame connection
// ---------------------------------------------------------------------------------------

/// Pull back a Lagrangian / generalized density `x_bar` with respect to the symmetric
/// orthogonalizer `X = S^{-1/2}` (`dE = Tr[x_bar^T dX]`) to the effective AO overlap-derivative
/// weight matrix `W_S` such that `Tr[W_S dS] = Tr[x_bar^T d(S^{-1/2})]` via Daleckii-Krein
/// divided differences `-1 / (sqrt(lam_i) * sqrt(lam_j) * (sqrt(lam_i) + sqrt(lam_j)))`.
pub(crate) fn sym_orth_lagrangian_to_w_s(s: &Array2<f64>, x_bar: &Array2<f64>) -> Array2<f64> {
    let n = s.nrows();
    let s_dm = DMatrix::from_fn(n, n, |i, j| 0.5 * (s[[i, j]] + s[[j, i]]));
    let eig = nalgebra::SymmetricEigen::new(s_dm);
    let u = &eig.eigenvectors;
    let sqrt_lam: Vec<f64> =
        (0..n).map(|k| eig.eigenvalues[k].max(1e-12).sqrt()).collect();
    let xb_sym = DMatrix::from_fn(n, n, |i, j| 0.5 * (x_bar[[i, j]] + x_bar[[j, i]]));
    let ut_xb_u = u.transpose() * xb_sym * u;
    let mid = DMatrix::from_fn(n, n, |i, j| {
        let denom = sqrt_lam[i] * sqrt_lam[j] * (sqrt_lam[i] + sqrt_lam[j]);
        -ut_xb_u[(i, j)] / denom
    });
    let w_dm = u * mid * u.transpose();
    Array2::from_shape_fn((n, n), |(i, j)| 0.5 * (w_dm[(i, j)] + w_dm[(j, i)]))
}

/// Pull back a Lagrangian with respect to the orthogonalized external space `Q(S)` (and
/// optionally its unnormalized metric `M_Q(S) = Q_0(S)^T S Q_0(S)`) in the enlarged basis:
///   `S_0 = E^T S E`,
///   `Q_0 = T - E S_0^{-1} E^T S T`,
///   `M_Q = Q_0^T S Q_0 = T^T S Q_0`,
///   `Q   = Q_0 M_Q^{-1/2}`,
/// returning the symmetric AO overlap-derivative weight `W_S` such that
/// `Tr[W_S dS] = Tr[q_bar^T dQ] + Tr[m_q_bar^T dM_Q]`.
pub(crate) fn external_frame_lagrangian_to_w_s(
    s: &Array2<f64>,
    embed: &Array2<f64>,
    trial: &Array2<f64>,
    q_bar: &Array2<f64>,
    m_q_bar_opt: Option<&Array2<f64>>,
) -> Array2<f64> {
    let n = s.nrows();
    let n_ref = embed.ncols();
    let n_ext = trial.ncols();
    let s_dm = DMatrix::from_fn(n, n, |i, j| 0.5 * (s[[i, j]] + s[[j, i]]));
    let e_dm = DMatrix::from_fn(n, n_ref, |i, j| embed[[i, j]]);
    let t_dm = DMatrix::from_fn(n, n_ext, |i, j| trial[[i, j]]);
    let qb_dm = DMatrix::from_fn(n, n_ext, |i, j| q_bar[[i, j]]);

    let s0 = e_dm.transpose() * &s_dm * &e_dm;
    let s0_inv = s0.try_inverse().expect("reference overlap S_0 invertible");
    let proj_coeff = &s0_inv * (e_dm.transpose() * &s_dm * &t_dm);
    let q0_a = &t_dm - &e_dm * &proj_coeff;
    let mut q0 = q0_a.clone();
    let resid_rhs = e_dm.transpose() * &s_dm * &q0;
    q0 -= &e_dm * (&s0_inv * resid_rhs);

    let mq_raw = q0.transpose() * &s_dm * &q0;
    let mq = DMatrix::from_fn(n_ext, n_ext, |i, j| 0.5 * (mq_raw[(i, j)] + mq_raw[(j, i)]));
    let eig_q = nalgebra::SymmetricEigen::new(mq);
    let uq = &eig_q.eigenvectors;
    let sqrt_lam: Vec<f64> =
        (0..n_ext).map(|k| eig_q.eigenvalues[k].max(1e-10).sqrt()).collect();
    let y_dm = uq
        * DMatrix::from_diagonal(&nalgebra::DVector::from_fn(n_ext, |k, _| 1.0 / sqrt_lam[k]))
        * uq.transpose();

    let q1 = &q0 * &y_dm;
    let resid_q1 = &s0_inv * (e_dm.transpose() * &s_dm * &q1);
    let q2 = &q1 - &e_dm * resid_q1;
    let mq_ref_raw = q2.transpose() * &s_dm * &q2;
    let mq_ref = DMatrix::from_fn(n_ext, n_ext, |i, j| 0.5 * (mq_ref_raw[(i, j)] + mq_ref_raw[(j, i)]));
    let corr_q = DMatrix::from_fn(n_ext, n_ext, |i, j| {
        (if i == j { 1.5 } else { 0.0 }) - 0.5 * mq_ref[(i, j)]
    });

    // Pull back through q_final = q2 * corr_q, where corr_q = 1.5 I - 0.5 (q2^T S q2)_sym
    let q2_qt_qb = q2.transpose() * &qb_dm;
    let corr_q_bar = DMatrix::from_fn(n_ext, n_ext, |i, j| 0.5 * (q2_qt_qb[(i, j)] + q2_qt_qb[(j, i)]));
    let mq_ref_bar = -0.5 * corr_q_bar;
    let q2_bar = &qb_dm * &corr_q + 2.0 * (&s_dm * &q2 * &mq_ref_bar);
    let mut w_dm = &q2 * &mq_ref_bar * q2.transpose();

    // Pull back through q2 = (I - E S0^{-1} E^T S) q1
    let z_e2 = &e_dm * (&s0_inv * (e_dm.transpose() * &q2_bar));
    let q1_bar = &q2_bar - &s_dm * &z_e2;
    w_dm += -0.5 * (&q2 * z_e2.transpose() + &z_e2 * q2.transpose());

    let qt_qb = q0.transpose() * &q1_bar;
    let y_bar_sym = DMatrix::from_fn(n_ext, n_ext, |i, j| 0.5 * (qt_qb[(i, j)] + qt_qb[(j, i)]));
    let ut_yb_u = uq.transpose() * y_bar_sym * uq;
    let mid_q = DMatrix::from_fn(n_ext, n_ext, |i, j| {
        let denom = sqrt_lam[i] * sqrt_lam[j] * (sqrt_lam[i] + sqrt_lam[j]);
        -ut_yb_u[(i, j)] / denom
    });
    let mut mq_bar_tot = uq * mid_q * uq.transpose();
    if let Some(mqb) = m_q_bar_opt {
        for i in 0..n_ext {
            for j in 0..n_ext {
                mq_bar_tot[(i, j)] += 0.5 * (mqb[[i, j]] + mqb[[j, i]]);
            }
        }
    }
    let q0_bar = &q1_bar * &y_dm + 2.0 * (&s_dm * &q0 * &mq_bar_tot);
    let mut w_dm_q0 = &q0 * mq_bar_tot * q0.transpose();
    // Pull back q0 = (I - E S0^{-1} E^T S) q0_a
    let z_e0 = &e_dm * (&s0_inv * (e_dm.transpose() * &q0_bar));
    let q0_a_bar = &q0_bar - &s_dm * &z_e0;
    w_dm_q0 += -0.5 * (&q0 * z_e0.transpose() + &z_e0 * q0.transpose());
    // Pull back q0_a = T - E S0^{-1} E^T S T
    let z_e = &e_dm * (&s0_inv * (e_dm.transpose() * &q0_a_bar));
    w_dm += w_dm_q0 - 0.5 * (&q0_a * z_e.transpose() + &z_e * q0_a.transpose());
    Array2::from_shape_fn((n, n), |(i, j)| 0.5 * (w_dm[(i, j)] + w_dm[(j, i)]))
}

// ---------------------------------------------------------------------------------------
// Deliverable 3: q-vSZP basis-parameter chain rule (1e + RI + confinement)
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct Dual {
    v: f64,
    d: f64,
}

impl Dual {
    #[inline]
    fn cst(v: f64) -> Self {
        Self { v, d: 0.0 }
    }
    #[inline]
    fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return Self::cst(1.0);
        }
        if p == 1.0 {
            return self;
        }
        Self {
            v: self.v.powf(p),
            d: if self.d == 0.0 {
                0.0
            } else {
                p * self.v.powf(p - 1.0) * self.d
            },
        }
    }
    #[inline]
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        Self { v: s, d: 0.5 * self.d / s }
    }
    #[inline]
    fn inv_sqrt(self) -> Self {
        let s = self.v.sqrt();
        Self {
            v: 1.0 / s,
            d: -0.5 * self.d / (s * self.v),
        }
    }
    #[inline]
    fn exp(self) -> Self {
        let ev = self.v.exp();
        Self { v: ev, d: ev * self.d }
    }
    #[inline]
    fn erf(self) -> Self {
        let dv = (2.0 / PI.sqrt()) * (-self.v * self.v).exp();
        Self {
            v: libm::erf(self.v),
            d: dv * self.d,
        }
    }
    #[inline]
    fn max(self, lo: f64) -> Self {
        if self.v > lo { self } else { Self::cst(lo) }
    }
    #[inline]
    fn min(self, hi: f64) -> Self {
        if self.v < hi { self } else { Self::cst(hi) }
    }
    #[inline]
    fn clamp(self, lo: f64, hi: f64) -> Self {
        if self.v <= lo {
            Self::cst(lo)
        } else if self.v >= hi {
            Self::cst(hi)
        } else {
            self
        }
    }
}

impl std::ops::Add for Dual {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self { v: self.v + rhs.v, d: self.d + rhs.d }
    }
}
impl std::ops::Sub for Dual {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self { v: self.v - rhs.v, d: self.d - rhs.d }
    }
}
impl std::ops::Mul for Dual {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d: self.d * rhs.v + self.v * rhs.d,
        }
    }
}
impl std::ops::Div for Dual {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self {
            v: self.v / rhs.v,
            d: (self.d * rhs.v - self.v * rhs.d) / (rhs.v * rhs.v),
        }
    }
}

#[derive(Clone, Debug)]
struct DualShell {
    exps: Vec<Dual>,
    coeffs: Vec<Dual>,
}

fn dual_shell_self_overlap(l: usize, exps: &[Dual], coeffs: &[Dual]) -> Dual {
    let power = (l as f64) + 1.5;
    let mut s = Dual::cst(0.0);
    for i in 0..exps.len() {
        let ai = exps[i];
        let ci = coeffs[i];
        s = s + ci * ci * (Dual::cst(2.0) * ai).powf(-power);
        for j in (i + 1)..exps.len() {
            s = s + Dual::cst(2.0) * ci * coeffs[j] * (ai + exps[j]).powf(-power);
        }
    }
    s
}

fn dual_shell_cross_overlap(
    l: usize,
    exps_a: &[Dual],
    coeffs_a: &[Dual],
    exps_b: &[Dual],
    coeffs_b: &[Dual],
) -> Dual {
    let power = (l as f64) + 1.5;
    let mut s = Dual::cst(0.0);
    for (&ai, &ci) in exps_a.iter().zip(coeffs_a.iter()) {
        for (&aj, &cj) in exps_b.iter().zip(coeffs_b.iter()) {
            s = s + ci * cj * (ai + aj).powf(-power);
        }
    }
    s
}

fn dual_condense_eri_shell(ds: &DualShell, l: usize, heavy_system: bool) -> DualShell {
    let target_len = if heavy_system {
        if l >= 2 { 2 } else { 3 }
    } else {
        4
    };
    if ds.exps.len() <= target_len {
        return ds.clone();
    }
    let s_orig = dual_shell_self_overlap(l, &ds.exps, &ds.coeffs);
    let mut exps = ds.exps.clone();
    let mut coeffs = ds.coeffs.clone();
    let l_f = l as f64;
    let power = 0.5 * l_f + 0.75;
    while exps.len() > target_len {
        let merge_idx = if (exps[0].v > 20.0 && exps[1].v > 20.0)
            || (heavy_system && coeffs[0].v * coeffs[1].v > 0.0)
        {
            Some(0usize)
        } else if heavy_system && exps.len() > 2 && coeffs[1].v * coeffs[2].v > 0.0 {
            Some(1usize)
        } else {
            None
        };
        let Some(idx) = merge_idx else {
            break;
        };
        let a0 = exps[idx];
        let a1 = exps[idx + 1];
        let c0 = coeffs[idx];
        let c1 = coeffs[idx + 1];
        let w0 = c0 * a0.powf(-power);
        let w1 = c1 * a1.powf(-power);
        let w0_abs = Dual {
            v: w0.v.abs(),
            d: if w0.v >= 0.0 { w0.d } else { -w0.d },
        };
        let w1_abs = Dual {
            v: w1.v.abs(),
            d: if w1.v >= 0.0 { w1.d } else { -w1.d },
        };
        let w_abs = w0_abs + w1_abs;
        if w_abs.v <= 1e-20 {
            exps.remove(idx);
            coeffs.remove(idx);
            continue;
        }
        let ln_a0 = Dual {
            v: a0.v.ln(),
            d: a0.d / a0.v,
        };
        let ln_a1 = Dual {
            v: a1.v.ln(),
            d: a1.d / a1.v,
        };
        let ratio = (w0_abs * ln_a0 + w1_abs * ln_a1) / w_abs;
        let ev = ratio.v.exp();
        let a_eff = Dual {
            v: ev,
            d: ev * ratio.d,
        };
        let s01 = (Dual::cst(2.0) * (a0 * a1).sqrt() / (a0 + a1)).powf(l_f + 1.5);
        let norm_sq_raw = w0 * w0 + w1 * w1 + Dual::cst(2.0) * w0 * w1 * s01;
        let norm_sq = if norm_sq_raw.v > 0.0 {
            norm_sq_raw
        } else {
            Dual::cst(0.0)
        };
        let sign = if w0.v + w1.v >= 0.0 { 1.0 } else { -1.0 };
        let c_eff = Dual::cst(sign) * a_eff.powf(power) * norm_sq.sqrt();
        exps.remove(idx);
        coeffs.remove(idx);
        exps[idx] = a_eff;
        coeffs[idx] = c_eff;
    }
    if exps.len() < ds.exps.len() {
        let s_new = dual_shell_self_overlap(l, &exps, &coeffs);
        if s_orig.v > 0.0 && s_new.v > 0.0 {
            let scale = (s_orig / s_new).sqrt();
            for c in &mut coeffs {
                *c = *c * scale;
            }
        }
    }
    DualShell { exps, coeffs }
}

/// Analytical derivative of `q_eff[atom]` with respect to nuclear coordinates `R[moved_atom, dir]`,
/// returned as an array of shape `(natoms, natoms, 3)` indexed as `dq_eff[[atom, moved_atom, dir]]`,
/// together with `q_eff[atom]`.
pub(crate) fn qvszp_q_eff_and_nuclear_grad(
    structure: &Structure,
) -> Result<(Vec<f64>, Vec<Vec<[f64; 3]>>)> {
    let natoms = structure.natoms;
    let model = Model::from_gxtb_tables(structure)?;
    let mut cache = RuntimeCache::new(natoms);
    let positions = Array2::from_shape_fn((natoms, 3), |(i, d)| match d {
        0 => structure.positions[i].x,
        1 => structure.positions[i].y,
        _ => structure.positions[i].z,
    });
    // Match Model::descriptor_basis_for_structure: the descriptor's EEQ and
    // q-vSZP coordination numbers share the same fixed-cell image list.
    let translations = if structure.periodic == mctc::io::PeriodicBoundary::None {
        Array2::zeros((1, 3))
    } else {
        gxtb_lattice_translations(structure, D4S_REV_CN_CUTOFF)?
    };
    let eeq = model.solve_eeqbc_with_derivatives_for_structure(
        structure,
        ChargeEquilibrationInput {
            positions: positions.view(),
            translations: translations.view(),
            external_potential: None,
            total_charge: structure.total_charge,
        },
        &mut cache,
    )?;
    let (cn_qvszp, dcndr, _) =
        qvszp_coordination_numbers_with_derivatives(structure, translations.view())?;
    let dqdr = &eeq.dqdr;
    let params = gxtb_qvszp_effective_charge_parameters();

    let mut q_eff = vec![0.0; natoms];
    let mut dq_eff = vec![vec![[0.0; 3]; natoms]; natoms];
    for atom in 0..natoms {
        let z = structure.elements[atom] as usize;
        let param = params[z - 1];
        let q_a = eeq.charges[atom];
        let cn_a = cn_qvszp[atom];
        q_eff[atom] = qvszp_effective_charge(q_a, cn_a, q_a, param);
        let deff = qvszp_effective_charge_derivatives(q_a, cn_a, q_a, param)?;
        let dq_coeff = deff.charge + deff.eeqbc_charge;
        let dcn_coeff = deff.coordination_number;
        for moved in 0..natoms {
            for dir in 0..3 {
                dq_eff[atom][moved][dir] =
                    dq_coeff * dqdr[[dir, moved, atom]] + dcn_coeff * dcndr[[dir, moved, atom]];
            }
        }
    }
    Ok((q_eff, dq_eff))
}

/// Differentiate a shell with parameter sensitivities `(dot_exps, dot_coeffs)` into a list of
/// tangential `ShellSpec`s whose sum represents `d|sh>/dq_eff`.
fn tangent_shells_for_param_deriv(
    sh: &ShellSpec,
    dot_exps: &[f64],
    dot_coeffs: &[f64],
) -> Vec<ShellSpec> {
    let mut out = Vec::new();
    if dot_coeffs.iter().any(|&v| v != 0.0) {
        let mut s_dc = sh.clone();
        s_dc.coefficients = dot_coeffs.to_vec();
        out.push(s_dc);
    }
    if dot_exps.iter().any(|&v| v != 0.0) {
        let neg_da_c: Vec<f64> = sh
            .coefficients
            .iter()
            .zip(dot_exps.iter())
            .map(|(&c, &da)| -da * c)
            .collect();
        for dir in 0..3 {
            let comps: Vec<[usize; 3]> = sh
                .components
                .iter()
                .map(|&[lx, ly, lz]| match dir {
                    0 => [lx + 2, ly, lz],
                    1 => [lx, ly + 2, lz],
                    _ => [lx, ly, lz + 2],
                })
                .collect();
            out.push(ShellSpec {
                ao_offset: sh.ao_offset,
                center: sh.center,
                l: sh.l + 2,
                exponents: sh.exponents.clone(),
                coefficients: neg_da_c.clone(),
                components: comps,
            });
        }
    }
    out
}

fn build_all_dual_shells_for_q_eff(
    structure: &Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    q_eff: &[f64],
) -> Result<(
    Vec<(Vec<f64>, Vec<f64>)>,
    Vec<(Vec<f64>, Vec<f64>)>,
    Vec<(Vec<f64>, Vec<f64>)>,
)> {
    let deriv_cgtos = qvszp_descriptor_derivative_cgtos(structure, q_eff, false)?;
    let mut shell_dots: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(shells.len());

    // 1 & 2. Native and external shells per atom in exact `one_electron_from_basis` order.
    let mut sh_cursor = 0usize;
    for (atom, atom_cgtos) in deriv_cgtos.iter().enumerate() {
        let z = structure.elements[atom].atomic_number();
        let nsh_atom = NSHELL[(z - 1) as usize];
        let mut native_dual_coeffs: Vec<Vec<Dual>> = Vec::with_capacity(nsh_atom);
        let mut last_p_local = None;
        for local_sh in 0..nsh_atom {
            let sh = &shells[sh_cursor];
            let d_cgto = &atom_cgtos[local_sh];
            if sh.l == 1 {
                last_p_local = Some(local_sh);
            }
            let coeffs: Vec<Dual> = sh
                .coefficients
                .iter()
                .zip(d_cgto.coefficients.iter())
                .map(|(&c_norm, &dc_norm)| Dual {
                    v: c_norm,
                    d: dc_norm,
                })
                .collect();
            shell_dots.push((
                vec![0.0; sh.exponents.len()],
                coeffs.iter().map(|c| c.d).collect(),
            ));
            native_dual_coeffs.push(coeffs);
            sh_cursor += 1;
        }
        let ref_local = if z <= 2 {
            0
        } else if z <= 10 {
            1
        } else if let Some(p) = last_p_local {
            p
        } else {
            nsh_atom - 1
        };
        while sh_cursor < shells.len() && ao2atom[shells[sh_cursor].ao_offset] == atom {
            let ext_sh = &shells[sh_cursor];
            if ext_sh.l == 1 && ext_sh.exponents.len() == 2 {
                let ref_coeffs = &native_dual_coeffs[ref_local];
                let len = ref_coeffs.len();
                let i0 = len.saturating_sub(3);
                let i1 = len.saturating_sub(2);
                let idxs = if i0 < i1 { [i0, i1] } else { [0, 0] };
                let a0 = ext_sh.exponents[0];
                let a1 = ext_sh.exponents[1];
                let raw_cp = [
                    ref_coeffs[idxs[0]] * Dual::cst(a0.sqrt()),
                    ref_coeffs[idxs[1]] * Dual::cst(a1.sqrt()),
                ];
                let mut norm_sq = Dual::cst(0.0);
                for (i, &ai) in [a0, a1].iter().enumerate() {
                    for (j, &aj) in [a0, a1].iter().enumerate() {
                        let p = ai + aj;
                        let s_p = (0.5 / p) * (PI / p).powf(1.5);
                        norm_sq = norm_sq + raw_cp[i] * raw_cp[j] * Dual::cst(s_p);
                    }
                }
                let inv_norm = norm_sq.inv_sqrt();
                let cp = [raw_cp[0] * inv_norm, raw_cp[1] * inv_norm];
                shell_dots.push((vec![0.0, 0.0], vec![cp[0].d, cp[1].d]));
            } else {
                shell_dots.push((
                    vec![0.0; ext_sh.exponents.len()],
                    vec![0.0; ext_sh.coefficients.len()],
                ));
            }
            sh_cursor += 1;
        }
    }

    // 3. ERI shells via dual_condense_eri_shell
    let heavy_atoms = eri_heavy_atoms(structure);
    let mut eri_dots: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(shells.len());
    let mut eri_dual_shells: Vec<DualShell> = Vec::with_capacity(shells.len());
    for (idx, sh) in shells.iter().enumerate() {
        let ds = DualShell {
            exps: sh
                .exponents
                .iter()
                .zip(shell_dots[idx].0.iter())
                .map(|(&v, &d)| Dual { v, d })
                .collect(),
            coeffs: sh
                .coefficients
                .iter()
                .zip(shell_dots[idx].1.iter())
                .map(|(&v, &d)| Dual { v, d })
                .collect(),
        };
        let heavy = heavy_atoms[ao2atom[sh.ao_offset]];
        let cond = dual_condense_eri_shell(&ds, sh.l, heavy);
        eri_dots.push((
            cond.exps.iter().map(|e| e.d).collect(),
            cond.coeffs.iter().map(|c| c.d).collect(),
        ));
        eri_dual_shells.push(cond);
    }

    // 4. Auxiliary shells via Dual progression of build_ri_aux_layout
    let (eri_shells, _) = ri_eri_shells(structure, shells, ao2atom)?;
    let mut aux_dots: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    for atom in 0..structure.natoms {
        let atom_sh: Vec<usize> = (0..eri_shells.len())
            .filter(|&ish| ao2atom[eri_shells[ish].ao_offset] == atom)
            .collect();
        if atom_sh.is_empty() {
            continue;
        }
        let mut atom_aux: Vec<(usize, Vec<Dual>, Vec<Dual>)> = Vec::new();
        let mut min_exp = Dual::cst(f64::INFINITY);
        let mut max_l = 0usize;
        for &ish in &atom_sh {
            max_l = max_l.max(eri_shells[ish].l);
            for &e in &eri_dual_shells[ish].exps {
                if e.v > 0.0 && e.v < min_exp.v {
                    min_exp = e;
                }
            }
        }
        let mut try_push_aux = |l_aux: usize, exps: Vec<Dual>, norm_coeffs: Vec<Dual>| {
            let duplicate = atom_aux.iter().any(|(ex_l, ex_e, ex_c)| {
                *ex_l == l_aux
                    && dual_shell_cross_overlap(l_aux, ex_e, ex_c, &exps, &norm_coeffs).v.abs()
                        > 0.88
            });
            if !duplicate {
                aux_dots.push((
                    exps.iter().map(|e| e.d).collect(),
                    norm_coeffs.iter().map(|c| c.d).collect(),
                ));
                atom_aux.push((l_aux, exps, norm_coeffs));
            }
        };
        for ia in 0..atom_sh.len() {
            let sh_a = &eri_dual_shells[atom_sh[ia]];
            let l_a = eri_shells[atom_sh[ia]].l;
            for ib in 0..=ia {
                let sh_b = &eri_dual_shells[atom_sh[ib]];
                let l_b = eri_shells[atom_sh[ib]].l;
                let mut pairs = Vec::with_capacity(sh_a.exps.len() * sh_b.exps.len());
                for (&ea, &ca) in sh_a.exps.iter().zip(&sh_a.coeffs) {
                    for (&eb, &cb) in sh_b.exps.iter().zip(&sh_b.coeffs) {
                        let c = ca * cb;
                        if c.v.abs() > 1e-12 {
                            pairs.push((ea + eb, c));
                        }
                    }
                }
                if pairs.is_empty() {
                    continue;
                }
                pairs.sort_by(|a, b| {
                    a.0.v
                        .partial_cmp(&b.0.v)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut exps: Vec<Dual> = Vec::with_capacity(pairs.len());
                let mut coeffs: Vec<Dual> = Vec::with_capacity(pairs.len());
                for (e, c) in pairs {
                    if let Some(&last_e) = exps.last() {
                        if ((e.v - last_e.v) / e.v.max(1e-12)).abs() < 1e-4 {
                            let last_c = coeffs.last_mut().unwrap();
                            *last_c = *last_c + c;
                            continue;
                        }
                    }
                    exps.push(e);
                    coeffs.push(c);
                }
                let l_sum = l_a + l_b;
                let target_ls: &[usize] = match l_sum {
                    0 => &[0],
                    1 => &[1],
                    2 => &[2],
                    3 => &[3],
                    _ => {
                        if l_sum % 2 == 0 {
                            &[0, 2]
                        } else {
                            &[1, 3]
                        }
                    }
                };
                for &l_aux in target_ls {
                    if max_l <= 1 && ia != ib && l_aux >= 2 {
                        continue;
                    }
                    if max_l <= 2 && l_aux >= 3 {
                        continue;
                    }
                    let s_self = dual_shell_self_overlap(l_aux, &exps, &coeffs);
                    if s_self.v <= 1e-24 || !s_self.v.is_finite() {
                        continue;
                    }
                    let inv_norm = s_self.inv_sqrt();
                    let norm_coeffs: Vec<Dual> = coeffs.iter().map(|&c| c * inv_norm).collect();
                    try_push_aux(l_aux, exps.clone(), norm_coeffs);
                }
            }
        }
        if min_exp.v.is_finite() && min_exp.v > 0.0 {
            for &mult in &[1.3, 3.0, 7.0] {
                let e = min_exp * Dual::cst(mult);
                let s = dual_shell_self_overlap(0, &[e], &[Dual::cst(1.0)]);
                if s.v > 0.0 {
                    try_push_aux(0, vec![e], vec![s.inv_sqrt()]);
                }
            }
            for &mult in &[1.5, 3.8] {
                let e = min_exp * Dual::cst(mult);
                let s = dual_shell_self_overlap(1, &[e], &[Dual::cst(1.0)]);
                if s.v > 0.0 {
                    try_push_aux(1, vec![e], vec![s.inv_sqrt()]);
                }
            }
            if max_l >= 2 {
                let e = min_exp * Dual::cst(2.0);
                let s = dual_shell_self_overlap(2, &[e], &[Dual::cst(1.0)]);
                if s.v > 0.0 {
                    try_push_aux(2, vec![e], vec![s.inv_sqrt()]);
                }
            }
        }
    }

    Ok((shell_dots, eri_dots, aux_dots))
}

fn one_electron_param_derivative_all_atoms(
    structure: &Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    shell_dots: &[(Vec<f64>, Vec<f64>)],
    w_s: &Array2<f64>,
    w_h: &Array2<f64>,
    de_dq: &mut [f64],
) {
    let n_ao = w_s.nrows();
    let nuclei = nuclei_for_structure(structure);
    let images = MinimumImage::new(structure);
    let tan_shells: Vec<Vec<ShellSpec>> = shells
        .iter()
        .zip(shell_dots.iter())
        .map(|(sh, (de, dc))| tangent_shells_for_param_deriv(sh, de, dc))
        .collect();
    let natoms = structure.natoms;
    let parts = par_fold(
        shells.len(),
        || vec![0.0_f64; natoms],
        |loc_dq, ish, ws| {
            let tan_i = &tan_shells[ish];
            let at_i = ao2atom[shells[ish].ao_offset];
            for jsh in 0..=ish {
                let tan_j = &tan_shells[jsh];
                if tan_i.is_empty() && tan_j.is_empty() {
                    continue;
                }
                let at_j = ao2atom[shells[jsh].ao_offset];
                let dbl = if ish == jsh { 1.0 } else { 2.0 };
                let mut eval_pair = |sa: &ShellSpec, sb: &ShellSpec| -> f64 {
                    let (la, lb) = (sa.l, sb.l);
                    let ab = images.displacement(sa.center, sb.center);
                    let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                    let mut pair_sum = 0.0;
                    for (&aa, &ca) in sa.exponents.iter().zip(sa.coefficients.iter()) {
                        for (&bb, &cb) in sb.exponents.iter().zip(sb.coefficients.iter()) {
                            let cc = ca * cb;
                            if cc == 0.0 {
                                continue;
                            }
                            let p = aa + bb;
                            let mu_red = aa * bb / p;
                            let kab = (-mu_red * ab2).exp();
                            if (cc * kab).abs() < 1e-18 {
                                continue;
                            }
                            let rp = [
                                sa.center[0] - bb * ab[0] / p,
                                sa.center[1] - bb * ab[1] / p,
                                sa.center[2] - bb * ab[2] / p,
                            ];
                            let pa = [
                                rp[0] - sa.center[0],
                                rp[1] - sa.center[1],
                                rp[2] - sa.center[2],
                            ];
                            let pb = [aa * ab[0] / p, aa * ab[1] / p, aa * ab[2] / p];
                            let ex = hermite_e(la, lb + 2, p, pa[0], pb[0]);
                            let ey = hermite_e(la, lb + 2, p, pa[1], pb[1]);
                            let ez = hermite_e(la, lb + 2, p, pa[2], pb[2]);
                            let sp = (PI / p).sqrt();
                            let s1d = |e: &ETab, i: usize, j: usize| sp * e.get(i, j, 0);
                            let t1d = |e: &ETab, i: usize, j: usize| -> f64 {
                                let term0 = bb * (2.0 * j as f64 + 1.0) * s1d(e, i, j);
                                let term_p2 = -2.0 * bb * bb * s1d(e, i, j + 2);
                                let term_m2 = if j >= 2 {
                                    -0.5 * (j * (j - 1)) as f64 * s1d(e, i, j - 2)
                                } else {
                                    0.0
                                };
                                term0 + term_p2 + term_m2
                            };
                            let mut e0_tab = [[[0.0_f64; 10]; 10]; 10];
                            let mut any_wh = false;
                            for (ia, &[ax, ay, az]) in sa.components.iter().enumerate() {
                                for (ib, &[bx, by, bz]) in sb.components.iter().enumerate() {
                                    let (mu, nu) = (sa.ao_offset + ia, sb.ao_offset + ib);
                                    let ws_mn = 0.5 * (w_s[[mu, nu]] + w_s[[nu, mu]]);
                                    let wh_mn = 0.5 * (w_h[[mu, nu]] + w_h[[nu, mu]]);
                                    let sx = s1d(&ex, ax, bx);
                                    let sy = s1d(&ey, ay, by);
                                    let sz = s1d(&ez, az, bz);
                                    let tx = t1d(&ex, ax, bx);
                                    let ty = t1d(&ey, ay, by);
                                    let tz = t1d(&ez, az, bz);
                                    pair_sum += ws_mn * cc * kab * sx * sy * sz;
                                    pair_sum += wh_mn
                                        * cc
                                        * kab
                                        * (tx * sy * sz + sx * ty * sz + sx * sy * tz);
                                    if wh_mn != 0.0 {
                                        any_wh = true;
                                        let w_c = wh_mn * cc;
                                        for t in 0..=ax + bx {
                                            let vx = w_c * ex.get(ax, bx, t);
                                            for u in 0..=ay + by {
                                                let vxy = vx * ey.get(ay, by, u);
                                                for v in 0..=az + bz {
                                                    e0_tab[t][u][v] += vxy * ez.get(az, bz, v);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if !any_wh {
                                continue;
                            }
                            let pref = -2.0 * PI / p * kab;
                            let ltot = la + lb;
                            for &(rc, zc, beta_core) in &nuclei {
                                let pc = [rp[0] - rc[0], rp[1] - rc[1], rp[2] - rc[2]];
                                let mut add_v = |p_eff: f64, scale: f64| {
                                    let r_tab = hermite_r0_into(ltot, p_eff, pc, scale, ws);
                                    for t in 0..=ltot {
                                        for u in 0..=ltot - t {
                                            for v in 0..=ltot - t - u {
                                                let e0 = e0_tab[t][u][v];
                                                if e0 != 0.0 {
                                                    pair_sum += e0 * r_tab.get(t, u, v);
                                                }
                                            }
                                        }
                                    }
                                };
                                if let Some(beta) = beta_core {
                                    add_v(p, (zc + 2.0) * pref);
                                    let ratio = beta / (p + beta);
                                    add_v(p * ratio, -2.0 * pref * ratio.sqrt());
                                } else {
                                    add_v(p, zc * pref);
                                }
                            }
                        }
                    }
                    pair_sum
                };
                for ti in tan_i {
                    loc_dq[at_i] += dbl * eval_pair(ti, &shells[jsh]);
                }
                for tj in tan_j {
                    loc_dq[at_j] += dbl * eval_pair(&shells[ish], tj);
                }
            }
        },
    );
    for part in parts {
        for a in 0..natoms {
            de_dq[a] += part[a];
        }
    }

    // HPK core projector parameter derivative via Dual evaluation of core_1s_overlaps
    let vc = valence_charges_for_structure(structure);
    for atom_c in 0..structure.natoms {
        let Some((alpha_1s, b_pauli)) = hpk_params_for_atom(structure, atom_c, vc[atom_c]) else {
            continue;
        };
        let norm_1s = (2.0 * alpha_1s / PI).powf(0.75);
        let p_c = &structure.positions[atom_c];
        let rc = [p_c.x, p_c.y, p_c.z];
        let mut s_vec = vec![0.0; n_ao];
        let mut ds_dq = vec![0.0; n_ao];
        for (idx, sh) in shells.iter().enumerate() {
            let (ref dot_exps, ref dot_coeffs) = shell_dots[idx];
            let [dx, dy, dz] = images.displacement(sh.center, rc);
            let r2 = dx * dx + dy * dy + dz * dz;
            for (ic, &[lx, ly, lz]) in sh.components.iter().enumerate() {
                let mu = sh.ao_offset + ic;
                let mut sum_d = Dual::cst(0.0);
                for k in 0..sh.exponents.len() {
                    let aa = Dual { v: sh.exponents[k], d: dot_exps[k] };
                    let ca = Dual { v: sh.coefficients[k], d: dot_coeffs[k] };
                    let p = aa + Dual::cst(alpha_1s);
                    let mu_red = aa * Dual::cst(alpha_1s) / p;
                    let kab_v = (-mu_red.v * r2).exp();
                    let kab = Dual { v: kab_v, d: -r2 * mu_red.d * kab_v };
                    let s0 = (Dual::cst(PI) / p).powf(1.5) * kab;
                    let ratio = Dual::cst(-alpha_1s) / p;
                    let fx = (ratio * Dual::cst(dx)).powf(lx as f64);
                    let fy = (ratio * Dual::cst(dy)).powf(ly as f64);
                    let fz = (ratio * Dual::cst(dz)).powf(lz as f64);
                    sum_d = sum_d + ca * Dual::cst(norm_1s) * s0 * fx * fy * fz;
                }
                s_vec[mu] = sum_d.v;
                ds_dq[mu] = sum_d.d;
            }
        }
        for mu in 0..n_ao {
            if ds_dq[mu] == 0.0 {
                continue;
            }
            let mut u_mu = 0.0;
            for nu in 0..n_ao {
                u_mu += 0.5 * (w_h[[mu, nu]] + w_h[[nu, mu]]) * s_vec[nu];
            }
            de_dq[ao2atom[mu]] += 2.0 * b_pauli * ds_dq[mu] * u_mu;
        }
    }
}

fn ri_param_derivative_all_atoms(
    structure: &Structure,
    eri_shells: &[ShellSpec],
    ao2atom: &[usize],
    eri_dots: &[(Vec<f64>, Vec<f64>)],
    aux: &RiAuxLayout,
    aux_dots: &[(Vec<f64>, Vec<f64>)],
    works: &[Option<ChanWork>],
    pl: &PairList,
    n_ao: usize,
    omega: f64,
    de_dq: &mut [f64],
) {
    let natoms = structure.natoms;
    let npair = n_ao * (n_ao + 1) / 2;
    let images = MinimumImage::new(structure);
    let tan_eri: Vec<Vec<ShellSpec>> = eri_shells
        .iter()
        .zip(eri_dots.iter())
        .map(|(sh, (de, dc))| tangent_shells_for_param_deriv(sh, de, dc))
        .collect();
    let tan_aux: Vec<Vec<ShellSpec>> = aux
        .shells
        .iter()
        .zip(aux_dots.iter())
        .map(|(sh, (de, dc))| tangent_shells_for_param_deriv(sh, de, dc))
        .collect();

    for (ci, w_opt) in works.iter().enumerate() {
        let Some(w) = w_opt else { continue };
        let op = if ci == 0 { CoulombOp::Full } else { CoulombOp::Erf(omega) };

        // 1. Three-center (mu nu | P) parameter derivative (parallelized across shell pairs)
        let parts = par_fold(
            pl.pairs.len(),
            || vec![0.0_f64; natoms],
            |loc_dq, idx, ws| {
                let (ish, jsh) = pl.pairs[idx];
                let (sa, sb) = (&eri_shells[ish], &eri_shells[jsh]);
                let (na, nb) = (sa.components.len(), sb.components.len());
                let (at_a, at_b) = (ao2atom[sa.ao_offset], ao2atom[sb.ao_offset]);
                let dbl = if ish == jsh { 1.0 } else { 2.0 };
                let ab = images.displacement(sa.center, sb.center);
                let mut bra_00: Option<Vec<BraPrim>> = None;
                for (ic, c) in aux.shells.iter().enumerate() {
                    if tan_eri[ish].is_empty() && tan_eri[jsh].is_empty() && tan_aux[ic].is_empty() {
                        continue;
                    }
                    let nc = c.components.len();
                    let mut gamma = vec![0.0; na * nb * nc];
                    let mut nonzero = false;
                    for ia in 0..na {
                        for ib in 0..nb {
                            let pr = packed(sa.ao_offset + ia, sb.ao_offset + ib);
                            for k in 0..nc {
                                let v = dbl * w.gamma3[(c.ao_offset + k) * npair + pr];
                                gamma[(ia * nb + ib) * nc + k] = v;
                                nonzero |= v != 0.0;
                            }
                        }
                    }
                    if !nonzero {
                        continue;
                    }
                    let mut buf = vec![0.0; na * nb * nc];
                    for ti in &tan_eri[ish] {
                        buf.fill(0.0);
                        let bra = bra_prims(ti, sb, ab);
                        triple_kernel(ti, sb, &bra, c, op, TripleMode::Values(&mut buf), ws);
                        loc_dq[at_a] += gamma.iter().zip(&buf).map(|(g, b)| g * b).sum::<f64>();
                    }
                    for tj in &tan_eri[jsh] {
                        buf.fill(0.0);
                        let bra = bra_prims(sa, tj, ab);
                        triple_kernel(sa, tj, &bra, c, op, TripleMode::Values(&mut buf), ws);
                        loc_dq[at_b] += gamma.iter().zip(&buf).map(|(g, b)| g * b).sum::<f64>();
                    }
                    if !tan_aux[ic].is_empty() {
                        let bra0 = bra_00.get_or_insert_with(|| bra_prims(sa, sb, ab));
                        let at_c = aux.atom_of_shell[ic];
                        for tc in &tan_aux[ic] {
                            buf.fill(0.0);
                            triple_kernel(sa, sb, bra0, tc, op, TripleMode::Values(&mut buf), ws);
                            loc_dq[at_c] += gamma.iter().zip(&buf).map(|(g, b)| g * b).sum::<f64>();
                        }
                    }
                }
            },
        );
        for part in parts {
            for a in 0..natoms {
                de_dq[a] += part[a];
            }
        }

        // 2. Two-center (P | Q) parameter derivative
        let parts2 = par_fold(
            aux.shells.len(),
            || vec![0.0_f64; natoms],
            |loc_dq, p, ws| {
                let sp = &aux.shells[p];
                let np = sp.components.len();
                let at_p = aux.atom_of_shell[p];
                let unit = unit_shell_at(sp.center);
                let bra_p0 = bra_prims(sp, &unit, [0.0; 3]);
                for q in 0..=p {
                    if tan_aux[p].is_empty() && tan_aux[q].is_empty() {
                        continue;
                    }
                    let sq = &aux.shells[q];
                    let nq = sq.components.len();
                    let at_q = aux.atom_of_shell[q];
                    let dbl = if p == q { 1.0 } else { 2.0 };
                    let mut gamma = vec![0.0; np * nq];
                    for ip in 0..np {
                        for iq in 0..nq {
                            gamma[ip * nq + iq] = dbl
                                * 0.5
                                * (w.gamma2[(sp.ao_offset + ip, sq.ao_offset + iq)]
                                    + w.gamma2[(sq.ao_offset + iq, sp.ao_offset + ip)]);
                        }
                    }
                    let mut buf = vec![0.0; np * nq];
                    for tp in &tan_aux[p] {
                        buf.fill(0.0);
                        let bra = bra_prims(tp, &unit, [0.0; 3]);
                        triple_kernel(tp, &unit, &bra, sq, op, TripleMode::Values(&mut buf), ws);
                        loc_dq[at_p] += gamma.iter().zip(&buf).map(|(g, b)| g * b).sum::<f64>();
                    }
                    for tq in &tan_aux[q] {
                        buf.fill(0.0);
                        triple_kernel(sp, &unit, &bra_p0, tq, op, TripleMode::Values(&mut buf), ws);
                        loc_dq[at_q] += gamma.iter().zip(&buf).map(|(g, b)| g * b).sum::<f64>();
                    }
                }
            },
        );
        for part in parts2 {
            for a in 0..natoms {
                de_dq[a] += part[a];
            }
        }
    }
}

/// Pure q-vSZP basis-parameter chain-rule nuclear gradient (`dE/dq_eff * dq_eff/dR`)
/// for `Tr[W_S S] + Tr[W_h h_1e] + E_RI`. The external-space penalty is differentiated
/// separately by `ext_pen_gradient_and_pullback`, matching its forward Hamiltonian.
pub(crate) fn qvszp_basis_param_gradient(
    structure: &Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    _n_ref: usize,
    w_s: &Array2<f64>,
    w_h: &Array2<f64>,
    ri_inp: Option<&RiFixedInput<'_>>,
) -> Result<Array2<f64>> {
    let ri_inter = ri_inp.map(|inp| {
        let (_, aux, works, pl) = ri_fixed_intermediates(inp, true);
        (aux, works, pl)
    });
    qvszp_basis_param_gradient_with_inter(
        structure,
        shells,
        ao2atom,
        w_s,
        w_h,
        ri_inp,
        ri_inter.as_ref(),
    )
}

fn qvszp_basis_param_gradient_with_inter(
    structure: &Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    w_s: &Array2<f64>,
    w_h: &Array2<f64>,
    ri_inp: Option<&RiFixedInput<'_>>,
    ri_inter: Option<&(RiAuxLayout, Vec<Option<ChanWork>>, PairList)>,
) -> Result<Array2<f64>> {
    let natoms = structure.natoms;
    let n_ao = w_s.nrows();
    let (q_eff, dq_eff) = qvszp_q_eff_and_nuclear_grad(structure)?;
    let (shell_dots, eri_dots, aux_dots) =
        build_all_dual_shells_for_q_eff(structure, shells, ao2atom, &q_eff)?;
    let mut de_dq = vec![0.0_f64; natoms];
    one_electron_param_derivative_all_atoms(
        structure,
        shells,
        ao2atom,
        &shell_dots,
        w_s,
        w_h,
        &mut de_dq,
    );
    if let (Some(inp), Some((aux, works, pl))) = (ri_inp, ri_inter) {
        ri_param_derivative_all_atoms(
            inp.structure,
            inp.eri_shells,
            ao2atom,
            &eri_dots,
            aux,
            &aux_dots,
            works,
            pl,
            n_ao,
            inp.omega,
            &mut de_dq,
        );
    }
    let mut grad = Array2::<f64>::zeros((natoms, 3));
    for diff_atom in 0..natoms {
        let d_val = de_dq[diff_atom];
        if d_val == 0.0 {
            continue;
        }
        for moved in 0..natoms {
            for dir in 0..3 {
                grad[[moved, dir]] += d_val * dq_eff[diff_atom][moved][dir];
            }
        }
    }

    Ok(grad)
}

/// Return `(q_eff, dq_eff, all_shell_dots)` where `all_shell_dots[sh_idx]` is `(dot_exps, dot_coeffs)`
/// of `shells[sh_idx]` with respect to its owner atom's `q_eff[ao2atom[shells[sh_idx].ao_offset]]`.
pub(crate) fn build_all_shell_dots_for_q_eff(
    structure: &Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
) -> Result<(Vec<f64>, Vec<Vec<[f64; 3]>>, Vec<(Vec<f64>, Vec<f64>)>)> {
    let (q_eff, dq_eff) = qvszp_q_eff_and_nuclear_grad(structure)?;
    let deriv_cgtos = qvszp_descriptor_derivative_cgtos(structure, &q_eff, false)?;
    let mut all_shell_dots: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(shells.len());
    let mut sh_cursor = 0usize;
    for (atom, atom_cgtos) in deriv_cgtos.iter().enumerate() {
        let z = structure.elements[atom].atomic_number();
        let nsh_atom = NSHELL[(z - 1) as usize];
        let mut native_dual_coeffs: Vec<Vec<Dual>> = Vec::with_capacity(nsh_atom);
        let mut last_p_local = None;
        for local_sh in 0..nsh_atom {
            let sh = &shells[sh_cursor];
            let d_cgto = &atom_cgtos[local_sh];
            if sh.l == 1 {
                last_p_local = Some(local_sh);
            }
            let coeffs: Vec<Dual> = sh
                .coefficients
                .iter()
                .zip(d_cgto.coefficients.iter())
                .map(|(&c_norm, &dc_norm)| Dual { v: c_norm, d: dc_norm })
                .collect();
            all_shell_dots.push((
                vec![0.0; sh.exponents.len()],
                coeffs.iter().map(|c| c.d).collect(),
            ));
            native_dual_coeffs.push(coeffs);
            sh_cursor += 1;
        }
        let ref_local = if z <= 2 {
            0
        } else if z <= 10 {
            1
        } else if let Some(p) = last_p_local {
            p
        } else {
            nsh_atom - 1
        };
        while sh_cursor < shells.len() && ao2atom[shells[sh_cursor].ao_offset] == atom {
            let ext_sh = &shells[sh_cursor];
            if ext_sh.l == 1 && ext_sh.exponents.len() == 2 {
                let ref_coeffs = &native_dual_coeffs[ref_local];
                let len = ref_coeffs.len();
                let i0 = len.saturating_sub(3);
                let i1 = len.saturating_sub(2);
                let idxs = if i0 < i1 { [i0, i1] } else { [0, 0] };
                let a0 = ext_sh.exponents[0];
                let a1 = ext_sh.exponents[1];
                let raw_cp = [
                    ref_coeffs[idxs[0]] * Dual::cst(a0.sqrt()),
                    ref_coeffs[idxs[1]] * Dual::cst(a1.sqrt()),
                ];
                let mut norm_sq = Dual::cst(0.0);
                for (i, &ai) in [a0, a1].iter().enumerate() {
                    for (j, &aj) in [a0, a1].iter().enumerate() {
                        let p = ai + aj;
                        let s_p = (0.5 / p) * (PI / p).powf(1.5);
                        norm_sq = norm_sq + raw_cp[i] * raw_cp[j] * Dual::cst(s_p);
                    }
                }
                let inv_norm = norm_sq.inv_sqrt();
                let cp = [raw_cp[0] * inv_norm, raw_cp[1] * inv_norm];
                all_shell_dots.push((vec![0.0, 0.0], vec![cp[0].d, cp[1].d]));
            } else {
                all_shell_dots.push((
                    vec![0.0; ext_sh.exponents.len()],
                    vec![0.0; ext_sh.coefficients.len()],
                ));
            }
            sh_cursor += 1;
        }
    }
    Ok((q_eff, dq_eff, all_shell_dots))
}

/// Reconstruct the constant external trial matrix `T` (`(n, n_ext)`) and external atom ownership
/// `ext_atoms` (`n_ext`) from `(structure, shells, ao2atom)` in exact `one_electron_from_basis` order.
pub(crate) fn trial_and_ext_atoms_from_shells(
    structure: &Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    n: usize,
) -> (Array2<f64>, Vec<usize>) {
    let mut trial_cols: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut ext_atoms: Vec<usize> = Vec::new();
    let mut sh_cursor = 0usize;
    let sqrt3 = 3.0_f64.sqrt();
    let half_sqrt3 = 0.5 * sqrt3;
    for atom in 0..structure.natoms {
        let z = structure.elements[atom].atomic_number();
        let nsh_atom = NSHELL[(z - 1) as usize];
        sh_cursor += nsh_atom;
        while sh_cursor < shells.len() && ao2atom[shells[sh_cursor].ao_offset] == atom {
            let ext_sh = &shells[sh_cursor];
            if ext_sh.l == 2 {
                let d_offset = ext_sh.ao_offset;
                trial_cols.push(vec![(d_offset + 3, sqrt3)]);
                trial_cols.push(vec![(d_offset + 4, sqrt3)]);
                trial_cols.push(vec![(d_offset + 5, sqrt3)]);
                trial_cols.push(vec![
                    (d_offset, half_sqrt3),
                    (d_offset + 1, -half_sqrt3),
                ]);
                trial_cols.push(vec![
                    (d_offset + 2, 1.0),
                    (d_offset, -0.5),
                    (d_offset + 1, -0.5),
                ]);
                ext_atoms.extend([atom; 5]);
            } else if ext_sh.l == 1 {
                let p_offset = ext_sh.ao_offset;
                trial_cols.push(vec![(p_offset, 1.0)]);
                trial_cols.push(vec![(p_offset + 1, 1.0)]);
                trial_cols.push(vec![(p_offset + 2, 1.0)]);
                ext_atoms.extend([atom; 3]);
            }
            sh_cursor += 1;
        }
    }
    let n_ext = trial_cols.len();
    let mut trial = Array2::<f64>::zeros((n, n_ext));
    for (col, entries) in trial_cols.iter().enumerate() {
        for &(row, weight) in entries {
            trial[[row, col]] = weight;
        }
    }
    (trial, ext_atoms)
}

/// Evaluate the analytical gradient and frame/overlap pullbacks of the external-space penalty
/// Hamiltonian `H_ext_pen(S, Q(S), M_Q(S), R)` contracted with `w_h`:
///   `E_ext_pen = Tr[w_h H_ext_pen]`,
/// returning `(trial, w_s_pen, q_bar_pen, m_q_bar_pen, grad_r_pen)` such that:
///   `dE_ext_pen = Tr[w_s_pen dS] + Tr[q_bar_pen^T dQ] + Tr[m_q_bar_pen^T dM_Q] + grad_r_pen . dR`.
pub(crate) fn ext_pen_gradient_and_pullback(
    structure: &Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    radial_scales: &[f64],
    s: &Array2<f64>,
    embed: &Array2<f64>,
    w_h: &Array2<f64>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>, Array2<f64>, Array2<f64>)> {
    let n = s.nrows();
    let n0 = embed.ncols();
    let natoms = structure.natoms;
    let images = MinimumImage::new(structure);
    let (trial, ext_atoms) = trial_and_ext_atoms_from_shells(structure, shells, ao2atom, n);
    let n_ext = trial.ncols();
    let mut w_s_pen = Array2::<f64>::zeros((n, n));
    let mut q_bar_pen = Array2::<f64>::zeros((n, n_ext));
    let mut m_q_bar_pen = Array2::<f64>::zeros((n_ext, n_ext));
    let mut grad_r_pen = Array2::<f64>::zeros((natoms, 3));
    if n_ext == 0 {
        return Ok((trial, w_s_pen, q_bar_pen, m_q_bar_pen, grad_r_pen));
    }

    let s_mat = DMatrix::from_fn(n, n, |i, j| 0.5 * (s[[i, j]] + s[[j, i]]));
    let embed_mat = DMatrix::from_fn(n, n0, |i, j| embed[[i, j]]);
    let trial_mat = DMatrix::from_fn(n, n_ext, |i, j| trial[[i, j]]);
    let wh_mat = DMatrix::from_fn(n, n, |i, j| 0.5 * (w_h[[i, j]] + w_h[[j, i]]));

    let s0_mat = embed_mat.transpose() * &s_mat * &embed_mat;
    let s0_lu = s0_mat.clone().lu();
    let cross_rhs = embed_mat.transpose() * &s_mat * &trial_mat;
    let proj_coeffs = s0_lu
        .solve(&cross_rhs)
        .ok_or_else(|| crate::error::Error::InvalidInput("singular S_0 in ext_pen".into()))?;
    let mut q0 = &trial_mat - &embed_mat * proj_coeffs;
    let resid_rhs = embed_mat.transpose() * &s_mat * &q0;
    if let Some(resid_coeffs) = s0_lu.solve(&resid_rhs) {
        q0 -= &embed_mat * resid_coeffs;
    }
    let mut metric_q = q0.transpose() * &s_mat * &q0;
    for i in 0..n_ext {
        for j in 0..i {
            let avg = 0.5 * (metric_q[(i, j)] + metric_q[(j, i)]);
            metric_q[(i, j)] = avg;
            metric_q[(j, i)] = avg;
        }
    }
    let eig = metric_q.clone().symmetric_eigen();
    let mut inv_sqrt_vecs = eig.eigenvectors.clone();
    for col in 0..n_ext {
        let scale = 1.0 / eig.eigenvalues[col].max(1e-10).sqrt();
        let mut c = inv_sqrt_vecs.column_mut(col);
        c *= scale;
    }
    let mut q_mat = &q0 * (&inv_sqrt_vecs * eig.eigenvectors.transpose());
    if let Some(resid_q) = s0_lu.solve(&(embed_mat.transpose() * &s_mat * &q_mat)) {
        q_mat -= &embed_mat * resid_q;
    }
    let mq_ref = q_mat.transpose() * &s_mat * &q_mat;
    let corr_q = DMatrix::from_fn(n_ext, n_ext, |i, j| {
        (if i == j { 1.5 } else { 0.0 }) - 0.5 * 0.5 * (mq_ref[(i, j)] + mq_ref[(j, i)])
    });
    q_mat = &q_mat * corr_q;
    let v_loc = &s_mat * &q_mat;

    let (atom_frag, n_frags) = covalent_fragments(structure);
    let ext_frag: Vec<usize> = ext_atoms.iter().map(|&atom| atom_frag[atom]).collect();
    let valence_charges = valence_charges_for_structure(structure);
    let mut frag_max_z = vec![1u8; n_frags];
    let mut frag_min_z = vec![u8::MAX; n_frags];
    let mut frag_max_z_val = vec![1.0; n_frags];
    for atom in 0..natoms {
        let fid = atom_frag[atom];
        let z = structure.elements[atom].atomic_number();
        frag_min_z[fid] = frag_min_z[fid].min(z);
        if z >= frag_max_z[fid] {
            frag_max_z[fid] = z;
            frag_max_z_val[fid] = valence_charges[atom];
        }
    }

    // The forward penalty uses an intra-fragment Schur diagonal, while its
    // external frame and inter-fragment scale use the full Schur metric.
    // d(t^T S t - c^T A^-1 c) = q_intra^T dS q_intra within each fragment.
    let q_intra = if n_frags > 1 {
        let mut native_frag = Vec::with_capacity(n0);
        for col in 0..n0 {
            let row = (0..n).find(|&row| embed_mat[(row, col)] != 0.0)
                .ok_or_else(|| crate::error::Error::InvalidInput("empty native embedding column".into()))?;
            native_frag.push(atom_frag[ao2atom[row]]);
        }
        let s0_intra = DMatrix::from_fn(n0, n0, |i, j| {
            if native_frag[i] == native_frag[j] { s0_mat[(i, j)] } else { 0.0 }
        });
        let cross_intra = DMatrix::from_fn(n0, n_ext, |i, k| {
            if native_frag[i] == ext_frag[k] { cross_rhs[(i, k)] } else { 0.0 }
        });
        let proj_intra = s0_intra.lu().solve(&cross_intra)
            .ok_or_else(|| crate::error::Error::InvalidInput("singular intra-fragment metric in ext_pen".into()))?;
        Some(&trial_mat - &embed_mat * proj_intra)
    } else {
        None
    };
    let diag_metric: Vec<f64> = (0..n_ext).map(|k| {
        if let Some(qi) = &q_intra {
            let col = qi.column(k);
            col.dot(&(&s_mat * col))
        } else {
            metric_q[(k, k)]
        }
    }).collect();
    let mut k_max = vec![None; n_frags];
    let mut u_frag_max = vec![0.0; n_frags];
    let mut u_vn_frag = vec![0.0; n_frags];
    let mut u_ee_frag = vec![0.0; n_frags];
    for k in 0..n_ext {
        let fid = ext_frag[k];
        let m_intra = diag_metric[k].clamp(1e-6, 1.0);
        let u_val = 1.0 / m_intra - 1.0;
        if u_val > u_frag_max[fid] {
            u_frag_max[fid] = u_val;
            k_max[fid] = Some(k);
        }
        if n_frags > 1 {
            let m_super = metric_q[(k, k)].clamp(1e-6, 1.0);
            u_vn_frag[fid] += (1.0 / m_super - 1.0 / m_intra).max(0.0);
            for l in 0..n_ext {
                if ext_frag[l] != fid {
                    u_ee_frag[fid] += metric_q[(k, l)].powi(2);
                }
            }
        }
    }

    let mut cn_atom = vec![0.0_f64; natoms];
    let mut mu_val_vec = vec![[0.0_f64; 3]; natoms];
    let mut mu_val_norm = vec![0.0_f64; natoms];
    let periodic_range = if let Some((lat, _)) = &images.lattice {
        let mut max_r = 0.0_f64;
        for a in 0..natoms {
            let za = structure.elements[a].atomic_number();
            if let Some(ra) = qvszp_coordination_covalent_radius(usize::from(za)) {
                max_r = max_r.max(ra);
            }
        }
        let r_cut = 10.0 * max_r;
        let a_len = lat.column(0).norm().max(1e-6);
        let b_len = lat.column(1).norm().max(1e-6);
        let c_len = lat.column(2).norm().max(1e-6);
        let nx = ((r_cut / a_len).ceil() as i32).clamp(1, 3);
        let ny = ((r_cut / b_len).ceil() as i32).clamp(1, 3);
        let nz = ((r_cut / c_len).ceil() as i32).clamp(1, 3);
        Some((lat, nx, ny, nz))
    } else {
        None
    };

    if let Some((lat, nx, ny, nz)) = periodic_range {
        for a in 0..natoms {
            let za = structure.elements[a].atomic_number();
            let ra = qvszp_coordination_covalent_radius(usize::from(za))
                .ok_or_else(|| crate::error::Error::InvalidInput("missing cov radius".into()))?;
            let pa = structure.positions[a];
            for b in 0..natoms {
                let zb = structure.elements[b].atomic_number();
                let rb = qvszp_coordination_covalent_radius(usize::from(zb))
                    .ok_or_else(|| crate::error::Error::InvalidInput("missing cov radius".into()))?;
                let pb = structure.positions[b];
                let rcov = 1.25 * (ra + rb);
                for ix in -nx..=nx {
                    for iy in -ny..=ny {
                        for iz in -nz..=nz {
                            if a == b && ix == 0 && iy == 0 && iz == 0 {
                                continue;
                            }
                            let shift = lat
                                * nalgebra::Vector3::new(
                                    f64::from(ix),
                                    f64::from(iy),
                                    f64::from(iz),
                                );
                            let d = pa.coords - (pb.coords + shift);
                            let r = d.norm();
                            if r > 1e-12 && r < 4.0 * rcov {
                                let w = 0.5 * (1.0 + libm::erf(-7.5 * (r - rcov) / rcov));
                                cn_atom[a] += w;
                                let wa = w * valence_charges[b];
                                mu_val_norm[a] += wa;
                                let inv_r = 1.0 / r;
                                mu_val_vec[a][0] += wa * d.x * inv_r;
                                mu_val_vec[a][1] += wa * d.y * inv_r;
                                mu_val_vec[a][2] += wa * d.z * inv_r;
                            }
                        }
                    }
                }
            }
        }
    } else {
        for a in 0..natoms {
            let za = structure.elements[a].atomic_number();
            let ra = qvszp_coordination_covalent_radius(usize::from(za))
                .ok_or_else(|| crate::error::Error::InvalidInput("missing cov radius".into()))?;
            let pa = [
                structure.positions[a].x,
                structure.positions[a].y,
                structure.positions[a].z,
            ];
            for b in (a + 1)..natoms {
                let zb = structure.elements[b].atomic_number();
                let rb = qvszp_coordination_covalent_radius(usize::from(zb))
                    .ok_or_else(|| crate::error::Error::InvalidInput("missing cov radius".into()))?;
                let pb = [
                    structure.positions[b].x,
                    structure.positions[b].y,
                    structure.positions[b].z,
                ];
                let dr = images.displacement(pa, pb);
                let r = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
                let rcov = 1.25 * (ra + rb);
                if r > 1e-12 && r < 4.0 * rcov {
                    let w = 0.5 * (1.0 + libm::erf(-7.5 * (r - rcov) / rcov));
                    cn_atom[a] += w;
                    cn_atom[b] += w;
                    let wa = w * valence_charges[b];
                    let wb = w * valence_charges[a];
                    mu_val_norm[a] += wa;
                    mu_val_norm[b] += wb;
                    let inv_r = 1.0 / r;
                    for d in 0..3 {
                        let u_d = dr[d] * inv_r;
                        mu_val_vec[a][d] += wa * u_d;
                        mu_val_vec[b][d] -= wb * u_d;
                    }
                }
            }
        }
    }

    let mut c_atom = vec![0usize; n_frags];
    let mut cn_frag_max = vec![0.0; n_frags];
    let mut eta_center = vec![1.0; n_frags];
    let mut center_z_val = vec![1.0; n_frags];
    for atom in 0..natoms {
        let fid = atom_frag[atom];
        if cn_atom[atom] > cn_frag_max[fid] {
            cn_frag_max[fid] = cn_atom[atom];
            c_atom[fid] = atom;
            let mv = mu_val_vec[atom];
            let mv_len = (mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2]).sqrt();
            eta_center[fid] = if mu_val_norm[atom] > 1e-12 {
                (mv_len / mu_val_norm[atom]).clamp(0.0, 1.0)
            } else {
                1.0
            };
            center_z_val[fid] = valence_charges[atom];
        }
    }

    let is_open_shell = structure.num_unpaired > 0;
    let eval_d_tot = |k: usize, inputs: [Dual; 6]| -> Dual {
        let [lam_k_in, lam_max_in, cn_max_in, eta_in, u_vn, u_ee] = inputs;
        let atom = ext_atoms[k];
        let fid = ext_frag[k];
        let max_z_mol = frag_max_z[fid];
        let min_z_mol = frag_min_z[fid];
        let max_z_val = frag_max_z_val[fid];
        let s_poly = Dual::cst(0.5)
            * (Dual::cst(1.0) + (Dual::cst(8.0) * (cn_max_in - Dual::cst(1.35))).erf());
        let n_lp_center = Dual::cst(
            center_z_val[fid] - structure.total_charge - (structure.num_unpaired as f64),
        ) - cn_max_in;
        let s_lp_planar = if !is_open_shell && structure.total_charge.abs() < 0.5 {
            s_poly
                * Dual::cst(0.5)
                * (Dual::cst(1.0) + (Dual::cst(4.0) * (n_lp_center - Dual::cst(1.0))).erf())
                * (Dual::cst(-45.0) * eta_in * eta_in).exp()
        } else {
            Dual::cst(0.0)
        };
        let u_mol_max = Dual::cst(1.0) / lam_max_in.clamp(1e-6, 1.0) - Dual::cst(1.0);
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
        let lam_k = lam_k_in.clamp(1e-6, 1.0);
        let u_k = (Dual::cst(1.0) / lam_k - Dual::cst(1.0)).min(1.0);
        let mut d_orth = if radial_scales.len() > 1 {
            Dual::cst(0.0)
        } else if max_z_mol <= 2 {
            if is_light_cation && u_k.v > 1e-4 {
                if is_open_shell {
                    let u_sr = (u_mol_max - Dual::cst(0.25)).max(0.0);
                    Dual::cst(180.0) * u_sr * u_sr
                } else {
                    let u_sr = (u_mol_max - Dual::cst(0.36)).max(0.0);
                    Dual::cst(45.0) * u_sr * u_sr
                }
            } else if is_open_shell && u_k.v > 1e-4 {
                let u_sr = (u_mol_max - Dual::cst(0.10)).max(0.0);
                Dual::cst(2.0) * u_k + Dual::cst(120.0) * u_sr * u_sr
            } else {
                Dual::cst(2.0) * u_k
            }
        } else if z == 9 || z == 10 {
            let u_sr = (u_mol_max - Dual::cst(0.35)).max(0.0);
            let scale_lif = if min_z_mol == 3 && !is_open_shell && s_poly.v < 0.5 {
                0.42
            } else {
                1.0
            };
            Dual::cst(22.0 * scale_lif * if is_open_shell { cation_scale } else { 1.0 })
                * u_sr
                * u_sr
        } else if max_z_mol == 8 {
            Dual::cst(0.0)
        } else if is_heavy_cation {
            Dual::cst(0.20) * u_k
        } else if z == 3 && max_z_mol == 9 && !is_open_shell && s_poly.v < 0.5 {
            Dual::cst(0.30) * u_k
        } else {
            Dual::cst(1.4) * u_k * (Dual::cst(1.0) - Dual::cst(0.32) * s_lp_planar)
        };
        let s_str_o =
            if max_z_mol == 8 && !is_open_shell && !is_heavy_cation && eta_in.v > 0.45 {
                s_poly * (Dual::cst(1.85) - cn_max_in).max(0.0)
            } else {
                Dual::cst(0.0)
            };
        let mut d_rad = if z == 8 {
            Dual::cst(0.055 * z_val * z_val * cation_scale)
                * (Dual::cst(1.0) - Dual::cst(0.56) * s_lp_planar + Dual::cst(72.0) * s_str_o)
        } else if z == 9 || z == 10 {
            let scale_lif = if min_z_mol == 3 && !is_open_shell && s_poly.v < 0.5 {
                0.42
            } else {
                1.0
            };
            Dual::cst(
                0.025 * z_val * z_val * scale_lif * if is_open_shell { cation_scale } else { 1.0 },
            )
        } else if matches!(z, 18 | 36 | 54 | 86) {
            Dual::cst(1.50 * z_val * z_val)
        } else if z > 10 {
            Dual::cst(0.04 * z_val * z_val)
        } else if z > 3 {
            Dual::cst(0.09 * z_val * z_val * cation_scale)
                * (Dual::cst(1.0) - Dual::cst(0.32) * s_lp_planar)
        } else if z <= 2 && (max_z_mol == 9 || max_z_mol == 10) {
            Dual::cst(24.0 * if is_open_shell { cation_scale } else { 1.0 })
        } else if z <= 2 && max_z_mol == 8 {
            Dual::cst(10.0 * cation_scale)
                * (Dual::cst(1.0) - Dual::cst(0.59) * s_lp_planar + Dual::cst(72.0) * s_str_o)
        } else if z <= 2 && max_z_mol == 7 {
            Dual::cst(1.2 * cation_scale) * (Dual::cst(1.0) - Dual::cst(0.32) * s_lp_planar)
        } else if is_open_shell && z <= 2 && max_z_mol == 6 && structure.total_charge.abs() < 0.5 {
            let u_sr = (u_mol_max - Dual::cst(0.66)).max(0.0);
            Dual::cst(0.58) * u_sr * u_sr
        } else if is_light_cation {
            Dual::cst(16.0) * s_poly
        } else {
            Dual::cst(0.0)
        };
        if is_open_shell && max_z_mol == 7 && structure.total_charge.abs() < 0.5 {
            let scale_no2 = Dual::cst(1.0) - Dual::cst(0.114) * s_poly;
            d_orth = d_orth * scale_no2;
            d_rad = d_rad * scale_no2;
        } else if (21..=29).contains(&max_z_mol) {
            let z_heavy = f64::from(max_z_mol);
            let zv_ratio = (max_z_val / 6.0).max(1.0);
            if z == 1 {
                d_rad = d_rad + Dual::cst(0.130 * z_heavy * z_heavy);
            } else {
                let c_diat = if min_z_mol == 1 { 0.0116 } else { 0.0152 };
                let c_poly = 0.255 * zv_ratio.powi(3);
                let c_smooth = Dual::cst(c_diat) + Dual::cst(c_poly - c_diat) * s_poly;
                d_rad = d_rad + c_smooth * Dual::cst(z_heavy * z_heavy);
            }
        } else if is_open_shell && (48..57).contains(&max_z_mol) {
            let z_heavy = f64::from(max_z_mol);
            let q_pos = structure.total_charge.clamp(0.0, 1.0);
            let c_4d = 0.000160 + 0.000345 * q_pos;
            d_rad = d_rad + Dual::cst(c_4d * z_heavy * z_heavy);
        } else if (57..=71).contains(&max_z_mol) {
            let z_heavy = f64::from(max_z_mol);
            d_rad = d_rad + Dual::cst(0.055 * z_heavy * z_heavy);
        }
        let d_tot = d_orth + d_rad;
        if n_frags > 1 && radial_scales.len() == 1 {
            let r_cov_ang = crate::xtb::qvszp_ncoord_data::COVALENT_RADII_ANGSTROM
                [(max_z_mol - 1) as usize];
            let theta_val = max_z_val / 8.0;
            let s_heavy = 0.5 * (1.0 + libm::erf(35.0 * (r_cov_ang - 0.86)));
            let s_2p = 0.5 * (1.0 + libm::erf(35.0 * (r_cov_ang - 0.55))) * (1.0 - s_heavy);
            let g_oct = (-600.0 * (theta_val - 1.0).powi(2)).exp();
            let g_sp3 = (-600.0 * (theta_val - 0.500).powi(2)).exp();
            let g_lp2 = (-600.0 * (theta_val - 0.750).powi(2)).exp();
            let g_lp3 = (-600.0 * (theta_val - 0.875).powi(2)).exp();
            let c_vn = s_heavy * (0.0379 + 0.0346 * g_oct);
            let c_ee = s_2p * (17.5 * g_sp3 + 0.935 * g_lp2 + 7.22 * g_lp3);
            let u_ee_eff = (u_ee - Dual::cst(5.0e-4 * g_sp3)).max(0.0);
            d_tot * (Dual::cst(1.0) + Dual::cst(c_vn) * u_vn
                - Dual::cst(c_ee) * u_ee_eff).max(0.1)
        } else {
            d_tot
        }
    };

    let mut d_diag = vec![0.0; n_ext];
    let mut d_cn_max = vec![0.0; n_frags];
    let mut d_eta = vec![0.0; n_frags];
    let mut d_u_vn = vec![0.0; n_frags];
    let mut d_u_ee = vec![0.0; n_frags];
    for k in 0..n_ext {
        let fid = ext_frag[k];
        let lam_max = k_max[fid].map_or(1.0, |km| diag_metric[km]);
        let inputs = [diag_metric[k], lam_max, cn_frag_max[fid], eta_center[fid],
            u_vn_frag[fid], u_ee_frag[fid]].map(Dual::cst);
        let d_tot_v = eval_d_tot(k, inputs).v;
        if d_tot_v <= 1e-12 {
            continue;
        }
        let v_col = v_loc.column(k);
        let wh_v = &wh_mat * v_col;
        let alpha_k = v_col.dot(&wh_v);
        let u_col = (2.0 * d_tot_v) * wh_v;
        let su_col = &s_mat * &u_col;
        for i in 0..n {
            q_bar_pen[[i, k]] += su_col[i];
            for j in 0..n {
                w_s_pen[[i, j]] += 0.5 * (u_col[i] * q_mat[(j, k)] + q_mat[(i, k)] * u_col[j]);
            }
        }

        let mut partials = [0.0; 6];
        for (axis, deriv) in partials.iter_mut().enumerate() {
            let mut seeded = inputs;
            seeded[axis].d = 1.0;
            *deriv = alpha_k * eval_d_tot(k, seeded).d;
        }
        d_diag[k] += partials[0];
        if let Some(km) = k_max[fid] {
            d_diag[km] += partials[1];
        }
        d_cn_max[fid] += partials[2];
        d_eta[fid] += partials[3];
        d_u_vn[fid] += partials[4];
        d_u_ee[fid] += partials[5];
    }

    if n_frags > 1 {
        for k in 0..n_ext {
            let fid = ext_frag[k];
            let m_intra = diag_metric[k].clamp(1e-6, 1.0);
            let m_super = metric_q[(k, k)].clamp(1e-6, 1.0);
            if 1.0 / m_super > 1.0 / m_intra {
                if diag_metric[k] > 1e-6 && diag_metric[k] < 1.0 {
                    d_diag[k] += d_u_vn[fid] / m_intra.powi(2);
                }
                if metric_q[(k, k)] > 1e-6 && metric_q[(k, k)] < 1.0 {
                    m_q_bar_pen[[k, k]] -= d_u_vn[fid] / m_super.powi(2);
                }
            }
            for l in 0..n_ext {
                if ext_frag[l] != fid {
                    m_q_bar_pen[[k, l]] += 2.0 * d_u_ee[fid] * metric_q[(k, l)];
                }
            }
        }
    }
    if let Some(qi) = &q_intra {
        for k in 0..n_ext {
            let w = d_diag[k];
            for i in 0..n {
                for j in 0..n {
                    w_s_pen[[i, j]] += w * qi[(i, k)] * qi[(j, k)];
                }
            }
        }
    } else {
        for k in 0..n_ext {
            m_q_bar_pen[[k, k]] += d_diag[k];
        }
    }

    for fid in 0..n_frags {
        let d_cn_max = d_cn_max[fid];
        let d_eta = d_eta[fid];
        if (d_cn_max == 0.0 && d_eta == 0.0) || cn_frag_max[fid] <= 0.0 {
            continue;
        }
        let c_atom = c_atom[fid];
        let mv = mu_val_vec[c_atom];
        let mv_len = (mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2]).sqrt();
        let n_c = mu_val_norm[c_atom];
        let (mu_bar, n_c_bar) = if n_c > 1e-12 && mv_len > 1e-15 && mv_len < n_c {
            let s_mu = d_eta / (n_c * mv_len);
            (
                [s_mu * mv[0], s_mu * mv[1], s_mu * mv[2]],
                -d_eta * mv_len / (n_c * n_c),
            )
        } else {
            ([0.0; 3], 0.0)
        };
        let zc = structure.elements[c_atom].atomic_number();
        let rc = qvszp_coordination_covalent_radius(usize::from(zc)).unwrap();
        if let Some((lat, nx, ny, nz)) = periodic_range {
            let pc = structure.positions[c_atom];
            for b in 0..natoms {
                if b == c_atom {
                    continue;
                }
                let zb = structure.elements[b].atomic_number();
                let rb = qvszp_coordination_covalent_radius(usize::from(zb)).unwrap();
                let pb = structure.positions[b];
                let rcov = 1.25 * (rc + rb);
                for ix in -nx..=nx {
                    for iy in -ny..=ny {
                        for iz in -nz..=nz {
                            let shift = lat
                                * nalgebra::Vector3::new(
                                    f64::from(ix),
                                    f64::from(iy),
                                    f64::from(iz),
                                );
                            let d_vec = pc.coords - (pb.coords + shift);
                            let dr = [d_vec.x, d_vec.y, d_vec.z];
                            let r = d_vec.norm();
                            if r > 1e-12 && r < 4.0 * rcov {
                                let x_erf = -7.5 * (r - rcov) / rcov;
                                let w = 0.5 * (1.0 + libm::erf(x_erf));
                                let dw_dr =
                                    (1.0 / PI.sqrt()) * (-7.5 / rcov) * (-x_erf * x_erf).exp();
                                let u = [dr[0] / r, dr[1] / r, dr[2] / r];
                                let z_val_b = valence_charges[b];
                                let mu_dot_u =
                                    mu_bar[0] * u[0] + mu_bar[1] * u[1] + mu_bar[2] * u[2];
                                let w_bar = d_cn_max + z_val_b * (n_c_bar + mu_dot_u);
                                for d in 0..3 {
                                    let f_d = w_bar * dw_dr * u[d]
                                        + (z_val_b * w / r) * (mu_bar[d] - mu_dot_u * u[d]);
                                    grad_r_pen[[c_atom, d]] += f_d;
                                    grad_r_pen[[b, d]] -= f_d;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            let pc = [
                structure.positions[c_atom].x,
                structure.positions[c_atom].y,
                structure.positions[c_atom].z,
            ];
            for b in 0..natoms {
                if b == c_atom {
                    continue;
                }
                let zb = structure.elements[b].atomic_number();
                let rb = qvszp_coordination_covalent_radius(usize::from(zb)).unwrap();
                let pb = [
                    structure.positions[b].x,
                    structure.positions[b].y,
                    structure.positions[b].z,
                ];
                let dr = images.displacement(pc, pb);
                let r = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
                let rcov = 1.25 * (rc + rb);
                if r > 1e-12 && r < 4.0 * rcov {
                    let x_erf = -7.5 * (r - rcov) / rcov;
                    let w = 0.5 * (1.0 + libm::erf(x_erf));
                    let dw_dr = (1.0 / PI.sqrt()) * (-7.5 / rcov) * (-x_erf * x_erf).exp();
                    let u = [dr[0] / r, dr[1] / r, dr[2] / r];
                    let z_val_b = valence_charges[b];
                    let mu_dot_u = mu_bar[0] * u[0] + mu_bar[1] * u[1] + mu_bar[2] * u[2];
                    let w_bar = d_cn_max + z_val_b * (n_c_bar + mu_dot_u);
                    for d in 0..3 {
                        let f_d = w_bar * dw_dr * u[d]
                            + (z_val_b * w / r) * (mu_bar[d] - mu_dot_u * u[d]);
                        grad_r_pen[[c_atom, d]] += f_d;
                        grad_r_pen[[b, d]] -= f_d;
                    }
                }
            }
        }
    }

    Ok((trial, w_s_pen, q_bar_pen, m_q_bar_pen, grad_r_pen))
}

/// Complete fixed-MO-coefficient 1e + RI nuclear gradient in Hartree/Bohr, combining:
/// 1. Fixed-exponent 1e center derivatives (`Tr[W_S dS/dR] + Tr[W_h dh_1e/dR]`),
/// 2. Fixed-exponent RI center derivatives (`dE_RI/dR|_{exponents}`), and
/// 3. The q-vSZP basis-parameter chain rule (`(dE_1e/dq_eff + dE_RI/dq_eff) * dq_eff/dR`).
pub(crate) fn total_fixed_mo_1e_ri_gradient(
    structure: &Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    _n_ref: usize,
    w_s: &Array2<f64>,
    w_h: &Array2<f64>,
    ri_inp: &RiFixedInput<'_>,
) -> Result<Array2<f64>> {
    let g_1e_centers = one_electron_fixed_gradient(structure, shells, ao2atom, w_h, w_s);
    let inter = ri_fixed_intermediates(ri_inp, true);
    let (res_ri, ri_inter_rest) = ri_fixed_energy_gradient_from_inter(ri_inp, true, inter);
    let g_ri_centers = res_ri.gradient.expect("RI center gradient");
    let g_param = qvszp_basis_param_gradient_with_inter(
        structure,
        shells,
        ao2atom,
        w_s,
        w_h,
        Some(ri_inp),
        Some(&ri_inter_rest),
    )?;
    Ok(&g_1e_centers + &g_ri_centers + &g_param)
}

/// Evaluate the analytical nuclear gradients of the three enlarged-basis dipole integral
/// contractions `Tr[w_d[beta] * D_beta(R)]` (`beta in 0..3`), combining:
/// 1. Fixed-exponent Gaussian center derivatives `Tr[w_d[beta] * dD_beta/dR|_{exponents}]`, and
/// 2. The q-vSZP basis-parameter chain rule `d(Tr[w_d[beta] * D_beta])/dq_eff * dq_eff/dR`.
pub(crate) fn dipole_integral_nuclear_gradients(
    structure: &Structure,
    shells: &[ShellSpec],
    ao2atom: &[usize],
    w_d: &[Array2<f64>; 3],
) -> Result<[Array2<f64>; 3]> {
    let natoms = structure.natoms;
    let images = MinimumImage::new(structure);
    let mut grads = [
        Array2::<f64>::zeros((natoms, 3)),
        Array2::<f64>::zeros((natoms, 3)),
        Array2::<f64>::zeros((natoms, 3)),
    ];

    for ish in 0..shells.len() {
        for jsh in 0..=ish {
            let (sa, sb) = (&shells[ish], &shells[jsh]);
            let (la, lb) = (sa.l, sb.l);
            let (at_a, at_b) = (ao2atom[sa.ao_offset], ao2atom[sb.ao_offset]);
            let dbl = if ish == jsh { 1.0 } else { 2.0 };
            let ab = images.displacement(sa.center, sb.center);
            let b_center = [
                sa.center[0] - ab[0],
                sa.center[1] - ab[1],
                sa.center[2] - ab[2],
            ];
            let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

            for (&aa, &ca) in sa.exponents.iter().zip(sa.coefficients.iter()) {
                for (&bb, &cb) in sb.exponents.iter().zip(sb.coefficients.iter()) {
                    let cc = ca * cb;
                    let p = aa + bb;
                    let mu_red = aa * bb / p;
                    if mu_red * ab2 > 60.0 {
                        continue;
                    }
                    let kab = (-mu_red * ab2).exp();
                    if (cc * kab).abs() < 1e-18 {
                        continue;
                    }
                    let rp = [
                        (aa * sa.center[0] + bb * b_center[0]) / p,
                        (aa * sa.center[1] + bb * b_center[1]) / p,
                        (aa * sa.center[2] + bb * b_center[2]) / p,
                    ];
                    let pa = [
                        rp[0] - sa.center[0],
                        rp[1] - sa.center[1],
                        rp[2] - sa.center[2],
                    ];
                    let pb = [
                        rp[0] - b_center[0],
                        rp[1] - b_center[1],
                        rp[2] - b_center[2],
                    ];
                    let ex = hermite_e(la + 1, lb + 1, p, pa[0], pb[0]);
                    let ey = hermite_e(la + 1, lb + 1, p, pa[1], pb[1]);
                    let ez = hermite_e(la + 1, lb + 1, p, pa[2], pb[2]);
                    let sp = (PI / p).sqrt();
                    let s1d = |e: &ETab, i: usize, j: usize| sp * e.get(i, j, 0);
                    let d1d = |e: &ETab, dim: usize, i: usize, j: usize| {
                        sp * (e.get(i, j, 1) + rp[dim] * e.get(i, j, 0))
                    };
                    let ds_a = |e: &ETab, i: usize, j: usize| {
                        2.0 * aa * s1d(e, i + 1, j)
                            - if i > 0 { (i as f64) * s1d(e, i - 1, j) } else { 0.0 }
                    };
                    let ds_b = |e: &ETab, i: usize, j: usize| {
                        2.0 * bb * s1d(e, i, j + 1)
                            - if j > 0 { (j as f64) * s1d(e, i, j - 1) } else { 0.0 }
                    };
                    let dd_a = |e: &ETab, dim: usize, i: usize, j: usize| {
                        2.0 * aa * d1d(e, dim, i + 1, j)
                            - if i > 0 {
                                (i as f64) * d1d(e, dim, i - 1, j)
                            } else {
                                0.0
                            }
                    };
                    let dd_b = |e: &ETab, dim: usize, i: usize, j: usize| {
                        2.0 * bb * d1d(e, dim, i, j + 1)
                            - if j > 0 {
                                (j as f64) * d1d(e, dim, i, j - 1)
                            } else {
                                0.0
                            }
                    };

                    for (ia, &[ax, ay, az]) in sa.components.iter().enumerate() {
                        for (ib, &[bx, by, bz]) in sb.components.iter().enumerate() {
                            let (mu, nu) = (sa.ao_offset + ia, sb.ao_offset + ib);
                            let w_mn = [
                                dbl * 0.5 * (w_d[0][[mu, nu]] + w_d[0][[nu, mu]]) * cc * kab,
                                dbl * 0.5 * (w_d[1][[mu, nu]] + w_d[1][[nu, mu]]) * cc * kab,
                                dbl * 0.5 * (w_d[2][[mu, nu]] + w_d[2][[nu, mu]]) * cc * kab,
                            ];
                            if w_mn[0] == 0.0 && w_mn[1] == 0.0 && w_mn[2] == 0.0 {
                                continue;
                            }
                            let s = [s1d(&ex, ax, bx), s1d(&ey, ay, by), s1d(&ez, az, bz)];
                            let d_val = [
                                d1d(&ex, 0, ax, bx),
                                d1d(&ey, 1, ay, by),
                                d1d(&ez, 2, az, bz),
                            ];
                            let dsa = [ds_a(&ex, ax, bx), ds_a(&ey, ay, by), ds_a(&ez, az, bz)];
                            let dsb = [ds_b(&ex, ax, bx), ds_b(&ey, ay, by), ds_b(&ez, az, bz)];
                            let dda = [
                                dd_a(&ex, 0, ax, bx),
                                dd_a(&ey, 1, ay, by),
                                dd_a(&ez, 2, az, bz),
                            ];
                            let ddb = [
                                dd_b(&ex, 0, ax, bx),
                                dd_b(&ey, 1, ay, by),
                                dd_b(&ez, 2, az, bz),
                            ];

                            for beta in 0..3 {
                                let w = w_mn[beta];
                                if w == 0.0 {
                                    continue;
                                }
                                for dir in 0..3 {
                                    let mut prod_a = 1.0;
                                    let mut prod_b = 1.0;
                                    for axis in 0..3 {
                                        if axis == dir {
                                            if axis == beta {
                                                prod_a *= dda[axis];
                                                prod_b *= ddb[axis];
                                            } else {
                                                prod_a *= dsa[axis];
                                                prod_b *= dsb[axis];
                                            }
                                        } else if axis == beta {
                                            prod_a *= d_val[axis];
                                            prod_b *= d_val[axis];
                                        } else {
                                            prod_a *= s[axis];
                                            prod_b *= s[axis];
                                        }
                                    }
                                    grads[beta][[at_a, dir]] += w * prod_a;
                                    grads[beta][[at_b, dir]] += w * prod_b;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let (_, dq_eff, all_shell_dots) = build_all_shell_dots_for_q_eff(structure, shells, ao2atom)?;
    let mut de_dq = [vec![0.0; natoms], vec![0.0; natoms], vec![0.0; natoms]];
    for ish in 0..shells.len() {
        let tan_i =
            tangent_shells_for_param_deriv(&shells[ish], &all_shell_dots[ish].0, &all_shell_dots[ish].1);
        let at_i = ao2atom[shells[ish].ao_offset];
        for jsh in 0..=ish {
            let tan_j = tangent_shells_for_param_deriv(
                &shells[jsh],
                &all_shell_dots[jsh].0,
                &all_shell_dots[jsh].1,
            );
            if tan_i.is_empty() && tan_j.is_empty() {
                continue;
            }
            let at_j = ao2atom[shells[jsh].ao_offset];
            let dbl = if ish == jsh { 1.0 } else { 2.0 };
            let eval_pair = |sa: &ShellSpec, sb: &ShellSpec| -> [f64; 3] {
                let (la, lb) = (sa.l, sb.l);
                let ab = images.displacement(sa.center, sb.center);
                let b_center = [
                    sa.center[0] - ab[0],
                    sa.center[1] - ab[1],
                    sa.center[2] - ab[2],
                ];
                let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                let mut pair_sum = [0.0; 3];
                for (&aa, &ca) in sa.exponents.iter().zip(sa.coefficients.iter()) {
                    for (&bb, &cb) in sb.exponents.iter().zip(sb.coefficients.iter()) {
                        let cc = ca * cb;
                        if cc == 0.0 {
                            continue;
                        }
                        let p = aa + bb;
                        let mu_red = aa * bb / p;
                        if mu_red * ab2 > 60.0 {
                            continue;
                        }
                        let kab = (-mu_red * ab2).exp();
                        let rp = [
                            (aa * sa.center[0] + bb * b_center[0]) / p,
                            (aa * sa.center[1] + bb * b_center[1]) / p,
                            (aa * sa.center[2] + bb * b_center[2]) / p,
                        ];
                        let pa = [
                            rp[0] - sa.center[0],
                            rp[1] - sa.center[1],
                            rp[2] - sa.center[2],
                        ];
                        let pb = [
                            rp[0] - b_center[0],
                            rp[1] - b_center[1],
                            rp[2] - b_center[2],
                        ];
                        let ex = hermite_e(la, lb, p, pa[0], pb[0]);
                        let ey = hermite_e(la, lb, p, pa[1], pb[1]);
                        let ez = hermite_e(la, lb, p, pa[2], pb[2]);
                        let sp = (PI / p).sqrt();
                        let s1d = |e: &ETab, i: usize, j: usize| sp * e.get(i, j, 0);
                        let d1d = |e: &ETab, dim: usize, i: usize, j: usize| {
                            sp * (e.get(i, j, 1) + rp[dim] * e.get(i, j, 0))
                        };
                        for (ia, &[ax, ay, az]) in sa.components.iter().enumerate() {
                            for (ib, &[bx, by, bz]) in sb.components.iter().enumerate() {
                                let (mu, nu) = (sa.ao_offset + ia, sb.ao_offset + ib);
                                let sx = s1d(&ex, ax, bx);
                                let sy = s1d(&ey, ay, by);
                                let sz = s1d(&ez, az, bz);
                                let dx = d1d(&ex, 0, ax, bx);
                                let dy = d1d(&ey, 1, ay, by);
                                let dz = d1d(&ez, 2, az, bz);
                                let w0 = 0.5 * (w_d[0][[mu, nu]] + w_d[0][[nu, mu]]);
                                let w1 = 0.5 * (w_d[1][[mu, nu]] + w_d[1][[nu, mu]]);
                                let w2 = 0.5 * (w_d[2][[mu, nu]] + w_d[2][[nu, mu]]);
                                pair_sum[0] += w0 * cc * kab * dx * sy * sz;
                                pair_sum[1] += w1 * cc * kab * sx * dy * sz;
                                pair_sum[2] += w2 * cc * kab * sx * sy * dz;
                            }
                        }
                    }
                }
                pair_sum
            };
            for ti in &tan_i {
                let ps = eval_pair(ti, &shells[jsh]);
                for beta in 0..3 {
                    de_dq[beta][at_i] += dbl * ps[beta];
                }
            }
            for tj in &tan_j {
                let ps = eval_pair(&shells[ish], tj);
                for beta in 0..3 {
                    de_dq[beta][at_j] += dbl * ps[beta];
                }
            }
        }
    }
    for beta in 0..3 {
        for diff_atom in 0..natoms {
            let dq_val = de_dq[beta][diff_atom];
            if dq_val == 0.0 {
                continue;
            }
            for moved in 0..natoms {
                for dir in 0..3 {
                    grads[beta][[moved, dir]] += dq_val * dq_eff[diff_atom][moved][dir];
                }
            }
        }
    }

    Ok(grads)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::Gxtb;
    use crate::xtb::wgxtb::gaussian_integrals::{EnlargedGaussianBasis, ri_eri_shells};
    use crate::xtb::wgxtb::wb97mv_xc::{WB97M_V_HF_LONG_RANGE, WB97M_V_HF_SHORT_RANGE, WB97M_V_OMEGA};
    use mctc::{Structure, io::Element};
    use nalgebra::Point3;

    pub(super) struct Fix {
        pub structure: Structure,
        pub shells: Vec<ShellSpec>,
        pub eri_shells: Vec<ShellSpec>,
        pub ao2atom: Vec<usize>,
        pub n: usize,
        pub basis: EnlargedGaussianBasis,
    }

    pub(super) fn fixture(elements: &[Element], pos: &[[f64; 3]]) -> Fix {
        let structure = Structure::new(
            elements.to_vec(),
            pos.iter().map(|p| Point3::new(p[0], p[1], p[2])).collect(),
        )
        .unwrap();
        let native = Gxtb::default().prepare(structure.clone()).unwrap();
        let basis =
            EnlargedGaussianBasis::from_native_ri(&native, &[1.0], 86, Some(WB97M_V_OMEGA)).unwrap();
        let (eri_shells, _) = ri_eri_shells(&structure, &basis.shells, &basis.ao2atom).unwrap();
        Fix {
            structure,
            shells: basis.shells.clone(),
            eri_shells,
            ao2atom: basis.ao2atom.clone(),
            n: basis.overlap.nrows(),
            basis,
        }
    }

    pub(super) fn molecules() -> Vec<(&'static str, Vec<Element>, Vec<[f64; 3]>)> {
        let (h, li, o, nn) = (Element::H, Element::Lithium, Element::Oxygen, Element::Nitrogen);
        vec![
            ("H2", vec![h, h], vec![[0.0, 0.0, 0.0], [0.1, 0.2, 1.45]]),
            ("LiH", vec![li, h], vec![[0.0, 0.0, 0.0], [0.2, -0.1, 3.05]]),
            (
                "H2O",
                vec![o, h, h],
                vec![[0.0, 0.1, 0.0], [0.15, 1.43, 1.107], [0.0, -1.43, 1.05]],
            ),
            ("OH", vec![o, h], vec![[0.0, 0.0, 0.0], [0.1, 0.15, 1.83]]),
            (
                "NH3",
                vec![nn, h, h, h],
                vec![
                    [0.0, 0.0, 0.12],
                    [1.8, 0.1, -0.5],
                    [-0.9, 1.55, -0.45],
                    [-0.9, -1.58, -0.52],
                ],
            ),
        ]
    }

    pub(super) fn pseudo_sym(n: usize, seed: f64, scale: f64) -> Array2<f64> {
        Array2::from_shape_fn((n, n), |(i, j)| {
            let (a, b) = (i.min(j) as f64 + 1.0, i.max(j) as f64 + 1.0);
            scale * (seed + 0.37 * a * b + 0.11 * (a + b)).sin()
        })
    }

    fn ri_input<'a>(
        fx: &'a Fix,
        shells: &'a [ShellSpec],
        pj: &'a Array2<f64>,
        kt: &'a [(Array2<f64>, f64)],
    ) -> RiFixedInput<'a> {
        RiFixedInput {
            structure: &fx.structure,
            eri_shells: shells,
            ao2atom: &fx.ao2atom,
            n: fx.n,
            natoms: fx.structure.natoms,
            omega: WB97M_V_OMEGA,
            p_j: pj,
            j_pairs: &[],
            k_terms: kt,
            cc_2rdms: &[],
            c_sr: WB97M_V_HF_SHORT_RANGE,
            c_lr_diff: WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE,
        }
    }

    fn displaced(fx: &Fix, shells: &[ShellSpec], atom: usize, dir: usize, delta: f64) -> Vec<ShellSpec> {
        shells
            .iter()
            .map(|s| {
                let mut s = s.clone();
                if fx.ao2atom[s.ao_offset] == atom {
                    s.center[dir] += delta;
                }
                s
            })
            .collect()
    }


    #[test]
    fn fragment_core_gradient_matches_forward_fd() {
        let h = Element::H;
        let o = Element::Oxygen;
        let cases = [
            ("H2_dimer", vec![h, h, h, h],
                vec![[0.0, 0.0, 0.0], [0.1, 0.2, 1.45],
                     [5.8, 0.4, 0.3], [5.6, 0.6, 1.82]]),
            ("water_dimer", vec![o, h, h, o, h, h],
                vec![[0.0, 0.1, 0.0], [0.15, 1.43, 1.107], [0.0, -1.43, 1.05],
                     [5.4, 0.2, 0.3], [5.7, 1.55, 1.4], [5.2, -1.2, 1.5]]),
            ("argon_dimer", vec![Element::Argon, Element::Argon],
                vec![[0.0, 0.0, 0.0], [6.1, 0.3, 0.2]]),
        ];
        for (name, elements, positions) in cases {
            let fx = fixture(&elements, &positions);
            assert_eq!(covalent_fragments(&fx.structure).1, 2);
            let w_h = pseudo_sym(fx.n, 0.51, 0.03);
            let (trial, ws_direct, qb, mb, gr) = ext_pen_gradient_and_pullback(
                &fx.structure, &fx.shells, &fx.ao2atom, &[1.0],
                &fx.basis.overlap, &fx.basis.embedding, &w_h,
            ).unwrap();
            let ws = ws_direct + external_frame_lagrangian_to_w_s(
                &fx.basis.overlap, &fx.basis.embedding, &trial, &qb, Some(&mb),
            );
            let grad = one_electron_fixed_gradient(
                &fx.structure, &fx.shells, &fx.ao2atom, &w_h, &ws,
            ) + qvszp_basis_param_gradient(
                &fx.structure, &fx.shells, &fx.ao2atom, fx.basis.embedding.ncols(),
                &ws, &w_h, None,
            ).unwrap() + gr;
            let direction = Array2::from_shape_fn((fx.structure.natoms, 3), |(a, d)| {
                (0.31 + 0.43 * (3 * a + d) as f64).sin()
            });
            let analytic: f64 = grad.iter().zip(&direction).map(|(a, b)| a * b).sum();
            let energy = |step: f64| {
                let mut structure = fx.structure.clone();
                for atom in 0..structure.natoms {
                    for dir in 0..3 {
                        structure.positions[atom][dir] += step * direction[[atom, dir]];
                    }
                }
                let native = Gxtb::default().prepare(structure).unwrap();
                let basis = EnlargedGaussianBasis::from_native_ri(
                    &native, &[1.0], 86, Some(WB97M_V_OMEGA),
                ).unwrap();
                w_h.iter().zip(&basis.hcore).map(|(w, h)| w * h).sum::<f64>()
            };
            let step = 1e-5;
            let fd = (energy(step) - energy(-step)) / (2.0 * step);
            let err = (analytic - fd).abs();
            eprintln!("{name} forward core: analytic={analytic:.12e} fd={fd:.12e} err={err:.3e}");
            assert!(analytic.abs() > 1e-7, "{name}: vacuous direction");
            assert!(err < 5e-7, "{name}: forward core gradient error {err:e}");
        }
    }



    #[test]
    fn periodic_core_and_overlap_match_forward_fd() {
        use mctc::io::{Lattice, PeriodicBoundary};
        let lattice = nalgebra::Matrix3::new(
            8.0, 0.4, 0.1, 0.0, 9.0, 0.2, 0.0, 0.0, 10.0,
        );
        let structure = Structure::new(
            vec![Element::H; 2],
            vec![Point3::new(0.4, 0.3, 0.5), Point3::new(6.95, 0.5, 0.65)],
        ).unwrap().with_lattice(Lattice::new(lattice), PeriodicBoundary::Bulk);
        let method = Gxtb::default().with_gamma_exchange_truncation(2.5, 3.5).unwrap();
        let native = method.clone().prepare(structure.clone()).unwrap();
        let basis = EnlargedGaussianBasis::from_native_ri(
            &native, &[1.0], 86, Some(WB97M_V_OMEGA),
        ).unwrap();
        let n = basis.overlap.nrows();
        let n0 = basis.embedding.ncols();
        let wh = pseudo_sym(n, 0.51, 0.03);
        let ws = pseudo_sym(n, 0.17, 0.05);
        let (trial, ws_pen, qb, mb, gr) = ext_pen_gradient_and_pullback(
            &structure, &basis.shells, &basis.ao2atom, &[1.0],
            &basis.overlap, &basis.embedding, &wh,
        ).unwrap();
        let ws_total = ws_pen + &ws + external_frame_lagrangian_to_w_s(
            &basis.overlap, &basis.embedding, &trial, &qb, Some(&mb),
        );
        let (ws_raw, ws_native) = periodic_overlap_pullback(
            &structure, &basis.shells, &basis.embedding, &trial,
            native.overlap().unwrap(), &ws_total,
        ).unwrap();
        let zero_native = Array2::zeros((n0,n0));
        let options = Default::default();
        let g_native = native.fock_response(&zero_native, &options).unwrap()
            .explicit_nuclear_derivative_contraction(&zero_native, &ws_native).unwrap().gradient;
        let g_raw = one_electron_fixed_gradient(
            &structure, &basis.shells, &basis.ao2atom, &wh, &ws_raw,
        );
        let g_param = qvszp_basis_param_gradient(
            &structure, &basis.shells, &basis.ao2atom, n0, &ws_raw, &wh, None,
        ).unwrap();
        let gradient = &g_raw + &g_param + &gr + &g_native;
        let branch_minima = |s: &Structure, b: &EnlargedGaussianBasis, sn: &Array2<f64>| {
            let raw = evaluate_one_electron_matrices(s, &b.shells, &b.ao2atom, n).overlap;
            let e = DMatrix::from_fn(n, n0, |i,j| b.embedding[[i,j]]);
            let t = DMatrix::from_fn(n, trial.ncols(), |i,j| trial[[i,j]]);
            let native = DMatrix::from_fn(n0, n0, |i,j| sn[[i,j]]);
            let raw = DMatrix::from_fn(n, n, |i,j| raw[[i,j]]);
            let et = (e.transpose()*&e).lu().solve(&e.transpose()).unwrap().transpose();
            let p = &et*e.transpose();
            let q = DMatrix::identity(n,n)-&p;
            let s1 = &raw+&et*(&native-e.transpose()*&raw*&e)*et.transpose();
            let minimum = |metric: &DMatrix<f64>| {
                let cross = e.transpose()*metric*&t;
                let projection = native.clone().lu().solve(&cross).unwrap();
                (t.transpose()*metric*&t-cross.transpose()*projection)
                    .symmetric_eigenvalues().iter().copied().fold(f64::INFINITY, f64::min)
            };
            let before = minimum(&s1);
            let cross = &p*&s1*&q;
            let s2 = &s1-0.75*(&cross+cross.transpose())
                +0.45*(&q*(DMatrix::identity(n,n)-&s1)*&q);
            let after = minimum(&s2);
            (before, after, if before < 0.25 { if after < 0.10 {2} else {1} } else {0})
        };
        let central_branch = branch_minima(&structure, &basis, native.overlap().unwrap());
        eprintln!("Bulk core overlap branch central: {central_branch:?}");
        let energy = |s: Structure| {
            let displaced = method.clone().prepare(s.clone()).unwrap();
            let b = EnlargedGaussianBasis::from_native_ri(
                &displaced, &[1.0], 86, Some(WB97M_V_OMEGA),
            ).unwrap();
            let branch = branch_minima(&s, &b, displaced.overlap().unwrap());
            eprintln!("Bulk core overlap branch displaced: {branch:?}");
            assert_eq!(branch.2, central_branch.2, "overlap branch crossed in FD oracle");
            wh.iter().zip(&b.hcore).map(|(w,h)| w*h).sum::<f64>()
                + ws.iter().zip(&b.overlap).map(|(w,s)| w*s).sum::<f64>()
        };
        let step = 1e-5;
        let mut signal = 0.0_f64;
        for dir in 0..3 {
            let value = |delta: f64| {
                let mut s = structure.clone();
                s.positions[0][dir] -= 0.5*delta;
                s.positions[1][dir] += 0.5*delta;
                energy(s)
            };
            let fd = (value(step)-value(-step))/(2.0*step);
            let directional = |g: &Array2<f64>| 0.5*(g[[1,dir]]-g[[0,dir]]);
            let analytic = directional(&gradient);
            let error = (analytic-fd).abs();
            signal = signal.max(fd.abs());
            eprintln!("Bulk full core dir={dir}: analytic={analytic:.12e} fd={fd:.12e} error={error:.3e}; raw={} param={} explicit_penalty={} native_overlap={}",
                directional(&g_raw), directional(&g_param), directional(&gr), directional(&g_native));
            assert!(error < 5e-7, "periodic full core/overlap error {error:e}");
        }
        assert!(signal > 1e-5);
    }

    #[test]
    fn periodic_overlap_branches_match_fd() {
        use mctc::io::{Lattice, PeriodicBoundary};
        let structure = Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::new(1.0, 1.0, 1.0), Point3::new(1.9, 1.0, 1.0)],
        ).unwrap().with_lattice(
            Lattice::new(nalgebra::Matrix3::identity() * 20.0), PeriodicBoundary::Bulk,
        );
        let shells: Vec<_> = structure.positions.iter().enumerate().map(|(i, p)| ShellSpec {
            center: [p.x, p.y, p.z], l: 0, ao_offset: i, components: vec![[0, 0, 0]],
            exponents: vec![0.5], coefficients: vec![(1.0 / PI).powf(0.75)],
        }).collect();
        let embed = Array2::from_shape_vec((2, 1), vec![1.0, 0.0]).unwrap();
        let trial = Array2::from_shape_vec((2, 1), vec![0.0, 1.0]).unwrap();
        let w = Array2::from_shape_vec((2, 2), vec![0.2, 0.37, 0.37, -0.15]).unwrap();
        let raw_overlap = |sh: &[ShellSpec]| {
            evaluate_one_electron_matrices(&structure, sh, &[0, 1], 2).overlap
        };
        // For E=(1,0)^T and T=(0,1)^T, the production matrix operations
        // reduce independently to these scalar Schur-complement expressions.
        let forward = |raw: &Array2<f64>, native: f64| {
            let mut cross = raw[[0, 1]];
            let mut external = raw[[1, 1]];
            let mut branch = 0;
            if external - cross * cross / native < 0.25 {
                branch = 1;
                cross *= 0.25;
                external = 0.55 * external + 0.45;
                if external - cross * cross / native < 0.10 {
                    branch = 2;
                    cross = 0.0;
                    external = 1.0;
                }
            }
            (w[[0, 0]] * native + 2.0 * w[[0, 1]] * cross
                + w[[1, 1]] * external, branch)
        };
        let raw = raw_overlap(&shells);
        let zero = Array2::zeros((2, 2));
        for (native_value, expected_branch) in [(2.0, 0), (0.7, 1), (0.04, 2)] {
            assert_eq!(forward(&raw, native_value).1, expected_branch);
            let native = Array2::from_elem((1, 1), native_value);
            let (w_raw, w_native) = periodic_overlap_pullback(
                &structure, &shells, &embed, &trial, &native, &w,
            ).unwrap();
            let gradient = one_electron_term_gradients(
                &structure, &shells, &[0, 1], &w_raw, &zero, &zero, &zero,
            ).grad_s;
            let step = 1e-6;
            let mut plus = shells.clone();
            let mut minus = shells.clone();
            plus[1].center[0] += step;
            minus[1].center[0] -= step;
            let ep = forward(&raw_overlap(&plus), native_value);
            let em = forward(&raw_overlap(&minus), native_value);
            assert_eq!(ep.1, expected_branch);
            assert_eq!(em.1, expected_branch);
            let fd_raw = (ep.0 - em.0) / (2.0 * step);
            let fd_native = (forward(&raw, native_value + step).0
                - forward(&raw, native_value - step).0) / (2.0 * step);
            let raw_error = (gradient[[1, 0]] - fd_raw).abs();
            let native_error = (w_native[[0, 0]] - fd_native).abs();
            eprintln!("overlap branch {expected_branch}: raw_error={raw_error:.3e} native_error={native_error:.3e}");
            assert!(w_native[[0, 0]].abs() > 0.1);
            if expected_branch < 2 {
                assert!(gradient[[1, 0]].abs() > 1e-3);
            } else {
                assert!(w_raw.iter().all(|v| v.abs() < 1e-14));
            }
            assert!(raw_error < 1e-8 && native_error < 1e-8);
        }
    }


    #[test]
    fn periodic_parameter_integrals_match_forward_fd() {
        use mctc::io::{Lattice, PeriodicBoundary};
        for (name, first_element, separation) in [
            ("H2", Element::H, 1.4),
            ("LiH", Element::Lithium, 3.0),
        ] {
            let structure = Structure::new(
                vec![first_element, Element::H],
                vec![Point3::new(0.3, 1.0, 1.0),
                     Point3::new(10.3 - separation, 1.1, 1.2)],
            ).unwrap().with_lattice(
                Lattice::new(nalgebra::Matrix3::identity() * 10.0), PeriodicBoundary::Bulk,
            );
            let build = |s: &Structure| {
                let native = Gxtb::default().with_gamma_exchange_truncation(3.5, 4.5).unwrap()
                    .prepare(s.clone()).unwrap();
                let basis = EnlargedGaussianBasis::from_native_ri(
                    &native, &[1.0], 86, Some(WB97M_V_OMEGA),
                ).unwrap();
                let (eri_shells, _) = ri_eri_shells(s, &basis.shells, &basis.ao2atom).unwrap();
                Fix { structure: s.clone(), shells: basis.shells.clone(), eri_shells,
                    ao2atom: basis.ao2atom.clone(), n: basis.overlap.nrows(), basis }
            };
            let fx = build(&structure);
            let ws = pseudo_sym(fx.n, 0.17, 0.05);
            let wh = pseudo_sym(fx.n, 0.41, 0.04);
            let pj = pseudo_sym(fx.n, 0.72, 0.02);
            let zero = Array2::zeros((fx.n, fx.n));
            let kt = vec![(pj.clone(), 0.25)];
            let inp = ri_input(&fx, &fx.eri_shells, &pj, &kt);
            let gc1 = one_electron_fixed_gradient(&structure, &fx.shells, &fx.ao2atom, &wh, &ws);
            let gp1 = qvszp_basis_param_gradient(
                &structure, &fx.shells, &fx.ao2atom, fx.basis.embedding.ncols(),
                &ws, &wh, None,
            ).unwrap();
            let gc2 = ri_fixed_energy_gradient(&inp, true).gradient.unwrap();
            let gp2 = qvszp_basis_param_gradient(
                &structure, &fx.shells, &fx.ao2atom, fx.basis.embedding.ncols(),
                &zero, &zero, Some(&inp),
            ).unwrap();
            let energy = |delta: f64| {
                let displaced = displaced_structure(&structure, 0, 0, delta);
                assert_eq!(displaced.periodic, PeriodicBoundary::Bulk);
                let fd_fx = build(&displaced);
                let m = evaluate_one_electron_matrices(
                    &displaced, &fd_fx.shells, &fd_fx.ao2atom, fd_fx.n,
                );
                let e1 = ws.iter().zip(&m.overlap).map(|(w,v)| w*v).sum::<f64>()
                    + wh.iter().zip(&m.core_hamiltonian).map(|(w,v)| w*v).sum::<f64>();
                let e2 = ri_fixed_energy_gradient(
                    &ri_input(&fd_fx, &fd_fx.eri_shells, &pj, &kt), false,
                ).energy();
                (e1, e2)
            };
            let step = 1e-5;
            let ep = energy(step);
            let em = energy(-step);
            let fd1 = (ep.0-em.0)/(2.0*step);
            let fd2 = (ep.1-em.1)/(2.0*step);
            let a1 = gc1[[0,0]]+gp1[[0,0]];
            let a2 = gc2[[0,0]]+gp2[[0,0]];
            eprintln!("Bulk {name} rebuilt basis: 1e center={} param={} total={a1} fd={fd1}; RI center={} param={} total={a2} fd={fd2}",
                gc1[[0,0]], gp1[[0,0]], gc2[[0,0]], gp2[[0,0]]);
            assert!((a1-fd1).abs() < 5e-7, "{name}: periodic parameter 1e error {}", a1-fd1);
            assert!((a2-fd2).abs() < 5e-7, "{name}: periodic parameter RI error {}", a2-fd2);
        }
    }

    #[test]
    fn periodic_raw_integrals_match_center_fd() {
        use mctc::io::{Lattice, PeriodicBoundary};
        let structure = Structure::new(
            vec![Element::Lithium, Element::H],
            vec![Point3::new(0.3, 1.0, 1.0), Point3::new(7.3, 1.1, 1.2)],
        ).unwrap().with_lattice(
            Lattice::new(nalgebra::Matrix3::identity() * 10.0), PeriodicBoundary::Bulk,
        );
        let native = Gxtb::default().with_gamma_exchange_truncation(3.5, 4.5).unwrap()
            .prepare(structure.clone()).unwrap();
        let basis = EnlargedGaussianBasis::from_native_ri(
            &native, &[1.0], 86, Some(WB97M_V_OMEGA),
        ).unwrap();
        let (eri_shells, _) = ri_eri_shells(&structure, &basis.shells, &basis.ao2atom).unwrap();
        let fx = Fix {
            structure, shells: basis.shells.clone(), eri_shells,
            ao2atom: basis.ao2atom.clone(), n: basis.overlap.nrows(), basis,
        };
        let ws = pseudo_sym(fx.n, 0.17, 0.05);
        let wh = pseudo_sym(fx.n, 0.41, 0.04);
        let pj = pseudo_sym(fx.n, 0.72, 0.02);
        let kt = vec![(pj.clone(), 0.25)];
        let ri = ri_fixed_energy_gradient(&ri_input(&fx, &fx.eri_shells, &pj, &kt), true);
        let g1 = one_electron_fixed_gradient(&fx.structure, &fx.shells, &fx.ao2atom, &wh, &ws);
        let g2 = ri.gradient.as_ref().unwrap();
        let zero = Array2::zeros((fx.n, fx.n));
        let f = fx.basis.ri.fock_1e2e_from_density(&zero, &pj);
        let e_prod = 0.5 * pj.iter().zip(&f).map(|(a, b)| a * b).sum::<f64>();
        assert!((ri.energy() - e_prod).abs() < 1e-5,
            "periodic RI value differs from production: analytic={} production={e_prod}", ri.energy());
        let step = 1e-5;
        for (atom, dir) in [(0, 0), (1, 1)] {
            let eval = |delta: f64| {
                let structure = displaced_structure(&fx.structure, atom, dir, delta);
                assert_eq!(structure.periodic, PeriodicBoundary::Bulk);
                assert!(structure.lattice.is_some());
                let shells = displaced(&fx, &fx.shells, atom, dir, delta);
                let eri_shells = displaced(&fx, &fx.eri_shells, atom, dir, delta);
                let m = evaluate_one_electron_matrices(&structure, &shells, &fx.ao2atom, fx.n);
                let e1 = ws.iter().zip(&m.overlap).map(|(w, v)| w * v).sum::<f64>()
                    + wh.iter().zip(&m.core_hamiltonian).map(|(w, v)| w * v).sum::<f64>();
                let e2 = ri_fixed_energy_gradient(&ri_input(&fx, &eri_shells, &pj, &kt), false).energy();
                (e1, e2)
            };
            let ep = eval(step);
            let em = eval(-step);
            let fd1 = (ep.0 - em.0) / (2.0 * step);
            let fd2 = (ep.1 - em.1) / (2.0 * step);
            eprintln!("Bulk LiH atom={atom} dir={dir}: d1e={} fd={fd1} dRI={} fd={fd2}",
                g1[[atom, dir]], g2[[atom, dir]]);
            assert!((g1[[atom, dir]] - fd1).abs() < 1e-7);
            assert!((g2[[atom, dir]] - fd2).abs() < 1e-7);
        }
    }

    #[test]
    fn ri_energy_matches_production_f32_path() {
        for (name, el, pos) in molecules() {
            let fx = fixture(&el, &pos);
            let p = pseudo_sym(fx.n, 0.4, 0.3);
            let kt = vec![(p.clone(), 0.25)];
            let r = ri_fixed_energy_gradient(&ri_input(&fx, &fx.eri_shells, &p, &kt), false);
            let zeros = Array2::<f64>::zeros((fx.n, fx.n));
            let f = fx.basis.ri.fock_1e2e_from_density(&zeros, &p);
            let e_prod = 0.5 * p.iter().zip(&f).map(|(a, b)| a * b).sum::<f64>();
            eprintln!(
                "{name}: n={} E_ref(f64,unscreened)={:.10} E_prod(f32)={:.10} diff={:.3e}",
                fx.n, r.energy(), e_prod, r.energy() - e_prod
            );
            assert!((r.energy() - e_prod).abs() < 1e-4 * (1.0 + e_prod.abs()));
        }
    }

    fn fd_check(name: &str, fx: &Fix, pj: &Array2<f64>, kt: &[(Array2<f64>, f64)]) -> f64 {
        let t0 = std::time::Instant::now();
        let an = ri_fixed_energy_gradient(&ri_input(fx, &fx.eri_shells, pj, kt), true);
        let t_an = t0.elapsed();
        let g = an.gradient.unwrap();
        let h = 1e-4;
        let mut worst: f64 = 0.0;
        for atom in 0..fx.structure.natoms {
            for dir in 0..3 {
                let ep = ri_fixed_energy_gradient(
                    &ri_input(fx, &displaced(fx, &fx.eri_shells, atom, dir, h), pj, kt),
                    false,
                )
                .energy();
                let em = ri_fixed_energy_gradient(
                    &ri_input(fx, &displaced(fx, &fx.eri_shells, atom, dir, -h), pj, kt),
                    false,
                )
                .energy();
                let fd = (ep - em) / (2.0 * h);
                worst = worst.max((fd - g[[atom, dir]]).abs());
            }
        }
        let tot: f64 = g.column(0).sum().abs() + g.column(1).sum().abs() + g.column(2).sum().abs();
        eprintln!("{name}: RI fixed-density gradient max|analytic-FD| = {worst:.3e}, |sum_atoms| = {tot:.3e}, analytic time {t_an:?}");
        worst
    }

    #[test]
    fn ri_gradient_closed_shell_matches_frozen_fd() {
        for (name, el, pos) in molecules() {
            let fx = fixture(&el, &pos);
            let p = pseudo_sym(fx.n, 0.4, 0.3);
            let kt = vec![(p.clone(), 0.25)];
            let worst = fd_check(name, &fx, &p, &kt);
            assert!(worst < 1e-7, "{name}: {worst:e}");
        }
    }

    #[test]
    fn ri_gradient_spin_polarized_matches_frozen_fd() {
        let (name, el, pos) = molecules().into_iter().find(|m| m.0 == "OH").unwrap();
        let fx = fixture(&el, &pos);
        let pa = pseudo_sym(fx.n, 0.2, 0.25);
        let pb = pseudo_sym(fx.n, 1.3, 0.2);
        let pj = &pa + &pb;
        let kt = vec![(pa, 0.5), (pb, 0.5)];
        let worst = fd_check(name, &fx, &pj, &kt);
        assert!(worst < 1e-7, "{name}: {worst:e}");
    }

    fn xyz_fixture(rel: &str) -> Fix {
        let path = format!("{}/../../{rel}", env!("CARGO_MANIFEST_DIR"));
        let txt = std::fs::read_to_string(path).unwrap();
        let mut el = Vec::new();
        let mut pos = Vec::new();
        for line in txt.lines().skip(2) {
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() < 4 {
                continue;
            }
            el.push(match f[0] {
                "H" => Element::H,
                "C" => Element::Carbon,
                "N" => Element::Nitrogen,
                "O" => Element::Oxygen,
                other => panic!("element {other}"),
            });
            let b = 1.8897261246;
            pos.push([f[1].parse::<f64>().unwrap() * b, f[2].parse::<f64>().unwrap() * b, f[3].parse::<f64>().unwrap() * b]);
        }
        fixture(&el, &pos)
    }

    #[test]
    #[ignore = "timing + spot FD on caffeine; run with --release --ignored"]
    fn ri_gradient_caffeine_timing_and_spot_fd() {
        let fx = xyz_fixture("bench_data/caffeine.xyz");
        let p = pseudo_sym(fx.n, 0.4, 0.05);
        let kt = vec![(p.clone(), 0.25)];
        let t0 = std::time::Instant::now();
        let an = ri_fixed_energy_gradient(&ri_input(&fx, &fx.eri_shells, &p, &kt), true);
        eprintln!("caffeine n_ao={} natoms={} energy+gradient wall {:?}", fx.n, fx.structure.natoms, t0.elapsed());
        let g = an.gradient.unwrap();
        let t1 = std::time::Instant::now();
        let e0 = ri_fixed_energy_gradient(&ri_input(&fx, &fx.eri_shells, &p, &kt), false).energy();
        eprintln!("caffeine energy-only wall {:?} (E={e0:.8})", t1.elapsed());
        let h = 1e-4;
        for (atom, dir) in [(0usize, 0usize), (5, 2), (13, 1)] {
            let ep = ri_fixed_energy_gradient(&ri_input(&fx, &displaced(&fx, &fx.eri_shells, atom, dir, h), &p, &kt), false).energy();
            let em = ri_fixed_energy_gradient(&ri_input(&fx, &displaced(&fx, &fx.eri_shells, atom, dir, -h), &p, &kt), false).energy();
            let fd = (ep - em) / (2.0 * h);
            eprintln!("caffeine atom{atom} dir{dir}: analytic {:.9} fd {:.9} diff {:.2e}", g[[atom, dir]], fd, (fd - g[[atom, dir]],).0.abs());
        }
    }

    fn displaced_structure(structure: &Structure, atom: usize, dir: usize, delta: f64) -> Structure {
        let mut displaced = structure.clone();
        match dir {
            0 => displaced.positions[atom].x += delta,
            1 => displaced.positions[atom].y += delta,
            _ => displaced.positions[atom].z += delta,
        }
        displaced
    }

    fn sym_inv_sqrt(s: &Array2<f64>) -> Array2<f64> {
        let n = s.nrows();
        let dm = DMatrix::from_fn(n, n, |i, j| 0.5 * (s[[i, j]] + s[[j, i]]));
        let eig = nalgebra::SymmetricEigen::new(dm);
        let u = &eig.eigenvectors;
        let d = DMatrix::from_diagonal(&nalgebra::DVector::from_fn(n, |k, _| {
            1.0 / eig.eigenvalues[k].max(1e-12).sqrt()
        }));
        let x = u * d * u.transpose();
        Array2::from_shape_fn((n, n), |(i, j)| 0.5 * (x[(i, j)] + x[(j, i)]))
    }

    fn external_q_and_mq(
        s: &Array2<f64>,
        embed: &Array2<f64>,
        trial: &Array2<f64>,
    ) -> (Array2<f64>, Array2<f64>) {
        let n = s.nrows();
        let n_ref = embed.ncols();
        let n_ext = trial.ncols();
        let s_dm = DMatrix::from_fn(n, n, |i, j| 0.5 * (s[[i, j]] + s[[j, i]]));
        let e_dm = DMatrix::from_fn(n, n_ref, |i, j| embed[[i, j]]);
        let t_dm = DMatrix::from_fn(n, n_ext, |i, j| trial[[i, j]]);
        let s0 = e_dm.transpose() * &s_dm * &e_dm;
        let s0_inv = s0.try_inverse().unwrap();
        let q0 = &t_dm - &e_dm * (&s0_inv * (e_dm.transpose() * &s_dm * &t_dm));
        let mq_raw = q0.transpose() * &s_dm * &q0;
        let mq = DMatrix::from_fn(n_ext, n_ext, |i, j| 0.5 * (mq_raw[(i, j)] + mq_raw[(j, i)]));
        let eig_q = nalgebra::SymmetricEigen::new(mq.clone());
        let uq = &eig_q.eigenvectors;
        let y = uq
            * DMatrix::from_diagonal(&nalgebra::DVector::from_fn(n_ext, |k, _| {
                1.0 / eig_q.eigenvalues[k].max(1e-10).sqrt()
            }))
            * uq.transpose();
        let q = &q0 * y;
        (
            Array2::from_shape_fn((n, n_ext), |(i, j)| q[(i, j)]),
            Array2::from_shape_fn((n_ext, n_ext), |(i, j)| mq[(i, j)]),
        )
    }

    #[test]
    fn all_analytic_derivative_deliverables_match_fd_oracles() {
        use crate::xtb::wgxtb::wb97mv::Wb97mVExternalSpace;

        let h = 1e-5;
        for (name, el, pos) in molecules() {
            let t_mol = std::time::Instant::now();
            let fx = fixture(&el, &pos);
            let natoms = fx.structure.natoms;
            let n = fx.n;
            let n_ref = fx.basis.embedding.ncols();

            // -----------------------------------------------------------------
            // Deliverable 1: Analytic 1e matrices & fixed-parameter nuclear grad
            // -----------------------------------------------------------------
            let mats0 = evaluate_one_electron_matrices(&fx.structure, &fx.shells, &fx.ao2atom, n);
            let diff_s = (&mats0.overlap - &fx.basis.overlap)
                .mapv(f64::abs)
                .fold(0.0_f64, |a, &b| a.max(b));
            assert!(
                diff_s < 1e-12,
                "{name}: overlap mismatch vs EnlargedGaussianBasis: dS={diff_s:e}"
            );

            let w_s = pseudo_sym(n, 0.15, 0.25);
            let w_t = pseudo_sym(n, 0.45, 0.20);
            let w_v = pseudo_sym(n, 0.75, 0.18);
            let w_hpk = pseudo_sym(n, 1.05, 0.22);
            let w_h = pseudo_sym(n, 0.33, 0.24);
            let term_grads = one_electron_term_gradients(
                &fx.structure,
                &fx.shells,
                &fx.ao2atom,
                &w_s,
                &w_t,
                &w_v,
                &w_hpk,
            );
            let comb_1e_grad =
                one_electron_fixed_gradient(&fx.structure, &fx.shells, &fx.ao2atom, &w_h, &w_s);

            let (mut err_s, mut err_t, mut err_v, mut err_hpk, mut err_1e) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for atom in 0..natoms {
                for dir in 0..3 {
                    let sp = displaced_structure(&fx.structure, atom, dir, h);
                    let sm = displaced_structure(&fx.structure, atom, dir, -h);
                    let shp = displaced(&fx, &fx.shells, atom, dir, h);
                    let shm = displaced(&fx, &fx.shells, atom, dir, -h);
                    let mp = evaluate_one_electron_matrices(&sp, &shp, &fx.ao2atom, n);
                    let mm = evaluate_one_electron_matrices(&sm, &shm, &fx.ao2atom, n);
                    let tr = |w: &Array2<f64>, m: &Array2<f64>| -> f64 {
                        w.iter().zip(m.iter()).map(|(a, b)| a * b).sum()
                    };
                    let fd_s = (tr(&w_s, &mp.overlap) - tr(&w_s, &mm.overlap)) / (2.0 * h);
                    let fd_t = (tr(&w_t, &mp.kinetic) - tr(&w_t, &mm.kinetic)) / (2.0 * h);
                    let fd_v = (tr(&w_v, &mp.nuclear_attraction)
                        - tr(&w_v, &mm.nuclear_attraction))
                        / (2.0 * h);
                    let fd_hpk = (tr(&w_hpk, &mp.hpk_projector) - tr(&w_hpk, &mm.hpk_projector))
                        / (2.0 * h);
                    let fd_1e = (tr(&w_s, &mp.overlap) + tr(&w_h, &mp.core_hamiltonian)
                        - tr(&w_s, &mm.overlap)
                        - tr(&w_h, &mm.core_hamiltonian))
                        / (2.0 * h);
                    err_s = err_s.max((fd_s - term_grads.grad_s[[atom, dir]]).abs());
                    err_t = err_t.max((fd_t - term_grads.grad_t[[atom, dir]]).abs());
                    err_v = err_v.max((fd_v - term_grads.grad_v_nuc[[atom, dir]]).abs());
                    err_hpk = err_hpk.max((fd_hpk - term_grads.grad_v_hpk[[atom, dir]]).abs());
                    err_1e = err_1e.max((fd_1e - comb_1e_grad[[atom, dir]]).abs());
                }
            }
            assert!(
                err_s < 1e-7 && err_t < 1e-7 && err_v < 1e-7 && err_hpk < 1e-7 && err_1e < 1e-7,
                "{name}: Deliverable 1 FD mismatch: dS={err_s:e} dT={err_t:e} dV={err_v:e} dHPK={err_hpk:e} d1e={err_1e:e}"
            );

            // -----------------------------------------------------------------
            // Deliverable 2: S^{-1/2} and external-space Q(S) frame connection
            // -----------------------------------------------------------------
            let x_bar = Array2::from_shape_fn((n, n), |(i, j)| {
                0.2 * (0.3 + 0.19 * (i as f64 + 1.0) - 0.13 * (j as f64 + 1.0)).cos()
            });
            let ws_x = sym_orth_lagrangian_to_w_s(&mats0.overlap, &x_bar);
            let grad_x = one_electron_term_gradients(
                &fx.structure,
                &fx.shells,
                &fx.ao2atom,
                &ws_x,
                &Array2::zeros((n, n)),
                &Array2::zeros((n, n)),
                &Array2::zeros((n, n)),
            )
            .grad_s;

            let n_ext = n - n_ref;
            let mut embed = Array2::<f64>::zeros((n, n_ref));
            for i in 0..n_ref {
                embed[[i, i]] = 1.0;
            }
            let mut trial = Array2::<f64>::zeros((n, n_ext));
            for j in 0..n_ext {
                trial[[n_ref + j, j]] = 1.0;
            }
            let q_bar = Array2::from_shape_fn((n, n_ext), |(i, j)| {
                0.17 * (0.5 + 0.23 * (i as f64 + 1.0) + 0.31 * (j as f64 + 1.0)).sin()
            });
            let mq_bar = pseudo_sym(n_ext, 0.8, 0.15);
            let ws_q = external_frame_lagrangian_to_w_s(
                &mats0.overlap,
                &embed,
                &trial,
                &q_bar,
                Some(&mq_bar),
            );
            let grad_q = one_electron_term_gradients(
                &fx.structure,
                &fx.shells,
                &fx.ao2atom,
                &ws_q,
                &Array2::zeros((n, n)),
                &Array2::zeros((n, n)),
                &Array2::zeros((n, n)),
            )
            .grad_s;

            let (mut err_frame_x, mut err_frame_q) = (0.0_f64, 0.0_f64);
            for atom in 0..natoms {
                for dir in 0..3 {
                    let shp = displaced(&fx, &fx.shells, atom, dir, h);
                    let shm = displaced(&fx, &fx.shells, atom, dir, -h);
                    let mp = evaluate_one_electron_matrices(&fx.structure, &shp, &fx.ao2atom, n);
                    let mm = evaluate_one_electron_matrices(&fx.structure, &shm, &fx.ao2atom, n);
                    let xp = sym_inv_sqrt(&mp.overlap);
                    let xm = sym_inv_sqrt(&mm.overlap);
                    let fd_x: f64 = x_bar
                        .iter()
                        .zip(xp.iter().zip(xm.iter()))
                        .map(|(&xb, (&a, &b))| xb * (a - b) / (2.0 * h))
                        .sum();
                    err_frame_x = err_frame_x.max((fd_x - grad_x[[atom, dir]]).abs());

                    let (qp, mqp) = external_q_and_mq(&mp.overlap, &embed, &trial);
                    let (qm, mqm) = external_q_and_mq(&mm.overlap, &embed, &trial);
                    let fd_q1: f64 = q_bar
                        .iter()
                        .zip(qp.iter().zip(qm.iter()))
                        .map(|(&qb, (&a, &b))| qb * (a - b) / (2.0 * h))
                        .sum();
                    let fd_q2: f64 = mq_bar
                        .iter()
                        .zip(mqp.iter().zip(mqm.iter()))
                        .map(|(&mb, (&a, &b))| mb * (a - b) / (2.0 * h))
                        .sum();
                    err_frame_q = err_frame_q.max((fd_q1 + fd_q2 - grad_q[[atom, dir]]).abs());
                }
            }
            assert!(
                err_frame_x < 1e-7 && err_frame_q < 1e-7,
                "{name}: Deliverable 2 FD mismatch: d(S^-1/2)={err_frame_x:e} dQ={err_frame_q:e}"
            );

            // -----------------------------------------------------------------
            // Deliverable 3: q-vSZP basis-parameter chain rule (1e + RI)
            // -----------------------------------------------------------------
            let (q_eff0, dq_eff_an) = qvszp_q_eff_and_nuclear_grad(&fx.structure).unwrap();
            let p_j = pseudo_sym(n, 0.4, 0.25);
            let k_terms = if name == "OH" {
                let pa = pseudo_sym(n, 0.2, 0.15);
                let pb = pseudo_sym(n, 1.3, 0.12);
                vec![(pa, 0.5), (pb, 0.5)]
            } else {
                vec![(p_j.clone(), 0.25)]
            };
            let ri_inp0 = ri_input(&fx, &fx.eri_shells, &p_j, &k_terms);
            let tot_1e_ri_grad = total_fixed_mo_1e_ri_gradient(
                &fx.structure,
                &fx.shells,
                &fx.ao2atom,
                n_ref,
                &w_s,
                &w_h,
                &ri_inp0,
            )
            .unwrap();

            let (mut err_qeff, mut err_tot_1e_ri) = (0.0_f64, 0.0_f64);
            let mut worst_tot_component = (0, 0);
            let mut err_parameter_fd_step = 0.0_f64;
            // Rebuilding the RI metric amplifies scalar roundoff at 1e-5 Bohr.
            // The H2O step ladder resolves that noise at 8e-5 and 4e-5 Bohr.
            // Check both steps against the original 1e-7 derivative bound.
            let parameter_fd_step = 8.0 * h;
            let eval_full_1e_ri = |st: &Structure| -> f64 {
                let nat = Gxtb::default().prepare(st.clone()).unwrap();
                let bas = EnlargedGaussianBasis::from_native_ri(
                    &nat,
                    &[1.0],
                    86,
                    Some(WB97M_V_OMEGA),
                )
                .unwrap();
                let (eri_sh, _) = ri_eri_shells(st, &bas.shells, &bas.ao2atom).unwrap();
                let mats = evaluate_one_electron_matrices(st, &bas.shells, &bas.ao2atom, n);
                let e_s: f64 = w_s.iter().zip(mats.overlap.iter()).map(|(a, b)| a * b).sum();
                let e_h: f64 = w_h
                    .iter()
                    .zip(mats.core_hamiltonian.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let inp = RiFixedInput {
                    structure: st,
                    eri_shells: &eri_sh,
                    ao2atom: &bas.ao2atom,
                    n,
                    natoms: st.natoms,
                    omega: WB97M_V_OMEGA,
                    p_j: &p_j,
                    j_pairs: &[],
                    k_terms: &k_terms,
                    cc_2rdms: &[],
                    c_sr: WB97M_V_HF_SHORT_RANGE,
                    c_lr_diff: WB97M_V_HF_LONG_RANGE - WB97M_V_HF_SHORT_RANGE,
                };
                let e_ri = ri_fixed_energy_gradient(&inp, false).energy();
                e_s + e_h + e_ri
            };

            for moved in 0..natoms {
                for dir in 0..3 {
                    let sp = displaced_structure(&fx.structure, moved, dir, h);
                    let sm = displaced_structure(&fx.structure, moved, dir, -h);
                    let (qp, _) = qvszp_q_eff_and_nuclear_grad(&sp).unwrap();
                    let (qm, _) = qvszp_q_eff_and_nuclear_grad(&sm).unwrap();
                    for at in 0..natoms {
                        let fd_q = (qp[at] - qm[at]) / (2.0 * h);
                        err_qeff = err_qeff.max((fd_q - dq_eff_an[at][moved][dir]).abs());
                    }
                    let fd_at_step = |step: f64| {
                        let sp = displaced_structure(&fx.structure, moved, dir, step);
                        let sm = displaced_structure(&fx.structure, moved, dir, -step);
                        (eval_full_1e_ri(&sp) - eval_full_1e_ri(&sm)) / (2.0 * step)
                    };
                    let coarse = fd_at_step(parameter_fd_step);
                    let fine = fd_at_step(0.5 * parameter_fd_step);
                    err_parameter_fd_step = err_parameter_fd_step.max((coarse - fine).abs());
                    for fd_tot in [coarse, fine] {
                        let error = (fd_tot - tot_1e_ri_grad[[moved, dir]]).abs();
                        if error > err_tot_1e_ri {
                            err_tot_1e_ri = error;
                            worst_tot_component = (moved, dir);
                        }
                    }
                }
            }
            let _ = q_eff0;
            eprintln!("{name} parameter FD: h={parameter_fd_step:.3e}, half_h={:.3e}, max_error={err_tot_1e_ri:.6e}, step_difference={err_parameter_fd_step:.6e}", 0.5 * parameter_fd_step);
            if err_tot_1e_ri >= 1e-7 {
                let (moved, dir) = worst_tot_component;
                let analytic = tot_1e_ri_grad[[moved, dir]];
                eprintln!("{name} parameter FD step diagnostic atom={moved} dir={dir} analytic={analytic:.16e} maximum_error={err_tot_1e_ri:.6e}");
                for scale in [0.5, 2.0, 4.0, 8.0] {
                    let delta = h * scale;
                    let sp = displaced_structure(&fx.structure, moved, dir, delta);
                    let sm = displaced_structure(&fx.structure, moved, dir, -delta);
                    let fd = (eval_full_1e_ri(&sp) - eval_full_1e_ri(&sm)) / (2.0 * delta);
                    eprintln!("  h={delta:.3e} fd={fd:.16e} error={:.6e}", (fd-analytic).abs());
                }
            }
            assert!(
                err_qeff < 1e-7 && err_tot_1e_ri < 1e-7 && err_parameter_fd_step < 1e-7,
                "{name}: Deliverable 3 FD mismatch: dq_eff={err_qeff:e} d(1e+RI_total)={err_tot_1e_ri:e} FD_step_difference={err_parameter_fd_step:e}"
            );

            // -----------------------------------------------------------------
            // Deliverable 4: Fixed-density XC + VV10 nuclear gradient (RKS & UKS)
            // -----------------------------------------------------------------
            let mut st_calc = fx.structure.clone();
            if name == "OH" {
                st_calc.num_unpaired = 1;
            }
            let nat0 = Gxtb::default().prepare(st_calc.clone()).unwrap();
            let space0 = Wb97mVExternalSpace::from_native(&nat0, &[1.0], 1).unwrap();
            let calc0 = &space0.physical;
            let x_orth = sym_inv_sqrt(&mats0.overlap);
            let nocc = (n_ref / 2).max(1).min(n);
            let c_full = DMatrix::from_fn(n, nocc, |mu, i| {
                0.95 * x_orth[[mu, i]] + 0.20 * x_orth[[mu, (i + 1) % n]]
            });
            let c_ref = DMatrix::from_fn(n, nocc, |mu, i| {
                0.85 * x_orth[[mu, i]] - 0.15 * x_orth[[mu, (i + 1) % n]]
            });
            let noa = nocc;
            let nob = (nocc.saturating_sub(1)).max(1);
            let c_full_pol = [
                DMatrix::from_fn(n, noa, |mu, i| {
                    0.95 * x_orth[[mu, i]] + 0.20 * x_orth[[mu, (i + 1) % n]]
                }),
                DMatrix::from_fn(n, nob, |mu, i| {
                    0.90 * x_orth[[mu, i]] - 0.18 * x_orth[[mu, (i + 1) % n]]
                }),
            ];
            let c_ref_pol = [
                DMatrix::from_fn(n, noa, |mu, i| {
                    0.82 * x_orth[[mu, i]] - 0.12 * x_orth[[mu, (i + 1) % n]]
                }),
                DMatrix::from_fn(n, nob, |mu, i| {
                    0.78 * x_orth[[mu, i]] + 0.14 * x_orth[[mu, (i + 2) % n]]
                }),
            ];
            let grad_xc_rks = calc0
                .xc_nuclear_gradient_increment(&c_full, &c_ref, &fx.ao2atom)
                .unwrap();
            let grad_xc_uks = calc0
                .xc_nuclear_gradient_increment_polarized(&c_full_pol, &c_ref_pol, &fx.ao2atom)
                .unwrap();

            let (mut err_xc_rks, mut err_xc_uks) = (0.0_f64, 0.0_f64);
            for moved in 0..natoms {
                for dir in 0..3 {
                    let sp = displaced_structure(&st_calc, moved, dir, h);
                    let sm = displaced_structure(&st_calc, moved, dir, -h);
                    let shp = displaced(&fx, &fx.shells, moved, dir, h);
                    let shm = displaced(&fx, &fx.shells, moved, dir, -h);
                    let cp = calc0.with_displaced_shells(sp, &shp).unwrap();
                    let cm = calc0.with_displaced_shells(sm, &shm).unwrap();
                    let ep_rks =
                        cp.xc_energy_from_occ(&c_full).unwrap() - cp.xc_energy_from_occ(&c_ref).unwrap();
                    let em_rks =
                        cm.xc_energy_from_occ(&c_full).unwrap() - cm.xc_energy_from_occ(&c_ref).unwrap();
                    let fd_rks = (ep_rks - em_rks) / (2.0 * h);
                    err_xc_rks = err_xc_rks.max((fd_rks - grad_xc_rks[[moved, dir]]).abs());

                    let ep_uks = cp.xc_energy_from_occ_polarized(&c_full_pol).unwrap()
                        - cp.xc_energy_from_occ_polarized(&c_ref_pol).unwrap();
                    let em_uks = cm.xc_energy_from_occ_polarized(&c_full_pol).unwrap()
                        - cm.xc_energy_from_occ_polarized(&c_ref_pol).unwrap();
                    let fd_uks = (ep_uks - em_uks) / (2.0 * h);
                    err_xc_uks = err_xc_uks.max((fd_uks - grad_xc_uks[[moved, dir]]).abs());
                }
            }
            eprintln!(
                "{name} ({:?}): D1(1e)={err_1e:.2e} D2(X,Q)=({err_frame_x:.2e},{err_frame_q:.2e}) D3(q_eff,1e+RI)=({err_qeff:.2e},{err_tot_1e_ri:.2e}) D4(RKS,UKS)=({err_xc_rks:.2e},{err_xc_uks:.2e})",
                t_mol.elapsed()
            );
            assert!(
                err_xc_rks < 1e-7 && err_xc_uks < 1e-7,
                "{name}: Deliverable 4 FD mismatch: RKS={err_xc_rks:e} UKS={err_xc_uks:e}"
            );
        }
    }
}

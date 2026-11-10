// SPDX-License-Identifier: MPL-2.0
//! Finite differences appear only here, as the oracle for the analytic adjoints.

use super::ao::{ri_mo_integrals, ri_orbital_adjoint, RiFactorView};
use super::lambda::LambdaSource;
use super::*;
use crate::ccsd::ccsd_t;
use ndarray::Array3;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

#[derive(Clone)]
struct Model {
    n: usize,
    naux: usize,
    l: Array3<f64>, // (n, n, naux) symmetric in the first two indices
    fb: Vec<f64>,
}

impl Model {
    fn new(part: CcPartition, naux: usize, scale: f64, boost: &[(usize, usize, f64)], seed: u64) -> Self {
        let n = part.nocc + part.nvir_p + part.nvir_q;
        let mut rng = Rng(seed);
        let mut l = Array3::<f64>::zeros((n, n, naux));
        for p in 0..n {
            for q in 0..=p {
                for k in 0..naux {
                    let v = scale * rng.next();
                    l[[p, q, k]] = v;
                    l[[q, p, k]] = v;
                }
            }
        }
        for &(i, a, f) in boost {
            for k in 0..naux {
                l[[i, part.nocc + a, k]] *= f;
                l[[part.nocc + a, i, k]] *= f;
            }
        }
        let mut fb = Vec::new();
        for i in 0..part.nocc {
            fb.push(-0.7 + 0.15 * i as f64);
        }
        for a in 0..part.nvir_p + part.nvir_q {
            fb.push(0.45 + 0.17 * a as f64);
        }
        Self { n, naux, l, fb }
    }

    fn g(&self) -> Array4<f64> {
        Array4::from_shape_fn((self.n, self.n, self.n, self.n), |(p, q, r, s)| {
            (0..self.naux).map(|k| self.l[[p, q, k]] * self.l[[r, s, k]]).sum::<f64>()
        })
    }

    fn eris(&self, part: CcPartition) -> RccsdEris {
        build_pseudo_eris(&self.g(), &self.fb, part, 0.0).unwrap()
    }

    fn shifted(&self, d: &Self, h: f64) -> Self {
        let mut m = self.clone();
        m.l.scaled_add(h, &d.l);
        for (x, y) in m.fb.iter_mut().zip(&d.fb) {
            *x += h * y;
        }
        m
    }

    fn random_direction(&self, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let mut d = self.clone();
        for p in 0..self.n {
            for q in 0..=p {
                for k in 0..self.naux {
                    let v = rng.next();
                    d.l[[p, q, k]] = v;
                    d.l[[q, p, k]] = v;
                }
            }
        }
        d.fb = (0..self.n).map(|_| rng.next()).collect();
        d
    }
}

fn energy(m: &Model, part: CcPartition, w: CcModelWeights) -> f64 {
    let (_, _, terms) =
        solve_converged(m.eris(part), part, w, &CcGradientSettings::converged()).unwrap();
    terms.de_cc
}

fn fd(m: &Model, d: &Model, part: CcPartition, w: CcModelWeights) -> f64 {
    let h = 2e-3;
    let e = |x: f64| energy(&m.shifted(d, x), part, w);
    (8.0 * (e(h) - e(-h)) - (e(2.0 * h) - e(-2.0 * h))) / (12.0 * h)
}

fn analytic(adj: &CcAdjoints, m: &Model, d: &Model) -> f64 {
    // dg = sum_Q (dL L^T + L dL^T); dF_base adjoint = d_fock_diag
    let n = m.n;
    let dg = Array4::from_shape_fn((n, n, n, n), |(p, q, r, s)| {
        (0..m.naux)
            .map(|k| d.l[[p, q, k]] * m.l[[r, s, k]] + m.l[[p, q, k]] * d.l[[r, s, k]])
            .sum::<f64>()
    });
    let gf = adj.d_g_folded();
    let mut de = 0.0f64;
    for (a, b) in gf.iter().zip(dg.iter()) {
        de += a * b;
    }
    for p in 0..n {
        de += adj.d_fock_diag[p] * d.fb[p];
    }
    de
}

fn check(part: CcPartition, w: CcModelWeights, m: &Model, tol: f64) -> f64 {
    let settings = CcGradientSettings::converged();
    let (solver, res, terms) = solve_converged(m.eris(part), part, w, &settings).unwrap();
    let adj = cc_adjoints(&solver, &res, part, w, &settings).unwrap();
    let mut worst = 0.0f64;
    for seed in 0..3u64 {
        let d = m.random_direction(100 + seed);
        let a = analytic(&adj, m, &d);
        let f = fd(m, &d, part, w);
        let err = (a - f).abs();
        eprintln!("  seed {seed}: analytic {a:.10e} fd {f:.10e} err {err:.2e} (de_cc {:.6e})", terms.de_cc);
        worst = worst.max(err);
        assert!(err < tol * (1.0 + f.abs()), "adjoint mismatch {a} vs {f}");
    }
    worst
}

fn part() -> CcPartition {
    CcPartition { nocc: 3, nvir_p: 2, nvir_q: 3 }
}

#[test]
fn source_conventions_match_amplitude_derivatives() {
    let p = part();
    let m = Model::new(p, 10, 0.12, &[], 7);
    let eris = m.eris(p);
    let solver = Rccsd::new(eris, CcGradientSettings::converged().ccsd);
    let res = solver.kernel().unwrap();
    let t = res.amplitudes;
    let (nocc, nvir) = t.t1.dim();
    let theta = |s: &Array4<f64>, i, j, a, b| 2.0 * s[[i, j, a, b]] - s[[i, j, b, a]];
    // unit CCSD energy and (T): quadratic in t, central differences are exact for any h
    let unit = LambdaSource::unit_ccsd(&solver.eris, &t);
    let trip = LambdaSource::triples(&solver.eris, &t).unwrap();
    let e_unit = |a: &RccsdAmplitudes| solver.energy(a);
    let e_trip = |a: &RccsdAmplitudes| ccsd_t(&solver.eris, a).unwrap();
    for (name, src, f) in [
        ("ccsd", &unit, &e_unit as &dyn Fn(&RccsdAmplitudes) -> f64),
        ("triples", &trip, &e_trip as &dyn Fn(&RccsdAmplitudes) -> f64),
    ] {
        let h = 0.25;
        let mut max1 = 0.0f64;
        for i in 0..nocc {
            for a in 0..nvir {
                let (mut tp, mut tm) = (t.clone(), t.clone());
                tp.t1[[i, a]] += h;
                tm.t1[[i, a]] -= h;
                let y1 = (f(&tp) - f(&tm)) / (2.0 * h);
                max1 = max1.max((y1 - 2.0 * src.s1[[i, a]]).abs());
            }
        }
        let mut y2 = Array4::<f64>::zeros((nocc, nocc, nvir, nvir));
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        let (mut tp, mut tm) = (t.clone(), t.clone());
                        tp.t2[[i, j, a, b]] += h;
                        tm.t2[[i, j, a, b]] -= h;
                        y2[[i, j, a, b]] = (f(&tp) - f(&tm)) / (2.0 * h);
                    }
                }
            }
        }
        let mut max2 = 0.0f64;
        for i in 0..nocc {
            for j in 0..nocc {
                for a in 0..nvir {
                    for b in 0..nvir {
                        let ysym = 0.5 * (y2[[i, j, a, b]] + y2[[j, i, b, a]]);
                        max2 = max2.max((ysym - theta(&src.s2, i, j, a, b)).abs());
                    }
                }
            }
        }
        eprintln!("source check {name}: max|y1-2 s1| {max1:.2e}  max|sym y2 - theta(s2)| {max2:.2e}");
        assert!(max1 < 1e-9 && max2 < 1e-9, "{name}: source convention mismatch");
    }
}

#[test]
fn ccsd_only_adjoints() {
    let p = part();
    let m = Model::new(p, 10, 0.12, &[], 11);
    let w = CcModelWeights { w_pp: 1.0, w_ext: 1.0, w_t: 0.0, w_stretch: 0.0, stretch_threshold: 0.095 };
    check(p, w, &m, 1e-7);
}

#[test]
fn ccsd_t_adjoints() {
    let p = part();
    let m = Model::new(p, 10, 0.12, &[], 13);
    let w = CcModelWeights { w_pp: 1.0, w_ext: 1.0, w_t: 1.0, w_stretch: 0.0, stretch_threshold: 0.095 };
    check(p, w, &m, 1e-7);
}

#[test]
fn weighted_partitioned_adjoints_without_stretch() {
    let p = part();
    let m = Model::new(p, 10, 0.12, &[], 17);
    let w = CcModelWeights { w_stretch: 0.0, ..Default::default() };
    check(p, w, &m, 1e-7);
}

#[test]
fn full_model_adjoints_with_active_stretch_branch() {
    let p = part();
    let m = Model::new(p, 10, 0.12, &[(0, 0, 3.4), (1, 1, 2.9)], 19);
    let w = CcModelWeights {
        w_pp: 0.25,
        w_ext: 0.50,
        w_t: 0.50,
        w_stretch: 4.5,
        stretch_threshold: 0.095,
    };
    let (_, res, terms) = solve_converged(m.eris(p), p, w, &CcGradientSettings::converged()).unwrap();
    let tmax = (0..p.nocc.min(p.nvir_p)).map(|i| res.amplitudes.t2[[i, i, i, i]].abs()).fold(0.0, f64::max);
    eprintln!("stretch term {:.3e}, max |t_iiaa| {tmax:.3}", terms.e_stretch);
    assert!(terms.e_stretch != 0.0, "stretch branch not active");
    check(p, w, &m, 1e-7);
}

#[test]
fn ri_orbital_adjoint_matches_fd() {
    let (n, m, naux) = (6usize, 4usize, 5usize);
    let mut rng = Rng(5);
    let pairs: Vec<(u16, u16)> = (0..n).flat_map(|mu| (0..=mu).map(move |nu| (mu as u16, nu as u16))).collect();
    let b: Vec<f64> = (0..pairs.len() * naux).map(|_| 0.3 * rng.next()).collect();
    let c = Array2::from_shape_fn((n, m), |_| rng.next());
    // random 8-fold symmetric adjoint
    let raw = Array4::from_shape_fn((m, m, m, m), |_| rng.next());
    let dg = sym8(&raw);
    let e = |b: &[f64], c: &Array2<f64>| {
        let view = RiFactorView { n, naux, pairs: &pairs, b };
        let g = ri_mo_integrals(&view, c);
        g.iter().zip(dg.iter()).map(|(x, y)| x * y).sum::<f64>()
    };
    let view = RiFactorView { n, naux, pairs: &pairs, b: &b };
    let adj = ri_orbital_adjoint(&view, &c, &dg);
    let h = 1e-4;
    let mut worst = 0.0f64;
    for mu in 0..n {
        for p in 0..m {
            let (mut cp, mut cm) = (c.clone(), c.clone());
            cp[[mu, p]] += h;
            cm[[mu, p]] -= h;
            let f = (e(&b, &cp) - e(&b, &cm)) / (2.0 * h);
            worst = worst.max((f - adj.d_c[[mu, p]]).abs());
        }
    }
    for s in [0usize, 3, 4, pairs.len() - 1] {
        for q in 0..naux {
            let (mut bp, mut bm) = (b.clone(), b.clone());
            bp[s * naux + q] += h;
            bm[s * naux + q] -= h;
            let f = (e(&bp, &c) - e(&bm, &c)) / (2.0 * h);
            worst = worst.max((f - adj.gamma_b[s * naux + q]).abs());
        }
    }
    eprintln!("ri_orbital_adjoint worst abs err {worst:.2e}");
    assert!(worst < 1e-7);
}

/// Caffeine-sized active window (6 occ, 8 native + 10 external virtuals), synthetic integrals.
/// Run with `cargo test --release -p tb-wgxtb -- --ignored cc_gradient_timing --nocapture`.
#[test]
#[ignore]
fn cc_gradient_timing_caffeine_window() {
    let p = CcPartition { nocc: 6, nvir_p: 8, nvir_q: 10 };
    let m = Model::new(p, 60, 0.05, &[], 3);
    let w = CcModelWeights::default();
    let settings = CcGradientSettings::converged();
    let t0 = std::time::Instant::now();
    let (solver, res, terms) = solve_converged(m.eris(p), p, w, &settings).unwrap();
    let t_solve = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let adj = cc_adjoints(&solver, &res, p, w, &settings).unwrap();
    let t_adj = t1.elapsed().as_secs_f64();
    eprintln!(
        "caffeine-window: converged RCCSD(T) {t_solve:.2}s ({} cycles), Lambda+densities+adjoints {t_adj:.2}s, de_cc {:.6e}",
        res.cycles, terms.de_cc
    );
    // RI contraction on a synthetic caffeine-sized factor
    let (n, naux) = (300usize, 800usize);
    let mut rng = Rng(9);
    let pairs: Vec<(u16, u16)> =
        (0..n).flat_map(|mu| (0..=mu).map(move |nu| (mu as u16, nu as u16))).collect();
    let b: Vec<f32> = (0..pairs.len() * naux).map(|_| (0.01 * rng.next()) as f32).collect();
    let c = Array2::from_shape_fn((n, 24), |_| rng.next());
    let t2 = std::time::Instant::now();
    let view = RiFactorView { n, naux, pairs: &pairs, b: &b };
    let ra = ri_orbital_adjoint(&view, &c, &adj.d_g_folded());
    eprintln!(
        "ri_orbital_adjoint n={n} naux={naux} pairs={} m=24: {:.2}s (|dC|={:.3e})",
        pairs.len(),
        t2.elapsed().as_secs_f64(),
        ra.d_c.iter().map(|x| x * x).sum::<f64>().sqrt()
    );
}

#[test]
fn small_windows_h2_and_lih_like() {
    // H2-like: one occupied orbital ((T) is identically zero); LiH-like: two occupied.
    for (p, seed) in [
        (CcPartition { nocc: 1, nvir_p: 1, nvir_q: 2 }, 23u64),
        (CcPartition { nocc: 2, nvir_p: 3, nvir_q: 3 }, 29u64),
    ] {
        let m = Model::new(p, 8, 0.12, &[], seed);
        check(p, CcModelWeights::default(), &m, 1e-7);
    }
}

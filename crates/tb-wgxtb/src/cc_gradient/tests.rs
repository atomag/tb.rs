// SPDX-License-Identifier: MPL-2.0
use super::ao::{ri_orbital_adjoint, RiFactorView};
use super::*;
use ndarray::Array3;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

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
}

fn part() -> CcPartition {
    CcPartition { nocc: 3, nvir_p: 2, nvir_q: 3 }
}

#[test]
fn full_model_uses_active_stretch_branch() {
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

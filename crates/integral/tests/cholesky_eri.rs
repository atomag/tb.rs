//! Public-API tests for the pivoted Cholesky decomposition of the AO-pair ERI
//! matrix (`integral::CholeskyEri`).
//!
//! These exercise the exported surface from outside the crate and assert the
//! *analytic* accuracy contract — `|ΔJ|_∞ ≤ δ‖x‖₁` — rather than a tuned
//! epsilon.

use integral::{pair_count, Basis, CholeskyEriOptions, EriBuilder, Shell};

/// A three-center s/p/d basis: mixed angular momenta, mixed Cartesian and
/// spherical shells, and two contracted shells, so the ket blocks the column
/// evaluator has to extract from are non-trivial in every dimension.
fn probe_basis() -> Basis {
    Basis::new(vec![
        Shell::new(
            0,
            [0.0, 0.0, 0.0],
            vec![4.7, 1.1, 0.32],
            vec![0.15, 0.5, 0.4],
        )
        .unwrap(),
        Shell::new(1, [0.0, 0.0, 0.0], vec![1.4, 0.36], vec![0.35, 0.7]).unwrap(),
        Shell::new_spherical(2, [0.0, 0.0, 0.0], vec![0.9], vec![1.0]).unwrap(),
        Shell::new(0, [1.42, 0.0, 0.0], vec![0.72], vec![1.0]).unwrap(),
        Shell::new(1, [1.42, 0.0, 0.0], vec![0.61], vec![1.0]).unwrap(),
        Shell::new(0, [-0.37, 1.31, 0.24], vec![0.58], vec![1.0]).unwrap(),
    ])
}

fn densities(nao: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nonsymmetric = vec![0.0; nao * nao];
    for mu in 0..nao {
        for nu in 0..nao {
            nonsymmetric[mu * nao + nu] = 0.4 * ((mu * 5 + nu * 3) % 13) as f64 - 2.1;
        }
    }
    let mut symmetric = nonsymmetric.clone();
    for mu in 0..nao {
        for nu in 0..mu {
            symmetric[nu * nao + mu] = symmetric[mu * nao + nu];
        }
    }
    (symmetric, nonsymmetric)
}

#[test]
fn replay_stays_inside_the_analytic_coulomb_bound() {
    let basis = probe_basis();
    let nao = basis.nao();
    let bounds = basis.schwarz_bounds();
    let builder = EriBuilder::new(&basis);
    let (symmetric, nonsymmetric) = densities(nao);

    for &delta in &[1e-8_f64, 1e-10, 1e-12] {
        // Two references: the unscreened operator (tau_ref = 0), and a direct
        // build screened at tau_ref. The certificate is `delta + tau_ref` for
        // each, and the exact inner projection is what makes it hold.
        for &reference_tau in &[0.0_f64, 1e-13] {
            let options = CholeskyEriOptions::new(delta).reference_screen_tau(reference_tau);
            let factor = builder
                .cholesky_decompose(&bounds, &options)
                .expect("pivoted Cholesky");

            assert!(factor.is_certified());
            assert_eq!(factor.stats().projection_tau, 0.0);
            assert!(factor.stats().selection_tau <= delta);
            assert_eq!(factor.nao(), nao);
            assert_eq!(factor.n_pair(), pair_count(nao));
            assert_eq!(factor.pivots().len(), factor.rank());
            assert!(factor.rank() <= factor.n_pair());
            assert!(factor.stats().max_residual_diagonal <= delta);
            assert_eq!(
                factor.storage_bytes(),
                factor.n_pair() * factor.rank() * std::mem::size_of::<f64>()
            );

            for density in [&symmetric, &nonsymmetric] {
                let (reference, _) = builder
                    .contract_coulomb_screened(density, &bounds, reference_tau)
                    .expect("direct screened Coulomb");
                let replay = factor
                    .contract_coulomb(density, 0)
                    .expect("Cholesky replay");
                let packed = factor.pack_density(density).expect("packed density");
                let bound = factor
                    .coulomb_error_bound(&packed)
                    .expect("certified factor publishes a bound");
                assert!(bound > 0.0);

                // The published bound must be exactly (delta + tau_ref)·‖x‖₁.
                let l1: f64 = packed.iter().map(|value| value.abs()).sum();
                assert!(((delta + reference_tau) * l1 - bound).abs() <= 1e-18 * bound.max(1.0));

                let worst = replay
                    .iter()
                    .zip(&reference)
                    .map(|(&got, &want)| (got - want).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    worst <= bound,
                    "delta {delta:e}, tau_ref {reference_tau:e}: |dJ|_inf = {worst:e} \
                     exceeded the analytic bound {bound:e}"
                );
                // A tighter delta must not make the reconstruction worse.
                assert!(worst <= 1e-6);
            }
        }
    }
}

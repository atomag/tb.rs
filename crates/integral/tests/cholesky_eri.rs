//! Public-API tests for the pivoted Cholesky decomposition of the AO-pair ERI
//! matrix (`integral::CholeskyEri`).
//!
//! These exercise the exported surface from outside the crate and assert the
//! *analytic* accuracy contract — `|ΔJ|_∞ ≤ δ‖x‖₁` — rather than a tuned
//! epsilon.

use integral::{
    pair_count, pair_index, Basis, CholeskyEriError, CholeskyEriOptions, EriBuilder, Shell,
};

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

#[test]
fn a_screened_projection_is_reported_as_uncertified() {
    let basis = probe_basis();
    let bounds = basis.schwarz_bounds();
    let builder = EriBuilder::new(&basis);
    let (symmetric, _) = densities(basis.nao());

    let factor = builder
        .cholesky_decompose(
            &bounds,
            &CholeskyEriOptions::new(1e-10).uncertified_projection_tau(1e-12),
        )
        .expect("uncertified build");
    assert!(!factor.is_certified());
    let packed = factor.pack_density(&symmetric).expect("packed density");
    assert!(matches!(
        factor.coulomb_error_bound(&packed),
        Err(CholeskyEriError::UncertifiedBound { .. })
    ));
    assert!(matches!(
        factor.energy_error_bound(&packed),
        Err(CholeskyEriError::UncertifiedBound { .. })
    ));
    // The factor is still usable; only the certificate is withheld.
    factor.contract_packed(&packed, 0).expect("replay");
}

#[test]
fn the_memory_admission_function_bounds_the_rank() {
    let basis = probe_basis();
    let builder = EriBuilder::new(&basis);
    let model = builder.cholesky_memory_model();

    // A budget that admits nothing must make the build fail at the ceiling
    // rather than allocate its way past the limit.
    let tiny = model.bytes_at_rank(1).expect("modelled") - 1;
    assert_eq!(model.max_rank(tiny).min(1), model.max_rank(tiny));
    let capped = model.max_rank(tiny);
    if capped < model.n_pair() {
        let options = CholeskyEriOptions::new(1e-12).max_rank(capped.max(1));
        assert!(matches!(
            basis.cholesky_eri(&options),
            Err(CholeskyEriError::RankLimit { .. })
        ));
    }

    // A generous budget admits the full pair space, and the derivation is
    // reachable from the options themselves.
    let generous = model.bytes_at_rank(model.n_pair()).expect("modelled");
    assert_eq!(
        builder.cholesky_max_rank_for_budget(generous),
        model.n_pair()
    );
    let options = CholeskyEriOptions::new(1e-10).max_rank_for_budget(model, generous);
    let factor = basis.cholesky_eri(&options).expect("build");
    assert!(factor.rank() <= options.max_rank);
    // The model must dominate what the build actually held.
    assert!(
        model.bytes_at_rank(factor.rank()).expect("modelled")
            >= factor.stats().selection_arena_bytes + factor.storage_bytes() / 8
    );
}

#[test]
fn tighter_delta_lowers_the_error_and_raises_the_rank() {
    let basis = probe_basis();
    let nao = basis.nao();
    let bounds = basis.schwarz_bounds();
    let builder = EriBuilder::new(&basis);
    let (symmetric, _) = densities(nao);
    let (reference, _) = builder
        .contract_coulomb_screened(&symmetric, &bounds, 1e-14)
        .expect("direct screened Coulomb");

    let mut previous_rank = 0;
    let mut previous_error = f64::INFINITY;
    for &delta in &[1e-6_f64, 1e-9, 1e-12] {
        let factor = builder
            .cholesky_decompose(&bounds, &CholeskyEriOptions::new(delta))
            .expect("pivoted Cholesky");
        let replay = factor
            .contract_coulomb(&symmetric, 0)
            .expect("Cholesky replay");
        let error = replay
            .iter()
            .zip(&reference)
            .map(|(&got, &want)| (got - want).abs())
            .fold(0.0_f64, f64::max);

        assert!(
            factor.rank() >= previous_rank,
            "rank must not fall as delta tightens: {} then {}",
            previous_rank,
            factor.rank()
        );
        assert!(
            error <= previous_error.max(1e-14),
            "error must not grow as delta tightens: {previous_error:e} then {error:e}"
        );
        previous_rank = factor.rank();
        previous_error = error;
    }
}

#[test]
fn packed_replay_matches_the_full_matrix_path_and_the_backend_packing() {
    let basis = probe_basis();
    let nao = basis.nao();
    let (symmetric, nonsymmetric) = densities(nao);
    let factor = basis
        .cholesky_eri(&CholeskyEriOptions::new(1e-10))
        .expect("pivoted Cholesky");

    for density in [&symmetric, &nonsymmetric] {
        // `pack_density` reproduces the qc.rs backend convention exactly.
        let packed = factor.pack_density(density).expect("packed density");
        for mu in 0..nao {
            for nu in 0..=mu {
                let expected = if mu == nu {
                    density[mu * nao + mu]
                } else {
                    density[mu * nao + nu] + density[nu * nao + mu]
                };
                assert_eq!(packed[pair_index(mu, nu)], expected);
                assert_eq!(pair_index(mu, nu), pair_index(nu, mu));
            }
        }

        // The pair-space replay and the nao² convenience wrapper agree.
        let pair_space = factor.contract_packed(&packed, 0).expect("pair replay");
        let matrix = factor.contract_coulomb(density, 0).expect("matrix replay");
        for mu in 0..nao {
            for nu in 0..=mu {
                let value = pair_space[pair_index(mu, nu)];
                assert_eq!(matrix[mu * nao + nu], value);
                assert_eq!(matrix[nu * nao + mu], value);
            }
        }
    }
}

#[test]
fn build_and_replay_are_bit_identical_across_worker_counts() {
    let basis = probe_basis();
    let bounds = basis.schwarz_bounds();
    let builder = EriBuilder::new(&basis);
    let (symmetric, _) = densities(basis.nao());

    let bits = |values: &[f64]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };

    let mut reference: Option<(Vec<usize>, Vec<u64>, Vec<u64>)> = None;
    for &threads in &[1_usize, 2, 5, 8] {
        let factor = builder
            .cholesky_decompose(&bounds, &CholeskyEriOptions::new(1e-10).threads(threads))
            .expect("pivoted Cholesky");
        let packed = factor.pack_density(&symmetric).expect("packed density");
        let replay = factor.contract_packed(&packed, threads).expect("replay");
        let observed = (
            factor.pivots().to_vec(),
            bits(factor.vectors()),
            bits(&replay),
        );
        match &reference {
            None => reference = Some(observed),
            Some(expected) => assert!(
                *expected == observed,
                "build/replay differ at {threads} workers"
            ),
        }
    }
}

#[test]
fn errors_are_reported_rather_than_panicking() {
    let basis = probe_basis();
    let builder = EriBuilder::new(&basis);
    let bounds = basis.schwarz_bounds();

    assert!(matches!(
        builder.cholesky_decompose(&bounds[..2], &CholeskyEriOptions::new(1e-8)),
        Err(CholeskyEriError::ShellBoundsLength { .. })
    ));
    assert!(matches!(
        builder.cholesky_decompose(&bounds, &CholeskyEriOptions::new(f64::NAN)),
        Err(CholeskyEriError::InvalidOption {
            option: "delta",
            ..
        })
    ));
    assert!(matches!(
        builder.cholesky_decompose(&bounds, &CholeskyEriOptions::new(1e-8).span(1.5)),
        Err(CholeskyEriError::InvalidOption { option: "span", .. })
    ));
    assert!(matches!(
        builder.cholesky_decompose(&bounds, &CholeskyEriOptions::new(1e-8).selection_tau(-1.0)),
        Err(CholeskyEriError::InvalidOption {
            option: "selection_tau",
            ..
        })
    ));
    // `selection_tau > delta` can screen an active row–pivot quartet away, which
    // would silently invalidate the certificate; it is rejected, not accepted.
    assert!(matches!(
        builder.cholesky_decompose(&bounds, &CholeskyEriOptions::new(1e-10).selection_tau(1e-6)),
        Err(CholeskyEriError::InvalidOption {
            option: "selection_tau",
            ..
        })
    ));
    assert!(matches!(
        builder.cholesky_decompose(
            &bounds,
            &CholeskyEriOptions::new(1e-8).uncertified_projection_tau(-1.0)
        ),
        Err(CholeskyEriError::InvalidOption {
            option: "projection_tau",
            ..
        })
    ));

    let factor = basis
        .cholesky_eri(&CholeskyEriOptions::new(1e-8))
        .expect("pivoted Cholesky");
    assert!(matches!(
        factor.pack_density(&[0.0, 1.0]),
        Err(CholeskyEriError::LengthMismatch { .. })
    ));
    assert!(matches!(
        factor.expand_packed(&[0.0, 1.0]),
        Err(CholeskyEriError::LengthMismatch { .. })
    ));
    assert!(matches!(
        factor.contract_packed(&[0.0, 1.0], 0),
        Err(CholeskyEriError::LengthMismatch { .. })
    ));
    assert!(!format!(
        "{}",
        CholeskyEriError::RankLimit {
            max_rank: 3,
            residual: 1.0
        }
    )
    .is_empty());
}

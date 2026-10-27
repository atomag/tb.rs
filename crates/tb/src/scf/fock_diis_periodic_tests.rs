use super::*;

fn source(cycle: usize) -> Vec<Array2<f64>> {
    (0..2)
        .map(|spin| {
            Array2::from_shape_fn((5, 5), |(i, j)| {
                let index = spin * 31 + i.min(j) * 7 + i.max(j) + 1;
                ((cycle + 1) as f64 * index as f64 * 0.173).sin()
            })
        })
        .collect()
}

#[test]
fn periodic_pulay_configuration_is_validated_and_explicit() {
    assert!(crate::xtb::ScfOptions::default()
        .gxtb_periodic_pulay
        .is_none());
    assert!(crate::scf::types::ScfSettings::default()
        .gxtb_periodic_pulay
        .is_none());
    let policy = ScfGxtbPeriodicPulay::default();
    assert_eq!(policy.interval(), 3);
    assert_eq!(policy.mixing(), 0.2);
    assert!(ScfGxtbPeriodicPulay::new(0, 0.2).is_err());
    for mixing in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.2, 0.0, 1.01] {
        assert!(ScfGxtbPeriodicPulay::new(3, mixing).is_err());
    }
    assert!(ScfGxtbPeriodicPulay::new(1, 1.0).is_ok());
}

#[test]
fn periodic_pulay_identity_policy_preserves_legacy_bits() {
    let mut legacy = FockDiisMixer::from_policy(5, 2, &GxtbScfPolicy::production_defaults());
    let mut identity = legacy.clone();
    identity.set_periodic_pulay(Some(ScfGxtbPeriodicPulay::new(1, 1.0).unwrap()));
    for cycle in 0..18 {
        let mut left = source(cycle);
        let mut right = left.clone();
        assert_eq!(
            legacy
                .extrapolate_for_cycle(cycle, &mut left, None)
                .unwrap(),
            identity
                .extrapolate_for_cycle(cycle, &mut right, None)
                .unwrap()
        );
        assert_eq!(left, right);
        assert_eq!(legacy.latest_error, identity.latest_error);
        assert_eq!(legacy.raw_focks, identity.raw_focks);
        assert_eq!(legacy.errors, identity.errors);
        assert_eq!(legacy.last_coefficients, identity.last_coefficients);
        assert_eq!(legacy.latest_error_rmsd(), identity.latest_error_rmsd());
    }
}

#[test]
fn periodic_pulay_matches_independent_affine_history_and_schedule() {
    let mut mixer = FockDiisMixer::from_policy(5, 2, &GxtbScfPolicy::production_defaults());
    mixer.set_periodic_pulay(Some(ScfGxtbPeriodicPulay::default()));
    let allocations = mixer.ao_workspace_storage_addresses_for_test();
    let mut previous = source(0);
    let mut history: Vec<(Vec<Array2<f64>>, Vec<Array2<f64>>)> = Vec::new();
    for cycle in 0..18 {
        let mut actual = source(cycle);
        let raw = actual.clone();
        if cycle + 1 >= mixer.settings.first_history_cycle {
            history.push((raw.clone(), previous.clone()));
            if history.len() > mixer.settings.max_vectors {
                history.remove(0);
            }
        }
        mixer
            .extrapolate_for_cycle(cycle, &mut actual, None)
            .unwrap();
        let extrapolated = cycle + 1 >= mixer.settings.start_cycle && (cycle + 1) % 3 == 0;
        assert_eq!(mixer.last_coefficients_accepted(), extrapolated);
        let mut expected = vec![Array2::zeros((5, 5)); 2];
        if let Some(coefficients) = mixer.last_coefficients() {
            assert!((coefficients.sum() - 1.0).abs() < 1e-12);
            for (weight, (fock, input)) in coefficients.iter().zip(&history) {
                for spin in 0..2 {
                    for i in 0..5 {
                        for j in 0..5 {
                            expected[spin][[i, j]] +=
                                weight * (0.2 * fock[spin][[i, j]] + 0.8 * input[spin][[i, j]]);
                        }
                    }
                }
            }
        } else if cycle == 0 {
            expected = raw;
        } else {
            for spin in 0..2 {
                expected[spin] = &previous[spin] + &((&raw[spin] - &previous[spin]) * 0.2);
            }
        }
        for spin in 0..2 {
            assert!(actual[spin]
                .iter()
                .zip(expected[spin].iter())
                .all(|(a, b)| (a - b).abs() < 1e-12));
        }
        previous = actual;
        assert_eq!(allocations, mixer.ao_workspace_storage_addresses_for_test());
    }
}

#[test]
fn periodic_pulay_reset_preserves_policy_and_clears_history() {
    let mut mixer = FockDiisMixer::from_policy(5, 2, &GxtbScfPolicy::production_defaults());
    mixer.set_periodic_pulay(Some(ScfGxtbPeriodicPulay::default()));
    for cycle in 0..6 {
        mixer
            .extrapolate_for_cycle(cycle, &mut source(cycle), None)
            .unwrap();
    }
    assert!(mixer.history_len > 0);
    mixer.reset();
    assert_eq!(mixer.periodic_pulay, Some(ScfGxtbPeriodicPulay::default()));
    assert_eq!(mixer.history_len, 0);
    assert!(!mixer.has_previous_mixed_fock);
    mixer
        .extrapolate_for_cycle(0, &mut source(0), None)
        .unwrap();
    mixer.set_periodic_pulay(None);
    assert!(!mixer.has_previous_mixed_fock);
    assert!(mixer.latest_error_rmsd().is_none());
}

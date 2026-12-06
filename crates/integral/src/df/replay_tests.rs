use super::*;
use crate::{Basis, Engine, Shell};

#[test]
fn batched_replay_groups_interleaved_auxiliary_classes() {
    let main = Basis::new(vec![Shell::new_spherical(
        1,
        [0.0, 0.1, -0.2],
        vec![1.1, 0.4],
        vec![0.7, -0.2],
    )
    .unwrap()]);
    // Atom-major auxiliary lists interleave angular classes. Every class
    // has four compatible lanes, even though no adjacent shells match.
    let aux = Basis::new(
        (0..16)
            .map(|p| {
                Shell::new_spherical(
                    p % 4,
                    [0.03 * p as f64, -0.2, 0.1],
                    vec![0.4 + 0.01 * p as f64],
                    vec![0.8],
                )
                .unwrap()
            })
            .collect(),
    );
    let builder = Eri3cBuilder::with_engine(&main, &aux, Engine::OsHgp);
    let topology = builder.streaming_topology(&[1.0], &[1.0; 16], 0.0).unwrap();
    let columns = aux.shells().iter().map(Shell::n_func).sum::<usize>();
    let rows = 6;
    let mut expected = vec![f64::NAN; rows * columns];
    let mut scalar = QuartetScratch::default();
    let mut column = 0;
    for p in 0..16 {
        builder.fill_replay_cache_shell_values(
            &mut scalar,
            &topology.primitive_pairs,
            0,
            p,
            column,
            columns,
            &mut expected,
        );
        column += aux.shells()[p].n_func();
    }
    let mut actual = vec![f64::NAN; rows * columns];
    let mut ready = [0u64];
    REPLAY_BATCH_CALLS.with(|calls| calls.set(0));
    let fills = builder.fill_replay_cache_pair_values(
        &mut RijBatch4Scratch::default(),
        &topology.primitive_pairs,
        0,
        &[0xffff],
        &[0xffff],
        &mut ready,
        &mut actual,
    );
    assert_eq!(fills, 16);
    assert_eq!(ready, [0xffff]);
    for (index, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "panel value {index}");
    }
    REPLAY_BATCH_CALLS.with(|calls| {
        assert_eq!(
            calls.get(),
            4,
            "four full batches must cover the interleaved classes"
        );
    });
}

#[test]
fn replay_population_matches_serial_with_capped_workers_and_incremental_activation() {
    let main = Basis::new(
        [2, 0, 1, 0]
            .into_iter()
            .enumerate()
            .map(|(i, l)| {
                Shell::new_spherical(
                    l,
                    [0.2 * i as f64, 0.1, -0.2],
                    vec![1.1, 0.4],
                    vec![0.7, -0.2],
                )
                .unwrap()
            })
            .collect(),
    );
    let aux = Basis::new(
        (0..21)
            .map(|p| {
                Shell::new_spherical(
                    p % 3,
                    [0.03 * p as f64, -0.2, 0.1],
                    vec![0.4 + 0.01 * p as f64],
                    vec![0.8],
                )
                .unwrap()
            })
            .collect(),
    );
    let builder = Eri3cBuilder::with_engine(&main, &aux, Engine::OsHgp);
    let topology = builder
        .streaming_topology(&[1.0; 16], &[1.0; 21], 0.0)
        .unwrap();
    let first = builder.compact_active_streaming_work(&topology, 1, |_, p, _| p % 3 != 0);
    let full = builder.compact_active_streaming_work(&topology, 1, |_, _, _| true);
    let mut reference = builder.build_replay_cache(&topology, 1 << 20).unwrap();
    builder.fill_active_replay_cache(&full, &mut reference, 1);
    assert_eq!(reference.ready_count, reference.selected_count);
    assert!(reference.ready_count > 0);
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for workers in [1, 2, 4] {
            let mut cache = builder.build_replay_cache(&topology, 1 << 20).unwrap();
            pool.install(|| {
                let partial = builder.fill_active_replay_cache(&first, &mut cache, workers);
                assert!(partial > 0 && partial < reference.ready_count);
                let remaining = builder.fill_active_replay_cache(&full, &mut cache, workers);
                assert_eq!(partial + remaining, reference.ready_count);
                assert_eq!(
                    builder.fill_active_replay_cache(&full, &mut cache, workers),
                    0
                );
            });
            assert_eq!(cache.ready_mask, reference.ready_mask);
            for (index, (&a, &b)) in cache.values.iter().zip(reference.values.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "threads={threads} workers={workers} value={index}"
                );
            }
        }
    }
}

#[test]
fn batched_replay_matches_scalar_panels_and_activation_bits() {
    for engine in [Engine::OsHgp, Engine::Auto, Engine::Rys] {
        REPLAY_BATCH_CALLS.with(|calls| calls.set(0));
        for spherical in [false, true] {
            let shell = |l, center, exponent, two| {
                let exponents = if two {
                    vec![exponent, exponent * 0.3]
                } else {
                    vec![exponent]
                };
                let coefficients = if two { vec![0.7, -0.2] } else { vec![0.8] };
                if spherical {
                    Shell::new_spherical(l, center, exponents, coefficients).unwrap()
                } else {
                    Shell::new(l, center, exponents, coefficients).unwrap()
                }
            };
            // Higher angular momentum precedes s, exercising reversed bra
            // orientation as well as diagonal packed shell pairs.
            let main = Basis::new(vec![
                shell(2, [0.0, 0.1, -0.2], 1.1, true),
                shell(0, [0.3, -0.2, 0.1], 0.8, true),
            ]);
            // Eight same-class single-primitive auxiliaries followed by a
            // different pair count and a scalar tail; naux crosses mask words.
            let aux = Basis::new(
                (0..70)
                    .map(|p| {
                        shell(
                            (p / 10) % 5,
                            [0.01 * p as f64, 0.2, -0.1],
                            0.4 + p as f64 * 0.01,
                            p % 10 == 8,
                        )
                    })
                    .collect(),
            );
            let builder = Eri3cBuilder::with_engine(&main, &aux, engine);
            let topology = builder
                .streaming_topology(&[1.0; 4], &vec![1.0; 70], 0.0)
                .unwrap();
            for pair_task in 0..builder.pairs.len() {
                let (i, j) = builder.pairs[pair_task];
                let rows = if i == j {
                    builder.nfunc[i] * (builder.nfunc[i] + 1) / 2
                } else {
                    builder.nfunc[i] * builder.nfunc[j]
                };
                for sparse in [false, true] {
                    let mut selected = [0u64; 2];
                    for p in 0..70 {
                        if !sparse || p % 17 != 0 {
                            selected[p / 64] |= 1u64 << (p % 64);
                        }
                    }
                    let columns: usize = (0..70)
                        .filter(|&p| selected[p / 64] & (1u64 << (p % 64)) != 0)
                        .map(|p| aux.shells()[p].n_func())
                        .sum();
                    let mut actual = vec![f64::NAN; rows * columns];
                    let mut expected = actual.clone();
                    let mut ready = [0u64; 2];
                    let mut expected_ready = ready;
                    let mut scratch = RijBatch4Scratch::default();
                    let mut scalar = QuartetScratch::default();
                    for pass in 0..3 {
                        let mut active = selected;
                        if pass == 0 {
                            for p in (0..70).step_by(9) {
                                active[p / 64] &= !(1u64 << (p % 64));
                            }
                        }
                        let mut column = 0usize;
                        let mut expected_fills = 0usize;
                        for p in 0..70 {
                            let bit = 1u64 << (p % 64);
                            if selected[p / 64] & bit == 0 {
                                continue;
                            }
                            if active[p / 64] & bit != 0 && expected_ready[p / 64] & bit == 0 {
                                builder.fill_replay_cache_shell_values(
                                    &mut scalar,
                                    &topology.primitive_pairs,
                                    pair_task,
                                    p,
                                    column,
                                    columns,
                                    &mut expected,
                                );
                                expected_ready[p / 64] |= bit;
                                expected_fills += 1;
                            }
                            column += aux.shells()[p].n_func();
                        }
                        let fills = builder.fill_replay_cache_pair_values(
                            &mut scratch,
                            &topology.primitive_pairs,
                            pair_task,
                            &selected,
                            &active,
                            &mut ready,
                            &mut actual,
                        );
                        assert_eq!(fills, expected_fills);
                        assert_eq!(ready, expected_ready);
                        for (index, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                            assert_eq!(a.to_bits(), b.to_bits(), "engine={engine:?} spherical={spherical} pair={pair_task} sparse={sparse} pass={pass} value={index}");
                        }
                    }
                }
            }
        }
        REPLAY_BATCH_CALLS.with(|calls| {
            if engine == Engine::Rys {
                assert_eq!(calls.get(), 0);
            } else {
                assert!(calls.get() > 0, "the vectorized branch must execute");
            }
        });
    }
}

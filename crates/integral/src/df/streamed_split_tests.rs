use super::topology::streaming_output_ranges;
use super::*;

/// Run detection must find exactly the within-row column runs of an
/// expanded general contraction: same bra row, consecutive `j` shells
/// with identical `(l, center, exponents)` and at least two primitives.
/// This pins the run table the streamed walkers consume, so the
/// integration test's streamed-vs-materialized parity cannot pass
/// vacuously with runs silently undetected.
#[test]
fn general_contraction_run_detection_finds_within_row_column_runs() {
    let shared = vec![2.3, 0.9, 0.35, 0.13];
    let center = [0.0, 0.0, 0.0];
    let other = [0.8, -0.4, 0.5];
    // 2 s + 2 p columns of one block, then a segmented s elsewhere.
    let main = Basis::new(vec![
        Shell::new(0, center, shared.clone(), vec![0.7, -0.35, 0.9, 0.2]).unwrap(),
        Shell::new(0, center, shared.clone(), vec![-0.1, 0.8, -0.4, 1.1]).unwrap(),
        Shell::new(1, center, shared.clone(), vec![0.5, 0.6, -0.2, 0.3]).unwrap(),
        Shell::new(1, center, shared.clone(), vec![0.9, -0.3, 0.7, -0.6]).unwrap(),
        Shell::new(0, other, vec![1.1, 0.4], vec![0.6, 0.5]).unwrap(),
    ]);
    let aux = Basis::new(vec![
        Shell::new(0, center, vec![2.1], vec![1.0]).unwrap(),
        Shell::new(1, other, vec![0.6], vec![1.0]).unwrap(),
    ]);
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let topology = builder
        .streaming_topology(&q, &qp, 1.0e-12)
        .expect("streamed topology");
    let plan = &topology.primitive_pairs;

    // Triangular pair order: row i lists (i, 0..=i). Expected runs, with
    // reversal only where the column l exceeds the row l:
    // row 1 (s):      (1,0),(1,1) - s columns, direct
    // row 2 (p):      (2,0),(2,1) - s columns, direct (l_col < l_row)
    // row 3 (p):      (3,0),(3,1) s columns; (3,2),(3,3) p columns
    // row 4 (seg. s): (4,0),(4,1) s columns; (4,2),(4,3) p columns,
    //                 reversed (l_col=1 > l_row=0)
    let described: Vec<(usize, usize, bool, usize)> = plan
        .runs
        .iter()
        .map(|run| {
            (
                run.pair_tasks.start,
                run.pair_tasks.end,
                run.column_primitive_is_i1,
                run.ncol(),
            )
        })
        .collect();
    assert_eq!(
        described,
        vec![
            (1, 3, false, 2),
            (3, 5, false, 2),
            (6, 8, false, 2),
            (8, 10, false, 2),
            (10, 12, false, 2),
            (12, 14, true, 2),
        ],
        "unexpected run table: {described:?}"
    );
    for run in &plan.runs {
        assert_eq!(run.np_col, shared.len());
        assert_eq!(run.column_coefficients.len(), run.ncol() * run.np_col);
        assert!(plan.orbital.len(run.slot) > 0, "empty envelope slot");
        assert_eq!(
            plan.run_start_of_pair_task[run.pair_tasks.start] as usize,
            plan.runs
                .iter()
                .position(|candidate| candidate == run)
                .unwrap()
        );
    }
}

#[test]
fn streamed_builder_defers_the_unscreened_auxiliary_schedule() {
    let main = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).expect("main shell")
    ]);
    let aux = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).expect("auxiliary shell")
    ]);
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();

    builder
        .streaming_topology(&q, &qp, 1.0e-12)
        .expect("streamed topology");

    assert!(builder.aux_dummy_pair_data.get().is_none());
    assert_eq!(builder.aux_dummy_pair_data().len(), aux.shells().len());
    assert!(builder.aux_dummy_pair_data.get().is_some());
}

#[test]
fn ri_streaming_tasks_use_the_current_rayon_pool() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("two-thread Rayon pool");

    let task_context = pool.install(|| {
        collect_streaming_tasks_with_worker_limit(
            (0..8).collect(),
            2,
            || (),
            |(), _| (rayon::current_thread_index(), rayon::current_num_threads()),
        )
    });

    assert_eq!(task_context.len(), 8);
    assert!(task_context
        .iter()
        .all(|(index, thread_count)| index.is_some() && *thread_count == 2));
}

#[test]
fn ri_streaming_assigns_one_fixed_range_per_outer_shell() {
    let ranges = streaming_output_ranges(&[0, 2, 3], 6);

    assert_eq!(ranges.len(), 3);
    assert_eq!(ranges[0].pair_tasks, 0..1);
    assert_eq!(ranges[0].packed_pairs, 0..3);
    assert_eq!(ranges[1].pair_tasks, 1..3);
    assert_eq!(ranges[1].packed_pairs, 3..6);
    assert_eq!(ranges[2].pair_tasks, 3..6);
    assert_eq!(ranges[2].packed_pairs, 6..21);
    for adjacent in ranges.windows(2) {
        assert_eq!(adjacent[0].pair_tasks.end, adjacent[1].pair_tasks.start);
        assert_eq!(adjacent[0].packed_pairs.end, adjacent[1].packed_pairs.start);
    }
}

#[test]
fn ri_pass_one_exposes_more_fixed_tasks_than_workers() {
    let main = Basis::new(
        (0..4)
            .map(|shell| {
                Shell::new(0, [shell as f64, 0.0, 0.0], vec![1.0], vec![1.0]).expect("main shell")
            })
            .collect(),
    );
    let aux = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).expect("auxiliary shell")
    ]);
    let builder = main.eri_3c_builder(&aux);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("two-thread Rayon pool");

    let ranges = pool.install(|| builder.streaming_pass_one_ranges());

    assert_eq!(ranges.len(), 4);
    assert_eq!(ranges[0].pair_tasks, 0..1);
    assert_eq!(ranges[3].pair_tasks, 6..10);
}

#[test]
fn ri_pass_two_scheduler_honors_a_worker_limit_below_the_pool_width() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .expect("eight-thread Rayon pool");
    let visited_threads = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let initialized = std::sync::atomic::AtomicUsize::new(0);
    let output = pool.install(|| {
        collect_streaming_tasks_with_worker_limit(
            (0..64).collect(),
            2,
            || {
                initialized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            },
            |(), task| {
                visited_threads
                    .lock()
                    .expect("thread record lock")
                    .insert(rayon::current_thread_index().expect("Rayon worker"));
                std::thread::yield_now();
                task
            },
        )
    });

    assert_eq!(output, (0..64).collect::<Vec<_>>());
    assert!(
        visited_threads
            .into_inner()
            .expect("thread record lock")
            .len()
            <= 2
    );
    assert!(initialized.load(std::sync::atomic::Ordering::Relaxed) <= 2);
}

#[test]
fn ri_pass_two_capped_ranges_balance_pair_work() {
    let main = Basis::new(
        (0..4)
            .map(|shell| {
                Shell::new(0, [shell as f64, 0.0, 0.0], vec![1.0], vec![1.0]).expect("main shell")
            })
            .collect(),
    );
    let aux = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).expect("auxiliary shell")
    ]);
    let builder = main.eri_3c_builder(&aux);
    let capped_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .expect("eight-thread Rayon pool");
    let capped = capped_pool.install(|| builder.streaming_output_ranges_with_workers(2));
    assert_eq!(
        capped
            .iter()
            .map(|range| range.pair_tasks.clone())
            .collect::<Vec<_>>(),
        vec![0..6, 6..10]
    );

    let full_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("two-thread Rayon pool");
    let full = full_pool.install(|| builder.streaming_output_ranges_with_workers(2));
    assert_eq!(full.len(), 4);
}

#[test]
fn ri_active_work_keeps_the_exact_pyscf_dynamic_screen() {
    // PySCF source: `pyscf/df/df_jk.py::get_j`.
    let main = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).expect("first shell"),
        Shell::new(1, [0.5, 0.0, 0.0], vec![0.8], vec![1.0]).expect("second shell"),
    ]);
    let aux = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.2], vec![1.0]).expect("first aux"),
        Shell::new(1, [0.5, 0.0, 0.0], vec![0.7], vec![1.0]).expect("second aux"),
        Shell::new(2, [0.0, 0.5, 0.0], vec![0.4], vec![1.0]).expect("third aux"),
    ]);
    let builder = main.eri_3c_builder(&aux);
    let schwarz = vec![1.0, 0.5, 0.5, 0.8];
    let aux_schwarz = vec![0.2, 0.4, 0.8];
    let density_max = [0.0, 0.2, 0.05];
    let tau = 0.1;
    let topology = builder
        .streaming_topology(&schwarz, &aux_schwarz, tau)
        .expect("static topology");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .expect("eight-thread Rayon pool");
    let visited_threads = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let active = pool.install(|| {
        builder.compact_active_streaming_work(&topology, 2, |pair_task, _p, q_product| {
            visited_threads
                .lock()
                .expect("thread record lock")
                .insert(rayon::current_thread_index().expect("Rayon worker"));
            pyscf_vj_prescreen(q_product, density_max[pair_task], tau)
        })
    });
    assert!(
        visited_threads
            .into_inner()
            .expect("thread record lock")
            .len()
            <= 2
    );
    let serial_active =
        builder.compact_active_streaming_work(&topology, 1, |pair_task, _p, q_product| {
            pyscf_vj_prescreen(q_product, density_max[pair_task], tau)
        });
    let mask_bytes = builder
        .pairs
        .len()
        .saturating_mul(topology.mask_words)
        .saturating_mul(std::mem::size_of::<u64>());
    assert_eq!(serial_active.resident_bytes(), mask_bytes);
    assert_eq!(active.resident_bytes(), mask_bytes);

    let mut expected_total = 0usize;
    for pair_task in 0..builder.pairs.len() {
        let (i, j) = builder.pairs[pair_task];
        let expected = (0..aux.shells().len())
            .filter(|&p| {
                let q_product = schwarz[i * main.shells().len() + j] * aux_schwarz[p];
                q_product > tau && 4.0 * q_product * density_max[pair_task] > tau
            })
            .collect::<Vec<_>>();
        expected_total += expected.len();
        assert_eq!(
            active.pair_auxiliary_shells(pair_task).collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            serial_active
                .pair_auxiliary_shells(pair_task)
                .collect::<Vec<_>>(),
            expected
        );
    }
    assert_eq!(active.active_total, expected_total);
    assert_eq!(serial_active.active_total, expected_total);
}

#[test]
fn auto_streaming_batches_every_supported_os_class() {
    assert!(streaming_batch4_eligible(Engine::Auto, 4, 4));
    assert!(streaming_batch4_eligible(Engine::Auto, 6, 6));
    assert!(streaming_batch4_eligible(Engine::OsHgp, 6, 6));
    assert!(!streaming_batch4_eligible(Engine::Rys, 2, 2));
    assert!(!streaming_batch4_eligible(Engine::Auto, 7, 2));
}

#[test]
fn pyscf_vj_prescreen_keeps_both_cutoff_terms() {
    let tau = 1.0e-12;
    assert!(!pyscf_vj_prescreen(tau, 1.0, tau));
    assert!(!pyscf_vj_prescreen(2.0 * tau, 0.1, tau));
    assert!(pyscf_vj_prescreen(2.0 * tau, 0.2, tau));
}

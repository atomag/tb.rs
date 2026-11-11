pub(crate) use algebra::threading::{
    balanced_ranges, parallel_for, requested_thread_budget, with_parallel_subteam,
};
use algebra::threading::{configured_thread_count, requested_threads};

/// Select a worker count using the shared `TB_THREADS` policy.
///
/// The `tb` kernels retain their existing scoped-thread execution. Algebra's
/// persistent worker cohort and nested-worker guard remain backend-specific.
pub(crate) fn thread_count(
    work_items: usize,
    total_work: usize,
    min_work_per_thread: usize,
) -> usize {
    let requested = requested_threads();
    if work_items < 2 || total_work < min_work_per_thread || cfg!(target_arch = "wasm32") {
        return 1;
    }
    if requested.is_none() {
        return 1;
    }
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .expect("threading was requested, but available parallelism is unknown");
    configured_thread_count(
        work_items,
        total_work,
        min_work_per_thread,
        requested,
        available,
    )
}

/// Execute two closures concurrently on the persistent worker cohort when
/// `TB_THREADS > 1`, or sequentially when single-threaded.
#[inline]
pub(crate) fn join_pair<A, B, FA, FB>(fa: FA, fb: FB) -> (A, B)
where
    A: Send,
    B: Send,
    FA: FnOnce() -> A + Send,
    FB: FnOnce() -> B + Send,
{
    if thread_count(2, 2, 1) > 1 {
        let fa_cell = std::sync::Mutex::new(Some(fa));
        let fb_cell = std::sync::Mutex::new(Some(fb));
        let out_a = std::sync::Mutex::new(None);
        let out_b = std::sync::Mutex::new(None);
        parallel_for(2, |worker| {
            if worker == 0 {
                if let Some(f) = fa_cell
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                {
                    *out_a
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(f());
                }
            } else if let Some(f) = fb_cell
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                *out_b
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(f());
            }
        });
        let a = out_a
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .expect("join_pair worker 0 completed");
        let b = out_b
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .expect("join_pair worker 1 completed");
        (a, b)
    } else {
        (fa(), fb())
    }
}


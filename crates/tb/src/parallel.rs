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

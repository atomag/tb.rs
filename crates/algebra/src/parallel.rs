pub(crate) mod cohort;

use std::cell::Cell;
use std::ops::Range;
use std::sync::OnceLock;

const GLOBAL_THREAD_ENV: &str = "TB_THREADS";
const GEMM_THREAD_ENV: &str = "TB_GEMM_THREADS";

thread_local! {
    static IN_PARALLEL_WORKER: Cell<bool> = const { Cell::new(false) };
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ThreadRequest {
    Count(usize),
    Auto,
}

pub(crate) fn thread_count_from_env(
    kernel_env: &str,
    work_items: usize,
    total_work: usize,
    min_work_per_thread: usize,
) -> usize {
    let requested = requested_threads(kernel_env);
    if work_items < 2 || total_work < min_work_per_thread || cfg!(target_arch = "wasm32") {
        return 1;
    }
    if requested.is_none() {
        return 1;
    }
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .expect("threading was requested, but available parallelism is unknown");
    thread_count_for_request(
        work_items,
        total_work,
        min_work_per_thread,
        requested,
        available,
    )
}

pub(crate) fn thread_count_for_request(
    work_items: usize,
    total_work: usize,
    min_work_per_thread: usize,
    requested: Option<ThreadRequest>,
    available: usize,
) -> usize {
    assert!(
        min_work_per_thread > 0,
        "minimum work per thread must be positive"
    );
    if in_parallel_worker() {
        return 1;
    }
    if work_items < 2 || total_work < min_work_per_thread {
        return 1;
    }
    if cfg!(target_arch = "wasm32") {
        return 1;
    }
    let Some(requested) = requested else {
        return 1;
    };
    assert!(available > 0, "available thread count must be positive");
    let requested = match requested {
        ThreadRequest::Count(count) => count,
        ThreadRequest::Auto => available,
    };
    let work_limited = (total_work / min_work_per_thread).max(1);
    requested
        .min(available)
        .min(work_limited)
        .min(work_items)
        .max(1)
}

/// Worker count for a parallel GEMM.
///
/// Unlike [`thread_count_from_env`], which keeps its kernels opt-in, GEMM is
/// parallel by default: it is the single largest bucket of self time in a
/// gradient run, and leaving it serial wastes the whole machine. `TB_THREADS=1`
/// or `TB_GEMM_THREADS=1` forces it back to serial for parity debugging.
///
/// The environment is read once. This is on the hot path of every matrix
/// multiply in the program (~880k calls for a 288-atom g-xTB gradient), so it
/// must not perform an environment lookup per call.
pub(crate) fn gemm_thread_count(
    work_items: usize,
    total_work: usize,
    min_work_per_thread: usize,
) -> usize {
    if total_work < min_work_per_thread || work_items < 2 {
        return 1;
    }
    static REQUEST: OnceLock<ThreadRequest> = OnceLock::new();
    let requested =
        *REQUEST.get_or_init(|| requested_threads(GEMM_THREAD_ENV).unwrap_or(ThreadRequest::Auto));
    thread_count_for_request(
        work_items,
        total_work,
        min_work_per_thread,
        Some(requested),
        cohort::capacity(),
    )
}

pub(crate) fn requested_threads(kernel_env: &str) -> Option<ThreadRequest> {
    match requested_threads_from_var(kernel_env) {
        ThreadVar::Present(request) => Some(request),
        ThreadVar::Missing => match requested_threads_from_var(GLOBAL_THREAD_ENV) {
            ThreadVar::Present(request) => Some(request),
            ThreadVar::Missing => None,
        },
    }
}

enum ThreadVar {
    Present(ThreadRequest),
    Missing,
}

fn requested_threads_from_var(env_name: &str) -> ThreadVar {
    let value = match std::env::var(env_name) {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => return ThreadVar::Missing,
        Err(std::env::VarError::NotUnicode(value)) => {
            panic!("{env_name} must be valid UTF-8, got {value:?}")
        }
    };
    ThreadVar::Present(parse_thread_request(env_name, &value))
}

pub(crate) fn parse_thread_request(env_name: &str, value: &str) -> ThreadRequest {
    let value = value.trim();
    if value.eq_ignore_ascii_case("auto") {
        return ThreadRequest::Auto;
    }
    let count = value.parse::<usize>().unwrap_or_else(|_| {
        panic!("{env_name} must be a positive integer or 'auto', got {value:?}")
    });
    assert!(count > 0, "{env_name} must be positive, got 0");
    ThreadRequest::Count(count)
}

pub(crate) fn balanced_ranges(item_work: &[usize], thread_count: usize) -> Vec<Range<usize>> {
    let item_count = item_work.len();
    let thread_count = thread_count.min(item_count).max(1);
    if thread_count == 1 {
        return std::iter::once(0..item_count)
            .filter(|range| !range.is_empty())
            .collect();
    }

    let total_work: usize = item_work.iter().sum();
    let target = total_work.div_ceil(thread_count).max(1);
    let mut ranges = Vec::with_capacity(thread_count);
    let mut start = 0usize;
    let mut work = 0usize;
    for (idx, &item_cost) in item_work.iter().enumerate() {
        work += item_cost.max(1);
        let remaining_items = item_count - idx - 1;
        let remaining_ranges = thread_count - ranges.len() - 1;
        if ranges.len() + 1 < thread_count && work >= target && remaining_items >= remaining_ranges
        {
            ranges.push(start..idx + 1);
            start = idx + 1;
            work = 0;
        }
    }
    if start < item_count {
        ranges.push(start..item_count);
    }
    ranges
}

/// Run `work(worker)` for every `worker` in `0..worker_count`, in parallel.
///
/// Backed by the persistent cohort, so a region costs one wakeup per
/// participating worker rather than a fresh OS thread team. Semantics are
/// unchanged: every index runs exactly once, all of them have completed when
/// this returns, and a nested call runs serially.
pub(crate) fn parallel_for<F>(worker_count: usize, work: F)
where
    F: Fn(usize) + Sync,
{
    cohort::cohort().run(worker_count, &work);
}

pub(crate) fn in_parallel_worker() -> bool {
    IN_PARALLEL_WORKER.with(Cell::get)
}

/// Mark the current thread as a cohort worker for the rest of its life.
fn enter_parallel_worker() {
    IN_PARALLEL_WORKER.with(|flag| flag.set(true));
}

/// Run `body` with the current thread marked as a cohort worker, restoring the
/// previous marking afterwards even if `body` unwinds.
fn with_parallel_worker<R>(body: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            IN_PARALLEL_WORKER.with(|flag| flag.set(self.0));
        }
    }

    let _restore = Restore(IN_PARALLEL_WORKER.with(|flag| flag.replace(true)));
    body()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    const DSYGST_THREADS: &str = "TB_DSYGST_THREADS";
    const DTRMM_THREADS: &str = "TB_DTRMM_THREADS";
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvRestore {
        previous: Vec<(&'static str, Option<OsString>)>,
    }

    impl EnvRestore {
        fn set(updates: &[(&'static str, Option<&str>)]) -> Self {
            let previous = updates
                .iter()
                .map(|(key, _)| (*key, std::env::var_os(key)))
                .collect::<Vec<_>>();
            for (key, value) in updates {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
            Self { previous }
        }
    }

    impl Drop for EnvRestore {
        fn drop(&mut self) {
            for (key, value) in &self.previous {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }

    #[test]
    fn thread_count_defaults_to_serial_without_request() {
        assert_eq!(thread_count_for_request(8, 200_000, 20_000, None, 4), 1);
    }

    #[test]
    fn thread_count_respects_explicit_count() {
        let count = thread_count_for_request(8, 200_000, 20_000, Some(ThreadRequest::Count(2)), 4);
        if cfg!(target_arch = "wasm32") {
            assert_eq!(count, 1);
        } else {
            assert_eq!(count, 2);
        }
    }

    #[test]
    fn thread_count_auto_uses_available_parallelism_with_work_cap() {
        let count = thread_count_for_request(8, 40_000, 20_000, Some(ThreadRequest::Auto), 4);
        if cfg!(target_arch = "wasm32") {
            assert_eq!(count, 1);
        } else {
            assert_eq!(count, 2);
        }
    }

    #[test]
    fn thread_count_stays_serial_below_work_floor() {
        assert_eq!(
            thread_count_for_request(8, 19_999, 20_000, Some(ThreadRequest::Auto), 4),
            1
        );
    }

    #[test]
    fn kernel_thread_requests_fall_back_to_global_tb_threads() {
        let _lock = ENV_LOCK.lock().unwrap();
        let _env = EnvRestore::set(&[
            (GLOBAL_THREAD_ENV, Some("2")),
            (DSYGST_THREADS, None),
            (DTRMM_THREADS, None),
        ]);

        assert_eq!(
            requested_threads(DSYGST_THREADS),
            Some(ThreadRequest::Count(2))
        );
        assert_eq!(
            requested_threads(DTRMM_THREADS),
            Some(ThreadRequest::Count(2))
        );
    }

    #[test]
    fn kernel_thread_requests_override_global_tb_threads() {
        let _lock = ENV_LOCK.lock().unwrap();
        let _env = EnvRestore::set(&[
            (GLOBAL_THREAD_ENV, Some("auto")),
            (DSYGST_THREADS, Some("3")),
            (DTRMM_THREADS, Some("4")),
        ]);

        assert_eq!(
            requested_threads(DSYGST_THREADS),
            Some(ThreadRequest::Count(3))
        );
        assert_eq!(
            requested_threads(DTRMM_THREADS),
            Some(ThreadRequest::Count(4))
        );
    }

    #[test]
    fn parse_thread_request_valid_values() {
        assert_eq!(
            parse_thread_request(DTRMM_THREADS, "2"),
            ThreadRequest::Count(2)
        );
        assert_eq!(
            parse_thread_request(DTRMM_THREADS, " auto "),
            ThreadRequest::Auto
        );
    }

    #[test]
    #[should_panic(expected = "TB_DTRMM_THREADS must be positive")]
    fn parse_thread_request_rejects_zero() {
        let _ = parse_thread_request(DTRMM_THREADS, "0");
    }

    #[test]
    #[should_panic(expected = "TB_DTRMM_THREADS must be a positive integer or 'auto'")]
    fn parse_thread_request_rejects_invalid_text() {
        let _ = parse_thread_request(DTRMM_THREADS, "bogus");
    }

    #[test]
    fn balanced_ranges_single_thread_is_single_range() {
        assert_eq!(balanced_ranges(&[10, 20, 30], 1), vec![0..3]);
    }

    #[test]
    fn balanced_ranges_empty_work_is_empty() {
        assert!(balanced_ranges(&[], 4).is_empty());
    }

    #[test]
    fn balanced_ranges_preserves_all_items() {
        let ranges = balanced_ranges(&[10, 1, 20, 1, 30], 3);
        let covered = ranges
            .iter()
            .flat_map(|range| range.clone())
            .collect::<Vec<_>>();
        assert_eq!(covered, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn parallel_for_visits_each_worker_once() {
        let counts = (0..4).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>();

        parallel_for(4, |worker| {
            counts[worker].fetch_add(1, Ordering::Relaxed);
        });

        for count in counts {
            assert_eq!(count.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn parallel_for_zero_workers_does_nothing() {
        let count = AtomicUsize::new(0);

        parallel_for(0, |_| {
            count.fetch_add(1, Ordering::Relaxed);
        });

        assert_eq!(count.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn thread_count_stays_serial_inside_parallel_worker() {
        let counts = (0..2).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>();

        parallel_for(2, |worker| {
            let count =
                thread_count_for_request(8, 200_000, 20_000, Some(ThreadRequest::Count(4)), 8);
            counts[worker].store(count, Ordering::Relaxed);
        });

        for count in counts {
            assert_eq!(count.load(Ordering::Relaxed), 1);
        }
    }
}

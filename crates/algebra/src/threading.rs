//! Shared project threading policy.
//!
//! This module owns the sole parser for `TB_THREADS` and the work-to-thread
//! count policy. Execution backends remain responsible for their own nested
//! worker and scheduling rules.

use std::ops::Range;

const GLOBAL_THREAD_ENV: &str = "TB_THREADS";

#[inline]
fn automatic_thread_budget(available: usize) -> usize {
    available.min(automatic_thread_cap())
}

/// `Auto` on Apple silicon uses the performance cores: a fixed-chunk region
/// waits for its slowest worker, and efficiency cores would set that pace.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn automatic_thread_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| performance_core_count().unwrap_or(usize::MAX))
}

#[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
fn automatic_thread_cap() -> usize {
    usize::MAX
}

/// `hw.perflevel0.physicalcpu`: physical cores of the fastest performance level.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn performance_core_count() -> Option<usize> {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }
    let mut count: i32 = 0;
    let mut length = std::mem::size_of::<i32>();
    // SAFETY: the name is NUL-terminated and the output buffer and its length
    // describe `count`; no new value is written.
    let status = unsafe {
        sysctlbyname(
            c"hw.perflevel0.physicalcpu".as_ptr(),
            (&mut count as *mut i32).cast(),
            &mut length,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0 && length == std::mem::size_of::<i32>() && count > 0).then_some(count as usize)
}

/// User request read from `TB_THREADS`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ThreadRequest {
    /// Request an explicit positive worker count.
    Count(usize),
    /// Use the available hardware parallelism.
    Auto,
}

/// Execute an externally partitioned worker body as an outer parallel region.
///
/// Project-owned kernels invoked inside `body` remain serial, preventing a
/// caller-managed worker team from nesting the persistent algebra cohort.
#[doc(hidden)]
pub fn with_parallel_region<R>(body: impl FnOnce() -> R) -> R {
    crate::parallel::with_parallel_worker(body)
}

/// Execute a caller-managed outer task with access to one of two independent
/// algebra subteams. The worker limit includes the calling thread.
#[doc(hidden)]
pub fn with_parallel_subteam<R>(lane: usize, worker_limit: usize, body: impl FnOnce() -> R) -> R {
    crate::parallel::with_subteam(lane, worker_limit, body)
}

/// Execute one exact-once body for every worker index on the persistent cohort.
///
/// The body has completed for all indices when this function returns. Callers
/// own the partitioning and must provide disjoint output slots or immutable
/// work. Nested project kernels stay serial through the cohort worker marker.
#[doc(hidden)]
pub fn parallel_for<F>(worker_count: usize, work: F)
where
    F: Fn(usize) + Sync,
{
    crate::parallel::parallel_for(worker_count, work)
}

/// Resolve the process-wide TB_THREADS request against available hardware.
#[doc(hidden)]
pub fn requested_thread_budget() -> Option<usize> {
    let available = std::thread::available_parallelism().map(usize::from).ok()?;
    requested_threads().map(|request| match request {
        ThreadRequest::Count(count) => count.min(available),
        ThreadRequest::Auto => automatic_thread_budget(available),
    })
}

/// Worker count for a project kernel: `TB_THREADS` (read once per process)
/// bounded by the work estimate, the cohort or subteam capacity, and serial
/// inside an existing parallel region.
pub fn worker_count(work_items: usize, total_work: usize, min_work_per_thread: usize) -> usize {
    crate::parallel::thread_count(work_items, total_work, min_work_per_thread)
}

/// Read the project-wide thread request from `TB_THREADS`.
///
/// This is a production control, not a diagnostic switch: it is read in every
/// build configuration. Unset means `Auto`: use the available hardware.
pub fn requested_threads() -> Option<ThreadRequest> {
    let value = match std::env::var(GLOBAL_THREAD_ENV) {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => return Some(ThreadRequest::Auto),
        Err(std::env::VarError::NotUnicode(value)) => {
            panic!("{GLOBAL_THREAD_ENV} must be valid UTF-8, got {value:?}")
        }
    };
    Some(parse_thread_request(&value))
}

/// Convert a thread request and work estimate into a bounded worker count.
pub fn configured_thread_count(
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
    if work_items < 2 || total_work < min_work_per_thread || cfg!(target_arch = "wasm32") {
        return 1;
    }
    let Some(requested) = requested else {
        return 1;
    };
    assert!(available > 0, "available thread count must be positive");
    let requested = match requested {
        ThreadRequest::Count(count) => count,
        ThreadRequest::Auto => automatic_thread_budget(available),
    };
    let work_limited = (total_work / min_work_per_thread).max(1);
    requested
        .min(available)
        .min(work_limited)
        .min(work_items)
        .max(1)
}

/// Partition ordered items into at most `thread_count` contiguous ranges with
/// approximately equal work.
///
/// Range `k` ends at the first item where the cumulative work reaches
/// `(k + 1) / thread_count` of the total (each item counts at least 1), so an
/// oversized item never shifts the remaining boundaries and no range exceeds
/// its share by more than one item.
pub fn balanced_ranges(item_work: &[usize], thread_count: usize) -> Vec<Range<usize>> {
    let item_count = item_work.len();
    let thread_count = thread_count.min(item_count).max(1);
    if thread_count == 1 {
        return std::iter::once(0..item_count)
            .filter(|range| !range.is_empty())
            .collect();
    }

    let total_work: u128 = item_work.iter().map(|&work| work.max(1) as u128).sum();
    let mut ranges = Vec::with_capacity(thread_count);
    let mut start = 0usize;
    let mut prefix = 0u128;
    for (idx, &item_cost) in item_work.iter().enumerate() {
        prefix += item_cost.max(1) as u128;
        if ranges.len() + 1 < thread_count
            && prefix * thread_count as u128 >= (ranges.len() as u128 + 1) * total_work
        {
            ranges.push(start..idx + 1);
            start = idx + 1;
        }
    }
    if start < item_count {
        ranges.push(start..item_count);
    }
    ranges
}

fn parse_thread_request(value: &str) -> ThreadRequest {
    let value = value.trim();
    if value.eq_ignore_ascii_case("auto") {
        return ThreadRequest::Auto;
    }
    let count = value.parse::<usize>().unwrap_or_else(|_| {
        panic!("{GLOBAL_THREAD_ENV} must be a positive integer or 'auto', got {value:?}")
    });
    assert!(count > 0, "{GLOBAL_THREAD_ENV} must be positive, got 0");
    ThreadRequest::Count(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvRestore {
        value: Option<OsString>,
    }

    impl EnvRestore {
        fn capture() -> Self {
            Self {
                value: std::env::var_os(GLOBAL_THREAD_ENV),
            }
        }
    }

    impl Drop for EnvRestore {
        fn drop(&mut self) {
            match self.value.take() {
                Some(value) => unsafe { std::env::set_var(GLOBAL_THREAD_ENV, value) },
                None => unsafe { std::env::remove_var(GLOBAL_THREAD_ENV) },
            }
        }
    }

    #[test]
    fn thread_count_defaults_to_serial_without_request() {
        assert_eq!(configured_thread_count(8, 200_000, 20_000, None, 4), 1);
    }

    #[test]
    fn thread_count_respects_explicit_count() {
        assert_eq!(
            configured_thread_count(8, 200_000, 20_000, Some(ThreadRequest::Count(2)), 4,),
            2
        );
    }

    #[test]
    fn thread_count_auto_uses_available_parallelism_with_work_cap() {
        assert_eq!(
            configured_thread_count(8, 40_000, 20_000, Some(ThreadRequest::Auto), 4),
            2
        );
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn thread_count_auto_caps_apple_silicon_at_performance_cores() {
        let performance = performance_core_count().expect("hw.perflevel0.physicalcpu");
        assert!(performance <= std::thread::available_parallelism().unwrap().get());
        assert_eq!(
            configured_thread_count(64, 6_400_000, 20_000, Some(ThreadRequest::Auto), 64),
            performance
        );
        assert_eq!(
            configured_thread_count(32, 3_200_000, 20_000, Some(ThreadRequest::Count(11)), 16,),
            11
        );
    }

    #[test]
    fn thread_count_stays_serial_below_work_floor() {
        assert_eq!(
            configured_thread_count(8, 19_999, 20_000, Some(ThreadRequest::Auto), 4),
            1
        );
    }

    #[test]
    fn requested_threads_uses_global_env() {
        let _lock = ENV_LOCK.lock().expect("environment lock poisoned");
        let _restore = EnvRestore::capture();
        unsafe { std::env::set_var(GLOBAL_THREAD_ENV, "2") };
        assert_eq!(requested_threads(), Some(ThreadRequest::Count(2)));
    }

    #[test]
    fn requested_thread_budget_respects_explicit_count() {
        let _lock = ENV_LOCK.lock().expect("environment lock poisoned");
        let _restore = EnvRestore::capture();
        unsafe { std::env::set_var(GLOBAL_THREAD_ENV, "2") };
        assert_eq!(requested_thread_budget(), Some(2));
    }

    #[test]
    fn external_parallel_region_disables_nested_algebra_workers() {
        with_parallel_region(|| {
            assert_eq!(
                crate::parallel::thread_count_for_request(
                    8,
                    200_000,
                    20_000,
                    Some(ThreadRequest::Count(4)),
                    8,
                ),
                1
            );
        });
    }

    #[test]
    fn parse_thread_request_valid_values() {
        assert_eq!(parse_thread_request("2"), ThreadRequest::Count(2));
        assert_eq!(parse_thread_request(" auto "), ThreadRequest::Auto);
    }

    #[test]
    #[should_panic(expected = "TB_THREADS must be positive")]
    fn parse_thread_request_rejects_zero() {
        let _ = parse_thread_request("0");
    }

    #[test]
    #[should_panic(expected = "TB_THREADS must be a positive integer or 'auto'")]
    fn parse_thread_request_rejects_invalid_text() {
        let _ = parse_thread_request("bogus");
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
    fn balanced_ranges_splits_the_tail_after_oversized_items() {
        // Heavy leading items overshoot their share; the light tail must still
        // be split instead of collapsing into one final range.
        let mut work = vec![100; 10];
        work.extend(std::iter::repeat_n(10, 90));
        let ranges = balanced_ranges(&work, 16);
        let largest = ranges
            .iter()
            .map(|range| work[range.clone()].iter().sum::<usize>())
            .max()
            .unwrap();
        assert!(largest <= 1900 / 16 + 100, "largest range work {largest}");
    }

    #[test]
    fn balanced_ranges_preserves_all_items() {
        let ranges = balanced_ranges(&[10, 1, 20, 1, 30], 3);
        assert_eq!(ranges.first().unwrap().start, 0);
        assert_eq!(ranges.last().unwrap().end, 5);
        for pair in ranges.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
        }
    }
}

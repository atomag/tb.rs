use std::ops::Range;

const GLOBAL_THREAD_ENV: &str = "TB_THREADS";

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

#[cfg(test)]
mod tests {
    use super::*;

    const H0_THREADS: &str = "TB_H0_THREADS";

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
    fn parse_thread_request_valid_values() {
        assert_eq!(
            parse_thread_request(H0_THREADS, "2"),
            ThreadRequest::Count(2)
        );
        assert_eq!(
            parse_thread_request(H0_THREADS, " auto "),
            ThreadRequest::Auto
        );
    }

    #[test]
    #[should_panic(expected = "TB_H0_THREADS must be positive")]
    fn parse_thread_request_rejects_zero() {
        let _ = parse_thread_request(H0_THREADS, "0");
    }

    #[test]
    #[should_panic(expected = "TB_H0_THREADS must be a positive integer or 'auto'")]
    fn parse_thread_request_rejects_invalid_text() {
        let _ = parse_thread_request(H0_THREADS, "bogus");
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
}

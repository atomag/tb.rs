pub(crate) mod cohort;

pub(crate) use crate::threading::balanced_ranges;
use crate::threading::{configured_thread_count, requested_threads, ThreadRequest};
pub(crate) use cohort::ParallelTeam;
use std::cell::Cell;
use std::sync::OnceLock;

thread_local! {
    static IN_PARALLEL_WORKER: Cell<bool> = const { Cell::new(false) };
    static SUBTEAM_LANE: Cell<Option<usize>> = const { Cell::new(None) };
    static SUBTEAM_LIMIT: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Resolve the worker count for any project-owned algebra kernel.
///
/// `TB_THREADS` and the cohort capacity are cached because this function is on
/// short, repeated kernel paths. An unset variable or `TB_THREADS=1` keeps the
/// kernel serial.
pub(crate) fn thread_count(
    work_items: usize,
    total_work: usize,
    min_work_per_thread: usize,
) -> usize {
    if work_items < 2 || total_work < min_work_per_thread || cfg!(target_arch = "wasm32") {
        return 1;
    }
    let requested = cached_thread_request();
    if requested.is_none() {
        return 1;
    }
    thread_count_for_request(
        work_items,
        total_work,
        min_work_per_thread,
        requested,
        subteam_limit().unwrap_or_else(cohort::capacity),
    )
}

fn cached_thread_request() -> Option<ThreadRequest> {
    static REQUEST: OnceLock<Option<ThreadRequest>> = OnceLock::new();
    *REQUEST.get_or_init(requested_threads)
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
    configured_thread_count(
        work_items,
        total_work,
        min_work_per_thread,
        requested,
        available,
    )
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
    if let (Some(lane), Some(worker_limit)) = (subteam_lane(), subteam_limit()) {
        cohort::subcohort(lane, worker_limit).run(worker_count, &work);
    } else {
        cohort::cohort().run(worker_count, &work);
    }
}

/// Retain one deterministic worker assignment across repeated panel steps.
pub(crate) fn with_parallel_team<R>(
    worker_count: usize,
    body: impl FnOnce(&ParallelTeam<'_>) -> R,
) -> R {
    if let (Some(lane), Some(worker_limit)) = (subteam_lane(), subteam_limit()) {
        cohort::subcohort(lane, worker_limit).with_team(worker_count, body)
    } else {
        cohort::cohort().with_team(worker_count, body)
    }
}

pub(crate) fn in_parallel_worker() -> bool {
    IN_PARALLEL_WORKER.with(Cell::get)
        || (!cfg!(target_arch = "wasm32") && rayon::current_thread_index().is_some())
}

fn subteam_lane() -> Option<usize> {
    SUBTEAM_LANE.with(Cell::get)
}

fn subteam_limit() -> Option<usize> {
    SUBTEAM_LIMIT.with(Cell::get)
}

pub(crate) fn with_subteam<R>(lane: usize, worker_limit: usize, body: impl FnOnce() -> R) -> R {
    assert!(lane < 2, "parallel subteam lane must be 0 or 1");
    assert!(
        worker_limit > 0,
        "parallel subteam worker limit must be positive"
    );
    struct Restore {
        lane: Option<usize>,
        limit: Option<usize>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            SUBTEAM_LANE.with(|slot| slot.set(self.lane));
            SUBTEAM_LIMIT.with(|slot| slot.set(self.limit));
        }
    }

    let restore = Restore {
        lane: SUBTEAM_LANE.with(|slot| slot.replace(Some(lane))),
        limit: SUBTEAM_LIMIT.with(|slot| slot.replace(Some(worker_limit))),
    };
    let result = body();
    drop(restore);
    result
}

/// Mark the current thread as a cohort worker for the rest of its life.
fn enter_parallel_worker() {
    IN_PARALLEL_WORKER.with(|flag| flag.set(true));
}

/// Run `body` with the current thread marked as a cohort worker, restoring the
/// previous marking afterwards even if `body` unwinds.
pub(crate) fn with_parallel_worker<R>(body: impl FnOnce() -> R) -> R {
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
    use std::sync::atomic::{AtomicUsize, Ordering};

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
    fn subteam_limits_thread_count() {
        with_subteam(0, 3, || {
            assert_eq!(
                thread_count_for_request(
                    8,
                    800_000,
                    20_000,
                    Some(ThreadRequest::Count(8)),
                    subteam_limit().unwrap(),
                ),
                3
            );
        });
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

//! Persistent worker cohort.
//!
//! Parallel regions in this crate are short (a single blocked panel update, a
//! single GEMM tile row) and there are tens of thousands of them per run.
//! Spawning a fresh OS thread team per region costs far more than the region
//! itself on macOS, so the workers are created once and parked on a condition
//! variable between jobs.
//!
//! The cohort deliberately has no task queue: a job is a fixed, deterministic
//! partition, worker `i` always executes piece `i`, and the calling thread is
//! worker `0`. Jobs use disjoint outputs and preserve their serial arithmetic.

use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, Once, OnceLock};

/// Type-erased pointer to the job closure.
///
/// The pointer is only ever dereferenced between the moment `run` publishes it
/// and the moment `run` observes `pending == 0`, and `run` does not return
/// until then, so the borrow the pointer was made from is still live.
#[derive(Clone, Copy)]
struct JobPtr(*const (dyn Fn(usize) + Sync + 'static));

// SAFETY: the referent is `Sync`, and the cohort keeps the borrow alive for the
// whole time any worker can observe the pointer.
unsafe impl Send for JobPtr {}
unsafe impl Sync for JobPtr {}

struct State {
    /// Bumped once per dispatched job; workers compare it against the last
    /// generation they observed so a wakeup can never be lost or double-counted.
    generation: u64,
    /// Number of pieces the current job was split into.
    worker_count: usize,
    job: Option<JobPtr>,
    /// Helper workers that have not yet finished the current job.
    pending: usize,
    panic: Option<Box<dyn Any + Send>>,
}

pub(crate) struct Cohort {
    state: Mutex<State>,
    /// One condition variable per helper, so a region that only needs three
    /// workers wakes three threads instead of the whole cohort. A broadcast
    /// costs tens of microseconds once the machine is loaded, which is more
    /// than a mid-sized GEMM tile is worth.
    dispatch: Vec<Condvar>,
    complete: Condvar,
    /// Held for the duration of a job so two unrelated caller threads cannot
    /// both drive the single job slot; the loser simply runs its work serially.
    reservation: Mutex<()>,
    /// Helper threads plus the calling thread, as requested.
    capacity: usize,
    /// Helper threads that actually started. Written once by `spawn_helpers`
    /// inside `Once::call_once`, which happens-before any `run`, so a relaxed
    /// load is enough. `run` must dispatch to no more than this many helpers or
    /// it would wait forever for a worker that does not exist.
    helpers: AtomicUsize,
}

fn lock<'a, T>(mutex: &'a Mutex<T>) -> MutexGuard<'a, T> {
    mutex.lock().expect("parallel cohort state mutex poisoned")
}

/// Number of workers a parallel region may use, including the calling thread.
///
/// Cached: `available_parallelism` is a syscall and the GEMM entry point runs
/// hundreds of thousands of times per calculation.
pub(crate) fn capacity() -> usize {
    static CAPACITY: OnceLock<usize> = OnceLock::new();
    *CAPACITY.get_or_init(|| {
        if cfg!(target_arch = "wasm32") {
            return 1;
        }
        std::thread::available_parallelism()
            .map(usize::from)
            .expect("failed to query available parallelism")
    })
}

impl Cohort {
    fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(State {
                generation: 0,
                worker_count: 0,
                job: None,
                pending: 0,
                panic: None,
            }),
            dispatch: (1..capacity).map(|_| Condvar::new()).collect(),
            complete: Condvar::new(),
            reservation: Mutex::new(()),
            capacity,
            helpers: AtomicUsize::new(0),
        }
    }
}

/// The process-wide cohort, spawning its helper threads on first use.
pub(crate) fn cohort() -> &'static Cohort {
    static COHORT: OnceLock<Cohort> = OnceLock::new();
    static SPAWNED: Once = Once::new();

    let cohort = COHORT.get_or_init(|| Cohort::new(capacity()));
    SPAWNED.call_once(|| cohort.spawn_helpers("tb-algebra"));
    cohort
}

/// One of two independent cohorts used by caller-managed unrestricted spin
/// subteams. `worker_limit` includes the spin caller itself; two equal lanes
/// therefore consume at most the resolved process-wide thread budget.
pub(crate) fn subcohort(lane: usize, worker_limit: usize) -> &'static Cohort {
    assert!(lane < 2, "parallel subteam lane must be 0 or 1");
    assert!(
        worker_limit > 0,
        "parallel subteam worker limit must be positive"
    );
    static COHORTS: OnceLock<[Cohort; 2]> = OnceLock::new();
    static SPAWNED: Once = Once::new();

    let cohorts = COHORTS.get_or_init(|| [Cohort::new(worker_limit), Cohort::new(worker_limit)]);
    debug_assert_eq!(cohorts[0].capacity, worker_limit);
    debug_assert_eq!(cohorts[1].capacity, worker_limit);
    SPAWNED.call_once(|| {
        cohorts[0].spawn_helpers("tb-algebra-spin0");
        cohorts[1].spawn_helpers("tb-algebra-spin1");
    });
    &cohorts[lane]
}

impl Cohort {
    fn spawn_helpers(&'static self, name: &'static str) {
        let mut started = 0usize;
        for index in 1..self.capacity {
            let spawned = std::thread::Builder::new()
                .name(format!("{name}-{index}"))
                .spawn(move || self.helper_loop(index));
            if spawned.is_err() {
                // Fewer helpers than requested simply means `run` runs the
                // remaining pieces on the calling thread.
                break;
            }
            started += 1;
        }
        self.helpers.store(started, Ordering::Relaxed);
    }

    fn helper_loop(&'static self, index: usize) -> ! {
        super::enter_parallel_worker();
        let mut seen = 0u64;
        loop {
            let job = {
                let mut state = lock(&self.state);
                let job = loop {
                    if state.generation != seen {
                        seen = state.generation;
                        if index < state.worker_count {
                            break state.job;
                        }
                    }
                    state = self.dispatch[index - 1]
                        .wait(state)
                        .expect("parallel cohort dispatch mutex poisoned");
                };
                drop(state);
                job
            };

            let Some(job) = job else {
                continue;
            };
            // SAFETY: `run` keeps the closure borrow alive until it observes
            // `pending == 0`, which cannot happen before this call returns.
            let outcome = catch_unwind(AssertUnwindSafe(|| unsafe { (*job.0)(index) }));

            let mut state = lock(&self.state);
            if let Err(payload) = outcome {
                if state.panic.is_none() {
                    state.panic = Some(payload);
                }
            }
            state.pending -= 1;
            if state.pending == 0 {
                drop(state);
                self.complete.notify_all();
            }
        }
    }

    /// Invoke `job(index)` exactly once for every `index` in `0..worker_count`,
    /// returning only after all of them have completed.
    ///
    /// Piece `0` always runs on the calling thread. Pieces beyond the cohort
    /// capacity also run on the calling thread, after piece `0`, so the caller
    /// never has to know how many helpers exist.
    pub(crate) fn run(&'static self, worker_count: usize, job: &(dyn Fn(usize) + Sync)) {
        if worker_count == 0 {
            return;
        }
        if worker_count == 1 {
            // Not a parallel region at all: leave the thread unmarked so any
            // inner region is still free to use the cohort.
            job(0);
            return;
        }
        // Nested parallel regions would oversubscribe the machine, and a nested
        // `run` would also deadlock against the reservation below. The marking
        // is already in place here, so no need to reapply it.
        if super::in_parallel_worker() {
            run_serially(worker_count, job);
            return;
        }
        // A caller that asked for a real partition gets parallel-region
        // semantics even when it has to run the pieces itself, so nested
        // regions behave identically whether or not helpers were available.
        let Ok(_reservation) = self.reservation.try_lock() else {
            super::with_parallel_worker(|| run_serially(worker_count, job));
            return;
        };

        let helpers = (worker_count - 1).min(self.helpers.load(Ordering::Relaxed));
        if helpers == 0 {
            super::with_parallel_worker(|| run_serially(worker_count, job));
            return;
        }

        // SAFETY: erasing the borrow's lifetime is sound because this function
        // does not return until every worker that can observe the pointer has
        // finished with it.
        let erased = JobPtr(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync), *const (dyn Fn(usize) + Sync)>(
                job as *const _,
            )
        });

        {
            let mut state = lock(&self.state);
            debug_assert!(state.job.is_none());
            debug_assert_eq!(state.pending, 0);
            state.job = Some(erased);
            state.worker_count = helpers + 1;
            state.pending = helpers;
            state.generation = state.generation.wrapping_add(1);
        }
        for helper in 0..helpers {
            self.dispatch[helper].notify_one();
        }

        let outcome = catch_unwind(AssertUnwindSafe(|| {
            super::with_parallel_worker(|| {
                job(0);
                for index in (helpers + 1)..worker_count {
                    job(index);
                }
            })
        }));

        let mut state = lock(&self.state);
        while state.pending != 0 {
            state = self
                .complete
                .wait(state)
                .expect("parallel cohort completion mutex poisoned");
        }
        state.job = None;
        state.worker_count = 0;
        let helper_panic = state.panic.take();
        drop(state);
        // Drop the reservation outside an active unwind so the mutex remains
        // available after a worker panic.
        drop(_reservation);

        match (outcome, helper_panic) {
            (Err(payload), _) | (Ok(()), Some(payload)) => resume_unwind(payload),
            (Ok(()), None) => {}
        }
    }
}

fn run_serially(worker_count: usize, job: &(dyn Fn(usize) + Sync)) {
    for index in 0..worker_count {
        job(index);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every index runs exactly once (including zero workers and repeated
    /// dispatches), and a nested region runs all of its indices serially.
    #[test]
    fn cohort_visits_each_worker_exactly_once() {
        for worker_count in [0usize, 1, 2, 3, 5, 8, 64] {
            let counts = (0..worker_count)
                .map(|_| AtomicUsize::new(0))
                .collect::<Vec<_>>();
            let total = AtomicUsize::new(0);
            cohort().run(worker_count, &|worker| {
                counts[worker].fetch_add(1, Ordering::Relaxed);
                total.fetch_add(1, Ordering::Relaxed);
            });
            for count in &counts {
                assert_eq!(count.load(Ordering::Relaxed), 1);
            }
            assert_eq!(total.load(Ordering::Relaxed), worker_count);
        }

        let total = AtomicUsize::new(0);
        for _ in 0..2000 {
            cohort().run(4, &|_| {
                total.fetch_add(1, Ordering::Relaxed);
            });
        }
        assert_eq!(total.load(Ordering::Relaxed), 8000);

        let observed = (0..4).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>();
        cohort().run(4, &|outer| {
            cohort().run(3, &|_| {
                observed[outer].fetch_add(1, Ordering::Relaxed);
            });
            assert!(super::super::in_parallel_worker());
        });
        for count in &observed {
            assert_eq!(count.load(Ordering::Relaxed), 3);
        }
    }

    #[test]
    fn cohort_propagates_worker_panics() {
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            cohort().run(4, &|worker| {
                assert_ne!(worker, 3, "worker 3 fails on purpose");
            });
        }));
        assert!(outcome.is_err());

        // The cohort must still be usable afterwards.
        let total = AtomicUsize::new(0);
        cohort().run(4, &|_| {
            total.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 4);
    }
}

// SPDX-License-Identifier: LGPL-3.0-or-later
//! Persistent pools shared by calculators with the same explicit thread budget.
use super::{Error, Result};

#[derive(Debug, Clone)]
pub(super) struct Execution {
    pub(super) threads: usize,
}

impl Execution {
    pub(super) fn from_environment() -> Result<Self> {
        for key in ["DFTD3_NUM_THREADS", "TB_THREADS", "RAYON_NUM_THREADS"] {
            if let Some(value) = std::env::var_os(key) {
                let n = value
                    .to_str()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!("{key} must be a positive integer"))
                    })?;
                return Self::new(n);
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let n = std::thread::available_parallelism().map_or(1, usize::from);
        #[cfg(target_arch = "wasm32")]
        let n = 1;
        Self::new(n)
    }

    pub(super) fn new(threads: usize) -> Result<Self> {
        if threads == 0 {
            return Err(Error::InvalidInput(
                "DFT-D3 thread count must be positive".into(),
            ));
        }
        #[cfg(target_arch = "wasm32")]
        if threads != 1 {
            return Err(Error::InvalidInput(
                "DFT-D3 parallel execution requires native threads".into(),
            ));
        }
        Ok(Self { threads })
    }

    /// Run the complete dependent-stage graph in a single pool context.
    /// The one-worker path uses the same pool context and task decomposition.
    pub(super) fn install<T: Send, F: FnOnce() -> Result<T> + Send>(&self, f: F) -> Result<T> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            pool(self.threads)?.install(f)
        }
        #[cfg(target_arch = "wasm32")]
        {
            f()
        }
    }

    /// Independent stages share this pool; nested work cannot exceed its budget.
    pub(super) fn join<A, B, RA, RB>(&self, a: A, b: B) -> Result<(RA, RB)>
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        #[cfg(not(target_arch = "wasm32"))]
        if self.threads > 1 {
            return self.install(|| Ok(rayon::join(a, b)));
        }
        Ok((a(), b()))
    }

    /// Disjoint scratch packets; each callback owns exactly one mutable slice.
    pub(super) fn for_each_chunk_mut<T: Send, F: Fn(usize, &mut [T]) + Send + Sync>(
        &self,
        data: &mut [T],
        stride: usize,
        f: F,
    ) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.threads > 1 && data.len() > stride {
            use rayon::prelude::*;
            return pool(self.threads)?.install(|| {
                data.par_chunks_mut(stride)
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(i, chunk)| f(i, chunk));
                Ok(())
            });
        }
        for (i, chunk) in data.chunks_mut(stride).enumerate() {
            f(i, chunk);
        }
        Ok(())
    }

    // Task boundaries are independent of the thread count. Indexed collection plus
    // ordered reduction makes the result independent of Rayon scheduling.
    pub(super) fn map<T: Send, F: Fn(usize) -> T + Send + Sync>(
        &self,
        tasks: usize,
        f: F,
    ) -> Result<Vec<T>> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.threads > 1 && tasks > 1 {
            use rayon::prelude::*;
            let pool = pool(self.threads)?;
            return Ok(pool.install(|| (0..tasks).into_par_iter().with_max_len(1).map(f).collect()));
        }
        Ok((0..tasks).map(f).collect())
    }
}

/// At most 256 near-equal triangular pair-work ranges, independent of workers.
/// Bounded task count keeps private result storage linear in the atom count.
pub(super) fn pair_row_ranges(n: usize) -> Vec<std::ops::Range<usize>> {
    let target = n.saturating_mul(n.saturating_add(1)).div_ceil(512).max(1);
    let mut ranges = Vec::with_capacity(n.min(256));
    let (mut start, mut work) = (0, 0);
    for i in 0..n {
        work += i + 1;
        if work >= target {
            ranges.push(start..i + 1);
            start = i + 1;
            work = 0;
        }
    }
    if start < n {
        ranges.push(start..n);
    }
    // Expensive final rows enter first, reducing the terminal scheduling tail.
    ranges.reverse();
    ranges
}

#[cfg(not(target_arch = "wasm32"))]
fn pool(threads: usize) -> Result<std::sync::Arc<rayon::ThreadPool>> {
    use std::{
        collections::BTreeMap,
        sync::{Arc, Mutex, OnceLock},
    };
    static POOLS: OnceLock<Mutex<BTreeMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let mut pools = POOLS
        .get_or_init(Mutex::default)
        .lock()
        .map_err(|_| Error::InvalidInput("DFT-D3 worker pool registry is poisoned".into()))?;
    if let Some(pool) = pools.get(&threads) {
        return Ok(Arc::clone(pool));
    }
    let builder = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(move |i| format!("dftd3-{threads}-{i}"));
    #[cfg(target_os = "macos")]
    let setup_error = Arc::new(std::sync::atomic::AtomicI32::new(0));
    #[cfg(target_os = "macos")]
    let builder = {
        let setup_error = Arc::clone(&setup_error);
        builder.start_handler(move |_| {
            let code = macos_qos::set_worker_class();
            if code != 0 {
                setup_error.store(code, std::sync::atomic::Ordering::Relaxed);
            }
        })
    };
    let pool = Arc::new(
        builder
            .build()
            .map_err(|e| Error::InvalidInput(format!("DFT-D3 worker pool: {e}")))?,
    );
    #[cfg(target_os = "macos")]
    {
        // Broadcast synchronizes with every worker's start handler once at creation.
        pool.broadcast(|_| ());
        let code = setup_error.load(std::sync::atomic::Ordering::Relaxed);
        if code != 0 {
            return Err(Error::InvalidInput(format!(
                "DFT-D3 worker QoS setup failed: errno {code}"
            )));
        }
    }
    pools.insert(threads, Arc::clone(&pool));
    Ok(pool)
}

#[cfg(target_os = "macos")]
mod macos_qos {
    // Public Darwin pthread/qos.h API. This hint only affects the dedicated D3
    // workers, including the one-worker pool; caller and other threads are unchanged.
    // It conveys synchronous user-requested compute work, with no hard core affinity.
    const USER_INITIATED: u32 = 0x19;
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    pub(super) fn set_worker_class() -> i32 {
        // SAFETY: scalar arguments are valid Darwin QoS values, the function has
        // no pointers and acts only on the calling worker. Its errno is checked.
        unsafe { pthread_set_qos_class_self_np(USER_INITIATED, 0) }
    }
}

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
            return Ok(pool.install(|| (0..tasks).into_par_iter().map(f).collect()));
        }
        Ok((0..tasks).map(f).collect())
    }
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
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(move |i| format!("dftd3-{threads}-{i}"))
            .build()
            .map_err(|e| Error::InvalidInput(format!("DFT-D3 worker pool: {e}")))?,
    );
    pools.insert(threads, Arc::clone(&pool));
    Ok(pool)
}

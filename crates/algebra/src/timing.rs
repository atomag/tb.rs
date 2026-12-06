use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::disallowed_types)]
use std::time::Instant;

#[derive(Debug, Clone)]
pub(crate) struct Timer {
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::disallowed_types)]
    started: Instant,
}

impl Timer {
    #[allow(clippy::disallowed_types)]
    pub(crate) fn start() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            started: Instant::now(),
        }
    }

    pub(crate) fn elapsed(&self) -> Duration {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.started.elapsed()
        }
        #[cfg(target_arch = "wasm32")]
        {
            Duration::ZERO
        }
    }

    pub(crate) fn elapsed_ms(&self) -> f64 {
        1.0e3 * self.elapsed().as_secs_f64()
    }
}

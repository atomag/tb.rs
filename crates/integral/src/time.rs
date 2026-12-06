//! Runtime clock used by diagnostics without making WebAssembly execution depend on a host clock.
//!
//! Mirrors the `qc::time` shim for this crate, which cannot reach it: on
//! `wasm32-unknown-unknown` there is no host clock and `std::time::Instant::now`
//! panics, which under `panic = "abort"` becomes a bare `unreachable` trap. The
//! integral timings are diagnostic only, so report zero durations there and keep
//! the numerical path available.
#![allow(clippy::disallowed_types)]

use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(not(target_arch = "wasm32"), repr(transparent))]
pub(crate) struct Instant(
    #[cfg(not(target_arch = "wasm32"))] std::time::Instant,
    #[cfg(target_arch = "wasm32")] (),
);

impl Instant {
    #[inline]
    pub(crate) fn now() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self(std::time::Instant::now())
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self(())
        }
    }

    #[inline]
    pub(crate) fn elapsed(&self) -> Duration {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.0.elapsed()
        }
        #[cfg(target_arch = "wasm32")]
        {
            Duration::ZERO
        }
    }

    #[inline]
    pub(crate) fn saturating_duration_since(&self, earlier: Self) -> Duration {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.0.saturating_duration_since(earlier.0)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = earlier;
            Duration::ZERO
        }
    }
}

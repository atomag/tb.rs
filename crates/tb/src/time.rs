//! Platform-safe diagnostic clock.
//!
//! `crate::time::Instant::now` is unsupported on bare `wasm32-unknown-unknown`
//! and panics even when a timing value is used only for diagnostics. Native
//! builds retain the real monotonic clock. Bare WebAssembly builds keep the
//! same API but report zero diagnostic time.

#[cfg(not(target_arch = "wasm32"))]
pub use std::time::Instant;

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Instant;

#[cfg(target_arch = "wasm32")]
impl Instant {
    #[inline]
    pub fn now() -> Self {
        Self
    }

    #[inline]
    pub fn elapsed(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }
}

#[cfg(target_arch = "wasm32")]
impl std::ops::Sub for Instant {
    type Output = std::time::Duration;

    #[inline]
    fn sub(self, _other: Self) -> Self::Output {
        std::time::Duration::ZERO
    }
}

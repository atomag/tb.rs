//! Nuclear and lattice response capability.

pub use super::model::{CoordinationDerivatives, ResponseLevel};

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
pub(crate) mod resident;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
pub(crate) mod geometry;

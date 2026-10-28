//! Nuclear and lattice response capability.

pub use super::model::{CoordinationDerivatives, ResponseLevel};

#[cfg(feature = "webgpu")]
pub(crate) mod resident;
#[cfg(feature = "webgpu")]
pub(crate) mod geometry;

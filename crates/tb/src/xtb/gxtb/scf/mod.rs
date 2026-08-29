//! g-xTB SCF execution state and cache ownership.

pub(crate) mod hooks;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
pub(crate) mod webgpu;

pub use super::model::RuntimeCache;

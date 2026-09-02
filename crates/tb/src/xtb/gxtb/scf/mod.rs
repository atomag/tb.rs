//! g-xTB SCF execution state and cache ownership.

pub(crate) mod hooks;
pub mod policy;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
pub(crate) mod resident;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
pub(crate) mod webgpu;

pub use super::model::RuntimeCache;
pub use policy::{
    GxtbExecutionPolicy, ScfGxtbOneElectronPolicy, ScfGxtbScfPolicy, GXTB_WEBGPU_CROSSOVER_NAO,
};

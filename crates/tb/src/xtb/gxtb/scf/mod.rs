//! g-xTB SCF execution state and cache ownership.

pub(crate) mod hooks;
pub mod policy;
#[cfg(feature = "webgpu")]
pub(crate) mod webgpu;

pub use super::model::RuntimeCache;

pub use policy::{
    AdapterSelector, ExecutionPolicy, IterationPolicy, OneElectronPolicy, WEBGPU_CROSSOVER_NAO,
};

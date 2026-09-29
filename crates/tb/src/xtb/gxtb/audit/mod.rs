//! Reverse-engineering contracts and replay-only g-xTB records.
//!
//! This namespace is excluded from ordinary downstream builds unless the
//! `gxtb-audit` feature is enabled. Production code may use these records
//! internally to preserve validated released-binary boundaries, while the
//! records stay outside the normal g-xTB façade.

#[cfg(feature = "gxtb-audit")]
pub mod binary;
pub mod exchange;
pub mod fixed_density;
pub mod replay;

pub use fixed_density::{ComponentFockAssembly, ComponentSources, FockReplay};
pub use replay::{OneElectronResponse, OneElectronResponseSource, QvszpH0GeneratorOutput};

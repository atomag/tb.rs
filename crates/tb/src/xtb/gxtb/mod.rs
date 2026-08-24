//! g-xTB physical model namespace.
//!
//! Production concepts are organized by their role in the published energy
//! expression. Reverse-engineering contracts and replay surfaces live under
//! the `audit` namespace and require the explicit `gxtb-audit` feature outside unit tests.

pub mod charge;
pub mod exchange;
pub mod multipole;
pub mod spin;

mod energy;
pub mod environment;
pub(crate) mod model;
pub mod one_electron;
pub mod parameters;
pub mod prepare;
pub mod repulsion;
pub mod response;
pub mod scf;
mod support;

#[cfg(feature = "gxtb-audit")]
pub mod audit;

pub use energy::EnergyBreakdown;
pub use environment::GeometryInput;
pub use model::{Model, PreparedSystem, ResponseLevel};
pub use parameters::Parameters;
pub use prepare::PrepareOptions;

// Crate-local compatibility for implementation code while production callers
// migrate to the physical paths above.
pub(crate) use model::*;

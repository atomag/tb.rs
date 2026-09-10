//! g-xTB physical model namespace.
//!
//! Production concepts are organized by their role in the maintained current-release
//! g-xTB energy expression. There is one active production physics contract; callers do
//! not select paper-vs-executable variants. Paper-equation comparisons and executable
//! replay surfaces are inactive validation evidence under `audit` and require the explicit
//! `gxtb-audit` feature outside unit tests.

mod calculation;
pub mod charge;
pub mod exchange;
pub mod multipole;
pub mod spin;
mod system;

mod energy;
pub mod environment;
mod method;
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

pub use calculation::GxtbCalculation;
pub use energy::EnergyBreakdown;
pub use environment::GeometryInput;
pub use method::{Gxtb, GxtbDispersion};
pub use model::{Model, PreparedSystem, ResponseLevel};
pub use parameters::Parameters;
pub use prepare::PrepareOptions;
pub(crate) use system::GxtbSystem;

// Crate-local compatibility for implementation code while production callers
// migrate to the physical paths above.
pub(crate) use model::*;

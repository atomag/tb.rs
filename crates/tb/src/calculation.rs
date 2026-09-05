//! Operation-specific calculation results and SCF controls.

#![deny(missing_docs)]

mod result;

pub use crate::properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
pub use crate::xtb::session::StateReuse;
pub use crate::xtb::singlepoint::{
    AtomEnergyMode, ElectronicTemperature, ScfOptions, ScfTemperatureAnneal,
    ScfTemperatureAnnealMode,
};
pub use crate::TraceSink;
pub use result::{
    AtomicEnergyResult, ConvergenceReport, EnergyResult, GradientResult, SolvationEnergy,
};
pub(crate) use result::{atomic_energies_from_raw, energy_from_raw, gradient_from_raw};

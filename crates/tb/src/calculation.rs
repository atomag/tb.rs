//! Canonical calculation-facing API.
//!
//! New callers should prefer this module over implementation-oriented SCF/xTB
//! namespaces. Legacy module paths remain available for compatibility.

pub use crate::calculator::{Calculator, CalculatorBuilder};
pub use crate::properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
pub use crate::xtb::singlepoint::{
    AtomEnergyMode, CalculationOptions, CalculationResult, ElectronicTemperature,
    ScfTemperatureAnneal, ScfTemperatureAnnealMode,
};
pub use crate::xtb::PreparedCalculation;
pub use crate::TraceSink;

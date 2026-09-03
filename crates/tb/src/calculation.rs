//! Canonical calculation-facing API.
//!
//! This module defines the stable lifecycle shared by maintained methods:
//! construct a calculator, submit an owned [`CalculationRequest`], and receive a
//! [`CalculationResult`]. Method implementations may expose additional
//! diagnostics, while calculation-facing callers remain independent of the
//! private implementation ownership tree.

#![deny(missing_docs)]

mod api;

pub use crate::properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
pub use crate::xtb::calculator::{ElectronicStateReuse, PreparedCalculation};
pub use crate::xtb::singlepoint::{
    AtomEnergyMode, CalculationOptions, ElectronicTemperature, ScfTemperatureAnneal,
    ScfTemperatureAnnealMode,
};
pub use crate::TraceSink;
pub use api::{CalculationRequest, CalculationResult, Calculator, CalculatorBuilder};

//! xTB parameter handling and serialization
//!
//! Reference: tblite/src/tblite/xtb/param.f90

use crate::env::Real;

/// Trait for xTB method parameters
pub trait XtbParameters {
    /// Get method name
    fn method_name(&self) -> &'static str;

    /// Get dispersion type
    fn dispersion_type(&self) -> DispersionType;

    /// Get s6 parameter
    fn s6(&self) -> Real;

    /// Get s8 parameter
    fn s8(&self) -> Real;

    /// Get a1 parameter
    fn a1(&self) -> Real;

    /// Get a2 parameter
    fn a2(&self) -> Real;
}

/// Dispersion correction types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispersionType {
    /// No dispersion correction
    None,
    /// D3 dispersion correction
    D3,
    /// D4 dispersion correction
    D4,
}

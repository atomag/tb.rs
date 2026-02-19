//! IPEA1-xTB parameters for ionization potentials and electron affinities
//!
//! Reference: tblite/src/tblite/xtb/ipea1.f90

use crate::env::{Error, Real, Result};
use crate::xtb::param::XtbParameters;

/// IPEA1-xTB method parameters
#[derive(Debug, Clone)]
pub struct Ipea1Parameters {
    // Placeholder for IPEA1 parameters
    pub s6: Real,
    pub s8: Real,
    pub a1: Real,
    pub a2: Real,
}

impl Default for Ipea1Parameters {
    fn default() -> Self {
        Self {
            s6: 1.0,
            s8: 2.4,
            a1: 0.63,
            a2: 5.0,
        }
    }
}

impl XtbParameters for Ipea1Parameters {
    fn method_name(&self) -> &'static str {
        "IPEA1-xTB"
    }

    fn dispersion_type(&self) -> crate::xtb::param::DispersionType {
        crate::xtb::param::DispersionType::D3
    }

    fn s6(&self) -> Real { self.s6 }
    fn s8(&self) -> Real { self.s8 }
    fn a1(&self) -> Real { self.a1 }
    fn a2(&self) -> Real { self.a2 }
}

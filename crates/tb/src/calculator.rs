//! Calculator trait and implementation
//!
//! Reference: tblite/src/tblite/xtb/calculator.f90

use crate::error::Result;
use crate::properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
use crate::results::Results;
use crate::wavefunction::Wavefunction;
use mctc::env::Real;
use mctc::io::Structure;

/// Calculator trait for quantum chemistry methods
///
/// This trait defines the interface for all calculation methods
/// including the maintained GFN2-xTB and g-xTB methods.
pub trait Calculator {
    /// Perform a single-point energy calculation
    fn single_point(
        &self,
        structure: &Structure,
        wfn: Option<&Wavefunction>,
    ) -> Result<SinglePointResult>;

    /// Compute classical energy (pre-SCF)
    fn compute_classical_energy(&self, structure: &Structure) -> Result<Real>;

    /// Optional property capabilities.
    fn capabilities(&self) -> PropertyCapabilities {
        PropertyCapabilities::default()
    }

    /// Compute an explicitly requested optional property.
    fn compute_property(
        &self,
        _structure: &Structure,
        request: PropertyRequest,
    ) -> Result<PropertyResult> {
        Err(crate::Error::UnsupportedProperty(format!("{request:?}")))
    }

    /// Get the method name
    fn method_name(&self) -> &str;

    /// Get the number of basis functions
    fn nao(&self) -> usize;

    /// Get the number of shells
    fn nsh(&self) -> usize;

    /// Return the maintained xTB calculator when this implementation owns one.
    fn as_xtb(&self) -> Option<&crate::xtb::calculator::XtbCalculator> {
        None
    }
}

/// Result from a single-point calculation
#[derive(Debug, Clone)]
pub struct SinglePointResult {
    /// Total energy
    pub energy: Real,
    /// Classical energy component
    pub classical_energy: Real,
    /// SCF electronic energy
    pub scf_energy: Real,
    /// Wavefunction
    pub wfn: Wavefunction,
    /// Detailed results
    pub results: Results,
    /// Convergence status
    pub converged: bool,
    /// Number of SCF iterations
    pub iterations: usize,
}

/// Calculator builder for creating calculators
pub struct CalculatorBuilder;

impl CalculatorBuilder {
    /// Create a GFN2-xTB calculator
    pub fn gfn2(structure: &Structure) -> Result<Box<dyn Calculator>> {
        use crate::xtb::calculator::XtbCalculator;

        let calc = XtbCalculator::new_gfn2(structure)?;
        Ok(Box::new(calc))
    }
    /// Create a geometry-prepared g-xTB calculator.
    ///
    /// Finite and periodic structures are prepared with the explicit image
    /// translations required by EEQBC, CN, repulsion, and basis construction.
    pub fn gxtb(structure: &Structure) -> Result<Box<dyn Calculator>> {
        use crate::xtb::calculator::XtbCalculator;

        let calc = XtbCalculator::gxtb(structure)?;
        Ok(Box::new(calc))
    }

    /// Create a CEH calculator
    pub fn ceh(structure: &Structure) -> Result<Box<dyn Calculator>> {
        use crate::ceh::calculator::CehCalculator;

        let calc = CehCalculator::new(structure)?;
        Ok(Box::new(calc))
    }
}

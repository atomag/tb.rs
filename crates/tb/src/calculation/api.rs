//! Method-neutral calculation lifecycle contracts.
//!
//! Concrete method modules implement [`Calculator`] and add their constructors to
//! [`CalculatorBuilder`] through inherent implementations. This owner therefore
//! never imports an xTB, g-xTB, or CEH implementation type.

#![deny(missing_docs)]

use crate::electronic::ElectronicState;
use crate::error::Result;
use crate::properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
use crate::xtb::singlepoint::SinglepointOutput;
use mctc::env::Real;
use mctc::io::Structure;

use super::ScfOptions;

/// Method-neutral calculator contract.
///
/// Implementations own method preparation and numerical execution. Callers use
/// owned [`CalculationRequest`] and [`CalculationResult`] values and can perform
/// explicit type recovery through [`Calculator::as_any`] when a method-specific
/// extension is required.
pub trait Calculator: Any {
    /// Perform one calculation through the canonical request/result contract.
    fn calculate(
        &self,
        structure: &Structure,
        request: CalculationRequest,
    ) -> Result<SinglepointOutput>;

    /// Compatibility entry point for callers using the former borrowed-state API.
    fn single_point(
        &self,
        structure: &Structure,
        wavefunction: Option<&ElectronicState>,
    ) -> Result<SinglepointOutput> {
        let mut request = CalculationRequest::default().retain_electronic_state(true);
        request.initial_electronic_state = wavefunction.cloned();
        self.calculate(structure, request)
    }

    /// Compute the classical pre-SCF contribution in Hartree.
    fn compute_classical_energy(&self, structure: &Structure) -> Result<Real>;

    /// Advertise optional property capabilities.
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

    /// Return the maintained method name.
    fn method_name(&self) -> &str;

    /// Return the number of atomic orbitals.
    fn nao(&self) -> usize;

    /// Return the number of shells.
    fn nsh(&self) -> usize;

    /// Expose the concrete implementation for explicit, checked downcasting.
    fn as_any(&self) -> &dyn Any;
}

impl dyn Calculator {
    /// Downcast this calculator to a concrete implementation type.
    pub fn downcast_ref<T: Any>(&self) -> Option<&T> {
        self.as_any().downcast_ref::<T>()
    }
}

/// Namespace for maintained calculator constructors.
///
/// Inherent constructor methods are implemented by their concrete method owners,
/// so this neutral contract does not depend on implementation modules.
pub struct CalculatorBuilder;

/// Owned input contract for one method calculation.
///
/// The optional initial electronic state is owned so a caller can transfer a
/// converged state into a subsequent calculation without cloning it. Final-state
/// retention is explicit because a wavefunction can dominate the result size.
#[derive(Debug, Clone)]
pub struct CalculationRequest {
    /// Numerical and convergence options applied to the calculation.
    pub options: ScfOptions,
    /// Optional accepted electronic state used to initialize the calculation.
    ///
    /// A calculator that consumes this state is responsible for validating
    /// structural and basis compatibility.
    pub initial_electronic_state: Option<ElectronicState>,
    /// Whether the accepted final electronic state is returned in the result.
    pub retain_electronic_state: bool,
}

impl Default for CalculationRequest {
    fn default() -> Self {
        Self {
            options: ScfOptions::default(),
            initial_electronic_state: None,
            retain_electronic_state: false,
        }
    }
}

impl CalculationRequest {
    /// Create a request from explicit numerical options.
    pub fn with_options(options: ScfOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Transfer an initial electronic state into the request.
    pub fn with_initial_electronic_state(mut self, state: ElectronicState) -> Self {
        self.initial_electronic_state = Some(state);
        self
    }

    /// Select whether the result retains the accepted final electronic state.
    pub fn retain_electronic_state(mut self, retain: bool) -> Self {
        self.retain_electronic_state = retain;
        self
    }
}

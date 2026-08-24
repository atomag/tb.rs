//! Method-neutral calculation lifecycle contracts.
//!
//! Concrete method modules implement [`Calculator`] and add their constructors to
//! [`CalculatorBuilder`] through inherent implementations. This owner therefore
//! never imports an xTB, g-xTB, or CEH implementation type.

#![deny(missing_docs)]

use std::any::Any;

use crate::error::Result;
use crate::properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
use crate::wavefunction::Wavefunction;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use super::CalculationOptions;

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
    ) -> Result<CalculationResult>;

    /// Compatibility entry point for callers using the former borrowed-state API.
    fn single_point(
        &self,
        structure: &Structure,
        wavefunction: Option<&Wavefunction>,
    ) -> Result<CalculationResult> {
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
    pub options: CalculationOptions,
    /// Optional accepted electronic state used to initialize the calculation.
    ///
    /// A calculator that consumes this state is responsible for validating
    /// structural and basis compatibility.
    pub initial_electronic_state: Option<Wavefunction>,
    /// Whether the accepted final electronic state is returned in the result.
    pub retain_electronic_state: bool,
}

impl Default for CalculationRequest {
    fn default() -> Self {
        Self {
            options: CalculationOptions::default(),
            initial_electronic_state: None,
            retain_electronic_state: false,
        }
    }
}

impl CalculationRequest {
    /// Create a request from explicit numerical options.
    pub fn with_options(options: CalculationOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Transfer an initial electronic state into the request.
    pub fn with_initial_electronic_state(mut self, state: Wavefunction) -> Self {
        self.initial_electronic_state = Some(state);
        self
    }

    /// Select whether the result retains the accepted final electronic state.
    pub fn retain_electronic_state(mut self, retain: bool) -> Self {
        self.retain_electronic_state = retain;
        self
    }
}

/// Canonical result of one calculation.
///
/// Energy quantities use Hartree unless a field states otherwise. Matrix and
/// vector shapes follow the input atom and basis ordering.
#[derive(Debug, Clone, Default)]
pub struct CalculationResult {
    /// Total energy in Hartree.
    pub energy: Real,
    /// Per-atom energy partition in Hartree, ordered like the input atoms.
    pub energies: Array1<Real>,
    /// Classical pre-SCF contribution in Hartree.
    pub classical_energy: Real,
    /// Electronic SCF contribution in Hartree.
    pub scf_energy: Real,
    /// Optional Cartesian energy gradient with shape `(natoms, 3)`.
    pub gradient: Option<Array2<Real>>,
    /// Optional Cartesian stress or virial tensor with shape `(3, 3)`.
    pub stress: Option<Array2<Real>>,
    /// Whether the SCF convergence criterion was satisfied.
    pub converged: bool,
    /// Number of completed SCF iterations.
    pub iterations: usize,
    /// Number of TRAH trust-region trial records observed during SCF.
    pub scf_trah_steps: usize,
    /// Number of accepted TRAH trust-region trials observed during SCF.
    pub scf_trah_accepted_steps: usize,
    /// Optional total solvation contribution in Hartree.
    pub solvation_energy: Option<Real>,
    /// Name of the active solvation model, when present.
    pub solvation_model: Option<String>,
    /// Optional electrostatic solvation contribution in Hartree.
    pub solvation_energy_elec: Option<Real>,
    /// Optional cavity-dispersion-solvent contribution in Hartree.
    pub solvation_energy_cds: Option<Real>,
    /// Optional CM5 solvation contribution in Hartree.
    pub solvation_energy_cm5: Option<Real>,
    /// Optional constant solvation shift in Hartree.
    pub solvation_energy_shift: Option<Real>,
    /// Accepted final electronic state, when requested by the caller.
    pub electronic_state: Option<Wavefunction>,
}

impl CalculationResult {
    /// Borrow the retained final electronic state.
    pub fn electronic_state(&self) -> Option<&Wavefunction> {
        self.electronic_state.as_ref()
    }

    /// Mutably borrow the retained final electronic state.
    pub fn electronic_state_mut(&mut self) -> Option<&mut Wavefunction> {
        self.electronic_state.as_mut()
    }

    /// Remove and return the retained final electronic state.
    pub fn take_electronic_state(&mut self) -> Option<Wavefunction> {
        self.electronic_state.take()
    }
}

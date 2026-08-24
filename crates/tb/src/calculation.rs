//! Canonical calculation-facing API.
//!
//! New callers should prefer this module over implementation-oriented SCF/xTB
//! namespaces. Legacy module paths remain available temporarily for compatibility.

use crate::wavefunction::Wavefunction;
use mctc::env::Real;
use ndarray::{Array1, Array2};

pub use crate::calculator::{Calculator, CalculatorBuilder};
pub use crate::properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
pub use crate::xtb::calculator::PreparedCalculation;
pub use crate::xtb::singlepoint::{
    AtomEnergyMode, CalculationOptions, ElectronicTemperature, ScfTemperatureAnneal,
    ScfTemperatureAnnealMode,
};
pub use crate::TraceSink;

/// Request for one method calculation.
///
/// The optional initial electronic state is owned so callers that already own a
/// converged state can move it into a new calculation without cloning. The final
/// state is retained only when explicitly requested.
#[derive(Debug, Clone)]
pub struct CalculationRequest {
    pub options: CalculationOptions,
    pub initial_electronic_state: Option<Wavefunction>,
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
    pub fn with_options(options: CalculationOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    pub fn with_initial_electronic_state(mut self, state: Wavefunction) -> Self {
        self.initial_electronic_state = Some(state);
        self
    }

    pub fn retain_electronic_state(mut self, retain: bool) -> Self {
        self.retain_electronic_state = retain;
        self
    }
}

/// Canonical result of one calculation.
#[derive(Debug, Clone, Default)]
pub struct CalculationResult {
    pub energy: Real,
    pub energies: Array1<Real>,
    pub classical_energy: Real,
    pub scf_energy: Real,
    pub gradient: Option<Array2<Real>>,
    pub stress: Option<Array2<Real>>,
    pub converged: bool,
    pub iterations: usize,
    /// Number of TRAH trust-region trial records observed during SCF.
    pub scf_trah_steps: usize,
    /// Number of accepted TRAH trust-region trials observed during SCF.
    pub scf_trah_accepted_steps: usize,
    pub solvation_energy: Option<Real>,
    pub solvation_model: Option<String>,
    pub solvation_energy_elec: Option<Real>,
    pub solvation_energy_cds: Option<Real>,
    pub solvation_energy_cm5: Option<Real>,
    pub solvation_energy_shift: Option<Real>,
    /// Accepted final electronic state, when requested by the caller.
    pub electronic_state: Option<Wavefunction>,
}

impl CalculationResult {
    pub fn electronic_state(&self) -> Option<&Wavefunction> {
        self.electronic_state.as_ref()
    }

    pub fn electronic_state_mut(&mut self) -> Option<&mut Wavefunction> {
        self.electronic_state.as_mut()
    }

    pub fn take_electronic_state(&mut self) -> Option<Wavefunction> {
        self.electronic_state.take()
    }
}

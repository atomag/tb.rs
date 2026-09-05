//! g-xTB method configuration.

use mctc::env::Real;
use mctc::io::Structure;

use super::calculation::GxtbCalculation;
use super::scf::GxtbExecutionPolicy;
use super::{GxtbSystem, ResponseLevel};
use crate::disp::d3::D3Parameters;
use crate::error::Result;
use crate::solvation::SolvationInput;

/// Dispersion model selected for a g-xTB calculation.
pub enum GxtbDispersion {
    /// Native self-consistent revD4 model.
    NativeRevD4,
    /// Independent charge-neutral D3 model.
    D3(D3Parameters),
}

/// Geometry-independent g-xTB method configuration.
pub struct Gxtb {
    dispersion: GxtbDispersion,
    response_level: ResponseLevel,
    execution: GxtbExecutionPolicy,
    max_iterations: Option<usize>,
    mixer_damping: Option<Real>,
    spin_polarized: bool,
    solvation: Option<SolvationInput>,
}

impl Default for Gxtb {
    fn default() -> Self {
        Self {
            dispersion: GxtbDispersion::NativeRevD4,
            response_level: ResponseLevel::Gradient,
            execution: GxtbExecutionPolicy::default(),
            max_iterations: None,
            mixer_damping: None,
            spin_polarized: false,
            solvation: None,
        }
    }
}

impl Gxtb {
    /// Select an independent D3 model.
    pub fn with_d3(mut self, parameters: D3Parameters) -> Self {
        self.dispersion = GxtbDispersion::D3(parameters);
        self
    }

    /// Select the retained derivative response level.
    pub fn with_response_level(mut self, response_level: ResponseLevel) -> Self {
        self.response_level = response_level;
        self
    }

    /// Select the g-xTB execution backend policy.
    pub fn with_execution(mut self, execution: GxtbExecutionPolicy) -> Self {
        self.execution = execution;
        self
    }

    /// Override the method's default SCF iteration limit.
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = Some(max_iterations);
        self
    }

    /// Override the method's default mixer damping.
    pub fn with_mixer_damping(mut self, mixer_damping: Real) -> Self {
        self.mixer_damping = Some(mixer_damping);
        self
    }

    /// Enable spin polarization for open-shell work.
    pub fn with_spin_polarization(mut self) -> Self {
        self.spin_polarized = true;
        self
    }

    /// Install a complete solvation input during preparation.
    pub fn with_solvation(mut self, solvation: SolvationInput) -> Self {
        self.solvation = Some(solvation);
        self
    }

    /// Prepare a concrete calculation session for one structure.
    pub fn prepare(self, structure: Structure) -> Result<GxtbCalculation> {
        let system = self.prepare_system(structure)?;
        Ok(GxtbCalculation::from_system(self, system))
    }

    pub(super) fn execution(&self) -> &GxtbExecutionPolicy {
        &self.execution
    }

    pub(super) fn prepare_system(&self, structure: Structure) -> Result<GxtbSystem> {
        let mut system = match &self.dispersion {
            GxtbDispersion::NativeRevD4 => GxtbSystem::new(&structure, self.response_level)?,
            GxtbDispersion::D3(parameters) => {
                GxtbSystem::with_d3(&structure, self.response_level, parameters.clone())?
            }
        };
        if let Some(max_iterations) = self.max_iterations {
            system.set_max_iterations(max_iterations);
        }
        if let Some(mixer_damping) = self.mixer_damping {
            system.set_mixer_damping(mixer_damping);
        }
        if self.spin_polarized {
            system = system.with_spin_polarization(&structure);
        }
        if let Some(solvation) = self.solvation.as_ref() {
            system = system.with_solvation_input(solvation.clone())?;
        }
        system.structure = structure;
        Ok(system)
    }
}

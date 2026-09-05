//! GFN2-xTB method configuration.

use mctc::env::Real;
use mctc::io::Structure;

use super::calculation::Gfn2Calculation;
use super::system::Gfn2System;
use crate::disp::d3::D3Parameters;
use crate::error::Result;
use crate::solvation::SolvationInput;

/// Dispersion model selected for a GFN2-xTB calculation.
pub enum Gfn2Dispersion {
    /// Native self-consistent D4 model.
    NativeD4,
    /// Independent charge-neutral D3 model.
    D3(D3Parameters),
}

/// Geometry-independent GFN2-xTB method configuration.
pub struct Gfn2 {
    dispersion: Gfn2Dispersion,
    max_iterations: Option<usize>,
    mixer_damping: Option<Real>,
    spin_polarized: bool,
    solvation: Option<SolvationInput>,
}

impl Default for Gfn2 {
    fn default() -> Self {
        Self {
            dispersion: Gfn2Dispersion::NativeD4,
            max_iterations: None,
            mixer_damping: None,
            spin_polarized: false,
            solvation: None,
        }
    }
}

impl Gfn2 {
    /// Select an independent D3 model.
    pub fn with_d3(mut self, parameters: D3Parameters) -> Self {
        self.dispersion = Gfn2Dispersion::D3(parameters);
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

    /// Enable the upstream spin-polarization interaction.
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
    pub fn prepare(self, structure: Structure) -> Result<Gfn2Calculation> {
        let system = self.prepare_system(structure)?;
        Ok(Gfn2Calculation::from_system(self, system))
    }

    pub(super) fn prepare_system(&self, structure: Structure) -> Result<Gfn2System> {
        let mut system = match &self.dispersion {
            Gfn2Dispersion::NativeD4 => Gfn2System::new(&structure)?,
            Gfn2Dispersion::D3(parameters) => Gfn2System::with_d3(&structure, parameters.clone())?,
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

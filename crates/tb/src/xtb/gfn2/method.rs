//! Geometry-independent GFN2-xTB configuration.
//!
//! Numerical convergence controls belong to [`crate::xtb::ScfOptions`].
//! Preparing a method transfers its configuration and structure into a session;
//! cloning a configuration never clones prepared integrals or electronic state.

#![deny(missing_docs)]

use mctc::io::Structure;

use super::calculation::Gfn2Calculation;
use super::system::Gfn2System;
use crate::error::Result;
use crate::solvation::SolvationInput;
use dispersion::d3::D3Parameters;

/// Dispersion contribution selected before preparing GFN2-xTB.
#[derive(Debug, Clone)]
pub enum Gfn2Dispersion {
    /// No empirical dispersion correction.
    None,
    /// Native self-consistent D4 pair energy and charge-independent ATM term.
    NativeD4,
    /// Charge-independent D3 pair/ATM correction with explicit damping parameters.
    D3(D3Parameters),
}

/// GFN2-xTB method configuration, independent of any geometry or electronic state.
///
/// The default retains native D4. Use [`Self::prepare`] to create an independent
/// calculation session. All coordinates supplied to preparation are in Bohr;
/// per-operation SCF settings are supplied to the session's energy or gradient call.
#[derive(Debug, Clone)]
pub struct Gfn2 {
    dispersion: Gfn2Dispersion,
    spin_polarized: bool,
    solvation: Option<SolvationInput>,
}

impl Default for Gfn2 {
    fn default() -> Self {
        Self {
            dispersion: Gfn2Dispersion::NativeD4,
            spin_polarized: false,
            solvation: None,
        }
    }
}

impl Gfn2 {
    /// Disable the empirical dispersion correction explicitly.
    pub fn without_dispersion(mut self) -> Self {
        self.dispersion = Gfn2Dispersion::None;
        self
    }

    /// Replace native D4 with the specified charge-independent D3 correction.
    ///
    /// This selects an explicit method ablation. D3 does not contribute a
    /// charge-dependent SCF potential, including for charged structures.
    pub fn with_d3(mut self, parameters: D3Parameters) -> Self {
        self.dispersion = Gfn2Dispersion::D3(parameters);
        self
    }

    /// Enable the parameterized shell-spin polarization interaction.
    ///
    /// Electron number and requested unpaired count are taken from the structure.
    pub fn with_spin_polarization(mut self) -> Self {
        self.spin_polarized = true;
        self
    }

    /// Retain a solvation model for initial preparation and later geometry updates.
    ///
    /// Solvent, kernel and reference-state choices are validated during preparation.
    pub fn with_solvation(mut self, solvation: SolvationInput) -> Self {
        self.solvation = Some(solvation);
        self
    }

    /// Consume this configuration and a Bohr-coordinate structure to prepare a session.
    ///
    /// Preparation constructs method data without running SCF. The returned session
    /// initially has no electronic state. Invalid structures, unsupported elements
    /// and incompatible solvation inputs return an error without yielding a session.
    pub fn prepare(self, structure: Structure) -> Result<Gfn2Calculation> {
        let system = self.prepare_system(structure)?;
        Ok(Gfn2Calculation::from_system(self, system))
    }

    pub(super) fn prepare_system(&self, structure: Structure) -> Result<Gfn2System> {
        let mut system = match &self.dispersion {
            Gfn2Dispersion::None => Gfn2System::without_dispersion(&structure)?,
            Gfn2Dispersion::NativeD4 => Gfn2System::new(&structure)?,
            Gfn2Dispersion::D3(parameters) => Gfn2System::with_d3(&structure, parameters.clone())?,
        };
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

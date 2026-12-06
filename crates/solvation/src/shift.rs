//! Solvent and standard-state reference free-energy shift.
//!
//! Geometry-independent constant offset (zero nuclear gradient and Hessian at
//! fixed temperature and solution state). Matches `tblite/src/tblite/solvation/shift.f90`.

use crate::parameters::{lookup_shift_parameters, ParameterFlavor, ParameterSet};
use crate::{SolvationError, SolvationResult};
use serde::{Deserialize, Serialize};

const KB_AU_PER_K: f64 = 3.166_811_563_455_557e-6;
const MOLAR_GAS_CONSTANT: f64 = 8.314_462_618_153_24;
const REF_DENSITY: f64 = 1.0e-3;
const REF_PRESSURE: f64 = 1.0e2;
const REF_MOLECULAR_MASS: f64 = 1.0;
pub const AMBIENT_TEMPERATURE_K: f64 = 298.15;

/// Reference solution state convention for solvation free energies.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SolutionState {
    /// 1 M gas to 1 M solution (`Delta G_solv`, zero state shift).
    #[default]
    GSolv = 1,
    /// 1 bar ideal gas to 1 mol/L solution (`+RT ln(V_ideal * T / T_0)`).
    Bar1Mol = 2,
    /// 1 bar ideal gas to pure-solvent mole-fraction reference state.
    Reference = 3,
}

impl SolutionState {
    pub const fn code(self) -> u8 {
        self as u8
    }

    pub fn from_code(code: u8) -> SolvationResult<Self> {
        match code {
            1 => Ok(Self::GSolv),
            2 => Ok(Self::Bar1Mol),
            3 => Ok(Self::Reference),
            _ => Err(SolvationError::InvalidInput(format!(
                "unsupported solution state code {code}; expected 1 (GSolv), 2 (Bar1Mol), or 3 (Reference)"
            ))),
        }
    }
}

/// Configuration for the reference-state / fitted solvent free-energy shift.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShiftSettings {
    #[serde(default)]
    pub state: SolutionState,
    /// Empirical solvent free-energy offset `G_shift` in hartree.
    #[serde(default)]
    pub gshift_hartree: f64,
    /// Solvent molar mass in g/mol (used by [`SolutionState::Reference`]).
    pub molar_mass: f64,
    /// Solvent density in g/cm³ (used by [`SolutionState::Reference`]).
    pub density: f64,
    /// Temperature in kelvin (default `298.15`).
    #[serde(default = "default_temperature")]
    pub temperature_kelvin: f64,
}

fn default_temperature() -> f64 {
    AMBIENT_TEMPERATURE_K
}

impl ShiftSettings {
    /// Pure standard-state conversion shift with zero empirical `gshift_hartree`.
    pub fn state_only(state: SolutionState, temperature_kelvin: f64) -> SolvationResult<Self> {
        let settings = Self {
            state,
            gshift_hartree: 0.0,
            molar_mass: 1.0,
            density: 1.0,
            temperature_kelvin,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Load bundled static shift parameters (`molar_mass`, `density`, `gshift_hartree`)
    /// for a named solvent.
    pub fn from_solvent(
        solvent: &str,
        flavor: ParameterFlavor,
        set: ParameterSet,
    ) -> SolvationResult<Self> {
        let rec = lookup_shift_parameters(solvent, flavor, set)?;
        let settings = Self {
            state: SolutionState::GSolv,
            gshift_hartree: rec.gshift_hartree,
            molar_mass: rec.molar_mass,
            density: rec.density,
            temperature_kelvin: AMBIENT_TEMPERATURE_K,
        };
        settings.validate()?;
        Ok(settings)
    }

    pub fn with_state(mut self, state: SolutionState) -> Self {
        self.state = state;
        self
    }

    pub fn with_temperature_kelvin(mut self, temperature_kelvin: f64) -> SolvationResult<Self> {
        self.temperature_kelvin = temperature_kelvin;
        self.validate()?;
        Ok(self)
    }

    pub fn with_gshift_hartree(mut self, gshift_hartree: f64) -> SolvationResult<Self> {
        self.gshift_hartree = gshift_hartree;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> SolvationResult<()> {
        if !self.gshift_hartree.is_finite()
            || !self.temperature_kelvin.is_finite()
            || self.temperature_kelvin <= 0.0
        {
            return Err(SolvationError::InvalidInput(
                "shift gshift must be finite and temperature must be finite and positive".into(),
            ));
        }
        if matches!(self.state, SolutionState::Reference)
            && (!self.molar_mass.is_finite()
                || self.molar_mass <= 0.0
                || !self.density.is_finite()
                || self.density <= 0.0)
        {
            return Err(SolvationError::InvalidInput(
                "SolutionState::Reference requires positive finite molar mass and density".into(),
            ));
        }
        Ok(())
    }

    /// Standard-state contribution in hartree (`0.0` for [`SolutionState::GSolv`]).
    pub fn state_shift(&self) -> f64 {
        let ideal_gas_molar_volume = MOLAR_GAS_CONSTANT * AMBIENT_TEMPERATURE_K / REF_PRESSURE;
        match self.state {
            SolutionState::GSolv => 0.0,
            SolutionState::Bar1Mol => {
                self.temperature_kelvin
                    * KB_AU_PER_K
                    * (ideal_gas_molar_volume * self.temperature_kelvin / AMBIENT_TEMPERATURE_K)
                        .ln()
            }
            SolutionState::Reference => {
                self.temperature_kelvin
                    * KB_AU_PER_K
                    * ((ideal_gas_molar_volume * self.temperature_kelvin / AMBIENT_TEMPERATURE_K)
                        .ln()
                        + (self.density / REF_DENSITY * REF_MOLECULAR_MASS / self.molar_mass).ln())
            }
        }
    }

    /// Total free-energy shift `gshift_hartree + state_shift()` in hartree.
    pub fn total_shift(&self) -> f64 {
        self.gshift_hartree + self.state_shift()
    }
}

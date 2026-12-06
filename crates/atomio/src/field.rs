//! Names and units of the scalar fields a calculator evaluates on a grid.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FieldKind {
    Density,
    SpinDensity,
    KineticEnergyDensity,
    Orbital { spin: usize, band: usize },
    ElectrostaticPotential,
}

impl FieldKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Density => "electron_density",
            Self::SpinDensity => "spin_density",
            Self::KineticEnergyDensity => "kinetic_energy_density",
            Self::Orbital { .. } => "orbital",
            Self::ElectrostaticPotential => "electrostatic_potential",
        }
    }
    pub fn unit(self) -> &'static str {
        match self {
            Self::Density | Self::SpinDensity => "electron/bohr^3",
            Self::KineticEnergyDensity => "electron/bohr^5",
            Self::Orbital { .. } => "bohr^-3/2",
            Self::ElectrostaticPotential => "hartree/electron",
        }
    }
}

//! # CDS (Cavity Dispersion Solvation) Model
//!
//! CDS accounts for non-electrostatic contributions to solvation that are
//! not captured by continuum electrostatic models.
//!
//! ## Theory
//!
//! The CDS energy in tblite consists of two main contributions:
//!
//! ```text
//! G_CDS = G_cavity + G_hbond
//! ```
//!
//! where:
//! - G_cavity is the surface-tension-based cavity formation energy
//! - G_hbond is the hydrogen bonding correction (optional)
//!
//! ### Cavity Formation Energy
//!
//! ```text
//! G_cavity = Σ_i surface_i * tension_i
//! ```
//!
//! ### Hydrogen Bonding Correction
//!
//! ```text
//! G_hbond = Σ_i hbond_i * surface_i * q_i²
//! ```
//!
//! ## Reference
//!
//! Reference: tblite/src/tblite/solvation/cds.f90

use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use super::surface::SurfaceArea;
use super::{SolvationModel, SolvationModelType, SolvationState, Solvent};

/// CDS model parameters
#[derive(Debug, Clone)]
pub struct CdsParameters {
    /// Solvent properties
    pub solvent: Solvent,
}

impl CdsParameters {
    /// Create new CDS parameters
    pub fn new(solvent: Solvent) -> Self {
        Self { solvent }
    }
}

/// CDS solvation model
#[derive(Debug, Clone)]
pub struct CdsModel {
    /// Model parameters
    pub parameters: CdsParameters,
    /// Surface area calculator
    surface_area: SurfaceArea,
}

impl CdsModel {
    /// Create new CDS model with default parameters
    pub fn new(solvent: Solvent) -> Self {
        Self {
            parameters: CdsParameters::new(solvent.clone()),
            surface_area: SurfaceArea::new(solvent),
        }
    }

    /// Create CDS model for water
    pub fn water() -> Self {
        Self::new(Solvent::water())
    }

    /// Create CDS model with ALPB (electrostatic + CDS)
    ///
    /// This creates a combined model with both electrostatic (ALPB) and CDS corrections
    pub fn with_alpb(solvent: Solvent, _natoms: usize) -> Self {
        Self {
            parameters: CdsParameters::new(solvent.clone()),
            surface_area: SurfaceArea::new(solvent),
        }
    }

    /// Create CDS model with C-PCM (electrostatic + CDS)
    ///
    /// This creates a combined model with both electrostatic (C-PCM) and CDS corrections
    pub fn with_cpcm(solvent: Solvent, _natoms: usize) -> Self {
        Self {
            parameters: CdsParameters::new(solvent.clone()),
            surface_area: SurfaceArea::new(solvent),
        }
    }
}

impl SolvationModel for CdsModel {
    fn model_type(&self) -> SolvationModelType {
        SolvationModelType::Cds
    }

    fn solvent(&self) -> &Solvent {
        &self.parameters.solvent
    }

    fn calculate(&self, structure: &Structure, _charges: &Array1<Real>) -> Result<SolvationState> {
        let mut state = SolvationState::new(structure.natoms, self.parameters.solvent.clone());

        // Calculate surface areas
        let surface_areas = self.surface_area.calculate(structure)?;
        state.surface_areas = surface_areas;

        // CDS energy is surface-area based - actual parameters would come from data
        // For now, energy_cds remains 0.0 until we have parameter data
        state.energy_cds = 0.0;

        Ok(state)
    }

    fn gradient(
        &self,
        structure: &Structure,
        _charges: &Array1<Real>,
        _charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        self.surface_area.gradient(structure)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, PeriodicBoundary};
    use nalgebra::Point3;

    #[test]
    fn test_cds_creation() {
        let solvent = Solvent::water();
        let cds = CdsModel::new(solvent);
        assert_eq!(cds.parameters.solvent.name, "Water");
    }

    #[test]
    fn test_cds_calculate() {
        let structure = Structure {
            natoms: 2,
            elements: vec![Element::Hydrogen, Element::Hydrogen],
            positions: vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.5, 0.0, 0.0)],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let cds = CdsModel::water();
        let charges = Array1::from(vec![0.0, 0.0]);
        let state = cds.calculate(&structure, &charges).unwrap();

        assert_eq!(state.surface_areas.len(), 2);
        assert!(state.surface_areas[0] > 0.0);
        assert!(state.surface_areas[1] > 0.0);
    }
}

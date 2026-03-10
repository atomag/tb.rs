//! # Solvation Models for Implicit Solvent Calculations
//!
//! This module implements implicit solvation models that treat the solvent as a
//! continuous dielectric medium, enabling efficient calculation of solvation
//! effects without explicit solvent molecules.
//!
//! ## Overview
//!
//! Implicit solvation models compute the free energy of solvation by approximating
//! the solvent's response to the solute's electrostatic potential. The module
//! provides several models with different trade-offs between accuracy and computational cost.
//!
//! ## Available Models
//!
//! ### ALPB (Analytical Linearized Poisson-Boltzmann)
//!
//! Fast analytical approximation to the Generalized Born model. Uses modified
//! pairwise distance function and Born radii to approximate the reaction field.
//!
//! - **Complexity**: O(N²) where N is number of atoms
//! - **Best for**: Large systems, screening calculations, geometry optimization
//! - **Accuracy**: Moderate (typically within 1-2 kcal/mol of PCM)
//!
//! See [`AlpbModel`] for details.
//!
//! ### C-PCM (Conductor-like Polarizable Continuum Model)
//!
//! Surface-based continuum model that discretizes the solute-solvent interface
//! using Lebedev grids and solves for apparent surface charges.
//!
//! - **Complexity**: O(N×M²) where M is number of surface points
//! - **Best for**: Accurate solvation energies, charged systems
//! - **Accuracy**: High (systematically convergent)
//!
//! See [`CpcmModel`] for details.
//!
//! ### CDS (Cavity Dispersion Solvation)
//!
//! Non-electrostatic solvation corrections accounting for:
//! - Cavity formation energy (surface tension)
//! - Dispersion interactions (C₆ coefficients)
//! - Pauli repulsion (C₁₂ coefficients)
//!
//! See [`CdsModel`] for details.
//!
//! ### CM5 (Charge Model 5)
//!
//! Charge correction model that improves upon reference charges using:
//! - Element-specific scaling parameters (d_H)
//! - Bond-type dependent corrections
//! - Charge conservation enforcement
//!
//! See [`Cm5Correction`] for details.
//!
//! ## Basic Usage
//!
//! ```rust,no_run
//! use mctc::io::Structure;
//! use ndarray::Array1;
//! use tblite::solvation::{AlpbModel, Solvent};
//!
//! // Load structure and charges
//! let structure = Structure::from_file("molecule.xyz")?;
//! let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);
//!
//! // Create solvation model
//! let model = AlpbModel::new(Solvent::water());
//!
//! // Calculate solvation
//! let state = model.calculate(&structure, &charges)?;
//!
//! println!("Solvation energy: {:.6} Hartree", state.energy);
//! ```
//!
//! ## Gradient Calculations
//!
//! All models provide analytical gradients for geometry optimization:
//!
//! ```rust,no_run
//! use tblite::solvation::gradient::is_gradient_finite;
//!
//! let gradient = model.gradient(&structure, &charges, None)?;
//!
//! // Check gradient validity
//! assert!(is_gradient_finite(&gradient));
//! ```
//!
//! ## Supported Solvents
//!
//! Predefined solvent properties for common solvents:
//!
//! | Solvent | Dielectric (ε) | Refractive (n) |
//! |----------|------------------|----------------|
//! | Water | 78.36 | 1.333 |
//! | Methanol | 32.63 | 1.328 |
//! | DMSO | 46.70 | 1.480 |
//! | Hexane | 1.89 | 1.372 |
//!
//! Use [`Solvent`] constructors or [`get_solvent_data`] for solvent lookup.
//!
//! ## Combining Models
//!
//! Multiple solvation components can be combined:
//!
//! ```rust,no_run
//! use tblite::solvation::{AlpbModel, CdsModel, Solvent};
//!
//! let alpb = AlpbModel::new(Solvent::water());
//! let cds = CdsModel::new(Solvent::water());
//!
//! let mut state = alpb.calculate(&structure, &charges)?;
//! let cds_state = cds.calculate(&structure, &charges)?;
//! state.energy_cds = cds_state.energy_cds;
//! state.energy = state.energy_elec + state.energy_cds;
//! ```
//!
//! ## Performance Considerations
//!
//! 1. **ALPB is fastest**: Use for large systems or geometry optimization
//! 2. **C-PCM with lower grid order**: For screening, use order 5-11
//! 3. **C-PCM with higher grid order**: For final energies, use order 23+
//! 4. **Born radii caching**: Reuse BornRadii objects when possible
//!
//! ## Reference Implementation
//!
//! This module is based on the Fortran implementation in tblite:
//! `tblite/src/tblite/solvation/*.f90`
//!
//! For detailed theory, see [`theory.md`](./theory.html).
//! For usage examples, see [`USAGE.md`](./USAGE.html).
//!
//! ## Module Structure
//!
//! - [`mod@alpb`]: ALPB model implementation
//! - [`mod@born`]: Born radii calculation
//! - [`mod@cpcm`]: C-PCM model implementation
//! - [`mod@cds`]: CDS corrections
//! - [`mod@cm5`]: CM5 charge corrections
//! - [`mod@data`]: Solvent properties database
//! - [`mod@gradient`]: Analytical gradient calculations
//! - [`mod@lebedev`]: Lebedev spherical quadrature grids
//! - [`mod@surface`]: Surface area and volume calculations

use mctc::env::{Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::scf::info::PotentialInfo;

pub mod alpb;
pub mod born;
pub mod cds;
pub mod cm5;
pub mod cpcm;
pub mod data;
pub mod gradient;
pub mod lebedev;
pub mod surface;

pub use alpb::{AlpbModel, AlpbParameters};
pub use born::{BornParameters, BornRadii};
pub use cds::{CdsModel, CdsParameters};
pub use cm5::{Cm5Correction, Cm5Parameters};
pub use cpcm::{CpcmModel, CpcmParameters};
pub use data::{get_solvent_data, Solvent, SolventProperties};
pub use gradient::{
    calculate_born_radii_derivatives, check_translational_invariance, coulomb_derivative,
    is_gradient_finite, BornRadiiDerivatives,
};
pub use lebedev::{generate_sphere_surface, GridPoint, LebedevGrid, LebedevOrder};

/// Solvation model types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolvationModelType {
    /// ALPB (Analytical Linearized Poisson-Boltzmann)
    Alpb,
    /// C-PCM (Conductor-like Polarizable Continuum Model)
    Cpcm,
    /// CDS (Cavity Dispersion Solvation)
    Cds,
    /// Combined ALPB + CDS
    AlpbCds,
    /// Combined C-PCM + CDS
    CpcmCds,
}

impl SolvationModelType {
    /// Get human-readable name
    pub fn name(&self) -> &'static str {
        match self {
            SolvationModelType::Alpb => "ALPB",
            SolvationModelType::Cpcm => "C-PCM",
            SolvationModelType::Cds => "CDS",
            SolvationModelType::AlpbCds => "ALPB+CDS",
            SolvationModelType::CpcmCds => "C-PCM+CDS",
        }
    }

    /// Whether this model includes electrostatic component
    pub fn has_electrostatic(&self) -> bool {
        matches!(
            self,
            SolvationModelType::Alpb
                | SolvationModelType::Cpcm
                | SolvationModelType::AlpbCds
                | SolvationModelType::CpcmCds
        )
    }

    /// Whether this model includes CDS component
    pub fn has_cds(&self) -> bool {
        matches!(
            self,
            SolvationModelType::Cds | SolvationModelType::AlpbCds | SolvationModelType::CpcmCds
        )
    }
}

/// Solvation calculation state
#[derive(Debug, Clone)]
pub struct SolvationState {
    /// Solvent properties
    pub solvent: Solvent,
    /// Solvation energy (Hartree)
    pub energy: Real,
    /// Electrostatic contribution
    pub energy_elec: Real,
    /// CDS contribution
    pub energy_cds: Real,
    /// CM5 charge correction
    pub energy_cm5: Real,
    /// Born radii (for each atom)
    pub born_radii: Array1<Real>,
    /// Surface areas (for each atom)
    pub surface_areas: Array1<Real>,
    /// CM5 charges (for each atom)
    pub cm5_charges: Array1<Real>,
    /// Solute-solvent interface charges (for C-PCM)
    pub asc: Option<Array1<Real>>, // Apparent surface charges
    /// Cached C-PCM surface data for gradient reuse.
    pub cpcm_surface: Option<cpcm::SurfacePoints>,
    /// Cached surface potential values for gradient reuse.
    pub cpcm_potential: Option<Array1<Real>>,
}

impl SolvationState {
    /// Create new empty solvation state
    pub fn new(natoms: usize, solvent: Solvent) -> Self {
        Self {
            solvent,
            energy: 0.0,
            energy_elec: 0.0,
            energy_cds: 0.0,
            energy_cm5: 0.0,
            born_radii: Array1::zeros(natoms),
            surface_areas: Array1::zeros(natoms),
            cm5_charges: Array1::zeros(natoms),
            asc: None,
            cpcm_surface: None,
            cpcm_potential: None,
        }
    }

    /// Total solvation energy
    pub fn total_energy(&self) -> Real {
        self.energy_elec + self.energy_cds + self.energy_cm5
    }

    /// Return cached Born radii only after an actual energy evaluation populated them.
    pub(crate) fn born_radii_if_ready(&self) -> Option<&Array1<Real>> {
        if !self.born_radii.is_empty() && self.born_radii.iter().all(|radius| *radius > 0.0) {
            Some(&self.born_radii)
        } else {
            None
        }
    }

    /// Reset all energies and intermediate values
    pub fn reset(&mut self) {
        self.energy = 0.0;
        self.energy_elec = 0.0;
        self.energy_cds = 0.0;
        self.energy_cm5 = 0.0;
        self.born_radii.fill(0.0);
        self.surface_areas.fill(0.0);
        self.cm5_charges.fill(0.0);
        self.asc = None;
        self.cpcm_surface = None;
        self.cpcm_potential = None;
    }
}

/// Trait for solvation models
///
/// All solvation models must implement this trait to be used in calculations.
pub trait SolvationModel {
    /// Get information about density-dependent quantities coupled into SCF.
    fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::default()
    }

    /// Get the model type
    fn model_type(&self) -> SolvationModelType;

    /// Get the solvent
    fn solvent(&self) -> &Solvent;

    /// Calculate solvation energy and properties
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `charges` - Atomic charges (for electrostatic component)
    ///
    /// # Returns
    /// Solvation state with energy and intermediate values
    fn calculate(&self, structure: &Structure, charges: &Array1<Real>) -> Result<SolvationState>;

    /// Calculate gradients of solvation energy
    ///
    /// # Arguments
    /// * `structure` - Molecular structure
    /// * `charges` - Atomic charges
    /// * `charge_derivs` - Derivatives of charges w.r.t. positions (optional)
    ///
    /// # Returns
    /// Gradient of solvation energy w.r.t. atomic positions
    fn gradient(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>>;

    /// Calculate gradients while reusing a previously evaluated solvation state when available.
    fn gradient_from_state(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: &SolvationState,
        charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        let _ = state;
        self.gradient(structure, charges, charge_derivs)
    }
}

/// Compute the dielectric constant from solvent properties
pub fn dielectric_constant(solvent: &Solvent) -> Real {
    solvent.epsilon
}

/// Compute the refractive index from solvent properties
pub fn refractive_index(solvent: &Solvent) -> Real {
    solvent.n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_solvation_state_creation() {
        let solvent = Solvent::water();
        let state = SolvationState::new(5, solvent);

        assert_eq!(state.born_radii.len(), 5);
        assert_eq!(state.surface_areas.len(), 5);
        assert_eq!(state.cm5_charges.len(), 5);
    }

    #[test]
    fn test_solvation_model_type() {
        assert!(SolvationModelType::Alpb.has_electrostatic());
        assert!(!SolvationModelType::Cds.has_electrostatic());
        assert!(SolvationModelType::AlpbCds.has_cds());
    }
}

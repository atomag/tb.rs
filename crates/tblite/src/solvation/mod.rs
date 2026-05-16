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
//! use mctc::io::{Element, Structure};
//! use nalgebra::Point3;
//! use ndarray::Array1;
//! use tblite::solvation::{AlpbModel, SolvationModel, Solvent};
//!
//! # fn demo() -> Result<(), Box<dyn std::error::Error>> {
//!
//! // Load structure and charges
//! let structure = Structure::new(
//!     vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
//!     vec![
//!         Point3::new(0.0, 0.0, 0.0),
//!         Point3::new(1.8, 0.0, 0.0),
//!         Point3::new(-0.9, 1.56, 0.0),
//!     ],
//! )?;
//! let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);
//!
//! // Create solvation model
//! let model = AlpbModel::new(Solvent::water());
//!
//! // Calculate solvation
//! let state = model.calculate(&structure, &charges)?;
//!
//! println!("Solvation energy: {:.6} Hartree", state.energy);
//! # Ok(()) }
//! ```
//!
//! ## Gradient Calculations
//!
//! All models provide analytical gradients for geometry optimization:
//!
//! ```rust,no_run
//! use mctc::io::{Element, Structure};
//! use nalgebra::Point3;
//! use ndarray::Array1;
//! use tblite::solvation::gradient::is_gradient_finite;
//! use tblite::solvation::{AlpbModel, SolvationModel, Solvent};
//!
//! # fn demo() -> Result<(), Box<dyn std::error::Error>> {
//!
//! let structure = Structure::new(
//!     vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
//!     vec![
//!         Point3::new(0.0, 0.0, 0.0),
//!         Point3::new(1.8, 0.0, 0.0),
//!         Point3::new(-0.9, 1.56, 0.0),
//!     ],
//! )?;
//! let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);
//! let model = AlpbModel::new(Solvent::water());
//!
//! let gradient = model.gradient(&structure, &charges, None)?;
//!
//! // Check gradient validity
//! assert!(is_gradient_finite(&gradient));
//! # Ok(()) }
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
//! use mctc::io::{Element, Structure};
//! use nalgebra::Point3;
//! use ndarray::Array1;
//! use tblite::solvation::{AlpbModel, CdsModel, SolvationModel, Solvent};
//!
//! # fn demo() -> Result<(), Box<dyn std::error::Error>> {
//!
//! let alpb = AlpbModel::new(Solvent::water());
//! let cds = CdsModel::new(Solvent::water());
//! let structure = Structure::new(
//!     vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
//!     vec![
//!         Point3::new(0.0, 0.0, 0.0),
//!         Point3::new(1.8, 0.0, 0.0),
//!         Point3::new(-0.9, 1.56, 0.0),
//!     ],
//! )?;
//! let charges = Array1::from_vec(vec![-0.8, 0.4, 0.4]);
//!
//! let mut state = alpb.calculate(&structure, &charges)?;
//! let cds_state = cds.calculate(&structure, &charges)?;
//! state.energy_cds = cds_state.energy_cds;
//! state.energy = state.energy_elec + state.energy_cds;
//! # Ok(()) }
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
pub mod cpcm_dd;
pub mod data;
pub mod gradient;
pub mod input;
pub mod lebedev;
pub mod shift;
pub mod surface;
pub mod r#type;

pub use alpb::{new_alpb, AlpbInput, AlpbModel, AlpbParameters};
pub use born::{BornParameters, BornRadii};
pub use cds::{new_cds, CdsInput, CdsModel, CdsParameters};
pub use cm5::{Cm5Correction, Cm5Parameters};
pub use cpcm::{new_cpcm, CpcmInput, CpcmModel, CpcmParameters, CpcmRuntimeCache};
pub use cpcm_dd::{
    new_domain_decomposition, AdjointSolveResult, DirectCosmoState, DirectSolveResult,
    DomainDecomposition, DomainDecompositionInput, JacobiDiisResult,
};
pub use data::{
    get_solvent_data, get_vdw_rad_bondi, get_vdw_rad_cosmo, get_vdw_rad_d3, Solvent,
    SolventProperties,
};
pub use gradient::{
    calculate_born_radii_derivatives, check_translational_invariance, coulomb_derivative,
    is_gradient_finite, BornRadiiDerivatives,
};
pub use input::{ElectrostaticFlavor, ElectrostaticInput, MethodFamily, SolvationInput};
pub use lebedev::{generate_sphere_surface, GridPoint, LebedevGrid, LebedevOrder};
pub use r#type::SolvationType;
pub use shift::{ShiftInput, ShiftModel, ShiftParameters, SolutionState};

/// Solvation model types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolvationModelType {
    /// ALPB (Analytical Linearized Poisson-Boltzmann)
    Alpb,
    /// C-PCM (Conductor-like Polarizable Continuum Model)
    Cpcm,
    /// GBSA (Generalized Born surface area without ALPB shape correction)
    Gbsa,
    /// CDS (Cavity Dispersion Solvation)
    Cds,
    /// Solvent/state free-energy shift
    Shift,
    /// Combined ALPB + CDS
    AlpbCds,
    /// Combined GBSA + CDS
    GbsaCds,
    /// Combined C-PCM + CDS
    CpcmCds,
}

impl SolvationModelType {
    /// Get human-readable name
    pub fn name(&self) -> &'static str {
        match self {
            SolvationModelType::Alpb => "ALPB",
            SolvationModelType::Cpcm => "C-PCM",
            SolvationModelType::Gbsa => "GBSA",
            SolvationModelType::Cds => "CDS",
            SolvationModelType::Shift => "Shift",
            SolvationModelType::AlpbCds => "ALPB+CDS",
            SolvationModelType::GbsaCds => "GBSA+CDS",
            SolvationModelType::CpcmCds => "C-PCM+CDS",
        }
    }

    /// Whether this model includes electrostatic component
    pub fn has_electrostatic(&self) -> bool {
        matches!(
            self,
            SolvationModelType::Alpb
                | SolvationModelType::Cpcm
                | SolvationModelType::Gbsa
                | SolvationModelType::AlpbCds
                | SolvationModelType::GbsaCds
                | SolvationModelType::CpcmCds
        )
    }

    /// Whether this model includes CDS component
    pub fn has_cds(&self) -> bool {
        matches!(
            self,
            SolvationModelType::Cds
                | SolvationModelType::AlpbCds
                | SolvationModelType::GbsaCds
                | SolvationModelType::CpcmCds
        )
    }

    /// Whether this model includes solvent/state shift contribution.
    pub fn has_shift(&self) -> bool {
        matches!(self, SolvationModelType::Shift)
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
    /// Solvent/state free-energy shift contribution
    pub energy_shift: Real,
    /// Born radii (for each atom)
    pub born_radii: Array1<Real>,
    /// Surface areas (for each atom)
    pub surface_areas: Array1<Real>,
    /// CM5 charges (for each atom)
    pub cm5_charges: Array1<Real>,
    /// Cached ALPB/GB runtime data for potential and gradient reuse.
    pub alpb_cache: Option<alpb::AlpbRuntimeCache>,
    /// Cached ddCOSMO runtime data for C-PCM potential and gradient reuse.
    pub cpcm_cache: Option<cpcm::CpcmRuntimeCache>,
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
            energy_shift: 0.0,
            born_radii: Array1::zeros(natoms),
            surface_areas: Array1::zeros(natoms),
            cm5_charges: Array1::zeros(natoms),
            alpb_cache: None,
            cpcm_cache: None,
        }
    }

    /// Total solvation energy
    pub fn total_energy(&self) -> Real {
        self.energy_elec + self.energy_cds + self.energy_cm5 + self.energy_shift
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
        self.energy_shift = 0.0;
        self.born_radii.fill(0.0);
        self.surface_areas.fill(0.0);
        self.cm5_charges.fill(0.0);
        self.alpb_cache = None;
        self.cpcm_cache = None;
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

    /// Calculate an atom-resolved charge potential contribution for SCF coupling when supported.
    fn atom_potential(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: Option<&SolvationState>,
    ) -> Result<Option<Array1<Real>>> {
        let _ = structure;
        let _ = charges;
        let _ = state;
        Ok(None)
    }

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

/// Composite solvation model that adds electrostatic and non-electrostatic parts.
pub struct CombinedSolvationModel {
    model_type: SolvationModelType,
    electrostatic: Box<dyn SolvationModel>,
    correction: Box<dyn SolvationModel>,
}

impl CombinedSolvationModel {
    pub fn new(
        model_type: SolvationModelType,
        electrostatic: Box<dyn SolvationModel>,
        correction: Box<dyn SolvationModel>,
    ) -> Self {
        Self {
            model_type,
            electrostatic,
            correction,
        }
    }
}

impl SolvationModel for CombinedSolvationModel {
    fn variable_info(&self) -> PotentialInfo {
        self.electrostatic
            .variable_info()
            .max(self.correction.variable_info())
    }

    fn model_type(&self) -> SolvationModelType {
        self.model_type
    }

    fn solvent(&self) -> &Solvent {
        self.electrostatic.solvent()
    }

    fn calculate(&self, structure: &Structure, charges: &Array1<Real>) -> Result<SolvationState> {
        let mut primary = self.electrostatic.calculate(structure, charges)?;
        let secondary = self.correction.calculate(structure, charges)?;

        primary.energy_cds += secondary.energy_cds;
        primary.energy_cm5 += secondary.energy_cm5;
        primary.energy_shift += secondary.energy_shift;
        primary.energy =
            primary.energy_elec + primary.energy_cds + primary.energy_cm5 + primary.energy_shift;

        if secondary.surface_areas.iter().any(|value| *value > 0.0) {
            primary.surface_areas = secondary.surface_areas.clone();
        }
        if primary.born_radii_if_ready().is_none() && secondary.born_radii_if_ready().is_some() {
            primary.born_radii = secondary.born_radii.clone();
        }
        if primary.alpb_cache.is_none() && secondary.alpb_cache.is_some() {
            primary.alpb_cache = secondary.alpb_cache.clone();
        }
        if primary.cpcm_cache.is_none() && secondary.cpcm_cache.is_some() {
            primary.cpcm_cache = secondary.cpcm_cache.clone();
        }

        Ok(primary)
    }

    fn atom_potential(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: Option<&SolvationState>,
    ) -> Result<Option<Array1<Real>>> {
        let mut combined: Option<Array1<Real>> = None;
        for contribution in [
            self.electrostatic
                .atom_potential(structure, charges, state)?,
            self.correction.atom_potential(structure, charges, state)?,
        ] {
            if let Some(values) = contribution {
                if let Some(existing) = combined.as_mut() {
                    *existing += &values;
                } else {
                    combined = Some(values);
                }
            }
        }
        Ok(combined)
    }

    fn gradient(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        let primary = self
            .electrostatic
            .gradient(structure, charges, charge_derivs)?;
        let secondary = self
            .correction
            .gradient(structure, charges, charge_derivs)?;
        Ok(primary + secondary)
    }

    fn gradient_from_state(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: &SolvationState,
        charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        let primary =
            self.electrostatic
                .gradient_from_state(structure, charges, state, charge_derivs)?;
        let secondary = self
            .correction
            .gradient(structure, charges, charge_derivs)?;
        Ok(primary + secondary)
    }
}

/// Canonical composite solvation stack matching the upstream assembled model graph.
pub struct SolvationStack {
    model_type: SolvationModelType,
    electrostatic: Option<Box<dyn SolvationModel>>,
    cds: Option<Box<dyn SolvationModel>>,
    shift: Option<Box<dyn SolvationModel>>,
    include_cm5: bool,
}

impl SolvationStack {
    pub fn new() -> Self {
        Self {
            model_type: SolvationModelType::Shift,
            electrostatic: None,
            cds: None,
            shift: None,
            include_cm5: false,
        }
    }

    pub fn with_electrostatic(mut self, electrostatic: Box<dyn SolvationModel>) -> Self {
        self.electrostatic = Some(electrostatic);
        self.model_type = self.infer_model_type();
        self
    }

    pub fn with_cds(mut self, cds: Box<dyn SolvationModel>) -> Self {
        self.cds = Some(cds);
        self.model_type = self.infer_model_type();
        self
    }

    pub fn with_shift(mut self, shift: Box<dyn SolvationModel>) -> Self {
        self.shift = Some(shift);
        self.model_type = self.infer_model_type();
        self
    }

    pub fn with_cm5(mut self, enabled: bool) -> Self {
        self.include_cm5 = enabled;
        self
    }

    fn infer_model_type(&self) -> SolvationModelType {
        match (
            self.electrostatic.as_ref().map(|model| model.model_type()),
            self.cds.is_some(),
            self.shift.is_some(),
        ) {
            (Some(SolvationModelType::Gbsa), true, _) => SolvationModelType::GbsaCds,
            (Some(SolvationModelType::Alpb), true, _) => SolvationModelType::AlpbCds,
            (Some(SolvationModelType::Cpcm), true, _) => SolvationModelType::CpcmCds,
            (Some(model_type), false, _) => model_type,
            (None, true, _) => SolvationModelType::Cds,
            (None, false, true) => SolvationModelType::Shift,
            _ => SolvationModelType::Shift,
        }
    }

    fn merge_state(target: &mut SolvationState, component: &SolvationState) {
        target.energy_elec += component.energy_elec;
        target.energy_cds += component.energy_cds;
        target.energy_cm5 += component.energy_cm5;
        target.energy_shift += component.energy_shift;
        target.energy = target.total_energy();

        if component
            .surface_areas
            .iter()
            .any(|value| value.abs() > 0.0)
        {
            target.surface_areas = component.surface_areas.clone();
        }
        if target.born_radii_if_ready().is_none() && component.born_radii_if_ready().is_some() {
            target.born_radii = component.born_radii.clone();
        }
        if component.cm5_charges.iter().any(|value| value.abs() > 0.0) {
            target.cm5_charges = component.cm5_charges.clone();
        }
        if target.alpb_cache.is_none() && component.alpb_cache.is_some() {
            target.alpb_cache = component.alpb_cache.clone();
        }
        if target.cpcm_cache.is_none() && component.cpcm_cache.is_some() {
            target.cpcm_cache = component.cpcm_cache.clone();
        }
    }
}

impl SolvationModel for SolvationStack {
    fn variable_info(&self) -> PotentialInfo {
        let mut info = PotentialInfo::default();
        if let Some(ref electrostatic) = self.electrostatic {
            info = info.max(electrostatic.variable_info());
        }
        if let Some(ref cds) = self.cds {
            info = info.max(cds.variable_info());
        }
        if let Some(ref shift) = self.shift {
            info = info.max(shift.variable_info());
        }
        info
    }

    fn model_type(&self) -> SolvationModelType {
        self.model_type
    }

    fn solvent(&self) -> &Solvent {
        if let Some(ref electrostatic) = self.electrostatic {
            electrostatic.solvent()
        } else if let Some(ref cds) = self.cds {
            cds.solvent()
        } else if let Some(ref shift) = self.shift {
            shift.solvent()
        } else {
            panic!("SolvationStack requires at least one component")
        }
    }

    fn calculate(&self, structure: &Structure, charges: &Array1<Real>) -> Result<SolvationState> {
        let mut state = SolvationState::new(structure.natoms, self.solvent().clone());
        if let Some(ref electrostatic) = self.electrostatic {
            let component = electrostatic.calculate(structure, charges)?;
            Self::merge_state(&mut state, &component);
        }
        if let Some(ref cds) = self.cds {
            let component = cds.calculate(structure, charges)?;
            Self::merge_state(&mut state, &component);
        }
        if let Some(ref shift) = self.shift {
            let component = shift.calculate(structure, charges)?;
            Self::merge_state(&mut state, &component);
        }
        if self.include_cm5 {
            let cm5 = Cm5Correction::new(self.solvent().clone(), structure.natoms);
            cm5.calculate(structure, charges, &mut state)?;
        }
        state.energy = state.total_energy();
        Ok(state)
    }

    fn atom_potential(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: Option<&SolvationState>,
    ) -> Result<Option<Array1<Real>>> {
        let mut combined: Option<Array1<Real>> = None;
        for contribution in [
            self.electrostatic
                .as_ref()
                .map(|model| model.atom_potential(structure, charges, state))
                .transpose()?
                .flatten(),
            self.cds
                .as_ref()
                .map(|model| model.atom_potential(structure, charges, state))
                .transpose()?
                .flatten(),
            self.shift
                .as_ref()
                .map(|model| model.atom_potential(structure, charges, state))
                .transpose()?
                .flatten(),
        ] {
            if let Some(values) = contribution {
                if let Some(existing) = combined.as_mut() {
                    *existing += &values;
                } else {
                    combined = Some(values);
                }
            }
        }
        Ok(combined)
    }

    fn gradient(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        let mut gradient = Array2::zeros((structure.natoms, 3));
        if let Some(ref electrostatic) = self.electrostatic {
            gradient += &electrostatic.gradient(structure, charges, charge_derivs)?;
        }
        if let Some(ref cds) = self.cds {
            gradient += &cds.gradient(structure, charges, charge_derivs)?;
        }
        if let Some(ref shift) = self.shift {
            gradient += &shift.gradient(structure, charges, charge_derivs)?;
        }
        Ok(gradient)
    }

    fn gradient_from_state(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        state: &SolvationState,
        charge_derivs: Option<&Array2<Real>>,
    ) -> Result<Array2<Real>> {
        let mut gradient = Array2::zeros((structure.natoms, 3));
        if let Some(ref electrostatic) = self.electrostatic {
            gradient +=
                &electrostatic.gradient_from_state(structure, charges, state, charge_derivs)?;
        }
        if let Some(ref cds) = self.cds {
            gradient += &cds.gradient(structure, charges, charge_derivs)?;
        }
        if let Some(ref shift) = self.shift {
            gradient += &shift.gradient(structure, charges, charge_derivs)?;
        }
        Ok(gradient)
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
    use mctc::io::{Element, PeriodicBoundary, Structure};
    use nalgebra::Point3;

    #[derive(Clone)]
    struct DummyPotentialModel {
        model_type: SolvationModelType,
        solvent: Solvent,
        potential: Option<Array1<Real>>,
    }

    impl DummyPotentialModel {
        fn new(model_type: SolvationModelType, potential: Option<Array1<Real>>) -> Self {
            Self {
                model_type,
                solvent: Solvent::water(),
                potential,
            }
        }
    }

    impl SolvationModel for DummyPotentialModel {
        fn model_type(&self) -> SolvationModelType {
            self.model_type
        }

        fn solvent(&self) -> &Solvent {
            &self.solvent
        }

        fn calculate(
            &self,
            structure: &Structure,
            _charges: &Array1<Real>,
        ) -> Result<SolvationState> {
            Ok(SolvationState::new(structure.natoms, self.solvent.clone()))
        }

        fn atom_potential(
            &self,
            _structure: &Structure,
            _charges: &Array1<Real>,
            _state: Option<&SolvationState>,
        ) -> Result<Option<Array1<Real>>> {
            Ok(self.potential.clone())
        }

        fn gradient(
            &self,
            structure: &Structure,
            _charges: &Array1<Real>,
            _charge_derivs: Option<&Array2<Real>>,
        ) -> Result<Array2<Real>> {
            Ok(Array2::zeros((structure.natoms, 3)))
        }
    }

    fn test_structure() -> Structure {
        Structure {
            natoms: 2,
            elements: vec![Element::Hydrogen, Element::Hydrogen],
            positions: vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 1.0)],
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        }
    }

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
        assert!(SolvationModelType::Shift.has_shift());
    }

    #[test]
    fn test_combined_model_atom_potential_sums_components() {
        let structure = test_structure();
        let charges = Array1::from_vec(vec![0.1, -0.1]);
        let model = CombinedSolvationModel::new(
            SolvationModelType::AlpbCds,
            Box::new(DummyPotentialModel::new(
                SolvationModelType::Alpb,
                Some(Array1::from_vec(vec![1.0, 2.0])),
            )),
            Box::new(DummyPotentialModel::new(
                SolvationModelType::Cds,
                Some(Array1::from_vec(vec![0.5, -0.25])),
            )),
        );

        let potential = model
            .atom_potential(&structure, &charges, None)
            .unwrap()
            .unwrap();
        assert_eq!(potential, Array1::from_vec(vec![1.5, 1.75]));
    }

    #[test]
    fn test_solvation_stack_atom_potential_sums_active_components() {
        let structure = test_structure();
        let charges = Array1::from_vec(vec![0.2, -0.2]);
        let stack = SolvationStack::new()
            .with_electrostatic(Box::new(DummyPotentialModel::new(
                SolvationModelType::Cpcm,
                Some(Array1::from_vec(vec![0.3, 0.4])),
            )))
            .with_cds(Box::new(DummyPotentialModel::new(
                SolvationModelType::Cds,
                Some(Array1::from_vec(vec![0.1, -0.2])),
            )))
            .with_shift(Box::new(DummyPotentialModel::new(
                SolvationModelType::Shift,
                Some(Array1::from_vec(vec![0.05, 0.05])),
            )));

        let potential = stack
            .atom_potential(&structure, &charges, None)
            .unwrap()
            .unwrap();
        assert_eq!(potential, Array1::from_vec(vec![0.45, 0.25]));
    }
}

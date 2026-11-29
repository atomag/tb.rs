//! Closed runtime dispatch for maintained xTB methods.
//!
//! These enums select a concrete method at an application boundary. Inner SCF
//! loops retain the concrete type. Prefer the concrete sessions when method
//! selection is already known; both interfaces have identical ownership rules.

#![deny(missing_docs)]

use crate::basis::BasisSet;
use crate::container::InteractionType;
use crate::disp::DispersionKind;
use crate::electronic::ElectronicState;
use crate::error::Result;
use crate::properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
use crate::xtb::gfn2::{Gfn2, Gfn2Calculation};
use crate::xtb::gxtb::{Gxtb, GxtbCalculation};
use crate::xtb::optimization::{OptimizationResult, OptimizationSettings};
use crate::xtb::session::StateReuse;
use crate::xtb::singlepoint::{ElectronicTemperature, ScfOptions};
use crate::xtb::{AtomicEnergyResult, EnergyResult, GradientResult};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::Array2;

/// Maintained xTB method selected at runtime, with no prepared matrix storage.
#[derive(Debug, Clone)]
pub enum XtbModel {
    /// GFN2-xTB method configuration.
    Gfn2(Gfn2),
    /// g-xTB method configuration.
    Gxtb(Gxtb),
}

impl XtbModel {
    /// Create a default GFN2-xTB configuration.
    pub fn gfn2() -> Self {
        Self::Gfn2(Gfn2::default())
    }

    /// Create a default g-xTB configuration.
    pub fn gxtb() -> Self {
        Self::Gxtb(Gxtb::default())
    }

    /// Prepare the selected method for one structure.
    pub fn prepare(self, structure: Structure) -> Result<XtbCalculation> {
        match self {
            Self::Gfn2(method) => method.prepare(structure).map(XtbCalculation::Gfn2),
            Self::Gxtb(method) => method.prepare(structure).map(XtbCalculation::Gxtb),
        }
    }
}

/// Prepared maintained xTB calculation selected at runtime.
pub enum XtbCalculation {
    /// Prepared GFN2-xTB calculation.
    Gfn2(Gfn2Calculation),
    /// Prepared g-xTB calculation.
    Gxtb(GxtbCalculation),
}

impl XtbCalculation {
    /// Resolve a method-default or explicit electronic temperature as kT in Hartree.
    pub fn temperature(&self, temperature: ElectronicTemperature) -> Result<mctc::env::Real> {
        match self {
            Self::Gfn2(calculation) => calculation.temperature(temperature),
            Self::Gxtb(calculation) => calculation.temperature(temperature),
        }
    }

    /// Evaluate scalar energies in Hartree; inspect the returned convergence report.
    ///
    /// Matrices remain in the selected concrete session. A numerical error may
    /// leave partially updated restart data, which can be cleared with `reset_state`.
    pub fn energy(&mut self, options: &ScfOptions) -> Result<EnergyResult> {
        match self {
            Self::Gfn2(calculation) => calculation.energy(options),
            Self::Gxtb(calculation) => calculation.energy(options),
        }
    }

    /// Return an owned row-major `(natoms, 3)` gradient in Hartree/Bohr.
    ///
    /// The optional `(3, 3)` stress is an unnormalized strain derivative in Hartree.
    pub fn gradient(&mut self, options: &ScfOptions) -> Result<GradientResult> {
        match self {
            Self::Gfn2(calculation) => calculation.gradient(options),
            Self::Gxtb(calculation) => calculation.gradient(options),
        }
    }

    /// Request the analytical Hessian in Hartree/Bohr² and atom-major xyz order.
    pub fn nuclear_hessian(&mut self, options: &ScfOptions) -> Result<Array2<Real>> {
        match self {
            Self::Gfn2(calculation) => calculation.nuclear_hessian(options),
            Self::Gxtb(calculation) => calculation.nuclear_hessian(options),
        }
    }

    /// Evaluate atom-resolved energies.
    pub fn atomic_energies(&mut self, options: &ScfOptions) -> Result<AtomicEnergyResult> {
        match self {
            Self::Gfn2(calculation) => calculation.atomic_energies(options),
            Self::Gxtb(calculation) => calculation.atomic_energies(options),
        }
    }

    /// Compute an optional response or analysis property.
    pub fn property(
        &mut self,
        request: PropertyRequest,
        options: &ScfOptions,
    ) -> Result<PropertyResult> {
        match self {
            Self::Gfn2(calculation) => calculation.property(request, options),
            Self::Gxtb(calculation)
                if matches!(request, PropertyRequest::DipoleDerivatives)
                    && calculation.structure().periodic == mctc::io::PeriodicBoundary::None
                    && calculation.supports_nuclear_hessian(options) =>
            {
                let (_, derivatives) = calculation.nuclear_dipole_derivatives(options)?;
                Ok(PropertyResult::DipoleDerivatives(derivatives))
            }
            Self::Gxtb(calculation) => calculation.property(request, options),
        }
    }

    /// Run a geometry optimization and install its final geometry.
    pub fn optimize(&mut self, settings: &OptimizationSettings) -> Result<OptimizationResult> {
        match self {
            Self::Gfn2(calculation) => calculation.optimize(settings),
            Self::Gxtb(calculation) => calculation.optimize(settings),
        }
    }

    /// Replace Bohr-coordinate geometry transactionally using the selected state policy.
    ///
    /// The concrete session validates topology and state before changing ownership.
    pub fn replace_structure(&mut self, structure: Structure, reuse: StateReuse) -> Result<()> {
        match self {
            Self::Gfn2(calculation) => calculation.replace_structure(structure, reuse),
            Self::Gxtb(calculation) => calculation.replace_structure(structure, reuse),
        }
    }

    /// Return the prepared structure.
    pub fn structure(&self) -> &Structure {
        match self {
            Self::Gfn2(calculation) => calculation.structure(),
            Self::Gxtb(calculation) => calculation.structure(),
        }
    }

    /// Return the prepared AO basis.
    pub fn basis(&self) -> &BasisSet {
        match self {
            Self::Gfn2(calculation) => calculation.basis(),
            Self::Gxtb(calculation) => calculation.basis(),
        }
    }

    /// Borrow or compute the normal-basis AO overlap matrix.
    pub fn overlap(&self) -> Result<std::borrow::Cow<'_, Array2<Real>>> {
        match self {
            Self::Gfn2(calculation) => calculation.overlap(),
            Self::Gxtb(calculation) => calculation.overlap().map(std::borrow::Cow::Borrowed),
        }
    }

    /// Borrow the cached AO overlap matrix when available.
    pub fn overlap_cached(&self) -> Option<&Array2<Real>> {
        match self {
            Self::Gfn2(calculation) => calculation.overlap_cached(),
            Self::Gxtb(calculation) => calculation.overlap_cached(),
        }
    }

    /// Copy reference occupations and total atomic charges from the retained state.
    pub fn atomic_field_data(&self) -> Result<Option<(Vec<Real>, Vec<Real>)>> {
        match self {
            Self::Gfn2(calculation) => calculation.atomic_field_data(),
            Self::Gxtb(calculation) => calculation.atomic_field_data(),
        }
    }

    /// Evaluate the retained electron density (or spin density) at Cartesian points in Bohr.
    pub fn evaluate_density_points(&self, points: &[[Real; 3]], spin: bool) -> Result<Vec<Real>> {
        match self {
            Self::Gfn2(calculation) => calculation.evaluate_density_points(points, spin),
            Self::Gxtb(calculation) => calculation.evaluate_density_points(points, spin),
        }
    }

    /// Evaluate one signed molecular orbital at Cartesian points in Bohr.
    pub fn evaluate_orbital_points(
        &self,
        points: &[[Real; 3]],
        spin: usize,
        band: usize,
    ) -> Result<Vec<Real>> {
        match self {
            Self::Gfn2(calculation) => calculation.evaluate_orbital_points(points, spin, band),
            Self::Gxtb(calculation) => calculation.evaluate_orbital_points(points, spin, band),
        }
    }

    /// Borrow the accepted state, returning any device materialization error.
    pub fn state(&self) -> Result<Option<&ElectronicState>> {
        match self {
            Self::Gfn2(calculation) => Ok(calculation.state()),
            Self::Gxtb(calculation) => calculation.state(),
        }
    }

    /// Compute spin-expectation and broken-symmetry diagnostics ($\langle S^2 \rangle$, ideal $S(S+1)$,
    /// and $\Delta\langle S^2 \rangle$) for the retained electronic state, if present.
    pub fn spin_contamination(&self) -> Result<Option<crate::electronic::SpinContamination>> {
        match self {
            Self::Gfn2(calculation) => calculation.spin_contamination(),
            Self::Gxtb(calculation) => calculation.spin_contamination(),
        }
    }

    /// Flip the local spin polarization on `atoms` in-place in the retained electronic state
    /// to seed a broken-symmetry (BS) SCF calculation.
    pub fn flip_atom_spins(&mut self, atoms: &[usize]) -> Result<()> {
        match self {
            Self::Gfn2(calculation) => calculation.flip_atom_spins(atoms),
            Self::Gxtb(calculation) => calculation.flip_atom_spins(atoms),
        }
    }

    /// Mutably borrow the accepted state, materializing device matrices first.
    pub fn state_mut(&mut self) -> Result<Option<&mut ElectronicState>> {
        match self {
            Self::Gfn2(calculation) => Ok(calculation.state_mut()),
            Self::Gxtb(calculation) => calculation.state_mut(),
        }
    }

    /// Replace the accepted state.
    pub fn replace_state(&mut self, state: ElectronicState) -> Result<()> {
        match self {
            Self::Gfn2(calculation) => calculation.replace_state(state),
            Self::Gxtb(calculation) => calculation.replace_state(state),
        }
    }

    /// Move the accepted state out of the calculation.
    pub fn take_state(&mut self) -> Result<ElectronicState> {
        match self {
            Self::Gfn2(calculation) => calculation.take_state(),
            Self::Gxtb(calculation) => calculation.take_state(),
        }
    }

    /// Drop the accepted state while retaining work storage.
    pub fn reset_state(&mut self) {
        match self {
            Self::Gfn2(calculation) => calculation.reset_state(),
            Self::Gxtb(calculation) => calculation.reset_state(),
        }
    }

    /// Install a prepared interaction.
    pub fn add_interaction(&mut self, interaction: Box<dyn InteractionType>) {
        match self {
            Self::Gfn2(calculation) => calculation.add_interaction(interaction),
            Self::Gxtb(calculation) => calculation.add_interaction(interaction),
        }
    }

    /// Stable method label.
    pub const fn method_name(&self) -> &'static str {
        match self {
            Self::Gfn2(_) => "GFN2-xTB",
            Self::Gxtb(_) => "g-xTB",
        }
    }

    /// Active dispersion family.
    pub fn dispersion_kind(&self) -> DispersionKind {
        match self {
            Self::Gfn2(calculation) => calculation.dispersion_kind(),
            Self::Gxtb(calculation) => calculation.dispersion_kind(),
        }
    }

    /// Active dispersion model label.
    pub fn dispersion_model_name(&self) -> &'static str {
        match self {
            Self::Gfn2(calculation) => calculation.dispersion_model_name(),
            Self::Gxtb(calculation) => calculation.dispersion_model_name(),
        }
    }

    /// Whether a solvation model is installed.
    pub fn has_solvation(&self) -> bool {
        match self {
            Self::Gfn2(calculation) => calculation.has_solvation(),
            Self::Gxtb(calculation) => calculation.has_solvation(),
        }
    }

    /// Whether auxiliary interactions are installed.
    pub fn has_interactions(&self) -> bool {
        match self {
            Self::Gfn2(calculation) => calculation.has_interactions(),
            Self::Gxtb(calculation) => calculation.has_interactions(),
        }
    }

    /// Evaluate the geometry-only and non-self-consistent subtotal.
    pub fn classical_energy(&self) -> Result<Real> {
        match self {
            Self::Gfn2(calculation) => calculation.classical_energy(),
            Self::Gxtb(calculation) => calculation.classical_energy(),
        }
    }

    /// Advertise optional property support.
    pub fn capabilities(&self) -> PropertyCapabilities {
        match self {
            Self::Gfn2(calculation) => calculation.capabilities(),
            Self::Gxtb(calculation) => calculation.capabilities(),
        }
    }
}

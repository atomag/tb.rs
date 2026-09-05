//! Shared data and static contracts for prepared xTB systems.

use std::ops::Deref;
use std::sync::Arc;

use crate::basis::BasisSet;
use crate::classical::halogen::HalogenCorrection;
use crate::container::{InteractionList, InteractionType};
use crate::coulomb::effective::EffectiveCoulomb;
use crate::disp::{DispersionCorrection, DispersionKind};
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::properties::{
    d4_reference_atomic_polarizabilities, AtomicPolarizabilityMethod, MolecularPolarizability,
    PolarizabilityMethod, PropertyCapabilities, PropertyRequest, PropertyResult,
};
use crate::repulsion::effective::EffectiveRepulsion;
use crate::scf::info::PotentialInfo;
use crate::solvation::{MethodFamily, SolvationInput, SolvationModelType};
use crate::spin::SpinPolarization;
use crate::xtb::gxtb::{PreparedSystem, ResponseLevel};
use crate::xtb::h0::CoreHamiltonian;
use crate::xtb::singlepoint::ScfOptions;
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};

/// Maintained xTB Hamiltonian family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum XtbFamily {
    /// GFN2-xTB.
    Gfn2,
    /// General-purpose g-xTB.
    Gxtb,
}

impl XtbFamily {
    /// Stable user-facing method label.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gfn2 => "GFN2-xTB",
            Self::Gxtb => "g-xTB",
        }
    }
}

impl std::fmt::Display for XtbFamily {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Components shared by the maintained xTB implementations.
///
/// Method-specific prepared data belongs to `Gfn2System` or `GxtbSystem`.
pub(crate) struct XtbCommon {
    pub(crate) basis: BasisSet,
    pub(crate) h0: CoreHamiltonian,
    pub(crate) coulomb: EffectiveCoulomb,
    pub(crate) repulsion: EffectiveRepulsion,
    pub(crate) dispersion: DispersionCorrection,
    pub(crate) halogen: Option<HalogenCorrection>,
    pub(crate) max_iter: usize,
    pub(crate) mixer_damping: Real,
    pub(crate) interactions: InteractionList,
    pub(crate) solvation_model_type: Option<SolvationModelType>,
    pub(crate) solvation_model_label: Option<String>,
    pub(crate) spin_polarization: Option<SpinPolarization>,
}

impl XtbCommon {
    pub(crate) fn basis(&self) -> &BasisSet {
        &self.basis
    }

    pub(crate) fn h0(&self) -> &CoreHamiltonian {
        &self.h0
    }

    pub(crate) fn coulomb(&self) -> &EffectiveCoulomb {
        &self.coulomb
    }

    pub(crate) fn dispersion_kind(&self) -> DispersionKind {
        self.dispersion.kind()
    }

    pub(crate) fn dispersion_model_name(&self) -> &'static str {
        self.dispersion.model_name()
    }

    pub(crate) fn max_iterations(&self) -> usize {
        self.max_iter
    }

    pub(crate) fn set_max_iterations(&mut self, max_iterations: usize) {
        self.max_iter = max_iterations;
    }

    pub(crate) fn mixer_damping(&self) -> Real {
        self.mixer_damping
    }

    pub(crate) fn set_mixer_damping(&mut self, mixer_damping: Real) {
        self.mixer_damping = mixer_damping;
    }

    pub(crate) fn has_interactions(&self) -> bool {
        !self.interactions.is_empty()
    }

    pub(crate) fn has_solvation(&self) -> bool {
        self.solvation_model_type.is_some() || self.solvation_model_label.is_some()
    }

    pub(crate) fn solvation_model_type(&self) -> Option<SolvationModelType> {
        self.solvation_model_type
    }

    pub(crate) fn solvation_model_label(&self) -> Option<&str> {
        self.solvation_model_label.as_deref()
    }

    pub(crate) fn install_solvation(&mut self, input: SolvationInput) -> Result<()> {
        let assembly = input.build_interactions()?;
        for interaction in assembly.interactions {
            self.interactions.push(interaction);
        }
        self.solvation_model_type = Some(assembly.model_type);
        self.solvation_model_label = Some(assembly.model_label);
        Ok(())
    }

    pub(crate) fn add_interaction(&mut self, interaction: Box<dyn InteractionType>) {
        self.interactions.push(interaction);
    }

    pub(crate) fn enable_spin_polarization(&mut self, structure: &Structure) {
        self.spin_polarization = Some(SpinPolarization::new(structure, &self.basis));
    }

    pub(crate) fn is_spin_polarized(&self) -> bool {
        self.spin_polarization.is_some()
    }

    pub(crate) fn variable_info(&self) -> PotentialInfo {
        let mut info = self
            .coulomb
            .variable_info()
            .max(self.dispersion.variable_info());
        if let Some(spin) = self.spin_polarization.as_ref() {
            info = info.max(spin.variable_info());
        }
        if !self.interactions.is_empty() {
            info = info.max(self.interactions.variable_info());
        }
        info
    }

    pub(crate) fn nao(&self) -> usize {
        self.basis.nao()
    }

    pub(crate) fn nsh(&self) -> usize {
        self.basis.nsh()
    }

    pub(crate) fn capabilities(&self) -> PropertyCapabilities {
        PropertyCapabilities {
            atomic_d4_reference_polarizability: true,
            finite_field_molecular_polarizability: true,
            excitations: false,
            transition_response: false,
        }
    }
}

/// Static contract consumed by the shared numerical pipeline.
///
/// Concrete systems are monomorphized at their calculation operation boundary.
pub(crate) trait PreparedXtbSystem: Deref<Target = XtbCommon> + Sized {
    const FAMILY: XtbFamily;

    fn rebuild(&self, structure: &Structure) -> Result<Self>;

    fn classical_energy(&self, structure: &Structure) -> Result<Real>;

    fn prepared_gxtb_components(
        &self,
        _structure: &Structure,
        _requested: ResponseLevel,
    ) -> Result<Option<Arc<PreparedSystem>>> {
        Ok(None)
    }

    fn family(&self) -> XtbFamily {
        Self::FAMILY
    }

    fn compute_property_with_options(
        &self,
        structure: &Structure,
        request: PropertyRequest,
        options: Option<&ScfOptions>,
    ) -> Result<PropertyResult> {
        match request {
            PropertyRequest::AtomicPolarizabilities(AtomicPolarizabilityMethod::D4Reference) => {
                Ok(PropertyResult::AtomicPolarizabilities(
                    d4_reference_atomic_polarizabilities(structure, Self::FAMILY.name())?,
                ))
            }
            PropertyRequest::MolecularPolarizability(request) => Ok(
                PropertyResult::MolecularPolarizability(match request.method {
                    PolarizabilityMethod::FiniteFieldDipole { field_au } => {
                        finite_field_polarizability(self, structure, field_au, options)?
                    }
                }),
            ),
            PropertyRequest::Excitations(request) => Err(Error::UnsupportedProperty(format!(
                "electronic excitations via {:?} need a dedicated excited-state backend",
                request.method
            ))),
            PropertyRequest::TransitionResponse(request) => {
                Err(Error::UnsupportedProperty(format!(
                    "transition response via {:?} needs a dedicated excited-state backend",
                    request.method
                )))
            }
        }
    }
}

fn finite_field_polarizability<S: PreparedXtbSystem>(
    system: &S,
    structure: &Structure,
    field_au: Real,
    options: Option<&ScfOptions>,
) -> Result<MolecularPolarizability> {
    if !field_au.is_finite() || field_au <= 0.0 {
        return Err(Error::InvalidInput(
            "finite-field molecular polarizability requires a positive finite field".to_string(),
        ));
    }
    if structure.periodic != PeriodicBoundary::None {
        return Err(Error::UnsupportedProperty(
            "finite-field molecular polarizability is unavailable for periodic systems".to_string(),
        ));
    }

    let mut settings = options.cloned().unwrap_or_default();
    if options.is_none() {
        settings.max_iterations = system.max_iter;
    }
    if settings.mixer_damping.is_none() {
        settings.mixer_damping = Some(system.mixer_damping);
    }
    settings.compute_gradient = false;

    let mut base_state = ElectronicState::new(&system.basis, structure)?;
    let base = crate::xtb::singlepoint::xtb_singlepoint(
        structure,
        system,
        &mut base_state,
        settings.clone(),
    )?;
    if !base.converged {
        return Err(Error::Numerical(format!(
            "unperturbed SCF did not converge for finite-field polarizability after {} iterations",
            base.iterations
        )));
    }

    let mut tensor = [[0.0; 3]; 3];
    for axis in 0..3 {
        let plus = finite_field_dipole(system, structure, &base_state, &settings, axis, field_au)?;
        let minus =
            finite_field_dipole(system, structure, &base_state, &settings, axis, -field_au)?;
        for component in 0..3 {
            tensor[component][axis] = (plus[component] - minus[component]) / (2.0 * field_au);
        }
    }

    Ok(MolecularPolarizability::from_tensor(tensor, field_au))
}

fn finite_field_dipole<S: PreparedXtbSystem>(
    system: &S,
    structure: &Structure,
    restart: &ElectronicState,
    settings: &ScfOptions,
    axis: usize,
    field_au: Real,
) -> Result<[Real; 3]> {
    let mut state = restart.clone();
    let mut settings = settings.clone();
    let mut field = [0.0; 3];
    field[axis] = field_au;
    settings.external_electric_field = Some(field);
    let result = crate::xtb::singlepoint::xtb_singlepoint(structure, system, &mut state, settings)?;
    if !result.converged {
        return Err(Error::Numerical(format!(
            "finite-field SCF did not converge for axis {axis} field {field_au:.6e} after {} iterations",
            result.iterations
        )));
    }
    molecular_dipole(structure, &state)
}

fn molecular_dipole(structure: &Structure, state: &ElectronicState) -> Result<[Real; 3]> {
    let atomic_charges = state.qat.first().ok_or_else(|| {
        Error::InvalidInput("molecular dipole requires atomic charges".to_string())
    })?;
    let atomic_dipoles = state.dpat.first().ok_or_else(|| {
        Error::InvalidInput("molecular dipole requires atomic dipoles".to_string())
    })?;
    if atomic_charges.len() < structure.natoms
        || atomic_dipoles.nrows() < 3
        || atomic_dipoles.ncols() < structure.natoms
    {
        return Err(Error::InvalidInput(
            "molecular dipole state channels do not match structure".to_string(),
        ));
    }

    Ok(crate::electronic::mulliken::get_molecular_dipole_moment(
        structure,
        atomic_charges,
        atomic_dipoles,
    ))
}

pub(crate) const fn solvation_method_family() -> MethodFamily {
    MethodFamily::Gfn2
}

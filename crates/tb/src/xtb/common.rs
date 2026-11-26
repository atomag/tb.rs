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
    d4_reference_atomic_polarizabilities, AtomicPolarizabilityMethod,
    PropertyCapabilities, PropertyRequest, PropertyResult,
};
use crate::repulsion::effective::EffectiveRepulsion;
use crate::solvation::{SolvationInput, SolvationModelType};
use crate::spin::SpinPolarization;
use crate::xtb::gxtb::{PreparedSystem, ResponseLevel};
use crate::xtb::h0::CoreHamiltonian;
use crate::xtb::singlepoint::ScfOptions;
use mctc::env::Real;
use mctc::io::Structure;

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
    pub(crate) dispersion: DispersionCorrection,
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

    pub(crate) fn dispersion_kind(&self) -> DispersionKind {
        self.dispersion.kind()
    }

    pub(crate) fn dispersion_model_name(&self) -> &'static str {
        self.dispersion.model_name()
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn set_max_iterations(&mut self, max_iterations: usize) {
        self.max_iter = max_iterations;
    }

    pub(crate) fn has_interactions(&self) -> bool {
        !self.interactions.is_empty()
    }

    pub(crate) fn has_solvation(&self) -> bool {
        self.solvation_model_type.is_some() || self.solvation_model_label.is_some()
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

    pub(crate) fn capabilities(&self) -> PropertyCapabilities {
        PropertyCapabilities {
            atomic_d4_reference_polarizability: true,
            molecular_polarizability: false,
            analytical_dipole_derivatives: false,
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

    fn gfn2_coulomb(&self) -> Option<&EffectiveCoulomb> {
        None
    }

    fn gfn2_repulsion(&self) -> Result<&EffectiveRepulsion> {
        Err(Error::InvalidInput(
            "GFN2 repulsion requested from another method".into(),
        ))
    }

    fn gfn2_halogen(&self) -> Option<&HalogenCorrection> {
        None
    }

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
        let mut runtime = crate::xtb::singlepoint::SinglepointExecutionRuntime::for_session();
        self.compute_property_with_runtime(structure, request, options, &mut runtime, None)
    }

    fn compute_property_with_runtime(
        &self,
        structure: &Structure,
        request: PropertyRequest,
        _options: Option<&ScfOptions>,
        _runtime: &mut crate::xtb::singlepoint::SinglepointExecutionRuntime,
        _restart: Option<&ElectronicState>,
    ) -> Result<PropertyResult> {
        match request {
            PropertyRequest::AtomicPolarizabilities(AtomicPolarizabilityMethod::D4Reference) => {
                Ok(PropertyResult::AtomicPolarizabilities(
                    d4_reference_atomic_polarizabilities(structure, Self::FAMILY.name())?,
                ))
            }
            PropertyRequest::MolecularPolarizability => Err(Error::UnsupportedProperty("this method has no molecular polarizability operator".into())),
            PropertyRequest::DipoleDerivatives => Err(Error::UnsupportedProperty(
                "analytical dipole derivatives are only supported for molecular g-xTB and wgxtb"
                    .into(),
            )),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::{gfn2::Gfn2System, gxtb::GxtbSystem};
    use mctc::io::Element;

    #[test]
    fn method_specific_models_have_one_concrete_owner() {
        let structure = Structure::new(
            vec![Element::H, Element::H],
            vec![[0.0, 0.0, 0.0].into(), [1.4, 0.0, 0.0].into()],
        )
        .unwrap();
        let gfn2 = Gfn2System::new(&structure).unwrap();
        assert!(std::ptr::eq(gfn2.gfn2_coulomb().unwrap(), &gfn2.coulomb));
        assert!(std::ptr::eq(
            gfn2.gfn2_repulsion().unwrap(),
            &gfn2.repulsion
        ));
        assert!(gfn2.gfn2_halogen().is_some());
        let gxtb = GxtbSystem::new(&structure, ResponseLevel::Energy).unwrap();
        assert!(gxtb.gfn2_coulomb().is_none());
        assert!(gxtb.gfn2_repulsion().is_err());
        assert!(gxtb.gfn2_halogen().is_none());
        assert!(gxtb
            .prepared_gxtb_components(&structure, ResponseLevel::Energy)
            .unwrap()
            .is_some());
    }
}

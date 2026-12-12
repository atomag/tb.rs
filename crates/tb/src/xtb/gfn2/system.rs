//! Prepared GFN2-xTB system owner.

use std::ops::{Deref, DerefMut};

use crate::basis::BasisSet;
use crate::classical::halogen::HalogenCorrection;
use crate::container::{ContainerCache, InteractionList};
use crate::context::Context;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::disp::d4::D4Dispersion;
use crate::disp::{DispersionCorrection, DispersionKind};
use crate::error::{Error, Result};
use crate::repulsion::effective::EffectiveRepulsion;
use crate::repulsion::r#type::RepulsionType;
use crate::solvation::SolvationInput;
use crate::xtb::common::{PreparedXtbSystem, XtbCommon, XtbFamily};
use crate::xtb::h0::CoreHamiltonian;
use dispersion::d3::{D3Dispersion, D3Parameters};
use mctc::env::Real;
use mctc::io::Structure;

/// Geometry-prepared GFN2-xTB method data.
pub(crate) struct Gfn2System {
    pub(super) structure: Structure,
    common: XtbCommon,
    pub(crate) coulomb: EffectiveCoulomb,
    pub(crate) repulsion: EffectiveRepulsion,
    pub(crate) halogen: Option<HalogenCorrection>,
}

impl Gfn2System {
    pub(crate) fn new(structure: &Structure) -> Result<Self> {
        let basis = BasisSet::new_gfn2(structure)?;
        let h0 = CoreHamiltonian::new_gfn2(structure, &basis)?;
        let mut coulomb = EffectiveCoulomb::from_gfn2(structure);
        if structure.periodic != mctc::io::PeriodicBoundary::None {
            coulomb.enable_periodic(structure, 1.0e-6)?;
        }
        let repulsion = EffectiveRepulsion::from_gfn2(structure);
        let dispersion = DispersionCorrection::from(D4Dispersion::from_gfn2(structure));
        let halogen = Some(HalogenCorrection::new(
            structure,
            1.0,
            1.0,
            vec![0.0; structure.natoms],
            None,
            None,
        ));
        Ok(Self {
            structure: structure.clone(),
            coulomb,
            repulsion,
            halogen,
            common: XtbCommon {
                basis,
                h0,
                dispersion: dispersion.into(),
                max_iter: 250,
                mixer_damping: 0.4,
                interactions: InteractionList::new(),
                solvation_model_type: None,
                solvation_model_label: None,
                spin_polarization: None,
            },
        })
    }

    pub(crate) fn without_dispersion(structure: &Structure) -> Result<Self> {
        let mut system = Self::new(structure)?;
        system.common.dispersion = DispersionCorrection::None.into();
        Ok(system)
    }

    pub(crate) fn with_d3(structure: &Structure, parameters: D3Parameters) -> Result<Self> {
        let mut system = Self::new(structure)?;
        system.common.dispersion = D3Dispersion::new(parameters, structure)?.into();
        Ok(system)
    }

    pub(crate) fn with_spin_polarization(mut self, structure: &Structure) -> Self {
        self.common.enable_spin_polarization(structure);
        self
    }

    pub(crate) fn with_solvation_input(mut self, input: SolvationInput) -> Result<Self> {
        self.common.install_solvation(input)?;
        Ok(self)
    }

    pub(crate) fn classical_energy(&self, structure: &Structure) -> Result<Real> {
        <Self as PreparedXtbSystem>::classical_energy(self, structure)
    }

    pub(crate) fn compute_property_with_options(
        &self,
        structure: &Structure,
        request: crate::properties::PropertyRequest,
        options: Option<&crate::xtb::singlepoint::ScfOptions>,
    ) -> Result<crate::properties::PropertyResult> {
        <Self as PreparedXtbSystem>::compute_property_with_options(
            self, structure, request, options,
        )
    }
}

impl Deref for Gfn2System {
    type Target = XtbCommon;

    fn deref(&self) -> &Self::Target {
        &self.common
    }
}

impl DerefMut for Gfn2System {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.common
    }
}

impl PreparedXtbSystem for Gfn2System {
    const FAMILY: XtbFamily = XtbFamily::Gfn2;

    fn gfn2_coulomb(&self) -> Option<&EffectiveCoulomb> {
        Some(&self.coulomb)
    }

    fn gfn2_repulsion(&self) -> Result<&EffectiveRepulsion> {
        Ok(&self.repulsion)
    }

    fn gfn2_halogen(&self) -> Option<&HalogenCorrection> {
        self.halogen.as_ref()
    }

    fn rebuild(&self, structure: &Structure) -> Result<Self> {
        if self.has_interactions() || self.has_solvation() {
            return Err(Error::InvalidInput(
                "GFN2 geometry rebuild cannot copy installed interactions".to_string(),
            ));
        }
        let replacement_dispersion = match self.dispersion.kind() {
            DispersionKind::D4 => None,
            DispersionKind::None | DispersionKind::D3 => {
                Some(self.dispersion.rebuilt_for_geometry(structure)?)
            }
        };
        let mut rebuilt = Self::new(structure)?;
        if let Some(dispersion) = replacement_dispersion {
            rebuilt.common.dispersion = dispersion;
        }
        rebuilt.common.max_iter = self.max_iter;
        rebuilt.common.mixer_damping = self.mixer_damping;
        if self.is_spin_polarized() {
            rebuilt.common.enable_spin_polarization(structure);
        }
        Ok(rebuilt)
    }

    fn classical_energy(&self, structure: &Structure) -> Result<Real> {
        let repulsion_energy = self.repulsion.get_energy(structure);
        let context = Context::default();
        let mut dispersion_cache = ContainerCache::new();
        let dispersion = self.dispersion.host(structure)?;
        dispersion.update(structure, &mut dispersion_cache)?;
        let dispersion_energy = dispersion
            .non_scf_energy(structure, &mut dispersion_cache)?;
        let mut interaction_cache = ContainerCache::new();
        self.interactions
            .update(structure, &mut interaction_cache)?;
        let interaction_energy = self.interactions.get_engrad_nonsc(
            &context,
            structure,
            &mut interaction_cache,
            None,
            None,
        )?;
        let halogen_energy = self
            .halogen
            .as_ref()
            .map_or(0.0, |halogen| halogen.get_energy(structure));
        Ok(repulsion_energy + dispersion_energy + halogen_energy + interaction_energy)
    }
}

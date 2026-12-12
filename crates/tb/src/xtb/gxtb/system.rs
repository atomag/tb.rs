//! Prepared g-xTB system owner.

use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use crate::container::{ContainerCache, InteractionList};
use crate::context::Context;
use crate::disp::d4::D4Dispersion;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::scf::guess::reference_electron_count;
use crate::solvation::SolvationInput;
use crate::spin::SpinPolarization;
use crate::xtb::common::{PreparedXtbSystem, XtbCommon, XtbFamily};
use crate::xtb::h0::CoreHamiltonian;
#[cfg(test)]
use dispersion::d3::{D3Dispersion, D3Parameters};
use mctc::env::Real;
use mctc::io::Structure;

use super::model::GxtbClassicalEnergyComponents;
use super::{Model, PreparedSystem, ResponseLevel};

/// Source terms used by the released g-xTB D4 summary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbD4SummarySource {
    pub two_body_pair_energy: Real,
    pub atm_three_body_energy: Real,
    pub total_energy: Real,
}

/// Geometry-prepared g-xTB method data.
pub(crate) struct GxtbSystem {
    common: XtbCommon,
    prepared: Arc<PreparedSystem>,
    pub(super) structure: Structure,
    // Exact coordinates used by the prepared graph. Reapplying the periodic
    // inverse/forward lattice transform can change the last floating-point bit.
    prepared_structure: Structure,
    prepared_h0: CoreHamiltonian,
    #[cfg(feature = "webgpu")]
    public_h0: std::sync::OnceLock<Result<CoreHamiltonian>>,
    #[cfg(feature = "webgpu")]
    public_components: std::sync::OnceLock<Result<Arc<PreparedSystem>>>,
    #[cfg(feature = "webgpu")]
    finite_reader: Option<crate::scf::f32_native::WebGpuReader>,
    #[cfg(feature = "webgpu")]
    host_overlap: std::sync::OnceLock<ndarray::Array2<Real>>,
}

impl GxtbSystem {
    #[cfg(feature = "webgpu")]
    pub(super) fn bind_finite_reader(&mut self, context: &crate::scf::f32_native::WebGpuContext) {
        self.finite_reader = Some(context.finite_basis_reader());
    }

    #[cfg(feature = "webgpu")]
    pub(super) fn stage_finite_update(
        &self,
        context: &crate::scf::f32_native::WebGpuContext,
        structure: &Structure,
    ) -> Result<PreparedSystem> {
        // Never copy the public cache. It belongs to the previous coordinates.
        self.prepared.stage_finite_update(context, structure)
    }

    fn published(&self) -> Result<&Arc<PreparedSystem>> {
        #[cfg(feature = "webgpu")]
        if let Some(read) = &self.finite_reader {
            return self.public_components.get_or_init(|| {
                let mut components = (*self.prepared).clone();
                components.install_finite_basis(&read.context()?)?;
                Ok(Arc::new(components))
            }).as_ref().map_err(|e| Error::External(format!("molecular basis publication: {e}")));
        }
        Ok(&self.prepared)
    }

    // A basis query alone does not need the Hamiltonian tables.
    pub(crate) fn basis(&self) -> &crate::basis::BasisSet {
        #[cfg(feature = "webgpu")]
        if self.finite_reader.is_some() {
            return &self.published().expect("failed to publish the prepared basis").acp_basis;
        }
        self.common.basis()
    }

    #[cfg(feature = "webgpu")]
    pub(crate) fn h0(&self) -> &CoreHamiltonian {
        self.host_hamiltonian().expect("validated molecular basis and reference tables").1
    }

    /// Exact canonical coordinates used to construct the active basis.
    pub(super) fn prepared_structure(&self) -> &Structure {
        &self.prepared_structure
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub(crate) fn new(structure: &Structure, response_level: ResponseLevel) -> Result<Self> {
        let canonical_structure = structure.central_cell_canonicalized()?;
        let model = Model::from_gxtb_tables(&canonical_structure)?;
        let prepared = model.prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
            &canonical_structure,
            canonical_structure.total_charge,
            response_level,
        )?;
        Self::from_prepared(structure, canonical_structure, prepared)
    }

    pub(super) fn from_prepared(
        structure: &Structure,
        canonical_structure: Structure,
        prepared: super::PreparedSystem,
    ) -> Result<Self> {
        Self::from_shared_prepared(structure, canonical_structure, Arc::new(prepared))
    }

    pub(super) fn from_shared_prepared(
        structure: &Structure,
        canonical_structure: Structure,
        prepared: Arc<super::PreparedSystem>,
    ) -> Result<Self> {
        let dispersion = D4Dispersion::from_gxtb(&canonical_structure).into();
        Self::from_parts(structure, canonical_structure, prepared, dispersion)
    }

    pub(super) fn from_parts(
        structure: &Structure,
        canonical_structure: Structure,
        prepared: Arc<super::PreparedSystem>,
        dispersion: crate::disp::d4::SystemDispersion,
    ) -> Result<Self> {
        let basis = prepared.acp_basis.clone();
        let host_reference = || -> Result<_> {
            let h0 = CoreHamiltonian::new_gxtb(&canonical_structure, &basis)?;
            let target = reference_electron_count(&h0, &basis, &canonical_structure);
            Ok((h0, target))
        };
        #[cfg(feature = "webgpu")]
        let (h0, target_electrons) = if prepared.device_one_electron.is_some()
            && canonical_structure.periodic == mctc::io::PeriodicBoundary::None
        {
            (
                CoreHamiltonian::molecular_gxtb_reference(&canonical_structure, &basis)?,
                super::scf::webgpu::molecular_electron_count(&canonical_structure)?,
            )
        } else {
            host_reference()?
        };
        #[cfg(not(feature = "webgpu"))]
        let (h0, target_electrons) = host_reference()?;
        let spin_polarization = (canonical_structure.num_unpaired > 0 || target_electrons % 2 == 1)
            .then(|| {
                #[cfg(feature = "webgpu")]
                if prepared.device_one_electron.is_some()
                    && canonical_structure.periodic == mctc::io::PeriodicBoundary::None
                {
                    return SpinPolarization::molecular_gxtb(&basis);
                }
                SpinPolarization::new(&canonical_structure, &basis)
            });
        let prepared_h0 = h0.clone();
        Ok(Self {
            common: XtbCommon {
                basis,
                h0,
                dispersion,
                max_iter: 250,
                mixer_damping: 0.4,
                interactions: InteractionList::new(),
                solvation_model_type: None,
                solvation_model_label: None,
                spin_polarization,
            },
            prepared,
            structure: structure.clone(),
            prepared_structure: canonical_structure,
            prepared_h0,
            #[cfg(feature = "webgpu")]
            public_h0: std::sync::OnceLock::new(),
            #[cfg(feature = "webgpu")]
            public_components: std::sync::OnceLock::new(),
            #[cfg(feature = "webgpu")]
            finite_reader: None,
            #[cfg(feature = "webgpu")]
            host_overlap: std::sync::OnceLock::new(),
        })
    }

    #[cfg(test)]
    pub(crate) fn with_d3(
        structure: &Structure,
        response_level: ResponseLevel,
        parameters: D3Parameters,
    ) -> Result<Self> {
        let mut system = Self::new(structure, response_level)?;
        system.common.dispersion = D3Dispersion::new(parameters, structure)?.into();
        Ok(system)
    }

    pub(super) fn with_dispersion_cutoff(
        mut self,
        cutoff: crate::disp::d4::RealspaceCutoff,
        widths: [Real; 2],
    ) -> Result<Self> {
        self.common.dispersion = self.common.dispersion.with_cutoff(cutoff, widths)?;
        Ok(self)
    }

    pub(crate) fn with_spin_polarization(mut self, structure: &Structure) -> Self {
        #[cfg(feature = "webgpu")]
        if self.finite_reader.is_some() {
            if self.common.spin_polarization.is_none() {
                self.common.spin_polarization = Some(SpinPolarization::molecular_gxtb(&self.common.basis));
            }
            return self;
        }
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

    pub(crate) fn overlap(
        &self,
        #[cfg(feature = "webgpu")] context: Option<
            &crate::scf::f32_native::WebGpuContext,
        >,
    ) -> Result<&ndarray::Array2<Real>> {
        #[cfg(feature = "webgpu")]
        if let Some(device) = self.prepared.device_one_electron.as_ref() {
            if let Some(overlap) = self.host_overlap.get() {
                return Ok(overlap);
            }
            let context = context.ok_or_else(|| {
                Error::InvalidInput("device overlap requires its calculation context".into())
            })?;
            let overlap = context.materialize_gxtb_overlap(device)?;
            let _ = self.host_overlap.set(overlap);
            return Ok(self.host_overlap.get().expect("initialized host overlap"));
        }
        Ok(&self.prepared.scf_integrals.overlap)
    }

    pub(crate) fn derivative_capability(&self) -> ResponseLevel {
        self.prepared.derivative_capability
    }

    pub(crate) fn prepared_components(
        &self,
        structure: &Structure,
        requested: ResponseLevel,
    ) -> Result<Option<Arc<PreparedSystem>>> {
        if self.runtime_components(structure, requested)?.is_none() {
            return Ok(None);
        }
        Ok(Some(Arc::clone(self.published()?)))
    }

    fn runtime_components(
        &self,
        structure: &Structure,
        requested: ResponseLevel,
    ) -> Result<Option<Arc<PreparedSystem>>> {
        if !std::ptr::eq(structure, &self.structure)
            && structure != &self.structure
            && structure != &self.prepared_structure
            && structure.central_cell_canonicalized()? != self.prepared_structure
        {
            return Ok(None);
        }
        if self.basis != self.prepared.acp_basis {
            return Err(Error::InvalidInput(
                "g-xTB basis changed after preparation".to_string(),
            ));
        }
        if self.prepared_h0 != self.h0 {
            return Err(Error::InvalidInput(
                "g-xTB Hamiltonian parameters changed after preparation".to_string(),
            ));
        }
        Ok(self
            .prepared
            .derivative_capability
            .supports(requested)
            .then(|| Arc::clone(&self.prepared)))
    }

    pub(crate) fn classical_components(
        &self,
        structure: &Structure,
    ) -> Result<GxtbClassicalEnergyComponents> {
        let canonical_structure = structure.central_cell_canonicalized()?;
        // This reference query needs the original geometry without device basis publication.
        let prepared = self
            .runtime_components(&canonical_structure, ResponseLevel::Energy)?
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB classical energy requires the prepared structure".to_string(),
                )
            })?;
        let context = Context::default();
        let mut interaction_cache = ContainerCache::new();
        self.interactions
            .update(&canonical_structure, &mut interaction_cache)?;
        let interaction_energy = self.interactions.get_engrad_nonsc(
            &context,
            &canonical_structure,
            &mut interaction_cache,
            None,
            None,
        )?;
        let mut dispersion_cache = ContainerCache::new();
        let dispersion = self.dispersion.host(&canonical_structure)?;
        dispersion.update(&canonical_structure, &mut dispersion_cache)?;
        let dispersion_energy = dispersion
            .non_scf_energy(&canonical_structure, &mut dispersion_cache)?;
        let (increment, repulsion_energy) = match prepared.repulsion_energy {
            Some(energy) => (prepared.atomic_increment_energy, energy),
            #[cfg(feature = "webgpu")]
            None if prepared.device_one_electron.is_some()
                && canonical_structure.periodic == mctc::io::PeriodicBoundary::None =>
            {
                let model = Model::from_prepared_source(&canonical_structure, &prepared)?;
                (
                    prepared.atomic_increment_energies.sum(),
                    model.finite_classical_repulsion(&canonical_structure, &prepared.state)?,
                )
            }
            None => {
                let model = Model::from_prepared_source(&canonical_structure, &prepared)?;
                let energy = model
                    .repulsion_energy_from_pre_scf_state(&prepared.state, &mut model.new_cache())?;
                (prepared.atomic_increment_energy, energy)
            }
        };
        GxtbClassicalEnergyComponents::new(
            increment,
            repulsion_energy,
            dispersion_energy,
            interaction_energy,
        )
    }

    pub(crate) fn d4_summary_source(
        &self,
        structure: &Structure,
        state: &ElectronicState,
    ) -> Result<GxtbD4SummarySource> {
        let d4 = self.dispersion.host(structure)?.scf_d4().ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB D4 summary requires D4; active model is {}",
                self.dispersion.model_name()
            ))
        })?;
        let canonical_structure = structure.central_cell_canonicalized()?;
        let mut cache = ContainerCache::new();
        d4.update(&canonical_structure, &mut cache)?;
        let two_body_pair_energy = d4.scf_energy(&canonical_structure, &mut cache, state)?;
        let atm_three_body_energy = d4.non_scf_energy(&canonical_structure, &mut cache)?;
        Ok(GxtbD4SummarySource {
            two_body_pair_energy,
            atm_three_body_energy,
            total_energy: two_body_pair_energy + atm_three_body_energy,
        })
    }
}

impl Deref for GxtbSystem {
    type Target = XtbCommon;

    fn deref(&self) -> &Self::Target {
        &self.common
    }
}

impl DerefMut for GxtbSystem {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.common
    }
}

impl PreparedXtbSystem for GxtbSystem {
    const FAMILY: XtbFamily = XtbFamily::Gxtb;

    fn host_hamiltonian(&self) -> Result<(&crate::basis::BasisSet, &CoreHamiltonian)> {
        #[cfg(feature = "webgpu")]
        if self.finite_reader.is_some() {
            let basis = &self.published()?.acp_basis;
            let h0 = self.public_h0.get_or_init(|| {
                Ok(CoreHamiltonian::new_gxtb(&self.prepared_structure, basis)?)
            }).as_ref().map_err(|e| Error::External(format!("molecular H0 publication: {e}")))?;
            return Ok((basis, h0));
        }
        Ok((self.common.basis(), self.common.h0()))
    }

    fn rebuild(&self, structure: &Structure) -> Result<Self> {
        if self.has_interactions() || self.has_solvation() {
            return Err(Error::InvalidInput(
                "g-xTB geometry rebuild cannot copy installed interactions".to_string(),
            ));
        }
        let rebuilt_dispersion = self.dispersion.rebuilt_for_geometry(structure)?;
        let canonical = structure.central_cell_canonicalized()?;
        let model = Model::from_prepared_source(&canonical, &self.prepared)?;
        let prepared = model.prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
            &canonical, canonical.total_charge, self.prepared.derivative_capability,
        )?;
        let mut rebuilt = Self::from_parts(structure, canonical, Arc::new(prepared), rebuilt_dispersion)?;
        rebuilt.common.max_iter = self.max_iter;
        rebuilt.common.mixer_damping = self.mixer_damping;
        if self.is_spin_polarized() {
            rebuilt.common.enable_spin_polarization(structure);
        }
        Ok(rebuilt)
    }

    fn classical_energy(&self, structure: &Structure) -> Result<Real> {
        Ok(self.classical_components(structure)?.total_energy)
    }

    fn resident_gxtb_components(&self, structure: &Structure) -> Result<Option<Arc<PreparedSystem>>> {
        self.runtime_components(structure, ResponseLevel::Energy)
    }

    fn prepared_gxtb_components(
        &self,
        structure: &Structure,
        requested: ResponseLevel,
    ) -> Result<Option<Arc<PreparedSystem>>> {
        // Standalone fixed-density properties need the actual host matrices.
        // The resident SCF and its gradient never enter this branch.
        #[cfg(feature = "webgpu")]
        if let Some(read) = &self.finite_reader {
            if self.runtime_components(structure, ResponseLevel::Energy)?.is_none() {
                return Ok(None);
            }
            let mut host = (**self.published()?).clone();
            host.install_finite_integrals(&read.context()?, requested)?;
            return Ok(Some(Arc::new(host)));
        }
        if let Some(prepared) = self.runtime_components(structure, requested)? {
            return Ok(Some(prepared));
        }
        // A capability upgrade must retain the energy definition from preparation.
        // Reusing the exact canonical geometry also avoids a second wrapping roundoff.
        let canonical = if structure == &self.structure || structure == &self.prepared_structure {
            self.prepared_structure.clone()
        } else {
            structure.central_cell_canonicalized()?
        };
        let model = Model::from_prepared_source(&canonical, &self.prepared)?;
        let prepared = model.prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
            &canonical, canonical.total_charge, requested,
        )?;
        Ok(Some(Arc::new(prepared)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};

    #[test]
    fn canonical_geometry_reuses_exact_prepared_owner() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.17, 0.23, 0.31), Point3::new(1.57, 0.42, 0.19)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(9.7, 1.3, 0.2, 0.0, 10.1, 0.4, 0.0, 0.0, 11.3)),
            PeriodicBoundary::Bulk,
        );
        let canonical = structure.central_cell_canonicalized().unwrap();
        assert_ne!(
            canonical,
            canonical.central_cell_canonicalized().unwrap(),
            "fixture must exercise floating-point drift on a second canonicalization"
        );
        let system = GxtbSystem::new(&structure, ResponseLevel::Energy).unwrap();
        for geometry in [&structure, &canonical] {
            let reused = system
                .prepared_components(geometry, ResponseLevel::Energy)
                .unwrap()
                .expect("original and once-canonicalized geometry must reuse their owner");
            assert!(Arc::ptr_eq(&reused, &system.prepared));
        }
        let mut changed = canonical.clone();
        changed.positions[0].x += 1.0e-10;
        assert!(system
            .prepared_components(&changed, ResponseLevel::Energy)
            .unwrap()
            .is_none());
        changed = canonical.clone();
        changed.lattice.as_mut().unwrap().vectors[(0, 0)] += 1.0e-10;
        assert!(system
            .prepared_components(&changed, ResponseLevel::Energy)
            .unwrap()
            .is_none());
        assert!(system
            .prepared_components(&canonical, ResponseLevel::Gradient)
            .unwrap()
            .is_none());
    }
}

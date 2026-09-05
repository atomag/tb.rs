//! Prepared GFN2-xTB calculation session.

use crate::basis::BasisSet;
use crate::container::InteractionType;
use crate::disp::DispersionKind;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
use crate::xtb::optimization::{xtb_optimize, OptimizationResult, OptimizationSettings};
use crate::xtb::session::{
    run_atomic_energies, run_energy, run_gradient, validate_replacement_state,
    validate_replacement_topology, validate_state, StateReuse,
};
use crate::xtb::singlepoint::{ElectronicTemperature, ScfOptions, SinglepointExecutionRuntime};
use crate::xtb::{AtomicEnergyResult, EnergyResult, GradientResult};
use mctc::env::Real;
use mctc::io::Structure;

use super::method::Gfn2;
use super::system::Gfn2System;

/// Prepared GFN2-xTB calculation with one accepted electronic state.
pub struct Gfn2Calculation {
    method: Gfn2,
    pub(crate) system: Gfn2System,
    state: Option<ElectronicState>,
    work: SinglepointExecutionRuntime,
}

impl Gfn2Calculation {
    pub(crate) fn from_system(method: Gfn2, system: Gfn2System) -> Self {
        Self {
            method,
            system,
            state: None,
            work: SinglepointExecutionRuntime::default(),
        }
    }

    pub fn resolve_electronic_temperature(
        &self,
        temperature: ElectronicTemperature,
    ) -> Result<Real> {
        temperature.resolve(&self.system)
    }

    pub const fn method_name(&self) -> &'static str {
        "GFN2-xTB"
    }

    pub fn dispersion_kind(&self) -> DispersionKind {
        self.system.dispersion_kind()
    }

    pub fn dispersion_model_name(&self) -> &'static str {
        self.system.dispersion_model_name()
    }

    pub fn has_solvation(&self) -> bool {
        self.system.has_solvation()
    }

    pub fn has_interactions(&self) -> bool {
        self.system.has_interactions()
    }

    pub fn classical_energy(&self) -> Result<Real> {
        self.system.classical_energy(&self.system.structure)
    }

    pub fn capabilities(&self) -> PropertyCapabilities {
        self.system.capabilities()
    }

    pub fn energy(&mut self, options: &ScfOptions) -> Result<EnergyResult> {
        run_energy(
            &self.system,
            &self.system.structure,
            &mut self.state,
            &mut self.work,
            options,
        )
    }

    pub fn gradient(&mut self, options: &ScfOptions) -> Result<GradientResult> {
        run_gradient(
            &self.system,
            &self.system.structure,
            &mut self.state,
            &mut self.work,
            options,
        )
    }

    pub fn atomic_energies(&mut self, options: &ScfOptions) -> Result<AtomicEnergyResult> {
        run_atomic_energies(
            &self.system,
            &self.system.structure,
            &mut self.state,
            &mut self.work,
            options,
        )
    }

    pub fn property(
        &mut self,
        request: PropertyRequest,
        options: &ScfOptions,
    ) -> Result<PropertyResult> {
        self.system
            .compute_property_with_options(&self.system.structure, request, Some(options))
    }

    pub fn optimize(&mut self, settings: &OptimizationSettings) -> Result<OptimizationResult> {
        let mut structure = self.system.structure.clone();
        let result = xtb_optimize(&self.system, &mut structure, settings)?;
        self.replace_structure(structure, StateReuse::Reset)?;
        Ok(result)
    }

    pub fn replace_structure(&mut self, structure: Structure, reuse: StateReuse) -> Result<()> {
        validate_replacement_topology(&self.system.structure, &structure, reuse)?;
        let mut next_system = self.method.prepare_system(structure)?;
        validate_replacement_state(
            self.state.as_ref(),
            &next_system,
            &next_system.structure,
            reuse,
        )?;
        let mut interaction_cache = crate::container::ContainerCache::new();
        self.system
            .interactions
            .update(&next_system.structure, &mut interaction_cache)?;
        // All fallible preparation completed. Move the installed interaction owners.
        std::mem::swap(&mut self.system.interactions, &mut next_system.interactions);
        self.system = next_system;
        self.work.replace_geometry(interaction_cache);
        if reuse == StateReuse::Reset {
            self.state = None;
        }
        Ok(())
    }

    pub fn structure(&self) -> &Structure {
        &self.system.structure
    }

    pub fn basis(&self) -> &BasisSet {
        self.system.basis()
    }

    pub fn state(&self) -> Option<&ElectronicState> {
        self.state.as_ref()
    }

    pub fn state_mut(&mut self) -> Option<&mut ElectronicState> {
        self.state.as_mut()
    }

    pub fn replace_state(&mut self, state: ElectronicState) -> Result<()> {
        validate_state(&state, self.system.basis(), &self.system.structure)?;
        self.state = Some(state);
        Ok(())
    }

    pub fn take_state(&mut self) -> Result<ElectronicState> {
        self.state.take().ok_or_else(|| {
            Error::InvalidInput("GFN2 calculation has no accepted electronic state".to_string())
        })
    }

    pub fn reset_state(&mut self) {
        self.state = None;
    }

    pub fn add_interaction(&mut self, interaction: Box<dyn InteractionType>) {
        self.system.add_interaction(interaction);
    }
}

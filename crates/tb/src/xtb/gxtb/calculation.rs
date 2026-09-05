//! Prepared g-xTB calculation session.

#[cfg(all(test, feature = "gxtb-audit"))]
mod ownership_tests;

use crate::basis::BasisSet;
use crate::container::InteractionType;
use crate::disp::DispersionKind;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::properties::{PropertyCapabilities, PropertyRequest, PropertyResult};
#[cfg(feature = "gxtb-audit")]
use crate::xtb::energy_from_raw;
use crate::xtb::h0::CoreHamiltonian;
use crate::xtb::optimization::{xtb_optimize, OptimizationResult, OptimizationSettings};
use crate::xtb::session::{
    run_atomic_energies, run_energy, run_gradient, validate_replacement_state,
    validate_replacement_topology, validate_state, StateReuse,
};
#[cfg(feature = "gxtb-audit")]
use crate::xtb::singlepoint::xtb_singlepoint_with_runtime_impl;
use crate::xtb::singlepoint::{
    xtb_gxtb_fixed_density_electronic_ledger, xtb_gxtb_fixed_density_electronic_matrices,
    xtb_gxtb_fixed_density_full_ledger, xtb_gxtb_fixed_density_full_ledger_from_density,
    ElectronicMatrices, ElectronicTemperature, GxtbFixedDensityElectronicLedger, ScfOptions,
    SinglepointExecutionRuntime,
};
use crate::xtb::{AtomicEnergyResult, EnergyResult, GradientResult};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, ArrayView2};

use super::method::Gxtb;
use super::system::{GxtbD4SummarySource, GxtbSystem};
use super::GxtbClassicalEnergyComponents;

/// Recovery-only output from one concrete g-xTB session execution.
#[cfg(feature = "gxtb-audit")]
#[derive(Debug)]
pub struct GxtbAuditResult {
    pub energy: EnergyResult,
    pub gradient: Option<Array2<Real>>,
    pub stress: Option<Array2<Real>>,
    pub matrices: Option<ElectronicMatrices>,
}

/// Prepared g-xTB calculation with one accepted electronic state.
pub struct GxtbCalculation {
    method: Gxtb,
    pub(crate) system: GxtbSystem,
    state: Option<ElectronicState>,
    work: SinglepointExecutionRuntime,
}

impl GxtbCalculation {
    pub(crate) fn from_system(method: Gxtb, system: GxtbSystem) -> Self {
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
        "g-xTB"
    }

    pub fn dispersion_kind(&self) -> DispersionKind {
        self.system.dispersion_kind()
    }

    pub fn dispersion_model_name(&self) -> &'static str {
        self.system.dispersion_model_name()
    }

    pub fn classical_energy(&self) -> Result<Real> {
        self.system.classical_energy(&self.system.structure)
    }

    pub fn classical_components(&self) -> Result<GxtbClassicalEnergyComponents> {
        self.system.classical_components(&self.system.structure)
    }

    pub fn d4_summary_source(&self, state: &ElectronicState) -> Result<GxtbD4SummarySource> {
        self.system.d4_summary_source(&self.system.structure, state)
    }

    /// Prepared response capability retained by this geometry owner.
    #[doc(hidden)]
    pub fn response_level(&self) -> super::ResponseLevel {
        self.system.derivative_capability()
    }

    /// Read-only core Hamiltonian used by recovery diagnostics.
    #[doc(hidden)]
    pub fn h0(&self) -> &CoreHamiltonian {
        self.system.h0()
    }

    pub fn capabilities(&self) -> PropertyCapabilities {
        self.system.capabilities()
    }

    fn options(&self, options: &ScfOptions) -> ScfOptions {
        let mut options = options.clone();
        options.gxtb_execution = self.method.execution().clone();
        options
    }

    pub fn energy(&mut self, options: &ScfOptions) -> Result<EnergyResult> {
        let options = self.options(options);
        run_energy(
            &self.system,
            &self.system.structure,
            &mut self.state,
            &mut self.work,
            &options,
        )
    }

    pub fn gradient(&mut self, options: &ScfOptions) -> Result<GradientResult> {
        let options = self.options(options);
        run_gradient(
            &self.system,
            &self.system.structure,
            &mut self.state,
            &mut self.work,
            &options,
        )
    }

    pub fn atomic_energies(&mut self, options: &ScfOptions) -> Result<AtomicEnergyResult> {
        let options = self.options(options);
        run_atomic_energies(
            &self.system,
            &self.system.structure,
            &mut self.state,
            &mut self.work,
            &options,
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

    /// Evaluate the electronic-only fixed-density g-xTB component ledger.
    #[doc(hidden)]
    pub fn fixed_density_electronic_ledger(
        &self,
        state: &ElectronicState,
        options: &ScfOptions,
    ) -> Result<GxtbFixedDensityElectronicLedger> {
        let options = self.options(options);
        xtb_gxtb_fixed_density_electronic_ledger(
            &self.system.structure,
            &self.system,
            state,
            options,
        )
    }

    /// Build fixed-density overlap and Fock matrices for an explicit state.
    #[doc(hidden)]
    pub fn fixed_density_electronic_matrices(
        &self,
        state: &ElectronicState,
        options: &ScfOptions,
    ) -> Result<ElectronicMatrices> {
        let options = self.options(options);
        xtb_gxtb_fixed_density_electronic_matrices(
            &self.system.structure,
            &self.system,
            state,
            options,
        )
    }

    /// Evaluate the complete fixed-density g-xTB component ledger for an explicit state.
    #[doc(hidden)]
    pub fn fixed_density_full_ledger(
        &self,
        state: &ElectronicState,
        options: &ScfOptions,
    ) -> Result<GxtbFixedDensityElectronicLedger> {
        let options = self.options(options);
        xtb_gxtb_fixed_density_full_ledger(&self.system.structure, &self.system, state, options)
    }

    /// Rebuild density-derived g-xTB sources from one restricted AO density.
    #[doc(hidden)]
    pub fn fixed_density_full_ledger_from_density(
        &self,
        density: ArrayView2<'_, Real>,
        options: &ScfOptions,
    ) -> Result<GxtbFixedDensityElectronicLedger> {
        let options = self.options(options);
        xtb_gxtb_fixed_density_full_ledger_from_density(
            &self.system.structure,
            &self.system,
            density,
            options,
        )
    }

    /// Execute a recovery run, optionally capturing overlap and final Fock matrices.
    #[cfg(feature = "gxtb-audit")]
    #[doc(hidden)]
    pub fn audit_run(
        &mut self,
        options: &ScfOptions,
        capture_hamiltonian: Option<bool>,
    ) -> Result<GxtbAuditResult> {
        let options = self.options(options);
        if self.state.is_none() {
            self.state = Some(ElectronicState::new(
                self.system.basis(),
                &self.system.structure,
            )?);
        }
        let state = self
            .state
            .as_mut()
            .expect("audit state was installed immediately before execution");
        let (mut raw, matrices) = xtb_singlepoint_with_runtime_impl(
            &self.system.structure,
            &self.system,
            state,
            options,
            &mut self.work,
            capture_hamiltonian,
        )?;
        let gradient = raw.gradient.take();
        let stress = raw.stress.take();
        Ok(GxtbAuditResult {
            energy: energy_from_raw(raw),
            gradient,
            stress,
            matrices,
        })
    }

    /// Replay the captured periodic derivative inputs through this prepared system.
    #[cfg(feature = "gxtb-audit")]
    pub fn replay_periodic_derivatives(
        &self,
        input: &crate::xtb::singlepoint::GxtbPeriodicDerivativeReplayInput,
        options: &ScfOptions,
    ) -> Result<crate::xtb::singlepoint::GxtbPeriodicDerivativeTrace> {
        crate::xtb::singlepoint::xtb_gxtb_replay_periodic_derivative_ledger(
            &self.system.structure,
            &self.system,
            input,
            self.options(options),
        )
    }

    pub fn optimize(&mut self, settings: &OptimizationSettings) -> Result<OptimizationResult> {
        let mut structure = self.system.structure.clone();
        let result = xtb_optimize(&self.system, &mut structure, settings)?;
        self.replace_structure(structure, StateReuse::Reset)?;
        Ok(result)
    }

    pub fn has_solvation(&self) -> bool {
        self.system.has_solvation()
    }

    pub fn has_interactions(&self) -> bool {
        self.system.has_interactions()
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

    /// Borrow the prepared normal-basis overlap without allocating or consuming the geometry.
    pub fn overlap(&self) -> &Array2<Real> {
        self.system.overlap()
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
            Error::InvalidInput("g-xTB calculation has no accepted electronic state".to_string())
        })
    }

    pub fn reset_state(&mut self) {
        self.state = None;
    }

    pub fn add_interaction(&mut self, interaction: Box<dyn InteractionType>) {
        self.system.add_interaction(interaction);
    }
}

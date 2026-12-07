//! Prepared g-xTB calculation session.
//!
//! Geometry products and the accepted electronic state have separate ownership.
//! Normal operations return only requested observables; audit snapshots explicitly
//! allocate copies. The configured backend policy applies to every session operation.

#![deny(missing_docs)]

mod density;
mod fixed_curvature;
pub(super) use fixed_curvature::{InteractionCurvature, NuclearPotentialResponse, RamanWeights, RAMAN_PAIRS};
mod fock_response;
mod restart;
#[cfg(test)]
mod restart_tests;
use restart::IndependentState;
pub use restart::GxtbImageRestart;
pub use fock_response::{
    GxtbExchangeMixedDerivative, GxtbFockResponse, GxtbPotentialAndExchangeMixedDerivative,
    GxtbPotentialSectorMixedDerivative, GxtbTbAesMixedDerivative, GxtbUnrestrictedFockResponse,
};
pub use density::{CpuDensityRequest, GxtbCpuDensityEvaluation};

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
use std::sync::{Mutex, OnceLock};

use super::method::Gxtb;
use super::model::GxtbClassicalEnergyComponents;
use super::system::{GxtbD4SummarySource, GxtbSystem};

/// Recovery-only output from one concrete g-xTB session execution.
#[cfg(feature = "gxtb-audit")]
#[derive(Debug)]
pub struct GxtbAuditResult {
    /// Scalar energy in Hartree and the SCF convergence report.
    pub energy: EnergyResult,
    /// Requested Cartesian gradient, shape `(natoms, 3)`, in Hartree/Bohr.
    pub gradient: Option<Array2<Real>>,
    /// Unnormalized deformation derivative, shape `(3, 3)`, in Hartree.
    pub stress: Option<Array2<Real>>,
    /// Explicitly requested copies of overlap and optional final Fock matrices.
    pub matrices: Option<ElectronicMatrices>,
}

/// Prepared g-xTB calculation with one restart state and reusable work.
///
/// Supported periodic execution is Gamma-only (k = 0), with one electronic
/// state per simulation cell. Real-space images do not add k-point support.
/// Explicit sampled dispatch is a local experimental prototype outside this contract.
///
/// Construct with [`Gxtb::prepare`]. A completed SCF can be unconverged; inspect
/// [`EnergyResult::convergence`] before consuming its state for physical analysis.
/// Numerical errors can leave partially updated restart data. Reset the state to
/// request a fresh guess after an error. Geometry replacement has the stronger
/// transactional guarantee documented on [`Self::replace_structure`].
pub struct GxtbCalculation {
    method: Gxtb,
    system: GxtbSystem,
    state: OnceLock<ElectronicState>,
    density_components: OnceLock<Box<super::PreparedSystem>>,
    pending_state: Mutex<Option<ElectronicState>>,
    /// Set when `pending_state` is a CPU state that still lacks virtual
    /// orbitals; [`Self::state`] solves them with these options on first access.
    orbital_completion: Mutex<Option<ScfOptions>>,
    last_total_energy: Mutex<Option<EnergyResult>>,
    work: SinglepointExecutionRuntime,
    diagnostics_valid: std::sync::atomic::AtomicBool,
    solve_generation: u64,
    independent_reference: Option<IndependentState>,
    independent_restore: bool,
    periodic: Option<super::GxtbPeriodicCalculation>,
}

/// Independent device snapshot of a bulk Gamma-point nuclear response.
#[cfg(feature = "webgpu")]
pub struct ResidentNuclearGradient {
    /// Device that owns both buffers.
    pub device: wgpu::Device,
    /// Queue on which the producer submitted the response.
    pub queue: wgpu::Queue,
    /// Interleaved high and low f32 words. Row zero is the sentinel (1, 0).
    /// The next 3N rows contain Cartesian energy gradients in Hartree/Bohr.
    /// The final nine rows contain the extensive strain derivative in Hartree.
    pub rows: wgpu::Buffer,
    /// Five u32 words: SCF convergence, SCF error, exchange, source and physical errors.
    /// Consumers must require [1, 0, 0, 0, 0], the sentinel, and finite gradient words.
    pub status: wgpu::Buffer,
    /// Device generation. Zero identifies the initial gradient of a new force session.
    pub generation: wgpu::Buffer,
    /// Number of atoms in input order.
    pub natoms: usize,
}

/// An exclusive fixed-cell force session. Each submission reads the bound device trial.
#[cfg(feature="webgpu")]
pub struct ResidentForceTrajectory {
    context:Box<crate::scf::f32_native::WebGpuContext>,
    dispersion:crate::scf::f32_native::PeriodicD4,
    trial:crate::scf::f32_native::PeriodicTrialIntegrals,
    gradient:ResidentNuclearGradient,
    submission_failed: bool,
    reference_density: Option<wgpu::Buffer>,
}

/// Initial electronic density for each fixed-cell force evaluation.
#[cfg(feature = "webgpu")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ForceRestart {
    /// Continue from the preceding accepted electronic state.
    Continue,
    /// Restore the initial accepted density before every evaluation.
    Independent,
}
#[cfg(feature="webgpu")]
impl ResidentForceTrajectory {
    /// The bound output packet. Its initial contents describe the reference geometry.
    pub fn gradient(&self) -> &ResidentNuclearGradient { &self.gradient }
    /// Submit SCF and analytic response. Consume the force only if all device status checks pass.
    pub fn submit(&mut self)->Result<&ResidentNuclearGradient> {
        if self.submission_failed {
            return Err(Error::InvalidInput("resident force trajectory has a failed submission".into()));
        }
        self.submission_failed = true;
        self.context.submit_trial_force(&self.trial,&self.dispersion,&self.gradient,self.reference_density.as_ref())?;
        self.submission_failed = false;
        Ok(&self.gradient)
    }
    /// Return the application transfer counters when the runtime records telemetry.
    pub fn telemetry(&self)->Option<crate::diagnostics::WebGpuTelemetrySnapshot> {self.context.lifetime_telemetry()}

    /// Check device and submission errors after the caller waits for completion.
    pub fn check_device(&self) -> Result<()> { self.context.check_trajectory_device() }
}

impl GxtbCalculation {
    /// Bind fixed-cell Cartesian coordinates in bohr and a sticky failure flag.
    /// Supply three high/low f32 pairs per atom, tightly packed or interleaved with velocity pairs.
    #[cfg(feature="webgpu")]
    pub fn into_force_trajectory(mut self:Box<Self>,trial:&wgpu::Buffer,failure:&wgpu::Buffer,restart:ForceRestart)->Result<ResidentForceTrajectory> {
        let gradient=self.resident_nuclear_gradient()?;
        let mut trial=self.work.bind_trial(trial,failure)?;
        let (context,dispersion)=self.work.take_force_context()?;
        trial.bind_certificate(&context,&gradient,failure)?;
        let reference_density = (restart == ForceRestart::Independent).then(|| context.capture_force_reference()).transpose()?;
        Ok(ResidentForceTrajectory{context,dispersion,trial,gradient,submission_failed:false,reference_density})
    }
    /// Evaluate nuclear derivatives of the current accepted restricted bulk state on its device.
    #[cfg(feature = "webgpu")]
    pub fn resident_nuclear_gradient(&self) -> Result<ResidentNuclearGradient> {
        self.require_gamma_state()?;
        if !self.method.execution().scf.uses_resident_scf() {
            return Err(Error::InvalidInput("device nuclear gradient requires resident g-xTB SCF".into()));
        }
        if !self.diagnostics_valid.load(std::sync::atomic::Ordering::Relaxed)
            || self.last_total_energy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_none()
        {
            return Err(Error::InvalidInput("resident gradient requires a converged unchanged g-xTB state".into()));
        }
        self.work.resident_nuclear_gradient(self.system.prepared_structure())
    }

    pub(super) fn install_periodic(&mut self, periodic: Option<super::GxtbPeriodicCalculation>) {
        self.periodic = periodic;
    }

    fn require_gamma_state(&self) -> Result<()> {
        if self.periodic.is_some() {
            Err(Error::InvalidInput("this operation requires a Gamma state; sampled periodic states must retain their k-point layout".into()))
        } else {
            Ok(())
        }
    }

    fn periodic_controls(
        &self,
        options: &ScfOptions,
    ) -> Result<super::exchange::bloch::ScfControls> {
        self.temperature(options.electronic_temperature)?;
        if options.temperature_anneal.is_some()
            || options.external_electric_field.is_some()
            || options.initial_magnetic_moments.is_some()
            || self.has_interactions()
            || self.has_solvation()
        {
            return Err(Error::InvalidInput("sampled periodic execution requires fixed temperature and no auxiliary field/interactions".into()));
        }
        Ok(super::exchange::bloch::ScfControls {
            max_iterations: options.max_iter,
            energy_tolerance: options.energy_tolerance,
            residual_tolerance: options.density_tolerance.min(1e-6),
            history: 6,
        })
    }

    pub(crate) fn from_system(
        method: Gxtb,
        system: GxtbSystem,
        #[cfg(feature = "webgpu")] context: Option<crate::scf::f32_native::WebGpuContext>,
    ) -> Self {
        #[allow(unused_mut)]
        let mut work = SinglepointExecutionRuntime::for_session();
        #[cfg(feature = "webgpu")]
        {
            work.webgpu = context;
        }
        Self {
            method,
            system,
            state: OnceLock::new(),
            density_components: OnceLock::new(),
            pending_state: Mutex::new(None),
            orbital_completion: Mutex::new(None),
            last_total_energy: Mutex::new(None),
            work,
            diagnostics_valid: std::sync::atomic::AtomicBool::new(false),
            solve_generation: 0,
            independent_reference: None,
            independent_restore: false,
            periodic: None,
        }
    }

    /// Whether the retained CPU state still awaits its virtual orbitals.
    pub(super) fn orbitals_deferred(&self) -> bool {
        self.orbital_completion
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    /// Retain a successful host SCF state. Range-I SCF returns only the occupied
    /// orbitals; such a state waits in `pending_state` until [`Self::state`]
    /// solves its virtual orbitals, so energy and gradient runs never pay for them.
    fn retain_solved_state(&mut self, state: Option<ElectronicState>, options: &ScfOptions) {
        if state.as_ref().is_some_and(ElectronicState::has_unsolved_orbitals) {
            self.state = OnceLock::new();
            *self
                .pending_state
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = state;
            *self
                .orbital_completion
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(options.clone());
        } else {
            self.state = state.map(OnceLock::from).unwrap_or_default();
        }
    }

    /// Read the accepted host state for a density-only consumer. A deferred
    /// state is read in place, without solving its virtual orbitals.
    pub(super) fn with_density_state<T>(
        &self,
        read: impl FnOnce(&ElectronicState) -> Result<T>,
    ) -> Result<Option<T>> {
        if self.state.get().is_none() && self.orbitals_deferred() {
            let pending = self
                .pending_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            return pending.as_ref().map(read).transpose();
        }
        self.state()?.map(read).transpose()
    }

    /// Move a deferred CPU state into `state` without solving its virtual orbitals,
    /// for an operation that immediately replaces it by a new SCF solution.
    /// Returns whether one was moved; SCF guesses need only its density.
    fn take_deferred_state(&mut self) -> bool {
        if self
            .orbital_completion
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .is_none()
        {
            return false;
        }
        if let Some(state) = self
            .pending_state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            self.state = OnceLock::from(state);
        }
        true
    }

    /// Solve the virtual orbitals of a deferred state from the physical Fock of
    /// its density: one fixed-density Fock build and one full eigensolve.
    fn complete_deferred_orbitals(
        &self,
        state: &mut ElectronicState,
        options: &ScfOptions,
    ) -> Result<()> {
        let ledger = self.fixed_density_full_ledger(state, options)?;
        let focks = ledger.matrices.hamiltonian.ok_or_else(|| {
            Error::Numerical("orbital completion has no physical Fock".into())
        })?;
        state.complete_orbitals(&focks, &ledger.matrices.overlap)
    }

    pub(crate) fn last_total_energy(&self) -> Option<Real> {
        self
            .last_total_energy
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref().map(|result| result.total)
    }

    pub(super) fn accepted_energy(&self) -> Result<EnergyResult> {
        self.last_total_energy.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone().ok_or_else(|| Error::InvalidInput("missing accepted nuclear reference".into()))
    }

    /// Read cumulative WebGPU counters owned by this calculation's work context.
    ///
    /// Enable `TB_DEBUG_WEBGPU_TELEMETRY=1` before the first GPU operation.
    /// `None` means instrumentation is disabled or no native GPU context has
    /// been created. Counts survive electronic resets and geometry replacement.
    /// They exclude work performed by independent property/optimization contexts.
    /// Taking a snapshot does not reset, consume or synchronize GPU state.
    /// See [`crate::WebGpuTelemetrySnapshot`] for byte boundaries.
    pub fn gpu_telemetry(&self) -> Option<crate::WebGpuTelemetrySnapshot> {
        self.work.gpu_telemetry()
    }

    /// Read scalar stopping evidence for the last completed resident solve.
    ///
    /// This never runs SCF or materializes orbitals. It synchronizes a 64-byte
    /// control payload and, when allocated, a 48-byte certificate payload.
    /// None precedes a solve or follows state/Hamiltonian mutation or an error.
    /// Historical DIIS RMS and current physical stationarity have distinct norms.
    pub fn resident_scf_diagnostics(&self) -> Result<Option<super::GxtbResidentScfDiagnostics>> {
        if !self
            .diagnostics_valid
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return Ok(None);
        }
        #[cfg(feature = "webgpu")]
        {
            let Some(context) = self.work.gxtb_preparation_context() else {
                return Ok(None);
            };
            context
                .read_gxtb_resident_scf_diagnostics(self.solve_generation)
                .map_err(|error| {
                    self.diagnostics_valid
                        .store(false, std::sync::atomic::Ordering::Relaxed);
                    error
                })
        }
        #[cfg(not(feature = "webgpu"))]
        {
            Ok(None)
        }
    }

    /// Logical bytes in the cached periodic response buffers, including W.
    ///
    /// This excludes borrowed SCF inputs, allocator overhead and readback staging.
    /// It is an allocation footprint, distinct from process RSS or physical VRAM.
    /// Reading it performs no GPU synchronization. `None` means no resident
    /// periodic response has been prepared for the current geometry.
    pub fn gpu_response_storage_bytes(&self) -> Option<u64> {
        #[cfg(feature = "webgpu")]
        {
            self.work
                .gxtb_preparation_context()?
                .gxtb_resident_response_storage_bytes()
        }
        #[cfg(not(feature = "webgpu"))]
        {
            None
        }
    }

    /// Resolve the final electronic temperature as kT in Hartree.
    ///
    /// The native g-xTB default is zero. Explicit kT must be finite and nonnegative.
    pub fn temperature(&self, temperature: ElectronicTemperature) -> Result<Real> {
        temperature.resolve(&self.system)
    }

    /// Return the stable human-readable method label.
    pub const fn method_name(&self) -> &'static str {
        "g-xTB"
    }

    /// Return the active dispersion family without constructing any cache.
    pub fn dispersion_kind(&self) -> DispersionKind {
        self.system.dispersion_kind()
    }

    /// Return the selected dispersion model's static label.
    pub fn dispersion_model_name(&self) -> &'static str {
        self.system.dispersion_model_name()
    }

    /// Evaluate the geometry/pre-SCF subtotal in Hartree without changing state.
    ///
    /// This includes atomic increments, prepared repulsion and charge-independent
    /// dispersion/interactions. Electronic SCF terms are evaluated by [`Self::energy`].
    pub fn classical_energy(&self) -> Result<Real> {
        self.system.classical_energy(&self.system.structure)
    }

    /// Evaluate named geometry/pre-SCF contributions in Hartree without running SCF.
    pub fn classical_components(&self) -> Result<GxtbClassicalEnergyComponents> {
        self.system.classical_components(&self.system.structure)
    }

    /// Evaluate revD4 pair and ATM energies in Hartree for an explicit electronic state.
    ///
    /// The state is borrowed and remains unchanged. Returns an error when D3 is
    /// selected or the state cannot supply the required atomic charge channel.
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

    /// Validate model reference occupations and resolved spin before restart import.
    pub fn validate_restart_reference(
        &self,
        state: &ElectronicState,
        moments: Option<&[Real]>,
    ) -> Result<()> {
        crate::xtb::singlepoint::validate_restart_reference(
            &self.system.structure,
            &self.system,
            state,
            moments,
        )
    }

    /// Seed the restart wavefunction from one restricted or two unrestricted AO density blocks.
    pub fn set_initial_density(
        &mut self,
        density: &[Array2<Real>],
        moments: Option<&[Real]>,
    ) -> Result<()> {
        self.require_gamma_state()?;
        let state = crate::xtb::singlepoint::seed_restart_density(
            &self.system.structure,
            &self.system,
            density,
            moments,
        )?;
        self.replace_state(state)
    }

    /// Report optional properties supported by the prepared physical method.
    pub fn capabilities(&self) -> PropertyCapabilities {
        let mut caps = self.system.capabilities();
        if self.periodic.is_none()
            && self.system.structure.periodic == mctc::io::PeriodicBoundary::None
            && self.system.interactions.supports_quadratic_charge()
            && self.system.dispersion.scf_d4().is_some()
        {
            caps.molecular_polarizability = true;
            caps.analytical_dipole_derivatives = true;
        }
        caps
    }

    fn options(&self, options: &ScfOptions) -> ScfOptions {
        let mut options = options.clone();
        options.gxtb_execution = self.method.execution().clone();
        options.gxtb_adapter = self.method.adapter().clone();
        options
    }

    /// Run SCF and return scalar energies in Hartree, leaving matrices in this session.
    ///
    /// Reuses the current state as a guess and prepared work where compatible.
    /// `options` owns numerical convergence controls; the method owns backend choice.
    /// An `Ok` result can report nonconvergence when the iteration budget is exhausted.
    pub fn energy(&mut self, options: &ScfOptions) -> Result<EnergyResult> {
        if self.periodic.is_some() {
            let controls = self.periodic_controls(options)?;
            let kt = self.temperature(options.electronic_temperature)?;
            return self
                .periodic
                .as_mut()
                .unwrap()
                .energy_at_temperature(&controls, kt);
        }
        self.diagnostics_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
        self.solve_generation = self.solve_generation.saturating_add(1);
        let options = self.options(options);
        let (mut state, resident_restart) = self.take_evaluation_state()?;
        self.work.defer_resident_state = true;
        self.work.resident_restart = resident_restart;
        let result = run_energy(
            &self.system,
            &self.system.structure,
            &mut state,
            &mut self.work,
            &options,
        );
        self.clear_independent_density();
        self.diagnostics_valid
            .store(result.is_ok(), std::sync::atomic::Ordering::Relaxed);
        self.work.defer_resident_state = false;
        self.work.resident_restart = false;
        if result.is_ok() && self.work.resident_state_pending() {
            *self
                .pending_state
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = state;
        } else if result.is_ok() {
            self.retain_solved_state(state, &options);
        } else if !resident_restart {
            self.state = state.map(OnceLock::from).unwrap_or_default();
        }
        *self
            .last_total_energy
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = result
            .as_ref()
            .ok()
            .filter(|e| e.convergence.converged)
            .cloned();
        // A failed device restart may have overwritten its previous generation.
        // Its unmaterialized host matrices must never become externally visible.
        result
    }

    /// Accept a force-quality SCF state for successive property requests at this geometry.
    pub fn energy_for_properties(&mut self, options: &ScfOptions) -> Result<EnergyResult> {
        // Some resident periodic layouts support scalar energies only.
        let options = self.options(options);
        self.work.defer_gradient = self.periodic.is_none()
            && crate::xtb::singlepoint::resident_periodic_response_requested(
                self.structure(), &self.system, &options,
            ).is_ok();
        let result = self.energy(&options);
        self.work.defer_gradient = false;
        result
    }

    /// Return the gradient and volume-normalized stress of the accepted property state.
    pub fn retained_derivatives(&mut self) -> Result<(Array2<Real>, Array2<Real>)> {
        if let Some(periodic) = &mut self.periodic {
            let response = periodic.accepted_response()?;
            let stress = crate::xtb::result::normalized_stress(&response.deformation_derivative, periodic.structure())?;
            return Ok((response.gradient, stress));
        }
        if self.last_total_energy().is_none() || !self.diagnostics_valid.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(Error::InvalidInput("derivatives require an unchanged converged state".into()));
        }
        // Bulk resident derivatives consume device matrices directly. A deferred
        // CPU state already holds the occupied orbitals the derivatives need.
        if self.system.structure.periodic == mctc::io::PeriodicBoundary::None
            && !self.orbitals_deferred()
        {
            self.state()?;
        }
        let state = self.state.get_mut().or_else(|| self.pending_state.get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner).as_mut())
            .ok_or_else(|| Error::InvalidInput("missing accepted electronic state".into()))?;
        crate::xtb::singlepoint::retained_gxtb_derivatives(
            self.system.prepared_structure(), &self.system, state, &mut self.work,
        )
    }

    /// Run SCF and evaluate analytical Cartesian energy derivatives.
    ///
    /// The row-major gradient has shape `(natoms, 3)` in Hartree/Bohr; forces are
    /// its negative. For periodic cells `stress` is normalized in Hartree/Bohr^3;
    /// `deformation_derivative` retains the extensive strain derivative in Hartree.
    /// Required response products are prepared according to method capability.
    pub fn gradient(&mut self, options: &ScfOptions) -> Result<GradientResult> {
        if self.periodic.is_some() {
            let controls = self.periodic_controls(options)?;
            let kt = self.temperature(options.electronic_temperature)?;
            return self
                .periodic
                .as_mut()
                .unwrap()
                .gradient_at_temperature(&controls, kt);
        }
        self.diagnostics_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
        self.solve_generation = self.solve_generation.saturating_add(1);
        let options = self.options(options);
        let (mut state, resident_restart) = self.take_evaluation_state()?;
        self.work.defer_resident_state = true;
        self.work.resident_restart = resident_restart;
        let result = run_gradient(
            &self.system,
            &self.system.structure,
            &mut state,
            &mut self.work,
            &options,
        );
        self.clear_independent_density();
        self.diagnostics_valid
            .store(result.is_ok(), std::sync::atomic::Ordering::Relaxed);
        self.work.defer_resident_state = false;
        self.work.resident_restart = false;
        if result.is_ok() && self.work.resident_state_pending() {
            *self
                .pending_state
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = state;
        } else if result.is_ok() {
            self.retain_solved_state(state, &options);
        } else if !resident_restart {
            self.state = state.map(OnceLock::from).unwrap_or_default();
        }
        *self
            .last_total_energy
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = result
            .as_ref()
            .ok()
            .filter(|g| g.energy.convergence.converged)
            .map(|g| g.energy.clone());
        result
    }

    /// Request the analytical g-xTB nuclear Hessian in Hartree/Bohr².
    pub fn nuclear_hessian(&mut self, options: &ScfOptions) -> Result<Array2<Real>> {
        Ok(self.nuclear_orbital_response(options)?.into_derivatives().0)
    }

    pub(super) fn cpu_nuclear_response(&self) -> bool {
        use super::scf::IterationPolicy;
        self.structure().periodic == mctc::io::PeriodicBoundary::None
            && self.method.execution().scf == IterationPolicy::CpuF64
    }

    /// Evaluate the sealed stationary root without changing its SCF state.
    /// Only the root-search owner can call this after independent qualification.
    pub(super) fn stationary_gradient(
        &self,
        energy: &EnergyResult,
        options: &ScfOptions,
    ) -> Result<GradientResult> {
        let options = self.options(options);
        if !energy.convergence.converged || !energy.total.is_finite() {
            return Err(Error::InvalidInput(
                "stationary gradient needs a converged energy".into(),
            ));
        }
        let state = self
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing stationary state".into()))?;
        let evaluated =
            self.evaluate_cpu_density(&state.density, &options, CpuDensityRequest::Energy)?;
        let error = (evaluated.total_energy - energy.total).abs();
        if !error.is_finite() || error > options.energy_tolerance {
            return Err(Error::Numerical(format!(
                "stationary scalar energy changed on replay: {error:e}"
            )));
        }
        // Refresh all density-derived sources on a private working state.
        // The sealed density, coefficients, native occupations and certificate stay intact.
        let mut working = state.clone();
        working.qat = evaluated.state.qat;
        working.qsh = evaluated.state.qsh;
        working.dpat = evaluated.state.dpat;
        working.qpat = evaluated.state.qpat;
        let (gradient, sigma) = crate::xtb::singlepoint::xtb_gxtb_stationary_derivatives(
            self.system.prepared_structure(),
            &self.system,
            &working,
            &options,
        )?;
        let stress = if let Some(lattice) = self.structure().lattice.as_ref() {
            let volume = lattice.vectors.determinant().abs();
            if !volume.is_finite() || volume <= Real::EPSILON {
                return Err(Error::InvalidInput(
                    "periodic stress requires a finite nonzero cell volume".into(),
                ));
            }
            &sigma / volume
        } else {
            sigma.clone()
        };
        Ok(GradientResult {
            energy: energy.clone(),
            gradient,
            stress: Some(stress),
            deformation_derivative: Some(sigma),
        })
    }

    /// Evaluate both the analytical nuclear gradient `(natoms, 3)` in Hartree/Bohr
    /// and the extensive affine deformation derivative `dE/dε` `(3, 3)` in Hartree
    /// at the current converged SCF state without mutating the calculation session.
    pub(crate) fn stationary_nuclear_gradient_and_sigma(
        &self,
        options: &ScfOptions,
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        let mut options = self.options(options);
        options.gxtb_execution = crate::xtb::gxtb::scf::ExecutionPolicy::cpu_reference();
        #[allow(unused_mut)]
        let mut runtime = SinglepointExecutionRuntime::for_session();
        #[cfg(feature = "webgpu")]
        if let Some(context) = self.work.gxtb_preparation_context() {
            runtime.webgpu = Some(context.fork_session());
        }
        let state = self
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing stationary state".into()))?;
        let has_multipoles = state
            .qsh
            .first()
            .is_some_and(|q| q.iter().any(|&v| v != 0.0))
            || state
                .dpat
                .first()
                .is_some_and(|d| d.iter().any(|&v| v != 0.0))
            || state
                .qpat
                .first()
                .is_some_and(|q| q.iter().any(|&v| v != 0.0));
        if has_multipoles {
            return crate::xtb::singlepoint::xtb_gxtb_nuclear_derivatives_at_state_with_runtime(
                self.system.prepared_structure(),
                &self.system,
                &state,
                &options,
                &mut runtime,
            );
        }
        let structure = self.system.prepared_structure();
        let model = self.method.model_for_structure(structure)?;
        let prepared = self
            .system
            .prepared_components(structure, super::ResponseLevel::Energy)?
            .ok_or_else(|| Error::InvalidInput("missing prepared g-xTB geometry".into()))?;
        let scf_integrals = if !prepared.scf_integrals.overlap.is_empty() {
            &prepared.scf_integrals
        } else {
            &self.density_component_geometry(&model)?.scf_integrals
        };
        let refreshed = model.fixed_density_wavefunction_from_density_channels(
            structure,
            &prepared.acp_basis,
            scf_integrals,
            &state.density,
        )?;
        let mut working = state.clone();
        working.qat = refreshed.qat;
        working.qsh = refreshed.qsh;
        working.dpat = refreshed.dpat;
        working.qpat = refreshed.qpat;
        crate::xtb::singlepoint::xtb_gxtb_nuclear_derivatives_at_state_with_runtime(
            structure,
            &self.system,
            &working,
            &options,
            &mut runtime,
        )
    }

    /// Prepare a new `GxtbCalculation` for a displaced structure, selecting energy-only or
    /// gradient response tables according to `need_gradient`.
    #[cfg(all(test, feature = "webgpu"))]
    pub(crate) fn prepare_for_structure_with_response(
        &self,
        structure: Structure,
        need_gradient: bool,
    ) -> Result<Self> {
        let response = if need_gradient {
            super::ResponseLevel::Gradient
        } else {
            super::ResponseLevel::Energy
        };
        self.method
            .clone()
            .with_response_level(response)
            .prepare(structure)
    }

    /// Run SCF and return atom-resolved Hartree energies in input atom order.
    ///
    /// This explicitly enables the decomposition pass. Electronic matrices stay in
    /// the session; no state snapshot accompanies the returned observables.
    pub fn atomic_energies(&mut self, options: &ScfOptions) -> Result<AtomicEnergyResult> {
        self.require_gamma_state()?;
        self.diagnostics_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let options = self.options(options);
        if !self.take_deferred_state() {
            self.state()?;
        }
        let mut state = self.state.take();
        let result = run_atomic_energies(
            &self.system,
            &self.system.structure,
            &mut state,
            &mut self.work,
            &options,
        );
        if result.is_ok() {
            self.retain_solved_state(state, &options);
        } else {
            self.state = state.map(OnceLock::from).unwrap_or_default();
        }
        result
    }

    /// Compute the molecular electric dipole moment (in atomic units, $e \cdot a_0$) from the
    /// solved `g-xTB` state, running SCF first if needed.
    pub fn dipole_moment(&mut self, options: &ScfOptions) -> Result<[Real; 3]> {
        self.require_gamma_state()?;
        if self.system.structure.periodic != mctc::io::PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "molecular dipole moment is unavailable for periodic systems".into(),
            ));
        }
        if self.last_total_energy().is_none() || self.with_density_state(|_| Ok(()))?.is_none() {
            let res = self.energy(options)?;
            if !res.convergence.converged {
                return Err(Error::Numerical(
                    "SCF did not converge for dipole_moment".into(),
                ));
            }
        }
        self.with_density_state(|state| self.dipole_from_state(state))?
            .ok_or_else(|| Error::InvalidInput("missing g-xTB state after SCF".into()))
    }

    fn dipole_from_state(&self, state: &ElectronicState) -> Result<[Real; 3]> {
        let has_dipoles = state
            .dpat
            .first()
            .is_some_and(|d| d.iter().any(|&v| v != 0.0))
            || state
                .qat
                .first()
                .is_some_and(|q| q.iter().any(|&v| v != 0.0));
        if has_dipoles {
            let qat = state.qat.first().ok_or_else(|| {
                Error::InvalidInput("molecular dipole requires atomic charges".into())
            })?;
            let dpat = state.dpat.first().ok_or_else(|| {
                Error::InvalidInput("molecular dipole requires atomic dipoles".into())
            })?;
            return Ok(crate::electronic::mulliken::get_molecular_dipole_moment(
                &self.system.structure,
                qat,
                dpat,
            ));
        }
        let structure = self.system.prepared_structure();
        let model = self.method.model_for_structure(structure)?;
        let prepared = self
            .system
            .prepared_components(structure, super::ResponseLevel::Energy)?
            .ok_or_else(|| Error::InvalidInput("missing prepared g-xTB geometry".into()))?;
        let scf_integrals = if !prepared.scf_integrals.overlap.is_empty() {
            &prepared.scf_integrals
        } else {
            &self.density_component_geometry(&model)?.scf_integrals
        };
        let refreshed = model.fixed_density_wavefunction_from_density_channels(
            structure,
            &prepared.acp_basis,
            scf_integrals,
            &state.density,
        )?;
        let qat = refreshed.qat.first().ok_or_else(|| {
            Error::InvalidInput("molecular dipole requires atomic charges".into())
        })?;
        let dpat = refreshed.dpat.first().ok_or_else(|| {
            Error::InvalidInput("molecular dipole requires atomic dipoles".into())
        })?;
        Ok(crate::electronic::mulliken::get_molecular_dipole_moment(
            &self.system.structure,
            qat,
            dpat,
        ))
    }

    /// Evaluate a supported response with independent work and the method's backend policy.
    ///
    /// Molecular response uses the converged state. Excitations use the STDA package.
    pub fn property(
        &mut self,
        request: PropertyRequest,
        options: &ScfOptions,
    ) -> Result<PropertyResult> {
        self.require_gamma_state()?;
        match request {
            PropertyRequest::MolecularPolarizability => {
                return Ok(PropertyResult::MolecularPolarizability(
                    self.polarizability(options)?,
                ));
            }
            PropertyRequest::DipoleDerivatives => {
                return Ok(PropertyResult::DipoleDerivatives(
                    self.analytical_dipole_derivatives(options)?,
                ));
            }
            _ => {}
        }
        let options = self.options(options);
        #[allow(unused_mut)]
        let mut work = SinglepointExecutionRuntime::for_session();
        #[cfg(feature = "webgpu")]
        if let Some(context) = self.work.gxtb_preparation_context() {
            work.webgpu = Some(context.fork_session());
        }
        // A deferred host state is a complete SCF guess without virtual orbitals.
        let deferred = self.orbitals_deferred();
        let pending = self
            .pending_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let restart = self.state.get().or(pending.as_ref().filter(|_| deferred));
        crate::xtb::common::PreparedXtbSystem::compute_property_with_runtime(
            &self.system,
            &self.system.structure,
            request,
            Some(&options),
            &mut work,
            restart,
        )
    }

    /// Evaluate the electronic-only fixed-density g-xTB component ledger.
    #[doc(hidden)]
    pub fn fixed_density_electronic_ledger(
        &self,
        state: &ElectronicState,
        options: &ScfOptions,
    ) -> Result<GxtbFixedDensityElectronicLedger> {
        self.require_gamma_state()?;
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
        self.require_gamma_state()?;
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
        self.require_gamma_state()?;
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
        self.require_gamma_state()?;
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
        self.require_gamma_state()?;
        self.diagnostics_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let options = self.options(options);
        if !self.take_deferred_state() {
            self.state()?;
        }
        if self.state.get().is_none() {
            self.state = OnceLock::from(ElectronicState::new(
                self.system.basis(),
                &self.system.structure,
            )?);
        }
        let state = self.state.get_mut().expect("audit state initialized above");
        validate_state(state, self.system.basis(), &self.system.structure)?;
        let (mut raw, matrices) = xtb_singlepoint_with_runtime_impl(
            &self.system.structure,
            &self.system,
            state,
            options.clone(),
            &mut self.work,
            capture_hamiltonian,
        )?;
        let solved = self.state.take();
        self.retain_solved_state(solved, &options);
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
    pub fn evaluate_periodic_derivatives(
        &self,
        input: &crate::xtb::singlepoint::GxtbPeriodicDerivativeInput,
        options: &ScfOptions,
    ) -> Result<crate::xtb::singlepoint::GxtbPeriodicDerivativeTrace> {
        self.require_gamma_state()?;
        crate::xtb::singlepoint::xtb_gxtb_replay_periodic_derivative_ledger(
            &self.system.structure,
            &self.system,
            input,
            self.options(options),
        )
    }

    /// Optimize geometry using the configured backend and install the final structure.
    ///
    /// The final restart slot is reset; the returned result owns the last gradient.
    /// An error leaves the active structure intact. Internal rebuilding rejects
    /// auxiliary interactions that cannot be reproduced for a trial geometry.
    pub fn optimize(&mut self, settings: &OptimizationSettings) -> Result<OptimizationResult> {
        if self.periodic.is_some() {
            self.periodic_controls(&settings.accuracy)?;
            let kt = self.temperature(settings.accuracy.electronic_temperature)?;
            let result = crate::xtb::optimization::optimize_sampled_periodic(
                &self.method,
                &self.system.structure,
                settings,
                kt,
            )?;
            self.replace_structure(result.structure.clone(), StateReuse::Reset)?;
            return Ok(result);
        }
        self.require_gamma_state()?;
        self.diagnostics_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let mut settings = settings.clone();
        settings.accuracy = self.options(&settings.accuracy);
        let mut structure = self.system.structure.clone();
        let result = xtb_optimize(&self.system, &mut structure, &settings)?;
        self.replace_structure(structure, StateReuse::Reset)?;
        Ok(result)
    }

    /// Whether preparation installed a solvation model.
    pub fn has_solvation(&self) -> bool {
        self.system.has_solvation()
    }

    /// Whether auxiliary interactions are installed, including solvation terms.
    pub fn has_interactions(&self) -> bool {
        self.system.has_interactions()
    }

    /// Replace geometry transactionally while preserving model and backend configuration.
    ///
    /// Coordinates are in Bohr. Elements, atom order and periodic topology must
    /// match. `Preserve` also requires unchanged charge and unpaired-electron count;
    /// accepted electronic matrix allocations are moved through the update unchanged.
    /// Preparation failure leaves active geometry/state intact. `Reset` drops state
    /// after successful replacement. Device resources can be reused for the next run.
    pub fn replace_structure(&mut self, structure: Structure, reuse: StateReuse) -> Result<()> {
        self.diagnostics_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
        validate_replacement_topology(&self.system.structure, &structure, reuse)?;
        let periodic_replacement = if self.periodic.is_some() {
            Some(self.method.clone().prepare_periodic(
                structure.clone(),
                self.method.periodic_sampling().expect("sampled method"),
            )?)
        } else {
            None
        };
        #[cfg(feature = "webgpu")]
        if let Some(context) = self.work.gxtb_preparation_context() {
            context.begin_gxtb_geometry_update();
        }
        let replacement = (|| -> Result<_> {
            let pending = self
                .pending_state
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            validate_replacement_state(
                self.state.get().or(pending.as_ref()),
                &self.system,
                &structure,
                reuse,
            )?;
            let mut interaction_cache = crate::container::ContainerCache::new();
            self.system
                .interactions
                .update(&structure, &mut interaction_cache)?;
            let next_system = if let Some(periodic) = &periodic_replacement {
                periodic.shared_system(&structure)?
            } else {
                self.method.prepare_system(
                    structure,
                    #[cfg(feature = "webgpu")]
                    self.work.gxtb_preparation_context(),
                )?
            };
            Ok((next_system, interaction_cache))
        })();
        let (mut next_system, interaction_cache) = match replacement {
            Ok(replacement) => replacement,
            Err(error) => {
                #[cfg(feature = "webgpu")]
                if let Some(context) = self.work.gxtb_preparation_context() {
                    context.abort_gxtb_geometry_update();
                }
                return Err(error);
            }
        };
        // All fallible preparation completed. Commit the inactive prepared-output
        // slot before moving the new system into the calculation.
        #[cfg(feature = "webgpu")]
        if let Some(context) = self.work.gxtb_preparation_context() {
            context.commit_gxtb_geometry_update();
        }
        std::mem::swap(&mut self.system.interactions, &mut next_system.interactions);
        self.system = next_system;
        self.periodic = periodic_replacement;
        self.density_components.take();
        *self
            .last_total_energy
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.work.replace_geometry(interaction_cache);
        if reuse == StateReuse::Reset {
            self.reset_state();
        }
        Ok(())
    }

    /// Borrow the input-order structure without copying coordinate storage.
    pub fn structure(&self) -> &Structure {
        &self.system.structure
    }

    pub(super) fn prepared_nuclear_structure(&self) -> &Structure {
        self.system.prepared_structure()
    }

    /// Borrow the prepared, geometry-adapted normal AO basis and its mapping.
    pub fn basis(&self) -> &BasisSet {
        self.system.basis()
    }

    /// Number of electrons represented by the Hamiltonian at the input charge.
    pub fn electron_occupation(&self) -> Real {
        crate::scf::guess::reference_electron_occupation(&self.system.h0, self.basis(), self.structure())
    }

    /// Borrow the normal-basis overlap, reading device storage on the first explicit query.
    ///
    /// GPU readback failures are returned. Repeated queries borrow the same
    /// geometry-owned host cache and do not synchronize the device again.
    pub fn overlap(&self) -> Result<&Array2<Real>> {
        self.require_gamma_state()?;
        self.system.overlap(
            #[cfg(feature = "webgpu")]
            self.work.gxtb_preparation_context(),
        )
    }

    /// Borrow the normal-basis overlap if available.
    pub fn overlap_cached(&self) -> Option<&Array2<Real>> {
        self.overlap().ok()
    }

    /// Evaluate the retained electron density (or spin density) at Cartesian points in Bohr.
    pub fn evaluate_density_points(&self, points: &[[Real; 3]], spin: bool) -> Result<Vec<Real>> {
        self.with_density_state(|state| {
            crate::fields::evaluate_density_points(
                &self.system.structure,
                self.system.basis(),
                state,
                points,
                spin,
            )
        })?
        .ok_or_else(|| {
            Error::InvalidInput("g-xTB state is empty; run energy() or gradient() first".into())
        })
    }

    /// Evaluate one signed molecular orbital at Cartesian points in Bohr.
    pub fn evaluate_orbital_points(
        &self,
        points: &[[Real; 3]],
        spin: usize,
        band: usize,
    ) -> Result<Vec<Real>> {
        let state = self.state()?.ok_or_else(|| {
            Error::InvalidInput("g-xTB state is empty; run energy() or gradient() first".into())
        })?;
        crate::fields::evaluate_orbital_points(
            &self.system.structure,
            self.system.basis(),
            state,
            points,
            spin,
            band,
        )
    }

    /// Copy reference occupations and total atomic charges without reading device matrices.
    pub fn atomic_field_data(&self) -> Result<Option<(Vec<Real>, Vec<Real>)>> {
        self.require_gamma_state()?;
        let copy = |state: &ElectronicState| -> Result<(Vec<Real>, Vec<Real>)> {
            let charges = state.qat.first().ok_or_else(|| {
                Error::InvalidInput("atomic charge channel is unavailable".into())
            })?;
            if charges.len() != self.system.structure.natoms || state.n0at.len() != charges.len() {
                return Err(Error::InvalidInput(
                    "atomic field metadata does not match geometry".into(),
                ));
            }
            Ok((state.n0at.clone(), charges.to_vec()))
        };
        if let Some(state) = self.state.get() {
            return copy(state).map(Some);
        }
        let pending = self
            .pending_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending.as_ref().map(copy).transpose()
    }

    /// Whether matrix data from a retained GPU state still awaits host readback.
    pub fn has_pending_matrices(&self) -> bool {
        !self.orbitals_deferred()
            && self
                .pending_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_some()
    }

    /// Retain the accepted AO density on its owning GPU without host publication.
    #[cfg(feature = "webgpu")]
    pub fn resident_density(&self) -> Result<Option<crate::fields::ResidentDensity>> {
        self.require_gamma_state()?;
        let Some(context) = self.work.gxtb_preparation_context() else { return Ok(None); };
        if !self.diagnostics_valid.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(Error::InvalidInput("resident density requires an accepted unchanged GPU state".into()));
        }
        if self.state.get().is_none() {
            if let Some(snapshot) = context.density_snapshot()? { return Ok(Some(snapshot)); }
        }
        let state = self.state.get().ok_or_else(|| Error::InvalidInput("accepted density has no matrix owner".into()))?;
        context.density_from_host(&state.density).map(Some)
    }

    /// Compute spin-expectation and broken-symmetry diagnostics ($\langle S^2 \rangle$, ideal $S(S+1)$,
    /// and $\Delta\langle S^2 \rangle$) for the retained electronic state, if present.
    pub fn spin_contamination(&self) -> Result<Option<crate::electronic::SpinContamination>> {
        self.require_gamma_state()?;
        if self.state.get().is_some() || self.orbitals_deferred() {
            let overlap = self.overlap()?;
            return self.with_density_state(|state| state.spin_contamination(overlap));
        }
        let pending = self
            .pending_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(state) = pending.as_ref() else {
            return Ok(None);
        };
        if state.nspin == 1 {
            let n_el: Real = if !state.nel.is_empty() && state.nel[0].is_finite() {
                state.nel.iter().copied().sum()
            } else {
                state.focc[0].iter().copied().sum()
            };
            return crate::electronic::SpinContamination::restricted(n_el)
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "restricted spin contamination requires a finite non-negative electron count"
                            .into(),
                    )
                })
                .map(Some);
        }
        #[cfg(feature = "webgpu")]
        {
            let context = self.work.gxtb_preparation_context().ok_or_else(|| {
                Error::InvalidInput("pending electronic state has no device owner".into())
            })?;
            let tr_pa_s_pb_s = context.read_gxtb_resident_spin_overlap_trace()?;
            let nalpha: Real = if state.nel.len() >= 2 && state.nel[0].is_finite() {
                state.nel[0]
            } else {
                state.focc[0].iter().copied().sum()
            };
            let nbeta: Real = if state.nel.len() >= 2 && state.nel[1].is_finite() {
                state.nel[1]
            } else {
                state.focc[1].iter().copied().sum()
            };
            crate::electronic::SpinContamination::from_populations_and_overlap_trace(
                nalpha,
                nbeta,
                tr_pa_s_pb_s,
            )
            .ok_or_else(|| {
                Error::Numerical(
                    "resident spin overlap trace or electron counts are non-finite".into(),
                )
            })
            .map(Some)
        }
        #[cfg(not(feature = "webgpu"))]
        {
            drop(pending);
            let Some(state) = self.state()? else {
                return Ok(None);
            };
            let overlap = self.overlap()?;
            state.spin_contamination(overlap).map(Some)
        }
    }

    /// Flip the local spin polarization on `atoms` in-place in the retained electronic state
    /// to seed a broken-symmetry (BS) SCF calculation.
    ///
    /// Also updates the structure's target `num_unpaired` (`|N_\alpha - N_\beta|`) inferred from
    /// the flipped magnetization. When the retained state is GPU-resident (`pending_state`),
    /// swaps the flipped AO density blocks directly on-device without host matrix readback.
    pub fn flip_atom_spins(&mut self, atoms: &[usize]) -> Result<()> {
        self.require_gamma_state()?;
        #[cfg(feature = "webgpu")]
        if self.state.get().is_none() && !self.orbitals_deferred() {
            let mut pending = self
                .pending_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(state) = pending.as_mut() {
                let context = self.work.gxtb_preparation_context().ok_or_else(|| {
                    Error::InvalidInput("pending electronic state has no device owner".into())
                })?;
                let flip_mask = state.flip_atom_spin_populations(atoms)?;
                context.flip_gxtb_resident_atom_spins(&state.ao_to_atom, &flip_mask)?;
                let new_unpaired = state.nuhf.abs().round().max(0.0) as usize;
                drop(pending);
                self.diagnostics_valid
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                *self
                    .last_total_energy
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                self.system.structure.num_unpaired = new_unpaired;
                return Ok(());
            }
        }
        let new_unpaired = {
            let state = self.state_mut()?.ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB calculation has no accepted electronic state to flip".into(),
                )
            })?;
            state.flip_atom_spins(atoms)?;
            state.nuhf.abs().round().max(0.0) as usize
        };
        self.system.structure.num_unpaired = new_unpaired;
        Ok(())
    }

    /// Borrow the last completed SCF state, materializing resident matrices once.
    ///
    /// A CPU SCF returns only its occupied orbitals; the first query solves the
    /// virtual orbitals from the physical Fock of the accepted density.
    /// GPU readback and orbital-completion failures are returned and may be
    /// retried. Repeated successful queries borrow the cached matrices without
    /// synchronization or cloning.
    /// `None` precedes the first operation and follows export or reset. Convergence
    /// remains an explicit property of the last operation's result.
    pub fn state(&self) -> Result<Option<&ElectronicState>> {
        self.require_gamma_state()?;
        if let Some(state) = self.state.get() {
            return Ok(Some(state));
        }
        let mut pending = self
            .pending_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(state) = pending.as_mut() {
            let completion = self
                .orbital_completion
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if let Some(options) = completion {
                self.complete_deferred_orbitals(state, &options)?;
                let state = pending.take().expect("pending state held under its lock");
                *self
                    .orbital_completion
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                assert!(
                    self.state.set(state).is_ok(),
                    "one materializer owns the pending state"
                );
                return Ok(self.state.get());
            }
            #[cfg(feature = "webgpu")]
            {
                let context = self.work.gxtb_preparation_context().ok_or_else(|| {
                    self.diagnostics_valid
                        .store(false, std::sync::atomic::Ordering::Relaxed);
                    Error::InvalidInput("pending electronic state has no device owner".into())
                })?;
                context
                    .read_gxtb_resident_orbitals(|densities, coefficients, canonical_levels| {
                        let bytes = state.density[0].len() * std::mem::size_of::<f32>();
                        let nspin = state.density.len();
                        if densities.len() != nspin
                            || coefficients.len() != nspin
                            || densities.iter().any(|d| d.len() != bytes)
                            || coefficients.iter().any(|c| c.len() != bytes)
                        {
                            return Err(Error::InvalidInput(
                                "resident orbital readback extent changed".into(),
                            ));
                        }
                        for data in densities.iter().chain(coefficients.iter()).copied() {
                            if !data
                                .chunks_exact(4)
                                .all(|value| bytemuck::pod_read_unaligned::<f32>(value).is_finite())
                            {
                                return Err(Error::Numerical(
                                    "resident orbital readback is non-finite".into(),
                                ));
                            }
                        }
                        if let Some(levels) = canonical_levels {
                            if levels.len() != state.emo.len() {
                                return Err(Error::Numerical(
                                    "canonical orbital energies channel count mismatch".into(),
                                ));
                            }
                            for (emo, level_bytes) in state.emo.iter_mut().zip(levels.iter()) {
                                if level_bytes.len() != emo.len() * std::mem::size_of::<f32>()
                                    || !level_bytes
                                        .chunks_exact(4)
                                        .all(|v| bytemuck::pod_read_unaligned::<f32>(v).is_finite())
                                {
                                    return Err(Error::Numerical(
                                        "canonical orbital energies have invalid extent or values"
                                            .into(),
                                    ));
                                }
                                for (target, value) in
                                    emo.iter_mut().zip(level_bytes.chunks_exact(4))
                                {
                                    *target = Real::from(bytemuck::pod_read_unaligned::<f32>(value));
                                }
                            }
                        }
                        for (matrix, data) in state
                            .density
                            .iter_mut()
                            .zip(densities.iter().copied())
                            .chain(state.coeff.iter_mut().zip(coefficients.iter().copied()))
                        {
                            for (target, value) in matrix.iter_mut().zip(data.chunks_exact(4)) {
                                *target = Real::from(bytemuck::pod_read_unaligned::<f32>(value));
                            }
                        }
                        for density in &mut state.density {
                            crate::scf::f32_native::symmetrize_device_matrix(density);
                        }
                        Ok(())
                    })
                    .map_err(|error| {
                        self.diagnostics_valid
                            .store(false, std::sync::atomic::Ordering::Relaxed);
                        error
                    })?;
            }
            #[cfg(not(feature = "webgpu"))]
            {
                let _ = state;
                return Err(Error::InvalidInput(
                    "resident state is unavailable on this target".into(),
                ));
            }
            #[cfg(feature = "webgpu")]
            {
                let state = pending.take().expect("pending state held under its lock");
                assert!(
                    self.state.set(state).is_ok(),
                    "one materializer owns the pending state"
                );
            }
        }
        Ok(self.state.get())
    }

    /// Edit the restart state in place without copying matrix storage.
    ///
    /// Keep every spin-channel shape and mapping consistent with the prepared basis.
    /// Structural compatibility is checked before the next SCF operation. For
    /// transactional import, edit an exported state and use [`Self::replace_state`].
    pub fn state_mut(&mut self) -> Result<Option<&mut ElectronicState>> {
        self.end_independent_evaluations();
        self.diagnostics_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
        *self
            .last_total_energy
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.state()?;
        Ok(self.state.get_mut())
    }

    /// Validate and move an external restart state into this session.
    ///
    /// Atom, shell, AO and spin-channel layouts must match preparation. This call
    /// clones no electronic matrix; rejection preserves the previous state.
    pub fn replace_state(&mut self, state: ElectronicState) -> Result<()> {
        self.require_gamma_state()?;
        self.diagnostics_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
        validate_state(&state, self.system.basis(), &self.system.structure)?;
        self.end_independent_evaluations();
        self.state = OnceLock::from(state);
        *self
            .pending_state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .orbital_completion
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_total_energy
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        Ok(())
    }

    /// Move out the restart state, retaining prepared geometry and work buffers.
    ///
    /// The next operation starts from a fresh guess unless a state is imported.
    /// Materializes pending device matrices first and returns any readback error.
    pub fn take_state(&mut self) -> Result<ElectronicState> {
        self.end_independent_evaluations();
        self.diagnostics_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
        *self
            .last_total_energy
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.state()?;
        self.state.take().ok_or_else(|| {
            Error::InvalidInput("g-xTB calculation has no accepted electronic state".to_string())
        })
    }

    /// Drop the restart state and retain prepared geometry and reusable work.
    pub fn reset_state(&mut self) {
        self.end_independent_evaluations();
        if let Some(periodic) = &mut self.periodic {
            periodic.reset_state();
        }
        self.diagnostics_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
        self.state = OnceLock::new();
        *self
            .pending_state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .orbital_completion
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_total_energy
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Install an auxiliary interaction and invalidate interaction-dependent caches.
    ///
    /// The interaction moves into the session. Its cache is prepared on the next
    /// operation, while the electronic state remains available as a restart guess.
    pub fn add_interaction(&mut self, interaction: Box<dyn InteractionType>) {
        self.end_independent_evaluations();
        self.diagnostics_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
        *self
            .last_total_energy
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.system.add_interaction(interaction);
        self.work.invalidate_interactions();
    }
}

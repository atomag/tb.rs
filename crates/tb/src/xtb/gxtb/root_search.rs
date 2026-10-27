//! Fixed-geometry CPU root protection.
//!
//! SCF solves a stationarity equation. It supplies no ordering between distinct
//! roots. This owner preserves a qualified incumbent while an independent
//! candidate is solved, then commits the complete candidate session only after
//! qualification and a resolved energy decrease. The resulting invariant is
//! E_selected <= E_previous for a fixed Hamiltonian and spin sector.
//!
//! Primary SCF follows the existing path exactly. Certification and exploration
//! are explicit, lazy work; their cost is recorded separately. This API does
//! not certify a global ground state or change the default SCF algorithm.

#![deny(missing_docs)]

mod qualify;
mod real_stability;
pub use real_stability::{CpuRealStabilitySpace, CpuRealStabilityOptions, CpuRealStabilityReport, CpuRealStabilityTrial, CpuRealStabilityStatus, CpuOrbitalRecoveryOptions, CpuOrbitalRecoveryTrial};
mod spectral;
mod thermal;
pub use thermal::CpuRootThermalTrialReport;

use super::scf::{IterationPolicy, OneElectronPolicy};
use super::{Gxtb, GxtbCalculation};
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::scf::types::{InitialGuess, ScfGxtbPeriodicPulay, ScfProgress, ScfProgressCallback};
use crate::xtb::{ElectronicTemperature, EnergyResult, ScfOptions};
use mctc::io::Structure;
use std::sync::{Arc, Mutex};

/// Fixed physical bounds retained from the CPU battery-root qualification.
pub const CPU_ROOT_PHYSICAL_TOLERANCE: f64 = 1e-8;
/// Independent fresh restart cap, also reserved within each candidate budget.
pub const CPU_ROOT_RESTART_CYCLES: usize = 8;

/// Explicit initial-state hypothesis for one isolated candidate.
pub enum CpuRootSeed {
    /// Repeat the original configured cold initial guess.
    Configured,
    /// Use a zero-charge initial guess, preserving configured magnetic moments.
    ZeroCharge,
    /// Use explicitly supplied atom moments as an initial guess only.
    /// A nonzero local pattern can expand a restricted singlet to an
    /// unrestricted representation with the SAME alpha/beta populations.
    MagneticMoments(Vec<f64>),
    /// Move an external state into the independent candidate as a guess.
    Restart(ElectronicState),
    /// Explicitly expand a restricted singlet to two coherent spin channels.
    /// The supplied orbitals and densities may follow a verified orbital
    /// instability. Alpha/beta electron counts and zero temperature are fixed.
    /// This changes the variational representation only; selection still needs
    /// a resolved energy decrease and independent physical qualification.
    SpinExpandedRestart(ElectronicState),
}

/// Independent checks on one logical spin density.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuRootSpinCheck {
    /// Logical spin channel, zero based.
    pub spin: usize,
    /// Maximum absolute physical F P S - S P F element.
    pub commutator_max: f64,
    /// Frobenius norm of the metric-whitened Aufbau density difference.
    pub projector_error: f64,
    /// Frobenius norm of the metric-whitened P - C f C^T difference.
    pub representation_error: f64,
    /// Absolute particle-number error against retained native populations.
    pub electron_error: f64,
}

/// Physical checks on the retained state and a separate ordinary-DIIS restart.
/// Construction is private. This certifies a stationary root in the stated
/// numerical limits; orbital stability and global energy ordering are separate.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuRootCertificate {
    /// Requested energy-change bound in Hartree; never changed by qualification.
    pub energy_threshold: f64,
    /// Requested returned-state Fock bound in Hartree; never changed here.
    pub fock_threshold: f64,
    /// Physical commutator, metric projector, and representation bound.
    pub physical_tolerance: f64,
    /// Explicit real-orbital stability evidence. Initial stationarity checks
    /// leave this NotAssessed; a converged SCF alone cannot set it to stable.
    pub real_stability: CpuRealStabilityStatus,
    /// Original state checks against the complete physical Fock.
    pub state: Vec<CpuRootSpinCheck>,
    /// Independent restarted state checks against its own physical Fock.
    pub restart: Vec<CpuRootSpinCheck>,
    /// Restart iterations, charged to the explicit work record.
    pub restart_cycles: usize,
    /// Absolute total-energy difference on the independent restart, Hartree.
    pub restart_energy_error: f64,
    /// Largest metric density difference between the two states.
    pub restart_density_error: f64,
    /// Simultaneous terminal restart energy change, Hartree.
    pub terminal_energy_change: f64,
    /// Simultaneous terminal restart returned-state Fock RMS, Hartree.
    pub terminal_fock_rms: f64,
    sealed: (),
}

/// Work beyond the unchanged primary solve. No matrices are stored here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CpuRootWork {
    /// Completed SCF cycles for explicitly requested derivative evaluations.
    pub derivative_cycles: usize,
    /// Independent derivative geometry preparations.
    pub derivative_preparations: usize,
    /// Completed primary SCF macrocycles.
    pub primary_cycles: usize,
    /// Completed candidate macrocycles, including rejected candidates.
    pub candidate_cycles: usize,
    /// Completed independent qualification-restart macrocycles.
    pub restart_cycles: usize,
    /// Independent candidate geometry preparations.
    pub candidate_preparations: usize,
    /// Independent qualification-restart geometry preparations.
    pub restart_preparations: usize,
    /// Attempted explicit fixed-density physical-Fock checks.
    pub physical_fock_checks: usize,
    /// Failed numerical/input/qualification operations. Completed work remains counted.
    pub errored_operations: usize,
}

impl CpuRootWork {
    /// Sum of recorded completed SCF cycles; an error may interrupt a cycle.
    pub fn completed_cycles(self) -> usize {
        self.primary_cycles
            .saturating_add(self.derivative_cycles)
            .saturating_add(self.candidate_cycles)
            .saturating_add(self.restart_cycles)
    }
}

/// Outcome of an isolated root attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuRootDecision {
    /// Successful primary retained without exploring another solver.
    PrimaryPreserved,
    /// First qualified root adopted after primary failure.
    Recovered,
    /// A qualified candidate with a resolved lower energy was adopted.
    Improved,
    /// Candidate SCF did not converge within its allocated cycles.
    Nonconverged,
    /// SCF-converged candidate cannot improve the incumbent energy.
    NotLower,
    /// Candidate failed a physical, sector, or independent-restart check.
    Unqualified,
    /// Candidate preparation or SCF returned an explicit numerical/input error.
    Error,
}

/// Small report; candidate matrices are either committed or dropped.
#[derive(Debug, Clone)]
pub struct CpuRootTrialReport {
    /// Selection decision.
    pub decision: CpuRootDecision,
    /// Result retained before an attempted change, including its convergence status.
    pub previous: Option<EnergyResult>,
    /// Candidate result, including explicit nonconvergence when applicable.
    pub candidate: Option<EnergyResult>,
    /// Present only when candidate qualification completed successfully.
    pub certificate: Option<CpuRootCertificate>,
    /// Independent candidate plus restart cycle allocation.
    pub cycle_budget: usize,
    /// Candidate and restart work charged to this call. Incumbent qualification is a separate explicit operation.
    pub work: CpuRootWork,
    /// Specific rejection/error explanation, when present.
    pub reason: Option<String>,
}

/// A fixed-Hamiltonian owner that keeps competing electronic states isolated.
///
/// A primary success performs no candidate preparation, physical-Fock rebuild,
/// occupied-projector diagonalization, or electronic-state clone here. Calling
/// `qualify_current` explicitly pays for the stronger physical certificate.
/// Candidate comparison requires that certificate and freezes geometry, method,
/// temperature, spin sector, and numerical accuracy across the comparison.
///
/// The accepted state has no mutable escape while protected. `into_calculation`
/// explicitly ends this contract for subsequent geometry/property workflows.
///
/// ```no_run
/// use tb::xtb::{Gxtb, ScfOptions};
/// use tb::xtb::gxtb::GxtbCpuRootSearch;
/// # fn run(structure: mctc::io::Structure) -> tb::error::Result<()> {
/// let options = ScfOptions { energy_threshold: 1e-11, density_threshold: 1e-12,
///     ..ScfOptions::default() };
/// let mut search = GxtbCpuRootSearch::new(Gxtb::default(), structure, options)?;
/// search.solve_primary()?;
/// let attempt = search.recover_if_needed(250)?; // additional budget, only on failure
/// search.qualify_current()?; // required before thermodynamic use or comparison
/// assert!(search.certificate().is_some());
/// # Ok(()) }
/// ```
///
/// ```compile_fail
/// # use tb::xtb::gxtb::GxtbCpuRootSearch;
/// fn invalidate_selected_root(search: &GxtbCpuRootSearch) {
///     search.calculation().reset_state(); // the protected session is immutable
/// }
/// ```
pub struct GxtbCpuRootSearch {
    method: Gxtb,
    options: ScfOptions,
    current: GxtbCalculation,
    primary_attempted: bool,
    primary_failure: Option<(bool, String)>,
    primary_history: Vec<ScfProgress>,
    result: Option<EnergyResult>,
    certificate: Option<CpuRootCertificate>,
    qualification_error: Option<String>,
    work: CpuRootWork,
    continuation: Option<CpuRootContinuation>,
}

mod continuation;
mod reference_recovery;
pub use continuation::{CpuRootContinuation, CpuRootReference, CPU_ROOT_CONTINUATION_DISTANCE_LIMIT};

impl GxtbCpuRootSearch {
    /// Prepare one CPU-f64, zero-temperature search with frozen physical controls.
    /// Existing orbital optimizers and temperature annealing are outside scope.
    #[inline]
    pub fn new(method: Gxtb, structure: Structure, options: ScfOptions) -> Result<Self> {
        validate_controls(&method, &options)?;
        let current = method.clone().prepare(structure)?;
        Ok(Self {
            method,
            options,
            current,
            primary_attempted: false,
            primary_failure: None,
            primary_history: Vec::new(),
            result: None,
            certificate: None,
            qualification_error: None,
            work: CpuRootWork::default(),
            continuation: None,
        })
    }

    /// Run the configured primary once, with exactly the existing SCF semantics.
    /// A converged SCF result is distinct from `certificate()`. Repeated reads
    /// perform no solve. A numerical error is retained and can be followed by
    /// an explicitly budgeted cold recovery when population metadata exists.
    #[inline]
    pub fn solve_primary(&mut self) -> Result<&EnergyResult> {
        if !self.primary_attempted {
            self.run_primary(&self.options.clone())?;
        }
        self.result.as_ref().ok_or_else(|| {
            match self.primary_failure.as_ref() {
                Some((true, reason)) => Error::Numerical(reason.clone()),
                Some((false, reason)) => Error::InvalidInput(reason.clone()),
                None => Error::InvalidInput("primary root solve previously failed".into()),
            }
        })
    }

    fn run_primary(&mut self, options: &ScfOptions) -> Result<()> {
        debug_assert!(!self.primary_attempted);
        self.primary_attempted = true;
        let history = Arc::new(Mutex::new(Vec::new()));
        let capture = history.clone();
        let callback = options.scf_progress.clone();
        let mut controls = options.clone();
        controls.scf_progress = Some(ScfProgressCallback::new(move |row| {
            capture.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(row);
            if let Some(callback) = &callback { callback.emit(row); }
        }));
        let result = observed_energy(&mut self.current, &controls, &mut self.work.primary_cycles);
        self.primary_history = std::mem::take(&mut *history.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner));
        match result {
            Ok(value) => {
                if !value.convergence.converged {
                    let terminal = self.primary_history.last();
                    self.primary_failure = Some((true, format!(
                        "SCF did not converge in {} iterations: total_energy={:.17e} Ha, finite_energy={}, terminal={terminal:?}",
                        value.convergence.iterations, value.total,
                        [value.total,value.electronic,value.pre_scf].iter().all(|v|v.is_finite()))));
                }
                self.result = Some(value);
                Ok(())
            }
            Err(error) => { self.record_primary_failure(&error); Err(error) }
        }
    }

    /// All completed primary macrocycles, including a finite failed trajectory.
    /// Reading this evidence performs no solve and never changes the incumbent.
    pub fn primary_history(&self) -> &[ScfProgress] { &self.primary_history }

    fn record_primary_failure(&mut self, error: &Error) {
        let recoverable = matches!(error, Error::Numerical(_) | Error::Convergence(_)
            | Error::ScfSolver(_) | Error::Linalg(_));
        self.work.errored_operations += 1;
        self.primary_failure = Some((recoverable, error.to_string()));
    }

    /// Original primary failure, retained after successful explicit recovery.
    pub fn primary_failure_reason(&self) -> Option<&str> {
        self.primary_failure.as_ref().map(|(_, reason)| reason.as_str())
    }

    fn prepare_explicit_candidate(&mut self) -> Result<()> {
        match self.solve_primary() {
            Ok(_) => Ok(()),
            Err(error) => {
                if !self.primary_failure.as_ref().is_some_and(|(recoverable, _)| *recoverable) {
                    return Err(error);
                }
                // A failed density is never reused here. Only its initialized
                // physical-sector metadata is needed to validate a cold trial.
                let state = self.current.state()?;
                if !state.is_some_and(|s| (s.nspin == 1 || s.nspin == 2)
                    && s.nel.len() == 2 && s.nel.iter().all(|v| v.is_finite() && *v >= 0.0)
                    && s.nel.iter().sum::<f64>() > 0.0) {
                    return Err(error);
                }
                Ok(())
            }
        }
    }

    /// Borrow the current scalar result without any work.
    #[inline]
    pub fn result(&self) -> Option<&EnergyResult> {
        self.result.as_ref()
    }
    /// Borrow a read-only session. No selected state or Hamiltonian can be edited.
    pub fn calculation(&self) -> &GxtbCalculation {
        &self.current
    }
    /// Borrow the cached independent certificate, if explicitly obtained.
    pub fn certificate(&self) -> Option<&CpuRootCertificate> {
        self.certificate.as_ref()
    }
    /// Cached physical-qualification failure for the current immutable state.
    pub fn qualification_error(&self) -> Option<&str> {
        self.qualification_error.as_deref()
    }
    /// Read cumulative work without resetting it.
    #[inline]
    pub fn work(&self) -> CpuRootWork {
        self.work
    }
    /// End root protection and move out the complete selected session.
    pub fn into_calculation(self) -> GxtbCalculation {
        self.current
    }

    /// Independently qualify the selected root and cache the certificate.
    /// This is explicit additional work, with unchanged accuracy and an eight-
    /// cycle restart cap. Failed qualification preserves the selected session.
    pub fn qualify_current(&mut self) -> Result<&CpuRootCertificate> {
        self.solve_primary()?;
        if let Some(reason) = &self.qualification_error {
            return Err(Error::Numerical(reason.clone()));
        }
        if self.certificate.is_none() {
            let result = self.result.as_ref().expect("primary result");
            let value = match qualify::certify(
                &self.current,
                result,
                &self.method,
                &self.options,
                CPU_ROOT_RESTART_CYCLES,
                &mut self.work,
            ) {
                Ok(value) => value,
                Err(error) => {
                    self.work.errored_operations += 1;
                    self.qualification_error = Some(error.to_string());
                    return Err(error);
                }
            };
            self.certificate = Some(value);
        }
        Ok(self.certificate.as_ref().expect("root certificate"))
    }

    /// Try one explicitly budgeted cold Pulay recovery after primary SCF failure
    /// or an explicitly observed physical-qualification failure.
    /// A primary success returns unchanged, with no hidden root search or extra
    /// certification. At least nine additional cycles must be allocated for an
    /// attempted recovery; the eight-cycle restart reserve is part of that budget.
    #[inline]
    pub fn recover_if_needed(&mut self, additional_cycles: usize) -> Result<CpuRootTrialReport> {
        self.prepare_explicit_candidate()?;
        if self.result.as_ref().is_some_and(|v| v.convergence.converged)
            && self.qualification_error.is_none() {
            return Ok(CpuRootTrialReport {
                decision: CpuRootDecision::PrimaryPreserved,
                previous: None,
                candidate: None,
                certificate: None,
                cycle_budget: 0,
                work: CpuRootWork::default(),
                reason: None,
            });
        }
        self.try_candidate(
            CpuRootSeed::Configured,
            Some(ScfGxtbPeriodicPulay::default()),
            additional_cycles,
        )
    }

    /// Solve and consider one candidate under the frozen Hamiltonian and accuracy.
    /// A converged incumbent must first be explicitly qualified. Higher/tied
    /// candidates are rejected before expensive certification. A competitive
    /// candidate must pass full physical checks and a fresh ordinary restart.
    /// No exception or rejection mutates the incumbent electronic session.
    pub fn try_candidate(
        &mut self,
        seed: CpuRootSeed,
        mixer: Option<ScfGxtbPeriodicPulay>,
        additional_cycles: usize,
    ) -> Result<CpuRootTrialReport> {
        if additional_cycles <= CPU_ROOT_RESTART_CYCLES {
            return Err(Error::InvalidInput(
                "candidate budget must include SCF and eight reserved restart cycles".into(),
            ));
        }
        self.prepare_explicit_candidate()?;
        if self.result.as_ref().is_some_and(|v| v.convergence.converged)
            && self.certificate.is_none()
            && self.qualification_error.is_none()
        {
            return Err(Error::InvalidInput(
                "qualify the incumbent before comparing electronic roots".into(),
            ));
        }
        let previous_energy = self.certificate.as_ref()
            .and_then(|_| self.result.as_ref().map(|v| v.total));
        let reference = self
            .current
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing reference populations".into()))?;
        let reference_spin = reference.nspin;
        let reference_nao = reference.density[0].nrows();
        let reference_populations = reference.nel.clone();
        let before = self.work;
        let mut report = CpuRootTrialReport {
            decision: CpuRootDecision::Error,
            previous: self.result.clone(),
            candidate: None,
            certificate: None,
            cycle_budget: additional_cycles,
            work: CpuRootWork::default(),
            reason: None,
        };
        let outcome = (|| -> Result<()> {
            let mut options = self.options.clone();
            let mut candidate_method = self.method.clone();
            let mut explicit_spin_expansion = false;
            options.gxtb_periodic_pulay = mixer;
            options.max_iterations = options
                .max_iterations
                .min(additional_cycles - CPU_ROOT_RESTART_CYCLES);
            let restart_seed = match seed {
                CpuRootSeed::Configured => None,
                CpuRootSeed::ZeroCharge => {
                    options.initial_guess = Some(InitialGuess::Zero);
                    None
                }
                CpuRootSeed::MagneticMoments(moments) => {
                    explicit_spin_expansion = reference_spin == 1
                        && moments.iter().any(|value| value.abs() > 1e-14);
                    if explicit_spin_expansion {
                        candidate_method = candidate_method.with_spin_polarization();
                    }
                    options.initial_magnetic_moments = Some(moments);
                    None
                }
                CpuRootSeed::Restart(state) => Some(state),
                CpuRootSeed::SpinExpandedRestart(state) => {
                    if reference_spin != 1 || state.nspin != 2
                        || reference_populations.len() != 2
                        || (reference_populations[0] - reference_populations[1]).abs() > 1e-8
                    {
                        return Err(Error::InvalidInput(
                            "spin-expanded restart requires a restricted singlet and two explicit spin channels".into(),
                        ));
                    }
                    let n = reference_nao;
                    if state.density.len() != 2 || state.coeff.len() != 2 || state.emo.len() != 2
                        || state.density.iter().chain(&state.coeff).any(|a| a.dim() != (n,n))
                        || state.emo.iter().any(|a| a.len() != n)
                    {
                        return Err(Error::InvalidInput("spin-expanded restart has an invalid orbital layout".into()));
                    }
                    explicit_spin_expansion = true;
                    candidate_method = candidate_method.with_spin_polarization();
                    Some(state)
                }
            };
            if let Some(state) = restart_seed.as_ref() {
                let expected_spin = if explicit_spin_expansion { 2 } else { reference_spin };
                if state.nspin != expected_spin
                    || state.nel != reference_populations
                    || state.kt != 0.0
                    || state
                        .density
                        .iter()
                        .chain(&state.coeff)
                        .chain(&state.dpat)
                        .chain(&state.qpat)
                        .any(|a| a.iter().any(|v| !v.is_finite()))
                    || state
                        .focc
                        .iter()
                        .chain(&state.emo)
                        .chain(&state.qat)
                        .chain(&state.qsh)
                        .any(|a| a.iter().any(|v| !v.is_finite()))
                {
                    return Err(Error::InvalidInput(
                        "candidate restart has invalid data or changes the fixed population sector"
                            .into(),
                    ));
                }
            }
            self.work.candidate_preparations += 1;
            let mut candidate = candidate_method.clone()
                .prepare(self.current.structure().clone())?;
            if let Some(state) = restart_seed {
                candidate.replace_state(state)?;
            }
            let result =
                observed_energy(&mut candidate, &options, &mut self.work.candidate_cycles)?;
            report.candidate = Some(result.clone());
            if !result.convergence.converged {
                report.decision = CpuRootDecision::Nonconverged;
                return Ok(());
            }
            let state = candidate
                .state()?
                .ok_or_else(|| Error::InvalidInput("missing candidate state".into()))?;
            let same_representation = state.nspin == reference_spin
                || (explicit_spin_expansion && reference_spin == 1 && state.nspin == 2);
            if !same_representation || state.nel != reference_populations {
                report.decision = CpuRootDecision::Unqualified;
                report.reason =
                    Some("candidate changes the retained spin/population sector".into());
                return Ok(());
            }
            if !result.total.is_finite() {
                return Err(Error::Numerical("nonfinite candidate energy".into()));
            }
            if previous_energy.is_some_and(|old| {
                !resolved_decrease(result.total, old, self.options.energy_threshold)
            }) {
                report.decision = CpuRootDecision::NotLower;
                return Ok(());
            }
            let certificate = match qualify::certify(
                &candidate,
                &result,
                &candidate_method,
                &options,
                CPU_ROOT_RESTART_CYCLES,
                &mut self.work,
            ) {
                Ok(certificate) => certificate,
                Err(error) => {
                    self.work.errored_operations += 1;
                    report.decision = CpuRootDecision::Unqualified;
                    report.reason = Some(error.to_string());
                    return Ok(());
                }
            };
            // Move the complete physical state AND its method/geometry caches.
            // The old owner is intact up to this commit, including on errors.
            // Retain the accepted representation for independent restarts,
            // continuation and derivatives. N_alpha and N_beta are unchanged.
            self.method = candidate_method;
            self.current = candidate;
            self.result = Some(result);
            self.certificate = Some(certificate.clone());
            self.qualification_error = None;
            self.continuation = None;
            report.certificate = Some(certificate);
            report.decision = if previous_energy.is_some() {
                CpuRootDecision::Improved
            } else {
                CpuRootDecision::Recovered
            };
            Ok(())
        })();
        if let Err(error) = outcome {
            self.work.errored_operations += 1;
            report.reason = Some(error.to_string());
        }
        report.work = work_delta(self.work, before);
        Ok(report)
    }
}

fn validate_controls(method: &Gxtb, options: &ScfOptions) -> Result<()> {
    if method.execution().one_electron != OneElectronPolicy::CpuF64
        || method.execution().scf != IterationPolicy::CpuF64
        || !matches!(
            options.electronic_temperature,
            ElectronicTemperature::MethodDefault | ElectronicTemperature::Explicit(0.0)
        )
        || options.temperature_anneal.is_some()
        || options.kdiis.enabled
        || options.auto_trah.enabled
        || options.trah.enabled
    {
        return Err(Error::InvalidInput(
            "root protection requires unshifted CPU-f64 zero-temperature g-xTB".into(),
        ));
    }
    if options.max_iterations == 0
        || !options.energy_threshold.is_finite()
        || options.energy_threshold <= 0.0
        || !options.density_threshold.is_finite()
        || options.density_threshold <= 0.0
    {
        return Err(Error::InvalidInput(
            "root protection requires positive finite accuracy and iteration controls".into(),
        ));
    }
    Ok(())
}

fn resolved_decrease(new: f64, old: f64, threshold: f64) -> bool {
    new.is_finite() && old.is_finite() && new < old && old - new > threshold
}

fn work_delta(a: CpuRootWork, b: CpuRootWork) -> CpuRootWork {
    CpuRootWork {
        derivative_cycles: a.derivative_cycles - b.derivative_cycles,
        derivative_preparations: a.derivative_preparations - b.derivative_preparations,
        primary_cycles: a.primary_cycles - b.primary_cycles,
        candidate_cycles: a.candidate_cycles - b.candidate_cycles,
        restart_cycles: a.restart_cycles - b.restart_cycles,
        candidate_preparations: a.candidate_preparations - b.candidate_preparations,
        restart_preparations: a.restart_preparations - b.restart_preparations,
        physical_fock_checks: a.physical_fock_checks - b.physical_fock_checks,
        errored_operations: a.errored_operations - b.errored_operations,
    }
}

fn observed_energy(
    calc: &mut GxtbCalculation,
    options: &ScfOptions,
    cycles: &mut usize,
) -> Result<EnergyResult> {
    let terminal = Arc::new(Mutex::new(None::<ScfProgress>));
    let capture = terminal.clone();
    let original = options.scf_progress.clone();
    let mut controls = options.clone();
    controls.scf_progress = Some(ScfProgressCallback::new(move |row| {
        *capture
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(row);
        if let Some(callback) = &original {
            callback.emit(row);
        }
    }));
    let result = calc.energy(&controls);
    let last = *terminal
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *cycles += result
        .as_ref()
        .map(|v| v.convergence.iterations)
        .unwrap_or_else(|_| last.map_or(0, |row| row.iteration));
    result
}

#[cfg(test)]
mod continuation_tests;
#[cfg(test)]
mod recovery_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn root_ordering_never_accepts_higher_tied_or_nonfinite_energy() {
        for value in [
            -9.0,
            -10.0,
            -10.0 - 1e-13,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(!resolved_decrease(value, -10.0, 1e-11));
        }
        assert!(resolved_decrease(-10.1, -10.0, 1e-11));
    }
}

use crate::electronic::ElectronicState;
use crate::scf::convergence::{ConvergenceCriteria, ConvergenceStatus};
use crate::scf::info::ScfInfo;
use crate::scf::potential::ScfPotentialScratch;
use crate::scf::solver::ScfEigensolver;
use std::fmt;
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
pub struct ScfProgress {
    pub iteration: usize,
    pub max_iterations: usize,
    pub electronic_temperature: f64,
    pub energy: f64,
    pub delta_e: f64,
    pub density_rmsd: f64,
    pub orbital_gradient: f64,
    pub status: ConvergenceStatus,
}

#[derive(Clone)]
pub struct ScfProgressCallback {
    callback: Arc<dyn Fn(ScfProgress) + Send + Sync + 'static>,
    orbital_gradient: bool,
}

impl ScfProgressCallback {
    pub fn new<F>(callback: F) -> Self
    where
        F: Fn(ScfProgress) + Send + Sync + 'static,
    {
        Self {
            callback: Arc::new(callback),
            orbital_gradient: true,
        }
    }

    /// Report host scalars without requesting an extra orbital-gradient calculation.
    /// The gradient field is zero unless the active solver already computes it.
    pub fn scalars<F>(callback: F) -> Self
    where
        F: Fn(ScfProgress) + Send + Sync + 'static,
    {
        Self {
            callback: Arc::new(callback),
            orbital_gradient: false,
        }
    }

    pub fn needs_orbital_gradient(&self) -> bool {
        self.orbital_gradient
    }

    pub fn emit(&self, progress: ScfProgress) {
        (self.callback)(progress);
    }
}

impl fmt::Debug for ScfProgressCallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScfProgressCallback")
            .finish_non_exhaustive()
    }
}

/// Experimental reduced-space algorithm used after a previous SCF orbital basis is captured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScfSubspaceAlgorithm {
    /// Plain Ritz projection.
    #[default]
    Ritz,
    /// Davidson augmentation with preconditioned residuals.
    Davidson,
    /// LOBPCG-style augmentation retaining previous search directions.
    Lobpcg,
}

/// Explicit reduced-subspace eigensolver settings.
#[derive(Debug, Clone, PartialEq)]
pub struct ScfSubspaceSettings {
    pub enabled: bool,
    pub extra_frontier: usize,
    pub min_iter: usize,
    pub full_period: usize,
    pub max_density_error: f64,
    pub max_residual: f64,
    pub algorithm: ScfSubspaceAlgorithm,
    pub davidson_block: usize,
    pub davidson_precond_shift: f64,
    pub davidson_min_vector_norm: f64,
    pub davidson_probe_factor: f64,
    pub lobpcg_max_cycles: usize,
    pub max_occupation_delta: f64,
    pub max_reduced_density_delta: f64,
    pub lobpcg_store_rejected: bool,
    pub max_aug_dim: Option<usize>,
    pub debug: bool,
}

impl Default for ScfSubspaceSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            extra_frontier: 24,
            min_iter: 2,
            full_period: 4,
            max_density_error: 1.0e-3,
            max_residual: 1.0e-8,
            algorithm: ScfSubspaceAlgorithm::Ritz,
            davidson_block: 64,
            davidson_precond_shift: 1.0e-3,
            davidson_min_vector_norm: 1.0e-10,
            davidson_probe_factor: 8.0,
            lobpcg_max_cycles: 3,
            max_occupation_delta: 1.0e-8,
            max_reduced_density_delta: 1.0e-8,
            lobpcg_store_rejected: false,
            max_aug_dim: None,
            debug: false,
        }
    }
}

/// Policy for the periodic g-xTB translation-sector eigensolver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScfTranslationBlockPolicy {
    /// Use translation sectors only for a roundoff-invariant overlap, Fock
    /// and density. A broken iterate permanently selects the canonical route.
    #[default]
    Automatic,
    /// Request the same exact-only route without detailed matrix diagnostics.
    Enabled,
    /// Explicitly permit symmetry-constrained Reynolds projection and emit
    /// detailed diagnostics. This can change the physical SCF trajectory.
    ForcedDiagnostic,
    /// Retain the canonical full-matrix route.
    Disabled,
}

/// Per-calculation selection of optional SCF execution algorithms.
///
/// The library never consults process environment variables for these choices.
#[derive(Debug, Clone, PartialEq)]
pub struct ScfExecutionPolicy {
    /// Allow the hard-PBC GFN2 policy to auto-promote standard SCF into WIP AutoTRAH.
    pub allow_wip_trah_auto_promotion: bool,
    /// Apply hard-PBC TRAH parameter normalization when the model is eligible.
    pub hard_pbc_trah_policy: bool,
    /// Permit index-range generalized eigensolves.
    pub range_i_enabled: bool,
    /// Periodic g-xTB translation-block selection.
    pub translation_blocks: ScfTranslationBlockPolicy,
    /// Reduced-subspace eigensolver settings.
    pub subspace: ScfSubspaceSettings,
}

impl Default for ScfExecutionPolicy {
    fn default() -> Self {
        Self {
            allow_wip_trah_auto_promotion: false,
            hard_pbc_trah_policy: true,
            range_i_enabled: true,
            translation_blocks: ScfTranslationBlockPolicy::Automatic,
            subspace: ScfSubspaceSettings::default(),
        }
    }
}

/// Explicit periodic full-Fock Pulay mixing for zero-temperature CPU g-xTB.
///
/// Banerjee, Suryanarayana and Pask, Chem. Phys. Lett. 647 (2016), 31-35,
/// arXiv:1512.01604, equations (2)-(5). Linear steps alternate with damped
/// Anderson extrapolation; the Hamiltonian, occupations and stopping criteria
/// are unchanged. `None` in the SCF configuration retains released DIIS.
///
/// ```
/// use tb::{scf::ScfGxtbPeriodicPulay, xtb::ScfOptions};
/// let options = ScfOptions {
///     gxtb_periodic_pulay: Some(ScfGxtbPeriodicPulay::new(3, 0.2).unwrap()),
///     ..ScfOptions::default()
/// };
/// assert_eq!(options.gxtb_periodic_pulay.unwrap().interval(), 3);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScfGxtbPeriodicPulay {
    interval: usize,
    mixing: f64,
}

impl ScfGxtbPeriodicPulay {
    /// Construct an explicit mixing policy. The interval must be positive and
    /// the mixing fraction finite and in (0, 1]. Interval one and fraction one
    /// reproduce the legacy extrapolation, including its startup damping.
    pub fn new(interval: usize, mixing: f64) -> crate::error::Result<Self> {
        if interval == 0 || !mixing.is_finite() || mixing <= 0.0 || mixing > 1.0 {
            return Err(crate::error::Error::InvalidInput(
                "periodic Pulay requires interval >= 1 and finite mixing in (0, 1]".into(),
            ));
        }
        Ok(Self { interval, mixing })
    }

    /// Number of macrocycles between Pulay extrapolations.
    pub fn interval(self) -> usize {
        self.interval
    }

    /// Mixing fraction for periodic linear and extrapolation steps.
    pub fn mixing(self) -> f64 {
        self.mixing
    }
}

impl Default for ScfGxtbPeriodicPulay {
    fn default() -> Self {
        Self {
            interval: 3,
            mixing: 0.2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScfSettings {
    /// Convergence criteria
    pub convergence: ConvergenceCriteria,
    /// Mixer type and settings
    pub mixer: MixerSettings,
    /// Initial guess type
    pub initial_guess: InitialGuess,
    /// Optional atom-resolved physical spin populations for a cold initial guess.
    /// Use alpha-majority populations with a sum that agrees with the structure's unpaired count.
    pub initial_magnetic_moments: Option<Vec<f64>>,
    /// Temporary AO-MO virtual level shift.
    pub level_shift: Option<f64>,
    /// Optional periodic full-Fock Pulay. CPU g-xTB at zero temperature only;
    /// incompatible with orbital optimizers and level shifting. No auto-retry.
    pub gxtb_periodic_pulay: Option<ScfGxtbPeriodicPulay>,
    /// Electronic temperature for smearing
    pub temperature: f64,
    /// Generalized eigensolver used for AO diagonalization.
    pub eigensolver: ScfEigensolver,
    /// Whether to build the energy-weighted density matrix on SCF exit.
    pub build_xmat: bool,
    /// Whether to collect SCF diagnostic information such as dipole history.
    pub collect_info: bool,
    /// Whether to collect full dry SCF macrocycle trace snapshots.
    pub collect_macrocycle_traces: bool,
    /// Optional in-memory restart wavefunction for SCF warm-starts.
    pub restart_wfn: Option<ElectronicState>,
    /// Optional Cartesian electric field in atomic units.
    pub external_electric_field: Option<[f64; 3]>,
    /// Project equivalent disconnected AO-block state variables during SCF.
    pub symmetrize_blocks: bool,
    /// Include SCF-only stabilizer interactions in this SCF run.
    pub include_stabilizers: bool,
    /// DIIS acceleration in occupied-virtual orbital-rotation space.
    pub kdiis: ScfKdiisSettings,
    /// WIP automatic switch monitor for trust-region augmented-Hessian SCF.
    ///
    /// The default is disabled. Enable only for targeted TRAH diagnostics.
    pub auto_trah: ScfAutoTrahSettings,
    /// WIP trust-region augmented-Hessian orbital-rotation SCF controls.
    ///
    /// The default is disabled. Direct enablement is an explicit experimental
    /// opt-in by the caller.
    pub trah: ScfTrahSettings,
    /// Explicit optional-algorithm execution policy.
    pub execution: ScfExecutionPolicy,
    /// Optional callback for per-iteration SCF convergence progress.
    pub progress_callback: Option<ScfProgressCallback>,
}

#[derive(Debug, Clone)]
pub struct ScfKdiisSettings {
    /// Enable diagonalization-free KDIIS orbital-rotation updates.
    pub enabled: bool,
    /// Maximum number of KDIIS history vectors.
    pub max_vectors: usize,
    /// First one-based macrocycle on which KDIIS may replace diagonalization.
    pub start_iteration: usize,
    /// Maximum norm of a single KDIIS orbital-rotation step.
    pub max_rotation_norm: f64,
    /// Guard on the sum of absolute DIIS coefficients.
    pub coefficient_cap: f64,
    /// Ridge added to the KDIIS B matrix.
    pub ridge: f64,
    /// Minimum orbital-energy gap used by the diagonal preconditioner.
    pub min_gap: f64,
}

impl Default for ScfKdiisSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            max_vectors: 8,
            start_iteration: 3,
            max_rotation_norm: 0.25,
            coefficient_cap: 64.0,
            ridge: 1.0e-14,
            min_gap: 1.0e-6,
        }
    }
}

/// Automatic switch controls for trust-region augmented-Hessian SCF.
///
/// Status: WIP. AutoTRAH is currently an experimental convergence accelerator.
/// Hard spin-polarized GFN2 periodic systems can exercise the implementation,
/// but analysis on Fe3O4, Ce2O3, and MnO2 showed false-convergence risk when an
/// accepted orbital rotation is followed by exact zero energy and density
/// deltas without a stable standard-SCF restart. Keep this disabled for
/// production unless the caller is deliberately running TRAH diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScfAutoTrahSettings {
    /// Enable ORCA-style automatic TRAH activation monitoring.
    ///
    /// This is experimental and remains opt-in. The hard-PBC production policy
    /// also requires `ScfExecutionPolicy::allow_wip_trah_auto_promotion` before it may
    /// auto-enable this setting.
    pub enabled: bool,
    /// First one-based macrocycle on which TRAH may be called.
    pub min_iterations: usize,
    /// Number of recent gradient samples used for the log-linear fit.
    pub interpolation_points: usize,
    /// Minimum decades of log10 gradient decrease expected over the fit window.
    pub trigger_decades: f64,
}

impl Default for ScfAutoTrahSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            min_iterations: 20,
            interpolation_points: 10,
            trigger_decades: 1.125,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScfTrahOrbitalUpdate {
    /// Truncated Taylor expansion of the orbital-rotation exponential.
    Taylor,
    /// Cayley transform of the anti-symmetric orbital-rotation generator.
    Cayley,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScfTrahInactiveMOs {
    /// Leave equal-occupation orbital subspaces in the rotated basis.
    NotSet,
    /// Canonicalize equal-occupation orbital subspaces after the rotation.
    Canonical,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScfTrahPreconditioner {
    /// Use no Davidson preconditioner beyond the raw residual direction.
    None,
    /// Use the diagonal orbital-gap Hessian approximation.
    Diag,
    /// Build an exact selected Hessian block from sigma vectors.
    Full,
}

/// Trust-region augmented-Hessian orbital-rotation SCF controls.
///
/// Status: WIP. These controls expose the current ORCA-like TRAH experiment for
/// targeted diagnostics and development. The implementation includes
/// AO-basis sigma, trust-radius acceptance, retries, and Cayley rotations, but
/// hard-PBC convergence behavior is not yet reliable enough to promote as a
/// production default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScfTrahSettings {
    /// Enable trust-region augmented-Hessian orbital-rotation updates from cycle start.
    ///
    /// This direct switch is an explicit caller opt-in to the WIP TRAH path.
    pub enabled: bool,
    /// Maximum reduced Davidson subspace dimension / micro-iteration count.
    pub max_reduced_dimension: usize,
    /// Number of Davidson start vectors.
    pub nstart: usize,
    /// Relative Davidson residual threshold multiplier.
    pub tol_fac_micro: f64,
    /// Minimum Davidson residual threshold.
    pub min_tol_micro: f64,
    /// Gradient norm below which unrestricted Newton-Raphson behavior is allowed.
    pub quadratic_region_start: f64,
    /// Initial orbital-rotation trust radius.
    pub trust_radius: f64,
    /// Lower bisection bound for augmented-Hessian gradient scaling.
    pub alpha_min: f64,
    /// Upper bisection bound for augmented-Hessian gradient scaling.
    pub alpha_max: f64,
    /// Orbital-gradient convergence target for TRAH.
    pub gradient_tolerance: f64,
    /// Accepted orbital-rotation step norm target for TRAH convergence.
    pub step_tolerance: f64,
    /// Minimum orbital-energy gap used by diagonal sigma/preconditioning.
    pub min_gap: f64,
    /// Add white noise to Davidson start vectors.
    pub randomize: bool,
    /// Use a deterministic pseudo-random sequence for Davidson start noise.
    pub pseudo_random: bool,
    /// Maximum absolute Davidson start-vector noise.
    pub max_noise: f64,
    /// Orbital update algorithm.
    pub orbital_update: ScfTrahOrbitalUpdate,
    /// Handling of equal-occupation inactive orbital subspaces.
    pub inactive_mos: ScfTrahInactiveMOs,
    /// Davidson residual preconditioner.
    pub preconditioner: ScfTrahPreconditioner,
    /// Maximum selected subspace dimension for the full preconditioner.
    pub preconditioner_max_reduced_dimension: usize,
}

impl Default for ScfTrahSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            max_reduced_dimension: 24,
            nstart: 2,
            tol_fac_micro: 0.1,
            min_tol_micro: 1.0e-2,
            quadratic_region_start: 1.0e-4,
            trust_radius: 0.4,
            alpha_min: 0.1,
            alpha_max: 1000.0,
            gradient_tolerance: 1.0e-6,
            step_tolerance: 1.0e-5,
            min_gap: 1.0e-6,
            randomize: true,
            pseudo_random: false,
            max_noise: 1.0e-2,
            orbital_update: ScfTrahOrbitalUpdate::Cayley,
            inactive_mos: ScfTrahInactiveMOs::Canonical,
            preconditioner: ScfTrahPreconditioner::Diag,
            preconditioner_max_reduced_dimension: 250,
        }
    }
}

#[derive(Debug, Clone)]
pub enum MixerSettings {
    /// No mixing (for testing)
    None,
    /// Linear mixing with fixed coefficient
    Linear { alpha: f64 },
    /// tblite-style modified Broyden mixer
    Broyden { memory: usize, damping: f64 },
    /// Modified Broyden mixer with residual-history damping adjustment.
    AdaptiveBroyden {
        memory: usize,
        damping: f64,
        min_damping: f64,
        max_damping: f64,
        growth: f64,
        shrink: f64,
    },
    /// Pulay/DIIS mixer
    Pulay { max_vectors: usize, damping: f64 },
    /// Reference-matching native tblite Broyden defaults for production SCF runs.
    Auto { memory: usize, damping: f64 },
}

#[derive(Debug, Clone)]
pub enum InitialGuess {
    /// Fortran unit-test style zero charge guess
    Zero,
    /// Fortran-style SAD population guess
    Sad,
    /// EEQ charge-initialized SCC guess
    Eeq,
    /// CEH charge-initialized SCC guess
    Ceh,
    /// Read from previous calculation
    Restart { path: String },
}

impl Default for ScfSettings {
    fn default() -> Self {
        Self {
            convergence: ConvergenceCriteria::default(),
            mixer: MixerSettings::Auto {
                memory: ConvergenceCriteria::default().max_iter,
                damping: 0.4,
            },
            initial_guess: InitialGuess::Sad,
            initial_magnetic_moments: None,
            level_shift: None,
            gxtb_periodic_pulay: None,
            temperature: 0.0,
            eigensolver: ScfEigensolver::default(),
            build_xmat: false,
            collect_info: true,
            collect_macrocycle_traces: false,
            restart_wfn: None,
            external_electric_field: None,
            symmetrize_blocks: false,
            include_stabilizers: false,
            kdiis: ScfKdiisSettings::default(),
            auto_trah: ScfAutoTrahSettings::default(),
            trah: ScfTrahSettings::default(),
            execution: ScfExecutionPolicy::default(),
            progress_callback: None,
        }
    }
}

/// SCF iteration result
#[derive(Debug, Clone)]
pub struct ScfResult {
    /// Convergence status
    pub status: ConvergenceStatus,
    /// Number of iterations performed
    pub iterations: usize,
    /// Final energy
    pub energy: f64,
    /// Classical contribution produced by a resident execution graph, when available.
    pub classical_energy: Option<f64>,
    /// Total energy assembled by the resident graph from its accepted electronic state.
    pub total_energy: Option<f64>,
    /// Final wavefunction
    pub wavefunction: ElectronicState,
    /// Finalized density-dependent SCC channels used to build the final-cycle Fock matrix.
    /// `vsh` already includes the atom-local `vat` contribution. Derivative
    /// finalization copies this prepared `vsh` directly into the AO potential.
    pub final_potential: ScfPotentialScratch,
    /// Energy change in final iteration
    pub delta_e: f64,
    /// Density RMS in final iteration
    pub delta_p: f64,
    /// SCF diagnostic information
    pub info: ScfInfo,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_scf_settings_use_auto_mixer() {
        let settings = ScfSettings::default();

        match settings.mixer {
            MixerSettings::Auto { memory, damping } => {
                assert_eq!(memory, settings.convergence.max_iter);
                assert_eq!(damping, 0.4);
            }
            other => panic!("expected Auto mixer by default, got {other:?}"),
        }
    }

    #[test]
    fn test_default_scf_settings_leave_block_symmetrization_off() {
        let settings = ScfSettings::default();

        assert!(!settings.symmetrize_blocks);
    }

    #[test]
    fn test_default_orbital_accelerators_are_opt_in() {
        let settings = ScfSettings::default();

        assert!(!settings.kdiis.enabled);
        assert!(!settings.auto_trah.enabled);
        assert!(!settings.trah.enabled);
        assert_eq!(settings.auto_trah.min_iterations, 20);
        assert_eq!(settings.auto_trah.interpolation_points, 10);
        assert_eq!(settings.trah.max_reduced_dimension, 24);
        assert_eq!(settings.trah.nstart, 2);
        assert!((settings.trah.trust_radius - 0.4).abs() < f64::EPSILON);
        assert!((settings.trah.step_tolerance - 1.0e-5).abs() < f64::EPSILON);
    }

    #[test]
    fn execution_policy_defaults_preserve_production_algorithms() {
        let policy = ScfExecutionPolicy::default();

        assert!(!policy.allow_wip_trah_auto_promotion);
        assert!(policy.hard_pbc_trah_policy);
        assert!(policy.range_i_enabled);
        assert_eq!(
            policy.translation_blocks,
            ScfTranslationBlockPolicy::Automatic
        );
        assert!(!policy.subspace.enabled);
    }

    #[test]
    fn execution_policy_is_independent_per_calculation() {
        let production = ScfExecutionPolicy::default();
        let experimental = ScfExecutionPolicy {
            allow_wip_trah_auto_promotion: true,
            range_i_enabled: false,
            translation_blocks: ScfTranslationBlockPolicy::ForcedDiagnostic,
            subspace: ScfSubspaceSettings {
                enabled: true,
                algorithm: ScfSubspaceAlgorithm::Davidson,
                ..ScfSubspaceSettings::default()
            },
            ..ScfExecutionPolicy::default()
        };

        assert_ne!(production, experimental);
        assert!(!production.subspace.enabled);
        assert!(experimental.subspace.enabled);
        assert_eq!(
            experimental.subspace.algorithm,
            ScfSubspaceAlgorithm::Davidson
        );
    }

    #[test]
    fn test_default_trah_orca_like_extended_controls() {
        let settings = ScfSettings::default();

        assert!(settings.trah.randomize);
        assert!(!settings.trah.pseudo_random);
        assert!((settings.trah.max_noise - 1.0e-2).abs() < f64::EPSILON);
        assert_eq!(settings.trah.orbital_update, ScfTrahOrbitalUpdate::Cayley);
        assert_eq!(settings.trah.inactive_mos, ScfTrahInactiveMOs::Canonical);
        assert_eq!(settings.trah.preconditioner, ScfTrahPreconditioner::Diag);
        assert_eq!(settings.trah.preconditioner_max_reduced_dimension, 250);
    }
}

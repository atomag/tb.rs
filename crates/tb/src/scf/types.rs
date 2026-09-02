use crate::scf::convergence::{ConvergenceCriteria, ConvergenceStatus};
use crate::scf::info::ScfInfo;
use crate::scf::potential::ScfPotentialScratch;
use crate::scf::solver::ScfEigensolver;
use crate::wavefunction::Wavefunction;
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
}

impl ScfProgressCallback {
    pub fn new<F>(callback: F) -> Self
    where
        F: Fn(ScfProgress) + Send + Sync + 'static,
    {
        Self {
            callback: Arc::new(callback),
        }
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
    /// Select the translation-sector route when its structural contract is satisfied.
    #[default]
    Automatic,
    /// Request the route without detailed matrix diagnostics.
    Enabled,
    /// Force the route and emit its detailed diagnostic trace.
    ForcedDiagnostic,
    /// Retain the canonical full-matrix route.
    Disabled,
}

/// Smallest AO dimension at which the measured g-xTB crossover policy selects
/// the native-f32 WebGPU one-electron producer and generation pipeline.
///
/// The value is pinned by the September 2, 2026 release-LTO crossover tournament
/// on 66, 132, 198, 264, 330, and 396 AO systems. Callers retain explicit CPU
/// and WebGPU policies when a platform-specific choice is required.
pub const GXTB_WEBGPU_CROSSOVER_NAO: usize = 264;

/// Per-calculation selection of the g-xTB pre-SCF one-electron producer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScfGxtbOneElectronPolicy {
    /// Retain the maintained double-precision CPU preparation.
    #[default]
    CpuF64,
    /// Require the finite native-f32 WebGPU route and fail on unsupported use.
    WebGpuF32Required,
    /// Prefer finite native-f32 WebGPU and explicitly permit CPU f64 fallback.
    WebGpuF32WithCpuFallback,
    /// Resolve to CPU f64 below [`GXTB_WEBGPU_CROSSOVER_NAO`] and require the
    /// native-f32 WebGPU producer at or above the measured crossover.
    MeasuredCrossover,
}

impl ScfGxtbOneElectronPolicy {
    /// Resolve a dimension-dependent policy before any backend resource is acquired.
    pub const fn resolve_for_nao(self, nao: usize) -> Self {
        match self {
            Self::MeasuredCrossover if nao < GXTB_WEBGPU_CROSSOVER_NAO => Self::CpuF64,
            Self::MeasuredCrossover => Self::WebGpuF32Required,
            resolved => resolved,
        }
    }

    pub(crate) const fn requires_dimension_resolution(self) -> bool {
        matches!(self, Self::MeasuredCrossover)
    }
}

/// Per-calculation selection of iterative g-xTB SCF kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScfGxtbScfPolicy {
    /// Retain all iterative SCF kernels on the maintained CPU f64 path.
    #[default]
    CpuF64,
    /// Require the legacy finite native-f32 WebGPU potential, Fock, and density bridge.
    WebGpuF32Required,
    /// Prefer the legacy WebGPU bridge and explicitly permit per-calculation CPU f64 fallback.
    WebGpuF32WithCpuFallback,
    /// Require one fused WebGPU potential-to-base-Fock graph while retaining CPU density and xmat.
    WebGpuF32FusedHybridRequired,
    /// Require the fused graph and overlap it with cached CPU KFOCK replay for sufficiently large AO spaces.
    WebGpuF32FusedHybridOverlapRequired,
    /// Prefetch the next generation's fused base Fock while constructing the matching CPU KFOCK cache.
    WebGpuF32GenerationPipelineRequired,
    /// Require the finite, restricted, calculation-resident WebGPU SCF executor.
    ///
    /// The resident executor owns the complete supported SCF recurrence and may
    /// use the maintained hybrid pipeline only as an explicitly instrumented
    /// implementation bridge while individual device-resident stages are landed.
    WebGpuF32ResidentScfRequired,
    /// Resolve to CPU f64 below [`GXTB_WEBGPU_CROSSOVER_NAO`] and require the
    /// native-f32 generation pipeline at or above the measured crossover.
    MeasuredCrossover,
}

impl ScfGxtbScfPolicy {
    /// Resolve a dimension-dependent policy before any backend resource is acquired.
    pub const fn resolve_for_nao(self, nao: usize) -> Self {
        match self {
            Self::MeasuredCrossover if nao < GXTB_WEBGPU_CROSSOVER_NAO => Self::CpuF64,
            Self::MeasuredCrossover => Self::WebGpuF32GenerationPipelineRequired,
            resolved => resolved,
        }
    }

    pub(crate) const fn requires_dimension_resolution(self) -> bool {
        matches!(self, Self::MeasuredCrossover)
    }

    pub(crate) const fn uses_webgpu(self) -> bool {
        !matches!(self, Self::CpuF64 | Self::MeasuredCrossover)
    }

    pub(crate) const fn allows_cpu_fallback(self) -> bool {
        matches!(self, Self::WebGpuF32WithCpuFallback)
    }

    pub(crate) const fn uses_fused_hybrid(self) -> bool {
        matches!(
            self,
            Self::WebGpuF32FusedHybridRequired
                | Self::WebGpuF32FusedHybridOverlapRequired
                | Self::WebGpuF32GenerationPipelineRequired
        )
    }

    pub(crate) const fn uses_async_fock_overlap(self) -> bool {
        matches!(
            self,
            Self::WebGpuF32FusedHybridOverlapRequired | Self::WebGpuF32GenerationPipelineRequired
        )
    }

    pub(crate) const fn uses_generation_pipeline(self) -> bool {
        matches!(self, Self::WebGpuF32GenerationPipelineRequired)
    }

    pub(crate) const fn uses_resident_scf(self) -> bool {
        matches!(self, Self::WebGpuF32ResidentScfRequired)
    }

    pub(crate) const fn uses_gpu_density_and_xmat(self) -> bool {
        matches!(
            self,
            Self::WebGpuF32Required | Self::WebGpuF32WithCpuFallback
        )
    }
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
    /// Finite g-xTB pre-SCF one-electron preparation policy.
    pub gxtb_one_electron: ScfGxtbOneElectronPolicy,
    /// Iterative finite g-xTB potential/Fock/density execution policy.
    pub gxtb_scf: ScfGxtbScfPolicy,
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
            gxtb_one_electron: ScfGxtbOneElectronPolicy::CpuF64,
            gxtb_scf: ScfGxtbScfPolicy::CpuF64,
            subspace: ScfSubspaceSettings::default(),
        }
    }
}

impl ScfExecutionPolicy {
    /// Construct an explicit g-xTB policy that selects the fastest measured CPU
    /// or WebGPU path from the AO dimension while leaving unrelated controls at
    /// their released defaults.
    pub fn gxtb_measured_crossover() -> Self {
        Self {
            gxtb_one_electron: ScfGxtbOneElectronPolicy::MeasuredCrossover,
            gxtb_scf: ScfGxtbScfPolicy::MeasuredCrossover,
            ..Self::default()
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
    /// Optional atom-resolved physical spin populations used only for a cold
    /// g-xTB initial guess.
    pub initial_magnetic_moments: Option<Vec<f64>>,
    /// Temporary AO-MO virtual level shift.
    pub level_shift: Option<f64>,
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
    pub restart_wfn: Option<Wavefunction>,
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
    /// Final wavefunction
    pub wavefunction: Wavefunction,
    /// Finalized density-dependent SCC channels used to build the final-cycle Fock matrix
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
    fn gxtb_measured_crossover_resolves_at_documented_boundary() {
        let one_electron = ScfGxtbOneElectronPolicy::MeasuredCrossover;
        let scf = ScfGxtbScfPolicy::MeasuredCrossover;
        assert_eq!(
            one_electron.resolve_for_nao(GXTB_WEBGPU_CROSSOVER_NAO - 1),
            ScfGxtbOneElectronPolicy::CpuF64
        );
        assert_eq!(
            scf.resolve_for_nao(GXTB_WEBGPU_CROSSOVER_NAO - 1),
            ScfGxtbScfPolicy::CpuF64
        );
        assert_eq!(
            one_electron.resolve_for_nao(GXTB_WEBGPU_CROSSOVER_NAO),
            ScfGxtbOneElectronPolicy::WebGpuF32Required
        );
        assert_eq!(
            scf.resolve_for_nao(GXTB_WEBGPU_CROSSOVER_NAO),
            ScfGxtbScfPolicy::WebGpuF32GenerationPipelineRequired
        );
    }

    #[test]
    fn gxtb_measured_crossover_constructor_changes_only_gxtb_routes() {
        let baseline = ScfExecutionPolicy::default();
        let measured = ScfExecutionPolicy::gxtb_measured_crossover();
        assert_eq!(
            measured.gxtb_one_electron,
            ScfGxtbOneElectronPolicy::MeasuredCrossover
        );
        assert_eq!(measured.gxtb_scf, ScfGxtbScfPolicy::MeasuredCrossover);
        assert_eq!(
            measured.allow_wip_trah_auto_promotion,
            baseline.allow_wip_trah_auto_promotion
        );
        assert_eq!(measured.hard_pbc_trah_policy, baseline.hard_pbc_trah_policy);
        assert_eq!(measured.range_i_enabled, baseline.range_i_enabled);
        assert_eq!(measured.translation_blocks, baseline.translation_blocks);
        assert_eq!(measured.subspace, baseline.subspace);
    }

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

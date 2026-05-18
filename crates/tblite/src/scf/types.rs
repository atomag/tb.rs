use crate::scf::convergence::{ConvergenceCriteria, ConvergenceStatus};
use crate::scf::info::ScfInfo;
use crate::scf::potential::ScfPotentialScratch;
use crate::scf::solver::ScfEigensolver;
use crate::wavefunction::Wavefunction;

#[derive(Debug, Clone)]
pub struct ScfSettings {
    /// Convergence criteria
    pub convergence: ConvergenceCriteria,
    /// Mixer type and settings
    pub mixer: MixerSettings,
    /// Initial guess type
    pub initial_guess: InitialGuess,
    /// Level shifting parameter
    pub level_shift: Option<f64>,
    /// Electronic temperature for smearing
    pub temperature: f64,
    /// Generalized eigensolver used for AO diagonalization.
    pub eigensolver: ScfEigensolver,
    /// Whether to build the energy-weighted density matrix on SCF exit.
    pub build_xmat: bool,
    /// Whether to collect SCF diagnostic information such as dipole history.
    pub collect_info: bool,
    /// Optional in-memory restart wavefunction for SCF warm-starts.
    pub restart_wfn: Option<Wavefunction>,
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
    /// Kerker damping mixer with screening
    Kerker { alpha: f64, k0: f64 },
    /// Apply residual preconditioning before the selected mixer sees the SCC residual.
    Preconditioned {
        inner: Box<MixerSettings>,
        preconditioner: ResidualPreconditioner,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResidualPreconditioner {
    /// Kerker-like screening for SCC population residuals.
    Kerker { screening: f64, min_scale: f64 },
    /// Thomas-Fermi-like screening for SCC population residuals.
    ThomasFermi { screening: f64, min_scale: f64 },
}

#[derive(Debug, Clone)]
pub enum InitialGuess {
    /// Fortran unit-test style zero charge guess
    Zero,
    /// Fortran-style SAD population guess
    Sad,
    /// EEQ charge-initialized SCC guess
    Eeq,
    /// Read from previous calculation
    Restart { path: String },
}

impl Default for ScfSettings {
    fn default() -> Self {
        Self {
            convergence: ConvergenceCriteria::default(),
            mixer: MixerSettings::Broyden {
                memory: ConvergenceCriteria::default().max_iter,
                damping: 0.4,
            },
            initial_guess: InitialGuess::Sad,
            level_shift: None,
            temperature: 0.0,
            eigensolver: ScfEigensolver::default(),
            build_xmat: false,
            collect_info: true,
            restart_wfn: None,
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

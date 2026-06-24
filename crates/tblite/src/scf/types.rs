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

#[derive(Debug, Clone)]
pub struct ScfSettings {
    /// Convergence criteria
    pub convergence: ConvergenceCriteria,
    /// Mixer type and settings
    pub mixer: MixerSettings,
    /// Initial guess type
    pub initial_guess: InitialGuess,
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
    /// Optional callback for per-iteration SCF convergence progress.
    pub progress_callback: Option<ScfProgressCallback>,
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
}

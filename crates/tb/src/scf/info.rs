//! SCF Information and Diagnostics
//!
//! This module provides diagnostic information collection during SCF iterations,
//! including timing, convergence history, energy tracking, and property monitoring.
//!
//! Reference: tblite/src/tblite/scf/info.f90

use crate::electronic::{ElectronicState, OCC_TAIL_CUTOFF};
use nalgebra::Vector3;
use ndarray::{Array1, Array2};
use std::time::Duration;

use crate::time::Instant;

/// Resolution type for density-dependent SCF channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum Resolution {
    /// Channel is not used by the active containers.
    #[default]
    NotUsed,
    /// Atom-resolved channel.
    AtomResolved,
    /// Shell-resolved channel.
    ShellResolved,
    /// Orbital-resolved channel.
    OrbitalResolved,
}

/// Information about required potential data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PotentialInfo {
    /// Resolution of the charge channel.
    pub charge: Resolution,
    /// Resolution of the dipole channel.
    pub dipole: Resolution,
    /// Resolution of the quadrupole channel.
    pub quadrupole: Resolution,
}

impl PotentialInfo {
    /// Create new potential info with atom-resolved charge.
    pub fn atom_resolved() -> Self {
        Self {
            charge: Resolution::AtomResolved,
            ..Self::default()
        }
    }

    /// Create new potential info with shell-resolved charge.
    pub fn shell_resolved() -> Self {
        Self {
            charge: Resolution::ShellResolved,
            ..Self::default()
        }
    }

    /// Set the charge resolution.
    pub fn with_charge(mut self, charge: Resolution) -> Self {
        self.charge = charge;
        self
    }

    /// Set the dipole resolution.
    pub fn with_dipole(mut self, dipole: Resolution) -> Self {
        self.dipole = dipole;
        self
    }

    /// Set the quadrupole resolution.
    pub fn with_quadrupole(mut self, quadrupole: Resolution) -> Self {
        self.quadrupole = quadrupole;
        self
    }

    /// Merge two channel descriptions fieldwise.
    pub fn max(self, other: Self) -> Self {
        Self {
            charge: self.charge.max(other.charge),
            dipole: self.dipole.max(other.dipole),
            quadrupole: self.quadrupole.max(other.quadrupole),
        }
    }
}

/// Convergence record for a single SCF iteration
#[derive(Debug, Clone)]
pub struct ConvergenceRecord {
    /// Iteration number
    pub iteration: usize,
    /// Energy change from previous iteration
    pub delta_energy: f64,
    /// Density RMSD
    pub density_rmsd: f64,
    /// Orbital gradient
    pub orbital_gradient: f64,
    /// Wall time for this iteration
    pub wall_time: Duration,
}

/// Trust-region augmented-Hessian trial record for one TRAH orbital step.
#[derive(Debug, Clone)]
pub struct ScfTrahStepRecord {
    /// One-based SCF macrocycle index.
    pub iteration: usize,
    /// Zero-based same-macrocycle TRAH trial attempt.
    pub attempt: usize,
    /// Quadratic-model energy decrease predicted for this step.
    pub predicted_reduction: f64,
    /// Actual energy decrease observed after applying the trial step.
    pub actual_reduction: f64,
    /// Actual/predicted reduction ratio used by trust-region acceptance.
    pub ratio: f64,
    /// Trust radius used to solve this trial step.
    pub trust_radius: f64,
    /// Trust radius selected for the next trial or macrocycle.
    pub next_trust_radius: f64,
    /// Norm of the occupied-virtual gradient before the trial step.
    pub previous_gradient_norm: f64,
    /// Norm of the occupied-virtual gradient after the trial step.
    pub trial_gradient_norm: f64,
    /// Norm of the orbital-rotation trial step.
    pub step_norm: f64,
    /// Whether the micro solve hit the active trust-radius boundary.
    pub trust_radius_hit: bool,
    /// Whether this trial was accepted.
    pub accepted: bool,
}

/// Binary-facing dry SCF macrocycle trace.
///
/// The SCF driver temporarily stores Fock matrices in the wavefunction coefficient
/// buffers before diagonalization.  This trace captures the physical matrix
/// states before those buffers are overwritten by MO coefficients, then records
/// the post-diagonalization density, charges, occupations, orbital energies, and
/// energy.  The three Fock snapshots distinguish the recovered policy order:
/// raw physical Fock -> DIIS physical Fock -> eigensolve Fock after optional
/// level shifting.
#[derive(Debug, Clone)]
pub struct ScfMacrocycleTrace {
    /// One-based SCF macrocycle index.
    pub iteration: usize,
    /// AO density matrices used as the source state for this macrocycle's
    /// potential and raw Fock construction, before any Fock-DIIS or eigensolve.
    pub source_density: Vec<Array2<f64>>,
    /// Atomic charge channels used by the source-state potential producer.
    pub source_atomic_charges: Vec<Array1<f64>>,
    /// Shell charge channels used by the source-state potential producer.
    pub source_shell_charges: Vec<Array1<f64>>,
    /// Atom-centered dipoles used by the source-state AES producer.
    pub source_dipoles: Vec<Array2<f64>>,
    /// Atom-centered quadrupoles in binary/Fortran packing used by the source-state AES producer.
    pub source_quadrupoles_fortran: Vec<Array2<f64>>,
    /// Packed state vector used as this macrocycle's source. For g-xTB this is
    /// the directly handed-off solved shell/atom charge and multipole state;
    /// the generic SCC state mixer is not an owner on that route.
    pub mixer_source_vector: Array1<f64>,
    /// Packed mixed-state vector after density solve and Mulliken refresh.
    pub mixer_output_vector: Array1<f64>,
    /// Difference `mixer_output_vector - mixer_source_vector`, matching the
    /// convergence vector handed to the mixer.
    pub mixer_residual_vector: Array1<f64>,
    /// Raw physical AO Fock matrices before Fock-DIIS.
    pub raw_fock: Vec<Array2<f64>>,
    /// Raw AO H1/KAO correction matrices, computed as `raw_fock - H0`.
    pub raw_h1_delta_fock: Vec<Array2<f64>>,
    /// Physical AO Fock matrices after DIIS extrapolation and before level shift.
    pub diis_fock: Vec<Array2<f64>>,
    /// AO Fock matrices actually passed to the eigensolver.
    pub solved_fock: Vec<Array2<f64>>,
    /// Post-diagonalization AO density matrices.
    pub density: Vec<Array2<f64>>,
    /// Post-Mulliken atomic charge channels.
    pub atomic_charges: Vec<Array1<f64>>,
    /// Post-Mulliken shell charge channels.
    pub shell_charges: Vec<Array1<f64>>,
    /// Orbital eigenvalues by spin channel.
    pub orbital_energies: Vec<Array1<f64>>,
    /// Orbital occupations by spin channel.
    pub occupations: Vec<Array1<f64>>,
    /// Total SCF energy for this macrocycle.
    pub energy: f64,
    /// Energy change against the previous macrocycle.
    pub delta_energy: f64,
    /// Active density/mixer convergence norm for this macrocycle.
    pub density_rmsd: f64,
    /// Historical g-xTB input-map residual before candidate certification.
    pub input_fock_rmsd: Option<f64>,
    /// Physical returned-state Fock residual, evaluated only on return candidates.
    pub returned_state_fock_rmsd: Option<f64>,
    /// Minimum spin-channel HOMO-LUMO gap in Hartree.
    pub homo_lumo_gap: Option<f64>,
    /// Whether Fock-DIIS changed this macrocycle's physical Fock.
    pub diis_applied: bool,
    /// Whether the Fock-DIIS coefficient guard accepted and applied coefficients.
    pub diis_coefficients_accepted: bool,
    /// Coefficients accepted by the Fock-DIIS guard for this macrocycle.
    pub diis_coefficients: Option<Array1<f64>>,
    /// Sum of absolute accepted Fock-DIIS coefficients.
    pub diis_coeff_abs_sum: Option<f64>,
    /// Optional AO-MO virtual level shift applied after DIIS.
    pub level_shift: Option<f64>,
}

impl ScfMacrocycleTrace {
    /// Number of spin channels captured for this macrocycle.
    pub fn nspin(&self) -> usize {
        self.solved_fock.len().max(self.density.len())
    }

    /// AO dimension inferred from the solved Fock snapshot.
    pub fn nao(&self) -> usize {
        self.solved_fock
            .first()
            .map(|matrix| matrix.nrows())
            .unwrap_or(0)
    }
}

/// SCF Information and Diagnostics
///
/// Tracks diagnostic information during SCF iterations to help with:
/// - Debugging convergence issues
/// - Performance analysis
/// - Convergence history tracking
/// - Restart capability
#[derive(Debug, Clone)]
pub struct ScfInfo {
    // Timing information
    /// Start time of SCF calculation
    pub start_time: Option<Instant>,
    /// Total wall time
    pub total_wall_time: Duration,
    /// Per-iteration wall times
    pub iteration_times: Vec<Duration>,

    // Convergence tracking
    /// Current iteration number
    pub iteration: usize,
    /// Maximum number of iterations
    pub max_iterations: usize,
    /// Whether SCF has converged
    pub converged: bool,
    /// Convergence history records
    pub convergence_history: Vec<ConvergenceRecord>,

    // Energy tracking
    /// Energy at each iteration
    pub energy_history: Vec<f64>,
    /// Energy change at each iteration
    pub delta_e_history: Vec<f64>,

    // Orbital tracking
    /// HOMO energy at each iteration
    pub homo_energy_history: Vec<f64>,
    /// LUMO energy at each iteration
    pub lumo_energy_history: Vec<f64>,
    /// HOMO-LUMO gap at each iteration
    pub homo_lumo_gap_history: Vec<f64>,

    // Property tracking
    /// Dipole moment at each iteration (in Debye)
    pub dipole_history: Vec<Vector3<f64>>,
    /// Dipole magnitude at each iteration
    pub dipole_magnitude_history: Vec<f64>,
    /// Optional full dry SCF macrocycle trace snapshots.
    pub macrocycle_traces: Vec<ScfMacrocycleTrace>,
    /// Per-trial TRAH trust-region diagnostics.
    pub trah_step_history: Vec<ScfTrahStepRecord>,

    // Final results
    /// Final converged energy
    pub final_energy: Option<f64>,
    /// Final HOMO energy
    pub final_homo: Option<f64>,
    /// Final LUMO energy
    pub final_lumo: Option<f64>,
    /// Final dipole moment
    pub final_dipole: Option<Vector3<f64>>,
}

impl ScfInfo {
    /// Create a new ScfInfo with the given maximum iterations
    pub fn new(max_iterations: usize) -> Self {
        Self {
            start_time: scf_start_time(),
            total_wall_time: Duration::default(),
            iteration_times: Vec::new(),
            iteration: 0,
            max_iterations,
            converged: false,
            convergence_history: Vec::new(),
            energy_history: Vec::new(),
            delta_e_history: Vec::new(),
            homo_energy_history: Vec::new(),
            lumo_energy_history: Vec::new(),
            homo_lumo_gap_history: Vec::new(),
            dipole_history: Vec::new(),
            dipole_magnitude_history: Vec::new(),
            macrocycle_traces: Vec::new(),
            trah_step_history: Vec::new(),
            final_energy: None,
            final_homo: None,
            final_lumo: None,
            final_dipole: None,
        }
    }

    /// Record information for a completed iteration
    ///
    /// # Arguments
    /// * `iteration` - Current iteration number (1-indexed)
    /// * `energy` - Total energy for this iteration
    /// * `delta_e` - Energy change from previous iteration
    /// * `density_rmsd` - RMSD of density matrix
    /// * `orbital_gradient` - Orbital gradient norm
    /// * `wavefunction` - Current wavefunction (for orbital energies)
    /// * `dipole` - Optional dipole moment vector (in atomic units)
    pub fn record_iteration(
        &mut self,
        iteration: usize,
        energy: f64,
        delta_e: f64,
        density_rmsd: f64,
        orbital_gradient: f64,
        wavefunction: &ElectronicState,
        dipole: Option<Vector3<f64>>,
    ) {
        let (iter_time, total_wall_time) = if let Some(start_time) = self.start_time {
            let now = Instant::now();
            (now - start_time - self.total_wall_time, now - start_time)
        } else {
            (Duration::default(), self.total_wall_time)
        };

        self.iteration = iteration;
        self.iteration_times.push(iter_time);
        self.total_wall_time = total_wall_time;

        // Record energy
        self.energy_history.push(energy);
        self.delta_e_history.push(delta_e);

        // Record convergence metrics
        self.convergence_history.push(ConvergenceRecord {
            iteration,
            delta_energy: delta_e,
            density_rmsd,
            orbital_gradient,
            wall_time: iter_time,
        });

        // Record orbital info
        let (homo, lumo, gap) = self.compute_homo_lumo(wavefunction);
        self.homo_energy_history.push(homo);
        self.lumo_energy_history.push(lumo);
        self.homo_lumo_gap_history.push(gap);

        // Record dipole if available (convert from atomic units to Debye)
        if let Some(d) = dipole {
            // 1 a.u. of dipole = 2.541746 Debye
            let dipole_debye = d * 2.541746;
            self.dipole_history.push(dipole_debye);
            self.dipole_magnitude_history.push(dipole_debye.norm());
        }
    }

    /// Record a full macrocycle trace snapshot.
    pub fn record_macrocycle_trace(&mut self, trace: ScfMacrocycleTrace) {
        self.macrocycle_traces.push(trace);
    }

    /// Record one TRAH trust-region trial.
    pub fn record_trah_step(&mut self, record: ScfTrahStepRecord) {
        self.trah_step_history.push(record);
    }

    /// First logical channel's occupied-frontier and next-orbital energies.
    ///
    /// At zero temperature, use actual occupation support with the same cutoff
    /// as density assembly; a fractionally occupied orbital belongs to support.
    /// Restricted orbitals are shared by both raw alpha/beta occupation channels.
    /// At finite temperature there is no strict occupied/empty boundary: report
    /// the reference-Aufbau frontier for the electron count, not a thermal tail.
    /// The returned difference is this orbital spacing, not a fundamental or
    /// ensemble band gap. Unrestricted reporting retains the first-spin scope.
    fn compute_homo_lumo(&self, wavefunction: &ElectronicState) -> (f64, f64, f64) {
        let Some(energies) = wavefunction.emo.first().filter(|values| !values.is_empty()) else {
            return (0.0, 0.0, 0.0);
        };
        let raw_channels = if wavefunction.nspin <= 1 { 2 } else { 1 };
        let n_occupied = if wavefunction.kt > 0.0 {
            // This is the support of the zero-temperature Aufbau occupations
            // constructed in electronic::fermi, including a genuine fraction.
            let electrons = wavefunction
                .nel
                .iter()
                .take(raw_channels)
                .copied()
                .filter(|value| value.is_finite() && *value > 0.0)
                .fold(0.0_f64, f64::max);
            let full = electrons.floor();
            (full as usize).saturating_add(usize::from(electrons - full > OCC_TAIL_CUTOFF))
        } else {
            wavefunction
                .focc
                .iter()
                .take(raw_channels)
                .map(|occupations| {
                    occupations
                        .iter()
                        .rposition(|&value| value.is_finite() && value > OCC_TAIL_CUTOFF)
                        .map_or(0, |index| index + 1)
                })
                .max()
                .unwrap_or(0)
        }
        .min(energies.len());

        let homo_idx = if n_occupied > 0 { n_occupied - 1 } else { 0 };
        let lumo_idx = n_occupied.min(energies.len().saturating_sub(1));

        let homo = energies.get(homo_idx).copied().unwrap_or(0.0);
        let lumo = energies.get(lumo_idx).copied().unwrap_or(homo + 0.5);
        let gap = lumo - homo;

        (homo, lumo, gap)
    }

    /// Finalize the SCF info with converged results
    ///
    /// # Arguments
    /// * `final_energy` - The final converged energy
    /// * `wavefunction` - The final converged wavefunction
    /// * `dipole` - Optional final dipole moment (in atomic units)
    pub fn finalize(
        &mut self,
        final_energy: f64,
        wavefunction: &ElectronicState,
        dipole: Option<Vector3<f64>>,
    ) {
        self.final_energy = Some(final_energy);

        let (homo, lumo, _) = self.compute_homo_lumo(wavefunction);
        self.final_homo = Some(homo);
        self.final_lumo = Some(lumo);

        if let Some(d) = dipole {
            // Convert from atomic units to Debye
            self.final_dipole = Some(d * 2.541746);
        }

        self.converged = true;
    }

    /// Generate a summary string of the SCF calculation
    ///
    /// Returns a formatted string with key results from the SCF calculation
    pub fn summary(&self) -> String {
        let mut output = String::new();

        output.push_str("╔═══════════════════════════════════════════════════════════════╗\n");
        output.push_str("║                    SCF Calculation Summary                    ║\n");
        output.push_str("╠═══════════════════════════════════════════════════════════════╣\n");
        output.push_str(&format!(
            "║  SCF Iterations:       {:>4}                                   ║\n",
            self.iteration
        ));
        output.push_str(&format!(
            "║  Total wall time:      {:>8.2} s                             ║\n",
            self.total_wall_time.as_secs_f64()
        ));
        output.push_str(&format!(
            "║  Converged:            {:>8}                                 ║\n",
            self.converged
        ));
        output.push_str("╠═══════════════════════════════════════════════════════════════╣\n");

        if let Some(energy) = self.final_energy {
            output.push_str(&format!(
                "║  Final energy:         {:>16.8} Hartree              ║\n",
                energy
            ));
        }

        if let Some(homo) = self.final_homo {
            let homo_ev = homo * 27.211386245988;
            output.push_str(&format!(
                "║  HOMO:                 {:>16.6} eV                     ║\n",
                homo_ev
            ));
        }

        if let Some(lumo) = self.final_lumo {
            let lumo_ev = lumo * 27.211386245988;
            output.push_str(&format!(
                "║  LUMO:                 {:>16.6} eV                     ║\n",
                lumo_ev
            ));
        }

        if let (Some(homo), Some(lumo)) = (self.final_homo, self.final_lumo) {
            let gap_ev = (lumo - homo) * 27.211386245988;
            output.push_str(&format!(
                "║  HOMO-LUMO gap:        {:>16.6} eV                     ║\n",
                gap_ev
            ));
        }

        if let Some(ref dipole) = self.final_dipole {
            output.push_str("╠═══════════════════════════════════════════════════════════════╣\n");
            output.push_str(&format!(
                "║  Dipole moment:        [{:>10.4}, {:>10.4}, {:>10.4}] Debye  ║\n",
                dipole.x, dipole.y, dipole.z
            ));
            output.push_str(&format!(
                "║  Dipole magnitude:     {:>16.4} Debye                    ║\n",
                dipole.norm()
            ));
        }

        output.push_str("╚═══════════════════════════════════════════════════════════════╝");
        output
    }

    /// Get the average time per iteration
    pub fn average_iteration_time(&self) -> f64 {
        if self.iteration_times.is_empty() {
            0.0
        } else {
            self.total_wall_time.as_secs_f64() / self.iteration_times.len() as f64
        }
    }

    /// Get the convergence rate (last delta_e / first delta_e)
    pub fn convergence_rate(&self) -> Option<f64> {
        if self.delta_e_history.len() >= 2 {
            let first = self.delta_e_history.first()?.abs();
            let last = self.delta_e_history.last()?.abs();
            if first > 1e-15 {
                Some(last / first)
            } else {
                Some(0.0)
            }
        } else {
            None
        }
    }

    /// Export convergence history as CSV format
    pub fn convergence_csv(&self) -> String {
        let mut output = String::new();
        output.push_str("iteration,energy,delta_e,density_rmsd,orbital_gradient,wall_time_ms\n");

        for (i, record) in self.convergence_history.iter().enumerate() {
            let energy = self.energy_history.get(i).copied().unwrap_or(0.0);
            output.push_str(&format!(
                "{},{:.10},{:.10e},{:.10e},{:.10e},{}\n",
                record.iteration,
                energy,
                record.delta_energy,
                record.density_rmsd,
                record.orbital_gradient,
                record.wall_time.as_millis()
            ));
        }

        output
    }
}

#[cfg(target_arch = "wasm32")]
fn scf_start_time() -> Option<Instant> {
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn scf_start_time() -> Option<Instant> {
    Some(Instant::now())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::ElectronicState;
    use ndarray::Array1;

    fn create_mock_wavefunction_8_electrons() -> ElectronicState {
        // Create a mock wavefunction with 8 electrons (like water)
        let mut wfn = ElectronicState::default();
        wfn.nel = vec![4.0, 4.0];
        wfn.focc = vec![Array1::from(vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]); 2];
        wfn.emo = vec![Array1::from(vec![
            -0.8, -0.6, -0.4, -0.2, // Occupied (4 orbitals for 8 electrons)
            0.1, 0.3, 0.5, 0.7, // Virtual
        ])];
        wfn
    }

    #[test]
    fn test_potential_info_max_merges_each_channel() {
        let lhs = PotentialInfo::atom_resolved()
            .with_dipole(Resolution::AtomResolved)
            .with_quadrupole(Resolution::NotUsed);
        let rhs = PotentialInfo::shell_resolved().with_quadrupole(Resolution::AtomResolved);

        let merged = lhs.max(rhs);

        assert_eq!(merged.charge, Resolution::ShellResolved);
        assert_eq!(merged.dipole, Resolution::AtomResolved);
        assert_eq!(merged.quadrupole, Resolution::AtomResolved);
    }

    #[test]
    fn test_record_iteration() {
        let mut info = ScfInfo::new(100);

        // Create a mock wavefunction
        let wavefunction = create_mock_wavefunction_8_electrons();

        info.record_iteration(
            1,
            -76.0,
            1e-5,
            1e-6,
            1e-7,
            &wavefunction,
            Some(Vector3::new(0.0, 0.0, 1.0)),
        );

        assert_eq!(info.iteration, 1);
        assert_eq!(info.energy_history.len(), 1);
        assert_eq!(info.energy_history[0], -76.0);
        assert_eq!(info.convergence_history.len(), 1);
        assert_eq!(info.dipole_history.len(), 1);
        // 1 a.u. -> 2.541746 Debye conversion
        assert!((info.dipole_history[0].z - 2.541746).abs() < 1e-6);
        assert!((info.dipole_magnitude_history[0] - 2.541746).abs() < 1e-6);
    }

    #[test]
    fn test_compute_homo_lumo() {
        let info = ScfInfo::new(100);
        let wavefunction = create_mock_wavefunction_8_electrons();

        let (homo, lumo, gap) = info.compute_homo_lumo(&wavefunction);

        // For 8 electrons, HOMO should be orbital 3 (0-indexed), LUMO should be orbital 4
        assert!(homo < lumo);
        assert!(gap > 0.0);
        assert!((homo - (-0.2)).abs() < 1e-10);
        assert!((lumo - 0.1).abs() < 1e-10);
    }

    #[test]
    fn frontier_uses_occupation_support_for_near_integer_counts() {
        let mut wfn = create_mock_wavefunction_8_electrons();
        wfn.nel = vec![4.0 - 6.5e-10; 2];
        wfn.focc.iter_mut().for_each(|occ| occ[3] = 1.0 - 6.5e-10);
        let mut info = ScfInfo::new(2);
        info.record_iteration(1, -1.0, 1e-4, 1e-4, 1e-4, &wfn, None);
        info.finalize(-1.0, &wfn, None);
        assert_eq!(info.homo_energy_history, vec![-0.2]);
        assert_eq!(info.lumo_energy_history, vec![0.1]);
        assert_eq!(info.final_homo, Some(-0.2));
        assert_eq!(info.final_lumo, Some(0.1));
    }

    #[test]
    fn zero_temperature_frontier_includes_genuine_fractional_support() {
        let info = ScfInfo::new(1);
        let mut wfn = create_mock_wavefunction_8_electrons();
        wfn.nel = vec![3.25; 2];
        wfn.focc.iter_mut().for_each(|occ| occ[3] = 0.25);
        assert_eq!(info.compute_homo_lumo(&wfn), (-0.2, 0.1, 0.1 - (-0.2)));
        wfn.focc
            .iter_mut()
            .for_each(|occ| occ[4] = 0.5 * OCC_TAIL_CUTOFF);
        assert_eq!(info.compute_homo_lumo(&wfn).0, -0.2);
        wfn.focc[0][4] = 0.25;
        wfn.nel[0] = 3.5;
        assert_eq!(info.compute_homo_lumo(&wfn).0, 0.1);
    }

    #[test]
    fn finite_temperature_frontier_uses_reference_filling_not_tail_support() {
        let info = ScfInfo::new(1);
        let mut wfn = create_mock_wavefunction_8_electrons();
        wfn.kt = 0.01;
        // Nonzero thermal tails must not move the reference frontier to the
        // last stored orbital. This reports reference spacing, not a band gap.
        wfn.focc = vec![Array1::from(vec![0.99, 0.98, 0.95, 0.75, 0.20, 0.08, 0.04, 0.01]); 2];
        assert_eq!(info.compute_homo_lumo(&wfn).0, -0.2);
        wfn.nel = vec![3.25; 2];
        assert_eq!(info.compute_homo_lumo(&wfn).0, -0.2);
        wfn.nel = vec![4.0 - 6.5e-10; 2];
        assert_eq!(info.compute_homo_lumo(&wfn).0, -0.2);
        wfn.nel = vec![4.25; 2];
        assert_eq!(info.compute_homo_lumo(&wfn).0, 0.1);
    }

    #[test]
    fn frontier_respects_restricted_shared_and_unrestricted_first_spin_scope() {
        let info = ScfInfo::new(1);
        let mut wfn = create_mock_wavefunction_8_electrons();
        wfn.focc[0][3] = 0.0;
        wfn.nel = vec![3.0, 4.0];
        assert_eq!(info.compute_homo_lumo(&wfn).0, -0.2);
        wfn.nspin = 2;
        assert_eq!(info.compute_homo_lumo(&wfn).0, -0.4);
        wfn.kt = 0.01;
        assert_eq!(info.compute_homo_lumo(&wfn).0, -0.4);
    }

    #[test]
    fn frontier_handles_empty_or_full_support_without_index_overflow() {
        let info = ScfInfo::new(1);
        let mut wfn = create_mock_wavefunction_8_electrons();
        wfn.focc.iter_mut().for_each(|occ| occ.fill(1.0));
        assert_eq!(info.compute_homo_lumo(&wfn), (0.7, 0.7, 0.0));
        wfn.focc.iter_mut().for_each(|occ| occ.fill(0.0));
        assert_eq!(info.compute_homo_lumo(&wfn), (-0.8, -0.8, 0.0));
        wfn.emo.clear();
        assert_eq!(info.compute_homo_lumo(&wfn), (0.0, 0.0, 0.0));
    }

    #[test]
    fn test_finalize() {
        let mut info = ScfInfo::new(100);
        let wavefunction = create_mock_wavefunction_8_electrons();

        info.finalize(
            -76.12345678,
            &wavefunction,
            Some(Vector3::new(0.5, 0.0, 0.0)),
        );

        assert!(info.converged);
        assert_eq!(info.final_energy, Some(-76.12345678));
        assert!(info.final_homo.is_some());
        assert!(info.final_lumo.is_some());
        assert!(info.final_dipole.is_some());
        assert!((info.final_dipole.unwrap().x - 0.5 * 2.541746).abs() < 1e-6);
    }

    #[test]
    fn test_summary() {
        let mut info = ScfInfo::new(100);
        info.converged = true;
        info.iteration = 50;
        info.total_wall_time = Duration::from_secs_f64(12.34);
        info.final_energy = Some(-76.12345678);
        info.final_homo = Some(-0.5);
        info.final_lumo = Some(0.1);
        info.final_dipole = Some(Vector3::new(0.5, 0.0, 0.0));

        let summary = info.summary();

        assert!(summary.contains("SCF Iterations:"));
        assert!(summary.contains("50"));
        assert!(summary.contains("Converged:"));
        assert!(summary.contains("true"));
        assert!(summary.contains("Final energy:"));
        assert!(summary.contains("-76.12345678"));
        assert!(summary.contains("HOMO:"));
        assert!(summary.contains("LUMO:"));
        assert!(summary.contains("Dipole moment:"));
    }

    #[test]
    fn test_summary_reports_dipole_values_in_debye() {
        let mut info = ScfInfo::new(50);
        info.final_energy = Some(-1.0);
        info.final_homo = Some(-0.2);
        info.final_lumo = Some(0.1);
        info.final_dipole = Some(Vector3::new(2.541746, 0.0, 0.0));

        let summary = info.summary();
        assert!(summary.contains("2.5417"));
        assert!(summary.contains("Debye"));
    }

    #[test]
    fn test_average_iteration_time() {
        let mut info = ScfInfo::new(100);
        info.iteration_times = vec![
            Duration::from_secs_f64(0.1),
            Duration::from_secs_f64(0.2),
            Duration::from_secs_f64(0.3),
        ];
        info.total_wall_time = Duration::from_secs_f64(0.6);

        assert!((info.average_iteration_time() - 0.2).abs() < 1e-10);
    }

    #[test]
    fn test_convergence_rate() {
        let mut info = ScfInfo::new(100);
        info.delta_e_history = vec![1.0, 0.5, 0.25, 0.125];

        let rate = info.convergence_rate();
        assert!(rate.is_some());
        assert!((rate.unwrap() - 0.125).abs() < 1e-10);
    }

    #[test]
    fn test_convergence_csv() {
        let mut info = ScfInfo::new(100);
        let wavefunction = create_mock_wavefunction_8_electrons();

        info.record_iteration(1, -76.0, 1.0, 0.1, 0.01, &wavefunction, None);

        let csv = info.convergence_csv();
        assert!(csv.contains("iteration,energy,delta_e"));
        assert!(csv.contains("1,-76.0000000000"));
    }

    #[test]
    fn test_empty_info() {
        let info = ScfInfo::new(100);
        assert!(!info.converged);
        assert_eq!(info.iteration, 0);
        assert!(info.energy_history.is_empty());
        assert!(info.convergence_history.is_empty());
    }
}

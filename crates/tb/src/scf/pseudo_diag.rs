//! Occupied-subspace SCF updates between full eigensolves.
//!
//! Closed-shell zero-temperature SCF needs only the occupied subspace of each
//! Fock matrix. Once the Fock-DIIS commutator residual is small, one full
//! solve keeps every eigenvector, and later cycles rotate that basis onto the
//! occupied subspace of the new Fock matrix with GEMMs
//! ([`algebra::lapack::OccupiedSubspace`]). The sweeps stop once the largest
//! change of the rotation is 0.1 of the cycle's Fock-DIIS residual RMSD
//! (floor 1e-10), so late cycles need 4-5 sweeps instead of 6-7. The SCF
//! fixed point and iteration count match the full eigensolver (1008 caffeine
//! atoms: |dE| <= 2e-11 Eh, max |dG| 1e-8 Eh/bohr; a factor of 1 gives
//! 6e-7). A rejected update, a rising energy, or a residual above the engage
//! threshold uses the full solve. Before the threshold the
//! occupied/virtual ordering still changes between cycles (negative diagonal
//! gaps at 1008 atoms), so earlier updates would only be rejected. The
//! returned orbital energies are diagonal estimates; the occupied-prefix
//! terminal solve recomputes canonical ones for the energy-weighted density
//! and SCF reports.
//!
//! Matrices below [`MIN_DIMENSION`] always use full solves, so small
//! calculations are deterministic.
//!
//! An update costs about 64 + 15 x sweeps + 37 GFLOP at n = 2772 with 1554
//! occupied orbitals. With Accelerate that is 0.25 s against 0.8 s for the
//! occupied-vector solve. The portable GEMMs lose at one worker, so updates
//! are not used there. Elsewhere the first capture (a full solve that keeps
//! every eigenvector) and update are a probe: updates stop for the rest of the
//! SCF when the fastest of the last three takes more than 0.8 of the fastest
//! occupied-vector solve before them. Both are minima so that load spikes on
//! a shared machine do not decide. The probe costs one capture and one update
//! (about one extra full solve) when updates lose; at most two captures are
//! made. That timing decision can change which path a cycle takes between
//! runs; both agree to about 1e-11 Eh.

use crate::error::{Error, Result};
use crate::scf::solver::GeneralizedEigenSolver;
use algebra::lapack::{OccupiedSubspace, OccupiedUpdateOptions};
use ndarray::{Array1, Array2};

/// Smallest matrix order that uses updates. Below it a full solve takes a few
/// milliseconds, so the timing-based choice below would only add run-to-run
/// noise to small calculations.
const MIN_DIMENSION: usize = 512;
/// Fock-DIIS commutator RMSD below which updates replace full solves.
const ENGAGE_RESIDUAL: f64 = 3.0e-3;
/// Updates must take less than this fraction of the fastest full solve.
const PROFIT_RATIO: f64 = 0.8;
/// Updates the profit test looks back over.
const RECENT: usize = 3;
/// Captures allowed: a later one would follow a rejected update.
const MAX_CAPTURES: usize = 2;
/// A previous-cycle energy rise larger than this forces a full solve.
const ENERGY_RISE: f64 = 1.0e-6;

/// Sweep tolerance on the largest change of the rotation `X`, as a fraction of
/// the Fock-DIIS residual RMSD of the cycle, and its floor.
const SWEEP_TOLERANCE_FACTOR: f64 = 0.1;
const SWEEP_TOLERANCE_FLOOR: f64 = 1.0e-10;

fn options(rmsd: f64) -> OccupiedUpdateOptions {
    OccupiedUpdateOptions {
        relative_tolerance: 0.0,
        absolute_tolerance: (SWEEP_TOLERANCE_FACTOR * rmsd).max(SWEEP_TOLERANCE_FLOOR),
        max_sweeps: 24,
        max_rotation: 0.3,
        min_gap: 1.0e-2,
    }
}

pub(crate) struct PseudoDiagonalization {
    subspace: OccupiedSubspace,
    previous_energy: Option<f64>,
    /// Fastest occupied-vector full solve so far (ms): the cost an update must
    /// beat. The minimum is robust against load spikes.
    full_solve_min_ms: f64,
    /// Wall time of the last updates (ms), newest last.
    recent_update_ms: Vec<f64>,
    /// Basis captures (full solves that keep every eigenvector).
    captures: usize,
    /// Updates do not beat full solves on this machine and thread count (or
    /// keep being rejected); full solves from then on.
    unprofitable: bool,
    debug: bool,
}

impl PseudoDiagonalization {
    pub(crate) fn new() -> Self {
        Self {
            subspace: OccupiedSubspace::new(),
            previous_energy: None,
            full_solve_min_ms: f64::INFINITY,
            recent_update_ms: Vec::new(),
            captures: 0,
            unprofitable: !OccupiedSubspace::is_worthwhile(),
            debug: diagnostic_env_var_os!("TB_DEBUG_PSEUDO_DIAG").is_some(),
        }
    }

    /// Occupied orbitals of `fock` into its first `nocc` columns (zeros after)
    /// and orbital energies into `emo`. `fock_error_rmsd` is this cycle's
    /// Fock-DIIS residual and `energy` the previous cycle's energy. Returns the
    /// solved vector count, `nocc`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve(
        &mut self,
        iteration: usize,
        eigensolver: &mut GeneralizedEigenSolver,
        fock: &mut Array2<f64>,
        overlap: &Array2<f64>,
        emo: &mut Array1<f64>,
        nocc: usize,
        fock_error_rmsd: Option<f64>,
        energy: f64,
    ) -> Result<usize> {
        let n = fock.nrows();
        let rose = self
            .previous_energy
            .is_some_and(|previous| energy - previous > ENERGY_RISE);
        self.previous_energy = Some(energy);
        // The first cycle reports a zero residual before any DIIS history.
        let engaged = iteration > 0
            && n >= MIN_DIMENSION
            && nocc > 0
            && nocc < n
            && !rose
            && !self.unprofitable
            && fock_error_rmsd.is_some_and(|rmsd| rmsd < ENGAGE_RESIDUAL);
        let rmsd = fock_error_rmsd.unwrap_or(f64::NAN);
        let started = crate::time::Instant::now();
        let elapsed_ms = || 1e3 * started.elapsed().as_secs_f64();
        if engaged && self.subspace.is_ready(n, nocc) {
            let values = emo.as_slice_mut().ok_or_else(|| {
                Error::InvalidInput("orbital-energy buffer must be contiguous".to_string())
            })?;
            let outcome = self
                .subspace
                .update(fock, values, &options(rmsd))
                .map_err(|error| Error::Numerical(error.to_string()))?;
            let ms = elapsed_ms();
            if outcome.is_ok() {
                self.recent_update_ms.push(ms);
                let recent = &self.recent_update_ms[self.recent_update_ms.len().saturating_sub(RECENT)..];
                let update_ms = recent.iter().copied().fold(f64::INFINITY, f64::min);
                if update_ms > PROFIT_RATIO * self.full_solve_min_ms {
                    self.unprofitable = true;
                    self.subspace.invalidate();
                }
                if self.debug {
                    eprintln!(
                        "DBG_PSEUDO_DIAG iter={} rmsd={rmsd:.3e} ms={ms:.1} update_min_ms={update_ms:.1} \
                         full_min_ms={:.1} unprofitable={} update={outcome:?}",
                        iteration + 1,
                        self.full_solve_min_ms,
                        self.unprofitable
                    );
                }
                return Ok(nocc);
            }
            if self.debug {
                eprintln!(
                    "DBG_PSEUDO_DIAG iter={} rmsd={rmsd:.3e} ms={ms:.1} update={outcome:?}",
                    iteration + 1
                );
            }
        }
        if engaged && self.captures < MAX_CAPTURES {
            eigensolver.solve_values_into_prepared_in_place(fock, overlap, emo)?;
            self.subspace
                .capture(fock, nocc)
                .map_err(|error| Error::Numerical(error.to_string()))?;
            self.captures += 1;
            if self.debug {
                eprintln!(
                    "DBG_PSEUDO_DIAG iter={} rmsd={rmsd:.3e} ms={:.1} full_solve=capture",
                    iteration + 1,
                    elapsed_ms()
                );
            }
        } else {
            // The retained basis stays valid; a later update starts from it.
            eigensolver.solve_values_up_to_prepared_in_place(fock, overlap, emo, nocc)?;
            let ms = elapsed_ms();
            self.full_solve_min_ms = self.full_solve_min_ms.min(ms);
            if self.debug {
                eprintln!(
                    "DBG_PSEUDO_DIAG iter={} rmsd={rmsd:.3e} ms={ms:.1} full_solve=occupied",
                    iteration + 1
                );
            }
        }
        Ok(nocc)
    }
}

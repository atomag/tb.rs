//! g-xTB Fock-matrix DIIS policy and history packing.
//!
//! The g-xTB paper only publishes the high-level SCF contract: Roothaan--Hall
//! diagonalization, Aufbau occupations, full-Fock DIIS, and optional level
//! shifting for difficult small-gap cases.  The binary exposes a generic DIIS
//! mixer with two-dimensional input/diff entry points.  This module keeps that
//! recovered boundary explicit without entangling it with the older SCC state
//! mixer used by the rest of tblite.

#[cfg(test)]
use crate::electronic::occupation::get_occupation;
use crate::error::{Error, Result};
use crate::scf::convergence::ConvergenceStatus;
use crate::scf::diis::DiisCoefficientSolver;
use crate::scf::types::ScfGxtbPeriodicPulay;
use ndarray::{Array1, Array2};

#[path = "fock_diis_packed.rs"]
mod packed;

const HARTREE_PER_EV: f64 = 1.0 / 27.211_386_245_988;

/// Binary-observed default g-xTB energy threshold printed by `xtb --gxtb`.
pub(crate) const GXTB_DEFAULT_ENERGY_CONVERGENCE: f64 = 1.0e-6;

/// Binary-observed default g-xTB density threshold printed by `xtb --gxtb`.
pub(crate) const GXTB_DEFAULT_DENSITY_CONVERGENCE: f64 = 2.0e-5;

/// Small-gap threshold used by the recovered optional level-shift trigger.
///
/// This value is intentionally conservative: it recognizes metallic or nearly
/// metallic PBC/spin cases such as Fe/O magnetite probes without altering normal
/// molecular g-xTB calculations.  The shift magnitude remains selectable.
pub(crate) const GXTB_SMALL_GAP_TRIGGER_HARTREE: f64 = 0.02 * HARTREE_PER_EV;

/// Return whether the g-xTB density/mixer residual is active for this printed
/// one-based macrocycle.
///
/// The released tblite iterator's convergence helper stores a zero density
/// error on the first printed row and only applies the density threshold when
/// `iteration > 1`.  Keeping this gate explicit prevents one-cycle probes from
/// falsely failing the binary's printed convergence policy.
pub(crate) const fn gxtb_density_convergence_is_enforced(one_based_cycle: usize) -> bool {
    one_based_cycle > 1
}

/// Binary-shaped convergence classification for the g-xTB SCF driver.
///
/// `delta_e` is treated by magnitude, while `delta_p` is ignored for the first
/// one-based macrocycle and compared strictly afterwards.  The strict comparison
/// matches the binary disassembly: equality with a threshold is still reported
/// as not converged.
pub(crate) fn gxtb_convergence_status_for_cycle(
    one_based_cycle: usize,
    delta_e: f64,
    delta_p: f64,
    energy_threshold: f64,
    density_threshold: f64,
) -> ConvergenceStatus {
    let energy_converged = delta_e.abs() < energy_threshold;
    let density_converged = if gxtb_density_convergence_is_enforced(one_based_cycle) {
        delta_p < density_threshold
    } else {
        true
    };
    match (energy_converged, density_converged) {
        (true, true) => ConvergenceStatus::FullyConverged,
        (true, false) => ConvergenceStatus::EnergyConverged,
        (false, true) => ConvergenceStatus::DensityConverged,
        (false, false) => ConvergenceStatus::NotConverged,
    }
}

/// Stateful convergence acceptance recovered from the released g-xTB binary.
///
/// This is deliberately named as released-binary behavior.  The checked-in
/// `ref/tblite/src/tblite/xtb/singlepoint.f90` recomputes and combines its
/// energy and density criteria with `.and.` on every cycle.  Across all 29
/// named x86_64 6.7.1 EO2Cl2 captures, the released executable instead stops
/// exactly at `max(first_energy_pass, first_active_density_pass)`.  Thus the
/// two criteria are latched across macrocycles.  The two non-simultaneous
/// terminal boundaries that make the distinction observable are:
///
/// - `z068_ero2cl2/released/stdout.txt`, cycle 48, energy only, SHA-256
///   `6864ae8734060d04817623f7bd632b470b212b03a8e8166e8e943c44bdfc90ba`
/// - `z065_tbo2cl2/released/stdout.txt`, cycle 74, density only, SHA-256
///   `fa8b793084fc94381c036439dc548a84ba4dff02d8b9c855e350191046e0c2f5`
///
/// Both live under
/// `var/gxtb_recovery/o13_alignment/f_element_eo2cl2_release_panel/`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GxtbConvergenceLatch {
    energy_passed: bool,
    density_passed: bool,
}

impl GxtbConvergenceLatch {
    pub(crate) fn observe(&mut self, one_based_cycle: usize, status: ConvergenceStatus) -> bool {
        self.energy_passed |= matches!(
            status,
            ConvergenceStatus::FullyConverged | ConvergenceStatus::EnergyConverged
        );
        self.density_passed |= gxtb_density_convergence_is_enforced(one_based_cycle)
            && matches!(
                status,
                ConvergenceStatus::FullyConverged | ConvergenceStatus::DensityConverged
            );
        self.energy_passed && self.density_passed
    }
}

#[derive(Debug, Clone)]
pub(crate) struct GxtbScfPolicy {
    pub fock_diis_max_vectors: usize,
    pub fock_simple_damping: f64,
    pub fock_diis_first_history_cycle: usize,
    pub fock_diis_start_cycle: usize,
    pub small_gap_trigger: f64,
    pub automatic_level_shift: Option<f64>,
}

impl GxtbScfPolicy {
    pub(crate) fn production_defaults() -> Self {
        Self {
            // x86 runtime dispatch and six released trajectories establish the
            // invariant stage sequence: cycle 1 identity, cycles 2--3 simple
            // damping by 0.2, then seven-vector full-Fock DIIS from cycle 4.
            fock_diis_max_vectors: 7,
            fock_simple_damping: 0.2,
            fock_diis_first_history_cycle: 3,
            fock_diis_start_cycle: 4,
            small_gap_trigger: GXTB_SMALL_GAP_TRIGGER_HARTREE,
            // The binary exposes optional level shifting but does not publish
            // the automatic magnitude.  Keep the trigger source-complete and
            // require explicit opt-in for the magnitude.
            automatic_level_shift: None,
        }
    }

    pub(crate) fn level_shift_for_cycle(
        &self,
        zero_based_cycle: usize,
        gap: Option<f64>,
        explicit_level_shift: Option<f64>,
    ) -> Option<f64> {
        if zero_based_cycle == 0 {
            return None;
        }
        if let Some(shift) = explicit_level_shift.filter(|shift| shift.is_finite() && *shift > 0.0)
        {
            return Some(shift);
        }
        let shift = self.automatic_level_shift?;
        let gap = gap?;
        (gap.is_finite() && gap >= 0.0 && gap < self.small_gap_trigger).then_some(shift)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct FockDiisSettings {
    pub max_vectors: usize,
    pub simple_damping: f64,
    pub first_history_cycle: usize,
    pub start_cycle: usize,
}

impl FockDiisSettings {
    pub(crate) fn from_policy(policy: &GxtbScfPolicy) -> Self {
        Self {
            max_vectors: policy.fock_diis_max_vectors.max(1),
            simple_damping: policy.fock_simple_damping.clamp(0.0, 1.0),
            first_history_cycle: policy.fock_diis_first_history_cycle.max(1),
            start_cycle: policy.fock_diis_start_cycle.max(1),
        }
    }
}

/// Full-Fock DIIS history in the binary-facing logical layout.
///
/// Layout:
///
/// \[
/// [F^{\alpha}_{00},F^{\alpha}_{10},\ldots,F^{\alpha}_{n-1,0},
///   F^{\alpha}_{01},\ldots,F^{\alpha}_{n-1,n-1},
///   F^{\beta}_{00},\ldots]
/// \]
///
/// That is, spin-major and AO-column-major inside each spin channel.  This
/// matches the Fortran two-dimensional view order exposed by the binary DIIS
/// symbols while keeping the Rust storage independent of ndarray strides.
#[cfg(test)]
pub(crate) fn pack_spin_major_column_major_fock(
    focks: &[Array2<f64>],
    nspin: usize,
) -> Result<Array1<f64>> {
    let nspin = nspin.max(1);
    let nao = validate_fock_channels(focks, nspin)?;
    let mut packed = Array1::<f64>::zeros(nspin * nao * nao);
    pack_spin_major_column_major_fock_into(focks, nspin, &mut packed)?;
    Ok(packed)
}

fn validate_fock_channels(focks: &[Array2<f64>], nspin: usize) -> Result<usize> {
    let nspin = nspin.max(1);
    if focks.len() < nspin {
        return Err(Error::InvalidInput(
            "not enough spin-channel Fock buffers for DIIS packing".to_string(),
        ));
    }
    let nao = focks
        .first()
        .map(|matrix| matrix.nrows())
        .ok_or_else(|| Error::InvalidInput("missing Fock matrix".to_string()))?;
    for (ispin, fock) in focks.iter().take(nspin).enumerate() {
        if fock.nrows() != nao || fock.ncols() != nao {
            return Err(Error::InvalidInput(format!(
                "spin-channel {ispin} Fock matrix is not square with the common AO dimension"
            )));
        }
    }
    Ok(nao)
}

#[cfg(test)]
fn pack_spin_major_column_major_fock_into(
    focks: &[Array2<f64>],
    nspin: usize,
    packed: &mut Array1<f64>,
) -> Result<()> {
    let nspin = nspin.max(1);
    let nao = validate_fock_channels(focks, nspin)?;
    let expected = nspin * nao * nao;
    if packed.len() != expected {
        return Err(Error::InvalidInput(format!(
            "DIIS packing workspace length {} does not match expected {}",
            packed.len(),
            expected
        )));
    }
    let mut k = 0usize;
    for ispin in 0..nspin {
        let fock = &focks[ispin];
        for col in 0..nao {
            for row in 0..nao {
                packed[k] = fock[[row, col]];
                k += 1;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn unpack_spin_major_column_major_fock(
    packed: &Array1<f64>,
    focks: &mut [Array2<f64>],
    nspin: usize,
) -> Result<()> {
    let nspin = nspin.max(1);
    if focks.len() < nspin {
        return Err(Error::InvalidInput(
            "not enough spin-channel Fock buffers for DIIS unpacking".to_string(),
        ));
    }
    let nao = focks
        .first()
        .map(|matrix| matrix.nrows())
        .ok_or_else(|| Error::InvalidInput("missing Fock matrix".to_string()))?;
    let expected = nspin * nao * nao;
    if packed.len() != expected {
        return Err(Error::InvalidInput(format!(
            "packed Fock history length {} does not match expected {}",
            packed.len(),
            expected
        )));
    }
    let mut k = 0usize;
    for ispin in 0..nspin {
        let fock = &mut focks[ispin];
        if fock.nrows() != nao || fock.ncols() != nao {
            return Err(Error::InvalidInput(format!(
                "spin-channel {ispin} Fock matrix is not square with the common AO dimension"
            )));
        }
        for col in 0..nao {
            for row in 0..nao {
                fock[[row, col]] = packed[k];
                k += 1;
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct FockDiisMixer {
    nao: usize,
    nspin: usize,
    settings: FockDiisSettings,
    raw_focks: Vec<Array1<f64>>,
    errors: Vec<Array1<f64>>,
    history_len: usize,
    gram: Array2<f64>,
    gram_len: usize,
    current_fock: Array1<f64>,
    previous_mixed_fock: Array1<f64>,
    has_previous_mixed_fock: bool,
    latest_error: Array1<f64>,
    /// Full Frobenius norm squared of `latest_error`, from its producing pass.
    latest_error_norm2: f64,
    has_latest_error: bool,
    coefficient_solver: DiisCoefficientSolver,
    last_coefficients: Option<Array1<f64>>,
    last_coefficients_accepted: bool,
    periodic_pulay: Option<ScfGxtbPeriodicPulay>,
}

impl FockDiisMixer {
    pub(crate) fn new(nao: usize, nspin: usize, settings: FockDiisSettings) -> Self {
        let nspin = nspin.max(1);
        let max_vectors = settings.max_vectors.max(1);
        let packed_len = nspin * packed::len(nao);
        Self {
            nao,
            nspin,
            settings: FockDiisSettings {
                max_vectors,
                ..settings
            },
            raw_focks: (0..max_vectors)
                .map(|_| Array1::zeros(packed_len))
                .collect(),
            errors: (0..max_vectors)
                .map(|_| Array1::zeros(packed_len))
                .collect(),
            history_len: 0,
            gram: Array2::zeros((max_vectors, max_vectors)),
            gram_len: 0,
            current_fock: Array1::zeros(packed_len),
            previous_mixed_fock: Array1::zeros(packed_len),
            has_previous_mixed_fock: false,
            latest_error: Array1::zeros(packed_len),
            latest_error_norm2: 0.0,
            has_latest_error: false,
            coefficient_solver: DiisCoefficientSolver::new(max_vectors),
            last_coefficients: None,
            last_coefficients_accepted: false,
            periodic_pulay: None,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.history_len = 0;
        self.gram_len = 0;
        self.current_fock.fill(0.0);
        self.previous_mixed_fock.fill(0.0);
        self.has_previous_mixed_fock = false;
        self.latest_error.fill(0.0);
        self.latest_error_norm2 = 0.0;
        self.has_latest_error = false;
        self.coefficient_solver.reset();
        self.last_coefficients = None;
        self.last_coefficients_accepted = false;
    }

    pub(crate) fn from_policy(nao: usize, nspin: usize, policy: &GxtbScfPolicy) -> Self {
        Self::new(nao, nspin, FockDiisSettings::from_policy(policy))
    }

    /// Changing the iteration policy invalidates the old extrapolation history.
    pub(crate) fn set_periodic_pulay(&mut self, policy: Option<ScfGxtbPeriodicPulay>) {
        if self.periodic_pulay != policy {
            self.reset();
            self.periodic_pulay = policy;
        }
    }

    pub(crate) fn last_coefficients(&self) -> Option<&Array1<f64>> {
        self.last_coefficients.as_ref()
    }

    pub(crate) fn last_coefficients_accepted(&self) -> bool {
        self.last_coefficients_accepted
    }

    #[cfg(test)]
    pub(crate) fn latest_error(&self) -> Option<Array1<f64>> {
        self.has_latest_error
            .then(|| packed::dense_column_major(&self.latest_error, self.nao, self.nspin))
    }

    #[cfg(test)]
    pub(super) fn ao_workspace_storage_addresses_for_test(&self) -> Vec<usize> {
        let mut addresses = self
            .raw_focks
            .iter()
            .chain(self.errors.iter())
            .chain([
                &self.current_fock,
                &self.previous_mixed_fock,
                &self.latest_error,
            ])
            .map(|workspace| workspace.as_ptr() as usize)
            .collect::<Vec<_>>();
        addresses.sort_unstable();
        addresses
    }

    /// Compare a candidate physical Fock with the retained current mixed operator.
    /// This check never changes extrapolation history or its residual baseline.
    pub(crate) fn returned_state_error_rmsd(&self, focks: &[Array2<f64>]) -> Result<f64> {
        if !self.has_previous_mixed_fock {
            return Err(Error::InvalidInput(
                "returned-state Fock check has no mixed operator".into(),
            ));
        }
        let mut candidate = Array1::zeros(self.previous_mixed_fock.len());
        packed::pack(focks, self.nspin, &mut candidate)?;
        for (value, previous) in candidate.iter_mut().zip(self.previous_mixed_fock.iter()) {
            *value -= *previous;
        }
        let rms = (packed::dot(&candidate, &candidate, self.nao, self.nspin)
            / (self.nspin * self.nao * self.nao) as f64)
            .sqrt();
        if !rms.is_finite() {
            return Err(Error::Numerical(
                "nonfinite returned-state Fock norm".into(),
            ));
        }
        Ok(rms)
    }

    pub(crate) fn latest_error_rmsd(&self) -> Option<f64> {
        self.has_latest_error.then(|| {
            if self.latest_error.is_empty() {
                0.0
            } else {
                (self.latest_error_norm2 / (self.nspin * self.nao * self.nao) as f64).sqrt()
            }
        })
    }

    /// Observe physical Fock changes while an orbital optimizer owns the step.
    /// Uses the identical packed full-matrix RMS convention without modifying
    /// the supplied Fock or inserting vectors into the extrapolation history.
    pub(crate) fn observe_unmixed_fock(&mut self, focks: &[Array2<f64>]) -> Result<()> {
        if self.has_previous_mixed_fock {
            self.latest_error_norm2 = packed::observe(
                focks,
                self.nspin,
                &self.previous_mixed_fock,
                &mut self.latest_error,
                Some(&mut self.current_fock),
                None,
            )?;
            std::mem::swap(&mut self.previous_mixed_fock, &mut self.current_fock);
        } else {
            packed::pack(focks, self.nspin, &mut self.previous_mixed_fock)?;
            self.latest_error.fill(0.0);
            self.latest_error_norm2 = 0.0;
        }
        self.has_latest_error = true;
        self.has_previous_mixed_fock = true;
        self.last_coefficients = None;
        self.last_coefficients_accepted = false;
        Ok(())
    }

    pub(crate) fn extrapolate_for_cycle(
        &mut self,
        zero_based_cycle: usize,
        focks: &mut [Array2<f64>],
        _gap: Option<f64>,
    ) -> Result<bool> {
        self.last_coefficients = None;
        self.last_coefficients_accepted = false;
        if !self.has_previous_mixed_fock {
            packed::pack(focks, self.nspin, &mut self.previous_mixed_fock)?;
            self.latest_error.fill(0.0);
            self.latest_error_norm2 = 0.0;
            self.has_latest_error = true;
            self.has_previous_mixed_fock = true;
            return Ok(false);
        }
        let one_based_cycle = zero_based_cycle + 1;
        // One pass forms the residual, its norm and the committed history
        // entries straight from the Fock rows.
        let slot = (one_based_cycle >= self.settings.first_history_cycle)
            .then(|| self.history_slot());
        let (fock_copy, error_copy) = match slot {
            Some(slot) => (Some(&mut self.raw_focks[slot]), Some(&mut self.errors[slot])),
            None => (None, None),
        };
        self.latest_error_norm2 = packed::observe(
            focks,
            self.nspin,
            &self.previous_mixed_fock,
            &mut self.latest_error,
            fock_copy,
            error_copy,
        )?;
        self.has_latest_error = true;

        let startup = one_based_cycle < self.settings.start_cycle;
        let periodic_linear = self
            .periodic_pulay
            .is_some_and(|policy| one_based_cycle % policy.interval() != 0);
        if startup || periodic_linear {
            let damping = if startup {
                self.settings.simple_damping
            } else {
                self.periodic_pulay.expect("periodic linear step").mixing()
            };
            damp_toward_error(&mut self.previous_mixed_fock, &self.latest_error, damping);
            packed::unpack(&self.previous_mixed_fock, focks, self.nspin)?;
            return Ok(true);
        }

        if self.history_len < 2 {
            return Err(Error::InvalidInput(format!(
                "released g-xTB Fock DIIS cycle {one_based_cycle} has only {} history vectors",
                self.history_len
            )));
        }

        // The inner products of retained errors survive damping-only cycles.
        let mut products = vec![0.0; self.history_len];
        for j in self.gram_len..self.history_len {
            packed::dots_with(
                &self.errors[..=j],
                &self.errors[j],
                self.nao,
                self.nspin,
                &mut products[..=j],
            );
            for (i, &value) in products[..=j].iter().enumerate() {
                self.gram[[i, j]] = value;
                self.gram[[j, i]] = value;
            }
        }
        self.gram_len = self.history_len;
        let coeffs = self.coefficient_solver.solve_fock_with_gram(
            self.history_len,
            |i, j| self.gram[[i, j]],
        )?;

        extrapolate_fock_history(&mut self.previous_mixed_fock,
            &self.raw_focks[..self.history_len], &coeffs);
        // Banerjee et al. (2016), equations (2)-(5), in equivalent affine
        // history form: sum_i c_i [F_i - (1-alpha)(F_i-M_i)]. The existing
        // history already owns both terms. No extra Fock, density or history
        // allocation is needed. This retains the same affine Pulay objective.
        if let Some(policy) = self.periodic_pulay.filter(|policy| policy.mixing() != 1.0) {
            for (coefficient, error) in coeffs.iter().zip(&self.errors[..self.history_len]) {
                let scale = (1.0 - policy.mixing()) * coefficient;
                for (mixed, residual) in self.previous_mixed_fock.iter_mut().zip(error.iter()) {
                    *mixed -= scale * residual;
                }
            }
        }
        packed::unpack(&self.previous_mixed_fock, focks, self.nspin)?;
        self.last_coefficients = Some(coeffs);
        self.last_coefficients_accepted = true;
        Ok(true)
    }

    /// Claim the history slot for the next observation, evicting the oldest
    /// vector (and its Gram row) once the history is full.
    fn history_slot(&mut self) -> usize {
        if self.history_len < self.settings.max_vectors {
            let destination = self.history_len;
            self.history_len += 1;
            destination
        } else {
            self.raw_focks.rotate_left(1);
            self.errors.rotate_left(1);
            self.gram_len = self.gram_len.saturating_sub(1);
            for i in 0..self.gram_len {
                for j in 0..self.gram_len {
                    self.gram[[i, j]] = self.gram[[i + 1, j + 1]];
                }
            }
            self.settings.max_vectors - 1
        }
    }

    #[cfg(test)]
    fn history_len_for_test(&self) -> usize {
        self.history_len
    }
}

/// `mixed += damping * error` on fixed chunks; elementwise, so any worker
/// count gives the same bits.
fn damp_toward_error(mixed: &mut Array1<f64>, error: &Array1<f64>, damping: f64) {
    const CHUNK: usize = 1 << 15;
    let error = error.as_slice().expect("contiguous Fock DIIS residual");
    let mixed = mixed.as_slice_mut().expect("contiguous Fock DIIS operator");
    let items: Vec<(usize, &mut [f64])> = mixed.chunks_mut(CHUNK).enumerate().collect();
    let workers = crate::parallel::thread_count(items.len(), error.len(), 1 << 15);
    crate::parallel::map_dynamic(items, workers, |_, (item, block)| {
        let start = item * CHUNK;
        let residuals = &error[start..start + block.len()];
        for (value, residual) in block.iter_mut().zip(residuals) {
            *value += damping * *residual;
        }
    });
}

// Pulay's affine constraint is sum(c)=1. Keep the numerical combination
// separate from solving its small Gram system so its invariants can be tested.
#[inline]
fn extrapolate_fock_history(output: &mut Array1<f64>, history: &[Array1<f64>],
    coefficients: &Array1<f64>) {
    debug_assert_eq!(history.len(), coefficients.len());
    let anchor = history.last().expect("nonempty Fock DIIS history");
    debug_assert_eq!(output.len(), anchor.len());
    // Sum(c)=1 is the exact Pulay constraint. Carry the common part once:
    // F_out=F_last + sum_{i<last} c_i (F_i-F_last). Near convergence the
    // differences are small, so large cancelling coefficients cannot amplify
    // the common O(1) operator's rounding noise. The newest coefficient is
    // fixed by the affine constraint rather than multiplying that baseline.
    // This is the same mathematical extrapolate and needs no AO workspace.
    // One pass over cache-sized chunks: every history vector is read once
    // and each element keeps the same accumulation order. Fixed chunks run on
    // the `TB_THREADS` cohort without changing any element's arithmetic.
    const CHUNK: usize = 2048;
    const CHUNKS_PER_ITEM: usize = 16;
    let anchor = anchor.as_slice().expect("contiguous Fock DIIS anchor");
    let sources: Vec<&[f64]> = history[..history.len() - 1]
        .iter()
        .map(|fock| fock.as_slice().expect("contiguous Fock DIIS history"))
        .collect();
    let output = output.as_slice_mut().expect("contiguous Fock DIIS output");
    let total = output.len();
    let items: Vec<(usize, &mut [f64])> =
        output.chunks_mut(CHUNK * CHUNKS_PER_ITEM).enumerate().collect();
    let workers = crate::parallel::thread_count(items.len(), total * history.len(), 1 << 15);
    crate::parallel::map_dynamic(items, workers, |_, (item, block)| {
        let block_start = item * CHUNK * CHUNKS_PER_ITEM;
        for (chunk, mixed) in block.chunks_mut(CHUNK).enumerate() {
            let start = block_start + chunk * CHUNK;
            let end = start + mixed.len();
            let base = &anchor[start..end];
            mixed.copy_from_slice(base);
            for (coefficient, fock) in coefficients.iter().zip(&sources) {
                for ((mixed, value), base) in mixed.iter_mut().zip(&fock[start..end]).zip(base) {
                    *mixed += coefficient * (value - base);
                }
            }
        }
    });
}

#[cfg(test)]
mod affine_history_tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn affine_diis_constant_fock_is_exact() {
        let operator = array![0.173947213, -1.259369673, 0.051421972, -0.857354646];
        let history = vec![operator.clone(); 3];
        let mut result = Array1::zeros(operator.len());
        // Exactly representable coefficients, with an exact affine sum of 1.
        let coefficients = array![-31.125, 64.25, -32.125];
        assert_eq!(coefficients.sum(), 1.0);
        extrapolate_fock_history(&mut result, &history, &coefficients);
        assert_eq!(result, operator, "DIIS changed a common operator via cancellation");
    }

    #[test]
    fn affine_diis_retains_nonzero_corrections_and_common_shift() {
        let coefficients = array![-31.125, 64.25, -32.125];
        let delta = 2.0_f64.powi(-18);
        let small = [array![delta, -2.0*delta], array![-delta, 4.0*delta],
            array![2.0*delta, 0.0]];
        let expected = &small[0]*coefficients[0] + &small[1]*coefficients[1]
            + &small[2]*coefficients[2];
        for shift in [0.0, 8.0, 1024.0, -1024.0] {
            let history: Vec<_> = small.iter().map(|x|x+shift).collect();
            let mut output = Array1::zeros(2);
            extrapolate_fock_history(&mut output, &history, &coefficients);
            assert_eq!(output, &expected+shift);
        }
        assert!(expected.iter().any(|x|x.abs()>1e-4));
    }

    #[test]
    fn affine_diis_single_history_and_signed_zero_are_finite() {
        let input=array![0.0, -0.0, 0.137, -1.357];
        let mut output=Array1::zeros(input.len());
        extrapolate_fock_history(&mut output, &[input.clone()], &array![1.0]);
        for (a,b) in input.iter().zip(&output) {assert_eq!(a.to_bits(),b.to_bits());}
        assert!(output.iter().all(|v|v.is_finite()));
    }
}

#[cfg(test)]
pub(crate) fn gxtb_unrestricted_occupation(
    nao: usize,
    nelec: f64,
    num_unpaired: f64,
) -> (Vec<f64>, Vec<Array1<f64>>) {
    get_occupation(nao, nelec, num_unpaired, 2)
}

#[cfg(test)]
#[path = "fock_diis_periodic_tests.rs"]
mod periodic_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returned_state_residual_is_current_and_does_not_mutate_mixer() {
        let mut mixer = FockDiisMixer::from_policy(2, 2, &GxtbScfPolicy::production_defaults());
        let zero = vec![Array2::zeros((2, 2)); 2];
        assert!(mixer.returned_state_error_rmsd(&zero).is_err());
        let mut first = zero.clone();
        mixer.extrapolate_for_cycle(0, &mut first, None).unwrap();
        let mut source = vec![Array2::from_elem((2, 2), 1e-9); 2];
        mixer.extrapolate_for_cycle(1, &mut source, None).unwrap();
        assert!(mixer.latest_error_rmsd().unwrap() < 1e-8);
        let before = format!("{mixer:?}");
        let candidate = vec![Array2::from_elem((2, 2), 1e-7); 2];
        let residual = mixer.returned_state_error_rmsd(&candidate).unwrap();
        assert!((residual - 9.98e-8).abs() < 1e-20);
        assert!(residual >= 1e-8);
        assert_eq!(format!("{mixer:?}"), before);
        assert_eq!(mixer.returned_state_error_rmsd(&source).unwrap(), 0.0);
        let mut invalid = candidate.clone();
        invalid[1][[0, 1]] = f64::NAN;
        assert!(mixer.returned_state_error_rmsd(&invalid).is_err());
        assert_eq!(format!("{mixer:?}"), before);
        let mut untouched = mixer.clone();
        let mut a = vec![Array2::from_elem((2, 2), 3e-9); 2];
        let mut b = a.clone();
        mixer.extrapolate_for_cycle(2, &mut a, None).unwrap();
        untouched.extrapolate_for_cycle(2, &mut b, None).unwrap();
        assert_eq!(a, b);
        assert_eq!(format!("{mixer:?}"), format!("{untouched:?}"));
        mixer.reset();
        assert!(mixer.returned_state_error_rmsd(&candidate).is_err());
    }

    #[test]
    fn unmixed_observer_matches_full_fock_rms_without_extrapolation_history() {
        let policy = GxtbScfPolicy::production_defaults();
        let mut mixer = FockDiisMixer::from_policy(2, 1, &policy);
        let a = vec![mat2(1.0, 2.0, 2.0, 3.0)];
        let b = vec![mat2(2.0, 4.0, 4.0, 7.0)];
        let saved = b.clone();
        mixer.observe_unmixed_fock(&a).unwrap();
        assert_eq!(mixer.latest_error_rmsd(), Some(0.0));
        mixer.observe_unmixed_fock(&b).unwrap();
        let expected = ((1.0_f64 + 4.0 + 4.0 + 16.0) / 4.0).sqrt();
        assert!((mixer.latest_error_rmsd().unwrap() - expected).abs() < 1e-15);
        assert_eq!(b, saved);
        assert_eq!(mixer.history_len, 0);
        assert!(mixer.last_coefficients().is_none());
        // Rejected trial rotations are never observed; retrying the same
        // accepted physical source keeps its exact zero Fock change.
        mixer.observe_unmixed_fock(&b).unwrap();
        assert_eq!(mixer.latest_error_rmsd(), Some(0.0));
        mixer.reset();
        assert!(mixer.latest_error_rmsd().is_none());
        let mut normal = a.clone();
        assert!(!mixer.extrapolate_for_cycle(0, &mut normal, None).unwrap());
        assert_eq!(normal, a);
        assert_eq!(mixer.latest_error_rmsd(), Some(0.0));
    }


    use serde_json::Value;
    #[cfg(feature = "diagnostic-tests")]
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;

    fn mat2(a00: f64, a01: f64, a10: f64, a11: f64) -> Array2<f64> {
        Array2::from_shape_vec((2, 2), vec![a00, a01, a10, a11]).unwrap()
    }

    fn fixture_exact_f64(value: &Value) -> Vec<f64> {
        let text = value.as_str().expect("exact f64 hexadecimal string");
        assert_eq!(text.len() % 16, 0, "exact f64 hexadecimal extent");
        text.as_bytes()
            .chunks_exact(16)
            .map(|chunk| {
                let mut bytes = [0_u8; 8];
                for index in 0..8 {
                    bytes[index] = u8::from_str_radix(
                        std::str::from_utf8(&chunk[2 * index..2 * index + 2]).unwrap(),
                        16,
                    )
                    .unwrap();
                }
                f64::from_le_bytes(bytes)
            })
            .collect()
    }

    fn fixture_fock_channels(value: &Value, nao: usize, nspin: usize) -> Vec<Array2<f64>> {
        let channels = value.as_array().expect("Fock channel array");
        assert_eq!(channels.len(), nspin);
        channels
            .iter()
            .map(|channel| {
                let values = fixture_exact_f64(&channel["values_le_hex"]);
                assert_eq!(values.len(), nao * nao);
                Array2::from_shape_fn((nao, nao), |(row, col)| values[col * nao + row])
            })
            .collect()
    }

    fn boundary_fock_channels(value: &Value, nao: usize, nspin: usize) -> Vec<Array2<f64>> {
        let shape = value["shape"]
            .as_array()
            .expect("boundary Fock shape")
            .iter()
            .map(|extent| extent.as_u64().expect("boundary Fock extent") as usize)
            .collect::<Vec<_>>();
        assert_eq!(shape, [nao, nao, nspin]);
        let values = value["values"]
            .as_array()
            .expect("boundary Fock values")
            .iter()
            .map(|value| value.as_f64().expect("finite boundary Fock value"))
            .collect::<Vec<_>>();
        assert_eq!(values.len(), nao * nao * nspin);
        (0..nspin)
            .map(|spin| {
                let offset = spin * nao * nao;
                Array2::from_shape_fn((nao, nao), |(row, col)| values[offset + col * nao + row])
            })
            .collect()
    }

    #[test]
    #[cfg(feature = "diagnostic-tests")]
    // Opt-in: dense-arithmetic diagnostic: production alignment is forbidden by the dense stop rule
    fn fe3o4_released_cycle10_high_gain_diis_replays() {
        let capture_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../var/gxtb_recovery/o12_periodic/fe3o4_cycles1_11_diis_x86_A.jsonl");
        let mut records = BTreeMap::new();
        for line in fs::read_to_string(&capture_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", capture_path.display()))
            .lines()
        {
            let record: Value = serde_json::from_str(line).expect("released Fe3O4 JSONL record");
            let cycle = record["cycle"].as_u64().expect("released cycle") as usize;
            let label = record["label"]
                .as_str()
                .expect("released label")
                .to_string();
            assert!(records.insert((cycle, label), record).is_none());
        }
        let payload = |cycle: usize, label: &str| -> &Value {
            &records
                .get(&(cycle, label.to_string()))
                .unwrap_or_else(|| panic!("released Fe3O4 cycle {cycle} {label}"))["payload"]
        };
        let nao = payload(1, "raw_pre_fock_mixer")["fock"]["shape"][0]
            .as_u64()
            .expect("Fe3O4 AO extent") as usize;
        let nspin = payload(1, "raw_pre_fock_mixer")["fock"]["shape"][2]
            .as_u64()
            .expect("Fe3O4 spin extent") as usize;
        assert_eq!((nao, nspin), (43, 2));

        let mut mixer =
            FockDiisMixer::from_policy(nao, nspin, &GxtbScfPolicy::production_defaults());
        let mut cycle10_fock_error = 0.0_f64;
        for cycle in 1..=10 {
            let mut actual =
                boundary_fock_channels(&payload(cycle, "raw_pre_fock_mixer")["fock"], nao, nspin);
            let expected =
                boundary_fock_channels(&payload(cycle, "solve_input")["fock"], nao, nspin);
            mixer
                .extrapolate_for_cycle(cycle - 1, &mut actual, None)
                .unwrap_or_else(|error| panic!("Fe3O4 cycle {cycle} DIIS replay: {error}"));
            if cycle == 10 {
                for (actual_channel, expected_channel) in actual.iter().zip(&expected) {
                    for (actual, expected) in actual_channel.iter().zip(expected_channel) {
                        cycle10_fock_error = cycle10_fock_error.max((actual - expected).abs());
                    }
                }
            }
        }

        let released_solution = payload(10, "diis_solution")["solution"]["values"]
            .as_array()
            .expect("released cycle-10 DIIS solution")
            .iter()
            .map(|value| value.as_f64().expect("finite released DIIS coefficient"))
            .collect::<Vec<_>>();
        assert_eq!(released_solution.len(), 8);
        let actual_coefficients = mixer
            .last_coefficients()
            .expect("Rust cycle-10 DIIS coefficients");
        let coefficient_error = actual_coefficients
            .iter()
            .zip(&released_solution[..7])
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "O12 Fe3O4 cycle-10 DIIS replay: fock={cycle10_fock_error:.16e} coefficients={coefficient_error:.16e}"
        );
        assert!(
            coefficient_error <= 5.0e-10,
            "Fe3O4 cycle-10 DIIS coefficient mismatch {coefficient_error:.16e}"
        );
        assert!(
            cycle10_fock_error <= 5.0e-13,
            "Fe3O4 cycle-10 mixed-Fock mismatch {cycle10_fock_error:.16e}"
        );
    }

    #[test]
    fn gxtb_convergence_policy_ignores_density_on_first_macrocycle_like_binary() {
        assert!(!gxtb_density_convergence_is_enforced(1));
        assert_eq!(
            gxtb_convergence_status_for_cycle(
                1,
                0.5 * GXTB_DEFAULT_ENERGY_CONVERGENCE,
                1.0,
                GXTB_DEFAULT_ENERGY_CONVERGENCE,
                GXTB_DEFAULT_DENSITY_CONVERGENCE,
            ),
            ConvergenceStatus::FullyConverged
        );
        assert_eq!(
            gxtb_convergence_status_for_cycle(
                1,
                2.0 * GXTB_DEFAULT_ENERGY_CONVERGENCE,
                1.0,
                GXTB_DEFAULT_ENERGY_CONVERGENCE,
                GXTB_DEFAULT_DENSITY_CONVERGENCE,
            ),
            ConvergenceStatus::DensityConverged
        );
    }

    #[test]
    fn gxtb_convergence_policy_enforces_density_from_second_macrocycle() {
        assert!(gxtb_density_convergence_is_enforced(2));
        assert_eq!(
            gxtb_convergence_status_for_cycle(
                2,
                0.5 * GXTB_DEFAULT_ENERGY_CONVERGENCE,
                10.0 * GXTB_DEFAULT_DENSITY_CONVERGENCE,
                GXTB_DEFAULT_ENERGY_CONVERGENCE,
                GXTB_DEFAULT_DENSITY_CONVERGENCE,
            ),
            ConvergenceStatus::EnergyConverged
        );
        assert_eq!(
            gxtb_convergence_status_for_cycle(
                2,
                2.0 * GXTB_DEFAULT_ENERGY_CONVERGENCE,
                10.0 * GXTB_DEFAULT_DENSITY_CONVERGENCE,
                GXTB_DEFAULT_ENERGY_CONVERGENCE,
                GXTB_DEFAULT_DENSITY_CONVERGENCE,
            ),
            ConvergenceStatus::NotConverged
        );
    }

    #[test]
    fn gxtb_convergence_policy_uses_strict_thresholds() {
        assert_eq!(
            gxtb_convergence_status_for_cycle(
                2,
                GXTB_DEFAULT_ENERGY_CONVERGENCE,
                0.5 * GXTB_DEFAULT_DENSITY_CONVERGENCE,
                GXTB_DEFAULT_ENERGY_CONVERGENCE,
                GXTB_DEFAULT_DENSITY_CONVERGENCE,
            ),
            ConvergenceStatus::DensityConverged
        );
        assert_eq!(
            gxtb_convergence_status_for_cycle(
                2,
                0.5 * GXTB_DEFAULT_ENERGY_CONVERGENCE,
                GXTB_DEFAULT_DENSITY_CONVERGENCE,
                GXTB_DEFAULT_ENERGY_CONVERGENCE,
                GXTB_DEFAULT_DENSITY_CONVERGENCE,
            ),
            ConvergenceStatus::EnergyConverged
        );
    }

    #[test]
    fn released_gxtb_latches_energy_and_density_convergence_across_cycles() {
        // Named released-binary captures, same x86_64 binary and OMP=1:
        // ErO2Cl2 cycle 48: dE=4.1058961e-7, dP=8.5321093e-5
        //   var/gxtb_recovery/o13_alignment/f_element_eo2cl2_release_panel/
        //   z068_ero2cl2/released/stdout.txt
        //   sha256 6864ae8734060d04817623f7bd632b470b212b03a8e8166e8e943c44bdfc90ba
        // TbO2Cl2 cycle 74: dE=-1.2480221e-6, dP=1.4974297e-5
        //   var/gxtb_recovery/o13_alignment/f_element_eo2cl2_release_panel/
        //   z065_tbo2cl2/released/stdout.txt
        //   sha256 fa8b793084fc94381c036439dc548a84ba4dff02d8b9c855e350191046e0c2f5
        let mut er = GxtbConvergenceLatch::default();
        assert!(!er.observe(1, ConvergenceStatus::DensityConverged));
        assert!(!er.observe(30, ConvergenceStatus::DensityConverged));
        assert!(!er.observe(47, ConvergenceStatus::NotConverged));
        assert!(er.observe(48, ConvergenceStatus::EnergyConverged));

        let mut tb = GxtbConvergenceLatch::default();
        assert!(!tb.observe(53, ConvergenceStatus::EnergyConverged));
        assert!(!tb.observe(73, ConvergenceStatus::NotConverged));
        assert!(tb.observe(74, ConvergenceStatus::DensityConverged));

        let mut simultaneous = GxtbConvergenceLatch::default();
        assert!(simultaneous.observe(10, ConvergenceStatus::FullyConverged));
    }

    #[test]
    fn fock_history_layout_is_spin_major_and_column_major() {
        let alpha = mat2(1.0, 2.0, 3.0, 4.0);
        let beta = mat2(10.0, 20.0, 30.0, 40.0);
        let packed = pack_spin_major_column_major_fock(&[alpha, beta], 2).unwrap();
        assert_eq!(
            packed.to_vec(),
            vec![1.0, 3.0, 2.0, 4.0, 10.0, 30.0, 20.0, 40.0]
        );
    }

    #[test]
    fn fock_history_roundtrips_multiple_spin_channels() {
        let alpha = mat2(1.0, 2.0, 3.0, 4.0);
        let beta = mat2(10.0, 20.0, 30.0, 40.0);
        let packed = pack_spin_major_column_major_fock(&[alpha.clone(), beta.clone()], 2).unwrap();
        let mut unpacked = vec![Array2::zeros((2, 2)), Array2::zeros((2, 2))];
        unpack_spin_major_column_major_fock(&packed, &mut unpacked, 2).unwrap();
        assert_eq!(unpacked[0], alpha);
        assert_eq!(unpacked[1], beta);
    }

    #[test]
    fn released_fock_mixer_defaults_are_simple_then_seven_vector_diis() {
        let policy = GxtbScfPolicy::production_defaults();
        assert_eq!(policy.fock_diis_max_vectors, 7);
        assert_eq!(policy.fock_simple_damping, 0.2);
        assert_eq!(policy.fock_diis_first_history_cycle, 3);
        assert_eq!(policy.fock_diis_start_cycle, 4);
    }

    #[test]
    fn released_fock_mixer_uses_previous_mixed_residual_and_exact_stage_schedule() {
        let policy = GxtbScfPolicy::production_defaults();
        let mut mixer = FockDiisMixer::from_policy(1, 1, &policy);

        let mut cycle1 = vec![Array2::from_elem((1, 1), 0.0)];
        let mut cycle2 = vec![Array2::from_elem((1, 1), 10.0)];
        let mut cycle3 = vec![Array2::from_elem((1, 1), 6.0)];
        let mut cycle4 = vec![Array2::from_elem((1, 1), 5.0)];

        assert!(!mixer.extrapolate_for_cycle(0, &mut cycle1, None).unwrap());
        assert!(mixer.extrapolate_for_cycle(1, &mut cycle2, None).unwrap());
        assert_eq!(cycle2[0][[0, 0]], 2.0);
        assert_eq!(mixer.latest_error().unwrap().to_vec(), vec![10.0]);

        assert!(mixer.extrapolate_for_cycle(2, &mut cycle3, None).unwrap());
        assert_eq!(cycle3[0][[0, 0]], 2.8);
        assert_eq!(mixer.latest_error().unwrap().to_vec(), vec![4.0]);
        assert_eq!(mixer.history_len_for_test(), 1);

        assert!(mixer.extrapolate_for_cycle(3, &mut cycle4, None).unwrap());
        let coefficients = mixer.last_coefficients().unwrap();
        assert!((coefficients[0] + 11.0 / 9.0).abs() < 1.0e-12);
        assert!((coefficients[1] - 20.0 / 9.0).abs() < 1.0e-12);
        assert!((cycle4[0][[0, 0]] - 34.0 / 9.0).abs() < 1.0e-12);
        assert_eq!(mixer.latest_error().unwrap().to_vec(), vec![2.2]);
    }

    #[test]
    fn fock_mixer_recycles_all_ao_sized_workspace_storage() {
        let settings = FockDiisSettings {
            max_vectors: 2,
            simple_damping: 0.2,
            first_history_cycle: 2,
            start_cycle: 30,
        };
        let mut mixer = FockDiisMixer::new(2, 1, settings);
        let initial_storage = mixer.ao_workspace_storage_addresses_for_test();

        for cycle in 0..12 {
            let mut fock = vec![Array2::from_shape_fn((2, 2), |(row, col)| {
                cycle as f64 + 0.25 * row.min(col) as f64 + 0.5 * row.max(col) as f64
            })];
            mixer.extrapolate_for_cycle(cycle, &mut fock, None).unwrap();
        }

        assert_eq!(
            mixer.ao_workspace_storage_addresses_for_test(),
            initial_storage,
            "an AO-sized DIIS buffer was replaced instead of recycled"
        );
    }

    #[test]
    fn nacoo2_released_raw_focks_replay_through_exact_mixer_boundaries() {
        let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gxtb/pbc_o12/nacoo2_layered/macrocycle_boundaries.json");
        let fixture: Value = serde_json::from_str(
            &fs::read_to_string(&fixture_path)
                .unwrap_or_else(|error| panic!("read {}: {error}", fixture_path.display())),
        )
        .expect("parse NaCoO2 macrocycle boundaries");
        assert_eq!(fixture["schema"], "gxtb-o12-pbc-macrocycle-boundaries-v1");
        let checkpoints = fixture["checkpoints"]
            .as_array()
            .expect("NaCoO2 checkpoints");
        let nao = checkpoints[0]["records"]["raw_pre_fock_mixer"]["payload"]["fock"]["shape"][0]
            .as_u64()
            .expect("NaCoO2 AO extent") as usize;
        let nspin = 1;
        let mut mixer =
            FockDiisMixer::from_policy(nao, nspin, &GxtbScfPolicy::production_defaults());
        let mut worst = 0.0_f64;

        for checkpoint in &checkpoints[..4] {
            let cycle = checkpoint["cycle"].as_u64().expect("cycle") as usize;
            let mut actual = boundary_fock_channels(
                &checkpoint["records"]["raw_pre_fock_mixer"]["payload"]["fock"],
                nao,
                nspin,
            );
            let expected = boundary_fock_channels(
                &checkpoint["records"]["solve_input"]["payload"]["fock"],
                nao,
                nspin,
            );
            let applied = mixer
                .extrapolate_for_cycle(cycle - 1, &mut actual, None)
                .unwrap_or_else(|error| panic!("NaCoO2 cycle {cycle} Fock mixer: {error}"));
            assert_eq!(applied, cycle > 1, "NaCoO2 cycle {cycle} mixer stage");
            let error = actual[0]
                .iter()
                .zip(expected[0].iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            eprintln!("O12.6b NaCoO2 cycle {cycle} mixed-Fock max_abs={error:.16e}");
            worst = worst.max(error);
        }
        assert!(
            worst <= 5.0e-13,
            "NaCoO2 released mixed-Fock replay mismatch {worst:.16e}"
        );
    }

    #[test]
    fn six_case_released_staged_fock_mixer_trajectories_match() {
        let fixture_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("gxtb");
        let mut fock_max = 0.0_f64;
        let mut residual_max = 0.0_f64;
        let mut coefficient_max = 0.0_f64;

        for owner in [
            "water_normal",
            "co2_linear",
            "nacl_236",
            "h2s_bent",
            "so2_bent",
            "sf6_octa",
        ] {
            let payload = fs::read_to_string(fixture_root.join(owner).join("scf_cycles.json"))
                .unwrap_or_else(|error| panic!("{owner} O9 fixture: {error}"));
            let fixture: Value = serde_json::from_str(&payload).unwrap();
            assert_eq!(fixture["schema_version"].as_u64(), Some(3));
            let nao = fixture["dimensions"]["nao"].as_u64().unwrap() as usize;
            let nspin = fixture["dimensions"]["nspin"].as_u64().unwrap() as usize;
            let trajectory = &fixture["released_fock_mixer_trajectory"];
            assert_eq!(trajectory["simple_damping"].as_f64(), Some(0.2));
            assert_eq!(trajectory["diis_history"].as_u64(), Some(7));
            assert_eq!(trajectory["first_history_cycle"].as_u64(), Some(3));
            assert_eq!(trajectory["first_diis_cycle"].as_u64(), Some(4));
            let cycles = trajectory["cycles"]
                .as_array()
                .expect("released Fock mixer trajectory cycles");
            assert_eq!(
                cycles.last().and_then(|cycle| cycle["terminal"].as_bool()),
                Some(true),
                "{owner} terminal cycle marker"
            );

            let policy = GxtbScfPolicy::production_defaults();
            let mut mixer = FockDiisMixer::from_policy(nao, nspin, &policy);
            for (index, cycle) in cycles.iter().enumerate() {
                let iteration = cycle["iteration"].as_u64().unwrap() as usize;
                assert_eq!(iteration, index + 1, "{owner} contiguous trajectory");
                let mut actual = fixture_fock_channels(&cycle["raw_pre_mixer_fock"], nao, nspin);
                let expected = fixture_fock_channels(&cycle["mixed_solve_fock"], nao, nspin);
                let expected_residual = fixture_exact_f64(&cycle["error_vector_values_le_hex"]);
                let applied = mixer
                    .extrapolate_for_cycle(iteration - 1, &mut actual, None)
                    .unwrap_or_else(|error| panic!("{owner} cycle {iteration}: {error}"));
                assert_eq!(applied, iteration > 1, "{owner} cycle {iteration} stage");
                for (actual_channel, expected_channel) in actual.iter().zip(&expected) {
                    for (actual, expected) in actual_channel.iter().zip(expected_channel.iter()) {
                        fock_max = fock_max.max((actual - expected).abs());
                    }
                }
                let actual_residual = mixer.latest_error().expect("latest Fock residual");
                for (actual, expected) in actual_residual.iter().zip(&expected_residual) {
                    residual_max = residual_max.max((actual - expected).abs());
                }
                if iteration >= 4 {
                    let expected_coefficients =
                        fixture_exact_f64(&cycle["diis_coefficients_values_le_hex"]);
                    let actual_coefficients = mixer
                        .last_coefficients()
                        .expect("released DIIS coefficients");
                    assert_eq!(actual_coefficients.len(), expected_coefficients.len());
                    for (actual, expected) in actual_coefficients.iter().zip(&expected_coefficients)
                    {
                        coefficient_max = coefficient_max.max((actual - expected).abs());
                    }
                } else {
                    assert!(cycle["diis_coefficients_values_le_hex"].is_null());
                }
            }
        }

        eprintln!(
            "O9.5 released staged Fock mixer maxima: fock={fock_max:.3e} residual={residual_max:.3e} coefficients={coefficient_max:.3e}"
        );
        assert!(
            fock_max <= 5.0e-13,
            "released mixed Fock error {fock_max:.16e}"
        );
        assert!(
            residual_max <= 5.0e-14,
            "released convergence residual error {residual_max:.16e}"
        );
        assert!(
            coefficient_max <= 5.0e-8,
            "released DIIS coefficient error {coefficient_max:.16e}"
        );
    }

    #[test]
    fn gxtb_level_shift_trigger_is_small_gap_and_after_first_cycle_only() {
        let policy = GxtbScfPolicy {
            automatic_level_shift: Some(0.25),
            small_gap_trigger: 0.02 * HARTREE_PER_EV,
            ..GxtbScfPolicy::production_defaults()
        };
        assert_eq!(policy.level_shift_for_cycle(0, Some(0.0), None), None);
        assert_eq!(policy.level_shift_for_cycle(1, Some(0.10), None), None);
        assert_eq!(
            policy.level_shift_for_cycle(1, Some(0.008 * HARTREE_PER_EV), None),
            Some(0.25)
        );
        assert_eq!(
            policy.level_shift_for_cycle(1, Some(0.008 * HARTREE_PER_EV), Some(0.40)),
            Some(0.40)
        );
    }

    #[test]
    fn gxtb_policy_uses_strict_aufbau_integer_unrestricted_occupation() {
        let (nel, focc) = gxtb_unrestricted_occupation(12, 10.0, 2.0);
        assert_eq!(nel, vec![6.0, 4.0]);
        let alpha = &focc[0];
        let beta = &focc[1];
        assert_eq!(alpha.iter().sum::<f64>(), 6.0);
        assert_eq!(beta.iter().sum::<f64>(), 4.0);
        assert!(alpha.iter().all(|occ| *occ == 0.0 || *occ == 1.0));
        assert!(beta.iter().all(|occ| *occ == 0.0 || *occ == 1.0));
    }

    #[test]
    fn gxtb_stopping_norm_defaults_match_binary_headers() {
        assert_eq!(GXTB_DEFAULT_ENERGY_CONVERGENCE, 1.0e-6);
        assert_eq!(GXTB_DEFAULT_DENSITY_CONVERGENCE, 2.0e-5);
    }
}

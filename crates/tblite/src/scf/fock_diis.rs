//! g-xTB Fock-matrix DIIS policy and history packing.
//!
//! The g-xTB paper only publishes the high-level SCF contract: Roothaan--Hall
//! diagonalization, Aufbau occupations, full-Fock DIIS, and optional level
//! shifting for difficult small-gap cases.  The binary exposes a generic DIIS
//! mixer with two-dimensional input/diff entry points.  This module keeps that
//! recovered boundary explicit without entangling it with the older SCC state
//! mixer used by the rest of tblite.

use crate::error::{Error, Result};
use crate::scf::convergence::ConvergenceStatus;
use crate::scf::diis::{solve_guarded_coefficients, DiisCoefficientSolver, DiisGuardConfig};
#[cfg(test)]
use crate::wavefunction::occupation::get_occupation;
use ndarray::{Array1, Array2};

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

#[derive(Debug, Clone)]
pub(crate) struct GxtbScfPolicy {
    pub fock_diis_enabled: bool,
    pub fock_diis_max_vectors: usize,
    pub fock_diis_damping: f64,
    pub fock_diis_start_cycle: usize,
    pub small_gap_trigger: f64,
    pub automatic_level_shift: Option<f64>,
}

impl GxtbScfPolicy {
    pub(crate) fn recovered_default() -> Self {
        Self {
            // The paper requires full-Fock DIIS.  An environment switch is kept
            // only for debugging regressions against the older SCC state mixer.
            fock_diis_enabled: true,
            fock_diis_max_vectors: 8,
            fock_diis_damping: 1.0,
            // Cycle numbers are one-based in printed SCF tables.  The first
            // extrapolated Fock can only be formed once two Fock residuals
            // exist, i.e. on the third macroiteration.
            fock_diis_start_cycle: 3,
            small_gap_trigger: GXTB_SMALL_GAP_TRIGGER_HARTREE,
            // The binary exposes optional level shifting but does not publish
            // the automatic magnitude.  Keep the trigger source-complete and
            // require explicit opt-in for the magnitude.
            automatic_level_shift: None,
        }
    }

    pub(crate) fn from_env() -> Self {
        let mut policy = Self::recovered_default();
        if let Some(enabled) = env_bool("TB_GXTB_FOCK_DIIS") {
            policy.fock_diis_enabled = enabled;
        }
        if let Ok(value) = std::env::var("TB_GXTB_FOCK_DIIS_HISTORY") {
            if let Ok(parsed) = value.trim().parse::<usize>() {
                policy.fock_diis_max_vectors = parsed.max(1);
            }
        }
        if let Ok(value) = std::env::var("TB_GXTB_FOCK_DIIS_DAMPING") {
            if let Ok(parsed) = value.trim().parse::<f64>() {
                if parsed.is_finite() {
                    policy.fock_diis_damping = parsed.clamp(0.0, 1.0);
                }
            }
        }
        if let Ok(value) = std::env::var("TB_GXTB_FOCK_DIIS_START") {
            if let Ok(parsed) = value.trim().parse::<usize>() {
                policy.fock_diis_start_cycle = parsed.max(1);
            }
        }
        if let Ok(value) = std::env::var("TB_GXTB_SMALL_GAP_EV") {
            if let Ok(parsed) = value.trim().parse::<f64>() {
                if parsed.is_finite() && parsed > 0.0 {
                    policy.small_gap_trigger = parsed * HARTREE_PER_EV;
                }
            }
        }
        if let Ok(value) = std::env::var("TB_GXTB_AUTO_LEVEL_SHIFT") {
            if let Ok(parsed) = value.trim().parse::<f64>() {
                if parsed.is_finite() && parsed > 0.0 {
                    policy.automatic_level_shift = Some(parsed);
                }
            }
        }
        policy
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
    pub damping: f64,
    pub start_cycle: usize,
    pub coeff_cap: f64,
    pub ridge_gap: f64,
    pub gap_temperature: f64,
    pub min_gap_factor: f64,
}

impl FockDiisSettings {
    pub(crate) fn from_policy(policy: &GxtbScfPolicy) -> Self {
        Self {
            max_vectors: policy.fock_diis_max_vectors.max(1),
            damping: policy.fock_diis_damping.clamp(0.0, 1.0),
            start_cycle: policy.fock_diis_start_cycle.max(1),
            coeff_cap: 64.0,
            ridge_gap: 1.0e-12,
            gap_temperature: 3000.0 * 3.166_811_563e-6,
            min_gap_factor: 0.2,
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
pub(crate) fn pack_spin_major_column_major_fock(
    focks: &[Array2<f64>],
    nspin: usize,
) -> Result<Array1<f64>> {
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
    let mut packed = Array1::<f64>::zeros(nspin * nao * nao);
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
    Ok(packed)
}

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
    nspin: usize,
    nao: usize,
    settings: FockDiisSettings,
    raw_focks: Vec<Array1<f64>>,
    errors: Vec<Array1<f64>>,
    previous_raw_fock: Option<Array1<f64>>,
    coefficient_solver: DiisCoefficientSolver,
    last_coefficients: Option<Array1<f64>>,
    last_coefficients_accepted: bool,
    gap: Option<f64>,
}

impl FockDiisMixer {
    pub(crate) fn new(nao: usize, nspin: usize, settings: FockDiisSettings) -> Self {
        let nspin = nspin.max(1);
        let max_vectors = settings.max_vectors.max(1);
        Self {
            nspin,
            nao,
            settings: FockDiisSettings {
                max_vectors,
                ..settings
            },
            raw_focks: Vec::with_capacity(max_vectors),
            errors: Vec::with_capacity(max_vectors),
            previous_raw_fock: None,
            coefficient_solver: DiisCoefficientSolver::new(max_vectors),
            last_coefficients: None,
            last_coefficients_accepted: false,
            gap: None,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.raw_focks.clear();
        self.errors.clear();
        self.previous_raw_fock = None;
        self.coefficient_solver.reset();
        self.last_coefficients = None;
        self.last_coefficients_accepted = false;
        self.gap = None;
    }

    pub(crate) fn from_policy(nao: usize, nspin: usize, policy: &GxtbScfPolicy) -> Self {
        Self::new(nao, nspin, FockDiisSettings::from_policy(policy))
    }

    pub(crate) fn last_coefficients(&self) -> Option<&Array1<f64>> {
        self.last_coefficients.as_ref()
    }

    pub(crate) fn last_coefficients_accepted(&self) -> bool {
        self.last_coefficients_accepted
    }

    pub(crate) fn extrapolate_for_cycle(
        &mut self,
        zero_based_cycle: usize,
        focks: &mut [Array2<f64>],
        gap: Option<f64>,
    ) -> Result<bool> {
        self.gap = gap;
        self.last_coefficients = None;
        self.last_coefficients_accepted = false;
        let current = pack_spin_major_column_major_fock(focks, self.nspin)?;
        let Some(previous) = self.previous_raw_fock.as_ref() else {
            self.previous_raw_fock = Some(current);
            return Ok(false);
        };
        let error = &current - previous;
        self.previous_raw_fock = Some(current.clone());
        self.commit_history(current.clone(), error);

        let one_based_cycle = zero_based_cycle + 1;
        if one_based_cycle < self.settings.start_cycle || self.raw_focks.len() < 2 {
            return Ok(false);
        }

        let coeffs = match self.solve_guarded_diis_coefficients() {
            Ok(coeffs) => coeffs,
            Err(_) => {
                return Ok(false);
            }
        };

        let mut mixed = Array1::<f64>::zeros(self.nspin * self.nao * self.nao);
        for (coeff, fock) in coeffs.iter().zip(self.raw_focks.iter()) {
            mixed = &mixed + &(*coeff * fock);
        }
        if self.settings.damping < 1.0 {
            mixed = &((1.0 - self.settings.damping) * &current) + &(self.settings.damping * &mixed);
        }
        unpack_spin_major_column_major_fock(&mixed, focks, self.nspin)?;
        self.last_coefficients = Some(coeffs);
        self.last_coefficients_accepted = true;
        Ok(true)
    }

    fn gap_factor(&self) -> f64 {
        let Some(gap) = self.gap else {
            return 1.0;
        };
        if !gap.is_finite() || gap <= 0.0 || self.settings.gap_temperature <= 0.0 {
            return self.settings.min_gap_factor;
        }
        (gap / (4.0 * self.settings.gap_temperature))
            .tanh()
            .clamp(self.settings.min_gap_factor, 1.0)
    }

    fn commit_history(&mut self, raw_fock: Array1<f64>, error: Array1<f64>) {
        if self.raw_focks.len() >= self.settings.max_vectors {
            self.raw_focks.remove(0);
            self.errors.remove(0);
        }
        self.raw_focks.push(raw_fock);
        self.errors.push(error);
    }

    fn solve_guarded_diis_coefficients(&mut self) -> Result<Array1<f64>> {
        let gap_factor = self.gap_factor();
        solve_guarded_coefficients(
            &mut self.coefficient_solver,
            &self.errors,
            DiisGuardConfig {
                coefficient_cap: self.settings.coeff_cap,
                gap_factor,
                ridge_gap: self.settings.ridge_gap,
                ridge_attempts: 5,
                continue_after_zero_ridge_error: true,
                label: "Fock-DIIS",
            },
        )
    }
}

pub(crate) fn gxtb_effective_temperature(requested: f64) -> f64 {
    let _ = requested;
    0.0
}

#[cfg(test)]
pub(crate) fn gxtb_unrestricted_occupation(
    nao: usize,
    nelec: f64,
    num_unpaired: f64,
) -> (Vec<f64>, Vec<Array1<f64>>) {
    get_occupation(nao, nelec, num_unpaired, 2)
}

fn env_bool(name: &str) -> Option<bool> {
    std::env::var(name).ok().map(|value| {
        let value = value.trim().to_ascii_lowercase();
        !(value.is_empty() || value == "0" || value == "false" || value == "off" || value == "no")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat2(a00: f64, a01: f64, a10: f64, a11: f64) -> Array2<f64> {
        Array2::from_shape_vec((2, 2), vec![a00, a01, a10, a11]).unwrap()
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
    fn fock_diis_residual_is_consecutive_raw_fock_delta_in_binary_layout() {
        let policy = GxtbScfPolicy {
            fock_diis_start_cycle: 99,
            fock_diis_max_vectors: 4,
            ..GxtbScfPolicy::recovered_default()
        };
        let mut mixer = FockDiisMixer::from_policy(2, 1, &policy);
        let mut f0 = vec![mat2(1.0, 2.0, 3.0, 4.0)];
        let mut f1 = vec![mat2(1.5, -1.0, 2.5, 6.0)];

        assert!(!mixer.extrapolate_for_cycle(0, &mut f0, None).unwrap());
        assert!(!mixer.extrapolate_for_cycle(1, &mut f1, None).unwrap());

        let p0 = pack_spin_major_column_major_fock(&[mat2(1.0, 2.0, 3.0, 4.0)], 1).unwrap();
        let p1 = pack_spin_major_column_major_fock(&[mat2(1.5, -1.0, 2.5, 6.0)], 1).unwrap();
        let expected = &p1 - &p0;
        assert_eq!(mixer.errors.len(), 1);
        assert_eq!(mixer.errors[0], expected);
    }

    #[test]
    fn fock_diis_extrapolates_on_third_macrocycle_before_any_level_shift() {
        let policy = GxtbScfPolicy {
            fock_diis_start_cycle: 3,
            fock_diis_max_vectors: 4,
            ..GxtbScfPolicy::recovered_default()
        };
        let mut mixer = FockDiisMixer::from_policy(2, 1, &policy);
        let mut f0 = vec![mat2(0.0, 0.0, 0.0, 0.0)];
        let mut f1 = vec![mat2(1.0, 0.0, 0.0, 1.0)];
        let mut f2 = vec![mat2(0.5, 0.1, 0.1, 0.5)];
        assert!(!mixer.extrapolate_for_cycle(0, &mut f0, None).unwrap());
        assert!(!mixer.extrapolate_for_cycle(1, &mut f1, None).unwrap());
        let raw_f2 = f2[0].clone();
        let applied = mixer.extrapolate_for_cycle(2, &mut f2, Some(0.1)).unwrap();
        assert!(applied);
        assert_ne!(f2[0], raw_f2);
        // The raw third-cycle Fock is still the most recent unshifted history entry.
        let raw_packed = pack_spin_major_column_major_fock(&[raw_f2], 1).unwrap();
        assert_eq!(mixer.raw_focks.last().unwrap(), &raw_packed);
    }

    #[test]
    fn gxtb_level_shift_trigger_is_small_gap_and_after_first_cycle_only() {
        let policy = GxtbScfPolicy {
            automatic_level_shift: Some(0.25),
            small_gap_trigger: 0.02 * HARTREE_PER_EV,
            ..GxtbScfPolicy::recovered_default()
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
        assert_eq!(gxtb_effective_temperature(300.0), 0.0);
    }

    #[test]
    fn gxtb_stopping_norm_defaults_match_binary_headers() {
        assert_eq!(GXTB_DEFAULT_ENERGY_CONVERGENCE, 1.0e-6);
        assert_eq!(GXTB_DEFAULT_DENSITY_CONVERGENCE, 2.0e-5);
    }
}

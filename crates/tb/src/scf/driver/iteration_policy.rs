// Method-specific static iteration semantics selected before the hot loop.
// Included into scf::driver to retain private zero-cost boundaries.

/// Static contract for method-specific SCF semantics.
///
/// The main iteration loop is generic over this zero-sized marker. Method selection
/// therefore happens once at the entry boundary and the compiler monomorphizes the
/// hot loop for GFN2-xTB and g-xTB independently.
trait ScfIterationPolicy {
    const GXTB_FOCK_STORAGE: bool;
    const GFN2_MULTIPOLE_FALLBACK: bool;
    const USE_GENERIC_STATE_MIXER: bool;
    const HALF_EXPOSED_UNRESTRICTED_FOCK: bool;
    const SUPPORTS_RANGE_I: bool;
    const SUPPORTS_UNRESTRICTED_RANGE_I: bool;
    const SUPPORTS_FINITE_TEMPERATURE_RANGE_I: bool;
    const SUPPORTS_ATOM_INITIAL_MOMENTS: bool;

    fn validate_prepared_components(third_order: Option<&ThirdOrderInteraction>) -> Result<()>;

    fn generic_spin_polarization<'a>(
        spin_polarization: Option<&'a SpinPolarization>,
    ) -> Option<&'a SpinPolarization>;

    fn convergence_thresholds(energy: f64, density: f64) -> (f64, f64);

    fn fock_diis_policy() -> Option<GxtbScfPolicy>;

    fn initial_sad(
        hamiltonian: &CoreHamiltonian,
        basis: &BasisSet,
        structure: &Structure,
        spin: SpinOccupation,
        target_electrons: usize,
        initial_charge_seed: Option<&[f64]>,
    ) -> Result<ElectronicState>;

    fn initial_eeq(
        hamiltonian: &CoreHamiltonian,
        basis: &BasisSet,
        structure: &Structure,
        geometry: ScfProblem<'_>,
        spin: SpinOccupation,
        target_electrons: usize,
        initial_charge_seed: Option<&[f64]>,
    ) -> Result<ElectronicState>;

    fn base_convergence_status(
        iteration: usize,
        delta_e: f64,
        delta_p: f64,
        convergence_energy: f64,
        convergence_density: f64,
    ) -> ConvergenceStatus;

    fn convergence_accepted(
        iteration: usize,
        status: ConvergenceStatus,
        translation_block_cycle: Option<TranslationBlockCycle>,
        latch: &mut GxtbReleasedConvergenceLatch,
        translation_block_solver: &mut Option<PeriodicTranslationBlockSolver>,
    ) -> bool;
}

struct Gfn2IterationPolicy;
struct GxtbIterationPolicy;

impl ScfIterationPolicy for Gfn2IterationPolicy {
    const GXTB_FOCK_STORAGE: bool = false;
    const GFN2_MULTIPOLE_FALLBACK: bool = true;
    const USE_GENERIC_STATE_MIXER: bool = true;
    const HALF_EXPOSED_UNRESTRICTED_FOCK: bool = true;
    const SUPPORTS_RANGE_I: bool = true;
    const SUPPORTS_UNRESTRICTED_RANGE_I: bool = true;
    const SUPPORTS_FINITE_TEMPERATURE_RANGE_I: bool = true;
    const SUPPORTS_ATOM_INITIAL_MOMENTS: bool = false;

    fn validate_prepared_components(third_order: Option<&ThirdOrderInteraction>) -> Result<()> {
        if third_order.is_none() {
            return Err(Error::InvalidInput(
                "missing prepared GFN2 third-order interaction".to_string(),
            ));
        }
        Ok(())
    }

    fn generic_spin_polarization<'a>(
        spin_polarization: Option<&'a SpinPolarization>,
    ) -> Option<&'a SpinPolarization> {
        spin_polarization
    }

    fn convergence_thresholds(energy: f64, density: f64) -> (f64, f64) {
        (energy, density)
    }

    fn fock_diis_policy() -> Option<GxtbScfPolicy> {
        None
    }

    fn initial_sad(
        hamiltonian: &CoreHamiltonian,
        basis: &BasisSet,
        structure: &Structure,
        spin: SpinOccupation,
        target_electrons: usize,
        _initial_charge_seed: Option<&[f64]>,
    ) -> Result<ElectronicState> {
        initial_guess_sad(hamiltonian, basis, structure, spin, target_electrons)
    }

    fn initial_eeq(
        hamiltonian: &CoreHamiltonian,
        basis: &BasisSet,
        structure: &Structure,
        geometry: ScfProblem<'_>,
        spin: SpinOccupation,
        target_electrons: usize,
        _initial_charge_seed: Option<&[f64]>,
    ) -> Result<ElectronicState> {
        initial_guess_eeq(
            hamiltonian,
            basis,
            structure,
            geometry,
            spin,
            target_electrons,
        )
    }

    fn base_convergence_status(
        _iteration: usize,
        delta_e: f64,
        delta_p: f64,
        convergence_energy: f64,
        convergence_density: f64,
    ) -> ConvergenceStatus {
        scf_convergence_status(
            delta_e < convergence_energy,
            delta_p < convergence_density,
            false,
            false,
        )
    }

    fn convergence_accepted(
        _iteration: usize,
        status: ConvergenceStatus,
        _translation_block_cycle: Option<TranslationBlockCycle>,
        _latch: &mut GxtbReleasedConvergenceLatch,
        _translation_block_solver: &mut Option<PeriodicTranslationBlockSolver>,
    ) -> bool {
        matches!(status, ConvergenceStatus::FullyConverged)
    }
}

impl ScfIterationPolicy for GxtbIterationPolicy {
    const GXTB_FOCK_STORAGE: bool = true;
    const GFN2_MULTIPOLE_FALLBACK: bool = false;
    const USE_GENERIC_STATE_MIXER: bool = false;
    const HALF_EXPOSED_UNRESTRICTED_FOCK: bool = false;
    const SUPPORTS_RANGE_I: bool = true;
    const SUPPORTS_UNRESTRICTED_RANGE_I: bool = false;
    const SUPPORTS_FINITE_TEMPERATURE_RANGE_I: bool = false;
    const SUPPORTS_ATOM_INITIAL_MOMENTS: bool = true;

    fn validate_prepared_components(_third_order: Option<&ThirdOrderInteraction>) -> Result<()> {
        Ok(())
    }

    fn generic_spin_polarization<'a>(
        _spin_polarization: Option<&'a SpinPolarization>,
    ) -> Option<&'a SpinPolarization> {
        None
    }

    fn convergence_thresholds(mut energy: f64, mut density: f64) -> (f64, f64) {
        if (energy - 1.0e-6).abs() <= f64::EPSILON {
            energy = GXTB_DEFAULT_ENERGY_CONVERGENCE;
        }
        if (density - 1.0e-5).abs() <= f64::EPSILON {
            density = GXTB_DEFAULT_DENSITY_CONVERGENCE;
        }
        (energy, density)
    }

    fn fock_diis_policy() -> Option<GxtbScfPolicy> {
        Some(GxtbScfPolicy::recovered_default())
    }

    fn initial_sad(
        hamiltonian: &CoreHamiltonian,
        basis: &BasisSet,
        structure: &Structure,
        spin: SpinOccupation,
        target_electrons: usize,
        initial_charge_seed: Option<&[f64]>,
    ) -> Result<ElectronicState> {
        if let Some(seed) = initial_charge_seed {
            initial_guess_gxtb_eeqbc_seed(
                hamiltonian,
                basis,
                structure,
                spin,
                target_electrons,
                seed,
            )
        } else {
            initial_guess_sad(hamiltonian, basis, structure, spin, target_electrons)
        }
    }

    fn initial_eeq(
        hamiltonian: &CoreHamiltonian,
        basis: &BasisSet,
        structure: &Structure,
        geometry: ScfProblem<'_>,
        spin: SpinOccupation,
        target_electrons: usize,
        initial_charge_seed: Option<&[f64]>,
    ) -> Result<ElectronicState> {
        if let Some(seed) = initial_charge_seed {
            initial_guess_gxtb_eeqbc_seed(
                hamiltonian,
                basis,
                structure,
                spin,
                target_electrons,
                seed,
            )
        } else {
            initial_guess_eeq(
                hamiltonian,
                basis,
                structure,
                geometry,
                spin,
                target_electrons,
            )
        }
    }

    fn base_convergence_status(
        iteration: usize,
        delta_e: f64,
        delta_p: f64,
        convergence_energy: f64,
        convergence_density: f64,
    ) -> ConvergenceStatus {
        gxtb_convergence_status_for_cycle(
            iteration,
            delta_e,
            delta_p,
            convergence_energy,
            convergence_density,
        )
    }

    fn convergence_accepted(
        iteration: usize,
        status: ConvergenceStatus,
        translation_block_cycle: Option<TranslationBlockCycle>,
        latch: &mut GxtbReleasedConvergenceLatch,
        translation_block_solver: &mut Option<PeriodicTranslationBlockSolver>,
    ) -> bool {
        let released_accepted = latch.observe(iteration, status);
        match translation_block_cycle {
            Some(TranslationBlockCycle::CanonicalSeed) => {
                *latch = GxtbReleasedConvergenceLatch::default();
                false
            }
            Some(TranslationBlockCycle::Constrained) if released_accepted => {
                translation_block_solver
                    .as_mut()
                    .expect("translation-block cycle requires solver state")
                    .begin_canonical_validation();
                *latch = GxtbReleasedConvergenceLatch::default();
                false
            }
            Some(TranslationBlockCycle::Constrained) => false,
            Some(TranslationBlockCycle::CanonicalValidation) => released_accepted,
            None => released_accepted,
        }
    }
}

#[cfg(test)]
mod iteration_policy_tests {
    use super::{Gfn2IterationPolicy, GxtbIterationPolicy, ScfIterationPolicy};

    #[test]
    fn gxtb_range_i_scope_is_restricted_zero_temperature() {
        assert!(<GxtbIterationPolicy as ScfIterationPolicy>::SUPPORTS_RANGE_I);
        assert!(
            !<GxtbIterationPolicy as ScfIterationPolicy>::SUPPORTS_UNRESTRICTED_RANGE_I
        );
        assert!(
            !<GxtbIterationPolicy as ScfIterationPolicy>::SUPPORTS_FINITE_TEMPERATURE_RANGE_I
        );
        assert!(<Gfn2IterationPolicy as ScfIterationPolicy>::SUPPORTS_RANGE_I);
        assert!(
            <Gfn2IterationPolicy as ScfIterationPolicy>::SUPPORTS_UNRESTRICTED_RANGE_I
        );
        assert!(
            <Gfn2IterationPolicy as ScfIterationPolicy>::SUPPORTS_FINITE_TEMPERATURE_RANGE_I
        );
    }
}

// TRAH phase control, trial-state evaluation, and orbital-step acceptance.
// Included into scf::driver to retain private zero-cost boundaries.

fn orbital_step_is_acceptable(
    problem: &OrbitalRotationProblem,
    step: ArrayView1<'_, f64>,
    max_norm: f64,
) -> bool {
    if step.len() != problem.layout.len() || max_norm.is_nan() || max_norm <= 0.0 {
        return false;
    }
    let mut step_scale = 0.0_f64;
    let mut gradient_scale = 0.0_f64;
    for (&value, &gradient) in step.iter().zip(problem.gradient.iter()) {
        if !value.is_finite() || !gradient.is_finite() {
            return false;
        }
        step_scale = step_scale.max(value.abs());
        gradient_scale = gradient_scale.max(gradient.abs());
    }
    if step_scale == 0.0 || gradient_scale == 0.0 {
        return false;
    }
    // Descent is a directional property: positive rescaling of either vector
    // must not change it. Normalize before products to avoid overflow/underflow.
    // This only admits a trial; actual energy and trust-ratio checks follow.
    let mut step_norm_sq = 0.0_f64;
    let mut gradient_norm_sq = 0.0_f64;
    let mut directional_derivative = 0.0_f64;
    for (&value, &gradient) in step.iter().zip(problem.gradient.iter()) {
        let value = value / step_scale;
        let gradient = gradient / gradient_scale;
        step_norm_sq += value * value;
        gradient_norm_sq += gradient * gradient;
        directional_derivative += gradient * value;
    }
    let scaled_step_norm = step_norm_sq.sqrt();
    if max_norm.is_finite() && step_scale > (max_norm / scaled_step_norm) * (1.0 + 1.0e-8) {
        return false;
    }
    let descent_cosine = directional_derivative / (gradient_norm_sq.sqrt() * scaled_step_norm);
    descent_cosine < -1.0e-12
}

fn first_order_orbital_step_energy_is_acceptable(
    iter: usize,
    previous_energy: f64,
    energy: f64,
) -> bool {
    if !energy.is_finite() {
        return false;
    }
    if iter == 0 || !previous_energy.is_finite() {
        return false;
    }
    let delta = energy - previous_energy;
    let jump_limit = 2.0_f64.max(0.25 * previous_energy.abs().max(1.0));
    delta.abs() <= jump_limit && delta <= 1.0
}

#[derive(Debug, Clone, Copy)]
struct TrahPhaseState {
    active: bool,
    trust_radius: f64,
}

impl TrahPhaseState {
    fn new(settings: ScfTrahSettings) -> Self {
        let mut phase = Self {
            active: false,
            trust_radius: normalized_trust_radius(settings.trust_radius),
        };
        if settings.enabled {
            phase.activate(settings);
        }
        phase
    }

    fn active(&self) -> bool {
        self.active
    }

    fn activate(&mut self, settings: ScfTrahSettings) {
        self.active = true;
        self.trust_radius = normalized_trust_radius(settings.trust_radius);
    }

    fn suspend_mixer_extrapolation(&self) -> bool {
        self.active
    }

    fn allow_fock_diis(&self) -> bool {
        !self.active
    }

    fn allow_kdiis(&self) -> bool {
        !self.active
    }

    fn trust_radius(&self) -> f64 {
        self.trust_radius
    }

    fn settings_for_micro_solve(&self, mut settings: ScfTrahSettings) -> ScfTrahSettings {
        settings.enabled = true;
        settings.trust_radius = self.trust_radius;
        settings
    }

    fn apply_acceptance(&mut self, decision: TrahStepAcceptanceDecision) {
        self.trust_radius = normalized_trust_radius(decision.next_trust_radius);
    }
}

fn apply_autotrah_recommendation(
    recommendation: Option<AutoTrahRecommendation>,
    settings: ScfTrahSettings,
    trah_phase: &mut TrahPhaseState,
    trah_active: &mut bool,
    trah_activated_this_macrocycle: &mut bool,
    effective_level_shift: &mut Option<f64>,
) -> bool {
    if recommendation.is_none() {
        return false;
    }
    trah_phase.activate(settings);
    *trah_active = trah_phase.active();
    *trah_activated_this_macrocycle = true;
    *effective_level_shift = None;
    true
}

#[derive(Debug, Clone, Copy)]
struct TrahStepDiagnostics {
    previous_energy: f64,
    previous_gradient: f64,
    predicted_reduction: f64,
    step_norm: f64,
    trust_radius: f64,
    trust_radius_hit: bool,
}

#[derive(Debug, Clone, Copy)]
struct TrahStepAcceptanceInput {
    previous_energy: f64,
    trial_energy: f64,
    previous_gradient: f64,
    trial_gradient: f64,
    predicted_reduction: f64,
    step_norm: f64,
    trust_radius: f64,
    trust_radius_hit: bool,
}

#[derive(Debug, Clone, Copy)]
struct TrahStepAcceptanceDecision {
    actual_reduction: f64,
    energy_difference: Option<DensityEnergyDifference>,
    accept: bool,
    ratio: f64,
    next_trust_radius: f64,
}

fn normalized_trust_radius(radius: f64) -> f64 {
    if radius.is_finite() && radius > 0.0 {
        radius.clamp(TRAH_MIN_TRUST_RADIUS, TRAH_MAX_TRUST_RADIUS)
    } else {
        TRAH_MIN_TRUST_RADIUS
    }
}

fn trah_step_acceptance(input: TrahStepAcceptanceInput) -> TrahStepAcceptanceDecision {
    trah_step_acceptance_with_difference(input, None)
}

fn trah_step_acceptance_with_difference(
    input: TrahStepAcceptanceInput,
    difference: Option<DensityEnergyDifference>,
) -> TrahStepAcceptanceDecision {
    let trust_radius = normalized_trust_radius(input.trust_radius);
    let predicted = input.predicted_reduction;
    let actual = difference
        .map(|estimate| -estimate.delta)
        .unwrap_or(input.previous_energy - input.trial_energy);
    let uncertainty = difference
        .map(|estimate| estimate.uncertainty)
        .unwrap_or(0.0);
    let difference_valid = difference
        .map(|estimate| {
            estimate.status == DensityEnergyDifferenceStatus::Resolved
                && estimate.delta.is_finite()
                && estimate.uncertainty.is_finite()
                && estimate.uncertainty >= 0.0
        })
        .unwrap_or(true);
    let ratio =
        if difference_valid && predicted.is_finite() && predicted > 0.0 && actual.is_finite() {
            actual / predicted
        } else {
            f64::NEG_INFINITY
        };
    let lower_ratio = if difference.is_none() {
        ratio // Preserve the original direct path, including positive quotient overflow.
    } else if ratio.is_finite() {
        (actual - uncertainty) / predicted
    } else {
        f64::NEG_INFINITY
    };
    let gradients_finite = input.previous_gradient.is_finite() && input.trial_gradient.is_finite();
    let gradient_ok = gradients_finite
        && input.trial_gradient <= input.previous_gradient.max(TRAH_MIN_TRUST_RADIUS) * 1.25;
    let step_finite = input.step_norm.is_finite() && input.step_norm > 0.0;
    let accept = lower_ratio >= TRAH_ACCEPT_MIN_RATIO && gradient_ok && step_finite;
    let mut next_trust_radius = trust_radius;
    if !accept || lower_ratio < TRAH_POOR_MODEL_RATIO {
        let shrink_base = if input.step_norm.is_finite() && input.step_norm > 0.0 {
            input.step_norm.min(trust_radius)
        } else {
            trust_radius
        };
        next_trust_radius = shrink_base * TRAH_TRUST_SHRINK;
    } else if input.trust_radius_hit && lower_ratio > TRAH_GOOD_MODEL_RATIO {
        next_trust_radius = trust_radius * TRAH_TRUST_GROW;
    }
    TrahStepAcceptanceDecision {
        actual_reduction: actual,
        energy_difference: difference,
        accept,
        ratio,
        next_trust_radius: normalized_trust_radius(next_trust_radius),
    }
}

fn record_trah_step_monitor(
    scf_info: &mut ScfInfo,
    iteration: usize,
    attempt: usize,
    input: TrahStepAcceptanceInput,
    decision: TrahStepAcceptanceDecision,
) {
    let actual_reduction = decision.actual_reduction;
    let record = ScfTrahStepRecord {
        iteration,
        attempt,
        predicted_reduction: input.predicted_reduction,
        actual_reduction,
        ratio: decision.ratio,
        trust_radius: normalized_trust_radius(input.trust_radius),
        next_trust_radius: normalized_trust_radius(decision.next_trust_radius),
        previous_gradient_norm: input.previous_gradient,
        trial_gradient_norm: input.trial_gradient,
        step_norm: input.step_norm,
        trust_radius_hit: input.trust_radius_hit,
        accepted: decision.accept,
    };
    if diagnostic_env_var_os!("TB_DEBUG_TRAH").is_some() {
        if let Some(estimate) = decision.energy_difference {
            eprintln!("DBG_TRAH_ENERGY_DIFFERENCE status={:?} signed_delta={:.17e} empirical_uncertainty={:.17e} evaluations={}", estimate.status, estimate.delta, estimate.uncertainty, estimate.evaluations);
        }
        eprintln!(
            "DBG_TRAH_STEP iter={} attempt={} predicted={:.16e} actual={:.16e} ratio={:.16e} delta={:.16e} next_delta={:.16e} g0={:.16e} g1={:.16e} step={:.16e} accepted={}",
            record.iteration,
            record.attempt,
            record.predicted_reduction,
            record.actual_reduction,
            record.ratio,
            record.trust_radius,
            record.next_trust_radius,
            record.previous_gradient_norm,
            record.trial_gradient_norm,
            record.step_norm,
            record.accepted,
        );
    }
    scf_info.record_trah_step(record);
}

fn orbital_gradient_norm_from_focks_and_wavefunction(
    focks: &[Array2<f64>],
    wfn: &ElectronicState,
    min_gap: f64,
) -> Result<f64> {
    let reference = capture_orbital_update_reference(wfn)?;
    let nspin = wfn.nspin.max(1);
    if focks.len() != nspin {
        return Err(Error::InvalidInput(format!(
            "orbital-gradient Fock channel mismatch: got {}, expected {nspin}",
            focks.len()
        )));
    }
    Ok(OrbitalRotationProblem::build(
        focks,
        &reference.coefficients,
        &reference.energies,
        &reference.occupations,
        nspin,
        min_gap,
    )?
    .gradient_norm())
}

fn trah_trial_wavefunction_from_step(
    base_wfn: &ElectronicState,
    reference: &OrbitalUpdateReference,
    focks: &[Array2<f64>],
    problem: &OrbitalRotationProblem,
    step: ArrayView1<'_, f64>,
    nspin: usize,
    settings: ScfTrahSettings,
) -> Result<ElectronicState> {
    let rotated = apply_orbital_rotation(
        &reference.coefficients,
        &problem.layout,
        step,
        nspin,
        settings.orbital_update,
    )?;
    let (rotated, orbital_energies) = if settings.inactive_mos == ScfTrahInactiveMOs::Canonical {
        canonicalize_inactive_orbitals(focks, &rotated, &reference.occupations, nspin)?
    } else {
        let orbital_energies = rotated_projected_fock_diagonal(focks, &rotated, nspin)?;
        (rotated, orbital_energies)
    };
    let mut trial = base_wfn.clone();
    assign_rotated_orbital_update(&mut trial, rotated, orbital_energies)?;
    assign_orbital_update_occupations(&mut trial, &reference.raw_occupations)?;
    trial.update_density();
    Ok(trial)
}

fn refresh_trah_trial_occupations_from_focks(
    wfn: &mut ElectronicState,
    focks: &[Array2<f64>],
    nspin: usize,
    temperature: f64,
) -> Result<bool> {
    if temperature <= 0.0 {
        return Ok(false);
    }
    let expected_nspin = wfn.nspin.max(1);
    if nspin != expected_nspin
        || focks.len() != expected_nspin
        || wfn.coeff.len() != expected_nspin
        || wfn.emo.len() != expected_nspin
    {
        return Err(Error::InvalidInput(format!(
            "TRAH post-step channel mismatch: requested={nspin}, wavefunction={expected_nspin}, Focks={}, coefficients={}, energies={}",
            focks.len(),
            wfn.coeff.len(),
            wfn.emo.len()
        )));
    }
    let orbital_energies = rotated_projected_fock_diagonal(focks, &wfn.coeff, expected_nspin)?;
    if orbital_energies.len() != expected_nspin {
        return Err(Error::InvalidInput(format!(
            "TRAH projected orbital-energy channel mismatch: got {}, expected {expected_nspin}",
            orbital_energies.len()
        )));
    }
    for ispin in 0..expected_nspin {
        if wfn.emo[ispin].len() != orbital_energies[ispin].len() {
            return Err(Error::InvalidInput(format!(
                "TRAH post-step orbital-energy channel {ispin} has length {}, expected {}",
                orbital_energies[ispin].len(),
                wfn.emo[ispin].len()
            )));
        }
        wfn.emo[ispin].assign(&orbital_energies[ispin]);
    }

    let previous_occupations = wfn.focc.clone();
    apply_fermi_occupation(wfn, temperature);
    let changed = previous_occupations.len() != wfn.focc.len()
        || previous_occupations
            .iter()
            .zip(wfn.focc.iter())
            .any(|(before, after)| {
                before.len() != after.len()
                    || before
                        .iter()
                        .zip(after.iter())
                        .any(|(lhs, rhs)| (lhs - rhs).abs() > 1.0e-14)
            });
    if changed {
        wfn.update_density();
    }
    Ok(changed)
}

struct OrbitalTrialPostStep {
    post_build: RawFockBuild,
    gradient: f64,
}

struct TrahTrialEvaluation {
    energy: f64,
    post_step: OrbitalTrialPostStep,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_wavefunction_scf_energy(
    iteration: usize,
    wfn: &ElectronicState,
    structure: &Structure,
    basis: &BasisSet,
    overlap: &Array2<f64>,
    h0_matrix: &Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    generic_spin_polarization: Option<&SpinPolarization>,
    method_hooks: &mut (impl ScfMethodHooks + ?Sized),
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    temperature: f64,
    dispersion: Option<&D4Dispersion>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    multipole: Option<&Multipole>,
    external_electric_field: Option<[f64; 3]>,
    dense_fock: Option<&mut dyn DenseFockContribution>,
    dense_fock_generation: Option<DenseFockStateGeneration>,
    dense_fock_elapsed: Option<&mut Duration>,
) -> Result<f64> {
    let e_dense_fock = if let Some(contribution) = dense_fock {
        let started = dense_fock_elapsed.as_ref().map(|_| Instant::now());
        let value = contribution.energy_for_generation(
            DenseFockInput {
                structure,
                basis,
                overlap,
                density: &wfn.density,
                nspin: wfn.nspin,
                charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
            },
            dense_fock_generation,
        )?;
        if let (Some(slot), Some(started)) = (dense_fock_elapsed, started) {
            *slot += started.elapsed();
        }
        value
    } else {
        0.0
    };

    compute_scf_energy_with_method_hooks(
        iteration,
        h0_matrix,
        wfn,
        hamiltonian,
        structure,
        basis,
        coulomb,
        shell_cache,
        generic_spin_polarization,
        method_hooks,
        cn,
        third_order,
        interactions,
        include_stabilizers,
        temperature,
        dispersion,
        dcache,
        icache,
        multipole_input,
        multipole,
        external_electric_field,
        e_dense_fock,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_orbital_trial_post_step(
    wfn: &ElectronicState,
    hamiltonian: &CoreHamiltonian,
    gfn2_multipole_fallback: bool,
    gxtb_fock_storage: bool,
    structure: &Structure,
    basis: &BasisSet,
    h0_matrix: &Array2<f64>,
    overlap: &Array2<f64>,
    integrals: &crate::electronic::integrals::HamiltonianIntegrals,
    sparse_cache: &crate::electronic::integrals::SparseIntegralKernelCache,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    generic_spin_polarization: Option<&SpinPolarization>,
    method_hooks: &mut (impl ScfMethodHooks + ?Sized),
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    dispersion: Option<&D4Dispersion>,
    external_electric_field: Option<[f64; 3]>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    dense_fock: Option<&mut dyn DenseFockContribution>,
    min_gap: f64,
) -> Result<OrbitalTrialPostStep> {
    let mut post_build = build_raw_focks_for_wavefunction_with_method_hooks(
        BaseFockLayout::Symmetric,
        wfn,
        hamiltonian,
        gfn2_multipole_fallback,
        gxtb_fock_storage,
        structure,
        basis,
        h0_matrix,
        overlap,
        integrals,
        sparse_cache,
        coulomb,
        shell_cache,
        generic_spin_polarization,
        method_hooks,
        cn,
        third_order,
        multipole,
        interactions,
        include_stabilizers,
        dispersion,
        external_electric_field,
        dcache,
        icache,
    )?;
    if let Some(contribution) = dense_fock {
        let nspin = wfn.nspin.max(1);
        if post_build.focks.len() != nspin {
            return Err(Error::InvalidInput(format!(
                "orbital-trial Fock channel mismatch: got {}, expected {nspin}",
                post_build.focks.len()
            )));
        }
        add_dense_fock_contribution_to_channels(
            contribution,
            structure,
            basis,
            overlap,
            &wfn.density,
            nspin,
            wfn.qsh.first().map(|charges| charges.view()),
            None,
            &mut post_build.focks[..nspin],
        )?;
    }
    let gradient =
        orbital_gradient_norm_from_focks_and_wavefunction(&post_build.focks, wfn, min_gap)?;
    Ok(OrbitalTrialPostStep {
        post_build,
        gradient,
    })
}

#[allow(clippy::too_many_arguments)]
fn timed_evaluate_wavefunction_scf_energy(
    iteration: usize,
    wfn: &ElectronicState,
    structure: &Structure,
    basis: &BasisSet,
    overlap: &Array2<f64>,
    h0_matrix: &Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    generic_spin_polarization: Option<&SpinPolarization>,
    method_hooks: &mut (impl ScfMethodHooks + ?Sized),
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    temperature: f64,
    dispersion: Option<&D4Dispersion>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    multipole: Option<&Multipole>,
    external_electric_field: Option<[f64; 3]>,
    dense_fock: Option<&mut dyn DenseFockContribution>,
    dense_fock_generation: Option<DenseFockStateGeneration>,
    timing: Option<&mut ScfTimingSummary>,
) -> Result<f64> {
    let started = timing.as_ref().map(|_| Instant::now());
    let mut dense_fock_elapsed = Duration::default();
    let dense_fock_slot = timing.as_ref().map(|_| &mut dense_fock_elapsed);
    let energy = evaluate_wavefunction_scf_energy(
        iteration,
        wfn,
        structure,
        basis,
        overlap,
        h0_matrix,
        hamiltonian,
        coulomb,
        shell_cache,
        generic_spin_polarization,
        method_hooks,
        cn,
        third_order,
        interactions,
        include_stabilizers,
        temperature,
        dispersion,
        dcache,
        icache,
        multipole_input,
        multipole,
        external_electric_field,
        dense_fock,
        dense_fock_generation,
        dense_fock_slot,
    )?;
    if let (Some(stats), Some(started)) = (timing, started) {
        stats.energy_time += started.elapsed();
        stats.dense_fock_energy_time += dense_fock_elapsed;
        if dense_fock_elapsed > Duration::default() {
            stats.dense_fock_energy_calls += 1;
        }
    }
    Ok(energy)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_trah_trial_state(
    iteration: usize,
    wfn: &mut ElectronicState,
    initial_energy: Option<f64>,
    hamiltonian: &CoreHamiltonian,
    gfn2_multipole_fallback: bool,
    gxtb_fock_storage: bool,
    structure: &Structure,
    basis: &BasisSet,
    h0_matrix: &Array2<f64>,
    overlap: &Array2<f64>,
    integrals: &crate::electronic::integrals::HamiltonianIntegrals,
    sparse_cache: &crate::electronic::integrals::SparseIntegralKernelCache,
    projection_cache: &crate::electronic::integrals::MullikenProjectionCache,
    coulomb: Option<&EffectiveCoulomb>,
    mut shell_cache: Option<&mut ShellCoulombCache>,
    generic_spin_polarization: Option<&SpinPolarization>,
    method_hooks: &mut (impl ScfMethodHooks + ?Sized),
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    energy_multipole: Option<&Multipole>,
    post_step_multipole: Option<&Multipole>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    temperature: f64,
    dispersion: Option<&D4Dispersion>,
    external_electric_field: Option<[f64; 3]>,
    mut dcache: Option<&mut ContainerCache>,
    mut icache: Option<&mut ContainerCache>,
    multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    dense_fock: &mut Option<&mut dyn DenseFockContribution>,
    mut timing: Option<&mut ScfTimingSummary>,
    min_gap: f64,
) -> Result<TrahTrialEvaluation> {
    let mut energy = match initial_energy {
        Some(energy) => energy,
        None => timed_evaluate_wavefunction_scf_energy(
            iteration,
            wfn,
            structure,
            basis,
            overlap,
            h0_matrix,
            hamiltonian,
            coulomb,
            shell_cache.as_deref_mut(),
            generic_spin_polarization,
            &mut *method_hooks,
            cn,
            third_order,
            interactions,
            include_stabilizers,
            temperature,
            dispersion,
            dcache.as_deref_mut(),
            icache.as_deref_mut(),
            multipole_input,
            energy_multipole,
            external_electric_field,
            dense_fock_reborrow(dense_fock),
            None,
            timing.as_deref_mut(),
        )?,
    };
    let mut post_step = evaluate_orbital_trial_post_step(
        wfn,
        hamiltonian,
        gfn2_multipole_fallback,
        gxtb_fock_storage,
        structure,
        basis,
        h0_matrix,
        overlap,
        integrals,
        sparse_cache,
        coulomb,
        shell_cache.as_deref_mut(),
        generic_spin_polarization,
        &mut *method_hooks,
        cn,
        third_order,
        post_step_multipole,
        interactions,
        include_stabilizers,
        dispersion,
        external_electric_field,
        dcache.as_deref_mut(),
        icache.as_deref_mut(),
        dense_fock_reborrow(dense_fock),
        min_gap,
    )?;
    let refreshed_occupations = refresh_trah_trial_occupations_from_focks(
        wfn,
        &post_step.post_build.focks,
        wfn.nspin,
        temperature,
    )?;
    if refreshed_occupations {
        wfn.refresh_mulliken_channels_from_integrals_precomputed(
            integrals,
            sparse_cache,
            projection_cache,
        );
        energy = timed_evaluate_wavefunction_scf_energy(
            iteration,
            wfn,
            structure,
            basis,
            overlap,
            h0_matrix,
            hamiltonian,
            coulomb,
            shell_cache.as_deref_mut(),
            generic_spin_polarization,
            &mut *method_hooks,
            cn,
            third_order,
            interactions,
            include_stabilizers,
            temperature,
            dispersion,
            dcache.as_deref_mut(),
            icache.as_deref_mut(),
            multipole_input,
            energy_multipole,
            external_electric_field,
            dense_fock_reborrow(dense_fock),
            None,
            timing.as_deref_mut(),
        )?;
        post_step = evaluate_orbital_trial_post_step(
            wfn,
            hamiltonian,
            gfn2_multipole_fallback,
            gxtb_fock_storage,
            structure,
            basis,
            h0_matrix,
            overlap,
            integrals,
            sparse_cache,
            coulomb,
            shell_cache.as_deref_mut(),
            generic_spin_polarization,
            &mut *method_hooks,
            cn,
            third_order,
            post_step_multipole,
            interactions,
            include_stabilizers,
            dispersion,
            external_electric_field,
            dcache.as_deref_mut(),
            icache.as_deref_mut(),
            dense_fock_reborrow(dense_fock),
            min_gap,
        )?;
    }
    Ok(TrahTrialEvaluation { energy, post_step })
}

use super::*;

pub(super) fn run_scf_with_temperature_annealing(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &mut ElectronicState,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
    spin_polarization: Option<&SpinPolarization>,
) -> Result<SinglepointScfOutput> {
    let xtb_calc = calc;
    let target_temperature = accuracy.electronic_temperature.resolve(xtb_calc)?;
    if accuracy.gxtb_periodic_pulay.is_some()
        && (!xtb_calc.h0.is_gxtb()
            || accuracy.gxtb_execution.scf != gxtb::scf::IterationPolicy::CpuF64
            || target_temperature != 0.0
            || accuracy.temperature_anneal.is_some()
            || accuracy.kdiis.enabled
            || accuracy.auto_trah.enabled
            || accuracy.trah.enabled)
    {
        return Err(Error::InvalidInput(
            "periodic Pulay requires zero-temperature CPU g-xTB without annealing or orbital optimizers".into(),
        ));
    }
    let mut run_stage = |options: &ScfOptions| {
        run_scf(mol, calc, wfn, options, runtime, spin_polarization)
    };
    let Some(anneal) = accuracy.temperature_anneal.as_ref() else {
        return run_stage(accuracy);
    };

    let mut total_iterations = 0usize;
    if anneal.mode == ScfTemperatureAnnealMode::Fallback {
        let probe_accuracy = scf_accuracy_for_temperature(
            accuracy,
            target_temperature,
            accuracy.max_iter,
            accuracy.compute_gradient,
            false,
            false,
        );
        let probe_result = run_stage(&probe_accuracy)?;
        if probe_result.converged {
            return Ok(probe_result);
        }
        total_iterations = total_iterations.saturating_add(probe_result.iterations);
    }

    let temperatures = anneal.schedule(target_temperature)?;
    let Some((&target_temperature, stage_temperatures)) = temperatures.split_last() else {
        return Err(Error::InvalidInput(
            "empty temperature anneal schedule".to_string(),
        ));
    };

    for temperature in stage_temperatures.iter().copied() {
        let stage_accuracy = scf_accuracy_for_temperature(
            accuracy,
            temperature,
            anneal.stage_iterations,
            false,
            true,
            true,
        );
        let stage_result = run_stage(&stage_accuracy)?;
        total_iterations = total_iterations.saturating_add(stage_result.iterations);
    }

    let final_accuracy = scf_accuracy_for_temperature(
        accuracy,
        target_temperature,
        accuracy.max_iter,
        accuracy.compute_gradient,
        false,
        false,
    );
    let mut final_result = run_stage(&final_accuracy)?;
    final_result.iterations = total_iterations.saturating_add(final_result.iterations);
    Ok(final_result)
}

pub(super) fn scf_accuracy_for_temperature(
    accuracy: &ScfOptions,
    electronic_temperature: Real,
    max_iterations: usize,
    compute_gradient: bool,
    bootstrap_stage: bool,
    include_stabilizers: bool,
) -> ScfOptions {
    let mut stage_accuracy = accuracy.clone();
    stage_accuracy.temperature_anneal = None;
    stage_accuracy.electronic_temperature = ElectronicTemperature::Explicit(electronic_temperature);
    stage_accuracy.max_iter = max_iterations;
    stage_accuracy.compute_gradient = compute_gradient;
    stage_accuracy.include_stabilizers = include_stabilizers;
    if bootstrap_stage {
        stage_accuracy.energy_tolerance = stage_accuracy
            .energy_tolerance
            .max(SCF_ANNEAL_BOOTSTRAP_ENERGY_THRESHOLD);
        stage_accuracy.density_tolerance = stage_accuracy
            .density_tolerance
            .max(SCF_ANNEAL_BOOTSTRAP_DENSITY_THRESHOLD);
    }
    stage_accuracy
}

/// Run SCF iterations
pub(super) fn run_scf(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &mut ElectronicState,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
    spin_polarization: Option<&SpinPolarization>,
) -> Result<SinglepointScfOutput> {
    use crate::scf::types::ScfSettings;

    // Create SCF settings from accuracy
    // For XtbCalculator, we need to downcast to access xTB-specific setup.
    let xtb_calc = calc;

    let molecular = mol.periodic == PeriodicBoundary::None && xtb_calc.h0.is_gxtb()
        && accuracy.gxtb_execution.scf.uses_resident_scf();
    if molecular && xtb_calc.has_interactions() {
        return Err(Error::InvalidInput(
            "molecular resident SCF requires device contributions for installed interactions".into(),
        ));
    }
    #[cfg(all(feature = "webgpu", feature = "runtime-diagnostics"))]
    if molecular && diagnostic_env_var_os!("TB_DEBUG_RESIDENT_PARITY").is_some() {
        // The optional CPU comparison must use the same D4 cutoffs as the device.
        let owner = runtime.scf.gxtb_runtime_mut()
            .ok_or_else(|| Error::InvalidInput("missing resident diagnostic runtime".into()))?;
        if owner.dispersion.is_none() {
            owner.dispersion = xtb_calc.dispersion.host_scf_model(mol)?;
        }
    }

    let mut scf_settings = ScfSettings {
        convergence: crate::scf::convergence::ConvergenceCriteria {
            max_iter: accuracy.max_iter,
            energy_tolerance: accuracy.energy_tolerance,
            density_tolerance: accuracy.density_tolerance,
            diis_tolerance: 1e-3,
        },
        ..ScfSettings::default()
    };
    scf_settings.gxtb_periodic_pulay = accuracy.gxtb_periodic_pulay;
    scf_settings.mixer = accuracy
        .mixer
        .clone()
        .unwrap_or_else(|| MixerSettings::Auto {
            memory: accuracy.max_iter,
            damping: accuracy.damping.unwrap_or(xtb_calc.mixer_damping),
        });
    if let Some(initial_guess) = accuracy.initial_guess.as_ref() {
        scf_settings.initial_guess = initial_guess.clone();
    }
    scf_settings.initial_magnetic_moments = accuracy.initial_magnetic_moments.clone();
    let electronic_temperature = effective_electronic_temperature(xtb_calc, accuracy)?;
    scf_settings.temperature = electronic_temperature;
    scf_settings.eigensolver = accuracy.eigensolver;
    // The solver must know that derivatives require a stationary state even
    // when the device owns the energy-weighted density.
    if accuracy.compute_gradient {
        resident_periodic_response_requested(mol, calc, accuracy)?;
    }
    scf_settings.build_xmat = accuracy.compute_gradient;
    scf_settings.collect_info = false;
    scf_settings.external_electric_field = accuracy.external_electric_field;
    scf_settings.symmetrize_blocks = accuracy.symmetrize_blocks;
    scf_settings.include_stabilizers = accuracy.include_stabilizers;
    scf_settings.kdiis = accuracy.kdiis.clone();
    scf_settings.auto_trah = accuracy.auto_trah;
    scf_settings.trah = accuracy.trah;
    scf_settings.execution = accuracy.execution.clone();
    apply_hard_pbc_trah_policy(mol, xtb_calc, &mut scf_settings);
    scf_settings.progress_callback = accuracy.scf_progress.clone();
    let mut dispersion_cache = std::mem::take(&mut runtime.dispersion_cache);
    let mut interaction_cache = std::mem::take(&mut runtime.interaction_cache);

    let mut coulomb_model = xtb_calc.gfn2_coulomb().cloned();
    if let Some(coulomb) = coulomb_model.as_mut() {
        if mol.periodic != mctc::io::PeriodicBoundary::None {
            coulomb.enable_periodic(mol, 1.0e-6)?;
        }
    }

    // g-xTB owns its electronically coupled D4 object inside the prepared SCF
    // runtime. Charge-independent corrections such as D3 remain exclusively in
    // the classical non-SCF ledger for both maintained Hamiltonians.
    let scf_dispersion = if xtb_calc.h0.is_gxtb() {
        None
    } else {
        xtb_calc.dispersion.host(mol)?.scf_d4()
    };
    let scf_dispersion_cache = Some(&mut dispersion_cache);
    if let Some(prepared) = runtime.scf.gxtb_runtime_mut() {
        prepared.defer_resident_state = runtime.defer_resident_state;
        prepared.defer_gradient = runtime.defer_gradient;
        prepared.resident_restart = runtime.resident_restart;
        prepared.resident_state_pending = false;
        prepared.resident_atom_energies = (accuracy.gxtb_execution.scf.uses_resident_scf()
            && accuracy.atom_energy_mode == AtomEnergyMode::Atomwise)
            .then(|| Array1::zeros(0));
    }
    let initialized = if molecular { has_occupation_metadata(wfn) } else { wfn.is_initialized() };
    if runtime.resident_restart || initialized {
        scf_settings.restart_wfn = Some(std::mem::take(wfn));
    }
    let scf_result = run_prepared_coulomb_scf(
        mol,
        &xtb_calc.basis,
        &xtb_calc.h0,
        coulomb_model.as_ref(),
        spin_polarization,
        &mut scf_settings,
        &mut runtime.scf,
        (!xtb_calc.interactions.is_empty()).then_some(&xtb_calc.interactions),
        scf_dispersion,
        scf_dispersion_cache,
        Some(&mut interaction_cache),
    );

    runtime.dispersion_cache = dispersion_cache;
    runtime.interaction_cache = interaction_cache;

    match scf_result {
        Ok(scf_result) => {
            let trah_steps = scf_result.info.trah_step_history.len();
            let trah_accepted_steps = scf_result
                .info
                .trah_step_history
                .iter()
                .filter(|record| record.accepted)
                .count();
            *wfn = scf_result.wavefunction;
            wfn.kt = electronic_temperature;
            Ok(SinglepointScfOutput {
                converged: scf_result.status.is_fully_converged(),
                iterations: scf_result.iterations,
                energy: scf_result.energy,
                classical_energy: scf_result.classical_energy,
                total_energy: scf_result.total_energy,
                final_potential: scf_result.final_potential,
                include_stabilizers: accuracy.include_stabilizers,
                trah_steps,
                trah_accepted_steps,
            })
        }
        Err(err) => {
            if let Some(restored) = scf_settings.restart_wfn.take() {
                *wfn = restored;
            }
            Err(err)
        }
    }
}

pub(super) fn effective_electronic_temperature(
    xtb_calc: &impl PreparedXtbSystem,
    accuracy: &ScfOptions,
) -> Result<Real> {
    accuracy.electronic_temperature.resolve(xtb_calc)
}

pub(super) fn apply_hard_pbc_trah_policy(
    mol: &Structure,
    xtb_calc: &impl PreparedXtbSystem,
    settings: &mut crate::scf::types::ScfSettings,
) {
    if !settings.execution.hard_pbc_trah_policy {
        return;
    }
    if !hard_pbc_gfn2_trah_policy_applies(mol, xtb_calc) {
        return;
    }

    let explicitly_requested = settings.auto_trah.enabled || settings.trah.enabled;
    if !explicitly_requested && !settings.execution.allow_wip_trah_auto_promotion {
        return;
    }

    if !explicitly_requested {
        settings.auto_trah.enabled = true;
        settings.auto_trah.min_iterations = 5;
        settings.auto_trah.interpolation_points = 3;
        settings.auto_trah.trigger_decades = 100.0;
        settings.trah.pseudo_random = true;
    }

    let defaults = ScfTrahSettings::default();
    if (settings.trah.trust_radius - defaults.trust_radius).abs() <= f64::EPSILON {
        settings.trah.trust_radius = 0.10;
    }
    settings.trah.max_reduced_dimension = settings.trah.max_reduced_dimension.max(32);
    settings.trah.nstart = settings.trah.nstart.max(4);
    settings.trah.tol_fac_micro = settings.trah.tol_fac_micro.min(0.05);
    settings.trah.min_tol_micro = settings.trah.min_tol_micro.min(1.0e-6);
}

pub(super) fn hard_pbc_gfn2_trah_policy_applies(
    mol: &Structure,
    xtb_calc: &impl PreparedXtbSystem,
) -> bool {
    xtb_calc.h0.is_gfn2()
        && mol.periodic != PeriodicBoundary::None
        && xtb_calc.is_spin_polarized()
        && structure_contains_hard_scf_metal(mol)
}

pub(super) fn structure_contains_hard_scf_metal(mol: &Structure) -> bool {
    mol.elements
        .iter()
        .any(|element| hard_scf_metal_atomic_number(element.atomic_number() as usize))
}

pub(super) fn hard_scf_metal_atomic_number(z: usize) -> bool {
    (21..=30).contains(&z)
        || (39..=48).contains(&z)
        || (57..=80).contains(&z)
        || (89..=103).contains(&z)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SpinOccupation {
    pub(super) nspin: usize,
    pub(super) nuhf: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) nalpha: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) nbeta: usize,
}

pub(super) fn resolve_runtime_spin(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    total_electrons: usize,
    moments: Option<&[Real]>,
) -> Result<SpinOccupation> {
    let moment_unrestricted = moments
        .map(|moments| validate_atom_resolved_initial_magnetic_moments(mol, moments))
        .transpose()?
        .unwrap_or(false);
    let spin = validate_spin_occupation_runtime(
        mol,
        total_electrons,
        calc.is_spin_polarized() || moment_unrestricted,
    )?;
    if moments.is_some() && spin.nalpha - spin.nbeta != mol.num_unpaired {
        return Err(Error::InvalidInput(format!(
            "unpaired={} cannot be used with an initial magnetic seed and {total_electrons} electrons",
            mol.num_unpaired
        )));
    }
    Ok(spin)
}

pub(super) fn validate_spin_occupation_runtime(
    mol: &Structure,
    total_electrons: usize,
    spin_polarized: bool,
) -> Result<SpinOccupation> {
    let requested_unpaired = mol.num_unpaired;

    let nuhf = if requested_unpaired % 2 == total_electrons % 2 {
        requested_unpaired
    } else if requested_unpaired != 0 {
        return Err(Error::InvalidInput(format!(
            "electron/spin parity mismatch: nelectrons={} num_unpaired={} (requires matching nelectrons/num_unpaired parity for alpha/beta split)",
            total_electrons, requested_unpaired
        )));
    } else {
        total_electrons % 2
    };

    let diff = nuhf.min(total_electrons);
    let ntmp = total_electrons - diff;
    let nalpha = ntmp / 2 + diff;
    let nbeta = ntmp / 2;
    let nspin = if spin_polarized { 2 } else { 1 };

    Ok(SpinOccupation {
        nspin,
        nuhf,
        nalpha,
        nbeta,
    })
}

pub(super) fn configure_wavefunction_spin_occupation(
    wfn: &mut ElectronicState,
    total_electrons: Real,
    spin: SpinOccupation,
) {
    wfn.nuhf = spin.nuhf as f64;
    let raw_spin_channels = spin.nspin.max(2);
    let compatible = wfn.nspin == spin.nspin
        && wfn.density.len() == spin.nspin
        && wfn.coeff.len() == spin.nspin
        && wfn.emo.len() == spin.nspin
        && wfn.focc.len() == raw_spin_channels
        && wfn.qat.len() == spin.nspin
        && wfn.qsh.len() == spin.nspin
        && wfn.dpat.len() == spin.nspin
        && wfn.qpat.len() == spin.nspin
        && wfn.xmat.len() == spin.nspin;
    if compatible {
        wfn.nspin = spin.nspin;
    } else {
        wfn.initialize_occupation(total_electrons.round().max(0.0) as usize, spin.nspin);
    }
    wfn.set_fractional_electron_occupation(total_electrons);
}

fn has_occupation_metadata(wfn: &ElectronicState) -> bool {
    // Valid alpha and beta counts are nonnegative. Preserve the general test
    // for imported state with a different layout or invalid counts.
    match wfn.nel.as_slice() {
        &[alpha, beta] if alpha >= 0.0 && beta >= 0.0 => {
            wfn.nocc > 0.0 && (alpha > 0.0 || beta > 0.0)
        }
        _ => wfn.is_initialized(),
    }
}

pub(super) fn wavefunction_matches_system(
    wfn: &ElectronicState,
    basis: &BasisSet,
    mol: &Structure,
) -> bool {
    let nao = basis.nao();
    let nsh = basis.nsh();
    let nat = mol.natoms;
    has_occupation_metadata(wfn)
        && wfn.density.first().map(|density| density.nrows()) == Some(nao)
        && wfn.density.first().map(|density| density.ncols()) == Some(nao)
        && wfn.coeff.first().map(|coeff| coeff.nrows()) == Some(nao)
        && wfn.coeff.first().map(|coeff| coeff.ncols()) == Some(nao)
        && wfn.emo.first().map(|emo| emo.len()) == Some(nao)
        && wfn.focc.first().map(|focc| focc.len()) == Some(nao)
        && wfn.qat.first().map(|qat| qat.len()) == Some(nat)
        && wfn.qsh.first().map(|qsh| qsh.len()) == Some(nsh)
        && wfn.dpat.first().map(|dpat| dpat.nrows()) == Some(3)
        && wfn.dpat.first().map(|dpat| dpat.ncols()) == Some(nat)
        && wfn.qpat.first().map(|qpat| qpat.nrows()) == Some(6)
        && wfn.qpat.first().map(|qpat| qpat.ncols()) == Some(nat)
}

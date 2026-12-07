pub(crate) fn xtb_singlepoint_with_runtime_impl(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &mut ElectronicState,
    accuracy: ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
    collect_electronic_matrices: Option<bool>,
) -> Result<(SinglepointOutput, Option<ElectronicMatrices>)> {
    let trace_sink = accuracy.trace_sink;
    crate::diagnostics::with_trace_sink(trace_sink, || {
        xtb_singlepoint_with_runtime_impl_inner(
            mol,
            calc,
            wfn,
            accuracy,
            runtime,
            collect_electronic_matrices,
        )
    })
}

use super::*;
use crate::xtb::gxtb;

fn xtb_singlepoint_with_runtime_impl_inner(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &mut ElectronicState,
    accuracy: ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
    collect_electronic_matrices: Option<bool>,
) -> Result<(SinglepointOutput, Option<ElectronicMatrices>)> {
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_SINGLEPOINT_TIMING").is_some();
    let total_started = collect_timing.then(Instant::now);
    let mut stage_started = collect_timing.then(Instant::now);
    let xtb_calc = calc;
    runtime.retained_potential = None;
    // `tblite_api_structure` canonicalizes coordinates on both construction
    // and geometry update. Mirror that checked-in source boundary here so all
    // g-xTB runtime components see the same periodic image. The returned
    // gradient still maps one-to-one to the caller's atom order because an
    // integer lattice translation has an identity Cartesian derivative.
    // A finite structure already uses its canonical coordinates. Borrow it;
    // central_cell_canonicalized would only allocate an identical clone here.
    let canonical_mol = (xtb_calc.h0.is_gxtb() && mol.periodic != PeriodicBoundary::None)
        .then(|| mol.central_cell_canonicalized())
        .transpose()?;
    let mol = canonical_mol.as_ref().unwrap_or(mol);
    let target_occupation = reference_electron_occupation(&xtb_calc.h0, &xtb_calc.basis, mol);
    let target_electrons = target_occupation.round().max(0.0) as usize;
    let spin = resolve_runtime_spin(
        mol,
        calc,
        target_electrons,
        accuracy.initial_magnetic_moments.as_deref(),
    )?;

    // 1. Initialize wavefunction if needed.
    let can_reuse_restart = wavefunction_matches_system(wfn, &xtb_calc.basis, mol);
    if !can_reuse_restart {
        *wfn = ElectronicState::new(&xtb_calc.basis, mol)?;
    }
    if can_reuse_restart {
        configure_wavefunction_spin_occupation(wfn, target_occupation, spin);
    }
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=initialize total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    // 2. Evaluate pre-SCF classical terms (Fortran get_engrad stage).
    prepare_singlepoint_runtime_overlapped(
        runtime,
        mol,
        xtb_calc,
        accuracy.compute_gradient,
        accuracy.integral_cutoff,
        &accuracy.gxtb_execution,
        &accuracy.gxtb_adapter,
        true,
    )?;
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=prepare_runtime total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    if debug_exit_after_stage("runtime") {
        runtime.join_host_integrals()?;
        return Ok((debug_stage_result(), None));
    }
    let device_total =
        accuracy.gxtb_execution.scf == gxtb::scf::IterationPolicy::WebGpuF32ResidentScfRequired;
    let host_classical_energy = if device_total {
        None
    } else {
        runtime.join_host_integrals()?;
        Some(prepare_classical_prescf(
            mol,
            xtb_calc,
            accuracy.compute_gradient && !runtime.defer_gradient,
            runtime,
        )?)
    };
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=classical_prescf total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    if debug_exit_after_stage("classical") {
        runtime.join_host_integrals()?;
        return Ok((debug_stage_result(), None));
    }

    // 3. Setup and run SCF (including SC-coupled D4 potential + energy).
    let seed_spin = (spin.nspin == 2 && calc.spin_polarization.is_none())
        .then(|| SpinPolarization::new(mol, &calc.basis));
    let spin_polarization = calc.spin_polarization.as_ref().or(seed_spin.as_ref());
    let scf_result =
        run_scf_with_temperature_annealing(mol, calc, wfn, &accuracy, runtime, spin_polarization);
    // Join on every path: the decode thread must not outlive its SCF run.
    let host_integrals = runtime.join_host_integrals();
    let scf_result = scf_result?;
    host_integrals?;
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=scf total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    // 4. Compute total energy
    // Follow Fortran tblite directly: no additional post-SCF atomic shift is applied.
    let scf_energy = scf_result.energy;
    let (classical_energy, total_energy) = match (
        scf_result.classical_energy,
        scf_result.total_energy,
        host_classical_energy,
    ) {
        (Some(classical), Some(total), _) => (classical, total),
        (None, None, Some(classical)) => (classical, classical + scf_energy),
        _ => {
            return Err(Error::InvalidInput(
                "SCF energy ownership is incomplete".into(),
            ))
        }
    };
    let energies = if accuracy.atom_energy_mode == AtomEnergyMode::Atomwise {
        compute_singlepoint_energies_fortran(
            mol,
            xtb_calc,
            wfn,
            wfn.kt,
            scf_result.include_stabilizers,
            runtime,
            spin_polarization,
        )?
    } else {
        Array1::zeros(0)
    };
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=atomwise_energy total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    // 5. Aggregate interaction-owned solvation reporting data.
    let solvation_summary = summarize_solvation_interactions(mol, xtb_calc, wfn, runtime)?;
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=solvation_summary total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    // 6. Optionally compute gradient and stress.
    // Fortran path computes these together in post-SCF when both outputs are requested.
    let (gradient, stress) = if accuracy.compute_gradient && !runtime.defer_gradient {
        if !resident_periodic_response_requested(mol, calc, &accuracy)? {
            wfn.ensure_derivative_buffers();
        }
        let derivs = compute_final_derivatives(
            mol,
            calc,
            wfn,
            H0FinalPotentialRef::Scratch(&scf_result.final_potential),
            &accuracy,
            runtime,
            false,
            None,
        )?;
        (Some(derivs.gradient), Some(derivs.sigma))
    } else {
        (None, None)
    };
    if let Some(started) = stage_started.replace(Instant::now()) {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=final_derivatives total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    let result = SinglepointOutput {
        energy: total_energy,
        energies,
        classical_energy,
        scf_energy,
        gradient,
        stress,
        converged: scf_result.converged,
        iterations: scf_result.iterations,
        scf_trah_steps: scf_result.trah_steps,
        scf_trah_accepted_steps: scf_result.trah_accepted_steps,
        solvation_energy: solvation_summary.energy,
        solvation_model: solvation_summary.model,
        solvation_energy_elec: solvation_summary.energy_elec,
        solvation_energy_cds: solvation_summary.energy_cds,
        solvation_energy_cm5: solvation_summary.energy_cm5,
        solvation_energy_shift: solvation_summary.energy_shift,
    };
    let electronic_matrices = collect_electronic_matrices
        .map(|include_hamiltonian| {
            snapshot_electronic_matrices(
                runtime,
                &xtb_calc.basis,
                wfn,
                &scf_result.final_potential,
                include_hamiltonian,
            )
        })
        .transpose()?;

    if let Some(started) = stage_started {
        eprintln!(
            "DBG_SINGLEPOINT_BUCKET name=finalize_result total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    if let Some(started) = total_started {
        eprintln!(
            "DBG_SINGLEPOINT_TIMING total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }

    if runtime.defer_gradient && result.converged {
        runtime.retained_potential = Some((scf_result.final_potential, accuracy));
    }
    Ok((result, electronic_matrices))
}

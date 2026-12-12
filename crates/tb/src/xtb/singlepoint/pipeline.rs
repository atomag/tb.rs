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

fn xtb_singlepoint_with_runtime_impl_inner(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &mut ElectronicState,
    accuracy: ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
    collect_electronic_matrices: Option<bool>,
) -> Result<(SinglepointOutput, Option<ElectronicMatrices>)> {
    let device_total = accuracy.gxtb_execution.scf.uses_resident_scf();
    if device_total && accuracy.atom_energy_mode == AtomEnergyMode::Atomwise {
        require_resident_atom_partition(calc)?;
    }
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
    #[cfg(feature = "webgpu")]
    let molecular_electrons = (device_total && xtb_calc.h0.is_gxtb() && mol.periodic == PeriodicBoundary::None)
        .then(|| crate::xtb::gxtb::scf::webgpu::molecular_electron_count(mol))
        .transpose()?;
    #[cfg(not(feature = "webgpu"))]
    let molecular_electrons: Option<usize> = None;
    let (target_electrons, target_occupation) = if let Some(count) = molecular_electrons {
        (count, count as Real)
    } else {
        let occupation = reference_electron_occupation(&xtb_calc.h0, &xtb_calc.basis, mol);
        (occupation.round().max(0.0) as usize, occupation)
    };
    let spin = resolve_runtime_spin(
        mol,
        calc,
        target_electrons,
        accuracy.initial_magnetic_moments.as_deref(),
    )?;

    // 1. Initialize wavefunction if needed.
    let can_reuse_restart = wavefunction_matches_system(wfn, &xtb_calc.basis, mol);
    if molecular_electrons.is_some() && can_reuse_restart {
        // The resident driver retains the magnetic channel even after the seed is removed.
        let channels = if spin.nuhf != 0 || wfn.nspin == 2 { 2 } else { spin.nspin };
        let counts = [spin.nalpha as Real, spin.nbeta as Real];
        if wfn.nspin != channels {
            if runtime.resident_restart {
                return Err(Error::InvalidInput("resident restart changed the spin dimension".into()));
            }
            // A change of spin layout resets the host restart to zero density and populations.
            // The device fills both occupation channels.
            let basis = &xtb_calc.basis;
            let n = basis.nao();
            *wfn = ElectronicState::from_loaded_channels(
                basis, mol, wfn.kt, target_occupation, spin.nuhf as Real, channels, counts.to_vec(),
                std::mem::take(&mut wfn.n0at), std::mem::take(&mut wfn.n0sh),
                vec![Array2::zeros((n, n)); channels], vec![Array2::eye(n); channels],
                vec![Array1::zeros(n); channels], vec![Array1::zeros(n); 2],
                vec![Array1::zeros(mol.natoms); channels], vec![Array1::zeros(basis.nsh); channels],
                vec![Array2::zeros((3, mol.natoms)); channels], vec![Array2::zeros((6, mol.natoms)); channels],
            );
        } else {
            wfn.nocc = target_occupation;
            wfn.nuhf = spin.nuhf as Real;
            wfn.nel.clear();
            wfn.nel.extend(counts);
        }
    } else if can_reuse_restart {
        configure_wavefunction_spin_occupation(wfn, target_occupation, spin);
    } else if molecular_electrons.is_none() || wfn.nocc > 0.0 {
        *wfn = ElectronicState::new(&xtb_calc.basis, mol)?;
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
    // The molecular driver reads the moment seed directly.
    let seed_spin = (molecular_electrons.is_none() && spin.nspin == 2 && calc.spin_polarization.is_none())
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
    let energies = if accuracy.atom_energy_mode != AtomEnergyMode::Atomwise {
        Array1::zeros(0)
    } else if device_total {
        runtime.scf.gxtb_runtime_mut()
            .and_then(|prepared| prepared.resident_atom_energies.take())
            .filter(|values| values.len() == mol.natoms)
            .ok_or_else(|| Error::InvalidInput("missing resident atom energies".into()))?
    } else {
        compute_singlepoint_energies_fortran(
            mol,
            xtb_calc,
            wfn,
            wfn.kt,
            scf_result.include_stabilizers,
            runtime,
            spin_polarization,
        )?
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
        let derivs = accepted_derivatives(
            mol,
            calc,
            wfn,
            H0FinalPotentialRef::Scratch(&scf_result.final_potential),
            &accuracy,
            runtime,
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

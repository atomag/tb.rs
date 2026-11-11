// Public SCF entry points and the monomorphized macro-iteration state machine.
// Included into scf::driver to retain private zero-cost boundaries.

#[cfg(test)]
thread_local! {
    static SUPPRESS_SCF_RETURN_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run SCF iterations
pub fn scf_iterate(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &ScfSettings,
) -> Result<ScfResult> {
    scf_iterate_with_cn(structure, basis, hamiltonian, settings, None)
}

/// Run SCF iterations with optional precomputed coordination numbers.
pub fn scf_iterate_with_cn(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &ScfSettings,
    cn: Option<&[f64]>,
) -> Result<ScfResult> {
    scf_iterate_with_cn_d4(structure, basis, hamiltonian, settings, cn, None, None)
}

/// Run SCF iterations with optional coordination numbers and a concrete D4 backend.
pub fn scf_iterate_with_cn_d4(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &ScfSettings,
    cn: Option<&[f64]>,
    dispersion: Option<&D4Dispersion>,
    dcache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    let mut settings_owned = settings.clone();
    if matches!(hamiltonian.method_kind(), CoreMethod::Gfn2) {
        let prepared = prepare_runtime(structure, basis, hamiltonian, cn)?;
        return scf_iterate_prepared_gfn2(
            structure,
            basis,
            hamiltonian,
            &mut settings_owned,
            cn,
            &prepared,
            dispersion,
            dcache,
        );
    }
    let mut method_hooks = NoScfMethodHooks;
    scf_iterate_with_method_hooks(
        structure,
        basis,
        hamiltonian,
        None,
        None,
        &mut settings_owned,
        None,
        cn,
        None,
        None,
        None,
        None,
        &mut method_hooks,
        None,
        None,
        dispersion,
        dcache,
        None,
    )
}

pub(crate) fn scf_iterate_prepared_gfn2(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &mut ScfSettings,
    cn: Option<&[f64]>,
    prepared: &crate::xtb::gfn2::scf::Runtime,
    dispersion: Option<&D4Dispersion>,
    dcache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    debug_assert_eq!(hamiltonian.method_kind(), CoreMethod::Gfn2);
    let mut method_hooks = NoScfMethodHooks;
    scf_iterate_with_method_hooks(
        structure,
        basis,
        hamiltonian,
        None,
        None,
        settings,
        None,
        cn,
        None,
        Some(prepared.multipole()),
        Some(prepared.third_order()),
        Some(prepared.geometry()),
        &mut method_hooks,
        None,
        None,
        dispersion,
        dcache,
        None,
    )
}

fn scf_iterate_with_method_hooks(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    coulomb: Option<&EffectiveCoulomb>,
    spin_polarization: Option<&SpinPolarization>,
    settings: &mut ScfSettings,
    shell_cache: Option<&mut ShellCoulombCache>,
    cn: Option<&[f64]>,
    shell_selfenergy: Option<&[f64]>,
    multipole: Option<&Multipole>,
    third_order: Option<&ThirdOrderInteraction>,
    geometry_cache: Option<ScfProblem<'_>>,
    method_hooks: &mut (impl ScfMethodHooks + ?Sized),
    dense_fock: Option<&mut dyn DenseFockContribution>,
    interactions: Option<&InteractionList>,
    dispersion: Option<&D4Dispersion>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    match hamiltonian.method_kind() {
        CoreMethod::Gfn2 => scf_iterate_with_model::<Gfn2IterationPolicy>(
            structure,
            basis,
            hamiltonian,
            coulomb,
            spin_polarization,
            settings,
            shell_cache,
            cn,
            shell_selfenergy,
            multipole,
            third_order,
            geometry_cache,
            method_hooks,
            dense_fock,
            interactions,
            dispersion,
            dcache,
            icache,
        ),
        CoreMethod::Gxtb => scf_iterate_with_model::<GxtbIterationPolicy>(
            structure,
            basis,
            hamiltonian,
            coulomb,
            spin_polarization,
            settings,
            shell_cache,
            cn,
            shell_selfenergy,
            multipole,
            third_order,
            geometry_cache,
            method_hooks,
            dense_fock,
            interactions,
            dispersion,
            dcache,
            icache,
        ),
    }
}

fn scf_iterate_with_model<M: ScfIterationPolicy>(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    coulomb: Option<&EffectiveCoulomb>,
    spin_polarization: Option<&SpinPolarization>,
    settings: &mut ScfSettings,
    mut shell_cache: Option<&mut ShellCoulombCache>,
    cn: Option<&[f64]>,
    shell_selfenergy: Option<&[f64]>,
    multipole: Option<&Multipole>,
    third_order: Option<&ThirdOrderInteraction>,
    geometry_cache: Option<ScfProblem<'_>>,
    method_hooks: &mut (impl ScfMethodHooks + ?Sized),
    mut dense_fock: Option<&mut dyn DenseFockContribution>,
    interactions: Option<&InteractionList>,
    dispersion: Option<&D4Dispersion>,
    mut dcache: Option<&mut ContainerCache>,
    mut icache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    M::validate_prepared_components(third_order)?;

    let target_electrons = reference_electron_count(hamiltonian, basis, structure);
    let target_occupation = reference_electron_occupation(hamiltonian, basis, structure);
    let spin =
        validate_spin_occupation_model(structure, target_electrons, spin_polarization.is_some())?;
    let generic_spin_polarization = M::generic_spin_polarization(spin_polarization);
    let nat = structure.natoms;
    let mixer_info = active_mixer_info(
        coulomb,
        third_order,
        generic_spin_polarization,
        dispersion,
        interactions,
        method_hooks.has_shell_charge_state(),
        method_hooks.has_anisotropic_state(),
    );
    let mixer_block_dim = mixer_dimension(basis, nat, mixer_info).max(1);
    let mixer_dim = (spin.nspin.max(1) * mixer_block_dim).max(1);
    let owned_geometry_cache;
    let geometry = if let Some(cache) = geometry_cache {
        cache
    } else {
        owned_geometry_cache =
            build_scf_geometry_cache(hamiltonian, basis, structure, cn, shell_selfenergy, None)?;
        owned_geometry_cache.as_problem()
    };

    let convergence_spec = crate::scf::convergence::ScfConvergenceSpec::from_criteria_with(
        &settings.convergence,
        |energy, density| M::convergence_thresholds(energy, density),
    );
    let max_iter = convergence_spec.max_cycles;
    let convergence_energy = convergence_spec.energy_threshold;
    let convergence_density = convergence_spec.density_threshold;
    let initial_guess = settings.initial_guess.clone();
    let level_shift = settings.level_shift;
    let temperature = settings.temperature;
    let gxtb_scf_policy = M::fock_diis_policy();
    let level_shift_projection_requested = level_shift
        .filter(|shift| shift.is_finite() && *shift > 0.0)
        .is_some()
        || gxtb_scf_policy
            .as_ref()
            .and_then(|policy| policy.automatic_level_shift)
            .filter(|shift| shift.is_finite() && *shift > 0.0)
            .is_some();
    let eigensolver_algorithm = settings.eigensolver;
    let build_xmat = settings.build_xmat;
    let collect_info = settings.collect_info;
    let collect_macrocycle_traces =
        settings.collect_macrocycle_traces || scf_env_flag("TB_SCF_TRACE_MACROCYCLES");
    let external_electric_field = settings.external_electric_field;

    let mut scf_info = ScfInfo::new(max_iter);
    let mut timing = ScfTimingSummary::from_env();
    let mut scratch = ScfScratch::new(structure, basis, basis.nao(), spin.nspin.max(1));

    if M::GFN2_MULTIPOLE_FALLBACK && multipole.is_none() {
        scratch.multipole = Some(Multipole::from_gfn2(structure, cn)?);
    }

    let resolved_mixer = resolve_auto_mixer(&settings.mixer, mixer_dim, M::USE_GENERIC_STATE_MIXER);
    let mut mixer = build_mixer(&resolved_mixer, mixer_dim);

    let initial_charge_seed = method_hooks.initial_charge_seed();
    let reused_restart = settings.restart_wfn.is_some();
    let mut initial_wfn = if let Some(restart_wfn) = settings.restart_wfn.take() {
        restart_wfn
    } else {
        match &initial_guess {
            InitialGuess::Zero => {
                initial_guess_zero(hamiltonian, basis, structure, spin, target_electrons)?
            }
            InitialGuess::Sad => M::initial_sad(
                hamiltonian,
                basis,
                structure,
                spin,
                target_electrons,
                initial_charge_seed,
            )?,
            InitialGuess::Eeq => M::initial_eeq(
                hamiltonian,
                basis,
                structure,
                geometry,
                spin,
                target_electrons,
                initial_charge_seed,
            )?,
            InitialGuess::Ceh => initial_guess_ceh(
                hamiltonian,
                basis,
                structure,
                spin,
                target_electrons,
                eigensolver_algorithm,
            )?,
            InitialGuess::Restart { path } => {
                initial_guess_restart(path, hamiltonian, basis, structure, spin, target_electrons)?
            }
        }
    };
    if should_apply_initial_magnetic_moment_seed(reused_restart, &initial_guess) {
        if let Some(moments) = settings.initial_magnetic_moments.as_deref() {
            if !M::SUPPORTS_ATOM_INITIAL_MOMENTS {
                return Err(Error::InvalidInput(
                    "atom-resolved initial magnetic moments are supported only for g-xTB"
                        .to_string(),
                ));
            }
            apply_atom_resolved_initial_magnetic_moments(
                &mut initial_wfn,
                basis,
                structure,
                spin.nuhf,
                moments,
            )?;
        }
    }
    let mut wfn = RestartWavefunctionGuard::new(&mut settings.restart_wfn, initial_wfn);
    wfn.set_fractional_electron_occupation(target_occupation);
    let resident_orbital_updates = method_hooks.uses_resident_orbital_updates();
    if settings.gxtb_periodic_pulay.is_some()
        && (gxtb_scf_policy.is_none()
            || resident_orbital_updates
            || temperature != 0.0
            || settings.kdiis.enabled
            || settings.auto_trah.enabled
            || settings.trah.enabled
            || level_shift.is_some())
    {
        return Err(Error::InvalidInput(
            "periodic Pulay requires zero-temperature CPU g-xTB full-Fock SCF without orbital optimizers or level shifting".into(),
        ));
    }
    let mut fock_diis = if resident_orbital_updates {
        None
    } else {
        gxtb_scf_policy.as_ref().map(|policy| {
            let mut mixer = FockDiisMixer::from_policy(basis.nao(), wfn.nspin.max(1), policy);
            mixer.set_periodic_pulay(settings.gxtb_periodic_pulay);
            mixer
        })
    };
    let mut kdiis_controller = KdiisOrbitalController::new(settings.kdiis.clone());
    let mut autotrah_monitor = AutoTrahMonitor::new(settings.auto_trah);
    let mut trah_phase = TrahPhaseState::new(settings.trah);
    let mut trah_active: bool;

    #[cfg(test)]
    if std::env::var_os("TB_TEST_FAIL_SCF_AFTER_RESTART_MOVE").is_some()
        && std::thread::current()
            .name()
            .is_none_or(|n| n.contains("restart_move"))
    {
        return Err(Error::InvalidInput(
            "forced SCF failure after restart move".to_string(),
        ));
    }

    let integral_bundle = &geometry.integrals;
    let sparse_kernel_cache = &geometry.sparse_kernel_cache;
    let mulliken_projection_cache = &geometry.mulliken_projection_cache;
    let overlap = &integral_bundle.overlap;
    let h0_matrix = &geometry.h0_matrix;
    let translation_blocks_policy = settings.execution.translation_blocks;
    let translation_blocks_requested = matches!(
        translation_blocks_policy,
        ScfTranslationBlockPolicy::Enabled | ScfTranslationBlockPolicy::ForcedDiagnostic
    );
    let conflicting_scf_solver =
        settings.kdiis.enabled || settings.auto_trah.enabled || settings.trah.enabled;
    if translation_blocks_requested && conflicting_scf_solver {
        return Err(Error::InvalidInput(
            "g-xTB translation blocks are incompatible with KDIIS/AutoTRAH/TRAH".to_string(),
        ));
    }
    if translation_blocks_requested && eigensolver_algorithm != ScfEigensolver::Sygvd {
        return Err(Error::InvalidInput(
            "g-xTB translation blocks require the SYGVD eigensolver".to_string(),
        ));
    }
    let translation_blocks_eligible =
        !conflicting_scf_solver && eigensolver_algorithm == ScfEigensolver::Sygvd;
    let mut translation_block_solver = match translation_blocks_policy {
        ScfTranslationBlockPolicy::Disabled => None,
        ScfTranslationBlockPolicy::ForcedDiagnostic => Some(PeriodicTranslationBlockSolver::new(
            structure,
            basis,
            overlap,
            M::GXTB_FOCK_STORAGE,
            temperature,
            wfn.nspin.max(1),
        )?),
        ScfTranslationBlockPolicy::Automatic | ScfTranslationBlockPolicy::Enabled
            if translation_blocks_eligible =>
        {
            PeriodicTranslationBlockSolver::new_if_applicable(
                structure,
                basis,
                overlap,
                M::GXTB_FOCK_STORAGE,
                temperature,
                wfn.nspin.max(1),
            )?
        }
        ScfTranslationBlockPolicy::Automatic | ScfTranslationBlockPolicy::Enabled => None,
    };
    let translation_blocks_active = translation_block_solver.is_some();
    if let Some(contribution) = dense_fock.as_deref_mut() {
        contribution.set_periodic_translation_blocks_active(translation_blocks_active);
    }
    let eigensolver_diagnostic_requested = translation_blocks_active;
    let dense_fock_active = dense_fock.is_some();
    let dense_fock_preserves_exact_blocks = dense_fock
        .as_deref()
        .map(DenseFockContribution::preserves_exact_scf_blocks)
        .unwrap_or(true);
    let block_prepare_started = timing.as_ref().map(|_| Instant::now());
    let mut block_eigensolver = if eigensolver_diagnostic_requested
        || (dense_fock_active && !dense_fock_preserves_exact_blocks)
    {
        None
    } else {
        ScfBlockEigensolver::from_exact_scf_graph(
            basis,
            integral_bundle,
            h0_matrix,
            eigensolver_algorithm,
        )?
    };
    if let (Some(stats), Some(started)) = (timing.as_mut(), block_prepare_started) {
        if block_eigensolver.is_some() {
            stats.eigensolver_prepare_time += started.elapsed();
        }
    }

    let eigensolver_prepare_started = timing.as_ref().map(|_| Instant::now());
    let mut eigensolver = if block_eigensolver.is_none() {
        let mut solver =
            GeneralizedEigenSolver::with_algorithm(overlap.nrows(), eigensolver_algorithm)?;
        solver.prepare_overlap(overlap)?;
        if eigensolver_algorithm == ScfEigensolver::Sygvd {
            solver.release_preparation_storage()?;
        }
        Some(solver)
    } else {
        None
    };
    if let (Some(stats), Some(started)) = (timing.as_mut(), eigensolver_prepare_started) {
        if eigensolver.is_some() {
            stats.eigensolver_prepare_time += started.elapsed();
        }
    }

    const PARALLEL_SPIN_SUBTEAM_MIN_AO: usize = 1024;
    let parallel_spin_solve_requested = crate::parallel::thread_count(2, 2, 1) > 1;
    let parallel_spin_subteam_workers = (overlap.nrows() >= PARALLEL_SPIN_SUBTEAM_MIN_AO)
        .then(crate::parallel::requested_thread_budget)
        .flatten()
        .map(|budget| budget / 2)
        .filter(|&workers| workers >= 2);
    let parallel_spin_prepare_started = timing.as_ref().map(|_| Instant::now());
    let mut parallel_spin_eigensolvers = if parallel_spin_solve_requested
        && !eigensolver_diagnostic_requested
        && block_eigensolver.is_none()
        && wfn.nspin > 1
    {
        let mut solvers = Vec::with_capacity(wfn.nspin);
        for _ in 0..wfn.nspin {
            let solver = if eigensolver_algorithm == ScfEigensolver::Sygvd {
                eigensolver
                    .as_ref()
                    .expect("prepared dense eigensolver")
                    .fork_prepared()?
            } else {
                let mut solver =
                    GeneralizedEigenSolver::with_algorithm(overlap.nrows(), eigensolver_algorithm)?;
                solver.prepare_overlap(overlap)?;
                solver
            };
            solvers.push(solver);
        }
        Some(solvers)
    } else {
        None
    };
    if let (Some(stats), Some(started)) = (timing.as_mut(), parallel_spin_prepare_started) {
        if parallel_spin_eigensolvers.is_some() {
            stats.eigensolver_prepare_time += started.elapsed();
        }
    }

    let mut subspace_eigensolver = if !eigensolver_diagnostic_requested
        && !(settings.kdiis.enabled || settings.auto_trah.enabled || settings.trah.enabled)
        && block_eigensolver.is_none()
        && parallel_spin_eigensolvers.is_none()
        && wfn.nspin == 1
    {
        ScfSubspaceSolver::maybe_new(
            overlap.nrows(),
            eigensolver_algorithm,
            settings.execution.subspace.clone(),
        )?
    } else {
        None
    };

    if let Some(block_solver) = block_eigensolver.as_ref() {
        if diagnostic_env_var_os!("TB_DEBUG_BLOCK_SCF").is_some() {
            eprintln!(
                "DBG_BLOCK_SCF blocks={} max_block_size={} sizes={:?} nao={}",
                block_solver.block_count(),
                block_solver.max_block_size(),
                block_solver.block_sizes(),
                overlap.nrows()
            );
        }
    }
    let mut range_i_fock_backups: Vec<Array2<f64>> = Vec::new();

    debug_print_atomic_multipoles_if_requested(
        &wfn,
        structure,
        "iter-0-initial",
        Some(0),
        "initial",
    );

    let symmetrize_blocks_enabled = settings.symmetrize_blocks;

    let mut energy_prev = 0.0;
    let mut last_delta_e = f64::INFINITY;
    // Solver selection retains the historical input-map residual.
    let mut previous_delta_p: Option<f64> = None;
    let mut last_reported_delta_p: Option<f64> = None;
    let mut previous_gap: Option<f64> = None;
    let mut gxtb_convergence_latch = GxtbConvergenceLatch::default();
    let mut range_i_last_limits: Vec<Option<usize>> = vec![None; wfn.nspin.max(1)];
    let mut next_dense_fock_generation: Option<DenseFockStateGeneration> = None;
    let generation_pipeline_enabled = method_hooks.uses_generation_fock_pipeline(basis);
    let settle_generation_fock_for_energy =
        method_hooks.settles_generation_fock_for_energy(basis, wfn.nspin);
    let method_owns_dense_fock = method_hooks.owns_dense_fock_channels();
    let mut prefetched_method_fock: Option<Box<dyn PendingScfFockChannels>> = None;
    for iter in 0..max_iter {
        if iter + 1 == max_iter
            && translation_block_solver
                .as_ref()
                .is_some_and(|solver| solver.cycle() == TranslationBlockCycle::Constrained)
        {
            translation_block_solver
                .as_mut()
                .expect("iteration-limit audit requires translation solver state")
                .begin_iteration_limit_audit();
            gxtb_convergence_latch = GxtbConvergenceLatch::default();
        }
        let mut translation_block_cycle = translation_block_solver
            .as_ref()
            .map(PeriodicTranslationBlockSolver::cycle);
        let mut translation_block_density_current = false;
        let iter_started = timing.as_ref().map(|_| Instant::now());
        let mut trace_source_density: Option<Vec<Array2<f64>>> = None;
        let mut trace_source_atomic_charges: Option<Vec<Array1<f64>>> = None;
        let mut trace_source_shell_charges: Option<Vec<Array1<f64>>> = None;
        let mut trace_source_dipoles: Option<Vec<Array2<f64>>> = None;
        let mut trace_source_quadrupoles_fortran: Option<Vec<Array2<f64>>> = None;
        let mut trace_mixer_source_vector: Option<Array1<f64>> = None;
        let mut trace_mixer_output_vector: Option<Array1<f64>> = None;
        let mut trace_mixer_residual_vector: Option<Array1<f64>> = None;
        let mut trace_raw_fock: Option<Vec<Array2<f64>>> = None;
        let mut trace_raw_h1_delta_fock: Option<Vec<Array2<f64>>> = None;
        let mut trace_diis_fock: Option<Vec<Array2<f64>>> = None;
        let mut trace_solved_fock: Option<Vec<Array2<f64>>> = None;
        let mut trace_diis_applied = false;
        let mut trace_diis_coefficients: Option<Array1<f64>> = None;
        let mut trace_diis_coefficients_accepted = false;
        let mut gxtb_fock_error_rmsd: Option<f64> = None;
        let mut trah_activated_this_macrocycle = false;
        trah_active = trah_phase.active();
        if iter > 0 && M::USE_GENERIC_STATE_MIXER && !trah_phase.suspend_mixer_extrapolation() {
            let mixer_next_started = timing.as_ref().map(|_| Instant::now());
            mixer.next()?;
            if let (Some(stats), Some(started)) = (timing.as_mut(), mixer_next_started) {
                stats.mixer_next_time += started.elapsed();
            }
            let mixer_get_started = timing.as_ref().map(|_| Instant::now());
            mixer_get_into_wfn(&*mixer, &mut wfn, basis, nat, mixer_info);
            if let (Some(stats), Some(started)) = (timing.as_mut(), mixer_get_started) {
                stats.mixer_get_time += started.elapsed();
            }
        }

        if symmetrize_blocks_enabled {
            if let Some(block_solver) = block_eigensolver.as_ref() {
                let projected =
                    block_solver.symmetrize_equivalent_block_state(&mut wfn, basis, structure)?;
                if projected {
                    next_dense_fock_generation = None;
                    prefetched_method_fock = None;
                }
            }
        }

        if let Some(ref mut multipole) = scratch.multipole {
            let _ = multipole.update(structure, cn);
        }

        let mut effective_level_shift = gxtb_scf_policy
            .as_ref()
            .and_then(|policy| policy.level_shift_for_cycle(iter, previous_gap, level_shift))
            .or(level_shift.filter(|shift| M::USE_GENERIC_STATE_MIXER && *shift > 0.0));
        let level_shift_inputs =
            if iter > 0 && effective_level_shift.is_some_and(|shift| shift > 0.0) {
                let nspin = wfn.nspin.max(1);
                if wfn.coeff.len() != nspin {
                    return Err(Error::InvalidInput(format!(
                        "level-shift coefficient-channel mismatch: got {}, expected {nspin}",
                        wfn.coeff.len()
                    )));
                }
                let mut inputs = Vec::with_capacity(nspin);
                for ispin in 0..nspin {
                    let occupation =
                        previous_occupation_for_logical_spin(&wfn, ispin).ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "level shift is missing occupation channel {ispin}"
                            ))
                        })?;
                    inputs.push((ispin, wfn.coeff[ispin].clone(), occupation));
                }
                Some(inputs)
            } else {
                None
            };
        let orbital_update_requested =
            settings.kdiis.enabled || settings.auto_trah.enabled || trah_active;
        let orbital_update_rollback_wfn = orbital_update_requested.then(|| wfn.clone());
        let orbital_update_reference = if orbital_update_requested
            && (iter > 0 || initial_orbital_reference_is_coherent(&wfn, overlap)?)
        {
            Some(capture_orbital_update_reference(&wfn)?)
        } else {
            None
        };

        if let Some(subspace_solver) = subspace_eigensolver.as_mut() {
            subspace_solver.capture_from_wavefunction(&wfn, temperature, iter);
        }

        if collect_macrocycle_traces {
            let source_nspin = wfn.nspin.max(1);
            if wfn.density.len() != source_nspin
                || wfn.qat.len() != source_nspin
                || wfn.qsh.len() != source_nspin
                || wfn.dpat.len() != source_nspin
                || wfn.qpat.len() != source_nspin
            {
                return Err(Error::InvalidInput(format!(
                    "macrocycle trace channel mismatch: nspin={source_nspin}, density={}, atom charges={}, shell charges={}, dipoles={}, quadrupoles={}",
                    wfn.density.len(),
                    wfn.qat.len(),
                    wfn.qsh.len(),
                    wfn.dpat.len(),
                    wfn.qpat.len()
                )));
            }
            trace_source_density = Some(wfn.density.clone());
            trace_source_atomic_charges = Some(wfn.qat.clone());
            trace_source_shell_charges = Some(wfn.qsh.clone());
            trace_source_dipoles = Some(wfn.dpat.clone());
            trace_source_quadrupoles_fortran = Some(wfn.qpat.clone());
            trace_mixer_source_vector =
                Some(mixed_state_vector_from_wfn(&wfn, basis, nat, mixer_info));
        }

        let build_started = timing.as_ref().map(|_| Instant::now());
        let use_prefetched_generation = prefetched_method_fock.is_some();
        let potential_started = (!use_prefetched_generation)
            .then(|| timing.as_ref().map(|_| Instant::now()))
            .flatten();
        if !use_prefetched_generation {
            let dcache_mut = dcache.as_deref_mut();
            let icache_mut = icache.as_deref_mut();
            update_scc_potential_for_fock_with_method_hooks(
                hamiltonian,
                &wfn,
                structure,
                basis,
                coulomb,
                shell_cache.as_deref_mut(),
                generic_spin_polarization,
                &mut *method_hooks,
                cn,
                third_order,
                multipole,
                interactions,
                settings.include_stabilizers,
                dispersion,
                external_electric_field,
                dcache_mut,
                icache_mut,
                &mut scratch,
            )?;
        }
        let potential_elapsed = potential_started.map(|started| started.elapsed());
        debug_print_potential_if_requested(iter + 1, &scratch.scc_potential);

        let h0_assembly_started = timing.as_ref().map(|_| Instant::now());
        let nspin = wfn.nspin;
        let mut pending_method_fock = if use_prefetched_generation {
            prefetched_method_fock.take()
        } else {
            let ElectronicState {
                density,
                coeff,
                qsh,
                ..
            } = &mut *wfn;
            let charge_shell_charges = qsh.first().map(|charges| charges.view());
            method_hooks.begin_fock_channels(
                ScfExecutionFockInput {
                    structure,
                    basis,
                    h0: h0_matrix,
                    integrals: integral_bundle,
                    potential: &scratch.scc_potential,
                    density,
                    charge_shell_charges,
                    nspin,
                },
                &mut coeff[..nspin],
                dense_fock.as_deref_mut(),
            )?
        };
        let pending_owns_dense_fock = pending_method_fock
            .as_ref()
            .is_some_and(|pending| pending.owns_dense_exchange());
        let method_built_fock = if pending_method_fock.is_some() {
            if !pending_owns_dense_fock {
                for fock in &mut wfn.coeff[..nspin] {
                    fock.fill(0.0);
                }
            }
            true
        } else {
            let ElectronicState {
                density,
                coeff,
                qsh,
                ..
            } = &mut *wfn;
            let charge_shell_charges = qsh.first().map(|charges| charges.view());
            method_hooks.build_fock_channels(
                ScfExecutionFockInput {
                    structure,
                    basis,
                    h0: h0_matrix,
                    integrals: integral_bundle,
                    potential: &scratch.scc_potential,
                    density,
                    charge_shell_charges,
                    nspin,
                },
                &mut coeff[..nspin],
            )?
        };
        if !method_built_fock {
            build_ao_fock_channels_from_scratch(
                &mut wfn.coeff,
                nspin,
                M::GXTB_FOCK_STORAGE,
                h0_matrix,
                overlap,
                &scratch.scc_potential,
                basis,
                integral_bundle,
                sparse_kernel_cache,
            )?;
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), h0_assembly_started) {
            stats.fock_h0_assembly_time += started.elapsed();
        }
        let dense_add_started = timing.as_ref().map(|_| Instant::now());
        if !method_owns_dense_fock && !pending_owns_dense_fock {
            if let Some(contribution) = dense_fock.as_mut() {
                let nspin = wfn.nspin;
                let ElectronicState {
                    density,
                    coeff,
                    qsh,
                    ..
                } = &mut *wfn;
                let charge_shell_charges = qsh.first().map(|charges| charges.view());
                add_dense_fock_contribution_to_channels(
                    *contribution,
                    structure,
                    basis,
                    overlap,
                    density,
                    nspin,
                    charge_shell_charges,
                    next_dense_fock_generation.take(),
                    &mut coeff[..nspin],
                )?;
                if let (Some(stats), Some(started)) = (timing.as_mut(), dense_add_started) {
                    stats.dense_fock_add_time += started.elapsed();
                    stats.dense_fock_add_calls += 1;
                }
            }
        }
        if let Some(pending) = pending_method_fock.take() {
            pending.finish_into(&mut wfn.coeff[..nspin])?;
        }
        // Complete generation tickets already contain both symmetric triangles.
        // Partial host builders retain the established canonicalization before
        // the released full-Fock DIIS boundary.
        if fock_diis.is_some() && !pending_owns_dense_fock {
            let nspin = wfn.nspin.max(1);
            for fock in wfn.coeff.iter_mut().take(nspin) {
                symmetrize_fock_storage(fock);
            }
        }
        let trace_nspin = wfn.nspin.max(1);
        if wfn.coeff.len() != trace_nspin {
            return Err(Error::InvalidInput(format!(
                "SCF Fock channel mismatch: got {}, expected {trace_nspin}",
                wfn.coeff.len()
            )));
        }
        if collect_macrocycle_traces {
            trace_raw_fock = Some(clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
            trace_raw_h1_delta_fock = Some(clone_raw_h1_delta_trace_snapshot(
                &wfn.coeff,
                h0_matrix,
                trace_nspin,
            ));
        }
        if settings.auto_trah.enabled && !trah_active {
            if let Some(reference) = orbital_update_reference.as_ref() {
                let raw_focks = trace_raw_fock
                    .as_ref()
                    .cloned()
                    .unwrap_or_else(|| clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
                if raw_focks.len() != trace_nspin {
                    return Err(Error::InvalidInput(format!(
                        "AutoTRAH Fock channel mismatch: got {}, expected {trace_nspin}",
                        raw_focks.len()
                    )));
                }
                let problem = OrbitalRotationProblem::build(
                    &raw_focks,
                    &reference.coefficients,
                    &reference.energies,
                    &reference.occupations,
                    trace_nspin,
                    settings.trah.min_gap,
                )?;
                let raw_gradient_norm = problem.gradient_norm();
                let recommendation = autotrah_monitor.record_gradient(iter + 1, raw_gradient_norm);
                if diagnostic_env_var_os!("TB_DEBUG_AUTOTRAH").is_some() {
                    eprintln!(
                        "DBG_AUTOTRAH iter={} pairs={} first_g={:.6e} raw_gradient={:.6e} recommend={:?}",
                        iter + 1,
                        problem.layout.len(),
                        problem.gradient.first().copied().unwrap_or(0.0),
                        raw_gradient_norm,
                        recommendation
                    );
                }
                if apply_autotrah_recommendation(
                    recommendation,
                    settings.trah,
                    &mut trah_phase,
                    &mut trah_active,
                    &mut trah_activated_this_macrocycle,
                    &mut effective_level_shift,
                ) {
                    kdiis_controller.reset();
                    mixer.reset();
                    if let Some(fock_diis) = fock_diis.as_mut() {
                        fock_diis.reset();
                    }
                }
            }
        }
        if std::env::var_os("TB_DEBUG_FOCK_DIIS").is_some() {
            eprintln!(
                "DBG_FOCK_DIIS_STATE iter={} present={} allowed={}",
                iter + 1,
                fock_diis.is_some(),
                trah_phase.allow_fock_diis(),
            );
        }
        if !trah_phase.allow_fock_diis() {
            if let Some(fock_diis) = fock_diis.as_mut() {
                // This is the Fock of the accepted source density, before any
                // trial rotation. Rejected trials never enter this baseline.
                fock_diis.observe_unmixed_fock(&wfn.coeff[..trace_nspin])?;
                gxtb_fock_error_rmsd = fock_diis.latest_error_rmsd();
            }
        }
        if trah_phase.allow_fock_diis() {
            if let Some(fock_diis) = fock_diis.as_mut() {
                let nspin = wfn.nspin.max(1);
                if wfn.coeff.len() != nspin {
                    return Err(Error::InvalidInput(format!(
                        "Fock-DIIS channel mismatch: got {}, expected {nspin}",
                        wfn.coeff.len()
                    )));
                }
                trace_diis_applied =
                    fock_diis.extrapolate_for_cycle(iter, &mut wfn.coeff[..nspin], previous_gap)?;
                trace_diis_coefficients_accepted = fock_diis.last_coefficients_accepted();
                trace_diis_coefficients = fock_diis.last_coefficients().cloned();
                gxtb_fock_error_rmsd = fock_diis.latest_error_rmsd();
                if std::env::var_os("TB_DEBUG_FOCK_DIIS").is_some() {
                    eprintln!(
                        "DBG_FOCK_DIIS iter={} residual={:.16e} coefficients={:?}",
                        iter + 1,
                        gxtb_fock_error_rmsd.unwrap_or(0.0),
                        fock_diis.last_coefficients(),
                    );
                }
            }
        }
        if collect_macrocycle_traces {
            trace_diis_fock = Some(clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
        }
        if trah_phase.active() {
            effective_level_shift = None;
        }
        if let (Some(shift), Some(inputs)) = (effective_level_shift, level_shift_inputs.as_ref()) {
            for (ispin, previous_coeff, previous_occ) in inputs {
                apply_virtual_level_shift(
                    &mut wfn.coeff[*ispin],
                    overlap,
                    previous_coeff,
                    previous_occ,
                    shift,
                );
            }
        }
        if collect_macrocycle_traces {
            trace_solved_fock = Some(clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
        }
        let orbital_problem_requested =
            settings.kdiis.enabled || settings.auto_trah.enabled || trah_active;
        let orbital_fock_snapshot =
            orbital_problem_requested.then(|| clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
        let orbital_problem = if let (Some(reference), Some(focks)) = (
            orbital_update_reference.as_ref(),
            orbital_fock_snapshot.as_ref(),
        ) {
            if focks.len() != trace_nspin {
                return Err(Error::InvalidInput(format!(
                    "orbital-update Fock channel mismatch: got {}, expected {trace_nspin}",
                    focks.len()
                )));
            }
            let min_gap = if trah_active {
                settings.trah.min_gap
            } else {
                settings.kdiis.min_gap
            };
            Some(OrbitalRotationProblem::build(
                focks,
                &reference.coefficients,
                &reference.energies,
                &reference.occupations,
                trace_nspin,
                min_gap,
            )?)
        } else {
            None
        };
        let mut orbital_gradient = if let Some(problem) = orbital_problem.as_ref() {
            problem.gradient_norm()
        } else if collect_info
            || settings
                .progress_callback
                .as_ref()
                .is_some_and(|callback| callback.needs_orbital_gradient())
        {
            let nspin = wfn.nspin.max(1);
            if wfn.coeff.len() != nspin || wfn.density.len() != nspin {
                return Err(Error::InvalidInput(format!(
                    "orbital-gradient channel mismatch: nspin={nspin}, Focks={}, densities={}",
                    wfn.coeff.len(),
                    wfn.density.len()
                )));
            }
            let gradient_focks = clone_fock_trace_snapshot(&wfn.coeff, nspin);
            crate::scf::orbital_gradient::spin_orbital_gradient_stats(
                &gradient_focks,
                &wfn.density,
                overlap.view(),
                nspin,
            )?
            .rms
        } else {
            0.0
        };
        if let Some(stats) = timing.as_mut() {
            if let Some(started) = build_started {
                stats.fock_build_time += started.elapsed();
            }
            if let Some(elapsed) = potential_elapsed {
                stats.scc_potential_time += elapsed;
            }
            stats.fock_calls += 1;
        }
        if let Some(fock) = wfn.coeff.first() {
            debug_print_fock_if_requested(iter + 1, fock);
        }

        if M::USE_GENERIC_STATE_MIXER && !trah_phase.suspend_mixer_extrapolation() {
            let mixer_set_started = timing.as_ref().map(|_| Instant::now());
            mixer_set_from_wfn(&mut *mixer, &wfn, basis, nat, mixer_info);
            if let (Some(stats), Some(started)) = (timing.as_mut(), mixer_set_started) {
                stats.mixer_set_time += started.elapsed();
            }
        }

        let debug_projectors_requested = diagnostic_env_var!("TB_DEBUG_PROJECTOR").is_ok();
        let mut reduced_debug_solutions: Vec<Option<ReducedDebugSolution>> =
            Vec::with_capacity(wfn.nspin.max(1));
        let mut range_i_limits: Vec<Option<usize>> = vec![None; wfn.nspin.max(1)];
        let mut orbital_update_applied = false;
        let mut orbital_update_density_current = false;
        let mut orbital_update_occupations: Option<Vec<Array1<f64>>> = None;
        let mut trah_step_diagnostics: Option<TrahStepDiagnostics> = None;
        let mut accepted_trah_step_norm: Option<f64> = None;
        let mut trah_diagonalization_suspended = false;
        if let (Some(problem), Some(reference), Some(focks)) = (
            orbital_problem.as_ref(),
            orbital_update_reference.as_ref(),
            orbital_fock_snapshot.as_ref(),
        ) {
            let nspin = trace_nspin;
            let direct_molecular_trah_start = settings.trah.enabled
                && iter == 0
                && structure.periodic == mctc::io::PeriodicBoundary::None;
            let trah_can_replace_diagonalization = trah_can_replace_diagonalization(
                trah_active,
                trah_activated_this_macrocycle,
                iter,
                direct_molecular_trah_start,
            );
            trah_diagonalization_suspended = trah_can_replace_diagonalization;
            let mut proposed_trah_diagnostics: Option<TrahStepDiagnostics> = None;
            let proposed_step = if trah_can_replace_diagonalization {
                let trah_settings = trah_phase.settings_for_micro_solve(settings.trah);
                let trah_controller = TrahOrbitalController::new(trah_settings);
                if trah_controller.enabled() {
                    let trah_previous_energy = if iter == 0 {
                        let effective_multipole = scratch.multipole.as_ref().or(multipole);
                        evaluate_wavefunction_scf_energy(
                            iter + 1,
                            &wfn,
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
                            settings.include_stabilizers,
                            temperature,
                            dispersion,
                            dcache.as_deref_mut(),
                            icache.as_deref_mut(),
                            &mut scratch.multipole_input,
                            effective_multipole,
                            external_electric_field,
                            dense_fock_reborrow(&mut dense_fock),
                            None,
                            None,
                        )?
                    } else {
                        energy_prev
                    };
                    let trah_multipole = multipole.or(scratch.multipole.as_ref());
                    let mut ao_response = ScfAoSigmaResponse::new_with_method_hooks(
                        &wfn,
                        hamiltonian,
                        M::GFN2_MULTIPOLE_FALLBACK,
                        M::GXTB_FOCK_STORAGE,
                        structure,
                        basis,
                        overlap,
                        integral_bundle,
                        sparse_kernel_cache,
                        mulliken_projection_cache,
                        coulomb,
                        generic_spin_polarization,
                        &*method_hooks,
                        cn,
                        third_order,
                        trah_multipole,
                        interactions,
                        settings.include_stabilizers,
                        dispersion,
                        external_electric_field,
                        dense_fock_reborrow(&mut dense_fock),
                        temperature,
                        timing.as_mut(),
                    )?;
                    match trah_controller.solve(problem, Some(&mut ao_response))? {
                        Some(result) => {
                            let _micro_residual = result.residual_norm;
                            let _micro_iterations = result.iterations;
                            let _micro_alpha = result.alpha;
                            let step_norm = vector_norm(result.step.view());
                            proposed_trah_diagnostics = Some(TrahStepDiagnostics {
                                previous_energy: trah_previous_energy,
                                previous_gradient: problem.gradient_norm(),
                                predicted_reduction: result.predicted_reduction,
                                step_norm,
                                trust_radius: trah_phase.trust_radius(),
                                trust_radius_hit: result.trust_radius_hit,
                            });
                            Some(result.step)
                        }
                        None => None,
                    }
                } else {
                    None
                }
            } else if trah_phase.allow_kdiis()
                && kdiis_controller.enabled()
                && iter + 1 >= settings.kdiis.start_iteration.max(1)
            {
                kdiis_controller.proposed_step(problem)?
            } else {
                None
            };

            if nspin > 0 {
                if let Some(step) = proposed_step {
                    let max_rotation_norm = if trah_active {
                        trah_phase.trust_radius()
                    } else {
                        settings.kdiis.max_rotation_norm
                    };
                    if !orbital_step_is_acceptable(problem, step.view(), max_rotation_norm) {
                        if trah_active {
                            if let Some(diagnostics) = proposed_trah_diagnostics {
                                let rejection_input = TrahStepAcceptanceInput {
                                    previous_energy: diagnostics.previous_energy,
                                    trial_energy: f64::INFINITY,
                                    previous_gradient: diagnostics.previous_gradient,
                                    trial_gradient: f64::INFINITY,
                                    predicted_reduction: diagnostics.predicted_reduction,
                                    step_norm: diagnostics.step_norm,
                                    trust_radius: diagnostics.trust_radius,
                                    trust_radius_hit: diagnostics.trust_radius_hit,
                                };
                                let rejection = trah_step_acceptance(rejection_input);
                                record_trah_step_monitor(
                                    &mut scf_info,
                                    iter + 1,
                                    0,
                                    rejection_input,
                                    rejection,
                                );
                                trah_phase.apply_acceptance(rejection);
                            }
                        } else {
                            kdiis_controller.reset();
                        }
                    } else {
                        if trah_active {
                            let trah_settings = trah_phase.settings_for_micro_solve(settings.trah);
                            let trial = trah_trial_wavefunction_from_step(
                                &wfn,
                                reference,
                                focks,
                                problem,
                                step.view(),
                                nspin,
                                trah_settings,
                            )?;
                            *wfn = trial;
                            orbital_update_density_current = true;
                        } else {
                            let rotated = apply_orbital_rotation(
                                &reference.coefficients,
                                &problem.layout,
                                step.view(),
                                nspin,
                                ScfTrahOrbitalUpdate::Taylor,
                            )?;
                            let orbital_energies =
                                rotated_projected_fock_diagonal(focks, &rotated, nspin)?;
                            assign_rotated_orbital_update(&mut wfn, rotated, orbital_energies)?;
                            orbital_update_occupations = Some(reference.raw_occupations.clone());
                        }
                        trah_step_diagnostics = proposed_trah_diagnostics;
                        for slot in range_i_last_limits.iter_mut().take(nspin) {
                            *slot = Some(overlap.nrows());
                        }
                        orbital_update_applied = true;
                    }
                }
            }
        }
        let resident_orbital_step = if resident_orbital_updates
            && !orbital_update_applied
            && !trah_diagonalization_suspended
            && translation_block_cycle.is_none()
        {
            method_hooks.resident_orbital_step(iter, &mut wfn, overlap)?
        } else {
            None
        };
        if let Some(step) = resident_orbital_step {
            gxtb_fock_error_rmsd = Some(step.error_rmsd);
            trace_diis_applied = step.history_len > 1;
        }
        let resident_eigensolve_replaced = resident_orbital_step
            .map(|step| step.replaced_eigensolve)
            .unwrap_or(false);
        if resident_eigensolve_replaced {
            for slot in range_i_last_limits.iter_mut().take(wfn.nspin.max(1)) {
                *slot = Some(overlap.nrows());
            }
        }
        // A geometric symmetry may be spontaneously broken by the current
        // electronic state. Automatic acceleration must preserve the original
        // pencil and every spin density, including explicit negative-mode seeds.
        // Check both spins before either Fock buffer is overwritten.
        if let Some(solver) = translation_block_solver.as_mut() {
            if solver.release_noninvariant_iterate(&wfn.coeff, &wfn.density)? {
                translation_block_cycle = Some(TranslationBlockCycle::CanonicalValidation);
                gxtb_convergence_latch = GxtbConvergenceLatch::default();
            }
        }
        let parallel_spin_solve_active = wfn.nspin == 2
            && !debug_projectors_requested
            && parallel_spin_eigensolvers
                .as_ref()
                .map(|solvers| solvers.len() >= 2)
                .unwrap_or(false);
        if resident_eigensolve_replaced {
            debug_print_coeff_array_if_requested(iter + 1, 0, &wfn.coeff[0]);
        } else if orbital_update_applied {
            assert_eq!(
                wfn.coeff.len(),
                wfn.nspin.max(1),
                "orbital-update coefficient-channel mismatch"
            );
            for ispin in 0..wfn.nspin.max(1) {
                debug_print_coeff_array_if_requested(iter + 1, ispin, &wfn.coeff[ispin]);
            }
        } else if trah_diagonalization_suspended {
            if let Some(rollback_wfn) = orbital_update_rollback_wfn.as_ref() {
                *wfn = rollback_wfn.clone();
            }
        } else if matches!(
            translation_block_cycle,
            Some(TranslationBlockCycle::Constrained)
        ) {
            let solver_started = timing.as_ref().map(|_| Instant::now());
            let sector_solver = translation_block_solver
                .as_mut()
                .expect("translation-block cycle requires translation solver state");
            let nspin = wfn.nspin.max(1);
            let wfn_ref: &mut ElectronicState = &mut wfn;
            let ElectronicState {
                coeff: coeff_channels,
                emo: emo_channels,
                density: density_channels,
                focc: occupation_channels,
                ..
            } = wfn_ref;
            if coeff_channels.len() < nspin
                || emo_channels.len() < nspin
                || density_channels.len() < nspin
                || occupation_channels.len() < nspin.max(2)
            {
                return Err(Error::InvalidInput(
                    "translation-block eigensolver spin-channel mismatch".to_string(),
                ));
            }
            for ispin in 0..nspin {
                let fock = &mut coeff_channels[ispin];
                let emo = &mut emo_channels[ispin];
                let density = &mut density_channels[ispin];
                let occupations = &occupation_channels[ispin];
                let paired_occupations = if nspin == 1 {
                    Some(&occupation_channels[1])
                } else {
                    None
                };
                crate::scf::debug::debug_print_fock_array_if_requested(iter + 1, ispin, fock);
                sector_solver.solve_into(
                    iter + 1,
                    ispin,
                    fock,
                    emo,
                    occupations,
                    paired_occupations,
                    density,
                )?;
                debug_print_coeff_array_if_requested(iter + 1, ispin, fock);
                if let Some(slot) = range_i_last_limits.get_mut(ispin) {
                    *slot = Some(overlap.nrows());
                }
            }
            translation_block_density_current = true;
            if let (Some(stats), Some(started)) = (timing.as_mut(), solver_started) {
                stats.eigensolver_time += started.elapsed();
                stats.solver_calls += nspin;
            }
        } else if parallel_spin_solve_active {
            let solver_started = timing.as_ref().map(|_| Instant::now());
            let spin_started = Instant::now();
            let solvers = parallel_spin_eigensolvers
                .as_mut()
                .expect("parallel spin eigensolvers should be prepared");
            let (solver0_slice, solver1_slice) = solvers.split_at_mut(1);
            let solver0 = &mut solver0_slice[0];
            let solver1 = &mut solver1_slice[0];

            let wfn_ref: &mut ElectronicState = &mut wfn;
            let ElectronicState {
                coeff: coeff_channels,
                emo: emo_channels,
                ..
            } = wfn_ref;
            let (coeff0_slice, coeff1_slice) = coeff_channels.split_at_mut(1);
            let fock0 = &mut coeff0_slice[0];
            let fock1 = &mut coeff1_slice[0];
            let (emo0_slice, emo1_slice) = emo_channels.split_at_mut(1);
            let emo0 = &mut emo0_slice[0];
            let emo1 = &mut emo1_slice[0];
            let half_exposed_unrestricted_fock = M::HALF_EXPOSED_UNRESTRICTED_FOCK;

            crate::scf::debug::debug_print_fock_array_if_requested(iter + 1, 0, fock0);
            crate::scf::debug::debug_print_fock_array_if_requested(iter + 1, 1, fock1);

            std::thread::scope(|scope| -> Result<()> {
                let h0 = scope.spawn(|| -> Result<()> {
                    let mut solve = || -> Result<()> {
                        solver0.solve_values_into_prepared_in_place(fock0, overlap, emo0)?;
                        scale_half_exposed_unrestricted_solver_eigenvalues(
                            emo0,
                            half_exposed_unrestricted_fock,
                        );
                        Ok(())
                    };
                    if let Some(workers) = parallel_spin_subteam_workers {
                        crate::parallel::with_parallel_subteam(0, workers, solve)
                    } else {
                        solve()
                    }
                });
                let h1 = scope.spawn(|| -> Result<()> {
                    let mut solve = || -> Result<()> {
                        solver1.solve_values_into_prepared_in_place(fock1, overlap, emo1)?;
                        scale_half_exposed_unrestricted_solver_eigenvalues(
                            emo1,
                            half_exposed_unrestricted_fock,
                        );
                        Ok(())
                    };
                    if let Some(workers) = parallel_spin_subteam_workers {
                        crate::parallel::with_parallel_subteam(1, workers, solve)
                    } else {
                        solve()
                    }
                });
                h0.join().map_err(|_| {
                    Error::Numerical("parallel spin eigensolver worker 0 panicked".to_string())
                })??;
                h1.join().map_err(|_| {
                    Error::Numerical("parallel spin eigensolver worker 1 panicked".to_string())
                })??;
                Ok(())
            })?;

            debug_print_coeff_array_if_requested(iter + 1, 0, fock0);
            debug_print_coeff_array_if_requested(iter + 1, 1, fock1);
            for slot in range_i_last_limits.iter_mut().take(2) {
                *slot = Some(overlap.nrows());
            }
            if let (Some(stats), Some(started)) = (timing.as_mut(), solver_started) {
                stats.eigensolver_time += started.elapsed();
                stats.solver_calls += 2;
            }
            if diagnostic_env_var_os!("TB_DEBUG_SCF_SPIN_PARALLEL").is_some() {
                eprintln!(
                    "DBG_SCF_SPIN_PARALLEL iter={} nspin=2 n={} ms={:.3}",
                    iter + 1,
                    overlap.nrows(),
                    1.0e3 * spin_started.elapsed().as_secs_f64()
                );
            }
        } else {
            for ispin in 0..wfn.nspin {
                let solver_started = timing.as_ref().map(|_| Instant::now());
                let unrestricted_solver = wfn.nspin == 2;
                let half_exposed_unrestricted_fock =
                    unrestricted_solver && M::HALF_EXPOSED_UNRESTRICTED_FOCK;
                let nocc_target = range_i_nocc_target(&wfn, ispin);
                // At zero temperature the density and energy-weighted density
                // use only occupied columns.  The sygvd route still computes
                // every f64 eigenvalue, but this opt-in avoids forming and
                // backtransforming virtual eigenvectors.
                // Orbital gradients and rotations require a complete virtual
                // frame. Occupied-only columns can falsely report stationarity.
                let range_i_iu = if orbital_update_requested
                    // The physical g-xTB Fermi solve conserves the actual real
                    // population over the full spectrum. Historical rounded-
                    // frontier tail selection remains confined to compatibility paths.
                    || temperature > 0.0 && matches!(hamiltonian.method_kind(), CoreMethod::Gxtb)
                    || block_eigensolver.is_some()
                    || !M::SUPPORTS_RANGE_I
                    || unrestricted_solver && !M::SUPPORTS_UNRESTRICTED_RANGE_I
                    || temperature != 0.0 && !M::SUPPORTS_FINITE_TEMPERATURE_RANGE_I
                {
                    None
                } else {
                    eigensolver_algorithm
                        .supports_index_range(settings.execution.range_i_enabled)
                        .then(|| !level_shift_projection_requested)
                        .filter(|enabled| *enabled)
                        .map(|_| {
                            let ncols = overlap.nrows();
                            let baseline = range_i_initial_iu(
                                nocc_target,
                                temperature,
                                ncols,
                                eigensolver_algorithm,
                            );
                            let cached = range_i_last_limits
                                .get(ispin)
                                .and_then(|limit| *limit)
                                .unwrap_or(0)
                                .min(ncols);
                            baseline.max(cached)
                        })
                        .filter(|&iu| {
                            eigensolver_algorithm.index_range_is_profitable(iu, overlap.nrows())
                        })
                };
                let subspace_acceptance = if subspace_eigensolver.is_some() {
                    previous_occupation_for_logical_spin(&wfn, ispin).map(|previous_logical_occ| {
                        assert_eq!(
                            wfn.nel.len(),
                            2,
                            "subspace acceptance needs alpha and beta electron counts"
                        );
                        let target_alpha = wfn.nel[ispin];
                        let target_beta = if wfn.nspin == 1 {
                            wfn.nel.get(1).copied()
                        } else {
                            None
                        };
                        SubspaceAcceptanceInput {
                            target_alpha,
                            target_beta,
                            temperature,
                            previous_logical_occ,
                        }
                    })
                } else {
                    None
                };
                let wfn_ref: &mut ElectronicState = &mut wfn;
                let ElectronicState {
                    coeff: coeff_channels,
                    emo: emo_channels,
                    ..
                } = wfn_ref;
                let fock = coeff_channels
                    .get_mut(ispin)
                    .ok_or_else(|| Error::InvalidInput("missing Fock matrix".to_string()))?;
                let emo = emo_channels
                    .get_mut(ispin)
                    .ok_or_else(|| Error::InvalidInput("missing MO energy buffer".to_string()))?;
                crate::scf::debug::debug_print_fock_array_if_requested(iter + 1, ispin, fock);
                let mut subspace_accepted_limit = None;
                if let Some(subspace_solver) = subspace_eigensolver.as_mut() {
                    if !unrestricted_solver
                        && subspace_solver.should_try(iter, ispin, previous_delta_p)
                    {
                        subspace_accepted_limit = subspace_solver.try_solve_for_spin(
                            iter,
                            ispin,
                            fock,
                            overlap,
                            emo,
                            subspace_acceptance.as_ref(),
                        )?;
                    }
                }
                if let Some(limit) = subspace_accepted_limit {
                    if let Some(slot) = range_i_limits.get_mut(ispin) {
                        *slot = Some(limit);
                    }
                    if let Some(slot) = range_i_last_limits.get_mut(ispin) {
                        *slot = Some(limit);
                    }
                } else if let Some(block_solver) = block_eigensolver.as_mut() {
                    block_solver.solve_into_for_spin(ispin, fock, emo)?;
                    scale_half_exposed_unrestricted_solver_eigenvalues(
                        emo,
                        half_exposed_unrestricted_fock,
                    );
                } else {
                    let eigensolver = eigensolver
                        .as_mut()
                        .expect("dense SCF eigensolver must be prepared for the dense SCF path");
                    if let Some(iu) = range_i_iu {
                        let accepted_limit = if eigensolver_algorithm == ScfEigensolver::Sygvd
                            && temperature > 0.0
                            && !unrestricted_solver
                        {
                            let debug_range_i =
                                diagnostic_env_var_os!("TB_DEBUG_RANGE_I_SCF").is_some();
                            let mut select_limit = |eigenvalues: &[f64], initial_limit: usize| {
                                let selected = fermi_tail_selected_count(
                                    nocc_target,
                                    temperature,
                                    eigenvalues,
                                    initial_limit,
                                    OCC_TAIL_CUTOFF,
                                );
                                if debug_range_i && selected != initial_limit {
                                    let boundary_occ = fermi_occupation_at_slice(
                                        nocc_target,
                                        temperature,
                                        eigenvalues,
                                        initial_limit.saturating_sub(1),
                                    )
                                    .unwrap_or(f64::NAN);
                                    eprintln!(
                                        "DBG_RANGE_I_SCF iter={} spin={} iu={} boundary_occ={:.6e} selected_iu={}",
                                        iter + 1,
                                        ispin,
                                        initial_limit,
                                        boundary_occ,
                                        selected
                                    );
                                }
                                selected
                            };
                            let limit = eigensolver.solve_values_up_to_selected_prepared_in_place(
                                fock,
                                overlap,
                                emo,
                                iu,
                                &mut select_limit,
                            )?;
                            scale_half_exposed_unrestricted_solver_eigenvalues(
                                emo,
                                half_exposed_unrestricted_fock,
                            );
                            Some(limit.min(fock.ncols()).min(emo.len()))
                        } else {
                            let mut iu = iu;
                            let fock_backup_available = if temperature > 0.0 {
                                if range_i_fock_backups.len() <= ispin {
                                    range_i_fock_backups
                                        .resize_with(ispin + 1, || Array2::zeros((0, 0)));
                                }
                                if range_i_fock_backups[ispin].dim() != fock.dim() {
                                    range_i_fock_backups[ispin] = Array2::zeros(fock.dim());
                                }
                                range_i_fock_backups[ispin].assign(fock);
                                true
                            } else {
                                false
                            };
                            loop {
                                eigensolver
                                    .solve_values_up_to_prepared_in_place(fock, overlap, emo, iu)?;
                                scale_half_exposed_unrestricted_solver_eigenvalues(
                                    emo,
                                    half_exposed_unrestricted_fock,
                                );
                                if !range_i_boundary_active(
                                    nocc_target,
                                    temperature,
                                    emo,
                                    iu,
                                    overlap.nrows(),
                                ) {
                                    break Some(iu.min(fock.ncols()).min(emo.len()));
                                }

                                let next_iu = range_i_grow_iu(nocc_target, iu, overlap.nrows());
                                if diagnostic_env_var_os!("TB_DEBUG_RANGE_I_SCF").is_some() {
                                    let boundary_occ = range_i_boundary_focc(
                                        nocc_target,
                                        temperature,
                                        emo,
                                        iu,
                                        overlap.nrows(),
                                    )
                                    .unwrap_or(f64::NAN);
                                    eprintln!(
                                        "DBG_RANGE_I_SCF iter={} spin={} iu={} boundary_occ={:.6e} next_iu={}",
                                        iter + 1,
                                        ispin,
                                        iu,
                                        boundary_occ,
                                        next_iu
                                    );
                                }
                                if fock_backup_available {
                                    fock.assign(&range_i_fock_backups[ispin]);
                                }
                                if next_iu <= iu || next_iu >= fock.ncols() {
                                    eigensolver
                                        .solve_values_into_prepared_in_place(fock, overlap, emo)?;
                                    scale_half_exposed_unrestricted_solver_eigenvalues(
                                        emo,
                                        half_exposed_unrestricted_fock,
                                    );
                                    break None;
                                }
                                iu = next_iu;
                            }
                        };
                        if let Some(limit) = accepted_limit {
                            if let Some(slot) = range_i_limits.get_mut(ispin) {
                                *slot = Some(limit);
                            }
                            if let Some(slot) = range_i_last_limits.get_mut(ispin) {
                                *slot = Some(limit);
                            }
                        } else if let Some(slot) = range_i_last_limits.get_mut(ispin) {
                            *slot = Some(overlap.nrows());
                        }
                    } else {
                        eigensolver.solve_values_into_prepared_in_place(fock, overlap, emo)?;
                        scale_half_exposed_unrestricted_solver_eigenvalues(
                            emo,
                            half_exposed_unrestricted_fock,
                        );
                    }
                }
                debug_print_coeff_array_if_requested(iter + 1, ispin, fock);
                if let (Some(stats), Some(started)) = (timing.as_mut(), solver_started) {
                    stats.eigensolver_time += started.elapsed();
                    stats.solver_calls += 1;
                }
                if debug_projectors_requested {
                    reduced_debug_solutions.push(crate::lapack::take_last_sygvr_reduced_solution());
                }
            }
        }

        let occupation_started = timing.as_ref().map(|_| Instant::now());
        if orbital_update_applied {
            if let Some(occupations) = orbital_update_occupations.as_ref() {
                assign_orbital_update_occupations(&mut wfn, occupations)?;
            }
        } else if trah_diagonalization_suspended {
        } else if temperature == 0.0 && matches!(hamiltonian.method_kind(), CoreMethod::Gxtb) {
            crate::electronic::fermi_conserving::apply_target_aufbau_occupation(&mut wfn)?;
        } else if temperature > 0.0 {
            if matches!(hamiltonian.method_kind(), CoreMethod::Gxtb) {
                crate::electronic::fermi_conserving::apply_conserving_fermi_occupation(
                    &mut wfn,
                    temperature,
                )?;
            } else {
                apply_fermi_occupation(&mut wfn, temperature);
            }
        }
        for (ispin, limit) in range_i_limits.iter().enumerate() {
            if let Some(limit) = *limit {
                wfn.trim_occ_tail_from(ispin, limit);
            }
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), occupation_started) {
            stats.occupation_time += started.elapsed();
        }
        let mut current_gap = wavefunction_min_homo_lumo_gap(&wfn);
        mixer.set_gap(current_gap);
        previous_gap = current_gap;

        let density_started = timing.as_ref().map(|_| Instant::now());
        if resident_eigensolve_replaced {
            // The resident occupied-plus-low-virtual update already produced
            // the density consumed by this macrocycle.
        } else if orbital_update_applied && orbital_update_density_current {
            // The TRAH trial helper has already rebuilt the density from rotated orbitals.
        } else if trah_diagonalization_suspended {
            // Active TRAH owns this macrocycle; if no step was accepted, preserve the
            // pre-Fock wavefunction instead of falling back to a diagonalization update.
        } else if translation_block_density_current {
            // The translation-sector solver has already assembled the exact
            // density from the occupied sector projectors. Avoid a duplicate
            // global coefficient-times-coefficient transpose.
        } else if orbital_update_applied {
            wfn.update_density();
        } else if let Some(block_solver) = block_eigensolver.as_mut() {
            block_solver.update_wavefunction_density(&mut wfn)?;
        } else if !method_hooks.update_density(&mut wfn)? {
            wfn.update_density();
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), density_started) {
            stats.density_build_time += started.elapsed();
        }
        if let Some(cycle) = translation_block_cycle {
            let translation_solver = translation_block_solver
                .as_mut()
                .expect("translation-block cycle requires solver state");
            match cycle {
                TranslationBlockCycle::CanonicalSeed => {
                    translation_solver.finish_canonical_seed_cycle()
                }
                TranslationBlockCycle::Constrained => {}
                TranslationBlockCycle::CanonicalValidation => {
                    translation_solver.record_canonical_validation_cycle()
                }
            }
        }
        debug_print_wavefunction_arrays_if_requested(iter + 1, &wfn);
        debug_print_projectors_if_requested(iter + 1, &wfn, &reduced_debug_solutions);
        let mulliken_started = timing.as_ref().map(|_| Instant::now());
        wfn.refresh_mulliken_channels_from_integrals_precomputed(
            integral_bundle,
            sparse_kernel_cache,
            mulliken_projection_cache,
        );
        if let (Some(stats), Some(started)) = (timing.as_mut(), mulliken_started) {
            stats.mulliken_refresh_time += started.elapsed();
        }
        if symmetrize_blocks_enabled {
            if let Some(block_solver) = block_eigensolver.as_ref() {
                block_solver.symmetrize_equivalent_block_state(&mut wfn, basis, structure)?;
            }
        }

        let energy_generation =
            (!orbital_update_requested).then(|| DenseFockStateGeneration::new((iter + 1) as u64));

        if generation_pipeline_enabled && !orbital_update_requested {
            let prefetch_potential_started = timing.as_ref().map(|_| Instant::now());
            {
                let dcache_mut = dcache.as_deref_mut();
                let icache_mut = icache.as_deref_mut();
                update_scc_potential_for_fock_with_method_hooks(
                    hamiltonian,
                    &wfn,
                    structure,
                    basis,
                    coulomb,
                    shell_cache.as_deref_mut(),
                    generic_spin_polarization,
                    &mut *method_hooks,
                    cn,
                    third_order,
                    multipole,
                    interactions,
                    settings.include_stabilizers,
                    dispersion,
                    external_electric_field,
                    dcache_mut,
                    icache_mut,
                    &mut scratch,
                )?;
            }
            if let (Some(stats), Some(started)) = (timing.as_mut(), prefetch_potential_started) {
                stats.scc_potential_time += started.elapsed();
            }
            let nspin = wfn.nspin;
            let prefetched = {
                let ElectronicState {
                    density,
                    coeff,
                    qsh,
                    ..
                } = &mut *wfn;
                let charge_shell_charges = qsh.first().map(|charges| charges.view());
                method_hooks
                    .begin_fock_channels(
                        ScfExecutionFockInput {
                            structure,
                            basis,
                            h0: h0_matrix,
                            integrals: integral_bundle,
                            potential: &scratch.scc_potential,
                            density,
                            charge_shell_charges,
                            nspin,
                        },
                        &mut coeff[..nspin],
                        dense_fock.as_deref_mut(),
                    )?
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "g-xTB generation pipeline did not produce a prefetched Fock ticket"
                                .to_string(),
                        )
                    })?
            };
            prefetched_method_fock = Some(prefetched);
            if settle_generation_fock_for_energy {
                let settled = prefetched_method_fock
                    .take()
                    .expect("generation prefetch was just installed")
                    .settle_for_energy()?;
                let generation = energy_generation.ok_or_else(|| {
                    Error::InvalidInput(
                        "settled generation Fock is missing its exact state identity".to_string(),
                    )
                })?;
                let energy = settled.dense_exchange_energy.ok_or_else(|| {
                    Error::InvalidInput(
                        "settled generation Fock did not return dense-exchange energy".to_string(),
                    )
                })?;
                let response = settled.shell_potential_handoff.ok_or_else(|| {
                    Error::InvalidInput(
                        "settled generation Fock did not return its shell-response handoff"
                            .to_string(),
                    )
                })?;
                let contribution = dense_fock.as_deref_mut().ok_or_else(|| {
                    Error::InvalidInput(
                        "settled generation Fock requires the matching dense-exchange owner"
                            .to_string(),
                    )
                })?;
                if !contribution.accept_external_generation(generation, energy, response)? {
                    return Err(Error::InvalidInput(
                        "dense-exchange owner rejected the settled GPU generation".to_string(),
                    ));
                }
                prefetched_method_fock = Some(settled.pending);
            }
        }

        let effective_multipole = scratch.multipole.as_ref().or(multipole);
        let mut energy = timed_evaluate_wavefunction_scf_energy(
            iter + 1,
            &wfn,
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
            settings.include_stabilizers,
            temperature,
            dispersion,
            dcache.as_deref_mut(),
            icache.as_deref_mut(),
            &mut scratch.multipole_input,
            effective_multipole,
            external_electric_field,
            dense_fock_reborrow(&mut dense_fock),
            energy_generation,
            timing.as_mut(),
        )?;
        next_dense_fock_generation = energy_generation;

        let mut orbital_update_rejected = false;
        if orbital_update_applied {
            if let Some(diagnostics) = trah_step_diagnostics {
                let evaluation = evaluate_trah_trial_state(
                    iter + 1,
                    &mut wfn,
                    Some(energy),
                    hamiltonian,
                    M::GFN2_MULTIPOLE_FALLBACK,
                    M::GXTB_FOCK_STORAGE,
                    structure,
                    basis,
                    h0_matrix,
                    overlap,
                    integral_bundle,
                    sparse_kernel_cache,
                    mulliken_projection_cache,
                    coulomb,
                    shell_cache.as_deref_mut(),
                    generic_spin_polarization,
                    &mut *method_hooks,
                    cn,
                    third_order,
                    effective_multipole,
                    multipole,
                    interactions,
                    settings.include_stabilizers,
                    temperature,
                    dispersion,
                    external_electric_field,
                    dcache.as_deref_mut(),
                    icache.as_deref_mut(),
                    &mut scratch.multipole_input,
                    &mut dense_fock,
                    timing.as_mut(),
                    settings.trah.min_gap,
                )?;
                energy = evaluation.energy;
                let trial_gradient = evaluation.post_step.gradient;
                orbital_gradient = trial_gradient;
                let acceptance_input = TrahStepAcceptanceInput {
                    previous_energy: diagnostics.previous_energy,
                    trial_energy: energy,
                    previous_gradient: diagnostics.previous_gradient,
                    trial_gradient,
                    predicted_reduction: diagnostics.predicted_reduction,
                    step_norm: diagnostics.step_norm,
                    trust_radius: diagnostics.trust_radius,
                    trust_radius_hit: diagnostics.trust_radius_hit,
                };
                let decision = trah_step_acceptance_for_density(
                    acceptance_input,
                    TrahDensityEnergyContext {
                        hamiltonian,
                        structure,
                        basis,
                        h0: h0_matrix,
                        overlap,
                        integrals: integral_bundle,
                        sparse_cache: sparse_kernel_cache,
                        projection_cache: mulliken_projection_cache,
                        method_hooks: &*method_hooks,
                        cn,
                        dispersion,
                        external_electric_field,
                        include_stabilizers: settings.include_stabilizers,
                        unsupported_extra_owners: coulomb.is_some()
                            || generic_spin_polarization.is_some()
                            || third_order.is_some()
                            || effective_multipole.is_some()
                            || multipole.is_some()
                            || interactions.is_some(),
                        dense_fock: dense_fock_reborrow(&mut dense_fock),
                    },
                    orbital_update_rollback_wfn.as_ref(),
                    &wfn,
                    orbital_fock_snapshot.as_deref(),
                    &evaluation.post_step.post_build.focks,
                );
                record_trah_step_monitor(&mut scf_info, iter + 1, 0, acceptance_input, decision);
                trah_phase.apply_acceptance(decision);
                if !decision.accept {
                    if let Some(rollback_wfn) = orbital_update_rollback_wfn.as_ref() {
                        let mut retry_accepted = false;
                        if let (Some(problem), Some(reference), Some(focks)) = (
                            orbital_problem.as_ref(),
                            orbital_update_reference.as_ref(),
                            orbital_fock_snapshot.as_ref(),
                        ) {
                            let nspin = trace_nspin;
                            if rollback_wfn.coeff.len() != nspin || rollback_wfn.emo.len() != nspin
                            {
                                return Err(Error::InvalidInput(format!(
                                    "TRAH rollback channel mismatch: coefficients={}, energies={}, expected {nspin}",
                                    rollback_wfn.coeff.len(),
                                    rollback_wfn.emo.len()
                                )));
                            }
                            for attempt in 1..=TRAH_MAX_SAME_MACROCYCLE_RETRIES {
                                let trah_settings =
                                    trah_phase.settings_for_micro_solve(settings.trah);
                                let trah_controller = TrahOrbitalController::new(trah_settings);
                                if !trah_controller.enabled() {
                                    break;
                                }
                                let trah_multipole = multipole.or(scratch.multipole.as_ref());
                                let mut ao_response = ScfAoSigmaResponse::new_with_method_hooks(
                                    rollback_wfn,
                                    hamiltonian,
                                    M::GFN2_MULTIPOLE_FALLBACK,
                                    M::GXTB_FOCK_STORAGE,
                                    structure,
                                    basis,
                                    overlap,
                                    integral_bundle,
                                    sparse_kernel_cache,
                                    mulliken_projection_cache,
                                    coulomb,
                                    generic_spin_polarization,
                                    &*method_hooks,
                                    cn,
                                    third_order,
                                    trah_multipole,
                                    interactions,
                                    settings.include_stabilizers,
                                    dispersion,
                                    external_electric_field,
                                    dense_fock_reborrow(&mut dense_fock),
                                    temperature,
                                    timing.as_mut(),
                                )?;
                                let Some(retry_result) =
                                    trah_controller.solve(problem, Some(&mut ao_response))?
                                else {
                                    break;
                                };
                                let retry_step_norm = vector_norm(retry_result.step.view());
                                let retry_diagnostics = TrahStepDiagnostics {
                                    previous_energy: diagnostics.previous_energy,
                                    previous_gradient: problem.gradient_norm(),
                                    predicted_reduction: retry_result.predicted_reduction,
                                    step_norm: retry_step_norm,
                                    trust_radius: trah_phase.trust_radius(),
                                    trust_radius_hit: retry_result.trust_radius_hit,
                                };
                                if !orbital_step_is_acceptable(
                                    problem,
                                    retry_result.step.view(),
                                    trah_phase.trust_radius(),
                                ) {
                                    let retry_input = TrahStepAcceptanceInput {
                                        previous_energy: retry_diagnostics.previous_energy,
                                        trial_energy: f64::INFINITY,
                                        previous_gradient: retry_diagnostics.previous_gradient,
                                        trial_gradient: f64::INFINITY,
                                        predicted_reduction: retry_diagnostics.predicted_reduction,
                                        step_norm: retry_diagnostics.step_norm,
                                        trust_radius: retry_diagnostics.trust_radius,
                                        trust_radius_hit: retry_diagnostics.trust_radius_hit,
                                    };
                                    let retry_decision = trah_step_acceptance(retry_input);
                                    record_trah_step_monitor(
                                        &mut scf_info,
                                        iter + 1,
                                        attempt,
                                        retry_input,
                                        retry_decision,
                                    );
                                    trah_phase.apply_acceptance(retry_decision);
                                    continue;
                                }

                                let mut trial_wfn = trah_trial_wavefunction_from_step(
                                    rollback_wfn,
                                    reference,
                                    focks,
                                    problem,
                                    retry_result.step.view(),
                                    nspin,
                                    settings.trah,
                                )?;
                                trial_wfn.refresh_mulliken_channels_from_integrals_precomputed(
                                    integral_bundle,
                                    sparse_kernel_cache,
                                    mulliken_projection_cache,
                                );
                                let effective_multipole = scratch.multipole.as_ref().or(multipole);
                                let retry_evaluation = evaluate_trah_trial_state(
                                    iter + 1,
                                    &mut trial_wfn,
                                    None,
                                    hamiltonian,
                                    M::GFN2_MULTIPOLE_FALLBACK,
                                    M::GXTB_FOCK_STORAGE,
                                    structure,
                                    basis,
                                    h0_matrix,
                                    overlap,
                                    integral_bundle,
                                    sparse_kernel_cache,
                                    mulliken_projection_cache,
                                    coulomb,
                                    shell_cache.as_deref_mut(),
                                    generic_spin_polarization,
                                    &mut *method_hooks,
                                    cn,
                                    third_order,
                                    effective_multipole,
                                    multipole,
                                    interactions,
                                    settings.include_stabilizers,
                                    temperature,
                                    dispersion,
                                    external_electric_field,
                                    dcache.as_deref_mut(),
                                    icache.as_deref_mut(),
                                    &mut scratch.multipole_input,
                                    &mut dense_fock,
                                    timing.as_mut(),
                                    settings.trah.min_gap,
                                )?;
                                let retry_gradient = retry_evaluation.post_step.gradient;
                                let retry_input = TrahStepAcceptanceInput {
                                    previous_energy: retry_diagnostics.previous_energy,
                                    trial_energy: retry_evaluation.energy,
                                    previous_gradient: retry_diagnostics.previous_gradient,
                                    trial_gradient: retry_gradient,
                                    predicted_reduction: retry_diagnostics.predicted_reduction,
                                    step_norm: retry_diagnostics.step_norm,
                                    trust_radius: retry_diagnostics.trust_radius,
                                    trust_radius_hit: retry_diagnostics.trust_radius_hit,
                                };
                                let retry_decision = trah_step_acceptance_for_density(
                                    retry_input,
                                    TrahDensityEnergyContext {
                                        hamiltonian,
                                        structure,
                                        basis,
                                        h0: h0_matrix,
                                        overlap,
                                        integrals: integral_bundle,
                                        sparse_cache: sparse_kernel_cache,
                                        projection_cache: mulliken_projection_cache,
                                        method_hooks: &*method_hooks,
                                        cn,
                                        dispersion,
                                        external_electric_field,
                                        include_stabilizers: settings.include_stabilizers,
                                        unsupported_extra_owners: coulomb.is_some()
                                            || generic_spin_polarization.is_some()
                                            || third_order.is_some()
                                            || effective_multipole.is_some()
                                            || multipole.is_some()
                                            || interactions.is_some(),
                                        dense_fock: dense_fock_reborrow(&mut dense_fock),
                                    },
                                    Some(rollback_wfn),
                                    &trial_wfn,
                                    Some(focks),
                                    &retry_evaluation.post_step.post_build.focks,
                                );
                                record_trah_step_monitor(
                                    &mut scf_info,
                                    iter + 1,
                                    attempt,
                                    retry_input,
                                    retry_decision,
                                );
                                trah_phase.apply_acceptance(retry_decision);
                                if retry_decision.accept {
                                    *wfn = trial_wfn;
                                    energy = retry_evaluation.energy;
                                    orbital_gradient = retry_gradient;
                                    accepted_trah_step_norm = Some(retry_diagnostics.step_norm);
                                    current_gap = wavefunction_min_homo_lumo_gap(&wfn);
                                    mixer.set_gap(current_gap);
                                    previous_gap = current_gap;
                                    scratch.scc_potential =
                                        retry_evaluation.post_step.post_build.potential;
                                    retry_accepted = true;
                                    break;
                                }
                            }
                        }
                        if !retry_accepted {
                            *wfn = rollback_wfn.clone();
                            energy = diagnostics.previous_energy;
                            orbital_gradient = diagnostics.previous_gradient;
                            current_gap = wavefunction_min_homo_lumo_gap(&wfn);
                            mixer.set_gap(current_gap);
                            previous_gap = current_gap;
                            orbital_update_rejected = true;
                            kdiis_controller.reset();
                        }
                    }
                } else {
                    accepted_trah_step_norm = Some(diagnostics.step_norm);
                    scratch.scc_potential = evaluation.post_step.post_build.potential;
                }
            } else if !first_order_orbital_step_energy_is_acceptable(iter, energy_prev, energy) {
                if let Some(rollback_wfn) = orbital_update_rollback_wfn.as_ref() {
                    *wfn = rollback_wfn.clone();
                    energy = energy_prev;
                    current_gap = wavefunction_min_homo_lumo_gap(&wfn);
                    mixer.set_gap(current_gap);
                    previous_gap = current_gap;
                    orbital_update_rejected = true;
                    kdiis_controller.reset();
                }
            }
        }

        let delta_e = (energy - energy_prev).abs();
        last_delta_e = delta_e;

        let label = format!("iter-{}-pre-mix", iter + 1);
        debug_print_atomic_multipoles_if_requested(
            &wfn,
            structure,
            &label,
            Some(iter + 1),
            "pre_mix",
        );

        if collect_macrocycle_traces {
            let output = mixed_state_vector_from_wfn(&wfn, basis, nat, mixer_info);
            let residual = trace_mixer_source_vector
                .as_ref()
                .filter(|source| source.len() == output.len())
                .map(|source| &output - source)
                .unwrap_or_else(|| Array1::<f64>::zeros(output.len()));
            trace_mixer_output_vector = Some(output);
            trace_mixer_residual_vector = Some(residual);
        }

        let mixer_diff_started = timing.as_ref().map(|_| Instant::now());
        let previous_delta_p_for_guard = previous_delta_p;
        let state_delta_p = if orbital_update_rejected {
            f64::INFINITY
        } else if !M::USE_GENERIC_STATE_MIXER {
            // Released g-xTB owns convergence through the full-Fock residual;
            // its solved density/charge state is handed directly to the next
            // cycle and never enters the generic SCC state mixer.
            0.0
        } else if trah_phase.suspend_mixer_extrapolation() {
            let error = orbital_update_rollback_wfn
                .as_ref()
                .map(|source| {
                    mixed_state_rmsd_between_wavefunctions(source, &wfn, basis, nat, mixer_info)
                })
                .unwrap_or(0.0);
            error
        } else {
            mixer_diff_from_wfn(&mut *mixer, &wfn, basis, nat, mixer_info);
            let error = mixer.get_error();
            error
        };
        let mut delta_p = if !M::USE_GENERIC_STATE_MIXER && !orbital_update_rejected {
            gxtb_fock_error_rmsd.ok_or_else(|| {
                Error::InvalidInput(
                    "missing released g-xTB full-Fock convergence residual".to_string(),
                )
            })?
        } else {
            state_delta_p
        };
        let input_delta_p = delta_p;
        let base_status = M::base_convergence_status(
            iter + 1,
            delta_e,
            delta_p,
            convergence_energy,
            convergence_density,
        );
        let energy_converged = matches!(
            base_status,
            ConvergenceStatus::FullyConverged | ConvergenceStatus::EnergyConverged
        );
        let density_converged = matches!(
            base_status,
            ConvergenceStatus::FullyConverged | ConvergenceStatus::DensityConverged
        );
        let trah_gradient_converged =
            trah_active && orbital_gradient < settings.trah.gradient_tolerance;
        let trah_zero_rotation_converged = trah_active
            && trah_diagonalization_suspended
            && !orbital_update_applied
            && !orbital_update_rejected
            && trah_gradient_converged;
        let trah_step_converged = trah_active
            && (accepted_trah_step_norm
                .map(|step_norm| step_norm < settings.trah.step_tolerance)
                .unwrap_or(false)
                || trah_zero_rotation_converged);
        let trah_scc_guard_converged = trah_active
            && trah_scc_guard_allows_convergence(
                density_converged,
                delta_p,
                previous_delta_p_for_guard,
                convergence_density,
            );
        let trah_orbital_state_converged =
            trah_gradient_converged && trah_step_converged && trah_scc_guard_converged;
        let mut status = scf_convergence_status(
            energy_converged,
            density_converged,
            trah_active,
            trah_orbital_state_converged,
        );
        let mut convergence_accepted = M::convergence_accepted(
            iter + 1,
            status,
            translation_block_cycle,
            &mut gxtb_convergence_latch,
            &mut translation_block_solver,
        );

        #[cfg(test)]
        if SUPPRESS_SCF_RETURN_FOR_TEST.with(|value| value.get()) {
            convergence_accepted = false;
        }
        let mut returned_state_fock_rmsd = None;
        // The released input-map residual proposes a return, but does not
        // certify the density just produced by diagonalizing the mixed Fock.
        // Generation-pipelined WebGPU SCF already settled the candidate state's
        // physical Fock on the device, so inspect that mapped ticket in place
        // without discarding the next-cycle prefetch if certification rejects.
        if convergence_accepted
            && M::GXTB_FOCK_STORAGE
            && (method_hooks.supports_returned_state_fock_check() || generation_pipeline_enabled)
            && !conflicting_scf_solver
            && !level_shift_projection_requested
            && !method_owns_dense_fock
            && !resident_orbital_updates
        {
            let check_started = Instant::now();
            let mut physical_focks = if generation_pipeline_enabled {
                let nspin = wfn.nspin.max(1);
                let mut channels =
                    vec![Array2::<f64>::zeros((overlap.nrows(), overlap.ncols())); nspin];
                let pending = prefetched_method_fock.as_mut().ok_or_else(|| {
                    Error::InvalidInput(
                        "generation-pipelined returned-state check is missing its prefetched Fock"
                            .into(),
                    )
                })?;
                let pending_owns_dense = pending.owns_dense_exchange();
                if !pending.peek_into(&mut channels)? {
                    return Err(Error::InvalidInput(
                        "generation-pipelined Fock ticket does not support returned-state inspection"
                            .into(),
                    ));
                }
                if !pending_owns_dense {
                    if let Some(contribution) = dense_fock.as_deref_mut() {
                        add_dense_fock_contribution_to_channels(
                            contribution,
                            structure,
                            basis,
                            overlap,
                            &wfn.density,
                            nspin,
                            wfn.qsh.first().map(|charges| charges.view()),
                            next_dense_fock_generation,
                            &mut channels,
                        )?;
                    }
                    for fock in &mut channels {
                        symmetrize_fock_storage(fock);
                    }
                }
                channels
            } else {
                let mut physical = build_raw_focks_for_wavefunction_with_method_hooks(
                    &wfn,
                    hamiltonian,
                    M::GFN2_MULTIPOLE_FALLBACK,
                    M::GXTB_FOCK_STORAGE,
                    structure,
                    basis,
                    h0_matrix,
                    overlap,
                    integral_bundle,
                    sparse_kernel_cache,
                    coulomb,
                    shell_cache.as_deref_mut(),
                    generic_spin_polarization,
                    &mut *method_hooks,
                    cn,
                    third_order,
                    multipole,
                    interactions,
                    settings.include_stabilizers,
                    dispersion,
                    external_electric_field,
                    dcache.as_deref_mut(),
                    icache.as_deref_mut(),
                )?;
                if let Some(contribution) = dense_fock.as_deref_mut() {
                    add_dense_fock_contribution_to_channels(
                        contribution,
                        structure,
                        basis,
                        overlap,
                        &wfn.density,
                        wfn.nspin.max(1),
                        wfn.qsh.first().map(|charges| charges.view()),
                        next_dense_fock_generation,
                        &mut physical.focks,
                    )?;
                }
                physical.focks
            };
            let physical_rms = fock_diis
                .as_ref()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "returned-state guard requires its retained mixed Fock".into(),
                    )
                })?
                .returned_state_error_rmsd(&physical_focks)?;
            returned_state_fock_rmsd = Some(physical_rms);
            let input_rms = delta_p;
            delta_p = physical_rms;
            let physical_density_converged = physical_rms < convergence_density;
            convergence_accepted &= physical_density_converged;
            if convergence_accepted
                && build_xmat
                && structure.periodic == mctc::io::PeriodicBoundary::None
            {
                if !energy_converged {
                    convergence_accepted = false;
                } else {
                    // A mixed-Fock iteration RMS is not the variational condition
                    // required by the analytical gradient. Use the occupied factor
                    // residual for integer-occupied states, otherwise FPS-SPF.
                    // g-xTB stores the physical operator in its upper triangle.
                    for fock in &mut physical_focks {
                        for row in 0..fock.nrows() {
                            for col in 0..row {
                                fock[[row, col]] = fock[[col, row]];
                            }
                        }
                    }
                    let integer_occupied = wfn.nspin == 1
                        && wfn.focc.len() == 2
                        && wfn.focc[0] == wfn.focc[1]
                        && wfn.focc[0].iter().any(|&a| a == 1.0)
                        && wfn.focc[0].iter().all(|&a| a == 0.0 || a == 1.0)
                        && wfn.focc[0]
                            .iter()
                            .zip(wfn.focc[0].iter().skip(1))
                            .all(|(a, b)| a >= b);
                    let physical_gradient = if integer_occupied {
                        let occupied = wfn.focc[0].iter().filter(|&&v| v == 1.0).count();
                        crate::scf::orbital_gradient::occupied_stationarity_max(
                            physical_focks[0].view(),
                            wfn.coeff[0].view(),
                            overlap.view(),
                            occupied,
                        )?
                    } else {
                        crate::scf::orbital_gradient::spin_orbital_gradient_stats(
                            &physical_focks,
                            &wfn.density,
                            overlap.view(),
                            wfn.nspin,
                        )?
                        .max_abs
                    };
                    let stationarity_limit = if method_hooks.uses_f32_fock_channels() {
                        1e-6_f64.max(3e-7 * (overlap.nrows() as f64).sqrt())
                    } else {
                        1e-6
                    };
                    convergence_accepted &= physical_gradient <= stationarity_limit;
                }
            }
            status =
                scf_convergence_status(energy_converged, physical_density_converged, false, false);
            if !generation_pipeline_enabled {
                if let Some(stats) = timing.as_mut() {
                    stats.fock_build_time += check_started.elapsed();
                    stats.fock_calls += 1;
                }
            }
            if diagnostic_env_var_os!("TB_DEBUG_SCF_CONV").is_some() {
                eprintln!("DBG_GXTB_RETURNED_STATE iter={} input_rms={input_rms:.16e} returned_rms={physical_rms:.16e} accepted={convergence_accepted} elapsed_seconds={:.6}",
                    iter + 1, check_started.elapsed().as_secs_f64());
            }
        }

        previous_delta_p = Some(input_delta_p);
        last_reported_delta_p = Some(delta_p);
        if M::USE_GENERIC_STATE_MIXER
            && !orbital_update_rejected
            && !trah_phase.suspend_mixer_extrapolation()
        {
            if let (Some(stats), Some(started)) = (timing.as_mut(), mixer_diff_started) {
                stats.mixer_diff_time += started.elapsed();
            }
        }
        if diagnostic_env_var_os!("TB_DEBUG_SCF_CONV").is_some() {
            eprintln!(
                "DBG_SCF_CONV iter={} energy={:.16e} delta_e={:.16e} delta_p={:.16e} diis_coefficients={:?}",
                iter + 1,
                energy,
                delta_e,
                delta_p,
                trace_diis_coefficients.as_ref(),
            );
        }
        if collect_macrocycle_traces {
            let macrocycle_trace = ScfMacrocycleTrace {
                iteration: iter + 1,
                source_density: trace_source_density.unwrap_or_default(),
                source_atomic_charges: trace_source_atomic_charges.unwrap_or_default(),
                source_shell_charges: trace_source_shell_charges.unwrap_or_default(),
                source_dipoles: trace_source_dipoles.unwrap_or_default(),
                source_quadrupoles_fortran: trace_source_quadrupoles_fortran.unwrap_or_default(),
                mixer_source_vector: trace_mixer_source_vector.unwrap_or_default(),
                mixer_output_vector: trace_mixer_output_vector.unwrap_or_default(),
                mixer_residual_vector: trace_mixer_residual_vector.unwrap_or_default(),
                raw_fock: trace_raw_fock.unwrap_or_default(),
                raw_h1_delta_fock: trace_raw_h1_delta_fock.unwrap_or_default(),
                diis_fock: trace_diis_fock.unwrap_or_default(),
                solved_fock: trace_solved_fock.unwrap_or_default(),
                density: wfn.density.iter().take(wfn.nspin.max(1)).cloned().collect(),
                atomic_charges: wfn.qat.iter().take(wfn.nspin.max(1)).cloned().collect(),
                shell_charges: wfn.qsh.iter().take(wfn.nspin.max(1)).cloned().collect(),
                orbital_energies: wfn.emo.iter().take(wfn.nspin.max(1)).cloned().collect(),
                occupations: wfn.focc.iter().take(wfn.nspin.max(1)).cloned().collect(),
                energy,
                delta_energy: delta_e,
                density_rmsd: delta_p,
                input_fock_rmsd: gxtb_fock_error_rmsd,
                returned_state_fock_rmsd,
                homo_lumo_gap: current_gap,
                diis_applied: trace_diis_applied,
                diis_coefficients_accepted: trace_diis_coefficients_accepted,
                diis_coeff_abs_sum: trace_diis_coefficients
                    .as_ref()
                    .map(|coefficients| coefficients.iter().map(|value| value.abs()).sum()),
                diis_coefficients: trace_diis_coefficients,
                level_shift: effective_level_shift,
            };
            if scf_env_flag("TB_SCF_TRACE_MACROCYCLE_MATRICES_JSONL") {
                print_macrocycle_matrix_jsonl(&macrocycle_trace);
            }
            scf_info.record_macrocycle_trace(macrocycle_trace);
        }
        let label = format!("iter-{}-post-mix", iter + 1);
        debug_print_atomic_multipoles_if_requested(
            &wfn,
            structure,
            &label,
            Some(iter + 1),
            "post_mix",
        );

        if let Some(callback) = settings.progress_callback.as_ref() {
            callback.emit(ScfProgress {
                iteration: iter + 1,
                max_iterations: max_iter,
                electronic_temperature: temperature,
                energy,
                delta_e,
                density_rmsd: delta_p,
                orbital_gradient,
                status,
            });
        }
        if collect_info {
            let dipole_started = timing.as_ref().map(|_| Instant::now());
            let dipole = compute_wavefunction_dipole(&wfn, integral_bundle);
            if let (Some(stats), Some(started)) = (timing.as_mut(), dipole_started) {
                stats.dipole_diagnostics_time += started.elapsed();
            }
            scf_info.record_iteration(
                iter + 1,
                energy,
                delta_e,
                delta_p,
                orbital_gradient,
                &wfn,
                Some(dipole),
            );
        }

        if let (Some(stats), Some(started)) = (timing.as_mut(), iter_started) {
            stats.scf_loop_time += started.elapsed();
        }

        energy_prev = energy;

        if convergence_accepted {
            let range_i_terminal_partial = range_i_last_limits
                .iter()
                .take(wfn.nspin.max(1))
                .any(|limit| limit.is_some_and(|limit| limit < overlap.nrows()));
            if range_i_terminal_partial {
                let solver_started = timing.as_ref().map(|_| Instant::now());
                let nspin = wfn.nspin.max(1);
                let mut terminal_focks = if let Some(pending) = prefetched_method_fock.take() {
                    let pending_owns_dense = pending.owns_dense_exchange();
                    let mut focks =
                        vec![Array2::<f64>::zeros((overlap.nrows(), overlap.ncols())); nspin];
                    pending.finish_into(&mut focks[..nspin])?;
                    if !pending_owns_dense {
                        if let Some(contribution) = dense_fock.as_deref_mut() {
                            add_dense_fock_contribution_to_channels(
                                contribution,
                                structure,
                                basis,
                                overlap,
                                &wfn.density,
                                nspin,
                                wfn.qsh.first().map(|charges| charges.view()),
                                None,
                                &mut focks[..nspin],
                            )?;
                        }
                        for fock in &mut focks {
                            symmetrize_fock_storage(fock);
                        }
                    }
                    focks
                } else {
                    let mut terminal = build_raw_focks_for_wavefunction_with_method_hooks(
                        &wfn,
                        hamiltonian,
                        M::GFN2_MULTIPOLE_FALLBACK,
                        M::GXTB_FOCK_STORAGE,
                        structure,
                        basis,
                        h0_matrix,
                        overlap,
                        integral_bundle,
                        sparse_kernel_cache,
                        coulomb,
                        shell_cache.as_deref_mut(),
                        generic_spin_polarization,
                        &mut *method_hooks,
                        cn,
                        third_order,
                        multipole,
                        interactions,
                        settings.include_stabilizers,
                        dispersion,
                        external_electric_field,
                        dcache.as_deref_mut(),
                        icache.as_deref_mut(),
                    )?;
                    if terminal.focks.len() != nspin {
                        return Err(Error::InvalidInput(format!(
                            "Range-I terminal Fock channel mismatch: got {}, expected {nspin}",
                            terminal.focks.len()
                        )));
                    }
                    if let Some(contribution) = dense_fock.as_deref_mut() {
                        add_dense_fock_contribution_to_channels(
                            contribution,
                            structure,
                            basis,
                            overlap,
                            &wfn.density,
                            nspin,
                            wfn.qsh.first().map(|charges| charges.view()),
                            None,
                            &mut terminal.focks[..nspin],
                        )?;
                    }
                    terminal.focks
                };
                let eigensolver = eigensolver.as_mut().ok_or_else(|| {
                    Error::InvalidInput(
                        "Range-I terminal canonicalization requires the prepared dense eigensolver"
                            .to_string(),
                    )
                })?;
                let half_exposed_unrestricted_fock =
                    wfn.nspin == 2 && M::HALF_EXPOSED_UNRESTRICTED_FOCK;
                for ispin in 0..nspin {
                    let energies = wfn.emo.get_mut(ispin).ok_or_else(|| {
                        Error::InvalidInput(
                            "Range-I terminal canonicalization is missing an orbital-energy channel"
                                .to_string(),
                        )
                    })?;
                    eigensolver.solve_values_into_prepared_in_place(
                        &mut terminal_focks[ispin],
                        overlap,
                        energies,
                    )?;
                    scale_half_exposed_unrestricted_solver_eigenvalues(
                        energies,
                        half_exposed_unrestricted_fock,
                    );
                    let coefficients = wfn.coeff.get_mut(ispin).ok_or_else(|| {
                        Error::InvalidInput(
                            "Range-I terminal canonicalization is missing a coefficient channel"
                                .to_string(),
                        )
                    })?;
                    std::mem::swap(coefficients, &mut terminal_focks[ispin]);
                    debug_print_coeff_array_if_requested(iter + 1, ispin, coefficients);
                }
                if let (Some(stats), Some(started)) = (timing.as_mut(), solver_started) {
                    stats.eigensolver_time += started.elapsed();
                    stats.solver_calls += nspin;
                }
            } else if let Some(pending) = prefetched_method_fock.take() {
                pending.finish_discard()?;
            }
            if method_hooks.restore_resident_final_fock(&mut wfn)? {
                let solver_started = timing.as_ref().map(|_| Instant::now());
                let eigensolver = eigensolver.as_mut().ok_or_else(|| {
                    Error::InvalidInput(
                        "resident final canonicalization requires the prepared dense eigensolver"
                            .to_string(),
                    )
                })?;
                let wfn_ref: &mut ElectronicState = &mut wfn;
                let ElectronicState {
                    coeff: coefficient_channels,
                    emo: energy_channels,
                    ..
                } = wfn_ref;
                let fock = coefficient_channels.get_mut(0).ok_or_else(|| {
                    Error::InvalidInput(
                        "resident final canonicalization is missing its Fock channel".to_string(),
                    )
                })?;
                let energies = energy_channels.get_mut(0).ok_or_else(|| {
                    Error::InvalidInput(
                        "resident final canonicalization is missing its orbital-energy channel"
                            .to_string(),
                    )
                })?;
                eigensolver.solve_values_into_prepared_in_place(fock, overlap, energies)?;
                if let (Some(stats), Some(started)) = (timing.as_mut(), solver_started) {
                    stats.eigensolver_time += started.elapsed();
                    stats.solver_calls += 1;
                }
                debug_print_coeff_array_if_requested(iter + 1, 0, fock);
            }
            if let Some(solver) = translation_block_solver.as_ref() {
                solver.emit_summary(true);
            }
            debug_print_atomic_multipoles_if_requested(&wfn, structure, "converged", None, "final");
            if collect_info {
                let dipole_started = timing.as_ref().map(|_| Instant::now());
                let final_dipole = compute_wavefunction_dipole(&wfn, integral_bundle);
                if let (Some(stats), Some(started)) = (timing.as_mut(), dipole_started) {
                    stats.dipole_diagnostics_time += started.elapsed();
                }
                scf_info.finalize(energy, &wfn, Some(final_dipole));
            }
            if let Some(contribution) = dense_fock.as_deref_mut() {
                contribution.clear_transient_cache();
            }

            drop(eigensolver);
            drop(mixer);
            drop(range_i_fock_backups);
            let mut wfn_final = wfn.into_inner();
            if method_hooks.requires_final_host_potential_rebuild() {
                method_hooks.enable_host_potential_rebuild();
                update_scc_potential_for_fock_with_method_hooks(
                    hamiltonian,
                    &wfn_final,
                    structure,
                    basis,
                    coulomb,
                    shell_cache.as_deref_mut(),
                    generic_spin_polarization,
                    &mut *method_hooks,
                    cn,
                    third_order,
                    multipole,
                    interactions,
                    settings.include_stabilizers,
                    dispersion,
                    external_electric_field,
                    dcache.as_deref_mut(),
                    icache.as_deref_mut(),
                    &mut scratch,
                )?;
            }
            let crate::scf::runtime::ScfScratch {
                scc_potential: final_potential,
                ..
            } = scratch;
            if build_xmat {
                if let Some(block_solver) = block_eigensolver.as_mut() {
                    block_solver.update_wavefunction_energy_weighted_density(&mut wfn_final)?;
                } else if !method_hooks.update_energy_weighted_density(&mut wfn_final)? {
                    wfn_final.update_energy_weighted_density();
                }
            } else {
                wfn_final.clear_energy_weighted_density();
            }
            if let Some(subspace_solver) = subspace_eigensolver.as_ref() {
                if diagnostic_env_var_os!("TB_DEBUG_SCF_SUBSPACE").is_some() {
                    let stats = subspace_solver.stats();
                    eprintln!(
                        "DBG_SCF_SUBSPACE_SUMMARY attempts={} accepted={} rejected={} forced_full={} davidson_attempts={} davidson_accepted={} davidson_corrections={} lobpcg_prev_used={} lobpcg_prev_kept={} lobpcg_cycles={} lobpcg_inner_accepted={} occupation_rejected={} density_rejected={}",
                        stats.attempts,
                        stats.accepted,
                        stats.rejected,
                        stats.forced_full,
                        stats.davidson_attempts,
                        stats.davidson_accepted,
                        stats.davidson_corrections,
                        stats.lobpcg_prev_used,
                        stats.lobpcg_prev_kept,
                        stats.lobpcg_cycles,
                        stats.lobpcg_inner_accepted,
                        stats.occupation_rejected,
                        stats.density_rejected
                    );
                }
            }
            if let Some(stats) = timing.as_ref() {
                stats.emit(iter + 1, wfn_final.nspin.max(1));
            }

            return Ok(ScfResult {
                status,
                iterations: iter + 1,
                energy,
                classical_energy: None,
                total_energy: None,
                wavefunction: wfn_final,
                final_potential,
                delta_e,
                delta_p,
                info: scf_info,
            });
        }
    }
    if let Some(pending) = prefetched_method_fock.take() {
        pending.finish_discard()?;
    }

    if let Some(solver) = translation_block_solver.as_ref() {
        solver.emit_summary(false);
    }
    debug_print_atomic_multipoles_if_requested(&wfn, structure, "max-iter", None, "final");
    if collect_info {
        let dipole_started = timing.as_ref().map(|_| Instant::now());
        let final_dipole = compute_wavefunction_dipole(&wfn, integral_bundle);
        if let (Some(stats), Some(started)) = (timing.as_mut(), dipole_started) {
            stats.dipole_diagnostics_time += started.elapsed();
        }
        scf_info.finalize(energy_prev, &wfn, Some(final_dipole));
        // Retain final observables without labeling an exhausted run converged.
        scf_info.converged = false;
    }
    if let Some(contribution) = dense_fock.as_deref_mut() {
        contribution.clear_transient_cache();
    }

    drop(eigensolver);
    drop(mixer);
    drop(range_i_fock_backups);
    let mut wfn_final = wfn.into_inner();
    if method_hooks.requires_final_host_potential_rebuild() {
        method_hooks.enable_host_potential_rebuild();
        update_scc_potential_for_fock_with_method_hooks(
            hamiltonian,
            &wfn_final,
            structure,
            basis,
            coulomb,
            shell_cache.as_deref_mut(),
            generic_spin_polarization,
            &mut *method_hooks,
            cn,
            third_order,
            multipole,
            interactions,
            settings.include_stabilizers,
            dispersion,
            external_electric_field,
            dcache.as_deref_mut(),
            icache.as_deref_mut(),
            &mut scratch,
        )?;
    }
    let crate::scf::runtime::ScfScratch {
        scc_potential: final_potential,
        ..
    } = scratch;
    if build_xmat {
        if let Some(block_solver) = block_eigensolver.as_mut() {
            block_solver.update_wavefunction_energy_weighted_density(&mut wfn_final)?;
        } else if !method_hooks.update_energy_weighted_density(&mut wfn_final)? {
            wfn_final.update_energy_weighted_density();
        }
    } else {
        wfn_final.clear_energy_weighted_density();
    }
    if let Some(subspace_solver) = subspace_eigensolver.as_ref() {
        if diagnostic_env_var_os!("TB_DEBUG_SCF_SUBSPACE").is_some() {
            let stats = subspace_solver.stats();
            eprintln!(
                "DBG_SCF_SUBSPACE_SUMMARY attempts={} accepted={} rejected={} forced_full={} davidson_attempts={} davidson_accepted={} davidson_corrections={} lobpcg_prev_used={} lobpcg_prev_kept={} lobpcg_cycles={} lobpcg_inner_accepted={} occupation_rejected={} density_rejected={}",
                stats.attempts,
                stats.accepted,
                stats.rejected,
                stats.forced_full,
                stats.davidson_attempts,
                stats.davidson_accepted,
                stats.davidson_corrections,
                stats.lobpcg_prev_used,
                stats.lobpcg_prev_kept,
                stats.lobpcg_cycles,
                stats.lobpcg_inner_accepted,
                stats.occupation_rejected,
                stats.density_rejected
            );
        }
    }
    if let Some(stats) = timing.as_ref() {
        stats.emit(max_iter, wfn_final.nspin.max(1));
    }

    Ok(ScfResult {
        status: ConvergenceStatus::MaxIterationsReached,
        iterations: max_iter,
        energy: energy_prev,
        classical_energy: None,
        total_energy: None,
        wavefunction: wfn_final,
        final_potential,
        delta_e: last_delta_e,
        delta_p: last_reported_delta_p.unwrap_or(f64::INFINITY),
        info: scf_info,
    })
}

pub(crate) fn run_prepared_coulomb_scf(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    coulomb: Option<&EffectiveCoulomb>,
    spin_polarization: Option<&SpinPolarization>,
    settings: &mut ScfSettings,
    prepared: &mut PreparedSinglepointScfState,
    interactions: Option<&InteractionList>,
    dispersion: Option<&D4Dispersion>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    let view = prepared.runtime_view_mut()?;
    match view.method {
        PreparedMethodScfRuntimeMut::Gfn2(runtime) => {
            let mut method_hooks = NoScfMethodHooks;
            scf_iterate_with_method_hooks(
                structure,
                basis,
                hamiltonian,
                coulomb,
                spin_polarization,
                settings,
                Some(&mut runtime.shell_cache),
                view.cn,
                view.shell_selfenergy,
                Some(&runtime.multipole),
                Some(&runtime.third_order),
                view.geometry,
                &mut method_hooks,
                None,
                interactions,
                dispersion,
                dcache,
                icache,
            )
        }
        PreparedMethodScfRuntimeMut::Gxtb(runtime) => {
            if runtime.webgpu_policy.uses_resident_scf() {
                resident_gpu::validate_resident_scf_eligibility(
                    resident_gpu::ResidentScfEligibilityInput::from_runtime(
                        structure,
                        basis.nao(),
                        reference_electron_count(hamiltonian, basis, structure),
                        spin_polarization.is_some(),
                        settings,
                        coulomb.is_some(),
                        interactions.is_some(),
                        dispersion.is_some(),
                        runtime.dense_fock.is_some(),
                        #[cfg(feature = "webgpu")]
                        runtime.webgpu.is_some(),
                        #[cfg(not(feature = "webgpu"))]
                        false,
                    ),
                )?;
                #[cfg(feature = "webgpu")]
                return resident_gpu::run_gxtb_resident_scf(resident_gpu::ResidentScfRunInput {
                    structure,
                    basis,
                    hamiltonian,
                    coulomb,
                    spin_polarization,
                    settings,
                    coordination_numbers: view.cn,
                    geometry: view.geometry,
                    runtime,
                    interactions,
                    dispersion,
                    dcache,
                    icache,
                });
                #[cfg(not(feature = "webgpu"))]
                return Err(Error::InvalidInput(
                    "required resident g-xTB WebGPU SCF is unavailable on this build or target"
                        .to_string(),
                ));
            }

            let GxtbSinglepointScfRuntime {
                aes,
                shell_tb_runtime,
                spin_polarization: gxtb_spin,
                dispersion: prepared_dispersion,
                dispersion_cache,
                pre_scf_components,
                model,
                model_cache,
                dense_fock,
                webgpu_policy,
                #[cfg(feature = "webgpu")]
                webgpu,
                ..
            } = runtime;
            let prepared_dispersion = prepared_dispersion.as_ref();
            let (dispersion, dcache) = match dispersion {
                Some(dispersion) => (Some(dispersion), dcache),
                None => (prepared_dispersion, dcache.or(dispersion_cache.as_mut())),
            };
            // Every policy reaching this point uses the generic method-hook
            // adapter. The resident policy returned through its dedicated
            // executor boundary above.
            let mut method_hooks = GxtbScfHooks::new(
                aes,
                shell_tb_runtime,
                gxtb_spin,
                pre_scf_components.as_deref(),
                model,
                model_cache,
                *webgpu_policy,
                #[cfg(feature = "webgpu")]
                webgpu.as_mut(),
            );
            let dense_fock = dense_fock
                .as_deref_mut()
                .map(|contribution| contribution as &mut dyn DenseFockContribution);
            scf_iterate_with_method_hooks(
                structure,
                basis,
                hamiltonian,
                coulomb,
                spin_polarization,
                settings,
                None,
                view.cn,
                view.shell_selfenergy,
                None,
                None,
                view.geometry,
                &mut method_hooks,
                dense_fock,
                interactions,
                dispersion,
                dcache,
                icache,
            )
        }
    }
}

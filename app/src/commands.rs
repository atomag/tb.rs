use super::*;

pub(super) fn run() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Run {
            input,
            method,
            charge,
            unpaired,
            spin_pol,
            guess,
            iterations,
            accuracy,
            etemp,
            temperature_anneal,
            mix_damp,
            mixer,
            mix_mem,
            mix_min,
            mix_max,
            solver,
            scf_symmetrize_blocks,
            grad,
            restart,
            wfn,
            density,
            cube,
            molden,
            spin_density_cube,
            orbital_cubes,
            cube_spacing,
            cube_padding,
            json,
            silent,
        } => {
            let orbital_cubes = orbital_cubes
                .iter()
                .map(|spec| parse_orbital_cube_spec(spec))
                .collect::<Result<Vec<_>>>()?;
            let restart_output = restart.as_ref().filter(|_| wfn.is_none());
            let wavefunction_output = wfn
                .as_ref()
                .map(|path| ("wfn", path.as_path()))
                .or_else(|| restart_output.map(|path| ("restart", path.as_path())));
            let mut output_paths = Vec::new();
            output_paths.extend(wavefunction_output);
            output_paths.extend(density.as_deref().map(|path| ("density", path)));
            output_paths.extend(cube.as_deref().map(|path| ("cube", path)));
            output_paths.extend(molden.as_deref().map(|path| ("molden", path)));
            output_paths.extend(
                spin_density_cube
                    .as_deref()
                    .map(|path| ("spin-density-cube", path)),
            );
            output_paths.extend(
                orbital_cubes
                    .iter()
                    .map(|request| ("orbital-cube", request.path.as_path())),
            );
            output_paths.extend(grad.as_deref().map(|path| ("grad", path)));
            output_paths.extend(json.as_deref().map(|path| ("json", path)));
            validate_output_path_collisions(output_paths).map_err(|err| anyhow!("{err}"))?;

            let has_cube_output =
                cube.is_some() || spin_density_cube.is_some() || !orbital_cubes.is_empty();
            let cube_grid_settings = has_cube_output
                .then(|| CubeGridSettings::new(cube_spacing, cube_padding))
                .transpose()
                .map_err(|err| anyhow!("{err}"))?
                .unwrap_or_default();
            let export_wavefunction = wavefunction_output.is_some()
                || density.is_some()
                || molden.is_some()
                || has_cube_output;
            let shared_features_requested =
                export_wavefunction || etemp.is_some() || temperature_anneal.is_some();

            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            let mut structure = input_structure.structure;
            apply_electronic_state(&mut structure, charge, unpaired);
            let derivative_capability =
                GxtbDerivativeCapability::for_nuclear_derivatives(grad.is_some());
            let calculator = build_calculator(
                method,
                &structure,
                spin_pol,
                &u_input,
                derivative_capability,
            )?;
            if shared_features_requested {
                let xtb_calculator = calculator.as_xtb().ok_or_else(|| {
                    anyhow!(
                        "wavefunction, density, Molden, and cube outputs require an xTB calculator"
                    )
                })?;
                ensure_shared_xtb_method(xtb_calculator).map_err(|err| anyhow!("{err}"))?;
            }
            let mut settings = accuracy_settings(Accuracy::Normal);
            settings.initial_guess = Some(run_initial_guess(guess, restart.as_ref())?);
            settings.eigensolver = map_solver(solver);
            settings.mixer_damping = mix_damp;
            apply_scf_opts(&mut settings, iterations, accuracy);
            if let Some(kt) = etemp {
                settings.electronic_temperature =
                    ElectronicTemperature::explicit(kt).map_err(|err| anyhow!("{err}"))?;
            }
            let target_temperature = calculator
                .as_xtb()
                .map(|calculator| settings.electronic_temperature.resolve(calculator))
                .transpose()
                .map_err(|err| anyhow!("{err}"))?
                .unwrap_or(0.0);
            settings.temperature_anneal = ScfTemperatureAnneal::from_optional_spec(
                temperature_anneal.as_deref(),
                target_temperature,
            )
            .map_err(|err| anyhow!("{err}"))?;
            apply_mixer_opts(&mut settings, mixer, mix_mem, mix_min, mix_max);
            settings.symmetrize_blocks = scf_symmetrize_blocks;
            validate_poscar_shell_localization_u_for_singlepoint(&u_input, &settings)?;
            let singlepoint = run_singlepoint_detailed(
                calculator.as_ref(),
                &structure,
                grad.is_some(),
                &settings,
                export_wavefunction,
            )?;
            let SinglepointRun {
                result,
                wavefunction,
                ..
            } = singlepoint;

            if export_wavefunction {
                let xtb_calculator = calculator
                    .as_xtb()
                    .expect("shared xTB output method was validated before execution");
                let wavefunction = wavefunction.as_ref().ok_or_else(|| {
                    anyhow!("shared xTB artifact output requires a final wavefunction")
                })?;
                let mut cubes = Vec::new();
                cubes.extend(cube.as_ref().map(|path| CubeArtifactRequest {
                    path: path.clone(),
                    kind: CubeArtifactKind::TotalDensity,
                }));
                cubes.extend(spin_density_cube.as_ref().map(|path| CubeArtifactRequest {
                    path: path.clone(),
                    kind: CubeArtifactKind::SpinDensity,
                }));
                for request in &orbital_cubes {
                    cubes.push(CubeArtifactRequest {
                        path: request.path.clone(),
                        kind: CubeArtifactKind::Orbital {
                            spin: request.spin,
                            orbital: request.selector.resolve(wavefunction, request.spin)?,
                        },
                    });
                }
                XtbArtifactRequest {
                    wavefunction: wavefunction_output.map(|(_, path)| path.to_path_buf()),
                    density_archive: density.clone(),
                    molden: molden.clone(),
                    cubes,
                    cube_grid: cube_grid_settings,
                }
                .write(xtb_calculator, &structure, wavefunction)
                .map_err(|err| anyhow!("failed to write shared xTB artifacts: {err}"))?;
            }

            if let Some(path) = grad.as_ref() {
                write_tagged(path, &result)?;
            }
            #[cfg(feature = "json-output")]
            if let Some(path) = json.as_ref() {
                write_json(path, &result)?;
            }
            #[cfg(not(feature = "json-output"))]
            let _ = json;
            if !silent {
                print_result_summary(&result, grad.is_some());
            }
        }

        Commands::Energy {
            input,
            method,
            charge,
            unpaired,
            spin_pol,
            accuracy,
            guess,
            output,
        } => {
            println!("Running single-point energy calculation...");
            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            let mut structure = input_structure.structure;
            apply_electronic_state(&mut structure, charge, unpaired);
            let mut settings = accuracy_settings(accuracy);
            settings.initial_guess = Some(map_initial_guess(guess));
            validate_poscar_shell_localization_u_for_singlepoint(&u_input, &settings)?;
            let calculator = build_calculator(
                method,
                &structure,
                spin_pol,
                &u_input,
                GxtbDerivativeCapability::EnergyOnly,
            )?;
            let result = run_singlepoint(calculator.as_ref(), &structure, false, &settings)?;
            print_result_summary(&result, false);
            if let Some(out) = output {
                write_energy_output(&out, &result)?;
            }
        }

        Commands::Optimize {
            input,
            method,
            charge,
            unpaired,
            spin_pol,
            accuracy,
            guess,
            max_cycles,
            tolerance,
            fixed_cell,
            output,
        } => {
            println!("Running geometry optimization...");
            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            validate_poscar_shell_localization_u_for_gradient_workflow(&u_input, "optimize")?;
            let mut structure = input_structure.structure;
            apply_electronic_state(&mut structure, charge, unpaired);
            let calculator = build_calculator(
                method,
                &structure,
                spin_pol,
                &u_input,
                GxtbDerivativeCapability::NuclearDerivatives,
            )?;
            let mut optimization = OptimizationSettings {
                max_cycles,
                optimize_cell: structure.periodic != PeriodicBoundary::None && !fixed_cell,
                force_rms_tolerance: tolerance,
                force_max_tolerance: 2.0 * tolerance,
                cell_rms_tolerance: tolerance,
                cell_max_tolerance: 2.0 * tolerance,
                accuracy: accuracy_settings(accuracy),
                ..OptimizationSettings::default()
            };
            optimization.accuracy.initial_guess = Some(map_initial_guess(guess));
            let xtb_calculator = calculator
                .as_xtb()
                .ok_or_else(|| anyhow!("optimization requires an xTB calculator"))?;
            let result = xtb_optimize(xtb_calculator, &mut structure, &optimization)
                .map_err(|err| anyhow!(err))?;
            println!(
                "Optimization finished: converged={} cycles={} force_rms={:.6e} cell_rms={:.6e}",
                result.converged,
                result.cycles,
                result.metrics.force_rms,
                result.metrics.cell_gradient_rms
            );
            print_result_summary(&result.final_singlepoint, true);
            if structure.periodic != PeriodicBoundary::None {
                println!(
                    "Cell gradient norm: {:.6e} (Hartree/bohr)",
                    result.final_cell_gradient_norm
                );
            }
            if let Some(out) = output {
                write_structure(&out, &structure, None, CoordinateUnit::Angstrom)?;
            }
        }

        Commands::Frequencies {
            input,
            method,
            step_size,
            output,
        } => {
            println!("Running frequency calculation (finite-difference Hessian)...");
            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            validate_poscar_shell_localization_u_for_gradient_workflow(&u_input, "frequencies")?;
            let structure = input_structure.structure;
            if structure.periodic != PeriodicBoundary::None {
                return Err(anyhow!(
                    "frequency workflow is only implemented for non-periodic systems"
                ));
            }
            let calculator = build_calculator(
                method,
                &structure,
                false,
                &u_input,
                GxtbDerivativeCapability::NuclearDerivatives,
            )?;
            let hessian = finite_difference_hessian(calculator.as_ref(), &structure, step_size)?;
            print_hessian_summary(&hessian);
            if let Some(out) = output {
                dump_matrix_text(&out, &hessian)?;
            }
        }

        Commands::Property {
            input,
            method,
            charge,
            unpaired,
            spin_pol,
            kind,
            field,
            states,
            stda_param_vtb,
            stda_param_xtb,
            output,
        } => {
            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            if u_input.has_stabilizer_terms() {
                return Err(anyhow!(
                    "POSCAR {} terms are SCF bootstrap-only and are not supported by property workflows",
                    SHELL_LOCALIZATION_U_STABILIZER_KEY
                ));
            }
            let mut structure = input_structure.structure;
            apply_electronic_state(&mut structure, charge, unpaired);
            let calculator = build_calculator(
                method,
                &structure,
                spin_pol,
                &u_input,
                GxtbDerivativeCapability::EnergyOnly,
            )?;
            let request = property_request(method, kind, field, states)?;
            let result = match request {
                PropertyRequest::Excitations(request)
                    if request.method == ExcitationMethod::StdaGxtb =>
                {
                    reject_gxtb_stda_parameters(
                        stda_param_vtb.as_deref(),
                        stda_param_xtb.as_deref(),
                    )?;
                    let gxtb = calculator.as_xtb().ok_or_else(|| {
                        anyhow!("g-xTB excitation route lost its concrete calculator boundary")
                    })?;
                    let ground_state = gxtb
                        .single_point(&structure, None)
                        .map_err(|err| anyhow!("g-xTB ground-state single point failed: {err}"))?;
                    stda::compute_gxtb_spectrum(&structure, gxtb, &ground_state, request)
                }
                PropertyRequest::Excitations(request)
                    if request.method == ExcitationMethod::StdaXtb =>
                {
                    match custom_stda_parameters(
                        stda_param_vtb.as_deref(),
                        stda_param_xtb.as_deref(),
                    )? {
                        Some(parameters) => {
                            stda::compute_spectrum_with_parameters(&structure, request, &parameters)
                        }
                        None => stda::compute_spectrum(&structure, request),
                    }
                }
                request => {
                    reject_unused_stda_parameters(
                        stda_param_vtb.as_deref(),
                        stda_param_xtb.as_deref(),
                    )?;
                    calculator.compute_property(&structure, request)
                }
            }
            .map_err(|err| anyhow!("failed to compute property: {err}"))?;
            let text = format_property_result_text(&structure, &result)?;
            if let Some(path) = output {
                std::fs::write(&path, text).with_context(|| {
                    format!("failed to write property output {}", path.display())
                })?;
            } else {
                print!("{text}");
            }
        }

        Commands::Dynamics {
            input,
            method,
            time,
            temperature,
            timestep,
            trajectory,
        } => {
            println!("Running molecular dynamics simulation...");
            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            validate_poscar_shell_localization_u_for_gradient_workflow(&u_input, "dynamics")?;
            let mut structure = input_structure.structure;
            if structure.periodic != PeriodicBoundary::None {
                return Err(anyhow!(
                    "MD is currently implemented only for non-periodic systems"
                ));
            }
            let calculator = build_calculator(
                method,
                &structure,
                false,
                &u_input,
                GxtbDerivativeCapability::NuclearDerivatives,
            )?;
            run_molecular_dynamics(
                calculator.as_ref(),
                &mut structure,
                time,
                temperature,
                timestep,
                trajectory,
            )?;
        }
    }

    Ok(())
}

pub(super) struct SinglepointRun {
    pub(super) result: SinglepointResult,
    pub(super) wavefunction: Option<Wavefunction>,
}

pub(super) fn run_singlepoint(
    calc: &dyn Calculator,
    structure: &Structure,
    compute_gradient: bool,
    settings: &AccuracySettings,
) -> Result<SinglepointResult> {
    Ok(run_singlepoint_detailed(calc, structure, compute_gradient, settings, false)?.result)
}

pub(super) fn run_singlepoint_detailed(
    calc: &dyn Calculator,
    structure: &Structure,
    compute_gradient: bool,
    settings: &AccuracySettings,
    keep_wavefunction: bool,
) -> Result<SinglepointRun> {
    let mut accuracy = settings.clone();
    accuracy.compute_gradient = compute_gradient;
    let needs_xtb = keep_wavefunction || requires_xtb_calculator(settings);

    if let Some(xtb_calc) = calc.as_xtb() {
        let requires_shared_method = keep_wavefunction
            || matches!(
                settings.electronic_temperature,
                ElectronicTemperature::Explicit(_)
            )
            || settings.temperature_anneal.is_some();
        if requires_shared_method {
            ensure_shared_xtb_method(xtb_calc).map_err(|err| anyhow!("{err}"))?;
        }
        let output = execute_xtb_singlepoint(xtb_calc, structure, None, accuracy)
            .map_err(|err| anyhow!("single-point calculation failed: {err}"))?;
        let (result, wfn) = (output.result, output.wavefunction);
        return Ok(SinglepointRun {
            result,
            wavefunction: keep_wavefunction.then_some(wfn),
        });
    }

    if needs_xtb {
        return Err(anyhow!(
            "--restart, --wfn, --density, --cube, and --temperature-anneal currently require an xTB calculator"
        ));
    }

    // Use the Calculator trait's single_point method
    // This keeps non-xTB calculators on their existing generic path.
    let sp_result = calc
        .single_point(structure, None)
        .map_err(|err| anyhow!("single-point calculation failed: {err}"))?;

    // Convert SinglePointResult to SinglepointResult
    Ok(SinglepointRun {
        result: SinglepointResult {
            energy: sp_result.energy,
            energies: Array1::from(sp_result.results.energies.clone()),
            classical_energy: sp_result.classical_energy,
            scf_energy: sp_result.scf_energy,
            gradient: sp_result.results.gradient.clone(),
            stress: sp_result.results.stress.clone(),
            converged: sp_result.converged,
            iterations: sp_result.iterations,
            scf_trah_steps: 0,
            scf_trah_accepted_steps: 0,
            solvation_energy: sp_result.results.solvation_energy,
            solvation_model: sp_result.results.solvation_model.clone(),
            solvation_energy_elec: sp_result.results.solvation_energy_elec,
            solvation_energy_cds: sp_result.results.solvation_energy_cds,
            solvation_energy_cm5: sp_result.results.solvation_energy_cm5,
            solvation_energy_shift: sp_result.results.solvation_energy_shift,
        },
        wavefunction: None,
    })
}

pub(super) fn requires_xtb_calculator(settings: &AccuracySettings) -> bool {
    matches!(settings.initial_guess, Some(InitialGuess::Restart { .. }))
        || matches!(
            settings.electronic_temperature,
            ElectronicTemperature::Explicit(_)
        )
        || settings.temperature_anneal.is_some()
}

pub(super) fn finite_difference_hessian(
    calc: &dyn Calculator,
    structure: &Structure,
    step: f64,
) -> Result<Array2<Real>> {
    let nat = structure.natoms;
    let n = 3 * nat;
    let settings = accuracy_settings(Accuracy::Tight);
    let mut hessian = Array2::<Real>::zeros((n, n));
    let base = run_singlepoint(calc, structure, false, &settings)?.energy;

    for i in 0..n {
        let iat = i / 3;
        let axis = i % 3;
        let e_plus = displaced_energy(calc, structure, iat, axis, step, &settings)?;
        let e_minus = displaced_energy(calc, structure, iat, axis, -step, &settings)?;
        hessian[[i, i]] = (e_plus - 2.0 * base + e_minus) / (step * step);
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let iat_i = i / 3;
            let axis_i = i % 3;
            let iat_j = j / 3;
            let axis_j = j % 3;

            let e_pp = displaced_energy2(
                calc,
                structure,
                (iat_i, axis_i, step),
                (iat_j, axis_j, step),
                &settings,
            )?;
            let e_pm = displaced_energy2(
                calc,
                structure,
                (iat_i, axis_i, step),
                (iat_j, axis_j, -step),
                &settings,
            )?;
            let e_mp = displaced_energy2(
                calc,
                structure,
                (iat_i, axis_i, -step),
                (iat_j, axis_j, step),
                &settings,
            )?;
            let e_mm = displaced_energy2(
                calc,
                structure,
                (iat_i, axis_i, -step),
                (iat_j, axis_j, -step),
                &settings,
            )?;
            let value = (e_pp - e_pm - e_mp + e_mm) / (4.0 * step * step);
            hessian[[i, j]] = value;
            hessian[[j, i]] = value;
        }
    }

    Ok(hessian)
}

pub(super) fn displaced_energy(
    calc: &dyn Calculator,
    structure: &Structure,
    atom: usize,
    axis: usize,
    delta: Real,
    settings: &AccuracySettings,
) -> Result<Real> {
    let mut displaced = structure.clone();
    let pos = displaced
        .positions
        .get_mut(atom)
        .ok_or_else(|| anyhow!("invalid atom index {atom}"))?;
    match axis {
        0 => pos.x += delta,
        1 => pos.y += delta,
        2 => pos.z += delta,
        _ => return Err(anyhow!("invalid axis {axis}, expected 0,1,2")),
    };
    Ok(run_singlepoint(calc, &displaced, false, settings)?.energy)
}

pub(super) fn displaced_energy2(
    calc: &dyn Calculator,
    structure: &Structure,
    displacement_a: (usize, usize, Real),
    displacement_b: (usize, usize, Real),
    settings: &AccuracySettings,
) -> Result<Real> {
    let mut displaced = structure.clone();
    for (atom, axis, delta) in [displacement_a, displacement_b] {
        let pos = displaced
            .positions
            .get_mut(atom)
            .ok_or_else(|| anyhow!("invalid atom index {atom}"))?;
        match axis {
            0 => pos.x += delta,
            1 => pos.y += delta,
            2 => pos.z += delta,
            _ => return Err(anyhow!("invalid axis {axis}, expected 0,1,2")),
        };
    }
    Ok(run_singlepoint(calc, &displaced, false, settings)?.energy)
}

pub(super) fn run_molecular_dynamics(
    calc: &dyn Calculator,
    structure: &mut Structure,
    total_time_ps: f64,
    temperature: f64,
    timestep_fs: f64,
    trajectory: Option<PathBuf>,
) -> Result<()> {
    if total_time_ps <= 0.0 {
        return Err(anyhow!("simulation time must be positive"));
    }
    if timestep_fs <= 0.0 {
        return Err(anyhow!("time step must be positive"));
    }

    let nsteps = (total_time_ps * 1000.0 / timestep_fs).round() as usize;
    if nsteps == 0 {
        return Err(anyhow!(
            "simulation has zero steps for given time/step values"
        ));
    }

    const FS_TO_AU: Real = 1.0 / 0.024_188_843_265_05;
    const AMU_TO_ME: Real = 1822.888_486_192;
    let dt = timestep_fs * FS_TO_AU;
    let masses: Vec<Real> = structure
        .elements
        .iter()
        .map(|element| element.mass() * AMU_TO_ME)
        .collect();
    let mut velocities = vec![Vector3::<Real>::zeros(); structure.natoms];
    let settings = {
        let mut settings = accuracy_settings(Accuracy::Normal);
        settings.compute_gradient = true;
        settings
    };

    let mut trajectory_writer = if let Some(traj) = trajectory {
        Some(BufWriter::new(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(traj.clone())
                .with_context(|| format!("failed to open trajectory file {}", traj.display()))?,
        ))
    } else {
        None
    };
    println!("MD target temperature: {temperature:.1} K");

    for step in 0..nsteps {
        let current = run_singlepoint(calc, structure, true, &settings)?;
        let gradient = current
            .gradient
            .as_ref()
            .ok_or_else(|| anyhow!("gradient is unavailable for MD integration"))?;

        for (iat, velocity) in velocities.iter_mut().enumerate() {
            velocity.x -= 0.5 * dt * gradient[[iat, 0]] / masses[iat];
            velocity.y -= 0.5 * dt * gradient[[iat, 1]] / masses[iat];
            velocity.z -= 0.5 * dt * gradient[[iat, 2]] / masses[iat];

            structure.positions[iat].x += velocity.x * dt;
            structure.positions[iat].y += velocity.y * dt;
            structure.positions[iat].z += velocity.z * dt;
        }

        let next = run_singlepoint(calc, structure, true, &settings)?;
        let next_gradient = next
            .gradient
            .as_ref()
            .ok_or_else(|| anyhow!("gradient is unavailable for MD integration"))?;
        for (iat, velocity) in velocities.iter_mut().enumerate() {
            velocity.x -= 0.5 * dt * next_gradient[[iat, 0]] / masses[iat];
            velocity.y -= 0.5 * dt * next_gradient[[iat, 1]] / masses[iat];
            velocity.z -= 0.5 * dt * next_gradient[[iat, 2]] / masses[iat];
        }

        let kinetic = 0.5
            * velocities
                .iter()
                .zip(masses.iter())
                .map(|(v, m)| m * (v.x * v.x + v.y * v.y + v.z * v.z))
                .sum::<Real>();
        let time_fs = ((step + 1) as Real) * timestep_fs;
        println!(
            "MD step {:5}/{nsteps}: E = {:+.10} Ha, E_kin = {:+.10} Ha",
            step + 1,
            next.energy,
            kinetic,
        );

        if let Some(writer) = trajectory_writer.as_mut() {
            write_xyz_frame(writer, structure, time_fs, next.energy)?;
        }
    }

    Ok(())
}

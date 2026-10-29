use super::*;
use crate::calculation::AppCalculation;

pub(super) fn run() -> Result<()> {
    let cli = Cli::parse();
    let gamma_exchange_radii = cli.gamma_exchange_radii;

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
            let state_output = wfn
                .as_ref()
                .map(|path| ("wfn", path.as_path()))
                .or_else(|| restart_output.map(|path| ("restart", path.as_path())));
            let mut output_paths = Vec::new();
            output_paths.extend(state_output);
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
            validate_output_path_collisions(output_paths).map_err(|error| anyhow!("{error}"))?;

            let has_cube_output =
                cube.is_some() || spin_density_cube.is_some() || !orbital_cubes.is_empty();
            let cube_grid_settings = has_cube_output
                .then(|| CubeGridSettings::new(cube_spacing, cube_padding))
                .transpose()
                .map_err(|error| anyhow!("{error}"))?
                .unwrap_or_default();
            let export_state =
                state_output.is_some() || density.is_some() || molden.is_some() || has_cube_output;
            let xtb_only_features = export_state || etemp.is_some() || temperature_anneal.is_some();

            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            let mut structure = input_structure.structure;
            apply_electronic_state(&mut structure, charge, unpaired);
            let response_level = ResponseLevel::for_nuclear_derivatives(grad.is_some());
            let mut calculation = build_calculation(
                method,
                structure,
                spin_pol,
                &u_input,
                response_level,
                gamma_exchange_radii,
            )?;
            if xtb_only_features && !calculation.is_xtb() {
                return Err(anyhow!(
                    "state, density, Molden, cube, and electronic-temperature options require an xTB method"
                ));
            }

            let mut settings = accuracy_settings(Accuracy::Normal);
            settings.initial_guess = Some(run_initial_guess(guess, restart.as_ref())?);
            settings.eigensolver = map_solver(solver);
            settings.mixer_damping = mix_damp;
            apply_scf_opts(&mut settings, iterations, accuracy);
            if let Some(temperature) = etemp {
                settings.electronic_temperature = ElectronicTemperature::explicit(temperature)
                    .map_err(|error| anyhow!("{error}"))?;
            }
            let target_temperature =
                calculation.electronic_temperature(settings.electronic_temperature)?;
            settings.temperature_anneal = ScfTemperatureAnneal::from_optional_spec(
                temperature_anneal.as_deref(),
                target_temperature,
            )
            .map_err(|error| anyhow!("{error}"))?;
            apply_mixer_opts(&mut settings, mixer, mix_mem, mix_min, mix_max);
            settings.symmetrize_blocks = scf_symmetrize_blocks;
            validate_poscar_shell_localization_u_for_singlepoint(&u_input, &settings)?;

            let result = if grad.is_some() {
                RunOutput::Gradient(
                    calculation
                        .gradient(&settings)
                        .map_err(|error| anyhow!("single-point gradient failed: {error}"))?,
                )
            } else {
                RunOutput::Energy(
                    calculation
                        .energy(&settings)
                        .map_err(|error| anyhow!("single-point energy failed: {error}"))?,
                )
            };

            if export_state {
                let state = calculation.state()?.ok_or_else(|| {
                    anyhow!("xTB operation produced no accepted electronic state")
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
                            orbital: request.selector.resolve(state, request.spin)?,
                        },
                    });
                }
                XtbArtifactRequest {
                    wavefunction: state_output.map(|(_, path)| path.to_path_buf()),
                    density_archive: density.clone(),
                    molden: molden.clone(),
                    cubes,
                    cube_grid: cube_grid_settings,
                }
                .write(calculation.basis(), calculation.structure(), state)
                .map_err(|error| anyhow!("failed to write xTB artifacts: {error}"))?;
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
                print_result_summary(&result);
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
            let mut calculation = build_calculation(
                method,
                structure,
                spin_pol,
                &u_input,
                ResponseLevel::Energy,
                gamma_exchange_radii,
            )?;
            let result = calculation
                .energy(&settings)
                .map_err(|error| anyhow!("single-point energy failed: {error}"))?;
            print_energy_summary(&result);
            if let Some(path) = output {
                write_energy_output(&path, &result)?;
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
            let optimize_cell = structure.periodic != PeriodicBoundary::None && !fixed_cell;
            let mut calculation = build_calculation(
                method,
                structure,
                spin_pol,
                &u_input,
                ResponseLevel::Gradient,
                gamma_exchange_radii,
            )?;
            let mut optimization = OptimizationSettings {
                max_cycles,
                optimize_cell,
                force_rms_tolerance: tolerance,
                force_max_tolerance: 2.0 * tolerance,
                cell_rms_tolerance: tolerance,
                cell_max_tolerance: 2.0 * tolerance,
                accuracy: accuracy_settings(accuracy),
                ..OptimizationSettings::default()
            };
            optimization.accuracy.initial_guess = Some(map_initial_guess(guess));
            let result = calculation
                .optimize(&optimization)
                .map_err(|error| anyhow!("geometry optimization failed: {error}"))?;
            println!(
                "Optimization finished: converged={} cycles={} force_rms={:.6e} cell_rms={:.6e}",
                result.converged,
                result.cycles,
                result.metrics.force_rms,
                result.metrics.cell_gradient_rms
            );
            print_gradient_summary(&result.final_result);
            if calculation.structure().periodic != PeriodicBoundary::None {
                println!(
                    "Cell gradient norm: {:.6e} (Hartree/bohr)",
                    result.final_cell_gradient_norm
                );
            }
            if let Some(path) = output {
                write_structure(
                    &path,
                    calculation.structure(),
                    None,
                    CoordinateUnit::Angstrom,
                )?;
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
            let mut calculation = build_calculation(
                method,
                structure,
                false,
                &u_input,
                ResponseLevel::Gradient,
                gamma_exchange_radii,
            )?;
            let hessian = finite_difference_hessian(&mut calculation, step_size)?;
            print_hessian_summary(&hessian);
            if let Some(path) = output {
                dump_matrix_text(&path, &hessian)?;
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
                    "POSCAR {} terms are SCF bootstrap-only and are unavailable in property workflows",
                    SHELL_LOCALIZATION_U_STABILIZER_KEY
                ));
            }
            let mut structure = input_structure.structure;
            apply_electronic_state(&mut structure, charge, unpaired);
            let mut calculation = build_calculation(
                method,
                structure,
                spin_pol,
                &u_input,
                ResponseLevel::Energy,
                gamma_exchange_radii,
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
                    let convergence = calculation
                        .energy(&ScfOptions::default())
                        .map_err(|error| anyhow!("g-xTB ground-state calculation failed: {error}"))?
                        .convergence;
                    let gxtb = calculation.as_gxtb().ok_or_else(|| {
                        anyhow!("STDA-g-xTB requires a concrete g-xTB calculation")
                    })?;
                    stda::compute_gxtb_spectrum(gxtb, convergence, request)
                }
                PropertyRequest::Excitations(request)
                    if request.method == ExcitationMethod::StdaXtb =>
                {
                    match custom_stda_parameters(
                        stda_param_vtb.as_deref(),
                        stda_param_xtb.as_deref(),
                    )? {
                        Some(parameters) => stda::compute_spectrum_with_parameters(
                            calculation.structure(),
                            request,
                            &parameters,
                        ),
                        None => stda::compute_spectrum(calculation.structure(), request),
                    }
                }
                request => {
                    reject_unused_stda_parameters(
                        stda_param_vtb.as_deref(),
                        stda_param_xtb.as_deref(),
                    )?;
                    calculation.property(request, &ScfOptions::default())
                }
            }
            .map_err(|error| anyhow!("failed to compute property: {error}"))?;
            let text = format_property_result_text(calculation.structure(), &result)?;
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
            let structure = input_structure.structure;
            if structure.periodic != PeriodicBoundary::None {
                return Err(anyhow!(
                    "MD is currently implemented only for non-periodic systems"
                ));
            }
            let mut calculation = build_calculation(
                method,
                structure,
                false,
                &u_input,
                ResponseLevel::Gradient,
                gamma_exchange_radii,
            )?;
            run_molecular_dynamics(&mut calculation, time, temperature, timestep, trajectory)?;
        }
    }

    Ok(())
}

pub(super) fn finite_difference_hessian(
    calculation: &mut AppCalculation,
    step: Real,
) -> Result<Array2<Real>> {
    let reference = calculation.structure().clone();
    let natoms = reference.natoms;
    let dimension = 3 * natoms;
    let settings = accuracy_settings(Accuracy::Tight);
    let mut hessian = Array2::<Real>::zeros((dimension, dimension));
    let base = calculation.energy(&settings)?.total;

    for coordinate in 0..dimension {
        let atom = coordinate / 3;
        let axis = coordinate % 3;
        let plus = displaced_energy(calculation, &reference, atom, axis, step, &settings)?;
        let minus = displaced_energy(calculation, &reference, atom, axis, -step, &settings)?;
        hessian[[coordinate, coordinate]] = (plus - 2.0 * base + minus) / (step * step);
    }

    for first in 0..dimension {
        for second in (first + 1)..dimension {
            let first_displacement = (first / 3, first % 3);
            let second_displacement = (second / 3, second % 3);
            let pp = displaced_energy2(
                calculation,
                &reference,
                (first_displacement.0, first_displacement.1, step),
                (second_displacement.0, second_displacement.1, step),
                &settings,
            )?;
            let pm = displaced_energy2(
                calculation,
                &reference,
                (first_displacement.0, first_displacement.1, step),
                (second_displacement.0, second_displacement.1, -step),
                &settings,
            )?;
            let mp = displaced_energy2(
                calculation,
                &reference,
                (first_displacement.0, first_displacement.1, -step),
                (second_displacement.0, second_displacement.1, step),
                &settings,
            )?;
            let mm = displaced_energy2(
                calculation,
                &reference,
                (first_displacement.0, first_displacement.1, -step),
                (second_displacement.0, second_displacement.1, -step),
                &settings,
            )?;
            let value = (pp - pm - mp + mm) / (4.0 * step * step);
            hessian[[first, second]] = value;
            hessian[[second, first]] = value;
        }
    }

    calculation.replace_structure(reference, StateReuse::Reset)?;
    Ok(hessian)
}

fn displaced_energy(
    calculation: &mut AppCalculation,
    reference: &Structure,
    atom: usize,
    axis: usize,
    delta: Real,
    settings: &ScfOptions,
) -> Result<Real> {
    let mut displaced = reference.clone();
    displace_coordinate(&mut displaced, atom, axis, delta)?;
    calculation.replace_structure(displaced, StateReuse::Reset)?;
    Ok(calculation.energy(settings)?.total)
}

fn displaced_energy2(
    calculation: &mut AppCalculation,
    reference: &Structure,
    first: (usize, usize, Real),
    second: (usize, usize, Real),
    settings: &ScfOptions,
) -> Result<Real> {
    let mut displaced = reference.clone();
    for (atom, axis, delta) in [first, second] {
        displace_coordinate(&mut displaced, atom, axis, delta)?;
    }
    calculation.replace_structure(displaced, StateReuse::Reset)?;
    Ok(calculation.energy(settings)?.total)
}

fn displace_coordinate(
    structure: &mut Structure,
    atom: usize,
    axis: usize,
    delta: Real,
) -> Result<()> {
    let position = structure
        .positions
        .get_mut(atom)
        .ok_or_else(|| anyhow!("invalid atom index {atom}"))?;
    match axis {
        0 => position.x += delta,
        1 => position.y += delta,
        2 => position.z += delta,
        _ => return Err(anyhow!("invalid axis {axis}, expected 0, 1, or 2")),
    }
    Ok(())
}

pub(super) fn run_molecular_dynamics(
    calculation: &mut AppCalculation,
    total_time_ps: Real,
    temperature: Real,
    timestep_fs: Real,
    trajectory: Option<PathBuf>,
) -> Result<()> {
    if total_time_ps <= 0.0 {
        return Err(anyhow!("simulation time must be positive"));
    }
    if timestep_fs <= 0.0 {
        return Err(anyhow!("time step must be positive"));
    }

    let steps = (total_time_ps * 1000.0 / timestep_fs).round() as usize;
    if steps == 0 {
        return Err(anyhow!("simulation has zero integration steps"));
    }

    const FS_TO_AU: Real = 1.0 / 0.024_188_843_265_05;
    const AMU_TO_ME: Real = 1822.888_486_192;
    let timestep = timestep_fs * FS_TO_AU;
    let masses: Vec<Real> = calculation
        .structure()
        .elements
        .iter()
        .map(|element| element.mass() * AMU_TO_ME)
        .collect();
    let mut velocities = vec![Vector3::<Real>::zeros(); calculation.structure().natoms];
    let settings = accuracy_settings(Accuracy::Normal);

    let mut trajectory_writer = if let Some(path) = trajectory {
        Some(BufWriter::new(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .with_context(|| format!("failed to open trajectory file {}", path.display()))?,
        ))
    } else {
        None
    };
    println!("MD target temperature: {temperature:.1} K");

    for step in 0..steps {
        let current = calculation.gradient(&settings)?;
        let mut next_structure = calculation.structure().clone();
        for (atom, velocity) in velocities.iter_mut().enumerate() {
            velocity.x -= 0.5 * timestep * current.gradient[[atom, 0]] / masses[atom];
            velocity.y -= 0.5 * timestep * current.gradient[[atom, 1]] / masses[atom];
            velocity.z -= 0.5 * timestep * current.gradient[[atom, 2]] / masses[atom];

            next_structure.positions[atom].x += velocity.x * timestep;
            next_structure.positions[atom].y += velocity.y * timestep;
            next_structure.positions[atom].z += velocity.z * timestep;
        }

        calculation.replace_structure(next_structure, StateReuse::Preserve)?;
        let next = calculation.gradient(&settings)?;
        for (atom, velocity) in velocities.iter_mut().enumerate() {
            velocity.x -= 0.5 * timestep * next.gradient[[atom, 0]] / masses[atom];
            velocity.y -= 0.5 * timestep * next.gradient[[atom, 1]] / masses[atom];
            velocity.z -= 0.5 * timestep * next.gradient[[atom, 2]] / masses[atom];
        }

        let kinetic = 0.5
            * velocities
                .iter()
                .zip(masses.iter())
                .map(|(velocity, mass)| {
                    mass * (velocity.x * velocity.x
                        + velocity.y * velocity.y
                        + velocity.z * velocity.z)
                })
                .sum::<Real>();
        let time_fs = ((step + 1) as Real) * timestep_fs;
        println!(
            "MD step {:5}/{steps}: E = {:+.10} Ha, E_kin = {:+.10} Ha",
            step + 1,
            next.energy.total,
            kinetic,
        );

        if let Some(writer) = trajectory_writer.as_mut() {
            write_xyz_frame(writer, calculation.structure(), time_fs, next.energy.total)?;
        }
    }

    Ok(())
}

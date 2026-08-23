use super::*;

pub(super) fn property_request(
    method: Method,
    kind: PropertyKind,
    field: Real,
    states: usize,
) -> Result<PropertyRequest> {
    match kind {
        PropertyKind::AtomicD4Polarizabilities => Ok(PropertyRequest::AtomicPolarizabilities(
            AtomicPolarizabilityMethod::D4Reference,
        )),
        PropertyKind::MolecularPolarizability => {
            if !field.is_finite() || field <= 0.0 {
                return Err(anyhow!(
                    "molecular polarizability requires a positive finite --field"
                ));
            }
            Ok(PropertyRequest::MolecularPolarizability(
                PolarizabilityRequest {
                    method: PolarizabilityMethod::FiniteFieldDipole { field_au: field },
                },
            ))
        }
        PropertyKind::Excitations => {
            if states == 0 {
                return Err(anyhow!("excitation requests require --states > 0"));
            }
            Ok(PropertyRequest::Excitations(ExcitationRequest {
                method: if matches!(method, Method::Gxtb) {
                    ExcitationMethod::StdaGxtb
                } else {
                    ExcitationMethod::StdaXtb
                },
                nstates: states,
                include_transition_vectors: false,
            }))
        }
    }
}

pub(super) fn custom_stda_parameters(
    vtb_path: Option<&Path>,
    xtb_path: Option<&Path>,
) -> Result<Option<stda::StdaParameterSet>> {
    match (vtb_path, xtb_path) {
        (None, None) => Ok(None),
        (Some(vtb_path), Some(xtb_path)) => stda::StdaParameterSet::from_files(vtb_path, xtb_path)
            .map(Some)
            .map_err(|err| anyhow!("failed to read sTDA parameter files: {err}")),
        _ => Err(anyhow!(
            "custom sTDA parameters require both --stda-param-vtb and --stda-param-xtb"
        )),
    }
}

pub(super) fn reject_unused_stda_parameters(
    vtb_path: Option<&Path>,
    xtb_path: Option<&Path>,
) -> Result<()> {
    if vtb_path.is_some() || xtb_path.is_some() {
        return Err(anyhow!(
            "--stda-param-vtb/--stda-param-xtb are only valid with --kind excitations"
        ));
    }
    Ok(())
}

pub(super) fn reject_gxtb_stda_parameters(
    vtb_path: Option<&Path>,
    xtb_path: Option<&Path>,
) -> Result<()> {
    if vtb_path.is_some() || xtb_path.is_some() {
        return Err(anyhow!(
            "STDA-g-xTB consumes the converged g-xTB basis and orbitals; legacy --stda-param-vtb/--stda-param-xtb files are not applicable"
        ));
    }
    Ok(())
}

pub(super) fn format_property_result_text(
    structure: &Structure,
    result: &PropertyResult,
) -> Result<String> {
    let mut output = String::new();
    match result {
        PropertyResult::AtomicPolarizabilities(values) => {
            if values.values_au.len() != structure.natoms {
                return Err(anyhow!(
                    "atomic polarizability count {} does not match natoms {}",
                    values.values_au.len(),
                    structure.natoms
                ));
            }
            output.push_str("# property: atomic_d4_reference_polarizability\n");
            output.push_str(&format!("# method: {}\n", values.calculator_method));
            output.push_str("# unit: au\n");
            output.push_str("# columns: atom symbol alpha_au\n");
            for (idx, value) in values.values_au.iter().enumerate() {
                output.push_str(&format!(
                    "{:>5} {:<3} {:>18.10}\n",
                    idx + 1,
                    structure.elements[idx].symbol(),
                    value
                ));
            }
        }
        PropertyResult::MolecularPolarizability(values) => {
            output.push_str("# property: molecular_polarizability\n");
            output.push_str("# method: finite_field_dipole\n");
            output.push_str("# unit: au\n");
            output.push_str(&format!("# field_au: {:.10e}\n", values.field_au));
            output.push_str(&format!("# isotropic_au: {:.10e}\n", values.isotropic_au));
            output.push_str(&format!("# anisotropy_au: {:.10e}\n", values.anisotropy_au));
            output.push_str(&format!(
                "# max_asymmetry_au: {:.10e}\n",
                values.max_asymmetry_au
            ));
            output.push_str("# tensor_au rows=x,y,z cols=field_x,field_y,field_z\n");
            for row in values.tensor_au {
                output.push_str(&format!(
                    "{:>18.10} {:>18.10} {:>18.10}\n",
                    row[0], row[1], row[2]
                ));
            }
        }
        PropertyResult::Excitations(spectrum) => {
            output.push_str("# property: excitations\n");
            output.push_str(&format!("# method: {:?}\n", spectrum.method));
            output
                .push_str("# columns: state energy_ev oscillator_strength transition_dipole_au\n");
            for (idx, state) in spectrum.states.iter().enumerate() {
                let osc = state.oscillator_strength.unwrap_or(f64::NAN);
                let dipole = state.transition_dipole_au.unwrap_or([f64::NAN; 3]);
                output.push_str(&format!(
                    "{:>5} {:>18.10} {:>18.10} {:>18.10} {:>18.10} {:>18.10}\n",
                    idx + 1,
                    state.energy_ev,
                    osc,
                    dipole[0],
                    dipole[1],
                    dipole[2]
                ));
            }
        }
        PropertyResult::TransitionResponse(response) => {
            output.push_str("# property: transition_response\n");
            output.push_str(&format!("# method: {:?}\n", response.method));
            output.push_str(&format!("# nstates: {}\n", response.nstates));
            output.push_str("# unit: au\n");
            for tensor in &response.tensors_au {
                output.push_str(&format!(
                    "# frequency_ev: {:.10e} isotropic_au: {:.10e} max_asymmetry_au: {:.10e}\n",
                    tensor.frequency_ev, tensor.isotropic_au, tensor.max_asymmetry_au
                ));
                for row in tensor.tensor_au {
                    output.push_str(&format!(
                        "{:>18.10} {:>18.10} {:>18.10}\n",
                        row[0], row[1], row[2]
                    ));
                }
            }
        }
    }
    Ok(output)
}

pub(super) fn build_calculator(
    method: Method,
    structure: &Structure,
    spin_pol: bool,
    u_input: &ShellLocalizationUInput,
    derivative_capability: GxtbDerivativeCapability,
) -> Result<Box<dyn Calculator>> {
    match method {
        Method::Gfn2 => {
            let calc = XtbCalculator::new_gfn2(structure)
                .map_err(|err| anyhow!("failed to build GFN2-xTB calculator: {err}"))?;
            let calc = install_xtb_options(calc, "GFN2-xTB", structure, spin_pol, u_input)?;
            Ok(Box::new(calc))
        }
        Method::Gxtb => {
            let calc =
                XtbCalculator::gxtb_with_derivative_capability(structure, derivative_capability)
                    .map_err(|err| anyhow!("failed to build g-xTB calculator: {err}"))?;
            let calc = if spin_pol {
                calc.with_spin_polarization(structure)
            } else {
                calc
            };
            Ok(Box::new(calc))
        }
        Method::Ceh => {
            if spin_pol {
                return Err(anyhow!("CEH method does not support spin polarization"));
            }
            if !u_input.is_empty() {
                return Err(anyhow!(
                    "CEH method does not support POSCAR shell-localization U terms"
                ));
            }
            let calc = tb::ceh::CehCalculator::new(structure)
                .map_err(|err| anyhow!("failed to build CEH calculator: {err}"))?;
            Ok(Box::new(calc))
        }
    }
}

pub(super) fn install_xtb_options(
    mut calc: XtbCalculator,
    label: &str,
    structure: &Structure,
    spin_pol: bool,
    u_input: &ShellLocalizationUInput,
) -> Result<XtbCalculator> {
    if spin_pol {
        calc = calc.with_spin_polarization(structure);
    }
    if !u_input.hamiltonian.is_empty() {
        let interaction = ShellLocalizationU::with_role(
            structure,
            calc.basis(),
            u_input.hamiltonian.clone(),
            InteractionRole::Hamiltonian,
        )
        .map_err(|err| anyhow!("failed to install {label} shell-localization U: {err}"))?;
        calc = calc.with_interaction(Box::new(interaction));
    }
    if !u_input.stabilizer.is_empty() {
        let interaction = ShellLocalizationU::with_role(
            structure,
            calc.basis(),
            u_input.stabilizer.clone(),
            InteractionRole::ScfStabilizer,
        )
        .map_err(|err| {
            anyhow!("failed to install {label} shell-localization U stabilizer: {err}")
        })?;
        calc = calc.with_interaction(Box::new(interaction));
    }
    Ok(calc)
}

pub(super) fn legacy_env_flag(name: &str) -> bool {
    std::env::var(name)
        .map(|value| {
            let value = value.trim().to_ascii_lowercase();
            !(value.is_empty()
                || value == "0"
                || value == "false"
                || value == "off"
                || value == "no")
        })
        .unwrap_or(false)
}

pub(super) fn legacy_env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
}

pub(super) fn legacy_env_f64(name: &str) -> Option<f64> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<f64>().ok())
}

/// Translate legacy process switches once at the executable boundary.
pub(super) fn legacy_scf_execution_policy_from_environment() -> ScfExecutionPolicy {
    let mut policy = ScfExecutionPolicy::default();
    policy.allow_wip_trah_auto_promotion = legacy_env_flag("TB_ENABLE_WIP_TRAH");
    policy.hard_pbc_trah_policy = !legacy_env_flag("TB_DISABLE_HARD_PBC_TRAH_POLICY");
    policy.range_i_enabled = !legacy_env_flag("TB_DISABLE_RANGE_I_SCF");

    let enable_translation = legacy_env_flag("TB_ENABLE_GXTB_PBC_TRANSLATION_BLOCKS");
    let diagnose_translation = legacy_env_flag("TB_DIAG_GXTB_PBC_TRANSLATION_BLOCKS");
    let disable_translation = legacy_env_flag("TB_DISABLE_GXTB_PBC_TRANSLATION_BLOCKS");
    policy.translation_blocks = match (
        enable_translation,
        diagnose_translation,
        disable_translation,
    ) {
        (false, false, false) => ScfTranslationBlockPolicy::Automatic,
        (true, false, false) => ScfTranslationBlockPolicy::Enabled,
        (false, true, false) => ScfTranslationBlockPolicy::ForcedDiagnostic,
        (false, false, true) => ScfTranslationBlockPolicy::Disabled,
        _ => {
            eprintln!(
                "warning: conflicting legacy translation-block variables; using automatic policy"
            );
            ScfTranslationBlockPolicy::Automatic
        }
    };

    let subspace = &mut policy.subspace;
    subspace.enabled = legacy_env_flag("TB_SCF_SUBSPACE");
    subspace.extra_frontier =
        legacy_env_usize("TB_SCF_SUBSPACE_EXTRA").unwrap_or(subspace.extra_frontier);
    subspace.min_iter = legacy_env_usize("TB_SCF_SUBSPACE_MIN_ITER").unwrap_or(subspace.min_iter);
    subspace.full_period =
        legacy_env_usize("TB_SCF_SUBSPACE_FULL_PERIOD").unwrap_or(subspace.full_period);
    subspace.max_density_error =
        legacy_env_f64("TB_SCF_SUBSPACE_MAX_DENSITY").unwrap_or(subspace.max_density_error);
    subspace.max_residual =
        legacy_env_f64("TB_SCF_SUBSPACE_RESIDUAL").unwrap_or(subspace.max_residual);
    subspace.algorithm = std::env::var("TB_SCF_SUBSPACE_ALGORITHM")
        .ok()
        .and_then(|value| match value.trim().to_ascii_lowercase().as_str() {
            "ritz" => Some(ScfSubspaceAlgorithm::Ritz),
            "davidson" => Some(ScfSubspaceAlgorithm::Davidson),
            "lobpcg" => Some(ScfSubspaceAlgorithm::Lobpcg),
            _ => None,
        })
        .or_else(|| {
            legacy_env_flag("TB_SCF_SUBSPACE_DAVIDSON").then_some(ScfSubspaceAlgorithm::Davidson)
        })
        .or_else(|| {
            legacy_env_flag("TB_SCF_SUBSPACE_LOBPCG").then_some(ScfSubspaceAlgorithm::Lobpcg)
        })
        .unwrap_or(subspace.algorithm);
    subspace.davidson_block =
        legacy_env_usize("TB_SCF_SUBSPACE_DAVIDSON_BLOCK").unwrap_or(subspace.davidson_block);
    subspace.davidson_precond_shift = legacy_env_f64("TB_SCF_SUBSPACE_DAVIDSON_PRECOND_SHIFT")
        .unwrap_or(subspace.davidson_precond_shift);
    subspace.davidson_min_vector_norm = legacy_env_f64("TB_SCF_SUBSPACE_DAVIDSON_MIN_VECTOR_NORM")
        .unwrap_or(subspace.davidson_min_vector_norm);
    subspace.davidson_probe_factor = legacy_env_f64("TB_SCF_SUBSPACE_DAVIDSON_PROBE_FACTOR")
        .unwrap_or(subspace.davidson_probe_factor);
    subspace.lobpcg_max_cycles =
        legacy_env_usize("TB_SCF_SUBSPACE_LOBPCG_CYCLES").unwrap_or(subspace.lobpcg_max_cycles);
    subspace.max_occupation_delta =
        legacy_env_f64("TB_SCF_SUBSPACE_MAX_OCC_DELTA").unwrap_or(subspace.max_occupation_delta);
    subspace.max_reduced_density_delta = legacy_env_f64("TB_SCF_SUBSPACE_MAX_REDUCED_DENSITY")
        .unwrap_or(subspace.max_reduced_density_delta);
    subspace.lobpcg_store_rejected = legacy_env_flag("TB_SCF_SUBSPACE_LOBPCG_STORE_REJECTED");
    subspace.max_aug_dim = legacy_env_usize("TB_SCF_SUBSPACE_MAX_AUG_DIM");
    subspace.debug = legacy_env_flag("TB_DEBUG_SCF_SUBSPACE");
    policy
}

pub(super) fn accuracy_settings(level: Accuracy) -> AccuracySettings {
    let mut settings = match level {
        Accuracy::Crude => AccuracySettings {
            energy_threshold: 1e-3,
            density_threshold: 1e-2,
            max_iterations: 60,
            compute_gradient: false,
            integral_cutoff: 1e-8,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Sloppy => AccuracySettings {
            energy_threshold: 5e-4,
            density_threshold: 5e-3,
            max_iterations: 100,
            compute_gradient: false,
            integral_cutoff: 1e-8,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Loose => AccuracySettings {
            energy_threshold: 1e-5,
            density_threshold: 5e-4,
            max_iterations: 150,
            compute_gradient: false,
            integral_cutoff: 1e-10,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Normal => AccuracySettings {
            energy_threshold: 1e-6,
            density_threshold: 2e-5,
            max_iterations: 250,
            compute_gradient: false,
            integral_cutoff: 1e-10,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Tight => AccuracySettings {
            energy_threshold: 1e-8,
            density_threshold: 1e-6,
            max_iterations: 400,
            compute_gradient: false,
            integral_cutoff: 1e-12,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Vtight => AccuracySettings {
            energy_threshold: 1e-10,
            density_threshold: 5e-7,
            max_iterations: 600,
            compute_gradient: false,
            integral_cutoff: 1e-12,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Extreme => AccuracySettings {
            energy_threshold: 1e-12,
            density_threshold: 1e-8,
            max_iterations: 1000,
            compute_gradient: false,
            integral_cutoff: 1e-12,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
    };
    settings.compute_gradient = false;
    settings.execution = legacy_scf_execution_policy_from_environment();
    settings
}

pub(super) fn map_initial_guess(guess: Guess) -> InitialGuess {
    match guess {
        Guess::Sad => InitialGuess::Sad,
        Guess::Eeq => InitialGuess::Eeq,
        Guess::Ceh => InitialGuess::Ceh,
    }
}

pub(super) fn run_initial_guess(guess: Guess, restart: Option<&PathBuf>) -> Result<InitialGuess> {
    if let Some(path) = restart {
        let path = path
            .to_str()
            .ok_or_else(|| anyhow!("restart path is not valid UTF-8: {}", path.display()))?;
        Ok(InitialGuess::Restart {
            path: path.to_string(),
        })
    } else {
        Ok(map_initial_guess(guess))
    }
}

pub(super) fn map_solver(solver: Solver) -> ScfEigensolver {
    match solver {
        Solver::Sygvd => ScfEigensolver::Sygvd,
        Solver::Sygvr => ScfEigensolver::Sygvr,
    }
}

pub(super) fn apply_scf_opts(
    settings: &mut AccuracySettings,
    iterations: Option<usize>,
    accuracy: Option<Real>,
) {
    if let Some(iterations) = iterations {
        settings.max_iterations = iterations;
    }
    if let Some(accuracy) = accuracy {
        settings.energy_threshold = 1.0e-6 * accuracy;
        settings.density_threshold = 2.0e-5 * accuracy;
        settings.integral_cutoff = accuracy;
    }
}

pub(super) fn apply_mixer_opts(
    settings: &mut AccuracySettings,
    mixer: RunMixer,
    memory: Option<usize>,
    min_damping: Option<Real>,
    max_damping: Option<Real>,
) {
    let has_explicit_damping = settings.mixer_damping.is_some();
    let damping = settings.mixer_damping.unwrap_or(0.4);
    let memory = memory.unwrap_or(settings.max_iterations);
    let mixer_settings = match mixer {
        RunMixer::Auto => Some(MixerSettings::Auto { memory, damping }),
        RunMixer::Broyden => Some(MixerSettings::Broyden { memory, damping }),
        RunMixer::AdaptiveBroyden => Some(MixerSettings::AdaptiveBroyden {
            memory,
            damping,
            min_damping: min_damping.unwrap_or(if has_explicit_damping { damping } else { 0.15 }),
            max_damping: max_damping.unwrap_or(damping),
            growth: 1.1,
            shrink: 0.5,
        }),
        RunMixer::Pulay | RunMixer::Diis => Some(MixerSettings::Pulay {
            max_vectors: memory.clamp(1, 16),
            damping,
        }),
    };

    settings.mixer = mixer_settings;
}

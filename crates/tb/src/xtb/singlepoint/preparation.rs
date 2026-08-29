use super::*;

#[cfg(test)]
pub(super) fn build_singlepoint_runtime(
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    integral_cutoff: Real,
) -> Result<SinglepointExecutionRuntime> {
    let mut runtime = SinglepointExecutionRuntime::default();
    prepare_singlepoint_runtime(
        &mut runtime,
        mol,
        calc,
        compute_derivatives,
        integral_cutoff,
        &ScfExecutionPolicy::default(),
    )?;
    Ok(runtime)
}

fn gxtb_components_with_one_electron_policy(
    runtime: &mut SinglepointExecutionRuntime,
    mol: &Structure,
    _compute_derivatives: bool,
    components: Arc<PreparedSystem>,
    policy: ScfGxtbOneElectronPolicy,
) -> Result<Arc<PreparedSystem>> {
    if policy == ScfGxtbOneElectronPolicy::CpuF64 {
        return Ok(components);
    }
    let fallback = policy == ScfGxtbOneElectronPolicy::WebGpuF32WithCpuFallback;
    if mol.periodic != PeriodicBoundary::None {
        if fallback {
            return Ok(components);
        }
        return Err(Error::InvalidInput(
            "required g-xTB WebGPU one-electron preparation currently supports finite structures only"
                .to_string(),
        ));
    }
    // The WebGPU producer replaces only the converged one-electron matrix.
    // All CPU-prepared coordinate, CN, integral, H0, H1, ACP, and response
    // derivative owners remain attached to `PreparedSystem`, so analytical
    // gradients can consume the same source-backed derivative graph after a
    // native-f32 SCF.

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    {
        if runtime.webgpu.is_none() {
            match crate::scf::f32_native::WebGpuContext::request_blocking() {
                Ok(context) => runtime.webgpu = Some(context),
                Err(_error) if fallback => return Ok(components),
                Err(error) => return Err(error),
            }
        }
        let context = runtime
            .webgpu
            .as_ref()
            .expect("successful WebGPU initialization must retain a context");
        let output = match context.gxtb_prepared_one_electron_resident_f32(mol, &components) {
            Ok(output) => output,
            Err(_error) if fallback => return Ok(components),
            Err(error) => return Err(error),
        };
        let nao = components.acp_basis.nao();
        if output.nao as usize != nao || output.hamiltonian.len() != nao * nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB WebGPU one-electron output has {} AOs and {} values for a {nao}-AO prepared graph",
                output.nao,
                output.hamiltonian.len()
            )));
        }
        let matrix = Array2::from_shape_vec(
            (nao, nao),
            output
                .hamiltonian
                .into_iter()
                .map(Real::from)
                .collect::<Vec<_>>(),
        )
        .map_err(|error| {
            Error::InvalidInput(format!(
                "reshape g-xTB WebGPU one-electron Hamiltonian: {error}"
            ))
        })?;
        let mut prepared = (*components).clone();
        prepared.one_electron.hamiltonian = matrix;
        Ok(Arc::new(prepared))
    }

    #[cfg(any(not(feature = "webgpu"), target_arch = "wasm32"))]
    {
        let _ = runtime;
        if fallback {
            Ok(components)
        } else {
            Err(Error::InvalidInput(
                "required g-xTB WebGPU one-electron preparation is unavailable in this build or target"
                    .to_string(),
            ))
        }
    }
}

pub(super) fn prepare_singlepoint_runtime(
    runtime: &mut SinglepointExecutionRuntime,
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    _integral_cutoff: Real,
    execution: &ScfExecutionPolicy,
) -> Result<()> {
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_RUNTIME_TIMING").is_some();
    let total_started = collect_timing.then(Instant::now);
    let mut stage_started = collect_timing.then(Instant::now);
    runtime.scf.set_gxtb_pre_scf_components(None);
    if calc.method() == XtbMethod::Gxtb {
        let requested = ResponseLevel::for_nuclear_derivatives(compute_derivatives);
        let components = if let Some(prepared) =
            calc.prepared_gxtb_components_for_structure_and_capability(mol, requested)?
        {
            prepared
        } else {
            Arc::new(gxtb_runtime_pre_scf_components(mol, requested)?)
        };
        let components = gxtb_components_with_one_electron_policy(
            runtime,
            mol,
            compute_derivatives,
            components,
            execution.gxtb_one_electron,
        )?;
        if let Some(started) = stage_started.replace(Instant::now()) {
            eprintln!(
                "DBG_RUNTIME_TIMING name=gxtb_components total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        runtime.scf.set_cn(Some(
            components.state.coordination_numbers().internal().to_vec(),
        ));
        if compute_derivatives {
            components
                .internal_coordination_derivatives
                .as_ref()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "derivative-capable g-xTB runtime is missing its prepared internal-CN derivative bundle"
                            .to_string(),
                    )
                })?;
        }
        // Generic GFN coordination derivatives remain runtime-owned. g-xTB
        // keeps its values and both derivative tensors in the shared prepared
        // component graph so every post-SCF writer borrows the same bundle.
        runtime.coord = None;
        if let Some(started) = stage_started.replace(Instant::now()) {
            eprintln!(
                "DBG_RUNTIME_TIMING name=coordination_derivatives total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        runtime.scf.set_gxtb_pre_scf_components(Some(components));
    } else if compute_derivatives {
        let (cn, coord) = compute_coordination_derivatives(mol, calc).ok_or_else(|| {
            Error::InvalidInput("missing coordination derivative builder".to_string())
        })?;
        runtime.scf.set_cn(Some(cn));
        runtime.coord = Some(coord);
    } else {
        match calc.method() {
            XtbMethod::Gfn2 => runtime.scf.set_cn(Some(Gfn2NCoord::new(mol).get_cn(mol))),
            XtbMethod::Gxtb => runtime.scf.set_cn(None),
        }
        runtime.coord = None;
    }
    runtime
        .scf
        .prepare(mol, &calc.basis, &calc.h0, &calc.coulomb)?;
    if calc.h0.is_gxtb() {
        runtime.scf.configure_gxtb_webgpu_scf(execution.gxtb_scf)?;
        runtime
            .scf
            .update_gxtb_dispersion_cache(mol, &mut runtime.dispersion_cache)?;
    }
    if let Some(started) = stage_started {
        eprintln!(
            "DBG_RUNTIME_TIMING name=scf_prepare total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    if let Some(started) = total_started {
        eprintln!(
            "DBG_RUNTIME_TIMING name=total total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    debug_exit_in_runtime_stage("shell_terms");
    debug_exit_in_runtime_stage("shell_cache");
    debug_exit_in_runtime_stage("third_order");
    debug_exit_in_runtime_stage("multipole");
    debug_exit_in_runtime_stage("geometry");
    runtime.derivative_context = None;
    runtime.classical_prescf = None;
    Ok(())
}

pub(super) fn gxtb_runtime_pre_scf_components(
    mol: &Structure,
    derivative_capability: ResponseLevel,
) -> Result<PreparedSystem> {
    let model = Model::from_gxtb_tables(mol)?;
    model.prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
        mol,
        mol.total_charge,
        derivative_capability,
    )
}

pub(super) fn debug_exit_in_runtime_stage(stage: &str) {
    if diagnostic_env_var_os!("TB_DEBUG_RUNTIME_STAGE").is_none() {
        return;
    }
    eprintln!("DBG_RUNTIME_STAGE stage={stage}");
    if diagnostic_env_var_os!("TB_DEBUG_EXIT_AFTER_RUNTIME_STAGE")
        .map(|value| value == stage)
        .unwrap_or(false)
    {
        std::process::exit(0);
    }
}

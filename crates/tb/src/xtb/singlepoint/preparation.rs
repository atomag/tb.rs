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
    )?;
    Ok(runtime)
}

pub(super) fn prepare_singlepoint_runtime(
    runtime: &mut SinglepointExecutionRuntime,
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    _integral_cutoff: Real,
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

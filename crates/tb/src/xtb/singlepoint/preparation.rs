use super::*;
use crate::xtb::gxtb;

#[cfg(feature = "webgpu")]
#[inline]
fn gxtb_prepared_identity(components: &Arc<PreparedSystem>) -> u64 {
    Arc::as_ptr(components) as usize as u64
}

#[cfg(test)]
pub(super) fn build_singlepoint_runtime(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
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
        &gxtb::scf::ExecutionPolicy::default(),
        &gxtb::scf::AdapterSelector::default(),
    )?;
    Ok(runtime)
}

fn prepare_h0(
    runtime: &mut SinglepointExecutionRuntime,
    mol: &Structure,
    components: &Arc<PreparedSystem>,
    policy: gxtb::scf::OneElectronPolicy,
    gxtb_adapter: &gxtb::scf::AdapterSelector,
) -> Result<()> {
    if policy.requires_dimension_resolution() {
        return Err(Error::InvalidInput(
            "g-xTB one-electron crossover policy must be resolved from the AO dimension"
                .to_string(),
        ));
    }
    if policy == gxtb::scf::OneElectronPolicy::CpuF64 {
        return Ok(());
    }
    let fallback = policy == gxtb::scf::OneElectronPolicy::WebGpuF32WithCpuFallback;
    if mol.periodic != PeriodicBoundary::None {
        if fallback {
            return Ok(());
        }
        return Err(Error::InvalidInput(
            "required g-xTB WebGPU one-electron preparation currently supports finite structures only"
                .to_string(),
        ));
    }
    // Only the backend H0 is a new allocation. Geometry, overlap, multipole
    // integrals, ACP and response products retain the original prepared owner.
    // No clone-on-write of the full prepared graph is permitted here.

    #[cfg(feature = "webgpu")]
    {
        let signature = gxtb_prepared_identity(&components);
        if let Some(context) = runtime.webgpu.as_ref() {
            context.ensure_gxtb_geometry_signature(signature);
        }
        if let Some(cache) = runtime.gxtb_webgpu_prepared.as_ref() {
            if Arc::ptr_eq(&cache.source, &components) {
                runtime
                    .scf
                    .set_h0_override(Some(Arc::clone(&cache.hamiltonian)));
                return Ok(());
            }
        }
        if runtime.webgpu.is_none() {
            match crate::scf::f32_native::WebGpuContext::request_blocking_with_selector(
                gxtb_adapter,
            ) {
                Ok(context) => runtime.webgpu = Some(context),
                Err(_error) if fallback => return Ok(()),
                Err(error) => return Err(error),
            }
        }
        let context = runtime
            .webgpu
            .as_ref()
            .expect("successful WebGPU initialization must retain a context");
        context.ensure_gxtb_geometry_signature(signature);
        let output = match context.gxtb_prepared_one_electron_resident_f32(mol, &components) {
            Ok(output) => output,
            Err(_error) if fallback => return Ok(()),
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
        let hamiltonian = Arc::new(matrix);
        runtime.scf.set_h0_override(Some(Arc::clone(&hamiltonian)));
        runtime.gxtb_webgpu_prepared = Some(GxtbWebGpuPreparedCache {
            source: Arc::clone(components),
            hamiltonian,
        });
        Ok(())
    }

    #[cfg(not(feature = "webgpu"))]
    {
        let _ = (runtime, components, gxtb_adapter);
        if fallback {
            Ok(())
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
    calc: &impl PreparedXtbSystem,
    compute_derivatives: bool,
    integral_cutoff: Real,
    gxtb_execution: &gxtb::scf::ExecutionPolicy,
    gxtb_adapter: &gxtb::scf::AdapterSelector,
) -> Result<()> {
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_RUNTIME_TIMING").is_some();
    let total_started = collect_timing.then(Instant::now);
    let mut stage_started = collect_timing.then(Instant::now);
    let gxtb_one_electron_policy = gxtb_execution
        .one_electron
        .resolve_for_geometry(calc.basis.nao(), mol.periodic);
    let gxtb_scf_policy = gxtb_execution.scf.resolve_for_geometry(calc.basis.nao(), mol.periodic);
    if compute_derivatives && mol.periodic != PeriodicBoundary::None
        && mol.periodic != PeriodicBoundary::Bulk && gxtb_scf_policy.uses_resident_scf()
    {
        return Err(Error::InvalidInput(
            "resident periodic nuclear gradients require bulk Gamma-point geometry".into(),
        ));
    }
    let key = PreparationKey {
        derivatives: compute_derivatives,
        integral_cutoff,
        one_electron: gxtb_one_electron_policy,
        scf: gxtb_scf_policy,
    };
    let gamma_cpu = calc.family() == XtbFamily::Gxtb
        && mol.periodic == PeriodicBoundary::Bulk
        && gxtb_scf_policy == gxtb::scf::IterationPolicy::CpuF64
        && gxtb_one_electron_policy == gxtb::scf::OneElectronPolicy::CpuF64;
    runtime.scf.begin_run();
    if !gamma_cpu {
        runtime.derivative_context = None;
    }
    if runtime.retain_geometry && runtime.preparation.is_some_and(|saved| saved.supports(key)) {
        // User interactions may read externally controlled parameters. Retain
        // built-in geometry products, while refreshing their classical cache.
        if calc.has_interactions() {
            runtime.classical_prescf = None;
        }
        return Ok(());
    }
    runtime.preparation = None;
    runtime.derivative_context = None;
    runtime.scf.set_h0_override(None);
    runtime.scf.set_gxtb_pre_scf_components(None);
    #[cfg(feature = "webgpu")]
    let mut gxtb_webgpu_signature = None;
    #[cfg(feature = "webgpu")]
    if calc.family() == XtbFamily::Gxtb
        && (gxtb_scf_policy.uses_webgpu()
            || gxtb_one_electron_policy != gxtb::scf::OneElectronPolicy::CpuF64)
        && runtime.webgpu.is_none()
    {
        runtime.webgpu = runtime.scf.take_gxtb_webgpu_context();
    }
    if calc.family() == XtbFamily::Gxtb {
        let requested = ResponseLevel::for_nuclear_derivatives(compute_derivatives);
        let components = if let Some(prepared) = calc.prepared_gxtb_components(mol, requested)? {
            #[cfg(feature = "webgpu")]
            let has_device_one_electron = prepared.device_one_electron.is_some();
            #[cfg(not(feature = "webgpu"))]
            let has_device_one_electron = false;
            if gxtb_one_electron_policy == gxtb::scf::OneElectronPolicy::CpuF64
                && !gxtb_scf_policy.uses_resident_scf()
                && !has_device_one_electron
                && prepared.one_electron.hamiltonian.is_empty()
            {
                Arc::new(gxtb_runtime_pre_scf_components(mol, requested)?)
            } else {
                prepared
            }
        } else {
            Arc::new(gxtb_runtime_pre_scf_components(mol, requested)?)
        };
        #[cfg(feature = "webgpu")]
        {
            gxtb_webgpu_signature = Some(gxtb_prepared_identity(&components));
        }
        #[cfg(feature = "webgpu")]
        let components = if !gxtb_scf_policy.uses_resident_scf()
            && components.device_one_electron.is_some()
            && components.one_electron.hamiltonian.is_empty()
        {
            if runtime.webgpu.is_none() {
                runtime.webgpu = runtime.scf.take_gxtb_webgpu_context();
                if runtime.webgpu.is_none() {
                    runtime.webgpu = Some(
                        crate::scf::f32_native::WebGpuContext::request_blocking_with_selector(
                            gxtb_adapter,
                        )?,
                    );
                }
            }
            let context = runtime.webgpu.as_ref().expect("requested host-view context");
            let (one_electron, scf_integrals) = context.materialize_gxtb_one_electron(
                &components.acp_basis,
                components.device_one_electron.as_ref().expect("validated device geometry"),
            )?;
            let mut host_components = (*components).clone();
            host_components.one_electron = one_electron;
            host_components.scf_integrals = scf_integrals;
            Arc::new(host_components)
        } else if compute_derivatives
            && (mol.periodic != PeriodicBoundary::Bulk
                || calc.is_spin_polarized()
                || mol.num_unpaired != 0)
            && components.device_one_electron.is_some()
            && components.scf_integrals.overlap.is_empty()
        {
            if runtime.webgpu.is_none() {
                runtime.webgpu = runtime.scf.take_gxtb_webgpu_context();
                if runtime.webgpu.is_none() {
                    runtime.webgpu = Some(
                        crate::scf::f32_native::WebGpuContext::request_blocking_with_selector(
                            gxtb_adapter,
                        )?,
                    );
                }
            }
            let context = runtime.webgpu.as_ref().expect("requested host-view context");
            let overlap = context.materialize_gxtb_overlap(
                components.device_one_electron.as_ref().expect("validated device geometry"),
            )?;
            let mut host_components = (*components).clone();
            host_components.scf_integrals.overlap = overlap;
            Arc::new(host_components)
        } else {
            components
        };
        if !gxtb_scf_policy.uses_resident_scf() {
            prepare_h0(
                runtime,
                mol,
                &components,
                gxtb_one_electron_policy,
                gxtb_adapter,
            )?;
        }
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
            if gamma_cpu {
                let basis = &components.acp_basis;
                // The normal basis defines the image support of both AO metrics and H0.
                runtime.derivative_context =
                    Some(crate::xtb::h0::build_hamiltonian_derivative_context_with_cutoff(
                        mol,
                        basis,
                        basis.realspace_cutoff(None),
                    )?);
            }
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
        match calc.family() {
            XtbFamily::Gfn2 => runtime.scf.set_cn(Some(Gfn2NCoord::new(mol).get_cn(mol))),
            XtbFamily::Gxtb => runtime.scf.set_cn(None),
        }
        runtime.coord = None;
    }
    runtime
        .scf
        .prepare(mol, &calc.basis, &calc.h0, calc.gfn2_coulomb())?;
    if calc.h0.is_gxtb() {
        // SCF and final energy/derivatives must use the same configured D4
        // owner, including explicit numerical cutoff radii and switch widths.
        // The outer runtime owns the geometry cache; do not allocate a second.
        let prepared = runtime.scf.gxtb_runtime_mut().ok_or_else(|| {
            Error::InvalidInput("missing prepared g-xTB runtime for dispersion policy".into())
        })?;
        prepared.dispersion = calc.dispersion.scf_d4()
            .map(|dispersion| dispersion.rebuilt_for_geometry(mol))
            .transpose()?;
        prepared.dispersion_cache = None;
        #[cfg(feature = "webgpu")]
        { prepared.resident_d4 = None; }
        #[cfg(feature = "webgpu")]
        if gxtb_scf_policy.uses_webgpu() {
            let context = runtime.webgpu.take();
            runtime
                .scf
                .configure_gxtb_webgpu_scf_with_context(
                    gxtb_scf_policy,
                    gxtb_adapter,
                    context,
                )?;
            if let Some(signature) = gxtb_webgpu_signature {
                runtime.scf.ensure_gxtb_webgpu_geometry_signature(signature);
            }
        } else {
            runtime
                .scf
                .configure_gxtb_webgpu_scf(gxtb_scf_policy, gxtb_adapter)?;
        }
        #[cfg(not(feature = "webgpu"))]
        runtime
            .scf
            .configure_gxtb_webgpu_scf(gxtb_scf_policy, gxtb_adapter)?;
        if calc.dispersion.scf_d4().is_some() {
            runtime
                .scf
                .update_gxtb_dispersion_cache(mol, &mut runtime.dispersion_cache)?;
        }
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
    runtime.classical_prescf = None;
    runtime.preparation = Some(key);
    runtime.preparations = runtime.preparations.saturating_add(1);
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

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice};
    use nalgebra::Matrix3;

    #[test]
    fn gamma_derivative_preparation_retains_the_image_traversal() {
        let structure = Structure::new(
            vec![Element::H; 2],
            vec![[0.0; 3].into(), [1.4, 0.2, 0.1].into()],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 10.0),
            PeriodicBoundary::Bulk,
        );
        let calc = gxtb::GxtbSystem::new(&structure, ResponseLevel::Gradient).unwrap();
        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            true,
            ScfOptions::default().integral_cutoff,
        )
        .unwrap();
        runtime.retain_geometry = true;
        prepare_singlepoint_runtime(
            &mut runtime,
            &structure,
            &calc,
            true,
            ScfOptions::default().integral_cutoff,
            &gxtb::scf::ExecutionPolicy::default(),
            &gxtb::scf::AdapterSelector::default(),
        )
        .unwrap();
        assert_eq!(runtime.preparations, 1);
        let context = runtime.derivative_context.as_ref().unwrap();
        assert!(context
            .isolated_pair_matching_vector(&structure, &calc.basis, 0, 0, [10.0, 0.0, 0.0])
            .is_ok());
    }
}

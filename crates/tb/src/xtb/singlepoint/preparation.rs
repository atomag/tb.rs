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

pub(super) fn prepare_singlepoint_runtime(
    runtime: &mut SinglepointExecutionRuntime,
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    compute_derivatives: bool,
    integral_cutoff: Real,
    gxtb_execution: &gxtb::scf::ExecutionPolicy,
    gxtb_adapter: &gxtb::scf::AdapterSelector,
) -> Result<()> {
    prepare_singlepoint_runtime_overlapped(
        runtime,
        mol,
        calc,
        compute_derivatives,
        integral_cutoff,
        gxtb_execution,
        gxtb_adapter,
        false,
    )?;
    runtime.join_host_integrals()
}

/// The SCF pipeline keeps finite integrals on the device. Bulk host response
/// consumers can overlap the integral transfer with the SCF.
pub(super) fn prepare_singlepoint_runtime_overlapped(
    runtime: &mut SinglepointExecutionRuntime,
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    compute_derivatives: bool,
    integral_cutoff: Real,
    gxtb_execution: &gxtb::scf::ExecutionPolicy,
    gxtb_adapter: &gxtb::scf::AdapterSelector,
    overlap_host_integrals: bool,
) -> Result<()> {
    // Only the resident WebGPU route overlaps host integrals.
    #[cfg(not(feature = "webgpu"))]
    let _ = overlap_host_integrals;
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_RUNTIME_TIMING").is_some();
    let total_started = collect_timing.then(Instant::now);
    let mut stage_started = collect_timing.then(Instant::now);
    let gxtb_scf_policy = gxtb_execution.scf;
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
        scf: gxtb_scf_policy,
    };
    let gamma_cpu = calc.family() == XtbFamily::Gxtb
        && mol.periodic == PeriodicBoundary::Bulk
        && gxtb_scf_policy == gxtb::scf::IterationPolicy::CpuF64;
    runtime.scf.begin_run();
    if !gamma_cpu {
        runtime.derivative_context = None;
    }
    // The single-point pipeline requests overlap. Standalone fixed-density
    // response uses the host cache and has no accepted SCF device state.
    let resident_scf = calc.h0.is_gxtb() && gxtb_scf_policy.uses_resident_scf()
        && overlap_host_integrals;
    let finite_resident = resident_scf && mol.periodic == PeriodicBoundary::None;
    #[cfg(feature = "webgpu")]
    let same_d4_owner = resident_scf == runtime.scf.gxtb_runtime()
        .is_some_and(|g| g.resident_d4.is_some());
    #[cfg(not(feature = "webgpu"))]
    let same_d4_owner = true;
    if runtime.retain_geometry && same_d4_owner
        && runtime.preparation.is_some_and(|saved| saved.supports(key))
    {
        // User interactions may read externally controlled parameters. Retain
        // built-in geometry products, while refreshing their classical cache.
        if calc.has_interactions() {
            runtime.classical_prescf = None;
        }
        return Ok(());
    }
    runtime.preparation = None;
    runtime.derivative_context = None;
    runtime.scf.set_gxtb_pre_scf_components(None);
    #[cfg(feature = "webgpu")]
    let mut gxtb_webgpu_signature = None;
    #[cfg(feature = "webgpu")]
    if calc.family() == XtbFamily::Gxtb
        && gxtb_scf_policy.uses_resident_scf()
        && runtime.webgpu.is_none()
    {
        runtime.webgpu = runtime.scf.take_gxtb_webgpu_context();
    }
    if calc.family() == XtbFamily::Gxtb {
        let requested = ResponseLevel::for_nuclear_derivatives(compute_derivatives);
        // Upgrade on the same device. The generic capability upgrade builds host descriptors.
        let initial = if resident_scf {
            calc.resident_gxtb_components(mol)?
        } else {
            // The explicit response must differentiate the same EEQBC solution
            // that supplied its Mulliken integrals, including after an upgrade.
            #[cfg(feature = "webgpu")]
            let response = runtime.response_geometry.as_ref();
            #[cfg(not(feature = "webgpu"))]
            let response: Option<&Arc<PreparedSystem>> = None;
            match response {
                Some(owner) => Some(Arc::clone(owner)),
                None => calc.prepared_gxtb_components(mol, requested)?,
            }
        };
        let components = if let Some(prepared) = initial {
            #[cfg(feature = "webgpu")]
            // Finite preparation already records both forward and reverse primitives.
            let prepared = if resident_scf && !finite_resident
                && !prepared.derivative_capability.supports(requested)
            {
                let context = runtime.webgpu.as_ref().ok_or_else(|| {
                    Error::InvalidInput("resident response upgrade requires its device".into())
                })?;
                let model = Model::from_prepared_source(mol, &prepared)?;
                Arc::new(model.prepare_resident_pre_scf_components(mol, requested, context)?)
            } else {
                prepared
            };
            // CPU SCF needs host H0; a device-only resident geometry cannot serve it.
            if !gxtb_scf_policy.uses_resident_scf() && prepared.one_electron.hamiltonian.is_empty() {
                Arc::new(gxtb_runtime_pre_scf_components(mol, requested)?)
            } else {
                prepared
            }
        } else if resident_scf {
            return Err(Error::InvalidInput("missing resident g-xTB components".into()));
        } else {
            Arc::new(gxtb_runtime_pre_scf_components(mol, requested)?)
        };
        #[cfg(feature = "webgpu")]
        {
            gxtb_webgpu_signature = Some(gxtb_prepared_identity(&components));
        }
        #[cfg(feature = "webgpu")]
        let components = if compute_derivatives && !finite_resident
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
            // Derivative writers consume the overlap and the normal-basis
            // multipoles; without the latter the anisotropy adjoint recomputes them.
            let materialize_started = collect_timing.then(Instant::now);
            let readback = context.begin_gxtb_integral_readback(
                &components.acp_basis,
                components.device_one_electron.as_ref().expect("validated device geometry"),
            )?;
            #[cfg(not(target_arch = "wasm32"))]
            let spawn_overlapped = overlap_host_integrals && gxtb_scf_policy.uses_resident_scf();
            #[cfg(not(target_arch = "wasm32"))]
            let components = if spawn_overlapped {
                // The resident SCF reads only the device buffers. The staging copy
                // is already queued ahead of the SCF; decode it and clone the
                // prepared system with its host integrals while the GPU iterates.
                let owner = Arc::clone(&components);
                runtime.pending_host_integrals = Some(
                    std::thread::Builder::new()
                        .name("gxtb-host-integrals".into())
                        .spawn(move || {
                            let started = collect_timing.then(Instant::now);
                            let integrals = readback.finish(
                                &owner.acp_basis,
                                owner.device_one_electron.as_ref().expect("validated device geometry"),
                            )?;
                            let mut host_components = (*owner).clone();
                            host_components.scf_integrals = integrals;
                            if let Some(started) = started {
                                eprintln!(
                                    "DBG_RUNTIME_TIMING name=gxtb_components.overlapped_decode_clone total_ms={:.3}",
                                    1.0e3 * started.elapsed().as_secs_f64()
                                );
                            }
                            Ok(Arc::new(host_components))
                        })
                        .map_err(|error| {
                            Error::External(format!("spawn host integral decode thread: {error}"))
                        })?,
                );
                if let Some(started) = materialize_started {
                    eprintln!(
                        "DBG_RUNTIME_TIMING name=gxtb_components.readback_submit total_ms={:.3}",
                        1.0e3 * started.elapsed().as_secs_f64()
                    );
                }
                components
            } else {
                let integrals = readback.finish(
                    &components.acp_basis,
                    components.device_one_electron.as_ref().expect("validated device geometry"),
                )?;
                if let Some(started) = materialize_started {
                    eprintln!(
                        "DBG_RUNTIME_TIMING name=gxtb_components.materialize total_ms={:.3}",
                        1.0e3 * started.elapsed().as_secs_f64()
                    );
                }
                let clone_started = collect_timing.then(Instant::now);
                let mut host_components = (*components).clone();
                host_components.scf_integrals = integrals;
                let host_components = Arc::new(host_components);
                if let Some(started) = clone_started {
                    eprintln!(
                        "DBG_RUNTIME_TIMING name=gxtb_components.clone total_ms={:.3}",
                        1.0e3 * started.elapsed().as_secs_f64()
                    );
                }
                host_components
            };
            #[cfg(target_arch = "wasm32")]
            let components = {
                let _ = overlap_host_integrals;
                let integrals = readback.finish(
                    &components.acp_basis,
                    components.device_one_electron.as_ref().expect("validated device geometry"),
                )?;
                if let Some(started) = materialize_started {
                    eprintln!(
                        "DBG_RUNTIME_TIMING name=gxtb_components.materialize total_ms={:.3}",
                        1.0e3 * started.elapsed().as_secs_f64()
                    );
                }
                let clone_started = collect_timing.then(Instant::now);
                let mut host_components = (*components).clone();
                host_components.scf_integrals = integrals;
                let host_components = Arc::new(host_components);
                if let Some(started) = clone_started {
                    eprintln!(
                        "DBG_RUNTIME_TIMING name=gxtb_components.clone total_ms={:.3}",
                        1.0e3 * started.elapsed().as_secs_f64()
                    );
                }
                host_components
            };
            components
        } else {
            components
        };
        if let Some(started) = stage_started.replace(Instant::now()) {
            eprintln!(
                "DBG_RUNTIME_TIMING name=gxtb_components total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        runtime.scf.set_cn((!finite_resident).then(|| {
            components.state.coordination_numbers().internal().to_vec()
        }));
        if compute_derivatives && !finite_resident {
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
    let host_d4 = !resident_scf || diagnostic_env_var_os!("TB_DEBUG_RESIDENT_PARITY").is_some();
    let source = &calc.dispersion;
    let dispersion_request = compute_derivatives || gxtb_scf_policy.uses_resident_scf();
    #[cfg(feature = "webgpu")]
    let device_source = resident_scf.then(|| source.resident()).transpose()?;
    let d4 = {
        let SinglepointExecutionRuntime {
            scf,
            dispersion_cache,
            #[cfg(feature = "webgpu")]
            response_geometry,
            ..
        } = &mut *runtime;
        let host_model = |cache: &mut ContainerCache| -> Result<Option<crate::disp::d4::D4Dispersion>> {
            let started = collect_timing.then(Instant::now);
            let dispersion = source.host_scf_model(mol)?;
            if let Some(dispersion) = dispersion.as_ref() {
                dispersion.update_for_request(mol, cache, dispersion_request)?;
            }
            if let Some(started) = started {
                eprintln!(
                    "DBG_RUNTIME_TIMING name=scf_prepare.d4_thread total_ms={:.3} resident_prebuilt=false",
                    1.0e3 * started.elapsed().as_secs_f64(),
                );
            }
            Ok(dispersion)
        };
        if finite_resident {
            #[cfg(feature = "webgpu")]
            scf.prepare_finite_resident(mol)?;
            #[cfg(not(feature = "webgpu"))]
            return Err(Error::InvalidInput("resident molecular SCF requires WebGPU".into()));
            #[cfg(feature = "webgpu")]
            if host_d4 { host_model(dispersion_cache)? } else { None }
        } else {
            let mut prepare = || {
                let (basis, h0) = calc.host_hamiltonian()?;
                #[cfg(feature = "webgpu")]
                let basis = response_geometry.as_ref().map_or(basis, |p| &p.acp_basis);
                scf.prepare_with_dispersion(mol, basis, h0, calc.gfn2_coulomb(), || None)
            };
            if !calc.h0.is_gxtb() || !host_d4 {
                prepare()?;
                None
            } else if cfg!(target_arch = "wasm32") {
                // Browser workers cannot spawn native threads for D4 preparation.
                prepare()?;
                host_model(dispersion_cache)?
            } else {
                std::thread::scope(|scope| -> Result<_> {
                    let d4 = scope.spawn(move || host_model(dispersion_cache));
                    prepare()?;
                    d4.join().unwrap_or_else(|payload| std::panic::resume_unwind(payload))
                })?
            }
        }
    };
    if calc.h0.is_gxtb() {
        // Both consumers use the calculator's damping, cutoffs and switch widths.
        if !host_d4 {
            runtime.dispersion_cache = ContainerCache::new();
        }
        let prepared = runtime.scf.gxtb_runtime_mut().ok_or_else(|| {
            Error::InvalidInput("missing prepared g-xTB runtime for dispersion policy".into())
        })?;
        prepared.dispersion = d4;
        prepared.dispersion_cache = None;
        #[cfg(feature = "webgpu")]
        if gxtb_scf_policy.uses_resident_scf() {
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
            // A cold runtime can acquire its first device during configuration.
            if resident_scf {
                let prepared = runtime.scf.gxtb_runtime_mut().ok_or_else(|| {
                    Error::InvalidInput("missing resident g-xTB runtime".into())
                })?;
                if prepared.resident_d4.is_none() {
                    let context = prepared.webgpu.as_ref().ok_or_else(|| {
                        Error::InvalidInput("resident D4 requires the SCF device".into())
                    })?;
                    let model = device_source.ok_or_else(|| {
                        Error::InvalidInput("resident g-xTB requires D4S-rev".into())
                    })?;
                    prepared.resident_d4 = Some(if finite_resident {
                        context.finite_scf_dispersion(mol, model, compute_derivatives)?
                    } else {
                        let components = prepared.pre_scf_components.as_deref().ok_or_else(|| {
                            Error::InvalidInput("missing periodic D4 geometry".into())
                        })?;
                        crate::scf::f32_native::ScfDispersion::Bulk(
                            crate::scf::f32_native::PeriodicD4::new(
                                context, &prepared.model, components, mol, model,
                            )?,
                        )
                    });
                }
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

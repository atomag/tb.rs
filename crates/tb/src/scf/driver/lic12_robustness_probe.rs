// Opt-in, bounded native level-shift continuation. Never a default SCF policy.

fn lic12_probe_density_energy(s: &Structure, density: &Array2<f64>) -> f64 {
    let s = s.central_cell_canonicalized().unwrap();
    let (basis, h0, mut prepared) = prepare_gxtb_trace_state(&s);
    lic12_probe_functional(&s, &basis, &h0, &mut prepared, density, false).1
}

fn lic12_probe_functional(s: &Structure, basis: &BasisSet, h0: &CoreHamiltonian,
    prepared: &mut PreparedSinglepointScfState, density: &Array2<f64>, need_fock: bool)
    -> (ElectronicState, f64, Option<Array2<f64>>) {
    let runtime = prepared.runtime_view_mut().unwrap();
    let geometry = runtime.geometry.unwrap();
    let PreparedMethodScfRuntimeMut::Gxtb(gxtb) = runtime.method else { panic!("gxtb") };
    let wfn = gxtb.model.fixed_density_wavefunction_from_density_channels(
        &s, &basis, &geometry.integrals, &[density.clone()]).unwrap();
    let mut hooks = GxtbScfHooks::new(
        &gxtb.aes, &mut gxtb.shell_tb_runtime, &gxtb.spin_polarization,
        gxtb.pre_scf_components.as_deref(), &gxtb.model, &mut gxtb.model_cache,
        crate::xtb::gxtb::scf::IterationPolicy::CpuF64,
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
        None,
    );
    let mut multipole_input = crate::coulomb::multipole::MultipoleInputScratch::default();
    let energy = evaluate_wavefunction_scf_energy(
        1, &wfn, &s, &basis, &geometry.integrals.overlap, &geometry.h0_matrix,
        &h0, None, None, None, &mut hooks, runtime.cn, None, None, true,
        0.0, gxtb.dispersion.as_ref(), gxtb.dispersion_cache.as_mut(), None,
        &mut multipole_input, None, None,
        gxtb.dense_fock.as_mut().map(|f| f.as_mut() as &mut dyn DenseFockContribution),
        None, None,
    ).unwrap();
    let fock = if need_fock {
        let mut raw = build_raw_focks_for_wavefunction_with_method_hooks(
            &wfn, h0, false, true, s, basis, geometry.h0_matrix,
            &geometry.integrals.overlap, geometry.integrals, geometry.sparse_kernel_cache,
            None, None, None, &mut hooks, runtime.cn, None, None, None, true,
            gxtb.dispersion.as_ref(), None, gxtb.dispersion_cache.as_mut(), None).unwrap();
        if let Some(dense) = gxtb.dense_fock.as_mut() {
            add_dense_fock_contribution_to_channels(dense.as_mut(), s, basis,
                &geometry.integrals.overlap, &wfn.density, 1,
                wfn.qsh.first().map(|q|q.view()), None, &mut raw.focks).unwrap();
        }
        let mut f = raw.focks.remove(0);
        for i in 0..f.nrows() { for j in i+1..f.ncols() { f[[j,i]]=f[[i,j]]; } }
        Some(f)
    } else { None };
    (wfn, energy, fock)
}

#[test]
#[ignore = "explicit fixed-density functional/Fock consistency gate"]
fn doubled_lic12_energy_fock_directional_derivative() {
    use serde_json::json;
    let s = lic12_native_probe_structure();
    let a = lic12_native_probe_stage(&s, None, None, 8);
    let b = lic12_native_probe_stage(&s, Some(a.wavefunction.clone()), None, 1);
    let pa = &a.wavefunction.density[0];
    let pb = &b.wavefunction.density[0];
    let direction = pb - pa;
    let calc = crate::xtb::Gxtb::default().prepare(s.clone()).unwrap();
    let options = crate::xtb::ScfOptions::default();
    let mut rows = Vec::new();
    for t in [0.0, 0.5, 1.0] {
        let p = pa + &direction.mapv(|v| t*v);
        let ledger = calc.fixed_density_full_ledger_from_density(p.view(), &options).unwrap();
        let fock = &ledger.matrices.hamiltonian.as_ref().unwrap()[0];
        let analytic: f64 = fock.iter().zip(direction.iter()).map(|(f,d)|f*d).sum();
        let energy = lic12_probe_density_energy(&s, &p);
        for h in [1e-3, 3e-4, 1e-4] {
            let plus = lic12_probe_density_energy(&s, &(&p + &direction.mapv(|v| h*v)));
            let minus = lic12_probe_density_energy(&s, &(&p - &direction.mapv(|v| h*v)));
            let numeric = (plus-minus)/(2.0*h);
            rows.push(json!({"t":t,"h":h,"energy":energy,"analytic":analytic,
                "numeric":numeric,"error":numeric-analytic}));
        }
    }
    let reconstructed_a = lic12_probe_density_energy(&s, pa);
    let reconstructed_b = lic12_probe_density_energy(&s, pb);
    let report = json!({"rows":rows,
        "energy_reconstruction_errors":[reconstructed_a-a.energy,reconstructed_b-b.energy],
        "direction_norm":direction.iter().map(|v| v*v).sum::<f64>().sqrt()});
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),
        serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    println!("{report}");
    assert!((reconstructed_a-a.energy).abs()<1e-9 && (reconstructed_b-b.energy).abs()<1e-9,
        "fixed-density energy must reproduce native physical functional");
    for row in rows.iter().filter(|r| r["h"].as_f64().unwrap()==1e-4) {
        assert!(row["error"].as_f64().unwrap().abs()<2e-6, "energy/Fock derivative mismatch: {row}");
    }
}

fn lic12_native_probe_structure() -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/lic12.poscar");
    let primitive = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    let mut cell = primitive.lattice.as_ref().unwrap().vectors;
    let shift = cell.column(0).into_owned();
    let mut positions = primitive.positions.clone();
    positions.extend(primitive.positions.iter().map(|p| p + shift));
    let mut elements = primitive.elements.clone();
    elements.extend_from_slice(&primitive.elements);
    cell.column_mut(0).scale_mut(2.0);
    Structure::new(elements, positions)
        .unwrap()
        .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk)
}

fn lic12_native_probe_stage(
    structure: &Structure,
    initial: Option<ElectronicState>,
    shift: Option<f64>,
    cycles: usize,
) -> ScfResult {
    lic12_native_probe_stage_with_trah(structure, initial, shift, cycles, false)
}

fn lic12_native_probe_stage_with_trah(
    structure: &Structure, initial: Option<ElectronicState>, shift: Option<f64>,
    cycles: usize, trah: bool,
) -> ScfResult {
    lic12_native_probe_stage_with_gradient(structure,initial,shift,cycles,trah,None)
}

fn lic12_native_probe_stage_with_gradient(
    structure: &Structure, initial: Option<ElectronicState>, shift: Option<f64>,
    cycles: usize, trah: bool, gradient_tolerance: Option<f64>,
) -> ScfResult {
    let system =
        crate::xtb::gxtb::GxtbSystem::new(structure, crate::xtb::gxtb::ResponseLevel::Gradient)
            .unwrap();
    let components = system
        .prepared_components(structure, crate::xtb::gxtb::ResponseLevel::Energy)
        .unwrap()
        .unwrap();
    let canonical = structure.central_cell_canonicalized().unwrap();
    let structure = &canonical;
    let basis = &system.basis;
    let h0 = &system.h0;
    let mut prepared = PreparedSinglepointScfState::default();
    prepared.set_cn(Some(
        components.state.coordination_numbers().internal().to_vec(),
    ));
    prepared.set_gxtb_pre_scf_components(Some(components));
    prepared.prepare(structure, basis, h0, None).unwrap();
    prepared
        .set_gxtb_self_consistent_dispersion(Some(D4Dispersion::from_gxtb(structure)), structure)
        .unwrap();
    let mut settings = ScfSettings::default();
    settings.convergence.max_iter = cycles;
    settings.convergence.energy = 1e-10;
    settings.convergence.density = 1e-8;
    settings.temperature = 0.0;
    settings.level_shift = shift;
    let spin = initial.as_ref().is_some_and(|w| w.nspin == 2)
        .then(|| SpinPolarization::new(structure, basis));
    settings.restart_wfn = initial;
    settings.collect_macrocycle_traces = trah;
    if trah {
        settings.trah.enabled = true;
        settings.trah.max_reduced_dimension = 6;
        settings.trah.min_tol_micro = 1e-8;
        settings.trah.randomize = false;
        settings.trah.trust_radius = 0.4;
        if let Some(tolerance)=gradient_tolerance {settings.trah.gradient_tolerance=tolerance;}
    }
    run_prepared_coulomb_scf(
        structure,
        &basis,
        &h0,
        None,
        spin.as_ref(),
        &mut settings,
        &mut prepared,
        None,
        None,
        None,
        None,
    )
    .unwrap()
}

fn lic12_native_probe_report(result: &ScfResult) -> serde_json::Value {
    use serde_json::json;
    json!({"status":format!("{:?}",result.status),"iterations":result.iterations,
        "electronic_energy":result.energy,"delta_e":result.delta_e,"residual":result.delta_p,
        "strict":result.delta_e.abs()<1e-10 && result.delta_p<1e-8,
        "kt":result.wavefunction.kt,"nspin":result.wavefunction.nspin,
        "nel":result.wavefunction.nel,
        "trace":result.info.convergence_history.iter().zip(&result.info.energy_history)
            .map(|(p,e)|json!({"iteration":p.iteration,"energy":e,
                "delta_e":p.delta_energy,"residual":p.density_rmsd,
                "orbital_gradient":p.orbital_gradient})).collect::<Vec<_>>()})
}

fn lic12_native_stationarity(s: &Structure, state: &ElectronicState) -> serde_json::Value {
    use serde_json::json;
    let calc = crate::xtb::Gxtb::default().prepare(s.clone()).unwrap();
    let options = crate::xtb::ScfOptions {
        energy_threshold: 1e-10,
        density_threshold: 1e-8,
        ..Default::default()
    };
    let matrices = calc
        .fixed_density_full_ledger(state, &options)
        .unwrap()
        .matrices;
    let n = matrices.overlap.nrows();
    let overlap = nalgebra::DMatrix::from_fn(n, n, |i, j| matrices.overlap[[i, j]]);
    let fock = &matrices.hamiltonian.as_ref().unwrap()[0];
    let f = nalgebra::DMatrix::from_fn(n, n, |i, j| fock[[i, j]]);
    let p = nalgebra::DMatrix::from_fn(n, n, |i, j| state.density[0][[i, j]]);
    let seig = nalgebra::linalg::SymmetricEigen::new(overlap.clone());
    let mut x = seig.eigenvectors;
    for i in 0..n {
        x.column_mut(i).scale_mut(1.0 / seig.eigenvalues[i].sqrt());
    }
    let eig = nalgebra::linalg::SymmetricEigen::new(x.transpose() * &f * &x);
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));
    let nocc = state.focc[0].iter().rposition(|&o| o > 1e-8).unwrap() + 1;
    assert_eq!(nocc, 49);
    let c = &x * eig.eigenvectors;
    let occ = nalgebra::DMatrix::from_fn(n, nocc, |i, j| c[(i, order[j])]);
    let next = 2.0 * &occ * occ.transpose();
    let physical_occupations = c.transpose() * &overlap * &p * &overlap * &c;
    let outside_aufbau: f64 = order[nocc..]
        .iter()
        .map(|&i| physical_occupations[(i, i)])
        .sum();
    let frontier = ((nocc-3)..(nocc+3)).map(|rank| {
        let index = order[rank];
        json!({"rank_one_based":rank+1,"energy":eig.eigenvalues[index],"occupation":physical_occupations[(index,index)]})
    }).collect::<Vec<_>>();
    let commutator = &f * &p * &overlap - &overlap * &p * &f;
    let delta = x.transpose() * &overlap * (next - &p) * &overlap * &x;
    json!({"commutator_max":commutator.iter().copied().map(f64::abs).fold(0.0_f64,f64::max),
        "metric_aufbau_projector_delta":delta.norm(),
        "electrons_outside_aufbau_support":outside_aufbau,"physical_frontier":frontier,
        "gap":eig.eigenvalues[order[nocc]]-eig.eigenvalues[order[nocc-1]]})
}

#[test]
#[ignore = "explicit diagnostic; GXTBTB_NATIVE_SHIFT and GXTBTB_OUTPUT; 250 total SCF cycles per attempt"]
fn doubled_lic12_native_level_shift_continuation() {
    use serde_json::json;
    use std::sync::{Arc, Mutex};
    let shift: f64 = std::env::var("GXTBTB_NATIVE_SHIFT")
        .unwrap()
        .parse()
        .unwrap();
    assert!(shift.is_finite() && shift >= 0.0);
    let s = lic12_native_probe_structure();
    // Establish identical public/native physical operators before using the
    // low-level shift control. No D4 or classical potential hook is disabled.
    let public_trace = Arc::new(Mutex::new(Vec::new()));
    let collected = public_trace.clone();
    let options = crate::xtb::ScfOptions {
        energy_threshold: 1e-10,
        density_threshold: 1e-8,
        max_iterations: 8,
        scf_progress: Some(crate::scf::ScfProgressCallback::new(move |p| {
            collected.lock().unwrap().push((p.energy, p.density_rmsd));
        })),
        ..Default::default()
    };
    let mut public = crate::xtb::Gxtb::default().prepare(s.clone()).unwrap();
    public.energy(&options).unwrap();
    let native = lic12_native_probe_stage(&s, None, None, 8);
    let trace = public_trace.lock().unwrap();
    let mut parity = 0.0_f64;
    for (i, (e, r)) in trace.iter().enumerate() {
        parity = parity.max((e - native.info.energy_history[i]).abs());
        parity = parity.max((r - native.info.convergence_history[i].density_rmsd).abs());
    }
    let output = PathBuf::from(std::env::var("GXTBTB_OUTPUT").unwrap());
    if parity > 1e-11 {
        fs::write(
            &output,
            serde_json::to_string_pretty(&json!({
            "blocked":"public/native operator trajectory mismatch","max_difference":parity,
            "public":*trace,"native":lic12_native_probe_report(&native)}))
            .unwrap(),
        )
        .unwrap();
        panic!("native/public physical trajectory mismatch {parity:e}");
    }
    drop(trace);
    let binary = std::env::current_exe().unwrap();
    use sha2::{Digest, Sha256};
    let mut report = json!({"shift_hartree":shift,"temperature":0.0,
        "max_attempt_iterations":250,"public_native_first8_max_difference":parity,
        "binary_sha256":format!("{:x}",Sha256::digest(fs::read(binary).unwrap()))});
    let final_result = if shift == 0.0 {
        lic12_native_probe_stage(&s, None, None, 250)
    } else {
        let shifted = lic12_native_probe_stage(&s, None, Some(shift), 100);
        report["shifted"] = lic12_native_probe_report(&shifted);
        report["shifted_stationarity"] = lic12_native_stationarity(&s, &shifted.wavefunction);
        let remaining = 250 - shifted.iterations;
        lic12_native_probe_stage(&s, Some(shifted.wavefunction), None, remaining)
    };
    report["unshifted"] = lic12_native_probe_report(&final_result);
    report["unshifted_stationarity"] = lic12_native_stationarity(&s, &final_result.wavefunction);
    if final_result.delta_e.abs() < 1e-10 && final_result.delta_p < 1e-8 {
        let mut cert = crate::xtb::Gxtb::default().prepare(s.clone()).unwrap();
        cert.replace_state(final_result.wavefunction.clone())
            .unwrap();
        let cert_opts = crate::xtb::ScfOptions {
            energy_threshold: 1e-10,
            density_threshold: 1e-8,
            max_iterations: 32,
            ..Default::default()
        };
        let certified = cert.energy(&cert_opts).unwrap();
        report["independent_unshifted_restart"] = json!({"converged":certified.convergence.converged,
            "iterations":certified.convergence.iterations,"energy":certified.total,
            "stationarity":lic12_native_stationarity(&s,cert.state().unwrap().unwrap())});
    }
    fs::write(
        &output,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    println!(
        "{}",
        json!({"report":output,"shift":shift,"unshifted":report["unshifted"],
        "stationarity":report["unshifted_stationarity"]})
    );
}

#[test]
#[ignore = "explicit ODA warm-start diagnostic; 250 total cycles including unshifted terminal"]
fn doubled_lic12_opt_in_oda_continuation() {
    use serde_json::json;
    let started = std::time::Instant::now();
    let s = lic12_native_probe_structure().central_cell_canonicalized().unwrap();
    let initial = lic12_native_probe_stage(&s, None, None, 1);
    let (basis,h0,mut prepared) = prepare_gxtb_trace_state(&s);
    let overlap = &prepared.geometry().unwrap().integrals.overlap;
    let n = overlap.nrows();
    let seig = nalgebra::linalg::SymmetricEigen::new(nalgebra::DMatrix::from_fn(n,n,|i,j|overlap[[i,j]]));
    let mut x = seig.eigenvectors;
    for i in 0..n { x.column_mut(i).scale_mut(1.0/seig.eigenvalues[i].sqrt()); }
    let mut p = initial.wavefunction.density[0].clone();
    let mut evaluations = 0;
    let mut rows = Vec::new();
    let mut state = initial.wavefunction;
    let mut maximum_fock_difference = 0.0_f64;
    let reference = crate::xtb::Gxtb::default().prepare(s.clone()).unwrap();
    for cycle in 1..=99 {
        let (wfn, energy, f) = lic12_probe_functional(&s,&basis,&h0,&mut prepared,&p,true);
        evaluations += 1;
        state=wfn;
        let f=f.unwrap();
        if cycle==1 {
            let ledger=reference.fixed_density_full_ledger_from_density(p.view(),&crate::xtb::ScfOptions::default()).unwrap();
            maximum_fock_difference=max_abs_matrix_diff(&f,&ledger.matrices.hamiltonian.unwrap()[0]);
            assert!(maximum_fock_difference<1e-10,"ODA/full-ledger Fock mismatch");
        }
        let fmat=nalgebra::DMatrix::from_fn(n,n,|i,j|f[[i,j]]);
        let eig=nalgebra::linalg::SymmetricEigen::new(x.transpose()*fmat*&x);
        let mut order=(0..n).collect::<Vec<_>>();
        order.sort_by(|&i,&j|eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));
        let c=&x*eig.eigenvectors;
        let occ=nalgebra::DMatrix::from_fn(n,49,|i,j|c[(i,order[j])]);
        let qmat=2.0*&occ*occ.transpose();
        let q=Array2::from_shape_fn((n,n),|(i,j)|qmat[(i,j)]);
        let direction=&q-&p;
        let slope:f64=f.iter().zip(direction.iter()).map(|(f,d)|f*d).sum();
        let (_,endpoint,_) = lic12_probe_functional(&s,&basis,&h0,&mut prepared,&q,false);
        evaluations+=1;
        let curvature=2.0*(endpoint-energy-slope);
        let mut alpha=if curvature>0.0 {(-slope/curvature).clamp(0.0,1.0)} else {1.0};
        let mut accepted=None;
        let mut line_evaluations=0;
        for _ in 0..12 {
            let trial=&p+&direction.mapv(|v|alpha*v);
            let (w,e,_) = lic12_probe_functional(&s,&basis,&h0,&mut prepared,&trial,false);
            evaluations+=1;line_evaluations+=1;
            if e<=energy+1e-13 { accepted=Some((trial,w,e)); break; }
            alpha*=0.5;
        }
        let Some((trial,w,e))=accepted else {panic!("ODA line search failed")};
        let residual=direction.iter().map(|v|v*v).sum::<f64>().sqrt();
        rows.push(json!({"cycle":cycle,"energy":energy,"trial_energy":e,"slope":slope,
            "alpha":alpha,"projector_delta":residual,"line_evaluations":line_evaluations}));
        p=trial;state=w;
    }
    let oda_stationarity=lic12_native_stationarity(&s,&state);
    let smat=nalgebra::DMatrix::from_fn(n,n,|i,j|prepared.geometry().unwrap().integrals.overlap[[i,j]]);
    let pmat=nalgebra::DMatrix::from_fn(n,n,|i,j|p[[i,j]]);
    let metric_p=x.transpose()*&smat*pmat*&smat*&x;
    let idempotency=(&metric_p*&metric_p-2.0*&metric_p).norm();
    let mut natural=nalgebra::linalg::SymmetricEigen::new(metric_p).eigenvalues.iter().copied().collect::<Vec<_>>();
    natural.sort_by(|a,b|b.total_cmp(a));
    let final_result=lic12_native_probe_stage(&s,Some(state),None,150);
    let stationarity=lic12_native_stationarity(&s,&final_result.wavefunction);
    let mut report=json!({"warmup_native_cycles":1,"oda_cycles":99,"terminal_budget":150,
        "functional_evaluations":evaluations,"fock_evaluations":99,
        "oda_stationarity":oda_stationarity,"oda_idempotency_norm":idempotency,
        "oda_natural_occupations":natural,
        "maximum_initial_full_ledger_fock_difference":maximum_fock_difference,
        "elapsed_seconds":started.elapsed().as_secs_f64(),"oda_trace":rows,
        "unshifted":lic12_native_probe_report(&final_result),"stationarity":stationarity,
        "accepted":false});
    if final_result.delta_e.abs()<1e-10 && final_result.delta_p<1e-8
        && stationarity["commutator_max"].as_f64().unwrap()<1e-8
        && stationarity["metric_aufbau_projector_delta"].as_f64().unwrap()<1e-8 {
        let restart=lic12_native_probe_stage(&s,Some(final_result.wavefunction.clone()),None,32);
        let st=lic12_native_stationarity(&s,&restart.wavefunction);
        report["independent_unshifted_restart"]=lic12_native_probe_report(&restart);
        report["restart_stationarity"]=st.clone();
        report["accepted"]=json!(restart.delta_e.abs()<1e-10 && restart.delta_p<1e-8
            && st["commutator_max"].as_f64().unwrap()<1e-8
            && st["metric_aufbau_projector_delta"].as_f64().unwrap()<1e-8);
    }
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),
        serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    println!("ODA accepted={} elapsed={}",report["accepted"],report["elapsed_seconds"]);
}

#[test]
#[ignore = "explicit idempotent orbital gradient and complete-method Hessian-vector gate"]
fn doubled_lic12_orbital_derivative_gate() {
    use serde_json::json;
    let started=std::time::Instant::now();
    let s=lic12_native_probe_structure().central_cell_canonicalized().unwrap();
    let native=lic12_native_probe_stage(&s,None,None,8);
    let wfn=&native.wavefunction;
    let occupations=vec![wfn.logical_occupation(0).unwrap()];
    let (basis,h0,mut prepared)=prepare_gxtb_trace_state(&s);
    let (_,energy,fock)=lic12_probe_functional(&s,&basis,&h0,&mut prepared,&wfn.density[0],true);
    let focks=vec![fock.unwrap()];
    let problem=OrbitalRotationProblem::build(&focks,&wfn.coeff,&wfn.emo,&occupations,1,1e-6).unwrap();
    let mut directions=Vec::new();
    let largest=problem.gradient.iter().enumerate().max_by(|a,b|a.1.abs().total_cmp(&b.1.abs())).unwrap().0;
    let mut single=Array1::zeros(problem.layout.len());single[largest]=1.0;directions.push(single);
    let mut mixed=Array1::from_shape_fn(problem.layout.len(),|i|((i*17+3) as f64).sin());
    let norm=vector_norm(mixed.view());mixed.mapv_inplace(|v|v/norm);directions.push(mixed);
    let mut rows=Vec::new();
    for (index,direction) in directions.iter().enumerate() {
        let sigma={
            let runtime=prepared.runtime_view_mut().unwrap();
            let geometry=runtime.geometry.unwrap();
            let PreparedMethodScfRuntimeMut::Gxtb(gxtb)=runtime.method else {panic!("gxtb")};
            let hooks=GxtbScfHooks::new(&gxtb.aes,&mut gxtb.shell_tb_runtime,
                &gxtb.spin_polarization,gxtb.pre_scf_components.as_deref(),
                &gxtb.model,&mut gxtb.model_cache,
                crate::xtb::gxtb::scf::IterationPolicy::CpuF64,
                #[cfg(all(feature="webgpu",not(target_arch="wasm32")))] None);
            let mut response=ScfAoSigmaResponse::new_with_method_hooks(
                wfn,&h0,false,true,&s,&basis,&geometry.integrals.overlap,geometry.integrals,
                geometry.sparse_kernel_cache,geometry.mulliken_projection_cache,
                None,None,&hooks,runtime.cn,None,None,None,true,gxtb.dispersion.as_ref(),None,
                gxtb.dense_fock.as_mut().map(|f|f.as_mut() as &mut dyn DenseFockContribution),
                0.0,None).unwrap();
            let rf=response.response_focks(&problem,direction.view()).unwrap();
            problem.sigma_from_response_focks(direction.view(),&rf).unwrap()
        };
        for h in [1e-3,3e-4,1e-4] {
            let mut energies=Vec::new();let mut gradients=Vec::new();
            for sign in [-1.0,1.0] {
                let step=direction.mapv(|v|sign*h*v);
                let c=crate::scf::orbital_rotation::apply_orbital_rotation(
                    &wfn.coeff,&problem.layout,step.view(),1,ScfTrahOrbitalUpdate::Cayley).unwrap();
                let mut p=Array2::zeros(wfn.density[0].dim());
                for k in 0..c[0].ncols() {
                    let o=occupations[0][k];
                    if o.abs()<1e-8 {continue;}
                    for i in 0..p.nrows() {for j in 0..p.ncols(){p[[i,j]]+=o*c[0][[i,k]]*c[0][[j,k]];}}
                }
                let (_,e,f)=lic12_probe_functional(&s,&basis,&h0,&mut prepared,&p,true);
                energies.push(e);
                gradients.push(OrbitalRotationProblem::build(&[f.unwrap()],&c,&wfn.emo,&occupations,1,1e-6).unwrap().gradient);
            }
            let numeric_gradient=(energies[1]-energies[0])/(2.0*h);
            let analytic_gradient=problem.gradient.dot(direction);
            let numeric_sigma=(&gradients[1]-&gradients[0]).mapv(|v|v/(2.0*h));
            let sigma_error=(&numeric_sigma-&sigma).iter().copied().map(f64::abs).fold(0.0,f64::max);
            rows.push(json!({"direction":index,"h":h,"gradient":analytic_gradient,
                "numeric_gradient":numeric_gradient,"gradient_error":numeric_gradient-analytic_gradient,
                "sigma_max_error":sigma_error,"sigma_norm":vector_norm(sigma.view()),
                "energy_curvature":(energies[1]+energies[0]-2.0*energy)/(h*h),
                "sigma_curvature":sigma.dot(direction)}));
        }
    }
    let report=json!({"rows":rows,"initial_energy":energy,"gradient_norm":problem.gradient_norm(),
        "rotation_dimension":problem.layout.len(),"elapsed_seconds":started.elapsed().as_secs_f64()});
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    println!("{report}");
    for r in rows.iter().filter(|r|r["h"].as_f64().unwrap()==1e-4) {
        assert!(r["gradient_error"].as_f64().unwrap().abs()<2e-7,"physical orbital energy gradient mismatch: {r}");
        assert!(r["sigma_max_error"].as_f64().unwrap()<2e-6,"complete-method sigma mismatch: {r}");
    }
}

#[test]
#[ignore = "explicit bounded existing-TRAH continuation; unchanged physical acceptance"]
fn doubled_lic12_opt_in_trah_continuation() {
    use serde_json::json;
    let start=std::time::Instant::now();
    let s=lic12_native_probe_structure();
    reset_trah_ao_sigma_response_calls();
    reset_trah_ao_sigma_fd_fock_builds();
    let trah=lic12_native_probe_stage_with_trah(&s,None,None,200,true);
    let calls=trah_ao_sigma_response_calls();
    let fd_builds=trah_ao_sigma_fd_fock_builds();
    let trah_report=lic12_native_probe_report(&trah);
    let trah_stationarity=lic12_native_stationarity(&s,&trah.wavefunction);
    let remaining=250-trah.iterations;
    let final_result=lic12_native_probe_stage(&s,Some(trah.wavefunction),None,remaining);
    let terminal_stationarity=lic12_native_stationarity(&s,&final_result.wavefunction);
    let mut report=json!({"policy":{"trah_budget":200,"terminal_budget":remaining,
        "temperature":0.0,"energy_tolerance":1e-10,"residual_tolerance":1e-8,
        "max_reduced_dimension":6,"min_tol_micro":1e-8,"trust_radius":0.4,"randomize":false},
        "trah":trah_report,"trah_stationarity":trah_stationarity,
        "ao_sigma_calls":calls,"ao_sigma_fd_fock_builds":fd_builds,
        "unshifted":lic12_native_probe_report(&final_result),
        "stationarity":terminal_stationarity,"elapsed_seconds":start.elapsed().as_secs_f64(),
        "accepted":false});
    if final_result.delta_e.abs()<1e-10 && final_result.delta_p<1e-8
        && terminal_stationarity["commutator_max"].as_f64().unwrap()<1e-8
        && terminal_stationarity["metric_aufbau_projector_delta"].as_f64().unwrap()<1e-8 {
        let restart=lic12_native_probe_stage(&s,Some(final_result.wavefunction.clone()),None,32);
        let st=lic12_native_stationarity(&s,&restart.wavefunction);
        report["independent_unshifted_restart"]=lic12_native_probe_report(&restart);
        report["restart_stationarity"]=st.clone();
        report["accepted"]=json!(restart.delta_e.abs()<1e-10 && restart.delta_p<1e-8
            && st["commutator_max"].as_f64().unwrap()<1e-8
            && st["metric_aufbau_projector_delta"].as_f64().unwrap()<1e-8);
    }
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    println!("TRAH accepted={} elapsed={}",report["accepted"],report["elapsed_seconds"]);
}

#[test]
#[ignore = "explicit KDIIS particle-number and physical-stationarity regression"]
fn doubled_lic12_kdiis_particle_number() {
    use serde_json::json;
    let s=lic12_native_probe_structure();
    let mut calc=crate::xtb::Gxtb::default().prepare(s.clone()).unwrap();
    let mut options=crate::xtb::ScfOptions {
        energy_threshold:1e-10,density_threshold:1e-8,max_iterations:250,..Default::default()
    };
    options.kdiis.enabled=true;
    let result=calc.energy(&options).unwrap();
    let state=calc.state().unwrap().unwrap();
    let ledger=calc.fixed_density_full_ledger(state,&options).unwrap();
    let electrons:f64=state.density[0].iter().zip(ledger.matrices.overlap.iter()).map(|(p,s)|p*s).sum();
    let report=json!({"converged":result.convergence.converged,"iterations":result.convergence.iterations,
        "energy":result.total,"density_electrons":electrons,"nominal_electrons":state.nel.iter().sum::<f64>(),
        "raw_occupation_sums":state.focc.iter().map(|o|o.sum()).collect::<Vec<_>>(),
        "physical_stationarity":lic12_native_stationarity(&s,state)});
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    println!("{report}");
    assert!((electrons-state.nel.iter().sum::<f64>()).abs()<1e-8,"KDIIS must preserve electron number");
}

#[test]
#[ignore = "exact same-density main-driver versus full physical Fock boundary"]
fn doubled_lic12_trah_same_density_fock_gate() {
    use serde_json::json;
    let s=lic12_native_probe_structure();
    let result=lic12_native_probe_stage_with_trah(&s,None,None,3,true);
    let calc=crate::xtb::Gxtb::default().prepare(s.clone()).unwrap();
    let (basis,_,prepared)=prepare_gxtb_trace_state(&s);
    let gxtb=prepared.gxtb_runtime().unwrap();
    let mut rows=Vec::new();
    for trace in result.info.macrocycle_traces.iter().skip(1) {
        let p=&trace.source_density[0];
        let ledger=calc.fixed_density_full_ledger_from_density(p.view(),&crate::xtb::ScfOptions::default()).unwrap();
        let f=&ledger.matrices.hamiltonian.as_ref().unwrap()[0];
        let raw=&trace.raw_fock[0];
        let rebuilt=gxtb.model.fixed_density_wavefunction_from_density_channels(
            &s,&basis,prepared.geometry().unwrap().integrals,&[p.clone()]).unwrap();
        let qdiff=trace.source_shell_charges[0].iter().zip(rebuilt.qsh[0].iter()).map(|(a,b)|(a-b).abs()).fold(0.0,f64::max);
        let mut worst=(0,0,0.0_f64);
        for i in 0..f.nrows(){for j in 0..f.ncols(){let d=(raw[[i,j]]-f[[i,j]]).abs();if d>worst.2{worst=(i,j,d);}}}
        rows.push(json!({"cycle":trace.iteration,"raw_physical_fock_max":worst.2,
            "worst_ij":[worst.0,worst.1],"main_fock":raw[[worst.0,worst.1]],"physical_fock":f[[worst.0,worst.1]],
            "source_qsh_rebuild_error":qdiff,
            "source_density_norm":p.iter().map(|v|v*v).sum::<f64>().sqrt(),
            "source_electrons":p.iter().zip(ledger.matrices.overlap.iter()).map(|(p,s)|p*s).sum::<f64>()}));
    }
    let coherent=initial_orbital_reference_is_coherent(&result.wavefunction,&prepared.geometry().unwrap().integrals.overlap).unwrap();
    let metric=result.wavefunction.coeff[0].t().dot(&prepared.geometry().unwrap().integrals.overlap.dot(&result.wavefunction.coeff[0]));
    let report=json!({"rows":rows,"result":lic12_native_probe_report(&result),
        "complete_coherent_orbital_frame":coherent,
        "orbital_metric_diagonal":metric.diag().to_vec(),
        "terminal":lic12_native_stationarity(&s,&result.wavefunction)});
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    println!("{report}");
    assert!(rows.iter().all(|r|r["raw_physical_fock_max"].as_f64().unwrap()<1e-9),"main-driver Fock must match full physical fixed-density ledger");
    assert!(coherent,"orbital optimizers require a complete metric-orthonormal frame, including virtual columns");
}

#[test]
#[ignore = "declared physical occupied-rank52 to virtual-rank49 energy-curvature diagnostic"]
fn doubled_lic12_frontier_rotation_curvature() {
    lic12_frontier_rotation_curvature_impl(false);
}


fn lic12_probe_spin_energy(
    s: &Structure, basis: &BasisSet, h0: &CoreHamiltonian,
    prepared: &mut PreparedSinglepointScfState, density: &[Array2<f64>],
) -> (ElectronicState, f64) {
    let runtime=prepared.runtime_view_mut().unwrap();
    let geometry=runtime.geometry.unwrap();
    let PreparedMethodScfRuntimeMut::Gxtb(gxtb)=runtime.method else {panic!("gxtb")};
    let wfn=gxtb.model.fixed_density_wavefunction_from_density_channels(
        s,basis,geometry.integrals,density).unwrap();
    let mut hooks=GxtbScfHooks::new(&gxtb.aes,&mut gxtb.shell_tb_runtime,
        &gxtb.spin_polarization,gxtb.pre_scf_components.as_deref(),
        &gxtb.model,&mut gxtb.model_cache,crate::xtb::gxtb::scf::IterationPolicy::CpuF64,
        #[cfg(all(feature="webgpu",not(target_arch="wasm32")))] None);
    let mut multipole_input=crate::coulomb::multipole::MultipoleInputScratch::default();
    let energy=evaluate_wavefunction_scf_energy(1,&wfn,s,basis,
        &geometry.integrals.overlap,geometry.h0_matrix,h0,None,None,None,&mut hooks,
        runtime.cn,None,None,true,0.0,gxtb.dispersion.as_ref(),gxtb.dispersion_cache.as_mut(),
        None,&mut multipole_input,None,None,
        gxtb.dense_fock.as_mut().map(|f|f.as_mut() as &mut dyn DenseFockContribution),
        None,None).unwrap();
    (wfn,energy)
}

#[test]
#[ignore = "explicit unrestricted CPU opposite-spin frontier variational diagnostic, no GPU claim"]
fn doubled_lic12_opposite_spin_frontier_curvature() {
    lic12_frontier_rotation_curvature_impl(true);
}

fn lic12_frontier_rotation_curvature_impl(opposite_spin: bool) {
    use serde_json::json;
    let started=std::time::Instant::now();
    let s=lic12_native_probe_structure();
    let root=lic12_native_probe_stage_with_trah(&s,None,None,200,true);
    let wfn=&root.wavefunction;
    let calc=crate::xtb::Gxtb::default().prepare(s.clone()).unwrap();
    let ledger=calc.fixed_density_full_ledger(wfn,&crate::xtb::ScfOptions::default()).unwrap();
    let n=ledger.matrices.overlap.nrows();
    let overlap=nalgebra::DMatrix::from_fn(n,n,|i,j|ledger.matrices.overlap[[i,j]]);
    let f=&ledger.matrices.hamiltonian.as_ref().unwrap()[0];
    let fock=nalgebra::DMatrix::from_fn(n,n,|i,j|f[[i,j]]);
    let seig=nalgebra::linalg::SymmetricEigen::new(overlap.clone());
    let mut x=seig.eigenvectors;
    for i in 0..n {x.column_mut(i).scale_mut(1.0/seig.eigenvalues[i].sqrt());}
    let eig=nalgebra::linalg::SymmetricEigen::new(x.transpose()*fock*&x);
    let mut order=(0..n).collect::<Vec<_>>();
    order.sort_by(|&i,&j|eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));
    let physical=&x*eig.eigenvectors;
    let c=nalgebra::DMatrix::from_fn(n,n,|i,j|wfn.coeff[0][[i,j]]);
    let mapping=physical.transpose()*&overlap*&c;
    let occupied=(0..49).max_by(|&i,&j|mapping[(order[51],i)].abs().total_cmp(&mapping[(order[51],j)].abs())).unwrap();
    let virtual_orbital=(49..n).max_by(|&i,&j|mapping[(order[48],i)].abs().total_cmp(&mapping[(order[48],j)].abs())).unwrap();
    assert!(mapping[(order[51],occupied)].abs()>0.99 && mapping[(order[48],virtual_orbital)].abs()>0.99);
    let occupation=wfn.logical_occupation(0).unwrap();
    let (basis,h0,mut prepared)=prepare_gxtb_trace_state(&s);
    let mut rows=Vec::new();
    for angle in [0.0_f64,-1e-3,1e-3,-1e-2,1e-2,-0.1,0.1,-0.5,0.5,std::f64::consts::FRAC_PI_2] {
        let mut rotated=wfn.coeff[0].clone();
        for i in 0..n {
            rotated[[i,occupied]]=angle.cos()*wfn.coeff[0][[i,occupied]]+angle.sin()*wfn.coeff[0][[i,virtual_orbital]];
            rotated[[i,virtual_orbital]]=-angle.sin()*wfn.coeff[0][[i,occupied]]+angle.cos()*wfn.coeff[0][[i,virtual_orbital]];
        }
        let mut weighted=rotated.clone();
        for j in 0..n {weighted.column_mut(j).mapv_inplace(|v|v*occupation[j]);}
        let p=weighted.dot(&rotated.t());
        let (energy, spin_electrons) = if opposite_spin {
            let mut spin_density=Vec::new();
            for spin in 0..2 {
                let a=if spin==0 {angle} else {-angle};
                let mut cs=wfn.coeff[0].clone();
                for i in 0..n {
                    cs[[i,occupied]]=a.cos()*wfn.coeff[0][[i,occupied]]+a.sin()*wfn.coeff[0][[i,virtual_orbital]];
                    cs[[i,virtual_orbital]]=-a.sin()*wfn.coeff[0][[i,occupied]]+a.cos()*wfn.coeff[0][[i,virtual_orbital]];
                }
                let mut weighted=cs.clone();
                for j in 0..n {weighted.column_mut(j).mapv_inplace(|v|v*wfn.focc[spin][j]);}
                spin_density.push(weighted.dot(&cs.t()));
            }
            let counts=spin_density.iter().map(|p|p.iter().zip(ledger.matrices.overlap.iter()).map(|(p,s)|p*s).sum::<f64>()).collect::<Vec<_>>();
            for spin in 0..2 {assert!((counts[spin]-wfn.nel[spin]).abs()<1e-8);}
            let (_,e)=lic12_probe_spin_energy(&s,&basis,&h0,&mut prepared,&spin_density);
            (e,counts)
        } else {
            let (_,e,_)=lic12_probe_functional(&s,&basis,&h0,&mut prepared,&p,false);
            (e,vec![p.iter().zip(ledger.matrices.overlap.iter()).map(|(p,s)|p*s).sum::<f64>()])
        };
        let electrons:f64=spin_electrons.iter().sum();
        assert!((electrons-wfn.nel.iter().sum::<f64>()).abs()<1e-8);
        if angle==0.0 {assert!((energy-root.energy).abs()<1e-9,"zero-spin split must reproduce restricted functional");}
        rows.push(json!({"angle":angle,"energy":energy,"delta_energy":energy-root.energy,"electrons":electrons,"spin_electrons":spin_electrons}));
    }
    let mut curvature=Vec::new();
    for (h,minus,plus) in [(1e-3,1,2),(1e-2,3,4)] {
        let e0=rows[0]["energy"].as_f64().unwrap();
        let em=rows[minus]["energy"].as_f64().unwrap();
        let ep=rows[plus]["energy"].as_f64().unwrap();
        curvature.push(json!({"h":h,"first_derivative":(ep-em)/(2.0*h),"curvature":(ep+em-2.0*e0)/(h*h)}));
    }
    let report=json!({"base":lic12_native_probe_report(&root),"base_stationarity":lic12_native_stationarity(&s,wfn),
        "physical_occupied_rank":52,"physical_virtual_rank":49,
        "model":if opposite_spin {"unrestricted CPU, Nalpha=Nbeta; opposite orbital rotations"} else {"restricted CPU"},
        "temperature":0.0,
        "native_occupied_index":occupied,"native_virtual_index":virtual_orbital,
        "occupied_mapping":mapping[(order[51],occupied)],"virtual_mapping":mapping[(order[48],virtual_orbital)],
        "rows":rows,"curvature":curvature,"elapsed_seconds":started.elapsed().as_secs_f64(),
        "functional_evaluations":10,"new_branch_attempted":false});
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    println!("frontier curvature={}",report["curvature"]);
}

fn lic12_rotated_spin_density(base: &ElectronicState, angles: [f64; 2])
    -> (Vec<Array2<f64>>, Vec<Array2<f64>>) {
    let n=base.coeff[0].nrows();
    let mut coefficients=Vec::new();let mut density=Vec::new();
    // Pinned by metric overlaps to physical ranks52(occupied)/49(virtual).
    for spin in 0..2 {
        let a=angles[spin];let mut c=base.coeff[0].clone();
        for i in 0..n {
            c[[i,48]]=a.cos()*base.coeff[0][[i,48]]+a.sin()*base.coeff[0][[i,49]];
            c[[i,49]]=-a.sin()*base.coeff[0][[i,48]]+a.cos()*base.coeff[0][[i,49]];
        }
        let mut weighted=c.clone();
        for j in 0..n {weighted.column_mut(j).mapv_inplace(|v|v*base.focc[spin][j]);}
        density.push(weighted.dot(&c.t()));coefficients.push(c);
    }
    (coefficients,density)
}

fn lic12_spin_stationarity(s:&Structure,state:&ElectronicState)->serde_json::Value {
    use serde_json::json;
    assert_eq!(state.nspin,2);
    let calc=crate::xtb::Gxtb::default().prepare(s.clone()).unwrap();
    let ledger=calc.fixed_density_full_ledger(state,&crate::xtb::ScfOptions::default()).unwrap();
    let n=ledger.matrices.overlap.nrows();
    let overlap=nalgebra::DMatrix::from_fn(n,n,|i,j|ledger.matrices.overlap[[i,j]]);
    let seig=nalgebra::linalg::SymmetricEigen::new(overlap.clone());let mut x=seig.eigenvectors;
    for i in 0..n {x.column_mut(i).scale_mut(1.0/seig.eigenvalues[i].sqrt());}
    let mut rows=Vec::new();
    for spin in 0..2 {
        let f=nalgebra::DMatrix::from_fn(n,n,|i,j|ledger.matrices.hamiltonian.as_ref().unwrap()[spin][[i,j]]);
        let p=nalgebra::DMatrix::from_fn(n,n,|i,j|state.density[spin][[i,j]]);
        let eig=nalgebra::linalg::SymmetricEigen::new(x.transpose()*&f*&x);
        let mut order=(0..n).collect::<Vec<_>>();order.sort_by(|&i,&j|eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));
        let c=&x*eig.eigenvectors;
        let nocc=state.focc[spin].iter().rposition(|&o|o>1e-8).unwrap()+1;assert_eq!(nocc,49);
        let occ=nalgebra::DMatrix::from_fn(n,nocc,|i,j|c[(i,order[j])]);
        let next=&occ*occ.transpose();
        let comm=&f*&p*&overlap-&overlap*&p*&f;
        let metric_delta=x.transpose()*&overlap*(next-&p)*&overlap*&x;
        let occupations=c.transpose()*&overlap*&p*&overlap*&c;
        rows.push(json!({"spin":spin,"electrons":(&p*&overlap).trace(),
            "commutator_max":comm.iter().copied().map(f64::abs).fold(0.0,f64::max),
            "metric_aufbau_projector_delta":metric_delta.norm(),
            "electrons_outside_aufbau":order[nocc..].iter().map(|&i|occupations[(i,i)]).sum::<f64>(),
            "gap":eig.eigenvalues[order[nocc]]-eig.eigenvalues[order[nocc-1]]}));
    }
    let passed=rows.iter().all(|r|r["commutator_max"].as_f64().unwrap()<1e-8
        && r["metric_aufbau_projector_delta"].as_f64().unwrap()<1e-8);
    json!({"channels":rows,"physical_pass":passed})
}

#[test]
#[ignore = "one declared downhill opposite-spin CPU start;250totalcycles, separate120sphysicalexperiment"]
fn doubled_lic12_opposite_spin_trah_attempt() {
    use serde_json::json;
    let start=std::time::Instant::now();let s=lic12_native_probe_structure();
    reset_trah_ao_sigma_response_calls();
    reset_trah_ao_sigma_fd_fock_builds();
    let root=lic12_native_probe_stage_with_trah(&s,None,None,200,true);
    assert!(root.iterations<200 && root.delta_e.abs()<1e-10 && root.delta_p<1e-8,
        "reproduce declared stationary source branch within reserved budget");
    let base=&root.wavefunction;
    let (basis,h0,mut prepared)=prepare_gxtb_trace_state(&s);
    let (coefficients,density)=lic12_rotated_spin_density(base,[0.1,-0.1]);
    let (mut seed,seed_energy)=lic12_probe_spin_energy(&s,&basis,&h0,&mut prepared,&density);
    seed.coeff=coefficients;seed.focc=base.focc.clone();seed.nel=base.nel.clone();
    let calc=crate::xtb::Gxtb::default().prepare(s.clone()).unwrap();
    let ledger=calc.fixed_density_full_ledger(&seed,&crate::xtb::ScfOptions::default()).unwrap();
    seed.emo=rotated_projected_fock_diagonal(ledger.matrices.hamiltonian.as_ref().unwrap(),&seed.coeff,2).unwrap();
    assert!(initial_orbital_reference_is_coherent(&seed,&ledger.matrices.overlap).unwrap());
    assert!(seed_energy<root.energy,"declared spin perturbation must lower physical energy");
    let mut derivatives=Vec::new();
    let h=1e-4;
    for spin in 0..2 {
        let mut ap=[0.1,-0.1];let mut am=ap;ap[spin]+=h;am[spin]-=h;
        let (_,pp)=lic12_rotated_spin_density(base,ap);let (_,pm)=lic12_rotated_spin_density(base,am);
        let (_,ep)=lic12_probe_spin_energy(&s,&basis,&h0,&mut prepared,&pp);
        let (_,em)=lic12_probe_spin_energy(&s,&basis,&h0,&mut prepared,&pm);
        let direction=(&pp[spin]-&pm[spin]).mapv(|v|v/(2.0*h));
        let analytic: f64=ledger.matrices.hamiltonian.as_ref().unwrap()[spin].iter()
            .zip(direction.iter()).map(|(f,d)|f*d).sum();
        let numerical=(ep-em)/(2.0*h);
        derivatives.push(json!({"spin":spin,"analytic":analytic,"numeric":numerical,"error":numerical-analytic}));
    }
    let mut report=json!({"model":"unrestricted CPU, Nalpha=Nbeta; not a GPU claim",
        "restricted_source_cycles":root.iterations,"restricted_source_energy":root.energy,
        "seed_angles":[0.1,-0.1],"seed_energy":seed_energy,"derivative_gate":derivatives,
        "accepted":false,"temperature":0.0,"total_cycle_budget":250});
    let output=std::env::var("GXTBTB_OUTPUT").unwrap();
    fs::write(&output,serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    assert!(derivatives.iter().all(|r|r["error"].as_f64().unwrap().abs()<2e-7),
        "per-spin full physical energy/Fock derivative must agree before attempting solve");
    let budget=(250-root.iterations-50).min(100);
    let spin_result=lic12_native_probe_stage_with_trah(&s,Some(seed),None,budget,true);
    assert_eq!(spin_result.wavefunction.nspin,2);
    report["spin_trah"]=lic12_native_probe_report(&spin_result);
    report["spin_trah_stationarity"]=lic12_spin_stationarity(&s,&spin_result.wavefunction);
    let remaining=250-root.iterations-spin_result.iterations;
    let terminal=lic12_native_probe_stage(&s,Some(spin_result.wavefunction),None,remaining);
    if let Ok(path)=std::env::var("GXTBTB_CHECKPOINT") {
        lic12_save_checkpoint(&path,&s,&terminal.wavefunction);
        report["checkpoint"]=json!(path);
        report["checkpoint_bitwise_roundtrip"]=json!(true);
    }
    report["unshifted"]=lic12_native_probe_report(&terminal);
    let stationarity=lic12_spin_stationarity(&s,&terminal.wavefunction);
    report["stationarity"]=stationarity.clone();
    if terminal.delta_e.abs()<1e-10 && terminal.delta_p<1e-8 && stationarity["physical_pass"]==true {
        let restarted=lic12_native_probe_stage(&s,Some(terminal.wavefunction.clone()),None,32);
        let st=lic12_spin_stationarity(&s,&restarted.wavefunction);
        report["independent_unshifted_restart"]=lic12_native_probe_report(&restarted);
        report["restart_stationarity"]=st.clone();
        report["accepted"]=json!(restarted.delta_e.abs()<1e-10 && restarted.delta_p<1e-8
            && st["physical_pass"]==true && (restarted.energy-terminal.energy).abs()<1e-9);
    }
    report["elapsed_seconds"]=json!(start.elapsed().as_secs_f64());
    report["total_ao_sigma_calls"]=json!(trah_ao_sigma_response_calls());
    report["total_ao_sigma_fd_fock_builds"]=json!(trah_ao_sigma_fd_fock_builds());
    report["extra_seed_derivative_energy_evaluations"]=json!(5);
    fs::write(&output,serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    println!("spin attempt accepted={} time={}",report["accepted"],report["elapsed_seconds"]);
}

fn lic12_save_checkpoint(path: &str, s: &Structure, state: &ElectronicState) {
    let system=crate::xtb::gxtb::GxtbSystem::new(s,crate::xtb::gxtb::ResponseLevel::Gradient).unwrap();
    crate::electronic::save_wavefunction(path,state,s,&system.basis).unwrap();
    let loaded=crate::electronic::load_wavefunction(path,&system.basis,s).unwrap();
    assert_eq!(state.kt.to_bits(),loaded.kt.to_bits());
    assert_eq!(state.nspin,loaded.nspin);
    for (a,b) in [(&state.nel,&loaded.nel),(&state.n0at,&loaded.n0at),(&state.n0sh,&loaded.n0sh)] {
        assert_eq!(a.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|x|x.to_bits()).collect::<Vec<_>>());
    }
    for (a,b) in [(&state.density,&loaded.density),(&state.coeff,&loaded.coeff),
        (&state.dpat,&loaded.dpat),(&state.qpat,&loaded.qpat)] {
        assert_eq!(a.len(),b.len());
        for (a,b) in a.iter().zip(b) {
            assert_eq!(a.dim(),b.dim());
            assert_eq!(a.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|x|x.to_bits()).collect::<Vec<_>>());
        }
    }
    for (a,b) in [(&state.focc,&loaded.focc),(&state.emo,&loaded.emo),
        (&state.qat,&loaded.qat),(&state.qsh,&loaded.qsh)] {
        assert_eq!(a.len(),b.len());
        for (a,b) in a.iter().zip(b) {
            assert_eq!(a.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|x|x.to_bits()).collect::<Vec<_>>());
        }
    }
}

#[test]
#[ignore = "distinct persisted unrestricted CPU restart;250additionalcycles,120sprocess"]
fn doubled_lic12_saved_spin_restart() {
    use serde_json::json;
    let started=std::time::Instant::now();
    let s=lic12_native_probe_structure();
    let input=std::env::var("GXTBTB_RESTART_INPUT").unwrap();
    let output=std::env::var("GXTBTB_OUTPUT").unwrap();
    let checkpoint=std::env::var("GXTBTB_CHECKPOINT").unwrap();
    assert_ne!(input,checkpoint);
    let source:serde_json::Value=serde_json::from_str(
        &fs::read_to_string(std::env::var("GXTBTB_SOURCE_REPORT").unwrap()).unwrap()).unwrap();
    let system=crate::xtb::gxtb::GxtbSystem::new(&s,crate::xtb::gxtb::ResponseLevel::Gradient).unwrap();
    let seed=crate::electronic::load_wavefunction(&input,&system.basis,&s).unwrap();
    assert_eq!(seed.nspin,2);assert_eq!(seed.kt,0.0);
    let (basis,h0,mut preparation)=prepare_gxtb_trace_state(&s);
    let (_,input_energy)=lic12_probe_spin_energy(&s,&basis,&h0,&mut preparation,&seed.density);
    let expected_energy=source["unshifted"]["electronic_energy"].as_f64().unwrap();
    assert!((input_energy-expected_energy).abs()<1e-9);
    let input_physical=lic12_spin_stationarity(&s,&seed);
    for spin in 0..2 {
        assert!((input_physical["channels"][spin]["electrons"].as_f64().unwrap()-seed.nel[spin]).abs()<1e-8);
    }
    let mut report=json!({"model":"unrestricted CPU, Nalpha=Nbeta; prepared restart, not cold-default convergence",
        "temperature":0.0,"energy_threshold":1e-10,"residual_threshold":1e-8,
        "input_checkpoint":input,"output_checkpoint":checkpoint,"source_cycles":250,
        "source_reproduction_cycles":250,"additional_cycle_budget":250,
        "input_energy":input_energy,"input_energy_reconstruction_error":input_energy-expected_energy,
        "input_stationarity":input_physical,"accepted":false});
    fs::write(&output,serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    let terminal=lic12_native_probe_stage(&s,Some(seed),None,250);
    lic12_save_checkpoint(&checkpoint,&s,&terminal.wavefunction);
    let stationarity=lic12_spin_stationarity(&s,&terminal.wavefunction);
    report["unshifted"]=lic12_native_probe_report(&terminal);
    report["stationarity"]=stationarity.clone();
    report["logical_source_plus_restart_cycles"]=json!(250+terminal.iterations);
    report["actual_source_reproduction_plus_restart_cycles"]=json!(500+terminal.iterations);
    report["checkpoint_bitwise_roundtrip"]=json!(true);
    if terminal.delta_e.abs()<1e-10 && terminal.delta_p<1e-8 && stationarity["physical_pass"]==true {
        let reloaded=crate::electronic::load_wavefunction(&checkpoint,&system.basis,&s).unwrap();
        let restarted=lic12_native_probe_stage(&s,Some(reloaded),None,32);
        let st=lic12_spin_stationarity(&s,&restarted.wavefunction);
        lic12_save_checkpoint(&format!("{checkpoint}.qualification.npz"),&s,&restarted.wavefunction);
        report["independent_unshifted_restart"]=lic12_native_probe_report(&restarted);
        report["restart_stationarity"]=st.clone();
        report["qualification_cycles"]=json!(restarted.iterations);
        report["accepted"]=json!(restarted.delta_e.abs()<1e-10 && restarted.delta_p<1e-8
            && st["physical_pass"]==true && (restarted.energy-terminal.energy).abs()<1e-9);
    }
    report["elapsed_seconds"]=json!(started.elapsed().as_secs_f64());
    fs::write(&output,serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    println!("saved spin restart accepted={} time={}",report["accepted"],report["elapsed_seconds"]);
}

fn lic12_complete_metric_frame(state: &mut ElectronicState, overlap: &Array2<f64>,
    focks: &[Array2<f64>]) -> serde_json::Value {
    use serde_json::json;
    let n=overlap.nrows();
    let s=nalgebra::DMatrix::from_fn(n,n,|i,j|overlap[[i,j]]);
    let se=nalgebra::linalg::SymmetricEigen::new(s.clone());
    assert!(se.eigenvalues.iter().all(|v|*v>1e-10));
    let cholesky=s.clone().cholesky().expect("positive definite metric");
    let whitener=cholesky.l().transpose();
    let x=whitener.clone().try_inverse().expect("invertible Cholesky factor");
    let mut preflight=Vec::new();
    for spin in 0..state.nspin {
        let c=&state.coeff[spin];let mut weighted=c.clone();
        for j in 0..n {weighted.column_mut(j).mapv_inplace(|v|v*state.focc[spin][j]);}
        let reconstructed=weighted.dot(&c.t());
        let density_error=(&reconstructed-&state.density[spin]).iter().copied().map(f64::abs).fold(0.0,f64::max);
        let active=(0..n).filter(|&j|state.focc[spin][j]>crate::electronic::OCC_TAIL_CUTOFF).collect::<Vec<_>>();
        let co=nalgebra::DMatrix::from_fn(n,active.len(),|i,j|c[[i,active[j]]]);
        let direct_error=(co.transpose()*&s*&co-nalgebra::DMatrix::identity(active.len(),active.len())).amax();
        let full=nalgebra::DMatrix::from_fn(n,n,|i,j|c[[i,j]]);
        let full_error=(full.transpose()*&s*&full-nalgebra::DMatrix::identity(n,n)).amax();
        preflight.push(json!({"spin":spin,"occupied_metric_error":direct_error,
            "full_metric_error":full_error,
            "density_reconstruction_max_error":density_error,
            "zero_coefficient_columns":(0..n).filter(|&j|c.column(j).iter().all(|v|*v==0.0)).count(),
            "occupied_columns":active.len(),"overlap_min":se.eigenvalues.min(),"overlap_max":se.eigenvalues.max()}));
    }
    println!("frame_preflight={}",json!(preflight));
    fs::write(format!("{}.preflight.json",std::env::var("GXTBTB_OUTPUT").unwrap()),
        serde_json::to_string_pretty(&preflight).unwrap()+"\n").unwrap();
    let mut rows=Vec::new();
    for spin in 0..state.nspin {
        let before=state.coeff[spin].clone();
        let c=nalgebra::DMatrix::from_fn(n,n,|i,j|before[[i,j]]);
        let before_metric=c.transpose()*&s*&c;
        let active=(0..n).filter(|&j|state.focc[spin][j]>crate::electronic::OCC_TAIL_CUTOFF).collect::<Vec<_>>();
        let virtuals=(0..n).filter(|&j|state.focc[spin][j]<=crate::electronic::OCC_TAIL_CUTOFF).collect::<Vec<_>>();
        assert_eq!(active.len(),49);
        assert!(virtuals.iter().all(|&j|state.focc[spin][j]==0.0));
        let co=nalgebra::DMatrix::from_fn(n,active.len(),|i,j|c[(i,active[j])]);
        let q=&whitener*co;
        let occupied_metric_error=(q.transpose()*&q-nalgebra::DMatrix::identity(active.len(),active.len())).amax();
        assert!(occupied_metric_error<1e-10,"spin {spin} occupied metric error {occupied_metric_error:e}");
        let complement=nalgebra::DMatrix::identity(n,n)-&q*q.transpose();
        let eig=nalgebra::linalg::SymmetricEigen::new(complement);
        let range=(0..n).filter(|&j|eig.eigenvalues[j]>0.5).collect::<Vec<_>>();
        assert_eq!(range.len(),virtuals.len());
        let cv=&x*nalgebra::DMatrix::from_fn(n,range.len(),|i,j|eig.eigenvectors[(i,range[j])]);
        let f=nalgebra::DMatrix::from_fn(n,n,|i,j|focks[spin][[i,j]]);
        let vf=nalgebra::linalg::SymmetricEigen::new(cv.transpose()*f*&cv);
        let mut order=(0..range.len()).collect::<Vec<_>>();
        order.sort_by(|&i,&j|vf.eigenvalues[i].total_cmp(&vf.eigenvalues[j]));
        let vc=&cv*vf.eigenvectors;
        let cv=nalgebra::DMatrix::from_fn(n,range.len(),|i,j|vc[(i,order[j])]);
        for (j,&target) in virtuals.iter().enumerate() {
            for i in 0..n {state.coeff[spin][[i,target]]=cv[(i,j)];}
        }
        for &j in &active {for i in 0..n {
            assert_eq!(state.coeff[spin][[i,j]].to_bits(),before[[i,j]].to_bits());
        }}
        let after=nalgebra::DMatrix::from_fn(n,n,|i,j|state.coeff[spin][[i,j]]);
        let metric_error=(after.transpose()*&s*&after-nalgebra::DMatrix::identity(n,n)).amax();
        assert!(metric_error<1e-10);
        let mut weighted=state.coeff[spin].clone();
        for j in 0..n {weighted.column_mut(j).mapv_inplace(|v|v*state.focc[spin][j]);}
        let rebuilt=weighted.dot(&state.coeff[spin].t());
        let delta=(&rebuilt-&state.density[spin]).iter().copied().map(f64::abs).fold(0.0,f64::max);
        assert!(delta<1e-12);
        rows.push(json!({"spin":spin,"occupied_columns":active.len(),
            "overlap_min_eigenvalue":se.eigenvalues.min(),"overlap_max_eigenvalue":se.eigenvalues.max(),
            "overlap_condition":se.eigenvalues.max()/se.eigenvalues.min(),
            "virtual_block_canonicalized":true,
            "zero_coefficient_columns_before":(0..n).filter(|&j|before.column(j).iter().all(|v|*v==0.0)).count(),
            "metric_diagonal_before":(0..n).map(|j|before_metric[(j,j)]).collect::<Vec<_>>(),
            "occupied_metric_error":occupied_metric_error,"full_metric_error":metric_error,
            "rebuilt_density_max_error":delta,"occupied_coefficients_bitwise_unchanged":true}));
    }
    state.emo=rotated_projected_fock_diagonal(focks,&state.coeff,state.nspin).unwrap();
    assert!(initial_orbital_reference_is_coherent(state,overlap).unwrap());
    json!(rows)
}

#[test]
#[ignore = "one occupied-preserving strict-gradient variational restart;250cycles120s"]
fn doubled_lic12_saved_spin_variational_restart() {
    use serde_json::json;
    let started=std::time::Instant::now();
    let s=lic12_native_probe_structure();
    let input=std::env::var("GXTBTB_RESTART_INPUT").unwrap();
    let output=std::env::var("GXTBTB_OUTPUT").unwrap();
    let checkpoint=std::env::var("GXTBTB_CHECKPOINT").unwrap();
    assert_ne!(input,checkpoint);
    let system=crate::xtb::gxtb::GxtbSystem::new(&s,crate::xtb::gxtb::ResponseLevel::Gradient).unwrap();
    let mut seed=crate::electronic::load_wavefunction(&input,&system.basis,&s).unwrap();
    assert_eq!(seed.nspin,2);assert_eq!(seed.kt,0.0);
    let original=seed.clone();
    let calc=crate::xtb::Gxtb::default().prepare(s.clone()).unwrap();
    let ledger=calc.fixed_density_full_ledger(&seed,&crate::xtb::ScfOptions::default()).unwrap();
    let focks=ledger.matrices.hamiltonian.as_ref().unwrap();
    let (basis,h0,mut preparation)=prepare_gxtb_trace_state(&s);
    let (_,input_energy)=lic12_probe_spin_energy(&s,&basis,&h0,&mut preparation,&seed.density);
    let completion=lic12_complete_metric_frame(&mut seed,&ledger.matrices.overlap,focks);
    assert_eq!(seed.density,original.density);assert_eq!(seed.focc,original.focc);assert_eq!(seed.nel,original.nel);
    let occupations=(0..2).map(|spin|seed.logical_occupation(spin).unwrap()).collect::<Vec<_>>();
    let problem=OrbitalRotationProblem::build(focks,&seed.coeff,&seed.emo,&occupations,2,1e-6).unwrap();
    let zero=Array1::zeros(problem.layout.len());
    let c=crate::scf::orbital_rotation::apply_orbital_rotation(
        &seed.coeff,&problem.layout,zero.view(),2,ScfTrahOrbitalUpdate::Cayley).unwrap();
    let mut zero_density=Vec::new();
    let mut zero_delta=0.0_f64;
    for spin in 0..2 {
        let mut weighted=c[spin].clone();
        for j in 0..c[spin].ncols() {weighted.column_mut(j).mapv_inplace(|v|v*seed.focc[spin][j]);}
        let p=weighted.dot(&c[spin].t());
        zero_delta=zero_delta.max((&p-&seed.density[spin]).iter().copied().map(f64::abs).fold(0.0,f64::max));
        zero_density.push(p);
    }
    let (_,zero_energy)=lic12_probe_spin_energy(&s,&basis,&h0,&mut preparation,&zero_density);
    assert!(zero_delta<1e-12 && (zero_energy-input_energy).abs()<1e-10);
    lic12_save_checkpoint(&format!("{checkpoint}.completed-input.npz"),&s,&seed);
    let mut report=json!({"model":"unrestricted CPU, Nalpha=Nbeta; occupied-preserving variational restart",
        "input_checkpoint":input,"output_checkpoint":checkpoint,"temperature":0.0,
        "energy_threshold":1e-10,"residual_threshold":1e-8,"trah_gradient_tolerance":1e-10,
        "min_tol_micro":1e-8,"additional_cycle_budget":250,"prior_original_source_cycles":250,
        "prior_source_reproduction_cycles":250,"prior_failed_diis_restart_cycles":250,
        "input_energy":input_energy,"completion":completion,"zero_step_density_max_error":zero_delta,
        "zero_step_energy_error":zero_energy-input_energy,"initial_full_orbital_gradient":problem.gradient_norm(),
        "input_stationarity":lic12_spin_stationarity(&s,&seed),"accepted":false});
    fs::write(&output,serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    if std::env::var_os("GXTBTB_FRAME_GATE_ONLY").is_some() {return;}
    reset_trah_ao_sigma_response_calls();reset_trah_ao_sigma_fd_fock_builds();
    let terminal=lic12_native_probe_stage_with_gradient(&s,Some(seed),None,250,true,Some(1e-10));
    lic12_save_checkpoint(&checkpoint,&s,&terminal.wavefunction);
    let stationarity=lic12_spin_stationarity(&s,&terminal.wavefunction);
    report["variational"]=lic12_native_probe_report(&terminal);
    report["stationarity"]=stationarity.clone();
    report["logical_source_plus_this_restart_cycles"]=json!(250+terminal.iterations);
    report["actual_cumulative_cycles"]=json!(750+terminal.iterations);
    report["total_ao_sigma_calls"]=json!(trah_ao_sigma_response_calls());
    report["total_ao_sigma_fd_fock_builds"]=json!(trah_ao_sigma_fd_fock_builds());
    if terminal.delta_e.abs()<1e-10 && terminal.delta_p<1e-8 && stationarity["physical_pass"]==true {
        let loaded=crate::electronic::load_wavefunction(&checkpoint,&system.basis,&s).unwrap();
        let restarted=lic12_native_probe_stage(&s,Some(loaded),None,32);
        lic12_save_checkpoint(&format!("{checkpoint}.qualification.npz"),&s,&restarted.wavefunction);
        let st=lic12_spin_stationarity(&s,&restarted.wavefunction);
        report["independent_unshifted_restart"]=lic12_native_probe_report(&restarted);
        report["restart_stationarity"]=st.clone();
        report["qualification_cycles"]=json!(restarted.iterations);
        report["accepted"]=json!(restarted.delta_e.abs()<1e-10 && restarted.delta_p<1e-8
            && st["physical_pass"]==true && (restarted.energy-terminal.energy).abs()<1e-9);
    }
    report["actual_cumulative_cycles"]=json!(750+terminal.iterations
        +report.get("qualification_cycles").and_then(|v|v.as_u64()).unwrap_or(0) as usize);
    report["elapsed_seconds"]=json!(started.elapsed().as_secs_f64());
    fs::write(&output,serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    println!("saved variational accepted={} time={}",report["accepted"],report["elapsed_seconds"]);
}


fn lic12_compensated_sum(values: impl IntoIterator<Item=f64>) -> f64 {
    let mut sum=0.0_f64;let mut correction=0.0;
    for x in values {let t=sum+x;
        correction+=if sum.abs()>=x.abs(){(sum-t)+x}else{(x-t)+sum};sum=t;}
    sum+correction
}

fn lic12_simpson(values:&[f64], stride:usize) -> f64 {
    let n=(values.len()-1)/stride;
    assert!(n%2==0);
    lic12_compensated_sum((0..=n).map(|i| {
        let w=if i==0||i==n {1.0}else if i%2==1 {4.0}else{2.0};
        w*values[i*stride]
    }))/(3.0*n as f64)
}


fn lic12_prepared_spin_focks(s:&Structure,basis:&BasisSet,h0:&CoreHamiltonian,
    prepared:&mut PreparedSinglepointScfState,wfn:&ElectronicState)->Vec<Array2<f64>> {
    let runtime=prepared.runtime_view_mut().unwrap();let geometry=runtime.geometry.unwrap();
    let PreparedMethodScfRuntimeMut::Gxtb(gxtb)=runtime.method else {panic!("gxtb")};
    let mut hooks=GxtbScfHooks::new(&gxtb.aes,&mut gxtb.shell_tb_runtime,
        &gxtb.spin_polarization,gxtb.pre_scf_components.as_deref(),&gxtb.model,&mut gxtb.model_cache,
        crate::xtb::gxtb::scf::IterationPolicy::CpuF64,
        #[cfg(all(feature="webgpu",not(target_arch="wasm32")))] None);
    let mut raw=build_raw_focks_for_wavefunction_with_method_hooks(
        wfn,h0,false,true,s,basis,geometry.h0_matrix,&geometry.integrals.overlap,
        geometry.integrals,geometry.sparse_kernel_cache,None,None,None,&mut hooks,
        runtime.cn,None,None,None,true,gxtb.dispersion.as_ref(),None,
        gxtb.dispersion_cache.as_mut(),None).unwrap();
    if let Some(dense)=gxtb.dense_fock.as_mut() {
        add_dense_fock_contribution_to_channels(dense.as_mut(),s,basis,
            &geometry.integrals.overlap,&wfn.density,wfn.nspin,
            wfn.qsh.first().map(|q|q.view()),None,&mut raw.focks).unwrap();
    }
    for f in &mut raw.focks {for i in 0..f.nrows(){for j in i+1..f.ncols(){f[[j,i]]=f[[i,j]];}}}
    raw.focks
}

fn lic12_difference_resolved(delta:f64,uncertainty:f64)->bool {
    delta.is_finite() && uncertainty.is_finite() && uncertainty>=0.0 && delta.abs()>uncertainty
}


fn lic12_check_production_difference(
    s:&Structure,basis:&BasisSet,h0:&CoreHamiltonian,prepared:&mut PreparedSinglepointScfState,
    base:&ElectronicState,trial:&ElectronicState,f0:&[Array2<f64>],f1:&[Array2<f64>],
    expected_negative:bool,
)->serde_json::Value {
    let runtime=prepared.runtime_view_mut().unwrap();let geometry=runtime.geometry.unwrap();
    let PreparedMethodScfRuntimeMut::Gxtb(gxtb)=runtime.method else {panic!("gxtb")};
    let before=format!("{:?}",gxtb.dense_fock.as_mut().unwrap().as_any_mut()
        .downcast_ref::<crate::xtb::gxtb::exchange::Fock>().unwrap());
    let hooks=GxtbScfHooks::new(&gxtb.aes,&mut gxtb.shell_tb_runtime,
        &gxtb.spin_polarization,gxtb.pre_scf_components.as_deref(),&gxtb.model,&mut gxtb.model_cache,
        crate::xtb::gxtb::scf::IterationPolicy::CpuF64,
        #[cfg(all(feature="webgpu",not(target_arch="wasm32")))] None);
    let mut call=|trial:&ElectronicState,budget:usize,owner:bool,f1:&[Array2<f64>]| {
        isolated_trah_density_energy_difference(TrahDensityEnergyContext {
            hamiltonian:h0,structure:s,basis,h0:geometry.h0_matrix,
            overlap:&geometry.integrals.overlap,integrals:geometry.integrals,
            sparse_cache:geometry.sparse_kernel_cache,projection_cache:geometry.mulliken_projection_cache,
            method_hooks:&hooks,cn:runtime.cn,dispersion:gxtb.dispersion.as_ref(),
            external_electric_field:None,include_stabilizers:true,unsupported_extra_owners:false,
            dense_fock:if owner {gxtb.dense_fock.as_mut().map(|f|f.as_mut() as &mut dyn DenseFockContribution)}else{None},
        },base,trial,f0,f1,budget)
    };
    let estimate=call(trial,17,true,f1);
    assert_eq!(estimate.status,DensityEnergyDifferenceStatus::Resolved,"{estimate:?}");
    assert_eq!(estimate.delta.is_sign_negative(),expected_negative);
    assert_eq!(call(trial,3,true,f1).status,DensityEnergyDifferenceStatus::Unresolved);
    assert_eq!(call(trial,17,false,f1).status,DensityEnergyDifferenceStatus::Unsupported);
    let mut bad=trial.clone();bad.kt=1e-3;
    assert_eq!(call(&bad,17,true,f1).status,DensityEnergyDifferenceStatus::Unsupported);
    bad=trial.clone();bad.focc[0][0]+=1e-5;
    assert_eq!(call(&bad,17,true,f1).status,DensityEnergyDifferenceStatus::Unsupported);
    bad=trial.clone();bad.density[0][[0,0]]=f64::NAN;
    assert_eq!(call(&bad,17,true,f1).status,DensityEnergyDifferenceStatus::Unsupported);
    let mut bad_fock=f1.to_vec();bad_fock[0][[0,0]]=f64::NAN;
    assert_eq!(call(trial,17,true,&bad_fock).status,DensityEnergyDifferenceStatus::Failed);
    drop(call);
    let input=TrahStepAcceptanceInput {previous_energy:-34.0,trial_energy:-34.0,
        previous_gradient:1.0,trial_gradient:0.5,predicted_reduction:estimate.delta.abs(),
        step_norm:1e-7,trust_radius:0.4,trust_radius_hit:false};
    let mut decide=|owner:bool,supplied_trial:&ElectronicState| trah_step_acceptance_for_density(input,TrahDensityEnergyContext {
        hamiltonian:h0,structure:s,basis,h0:geometry.h0_matrix,
        overlap:&geometry.integrals.overlap,integrals:geometry.integrals,
        sparse_cache:geometry.sparse_kernel_cache,projection_cache:geometry.mulliken_projection_cache,
        method_hooks:&hooks,cn:runtime.cn,dispersion:gxtb.dispersion.as_ref(),
        external_electric_field:None,include_stabilizers:true,unsupported_extra_owners:false,
        dense_fock:if owner {gxtb.dense_fock.as_mut().map(|f|f.as_mut() as &mut dyn DenseFockContribution)}else{None},
    },Some(base),supplied_trial,Some(f0),f1);
    let mut monitor=ScfInfo::new(1);
    for attempt in [0,1] {
        let decision=decide(true,trial);
        assert_eq!(decision.accept,expected_negative);
        assert_eq!(decision.actual_reduction,-estimate.delta);
        record_trah_step_monitor(&mut monitor,1,attempt,input,decision);
    }
    assert!(monitor.trah_step_history.iter().all(|r|r.actual_reduction == -estimate.delta));
    let unsupported=decide(false,trial);
    assert!(!unsupported.accept);
    assert_eq!(unsupported.energy_difference.unwrap().status,DensityEnergyDifferenceStatus::Unsupported);
    let mut positive_temperature=trial.clone();positive_temperature.kt=1e-3;
    let direct=decide(true,&positive_temperature);
    let expected=trah_step_acceptance(input);
    assert!(direct.energy_difference.is_none());
    assert_eq!(direct.accept,expected.accept);
    assert_eq!(direct.ratio,expected.ratio);
    assert_eq!(direct.next_trust_radius,expected.next_trust_radius);
    drop(decide);drop(hooks);
    for policy in [crate::xtb::gxtb::scf::IterationPolicy::WebGpuF32Required,
        crate::xtb::gxtb::scf::IterationPolicy::WebGpuF32FusedHybridRequired] {
        let unsupported=GxtbScfHooks::new(&gxtb.aes,&mut gxtb.shell_tb_runtime,
            &gxtb.spin_polarization,gxtb.pre_scf_components.as_deref(),&gxtb.model,&mut gxtb.model_cache,
            policy,#[cfg(all(feature="webgpu",not(target_arch="wasm32")))] None);
        assert!(!unsupported.supports_density_energy_difference());
    }
    let standalone=crate::xtb::gxtb::scf::hooks::standalone_gxtb_hooks(s,basis,runtime.cn.unwrap()).unwrap();
    assert!(!standalone.supports_density_energy_difference());
    let after=format!("{:?}",gxtb.dense_fock.as_mut().unwrap().as_any_mut()
        .downcast_ref::<crate::xtb::gxtb::exchange::Fock>().unwrap());
    assert_eq!(before,after,"all exchange caches must remain identical after success/error/budget paths");
    serde_json::json!({"signed_delta":estimate.delta,"empirical_uncertainty":estimate.uncertainty,
        "status":format!("{:?}",estimate.status),"evaluations":estimate.evaluations,
        "exchange_cache_debug_identity":true,"unsupported_and_error_cases_passed":true,
        "first_and_retry_acceptance_monitor_checked":true,"at_risk_unsupported_owner_rejected":true})
}

fn lic12_cancellation_gate(s:&Structure,state:&ElectronicState,
    problem:&OrbitalRotationProblem,step:&Array1<f64>) -> serde_json::Value {
    use serde_json::json;
    assert_eq!(state.kt,0.0);assert_eq!(state.nspin,2);
    assert!(state.focc.iter().all(|v|v.iter().all(|x|x.is_finite() && *x>=0.0 && *x<=1.0)));
    assert!(step.iter().all(|x|x.is_finite()) && vector_norm(step.view())>0.0);
    let (basis,h0,mut prepared)=prepare_gxtb_trace_state(s);
    let overlap=prepared.runtime_view_mut().unwrap().geometry.unwrap().integrals.overlap.clone();
    let occupations=(0..2).map(|spin|state.logical_occupation(spin).unwrap()).collect::<Vec<_>>();
    let (baseline,baseline_energy)=lic12_probe_spin_energy(s,&basis,&h0,&mut prepared,&state.density);
    let baseline_focks=lic12_prepared_spin_focks(s,&basis,&h0,&mut prepared,&baseline);
    let mut energies=1;let mut fock_builds=1;
    let mut rows=Vec::new();
    for (case,scale) in [("rejected",1.0),("tiny_tenth",0.1),("reversed",-1.0),
        ("large_control",0.01/vector_norm(step.view()))] {
        let scaled=step.mapv(|v|v*scale);
        let mut generators=Vec::new();
        for spin in 0..2 {
            let n=state.coeff[spin].ncols();let mut k=Array2::<f64>::zeros((n,n));
            for (i,pair) in problem.layout.pairs().iter().enumerate() {
                if pair.spin==spin {
                    k[[pair.virtual_orbital,pair.occupied]]+=scaled[i];
                    k[[pair.occupied,pair.virtual_orbital]]-=scaled[i];
                }
            }
            generators.push(k);
        }
        let mut samples=Vec::new();let mut derivatives=Vec::new();
        let mut canonical_report=json!(null);
        let mut actual_endpoint=None;
        let mut actual_endpoint_state=None;
        for index in 0..19 {
            let t=if index<17 {index as f64/16.0}else if index==17 {0.499}else{0.501};
            let at=scaled.mapv(|v|v*t);
            let c=crate::scf::orbital_rotation::apply_orbital_rotation(
                &state.coeff,&problem.layout,at.view(),2,ScfTrahOrbitalUpdate::Cayley).unwrap();
            let mut densities=Vec::new();let mut dc=Vec::new();let mut local=Vec::new();
            let mut solve_defect=0.0_f64;let mut orthogonality_defect=0.0_f64;
            let mut metric_defect=0.0_f64;let mut endpoint_identity=0.0_f64;
            for spin in 0..2 {
                let k=&generators[spin];let identity=Array2::<f64>::eye(k.nrows());
                let lhs=&identity-&k.mapv(|v|0.5*t*v);
                let rhs=&identity+&k.mapv(|v|0.5*t*v);
                let inverse=crate::lapack::invert(&lhs).unwrap();
                let q=inverse.dot(&rhs);let qp=inverse.dot(k).dot(&inverse);
                solve_defect=solve_defect.max((&lhs.dot(&q)-&rhs).iter().copied().map(f64::abs).fold(0.0,f64::max));
                orthogonality_defect=orthogonality_defect.max((&q.t().dot(&q)-&identity).iter().copied().map(f64::abs).fold(0.0,f64::max));
                metric_defect=metric_defect.max((&c[spin].t().dot(&overlap).dot(&c[spin])-&identity).iter().copied().map(f64::abs).fold(0.0,f64::max));
                dc.push(state.coeff[spin].dot(&qp));local.push(q.t().dot(&qp));
                let mut weighted=c[spin].clone();
                for j in 0..weighted.ncols(){weighted.column_mut(j).mapv_inplace(|v|v*state.focc[spin][j]);}
                let p=weighted.dot(&c[spin].t());
                if index==0 {endpoint_identity=endpoint_identity.max((&p-&state.density[spin]).iter().copied().map(f64::abs).fold(0.0,f64::max));}
                densities.push(p);
            }
            assert!(solve_defect<1e-12 && orthogonality_defect<1e-12 && metric_defect<1e-12);
            assert!(endpoint_identity<1e-12);
            eprintln!("CANCEL_SAMPLE case={case} index={index} t={t}");
            let (trial,energy)=lic12_probe_spin_energy(s,&basis,&h0,&mut prepared,&densities);energies+=1;
            let focks=lic12_prepared_spin_focks(s,&basis,&h0,&mut prepared,&trial);fock_builds+=1;
            let gp=OrbitalRotationProblem::build(&focks,&c,&state.emo,&occupations,2,1e-6).unwrap();
            let orbital_terms=problem.layout.pairs().iter().enumerate()
                .map(|(i,p)|gp.gradient[i]*local[p.spin][[p.virtual_orbital,p.occupied]]).collect::<Vec<_>>();
            let orbital_magnitude=lic12_compensated_sum(orbital_terms.iter().map(|v|v.abs()));
            let orbital_derivative=lic12_compensated_sum(orbital_terms);
            let mut trace_terms=Vec::new();
            for spin in 0..2 {
                let mut weighted=dc[spin].clone();
                for j in 0..weighted.ncols(){weighted.column_mut(j).mapv_inplace(|v|v*state.focc[spin][j]);}
                let half=weighted.dot(&c[spin].t());let dp=&half+&half.t();
                trace_terms.extend(focks[spin].iter().zip(dp.iter()).map(|(f,p)|f*p));
            }
            let ao_magnitude=lic12_compensated_sum(trace_terms.iter().map(|v|v.abs()));
            let ao_derivative=lic12_compensated_sum(trace_terms);
            // Empirical arithmetic allowance: dot/contraction length and measured frame defects.
            // This is not an interval proof for all errors in construction of physical F.
            let allowance=64.0*f64::EPSILON*c[0].nrows() as f64*ao_magnitude
                +16.0*(solve_defect+orthogonality_defect+metric_defect)*ao_magnitude
                +(ao_derivative-orbital_derivative).abs();
            assert!(energy.is_finite() && orbital_derivative.is_finite() && allowance.is_finite());
            derivatives.push(orbital_derivative);
            samples.push(json!({"t":t,"energy":energy,"orbital_derivative":orbital_derivative,
                "ao_derivative":ao_derivative,"derivative_crosscheck_error":ao_derivative-orbital_derivative,
                "ao_absolute_contraction":ao_magnitude,"orbital_absolute_contraction":orbital_magnitude,
                "solve_defect":solve_defect,"orthogonality_defect":orthogonality_defect,
                "metric_defect":metric_defect,"zero_endpoint_density_error":endpoint_identity,
                "empirical_rounding_allowance":allowance}));
            if index==16 {
                let reference=capture_orbital_update_reference(state).unwrap();
                let production_trial=trah_trial_wavefunction_from_step(state,&reference,
                    &baseline_focks,problem,scaled.view(),2,ScfTrahSettings::default()).unwrap();
                assert_eq!(production_trial.focc,state.focc);
                let cp=production_trial.density;
                actual_endpoint=Some(cp.clone());
                let mut delta=0.0_f64;let mut endpoint_terms=Vec::new();
                for spin in 0..2 {
                    let dp=&cp[spin]-&densities[spin];
                    delta=delta.max(dp.iter().copied().map(f64::abs).fold(0.0,f64::max));
                    endpoint_terms.extend(focks[spin].iter().zip(dp.iter()).map(|(f,p)|f*p));
                }
                let endpoint_linear_delta=lic12_compensated_sum(endpoint_terms.iter().copied());
                let endpoint_absolute_allowance=lic12_compensated_sum(endpoint_terms.iter().map(|v|v.abs()));
                let (canonical_state,canonical_energy)=lic12_probe_spin_energy(s,&basis,&h0,&mut prepared,&cp);energies+=1;
                actual_endpoint_state=Some(canonical_state.clone());
                let charge_delta=trial.qsh.iter().zip(&canonical_state.qsh).flat_map(|(a,b)|a.iter().zip(b).map(|(x,y)|(x-y).abs())).fold(0.0_f64,f64::max);
                assert!(delta<1e-12 && charge_delta<1e-12 && (canonical_energy-energy).abs()<1e-12);
                canonical_report=json!({"density_max_error":delta,"shell_charge_max_error":charge_delta,
                    "energy_rounding_delta":canonical_energy-energy,"raw_occupations_unchanged":true,
                    "endpoint_linear_delta":endpoint_linear_delta,"endpoint_absolute_allowance":endpoint_absolute_allowance,
                    "actual_production_energy_delta":canonical_energy-baseline_energy});
            }
        }
        let i4=lic12_simpson(&derivatives[..17],4);
        let i8=lic12_simpson(&derivatives[..17],2);
        let i16=lic12_simpson(&derivatives[..17],1);
        let rounding=samples.iter().map(|r|r["empirical_rounding_allowance"].as_f64().unwrap()).fold(0.0_f64,f64::max);
        let uncertainty=2.0*((i16-i8).abs().max((i8-i4).abs()))+rounding;
        let resolved=lic12_difference_resolved(i16,uncertainty);
        let mut production_base=baseline.clone();production_base.focc=state.focc.clone();production_base.kt=state.kt;
        let mut production_trial=actual_endpoint_state.unwrap();production_trial.focc=state.focc.clone();production_trial.kt=state.kt;
        let production_fock=lic12_prepared_spin_focks(s,&basis,&h0,&mut prepared,&production_trial);fock_builds+=1;
        let production_check=lic12_check_production_difference(s,&basis,&h0,&mut prepared,
            &production_base,&production_trial,&baseline_focks,&production_fock,case=="tiny_tenth");
        let endpoint_uncertainty=uncertainty+canonical_report["endpoint_absolute_allowance"].as_f64().unwrap();
        let actual_endpoint_resolved=lic12_difference_resolved(i16,endpoint_uncertainty);
        // Independent actual stored-density path. Intermediate densities are quadrature only.
        let endpoint=actual_endpoint.unwrap();
        let dp=(0..2).map(|spin|&endpoint[spin]-&state.density[spin]).collect::<Vec<_>>();
        let mut linear_derivatives=Vec::new();let mut linear_magnitudes=Vec::new();
        let mut linear_endpoint_energies=Vec::new();
        for index in 0..17 {
            let t=index as f64/16.0;
            let densities=if index==0 {state.density.clone()}else if index==16 {endpoint.clone()}
                else {(0..2).map(|spin|&state.density[spin]+&dp[spin].mapv(|v|t*v)).collect()};
            let (w,e)=lic12_probe_spin_energy(s,&basis,&h0,&mut prepared,&densities);energies+=1;
            let f=lic12_prepared_spin_focks(s,&basis,&h0,&mut prepared,&w);fock_builds+=1;
            let terms=(0..2).flat_map(|spin|f[spin].iter().zip(dp[spin].iter()).map(|(a,b)|a*b)).collect::<Vec<_>>();
            linear_magnitudes.push(lic12_compensated_sum(terms.iter().map(|v|v.abs())));
            linear_derivatives.push(lic12_compensated_sum(terms));
            if index==0||index==16 {linear_endpoint_energies.push(e);}
        }
        let linear4=lic12_simpson(&linear_derivatives,4);
        let linear8=lic12_simpson(&linear_derivatives,2);
        let linear16=lic12_simpson(&linear_derivatives,1);
        let linear_rounding=64.0*f64::EPSILON*state.coeff[0].nrows() as f64
            *linear_magnitudes.iter().copied().fold(0.0_f64,f64::max);
        let linear_uncertainty=2.0*(linear16-linear8).abs().max((linear8-linear4).abs())+linear_rounding;
        let linear_resolved=lic12_difference_resolved(linear16,linear_uncertainty);
        assert!(linear_resolved,"actual-density segment unresolved: {case} {linear16:e} +/- {linear_uncertainty:e}");
        assert_eq!(linear16.is_sign_negative(),case=="tiny_tenth","actual-density segment sign: {case}");
        assert!((linear16-linear8).abs()<linear16.abs()*1e-6 && (linear8-linear4).abs()<linear16.abs()*1e-6);
        if case=="large_control" {
            assert!((linear16-(linear_endpoint_energies[1]-linear_endpoint_energies[0])).abs()<2e-14);
        }
        let linear_report=json!({"signed_delta":linear16,"integrated_delta_4":linear4,
            "integrated_delta_8":linear8,"empirical_uncertainty":linear_uncertainty,
            "status":if linear_resolved {"empirically_resolved"}else{"unresolved"},
            "endpoint_derivatives":[linear_derivatives[0],linear_derivatives[16]],
            "max_absolute_contraction":linear_magnitudes.iter().copied().fold(0.0_f64,f64::max),
            "direct_endpoint_delta":linear_endpoint_energies[1]-linear_endpoint_energies[0]});
        assert!(resolved,"unresolved difference for {case}: {i16:e} +/- {uncertainty:e}");
        assert!((i16-i8).abs()<i16.abs()*1e-6 && (i8-i4).abs()<i16.abs()*1e-6);
        if case=="rejected"||case=="tiny_tenth" {assert!(i16<0.0)}else{assert!(i16>0.0)}
        let e0=samples[0]["energy"].as_f64().unwrap();let e1=samples[16]["energy"].as_f64().unwrap();
        let fd=(samples[18]["energy"].as_f64().unwrap()-samples[17]["energy"].as_f64().unwrap())/0.002;
        if case=="large_control" {assert!((i16-(e1-e0)).abs()<2e-14);assert!((fd-derivatives[8]).abs()<1e-11);}
        assert!((e0-baseline_energy).abs()<1e-14);
        let (restored,restored_energy)=lic12_probe_spin_energy(s,&basis,&h0,&mut prepared,&state.density);energies+=1;
        let restored_focks=lic12_prepared_spin_focks(s,&basis,&h0,&mut prepared,&restored);fock_builds+=1;
        let restore_fock_error=restored_focks.iter().zip(&baseline_focks)
            .flat_map(|(a,b)|a.iter().zip(b).map(|(x,y)|(x-y).abs())).fold(0.0_f64,f64::max);
        assert_eq!(restored_energy.to_bits(),baseline_energy.to_bits());assert!(restore_fock_error<1e-14);
        rows.push(json!({"case":case,"step_norm":vector_norm(scaled.view()),"samples":samples,
            "midpoint_energy_fd":fd,"midpoint_derivative_fd_error":fd-derivatives[8],
            "direct_total_delta":e1-e0,"integrated_delta_4":i4,"integrated_delta_8":i8,
            "signed_delta":i16,"empirical_uncertainty":uncertainty,"status":"empirically_resolved",
            "actual_endpoint_uncertainty":endpoint_uncertainty,"actual_endpoint_status":if actual_endpoint_resolved {"empirically_resolved"}else{"unresolved"},
            "actual_density_segment":linear_report,"production_sampler":production_check,
            "inactive_canonicalization":canonical_report,"restored_energy_error":restored_energy-baseline_energy,
            "restored_fock_max_error":restore_fock_error}));
    }
    let mut toys=Vec::new();
    for theta in [-1e-8_f64,1e-8,0.01] {
        let b=1e-8;let gap=0.01;let mut derivatives=Vec::new();
        for i in 0..17 {let t=i as f64/16.0;let a=t*theta/2.0;let den=1.0+a*a;
            let c=(1.0-a*a)/den;let sn=2.0*a/den;
            let cp=-2.0*a*theta/(den*den);let sp=theta*(1.0-a*a)/(den*den);
            derivatives.push(2.0*b*(cp*sn+c*sp)+2.0*gap*sn*sp);
        }
        let a=theta/2.0;let c=(1.0-a*a)/(1.0+a*a);let sn=2.0*a/(1.0+a*a);
        let exact=2.0*b*c*sn+gap*sn*sn;let integrated=lic12_simpson(&derivatives,1);
        assert!((integrated-exact).abs()<1e-10*exact.abs());
        assert_eq!(integrated.is_sign_negative(),exact.is_sign_negative());
        toys.push(json!({"theta":theta,"analytic_delta":exact,"direct_total_delta":(-34.0+exact)-(-34.0),
            "integrated_delta_4":lic12_simpson(&derivatives,4),
            "integrated_delta_8":lic12_simpson(&derivatives,2),"integrated_delta_16":integrated}));
    }
    for (delta,error) in [(f64::NAN,0.0),(1.0,f64::INFINITY),(f64::INFINITY,1.0),(1e-20,1e-19),(0.0,0.0),(1.0,-1.0)] {
        assert!(!lic12_difference_resolved(delta,error));
    }
    // Independent straight-density-segment toy: E(x)=-34+b*x+h*x*x/2.
    // Its analytic endpoint difference is evaluated without subtracting total energies.
    let mut segment_toys=Vec::new();
    for dx in [-1e-8_f64,1e-8,0.0,0.01] {
        let b=2e-8;let h=0.01;
        let derivative=(0..17).map(|i|(b+h*(i as f64/16.0)*dx)*dx).collect::<Vec<_>>();
        let exact=b*dx+0.5*h*dx*dx;
        let q4=lic12_simpson(&derivative,4);let q8=lic12_simpson(&derivative,2);let q16=lic12_simpson(&derivative,1);
        let error=2.0*(q16-q8).abs().max((q8-q4).abs())
            +64.0*f64::EPSILON*derivative.iter().copied().map(f64::abs).fold(0.0_f64,f64::max);
        let resolved=lic12_difference_resolved(q16,error);
        assert_eq!(resolved,dx!=0.0);
        if dx!=0.0 {assert_eq!(q16.is_sign_negative(),exact.is_sign_negative());assert!((q16-exact).abs()<=error);}
        else {assert_eq!(q16,0.0);}
        segment_toys.push(json!({"dx":dx,"analytic_delta":exact,"integrated_delta":q16,
            "empirical_uncertainty":error,"resolved":resolved,"direct_total_delta":(-34.0+exact)-(-34.0)}));
    }
    for bad in [f64::NAN,f64::INFINITY,f64::NEG_INFINITY] {
        let mut derivative=vec![0.0;17];derivative[8]=bad;
        assert!(!lic12_difference_resolved(lic12_simpson(&derivative,1),0.0));
    }
    json!({"rows":rows,"analytic_toys":toys,"density_segment_toys":segment_toys,"full_physical_fock_builds":fock_builds,
        "full_energy_evaluations":energies,"macrocycles":0,"accepted_state_updates":0,
        "raw_occupations":state.focc.iter().map(|v|v.to_vec()).collect::<Vec<_>>(),
        "scope":"T=0, fixed raw occupations including stored noninteger values, exact Cayley, CPU g-xTB fixture, no field, stabilizers enabled, same prepared runtime",
        "uncertainty_semantics":"empirical quadrature+arithmetic allowance, not a rigorous bound on model/Fock construction"})
}



#[test]
#[ignore = "zero-update independent Aufbau projection and original full-Fock contract"]
fn doubled_lic12_saved_original_contract_gate() {
    use serde_json::json;
    let started=std::time::Instant::now();
    let s=lic12_native_probe_structure().central_cell_canonicalized().unwrap();
    let (basis,h0,mut prepared)=prepare_gxtb_trace_state(&s);
    let state=crate::electronic::load_wavefunction(std::env::var("GXTBTB_RESTART_INPUT").unwrap(),&basis,&s).unwrap();
    let overlap=prepared.runtime_view_mut().unwrap().geometry.unwrap().integrals.overlap.clone();
    let (base,e0)=lic12_probe_spin_energy(&s,&basis,&h0,&mut prepared,&state.density);
    let focks=lic12_prepared_spin_focks(&s,&basis,&h0,&mut prepared,&base);
    let n=overlap.nrows();
    let sm=nalgebra::DMatrix::from_fn(n,n,|i,j|overlap[[i,j]]);
    let x=sm.clone().cholesky().unwrap().l().try_inverse().unwrap().transpose();
    let mut projected=state.clone();let mut spectra=Vec::new();
    for spin in 0..2 {
        let f=nalgebra::DMatrix::from_fn(n,n,|i,j|focks[spin][[i,j]]);
        let eig=nalgebra::linalg::SymmetricEigen::new(x.transpose()*&f*&x);
        let mut order=(0..n).collect::<Vec<_>>();
        order.sort_by(|&i,&j|eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));
        let c=&x*&eig.eigenvectors;
        projected.coeff[spin]=Array2::from_shape_fn((n,n),|(i,j)|c[(i,order[j])]);
        projected.emo[spin]=Array1::from_shape_fn(n,|i|eig.eigenvalues[order[i]]);
        spectra.push(json!({"spin":spin,"gap":projected.emo[spin][49]-projected.emo[spin][48],
            "metric_defect":(&projected.coeff[spin].t().dot(&overlap).dot(&projected.coeff[spin])-&Array2::<f64>::eye(n)).iter().map(|v|v.abs()).fold(0.0_f64,f64::max)}));
    }
    let mut rows=Vec::new();
    for strict_integer in [false,true] {
        let mut candidate=projected.clone();
        if strict_integer {for occ in &mut candidate.focc {for i in 0..n {occ[i]=if i<49 {1.0}else{0.0};}}}
        candidate.update_density();
        let (refreshed,e)=lic12_probe_spin_energy(&s,&basis,&h0,&mut prepared,&candidate.density);
        let next_focks=lic12_prepared_spin_focks(&s,&basis,&h0,&mut prepared,&refreshed);
        let mut mixer=crate::scf::fock_diis::FockDiisMixer::from_policy(n,2,&crate::scf::fock_diis::GxtbScfPolicy::production_defaults());
        mixer.observe_unmixed_fock(&focks).unwrap();mixer.observe_unmixed_fock(&next_focks).unwrap();
        let rms=mixer.latest_error_rmsd().unwrap();
        let direct_rms=(lic12_compensated_sum((0..2).flat_map(|spin|focks[spin].iter().zip(next_focks[spin].iter()).map(|(a,b)|(a-b)*(a-b))))/(2*n*n) as f64).sqrt();
        assert!((rms-direct_rms).abs()<1e-18);
        let mut spins=Vec::new();
        for spin in 0..2 {
            let dp=&candidate.density[spin]-&state.density[spin];
            let mut compensated=Array2::zeros((n,n));
            for i in 0..n {for j in 0..n {
                compensated[[i,j]]=lic12_compensated_sum((0..n).map(|k|candidate.coeff[spin][[i,k]]*candidate.focc[spin][k]*candidate.coeff[spin][[j,k]]));
            }}
            let formation_delta=&compensated-&candidate.density[spin];
            let c=&candidate.coeff[spin];
            let sc=Array2::from_shape_fn((n,n),|(i,j)|lic12_compensated_sum((0..n).map(|k|overlap[[i,k]]*c[[k,j]])));
            let metric_comp=Array2::from_shape_fn((n,n),|(i,j)|lic12_compensated_sum((0..n).map(|k|c[[k,i]]*sc[[k,j]])));
            let metric_plain=c.t().dot(&overlap).dot(c);
            spins.push(json!({"spin":spin,
                "delta_electrons":lic12_compensated_sum(overlap.iter().zip(dp.iter()).map(|(a,b)|a*b)),
                "electron_number":lic12_compensated_sum(overlap.iter().zip(candidate.density[spin].iter()).map(|(a,b)|a*b)),
                "raw_occupation_sum":candidate.focc[spin].sum(),
                "density_max_change":dp.iter().map(|v|v.abs()).fold(0.0_f64,f64::max),
                "compensated_metric_max_defect":(&metric_comp-&Array2::<f64>::eye(n)).iter().map(|v|v.abs()).fold(0.0_f64,f64::max),
                "plain_metric_max_defect":(&metric_plain-&Array2::<f64>::eye(n)).iter().map(|v|v.abs()).fold(0.0_f64,f64::max),
                "compensated_density_max_difference":formation_delta.iter().map(|v|v.abs()).fold(0.0_f64,f64::max),
                "compensated_density_fock_contribution":lic12_compensated_sum(next_focks[spin].iter().zip(formation_delta.iter()).map(|(a,b)|a*b)),
                "compensated_density_particle_change":lic12_compensated_sum(overlap.iter().zip(formation_delta.iter()).map(|(a,b)|a*b))}));
        }
        let label=if strict_integer {"strict_integer_aufbau"}else{"preserved_raw_occupations"};
        lic12_save_checkpoint(&format!("{}-{label}.npz",std::env::var("GXTBTB_CHECKPOINT").unwrap()),&s,&candidate);
        rows.push(json!({"case":label,"energy":e,"energy_delta":e-e0,"packed_full_fock_rms":rms,
            "direct_full_fock_rms":direct_rms,"original_pair_energy_fock_thresholds_pass":(e-e0).abs()<1e-10&&rms<1e-8,
            "spins":spins,"independent_stationarity":lic12_spin_stationarity(&s,&candidate)}));
    }
    let report=json!({"source_energy":e0,"spectra":spectra,"projections":rows,"accepted_updates":0,"macrocycles":0,
        "note":"Independent one-map proximity, not historical convergence or strict certificate acceptance; compensated products diagnostic only",
        "elapsed_seconds":started.elapsed().as_secs_f64()});
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
}


#[test]
#[ignore = "separate original energy/full-Fock contract center and independent restart, unrestricted CPU"]
fn doubled_lic12_original_contract_center_restart() {
    use serde_json::json;
    let started=std::time::Instant::now();
    let s=lic12_native_probe_structure().central_cell_canonicalized().unwrap();
    let system=crate::xtb::gxtb::GxtbSystem::new(&s,crate::xtb::gxtb::ResponseLevel::Gradient).unwrap();
    let input=std::env::var("GXTBTB_RESTART_INPUT").unwrap();
    let initial=crate::electronic::load_wavefunction(&input,&system.basis,&s).unwrap();
    let raw=initial.focc.clone();let nel=initial.nel.clone();
    let prefix=std::env::var("GXTBTB_CHECKPOINT").unwrap();
    let center=lic12_native_probe_stage(&s,Some(initial),None,250);
    lic12_save_checkpoint(&format!("{prefix}-center.npz"),&s,&center.wavefunction);
    let center_raw=center.wavefunction.focc==raw&&center.wavefunction.nel==nel;
    let center_pass=center_raw&&center.iterations>=2&&center.delta_e.abs()<1e-10&&center.delta_p<1e-8;
    let mut report=json!({"contract":"original energy1e-10Ha and packed full-Fock RMS1e-8; unrestricted CPU T0",
        "input":input,"center":lic12_native_probe_report(&center),"center_raw_state_preserved":center_raw,
        "center_original_contract_pass":center_pass,"center_strict_diagnostics":lic12_spin_stationarity(&s,&center.wavefunction),
        "derivative_validation_started":false,"strict_certificate_accepted":false});
    if center_pass {
        let saved=crate::electronic::load_wavefunction(format!("{prefix}-center.npz"),&system.basis,&s).unwrap();
        let restart=lic12_native_probe_stage(&s,Some(saved),None,250);
        lic12_save_checkpoint(&format!("{prefix}-restart.npz"),&s,&restart.wavefunction);
        let same=restart.wavefunction.focc==raw&&restart.wavefunction.nel==nel;
        let pass=same&&restart.iterations>=2&&restart.delta_e.abs()<1e-10&&restart.delta_p<1e-8&&(restart.energy-center.energy).abs()<1e-10;
        report["restart"]=lic12_native_probe_report(&restart);
        report["restart_raw_state_preserved"]=json!(same);
        report["independent_restart_energy_delta"]=json!(restart.energy-center.energy);
        report["restart_strict_diagnostics"]=lic12_spin_stationarity(&s,&restart.wavefunction);
        report["original_contract_center_restart_pass"]=json!(pass);
        report["additional_cycles"]=json!(center.iterations+restart.iterations);
    }else {
        report["original_contract_center_restart_pass"]=json!(false);
        report["additional_cycles"]=json!(center.iterations);
    }
    report["elapsed_seconds"]=json!(started.elapsed().as_secs_f64());
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
}


#[test]
#[ignore = "zero-cycle returned center physical energy and diagonalized operator ownership"]
fn doubled_lic12_returned_center_identity_gate() {
    use serde_json::json;
    let s=lic12_native_probe_structure().central_cell_canonicalized().unwrap();
    let (basis,h0,mut prepared)=prepare_gxtb_trace_state(&s);
    let state=crate::electronic::load_wavefunction(std::env::var("GXTBTB_RESTART_INPUT").unwrap(),&basis,&s).unwrap();
    let overlap=prepared.runtime_view_mut().unwrap().geometry.unwrap().integrals.overlap.clone();
    let (refreshed,energy)=lic12_probe_spin_energy(&s,&basis,&h0,&mut prepared,&state.density);
    let physical=lic12_prepared_spin_focks(&s,&basis,&h0,&mut prepared,&refreshed);
    let n=overlap.nrows();let mut operators=Vec::new();let mut rows=Vec::new();
    for spin in 0..2 {
        let c=&state.coeff[spin];let metric=c.t().dot(&overlap).dot(c);
        let metric_defect=(&metric-&Array2::<f64>::eye(n)).iter().map(|v|v.abs()).fold(0.0_f64,f64::max);
        assert!(metric_defect<1e-12,"complete metric frame is required to reconstruct diagonalized operator");
        let sc=overlap.dot(c);let mut weighted=sc.clone();
        for j in 0..n {weighted.column_mut(j).mapv_inplace(|v|v*state.emo[spin][j]);}
        let operator=weighted.dot(&sc.t());
        let residual=&operator.dot(c)-&sc.dot(&Array2::from_diag(&state.emo[spin]));
        rows.push(json!({"spin":spin,"metric_defect":metric_defect,
            "reconstructed_eigen_equation_defect":residual.iter().map(|v|v.abs()).fold(0.0_f64,f64::max),
            "physical_vs_diagonalized_operator_max":(&physical[spin]-&operator).iter().map(|v|v.abs()).fold(0.0_f64,f64::max),
            "population_qsh_refresh_max":refreshed.qsh[spin].iter().zip(state.qsh[spin].iter()).map(|(a,b)|(a-b).abs()).fold(0.0_f64,f64::max)}));
        operators.push(operator);
    }
    let mut mixer=crate::scf::fock_diis::FockDiisMixer::from_policy(n,2,&crate::scf::fock_diis::GxtbScfPolicy::production_defaults());
    mixer.observe_unmixed_fock(&operators).unwrap();mixer.observe_unmixed_fock(&physical).unwrap();
    let rms=mixer.latest_error_rmsd().unwrap();
    let reported:f64=std::env::var("GXTBTB_REPORTED_ENERGY").unwrap().parse().unwrap();
    let report=json!({"full_physical_electronic_energy":energy,"reported_electronic_energy":reported,
        "physical_minus_reported_energy":energy-reported,"physical_F_returned_P_vs_diagonalized_operator_packed_rms":rms,
        "original_full_fock_threshold_pass":rms<1e-8,"channels":rows,
        "terminal_diis_coefficients":null,"terminal_mixer":"cycle3 simple damping0.2; DIIS startscycle4",
        "reported_residual_generations":"RMS[F(P2)-M2], before M3=0.2F(P2)+0.8M2 produces P3",
        "reported_energy_generation":"evaluated on updated P3 after density/population refresh",
        "macrocycles":0,"accepted_updates":0});
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
}


#[test]
#[ignore = "red/green three-cycle returned-state convergence guard replay"]
fn doubled_lic12_returned_state_convergence_guard() {
    let s=lic12_native_probe_structure().central_cell_canonicalized().unwrap();
    let system=crate::xtb::gxtb::GxtbSystem::new(&s,crate::xtb::gxtb::ResponseLevel::Gradient).unwrap();
    let state=crate::electronic::load_wavefunction(std::env::var("GXTBTB_RESTART_INPUT").unwrap(),&system.basis,&s).unwrap();
    let result=lic12_native_probe_stage(&s,Some(state),None,3);
    let report=lic12_native_probe_report(&result);
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    assert!(!matches!(result.status,ConvergenceStatus::FullyConverged),
        "input-map residual must not accept a returned state with physical Fock residual above1e-8");
    assert!(result.delta_p>=1e-8,"rejected candidate must publish its returned-state residual");
}


#[test]
#[ignore = "four-cycle forced continuation verifies candidate-check cache neutrality"]
fn doubled_lic12_returned_guard_continuation_parity() {
    let s=lic12_native_probe_structure().central_cell_canonicalized().unwrap();
    let system=crate::xtb::gxtb::GxtbSystem::new(&s,crate::xtb::gxtb::ResponseLevel::Gradient).unwrap();
    let state=crate::electronic::load_wavefunction(std::env::var("GXTBTB_RESTART_INPUT").unwrap(),&system.basis,&s).unwrap();
    let guarded=lic12_native_probe_stage(&s,Some(state.clone()),None,4);
    struct ResetSuppression;
    impl Drop for ResetSuppression {
        fn drop(&mut self) {SUPPRESS_SCF_RETURN_FOR_TEST.with(|value|value.set(false));}
    }
    SUPPRESS_SCF_RETURN_FOR_TEST.with(|value|value.set(true));
    let reset=ResetSuppression;
    let control=lic12_native_probe_stage(&s,Some(state),None,4);
    drop(reset);
    assert_eq!(guarded.iterations,4);assert_eq!(control.iterations,4);
    assert_eq!(guarded.wavefunction.density,control.wavefunction.density);
    assert_eq!(guarded.wavefunction.coeff,control.wavefunction.coeff);
    assert_eq!(guarded.wavefunction.focc,control.wavefunction.focc);
    assert_eq!(guarded.energy.to_bits(),control.energy.to_bits());
    assert_eq!(guarded.info.macrocycle_traces.len(),4,"enable matrix traces for parity");
    assert_eq!(control.info.macrocycle_traces.len(),4);
    let checks=guarded.info.macrocycle_traces.iter().filter(|r|r.returned_state_fock_rmsd.is_some()).count();
    assert!(checks>0);assert!(control.info.macrocycle_traces.iter().all(|r|r.returned_state_fock_rmsd.is_none()));
    for (a,b) in guarded.info.macrocycle_traces.iter().zip(&control.info.macrocycle_traces) {
        assert_eq!(a.source_density,b.source_density);assert_eq!(a.raw_fock,b.raw_fock);
        assert_eq!(a.diis_fock,b.diis_fock);assert_eq!(a.solved_fock,b.solved_fock);
        assert_eq!(a.density,b.density);assert_eq!(a.input_fock_rmsd,b.input_fock_rmsd);
        assert_eq!(a.energy.to_bits(),b.energy.to_bits());
    }
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&serde_json::json!({
        "guarded":lic12_native_probe_report(&guarded),"control":lic12_native_probe_report(&control),
        "candidate_checks":checks,"bitwise_raw_mixed_density_energy_parity":true,
        "additional_reproduction_cycles":8})).unwrap()+"\n").unwrap();
}

fn lic12_terminal_constraint_gate(s:&Structure,state:&ElectronicState,
    problem:&OrbitalRotationProblem,step:&Array1<f64>,settings:ScfTrahSettings)->serde_json::Value {
    use serde_json::json;
    let (basis,h0,mut prepared)=prepare_gxtb_trace_state(s);
    let overlap=prepared.runtime_view_mut().unwrap().geometry.unwrap().integrals.overlap.clone();
    let (baseline,e0)=lic12_probe_spin_energy(s,&basis,&h0,&mut prepared,&state.density);
    let focks=lic12_prepared_spin_focks(s,&basis,&h0,&mut prepared,&baseline);
    let reference=capture_orbital_update_reference(state).unwrap();
    let rotated=apply_orbital_rotation(&reference.coefficients,&problem.layout,step.view(),2,settings.orbital_update).unwrap();
    let (canonical,emo)=canonicalize_inactive_orbitals(&focks,&rotated,&reference.occupations,2).unwrap();
    let trial=trah_trial_wavefunction_from_step(state,&reference,&focks,problem,step.view(),2,settings).unwrap();
    assert_eq!(trial.coeff,canonical);assert_eq!(trial.focc,state.focc);
    let density=|c:&Vec<Array2<f64>>| (0..2).map(|spin|{
        let mut w=c[spin].clone();
        for j in 0..w.ncols(){w.column_mut(j).mapv_inplace(|v|v*state.focc[spin][j]);}
        w.dot(&c[spin].t())
    }).collect::<Vec<_>>();
    let mut ideal=state.clone();ideal.coeff=rotated;ideal.density=density(&ideal.coeff);
    let mut canon=state.clone();canon.coeff=canonical;canon.emo=emo;canon.density=density(&canon.coeff);
    let prefix=std::env::var("GXTBTB_CHECKPOINT").unwrap();
    let stages=[("baseline",state),("cayley",&ideal),("canonical",&canon),("production",&trial)];
    let mut rows=Vec::new();
    for (index,(name,w)) in stages.iter().enumerate() {
        lic12_save_checkpoint(&format!("{prefix}-{name}.npz"),s,w);
        let reconstructed=density(&w.coeff);
        let (refreshed,e)=lic12_probe_spin_energy(s,&basis,&h0,&mut prepared,&w.density);
        let previous=if index==0 {state}else{stages[index-1].1};
        let mut spins=Vec::new();
        for spin in 0..2 {
            let c=&w.coeff[spin];let c0=&state.coeff[spin];let dc=c-c0;
            let metric=c.t().dot(&overlap).dot(c);
            let dmetric=dc.t().dot(&overlap).dot(c0)+c0.t().dot(&overlap).dot(&dc)+dc.t().dot(&overlap).dot(&dc);
            let fmo=c0.t().dot(&focks[spin]).dot(c0);
            let dp=&w.density[spin]-&state.density[spin];
            let local_dp=&w.density[spin]-&previous.density[spin];
            let leading=lic12_compensated_sum((0..c.ncols()).map(|i|state.focc[spin][i]*fmo[[i,i]]*dmetric[[i,i]]));
            let full=lic12_compensated_sum((0..c.ncols()).flat_map(|i|(0..c.ncols()).map(move|j|(i,j)))
                .map(|(i,j)|0.5*(state.focc[spin][i]+state.focc[spin][j])*fmo[[i,j]]*dmetric[[i,j]]));
            spins.push(json!({"spin":spin,
                "electron_number":lic12_compensated_sum(overlap.iter().zip(w.density[spin].iter()).map(|(a,b)|a*b)),
                "delta_electron_number":lic12_compensated_sum(overlap.iter().zip(dp.iter()).map(|(a,b)|a*b)),
                "local_delta_electron_number":lic12_compensated_sum(overlap.iter().zip(local_dp.iter()).map(|(a,b)|a*b)),
                "raw_occupation_sum":lic12_compensated_sum(w.focc[spin].iter().copied()),
                "raw_occupation_max_change":w.focc[spin].iter().zip(state.focc[spin].iter()).map(|(a,b)|(a-b).abs()).fold(0.0_f64,f64::max),
                "metric_max_defect":(&metric-&Array2::<f64>::eye(c.ncols())).iter().map(|v|v.abs()).fold(0.0_f64,f64::max),
                "stable_delta_metric_max":dmetric.iter().map(|v|v.abs()).fold(0.0_f64,f64::max),
                "constraint_diagonal_linear_energy":leading,"constraint_full_multiplier_linear_energy":full,
                "density_reconstruction_max_error":(&w.density[spin]-&reconstructed[spin]).iter().map(|v|v.abs()).fold(0.0_f64,f64::max),
                "baseline_fock_linear_energy":lic12_compensated_sum(focks[spin].iter().zip(dp.iter()).map(|(a,b)|a*b)),
                "local_baseline_fock_linear_energy":lic12_compensated_sum(focks[spin].iter().zip(local_dp.iter()).map(|(a,b)|a*b)),
                "qat_max_change":refreshed.qat[spin].iter().zip(baseline.qat[spin].iter()).map(|(a,b)|(a-b).abs()).fold(0.0_f64,f64::max),
                "qsh_max_change":refreshed.qsh[spin].iter().zip(baseline.qsh[spin].iter()).map(|(a,b)|(a-b).abs()).fold(0.0_f64,f64::max)}));
        }
        rows.push(json!({"stage":name,"direct_energy_delta":e-e0,"spins":spins}));
    }
    let dp=(0..2).map(|spin|&trial.density[spin]-&state.density[spin]).collect::<Vec<_>>();
    let mut derivatives=Vec::new();let mut magnitudes=Vec::new();
    for index in 0..17 {
        let t=index as f64/16.0;
        let p=if index==0 {state.density.clone()}else if index==16 {trial.density.clone()}
            else {(0..2).map(|spin|&state.density[spin]+&dp[spin].mapv(|v|v*t)).collect()};
        let (w,_)=lic12_probe_spin_energy(s,&basis,&h0,&mut prepared,&p);
        let f=lic12_prepared_spin_focks(s,&basis,&h0,&mut prepared,&w);
        let terms=(0..2).flat_map(|spin|f[spin].iter().zip(dp[spin].iter()).map(|(a,b)|a*b)).collect::<Vec<_>>();
        derivatives.push(lic12_compensated_sum(terms.iter().copied()));
        magnitudes.push(lic12_compensated_sum(terms.iter().map(|v|v.abs())));
    }
    let i4=lic12_simpson(&derivatives,4);let i8=lic12_simpson(&derivatives,2);let i16=lic12_simpson(&derivatives,1);
    let uncertainty=2.0*(i16-i8).abs().max((i8-i4).abs())+64.0*f64::EPSILON*state.coeff[0].nrows() as f64*magnitudes.iter().copied().fold(0.0_f64,f64::max);
    json!({"stages":rows,"actual_density_delta":i16,"integral4":i4,"integral8":i8,
        "empirical_uncertainty":uncertainty,"empirically_resolved":lic12_difference_resolved(i16,uncertainty),
        "step_norm":vector_norm(step.view()),"directional_derivative":problem.gradient.dot(step),
        "gradient_norm":problem.gradient_norm(),"macrocycles":0,"accepted_state_updates":0})
}

#[test]
#[ignore = "read-only one-micro-step stagnation discriminator from saved terminal"]
fn doubled_lic12_saved_micro_step_gate() {
    use serde_json::json;
    let started=std::time::Instant::now();
    let s=lic12_native_probe_structure().central_cell_canonicalized().unwrap();
    let system=crate::xtb::gxtb::GxtbSystem::new(&s,crate::xtb::gxtb::ResponseLevel::Gradient).unwrap();
    let input=std::env::var("GXTBTB_RESTART_INPUT").unwrap();
    let state=crate::electronic::load_wavefunction(&input,&system.basis,&s).unwrap();
    let calc=crate::xtb::Gxtb::default().prepare(s.clone()).unwrap();
    let ledger=calc.fixed_density_full_ledger(&state,&crate::xtb::ScfOptions::default()).unwrap();
    assert!(initial_orbital_reference_is_coherent(&state,&ledger.matrices.overlap).unwrap());
    let occupations=(0..2).map(|spin|state.logical_occupation(spin).unwrap()).collect::<Vec<_>>();
    let problem=OrbitalRotationProblem::build(ledger.matrices.hamiltonian.as_ref().unwrap(),
        &state.coeff,&state.emo,&occupations,2,1e-6).unwrap();
    let (basis,h0,mut prepared)=prepare_gxtb_trace_state(&s);
    let (_,energy)=lic12_probe_spin_energy(&s,&basis,&h0,&mut prepared,&state.density);
    // Match GxtbIterationPolicy: method hooks exclusively own spin response.
    let mut rows=Vec::new();
    reset_trah_ao_sigma_response_calls();reset_trah_ao_sigma_fd_fock_builds();
    for radius in [0.4,1e-8] {
        if std::env::var_os("GXTBTB_CONSTRAINT_GATE").is_some() && radius!=1e-8 {continue;}
        let settings=ScfTrahSettings {enabled:true,max_reduced_dimension:6,
            min_tol_micro:1e-8,gradient_tolerance:1e-10,randomize:false,trust_radius:radius,
            ..ScfTrahSettings::default()};
        let (result,sigma_direction)={
            let runtime=prepared.runtime_view_mut().unwrap();let geometry=runtime.geometry.unwrap();
            let PreparedMethodScfRuntimeMut::Gxtb(gxtb)=runtime.method else {panic!("gxtb")};
            let hooks=GxtbScfHooks::new(&gxtb.aes,&mut gxtb.shell_tb_runtime,
                &gxtb.spin_polarization,gxtb.pre_scf_components.as_deref(),
                &gxtb.model,&mut gxtb.model_cache,crate::xtb::gxtb::scf::IterationPolicy::CpuF64,
                #[cfg(all(feature="webgpu",not(target_arch="wasm32")))] None);
            let mut response=ScfAoSigmaResponse::new_with_method_hooks(
                &state,&h0,false,true,&s,&basis,&geometry.integrals.overlap,geometry.integrals,
                geometry.sparse_kernel_cache,geometry.mulliken_projection_cache,
                None,None,&hooks,runtime.cn,None,None,None,true,gxtb.dispersion.as_ref(),None,
                gxtb.dense_fock.as_mut().map(|f|f.as_mut() as &mut dyn DenseFockContribution),
                0.0,None).unwrap();
            let result=TrahOrbitalController::new(settings).solve(&problem,Some(&mut response)).unwrap().unwrap();
            let direction=result.step.mapv(|v|v/vector_norm(result.step.view()));
            let rf=response.response_focks(&problem,direction.view()).unwrap();
            let sigma=problem.sigma_from_response_focks(direction.view(),&rf).unwrap();
            (result,sigma)
        };
        if std::env::var_os("GXTBTB_CONSTRAINT_GATE").is_some() {
            let mut report=lic12_terminal_constraint_gate(&s,&state,&problem,&result.step,settings);
            report["predicted_reduction"]=json!(result.predicted_reduction);
            report["elapsed_seconds"]=json!(started.elapsed().as_secs_f64());
            fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
            return;
        }
        if std::env::var_os("GXTBTB_CANCELLATION_GATE").is_some() {
            let report=lic12_cancellation_gate(&s,&state,&problem,&result.step);
            fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
            return;
        }
        let norm=vector_norm(result.step.view());
        let direction=problem.gradient.dot(&result.step);
        let margin=1e-12*problem.gradient_norm().max(1.0)*norm.max(1.0);
        let mut energies=Vec::new();
        for sign in [-1.0,1.0] {
            let step=result.step.mapv(|v|sign*v);
            let c=crate::scf::orbital_rotation::apply_orbital_rotation(
                &state.coeff,&problem.layout,step.view(),2,ScfTrahOrbitalUpdate::Cayley).unwrap();
            let mut densities=Vec::new();
            for spin in 0..2 {
                let mut weighted=c[spin].clone();
                for j in 0..c[spin].ncols() {weighted.column_mut(j).mapv_inplace(|v|v*state.focc[spin][j]);}
                densities.push(weighted.dot(&c[spin].t()));
            }
            let (_,e)=lic12_probe_spin_energy(&s,&basis,&h0,&mut prepared,&densities);
            energies.push(json!({"sign":sign,"energy":e,"delta":e-energy}));
        }
        let unit=result.step.mapv(|v|v/norm);
        let sigma_curvature=unit.dot(&sigma_direction);
        let clipped_sigma=sigma_direction.mapv(|v|v*norm);
        let clipped_lambda=result.alpha*direction;
        let clipped_residual=&clipped_sigma+&problem.gradient.mapv(|v|v*result.alpha)
            -&result.step.mapv(|v|v*clipped_lambda);
        let mut curvature_rows=Vec::new();
        if radius==0.4 {
            for h in [1e-3,1e-2] {
                let mut es=Vec::new();let mut gs=Vec::new();
                for sign in [-1.0,1.0] {
                    let step=unit.mapv(|v|sign*h*v);
                    let c=crate::scf::orbital_rotation::apply_orbital_rotation(
                        &state.coeff,&problem.layout,step.view(),2,ScfTrahOrbitalUpdate::Cayley).unwrap();
                    let mut densities=Vec::new();
                    for spin in 0..2 {
                        let mut weighted=c[spin].clone();
                        for j in 0..c[spin].ncols() {weighted.column_mut(j).mapv_inplace(|v|v*state.focc[spin][j]);}
                        densities.push(weighted.dot(&c[spin].t()));
                    }
                    let (trial,e)=lic12_probe_spin_energy(&s,&basis,&h0,&mut prepared,&densities);
                    let physical=calc.fixed_density_full_ledger(&trial,&crate::xtb::ScfOptions::default()).unwrap();
                    let gp=OrbitalRotationProblem::build(physical.matrices.hamiltonian.as_ref().unwrap(),
                        &c,&state.emo,&occupations,2,1e-6).unwrap();
                    es.push(e);gs.push(gp.gradient);
                }
                let numeric_sigma=(&gs[1]-&gs[0]).mapv(|v|v/(2.0*h));
                curvature_rows.push(json!({"h":h,"minus_energy_delta":es[0]-energy,"plus_energy_delta":es[1]-energy,
                    "energy_gradient":(es[1]-es[0])/(2.0*h),"analytic_gradient":problem.gradient.dot(&unit),
                    "energy_curvature":(es[1]+es[0]-2.0*energy)/(h*h),
                    "gradient_curvature":unit.dot(&numeric_sigma),"sigma_curvature":sigma_curvature,
                    "sigma_vector_max_error":(&numeric_sigma-&sigma_direction).iter().copied().map(f64::abs).fold(0.0,f64::max)}));
            }
        }
        rows.push(json!({"radius":radius,"gradient_norm":problem.gradient_norm(),"step_norm":norm,
            "sigma_curvature":sigma_curvature,
            "cached_model_implied_curvature":-2.0*(result.predicted_reduction+direction)/(norm*norm),
            "post_clipping_augmented_residual":vector_norm(clipped_residual.view()),
            "small_direction_curvature":curvature_rows,
            "directional_derivative":direction,"descent_margin":margin,
            "guard_accepts":orbital_step_is_acceptable(&problem,result.step.view(),radius),
            "relative_descent_cosine":-direction/(norm*problem.gradient_norm()),
            "predicted_reduction":result.predicted_reduction,"micro_residual":result.residual_norm,
            "micro_threshold":(settings.tol_fac_micro*problem.gradient_norm()).max(settings.min_tol_micro),
            "micro_iterations":result.iterations,"trust_radius_hit":result.trust_radius_hit,
            "energies":energies}));
    }
    let report=json!({"input_checkpoint":input,"input_energy":energy,"rows":rows,
        "accepted_state_updates":0,"macrocycles":0,"sigma_calls":trah_ao_sigma_response_calls(),
        "fd_fock_builds":trah_ao_sigma_fd_fock_builds(),"energy_evaluations":9,
        "extra_physical_gradient_fock_builds":4,
        "elapsed_seconds":started.elapsed().as_secs_f64()});
    fs::write(std::env::var("GXTBTB_OUTPUT").unwrap(),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    println!("{report}");
}



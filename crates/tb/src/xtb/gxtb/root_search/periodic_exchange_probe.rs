//! Actual broken LiC6 two-k exchange, BO and live-local ownership checks.
use super::*;
use crate::audit::exchange::{gxtb_kfock_default_parameter_table,
    GxtbKfockDenseFock, GxtbKfockLocalCorrectionScales, mfx_energy_from_fock};
#[path = "../../../../tests/support/gxtb_bloch_exchange.rs"]
mod bloch;

fn restored_broken_search() -> GxtbCpuRootSearch {
    let (_,sampling,method,options) = setup([3,3,1]);
    let mut calc = method.clone().prepare(sampling.supercell().clone()).unwrap();
    let file = root().join("crates/tb/target/gxtb-inplane-repair-20261011/newton1/inplane_newton_final.json");
    let j: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let n = calc.basis().nao();
    assert_eq!(j["n"],n);
    assert!(max_abs(&(matrix(&j["overlap"],n)-calc.overlap().unwrap()))<1e-12);
    let p = matrix(&j["density"][0],n);
    let c = matrix(&j["coeff"][0],n);
    let evaluation = calc.evaluate_cpu_density(&[p.clone()],&options,CpuDensityRequest::EnergyAndFock).unwrap();
    let mut state = evaluation.state;
    state.nuhf=0.0;state.set_fractional_electron_occupation(450.0);state.kt=0.0;
    state.emo=vec![c.t().dot(&evaluation.fock.unwrap()[0]).dot(&c).diag().to_owned()];
    state.coeff=vec![c];state.density=vec![p];calc.replace_state(state).unwrap();
    let energy=calc.energy(&options).unwrap();
    let cert=crate::xtb::gxtb::root_search::qualify::certify(
        &calc,&energy,&method,&options,8,&mut CpuRootWork::default()).unwrap();
    let mut search=GxtbCpuRootSearch::new_coherent(method,sampling.supercell().clone(),options).unwrap();
    search.current=calc;search.primary_attempted=true;search.result=Some(energy);search.certificate=Some(cert);
    search
}

#[test]
#[ignore = "bounded reproduction of negative-spin escape through existing SCF recovery"]
fn broken_lic6_existing_spin_escape_recovery() {
    let mut search=restored_broken_search();
    let energy=search.result().unwrap().total;
    let trial=search.try_real_stability_candidate(CpuRealStabilityOptions{
        space:CpuRealStabilitySpace::Unrestricted,max_products:64,response_step:1e-4,
        max_descent_steps:32,..Default::default()},250).unwrap();
    let row=json!({"incumbent_Ha":energy,"stability":format!("{:?}",trial.stability),
        "selection":format!("{:?}",trial.selection),"retained_Ha":search.result().unwrap().total,
        "retained_nspin":search.calculation().state().unwrap().unwrap().nspin,
        "work":format!("{:?}",search.work()),"admitted_voltage_V":null});
    println!("SPIN_ESCAPE_BASELINE {row}");save("spin-escape-baseline.json",&row);
}

#[test]
#[ignore = "108-C negative-spin Newton escape, independent root qualification and post-stability"]
fn broken_lic6_newton_spin_escape_recovery() {
    let mut search=restored_broken_search();
    let original=search.result().unwrap().total;
    search.options.scf_progress=Some(ScfProgressCallback::new(|row| {
        if row.iteration<=2 || row.iteration%25==0 {
            println!("SPIN_NEWTON_SCF {}",json!({"iteration":row.iteration,
                "dE":row.delta_e,"fock_change":row.density_rmsd,"energy":row.energy}));
        }
    }));
    println!("SPIN_NEWTON_START {}",json!({"incumbent_Ha":original,"nao":504}));
    let trial=search.try_real_stability_newton_candidate(CpuRealStabilityOptions{
        space:CpuRealStabilitySpace::Unrestricted,max_products:64,response_step:1e-4,
        max_descent_steps:0,..Default::default()},CpuOrbitalRecoveryOptions::default(),250).unwrap();
    let selected=trial.selection.as_ref().is_some_and(|r|matches!(r.decision,
        CpuRootDecision::Improved|CpuRootDecision::Recovered));
    let optimizer=trial.orbital_recovery.as_ref().map(|r|json!({"energies":r.energies,
        "gradient_norms":r.gradient_norms,"attempted_steps":r.attempted_steps,
        "hessian_products":r.hessian_products,"fock_evaluations":r.fock_evaluations,
        "negative_curvature_steps":r.negative_curvature_steps,
        "gradient_target_reached":r.gradient_target_reached,"reason":r.reason}));
    let row=json!({"incumbent_Ha":original,"retained_Ha":search.result().unwrap().total,
        "selected":selected,"stability":format!("{:?}",trial.stability),"optimizer":optimizer,
        "selection":format!("{:?}",trial.selection),
        "retained_nspin":search.calculation().state().unwrap().unwrap().nspin,
        "certificate":format!("{:?}",search.certificate()),"admitted_voltage_V":null});
    println!("SPIN_NEWTON_RESULT {row}");save("spin-newton-recovery.json",&row);
    assert!(selected,"negative-spin Newton candidate did not pass unchanged root qualification");
    let state=search.calculation().state().unwrap().unwrap();
    assert_eq!(state.nspin,2);assert_eq!(state.nel,vec![225.0,225.0]);assert_eq!(state.kt,0.0);
    let flat=|a:&Array2<f64>|a.iter().copied().collect::<Vec<_>>();
    save("spin-newton-state.json",&json!({"n":504,"energy":search.result().unwrap().total,
        "density":state.density.iter().map(flat).collect::<Vec<_>>(),
        "coeff":state.coeff.iter().map(flat).collect::<Vec<_>>(),
        "overlap":flat(search.calculation().overlap().unwrap()),"nspin":2,"nel":state.nel,
        "occupation":state.focc.iter().map(|x|x.to_vec()).collect::<Vec<_>>()}));
    let post=search.probe_real_stability(CpuRealStabilityOptions{
        space:CpuRealStabilitySpace::Unrestricted,max_products:96,response_step:1e-4,
        ..Default::default()}).unwrap();
    let row=json!({"retained_Ha":search.result().unwrap().total,"post":format!("{post:?}"),
        "status":format!("{:?}",post.status),"lowest_curvature":post.lowest_curvature,
        "residual":post.residual,"scalar_curvatures":post.scalar_curvatures,
        "negative_mode_confirmed":post.negative_mode_confirmed,"ritz_converged":post.ritz_converged,
        "admitted_voltage_V":null,"global_stability_certified":false});
    println!("SPIN_NEWTON_POST {row}");save("spin-newton-post-stability.json",&row);
}

fn checkpoint_state(calc:&GxtbCalculation,controls:&ScfOptions,path:&std::path::Path)->(ElectronicState,Value) {
    assert!(path.canonicalize().unwrap().starts_with(root().canonicalize().unwrap()),
        "checkpoint must remain inside the repository");
    let j:Value=serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let n=calc.basis().nao();assert_eq!(j["n"],n);assert_eq!(j["nspin"],2);
    assert!(max_abs(&(matrix(&j["overlap"],n)-calc.overlap().unwrap()))<1e-12);
    let density=(0..2).map(|i|matrix(&j["density"][i],n)).collect::<Vec<_>>();
    let evaluation=calc.evaluate_cpu_density(&density,controls,CpuDensityRequest::Energy).unwrap();
    assert!((evaluation.total_energy-j["energy"].as_f64().unwrap()).abs()<1e-8);
    let mut state=evaluation.state;state.nuhf=0.0;state.set_fractional_electron_occupation(450.0);state.kt=0.0;
    state.coeff=(0..2).map(|i|matrix(&j["coeff"][i],n)).collect();
    state.emo=(0..2).map(|i|Array1::from_iter(j["emo"][i].as_array().unwrap().iter().map(|x|x.as_f64().unwrap()))).collect();
    state.focc=(0..2).map(|i|Array1::from_iter(j["occupation"][i].as_array().unwrap().iter().map(|x|x.as_f64().unwrap()))).collect();
    state.density=density;state.clear_energy_weighted_density();
    assert_eq!(state.nel,vec![225.0,225.0]);(state,j)
}

fn save_checkpoint(name:&str,calc:&GxtbCalculation,state:&ElectronicState,
    energy:f64,gradient:f64,radius:f64,qualified:bool) {
    let flat=|a:&Array2<f64>|a.iter().copied().collect::<Vec<_>>();
    save(name,&json!({"n":calc.basis().nao(),"energy":energy,"nspin":state.nspin,"nel":state.nel,
        "density":state.density.iter().map(flat).collect::<Vec<_>>(),
        "coeff":state.coeff.iter().map(flat).collect::<Vec<_>>(),
        "emo":state.emo.iter().map(|a|a.to_vec()).collect::<Vec<_>>(),
        "occupation":state.focc.iter().map(|a|a.to_vec()).collect::<Vec<_>>(),
        "overlap":flat(calc.overlap().unwrap()),"optimizer_gradient_norm":gradient,
        "trust_radius":radius,"root_qualified":qualified,"admitted_voltage_V":null}));
}

#[test]
#[ignore = "bounded checkpointed LiC6 spin-escape Newton stage; partial states stay unqualified"]
fn broken_lic6_newton_spin_escape_stage() {
    let mut search=restored_broken_search();
    let original=search.result().unwrap().total;
    let mut controls=CpuOrbitalRecoveryOptions{max_steps:8,max_hessian_products:128,..Default::default()};
    let source=std::env::var("GXTB_NEWTON_RESUME").ok();
    let (mut report,selection,stability)=if let Some(path)=source.as_ref() {
        let (seed,j)=checkpoint_state(search.calculation(),&search.options,&root().join(path));
        controls.trust_radius=j["trust_radius"].as_f64().unwrap();
        let mut report=search.try_orbital_newton_seed_candidate(seed,controls,250).unwrap();
        let selection=report.selection.take();(report,selection,Value::Null)
    } else {
        let mut trial=search.try_real_stability_newton_candidate(CpuRealStabilityOptions{
            space:CpuRealStabilitySpace::Unrestricted,max_products:64,response_step:1e-4,
            max_descent_steps:0,..Default::default()},controls,250).unwrap();
        (trial.orbital_recovery.take().unwrap(),trial.selection,json!(format!("{:?}",trial.stability)))
    };
    let selected=selection.as_ref().is_some_and(|r|matches!(r.decision,CpuRootDecision::Improved|CpuRootDecision::Recovered));
    let energy=*report.energies.last().unwrap();let gradient=*report.gradient_norms.last().unwrap();
    let row=json!({"source_checkpoint":source,"incumbent_Ha":original,"optimizer":format!("{report:?}"),
        "energies":report.energies,"gradient_norms":report.gradient_norms,"stability":stability,
        "selected":selected,"selection":format!("{selection:?}"),"checkpoint_saved":report.checkpoint.is_some(),
        "hessian_products":report.hessian_products,"attempted_steps":report.attempted_steps,
        "trust_radius":report.trust_radius,"retained_Ha":search.result().unwrap().total,
        "retained_nspin":search.calculation().state().unwrap().unwrap().nspin,"admitted_voltage_V":null});
    println!("SPIN_NEWTON_STAGE {row}");save("stage-result.json",&row);
    if let Some(checkpoint)=report.checkpoint.take() {
        assert!(!selected && selection.is_none());
        assert_eq!(search.result().unwrap().total.to_bits(),original.to_bits());
        assert_eq!(search.calculation().state().unwrap().unwrap().nspin,1);
        assert!(energy<original && gradient.is_finite());
        save_checkpoint("candidate-checkpoint.json",search.calculation(),&checkpoint,energy,gradient,report.trust_radius,false);
    } else {
        assert!(selected,"completed optimizer failed unchanged SCF/root qualification");
        let state=search.calculation().state().unwrap().unwrap();assert_eq!(state.nspin,2);
        save_checkpoint("qualified-state.json",search.calculation(),state,search.result().unwrap().total,
            gradient,report.trust_radius,true);
    }
}

#[test]
#[ignore = "independent full real-orbital stability of the saved qualified spin root"]
fn recovered_lic6_spin_root_post_stability() {
    let products=std::env::var("GXTB_POST_RITZ_PRODUCTS").map(|x|x.parse::<usize>().unwrap()).unwrap_or(96);
    assert!(matches!(products,96|128),"declared stability panel within production work cap");
    let mut search=restored_broken_search();
    let path=std::env::var("GXTB_NEWTON_RESUME").expect("qualified spin root checkpoint");
    let (state,j)=checkpoint_state(search.calculation(),&search.options,&root().join(&path));
    assert_eq!(j["root_qualified"],true);
    let selection=search.try_candidate(CpuRootSeed::SpinExpandedRestart(state),None,250).unwrap();
    assert!(matches!(selection.decision,CpuRootDecision::Improved));
    let post=search.probe_real_stability(CpuRealStabilityOptions{
        space:CpuRealStabilitySpace::Unrestricted,max_products:products,response_step:1e-4,..Default::default()}).unwrap();
    let row=json!({"source_checkpoint":path,"energy_Ha":search.result().unwrap().total,"max_products":products,
        "certificate":format!("{:?}",search.certificate()),"post":format!("{post:?}"),
        "status":format!("{:?}",post.status),"curvature":post.lowest_curvature,"residual":post.residual,
        "negative_mode_confirmed":post.negative_mode_confirmed,"ritz_converged":post.ritz_converged,
        "scalar_curvatures":post.scalar_curvatures,"global_stability_certified":false,"admitted_voltage_V":null});
    println!("SPIN_NEWTON_POST {row}");save("post-stability.json",&row);
}

#[test]
#[ignore = "108-C actual-state two-k exchange and full spin-curvature audit"]
fn broken_lic6_two_k_exchange_owners_and_curvature() {
    let (primitive, sampling, method, options) = setup([3,3,1]);
    let calc = method.prepare(sampling.supercell().clone()).unwrap();
    let input = root().join("crates/tb/target/gxtb-inplane-repair-20261011/newton1/inplane_newton_final.json");
    let raw: Value = serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    let b = calc.basis();
    let n = b.nao();
    assert_eq!(raw["n"],n);
    let s = calc.overlap().unwrap();
    assert!(max_abs(&(matrix(&raw["overlap"],n)-s))<1e-12);
    let p = matrix(&raw["density"][0],n);
    let c = matrix(&raw["coeff"][0],n);
    let ps = vec![&p*0.5;2];
    let occ = Array1::from_shape_fn(n,|i|if i<225 {1.0}else{0.0});
    let center = calc.evaluate_cpu_density(&ps,&options,CpuDensityRequest::EnergyAndFock).unwrap();
    assert!((center.total_energy-raw["energy"].as_f64().unwrap()).abs()<1e-8);
    let frame = Frame::new(vec![c.clone(),c],vec![occ.clone(),occ],ps.clone(),s,
        center.fock.as_ref().unwrap()).unwrap();
    let mut response = calc.cpu_density_fock_evaluator(&options).unwrap();
    let ritz = lowest(&frame,CpuRealStabilityOptions {space:CpuRealStabilitySpace::Unrestricted,
        max_products:64,response_step:1e-4,..Default::default()},&mut response).unwrap();
    assert!(ritz.value< -1e-3);
    let half = ritz.vector.len()/2;
    let spin_overlap = dot(&ritz.vector[..half],&ritz.vector[half..])/
        (norm(&ritz.vector[..half])*norm(&ritz.vector[half..]));
    assert!(spin_overlap< -0.99);
    let group = CellGroup::new(&primitive,calc.structure(),b);
    let grid = bloch::Grid::new(group.mesh,group.aos);
    let sk = grid.to_two_k(s);
    let table = gxtb_kfock_default_parameter_table(calc.structure(),b).unwrap();
    let gamma = Array2::from_shape_fn((n,n),|(i,j)|table.density[[b.ao2sh[i],b.ao2sh[j]]]);
    let scales = GxtbKfockLocalCorrectionScales::from_gxtb_tables(calc.structure(),b).unwrap();
    let bo = Array2::from_shape_fn((n,n),|(i,j)|scales.atom_bond_order_damping_matrix[
        [b.sh2at[b.ao2sh[i]],b.sh2at[b.ao2sh[j]]]]);
    let gh = grid.kernel(&gamma);
    let bh = grid.kernel(&bo);
    assert!(grid.diagonal(&grid.to_two_k(&p),1e-10).is_err());
    let mut rows = Vec::new();
    for angle in [0.0_f64,0.02,-0.02,0.01,-0.01] {
        let trial = if angle == 0.0 { ps.clone() } else { frame.rotated(&ritz.vector,angle).unwrap().1 };
        for density in &trial {
            assert!(((density*&s.t()).sum()-225.0).abs()<1e-8);
            assert!(max_abs(&(density.dot(s).dot(density)-density))<1e-9);
        }
        let result = calc.evaluate_cpu_density(&trial,&options,CpuDensityRequest::Energy).unwrap();
        // Rebuild all live shell-charge-dependent local fields at each displaced state.
        let replay = |gamma_scale: f64, include_bo: bool| {
            let mut parameters = table.clone();
            parameters.density.mapv_inplace(|v|v*gamma_scale);
            let mut local = scales.clone();
            if !include_bo { local.atom_bond_order_damping_matrix.fill(0.0); }
            let kernel = GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(
                calc.structure(),b,result.state.qsh[0].view()).unwrap()
                .with_parameter_table(parameters).with_local_correction_scales_for_audit(local);
            let fock: Vec<_> = trial.iter().map(|density|kernel.fock_matrix_for_density_with_nspin(
                calc.structure(),b,s.view(),density.view(),2).unwrap()).collect();
            let energy: f64 = trial.iter().zip(&fock).map(|(density,f)|
                mfx_energy_from_fock(f.view(),density.view()).unwrap()).sum();
            (energy,fock)
        };
        let (ef,ff) = replay(1.0,true);
        let (eg0,fg0) = replay(0.0,true);
        let (elocal,flocal) = replay(0.0,false);
        assert!((ef-result.energy_terms["combined_exchange"]).abs()<1e-9);
        let mut emfx = 0.0;
        let mut ebo = 0.0;
        let mut fmfx_error = 0.0_f64;
        let mut fbo_error = 0.0_f64;
        let mut bo_scalar_error = 0.0_f64;
        for (spin,density) in trial.iter().enumerate() {
            let pk = grid.to_two_k(density);
            let fk = grid.mfx(&sk,&pk,&gh);
            let (eb,fb) = grid.bo(&sk,&pk,&bh);
            // nspin=2 converts each single-spin density from the RHF oracle convention.
            emfx += grid.trace_pair(&pk,&fk)*grid.count as f64;
            ebo += 2.0*eb*grid.count as f64;
            let real_mfx = grid.to_real(&fk)*2.0;
            let real_bo = grid.to_real(&fb)*2.0;
            fmfx_error = fmfx_error.max(max_abs(&(&ff[spin]-&fg0[spin]-&real_mfx)));
            fbo_error = fbo_error.max(max_abs(&(&fg0[spin]-&flocal[spin]-&real_bo)));
            let sp = s.dot(density);
            let scalar_bo = (&bo*&sp*&sp.t()).sum();
            bo_scalar_error = bo_scalar_error.max((scalar_bo-2.0*eb*grid.count as f64).abs());
        }
        assert!((emfx-(ef-eg0)).abs()<1e-9 && (ebo-(eg0-elocal)).abs()<1e-9);
        assert!(fmfx_error<1e-10 && fbo_error<1e-10 && bo_scalar_error<1e-9);
        let row = json!({"angle":angle,"total_Ha":result.total_energy,
            "combined_Ha":ef,"mfx_Ha":emfx,"bo_Ha":ebo,"live_local_Ha":elocal,
            "mfx_energy_error_Ha":emfx-(ef-eg0),"bo_energy_error_Ha":ebo-(eg0-elocal),
            "mfx_fock_error_Ha":fmfx_error,"bo_fock_error_Ha":fbo_error,
            "bo_independent_scalar_error_Ha":bo_scalar_error});
        println!("LIC6_TWO_K_STATE {row}"); rows.push(row);
    }
    let mut stencils = Vec::new();
    for (h,plus,minus) in [(0.02_f64,1,2),(0.01,3,4)] {
        let mut curvatures = std::collections::BTreeMap::new();
        for key in ["total_Ha","combined_Ha","mfx_Ha","bo_Ha","live_local_Ha"] {
            let x = ((rows[plus][key].as_f64().unwrap()-rows[0][key].as_f64().unwrap())
                +(rows[minus][key].as_f64().unwrap()-rows[0][key].as_f64().unwrap()))/(h*h);
            curvatures.insert(key,x);
        }
        let closure = curvatures["combined_Ha"]-curvatures["mfx_Ha"]
            -curvatures["bo_Ha"]-curvatures["live_local_Ha"];
        assert!(closure.abs()<1e-5 && curvatures["total_Ha"]< -1e-3);
        let row = json!({"h":h,"curvatures_Ha_per_rad2":curvatures,"closure_error":closure});
        println!("LIC6_TWO_K_CURVATURE {row}");stencils.push(row);
    }
    save("two-k-exchange-owners.json",&json!({"schema":"gxtb-two-k-exchange-owners-v1",
        "primitive_mesh":grid.mesh,"nao":n,"Ritz_value":ritz.value,"Ritz_residual":ritz.residual,
        "spin_overlap":spin_overlap,"states":rows,"stencils":stencils,
        "diagonal_only_density_rejected":true,"admitted_voltage_V":null,
        "scope":"MFX and BO two-k equality plus complete live-local scalar response; fixed WS domain"}));
    save("spin-mode.json",&json!({"input":input,"vector":ritz.vector,"nao":n,
        "occupations_alpha":225,"occupations_beta":225,"Ritz_value":ritz.value,
        "Ritz_residual":ritz.residual,"no_model_or_parameter_change":true}));
}

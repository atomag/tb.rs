//! Independent local-branch checks for the Li/graphite derivative boundary.
use super::*;
use crate::xtb::gxtb::CpuDensityRequest;
use mctc::io::{read_poscar, CoordinateUnit};
use std::{fs::File, path::PathBuf};

fn fixture(name: &str) -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

fn controls() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    }
}

fn density_distance(a: &ElectronicState, b: &ElectronicState) -> f64 {
    a.density.iter().zip(&b.density)
        .map(|(a,b)| a.iter().zip(b).map(|(a,b)| (a-b)*(a-b)).sum::<f64>())
        .sum::<f64>().sqrt()
}

#[test]
#[ignore = "explicit fixed-density recovery cost decomposition"]
fn lic12_fixed_density_cost_probe() {
    let mut calc=Gxtb::default().prepare(fixture("lic12")).unwrap();
    let mut options=controls();options.max_iterations=32;options.execution.range_i_enabled=false;
    calc.energy(&options).unwrap();
    let density=calc.state().unwrap().unwrap().density.clone();
    let mut fock=calc.cpu_density_fock_evaluator(&options).unwrap();
    for request in [CpuDensityRequest::Energy,CpuDensityRequest::EnergyAndFock] {
        calc.evaluate_cpu_density(&density,&options,request).unwrap();
        let tick=std::time::Instant::now();
        for _ in 0..16 {std::hint::black_box(calc.evaluate_cpu_density(&density,&options,request).unwrap());}
        println!("DENSITY_COST {request:?} ms_per_call={}",tick.elapsed().as_secs_f64()*1000.0/16.0);
    }
    fock(&density).unwrap();let tick=std::time::Instant::now();
    for _ in 0..32 {std::hint::black_box(fock(&density).unwrap());}
    println!("DENSITY_COST FockWorkspace ms_per_call={}",tick.elapsed().as_secs_f64()*1000.0/32.0);
    let mut scalar=calc.cpu_density_energy_evaluator().unwrap();
    scalar(&density).unwrap();let tick=std::time::Instant::now();
    for _ in 0..32 {std::hint::black_box(scalar(&density).unwrap());}
    println!("DENSITY_COST ScalarWorkspace ms_per_call={}",tick.elapsed().as_secs_f64()*1000.0/32.0);
}

#[test]
#[ignore = "explicit native/public geometry and cold-root provenance probe"]
fn lic12_entrypoint_geometry_probe() {
    let original = fixture("lic12");
    let directory=PathBuf::from(std::env::var("CTB_PARITY_DIR").unwrap());
    let input:serde_json::Value=serde_json::from_slice(&std::fs::read(directory.join("python-geometry.json")).unwrap()).unwrap();
    for label in ["native","boundary"] {
        let mut structure=original.clone();
        if label=="boundary" {
            for (i,p) in structure.positions.iter_mut().enumerate() {
                for j in 0..3 {p[j]=input["positions"][i][j].as_f64().unwrap()*(1.0/0.52917721092);}
            }
            for i in 0..3 {for j in 0..3 {
                structure.lattice.as_mut().unwrap().vectors[(j,i)]=input["cell"][i][j].as_f64().unwrap()*(1.0/0.52917721092);
            }}
        }
        let positions=structure.positions.iter().map(|p|[p.x,p.y,p.z]).collect::<Vec<_>>();
        let cell=(0..3).map(|i|(0..3).map(|j|structure.lattice.as_ref().unwrap().vectors[(j,i)]).collect::<Vec<_>>()).collect::<Vec<_>>();
        let mut search=GxtbCpuRootSearch::new_coherent(Gxtb::default(),structure,controls()).unwrap();
        let tick=std::time::Instant::now();
        let recovery=search.qualify_reference_with_recovery(250).unwrap();
        let time=tick.elapsed().as_secs_f64();
        let gradient=search.qualified_gradient().unwrap();
        let state=search.current.state().unwrap().unwrap();
        let flatten=|a:&ndarray::Array2<f64>|a.iter().copied().collect::<Vec<_>>();
        let result=serde_json::json!({"label":label,"positions_bohr":positions,"cell_bohr":cell,
            "energy_ha":gradient.energy.total,"force_ev_angstrom":flatten(&gradient.gradient.mapv(|g|-g*27.211386245988/0.529177210903)),
            "density":state.density.iter().map(flatten).collect::<Vec<_>>(),
            "coefficients":state.coeff.iter().map(flatten).collect::<Vec<_>>(),
            "charges":state.qat.iter().map(|q|q.to_vec()).collect::<Vec<_>>(),"seconds":time,"work":format!("{:?}",search.work()),
            "history":search.primary_history().iter().map(|r|[r.energy,r.delta_e,r.density_rmsd]).collect::<Vec<_>>(),
            "recovery":format!("{recovery:?}")});
        std::fs::write(directory.join(format!("{label}-root.json")),serde_json::to_vec_pretty(&result).unwrap()).unwrap();
        println!("ENTRYPOINT {label} energy={:.16e} force_y={:.16e} seconds={time}",gradient.energy.total,-gradient.gradient[[6,1]]*27.211386245988/0.529177210903);
    }
}

#[test]
#[ignore = "explicit LiC12 primary SCF iteration and numerical-state diagnostic"]
fn lic12_primary_scf_diagnostic() {
    let original = fixture("lic12");
    let mut options = controls();
    if std::env::var_os("CTB_LIC12_FULL_SPECTRUM").is_some() {
        options.execution.range_i_enabled = false;
    }
    if let Ok(cycles) = std::env::var("CTB_LIC12_DIAGNOSTIC_CYCLES") {
        options.max_iterations = cycles.parse().unwrap();
    }
    if let Ok(interval) = std::env::var("CTB_LIC12_PULAY_INTERVAL") {
        let mixing = std::env::var("CTB_LIC12_PULAY_MIXING").unwrap_or_else(|_| "1".into());
        options.gxtb_periodic_pulay = Some(crate::scf::ScfGxtbPeriodicPulay::new(
            interval.parse().unwrap(), mixing.parse().unwrap()).unwrap());
    }
    options.scf_progress = Some(ScfProgressCallback::new(|row| {
        println!("LIC12_SCF,{},{:.17e},{:.17e},{:.17e},{:.17e},{:?}",
            row.iteration, row.energy, row.delta_e, row.density_rmsd,
            row.orbital_gradient, row.status);
    }));
    println!("LIC12_CONTROLS range_i={} energy={:e} fock={:e} max_iter={}",
        options.execution.range_i_enabled, options.energy_threshold,
        options.density_threshold, options.max_iterations);
    let mut search = GxtbCpuRootSearch::new(Gxtb::default(), original, options.clone()).unwrap();
    println!("LIC12_PRIMARY {:?}", search.solve_primary());
    let state = search.current.state().unwrap().unwrap();
    println!("LIC12_STATE nspin={} nel={:?} finite_density={} finite_coeff={} finite_emo={} max_abs_density={:e}",
        state.nspin, state.nel,
        state.density.iter().all(|p|p.iter().all(|v|v.is_finite())),
        state.coeff.iter().all(|p|p.iter().all(|v|v.is_finite())),
        state.emo.iter().all(|p|p.iter().all(|v|v.is_finite())),
        state.density.iter().flat_map(|p|p.iter()).map(|v|v.abs()).fold(0.0_f64,f64::max));
    let overlap = search.current.overlap().unwrap();
    let n=overlap.nrows();
    if std::env::var_os("CTB_LIC12_DIAGNOSTIC_MATRICES").is_some() {
        println!("LIC12_OVERLAP_VALUES {:?}", overlap.iter().copied().collect::<Vec<_>>());
    }
    for spin in 0..state.nspin {
        let occ = state.logical_occupation(spin).unwrap();
        let gaps: Vec<_> = (1..n).filter(|&i| occ[i-1] != occ[i])
            .map(|i| (i, state.emo[spin][i]-state.emo[spin][i-1])).collect();
        println!("LIC12_FRONTIER spin={spin} gaps={gaps:?}");
    }
    let s=nalgebra::DMatrix::from_fn(n,n,|i,j|overlap[[i,j]]);
    let eigenvalues=s.symmetric_eigen().eigenvalues;
    println!("LIC12_OVERLAP min={:e} max={:e}",eigenvalues.min(),eigenvalues.max());
    println!("LIC12_PHYSICAL {:?}", qualify::physical_checks(&search.current,&options,&mut search.work));
    println!("LIC12_QUALIFICATION {:?}", search.qualify_current());
}

#[test]
fn lic12_reference_recovery_angstrom_stencil() {
    let original = fixture("lic12");
    let mut options = controls();
    options.scf_progress = Some(ScfProgressCallback::new(|r| {
        println!("LIC12_RECOVERY_SCF,{},{:.17e},{:.17e},{:.17e},{:?}",r.iteration,r.energy,r.delta_e,r.density_rmsd,r.status);
    }));
    let mut search = GxtbCpuRootSearch::new_coherent(Gxtb::default(), original.clone(), options).unwrap();
    let recovery = search.qualify_reference_with_recovery(250).unwrap().unwrap();
    println!("LIC12_NEWTON {recovery:?}");
    assert_eq!(search.options.max_iterations,250);
    assert_eq!(search.primary_history().len(),32);
    assert!(search.primary_history().iter().all(|r|r.energy.is_finite() && r.density_rmsd.is_finite()));
    assert!(search.primary_history().last().unwrap().density_rmsd>1e-12);
    assert!(search.primary_failure_reason().unwrap().contains("finite_energy=true"));
    assert!(recovery.negative_curvature_steps>0 && recovery.hessian_products<=96);
    assert!(recovery.energies.last().unwrap()< &(recovery.energies[0]-1e-3));
    println!("LIC12_WORK {:?}", search.work());
    assert!(search.certificate().is_some(), "bounded orbital recovery failed: {recovery:?}");
    let certificate=search.certificate().unwrap();
    assert_eq!(certificate.energy_threshold,1e-11);
    assert_eq!(certificate.fock_threshold,1e-12);
    let work=search.work();
    let state=search.current.state().unwrap().unwrap().clone();
    assert!(search.qualify_reference_with_recovery(250).unwrap().is_none());
    assert_eq!(search.work(),work);
    assert_eq!(search.current.state().unwrap().unwrap().density,state.density);
    let derivative = search.qualified_gradient().unwrap();
    let reference = search.reference().unwrap();
    let reference_energy=reference.energy().total;
    let h = 1e-4 / 0.529177210903;
    let force = -derivative.gradient[[6,1]]*27.211386245988/0.529177210903;
    let mut values = Vec::new();
    for sign in [1.0,-1.0,-1.0,1.0] {
        let mut moved=original.clone(); moved.positions[6].y += sign*h;
        let next=reference.continue_at(moved,CPU_ROOT_CONTINUATION_DISTANCE_LIMIT);
        match next {
            Ok(next)=>{
                let e=next.result().unwrap().total*27.211386245988;
                println!("LIC12_ANGSTROM sign={sign} energy_ev={e:.17e} work={:?} continuation={:?}",next.work(),next.continuation());
                assert!(next.certificate().is_some());
                assert!(next.continuation().unwrap().density_distance<0.01);
                values.push(e);
            },
            Err(error)=>panic!("LIC12_ANGSTROM sign={sign} error={error:?}"),
        }
    }
    let numeric=-(values[0]-values[1])/2e-4;
    println!("LIC12_FORCE analytic={force:.17e} numeric={numeric:.17e} error={:.17e}",(force-numeric).abs());
    assert!((values[0]-values[3]).abs()<1e-10 && (values[1]-values[2]).abs()<1e-10);
    assert!(force.abs()>0.1);
    assert!((force-numeric).abs()<2e-5);
    assert_eq!(reference.energy().total.to_bits(),reference_energy.to_bits());
    let restored=reference.continue_at(original,CPU_ROOT_CONTINUATION_DISTANCE_LIMIT).unwrap();
    assert_eq!(restored.result().unwrap().total.to_bits(),reference_energy.to_bits());
    assert_eq!(restored.work(),CpuRootWork::default());
}

#[test]
fn continuation_lic12_derivatives_and_order_are_consistent() {
    let original = fixture("lic12");
    let mut search = GxtbCpuRootSearch::new_coherent(Gxtb::default(), original.clone(), controls()).unwrap();
    assert!(search.reference().is_err());
    search.qualify_reference_with_recovery(250).unwrap();
    let derivative = search.qualified_gradient().unwrap();
    let reference = search.reference().unwrap();
    let initial = reference.energy().total;
    let mut last = [0.0; 2];
    let mut coarse_fd = 0.0;
    for h in [1e-3, 5e-4, 1e-4] {
        let mut energy = [0.0; 2];
        for (index, sign) in [-1.0, 1.0].into_iter().enumerate() {
            let mut moved = original.clone();
            moved.positions[6].y += sign*h;
            let mut next = reference.continue_at(moved, CPU_ROOT_CONTINUATION_DISTANCE_LIMIT).unwrap();
            assert!(next.continuation().unwrap().density_distance < 0.01);
            let gradient = next.qualified_gradient().unwrap();
            energy[index] = gradient.energy.total;
        }
        let fd = (energy[1]-energy[0])/(2.0*h);
        let error = (fd-derivative.gradient[[6,1]]).abs();
        println!("CONTINUATION_FORCE h={h:e} error_ha_bohr={error:e}");
        assert!(derivative.gradient[[6,1]].abs() > 1e-3);
        if h == 1e-3 {
            coarse_fd = fd;
        } else if h == 5e-4 {
            // Central differences have an O(h^2) truncation term. Retain the
            // original coarse stencil and test its Richardson limit at the
            // unchanged derivative tolerance instead of treating h as zero.
            let richardson = (4.0*fd-coarse_fd)/3.0;
            assert!((richardson-derivative.gradient[[6,1]]).abs() < 5e-8);
            let coarse_error = (coarse_fd-derivative.gradient[[6,1]]).abs();
            assert!(error < 0.3*coarse_error);
        } else {
            assert!(error < 5e-8);
        }
        last = energy;
    }
    for (index, sign) in [(1,1.0),(0,-1.0)] {
        let mut moved = original.clone();
        moved.positions[6].y += sign*1e-4;
        let next = reference.continue_at(moved, CPU_ROOT_CONTINUATION_DISTANCE_LIMIT).unwrap();
        assert!((next.result().unwrap().total-last[index]).abs() < 1e-11);
    }
    let analytic = derivative.deformation_derivative.as_ref().unwrap().diag().sum();
    let h=1.25e-5;
    let mut energy=[0.0;2];
    for (index,sign) in [-1.0,1.0].into_iter().enumerate() {
        let mut moved=original.clone();
        moved.lattice.as_mut().unwrap().vectors *= 1.0+sign*h;
        for position in &mut moved.positions { position.coords *= 1.0+sign*h; }
        let next=reference.continue_at(moved, CPU_ROOT_CONTINUATION_DISTANCE_LIMIT).unwrap();
        energy[index]=next.result().unwrap().total;
    }
    let error=((energy[1]-energy[0])/(2.0*h)-analytic).abs();
    let volume=original.lattice.as_ref().unwrap().vectors.determinant().abs();
    let error_gpa=error/volume*29421.0265;
    println!("CONTINUATION_STRESS error_gpa={error_gpa:e}");
    assert!(analytic.abs()>1e-3);
    assert!(error_gpa<1e-3);
    assert_eq!(reference.energy().total.to_bits(), initial.to_bits());
}

#[test]
fn initial_reference_zero_recovery_budget_preserves_failed_finite_state() {
    let mut options=controls(); options.max_iterations=1;
    let mut search=GxtbCpuRootSearch::new_coherent(Gxtb::default(),fixture("lic12"),options).unwrap();
    let error=search.qualify_reference_with_recovery(0).unwrap_err().to_string();
    assert!(error.contains("finite root SCF failed to converge after 1 iterations"));
    assert_eq!(search.primary_history().len(),1);
    assert!(search.primary_history()[0].energy.is_finite());
    assert_eq!(search.work().primary_cycles,1);
    assert_eq!(search.work().candidate_cycles,0);
    assert_eq!(search.work().physical_fock_checks,0);
    assert!(search.certificate().is_none() && search.reference().is_err());
    let state=search.current.state().unwrap().unwrap().clone();
    let work=search.work();
    assert!(search.qualify_reference_with_recovery(0).is_err());
    assert_eq!(search.work(),work);
    assert_eq!(search.current.state().unwrap().unwrap().density,state.density);
    assert_eq!(search.current.state().unwrap().unwrap().coeff,state.coeff);
}

#[test]
fn root_coherent_terminal_density_matches_returned_orbitals() {
    let mut search=GxtbCpuRootSearch::new_coherent(Gxtb::default(),fixture("graphite"),controls()).unwrap();
    search.qualify_with_polish(250).unwrap();
    let primary_translation_policy = search.options.execution.translation_blocks;
    search.qualified_gradient_with_polish(250).unwrap();
    assert_eq!(search.options.execution.translation_blocks, primary_translation_policy);
    let state=search.current.state().unwrap().unwrap();
    let mut reconstructed=state.clone(); reconstructed.update_density();
    assert!(density_distance(state,&reconstructed)<1e-13);
    assert!(!search.options.execution.range_i_enabled);
    let certificate=search.certificate().unwrap().clone();
    assert_eq!(certificate.energy_threshold,1e-11);
    assert_eq!(certificate.fock_threshold,1e-12);
    assert!(certificate.state.iter().all(|s|s.representation_error<1e-13));
    let work=search.work();
    search.qualify_with_polish(250).unwrap();
    assert_eq!(search.work(),work);
}

#[test]
fn stationary_derivative_preserves_sealed_root_and_stability_evidence() {
    let mut search = GxtbCpuRootSearch::new_coherent(Gxtb::default(), fixture("liBcc"), controls()).unwrap();
    search.qualify_current().unwrap();
    search.certificate.as_mut().unwrap().real_stability = CpuRealStabilityStatus::NegativeModeConfirmed;
    let state = search.current.state().unwrap().unwrap().clone();
    let certificate = search.certificate().unwrap().clone();
    let energy = search.result().unwrap().clone();
    let work = search.work();
    let result = search.qualified_gradient().unwrap();
    let after = search.current.state().unwrap().unwrap();
    assert_eq!(after.density, state.density);
    assert_eq!(after.coeff, state.coeff);
    assert_eq!(after.focc, state.focc);
    assert_eq!(result.energy, energy);
    assert_eq!(search.certificate().unwrap(), &certificate);
    assert_eq!(search.work().derivative_cycles, work.derivative_cycles);
    assert!(result.gradient.iter().all(|x| x.is_finite()));
}

#[test]
fn stationary_gradient_matches_independent_cartesian_stencils() {
    use mctc::io::Element;
    use nalgebra::Point3;
    let structure=Structure::new(vec![Element::Oxygen,Element::Hydrogen,Element::Hydrogen],
        vec![Point3::new(0.1,0.2,0.3),Point3::new(1.5,0.1,0.9),Point3::new(-0.4,1.6,-0.1)]).unwrap();
    for unrestricted in [false,true] {
        let method=if unrestricted {Gxtb::default().with_spin_polarization()}else{Gxtb::default()};
        let mut search=GxtbCpuRootSearch::new_coherent(method,structure.clone(),controls()).unwrap();
        search.qualify_with_polish(250).unwrap();
        let gradient=search.qualified_gradient().unwrap();
        let reference=search.reference().unwrap();
        assert!(gradient.gradient[[1,1]].abs()>1e-4);
        for h in [1e-4,5e-5] {
            let mut values=[0.0;2];
            for (side,sign) in [-1.0,1.0].into_iter().enumerate() {
                let mut moved=structure.clone();moved.positions[1].y+=sign*h;
                let next=reference.continue_at(moved,0.5).unwrap();
                values[side]=next.result().unwrap().total;
            }
            let error=((values[1]-values[0])/(2.0*h)-gradient.gradient[[1,1]]).abs();
            println!("STATIONARY_FD unrestricted={unrestricted} h={h:e} error={error:e}");
            assert!(error<5e-7,"stationary Cartesian derivative error={error:e}");
        }
    }
}

#[test]
fn stationary_gradient_matches_periodic_strain_stencils() {
    let structure=fixture("liBcc");
    let method=Gxtb::default().with_dispersion_cutoff(crate::disp::d4::RealspaceCutoff {
        cn:30.0,disp2:50.0,disp3:25.0 },[5.0,5.0]).unwrap();
    let mut search=GxtbCpuRootSearch::new_coherent(method,structure.clone(),controls()).unwrap();
    search.qualify_with_polish(250).unwrap();
    let gradient=search.qualified_gradient().unwrap();
    let trace=gradient.deformation_derivative.as_ref().unwrap().diag().sum();
    let reference=search.reference().unwrap();
    assert!(trace.abs()>1e-3);
    for h in [1e-4,5e-5] {
        let mut energy=[0.0;2];
        for (side,sign) in [-1.0,1.0].into_iter().enumerate() {
            let mut moved=structure.clone();moved.lattice.as_mut().unwrap().vectors*=1.0+sign*h;
            for p in &mut moved.positions {p.coords*=1.0+sign*h;}
            let next=reference.continue_at(moved,0.5).unwrap();energy[side]=next.result().unwrap().total;
        }
        let error=((energy[1]-energy[0])/(2.0*h)-trace).abs();
        println!("STATIONARY_STRAIN h={h:e} error={error:e}");
        assert!(error<2e-6,"stationary affine derivative error={error:e}");
    }
}

#[test]
fn continuation_rejection_preserves_reference_and_derivative_owner() {
    let original=fixture("liBcc");
    let mut search=GxtbCpuRootSearch::new(Gxtb::default(),original.clone(),controls()).unwrap();
    search.qualify_current().unwrap();
    let reference=search.reference().unwrap();
    let same=reference.continue_at(original.clone(),0.5).unwrap();
    assert_eq!(same.work().completed_cycles(),0);
    assert_eq!(same.certificate(),search.certificate());
    assert_eq!(same.result(),search.result());
    assert_eq!(density_distance(same.current.state().unwrap().unwrap(), search.current.state().unwrap().unwrap()),0.0);
    for limit in [0.0,-1.0,f64::NAN,f64::INFINITY] {
        assert!(reference.continue_at(original.clone(),limit).is_err());
    }
    let mut wrong=original.clone(); wrong.total_charge=1.0;
    assert!(reference.continue_at(wrong,0.5).is_err());
    let mut wrong=original.clone(); wrong.num_unpaired=2;
    assert!(reference.continue_at(wrong,0.5).is_err());
    let before=search.current.state().unwrap().unwrap().clone();
    let certificate=search.certificate().unwrap().clone();
    let energy=search.result().unwrap().total;
    // Inject a failed derivative operation without weakening any acceptance bound.
    search.options.max_iterations=0;
    assert!(search.qualified_gradient().is_err());
    assert_eq!(search.result().unwrap().total.to_bits(),energy.to_bits());
    assert_eq!(search.certificate().unwrap(),&certificate);
    assert_eq!(density_distance(&before,search.current.state().unwrap().unwrap()),0.0);
    assert_eq!(search.work.errored_operations,1);
}

#[test]
#[ignore = "explicit graphite density representation and root competition diagnosis"]
fn graphite_checkpoint_representation_probe() {
    let path=std::env::var("CTB_BRANCH_INPUT").expect("explicit checkpoint path");
    let structure=read_poscar(File::open(path).unwrap(),CoordinateUnit::Angstrom).unwrap();
    let options=controls();
    for range_i in [true,false] {
        let mut options=options.clone(); options.execution.range_i_enabled=range_i;
        println!("GRAPHITE_POLICY range_i={range_i}");
        let mut calc=Gxtb::default().prepare(structure.clone()).unwrap();
        let energy=calc.energy(&options).unwrap();
        let state=calc.state().unwrap().unwrap();
        let mut rebuilt=state.clone(); rebuilt.update_density();
        let s=calc.overlap().unwrap(); let n=s.nrows();
        let sm=nalgebra::DMatrix::from_fn(n,n,|i,j|s[[i,j]]);
        let eig=nalgebra::linalg::SymmetricEigen::new(sm.clone());
        let l=sm.cholesky().unwrap().l();
        println!("GRAPHITE energy={:.16e} converged={} smin={:e} smax={:e}",energy.total,energy.convergence.converged,eig.eigenvalues.min(),eig.eigenvalues.max());
        for spin in 0..state.nspin {
            let c=nalgebra::DMatrix::from_fn(n,n,|i,j|state.coeff[spin][[i,j]]);
            let p=nalgebra::DMatrix::from_fn(n,n,|i,j|state.density[spin][[i,j]]);
            let delta=nalgebra::DMatrix::from_fn(n,n,|i,j|rebuilt.density[spin][[i,j]]-state.density[spin][[i,j]]);
            let occ=state.logical_occupation(spin).unwrap();
            println!("GRAPHITE_STATE spin={spin} cmax={:e} pmax={:e} rebuild_delta={:e} orthogonality={:e} occ={occ:?}",c.amax(),p.amax(),(l.transpose()*delta*&l).norm(),(&c.transpose()*s_to_matrix(s)*&c-nalgebra::DMatrix::identity(n,n)).norm());
        }
        let cert=qualify::certify(&calc,&energy,&Gxtb::default(),&options,8,&mut CpuRootWork::default());
        println!("GRAPHITE_CERT {:?}",cert);
    }
}

fn s_to_matrix(s:&ndarray::Array2<f64>)->nalgebra::DMatrix<f64>{
    nalgebra::DMatrix::from_fn(s.nrows(),s.ncols(),|i,j|s[[i,j]])
}

#[test]
#[ignore = "explicit independent-seed and spin-sector derivative diagnosis"]
fn local_branch_derivative_probe() {
    let name = std::env::var("CTB_BRANCH_PHASE").unwrap_or_else(|_| "lic12".into());
    for unpaired in [0, 1] {
        let mut original = fixture(&name);
        original.num_unpaired = unpaired;
        let options = controls();
        let method = Gxtb::default();
        let mut search = GxtbCpuRootSearch::new(method.clone(), original.clone(), options.clone()).unwrap();
        let primary = search.solve_primary().unwrap().clone();
        if !primary.convergence.converged {
            println!("RECOVER u={unpaired} {:?}", search.recover_if_needed(250).unwrap());
        }
        if let Err(error) = search.qualify_current() {
            println!("CENTER_FAILED u={unpaired} {error}");
            continue;
        }
        let mut center = search.into_calculation();
        let derivative = center.gradient(&options).unwrap();
        let seed = center.state().unwrap().unwrap().clone();
        let (atom, axis) = if name == "lic12" { (6, 1) } else { (1, 0) };
        let analytic = derivative.gradient[[atom, axis]];
        let cert = qualify::certify(&center, &derivative.energy, &method, &options, 8, &mut CpuRootWork::default());
        println!("CENTER phase={name} u={unpaired} nspin={} nel={:?} energy={:.16e} gradient={analytic:.16e} qualified={}", seed.nspin, seed.nel, derivative.energy.total, cert.is_ok());
        for h in [1e-3_f64, 1e-4, 1e-5] {
            let mut energies = [0.0; 2];
            let mut states = Vec::new();
            for (index, sign) in [-1.0, 1.0].into_iter().enumerate() {
                let mut structure = original.clone();
                structure.positions[atom][axis] += sign*h;
                let mut calc = method.clone().prepare(structure.clone()).unwrap();
                calc.replace_state(seed.clone()).unwrap();
                let value = calc.energy(&options).unwrap();
                let certificate = qualify::certify(&calc, &value, &method, &options, 8, &mut CpuRootWork::default());
                let state = calc.state().unwrap().unwrap().clone();
                let dp = density_distance(&seed, &state);
                println!("WARM u={unpaired} h={h:e} sign={sign} energy={:.16e} converged={} qualified={} dp={dp:e} cycles={} error={:?}", value.total, value.convergence.converged, certificate.is_ok(), value.convergence.iterations, certificate.err());
                energies[index] = value.total;
                states.push(state);
                let mut cold = method.clone().prepare(structure).unwrap();
                let c = cold.energy(&options).unwrap();
                println!("COLD u={unpaired} h={h:e} sign={sign} energy={:.16e} converged={} dp_warm={:e}", c.total, c.convergence.converged, density_distance(cold.state().unwrap().unwrap(), states.last().unwrap()));
            }
            let fd = (energies[1]-energies[0])/(2.0*h);
            let minus = (derivative.energy.total-energies[0])/h;
            let plus = (energies[1]-derivative.energy.total)/h;
            println!("FD u={unpaired} h={h:e} analytic={analytic:e} fd={fd:e} error={:e} left={minus:e} right={plus:e} dp_pm={:e}", (fd-analytic).abs(), density_distance(&states[0], &states[1]));
        }
    }
}

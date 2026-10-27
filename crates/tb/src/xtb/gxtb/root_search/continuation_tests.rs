//! Independent local-branch checks for the Li/graphite derivative boundary.
use super::*;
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
fn continuation_lic12_derivatives_and_order_are_consistent() {
    let original = fixture("lic12");
    let mut search = GxtbCpuRootSearch::new(Gxtb::default(), original.clone(), controls()).unwrap();
    assert!(search.reference().is_err());
    search.qualify_current().unwrap();
    let derivative = search.qualified_gradient().unwrap();
    let reference = search.reference().unwrap();
    let initial = reference.energy().total;
    let mut last = [0.0; 2];
    for h in [1e-3, 1e-4] {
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
        assert!(error < 5e-8);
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

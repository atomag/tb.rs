use super::*;

use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::Array2;

#[test]
fn periodic_basis_primitives_and_derivatives_match_descriptor() {
    let context=WebGpuContext::request_blocking().expect("native WebGPU required");
    let structure=Structure::new(vec![Element::Cerium,Element::Cerium],
        vec![Point3::origin(),Point3::new(3.5,0.5,0.25)]).unwrap();
    let charges=[0.25,-0.375];
    let atoms=charges.map(|q|[[q as f32,0.0,0.0,0.0],[1.0,0.0,0.0,0.0]]);
    let atoms=context.create_storage("basis test charges",&atoms).unwrap();
    let status=context.create_output::<u32>("basis test status",1).unwrap();
    let table=crate::xtb::qvszp::gxtb_qvszp_basis_table();
    for h0 in [false,true] {
        let (basis,shells)=if h0 {
            (table.gxtb_h0_basis_set(&structure,&charges).unwrap(),table.gxtb_h0_element_shell_descriptors(58).unwrap())
        } else {
            (table.gxtb_descriptor_basis_set(&structure,&charges).unwrap(),table.gxtb_element_shell_descriptors(58).unwrap())
        };
        assert!(shells.iter().any(|s|s.angular==3));
        let plan=PeriodicBasis::new(&context,&structure,&basis,h0,&atoms,&status).unwrap();
        let mut encoder=context.device.create_command_encoder(&Default::default());
        plan.encode(&context,&mut encoder);
        context.submit(encoder.finish());
        assert_eq!(context.readback::<u32>(&status,1,"basis status").unwrap(),[0]);
        let forward=context.readback::<[f32;4]>(&plan.forward,plan.nprim,"basis primitive test").unwrap();
        let response=context.readback::<[f32;4]>(&plan.response,plan.nprim,"basis derivative test").unwrap();
        let mut index=0;
        for charge in charges {for shell in &shells {
            let state=shell.normalization_state(charge).unwrap();
            let values=shell.materialized_coefficients(state).unwrap();
            let derivatives=shell.materialized_coefficient_derivatives(state).unwrap();
            for (local,&expected) in values.iter().enumerate() {
                let value=f64::from(forward[index][1])+f64::from(forward[index][3]);
                let delta=(value-expected).abs();
                assert!(delta<2e-10*(1.0+expected.abs()),"h0={h0} shell={} primitive={local} error={delta:e}",shell.angular);
                let derivative=derivatives[local];
                assert!((f64::from(response[index][2])-derivative).abs()<2e-7*(1.0+derivative.abs()));
                index+=1;
            }
        }}
        assert_eq!(index,plan.nprim);
    }
}

#[test]
fn periodic_trial_replays_one_electron_without_host_transfers() {
    let context=WebGpuContext::request_blocking().expect("native WebGPU required");
    let lattice=Matrix3::new(8.0,0.375,0.25,0.0,9.0,0.5,0.0,0.0,10.0);
    let original=Structure::new(vec![Element::Oxygen,Element::Hydrogen,Element::Hydrogen],
        vec![Point3::new(2.0,2.0,2.0),Point3::new(3.8,2.1,2.0),Point3::new(1.5,3.7,2.2)]).unwrap()
        .with_lattice(Lattice::new(lattice),PeriodicBoundary::Bulk);
    let mut moved=original.clone();
    moved.positions[1].x+=0.2;
    moved.positions[2].z-=0.14;
    let model=Model::from_gxtb_tables(&original).unwrap();
    let prepared=model.prepare_pre_scf_components_with_gxtb_defaults(&original,0.0).unwrap();
    let reference=model.prepare_pre_scf_components_with_gxtb_defaults(&moved,0.0).unwrap();
    let owner=context.prepare_periodic_one_electron_f32(&model,&original,&prepared.state,
        &prepared.h0_basis,&prepared.acp_basis).unwrap();
    let mut trial=Vec::new();
    for (atom,point) in moved.positions.iter().enumerate() {
        let unwrapped=point.coords+lattice.column(atom)*(atom as f64-1.0);
        for value in unwrapped.iter().copied() {
            let high=value as f32;
            trial.push([high,(value-f64::from(high)) as f32,0.0,0.0]);
        }
    }
    let trial=context.create_storage("trial electronic state",&trial).unwrap();
    let success=context.create_storage("valid trial",&[0u32]).unwrap();
    let failure=context.create_storage("invalid trial",&[1u32]).unwrap();
    let refresh=owner.bind_trial_integrals(&context,&trial,&success).unwrap();
    let rejected=owner.bind_trial_integrals(&context,&trial,&failure).unwrap();
    let before=context.telemetry.snapshot();
    let mut encoder=context.device.create_command_encoder(&Default::default());
    for _ in 0..2 {refresh.encode(&context,&mut encoder);}
    context.submit(encoder.finish());
    let traffic=context.telemetry.snapshot().delta_since(before);
    assert!(traffic.dispatches>0 && traffic.submissions==1);
    assert_eq!(traffic.upload_bytes+traffic.initialization_bytes+traffic.readback_bytes,0);
    assert_eq!(traffic.hard_waits,0);
    let (actual,ints)=context.materialize_gxtb_one_electron(&prepared.acp_basis,&owner).unwrap();
    let maximum=|a:&Array2<f64>,b:&Array2<f64>| a.iter().zip(b).map(|(x,y)|(x-y).abs()).fold(0.0_f64,f64::max);
    assert!(maximum(&actual.hamiltonian,&prepared.one_electron.hamiltonian)>1.0e-3);
    let dh=maximum(&actual.hamiltonian,&reference.one_electron.hamiltonian);
    let ds=maximum(&ints.overlap,&reference.scf_integrals.overlap);
    assert!(dh<2e-5 && ds<2e-5,"Verlet integral replay errors {dh:e} {ds:e}");
    let metric=&refresh.metric;
    assert_eq!(context.readback::<u32>(&metric.status,2,"trial metric rank").unwrap(),[0,owner.nao as u32]);
    let values=context.readback::<f32>(&metric.result,owner.nao*owner.nao,"trial metric").unwrap();
    let inverse=Array2::from_shape_vec((owner.nao,owner.nao),values.into_iter().map(f64::from).collect()).unwrap();
    let identity=inverse.t().dot(&reference.scf_integrals.overlap.dot(&inverse));
    assert!(maximum(&identity,&Array2::eye(owner.nao))<2e-5);
    let status=&owner.periodic_geometry.as_ref().unwrap().descriptors.status;
    assert_eq!(context.readback::<u32>(status,1,"valid electronic trial").unwrap(),[0]);
    let mut encoder=context.device.create_command_encoder(&Default::default());
    rejected.encode(&context,&mut encoder);
    refresh.encode(&context,&mut encoder);
    context.submit(encoder.finish());
    assert_ne!(context.readback::<u32>(status,1,"rejected electronic trial").unwrap()[0]&16,0);
}

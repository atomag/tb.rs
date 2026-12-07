//! Atomic angular-response calibration and subsequent low-rank response gates.
//! No binding energy or battery voltage is used to define a coefficient.
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::xtb::{Gxtb, ScfOptions};
use tb::xtb::gxtb::CpuDensityRequest;

fn synthetic_table() -> tb::xtb::gxtb::LocalResponseTable {
    if std::env::var("GXTB_PAIRED_TRANSVERSE_GATE").is_ok_and(|v|v=="1") {
        return tb::xtb::gxtb::LocalResponseTable::transverse_coulomb_exchange_2026();
    }
    if std::env::var("GXTB_FINITE_DENSITY_GATE").is_ok_and(|v|v=="1") {
        let entries=vec![1,3,6,7,8].into_iter().map(|z|{
            let mut k=std::array::from_fn(|i|0.0001*((i+z) as f64).sin());
            k[3]+=0.005;k[5]+=0.005;
            (z,k)
        }).collect::<Vec<_>>();
        return tb::xtb::gxtb::LocalResponseTable::new(entries.iter().map(|(z,_)|(*z,[0.0;4])).collect()).unwrap()
            .with_density_polynomials(entries).unwrap();
    }
    tb::xtb::gxtb::LocalResponseTable::new(vec![(1,[0.0;4]),(3,[0.03,0.02,-0.01,0.01]),
        (6,[0.02,0.01,-0.01,0.01]),(7,[0.03,0.02,-0.01,0.01]),(8,[0.02,0.01,-0.01,0.01])]).unwrap()
        .with_hybrid_channels(vec![(1,[0.0;3]),(3,[0.02,-0.01,0.16]),
            (6,[-0.03,0.02,0.04]),(7,[0.01,0.02,0.14]),(8,[0.03,0.01,0.20])]).unwrap()
        .with_hybrid_linear_terms(vec![(1,0.0),(3,0.02),(6,0.01),(7,-0.01),(8,0.03)]).unwrap()
}

fn options() -> ScfOptions {
    ScfOptions { energy_tolerance: 1e-11, density_tolerance: 1e-10,
        max_iter: 250, ..ScfOptions::default() }
}

#[test]
fn local_response_energy_and_geometry_reset_match() {
    use tb::xtb::{StateReuse};
    for charge in [0.0,1.0] {
        let mut structure=Structure::new(vec![Element::Lithium,Element::H],vec![Point3::origin(),Point3::new(0.3,0.2,3.2)]).unwrap();
        structure.total_charge=charge;structure.num_unpaired=usize::from(charge==1.0);
        let method=Gxtb::default().with_local_response(synthetic_table());
        let mut calc=method.clone().prepare(structure.clone()).unwrap();
        let result=calc.gradient(&options()).unwrap();assert!(result.energy.convergence.converged);
        let state=calc.state().unwrap().unwrap();
        let center=calc.evaluate_cpu_density(&state.density,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
        assert!((center.total_energy-result.energy.total).abs()<1e-9);
        let h=1e-4;let mut plus=structure.clone();plus.positions[1].z+=h;
        calc.replace_structure(plus.clone(),StateReuse::Reset).unwrap();
        let ep=calc.energy(&options()).unwrap();
        let fresh=method.prepare(plus).unwrap().energy(&options()).unwrap();assert!((ep.total-fresh.total).abs()<1e-9);
    }
}

#[test]
fn zero_local_response_preserves_default_bits() {
    let s=Structure::new(vec![Element::Lithium,Element::H],vec![Point3::origin(),Point3::new(0.0,0.0,3.2)]).unwrap();
    let a=Gxtb::default().prepare(s.clone()).unwrap().energy(&options()).unwrap();
    let zeros=tb::xtb::gxtb::LocalResponseTable::new(vec![(1,[0.0;4]),(3,[0.0;4])]).unwrap();
    let b=Gxtb::default().with_local_response(zeros).prepare(s).unwrap().energy(&options()).unwrap();
    assert!((a.total-b.total).abs()<=1e-12*a.total.abs(),"{} vs {}",a.total,b.total);assert_eq!(a.convergence.iterations,b.convergence.iterations);
}


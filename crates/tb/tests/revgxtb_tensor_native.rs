//! Single-SCF tensor integration, density derivatives and geometry ownership.
use std::sync::Arc;
use mctc::io::{Element,Structure};
use nalgebra::Point3;
use ndarray::Array2;
use tb::xtb::{Gxtb,ScfOptions,StateReuse};
use tb::xtb::gxtb::CpuDensityRequest;
use tb::xtb::revgxtb::{TensorCore,TensorTrain,TensorLocalTable,TensorOnsite,NativeTensorModel};
fn options()->ScfOptions {ScfOptions{energy_threshold:1e-11,density_threshold:1e-10,max_iterations:250,..Default::default()}}
fn table(scale:f64)->Arc<TensorLocalTable> {
    let entries=[(1,2),(3,4)].into_iter().map(|(z,d)|{
        let cores=(0..d).map(|i|{
            let s=if i==0{scale}else{1.};
            TensorCore::new(1,1,4,vec![s,0.12*s,0.07*s,-0.035*s]).unwrap()
        }).collect();
        (z,TensorTrain::new(cores,vec![0.5;d],vec![0.7;d]).unwrap())
    }).collect();Arc::new(TensorLocalTable::new(entries).unwrap())
}
fn angular_table(scale:f64)->Arc<TensorLocalTable> {
    let base=Arc::try_unwrap(table(scale)).unwrap();
    Arc::new(base.with_angular_coefficients(vec![(1,[0.;4]),(3,[0.025,0.04,-0.01,0.02])]).unwrap())
}
fn geometry()->Structure {Structure::new(vec![Element::Lithium,Element::H],vec![Point3::origin(),Point3::new(0.2,0.1,3.2)]).unwrap()}
#[test]
fn tensor_single_scf_changes_density_and_has_consistent_energy_fock() {
    for charge in [0.,1.] {
        let mut s=geometry();s.total_charge=charge;s.num_unpaired=usize::from(charge>0.);
        let mut base=Gxtb::default().prepare(s.clone()).unwrap();let eb=base.energy(&options()).unwrap();assert!(eb.convergence.converged);
        let model=NativeTensorModel::new(angular_table(0.03));let mut calc=model.prepare(s.clone()).unwrap();
        assert!(calc.state().unwrap().is_none());
        let en=calc.energy(&options()).unwrap();assert!(en.convergence.converged);
        let p=&calc.state().unwrap().unwrap().density;let n=calc.basis().nao();
        let center=calc.evaluate_density(p,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
        assert!((center.total_energy-en.total).abs()<1e-9);
        let change=p.iter().zip(&base.state().unwrap().unwrap().density).flat_map(|(a,b)|a.iter().zip(b)).map(|(a,b)|(a-b).abs()).fold(0.0_f64,f64::max);
        assert!(change>1e-5,"tensor Fock must change the SCF density");
        let dp:Vec<_>=(0..p.len()).map(|sp|Array2::from_shape_fn((n,n),|(i,j)|0.01*((i+j+sp+1)as f64).sin())).collect();
        let h=1e-4;let plus:Vec<_>=p.iter().zip(&dp).map(|(p,d)|p+&(d*h)).collect();
        let minus:Vec<_>=p.iter().zip(&dp).map(|(p,d)|p-&(d*h)).collect();
        let ep=calc.evaluate_density(&plus,&options(),CpuDensityRequest::Energy).unwrap().total_energy;
        let em=calc.evaluate_density(&minus,&options(),CpuDensityRequest::Energy).unwrap().total_energy;
        let derivative:f64=center.fock.as_ref().unwrap().iter().zip(&dp).map(|(f,d)|f.iter().zip(d).map(|(a,b)|a*b).sum::<f64>()).sum();
        assert!(((ep-em)/(2.*h)-derivative).abs()<2e-7);
        let old=en.total;s.positions[1].z+=0.12;calc.replace_structure(s.clone(),StateReuse::Reset).unwrap();
        let updated=calc.energy(&options()).unwrap();let fresh=model.prepare(s).unwrap().energy(&options()).unwrap();
        assert!(updated.convergence.converged);assert!((updated.total-fresh.total).abs()<1e-10);assert!((updated.total-old).abs()>1e-6);
        println!("TENSOR_NATIVE_DERIVATIVE {}",serde_json::json!({"charge":charge,"density_change":change,"fock_fd_error":((ep-em)/(2.*h)-derivative).abs()}));
    }
}
#[test]
fn tensor_rotation_spin_and_domain_contracts() {
    use nalgebra::{Rotation3,Vector3};
    let model=NativeTensorModel::new(angular_table(0.03));let s=geometry();
    let mut a=model.prepare(s.clone()).unwrap();let e=a.energy(&options()).unwrap();assert!(e.convergence.converged);
    let rotation=Rotation3::from_axis_angle(&Vector3::y_axis(),0.731);
    let mut rotated=s.clone();for r in &mut rotated.positions {*r=rotation*(*r);}
    let er=model.prepare(rotated).unwrap().energy(&options()).unwrap();
    assert!(er.convergence.converged);assert!((e.total-er.total).abs()<2e-10);
    let kernel=TensorOnsite::prepare(angular_table(0.03),a.basis()).unwrap();
    let density=&a.state().unwrap().unwrap().density[0];
    let p=vec![density*0.6,density*0.4];let swap=vec![p[1].clone(),p[0].clone()];
    assert!((kernel.energy(a.overlap().unwrap(),&p).unwrap()-kernel.energy(a.overlap().unwrap(),&swap).unwrap()).abs()<1e-14);
    let base=Arc::try_unwrap(table(0.)).unwrap();
    assert!(base.clone().with_angular_coefficients(vec![(1,[0.;4])]).is_err());
    assert!(base.with_angular_coefficients(vec![(1,[0.;4]),(3,[f64::NAN;4])]).is_err());
    let mut periodic=s;periodic.periodic=mctc::io::PeriodicBoundary::Bulk;
    assert!(model.prepare(periodic).is_err());
}
#[test]
fn tensor_zero_preserves_legacy_and_metric_reuse_is_checked() {
    let s=geometry();let mut baseline=Gxtb::default().prepare(s.clone()).unwrap();let e=baseline.energy(&options()).unwrap();
    let e0=NativeTensorModel::new(table(0.)).prepare(s).unwrap().energy(&options()).unwrap();
    assert_eq!(e.total.to_bits(),e0.total.to_bits());assert_eq!(e.convergence.iterations,e0.convergence.iterations);
    let correction=TensorOnsite::prepare(table(0.01),baseline.basis()).unwrap();
    let p=&baseline.state().unwrap().unwrap().density;let overlap=baseline.overlap().unwrap();
    correction.energy(overlap,p).unwrap();let mut wrong=overlap.clone();wrong[[0,0]]+=1e-5;
    assert!(correction.energy(&wrong,p).is_err());
    let restricted=vec![&p[0]*0.5,&p[0]*0.5];
    assert!((correction.energy(overlap,p).unwrap()-correction.energy(overlap,&restricted).unwrap()).abs()<1e-14);
}

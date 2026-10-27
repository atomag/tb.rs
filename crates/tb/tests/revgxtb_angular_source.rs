//! Actual native fixed-density angular probes; one prepared atom, zero SCF jobs.
use mctc::io::{Element,Structure};
use nalgebra::Point3;
use ndarray::Array2;
use serde_json::{Value,json};
use tb::xtb::{Gxtb,ScfOptions};
use tb::xtb::gxtb::CpuDensityRequest;
#[test]
#[ignore="offline atomic angular residual source"]
fn actual_atomic_density_probes() {
    let input:Value=serde_json::from_slice(&std::fs::read(std::env::var("REV_ANGULAR_INPUT").unwrap()).unwrap()).unwrap();
    let (element,spin)=match input["z"].as_u64().unwrap(){3=>(Element::Lithium,1),6=>(Element::C,2),8=>(Element::O,2),_=>panic!("unsupported angular atom")};
    let mut s=Structure::new(vec![element],vec![Point3::origin()]).unwrap();s.num_unpaired=spin;
    let calc=Gxtb::default().prepare(s).unwrap();let n=calc.basis().nao();assert_eq!(n,4);
    let options=ScfOptions{energy_threshold:1e-11,density_threshold:1e-10,max_iterations:250,..Default::default()};
    let mut rows=Vec::new();
    for probe in input["probes"].as_array().unwrap() {
        let p:Vec<_>=(0..2).map(|sp|Array2::from_shape_fn((n,n),|(i,j)|probe["density"][sp][i][j].as_f64().unwrap())).collect();
        let a=calc.evaluate_cpu_density(&p,&options,CpuDensityRequest::EnergyAndFock).unwrap();
        let f:Vec<Vec<Vec<f64>>>=a.fock.unwrap().iter().map(|a|a.rows().into_iter().map(|r|r.to_vec()).collect()).collect();
        rows.push(json!({"id":probe["id"],"energy_Ha":a.total_energy,"fock":f}));
    }
    std::fs::write(std::env::var("REV_ANGULAR_OUTPUT").unwrap(),serde_json::to_vec(&json!({"z":input["z"],"rows":rows})).unwrap()).unwrap();
    println!("ANGULAR_SOURCE {}",rows.len());
}

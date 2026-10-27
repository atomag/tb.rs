//! Offline actual native atomic energy and derivative samples for tensor residuals.
//! One prepared atomic owner evaluates all supplied densities. No molecular target is read.
use mctc::io::{Element,Structure};
use nalgebra::Point3;
use ndarray::Array2;
use serde_json::{json,Value};
use tb::xtb::{Gxtb,ScfOptions};
use tb::xtb::gxtb::CpuDensityRequest;
#[test]
#[ignore="offline atomic tensor data source"]
fn tensor_atomic_source() {
    let ip=std::path::PathBuf::from(std::env::var("REV_TENSOR_INPUT").unwrap());
    let op=std::path::PathBuf::from(std::env::var("REV_TENSOR_OUTPUT").unwrap());
    let input:Value=serde_json::from_slice(&std::fs::read(ip).unwrap()).unwrap();
    let z=input["z"].as_u64().unwrap();let (element,spin)=match z {1=>(Element::H,1),3=>(Element::Lithium,1),6=>(Element::C,2),8=>(Element::O,2),_=>panic!("unsupported source element")};
    let mut s=Structure::new(vec![element],vec![Point3::origin()]).unwrap();s.num_unpaired=spin;
    let calc=Gxtb::default().prepare(s).unwrap();let n=calc.basis().nao();let channels=if n==1{1}else{2};
    let options=ScfOptions{energy_threshold:1e-11,density_threshold:1e-10,max_iterations:250,..Default::default()};
    let mut rows=Vec::new();
    for x in input["points"].as_array().unwrap() {
        assert_eq!(x.as_array().unwrap().len(),channels*2);
        let p:Vec<_>=(0..2).map(|spin|Array2::from_shape_fn((n,n),|(i,j)|{
            if i==j{x[spin*channels+usize::from(i>0)].as_f64().unwrap()}else{0.}
        })).collect();
        let a=calc.evaluate_cpu_density(&p,&options,CpuDensityRequest::EnergyAndFock).unwrap();
        let f=a.fock.as_ref().unwrap();let mut derivatives=Vec::new();
        for f in f {derivatives.push(f[[0,0]]);if n>1{derivatives.push((1..n).map(|i|f[[i,i]]).sum::<f64>());}}
        rows.push(json!({"x":x,"energy_Ha":a.total_energy,"gradient":derivatives}));
    }
    let shells:Vec<_>=(0..calc.basis().nsh).map(|sh|{
        let cg=calc.basis().shell_cgto(sh).unwrap();
        let c:Vec<_>=cg.exponents.iter().zip(&cg.coefficients).map(|(&a,&c)|c/tb::xtb::qvszp::qvszp_primitive_gaussian_normalization(cg.angular,a).unwrap()).collect();
        json!({"angular":cg.angular,"exponents":cg.exponents,"coefficients":c})
    }).collect();
    let result=json!({"z":z,"shells":shells,"rows":rows,"source":"actual native fixed-neutral-basis electronic energy/Fock","molecular_energy_used":false});
    std::fs::write(op,serde_json::to_vec(&result).unwrap()).unwrap();
    println!("TENSOR_SOURCE {}",json!({"z":z,"points":rows.len()}));
}

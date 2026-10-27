//! Independent scalar/Fock replay and derivative gates for molecular tensors.
use std::sync::Arc;
use mctc::io::{Structure,Element};
use nalgebra::Point3;
use ndarray::Array2;
use serde_json::{Value,json};
use tb::xtb::revgxtb::{MolecularTensorTable,MolecularTensorCorrection,MolecularPairCore};
use tb::xtb::qvszp::gxtb_qvszp_basis_table;
fn fixture()->Value {serde_json::from_slice(&std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/revgxtb-r5-20261015/kernel-fixture.json")).unwrap()).unwrap()}
fn matrix(v:&Value)->Array2<f64>{let n=v.as_array().unwrap().len();Array2::from_shape_fn((n,n),|(i,j)|v[i][j].as_f64().unwrap())}
fn structure(v:&Value)->Structure{
    let z=v["atomic_numbers"].as_array().unwrap().iter().map(|v|match v.as_u64().unwrap(){1=>Element::H,3=>Element::Lithium,6=>Element::C,8=>Element::O,_=>panic!("fixture")}).collect();
    let r=v["positions_Bohr"].as_array().unwrap().iter().map(|v|Point3::new(v[0].as_f64().unwrap(),v[1].as_f64().unwrap(),v[2].as_f64().unwrap())).collect();Structure::new(z,r).unwrap()
}
#[test]
fn independent_python_replay_and_density_derivatives(){
    let fixture=fixture();let coeff:Vec<_>=fixture["coefficients"].as_array().unwrap().iter().map(|v|v.as_f64().unwrap()).collect();
    let table=Arc::new(MolecularTensorTable::from_coefficients(coeff).unwrap());let mut ee=0.0_f64;let mut ff=0.0_f64;
    for row in fixture["rows"].as_array().unwrap(){
        let s=structure(&row["geometry"]);let b=gxtb_qvszp_basis_table().gxtb_descriptor_basis_set(&s,&vec![0.;s.natoms]).unwrap();
        let kernel=MolecularTensorCorrection::prepare(Arc::clone(&table),&s,&b).unwrap();
        let overlap=matrix(&row["overlap"]);let p:Vec<_>=row["density"].as_array().unwrap().iter().map(matrix).collect();
        let mut f=vec![Array2::zeros(overlap.dim());p.len()];kernel.add_fock(&overlap,&p,&mut f).unwrap();
        let e=kernel.energy(&overlap,&p).unwrap();ee=ee.max((e-row["energy_Ha"].as_f64().unwrap()).abs());
        for (sp,f) in f.iter().enumerate(){let reference=matrix(&row["fock"][sp]);ff=ff.max(f.iter().zip(&reference).map(|(a,b)|(a-b).abs()).fold(0.0_f64,f64::max));}
        let delta:Vec<_>=(0..p.len()).map(|sp|Array2::from_shape_fn(overlap.dim(),|(i,j)|0.02_f64*((i+j+sp+1)as f64).cos())).collect();
        let h=1e-4;let plus:Vec<_>=p.iter().zip(&delta).map(|(p,d)|p+&(d*h)).collect();let minus:Vec<_>=p.iter().zip(&delta).map(|(p,d)|p-&(d*h)).collect();
        let fd=(kernel.energy(&overlap,&plus).unwrap()-kernel.energy(&overlap,&minus).unwrap())/(2.*h);
        let analytic:f64=f.iter().zip(&delta).map(|(f,d)|f.iter().zip(d).map(|(a,b)|a*b).sum::<f64>()).sum();
        assert!((fd-analytic).abs()<2e-10);
        let mut changed=overlap.clone();changed[[0,0]]+=1e-8;assert!(kernel.energy(&changed,&p).is_err());
    }
    println!("MOLECULAR_TENSOR_REPLAY {}",json!({"energy_error_Ha":ee,"fock_error_Ha":ff}));assert!(ee<1e-11&&ff<1e-11);
}
#[test]
fn invalid_molecular_tensor_data(){
    assert!(MolecularPairCore::new(0,vec![],vec![]).is_err());
    assert!(MolecularPairCore::new(1,vec![0.;12],vec![f64::NAN;41]).is_err());
    assert!(MolecularTensorTable::from_coefficients(vec![0.;10]).is_err());
    assert!(MolecularTensorTable::from_coefficients(vec![f64::INFINITY;3020]).is_err());
}

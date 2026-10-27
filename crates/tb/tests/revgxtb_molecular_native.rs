//! Geometry-only native molecular tensor consumer and single-SCF integration gates.
use std::sync::Arc;
use std::time::Instant;
use mctc::io::{Structure,Element};
use nalgebra::Point3;
use ndarray::Array2;
use serde_json::{Value,json};
use tb::multicharge::EeqbcFragmentSpec;
use tb::xtb::{Gxtb,ScfOptions,StateReuse};
use tb::xtb::gxtb::CpuDensityRequest;
use tb::xtb::revgxtb::{MolecularTensorTable,NativeMolecularTensorModel};
fn options()->ScfOptions{ScfOptions{energy_threshold:1e-11,density_threshold:1e-10,max_iterations:250,..Default::default()}}
fn structure(v:&Value)->Structure{
    let z=v["atomic_numbers"].as_array().unwrap().iter().map(|v|match v.as_u64().unwrap(){1=>Element::H,3=>Element::Lithium,6=>Element::C,8=>Element::O,_=>panic!("unsupported panel element")}).collect();
    let r=v["positions_Bohr"].as_array().unwrap().iter().map(|v|Point3::new(v[0].as_f64().unwrap(),v[1].as_f64().unwrap(),v[2].as_f64().unwrap())).collect();
    let mut s=Structure::new(z,r).unwrap();s.total_charge=v["charge"].as_f64().unwrap();s.num_unpaired=v["unpaired"].as_u64().unwrap() as usize;s
}
fn spec(v:&Value)->EeqbcFragmentSpec{EeqbcFragmentSpec::new(v["fragment_labels"].as_array().unwrap().iter().map(|x|x.as_u64().unwrap() as usize).collect(),v["fragment_charges"].as_array().unwrap().iter().map(|x|x.as_f64().unwrap()).collect()).unwrap()}
fn nested(a:&Array2<f64>)->Vec<Vec<f64>>{a.rows().into_iter().map(|v|v.to_vec()).collect()}
fn matrix(v:&Value,n:usize)->Array2<f64>{assert_eq!(v.as_array().unwrap().len(),n);Array2::from_shape_fn((n,n),|(i,j)|v[i][j].as_f64().unwrap())}
#[test]
#[ignore="explicit geometry-only molecular coefficient panel"]
fn molecular_panel(){
    let input:Value=serde_json::from_slice(&std::fs::read(std::env::var("REV_MOL_INPUT").unwrap()).unwrap()).unwrap();
    let model_path=std::env::var("REV_MOL_MODEL").unwrap();let output=std::env::var("REV_MOL_OUTPUT").unwrap();let mut rows=Vec::new();
    for row in input["rows"].as_array().unwrap(){
        let started=Instant::now();let s=structure(row);let fragment=spec(row);
        let baseline=row["baseline"].as_bool().unwrap_or(false);let opts=options();
        if baseline{
            let mut calc=Gxtb::default().with_eeqbc_fragment(fragment).prepare(s).unwrap();let prepared=started.elapsed().as_secs_f64();
            if let Some(probes)=row.get("probes"){
                for probe in probes.as_array().unwrap(){let p:Vec<_>=probe["density"].as_array().unwrap().iter().map(|v|matrix(v,calc.basis().nao())).collect();
                    let a=calc.evaluate_cpu_density(&p,&opts,CpuDensityRequest::EnergyAndFock).unwrap();rows.push(json!({"system":row["system"],"id":probe["id"],"energy_Ha":a.total_energy,"fock":a.fock.unwrap().iter().map(nested).collect::<Vec<_>>(),"scf_solves":0}));}
            }else{
                let e=calc.energy(&opts).unwrap();let total=started.elapsed().as_secs_f64();let state=calc.state().unwrap().unwrap();
                rows.push(json!({"system":row["system"],"method":"gxtb","energy_Ha":e.total,"converged":e.convergence.converged,"cycles":e.convergence.iterations,"prepare_s":prepared,"total_s":total,"scf_solves":1,"density":state.density.iter().map(nested).collect::<Vec<_>>(),"overlap":nested(calc.overlap().unwrap())}));
            }
        }else{
            let bytes=std::fs::read(&model_path).unwrap();let table=Arc::new(MolecularTensorTable::from_bytes(&bytes).unwrap());let loaded=started.elapsed().as_secs_f64();
            let mut calc=NativeMolecularTensorModel::new(table).with_fragment(fragment).prepare(s).unwrap();let prepared=started.elapsed().as_secs_f64();
            match calc.energy(&opts){
                Err(error)=>rows.push(json!({"system":row["system"],"method":"r5","converged":false,"error":error.to_string(),"total_s":started.elapsed().as_secs_f64(),"scf_solves":1})),
                Ok(e)=>{
                    let total=started.elapsed().as_secs_f64();let state=calc.state().unwrap().unwrap();let p=&state.density;
                    let vacuum=row["atomic_numbers"].as_array().unwrap().len()==1&&row["charge"]==1.&&row["atomic_numbers"][0]==3;
                    let (closure,residual)=if vacuum||!e.convergence.converged{(None,None)}else{
                        let a=calc.evaluate_density(p,&opts,CpuDensityRequest::EnergyAndFock).unwrap();let overlap=calc.overlap().unwrap();
                        let res=p.iter().zip(a.fock.as_ref().unwrap()).map(|(p,f)|{let g=f.dot(p).dot(overlap)-overlap.dot(p).dot(f);g.iter().map(|v|v*v).sum::<f64>()}).sum::<f64>().sqrt();(Some(a.total_energy-e.total),Some(res))};
                    rows.push(json!({"system":row["system"],"method":"r5","energy_Ha":e.total,"converged":e.convergence.converged,"cycles":e.convergence.iterations,"model_load_s":loaded,"prepare_s":prepared-loaded,"total_s":total,"scf_solves":1,"online_target_calls":0,"scalar_closure_Ha":closure,"commutator":residual,"density":p.iter().map(nested).collect::<Vec<_>>(),"overlap":nested(calc.overlap().unwrap())}));
                }
            }
        }
    }
    std::fs::write(output,serde_json::to_vec(&json!({"rows":rows})).unwrap()).unwrap();
    println!("R5_PANEL {}",json!({"rows":rows.len(),"failed":rows.iter().filter(|v|v["converged"]==false).count(),"one_native_scf":true}));
}
#[test]
fn zero_and_live_native_correction(){
    let s=Structure::new(vec![Element::Lithium,Element::H],vec![Point3::origin(),Point3::new(0.1,0.2,3.1)]).unwrap();
    let mut baseline=Gxtb::default().prepare(s.clone()).unwrap();let eb=baseline.energy(&options()).unwrap();assert!(eb.convergence.converged);
    let zero=NativeMolecularTensorModel::new(Arc::new(MolecularTensorTable::from_coefficients(vec![0.;3020]).unwrap()));
    let mut calc=zero.prepare(s.clone()).unwrap();let e=calc.energy(&options()).unwrap();assert!(e.convergence.converged);assert_eq!(e.total.to_bits(),eb.total.to_bits());
    let mut coefficients=vec![0.;3020];coefficients[1]=0.01;coefficients[18]=-0.01;
    let model=NativeMolecularTensorModel::new(Arc::new(MolecularTensorTable::from_coefficients(coefficients).unwrap()));
    let mut changed=model.prepare(s.clone()).unwrap();let e=changed.energy(&options()).unwrap();assert!(e.convergence.converged);
    let p=&changed.state().unwrap().unwrap().density;let a=changed.evaluate_density(p,&options(),CpuDensityRequest::EnergyAndFock).unwrap();assert!((a.total_energy-e.total).abs()<1e-10);
    let delta:f64=p[0].iter().zip(&baseline.state().unwrap().unwrap().density[0]).map(|(a,b)|(a-b).abs()).sum();assert!(delta>1e-5);
    let mut moved=s;moved.positions[1].z+=0.1;
    changed.replace_structure(moved.clone(),StateReuse::Reset).unwrap();
    let reset=changed.energy(&options()).unwrap();let fresh=model.prepare(moved).unwrap().energy(&options()).unwrap();
    assert!(reset.convergence.converged&&fresh.convergence.converged);assert!((reset.total-fresh.total).abs()<1e-12);
}

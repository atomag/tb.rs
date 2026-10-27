//! Physical electronic tensors: independent replay and a one-native-SCF panel.
//! Target molecular energies are consumed only by the separate report, after SCF.
use mctc::io::{Element,Structure};
use nalgebra::Point3;
use ndarray::Array2;
use serde_json::{Value,json};
use std::time::Instant;
use tb::xtb::{Gxtb,ScfOptions};
use tb::xtb::gxtb::CpuDensityRequest;
use tb::xtb::revgxtb::{NativeTensorModel,ProductTable};
use tb::multicharge::EeqbcFragmentSpec;
#[path="support/revgxtb_tensor_data.rs"] mod data;
fn options()->ScfOptions {ScfOptions{energy_threshold:1e-11,density_threshold:1e-10,max_iterations:250,..Default::default()}}
fn structure(r:&Value)->Structure {
    let elements=r["atomic_numbers"].as_array().unwrap().iter().map(|v|match v.as_u64().unwrap(){
        1=>Element::H,3=>Element::Lithium,6=>Element::C,8=>Element::O,_=>panic!("unsupported fixture element")}).collect();
    let positions=r["positions_Bohr"].as_array().unwrap().iter().map(|v|Point3::new(v[0].as_f64().unwrap(),v[1].as_f64().unwrap(),v[2].as_f64().unwrap())).collect();
    let mut s=Structure::new(elements,positions).unwrap();s.total_charge=r["charge"].as_f64().unwrap();s.num_unpaired=r["unpaired"].as_u64().unwrap() as usize;s
}
fn fragment(s:&Structure)->EeqbcFragmentSpec {
    let mut labels=vec![0;s.natoms];let charges=if s.natoms==13 {labels[12]=1;vec![0.,0.]}else{vec![s.total_charge]};
    EeqbcFragmentSpec::new(labels,charges).unwrap()
}
fn residual(p:&[Array2<f64>],f:&[Array2<f64>],s:&Array2<f64>)->f64 {
    p.iter().zip(f).map(|(p,f)|{
        let r=f.dot(p).dot(s)-s.dot(p).dot(f);r.iter().map(|v|v*v).sum::<f64>()
    }).sum::<f64>().sqrt()
}
#[test]
#[ignore="requires generated physical atomic tensor artifacts"]
fn physical_tensor_replay() {
    let mut maxe=0.0_f64;let mut maxg=0.0_f64;let mut count=0;
    for record in data::records() {
        let order=record["order"].as_u64().unwrap();let z=record["z"].as_u64().unwrap();
        let suffix=if record["model"]["cube_root_shift"].is_number(){"-cube"}else{""};
        let oracle:Value=serde_json::from_slice(&std::fs::read(data::root().join(format!("atom-{z}-n{order}{suffix}-replay.json"))).unwrap()).unwrap();
        let m=data::model(&record["model"]);let d=m.dimensions();let mut w=vec![0.;m.workspace_len()];
        let mut g=vec![0.;d];let mut h=vec![0.;d];
        for (i,x) in oracle["points"].as_array().unwrap().iter().enumerate() {
            let x:Vec<_>=x.as_array().unwrap().iter().map(|v|v.as_f64().unwrap()).collect();
            let e=m.evaluate_into(&x,&vec![0.;d],&mut w,&mut g,&mut h).unwrap();
            maxe=maxe.max((e-oracle["energy"][i].as_f64().unwrap()).abs());
            for (j,v) in g.iter().enumerate(){maxg=maxg.max((v-oracle["gradient"][i][j].as_f64().unwrap()).abs());}
            count+=1;
        }
    }
    println!("TENSOR_PHYSICAL_REPLAY {}",json!({"points":count,"energy_error_Ha":maxe,"gradient_error_Ha":maxg}));
    assert!(count>=192);assert!(maxe<1e-10);assert!(maxg<1e-9);
}
fn export_state(r:&Value,mode:&str,trial:usize,p:&[Array2<f64>],s:&Array2<f64>,b:&tb::basis::BasisSet) {
    if std::env::var_os("REV_TENSOR_EXPORT_STATE").is_none(){return;}
    let run=std::env::var("REV_TENSOR_RUN").unwrap();let name=r["system"].as_str().unwrap();
    assert!(name.chars().all(|c|c.is_ascii_alphanumeric() || c=='_'));
    let directory=data::root().join(format!("state-audit-{run}"));std::fs::create_dir_all(&directory).unwrap();
    let matrix=|a:&Array2<f64>|a.rows().into_iter().map(|r|r.to_vec()).collect::<Vec<_>>();
    let record=json!({"system":name,"method":mode,"trial":trial,"atomic_numbers":r["atomic_numbers"],
        "ao2at":b.ao2at,"density":p.iter().map(matrix).collect::<Vec<_>>(),"overlap":matrix(s),
        "scope":"offline model-error diagnosis; no production post-SCF correction"});
    std::fs::write(directory.join(format!("{name}-{mode}-{trial}.json")),serde_json::to_vec(&record).unwrap()).unwrap();
}
fn run(r:&Value,mode:&str,trial:usize)->tb::error::Result<Value> {
    let started=Instant::now();let s=structure(r);let spec=fragment(&s);
    let vacuum=s.natoms==1 && s.elements[0]==Element::Lithium && s.total_charge==1.;
    if mode=="gxtb" {
        let mut calc=Gxtb::default().with_eeqbc_fragment(spec).prepare(s)?;
        let prep=started.elapsed().as_secs_f64();let tick=Instant::now();let e=calc.energy(&options())?;
        let scf=tick.elapsed().as_secs_f64();let total=started.elapsed().as_secs_f64();
        let (closure,gradient)=if vacuum || !e.convergence.converged {(None,None)}else{
            let p=&calc.state()?.unwrap().density;
            export_state(r,mode,trial,p,calc.overlap()?,calc.basis());
            let a=calc.evaluate_cpu_density(p,&options(),CpuDensityRequest::EnergyAndFock)?;
            (Some(a.total_energy-e.total),Some(residual(p,a.fock.as_ref().unwrap(),calc.overlap()?)))
        };
        Ok(json!({"method":mode,"system":r["system"],"trial":trial,"energy_Ha":e.total,"converged":e.convergence.converged,
            "cycles":e.convergence.iterations,"total_s":total,"prepare_s":prep,"scf_s":scf,"model_load_s":0.,
            "scalar_closure_Ha":closure,"commutator":gradient,"nao":calc.basis().nao(),"scf_solves":1,"auxiliary_scf_solves":0}))
    }else{
        let table=data::table_with_angular(mode.contains("angular"));let mut model=NativeTensorModel::new(table).with_fragment(spec);
        if mode.ends_with("_product") {
            let bytes=std::fs::read(data::root().parent().unwrap().join("revgxtb-native-20261014/product-operators.bin")).unwrap();
            model=model.with_product(std::sync::Arc::new(ProductTable::from_vec(bytes)?));
        }
        let load=started.elapsed().as_secs_f64();let tick=Instant::now();let mut calc=model.prepare(s)?;
        let prep=tick.elapsed().as_secs_f64();let tick=Instant::now();let e=calc.energy(&options())?;
        let scf=tick.elapsed().as_secs_f64();let total=started.elapsed().as_secs_f64();
        let (closure,gradient)=if vacuum || !e.convergence.converged {(None,None)}else{
            let p=&calc.state()?.unwrap().density;
            export_state(r,mode,trial,p,calc.overlap()?,calc.basis());
            let a=calc.evaluate_density(p,&options(),CpuDensityRequest::EnergyAndFock)?;
            (Some(a.total_energy-e.total),Some(residual(p,a.fock.as_ref().unwrap(),calc.overlap()?)))
        };
        Ok(json!({"method":mode,"system":r["system"],"trial":trial,"energy_Ha":e.total,"converged":e.convergence.converged,
            "cycles":e.convergence.iterations,"total_s":total,"prepare_s":prep,"scf_s":scf,"model_load_s":load,
            "scalar_closure_Ha":closure,"commutator":gradient,"nao":calc.basis().nao(),"scf_solves":1,"auxiliary_scf_solves":0,"online_target_calls":0}))
    }
}
#[test]
#[ignore="diagnose decimal parsing against exact stored coefficient bits"]
fn tensor_parameter_decimal_roundtrip() {
    let cases:Vec<(String,u64)>=serde_json::from_slice(&std::fs::read(data::root().join("parameter-decimals.json")).unwrap()).unwrap();
    let mut different=0;let mut max_ulp=0;let mut example=None;
    for (token,bits) in &cases {
        let standard=token.parse::<f64>().unwrap();assert_eq!(standard.to_bits(),*bits);
        let parsed: f64=serde_json::from_str(token).unwrap();
        if parsed.to_bits()!=*bits {
            different+=1;max_ulp=max_ulp.max(parsed.to_bits().abs_diff(*bits));
            if example.is_none(){example=Some(json!({"token":token,"reference_bits":bits,"json_bits":parsed.to_bits()}));}
        }
    }
    println!("TENSOR_DECIMAL_DIAGNOSTIC {}",json!({"checked":cases.len(),"default_json_bit_differences":different,"maximum_ulp":max_ulp,"example":example}));
    assert!(cases.len()>=512);
}
#[test]
#[ignore="full one-SCF physical tensor accuracy and paired cost experiment"]
fn native_tensor_panel() {
    let source=std::env::var_os("REV_TENSOR_GEOMETRIES").map(std::path::PathBuf::from)
        .unwrap_or_else(||data::root().parent().unwrap().join("revgxtb-native-20261014/geometries.json"));
    let cases:Value=serde_json::from_slice(&std::fs::read(source).unwrap()).unwrap();
    let select=std::env::var("REV_TENSOR_CASES").unwrap_or_default();let names:Vec<_>=select.split(',').collect();
    let trials=std::env::var("REV_TENSOR_TRIALS").ok().map(|v|v.parse::<usize>().unwrap()).unwrap_or(1);
    assert!((1..=12).contains(&trials));let mut rows=Vec::new();let mut errors=0;
    let id=std::env::var("REV_TENSOR_RUN").unwrap_or("initial".into());assert!(id.chars().all(|c|c.is_ascii_alphanumeric() || c=='-'));
    assert!(!data::root().join(format!("panel-{id}.json")).exists(),"preserve an existing run; choose a new run id");
    for trial in 0..trials {
        for r in cases["rows"].as_array().unwrap() {
            if !select.is_empty() && !names.contains(&r["system"].as_str().unwrap()){continue;}
            let mut modes=if std::env::var_os("REV_TENSOR_ANGULAR").is_some() {
                vec!["gxtb","tensor","tensor_product","tensor_angular","tensor_angular_product"]
            }else{vec!["gxtb","tensor","tensor_product"]};
            if trial%2!=0 {modes.reverse();}
            for mode in modes {
                let result=match run(r,mode,trial) {
                    Ok(v)=>v,Err(e)=>json!({"system":r["system"],"method":mode,"trial":trial,"converged":false,"error":e.to_string()})
                };
                if result["converged"]!=true {errors+=1;}
                println!("NATIVE_TENSOR_CASE {}",result);rows.push(result);
                std::fs::write(data::root().join(format!("panel-{id}.json")),serde_json::to_vec_pretty(&json!({
                    "rows":rows,"trials":trials,"one_native_scf":true,"molecular_reference_fitted":false,
                    "online_target_calls":0,"model_format":if std::env::var_os("REV_TENSOR_BINARY").is_some(){"validated_binary"}else{"json"},
                    "accuracy_passed":false,"admitted_voltage_V":null})).unwrap()).unwrap();
            }
        }
    }
    assert!(!rows.is_empty());assert_eq!(errors,0,"SCF errors retained in panel output");
}

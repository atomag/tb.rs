//! Fresh-session paired full-SCF timings. Geometry preparation and cold table
//! loading are recorded explicitly; saved densities and target energies are absent.
use mctc::io::{Element,Structure};
use nalgebra::Point3;
use ndarray::Array2;
use serde_json::{Value,json};
use std::sync::Arc;
use std::time::Instant;
use tb::multicharge::EeqbcFragmentSpec;
use tb::xtb::{Gxtb,ScfOptions};
use tb::xtb::gxtb::CpuDensityRequest;
use tb::xtb::revgxtb::{NativeProductModel,ProductTable};
fn root()->std::path::PathBuf {std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/revgxtb-native-20261014")}
fn options()->ScfOptions {ScfOptions{energy_threshold:1e-11,density_threshold:1e-10,max_iterations:250,..Default::default()}}
fn structure(row:&Value)->Structure {
    let elements=row["atomic_numbers"].as_array().unwrap().iter().map(|z|match z.as_u64().unwrap(){1=>Element::H,3=>Element::Lithium,6=>Element::C,8=>Element::O,_=>panic!("unsupported fixture")}).collect();
    let positions=row["positions_Bohr"].as_array().unwrap().iter().map(|r|Point3::new(r[0].as_f64().unwrap(),r[1].as_f64().unwrap(),r[2].as_f64().unwrap())).collect();
    let mut s=Structure::new(elements,positions).unwrap();s.total_charge=row["charge"].as_f64().unwrap();s.num_unpaired=row["unpaired"].as_u64().unwrap() as usize;s
}
fn fragment(s:&Structure)->EeqbcFragmentSpec {
    let mut labels=vec![0;s.natoms];let charges=if s.natoms==13 {labels[12]=1;vec![0.,0.]}else{vec![s.total_charge]};
    EeqbcFragmentSpec::new(labels,charges).unwrap()
}
fn commutator(p:&[Array2<f64>],f:&[Array2<f64>],s:&Array2<f64>)->f64 {
    p.iter().zip(f).map(|(p,f)|{
        let c=f.dot(p).dot(s)-s.dot(p).dot(f);c.iter().map(|x|x*x).sum::<f64>()
    }).sum::<f64>().sqrt()
}
fn run(row:&Value,native:bool,trial:usize)->Value {
    let started=Instant::now();let s=structure(row);let spec=fragment(&s);let opts=options();
    let valence=s.elements.iter().map(|e|match e.atomic_number(){1|3=>1,6=>4,8=>6,_=>unreachable!()}).sum::<usize>() as f64-s.total_charge;
    let vacuum=valence==0.;
    if native {
        let load=Instant::now();let bytes=std::fs::read(root().join("product-operators.bin")).unwrap();
        let table=Arc::new(ProductTable::from_vec(bytes).unwrap());let load_s=load.elapsed().as_secs_f64();
        let model=NativeProductModel::new(table).with_fragment(spec);let prep=Instant::now();
        let mut calc=model.prepare(s).unwrap();let prep_s=prep.elapsed().as_secs_f64();
        let scf=Instant::now();let e=calc.energy(&opts).unwrap();let scf_s=scf.elapsed().as_secs_f64();
        let total_s=started.elapsed().as_secs_f64();
        let state=calc.state().unwrap().unwrap();
        let (closure,residual)=if vacuum {
            assert!(state.density.iter().all(|d|d.iter().all(|v|*v==0.)));(None,None)
        }else{
            let audit=calc.evaluate_density(&state.density,&opts,CpuDensityRequest::EnergyAndFock).unwrap();
            (Some(audit.total_energy-e.total),Some(commutator(&state.density,audit.fock.as_ref().unwrap(),calc.overlap().unwrap())))
        };
        json!({"system":row["system"],"method":model.name(),"trial":trial,"energy_Ha":e.total,
            "converged":e.convergence.converged,"cycles":e.convergence.iterations,"nao":calc.basis().nao(),
            "total_including_table_s":total_s,"table_read_decode_s":load_s,"prepare_s":prep_s,"scf_s":scf_s,
            "geometry_and_scf_s":prep_s+scf_s,"scalar_closure_Ha":closure,
            "zero_valence_atomic_branch":vacuum,"ao_commutator_norm":residual})
    } else {
        let model=Gxtb::default().with_eeqbc_fragment(spec);let prep=Instant::now();let mut calc=model.prepare(s).unwrap();
        let prep_s=prep.elapsed().as_secs_f64();let scf=Instant::now();let e=calc.energy(&opts).unwrap();let scf_s=scf.elapsed().as_secs_f64();
        let total_s=started.elapsed().as_secs_f64();let state=calc.state().unwrap().unwrap();
        let (closure,residual)=if vacuum {
            assert!(state.density.iter().all(|d|d.iter().all(|v|*v==0.)));(None,None)
        }else{
            let audit=calc.evaluate_cpu_density(&state.density,&opts,CpuDensityRequest::EnergyAndFock).unwrap();
            (Some(audit.total_energy-e.total),Some(commutator(&state.density,audit.fock.as_ref().unwrap(),calc.overlap().unwrap())))
        };
        json!({"system":row["system"],"method":"gxtb","trial":trial,"energy_Ha":e.total,
            "converged":e.convergence.converged,"cycles":e.convergence.iterations,"nao":calc.basis().nao(),
            "total_including_table_s":total_s,"table_read_decode_s":0.,"prepare_s":prep_s,"scf_s":scf_s,
            "geometry_and_scf_s":prep_s+scf_s,"scalar_closure_Ha":closure,
            "zero_valence_atomic_branch":vacuum,"ao_commutator_norm":residual})
    }
}
#[test]
#[ignore="explicit full-SCF native accuracy/cost panel"]
fn paired_native_panel() {
    let cases:Value=serde_json::from_slice(&std::fs::read(root().join("geometries.json")).unwrap()).unwrap();
    let trials=std::env::var("REV_NATIVE_TRIALS").ok().map(|v|v.parse::<usize>().unwrap()).unwrap_or(6);
    assert!((1..=20).contains(&trials));let mut rows=Vec::new();let mut failures=0;
    for trial in 0..trials {
        for row in cases["rows"].as_array().unwrap() {
            for native in if trial%2==0 {[false,true]}else{[true,false]} {
                let result=run(row,native,trial);
                if result["converged"]!=true || result["scalar_closure_Ha"].as_f64().is_some_and(|v|v.abs()>1e-8) {failures+=1;}
                println!("REV_NATIVE_CASE {}",result);rows.push(result);
            }
        }
    }
    let report=json!({"method":"revgxtb-native-product-r2","rows":rows,"trials":trials,
        "saved_density_used":false,"online_target_calls":0,"table_load_included":true,"target_energy_used_in_fit":false,
        "accuracy_acceptance":"separate target comparison required","admitted_voltage_V":null});
    std::fs::write(root().join("native-paired.json"),serde_json::to_string_pretty(&report).unwrap()+"\n").unwrap();
    assert_eq!(failures,0,"unconverged or inconsistent native SCF endpoints");
}

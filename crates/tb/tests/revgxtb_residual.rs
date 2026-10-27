//! Matched residual chain rules, nonlinear derivatives and real operator replay.
use tb::xtb::revgxtb::{DensityPullback, MatchedEnergyFock, complete_residual_into};

fn nonlinear(p:&[f64])->(f64,Vec<f64>) {
    (p.iter().map(|x|0.3*x*x+0.07*x.powi(4)).sum(),
     p.iter().map(|x|0.6*x+0.28*x.powi(3)).collect())
}
#[test]
fn pullback_adjoint_matches_nonlinear_energy_derivative() {
    let m=3;let n=7;
    let c:Vec<_>=(0..m*n).map(|i|0.2*((i+1)as f64).sin()).collect();
    let map=DensityPullback::new(m,n,c).unwrap();let mut work=vec![0.;map.workspace_len()];
    let d:Vec<_>=(0..n*n).map(|k|0.2*((k/n+k%n+2)as f64).cos()).collect();
    let direction:Vec<_>=(0..n*n).map(|k|0.1*((k/n+k%n+3)as f64).sin()).collect();
    let mut p=vec![0.;m*m];map.density_into(&d,&mut work,&mut p).unwrap();
    let (_,f)=nonlinear(&p);let mut parent=vec![0.;n*n];map.fock_into(&f,&mut work,&mut parent).unwrap();
    let analytic:f64=parent.iter().zip(&direction).map(|(a,b)|a*b).sum();
    assert!(analytic.abs()>1e-7);
    for h in [1e-3,5e-4] {
        let plus:Vec<_>=d.iter().zip(&direction).map(|(a,b)|a+h*b).collect();
        let minus:Vec<_>=d.iter().zip(&direction).map(|(a,b)|a-h*b).collect();
        let mut pp=p.clone();let mut pm=p.clone();
        map.density_into(&plus,&mut work,&mut pp).unwrap();map.density_into(&minus,&mut work,&mut pm).unwrap();
        let fd=(nonlinear(&pp).0-nonlinear(&pm).0)/(2.*h);
        assert!((analytic-fd).abs()<2e-11);
    }
    let mut mapped_direction=vec![0.;m*m];map.density_into(&direction,&mut work,&mut mapped_direction).unwrap();
    let dual:f64=f.iter().zip(&mapped_direction).map(|(a,b)|a*b).sum();
    assert!((analytic-dual).abs()<1e-14);
}
#[test]
fn residual_requires_identical_point_and_retains_all_components() {
    let t=[0.2,-0.7,0.5,1.1];let b=[0.8,0.1,-0.3,0.9];let mut out=[0.;4];
    let target=MatchedEnergyFock{point_id:[7;32],energy_hartree:-12.3,fock:&t};
    let base=MatchedEnergyFock{point_id:[7;32],energy_hartree:-12.1,fock:&b};
    let de=complete_residual_into(target,base,&mut out).unwrap();
    assert!((base.energy_hartree+de-target.energy_hartree).abs()<1e-14);
    for i in 0..4 {assert!((b[i]+out[i]-t[i]).abs()<1e-14);}
    assert!(complete_residual_into(target,MatchedEnergyFock{point_id:[8;32],..base},&mut out).is_err());
    assert!(complete_residual_into(target,MatchedEnergyFock{energy_hartree:f64::NAN,..base},&mut out).is_err());
    let zero=complete_residual_into(base,base,&mut out).unwrap();assert_eq!(zero,0.);assert_eq!(out,[0.;4]);
}
#[test]
fn invalid_maps_and_nonfinite_probes_return_errors() {
    assert!(DensityPullback::new(0,3,vec![]).is_err());
    assert!(DensityPullback::new(3,2,vec![0.;6]).is_err());
    assert!(DensityPullback::new(1,2,vec![f64::INFINITY,0.]).is_err());
    let map=DensityPullback::new(1,2,vec![0.2,0.9]).unwrap();let mut work=[0.;2];let mut out=[0.];
    assert!(map.density_into(&[0.;3],&mut work,&mut out).is_err());
    assert!(map.density_into(&[f64::NAN;4],&mut work,&mut out).is_err());
    assert!(map.fock_into(&[0.],&mut work,&mut [0.;3]).is_err());
}

#[test]
#[ignore="independent parent/native energy and Fock data replay"]
fn actual_matched_residual_replay() {
    let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/revgxtb-r3-20261014");
    let data:serde_json::Value=serde_json::from_slice(&std::fs::read(root.join("residual-fixtures.json")).unwrap()).unwrap();
    let flatten=|v:&serde_json::Value|->Vec<f64>{v.as_array().unwrap().iter().map(|x|x.as_f64().unwrap()).collect()};
    let mut maximum=0.0_f64;let mut count=0;
    for row in data["rows"].as_array().unwrap() {
        let n=row["parent"].as_u64().unwrap() as usize;let m=row["native"].as_u64().unwrap() as usize;
        let map=DensityPullback::new(m,n,flatten(&row["pullback"])).unwrap();
        let mut work=vec![0.;map.workspace_len()];let mut p=vec![0.;m*m];let mut fp=vec![0.;n*n];
        map.density_into(&flatten(&row["parent_density"]),&mut work,&mut p).unwrap();
        map.fock_into(&flatten(&row["native_fock"]),&mut work,&mut fp).unwrap();
        for (a,b) in p.iter().zip(flatten(&row["native_density"])) {maximum=maximum.max((a-b).abs());}
        let ft=flatten(&row["target_fock"]);let mut delta=vec![0.;ft.len()];
        let et=row["target_energy"].as_f64().unwrap();let eb=row["native_energy"].as_f64().unwrap();
        let de=complete_residual_into(MatchedEnergyFock{point_id:[1;32],energy_hartree:et,fock:&ft},
            MatchedEnergyFock{point_id:[1;32],energy_hartree:eb,fock:&fp},&mut delta).unwrap();
        maximum=maximum.max((de-row["residual_energy"].as_f64().unwrap()).abs());
        for (a,b) in delta.iter().zip(flatten(&row["residual_fock"])) {maximum=maximum.max((a-b).abs());}
        count+=1;
    }
    println!("MATCHED_RESIDUAL_REPLAY {}",serde_json::json!({"cases":count,"max_error":maximum}));
    assert!(count>=3);assert!(maximum<3e-10);
}

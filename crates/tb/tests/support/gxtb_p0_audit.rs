//! Opt-in P0 experiments: equal root-search policy and reusable fixed-state evidence.
use mctc::io::Structure;
use ndarray::Array2;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs::OpenOptions, io::Write, path::PathBuf};
use tb::{basis::BasisSet, electronic::ElectronicState};
use tb::xtb::gxtb::{CpuRealStabilityStatus, CpuRootSeed, GxtbCpuRootSearch};

/// Scope: preserved primitive translations and the requested real-orbital
/// search. This helper never certifies a global ground state or voltage.
pub fn reference_phase_qualified(preserved: bool, status: CpuRealStabilityStatus) -> bool {
    preserved && status == CpuRealStabilityStatus::NoNegativeModeResolved
}

#[test]
fn phase_admission_requires_positive_stability_evidence() {
    use CpuRealStabilityStatus::*;
    for status in [NotAssessed, Inconclusive, NegativeModeConfirmed] {
        assert!(!reference_phase_qualified(true,status),
            "missing stability evidence was admitted: {status:?}");
    }
    assert!(reference_phase_qualified(true,NoNegativeModeResolved));
    for status in [NotAssessed,Inconclusive,NegativeModeConfirmed,NoNegativeModeResolved] {
        assert!(!reference_phase_qualified(false,status));
    }
}

pub fn compete(search: &mut GxtbCpuRootSearch) -> Value {
    let before = search.certificate().and_then(|_| search.result().map(|r| r.total));
    let zero = search.try_candidate(CpuRootSeed::ZeroCharge, None, 250);
    let zero_report = match zero {
        Ok(r) => json!({"decision":format!("{:?}",r.decision),"candidate_Ha":r.candidate.as_ref().map(|v|v.total),"reason":r.reason,"work":format!("{:?}",r.work)}),
        Err(e) => json!({"error":e.to_string()}),
    };
    let thermal = search.try_thermal_candidate(0.001, 128, 250);
    let thermal_report = match thermal {
        Ok(r) => json!({"decision":format!("{:?}",r.decision),"warm_Ha":r.warm_result.as_ref().map(|v|v.total),"cooled_Ha":r.cooling_result.as_ref().map(|v|v.total),"reason":r.reason,"work":format!("{:?}",r.work),"selection":format!("{:?}",r.selection)}),
        Err(e) => json!({"error":e.to_string()}),
    };
    let after = search.certificate().and_then(|_| search.result().map(|r|r.total));
    if let (Some(a),Some(b)) = (before,after) { assert!(b<=a+1e-10,"root competition raised energy"); }
    json!({"before_Ha":before,"after_Ha":after,"change_Ha":before.zip(after).map(|(a,b)|b-a),
           "zero_charge":zero_report,"thermal":thermal_report,"global_minimum_proven":false})
}

/// A common host construction may enlarge the crystallographic input cell.
/// Qualifying translations of that enlarged host alone admits ordered phases.
/// Check all original primitive lattice generators on full AO densities.
pub fn primitive_phase(primitive:&Structure, actual:&Structure, basis:&BasisSet,
                       state:&ElectronicState, overlap:&Array2<f64>) -> Value {
    let l=actual.lattice.as_ref().unwrap().vectors;
    let inverse=l.try_inverse().unwrap();
    let primitive_lattice=primitive.lattice.as_ref().unwrap().vectors;
    let relation=primitive_lattice.try_inverse().unwrap()*l;
    assert!(relation.iter().all(|x|(*x-x.round()).abs()<1e-8),"incompatible primitive lattice");
    let nat=actual.natoms;let n=basis.nao;
    assert!(nat>0 && n>0 && matches!(state.nspin,1|2));
    assert_eq!(state.density.len(),state.nspin);
    let mut atom_aos=vec![Vec::new();nat];
    for i in 0..n {atom_aos[basis.sh2at[basis.ao2sh[i]]].push(i);}
    let mut rows=Vec::new();let mut max_density=0.0_f64;let mut max_overlap=0.0_f64;
    for axis in 0..3 {
        let translation=primitive_lattice.column(axis);
        let mut atom_map=Vec::with_capacity(nat);let mut seen=vec![false;nat];
        for i in 0..nat {
            let mut matches=Vec::new();
            for j in 0..nat {
                if actual.elements[i]!=actual.elements[j] {continue;}
                let mut f=inverse*(actual.positions[i]-actual.positions[j]+translation);
                f.apply(|x|*x-=x.round());
                if (l*f).norm()<1e-7 {matches.push(j);}
            }
            assert_eq!(matches.len(),1,"primitive translation must induce a unique atom permutation");
            let j=matches[0];assert!(!seen[j]);seen[j]=true;atom_map.push(j);
        }
        let mut map=vec![0;n];
        for i in 0..nat {
            let j=atom_map[i];assert_eq!(atom_aos[i].len(),atom_aos[j].len());
            for (&a,&b) in atom_aos[i].iter().zip(&atom_aos[j]) {map[a]=b;}
        }
        let difference=|a:&Array2<f64>| {
            assert_eq!(a.dim(),(n,n));
            assert!(a.iter().all(|x|x.is_finite()),"phase audit requires finite matrices");
            let mut error=0.0_f64;
            for i in 0..n {for j in 0..n {error=error.max((a[[map[i],map[j]]]-a[[i,j]]).abs());}}
            error
        };
        let se=difference(overlap);max_overlap=max_overlap.max(se);
        let pe:Vec<_>=state.density.iter().take(state.nspin).map(difference).collect();
        max_density=pe.iter().copied().fold(max_density,f64::max);
        rows.push(json!({"axis":axis,"overlap_error":se,"density_error_by_spin":pe}));
    }
    json!({"primitive_atoms":primitive.natoms,"common_host_is_not_phase_identity":true,
        "max_overlap_error":max_overlap,"max_density_error":max_density,"tolerance":1e-7,
        "preserved":max_overlap<=1e-7 && max_density<=1e-7,"directions":rows,
        "failed_meaning":"distinct translation-broken electronic branch; retain separately from primitive-phase voltage"})
}

#[test]
fn primitive_phase_gate_detects_hidden_charge_spin_and_bond_order() {
    use mctc::io::{Element,Lattice,PeriodicBoundary};
    use nalgebra::{Matrix3,Point3};
    let primitive=Structure::new(vec![Element::H],vec![Point3::origin()]).unwrap()
        .with_lattice(Lattice::new(Matrix3::identity()*8.0),PeriodicBoundary::Bulk);
    let mut actual=primitive.clone();actual.natoms=3;actual.elements=vec![Element::H;3];
    actual.positions=vec![Point3::origin(),Point3::new(8.0,0.0,0.0),Point3::new(16.0,0.0,0.0)];
    actual.lattice=Some(Lattice::new(Matrix3::from_diagonal(&nalgebra::Vector3::new(24.0,8.0,8.0))));
    let basis=BasisSet::new_gfn2(&actual).unwrap();assert_eq!(basis.nao,3);
    let overlap=Array2::eye(3);let mut state=ElectronicState::default();state.density=vec![Array2::eye(3)];
    assert_eq!(primitive_phase(&primitive,&actual,&basis,&state,&overlap)["preserved"],true);
    state.density[0][[0,0]]+=0.1;state.density[0][[1,1]]-=0.1;
    assert_eq!(primitive_phase(&primitive,&actual,&basis,&state,&overlap)["preserved"],false);
    assert_eq!(primitive_phase(&actual,&actual,&basis,&state,&overlap)["preserved"],true);
    state.density=vec![Array2::eye(3)];state.density[0][[0,1]]=0.1;state.density[0][[1,0]]=0.1;
    assert_eq!(primitive_phase(&primitive,&actual,&basis,&state,&overlap)["preserved"],false);
    state.nspin=2;let mut a=Array2::eye(3)*0.5;a[[0,0]]+=0.1;a[[1,1]]-=0.1;
    state.density=vec![a.clone(),Array2::eye(3)-a];
    assert_eq!(primitive_phase(&primitive,&actual,&basis,&state,&overlap)["preserved"],false);
}

#[allow(clippy::too_many_arguments)]
pub fn snapshot(path: &str, name: &str, mesh: [usize;3], s: &Structure, b: &BasisSet,
                state: &ElectronicState, overlap: &Array2<f64>, gamma: &Array2<f64>,
                bo: &Array2<f64>, energy: f64, mfx_energy: f64) -> Value {
    assert!(path.starts_with("benchmarks/gxtb-p0-20261010/") && !path.contains(".."));
    let root=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let target=root.join(path);
    std::fs::create_dir_all(target.parent().unwrap()).unwrap();
    let mut weights=Array2::<f64>::zeros(gamma.dim());
    for p in &state.density {
        let sp=overlap.dot(p); let sps=sp.dot(overlap);
        for i in 0..b.nao { for j in 0..b.nao {
            weights[[i,j]]-=state.nspin as f64/8.0*(p[[i,j]]*sps[[i,j]]+sp[[i,j]]*sp[[j,i]]);
        }}
    }
    let independent_mfx: f64=weights.iter().zip(gamma).map(|(a,b)|a*b).sum();
    assert!((independent_mfx-mfx_energy).abs()<1e-8,"MFX adjoint reconstruction mismatch");
    let gap: Vec<_>=(0..state.nspin).map(|spin| {
        let occ=state.logical_occupation(spin).unwrap();
        let homo=(0..occ.len()).filter(|&i|occ[i]>1e-8).map(|i|state.emo[spin][i]).fold(f64::NEG_INFINITY,f64::max);
        let lumo=(0..occ.len()).filter(|&i|occ[i]<=1e-8).map(|i|state.emo[spin][i]).fold(f64::INFINITY,f64::min);
        lumo-homo
    }).collect();
    let flatten=|a:&Array2<f64>|a.iter().copied().collect::<Vec<_>>();
    let document=json!({"schema":"gxtb-p0-snapshot-v1","phase":name,"mesh":mesh,"natom":s.natoms,
        "nao":b.nao,"nspin":state.nspin,"energy_Ha":energy,"mfx_Ha":mfx_energy,
        "mfx_weight_reconstruction_error_Ha":independent_mfx-mfx_energy,"frontier_gaps_Ha":gap,
        "scope":"qualified electronic root before independent finish/translation gate",
        "lattice_columns_bohr":(0..3).map(|i|s.lattice.as_ref().unwrap().vectors.column(i).iter().copied().collect::<Vec<_>>()).collect::<Vec<_>>(),
        "positions_bohr":s.positions.iter().map(|r|r.iter().copied().collect::<Vec<_>>()).collect::<Vec<_>>(),
        "ao_atom":(0..b.nao).map(|i|b.sh2at[b.ao2sh[i]]).collect::<Vec<_>>(),"ao_shell":b.ao2sh,
        "overlap":flatten(overlap),"gamma":flatten(gamma),"bo":flatten(bo),"mfx_weights":flatten(&weights),
        "density":state.density.iter().map(flatten).collect::<Vec<_>>(),"coeff":state.coeff.iter().map(flatten).collect::<Vec<_>>(),
        "emo":state.emo.iter().map(|a|a.to_vec()).collect::<Vec<_>>(),
        "occupation":(0..state.nspin).map(|i|state.logical_occupation(i).unwrap().to_vec()).collect::<Vec<_>>()});
    let bytes=serde_json::to_vec(&document).unwrap();
    let hash=format!("{:x}",Sha256::digest(&bytes));
    let mut file=OpenOptions::new().write(true).create_new(true).open(&target).unwrap();
    file.write_all(&bytes).unwrap();
    json!({"path":path,"sha256":hash,"bytes":bytes.len(),"frontier_gaps_Ha":gap,"mfx_weight_reconstruction_error_Ha":independent_mfx-mfx_energy})
}

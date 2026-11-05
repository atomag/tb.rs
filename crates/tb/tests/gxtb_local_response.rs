//! Atomic angular-response calibration and subsequent low-rank response gates.
//! No binding energy or battery voltage is used to define a coefficient.
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;
use serde_json::json;
use tb::xtb::{Gxtb, ScfOptions};
use tb::xtb::gxtb::CpuDensityRequest;
#[path="support/gxtb_finite_density.rs"]
mod finite_density;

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

fn scalar_table(xc: &str) -> tb::xtb::gxtb::LocalResponseTable {
    use tb::xtb::gxtb::LocalResponseTable;
    let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/gxtb-kernel-completion-20261013/scalar-tables.json");
    let data:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut entries=vec![(1,[0.0;3])];
    for row in data["rows"].as_array().unwrap() {
        let z=match row["element"].as_str().unwrap(){"Li"=>3,"C"=>6,"N"=>7,"O"=>8,_=>panic!("unexpected atomic entry")};
        let ch=&row["teachers"][xc]["channels"];
        entries.push((z,[ch["hybrid_charge"]["residual_Ha"].as_f64().unwrap(),
            ch["hybrid_spin"]["residual_Ha"].as_f64().unwrap(),row["reference_h"].as_f64().unwrap()]));
    }
    let table=match xc {"wb97x"=>LocalResponseTable::atomic_wb97x_2026(),
        "wb97m_v"=>LocalResponseTable::atomic_wb97mv_2026(),_=>panic!("unknown scalar teacher")};
    let table=table.with_hybrid_channels(entries).unwrap();
    if std::env::var("GXTB_LOCAL_LINEAR_PANEL").is_ok_and(|v|v=="1") {
        let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmarks/gxtb-kernel-completion-20261013/linear-tables.json");
        let data:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let mut slopes=vec![(1,0.0)];
        for r in data["rows"].as_array().unwrap() {
            let z=match r["element"].as_str().unwrap(){"Li"=>3,"C"=>6,"N"=>7,"O"=>8,_=>panic!("unexpected slope element")};
            slopes.push((z,r["teachers"][xc]["residual_slope_Ha"].as_f64().unwrap()));
        }
        table.with_hybrid_linear_terms(slopes).unwrap()
    } else {table}
}

fn options() -> ScfOptions {
    ScfOptions { energy_threshold: 1e-11, density_threshold: 1e-10,
        max_iterations: 250, ..ScfOptions::default() }
}

#[test]
fn local_response_complete_fock_and_geometry_match() {
    use tb::xtb::{StateReuse};
    let mut max_force=0.0_f64;let mut max_fock=0.0_f64;let mut max_curvature=0.0_f64;
    for charge in [0.0,1.0] {
        let mut structure=Structure::new(vec![Element::Lithium,Element::H],vec![Point3::origin(),Point3::new(0.3,0.2,3.2)]).unwrap();
        structure.total_charge=charge;structure.num_unpaired=usize::from(charge==1.0);
        let method=Gxtb::default().with_local_response(synthetic_table());
        let mut calc=method.clone().prepare(structure.clone()).unwrap();
        let result=calc.gradient(&options()).unwrap();assert!(result.energy.convergence.converged);
        let state=calc.state().unwrap().unwrap();
        let center=calc.evaluate_cpu_density(&state.density,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
        assert!((center.total_energy-result.energy.total).abs()<1e-9);
        let n=calc.basis().nao();let d=Array2::from_shape_fn((n,n),|(i,j)|0.02*((i+j+1)as f64).sin());
        let ds:Vec<_>=(0..state.nspin).map(|sp|&d*(if sp==0 {1.0}else{-0.7})).collect();
        for h in [2e-4,1e-4] {
            let plus:Vec<_>=state.density.iter().zip(&ds).map(|(p,d)|p+&(d*h)).collect();
            let minus:Vec<_>=state.density.iter().zip(&ds).map(|(p,d)|p-&(d*h)).collect();
            let ep=calc.evaluate_cpu_density(&plus,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
            let em=calc.evaluate_cpu_density(&minus,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
            let ana:f64=center.fock.as_ref().unwrap().iter().zip(&ds).map(|(f,d)|f.iter().zip(d).map(|(a,b)|a*b).sum::<f64>()).sum();
            let err=((ep.total_energy-em.total_energy)/(2.0*h)-ana).abs();max_fock=max_fock.max(err);assert!(err<2e-6,"density derivative {err:e}");
            let ha:f64=ep.fock.as_ref().unwrap().iter().zip(em.fock.as_ref().unwrap()).zip(&ds).map(|((fp,fm),d)|fp.iter().zip(fm).zip(d).map(|((a,b),d)|(a-b)*d/(2.0*h)).sum::<f64>()).sum();
            let he=(ep.total_energy+em.total_energy-2.0*center.total_energy)/(h*h);
            max_curvature=max_curvature.max((he-ha).abs());assert!((he-ha).abs()<2e-4);
        }
        let h=1e-4;let mut plus=structure.clone();plus.positions[1].z+=h;
        calc.replace_structure(plus.clone(),StateReuse::Reset).unwrap();
        let ep=calc.energy(&options()).unwrap();let mut minus=structure;minus.positions[1].z-=h;
        calc.replace_structure(minus,StateReuse::Preserve).unwrap();let em=calc.energy(&options()).unwrap();
        let fresh=method.prepare(plus).unwrap().energy(&options()).unwrap();assert!((ep.total-fresh.total).abs()<1e-9);
        let err=((ep.total-em.total)/(2.0*h)-result.gradient[[1,2]]).abs();max_force=max_force.max(err);assert!(err<2e-6,"force q={charge}: {err:e}");
    }
    println!("LOCAL_RESPONSE_GATE {}",json!({"gate":"complete_energy_fock_gradient","force_error":max_force,"fock_error":max_fock,"curvature_error":max_curvature}));
}

#[test]
fn local_response_periodic_force_matches_energy() {
    use mctc::io::{Lattice,PeriodicBoundary};
    use nalgebra::{Matrix3,Vector3};
    let structure=Structure::new(vec![Element::Lithium,Element::H],vec![Point3::origin(),Point3::new(0.2,0.1,3.2)]).unwrap()
        .with_lattice(Lattice::new(Matrix3::from_diagonal(&Vector3::new(10.0,11.0,12.0))),PeriodicBoundary::Bulk);
    let method=Gxtb::default().with_gamma_exchange_truncation(2.5, 4.5).unwrap().with_local_response(synthetic_table());
    let result=method.clone().prepare(structure.clone()).unwrap().gradient(&options()).unwrap();
    let h=1e-4;let mut plus=structure.clone();plus.positions[1].z+=h;let mut minus=structure;minus.positions[1].z-=h;
    let ep=method.clone().prepare(plus).unwrap().energy(&options()).unwrap();let em=method.prepare(minus).unwrap().energy(&options()).unwrap();
    let err=((ep.total-em.total)/(2.0*h)-result.gradient[[1,2]]).abs();
    println!("LOCAL_RESPONSE_GATE {}",json!({"gate":"periodic_force","error_Ha_per_Bohr":err}));
    assert!(err<2e-6,"periodic response force mismatch {err:e}");
}

#[test]
fn zero_local_response_preserves_default_bits() {
    let s=Structure::new(vec![Element::Lithium,Element::H],vec![Point3::origin(),Point3::new(0.0,0.0,3.2)]).unwrap();
    let a=Gxtb::default().prepare(s.clone()).unwrap().energy(&options()).unwrap();
    let zeros=tb::xtb::gxtb::LocalResponseTable::new(vec![(1,[0.0;4]),(3,[0.0;4])]).unwrap();
    let b=Gxtb::default().with_local_response(zeros).prepare(s).unwrap().energy(&options()).unwrap();
    assert_eq!(a.total.to_bits(),b.total.to_bits());assert_eq!(a.convergence.iterations,b.convergence.iterations);
}

#[test]
#[ignore = "independent Li ionization anchor; no coefficient adjustment"]
fn local_response_atomic_ionization_anchor() {
    use tb::xtb::gxtb::LocalResponseTable;
    let modes=if std::env::var("GXTB_PAIRED_TRANSVERSE_PANEL").is_ok_and(|v|v=="1") {
        vec![("baseline",None),("transverse",Some(LocalResponseTable::transverse_product_2026())),
            ("paired_transverse",Some(LocalResponseTable::transverse_coulomb_exchange_2026()))]
    } else if std::env::var("GXTB_FINITE_DENSITY_PANEL").is_ok_and(|v|v=="1") {
        vec![("baseline",None),("finite_protected",Some(finite_density::table("protected"))),
            ("finite_teacher",Some(finite_density::table("teacher")))]
    } else {vec![("baseline",None),("angular_x",Some(LocalResponseTable::atomic_wb97x_2026())),
        ("scalar_x",Some(scalar_table("wb97x"))),("scalar_mv",Some(scalar_table("wb97m_v")))]};
    for (name,table) in modes {
        let mut energies=Vec::new();
        for charge in [0.0,1.0] {
            let mut s=Structure::new(vec![Element::Lithium],vec![Point3::origin()]).unwrap();
            s.total_charge=charge;s.num_unpaired=usize::from(charge==0.0);
            let mut method=Gxtb::default();if let Some(table)=&table {method=method.with_local_response(table.clone());}
            let mut calc=method.prepare(s).unwrap();let energy=calc.energy(&options()).unwrap();
            assert!(energy.convergence.converged&&energy.total.is_finite());
            let state=calc.state().unwrap().unwrap();assert!((state.nocc-(1.0-charge)).abs()<1e-8);
            energies.push(energy.total);
        }
        println!("LOCAL_RESPONSE_ANCHOR {}",json!({"mode":name,"Li_Ha":energies[0],"Li_plus_Ha":energies[1],
            "ionization_eV":(energies[1]-energies[0])*27.211386245988,"fitted_to_ionization":false}));
    }
}

#[test]
#[ignore = "independent host electron-removal response; excluded from battery fitting"]
fn molecular_vertical_ionization_response_audit() {
    use tb::multicharge::EeqbcFragmentSpec;
    use tb::xtb::gxtb::LocalResponseTable;
    let cases=[("benzene",benzene_li(None)),("methane",methane(false)),("water",water(false))];
    for (mode,table) in [("baseline",None),("paired_transverse",Some(LocalResponseTable::transverse_coulomb_exchange_2026()))] {
        for (name,structure) in &cases {
            let mut energies=[0.0;2];
            for charge in 0..=1 {
                let mut s=structure.clone();s.total_charge=charge as f64;s.num_unpaired=charge;
                let spec=EeqbcFragmentSpec::new(vec![0;s.natoms],vec![charge as f64]).unwrap();
                let mut method=Gxtb::default().with_eeqbc_fragment(spec);
                if let Some(t)=&table {method=method.with_local_response(t.clone());}
                let mut calc=method.prepare(s).unwrap();let result=calc.energy(&options()).unwrap();
                assert!(result.convergence.converged&&result.total.is_finite());
                let state=calc.state().unwrap().unwrap();
                assert!((state.qat[0].iter().sum::<f64>()-charge as f64).abs()<1e-7);
                energies[charge]=result.total;
            }
            println!("HOST_IONIZATION {}",json!({"mode":mode,"system":name,
                "neutral_Ha":energies[0],"cation_Ha":energies[1],
                "vertical_IP_eV":(energies[1]-energies[0])*27.211386245988,
                "fixed_geometry":true,"fitted_to_battery":false}));
        }
    }
}

fn benzene_li(height: Option<f64>) -> Structure {
    let mut elements=Vec::new();let mut positions=Vec::new();let bohr=1.0/0.529177210544;
    for (e,r) in [(Element::C,1.40),(Element::H,2.49)] {for i in 0..6 {
        let a=std::f64::consts::PI*(i as f64/3.0+1.0/6.0);
        elements.push(e);positions.push(Point3::new(r*a.cos()*bohr,r*a.sin()*bohr,0.0));
    }}
    if let Some(h)=height {elements.push(Element::Lithium);positions.push(Point3::new(0.0,0.0,h*bohr));}
    let mut s=Structure::new(elements,positions).unwrap();s.num_unpaired=usize::from(height.is_some());s
}
fn methane(stretched: bool) -> Structure {
    let x=1.09/3.0_f64.sqrt()/0.529177210544;let mut elements=vec![Element::C];let mut positions=vec![Point3::origin()];
    for (i,[a,b,c]) in [[1.0,1.0,1.0],[1.0,-1.0,-1.0],[-1.0,1.0,-1.0],[-1.0,-1.0,1.0]].into_iter().enumerate() {
        let f=if stretched&&i==0 {1.19/1.09}else{1.0};elements.push(Element::H);positions.push(Point3::new(a*x*f,b*x*f,c*x*f));
    }
    Structure::new(elements,positions).unwrap()
}
fn water(stretched: bool) -> Structure {
    let b=1.0/0.529177210544;let f=if stretched {1.10}else{1.0};
    Structure::new(vec![Element::O,Element::H,Element::H],vec![Point3::origin(),Point3::new(0.757*b*f,0.0,0.587*b*f),Point3::new(-0.757*b,0.0,0.587*b)]).unwrap()
}

#[test]
#[ignore = "held-out full-SCF response-model accuracy panel"]
fn local_response_molecular_panel() {
    use tb::multicharge::EeqbcFragmentSpec;
    use tb::xtb::gxtb::LocalResponseTable;
    let mut li=Structure::new(vec![Element::Lithium],vec![Point3::origin()]).unwrap();li.num_unpaired=1;
    let cases=vec![("Li",li),("benzene",benzene_li(None)),("Li_benzene_2p2",benzene_li(Some(2.2))),
        ("Li_benzene_2p8",benzene_li(Some(2.8))),("Li_benzene_3p6",benzene_li(Some(3.6))),
        ("Li_benzene_640",benzene_li(Some(640.0))), ("methane",methane(false)),("methane_stretch",methane(true)),
        ("water",water(false)),("water_stretch",water(true))];
    let modes=if std::env::var("GXTB_FINITE_DENSITY_PANEL").is_ok_and(|v|v=="1") {
        vec![("baseline",None),("finite_protected",Some(finite_density::table("protected"))),
            ("finite_teacher",Some(finite_density::table("teacher")))]
    } else if std::env::var("GXTB_PAIRED_TRANSVERSE_PANEL").is_ok_and(|v|v=="1") {
        vec![("baseline",None),("transverse",Some(LocalResponseTable::transverse_product_2026())),
            ("paired_transverse",Some(LocalResponseTable::transverse_coulomb_exchange_2026()))]
    } else if std::env::var("GXTB_TRANSVERSE_PANEL").is_ok_and(|v|v=="1") {
        vec![("baseline",None),("transverse",Some(LocalResponseTable::transverse_product_2026()))]
    } else if std::env::var("GXTB_LOCAL_SCALAR_PANEL").is_ok_and(|v|v=="1") {
        vec![("baseline",None),("wb97x_scalar",Some(scalar_table("wb97x"))),
            ("wb97mv_scalar",Some(scalar_table("wb97m_v")))]
    } else {vec![("baseline",None),("wb97x",Some(LocalResponseTable::atomic_wb97x_2026())),
        ("wb97mv",Some(LocalResponseTable::atomic_wb97mv_2026()))]};
    for (mode,table) in modes {
        for (name,structure) in &cases {
            let mut labels=vec![0;structure.natoms];let charges=if structure.natoms==13 {labels[12]=1;vec![0.0,0.0]}else{vec![0.0]};
            let spec=EeqbcFragmentSpec::new(labels,charges).unwrap();
            let mut method=Gxtb::default().with_eeqbc_fragment(spec);if let Some(table)=&table {method=method.with_local_response(table.clone());}
            let t=std::time::Instant::now();let mut calc=method.prepare(structure.clone()).unwrap();
            match calc.energy(&options()) {
                Ok(e)=>{
                    assert!(e.convergence.converged&&e.total.is_finite());let state=calc.state().unwrap().unwrap();
                    let scalar=calc.evaluate_cpu_density(&state.density,&options(),CpuDensityRequest::Energy).unwrap();
                    assert!((scalar.total_energy-e.total).abs()<1e-8,"scalar/SCF mismatch {mode} {name}");
                    let mut min_local=1.0_f64;let mut max_local=0.0_f64;
                    let s=calc.overlap().unwrap();let b=calc.basis();
                    for p in &state.density {
                        let d=(p.dot(s)+s.dot(p))*if state.nspin==1 {0.25}else{0.5};
                        for atom in 0..structure.natoms {
                            let ids:Vec<_>=(0..b.nao()).filter(|&i|b.sh2at[b.ao2sh[i]]==atom).collect();
                            let block=nalgebra::DMatrix::from_fn(ids.len(),ids.len(),|i,j|d[[ids[i],ids[j]]]);
                            for v in block.symmetric_eigen().eigenvalues.iter() {min_local=min_local.min(*v);max_local=max_local.max(*v);}
                        }
                    }
                    println!("LOCAL_RESPONSE_MOLECULE {}",json!({"mode":mode,"system":name,"energy_Ha":e.total,
                        "local_spin_density_eigenvalue_min":min_local,"local_spin_density_eigenvalue_max":max_local,
                        "cycles":e.convergence.iterations,"converged":true,"nao":calc.basis().nao(),
                        "Li_charge":if name.starts_with("Li") {Some(state.qat[0][structure.natoms-1])}else{None},
                        "seconds":t.elapsed().as_secs_f64(),"scalar_closure_Ha":scalar.total_energy-e.total}));
                }
                Err(error)=>{println!("LOCAL_RESPONSE_MOLECULE {}",json!({"mode":mode,"system":name,"converged":false,"error":error.to_string()}));panic!("SCF failed {mode} {name}: {error}");}
            }
        }
    }
}

#[test]
#[ignore = "transverse periodic image/geometry nuclear gradient versus full SCF finite difference"]
fn transverse_two_center_periodic_force_gate() {
    use mctc::io::{Lattice,PeriodicBoundary};
    use nalgebra::{Matrix3,Vector3};
    let structure=Structure::new(vec![Element::Lithium,Element::H],
        vec![Point3::origin(),Point3::new(0.3,0.2,3.2)]).unwrap()
        .with_lattice(Lattice::new(Matrix3::from_diagonal(&Vector3::new(10.0,11.0,12.0))),
            PeriodicBoundary::Bulk);
    let method=Gxtb::default()
        .with_local_response(tb::xtb::gxtb::LocalResponseTable::transverse_product_2026());
    let result=method.clone().prepare(structure.clone()).unwrap().gradient(&options()).unwrap();
    assert!(result.energy.convergence.converged);
    let h=1e-4;
    let mut plus=structure.clone();plus.positions[1].z+=h;
    let mut minus=structure;minus.positions[1].z-=h;
    let ep=method.clone().prepare(plus).unwrap().energy(&options()).unwrap();
    let em=method.prepare(minus).unwrap().energy(&options()).unwrap();
    let fd=(ep.total-em.total)/(2.0*h);
    let diff=(fd-result.gradient[[1,2]]).abs();
    println!("TRANSVERSE_PBC_FORCE {}",json!({"fd_Ha_per_Bohr":fd,
        "analytic_Ha_per_Bohr":result.gradient[[1,2]],"abs_error_Ha_per_Bohr":diff}));
    assert!(diff<3e-6,"periodic transverse gradient mismatch {diff:e}");
}

#[test]
#[ignore = "independent full-SCF and fixed-density two-center transverse exchange numerical gates"]
fn transverse_two_center_numerical_gate() {
    use tb::xtb::gxtb::LocalResponseTable;
    use tb::multicharge::EeqbcFragmentSpec;
    let structure=benzene_li(Some(2.8));
    let mut fragments=vec![0;12];fragments.push(1);
    let spec=EeqbcFragmentSpec::new(fragments,vec![0.0,0.0]).unwrap();
    let original=Gxtb::default().with_eeqbc_fragment(spec.clone());
    let improved=original.clone().with_local_response(LocalResponseTable::transverse_product_2026());
    let mut reference=original.prepare(structure.clone()).unwrap();
    let old=reference.energy(&options()).unwrap();assert!(old.convergence.converged);
    let state=reference.state().unwrap().unwrap().clone();
    let old_eval=reference.evaluate_cpu_density(&state.density,&options(),CpuDensityRequest::Energy).unwrap();
    let mut calculation=improved.clone().prepare(structure.clone()).unwrap();
    let eval=calculation.evaluate_cpu_density(&state.density,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
    let correction=eval.total_energy-old_eval.total_energy;
    let oracle=-0.0240703389699344_f64;
    assert!((correction-oracle).abs()<1e-8,
        "frozen-density PySCF transverse exchange {correction:e} vs {oracle:e}");
    let n=calculation.basis().nao();
    let d=Array2::from_shape_fn((n,n),|(i,j)|0.006*((i+j+1)as f64).sin());
    let changes:Vec<_>=(0..state.nspin).map(|sp|&d*(if sp==0{1.0}else{-0.31})).collect();
    let h=1e-4;
    let plus:Vec<_>=state.density.iter().zip(&changes).map(|(p,d)|p+&(d*h)).collect();
    let minus:Vec<_>=state.density.iter().zip(&changes).map(|(p,d)|p-&(d*h)).collect();
    let ep=calculation.evaluate_cpu_density(&plus,&options(),CpuDensityRequest::Energy).unwrap();
    let em=calculation.evaluate_cpu_density(&minus,&options(),CpuDensityRequest::Energy).unwrap();
    let fock=eval.fock.as_ref().unwrap();
    let analytic:f64=fock.iter().zip(&changes).map(|(f,d)|f.iter().zip(d).map(|(a,b)|a*b).sum::<f64>()).sum();
    let fock_error=((ep.total_energy-em.total_energy)/(2.*h)-analytic).abs();
    assert!(fock_error<2e-6,"exchange energy/Fock mismatch {fock_error:e}");
    let result=calculation.gradient(&options()).unwrap();assert!(result.energy.convergence.converged);
    let mut a=structure.clone();a.positions[12].z+=h;
    let mut b=structure;b.positions[12].z-=h;
    let eplus=improved.clone().prepare(a).unwrap().energy(&options()).unwrap();
    let eminus=improved.prepare(b).unwrap().energy(&options()).unwrap();
    assert!(eplus.convergence.converged&&eminus.convergence.converged);
    let force_error=((eplus.total-eminus.total)/(2.*h)-result.gradient[[12,2]]).abs();
    println!("TRANSVERSE_GATE {}",json!({"oracle_Ha":oracle,"frozen_correction_Ha":correction,
       "fock_error_Ha":fock_error,"gradient_error_Ha_per_Bohr":force_error,
       "binding_change_eV":(result.energy.total-old.total)*27.211386245988,
       "corrected_scf_iterations":result.energy.convergence.iterations}));
    assert!(force_error<3e-6,"transverse geometry gradient mismatch {force_error:e}");
}

#[test]
#[ignore = "fixed-density transverse transition-product oracle export"]
fn export_transition_product_snapshots() {
    let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out=root.join("benchmarks/gxtb-anchored-density-20261013");
    let mut li=Structure::new(vec![Element::Lithium],vec![Point3::origin()]).unwrap();li.num_unpaired=1;
    let cases=vec![("Li",li),("benzene",benzene_li(None)),("Li_benzene_2p2",benzene_li(Some(2.2))),
        ("Li_benzene_2p8",benzene_li(Some(2.8))),("Li_benzene_3p6",benzene_li(Some(3.6))),
        ("Li_benzene_640",benzene_li(Some(640.0))),("methane",methane(false)),
        ("methane_stretch",methane(true)),("water",water(false)),("water_stretch",water(true))];
    let mut rows=Vec::new();
    for (name,s) in cases {
        let mut labels=vec![0;s.natoms];let charges=if s.natoms==13 {labels[12]=1;vec![0.0,0.0]}else{vec![0.0]};
        let spec=tb::multicharge::EeqbcFragmentSpec::new(labels,charges).unwrap();
        let mut calc=Gxtb::default().with_eeqbc_fragment(spec).prepare(s.clone()).unwrap();
        let e=calc.energy(&options()).unwrap();assert!(e.convergence.converged);
        let b=calc.basis();let st=calc.state().unwrap().unwrap();
        let mut shells=Vec::new();
        for sh in 0..b.nsh {
            let cg=b.shell_cgto(sh).unwrap();
            let coeff:Vec<f64>=cg.exponents.iter().zip(&cg.coefficients).map(|(&a,&c)|
                c/tb::xtb::qvszp::qvszp_primitive_gaussian_normalization(cg.angular,a).unwrap()).collect();
            let ids:Vec<_>=(0..b.nao()).filter(|&i|b.ao2sh[i]==sh).collect();
            shells.push(json!({"atom":b.sh2at[sh],"angular":cg.angular,"ao_indices":ids,
                "exponents":cg.exponents,"coefficients":coeff}));
        }
        rows.push(json!({"system":name,"energy_Ha":e.total,"atomic_numbers":b.atomic_numbers,
            "positions_Bohr":s.positions.iter().map(|r|vec![r.x,r.y,r.z]).collect::<Vec<_>>(),
            "nspin":st.nspin,"unpaired":s.num_unpaired,
            "overlap":calc.overlap().unwrap().rows().into_iter().map(|r|r.to_vec()).collect::<Vec<_>>(),
            "density":st.density.iter().map(|p|p.rows().into_iter().map(|r|r.to_vec()).collect::<Vec<_>>()).collect::<Vec<_>>(),
            "basis_shells":shells}));
    }
    std::fs::write(out.join("transition-snapshots.json"),serde_json::to_string_pretty(&rows).unwrap()).unwrap();
    println!("TRANSITION_EXPORT {}",json!({"systems":rows.len()}));
}

#[test]
#[ignore = "bounded corrected Li-benzene electronic stability"]
fn local_response_contact_stability() {
    use tb::xtb::gxtb::{GxtbCpuRootSearch, CpuRealStabilityOptions, LocalResponseTable};
    let structure=benzene_li(Some(2.2));let mut labels=vec![0;13];labels[12]=1;
    let spec=tb::multicharge::EeqbcFragmentSpec::new(labels,vec![0.0,0.0]).unwrap();
    let method=Gxtb::default().with_eeqbc_fragment(spec).with_local_response(LocalResponseTable::atomic_wb97x_2026());
    let mut search=GxtbCpuRootSearch::new_coherent(method,structure,options()).unwrap();
    search.qualify_with_polish(250).unwrap();let r=search.probe_real_stability(CpuRealStabilityOptions{max_products:40,..Default::default()}).unwrap();
    assert!(r.lowest_curvature.is_finite() && r.products>1);
    println!("LOCAL_RESPONSE_STABILITY {}",json!({"system":"Li_benzene_2p2","status":format!("{:?}",r.status),
        "curvature_Ha":r.lowest_curvature,"residual_Ha":r.residual,"products":r.products,
        "scalar_curvatures":r.scalar_curvatures,"negative_mode_confirmed":r.negative_mode_confirmed,
        "ritz_converged":r.ritz_converged,"global_stability_certified":false}));
}

#[test]
#[ignore = "explicit atomic response calibration, independent of molecular targets"]
fn export_atomic_angular_response_baseline() {
    for (name, element, nv) in [("Li",Element::Lithium,1.0), ("C",Element::C,4.0),
        ("N",Element::N,5.0), ("O",Element::O,6.0)] {
        let mut structure=Structure::new(vec![element],vec![Point3::origin()]).unwrap();
        structure.num_unpaired=if nv as usize % 2 == 1 {1} else {0};
        let mode=std::env::var("GXTB_LOCAL_ATOM_REFERENCE").unwrap_or_else(|_|"baseline".into());
        let method=match mode.as_str() {
            "baseline"=>Gxtb::default(),
            "wb97x"=>Gxtb::default().with_local_response(tb::xtb::gxtb::LocalResponseTable::atomic_wb97x_2026()),
            "wb97m_v"=>Gxtb::default().with_local_response(tb::xtb::gxtb::LocalResponseTable::atomic_wb97mv_2026()),
            "wb97x_scalar"=>Gxtb::default().with_local_response(scalar_table("wb97x")),
            "wb97mv_scalar"=>Gxtb::default().with_local_response(scalar_table("wb97m_v")),
            _=>panic!("unknown atomic verification target")};
        let calc=method.prepare(structure).unwrap();
        let basis=calc.basis(); let n=basis.nao();
        assert_eq!(n,4,"calibration requires the declared s/p valence basis");
        let zero=Array2::zeros((n,n));
        let empty=calc.evaluate_cpu_density(&[zero.clone(),zero],&options(),CpuDensityRequest::Energy).unwrap();
        let occupations=empty.state.qsh[0].to_vec();
        assert!((occupations.iter().sum::<f64>()-nv).abs()<1e-8);
        let mut p=Array2::zeros((n,n));
        let mut shells=Vec::new(); let mut sidx=None; let mut pidx=Vec::new();
        for sh in 0..basis.nsh {
            let inds:Vec<usize>=(0..n).filter(|&i|basis.ao2sh[i]==sh).collect();
            let cg=basis.shell_cgto(sh).unwrap();
            for &i in &inds {p[[i,i]]=0.5*occupations[sh]/inds.len() as f64;}
            if cg.angular==0 {sidx=Some(inds[0]);} else {assert_eq!(cg.angular,1);pidx=inds.clone();}
            let coeff:Vec<f64>=cg.exponents.iter().zip(&cg.coefficients).map(|(&a,&c)|
                c/tb::xtb::qvszp::qvszp_primitive_gaussian_normalization(cg.angular,a).unwrap()).collect();
            shells.push(json!({"angular":cg.angular,"exponents":cg.exponents,"coefficients_normalized_primitives":coeff}));
        }
        let si=sidx.unwrap(); assert_eq!(pidx.len(),3);
        let refdensity=vec![p.clone(),p.clone()];
        let center=calc.evaluate_cpu_density(&refdensity,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
        let mut records=Vec::new();
        let hybrid = std::env::var("GXTB_LOCAL_HYBRID_CHANNELS").is_ok_and(|v| v == "1");
        let channels = if hybrid { vec!["hybrid_charge", "hybrid_spin"] }
            else { vec!["dipole_charge", "quadrupole_charge", "dipole_spin", "quadrupole_spin"] };
        for channel in channels {
            let mut t=Array2::<f64>::zeros((n,n));
            if channel.starts_with("dipole") {t[[si,pidx[0]]]=std::f64::consts::FRAC_1_SQRT_2;t[[pidx[0],si]]=t[[si,pidx[0]]];}
            else if channel.starts_with("hybrid") {
                t[[si,si]] = 3.0_f64.sqrt()/2.0;
                for &i in &pidx { t[[i,i]] = -1.0/12.0_f64.sqrt(); }
            }
            else {t[[pidx[0],pidx[0]]]=std::f64::consts::FRAC_1_SQRT_2;t[[pidx[1],pidx[1]]]=-std::f64::consts::FRAC_1_SQRT_2;}
            let sign=if channel.ends_with("spin") {-1.0} else {1.0};
            let perturb=[&t*0.5,&t*(0.5*sign)];
            let mut curv=Vec::new();
            for h in if hybrid { [1e-4,5e-5] } else { [1e-3,5e-4] } {
                let plus:Vec<_>=(0..2).map(|i|&refdensity[i]+&(&perturb[i]*h)).collect();
                let minus:Vec<_>=(0..2).map(|i|&refdensity[i]-&(&perturb[i]*h)).collect();
                let fp=calc.evaluate_cpu_density(&plus,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
                let fm=calc.evaluate_cpu_density(&minus,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
                let value:f64=(0..2).map(|sp|fp.fock.as_ref().unwrap()[sp].iter()
                    .zip(fm.fock.as_ref().unwrap()[sp].iter()).zip(perturb[sp].iter())
                    .map(|((&a,&b),&d)|(a-b)*d/(2.0*h)).sum::<f64>()).sum();
                assert!(value.is_finite());curv.push(value);
            }
            assert!((curv[0]-curv[1]).abs()<1e-7,"nonlinear atomic angular source {name} {channel}: {curv:?}");
            let linear:f64=(0..2).map(|sp|center.fock.as_ref().unwrap()[sp].iter().zip(perturb[sp].iter())
                .map(|(f,d)|f*d).sum::<f64>()).sum();
            records.push(json!({"channel":channel,"curvatures_Ha":curv,"linear_Ha":linear}));
        }
        println!("ATOMIC_RESPONSE_BASELINE {}",json!({"element":name,"valence_electrons":nv,
            "reference_shell_populations":occupations,"basis_shells":shells,"curvatures":records,
            "reference":"spherical spin-averaged g-xTB reference shell populations; q-vSZP at isolated q=0"}));
    }
}

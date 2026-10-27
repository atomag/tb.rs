//! Finite atomic densities and charge-state anchors for an independent residual.
//! This file exports evidence only. No molecular or battery target is used.
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;
use serde_json::{json, Value};
use tb::xtb::{Gxtb, ScfOptions};
use tb::xtb::gxtb::CpuDensityRequest;

fn options() -> ScfOptions {
    ScfOptions { energy_threshold:1e-11, density_threshold:1e-10,
        max_iterations:250, ..ScfOptions::default() }
}
#[path="support/gxtb_finite_density.rs"]
mod finite_density;

fn array(v:&Value,n:usize)->Array2<f64> {
    let rows=v.as_array().expect("density rows");assert_eq!(rows.len(),n);
    Array2::from_shape_fn((n,n),|(i,j)|rows[i][j].as_f64().expect("finite density"))
}
fn nested(a:&Array2<f64>)->Vec<Vec<f64>> { a.rows().into_iter().map(|r|r.to_vec()).collect() }

#[test]
#[ignore="independent finite-occupation atomic training data export"]
fn export_finite_atomic_densities() {
    let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let folder=root.join("benchmarks/gxtb-anchored-density-20261013");
    let input:Value=serde_json::from_str(&std::fs::read_to_string(folder.join("states-input.json")).unwrap()).unwrap();
    let mut output=Vec::new();
    for (name,element,nv,spin,ion_spin) in [("H",Element::H,1,1,0),("Li",Element::Lithium,1,1,0),
        ("C",Element::C,4,2,1),("N",Element::N,5,3,2),("O",Element::O,6,2,3)] {
        let mut structure=Structure::new(vec![element],vec![Point3::origin()]).unwrap();
        structure.num_unpaired=spin;
        let calc=Gxtb::default().prepare(structure.clone()).unwrap();let basis=calc.basis();let n=basis.nao();
        assert_eq!(n,if name=="H" {1}else{4});
        let s=calc.overlap().unwrap();assert!(s.indexed_iter().all(|((i,j),x)|(*x-if i==j {1.0}else{0.0}).abs()<1e-10));
        let shells:Vec<_>=(0..basis.nsh).map(|sh|{
            let g=basis.shell_cgto(sh).unwrap();
            let c:Vec<f64>=g.exponents.iter().zip(&g.coefficients).map(|(&a,&c)|
                c/tb::xtb::qvszp::qvszp_primitive_gaussian_normalization(g.angular,a).unwrap()).collect();
            json!({"angular":g.angular,"exponents":g.exponents,"coefficients":c})
        }).collect();
        let mut samples=Vec::new();
        for row in input["elements"][name].as_array().unwrap() {
            let p:Vec<_>=(0..2).map(|sp|array(&row["density"][sp],n)).collect();
            let r=calc.evaluate_cpu_density(&p,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
            assert!(r.total_energy.is_finite());
            samples.push(json!({"id":row["id"],"split":row["split"],"density":row["density"],
                "energy_Ha":r.total_energy,"fock":r.fock.as_ref().unwrap().iter().map(nested).collect::<Vec<_>>() }));
        }
        let mut anchors=Vec::new();
        let mut charges=vec![0,nv];if nv>1 {charges.push(1);}
        for charge in charges {
            let mut s=structure.clone();s.total_charge=charge as f64;
            s.num_unpaired=if charge==nv {0}else if charge==0 {spin}else{ion_spin};
            let mut atom=Gxtb::default().prepare(s).unwrap();
            let e=atom.energy(&options()).unwrap();assert!(e.convergence.converged);
            let state=atom.state().unwrap().unwrap();
            let p=if state.nspin==1 {vec![&state.density[0]*0.5,&state.density[0]*0.5]}else{state.density.clone()};
            let fixed=calc.evaluate_cpu_density(&p,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
            anchors.push(json!({"charge":charge,"spin":if charge==nv {0}else if charge==0 {spin}else{ion_spin},
                "actual_energy_Ha":e.total,"fixed_neutral_basis_energy_Ha":fixed.total_energy,
                "density":p.iter().map(nested).collect::<Vec<_>>(),
                "fixed_fock":fixed.fock.as_ref().unwrap().iter().map(nested).collect::<Vec<_>>(),
                "cycles":e.convergence.iterations}));
        }
        output.push(json!({"element":name,"valence":nv,"basis_shells":shells,"samples":samples,"anchors":anchors}));
        println!("FINITE_ATOM_EXPORT {}",json!({"element":name,"samples":samples.len(),"anchors":anchors.len()}));
    }
    let report=json!({"source":"neutral q-vSZP fixed-density CPU energy/Fock plus charge-specific full-SCF atomic anchors", "elements":output});
    std::fs::write(folder.join("atomic-baseline.json"),serde_json::to_string_pretty(&report).unwrap()).unwrap();
}

#[test]
#[ignore="independent polynomial energy/Fock oracle from atom-only Python fit"]
fn finite_density_matches_python_oracle() {
    let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let data:Value=serde_json::from_str(&std::fs::read_to_string(root.join("benchmarks/gxtb-anchored-density-20261013/polynomial-oracles.json")).unwrap()).unwrap();
    let mut errors=[0.0_f64;2];let mut count=0;
    for row in data.as_array().unwrap() {
        let element=match row["element"].as_str().unwrap(){"H"=>Element::H,"Li"=>Element::Lithium,"C"=>Element::C,"N"=>Element::N,"O"=>Element::O,_=>panic!("oracle element")};
        let s=Structure::new(vec![element],vec![Point3::origin()]).unwrap();
        let base=Gxtb::default().prepare(s.clone()).unwrap();
        let model=Gxtb::default().with_local_response(finite_density::table(row["mode"].as_str().unwrap())).prepare(s).unwrap();
        let n=base.basis().nao();let p:Vec<_>=(0..2).map(|sp|array(&row["density"][sp],n)).collect();
        let a=base.evaluate_cpu_density(&p,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
        let b=model.evaluate_cpu_density(&p,&options(),CpuDensityRequest::EnergyAndFock).unwrap();
        errors[0]=errors[0].max((b.total_energy-a.total_energy-row["energy_Ha"].as_f64().unwrap()).abs());
        let mut idx=0;
        for sp in 0..2 {for i in 0..n {for j in 0..=i {
            let d=(b.fock.as_ref().unwrap()[sp][[i,j]]-a.fock.as_ref().unwrap()[sp][[i,j]])*if i==j {1.0}else{2.0_f64.sqrt()};
            errors[1]=errors[1].max((d-row["directional_derivatives_Ha"][idx].as_f64().unwrap()).abs());idx+=1;
        }}}
        count+=1;
    }
    assert_eq!(count,10);assert!(errors[0]<1e-10&&errors[1]<1e-10,"oracle {errors:?}");
    println!("FINITE_ORACLE {}",json!({"count":count,"energy_error_Ha":errors[0],"fock_error_Ha":errors[1]}));
}

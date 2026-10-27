//! Opt-in density export for independent variational-space diagnosis.
//! No production coefficients, defaults, or voltage inputs are modified.
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use serde_json::json;
use tb::xtb::{Gxtb, ScfOptions};

#[test]
#[ignore = "independent target-functional repair and non-lithium controls"]
fn export_variational_inputs() {
    let out=std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/gxtb-variational-repair-20261014");
    std::fs::create_dir_all(&out).unwrap();
    let bohr=1.0/0.529177210544;
    let mut elements=Vec::new();let mut positions=Vec::new();
    for (element,radius) in [(Element::C,1.40),(Element::H,2.49)] {
        for i in 0..6 {let theta=std::f64::consts::TAU*i as f64/6.0;
            elements.push(element);positions.push(Point3::new(radius*theta.cos()*bohr,radius*theta.sin()*bohr,0.0));}
    }
    let benzene=Structure::new(elements,positions).unwrap();
    let mut li=Structure::new(vec![Element::Lithium],vec![Point3::origin()]).unwrap();li.num_unpaired=1;
    let mut lip=li.clone();lip.total_charge=1.0;lip.num_unpaired=0;
    let mut cases=vec![("Li".to_string(),li),("Li_plus".to_string(),lip),("benzene".to_string(),benzene.clone())];
    for (name,height) in [("2p2",2.2),("2p8",2.8),("3p6",3.6),("640",640.0)] {
        let mut elems=benzene.elements.clone();elems.push(Element::Lithium);
        let mut xyz=benzene.positions.clone();xyz.push(Point3::new(0.0,0.0,height*bohr));
        let mut s=Structure::new(elems,xyz).unwrap();s.num_unpaired=1;
        cases.push((format!("Li_benzene_{name}"),s));
    }
    for stretched in [false,true] {
        let x=1.09/3.0_f64.sqrt()*bohr;
        let mut elems=vec![Element::C];let mut xyz=vec![Point3::origin()];
        for (i,[a,b,c]) in [[1.0,1.0,1.0],[1.0,-1.0,-1.0],[-1.0,1.0,-1.0],[-1.0,-1.0,1.0]].into_iter().enumerate(){
            let f=if stretched&&i==0{1.19/1.09}else{1.0};elems.push(Element::H);xyz.push(Point3::new(a*x*f,b*x*f,c*x*f));}
        cases.push(((if stretched{"methane_stretch"}else{"methane"}).into(),Structure::new(elems,xyz).unwrap()));
        let f=if stretched{1.10}else{1.0};
        let water=Structure::new(vec![Element::O,Element::H,Element::H],vec![Point3::origin(),Point3::new(0.757*bohr*f,0.0,0.587*bohr*f),Point3::new(-0.757*bohr,0.0,0.587*bohr)]).unwrap();
        cases.push(((if stretched{"water_stretch"}else{"water"}).into(),water));
        let r=if stretched{1.8}else{1.6};
        let lih=Structure::new(vec![Element::Lithium,Element::H],vec![Point3::origin(),Point3::new(0.0,0.0,r*bohr)]).unwrap();
        cases.push(((if stretched{"LiH_stretch"}else{"LiH"}).into(),lih));
    }
    let options=ScfOptions{energy_threshold:1e-11,density_threshold:1e-10,max_iterations:250,..ScfOptions::default()};
    let mut rows=Vec::new();
    for (name,s) in cases {
        let mut labels=vec![0;s.natoms];
        let charges=if s.natoms==13{labels[12]=1;vec![0.0,0.0]}else{vec![s.total_charge]};
        let spec=tb::multicharge::EeqbcFragmentSpec::new(labels,charges).unwrap();
        let mut calc=Gxtb::default().with_eeqbc_fragment(spec).prepare(s.clone()).unwrap();
        let e=calc.energy(&options).unwrap();assert!(e.convergence.converged&&e.total.is_finite());
        let b=calc.basis();let st=calc.state().unwrap().unwrap();let mut shells=Vec::new();
        for sh in 0..b.nsh{
            let cg=b.shell_cgto(sh).unwrap();
            let coeff:Vec<f64>=cg.exponents.iter().zip(&cg.coefficients).map(|(&a,&c)|c/tb::xtb::qvszp::qvszp_primitive_gaussian_normalization(cg.angular,a).unwrap()).collect();
            let ids:Vec<_>=(0..b.nao()).filter(|&i|b.ao2sh[i]==sh).collect();
            shells.push(json!({"atom":b.sh2at[sh],"angular":cg.angular,"ao_indices":ids,"exponents":cg.exponents,"coefficients":coeff}));
        }
        rows.push(json!({"system":name,"energy_Ha":e.total,"charge":s.total_charge,"cycles":e.convergence.iterations,
            "atomic_numbers":b.atomic_numbers,"positions_Bohr":s.positions.iter().map(|r|vec![r.x,r.y,r.z]).collect::<Vec<_>>(),
            "nspin":st.nspin,"unpaired":s.num_unpaired,"overlap":calc.overlap().unwrap().rows().into_iter().map(|r|r.to_vec()).collect::<Vec<_>>(),
            "density":st.density.iter().map(|p|p.rows().into_iter().map(|r|r.to_vec()).collect::<Vec<_>>()).collect::<Vec<_>>(),"basis_shells":shells}));
    }
    assert_eq!(rows.len(),13);
    std::fs::write(out.join("snapshots.json"),serde_json::to_string_pretty(&rows).unwrap()).unwrap();
    println!("VARIATIONAL_EXPORT {}",json!({"systems":rows.len(),"production_modified":false}));
}

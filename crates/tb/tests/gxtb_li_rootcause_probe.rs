//! Isolated failure-mode probe: Li0 above a frozen benzene ring.
//! The SCF and named energy-component ledger are evaluated without fit parameters.
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use serde_json::json;
use tb::multicharge::EeqbcFragmentSpec;
use tb::xtb::gxtb::CpuDensityRequest;
use tb::xtb::{Gxtb, ScfOptions};

fn molecule(height: Option<f64>) -> Structure {
    let a = 1.0 / 0.529177210544;
    let mut elements = Vec::new();
    let mut positions = Vec::new();
    for (element, radius) in [(Element::C, 1.4), (Element::H, 2.49)] {
        for i in 0..6 {
            let angle = std::f64::consts::PI * (i as f64 / 3.0 + 1.0 / 6.0);
            elements.push(element);
            positions.push(Point3::new(a * radius * angle.cos(), a * radius * angle.sin(), 0.0));
        }
    }
    if let Some(z) = height {
        elements.push(Element::Lithium);
        positions.push(Point3::new(0.0, 0.0, z * a));
    }
    let mut s = Structure::new(elements, positions).unwrap();
    s.num_unpaired = usize::from(height.is_some());
    s
}

#[test]
#[ignore = "isolated Li-benzene component diagnosis; finite molecules only"]
fn li_benzene_component_probe() {
    let mut li = Structure::new(vec![Element::Lithium], vec![Point3::origin()]).unwrap();
    li.num_unpaired = 1;
    let structures = [
        ("Li", li),
        ("benzene", molecule(None)),
        ("2p2", molecule(Some(2.2))),
        ("2p8", molecule(Some(2.8))),
        ("3p6", molecule(Some(3.6))),
        ("5p0", molecule(Some(5.0))),
        ("8p0", molecule(Some(8.0))),
        ("640p0", molecule(Some(640.0))),
    ];
    let options = ScfOptions {
        energy_threshold: 1e-11, density_threshold: 1e-10,
        max_iterations: 250, ..ScfOptions::default()
    };
    for fragment in [false, true] {
        for spin in [false, true] {
            for dispersion in [true, false] {
                for (name, structure) in &structures {
                    let mut method = Gxtb::default();
                    if fragment {
                        let mut labels = vec![0; structure.natoms];
                        if structure.natoms == 13 { labels[12] = 1; }
                        let charges = if structure.natoms == 13 {
                            vec![0.0, 0.0]
                        } else {
                            vec![0.0]
                        };
                        method = method.with_eeqbc_fragment(
                            EeqbcFragmentSpec::new(labels, charges).unwrap());
                    }
                    if spin { method = method.with_spin_polarization(); }
                    if !dispersion { method = method.without_dispersion(); }
                    let mut calc = method.prepare(structure.clone()).unwrap();
                    let result = calc.energy(&options).unwrap();
                    assert!(result.convergence.converged);
                    let state = calc.state().unwrap().unwrap();
                    let terms = if dispersion {
                        let eval = calc.evaluate_cpu_density(
                            &state.density, &options, CpuDensityRequest::Energy).unwrap();
                        assert!((eval.total_energy-result.total).abs()<1e-8);
                        Some(eval.energy_terms)
                    } else { None };
                    println!("LI_ROOT_CAUSE {}", json!({
                        "mode": format!("fragment={fragment},spin={spin},dispersion={dispersion}"),
                        "system": name,
                        "total_Ha": result.total,
                        "cycles": result.convergence.iterations,
                        "Li_charge": if structure.natoms==13 {
                            Some(state.qat[0][12])
                        } else if structure.natoms==1 {
                            Some(state.qat[0][0])
                        } else { None },
                        "terms_Ha": terms,
                    }));
                }
            }
        }
    }
}

#[test]
#[ignore = "independent GFN2-xTB control for Li-benzene binding"]
fn gfn2_li_benzene_comparison() {
    use tb::xtb::Gfn2;
    let mut li = Structure::new(vec![Element::Lithium], vec![Point3::origin()]).unwrap();
    li.num_unpaired=1;
    let systems = [
        ("Li",li), ("benzene",molecule(None)),
        ("2p2",molecule(Some(2.2))),("2p8",molecule(Some(2.8))),
        ("3p6",molecule(Some(3.6))),("5p0",molecule(Some(5.0))),
        ("8p0",molecule(Some(8.0)))];
    let options=ScfOptions{
        energy_threshold:1e-10,density_threshold:1e-9,
        max_iterations:250,..ScfOptions::default()};
    for (name,structure) in systems {
        let mut calc=Gfn2::default().prepare(structure).unwrap();
        let e=calc.energy(&options).unwrap();
        assert!(e.convergence.converged && e.total.is_finite());
        println!("GFN2_LI_CONTROL {}",json!({
            "system":name,"total_Ha":e.total,
            "cycles":e.convergence.iterations}));
    }
}

//! g-xTB finite-molecule energies and charges against the released native executable.
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use serde_json::{json, Value};
use std::{fs, path::PathBuf};
use tb::xtb::{Gxtb, ScfOptions};
const BOHR_A: f64 = 0.529177210544;
fn molecule(name: &str) -> Structure {
    let xyz: Vec<(Element, [f64; 3])> = match name {
        "li2" => vec![
            (Element::Lithium, [0., 0., 0.]),
            (Element::Lithium, [0., 0., 2.75]),
        ],
        "lih" => vec![
            (Element::Lithium, [0., 0., 0.]),
            (Element::H, [0., 0., 1.6]),
        ],
        "methane" => {
            let a = 0.62931179475;
            vec![
                (Element::C, [0., 0., 0.]),
                (Element::H, [a, a, a]),
                (Element::H, [a, -a, -a]),
                (Element::H, [-a, a, -a]),
                (Element::H, [-a, -a, a]),
            ]
        }
        _ => panic!("unknown reference molecule"),
    };
    Structure::new(
        xyz.iter().map(|x| x.0).collect(),
        xyz.iter()
            .map(|(_, r)| Point3::new(r[0] / BOHR_A, r[1] / BOHR_A, r[2] / BOHR_A))
            .collect(),
    )
    .unwrap()
}

#[test]
fn native_li_finite_scf_reference() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/cpu_phase_repair/native_finite_reference.json");
    let references: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    let options = ScfOptions {
        energy_tolerance: 1e-11,
        density_tolerance: 1e-12,
        max_iter: 250,
        ..ScfOptions::default()
    };
    let mut failures = Vec::new();
    for name in ["li2", "lih", "methane"] {
        let reference = &references[name];
        assert_eq!(
            reference["binary_sha256"],
            "874673d108e5d30c0989e972b3e3596ba2624395a159c8c6ee4d6248aa7979bf"
        );
        assert_eq!(reference["returncode"], 0);
        let target = reference["total_energy_hartree"].as_f64().unwrap();
        let mut calc = Gxtb::default().prepare(molecule(name)).unwrap();
        let result = calc.energy(&options);
        match result {
            Ok(energy) => {
                let state = calc.state().unwrap().unwrap();
                let qref: Vec<f64> = reference["atomic_charges"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|q| q.as_f64().unwrap())
                    .collect();
                assert_eq!(qref.len(), state.qat[0].len());
                let qerror = state.qat[0]
                    .iter()
                    .zip(&qref)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f64::max);
                let error = (energy.total - target).abs();
                println!(
                    "MODEL_LIMIT {}",
                    json!({"kind":"native_finite_scf_reference","molecule":name,
                    "converged":energy.convergence.converged,"rust_energy_hartree":energy.total,
                    "reference_energy_hartree":target,"energy_absolute_error":error,
                    "rust_charges":state.qat[0].to_vec(),"reference_charges":qref,"charge_absolute_error":qerror,
                    "reference_is_separate_native_executable":true})
                );
                if !energy.convergence.converged || error > 1e-7 || qerror > 2e-6 {
                    failures.push(format!(
                        "{name}: converged={} energy={error:e} charge={qerror:e}",
                        energy.convergence.converged
                    ));
                }
            }
            Err(e) => failures.push(format!("{name}: {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "native finite-reference discrepancies: {}",
        failures.join("; ")
    );
}

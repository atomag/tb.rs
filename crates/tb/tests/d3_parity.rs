//! Molecular D3 energy and gradient parity against released `dftd3` 1.6.0.
//!
//! The fixture was generated with `dftd3.interface.DispersionModel` and
//! `RationalDampingParam`; its package version and parameters are embedded.

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use serde_json::Value;
use tb::disp::{D3Dispersion, D3Parameters};

fn element(atomic_number: u64) -> Element {
    match atomic_number {
        1 => Element::Hydrogen,
        6 => Element::Carbon,
        8 => Element::Oxygen,
        15 => Element::Phosphorus,
        17 => Element::Chlorine,
        18 => Element::Argon,
        35 => Element::Bromine,
        53 => Element::Iodine,
        z => panic!("unsupported fixture element Z={z}"),
    }
}

#[test]
fn rational_d3_energy_and_gradient_match_released_library() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/d3_rational_parity.json"))
        .expect("valid D3 parity fixture");
    assert_eq!(fixture["oracle"], "dftd3.interface");
    assert_eq!(fixture["version"], "1.6.0");
    let p = &fixture["parameters"];
    let parameters = D3Parameters::new(
        p["s6"].as_f64().unwrap(),
        p["s8"].as_f64().unwrap(),
        p["s9"].as_f64().unwrap(),
        p["a1"].as_f64().unwrap(),
        p["a2"].as_f64().unwrap(),
    )
    .with_alp(p["alp"].as_f64().unwrap());

    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let elements = case["numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|z| element(z.as_u64().unwrap()))
            .collect();
        let positions = case["positions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let row = row.as_array().unwrap();
                Point3::new(
                    row[0].as_f64().unwrap(),
                    row[1].as_f64().unwrap(),
                    row[2].as_f64().unwrap(),
                )
            })
            .collect();
        let structure = Structure::new(elements, positions).unwrap();
        let model = D3Dispersion::new(parameters, &structure).unwrap();
        let (energy, gradient, _) = model.energy_gradient_sigma(&structure).unwrap();

        let reference_energy = case["energy"].as_f64().unwrap();
        let energy_error = (energy - reference_energy).abs();
        assert!(
            energy_error < 2.0e-12,
            "{name}: E={energy:.16e}, E_ref={reference_energy:.16e}, |dE|={energy_error:.3e}"
        );

        let reference_gradient = case["gradient"].as_array().unwrap();
        let mut max_gradient_error = 0.0_f64;
        for atom in 0..structure.natoms {
            let row = reference_gradient[atom].as_array().unwrap();
            for axis in 0..3 {
                max_gradient_error = max_gradient_error
                    .max((gradient[[atom, axis]] - row[axis].as_f64().unwrap()).abs());
            }
        }
        assert!(
            max_gradient_error < 2.0e-11,
            "{name}: max |dG|={max_gradient_error:.3e}"
        );
    }
}

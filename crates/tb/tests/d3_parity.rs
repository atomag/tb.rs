//! D3 parity: molecular energy and gradient against released `dftd3` 1.6.0
//! (fixture generated with `dftd3.interface.DispersionModel` and
//! `RationalDampingParam`; package version and parameters are embedded), and
//! periodic energy and virial against simple-dftd3 v1.2.1.
//! The periodic gradient uses the corrected ATM weights from dftd3 1.7.0.

use dispersion::d3::{D3Cutoff, D3Dispersion, D3Parameters};
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use serde_json::Value;

const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_625_770_2;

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

fn periodic_energy_gradient_and_virial_match_simple_dftd3() {
    const EXPECTED_ENERGY: f64 = -4.133_011_458_205_098_9e-4;
    // dftd3.interface 1.7.0, RationalDampingParam(method="PBE", atm=True),
    // set_realspace_cutoff(disp2=60, disp3=40, cn=40).
    const EXPECTED_GRADIENT: [f64; 6] = [
        -1.446_456_491_542_575_7e-6,
        -2.278_029_951_562_106_9e-7,
        -1.140_479_490_492_311_9e-7,
        1.446_456_491_542_575_7e-6,
        2.278_029_951_562_106_9e-7,
        1.140_479_490_492_311_9e-7,
    ];
    const EXPECTED_VIRIAL: [f64; 9] = [
        1.328_086_897_142_323_1e-5,
        4.381_075_415_494_991_0e-7,
        2.193_808_336_613_422_0e-7,
        4.381_075_415_494_993_1e-7,
        5.392_711_380_042_849_1e-6,
        3.500_779_176_243_208_5e-8,
        2.193_808_336_613_424_1e-7,
        3.500_779_176_243_205_9e-8,
        5.274_963_189_786_872_9e-6,
    ];

    let lattice_length = 12.0 * ANGSTROM_TO_BOHR;
    let structure = Structure::new(
        vec![Element::Carbon, Element::Oxygen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(
                1.4 * ANGSTROM_TO_BOHR,
                0.2 * ANGSTROM_TO_BOHR,
                0.1 * ANGSTROM_TO_BOHR,
            ),
        ],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::identity() * lattice_length),
        PeriodicBoundary::Bulk,
    );
    let model = D3Dispersion::pbe_bj(&structure)
        .unwrap()
        .with_cutoff(D3Cutoff::new(40.0, 60.0, 40.0))
        .unwrap();
    let (energy, gradient, virial) = model.energy_gradient_sigma(&structure).unwrap();

    assert!((energy - EXPECTED_ENERGY).abs() <= 3.0e-15);
    let max_gradient_error = gradient
        .iter()
        .zip(EXPECTED_GRADIENT)
        .map(|(&actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    let max_virial_error = virial
        .iter()
        .zip(EXPECTED_VIRIAL)
        .map(|(&actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_gradient_error <= 3.0e-13);
    assert!(max_virial_error <= 3.0e-13);
}

#[test]
fn d3_matches_released_libraries_molecular_and_periodic() {
    rational_d3_energy_and_gradient_match_released_library();
    periodic_energy_gradient_and_virial_match_simple_dftd3();
}

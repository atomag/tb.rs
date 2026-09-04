//! Periodic D3 energy, gradient, and virial parity against simple-dftd3 v1.2.1.

use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use tb::disp::{D3Cutoff, D3Dispersion};

const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_625_770_2;

#[test]
fn periodic_energy_gradient_and_virial_match_simple_dftd3() {
    const EXPECTED_ENERGY: f64 = -4.133_011_458_205_098_9e-4;
    const EXPECTED_GRADIENT: [f64; 6] = [
        -1.453_109_027_385_302_1e-6,
        -2.464_018_272_222_743_6e-7,
        -1.234_701_903_169_893_0e-7,
        1.453_109_027_385_302_1e-6,
        2.464_018_272_222_743_6e-7,
        1.234_701_903_169_893_6e-7,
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

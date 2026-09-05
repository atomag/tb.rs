use std::fs::File;
use std::path::PathBuf;

use mctc::io::{read_poscar, CoordinateUnit};
use tb::xtb::{Gxtb, ScfOptions};

fn nacl_structure() -> mctc::io::Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/pbc_o12/nacl_rocksalt/NaCl.poscar");
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

fn gxtb_engrad(structure: &mctc::io::Structure) -> (f64, ndarray::Array2<f64>) {
    let mut calculation = Gxtb::default().prepare(structure.clone()).unwrap();
    let result = calculation.gradient(&ScfOptions::default()).unwrap();
    assert!(result.energy.convergence.converged);
    (result.energy.total, result.gradient)
}

#[test]
fn periodic_gxtb_is_invariant_to_integer_lattice_translation() {
    let reference = nacl_structure();
    let mut translated = reference.clone();
    let lattice_vector = translated.lattice.as_ref().unwrap().vectors.column(0);
    translated.positions[0].coords -= lattice_vector;

    let (reference_energy, reference_gradient) = gxtb_engrad(&reference);
    let (translated_energy, translated_gradient) = gxtb_engrad(&translated);
    let energy_error = (translated_energy - reference_energy).abs();
    let gradient_error = translated_gradient
        .iter()
        .zip(reference_gradient.iter())
        .map(|(translated, reference)| (translated - reference).abs())
        .fold(0.0_f64, f64::max);

    assert!(
        energy_error <= 1.0e-9 && gradient_error <= 1.0e-8,
        "integer lattice translation changed g-xTB: energy={energy_error:.16e}, gradient={gradient_error:.16e}"
    );
}

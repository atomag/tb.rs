//! Focused public-API contracts for the Charge Extended Hückel method.
//!
//! Detailed Hamiltonian, charge, dipole, basis, and f-block parity remains in
//! `src/ceh/tests.rs`. This target covers only behavior visible to crate users.

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::ceh::{ceh_singlepoint, CehCalculator};

const REFERENCE_TOLERANCE: Real = 1.0e-6;
const CONSERVATION_TOLERANCE: Real = 1.0e-4;

fn h2() -> Structure {
    Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, -0.702_529_311_476_90),
            Point3::new(0.0, 0.0, 0.702_529_311_476_90),
        ],
    )
    .expect("H2 fixture")
}

fn h2o() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.809 * 0.529_177, 0.0, 0.0),
            Point3::new(-0.453 * 0.529_177, 1.756 * 0.529_177, 0.0),
        ],
    )
    .expect("H2O fixture")
}

fn ch4() -> Structure {
    Structure::new(
        vec![
            Element::Carbon,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.629 * 0.529_177, 0.629 * 0.529_177, 0.629 * 0.529_177),
            Point3::new(-0.629 * 0.529_177, -0.629 * 0.529_177, 0.629 * 0.529_177),
            Point3::new(-0.629 * 0.529_177, 0.629 * 0.529_177, -0.629 * 0.529_177),
            Point3::new(0.629 * 0.529_177, -0.629 * 0.529_177, -0.629 * 0.529_177),
        ],
    )
    .expect("CH4 fixture")
}

fn lih() -> Structure {
    Structure::new(
        vec![Element::Lithium, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, -1.507_967_438_972_35),
            Point3::new(0.0, 0.0, 1.507_967_438_972_35),
        ],
    )
    .expect("LiH fixture")
}

fn sih4() -> Structure {
    Structure::new(
        vec![
            Element::Silicon,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(
                1.617_683_897_558_30,
                1.617_683_897_558_30,
                -1.617_683_897_558_30,
            ),
            Point3::new(
                -1.617_683_897_558_30,
                -1.617_683_897_558_30,
                -1.617_683_897_558_30,
            ),
            Point3::new(
                1.617_683_897_558_30,
                -1.617_683_897_558_30,
                1.617_683_897_558_30,
            ),
            Point3::new(
                -1.617_683_897_558_30,
                1.617_683_897_558_30,
                1.617_683_897_558_30,
            ),
        ],
    )
    .expect("SiH4 fixture")
}

fn run(structure: &Structure) -> tb::ceh::CehSinglepointResult {
    let calculator = CehCalculator::new(structure).expect("construct CEH calculator");
    ceh_singlepoint(&calculator, structure, 1.0).expect("run CEH single point")
}

fn assert_charges(actual: &[Real], expected: &[Real], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: charge count");
    for (index, (&value, &reference)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (value - reference).abs() < REFERENCE_TOLERANCE,
            "{label} charge[{index}]: got {value}, expected {reference}"
        );
    }
}

#[test]
fn neutral_molecules_satisfy_public_result_contract() {
    for (label, structure) in [("H2", h2()), ("H2O", h2o()), ("CH4", ch4())] {
        let result = run(&structure);
        assert!(
            result.energy.is_finite() && result.energy < 0.0,
            "{label}: non-negative or non-finite energy {}",
            result.energy
        );
        assert!(
            result.charges.sum().abs() < CONSERVATION_TOLERANCE,
            "{label}: charges do not conserve neutrality"
        );
        assert_eq!(result.charges.len(), structure.natoms, "{label}: charges");
        assert_eq!(
            result.wavefunction.qat[0].len(),
            structure.natoms,
            "{label}: wavefunction charges"
        );
    }
}

#[test]
fn h2_charges_match_tblite_reference() {
    assert_charges(run(&h2()).charges.as_slice().unwrap(), &[0.0, 0.0], "H2");
}

#[test]
fn lih_charges_match_tblite_reference() {
    assert_charges(
        run(&lih()).charges.as_slice().unwrap(),
        &[0.128_063_600_357_849_3, -0.128_063_600_357_849_7],
        "LiH",
    );
}

#[test]
fn sih4_charges_match_tblite_reference() {
    assert_charges(
        run(&sih4()).charges.as_slice().unwrap(),
        &[
            0.095_057_949_528_739_36,
            -0.023_764_487_382_185_395,
            -0.023_764_487_382_184_95,
            -0.023_764_487_382_184_95,
            -0.023_764_487_382_185_395,
        ],
        "SiH4",
    );
}

#[test]
fn charged_public_results_conserve_requested_charge() {
    for (label, charge, mut structure) in [("H2O+", 1.0, h2o()), ("CH4-", -1.0, ch4())] {
        structure.total_charge = charge;
        structure.num_unpaired = 1;
        let result = run(&structure);
        assert!(result.energy.is_finite(), "{label}: non-finite energy");
        assert!(
            (result.charges.sum() - charge).abs() < CONSERVATION_TOLERANCE,
            "{label}: charges do not sum to {charge}"
        );
    }
}

#[test]
fn open_shell_public_result_is_finite() {
    let mut structure = h2();
    structure.num_unpaired = 2;
    assert!(run(&structure).energy.is_finite());
}

#[test]
fn molecular_symmetry_is_visible_in_public_dipoles() {
    let h2_result = run(&h2());
    let h2_norm = h2_result
        .dipole
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt();
    assert!(h2_norm < CONSERVATION_TOLERANCE, "H2 dipole {h2_norm}");

    let lih_result = run(&lih());
    let lih_norm = lih_result
        .dipole
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt();
    assert!(lih_norm > 0.5, "LiH dipole {lih_norm}");
}

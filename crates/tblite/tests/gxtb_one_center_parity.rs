//! g-xTB one-center parity acceptance cases.
//!
//! These tests encode the single-atom/ion reference executable targets that
//! isolate local shell terms, first-order TB, spin-polarization, and one-center
//! Fock accounting. The released-binary scalar closure now makes these cases
//! regular regression tests instead of ignored acceptance markers.

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tblite::calculator::Calculator;
use tblite::xtb::calculator::XtbCalculator;

#[derive(Debug, Clone, Copy)]
struct OneCenterCase {
    name: &'static str,
    element: Element,
    charge: i32,
    unpaired: usize,
    reference_total_hartree: Real,
    tolerance_hartree: Real,
}

const CASES: &[OneCenterCase] = &[
    OneCenterCase {
        name: "H doublet",
        element: Element::Hydrogen,
        charge: 0,
        unpaired: 1,
        reference_total_hartree: -0.496_262_080_384,
        tolerance_hartree: 2.0e-5,
    },
    OneCenterCase {
        name: "H+ singlet",
        element: Element::Hydrogen,
        charge: 1,
        unpaired: 0,
        reference_total_hartree: 0.003_320_676_551,
        tolerance_hartree: 2.0e-5,
    },
    OneCenterCase {
        name: "H- singlet",
        element: Element::Hydrogen,
        charge: -1,
        unpaired: 0,
        reference_total_hartree: -0.493_143_065_460,
        tolerance_hartree: 2.0e-5,
    },
    OneCenterCase {
        name: "O triplet",
        element: Element::Oxygen,
        charge: 0,
        unpaired: 2,
        reference_total_hartree: -75.076_628_851_373,
        tolerance_hartree: 2.0e-5,
    },
    OneCenterCase {
        name: "Na+ singlet",
        element: Element::Sodium,
        charge: 1,
        unpaired: 0,
        reference_total_hartree: -162.070_575_675_486,
        tolerance_hartree: 2.0e-5,
    },
    OneCenterCase {
        name: "Cl- singlet",
        element: Element::Chlorine,
        charge: -1,
        unpaired: 0,
        reference_total_hartree: -460.260_178_597_908,
        tolerance_hartree: 2.0e-5,
    },
];

#[test]
fn gxtb_one_center_reference_energies_match_released_binary() {
    let mut failures = Vec::new();

    for case in CASES {
        let mut structure = Structure::new(vec![case.element], vec![Point3::new(0.0, 0.0, 0.0)])
            .expect("single atom structure should build");
        structure.total_charge = case.charge as Real;
        structure.num_unpaired = case.unpaired;

        let calc = XtbCalculator::gxtb(&structure).expect("single atom g-xTB calculator");
        let result = calc
            .single_point(&structure, None)
            .expect("single atom g-xTB single-point");

        let delta = result.energy - case.reference_total_hartree;
        if delta.abs() > case.tolerance_hartree {
            failures.push(format!(
                "{}: actual={:.12e} reference={:.12e} delta={:+.6e} tol={:.1e}",
                case.name,
                result.energy,
                case.reference_total_hartree,
                delta,
                case.tolerance_hartree
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "one-center g-xTB parity failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn gxtb_one_center_reference_set_is_explicit() {
    assert_eq!(CASES.len(), 6);
    assert!(CASES.iter().any(|case| case.name == "H+ singlet"));
    assert!(CASES.iter().any(|case| case.name == "Cl- singlet"));
}

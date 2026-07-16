//! g-xTB one-center released-binary acceptance cases.
//!
//! These tests encode the single-atom/ion reference executable targets that
//! isolate local shell terms, first-order TB, spin-polarization, and one-center
//! Fock accounting. The values and individual writer deltas are recaptured from
//! the released x86 executable by
//! `var/gxtb_recovery/o13_one_center/capture_released_energy_slots.gdb`.
//! In particular, the released two-body TB3 writer retains its zero-distance
//! onsite block even when the structure contains only one atom.

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::calculator::Calculator;
use tb::xtb::calculator::XtbCalculator;

#[derive(Debug, Clone, Copy)]
struct OneCenterCase {
    name: &'static str,
    element: Element,
    charge: i32,
    unpaired: usize,
    released_binary_total_hartree: Real,
    tolerance_hartree: Real,
}

const CASES: &[OneCenterCase] = &[
    OneCenterCase {
        name: "H doublet",
        element: Element::Hydrogen,
        charge: 0,
        unpaired: 1,
        released_binary_total_hartree: -0.496_262_080_384,
        tolerance_hartree: 2.0e-10,
    },
    OneCenterCase {
        name: "H+ singlet",
        element: Element::Hydrogen,
        charge: 1,
        unpaired: 0,
        released_binary_total_hartree: 0.003_320_676_551,
        tolerance_hartree: 2.0e-10,
    },
    OneCenterCase {
        name: "H- singlet",
        element: Element::Hydrogen,
        charge: -1,
        unpaired: 0,
        released_binary_total_hartree: -0.493_143_065_460,
        tolerance_hartree: 2.0e-10,
    },
    OneCenterCase {
        name: "O triplet",
        element: Element::Oxygen,
        charge: 0,
        unpaired: 2,
        released_binary_total_hartree: -75.076_628_851_373,
        tolerance_hartree: 2.0e-10,
    },
    OneCenterCase {
        name: "Na+ singlet",
        element: Element::Sodium,
        charge: 1,
        unpaired: 0,
        released_binary_total_hartree: -162.070_575_675_486,
        tolerance_hartree: 2.0e-10,
    },
    OneCenterCase {
        name: "Cl- singlet",
        element: Element::Chlorine,
        charge: -1,
        unpaired: 0,
        released_binary_total_hartree: -460.260_178_597_908,
        tolerance_hartree: 2.0e-10,
    },
];

#[test]
fn gxtb_one_center_energies_match_released_binary_capture() {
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

        let delta = result.energy - case.released_binary_total_hartree;
        if delta.abs() > case.tolerance_hartree {
            failures.push(format!(
                "{}: actual={:.12e} released_binary={:.12e} observed_delta={:+.6e} tol={:.1e}",
                case.name,
                result.energy,
                case.released_binary_total_hartree,
                delta,
                case.tolerance_hartree
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "one-center g-xTB released-binary reference failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn gxtb_one_center_reference_set_is_explicit() {
    assert_eq!(CASES.len(), 6);
    assert!(CASES.iter().any(|case| case.name == "H+ singlet"));
    assert!(CASES.iter().any(|case| case.name == "Cl- singlet"));
}

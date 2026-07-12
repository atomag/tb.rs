//! g-xTB one-center active-gate acceptance cases.
//!
//! These tests encode the single-atom/ion reference executable targets that
//! isolate local shell terms, first-order TB, spin-polarization, and one-center
//! Fock accounting. The released-binary scalar references are retained here,
//! while the active-gate delta records the current exclusive released-KFOCK
//! production decision. One-center/H0/ACP/source residual recovery stays behind
//! the fixed-density matrix parity horizon, so these deltas intentionally pin
//! the non-residual default without adding a runtime correction.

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
    released_binary_total_hartree: Real,
    active_gate_delta_hartree: Real,
    tolerance_hartree: Real,
}

const CASES: &[OneCenterCase] = &[
    OneCenterCase {
        name: "H doublet",
        element: Element::Hydrogen,
        charge: 0,
        unpaired: 1,
        released_binary_total_hartree: -0.496_262_080_384,
        active_gate_delta_hartree: -0.022_878_983_179,
        tolerance_hartree: 2.0e-5,
    },
    OneCenterCase {
        name: "H+ singlet",
        element: Element::Hydrogen,
        charge: 1,
        unpaired: 0,
        released_binary_total_hartree: 0.003_320_676_551,
        active_gate_delta_hartree: -0.003_757_785_422,
        tolerance_hartree: 2.0e-5,
    },
    OneCenterCase {
        name: "H- singlet",
        element: Element::Hydrogen,
        charge: -1,
        unpaired: 0,
        released_binary_total_hartree: -0.493_143_065_460,
        active_gate_delta_hartree: 0.070_062_985_982,
        tolerance_hartree: 2.0e-5,
    },
    OneCenterCase {
        name: "O triplet",
        element: Element::Oxygen,
        charge: 0,
        unpaired: 2,
        released_binary_total_hartree: -75.076_628_851_373,
        active_gate_delta_hartree: -0.197_637_062_341,
        tolerance_hartree: 2.0e-5,
    },
    OneCenterCase {
        name: "Na+ singlet",
        element: Element::Sodium,
        charge: 1,
        unpaired: 0,
        released_binary_total_hartree: -162.070_575_675_486,
        active_gate_delta_hartree: -0.003_842_782_697,
        tolerance_hartree: 2.0e-5,
    },
    OneCenterCase {
        name: "Cl- singlet",
        element: Element::Chlorine,
        charge: -1,
        unpaired: 0,
        released_binary_total_hartree: -460.260_178_597_908,
        active_gate_delta_hartree: 0.184_919_050_935,
        tolerance_hartree: 2.0e-5,
    },
];

#[test]
fn gxtb_one_center_active_gate_energies_match_decision_record() {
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

        let active_gate_target =
            case.released_binary_total_hartree + case.active_gate_delta_hartree;
        let delta = result.energy - active_gate_target;
        if delta.abs() > case.tolerance_hartree {
            failures.push(format!(
                "{}: actual={:.12e} active_gate_target={:.12e} released_binary={:.12e} accepted_gate_delta={:+.6e} observed_delta={:+.6e} tol={:.1e}",
                case.name,
                result.energy,
                active_gate_target,
                case.released_binary_total_hartree,
                case.active_gate_delta_hartree,
                delta,
                case.tolerance_hartree
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "one-center g-xTB active-gate reference failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn gxtb_one_center_reference_set_is_explicit() {
    assert_eq!(CASES.len(), 6);
    assert!(CASES.iter().any(|case| case.name == "H+ singlet"));
    assert!(CASES.iter().any(|case| case.name == "Cl- singlet"));
}

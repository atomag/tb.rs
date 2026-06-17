//! g-xTB molecular charge-state parity acceptance cases.
//!
//! These cases isolate the remaining SCF-state gap after public g-xTB wiring and the D4S-rev SCF-boundary repair:
//! Rust converges, but the final Mulliken charges differ from the released
//! reference executable. The tests are ignored until the Fock/shell-potential
//! writeback parity is repaired.

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tblite::calculator::Calculator;
use tblite::xtb::calculator::XtbCalculator;

#[derive(Debug, Clone, Copy)]
struct MoleculeChargeCase {
    name: &'static str,
    elements: &'static [Element],
    positions_angstrom: &'static [[Real; 3]],
    reference_total_hartree: Real,
    reference_charges: &'static [Real],
    energy_tolerance_hartree: Real,
    charge_rms_tolerance: Real,
}

const WATER_NORMAL: MoleculeChargeCase = MoleculeChargeCase {
    name: "water_normal",
    elements: &[Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
    positions_angstrom: &[
        [0.0, 0.0, 0.0],
        [0.0, 0.757_160, 0.586_260],
        [0.0, -0.757_160, 0.586_260],
    ],
    reference_total_hartree: -76.437_513_057_414,
    reference_charges: &[-0.631_790_00, 0.315_895_00, 0.315_895_00],
    energy_tolerance_hartree: 2.0e-4,
    charge_rms_tolerance: 2.0e-4,
};

const CO2_LINEAR: MoleculeChargeCase = MoleculeChargeCase {
    name: "co2_linear",
    elements: &[Element::Carbon, Element::Oxygen, Element::Oxygen],
    positions_angstrom: &[[0.0, 0.0, 0.0], [1.160, 0.0, 0.0], [-1.160, 0.0, 0.0]],
    reference_total_hartree: -188.634_126_792_945,
    reference_charges: &[0.651_357_99, -0.325_679_00, -0.325_679_00],
    energy_tolerance_hartree: 2.0e-4,
    charge_rms_tolerance: 2.0e-4,
};

const NACL_236: MoleculeChargeCase = MoleculeChargeCase {
    name: "nacl_236",
    elements: &[Element::Sodium, Element::Chlorine],
    positions_angstrom: &[[0.0, 0.0, 0.0], [2.36, 0.0, 0.0]],
    reference_total_hartree: -622.542_649_630_685,
    reference_charges: &[0.770_699_90, -0.770_699_90],
    energy_tolerance_hartree: 2.0e-4,
    charge_rms_tolerance: 2.0e-4,
};

const CASES: &[MoleculeChargeCase] = &[WATER_NORMAL, CO2_LINEAR, NACL_236];

#[test]
#[ignore = "acceptance test for pending g-xTB SCF/Fock/shell-potential parity repair"]
fn gxtb_molecular_charges_match_released_binary() {
    let mut failures = Vec::new();

    for case in CASES {
        let structure = structure_from_case(case);
        let calc = XtbCalculator::gxtb(&structure).expect("g-xTB calculator should build");
        let result = calc
            .single_point(&structure, None)
            .expect("g-xTB single-point should run");
        let actual_charges = result
            .wfn
            .qat
            .first()
            .expect("g-xTB charge channel should exist");

        let energy_delta = result.energy - case.reference_total_hartree;
        let charge_delta = charge_rms(actual_charges.as_slice().unwrap(), case.reference_charges);

        if energy_delta.abs() > case.energy_tolerance_hartree
            || charge_delta > case.charge_rms_tolerance
        {
            failures.push(format!(
                "{}: total={:.12e} ref={:.12e} dE={:+.6e}; charge_rms={:.6e}; actual_q={:?}; ref_q={:?}",
                case.name,
                result.energy,
                case.reference_total_hartree,
                energy_delta,
                charge_delta,
                actual_charges,
                case.reference_charges
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "molecular g-xTB parity failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn gxtb_molecular_charge_reference_set_is_explicit() {
    assert_eq!(CASES.len(), 3);
    assert!(CASES.iter().any(|case| case.name == "co2_linear"));
    assert!(CASES.iter().any(|case| case.name == "nacl_236"));
}

fn structure_from_case(case: &MoleculeChargeCase) -> Structure {
    const ANGSTROM_TO_BOHR: Real = 1.889_725_988_6;
    Structure::new(
        case.elements.to_vec(),
        case.positions_angstrom
            .iter()
            .map(|xyz| {
                Point3::new(
                    xyz[0] * ANGSTROM_TO_BOHR,
                    xyz[1] * ANGSTROM_TO_BOHR,
                    xyz[2] * ANGSTROM_TO_BOHR,
                )
            })
            .collect(),
    )
    .expect("molecular charge parity structure should build")
}

fn charge_rms(actual: &[Real], reference: &[Real]) -> Real {
    assert_eq!(actual.len(), reference.len());
    let sum = actual
        .iter()
        .zip(reference.iter())
        .map(|(a, r)| {
            let delta = a - r;
            delta * delta
        })
        .sum::<Real>();
    (sum / actual.len() as Real).sqrt()
}

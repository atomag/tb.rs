//! O10.6 full finite g-xTB SCF acceptance against the released x86 boundary.

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::calculator::Calculator;
use tb::xtb::calculator::XtbCalculator;

#[derive(Debug, Clone, Copy)]
struct MoleculeChargeCase {
    name: &'static str,
    elements: &'static [Element],
    positions_angstrom: &'static [[Real; 3]],
    reference_total_hartree: Real,
    reference_charges: &'static [Real],
    expected_iterations: usize,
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
    expected_iterations: 9,
    energy_tolerance_hartree: 2.0e-4,
    charge_rms_tolerance: 2.0e-4,
};

const CO2_LINEAR: MoleculeChargeCase = MoleculeChargeCase {
    name: "co2_linear",
    elements: &[Element::Carbon, Element::Oxygen, Element::Oxygen],
    positions_angstrom: &[[0.0, 0.0, 0.0], [1.160, 0.0, 0.0], [-1.160, 0.0, 0.0]],
    reference_total_hartree: -188.634_126_792_945,
    reference_charges: &[0.651_357_99, -0.325_679_00, -0.325_679_00],
    expected_iterations: 8,
    energy_tolerance_hartree: 2.0e-4,
    charge_rms_tolerance: 2.0e-4,
};

const NACL_236: MoleculeChargeCase = MoleculeChargeCase {
    name: "nacl_236",
    elements: &[Element::Sodium, Element::Chlorine],
    positions_angstrom: &[[0.0, 0.0, 0.0], [2.36, 0.0, 0.0]],
    reference_total_hartree: -622.542_649_630_685,
    reference_charges: &[0.770_699_90, -0.770_699_90],
    expected_iterations: 9,
    energy_tolerance_hartree: 2.0e-4,
    charge_rms_tolerance: 2.0e-4,
};

const H2S_BENT: MoleculeChargeCase = MoleculeChargeCase {
    name: "h2s_bent",
    elements: &[Element::Sulfur, Element::Hydrogen, Element::Hydrogen],
    positions_angstrom: &[[0.0, 0.0, 0.0], [0.0, 0.960, 0.960], [0.0, -0.960, 0.960]],
    reference_total_hartree: -399.366_369_919_530,
    reference_charges: &[-0.336_859_00, 0.168_429_00, 0.168_429_00],
    expected_iterations: 7,
    energy_tolerance_hartree: 2.0e-4,
    charge_rms_tolerance: 2.0e-4,
};

const SO2_BENT: MoleculeChargeCase = MoleculeChargeCase {
    name: "so2_bent",
    elements: &[Element::Sulfur, Element::Oxygen, Element::Oxygen],
    positions_angstrom: &[[0.0, 0.0, 0.0], [1.430, 0.0, 0.0], [-0.715, 1.238, 0.0]],
    reference_total_hartree: -548.650_953_212_819,
    reference_charges: &[0.683_536_00, -0.341_831_00, -0.341_705_00],
    expected_iterations: 8,
    energy_tolerance_hartree: 2.0e-4,
    charge_rms_tolerance: 2.0e-4,
};

const SF6_OCTA: MoleculeChargeCase = MoleculeChargeCase {
    name: "sf6_octa",
    elements: &[
        Element::Sulfur,
        Element::Fluorine,
        Element::Fluorine,
        Element::Fluorine,
        Element::Fluorine,
        Element::Fluorine,
        Element::Fluorine,
    ],
    positions_angstrom: &[
        [0.0, 0.0, 0.0],
        [1.560, 0.0, 0.0],
        [-1.560, 0.0, 0.0],
        [0.0, 1.560, 0.0],
        [0.0, -1.560, 0.0],
        [0.0, 0.0, 1.560],
        [0.0, 0.0, -1.560],
    ],
    reference_total_hartree: -997.346_301_563_899,
    reference_charges: &[
        1.569_838_00,
        -0.261_640_00,
        -0.261_640_00,
        -0.261_640_00,
        -0.261_640_00,
        -0.261_640_00,
        -0.261_640_00,
    ],
    expected_iterations: 8,
    energy_tolerance_hartree: 2.0e-4,
    charge_rms_tolerance: 2.0e-4,
};

const CASES: &[MoleculeChargeCase] = &[
    WATER_NORMAL,
    CO2_LINEAR,
    NACL_236,
    H2S_BENT,
    SO2_BENT,
    SF6_OCTA,
];

#[test]
fn o10_six_case_full_finite_scf_matches_released() {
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
        eprintln!(
            "O10.6 {}: iterations={} converged={} dE={:+.6e} charge_rms={:.6e}",
            case.name, result.iterations, result.converged, energy_delta, charge_delta
        );

        if !result.converged
            || result.iterations != case.expected_iterations
            || energy_delta.abs() > case.energy_tolerance_hartree
            || charge_delta > case.charge_rms_tolerance
        {
            failures.push(format!(
                "{}: converged={} iterations={} expected_iterations={}; total={:.12e} ref={:.12e} dE={:+.6e}; charge_rms={:.6e}; actual_q={:?}; ref_q={:?}",
                case.name,
                result.converged,
                result.iterations,
                case.expected_iterations,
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
    assert_eq!(CASES.len(), 6);
    assert!(CASES.iter().any(|case| case.name == "co2_linear"));
    assert!(CASES.iter().any(|case| case.name == "nacl_236"));
    assert!(CASES.iter().any(|case| case.name == "h2s_bent"));
    assert!(CASES.iter().any(|case| case.name == "so2_bent"));
    assert!(CASES.iter().any(|case| case.name == "sf6_octa"));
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

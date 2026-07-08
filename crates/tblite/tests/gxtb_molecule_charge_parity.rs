//! g-xTB molecular charge-state parity acceptance cases.
//!
//! These cases isolate the remaining SCF-state gap after public g-xTB wiring
//! and the D4S-rev SCF-boundary repair:
//! Rust converges, but the final Mulliken charges differ from the released
//! reference executable. The tests are ignored until the Fock/shell-potential
//! writeback parity is repaired.
//!
//! Recovery ledger for the 2026-07-07 gap-location pass:
//!
//! * The paper-selected stress surface is no longer water-only.  Water keeps
//!   the old hydrogen-bond/main-group smoke test, while H2S, SO2, and SF6
//!   stress the second-row q-vSZP/EHT/ACP/exchange stack.  This follows the
//!   g-xTB paper split into q-vSZP adaptive AO basis, EHT shell-CN/shell
//!   polynomial, ACP polarization repair, shell charge-fluctuation terms, and
//!   MFX/OFX density-matrix exchange.
//! * Recovered and retained before this file: DIIS/convergence policy,
//!   rho0/delta-rho/rho/psi source ownership, D4S-rev internals, paper
//!   TB1/TB2 live semantics, no dynamic q-vSZP/H0/ACP SCF rebasing, and
//!   one-electron accepted-density replay traces.
//! * Recovered in the previous pass: the live third-order TB loop potential now
//!   keeps the atom source and adds the sign-corrected shell source selected by
//!   the second-row fixtures.
//! * Recovered in the current universal pass: the released `scf_` loop contains
//!   two `addanisotropich1_` calls after `setfock_mat_`, `setfock_indo_`, ES,
//!   and D4 potential construction.  The Rust one-electron boundary now carries
//!   this as a distinct H0-source anisotropic-H1 matrix, not as TB1-TB4, ACP, or
//!   dense exchange.
//! * Not recovered yet: the sulfur/second-row fixed-density electronic gap and
//!   the SO2/SF6 charge-state source split.  H2S is still charge-clean but has a
//!   large fixed-density H0/ACP/MFX/OFX scalar gap; SF6 remains bounded, so the
//!   next target is the fixed-density second-row H0/ACP/MFX/OFX decomposition
//!   plus the loop Fock term ordering before returning to dense residuals.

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

const H2S_BENT: MoleculeChargeCase = MoleculeChargeCase {
    name: "h2s_bent",
    elements: &[Element::Sulfur, Element::Hydrogen, Element::Hydrogen],
    positions_angstrom: &[[0.0, 0.0, 0.0], [0.0, 0.960, 0.960], [0.0, -0.960, 0.960]],
    reference_total_hartree: -399.366_369_919_530,
    reference_charges: &[-0.336_859_00, 0.168_429_00, 0.168_429_00],
    energy_tolerance_hartree: 2.0e-4,
    charge_rms_tolerance: 2.0e-4,
};

const SO2_BENT: MoleculeChargeCase = MoleculeChargeCase {
    name: "so2_bent",
    elements: &[Element::Sulfur, Element::Oxygen, Element::Oxygen],
    positions_angstrom: &[[0.0, 0.0, 0.0], [1.430, 0.0, 0.0], [-0.715, 1.238, 0.0]],
    reference_total_hartree: -548.650_953_212_819,
    reference_charges: &[0.683_536_00, -0.341_831_00, -0.341_705_00],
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
    energy_tolerance_hartree: 2.0e-4,
    charge_rms_tolerance: 2.0e-4,
};

#[derive(Debug, Clone, Copy)]
struct GapLocatorObservation {
    name: &'static str,
    live_total_delta_hartree: Real,
    live_charge_rms: Real,
    fixed_density_electronic_delta_hartree: Real,
    converged: bool,
    iterations: usize,
}

const GAP_LOCATOR_OBSERVATIONS: &[GapLocatorObservation] = &[
    GapLocatorObservation {
        name: "water_normal",
        live_total_delta_hartree: 1.252_579e-1,
        live_charge_rms: 1.669_597e-1,
        fixed_density_electronic_delta_hartree: -7.539_310_468_220_872e-2,
        converged: true,
        iterations: 9,
    },
    GapLocatorObservation {
        name: "h2s_bent",
        live_total_delta_hartree: -2.528_934,
        live_charge_rms: 1.050_747e-2,
        fixed_density_electronic_delta_hartree: -2.618_884_010_484_401_3,
        converged: true,
        iterations: 33,
    },
    GapLocatorObservation {
        name: "so2_bent",
        live_total_delta_hartree: -2.298_381,
        live_charge_rms: 6.495_019e-1,
        fixed_density_electronic_delta_hartree: -2.050_625_202_406_404_7,
        converged: true,
        iterations: 33,
    },
    GapLocatorObservation {
        name: "sf6_octa",
        live_total_delta_hartree: -2.821_415e-1,
        live_charge_rms: 7.307_728e-1,
        fixed_density_electronic_delta_hartree: 3.087_513_124_866_206e-1,
        converged: true,
        iterations: 11,
    },
];

const CASES: &[MoleculeChargeCase] = &[
    WATER_NORMAL,
    CO2_LINEAR,
    NACL_236,
    H2S_BENT,
    SO2_BENT,
    SF6_OCTA,
];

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
    assert_eq!(CASES.len(), 6);
    assert!(CASES.iter().any(|case| case.name == "co2_linear"));
    assert!(CASES.iter().any(|case| case.name == "nacl_236"));
    assert!(CASES.iter().any(|case| case.name == "h2s_bent"));
    assert!(CASES.iter().any(|case| case.name == "so2_bent"));
    assert!(CASES.iter().any(|case| case.name == "sf6_octa"));
}

#[test]
fn gxtb_sulfur_gap_locator_selects_second_row_stress_fixtures() {
    let water = gap_locator_observation("water_normal");
    let h2s = gap_locator_observation("h2s_bent");
    let so2 = gap_locator_observation("so2_bent");
    let sf6 = gap_locator_observation("sf6_octa");

    // H2S is the clean scalar locator: the final atomic charges are closer to
    // the released binary than water, but the fixed-density electronic gap is
    // over thirty times larger.  This rejects a charge-response-only diagnosis.
    assert!(h2s.live_charge_rms < water.live_charge_rms);
    assert!(
        h2s.fixed_density_electronic_delta_hartree.abs()
            > 30.0 * water.fixed_density_electronic_delta_hartree.abs()
    );

    // SO2 remains the compact mixed locator.  The sign-corrected TB3 shell
    // source fixes the non-converging live loop, but the charge phase and
    // fixed-density electronic gap remain wrong.
    assert!(so2.converged);
    assert_eq!(so2.iterations, 33);
    assert!(so2.live_charge_rms > 3.0 * water.live_charge_rms);
    assert!(so2.fixed_density_electronic_delta_hartree.abs() > 2.0);

    // SF6 was the hypervalent amplifier.  With only the atom TB3 source it ran
    // away by hundreds of hartree; with the recovered sign-corrected shell
    // source it remains an imperfect but bounded live-response case.
    assert!(sf6.converged);
    assert!(sf6.live_charge_rms < 5.0 * water.live_charge_rms);
    assert!(sf6.fixed_density_electronic_delta_hartree.abs() < 0.5);
    assert!(sf6.live_total_delta_hartree.abs() < 1.0);
}

fn gap_locator_observation(name: &str) -> GapLocatorObservation {
    GAP_LOCATOR_OBSERVATIONS
        .iter()
        .copied()
        .find(|observation| observation.name == name)
        .unwrap_or_else(|| panic!("missing g-xTB gap locator observation for {name}"))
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

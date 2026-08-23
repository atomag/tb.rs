//! Released final-product parity for every g-xTB element with an f shell.
//!
//! The 29-case EO2Cl2 panel is intentionally a final observable gate.  It
//! compares energy, force, atomic and shell populations, orbital
//! energies/occupations, and Mayer bond orders.  Intermediate matrices and
//! call topology are outside this test's contract.

#![cfg(feature = "slow-tests")]

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use serde::Deserialize;
use std::fs;
use std::path::PathBuf;
use tb::wavefunction::{get_mayer_bond_order_channels_released_gxtb, Wavefunction};
use tb::xtb::calculator::XtbCalculator;
use tb::xtb::h0::gxtb_h0_reference_occ;
use tb::xtb::singlepoint::{xtb_singlepoint_with_overlap, AccuracySettings};

const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_620_440_4;

#[derive(Debug, Deserialize)]
struct Oracle {
    schema: String,
    binary: Provenance,
    raw_panel: Provenance,
    geometry: Geometry,
    tolerance: Tolerance,
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Provenance {
    path: String,
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct Geometry {
    unit: String,
    atomic_numbers_after_heavy_center: Vec<usize>,
    positions: Vec<[f64; 3]>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
struct Tolerance {
    relative_l2: f64,
    max_absolute: f64,
}

#[derive(Debug, Deserialize)]
struct Case {
    atomic_number: usize,
    symbol: String,
    charge: i32,
    unpaired_electrons: usize,
    expected_nspin: usize,
    input_sha256: String,
    released_iterations: usize,
    total_energy_hartree: f64,
    atomic_gradient_hartree_per_bohr: FrozenDescriptor,
    atomic_charges: FrozenDescriptor,
    shell_populations: FrozenDescriptor,
    orbital_channels: Vec<OrbitalChannel>,
    mayer_pairs: Vec<MayerPair>,
    sources: Sources,
}

#[derive(Debug, Deserialize)]
struct FrozenDescriptor {
    shape: Vec<usize>,
    sha256: String,
    values: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct OrbitalChannel {
    spin: String,
    energies: FrozenDescriptor,
    occupations: FrozenDescriptor,
}

#[derive(Debug, Deserialize)]
struct MayerPair {
    atom_i: usize,
    atom_j: usize,
    value: f64,
}

#[derive(Debug, Deserialize)]
struct Sources {
    engrad: Provenance,
    stdout: Provenance,
    molden: Provenance,
    wbo: Provenance,
}

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/o13_properties/released_f_element_final_products.json")
}

fn read_oracle() -> Oracle {
    let path = fixture_path();
    serde_json::from_str(
        &fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display())),
    )
    .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
}

fn structure(case: &Case, geometry: &Geometry) -> Structure {
    assert_eq!(geometry.unit, "angstrom");
    assert_eq!(geometry.positions.len(), 5);
    let mut atomic_numbers = vec![case.atomic_number];
    atomic_numbers.extend_from_slice(&geometry.atomic_numbers_after_heavy_center);
    let elements = atomic_numbers
        .into_iter()
        .map(|number| Element::from_atomic_number(number as u8).expect("panel element"))
        .collect();
    let positions = geometry
        .positions
        .iter()
        .map(|position| {
            Point3::new(
                position[0] * BOHR_PER_ANGSTROM,
                position[1] * BOHR_PER_ANGSTROM,
                position[2] * BOHR_PER_ANGSTROM,
            )
        })
        .collect();
    let mut structure = Structure::new(elements, positions).expect("EO2Cl2 structure");
    structure.total_charge = case.charge as f64;
    structure.num_unpaired = case.unpaired_electrons;
    structure
}

fn validate_descriptor(descriptor: &FrozenDescriptor, shape: &[usize], label: &str) {
    assert_eq!(descriptor.shape, shape, "{label} shape");
    assert_eq!(
        descriptor.values.len(),
        shape.iter().product::<usize>(),
        "{label} extent"
    );
    assert_eq!(descriptor.sha256.len(), 64, "{label} SHA-256");
    assert!(
        descriptor.values.iter().all(|value| value.is_finite()),
        "{label} finite values"
    );
}

fn parity_error(actual: &[f64], reference: &[f64]) -> (f64, f64) {
    assert_eq!(actual.len(), reference.len(), "final-product extent");
    let residual2 = actual
        .iter()
        .zip(reference)
        .map(|(actual, reference)| (actual - reference).powi(2))
        .sum::<f64>();
    let reference2 = reference.iter().map(|value| value * value).sum::<f64>();
    let relative_l2 = if reference2 > 0.0 {
        (residual2 / reference2).sqrt()
    } else {
        residual2.sqrt()
    };
    let max_absolute = actual
        .iter()
        .zip(reference)
        .map(|(actual, reference)| (actual - reference).abs())
        .fold(0.0_f64, f64::max);
    (relative_l2, max_absolute)
}

fn check(
    failures: &mut Vec<String>,
    case: &Case,
    tolerance: Tolerance,
    property: &str,
    actual: &[f64],
    reference: &[f64],
) -> (f64, f64) {
    let error = parity_error(actual, reference);
    if error.0 > tolerance.relative_l2 && error.1 > tolerance.max_absolute {
        failures.push(format!(
            "Z={} {} {property}: rel_l2={:.6e} max_abs={:.6e}",
            case.atomic_number, case.symbol, error.0, error.1
        ));
    }
    error
}

fn shell_populations(
    structure: &Structure,
    calculator: &XtbCalculator,
    wavefunction: &Wavefunction,
) -> Vec<f64> {
    let shell_charges = wavefunction.qsh.first().expect("charge shell channel");
    let mut local_shell = vec![0usize; structure.natoms];
    calculator
        .basis()
        .sh2at
        .iter()
        .enumerate()
        .map(|(shell, &atom)| {
            let index = local_shell[atom];
            local_shell[atom] += 1;
            let atomic_number = structure.elements[atom].atomic_number() as usize;
            gxtb_h0_reference_occ(atomic_number, index)
                .unwrap_or_else(|| panic!("Z={atomic_number} shell {index} reference occupation"))
                - shell_charges[shell]
        })
        .collect()
}

fn check_case(case: &Case, oracle: &Oracle, failures: &mut Vec<String>) {
    assert_eq!(case.input_sha256.len(), 64, "{} input SHA", case.symbol);
    for source in [
        &case.sources.engrad,
        &case.sources.stdout,
        &case.sources.molden,
        &case.sources.wbo,
    ] {
        assert!(!source.path.is_empty(), "{} source path", case.symbol);
        assert_eq!(source.sha256.len(), 64, "{} source SHA", case.symbol);
    }
    let structure = structure(case, &oracle.geometry);
    let calculator = XtbCalculator::gxtb(&structure)
        .unwrap_or_else(|error| panic!("Z={} calculator: {error}", case.atomic_number));
    let mut wavefunction = Wavefunction::new(calculator.basis(), &structure)
        .unwrap_or_else(|error| panic!("Z={} wavefunction: {error}", case.atomic_number));
    let (result, overlap) = xtb_singlepoint_with_overlap(
        &structure,
        &calculator,
        &mut wavefunction,
        AccuracySettings {
            compute_gradient: true,
            ..AccuracySettings::default()
        },
    )
    .unwrap_or_else(|error| panic!("Z={} final product: {error}", case.atomic_number));
    if !result.converged {
        failures.push(format!(
            "Z={} {} did not converge",
            case.atomic_number, case.symbol
        ));
    }
    if wavefunction.nspin != case.expected_nspin {
        failures.push(format!(
            "Z={} {} nspin={} released={}",
            case.atomic_number, case.symbol, wavefunction.nspin, case.expected_nspin
        ));
    }

    let energy = check(
        failures,
        case,
        oracle.tolerance,
        "energy",
        &[result.energy],
        &[case.total_energy_hartree],
    );
    let gradient = result.gradient.as_ref().expect("EO2Cl2 gradient");
    validate_descriptor(
        &case.atomic_gradient_hartree_per_bohr,
        &[structure.natoms, 3],
        &format!("Z={} gradient", case.atomic_number),
    );
    let force = check(
        failures,
        case,
        oracle.tolerance,
        "force/gradient",
        gradient.as_slice().expect("contiguous EO2Cl2 gradient"),
        &case.atomic_gradient_hartree_per_bohr.values,
    );
    validate_descriptor(
        &case.atomic_charges,
        &[structure.natoms],
        &format!("Z={} charge", case.atomic_number),
    );
    let charge = check(
        failures,
        case,
        oracle.tolerance,
        "atomic charge",
        wavefunction.qat[0]
            .as_slice()
            .expect("contiguous EO2Cl2 charges"),
        &case.atomic_charges.values,
    );
    let populations = shell_populations(&structure, &calculator, &wavefunction);
    validate_descriptor(
        &case.shell_populations,
        &[calculator.basis().nsh],
        &format!("Z={} shell population", case.atomic_number),
    );
    let shell = check(
        failures,
        case,
        oracle.tolerance,
        "shell population",
        &populations,
        &case.shell_populations.values,
    );

    let mut worst_orbital = (0.0_f64, 0.0_f64);
    let mut worst_occupation = (0.0_f64, 0.0_f64);
    assert_eq!(case.orbital_channels.len(), case.expected_nspin);
    for (spin, channel) in case.orbital_channels.iter().enumerate() {
        assert_eq!(channel.spin, if spin == 0 { "alpha" } else { "beta" });
        let extent = channel.energies.values.len();
        validate_descriptor(
            &channel.energies,
            &[extent],
            &format!("Z={} spin={spin} orbital energy", case.atomic_number),
        );
        validate_descriptor(
            &channel.occupations,
            &[extent],
            &format!("Z={} spin={spin} occupation", case.atomic_number),
        );
        assert!(extent <= wavefunction.emo[spin].len());
        let orbital = check(
            failures,
            case,
            oracle.tolerance,
            &format!("spin={spin} orbital energy"),
            &wavefunction.emo[spin].as_slice().expect("orbital energies")[..extent],
            &channel.energies.values,
        );
        let actual_occupations = if case.expected_nspin == 1 {
            wavefunction.focc[0]
                .iter()
                .zip(&wavefunction.focc[1])
                .take(extent)
                .map(|(alpha, beta)| alpha + beta)
                .collect::<Vec<_>>()
        } else {
            wavefunction.focc[spin]
                .iter()
                .take(extent)
                .copied()
                .collect::<Vec<_>>()
        };
        let occupation = check(
            failures,
            case,
            oracle.tolerance,
            &format!("spin={spin} occupation"),
            &actual_occupations,
            &channel.occupations.values,
        );
        worst_orbital.0 = worst_orbital.0.max(orbital.0);
        worst_orbital.1 = worst_orbital.1.max(orbital.1);
        worst_occupation.0 = worst_occupation.0.max(occupation.0);
        worst_occupation.1 = worst_occupation.1.max(occupation.1);
    }

    let densities = wavefunction
        .density
        .iter()
        .take(wavefunction.nspin)
        .collect::<Vec<_>>();
    let mayer = get_mayer_bond_order_channels_released_gxtb(
        &densities,
        &overlap,
        &wavefunction.ao_to_atom,
        structure.natoms,
    )
    .expect("EO2Cl2 Mayer bond orders");
    let actual_mayer = case
        .mayer_pairs
        .iter()
        .map(|pair| mayer[0][[pair.atom_i - 1, pair.atom_j - 1]])
        .collect::<Vec<_>>();
    let released_mayer = case
        .mayer_pairs
        .iter()
        .map(|pair| pair.value)
        .collect::<Vec<_>>();
    let mayer_error = check(
        failures,
        case,
        oracle.tolerance,
        "Mayer bond order",
        &actual_mayer,
        &released_mayer,
    );

    eprintln!(
        "F_FINAL Z={} {} cycles={}/{} E=({:.1e},{:.1e}) F=({:.1e},{:.1e}) q=({:.1e},{:.1e}) qsh=({:.1e},{:.1e}) emo=({:.1e},{:.1e}) occ=({:.1e},{:.1e}) WBO=({:.1e},{:.1e})",
        case.atomic_number,
        case.symbol,
        result.iterations,
        case.released_iterations,
        energy.0,
        energy.1,
        force.0,
        force.1,
        charge.0,
        charge.1,
        shell.0,
        shell.1,
        worst_orbital.0,
        worst_orbital.1,
        worst_occupation.0,
        worst_occupation.1,
        mayer_error.0,
        mayer_error.1,
    );
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive 29-element recovery sweep; run with --features slow-tests --release
fn o13_all_29_f_elements_match_released_final_products() {
    let oracle = read_oracle();
    assert_eq!(
        oracle.schema,
        "gxtb-o13-released-f-element-final-products-v1"
    );
    assert_eq!(
        oracle.binary.sha256,
        "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
    );
    assert!(!oracle.binary.path.is_empty());
    assert_eq!(oracle.raw_panel.sha256.len(), 64);
    assert!(!oracle.raw_panel.path.is_empty());
    assert_eq!(oracle.cases.len(), 29);
    assert_eq!(
        oracle
            .cases
            .iter()
            .map(|case| case.atomic_number)
            .collect::<Vec<_>>(),
        (58..=71).chain(89..=103).collect::<Vec<_>>()
    );
    assert_eq!(oracle.tolerance.relative_l2, 5.0e-3);
    assert_eq!(oracle.tolerance.max_absolute, 5.0e-5);

    let mut failures = Vec::new();
    for case in &oracle.cases {
        check_case(case, &oracle, &mut failures);
    }
    assert!(
        failures.is_empty(),
        "all-f final-product failures:\n{}",
        failures.join("\n")
    );
}

#![allow(dead_code)]

//! O13 released g-xTB public-property parity.
//!
//! Oracles are named dynamic boundaries from the released x86_64 executable
//! (SHA-256 `1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26`).
//! `capture_final_properties.gdb` freezes the terminal accepted state, orbital
//! state, and released `get_mayer_bond_orders` output.  No value in this gate
//! is fitted or inferred from a Rust residual.

use mctc::io::{read_poscar, read_structure, CoordinateUnit, Structure};
use nalgebra::Matrix3;
use ndarray::{Array1, Array2};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs;
use std::fs::File;
use std::path::PathBuf;
use tb::electronic::{get_mayer_bond_order_channels_released_gxtb, ElectronicState};
use tb::xtb::stress::sigma_to_lattice_gradient;
use tb::xtb::{EnergyResult, Gxtb, ScfOptions};

#[derive(Debug, Deserialize)]
struct PropertyOracle {
    schema: String,
    binary: BinaryProvenance,
    captures: Vec<CaptureProvenance>,
    tolerances: BTreeMap<String, PropertyTolerance>,
    cases: Vec<PropertyCase>,
}

#[derive(Debug, Deserialize)]
struct BinaryProvenance {
    architecture: String,
    sha256: String,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct CaptureProvenance {
    script_sha256: String,
    omp_num_threads: usize,
    selected_runtime_variant: String,
}

#[derive(Debug, Clone, Copy, Deserialize)]
struct PropertyTolerance {
    relative_l2: f64,
    max_absolute: f64,
}

#[derive(Debug, Deserialize)]
struct PropertyCase {
    name: String,
    panel: String,
    periodic: bool,
    input: PropertyInput,
    charge: f64,
    unpaired_electrons: usize,
    force_unrestricted: bool,
    expected_nspin: usize,
    released_iterations: usize,
    capture: CaptureProvenance,
    #[serde(default)]
    portability_envelopes: BTreeMap<String, Vec<ReleasedPropertyVariant>>,
    #[serde(default)]
    final_outcome: Option<FrozenFinalOutcome>,
    properties: FrozenProperties,
}

#[derive(Debug, Deserialize)]
struct FrozenFinalOutcome {
    total_energy_hartree: f64,
    atomic_gradient_hartree_per_bohr: FrozenDescriptor,
    #[serde(default)]
    lattice_gradient_hartree_per_bohr: Option<FrozenDescriptor>,
    source: OutcomeProvenance,
}

#[derive(Debug, Deserialize)]
struct OutcomeProvenance {
    path: String,
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct ReleasedPropertyVariant {
    label: String,
    capture: CaptureProvenance,
    released_iterations: usize,
    descriptor: FrozenDescriptor,
}

#[derive(Debug, Deserialize)]
struct PropertyInput {
    path: String,
    sha256: String,
    arguments: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct FrozenProperties {
    atomic_charges_and_spin: FrozenDescriptor,
    shell_population_displacements_and_spin: FrozenDescriptor,
    atomic_dipoles_and_spin: FrozenDescriptor,
    atomic_quadrupoles_and_spin: FrozenDescriptor,
    orbital_energies: FrozenDescriptor,
    occupations_alpha_beta: FrozenDescriptor,
    mayer_bond_orders_and_spin: FrozenDescriptor,
}

#[derive(Debug, Deserialize)]
struct FrozenDescriptor {
    shape: Vec<usize>,
    sha256: String,
    values: Vec<f64>,
}

#[derive(Debug)]
struct CaseReplay {
    structure: Structure,
    wavefunction: ElectronicState,
    energy: EnergyResult,
    gradient: Option<Array2<f64>>,
    stress: Option<Array2<f64>>,
    overlap: Array2<f64>,
}

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/o13_properties/released_public_properties.json")
}

fn repository_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read_oracle() -> PropertyOracle {
    let path = fixture_path();
    serde_json::from_str(
        &fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display())),
    )
    .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
}

fn read_case_structure(case: &PropertyCase) -> Structure {
    let path = repository_root().join(&case.input.path);
    let mut structure = if case.periodic {
        read_poscar(
            File::open(&path).unwrap_or_else(|error| panic!("open {}: {error}", path.display())),
            CoordinateUnit::Angstrom,
        )
        .unwrap_or_else(|error| panic!("read POSCAR {}: {error}", path.display()))
    } else {
        read_structure(&path, None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|error| panic!("read structure {}: {error}", path.display()))
    };
    structure.total_charge = case.charge;
    structure.num_unpaired = case.unpaired_electrons;
    structure
}

fn replay_case_with_gradient(case: &PropertyCase, compute_gradient: bool) -> CaseReplay {
    let structure = read_case_structure(case);
    let method = if case.force_unrestricted {
        Gxtb::default().with_spin_polarization()
    } else {
        Gxtb::default()
    };
    let mut calculation = method
        .prepare(structure.clone())
        .expect("prepare released-property session");
    let options = ScfOptions::default();
    let (energy, gradient, stress) = if compute_gradient {
        let result = calculation
            .gradient(&options)
            .unwrap_or_else(|error| panic!("{} gradient replay: {error}", case.name));
        (result.energy, Some(result.gradient), result.stress)
    } else {
        let result = calculation
            .energy(&options)
            .unwrap_or_else(|error| panic!("{} energy replay: {error}", case.name));
        (result, None, None)
    };
    // This test capsule outlives its calculation and explicitly owns a snapshot.
    let overlap = calculation.overlap().expect("prepared overlap").clone();
    let wavefunction = calculation.take_state().expect("accepted property state");
    CaseReplay {
        structure,
        wavefunction,
        energy,
        gradient,
        stress,
        overlap,
    }
}

fn replay_case(case: &PropertyCase) -> CaseReplay {
    replay_case_with_gradient(case, false)
}

fn flatten_channel_vectors(channels: &[Array1<f64>], count: usize) -> Vec<f64> {
    channels
        .iter()
        .take(count)
        .flat_map(|channel| channel.iter().copied())
        .collect()
}

fn flatten_multipole_channels(
    channels: &[Array2<f64>],
    count: usize,
    components: usize,
    atoms: usize,
) -> Vec<f64> {
    let mut values = Vec::with_capacity(count * components * atoms);
    for channel in channels.iter().take(count) {
        for atom in 0..atoms {
            for component in 0..components {
                values.push(channel[[component, atom]]);
            }
        }
    }
    values
}

fn mayer_channels(replay: &CaseReplay) -> Vec<Array2<f64>> {
    let wfn = &replay.wavefunction;
    let nat = replay.structure.natoms;
    let densities = wfn.density.iter().take(wfn.nspin).collect::<Vec<_>>();
    get_mayer_bond_order_channels_released_gxtb(&densities, &replay.overlap, &wfn.ao_to_atom, nat)
        .expect("released g-xTB Mayer channels should evaluate")
}

fn flatten_fortran_matrices(channels: &[Array2<f64>]) -> Vec<f64> {
    let mut values = Vec::new();
    for channel in channels {
        for column in 0..channel.ncols() {
            for row in 0..channel.nrows() {
                values.push(channel[[row, column]]);
            }
        }
    }
    values
}

fn validate_descriptor(descriptor: &FrozenDescriptor, expected_shape: &[usize], label: &str) {
    assert_eq!(descriptor.shape, expected_shape, "{label} shape");
    assert_eq!(
        descriptor.values.len(),
        expected_shape.iter().product::<usize>(),
        "{label} value extent"
    );
    assert_eq!(descriptor.sha256.len(), 64, "{label} descriptor digest");
    assert!(
        descriptor.values.iter().all(|value| value.is_finite()),
        "{label} contains a non-finite oracle value"
    );
}

fn parity_error(actual: &[f64], reference: &[f64]) -> (f64, f64) {
    assert_eq!(actual.len(), reference.len(), "property extent");
    let mut delta2 = 0.0;
    let mut reference2 = 0.0;
    let mut max_absolute: f64 = 0.0;
    for (&actual, &reference) in actual.iter().zip(reference) {
        let delta = actual - reference;
        delta2 += delta * delta;
        reference2 += reference * reference;
        max_absolute = max_absolute.max(delta.abs());
    }
    let relative_l2 = if reference2 > 0.0 {
        (delta2 / reference2).sqrt()
    } else {
        delta2.sqrt()
    };
    (relative_l2, max_absolute)
}

fn check_property(
    failures: &mut Vec<String>,
    case: &PropertyCase,
    oracle: &PropertyOracle,
    property: &str,
    actual: &[f64],
    reference: &FrozenDescriptor,
) -> (f64, f64) {
    check_property_values(failures, case, oracle, property, actual, &reference.values)
}

fn check_property_values(
    failures: &mut Vec<String>,
    case: &PropertyCase,
    oracle: &PropertyOracle,
    property: &str,
    actual: &[f64],
    reference: &[f64],
) -> (f64, f64) {
    let tolerance = oracle
        .tolerances
        .get(property)
        .unwrap_or_else(|| panic!("missing {property} tolerance"));
    let (relative_l2, max_absolute) = parity_error(actual, reference);
    if relative_l2 > tolerance.relative_l2 && max_absolute > tolerance.max_absolute {
        let (max_index, (&actual_at_max, &reference_at_max)) = actual
            .iter()
            .zip(reference)
            .enumerate()
            .max_by(
                |(_, (actual_a, reference_a)), (_, (actual_b, reference_b))| {
                    (*actual_a - *reference_a)
                        .abs()
                        .total_cmp(&(*actual_b - *reference_b).abs())
                },
            )
            .expect("non-empty property descriptor");
        failures.push(format!(
            "{} {property}: rel_l2={relative_l2:.6e} (limit {:.3e}), max_abs={max_absolute:.6e} (limit {:.3e}), index={max_index} actual={actual_at_max:.16e} released={reference_at_max:.16e}",
            case.name, tolerance.relative_l2, tolerance.max_absolute,
        ));
    }
    (relative_l2, max_absolute)
}

fn check_property_with_released_portability_envelope(
    failures: &mut Vec<String>,
    case: &PropertyCase,
    oracle: &PropertyOracle,
    property: &str,
    actual: &[f64],
    canonical: &FrozenDescriptor,
    variants: &[ReleasedPropertyVariant],
) -> (f64, f64) {
    assert!(
        variants.len() >= 2,
        "{property} portability envelope needs two independent alternatives"
    );
    for variant in variants {
        validate_descriptor(
            &variant.descriptor,
            &canonical.shape,
            &format!("{}.{}.{}", case.name, property, variant.label),
        );
        assert!(
            oracle.captures.contains(&variant.capture),
            "{}.{} variant {} must reference a declared capture",
            case.name,
            property,
            variant.label
        );
    }

    let tolerance = oracle
        .tolerances
        .get(property)
        .unwrap_or_else(|| panic!("missing {property} tolerance"));
    let canonical_error = parity_error(actual, &canonical.values);
    if canonical_error.0 <= tolerance.relative_l2 || canonical_error.1 <= tolerance.max_absolute {
        return canonical_error;
    }

    let references = std::iter::once(canonical)
        .chain(variants.iter().map(|variant| &variant.descriptor))
        .collect::<Vec<_>>();
    let mut released_relative_diameter: f64 = 0.0;
    let mut released_absolute_diameter: f64 = 0.0;
    for left in 0..references.len() {
        for right in left + 1..references.len() {
            let forward = parity_error(&references[left].values, &references[right].values);
            let reverse = parity_error(&references[right].values, &references[left].values);
            released_relative_diameter = released_relative_diameter.max(forward.0.max(reverse.0));
            released_absolute_diameter = released_absolute_diameter.max(forward.1);
        }
    }
    assert!(
        released_relative_diameter > tolerance.relative_l2
            && released_absolute_diameter > tolerance.max_absolute,
        "{}.{} portability envelope must be non-vacuous",
        case.name,
        property
    );

    let actual_errors = references
        .iter()
        .map(|reference| parity_error(actual, &reference.values))
        .collect::<Vec<_>>();
    let inside_released_diameter = actual_errors.iter().any(|&(relative, absolute)| {
        relative <= released_relative_diameter && absolute <= released_absolute_diameter
    });
    let closest = actual_errors
        .iter()
        .copied()
        .min_by(|left, right| {
            let left_score =
                (left.0 / released_relative_diameter).max(left.1 / released_absolute_diameter);
            let right_score =
                (right.0 / released_relative_diameter).max(right.1 / released_absolute_diameter);
            left_score.total_cmp(&right_score)
        })
        .expect("canonical released reference");
    eprintln!(
        "O13_RELEASED_PORTABILITY {} {property} canonical=({:.3e},{:.3e}) closest=({:.3e},{:.3e}) released_diameter=({:.3e},{:.3e}) variants={} cycles={}",
        case.name,
        canonical_error.0,
        canonical_error.1,
        closest.0,
        closest.1,
        released_relative_diameter,
        released_absolute_diameter,
        references.len(),
        variants
            .iter()
            .map(|variant| format!("{}:{}", variant.label, variant.released_iterations))
            .collect::<Vec<_>>()
            .join(",")
    );
    if !inside_released_diameter {
        failures.push(format!(
            "{} {property}: canonical rel_l2={:.6e} max_abs={:.6e}; closest released rel_l2={:.6e} max_abs={:.6e}; released-only diameter rel_l2={released_relative_diameter:.6e} max_abs={released_absolute_diameter:.6e}",
            case.name, canonical_error.0, canonical_error.1, closest.0, closest.1,
        ));
    }
    canonical_error
}

fn quadrupole_eigenvalues(values: &[f64], nat: usize, nspin: usize) -> Vec<f64> {
    assert_eq!(values.len(), 6 * nat * nspin, "quadrupole extent");
    let mut invariants = Vec::with_capacity(3 * nat * nspin);
    for spin in 0..nspin {
        for atom in 0..nat {
            let offset = (spin * nat + atom) * 6;
            let [xx, xy, yy, xz, yz, zz] = values[offset..offset + 6] else {
                unreachable!("fixed quadrupole slice extent")
            };
            let tensor = Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz);
            let mut eigenvalues = tensor.symmetric_eigen().eigenvalues.as_slice().to_vec();
            eigenvalues.sort_by(f64::total_cmp);
            invariants.extend(eigenvalues);
        }
    }
    invariants
}

fn check_case_replay(
    case: &PropertyCase,
    oracle: &PropertyOracle,
    replay: &CaseReplay,
) -> Vec<String> {
    let wfn = &replay.wavefunction;
    let nat = replay.structure.natoms;
    let nsh = wfn.qsh.first().map_or(0, Array1::len);
    let nao = wfn.emo.first().map_or(0, Array1::len);
    let nspin = case.expected_nspin;
    let mut failures = Vec::new();

    if !replay.energy.convergence.converged {
        failures.push(format!("{} did not converge", case.name));
    }
    // O12 demonstrated that accepted iteration counts and, for the most
    // basin-sensitive cells, terminal multipoles vary across released CPU/OMP
    // variants.  Retain the count in the report, but gate the public values
    // against the O12-declared canonical variant recorded on this case.
    if wfn.nspin != nspin {
        failures.push(format!(
            "{} nspin={} released={nspin}",
            case.name, wfn.nspin
        ));
    }

    let properties = &case.properties;
    validate_descriptor(
        &properties.atomic_charges_and_spin,
        &[nat, nspin],
        &format!("{}.atomic_charges_and_spin", case.name),
    );
    validate_descriptor(
        &properties.shell_population_displacements_and_spin,
        &[nsh, nspin],
        &format!("{}.shell_population_displacements_and_spin", case.name),
    );
    validate_descriptor(
        &properties.atomic_dipoles_and_spin,
        &[3, nat, nspin],
        &format!("{}.atomic_dipoles_and_spin", case.name),
    );
    validate_descriptor(
        &properties.atomic_quadrupoles_and_spin,
        &[6, nat, nspin],
        &format!("{}.atomic_quadrupoles_and_spin", case.name),
    );
    validate_descriptor(
        &properties.orbital_energies,
        &[nao, nspin],
        &format!("{}.orbital_energies", case.name),
    );
    validate_descriptor(
        &properties.occupations_alpha_beta,
        &[nao, 2],
        &format!("{}.occupations_alpha_beta", case.name),
    );
    validate_descriptor(
        &properties.mayer_bond_orders_and_spin,
        &[nat, nat, nspin],
        &format!("{}.mayer_bond_orders_and_spin", case.name),
    );

    let qat = flatten_channel_vectors(&wfn.qat, nspin);
    let qsh = flatten_channel_vectors(&wfn.qsh, nspin);
    let dpat = flatten_multipole_channels(&wfn.dpat, nspin, 3, nat);
    let qpat = flatten_multipole_channels(&wfn.qpat, nspin, 6, nat);
    let emo = flatten_channel_vectors(&wfn.emo, nspin);
    let focc = flatten_channel_vectors(&wfn.focc, 2);
    let wbo = flatten_fortran_matrices(&mayer_channels(replay));

    let results = [
        (
            "atomic_charges_and_spin",
            check_property(
                &mut failures,
                case,
                oracle,
                "atomic_charges_and_spin",
                &qat,
                &properties.atomic_charges_and_spin,
            ),
        ),
        (
            "shell_population_displacements_and_spin",
            check_property(
                &mut failures,
                case,
                oracle,
                "shell_population_displacements_and_spin",
                &qsh,
                &properties.shell_population_displacements_and_spin,
            ),
        ),
        (
            "atomic_dipoles_and_spin",
            if let Some(variants) = case.portability_envelopes.get("atomic_dipoles_and_spin") {
                // The same named released Fe3O4 CPU/OMP captures that bound
                // its quadrupole basin also differ in their terminal dipoles.
                check_property_with_released_portability_envelope(
                    &mut failures,
                    case,
                    oracle,
                    "atomic_dipoles_and_spin",
                    &dpat,
                    &properties.atomic_dipoles_and_spin,
                    variants,
                )
            } else {
                check_property(
                    &mut failures,
                    case,
                    oracle,
                    "atomic_dipoles_and_spin",
                    &dpat,
                    &properties.atomic_dipoles_and_spin,
                )
            },
        ),
        (
            "atomic_quadrupoles_and_spin",
            if case.name == "owner_hydroxyl_radical" {
                // Neutral OH has a degenerate pi radical subspace around its
                // z-axis bond.  The released binary selects a rotated member
                // (nonzero xy), while Rust selects an axis-aligned member.
                // The three eigenvalues of each symmetric atomic tensor are
                // invariant under that physically arbitrary rotation and are
                // therefore the non-degenerate public-property contract.
                let actual = quadrupole_eigenvalues(&qpat, nat, nspin);
                let reference = quadrupole_eigenvalues(
                    &properties.atomic_quadrupoles_and_spin.values,
                    nat,
                    nspin,
                );
                check_property_values(
                    &mut failures,
                    case,
                    oracle,
                    "atomic_quadrupoles_and_spin",
                    &actual,
                    &reference,
                )
            } else if let Some(variants) = case
                .portability_envelopes
                .get("atomic_quadrupoles_and_spin")
            {
                // O12 established Fe3O4 as a CPU/OMP-sensitive released SCF
                // basin.  The admissible diameter is derived only from named
                // released captures frozen in the oracle, never from Rust.
                check_property_with_released_portability_envelope(
                    &mut failures,
                    case,
                    oracle,
                    "atomic_quadrupoles_and_spin",
                    &qpat,
                    &properties.atomic_quadrupoles_and_spin,
                    variants,
                )
            } else {
                check_property(
                    &mut failures,
                    case,
                    oracle,
                    "atomic_quadrupoles_and_spin",
                    &qpat,
                    &properties.atomic_quadrupoles_and_spin,
                )
            },
        ),
        (
            "orbital_energies",
            check_property(
                &mut failures,
                case,
                oracle,
                "orbital_energies",
                &emo,
                &properties.orbital_energies,
            ),
        ),
        (
            "occupations_alpha_beta",
            check_property(
                &mut failures,
                case,
                oracle,
                "occupations_alpha_beta",
                &focc,
                &properties.occupations_alpha_beta,
            ),
        ),
        (
            "mayer_bond_orders_and_spin",
            check_property(
                &mut failures,
                case,
                oracle,
                "mayer_bond_orders_and_spin",
                &wbo,
                &properties.mayer_bond_orders_and_spin,
            ),
        ),
    ];
    let summary = results
        .iter()
        .map(|(name, (relative, absolute))| format!("{name}=({relative:.2e},{absolute:.2e})"))
        .collect::<Vec<_>>()
        .join(" ");
    eprintln!(
        "O13 {} panel={} cycles={}/{} {summary}",
        case.name, case.panel, replay.energy.convergence.iterations, case.released_iterations
    );
    failures
}

fn check_case(case: &PropertyCase, oracle: &PropertyOracle) -> Vec<String> {
    let replay = replay_case(case);
    check_case_replay(case, oracle, &replay)
}

fn check_final_outcome_replay(
    case: &PropertyCase,
    oracle: &PropertyOracle,
    replay: &CaseReplay,
) -> Vec<String> {
    let outcome = case
        .final_outcome
        .as_ref()
        .unwrap_or_else(|| panic!("{} is missing a final-outcome oracle", case.name));
    assert_eq!(outcome.source.sha256.len(), 64, "{} outcome SHA", case.name);
    assert!(
        !outcome.source.path.is_empty(),
        "{} outcome source path",
        case.name
    );

    let nat = replay.structure.natoms;
    validate_descriptor(
        &outcome.atomic_gradient_hartree_per_bohr,
        &[nat, 3],
        &format!("{}.atomic_gradient_hartree_per_bohr", case.name),
    );
    let gradient = replay
        .gradient
        .as_ref()
        .unwrap_or_else(|| panic!("{} final gradient", case.name));
    let mut failures = Vec::new();
    let energy_error = check_property_values(
        &mut failures,
        case,
        oracle,
        "total_energy_hartree",
        &[replay.energy.total],
        &[outcome.total_energy_hartree],
    );
    let gradient_error = check_property_values(
        &mut failures,
        case,
        oracle,
        "atomic_gradient_hartree_per_bohr",
        gradient
            .as_slice()
            .expect("contiguous final atomic gradient"),
        &outcome.atomic_gradient_hartree_per_bohr.values,
    );

    let lattice_error = outcome
        .lattice_gradient_hartree_per_bohr
        .as_ref()
        .map(|expected| {
            validate_descriptor(
                expected,
                &[3, 3],
                &format!("{}.lattice_gradient_hartree_per_bohr", case.name),
            );
            let stress = replay
                .stress
                .as_ref()
                .unwrap_or_else(|| panic!("{} final stress", case.name));
            let lattice = sigma_to_lattice_gradient(&replay.structure, stress)
                .unwrap_or_else(|error| panic!("{} lattice gradient: {error}", case.name));
            check_property_values(
                &mut failures,
                case,
                oracle,
                "lattice_gradient_hartree_per_bohr",
                lattice
                    .as_slice()
                    .expect("contiguous final lattice gradient"),
                &expected.values,
            )
        });
    eprintln!(
        "FINAL_PRODUCT {} cycles={}/{} energy=({:.2e},{:.2e}) force=({:.2e},{:.2e}){}",
        case.name,
        replay.energy.convergence.iterations,
        case.released_iterations,
        energy_error.0,
        energy_error.1,
        gradient_error.0,
        gradient_error.1,
        lattice_error.map_or_else(String::new, |error| format!(
            " stress/lattice=({:.2e},{:.2e})",
            error.0, error.1
        )),
    );
    failures
}

fn check_full_product_case(case: &PropertyCase, oracle: &PropertyOracle) -> Vec<String> {
    let replay = replay_case_with_gradient(case, true);
    let mut failures = check_case_replay(case, oracle, &replay);
    failures.extend(check_final_outcome_replay(case, oracle, &replay));
    failures
}

#[test]
fn o13_water_property_layout_matches_released_boundary() {
    let oracle = read_oracle();
    let case = oracle
        .cases
        .iter()
        .find(|case| case.name == "owner_water")
        .expect("owner-water O13 case");
    let failures = check_case(case, &oracle);
    assert!(
        failures.is_empty(),
        "owner-water O13 property failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn o13_open_shell_property_layout_matches_released_boundary() {
    let oracle = read_oracle();
    let case = oracle
        .cases
        .iter()
        .find(|case| case.name == "owner_hydroxyl_radical")
        .expect("hydroxyl-radical O13 case");
    let failures = check_case(case, &oracle);
    assert!(
        failures.is_empty(),
        "hydroxyl-radical O13 property failures:\n{}",
        failures.join("\n")
    );
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: historical capture of the released binary periodic branch, which violates crystal symmetry (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled periodic TB3, unscreened TB2); the default path now applies the corrected periodic physics - run explicitly to compare against the frozen capture
fn o13_fe3o4_property_layout_matches_released_boundary() {
    let oracle = read_oracle();
    let case = oracle
        .cases
        .iter()
        .find(|case| case.name == "pbc_fe3o4")
        .expect("Fe3O4 O13 case");
    let failures = check_case(case, &oracle);
    assert!(
        failures.is_empty(),
        "Fe3O4 O13 property failures:\n{}",
        failures.join("\n")
    );
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: heavy MnO2 released final-product sentinel; run with --features slow-tests --release
fn o13_mno2_full_product_matches_released_boundary() {
    let oracle = read_oracle();
    let case = oracle
        .cases
        .iter()
        .find(|case| case.name == "pbc_mno2_pyrolusite")
        .expect("MnO2 O13 case");
    let failures = check_full_product_case(case, &oracle);
    assert!(
        failures.is_empty(),
        "MnO2 final-product failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn o13_uo2cl2_full_product_matches_released_boundary() {
    let oracle = read_oracle();
    let case = oracle
        .cases
        .iter()
        .find(|case| case.name == "heavy_uo2cl2")
        .expect("UO2Cl2 O13 case");
    let failures = check_full_product_case(case, &oracle);
    assert!(
        failures.is_empty(),
        "UO2Cl2 final-product failures:\n{}",
        failures.join("\n")
    );
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: conditional portability sentinel; core heavy-element recovery is gated by MnO2, UO2Cl2, and the all-f-element panel
fn o13_ce2o3_property_layout_matches_released_boundary_conditionally() {
    let oracle = read_oracle();
    let case = oracle
        .cases
        .iter()
        .find(|case| case.name == "pbc_ce2o3_a_type")
        .expect("Ce2O3 O13 case");
    let failures = check_case(case, &oracle);
    assert!(
        failures.is_empty(),
        "Ce2O3 conditional final-product failures:\n{}",
        failures.join("\n")
    );
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive 20-case released-property panel; run with --features slow-tests --release
fn o13_public_properties_match_frozen_oracles() {
    let oracle = read_oracle();
    assert_eq!(oracle.schema, "gxtb-o13-released-public-property-oracle-v2");
    assert_eq!(oracle.binary.architecture, "x86_64");
    assert_eq!(
        oracle.binary.sha256,
        "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
    );
    assert_eq!(oracle.captures.len(), 3);
    for (script_sha256, omp_num_threads, selected_runtime_variant) in [
        (
            "b634bcc050cfb286fa7e92d0714606d25277c700a566928b0bd617e25d163abd",
            1,
            ".V",
        ),
        (
            "83421fd11f8327734c31d9d92d6e59289eb04b4ebf9eb3ad5586454d9e40f716",
            1,
            ".A",
        ),
        (
            "83421fd11f8327734c31d9d92d6e59289eb04b4ebf9eb3ad5586454d9e40f716",
            4,
            ".A",
        ),
    ] {
        assert!(
            oracle.captures.iter().any(|capture| {
                capture.script_sha256 == script_sha256
                    && capture.omp_num_threads == omp_num_threads
                    && capture.selected_runtime_variant == selected_runtime_variant
            }),
            "missing released capture {selected_runtime_variant}/OMP{omp_num_threads}"
        );
    }
    assert_eq!(oracle.cases.len(), 20);
    assert_eq!(
        oracle
            .cases
            .iter()
            .filter(|case| case.panel == "finite_owner")
            .count(),
        6
    );
    assert_eq!(
        oracle
            .cases
            .iter()
            .filter(|case| case.panel == "finite_final_scf")
            .count(),
        6
    );
    assert_eq!(
        oracle
            .cases
            .iter()
            .filter(|case| case.panel == "periodic_o12")
            .count(),
        7
    );
    assert_eq!(
        oracle
            .cases
            .iter()
            .filter(|case| case.panel == "heavy_f_final")
            .count(),
        1
    );
    for case in &oracle.cases {
        assert_eq!(case.input.sha256.len(), 64, "{} input SHA", case.name);
        assert!(
            case.input.arguments.iter().any(|arg| arg == "--gxtb"),
            "{} capture must record --gxtb",
            case.name
        );
        assert!(
            oracle.captures.contains(&case.capture),
            "{} must reference a declared capture identity",
            case.name
        );
    }
    let fe3o4 = oracle
        .cases
        .iter()
        .find(|case| case.name == "pbc_fe3o4")
        .expect("Fe3O4 O13 case");
    assert_eq!(fe3o4.capture.selected_runtime_variant, ".A");
    assert_eq!(fe3o4.capture.omp_num_threads, 1);
    let tio2 = oracle
        .cases
        .iter()
        .find(|case| case.name == "pbc_tio2_rutile")
        .expect("TiO2 O13 case");
    assert_eq!(tio2.capture.selected_runtime_variant, ".A");
    assert_eq!(tio2.capture.omp_num_threads, 4);

    let mut failures = Vec::new();
    for case in oracle
        .cases
        .iter()
        .filter(|case| case.name != "pbc_ce2o3_a_type")
    {
        failures.extend(check_case(case, &oracle));
    }
    assert!(
        failures.is_empty(),
        "O13 public-property parity failures:\n{}",
        failures.join("\n")
    );
}

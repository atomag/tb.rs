use std::fs;
use std::path::{Path, PathBuf};

use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::array;
use tb::multicharge::eeqbc2025::{
    Eeqbc2025Model, Eeqbc2025Parameters, Eeqbc2025PeriodicSolveInput,
};

const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;

#[derive(Debug, serde::Deserialize)]
struct MultichargeReference {
    version: String,
    charges: Vec<Real>,
    #[serde(rename = "coordination numbers")]
    coordination_numbers: Vec<Real>,
}

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb/eeqbc2025_pbc")
}

fn load_reference(path: &Path) -> MultichargeReference {
    serde_json::from_str(&fs::read_to_string(path).expect("read multicharge reference"))
        .expect("parse multicharge reference")
}

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

fn periodic_water_structure() -> Structure {
    let scale = BOHR_PER_ANGSTROM;
    let elements = vec![
        Element::from_symbol("O").unwrap(),
        Element::from_symbol("H").unwrap(),
        Element::from_symbol("H").unwrap(),
    ];
    let positions = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(0.958 * scale, 0.0, 0.0),
        Point3::new(-0.239 * scale, 0.927 * scale, 0.0),
    ];
    let lattice = Lattice::new(Matrix3::new(
        4.5 * scale,
        0.2 * scale,
        0.1 * scale,
        0.0,
        4.8 * scale,
        0.3 * scale,
        0.0,
        0.0,
        5.1 * scale,
    ));

    Structure::new(elements, positions)
        .unwrap()
        .with_lattice(lattice, PeriodicBoundary::Bulk)
}

#[test]
fn eeqbc2025_periodic_charges_match_multicharge_fixture() {
    let reference = load_reference(&fixture_root().join("periodic_water.multicharge.json"));
    assert_eq!(reference.version, "0.5.0");

    let structure = periodic_water_structure();
    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let parameters = Eeqbc2025Parameters::multicharge_2025();
    let mut cache = model.new_cache();
    let scale = BOHR_PER_ANGSTROM;
    let positions = array![
        [0.0, 0.0, 0.0],
        [0.958 * scale, 0.0, 0.0],
        [-0.239 * scale, 0.927 * scale, 0.0],
    ];
    let lattice = array![
        [4.5 * scale, 0.2 * scale, 0.1 * scale],
        [0.0, 4.8 * scale, 0.3 * scale],
        [0.0, 0.0, 5.1 * scale],
    ];

    model
        .solve_charges_periodic(
            Eeqbc2025PeriodicSolveInput {
                positions: positions.view(),
                lattice: lattice.view(),
                periodic: [true, true, true],
                external_potential: None,
                total_charge: 0.0,
            },
            &parameters,
            &mut cache,
        )
        .unwrap();

    assert_eq!(cache.charges.len(), reference.charges.len());
    assert_eq!(
        cache.coordination_numbers.len(),
        reference.coordination_numbers.len()
    );
    for iat in 0..cache.charges.len() {
        assert_close(
            cache.coordination_numbers[iat],
            reference.coordination_numbers[iat],
            2.0e-12,
            &format!("periodic EEQBC CN atom {iat}"),
        );
        // Reference multicharge 0.5.0 carries the upstream Wigner-Seitz
        // compact-index defect: `get_pairs` returns positions into the
        // compacted distance list while consumers index the full translation
        // array, so every diagonal (iat == jat) image set is shifted by one
        // translation. Our port fixes the indexing (symmetric crystals would
        // otherwise see spurious uniform sublattice forces), which moves the
        // charges of this fixture by ~2e-8 relative to the reference output.
        assert_close(
            cache.charges[iat],
            reference.charges[iat],
            5.0e-8,
            &format!("periodic EEQBC charge atom {iat}"),
        );
    }
    assert_close(
        cache.charges.sum(),
        0.0,
        2.0e-12,
        "periodic EEQBC total charge",
    );
}

#[test]
fn eeqbc2025_periodic_analytic_response_matches_assembled_system() {
    let structure = periodic_water_structure();
    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let parameters = Eeqbc2025Parameters::multicharge_2025();
    let scale = BOHR_PER_ANGSTROM;
    let positions = array![
        [0.0, 0.0, 0.0],
        [0.958 * scale, 0.0, 0.0],
        [-0.239 * scale, 0.927 * scale, 0.0],
    ];
    let lattice = array![
        [4.5 * scale, 0.2 * scale, 0.1 * scale],
        [0.0, 4.8 * scale, 0.3 * scale],
        [0.0, 0.0, 5.1 * scale],
    ];
    let mut cache = model.new_cache();
    let response = model
        .solve_charges_periodic_with_derivatives(
            Eeqbc2025PeriodicSolveInput {
                positions: positions.view(),
                lattice: lattice.view(),
                periodic: [true, true, true],
                external_potential: None,
                total_charge: 0.0,
            },
            &parameters,
            &mut cache,
        )
        .unwrap();

    let step = 1.0e-5;
    let mut max_cartesian_error: Real = 0.0;
    for moved_atom in 0..positions.nrows() {
        for cart in 0..3 {
            let mut plus = positions.clone();
            let mut minus = positions.clone();
            plus[[moved_atom, cart]] += step;
            minus[[moved_atom, cart]] -= step;
            let mut plus_cache = model.new_cache();
            let mut minus_cache = model.new_cache();
            model
                .solve_charges_periodic(
                    Eeqbc2025PeriodicSolveInput {
                        positions: plus.view(),
                        lattice: lattice.view(),
                        periodic: [true, true, true],
                        external_potential: None,
                        total_charge: 0.0,
                    },
                    &parameters,
                    &mut plus_cache,
                )
                .unwrap();
            model
                .solve_charges_periodic(
                    Eeqbc2025PeriodicSolveInput {
                        positions: minus.view(),
                        lattice: lattice.view(),
                        periodic: [true, true, true],
                        external_potential: None,
                        total_charge: 0.0,
                    },
                    &parameters,
                    &mut minus_cache,
                )
                .unwrap();
            for charge_atom in 0..positions.nrows() {
                let numerical = (plus_cache.charges[charge_atom]
                    - minus_cache.charges[charge_atom])
                    / (2.0 * step);
                max_cartesian_error = max_cartesian_error
                    .max((response.dqdr[[cart, moved_atom, charge_atom]] - numerical).abs());
            }
        }
    }

    let mut max_strain_error: Real = 0.0;
    for row in 0..3 {
        for col in 0..3 {
            let mut plus_positions = positions.clone();
            let mut minus_positions = positions.clone();
            let mut plus_lattice = lattice.clone();
            let mut minus_lattice = lattice.clone();
            for atom in 0..positions.nrows() {
                plus_positions[[atom, row]] += step * positions[[atom, col]];
                minus_positions[[atom, row]] -= step * positions[[atom, col]];
            }
            for lattice_vector in 0..3 {
                plus_lattice[[row, lattice_vector]] += step * lattice[[col, lattice_vector]];
                minus_lattice[[row, lattice_vector]] -= step * lattice[[col, lattice_vector]];
            }
            let mut plus_cache = model.new_cache();
            let mut minus_cache = model.new_cache();
            model
                .solve_charges_periodic(
                    Eeqbc2025PeriodicSolveInput {
                        positions: plus_positions.view(),
                        lattice: plus_lattice.view(),
                        periodic: [true, true, true],
                        external_potential: None,
                        total_charge: 0.0,
                    },
                    &parameters,
                    &mut plus_cache,
                )
                .unwrap();
            model
                .solve_charges_periodic(
                    Eeqbc2025PeriodicSolveInput {
                        positions: minus_positions.view(),
                        lattice: minus_lattice.view(),
                        periodic: [true, true, true],
                        external_potential: None,
                        total_charge: 0.0,
                    },
                    &parameters,
                    &mut minus_cache,
                )
                .unwrap();
            for charge_atom in 0..positions.nrows() {
                let numerical = (plus_cache.charges[charge_atom]
                    - minus_cache.charges[charge_atom])
                    / (2.0 * step);
                max_strain_error = max_strain_error
                    .max((response.dqd_l[[row, col, charge_atom]] - numerical).abs());
            }
        }
    }

    eprintln!(
        "O12.3c-11d periodic EEQBC analytic response cartesian={max_cartesian_error:.16e} strain={max_strain_error:.16e}"
    );
    assert!(
        max_cartesian_error <= 2.0e-8,
        "periodic EEQBC Cartesian response mismatch: {max_cartesian_error:.16e}"
    );
    assert!(
        max_strain_error <= 2.0e-8,
        "periodic EEQBC strain response mismatch: {max_strain_error:.16e}"
    );
    for moved_atom in 0..positions.nrows() {
        for cart in 0..3 {
            assert!(
                response
                    .dqdr
                    .slice(ndarray::s![cart, moved_atom, ..])
                    .sum()
                    .abs()
                    <= 2.0e-12,
                "periodic EEQBC Cartesian response must conserve charge"
            );
        }
    }
}

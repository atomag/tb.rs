#![cfg(feature = "slow-tests")]

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;
use std::path::{Path, PathBuf};
use tb::xtb::singlepoint::{
    gxtb_d4srev_fixed_density_lagrangian, gxtb_d4srev_fixed_density_response,
    gxtb_final_overlap_lagrangian_response, gxtb_final_overlap_lagrangian_scalar,
    gxtb_h0_acp_fixed_density_component_lagrangian, gxtb_h0_acp_fixed_density_lagrangian,
    gxtb_h0_acp_fixed_density_response, gxtb_h0_anisotropy_fixed_density_field_lagrangian,
    gxtb_h0_anisotropy_fixed_density_field_response,
    gxtb_h0_anisotropy_fixed_field_integral_lagrangian,
    gxtb_h0_anisotropy_fixed_field_integral_response,
    gxtb_o11_fixed_density_owner_panel_lagrangian, gxtb_o11_fixed_density_owner_panel_response,
    gxtb_qvszp_eeqbc_fixed_density_descriptor_lagrangian, gxtb_qvszp_eeqbc_fixed_density_response,
    gxtb_released_exchange_fixed_density_lagrangian, gxtb_released_exchange_fixed_density_response,
    gxtb_repulsion_fixed_density_lagrangian, gxtb_repulsion_fixed_density_response,
    gxtb_spin_fixed_density_lagrangian, gxtb_spin_fixed_density_response,
    gxtb_tb_aes_fixed_density_lagrangian, gxtb_tb_aes_fixed_density_response,
};
use tb::xtb::GxtbModel;

const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;
const STEP: Real = 1.0e-5;
const O11_TOLERANCE: Real = 2.0e-6;

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb")
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive six-case central-difference recovery audit; run with --features slow-tests --release
fn o11_4_repulsion_owners_match_component_central_difference() {
    let labels = ["distance", "internal_cn", "accepted_charge"];
    let mut owner_count = 0usize;
    let mut worst_gradient = [0.0_f64; 3];
    let mut worst_sigma = [0.0_f64; 3];
    let mut worst_case = [None; 3];
    for (owner, xyz, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(owner);
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let mut structure = structure_from_xyz(&root.join(xyz), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let density = owner_density_channels(&fixture);
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let response =
            gxtb_repulsion_fixed_density_response(&structure, &model, &components, &density)
                .unwrap();
        let analytic = [
            &response.distance,
            &response.internal_cn,
            &response.accepted_charge,
        ];
        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += STEP;
                minus.positions[atom][cart] -= STEP;
                let plus_values = gxtb_repulsion_fixed_density_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap()
                .values;
                let minus_values = gxtb_repulsion_fixed_density_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap()
                .values;
                for component in 0..3 {
                    let numerical =
                        (plus_values[component] - minus_values[component]) / (2.0 * STEP);
                    let error = (analytic[component].gradient[[atom, cart]] - numerical).abs();
                    if error > worst_gradient[component] {
                        worst_gradient[component] = error;
                        worst_case[component] = Some((owner, atom, cart));
                    }
                }
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                for atom in 0..structure.natoms {
                    let displacement = STEP * structure.positions[atom][col];
                    plus.positions[atom][row] += displacement;
                    minus.positions[atom][row] -= displacement;
                }
                let plus_values = gxtb_repulsion_fixed_density_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap()
                .values;
                let minus_values = gxtb_repulsion_fixed_density_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap()
                .values;
                for component in 0..3 {
                    let numerical =
                        (plus_values[component] - minus_values[component]) / (2.0 * STEP);
                    worst_sigma[component] = worst_sigma[component]
                        .max((analytic[component].sigma[[row, col]] - numerical).abs());
                }
            }
        }
        owner_count += 1;
    }
    assert_eq!(owner_count, 6, "O11.4 repulsion owner count");
    for component in 0..3 {
        eprintln!(
            "O11.4 repulsion {}: gradient_error={:.16e} sigma_error={:.16e} worst_case={:?}",
            labels[component],
            worst_gradient[component],
            worst_sigma[component],
            worst_case[component]
        );
        assert!(
            worst_gradient[component] <= O11_TOLERANCE,
            "repulsion {} gradient mismatch {:.16e} {:?}",
            labels[component],
            worst_gradient[component],
            worst_case[component]
        );
        assert!(
            worst_sigma[component] <= O11_TOLERANCE,
            "repulsion {} sigma mismatch {:.16e}",
            labels[component],
            worst_sigma[component]
        );
    }
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive six-case central-difference recovery audit; run with --features slow-tests --release
fn o11_5_final_overlap_lagrangian_matches_central_difference() {
    let mut owner_count = 0usize;
    let mut worst_gradient_error = 0.0_f64;
    let mut worst_sigma_error = 0.0_f64;
    let mut worst_case = None;
    for (owner, xyz, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(owner);
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let mut structure = structure_from_xyz(&root.join(xyz), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let density = owner_density_channels(&fixture);
        let xmat = deterministic_xmat_channels(&density);
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let analytic =
            gxtb_final_overlap_lagrangian_response(&structure, &components, &xmat).unwrap();
        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += STEP;
                minus.positions[atom][cart] -= STEP;
                let plus_value =
                    gxtb_final_overlap_lagrangian_scalar(&plus, &components, &xmat).unwrap();
                let minus_value =
                    gxtb_final_overlap_lagrangian_scalar(&minus, &components, &xmat).unwrap();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                let error = (analytic.gradient[[atom, cart]] - numerical).abs();
                if error > worst_gradient_error {
                    worst_gradient_error = error;
                    worst_case = Some((owner, atom, cart));
                }
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                for atom in 0..structure.natoms {
                    let displacement = STEP * structure.positions[atom][col];
                    plus.positions[atom][row] += displacement;
                    minus.positions[atom][row] -= displacement;
                }
                let plus_value =
                    gxtb_final_overlap_lagrangian_scalar(&plus, &components, &xmat).unwrap();
                let minus_value =
                    gxtb_final_overlap_lagrangian_scalar(&minus, &components, &xmat).unwrap();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                worst_sigma_error =
                    worst_sigma_error.max((analytic.sigma[[row, col]] - numerical).abs());
            }
        }
        owner_count += 1;
    }
    eprintln!(
        "O11.5 final overlap Lagrangian: owners={owner_count} gradient_error={worst_gradient_error:.16e} sigma_error={worst_sigma_error:.16e} worst_case={worst_case:?}"
    );
    assert_eq!(owner_count, 6, "O11.5 final-overlap owner count");
    assert!(worst_gradient_error <= O11_TOLERANCE);
    assert!(worst_sigma_error <= O11_TOLERANCE);
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive six-case central-difference recovery audit; run with --features slow-tests --release
fn o11_5_owner_panel_total_matches_once_only_component_sum_and_central_difference() {
    let expected_names = [
        "atomic_increment",
        "qvszp_eeqbc",
        "h0_acp_static_h1",
        "tb1",
        "tb2",
        "tb3",
        "tb4",
        "aes",
        "released_exchange",
        "spin",
        "d4srev_pair_cn_charge",
        "d4srev_atm",
        "charge_dependent_repulsion",
        "final_overlap_lagrangian",
    ];
    let mut fixture_count = 0usize;
    let mut worst_gradient_error = 0.0_f64;
    let mut worst_sigma_error = 0.0_f64;
    let mut worst_case = None;
    for (owner, xyz, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(owner);
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let mut structure = structure_from_xyz(&root.join(xyz), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let density = owner_density_channels(&fixture);
        let xmat = deterministic_xmat_channels(&density);
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let panel = gxtb_o11_fixed_density_owner_panel_response(
            &structure,
            &model,
            &components,
            &density,
            &xmat,
        )
        .unwrap();
        assert_eq!(panel.owners.len(), expected_names.len());
        for (actual, expected) in panel
            .owners
            .iter()
            .map(|owner| owner.name)
            .zip(expected_names)
        {
            assert_eq!(actual, expected);
        }
        let total = panel.total();
        let summed = panel.owners.iter().fold(
            (
                Array2::<Real>::zeros((structure.natoms, 3)),
                Array2::<Real>::zeros((3, 3)),
            ),
            |(gradient, sigma), owner| {
                (
                    gradient + &owner.response.gradient,
                    sigma + &owner.response.sigma,
                )
            },
        );
        assert_eq!(total.gradient, summed.0, "once-only gradient sum");
        assert_eq!(total.sigma, summed.1, "once-only sigma sum");

        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += STEP;
                minus.positions[atom][cart] -= STEP;
                let plus_value = gxtb_o11_fixed_density_owner_panel_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                    &xmat,
                )
                .unwrap()
                .total();
                let minus_value = gxtb_o11_fixed_density_owner_panel_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                    &xmat,
                )
                .unwrap()
                .total();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                let error = (total.gradient[[atom, cart]] - numerical).abs();
                if error > worst_gradient_error {
                    worst_gradient_error = error;
                    worst_case = Some((owner, atom, cart));
                }
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                for atom in 0..structure.natoms {
                    let displacement = STEP * structure.positions[atom][col];
                    plus.positions[atom][row] += displacement;
                    minus.positions[atom][row] -= displacement;
                }
                let plus_value = gxtb_o11_fixed_density_owner_panel_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                    &xmat,
                )
                .unwrap()
                .strain_total();
                let minus_value = gxtb_o11_fixed_density_owner_panel_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                    &xmat,
                )
                .unwrap()
                .strain_total();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                worst_sigma_error =
                    worst_sigma_error.max((total.sigma[[row, col]] - numerical).abs());
            }
        }
        fixture_count += 1;
    }
    eprintln!(
        "O11.5 owner panel total: fixtures={fixture_count} owners={} gradient_error={worst_gradient_error:.16e} sigma_error={worst_sigma_error:.16e} worst_case={worst_case:?}",
        expected_names.len()
    );
    assert_eq!(fixture_count, 6);
    assert!(worst_gradient_error <= O11_TOLERANCE);
    assert!(worst_sigma_error <= O11_TOLERANCE);
}

fn structure_from_xyz(path: &Path, atomic_numbers: &[usize]) -> Structure {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    let mut lines = text.lines();
    let nat: usize = lines.next().unwrap().trim().parse().unwrap();
    lines.next();
    assert_eq!(nat, atomic_numbers.len(), "{} atom count", path.display());
    let positions = lines
        .take(nat)
        .map(|line| {
            let fields = line.split_whitespace().collect::<Vec<_>>();
            Point3::new(
                fields[1].parse::<Real>().unwrap() * BOHR_PER_ANGSTROM,
                fields[2].parse::<Real>().unwrap() * BOHR_PER_ANGSTROM,
                fields[3].parse::<Real>().unwrap() * BOHR_PER_ANGSTROM,
            )
        })
        .collect::<Vec<_>>();
    let elements = atomic_numbers
        .iter()
        .map(|&z| Element::from_atomic_number(z as u8).unwrap())
        .collect::<Vec<_>>();
    Structure::new(elements, positions).unwrap()
}

fn owner_density_channels(fixture: &serde_json::Value) -> Vec<Array2<Real>> {
    let nao = fixture["nao"].as_u64().unwrap() as usize;
    let nspin = fixture["nspin"].as_u64().unwrap() as usize;
    let values = fixture["descriptors"][0]["density"].as_array().unwrap();
    assert_eq!(values.len(), nao * nao * nspin);
    (0..nspin)
        .map(|spin| {
            let offset = spin * nao * nao;
            Array2::from_shape_fn((nao, nao), |(row, col)| {
                values[offset + row + nao * col].as_f64().unwrap()
            })
        })
        .collect()
}

fn deterministic_xmat_channels(density: &[Array2<Real>]) -> Vec<Array2<Real>> {
    density
        .iter()
        .enumerate()
        .map(|(spin, channel)| channel.mapv(|value| value * (0.07 + 0.02 * spin as Real)))
        .collect()
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive six-case central-difference recovery audit; run with --features slow-tests --release
fn o11_2_eeqbc_qvszp_geometry_matches_central_difference() {
    let mut owner_count = 0usize;
    let mut worst_gradient_error = 0.0_f64;
    let mut worst_sigma_error = 0.0_f64;
    let mut worst_gradient_case = None;
    let mut worst_sigma_case = None;

    for (owner, xyz, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(owner);
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let mut structure = structure_from_xyz(&root.join(xyz), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let density = owner_density_channels(&fixture);
        let xmat = deterministic_xmat_channels(&density);
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let analytic = gxtb_qvszp_eeqbc_fixed_density_response(
            &structure,
            &model,
            &components,
            &density,
            &xmat,
        )
        .unwrap();

        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += STEP;
                minus.positions[atom][cart] -= STEP;
                let plus_value = gxtb_qvszp_eeqbc_fixed_density_descriptor_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                    &xmat,
                )
                .unwrap();
                let minus_value = gxtb_qvszp_eeqbc_fixed_density_descriptor_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                    &xmat,
                )
                .unwrap();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                let error = (analytic.gradient[[atom, cart]] - numerical).abs();
                if error > worst_gradient_error {
                    worst_gradient_error = error;
                    worst_gradient_case = Some((
                        owner,
                        atom,
                        cart,
                        analytic.gradient[[atom, cart]],
                        numerical,
                    ));
                }
            }
        }

        for row in 0..3 {
            for col in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                for atom in 0..structure.natoms {
                    let displacement = STEP * structure.positions[atom][col];
                    plus.positions[atom][row] += displacement;
                    minus.positions[atom][row] -= displacement;
                }
                let plus_value = gxtb_qvszp_eeqbc_fixed_density_descriptor_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                    &xmat,
                )
                .unwrap();
                let minus_value = gxtb_qvszp_eeqbc_fixed_density_descriptor_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                    &xmat,
                )
                .unwrap();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                let error = (analytic.sigma[[row, col]] - numerical).abs();
                if error > worst_sigma_error {
                    worst_sigma_error = error;
                    worst_sigma_case =
                        Some((owner, row, col, analytic.sigma[[row, col]], numerical));
                }
            }
        }
        eprintln!(
            "O11.2b {owner}: nat={} nao={} nspin={} gradient_max={worst_gradient_error:.3e} sigma_max={worst_sigma_error:.3e}",
            structure.natoms,
            fixture["nao"].as_u64().unwrap(),
            density.len(),
        );
        owner_count += 1;
    }

    eprintln!(
        "O11.2b owner panel: owners={owner_count} worst_gradient_error={worst_gradient_error:.16e} worst_gradient_case={worst_gradient_case:?} worst_sigma_error={worst_sigma_error:.16e} worst_sigma_case={worst_sigma_case:?}"
    );
    assert_eq!(owner_count, 6, "O11.2b owner count");
    assert!(
        worst_gradient_error <= O11_TOLERANCE,
        "O11.2b gradient mismatch: {worst_gradient_error:.16e}, {worst_gradient_case:?}"
    );
    assert!(
        worst_sigma_error <= O11_TOLERANCE,
        "O11.2b sigma mismatch: {worst_sigma_error:.16e}, {worst_sigma_case:?}"
    );
}

fn max_abs(matrix: &Array2<Real>) -> Real {
    matrix
        .iter()
        .fold(0.0, |max_value, value| max_value.max(value.abs()))
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive six-case central-difference recovery audit; run with --features slow-tests --release
fn o11_2_h0_acp_matches_component_central_difference() {
    let mut owner_count = 0usize;
    let mut worst_gradient_error = 0.0_f64;
    let mut worst_sigma_error = 0.0_f64;
    let mut worst_gradient_case = None;
    let mut worst_sigma_case = None;
    let mut worst_eht_gradient_error = 0.0_f64;
    let mut worst_acp_gradient_error = 0.0_f64;

    for (owner, xyz, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(owner);
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let mut structure = structure_from_xyz(&root.join(xyz), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let density = owner_density_channels(&fixture);
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let response =
            gxtb_h0_acp_fixed_density_response(&structure, &components, &density).unwrap();
        let analytic = response.total();

        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += STEP;
                minus.positions[atom][cart] -= STEP;
                let plus_components = gxtb_h0_acp_fixed_density_component_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap();
                let minus_components = gxtb_h0_acp_fixed_density_component_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap();
                let numerical = (plus_components.eht + plus_components.acp
                    - minus_components.eht
                    - minus_components.acp)
                    / (2.0 * STEP);
                let analytic_eht = response.eht_scaled_overlap.gradient[[atom, cart]]
                    + response.eht_shell_distance_polynomial.gradient[[atom, cart]]
                    + response.eht_cn_shell_energy.gradient[[atom, cart]];
                let analytic_acp = response.acp_auxiliary_overlap.gradient[[atom, cart]]
                    + response.acp_cn_coefficient.gradient[[atom, cart]];
                let numerical_eht = (plus_components.eht - minus_components.eht) / (2.0 * STEP);
                let numerical_acp = (plus_components.acp - minus_components.acp) / (2.0 * STEP);
                worst_eht_gradient_error =
                    worst_eht_gradient_error.max((analytic_eht - numerical_eht).abs());
                worst_acp_gradient_error =
                    worst_acp_gradient_error.max((analytic_acp - numerical_acp).abs());
                let error = (analytic.gradient[[atom, cart]] - numerical).abs();
                if error > worst_gradient_error {
                    worst_gradient_error = error;
                    worst_gradient_case = Some((
                        owner,
                        atom,
                        cart,
                        analytic.gradient[[atom, cart]],
                        numerical,
                    ));
                }
            }
        }

        for row in 0..3 {
            for col in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                for atom in 0..structure.natoms {
                    let displacement = STEP * structure.positions[atom][col];
                    plus.positions[atom][row] += displacement;
                    minus.positions[atom][row] -= displacement;
                }
                let plus_value = gxtb_h0_acp_fixed_density_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap();
                let minus_value = gxtb_h0_acp_fixed_density_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                let error = (analytic.sigma[[row, col]] - numerical).abs();
                if error > worst_sigma_error {
                    worst_sigma_error = error;
                    worst_sigma_case =
                        Some((owner, row, col, analytic.sigma[[row, col]], numerical));
                }
            }
        }

        eprintln!(
            "O11.2d {owner}: scaled_overlap={:.3e} shell_polynomial={:.3e} cn_shell_energy={:.3e} acp_overlap={:.3e} acp_cn={:.3e} running_eht_gradient_error={worst_eht_gradient_error:.3e} running_acp_gradient_error={worst_acp_gradient_error:.3e} running_gradient_max={worst_gradient_error:.3e} running_sigma_max={worst_sigma_error:.3e}",
            max_abs(&response.eht_scaled_overlap.gradient),
            max_abs(&response.eht_shell_distance_polynomial.gradient),
            max_abs(&response.eht_cn_shell_energy.gradient),
            max_abs(&response.acp_auxiliary_overlap.gradient),
            max_abs(&response.acp_cn_coefficient.gradient),
        );
        owner_count += 1;
    }

    eprintln!(
        "O11.2d owner panel: owners={owner_count} worst_gradient_error={worst_gradient_error:.16e} worst_gradient_case={worst_gradient_case:?} worst_sigma_error={worst_sigma_error:.16e} worst_sigma_case={worst_sigma_case:?}"
    );
    assert_eq!(owner_count, 6, "O11.2d owner count");
    assert!(
        worst_gradient_error <= O11_TOLERANCE,
        "O11.2d gradient mismatch: {worst_gradient_error:.16e}, {worst_gradient_case:?}"
    );
    assert!(
        worst_sigma_error <= O11_TOLERANCE,
        "O11.2d sigma mismatch: {worst_sigma_error:.16e}, {worst_sigma_case:?}"
    );
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive six-case central-difference recovery audit; run with --features slow-tests --release
fn o11_2_h0_anisotropy_field_writer_matches_central_difference() {
    let mut owner_count = 0usize;
    let mut worst_error = 0.0_f64;
    let mut worst_case = None;
    for (owner, xyz, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(owner);
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let mut structure = structure_from_xyz(&root.join(xyz), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let density = owner_density_channels(&fixture);
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let analytic =
            gxtb_h0_anisotropy_fixed_density_field_response(&structure, &components, &density)
                .unwrap();
        assert!(
            analytic.sigma.iter().all(|value| *value == 0.0),
            "released anisotropy writer must not mutate sigma for {owner}"
        );
        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += STEP;
                minus.positions[atom][cart] -= STEP;
                let plus_value = gxtb_h0_anisotropy_fixed_density_field_lagrangian(
                    &plus,
                    &structure,
                    &components,
                    &density,
                )
                .unwrap();
                let minus_value = gxtb_h0_anisotropy_fixed_density_field_lagrangian(
                    &minus,
                    &structure,
                    &components,
                    &density,
                )
                .unwrap();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                let error = (analytic.gradient[[atom, cart]] - numerical).abs();
                if error > worst_error {
                    worst_error = error;
                    worst_case = Some((
                        owner,
                        atom,
                        cart,
                        analytic.gradient[[atom, cart]],
                        numerical,
                    ));
                }
            }
        }
        eprintln!(
            "O11.2d anisotropy {owner}: gradient_max={:.3e} running_error={worst_error:.3e} sigma_exact_zero=true",
            max_abs(&analytic.gradient),
        );
        owner_count += 1;
    }
    eprintln!(
        "O11.2d anisotropy owner panel: owners={owner_count} worst_error={worst_error:.16e} worst_case={worst_case:?}"
    );
    assert_eq!(owner_count, 6, "O11.2d anisotropy owner count");
    assert!(
        worst_error <= O11_TOLERANCE,
        "O11.2d anisotropy mismatch: {worst_error:.16e}, {worst_case:?}"
    );
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive six-case central-difference recovery audit; run with --features slow-tests --release
fn o11_6_h0_anisotropy_fixed_field_integral_writer_matches_central_difference() {
    let mut owner_count = 0usize;
    let mut worst_gradient_error = 0.0_f64;
    let mut worst_sigma_error = 0.0_f64;
    let mut worst_gradient_case = None;
    let mut worst_sigma_case = None;
    for (owner, xyz, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(owner);
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let mut structure = structure_from_xyz(&root.join(xyz), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let density = owner_density_channels(&fixture);
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let analytic =
            gxtb_h0_anisotropy_fixed_field_integral_response(&structure, &components, &density)
                .unwrap();

        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += STEP;
                minus.positions[atom][cart] -= STEP;
                let plus_value = gxtb_h0_anisotropy_fixed_field_integral_lagrangian(
                    &plus,
                    &structure,
                    &components,
                    &density,
                )
                .unwrap();
                let minus_value = gxtb_h0_anisotropy_fixed_field_integral_lagrangian(
                    &minus,
                    &structure,
                    &components,
                    &density,
                )
                .unwrap();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                let error = (analytic.gradient[[atom, cart]] - numerical).abs();
                if error > worst_gradient_error {
                    worst_gradient_error = error;
                    worst_gradient_case = Some((
                        owner,
                        atom,
                        cart,
                        analytic.gradient[[atom, cart]],
                        numerical,
                    ));
                }
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                for atom in 0..structure.natoms {
                    let displacement = STEP * structure.positions[atom][col];
                    plus.positions[atom][row] += displacement;
                    minus.positions[atom][row] -= displacement;
                }
                let plus_value = gxtb_h0_anisotropy_fixed_field_integral_lagrangian(
                    &plus,
                    &structure,
                    &components,
                    &density,
                )
                .unwrap();
                let minus_value = gxtb_h0_anisotropy_fixed_field_integral_lagrangian(
                    &minus,
                    &structure,
                    &components,
                    &density,
                )
                .unwrap();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                let error = (analytic.sigma[[row, col]] - numerical).abs();
                if error > worst_sigma_error {
                    worst_sigma_error = error;
                    worst_sigma_case =
                        Some((owner, row, col, analytic.sigma[[row, col]], numerical));
                }
            }
        }
        owner_count += 1;
    }
    eprintln!(
        "O11.6 fixed-field H0 integral writer: owners={owner_count} gradient_error={worst_gradient_error:.16e} gradient_case={worst_gradient_case:?} sigma_error={worst_sigma_error:.16e} sigma_case={worst_sigma_case:?}"
    );
    assert_eq!(owner_count, 6, "O11.6 fixed-field H0 owner count");
    assert!(
        worst_gradient_error <= O11_TOLERANCE,
        "O11.6 fixed-field H0 gradient mismatch: {worst_gradient_error:.16e}, {worst_gradient_case:?}"
    );
    assert!(
        worst_sigma_error <= O11_TOLERANCE,
        "O11.6 fixed-field H0 sigma mismatch: {worst_sigma_error:.16e}, {worst_sigma_case:?}"
    );
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive six-case central-difference recovery audit; run with --features slow-tests --release
fn o11_3_tb_aes_owners_match_component_central_difference() {
    let labels = [
        "tb1",
        "tb2",
        "tb3",
        "tb4",
        "aes_charge_dipole",
        "aes_dipole_dipole",
        "aes_charge_quadrupole",
        "aes_dipole_quadrupole",
        "aes_quadrupole_quadrupole",
    ];
    let mut owner_count = 0usize;
    let mut worst_gradient = [0.0_f64; 9];
    let mut worst_sigma = [0.0_f64; 9];
    let mut worst_case = [None; 9];
    for (owner, xyz, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(owner);
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let mut structure = structure_from_xyz(&root.join(xyz), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let density = owner_density_channels(&fixture);
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let response =
            gxtb_tb_aes_fixed_density_response(&structure, &model, &components, &density).unwrap();
        let analytic = [
            &response.tb1,
            &response.tb2,
            &response.tb3,
            &response.tb4,
            &response.aes_charge_dipole,
            &response.aes_dipole_dipole,
            &response.aes_charge_quadrupole,
            &response.aes_dipole_quadrupole,
            &response.aes_quadrupole_quadrupole,
        ];
        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += STEP;
                minus.positions[atom][cart] -= STEP;
                let plus_values = gxtb_tb_aes_fixed_density_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap()
                .values;
                let minus_values = gxtb_tb_aes_fixed_density_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap()
                .values;
                for component in 0..9 {
                    let numerical =
                        (plus_values[component] - minus_values[component]) / (2.0 * STEP);
                    let error = (analytic[component].gradient[[atom, cart]] - numerical).abs();
                    if error > worst_gradient[component] {
                        worst_gradient[component] = error;
                        worst_case[component] = Some((owner, atom, cart));
                    }
                }
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                for atom in 0..structure.natoms {
                    let displacement = STEP * structure.positions[atom][col];
                    plus.positions[atom][row] += displacement;
                    minus.positions[atom][row] -= displacement;
                }
                let plus_values = gxtb_tb_aes_fixed_density_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap()
                .values;
                let minus_values = gxtb_tb_aes_fixed_density_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap()
                .values;
                for component in 0..9 {
                    let numerical =
                        (plus_values[component] - minus_values[component]) / (2.0 * STEP);
                    worst_sigma[component] = worst_sigma[component]
                        .max((analytic[component].sigma[[row, col]] - numerical).abs());
                }
            }
        }
        owner_count += 1;
    }
    assert_eq!(owner_count, 6, "O11.3a owner count");
    for component in 0..9 {
        eprintln!(
            "O11.3a {}: gradient_error={:.16e} sigma_error={:.16e} worst_case={:?}",
            labels[component],
            worst_gradient[component],
            worst_sigma[component],
            worst_case[component]
        );
        assert!(
            worst_gradient[component] <= O11_TOLERANCE,
            "O11.3a {} gradient mismatch {:.16e} {:?}",
            labels[component],
            worst_gradient[component],
            worst_case[component]
        );
        assert!(
            worst_sigma[component] <= O11_TOLERANCE,
            "O11.3a {} sigma mismatch {:.16e}",
            labels[component],
            worst_sigma[component]
        );
    }
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive six-case central-difference recovery audit; run with --features slow-tests --release
fn o11_3_released_exchange_matches_component_central_difference() {
    let mut owner_count = 0usize;
    let mut worst_gradient_error = 0.0_f64;
    let mut worst_sigma_error = 0.0_f64;
    let mut worst_gradient_case = None;
    let mut worst_sigma_case = None;

    for (owner, xyz, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(owner);
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let mut structure = structure_from_xyz(&root.join(xyz), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let density = owner_density_channels(&fixture);
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let analytic = gxtb_released_exchange_fixed_density_response(
            &structure,
            &model,
            &components,
            &density,
        )
        .unwrap();

        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += STEP;
                minus.positions[atom][cart] -= STEP;
                let plus_value = gxtb_released_exchange_fixed_density_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap();
                let minus_value = gxtb_released_exchange_fixed_density_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                let error = (analytic.gradient[[atom, cart]] - numerical).abs();
                if error > worst_gradient_error {
                    worst_gradient_error = error;
                    worst_gradient_case = Some((
                        owner,
                        atom,
                        cart,
                        analytic.gradient[[atom, cart]],
                        numerical,
                    ));
                }
            }
        }

        for row in 0..3 {
            for col in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                for atom in 0..structure.natoms {
                    let displacement = STEP * structure.positions[atom][col];
                    plus.positions[atom][row] += displacement;
                    minus.positions[atom][row] -= displacement;
                }
                let plus_value = gxtb_released_exchange_fixed_density_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap();
                let minus_value = gxtb_released_exchange_fixed_density_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                let error = (analytic.sigma[[row, col]] - numerical).abs();
                if error > worst_sigma_error {
                    worst_sigma_error = error;
                    worst_sigma_case =
                        Some((owner, row, col, analytic.sigma[[row, col]], numerical));
                }
            }
        }
        owner_count += 1;
    }

    eprintln!(
        "O11.3c released exchange: owners={owner_count} gradient_error={worst_gradient_error:.16e} sigma_error={worst_sigma_error:.16e} gradient_case={worst_gradient_case:?} sigma_case={worst_sigma_case:?}"
    );
    assert_eq!(owner_count, 6, "O11.3c released exchange owner count");
    assert!(
        worst_gradient_error <= O11_TOLERANCE,
        "O11.3c released exchange gradient mismatch {worst_gradient_error:.16e} {worst_gradient_case:?}"
    );
    assert!(
        worst_sigma_error <= O11_TOLERANCE,
        "O11.3c released exchange sigma mismatch {worst_sigma_error:.16e} {worst_sigma_case:?}"
    );
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive open-shell central-difference recovery audit; run with --features slow-tests --release
fn o11_3_spin_matches_component_central_difference() {
    let mut owner_count = 0usize;
    let mut worst_gradient_error = 0.0_f64;
    let mut worst_sigma_error = 0.0_f64;
    let mut worst_gradient_case = None;
    let mut worst_sigma_case = None;

    for (owner, xyz, charge, unpaired) in [
        ("water_cation", "water.xyz", 1.0, 1usize),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1usize),
    ] {
        let root = fixture_root().join(owner);
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let mut structure = structure_from_xyz(&root.join(xyz), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let density = owner_density_channels(&fixture);
        assert_eq!(density.len(), 2, "O11.3d requires alpha/beta fixtures");
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let analytic =
            gxtb_spin_fixed_density_response(&structure, &model, &components, &density).unwrap();

        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += STEP;
                minus.positions[atom][cart] -= STEP;
                let plus_value = gxtb_spin_fixed_density_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap();
                let minus_value = gxtb_spin_fixed_density_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                let error = (analytic.gradient[[atom, cart]] - numerical).abs();
                if error > worst_gradient_error {
                    worst_gradient_error = error;
                    worst_gradient_case = Some((
                        owner,
                        atom,
                        cart,
                        analytic.gradient[[atom, cart]],
                        numerical,
                    ));
                }
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                for atom in 0..structure.natoms {
                    let displacement = STEP * structure.positions[atom][col];
                    plus.positions[atom][row] += displacement;
                    minus.positions[atom][row] -= displacement;
                }
                let plus_value = gxtb_spin_fixed_density_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap();
                let minus_value = gxtb_spin_fixed_density_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap();
                let numerical = (plus_value - minus_value) / (2.0 * STEP);
                let error = (analytic.sigma[[row, col]] - numerical).abs();
                if error > worst_sigma_error {
                    worst_sigma_error = error;
                    worst_sigma_case =
                        Some((owner, row, col, analytic.sigma[[row, col]], numerical));
                }
            }
        }
        owner_count += 1;
    }
    eprintln!(
        "O11.3d spin overlap owner: owners={owner_count} gradient_error={worst_gradient_error:.16e} sigma_error={worst_sigma_error:.16e} gradient_case={worst_gradient_case:?} sigma_case={worst_sigma_case:?} constant_response_exact_zero=true"
    );
    assert_eq!(owner_count, 2, "O11.3d alpha/beta owner count");
    assert!(worst_gradient_error <= O11_TOLERANCE);
    assert!(worst_sigma_error <= O11_TOLERANCE);
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive six-case central-difference recovery audit; run with --features slow-tests --release
fn o11_4_d4srev_owners_match_component_central_difference() {
    let labels = ["two_body_pair", "two_body_cn", "accepted_charge", "atm"];
    let mut owner_count = 0usize;
    let mut worst_gradient = [0.0_f64; 4];
    let mut worst_sigma = [0.0_f64; 4];
    let mut worst_case = [None; 4];
    for (owner, xyz, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(owner);
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let mut structure = structure_from_xyz(&root.join(xyz), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let density = owner_density_channels(&fixture);
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let response =
            gxtb_d4srev_fixed_density_response(&structure, &model, &components, &density).unwrap();
        let analytic = [
            &response.two_body_pair,
            &response.two_body_cn,
            &response.two_body_accepted_charge,
            &response.atm,
        ];
        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cart] += STEP;
                minus.positions[atom][cart] -= STEP;
                let plus_values = gxtb_d4srev_fixed_density_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap()
                .values;
                let minus_values = gxtb_d4srev_fixed_density_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap()
                .values;
                for component in 0..4 {
                    let numerical =
                        (plus_values[component] - minus_values[component]) / (2.0 * STEP);
                    let error = (analytic[component].gradient[[atom, cart]] - numerical).abs();
                    if error > worst_gradient[component] {
                        worst_gradient[component] = error;
                        worst_case[component] = Some((owner, atom, cart));
                    }
                }
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                for atom in 0..structure.natoms {
                    let displacement = STEP * structure.positions[atom][col];
                    plus.positions[atom][row] += displacement;
                    minus.positions[atom][row] -= displacement;
                }
                let plus_values = gxtb_d4srev_fixed_density_lagrangian(
                    &plus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap()
                .values;
                let minus_values = gxtb_d4srev_fixed_density_lagrangian(
                    &minus,
                    &structure,
                    &model,
                    &components,
                    &density,
                )
                .unwrap()
                .values;
                for component in 0..4 {
                    let numerical =
                        (plus_values[component] - minus_values[component]) / (2.0 * STEP);
                    worst_sigma[component] = worst_sigma[component]
                        .max((analytic[component].sigma[[row, col]] - numerical).abs());
                }
            }
        }
        owner_count += 1;
    }
    assert_eq!(owner_count, 6, "O11.4 D4S-rev owner count");
    for component in 0..4 {
        eprintln!(
            "O11.4 D4S-rev {}: gradient_error={:.16e} sigma_error={:.16e} worst_case={:?}",
            labels[component],
            worst_gradient[component],
            worst_sigma[component],
            worst_case[component]
        );
        assert!(
            worst_gradient[component] <= O11_TOLERANCE,
            "D4S-rev {} gradient mismatch {:.16e} {:?}",
            labels[component],
            worst_gradient[component],
            worst_case[component]
        );
        assert!(
            worst_sigma[component] <= O11_TOLERANCE,
            "D4S-rev {} sigma mismatch {:.16e}",
            labels[component],
            worst_sigma[component]
        );
    }
}

#![cfg(feature = "slow-tests")]

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;
use std::path::{Path, PathBuf};
use tb::xtb::gxtb;
use tb::xtb::singlepoint::{
    gxtb_h0_anisotropy_fixed_density_field_response, gxtb_o11_fixed_density_owner_panel_response,
};

const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb")
}

#[test]
#[cfg(feature = "slow-tests")]
fn owner_panel_total_matches_once_only_component_sum() {
    let expected_names = [
        "atomic_increment",
        "qvszp_eeqbc",
        "h0_acp_static_h1",
        "tb1",
        "tb2",
        "tb3",
        "tb4",
        "aes",
        "combined_exchange",
        "spin",
        "d4srev_pair_cn_charge",
        "d4srev_atm",
        "charge_dependent_repulsion",
        "final_overlap_lagrangian",
    ];
    let mut fixture_count = 0usize;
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
        let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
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

        fixture_count += 1;
    }
    assert_eq!(fixture_count, 6);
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
fn h0_anisotropy_field_writer_preserves_sigma() {
    let mut owner_count = 0usize;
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
        let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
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
        owner_count += 1;
    }
    assert_eq!(owner_count, 6, "O11.2d anisotropy owner count");
}

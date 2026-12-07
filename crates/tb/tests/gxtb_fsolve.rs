//! Released g-xTB SCF trajectories: given the captured Fock and overlap of every
//! cycle, the Rust eigensolve, Fermi filling, density and Mulliken projection must
//! reproduce the released binary for six molecules.
use std::fs;
use std::path::Path;
use tb::xtb::gxtb;

use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit};
use ndarray::Array2;
use serde_json::Value;
use tb::electronic::density::compute_density;
use tb::electronic::get_fermi_filling;
use tb::scf::solver::{solve_generalized_eigenvalue_with_solver, ScfEigensolver};

fn load_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    let payload = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("failed to read fixture {}: {error}", path.display()));
    serde_json::from_str(&payload)
        .unwrap_or_else(|error| panic!("failed to parse fixture {}: {error}", path.display()))
}

fn owner_fixture_path(owner: &str, name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("gxtb")
        .join(owner)
        .join(name)
}

fn owner_geometry_path(owner: &str) -> std::path::PathBuf {
    owner_fixture_path(owner, &format!("{owner}.xyz"))
}

fn numeric_values(value: &Value, label: &str) -> Vec<Real> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("{label} must be an array"))
        .iter()
        .map(|entry| {
            entry
                .as_f64()
                .unwrap_or_else(|| panic!("{label} contains a non-numeric value"))
        })
        .collect()
}

fn decode_hex(value: &Value, label: &str) -> Vec<u8> {
    let text = value
        .as_str()
        .unwrap_or_else(|| panic!("{label} must be a hexadecimal string"));
    assert_eq!(text.len() % 2, 0, "{label} hexadecimal length");
    (0..text.len())
        .step_by(2)
        .map(|offset| {
            u8::from_str_radix(&text[offset..offset + 2], 16)
                .unwrap_or_else(|_| panic!("{label} contains non-hexadecimal bytes"))
        })
        .collect()
}

fn exact_f64_values(value: &Value, label: &str) -> Vec<Real> {
    let bytes = decode_hex(value, label);
    assert_eq!(bytes.len() % 8, 0, "{label} f64 byte extent");
    bytes
        .chunks_exact(8)
        .map(|chunk| Real::from_le_bytes(chunk.try_into().expect("f64 bytes")))
        .collect()
}

fn exact_matrix_channel(channel: &Value, extent: usize, label: &str) -> Array2<Real> {
    let values = exact_f64_values(&channel["values_le_hex"], label);
    assert_eq!(values.len(), extent * extent, "{label} matrix extent");
    Array2::from_shape_fn((extent, extent), |(row, col)| values[col * extent + row])
}

fn exact_matrix_channels_values(
    channels: &Value,
    nspin: usize,
    extent: usize,
    label: &str,
) -> Vec<Real> {
    let channels = channels
        .as_array()
        .unwrap_or_else(|| panic!("{label} must be a matrix-channel array"));
    assert_eq!(channels.len(), nspin, "{label} spin-channel count");
    channels
        .iter()
        .enumerate()
        .flat_map(|(spin, channel)| {
            let values = exact_f64_values(
                &channel["values_le_hex"],
                &format!("{label}[{spin}] exact bytes"),
            );
            assert_eq!(
                values.len(),
                extent * extent,
                "{label}[{spin}] matrix extent"
            );
            values
        })
        .collect()
}

#[test]
fn six_case_terminal_electronic_trajectories_match() {
    let mut raw_recompose_max = (0.0_f64, String::new());
    let mut energy_max = (0.0_f64, String::new());
    let mut occupation_max = (0.0_f64, String::new());
    let mut density_max = (0.0_f64, String::new());
    let mut qsh_max = (0.0_f64, String::new());
    let mut qat_max = (0.0_f64, String::new());

    for owner in [
        "water_normal",
        "co2_linear",
        "nacl_236",
        "h2s_bent",
        "so2_bent",
        "sf6_octa",
    ] {
        let fixture: Value = load_json(&owner_fixture_path(owner, "scf_cycles.json"));
        let nao = fixture["dimensions"]["nao"].as_u64().unwrap() as usize;
        let overlap = exact_matrix_channel(&fixture["cycles"][0]["overlap"][0], nao, "overlap");
        let mut structure =
            read_structure(&owner_geometry_path(owner), None, CoordinateUnit::Angstrom)
                .unwrap_or_else(|error| panic!("{owner} geometry: {error}"));
        structure.total_charge = 0.0;
        structure.num_unpaired = 0;
        let model = gxtb::Model::from_gxtb_tables(&structure)
            .unwrap_or_else(|error| panic!("{owner} g-xTB model: {error}"));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
            .unwrap_or_else(|error| panic!("{owner} prepared pre-SCF state: {error}"));
        let cycles = fixture["released_fock_mixer_trajectory"]["cycles"]
            .as_array()
            .expect("released Fock trajectory cycles");

        for cycle in cycles {
            let iteration = cycle["iteration"].as_u64().unwrap() as usize;
            let raw = exact_matrix_channels_values(
                &cycle["raw_pre_mixer_fock"],
                1,
                nao,
                "raw pre-mixer Fock",
            );
            let electronic = exact_matrix_channels_values(
                &cycle["o8_electronic_fock"],
                1,
                nao,
                "O8 electronic Fock",
            );
            let classical = exact_f64_values(
                &cycle["frozen_classical_raw_pre_mixer_input"]["values_le_hex"],
                "frozen classical raw pre-mixer Fock",
            );
            for index in 0..raw.len() {
                let error = (electronic[index] + classical[index] - raw[index]).abs();
                if error > raw_recompose_max.0 {
                    raw_recompose_max =
                        (error, format!("{owner} cycle {iteration} element {index}"));
                }
            }

            let solve_fock =
                exact_matrix_channel(&cycle["mixed_solve_fock"][0], nao, "mixed solve Fock");
            let (energies, coefficients) = solve_generalized_eigenvalue_with_solver(
                &solve_fock,
                &overlap,
                ScfEigensolver::Sygvd,
            )
            .unwrap_or_else(|error| panic!("{owner} cycle {iteration} eigensolve: {error}"));
            let expected_energies =
                numeric_values(&cycle["orbital_energies"][0], "trajectory orbital energies");
            for (index, (actual, expected)) in energies.iter().zip(&expected_energies).enumerate() {
                let error = (actual - expected).abs();
                if error > energy_max.0 {
                    energy_max = (error, format!("{owner} cycle {iteration} orbital {index}"));
                }
            }

            let expected_occupations =
                numeric_values(&cycle["occupations"][0], "trajectory occupations");
            let electron_occupation = expected_occupations.iter().sum::<Real>();
            let (_, raw_occupations, _) =
                get_fermi_filling(0.5 * electron_occupation, 0.0, &energies);
            let logical_occupations = raw_occupations.mapv(|occupation| 2.0 * occupation);
            for (index, (actual, expected)) in logical_occupations
                .iter()
                .zip(&expected_occupations)
                .enumerate()
            {
                let error = (actual - expected).abs();
                if error > occupation_max.0 {
                    occupation_max = (error, format!("{owner} cycle {iteration} orbital {index}"));
                }
            }

            let density = compute_density(
                &coefficients,
                logical_occupations
                    .as_slice()
                    .expect("logical occupation slice"),
            );
            let expected_density =
                exact_matrix_channel(&cycle["output_density"][0], nao, "output density");
            for (index, (actual, expected)) in
                density.iter().zip(expected_density.iter()).enumerate()
            {
                let error = (actual - expected).abs();
                if error > density_max.0 {
                    density_max = (error, format!("{owner} cycle {iteration} element {index}"));
                }
            }

            let projected = model
                .fixed_density_wavefunction_from_density_channels(
                    &structure,
                    &prepared.acp_basis,
                    &prepared.scf_integrals,
                    std::slice::from_ref(&density),
                )
                .unwrap_or_else(|error| {
                    panic!("{owner} cycle {iteration} density projection: {error}")
                });
            let expected_qsh = numeric_values(&cycle["qsh"][0], "trajectory qsh");
            let expected_qat = numeric_values(&cycle["qat"][0], "trajectory qat");
            for (index, (actual, expected)) in projected.qsh[0].iter().zip(expected_qsh).enumerate()
            {
                let error = (actual - expected).abs();
                if error > qsh_max.0 {
                    qsh_max = (error, format!("{owner} cycle {iteration} shell {index}"));
                }
            }
            for (index, (actual, expected)) in projected.qat[0].iter().zip(expected_qat).enumerate()
            {
                let error = (actual - expected).abs();
                if error > qat_max.0 {
                    qat_max = (error, format!("{owner} cycle {iteration} atom {index}"));
                }
            }
        }

        let terminal = cycles.last().expect("terminal trajectory cycle");
        assert_eq!(terminal["terminal"].as_bool(), Some(true));
        assert_eq!(terminal["terminal_converged"].as_bool(), Some(true));
    }

    eprintln!(
        "O9.5 terminal trajectory maxima: raw_recompose={:.3e} energies={:.3e} occupations={:.3e} density={:.3e} qsh={:.3e} qat={:.3e}",
        raw_recompose_max.0,
        energy_max.0,
        occupation_max.0,
        density_max.0,
        qsh_max.0,
        qat_max.0,
    );
    assert!(
        raw_recompose_max.0 <= 1.0e-12,
        "raw Fock ownership first failure: {:.16e} at {}",
        raw_recompose_max.0,
        raw_recompose_max.1
    );
    assert!(
        energy_max.0 <= 1.0e-10,
        "trajectory orbital energies first failure: {:.16e} at {}",
        energy_max.0,
        energy_max.1
    );
    assert!(
        occupation_max.0 <= 1.0e-12,
        "trajectory occupations first failure: {:.16e} at {}",
        occupation_max.0,
        occupation_max.1
    );
    assert!(
        density_max.0 <= 1.0e-10,
        "trajectory density first failure: {:.16e} at {}",
        density_max.0,
        density_max.1
    );
    assert!(
        qsh_max.0 <= 1.0e-10,
        "trajectory qsh first failure: {:.16e} at {}",
        qsh_max.0,
        qsh_max.1
    );
    assert!(
        qat_max.0 <= 1.0e-10,
        "trajectory qat first failure: {:.16e} at {}",
        qat_max.0,
        qat_max.1
    );
}

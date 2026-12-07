//! O10 fixed-density classical-owner recovery gates.

use mctc::io::{read_structure, CoordinateUnit};
use ndarray::Array1;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use tb::container::ContainerCache;
use tb::disp::d4::D4Dispersion;
use tb::xtb::gxtb;

const OWNER_CASES: [&str; 6] = [
    "water",
    "methane",
    "water_cation",
    "hydroxyl_radical",
    "so2",
    "sf6",
];

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb")
}

fn load_json(path: &Path) -> Value {
    let payload = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("failed to read fixture {}: {error}", path.display()));
    serde_json::from_str(&payload)
        .unwrap_or_else(|error| panic!("failed to parse fixture {}: {error}", path.display()))
}

fn finite(value: &Value, label: &str) -> f64 {
    let value = value
        .as_f64()
        .unwrap_or_else(|| panic!("{label} must be a floating-point number"));
    assert!(value.is_finite(), "{label} must be finite");
    value
}

fn numeric_vector(value: &Value, label: &str) -> Vec<f64> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("{label} must be an array"))
        .iter()
        .enumerate()
        .map(|(index, value)| finite(value, &format!("{label}[{index}]")))
        .collect()
}

fn exact_le_f64_vector(value: &Value, label: &str) -> Vec<f64> {
    let hex = value
        .as_str()
        .unwrap_or_else(|| panic!("{label} must be one little-endian hex string"));
    assert_eq!(hex.len() % 16, 0, "{label} f64 hex extent");
    hex.as_bytes()
        .chunks_exact(16)
        .enumerate()
        .map(|(index, chunk)| {
            let chunk = std::str::from_utf8(chunk).expect("ASCII f64 hex");
            let mut bytes = [0_u8; 8];
            for byte in 0..8 {
                bytes[byte] = u8::from_str_radix(&chunk[2 * byte..2 * byte + 2], 16)
                    .unwrap_or_else(|error| panic!("{label}[{index}] invalid hex: {error}"));
            }
            f64::from_le_bytes(bytes)
        })
        .collect()
}

fn owner_case_geometry(owner: &str) -> (&'static str, f64, usize) {
    match owner {
        "water" => ("water.xyz", 0.0, 0),
        "methane" => ("methane.xyz", 0.0, 0),
        "water_cation" => ("water.xyz", 1.0, 1),
        "hydroxyl_radical" => ("hydroxyl.xyz", 0.0, 1),
        "so2" => ("so2.xyz", 0.0, 0),
        "sf6" => ("sf6.xyz", 0.0, 0),
        _ => panic!("unknown O10 owner case {owner}"),
    }
}

fn case_geometry(owner: &str) -> &'static str {
    match owner {
        "water_normal" => "water_normal.xyz",
        "co2_linear" => "co2_linear.xyz",
        "nacl_236" => "nacl_236.xyz",
        "h2s_bent" => "h2s_bent.xyz",
        "so2_bent" => "so2_bent.xyz",
        "sf6_octa" => "sf6_octa.xyz",
        _ => panic!("unknown O9 case {owner}"),
    }
}

#[test]
fn six_case_current_charge_linear_repulsion_energy_and_potential_match_released() {
    let root = fixture_root();
    for owner in OWNER_CASES {
        let fixture = load_json(&root.join(owner).join("classical_boundaries.json"));
        let (xyz, charge, unpaired) = owner_case_geometry(owner);
        let mut structure =
            read_structure(&root.join(owner).join(xyz), None, CoordinateUnit::Angstrom)
                .unwrap_or_else(|error| panic!("{owner} structure: {error}"));
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let model = gxtb::Model::from_gxtb_tables(&structure)
            .unwrap_or_else(|error| panic!("{owner} g-xTB model: {error}"));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap_or_else(|error| panic!("{owner} pre-SCF components: {error}"));

        let qat_all = numeric_vector(
            &fixture["accepted_charge_state"]["qat"]["values"],
            &format!("{owner} accepted qat"),
        );
        assert!(
            qat_all.len() >= structure.natoms,
            "{owner} accepted qat is shorter than nat"
        );
        let charges = &qat_all[..structure.natoms];
        let energy_record = fixture["energy_writers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|record| record["writer"].as_str() == Some("repulsion"))
            .unwrap_or_else(|| panic!("{owner} released repulsion energy writer"));
        let potential_record = fixture["potential_writers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|record| record["writer"].as_str() == Some("repulsion"))
            .unwrap_or_else(|| panic!("{owner} released repulsion potential writer"));
        let expected_energy = finite(
            &energy_record["delta_hartree"],
            &format!("{owner} released repulsion energy"),
        );
        let expected_potential = numeric_vector(
            &potential_record["vat_delta"],
            &format!("{owner} released repulsion potential"),
        );

        let mut energy_cache = model.new_cache();
        let actual_energy = model
            .repulsion_energy_from_pre_scf_state_with_charges(
                &prepared.state,
                charges,
                &mut energy_cache,
            )
            .unwrap_or_else(|error| panic!("{owner} current-charge repulsion energy: {error}"));
        let mut potential_cache = model.new_cache();
        let mut actual_potential = vec![0.0; structure.natoms];
        model
            .repulsion_charge_potential_from_pre_scf_state_with_charges(
                &prepared.state,
                charges,
                &mut potential_cache,
                &mut actual_potential,
            )
            .unwrap_or_else(|error| panic!("{owner} current-charge repulsion potential: {error}"));

        let energy_error = (actual_energy - expected_energy).abs();
        let potential_error = actual_potential
            .iter()
            .zip(&expected_potential)
            .map(|(&actual, &expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            energy_error <= 1.0e-10,
            "{owner} current-charge linear repulsion energy error {energy_error:.16e}: actual={actual_energy:.16e}, released={expected_energy:.16e}"
        );
        assert!(
            potential_error <= 1.0e-10,
            "{owner} current-charge linear repulsion potential error {potential_error:.16e}"
        );
    }
}

#[test]
fn all_cycle_frozen_classical_fock_decomposes_into_repulsion_and_d4_atom_owners() {
    let root = fixture_root();
    let mut reconstruction_max = 0.0_f64;
    let mut same_atom_diagonal_max = 0.0_f64;
    let mut d4_target_max = 0.0_f64;
    let mut d4_potential_error_max = 0.0_f64;
    for owner in [
        "water_normal",
        "co2_linear",
        "nacl_236",
        "h2s_bent",
        "so2_bent",
        "sf6_octa",
    ] {
        let fixture = load_json(&root.join(owner).join("scf_cycles.json"));
        let nao = fixture["dimensions"]["nao"].as_u64().unwrap() as usize;
        let nat = fixture["dimensions"]["nat"].as_u64().unwrap() as usize;
        let overlap = numeric_vector(
            &fixture["cycles"][0]["overlap"][0]["values_colmajor"],
            &format!("{owner} overlap"),
        );
        assert_eq!(overlap.len(), nao * nao);

        let mut structure = read_structure(
            &root.join(owner).join(case_geometry(owner)),
            None,
            CoordinateUnit::Angstrom,
        )
        .unwrap_or_else(|error| panic!("{owner} structure: {error}"));
        structure.total_charge = 0.0;
        structure.num_unpaired = 0;
        let model = gxtb::Model::from_gxtb_tables(&structure)
            .unwrap_or_else(|error| panic!("{owner} g-xTB model: {error}"));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .unwrap_or_else(|error| panic!("{owner} pre-SCF components: {error}"));
        let dispersion = D4Dispersion::from_gxtb(&structure);
        let basis = &prepared.acp_basis;
        assert_eq!(basis.nao, nao, "{owner} O9/rebuilt AO count");
        assert_eq!(basis.ao2at.len(), nao, "{owner} ao2at extent");

        let cycles = fixture["released_fock_mixer_trajectory"]["cycles"]
            .as_array()
            .unwrap_or_else(|| panic!("{owner} O9 cycles"));
        // The raw Fock for cycle n is built from the charge state entering
        // that cycle. The captured `qat` belongs to the density returned by
        // the same cycle and therefore becomes the input for cycle n+1.
        let mut input_qat = prepared.state.eeqbc_charges().to_vec();
        for cycle in cycles {
            let iteration = cycle["iteration"].as_u64().unwrap();
            let classical = exact_le_f64_vector(
                &cycle["frozen_classical_raw_pre_mixer_input"]["values_le_hex"],
                &format!("{owner} cycle {iteration} frozen classical"),
            );
            assert_eq!(classical.len(), nao * nao);
            let output_qat =
                numeric_vector(&cycle["qat"][0], &format!("{owner} cycle {iteration} qat"));
            assert_eq!(output_qat.len(), nat);
            assert_eq!(input_qat.len(), nat);

            let mut total_vat = vec![None::<f64>; nat];
            for ao in 0..nao {
                let atom = basis.ao2at[ao];
                let diagonal = ao * nao + ao;
                let sii = overlap[diagonal];
                assert!(sii.abs() > 1.0e-14, "{owner} AO {ao} zero overlap diagonal");
                let value = -classical[diagonal] / sii;
                if let Some(previous) = total_vat[atom] {
                    same_atom_diagonal_max = same_atom_diagonal_max.max((value - previous).abs());
                } else {
                    total_vat[atom] = Some(value);
                }
            }
            let total_vat = total_vat
                .into_iter()
                .enumerate()
                .map(|(atom, value)| {
                    value.unwrap_or_else(|| panic!("{owner} atom {atom} has no AO"))
                })
                .collect::<Vec<_>>();
            for col in 0..nao {
                for row in 0..nao {
                    let index = col * nao + row;
                    let expected = -overlap[index]
                        * 0.5
                        * (total_vat[basis.ao2at[row]] + total_vat[basis.ao2at[col]]);
                    reconstruction_max =
                        reconstruction_max.max((classical[index] - expected).abs());
                }
            }

            let mut repulsion_cache = model.new_cache();
            let mut repulsion_vat = vec![0.0; nat];
            model
                .repulsion_charge_potential_from_pre_scf_state_with_charges(
                    &prepared.state,
                    &input_qat,
                    &mut repulsion_cache,
                    &mut repulsion_vat,
                )
                .unwrap_or_else(|error| {
                    panic!("{owner} cycle {iteration} repulsion potential: {error}")
                });
            let d4_target = (0..nat)
                .map(|atom| total_vat[atom] - repulsion_vat[atom])
                .collect::<Vec<_>>();
            let mut d4_cache = ContainerCache::new();
            let d4_state = dispersion
                .d4srev_source_state_from_charge(
                    &structure,
                    &mut d4_cache,
                    &Array1::from_vec(input_qat.clone()),
                )
                .unwrap_or_else(|error| panic!("{owner} cycle {iteration} D4S-rev: {error}"));
            for atom in 0..nat {
                let d4_target = d4_target[atom];
                assert!(d4_target.is_finite());
                d4_target_max = d4_target_max.max(d4_target.abs());
                let d4_error = (d4_state.atom_potential[atom] - d4_target).abs();
                if d4_error > 1.0e-10 {
                    eprintln!(
                        "O10.4a D4 mismatch {owner} cycle={iteration} atom={atom} Rust={:.16e} target={d4_target:.16e} error={d4_error:.3e} total_vat={:.16e} repulsion={:.16e}",
                        d4_state.atom_potential[atom], total_vat[atom], repulsion_vat[atom]
                    );
                }
                d4_potential_error_max = d4_potential_error_max.max(d4_error);
            }
            input_qat = output_qat;
        }
    }
    assert!(
        same_atom_diagonal_max <= 1.0e-10,
        "released classical Fock is not one atom-potential owner per atom: {same_atom_diagonal_max:.16e}"
    );
    assert!(
        reconstruction_max <= 1.0e-10,
        "released classical Fock does not reconstruct from D4+repulsion vat ownership: {reconstruction_max:.16e}"
    );
    assert!(
        d4_target_max > 1.0e-12,
        "all-cycle decomposition must leave a visible D4 target"
    );
    assert!(
        d4_potential_error_max <= 1.0e-10,
        "Rust D4S-rev does not replace the frozen all-cycle D4 atom potential: {d4_potential_error_max:.16e}"
    );
    eprintln!(
        "O10.4a classical decomposition: same-atom={same_atom_diagonal_max:.3e}, full={reconstruction_max:.3e}, max|D4 target|={d4_target_max:.3e}, D4 potential={d4_potential_error_max:.3e}"
    );
}

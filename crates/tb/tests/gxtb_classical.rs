//! O10 fixed-density classical-owner recovery gates.

use mctc::io::{read_structure, CoordinateUnit};
use ndarray::Array1;
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use tb::container::ContainerCache;
use tb::disp::d4::D4Dispersion;
use tb::xtb::GxtbModel;

const OWNER_CASES: [&str; 6] = [
    "water",
    "methane",
    "water_cation",
    "hydroxyl_radical",
    "so2",
    "sf6",
];
const CLASSICAL_WRITERS: [&str; 2] = ["d4s_rev", "repulsion"];
const POTENTIAL_OUTPUTS: [&str; 5] = ["vat", "vsh", "vao", "vdp", "vqp"];

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb")
}

fn load_json(path: &Path) -> Value {
    let payload = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("failed to read fixture {}: {error}", path.display()));
    serde_json::from_str(&payload)
        .unwrap_or_else(|error| panic!("failed to parse fixture {}: {error}", path.display()))
}

fn require_sha256(value: &Value, label: &str) {
    let digest = value
        .as_str()
        .unwrap_or_else(|| panic!("{label} must be a SHA-256 string"));
    assert_eq!(digest.len(), 64, "{label} SHA-256 length");
    assert!(
        digest.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "{label} must contain only hexadecimal digits"
    );
}

fn finite(value: &Value, label: &str) -> f64 {
    let value = value
        .as_f64()
        .unwrap_or_else(|| panic!("{label} must be a floating-point number"));
    assert!(value.is_finite(), "{label} must be finite");
    value
}

fn validate_scalar_writer(record: &Value, label: &str) {
    let entry = finite(&record["entry_hartree"], &format!("{label} entry"));
    let returned = finite(&record["return_hartree"], &format!("{label} return"));
    let delta = finite(&record["delta_hartree"], &format!("{label} delta"));
    require_sha256(&record["entry_sha256"], &format!("{label} entry"));
    require_sha256(&record["return_sha256"], &format!("{label} return"));
    require_sha256(&record["delta_sha256"], &format!("{label} delta"));
    let error = (entry + delta - returned).abs();
    assert!(
        error <= 1.0e-12,
        "{label} scalar writer does not recompose: {error:.16e}"
    );
    assert!(
        finite(
            &record["recomposition_max_abs"],
            &format!("{label} recorded scalar recomposition")
        ) <= 1.0e-12,
        "{label} recorded scalar recomposition exceeds O10.1 tolerance"
    );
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

fn validate_vector_writer(record: &Value, label: &str) {
    let entry = numeric_vector(
        &record["vat_entry"]["values"],
        &format!("{label} vat_entry"),
    );
    let returned = numeric_vector(
        &record["vat_return"]["values"],
        &format!("{label} vat_return"),
    );
    let delta = numeric_vector(&record["vat_delta"], &format!("{label} vat_delta"));
    assert_eq!(entry.len(), returned.len(), "{label} entry/return size");
    assert_eq!(entry.len(), delta.len(), "{label} entry/delta size");
    assert!(!entry.is_empty(), "{label} must capture a non-empty vat");
    for (field, value) in [
        ("vat_entry", &record["vat_entry"]),
        ("vat_return", &record["vat_return"]),
    ] {
        require_sha256(&value["sha256"], &format!("{label} {field}"));
    }
    require_sha256(&record["vat_delta_sha256"], &format!("{label} vat_delta"));
    let error = entry
        .iter()
        .zip(&delta)
        .zip(&returned)
        .map(|((&entry, &delta), &returned)| (entry + delta - returned).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        error <= 1.0e-12,
        "{label} vector writer does not recompose: {error:.16e}"
    );
    assert!(
        finite(
            &record["recomposition_max_abs"],
            &format!("{label} recorded vector recomposition")
        ) <= 1.0e-12,
        "{label} recorded vector recomposition exceeds O10.1 tolerance"
    );

    let outputs = record["potential_outputs"]
        .as_object()
        .unwrap_or_else(|| panic!("{label} potential_outputs must be an object"));
    assert_eq!(
        outputs.len(),
        POTENTIAL_OUTPUTS.len(),
        "{label} output count"
    );
    for output_name in POTENTIAL_OUTPUTS {
        let output = outputs
            .get(output_name)
            .unwrap_or_else(|| panic!("{label} missing potential output {output_name}"));
        let output_entry = numeric_vector(
            &output["entry"]["values"],
            &format!("{label} {output_name} entry"),
        );
        let output_return = numeric_vector(
            &output["return"]["values"],
            &format!("{label} {output_name} return"),
        );
        let output_delta =
            numeric_vector(&output["delta"], &format!("{label} {output_name} delta"));
        assert_eq!(output_entry.len(), output_return.len());
        assert_eq!(output_entry.len(), output_delta.len());
        require_sha256(
            &output["entry"]["sha256"],
            &format!("{label} {output_name} entry"),
        );
        require_sha256(
            &output["return"]["sha256"],
            &format!("{label} {output_name} return"),
        );
        require_sha256(
            &output["delta_sha256"],
            &format!("{label} {output_name} delta"),
        );
        let output_error = output_entry
            .iter()
            .zip(&output_delta)
            .zip(&output_return)
            .map(|((&entry, &delta), &returned)| (entry + delta - returned).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            output_error <= 1.0e-12,
            "{label} {output_name} does not recompose: {output_error:.16e}"
        );
        assert!(
            finite(
                &output["recomposition_max_abs"],
                &format!("{label} {output_name} recorded recomposition")
            ) <= 1.0e-12,
            "{label} {output_name} recorded recomposition exceeds tolerance"
        );
    }
    let changed = record["changed_potential_outputs"]
        .as_array()
        .unwrap_or_else(|| panic!("{label} changed_potential_outputs must be an array"));
    assert_eq!(
        changed,
        &[Value::String("vat".to_string())],
        "{label} must write only the atom-charge potential channel"
    );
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

fn o9_case_geometry(owner: &str) -> &'static str {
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
fn o10_1_six_case_fixed_density_classical_boundaries_are_complete_hashed_and_exact() {
    let root = fixture_root();
    for owner in OWNER_CASES {
        let fixture_path = root.join(owner).join("classical_boundaries.json");
        let fixture = load_json(&fixture_path);
        let o0 = load_json(&root.join(owner).join("one_electron.json"));
        assert_eq!(
            fixture["schema_version"].as_u64(),
            Some(1),
            "{owner} schema"
        );
        assert_eq!(fixture["owner_fixture"].as_str(), Some(owner));
        assert_eq!(
            fixture["accepted_density_sha256"], o0["accepted_density_sha256"],
            "{owner} accepted-density binding"
        );
        assert_eq!(
            fixture["invocation_state_sha256"], o0["invocation_state_sha256"],
            "{owner} invocation-state binding"
        );
        assert_eq!(
            fixture["source_hashes_sha256"], o0["source_hashes_sha256"],
            "{owner} source-hash binding"
        );
        for field in ["accepted_density_sha256", "invocation_state_sha256"] {
            require_sha256(&fixture[field], &format!("{owner} {field}"));
        }
        let source_hashes = fixture["source_hashes_sha256"]
            .as_object()
            .unwrap_or_else(|| panic!("{owner} source_hashes_sha256 must be an object"));
        assert!(
            !source_hashes.is_empty(),
            "{owner} source hashes must be non-empty"
        );
        for (source, digest) in source_hashes {
            require_sha256(digest, &format!("{owner} source {source}"));
        }

        let increment = &fixture["atomic_increment"];
        let value = finite(
            &increment["energy_hartree"],
            &format!("{owner} atomic increment"),
        );
        assert!(value < 0.0, "{owner} atomic increment must be negative");
        require_sha256(
            &increment["energy_sha256"],
            &format!("{owner} atomic increment"),
        );
        require_sha256(
            &increment["source_sha256"],
            &format!("{owner} atomic increment source"),
        );

        let qstate = &fixture["accepted_charge_state"];
        assert_eq!(
            qstate["accepted_density_sha256"], fixture["accepted_density_sha256"],
            "{owner} charge state must bind the same accepted density"
        );
        for channel in ["qat", "qsh"] {
            require_sha256(&qstate[channel]["sha256"], &format!("{owner} {channel}"));
            assert!(
                !numeric_vector(&qstate[channel]["values"], &format!("{owner} {channel}"))
                    .is_empty(),
                "{owner} {channel} must be non-empty"
            );
        }

        let energy_writers = fixture["energy_writers"]
            .as_array()
            .unwrap_or_else(|| panic!("{owner} energy_writers must be an array"));
        let potential_writers = fixture["potential_writers"]
            .as_array()
            .unwrap_or_else(|| panic!("{owner} potential_writers must be an array"));
        assert_eq!(energy_writers.len(), CLASSICAL_WRITERS.len());
        assert_eq!(potential_writers.len(), CLASSICAL_WRITERS.len());
        let mut energy_seen = BTreeSet::new();
        let mut potential_seen = BTreeSet::new();
        for record in energy_writers {
            let writer = record["writer"]
                .as_str()
                .unwrap_or_else(|| panic!("{owner} energy writer name"));
            assert!(
                energy_seen.insert(writer),
                "{owner} duplicate energy {writer}"
            );
            validate_scalar_writer(record, &format!("{owner} {writer} energy"));
        }
        for record in potential_writers {
            let writer = record["writer"]
                .as_str()
                .unwrap_or_else(|| panic!("{owner} potential writer name"));
            assert!(
                potential_seen.insert(writer),
                "{owner} duplicate potential {writer}"
            );
            assert_eq!(
                record["accepted_density_sha256"], fixture["accepted_density_sha256"],
                "{owner} {writer} potential density binding"
            );
            validate_vector_writer(record, &format!("{owner} {writer} potential"));
        }
        let expected = CLASSICAL_WRITERS.into_iter().collect::<BTreeSet<_>>();
        assert_eq!(energy_seen, expected, "{owner} energy-writer inventory");
        assert_eq!(
            potential_seen, expected,
            "{owner} potential-writer inventory"
        );

        let provenance = &fixture["x86_capture_provenance"];
        for field in ["binary_sha256", "gdb_script_sha256", "transcript_sha256"] {
            require_sha256(&provenance[field], &format!("{owner} provenance {field}"));
        }
        assert_eq!(provenance["architecture"].as_str(), Some("x86_64"));
        assert_eq!(provenance["omp_num_threads"].as_u64(), Some(1));
        let flags = provenance["docker_flags"]
            .as_array()
            .unwrap_or_else(|| panic!("{owner} docker_flags must be an array"));
        for required in [
            "--privileged",
            "--cap-add=SYS_PTRACE",
            "--security-opt seccomp=unconfined",
            "--security-opt apparmor=unconfined",
        ] {
            assert!(
                flags.iter().any(|flag| flag.as_str() == Some(required)),
                "{owner} missing required x86 capture flag {required}"
            );
        }
    }
}

#[test]
fn o10_2_released_d4_density_writeback_is_active_and_energy_dual() {
    let root = fixture_root();
    let fixture = load_json(&root.join("water/d4_density_duality.json"));
    let o0 = load_json(&root.join("water/one_electron.json"));
    assert_eq!(fixture["schema_version"].as_u64(), Some(1));
    assert_eq!(fixture["owner_fixture"].as_str(), Some("water"));
    assert_eq!(
        fixture["accepted_density_sha256"], o0["accepted_density_sha256"],
        "O10.2 must bind the O0 accepted density"
    );
    assert_eq!(
        fixture["density_perturbation"]["flat_index"].as_u64(),
        Some(0),
        "O10.2 perturbs the first independent AO diagonal"
    );
    assert_eq!(fixture["density_perturbation"]["ao_row"].as_u64(), Some(0));
    assert_eq!(fixture["density_perturbation"]["ao_col"].as_u64(), Some(0));
    let step = finite(&fixture["density_perturbation"]["step"], "O10.2 step");
    assert!(step > 0.0 && step <= 1.0e-2);

    let minus = &fixture["samples"]["minus"];
    let base = &fixture["samples"]["base"];
    let plus = &fixture["samples"]["plus"];
    for (label, sample) in [("minus", minus), ("base", base), ("plus", plus)] {
        require_sha256(&sample["density_sha256"], &format!("O10.2 {label} density"));
        require_sha256(&sample["qat"]["sha256"], &format!("O10.2 {label} qat"));
        validate_scalar_writer(
            &sample["d4_energy_writer"],
            &format!("O10.2 {label} D4 energy"),
        );
        validate_vector_writer(
            &sample["d4_potential_writer"],
            &format!("O10.2 {label} D4 potential"),
        );
    }

    let qat_minus = numeric_vector(&minus["qat"]["values"], "O10.2 minus qat");
    let qat_base = numeric_vector(&base["qat"]["values"], "O10.2 base qat");
    let qat_plus = numeric_vector(&plus["qat"]["values"], "O10.2 plus qat");
    assert_eq!(qat_minus.len(), 3);
    assert_eq!(qat_base.len(), 3);
    assert_eq!(qat_plus.len(), 3);
    let dqdp = qat_plus
        .iter()
        .zip(&qat_minus)
        .map(|(&plus, &minus)| (plus - minus) / (2.0 * step))
        .collect::<Vec<_>>();
    assert!(
        (dqdp[0] + 1.0).abs() <= 1.0e-10,
        "first AO diagonal must map to oxygen charge with dq/dP=-1, got {}",
        dqdp[0]
    );
    assert!(dqdp[1].abs() <= 1.0e-10 && dqdp[2].abs() <= 1.0e-10);

    let eplus = finite(
        &plus["d4_energy_writer"]["delta_hartree"],
        "O10.2 plus D4 energy",
    );
    let eminus = finite(
        &minus["d4_energy_writer"]["delta_hartree"],
        "O10.2 minus D4 energy",
    );
    let numerical_dedp = (eplus - eminus) / (2.0 * step);
    let base_vat = numeric_vector(
        &base["d4_potential_writer"]["vat_delta"],
        "O10.2 base D4 vat",
    );
    let analytic_dedp = base_vat
        .iter()
        .zip(&dqdp)
        .map(|(&dedq, &dqdp)| dedq * dqdp)
        .sum::<f64>();
    assert!(
        (numerical_dedp - analytic_dedp).abs() <= 1.0e-10,
        "released D4 density duality: numerical={numerical_dedp:.16e}, analytic={analytic_dedp:.16e}"
    );
    assert!(
        finite(
            &fixture["potential_writeback_change_max_abs"],
            "O10.2 potential response"
        ) > 1.0e-12,
        "released D4 writeback must respond to the density perturbation"
    );
}

#[test]
fn o10_3_six_case_current_charge_linear_repulsion_energy_and_potential_match_released() {
    let root = fixture_root();
    for owner in OWNER_CASES {
        let fixture = load_json(&root.join(owner).join("classical_boundaries.json"));
        let (xyz, charge, unpaired) = owner_case_geometry(owner);
        let mut structure =
            read_structure(&root.join(owner).join(xyz), None, CoordinateUnit::Angstrom)
                .unwrap_or_else(|error| panic!("{owner} structure: {error}"));
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let model = GxtbModel::from_gxtb_tables(&structure)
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

    let source =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/repulsion/gxtb.rs"))
            .expect("read g-xTB repulsion runtime source for selector policy gate");
    for forbidden in [
        concat!("TB_GXTB_", "REPULSION_ROUTE"),
        concat!("TB_GXTB_", "INCLUDE_REPULSION_SCALAR"),
        "GxtbRepulsionVariationalRoute",
        "gxtb_repulsion_variational_route",
        "set_gxtb_repulsion_variational_route_for_tests",
    ] {
        assert!(
            !source.contains(forbidden),
            "normal-runtime repulsion selector {forbidden} must be deleted after O10.3"
        );
    }
}

#[test]
fn o10_4a_all_cycle_frozen_classical_fock_decomposes_into_repulsion_and_d4_atom_owners() {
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
            &root.join(owner).join(o9_case_geometry(owner)),
            None,
            CoordinateUnit::Angstrom,
        )
        .unwrap_or_else(|error| panic!("{owner} structure: {error}"));
        structure.total_charge = 0.0;
        structure.num_unpaired = 0;
        let model = GxtbModel::from_gxtb_tables(&structure)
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

#[test]
#[cfg(feature = "binary-audit-tests")]
fn o10_4b_released_d4srev_constructor_matches_six_case_fixed_density_boundaries() {
    let root = fixture_root();
    for owner in OWNER_CASES {
        let (geometry, charge, unpaired) = owner_case_geometry(owner);
        let fixture = load_json(&root.join(owner).join("classical_boundaries.json"));
        let mut structure = read_structure(
            &root.join(owner).join(geometry),
            None,
            CoordinateUnit::Angstrom,
        )
        .unwrap_or_else(|error| panic!("{owner} structure: {error}"));
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;

        let mut q_values = numeric_vector(
            &fixture["accepted_charge_state"]["qat"]["values"],
            &format!("{owner} accepted qat"),
        );
        // Unrestricted fixtures store [charge, magnetization] columns in
        // Fortran order. D4S-rev owns only the first (charge) column.
        q_values.truncate(structure.natoms);
        let q = Array1::from_vec(q_values);
        let energy_record = fixture["energy_writers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|record| record["writer"].as_str() == Some("d4s_rev"))
            .unwrap_or_else(|| panic!("{owner} released D4 energy"));
        let potential_record = fixture["potential_writers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|record| record["writer"].as_str() == Some("d4s_rev"))
            .unwrap_or_else(|| panic!("{owner} released D4 potential"));
        let expected_energy = finite(
            &energy_record["delta_hartree"],
            &format!("{owner} D4 energy"),
        );
        let mut expected_potential = numeric_vector(
            &potential_record["vat_delta"],
            &format!("{owner} D4 potential"),
        );
        expected_potential.truncate(structure.natoms);

        let dispersion = D4Dispersion::from_inactive_released_binary_audit(&structure);
        let mut cache = ContainerCache::new();
        let state = dispersion
            .d4srev_source_state_from_charge(&structure, &mut cache, &q)
            .unwrap_or_else(|error| panic!("{owner} D4S-rev source state: {error}"));
        // The fixed-density `d4s_rev` writer is the self-consistent two-body
        // contribution. The non-self-consistent ATM energy is a separate
        // exactly-once scalar owner and is gated in O10.5.
        let energy_error = (state.two_body_energy - expected_energy).abs();
        let potential_error = state
            .atom_potential
            .iter()
            .zip(&expected_potential)
            .map(|(&actual, &expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "O10.4b {owner}: pair={:.16e} atm={:.16e} released={:.16e} energy_error={:.3e} potential_error={:.3e}",
            state.two_body_energy,
            state.atm_energy,
            expected_energy,
            energy_error,
            potential_error,
        );
        assert!(
            energy_error <= 1.0e-10,
            "{owner} D4S-rev energy error {energy_error:.16e}"
        );
        assert!(
            potential_error <= 1.0e-10,
            "{owner} D4S-rev potential error {potential_error:.16e}"
        );
    }
}

#[test]
#[cfg(feature = "binary-audit-tests")]
fn o10_5a_released_d4srev_non_self_consistent_energy_matches_six_case_x86_boundary() {
    // Printed by the released x86 constructor before SCF, then causally bound
    // to dftd4_model_type::get_dispersion3_derivs and the screened three-body
    // virtual dispatch. D4S-rev evaluates this owner at q=0, so water and its
    // cation share the same non-self-consistent scalar.
    const EXPECTED: [(&str, f64); 6] = [
        ("water", 9.665_357_648_353_2e-8),
        ("methane", 2.551_866_009_710_9e-5),
        ("water_cation", 9.665_357_648_353_2e-8),
        ("hydroxyl_radical", 0.0),
        ("so2", -3.404_838_064_318_6e-7),
        ("sf6", 4.824_639_828_017_7e-4),
    ];

    let root = fixture_root();
    for (owner, expected_energy) in EXPECTED {
        let (geometry, charge, unpaired) = owner_case_geometry(owner);
        let fixture = load_json(&root.join(owner).join("classical_boundaries.json"));
        let mut structure = read_structure(
            &root.join(owner).join(geometry),
            None,
            CoordinateUnit::Angstrom,
        )
        .unwrap_or_else(|error| panic!("{owner} structure: {error}"));
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;

        let mut q_values = numeric_vector(
            &fixture["accepted_charge_state"]["qat"]["values"],
            &format!("{owner} accepted qat"),
        );
        q_values.truncate(structure.natoms);
        let q = Array1::from_vec(q_values);

        let dispersion = D4Dispersion::from_inactive_released_binary_audit(&structure);
        let mut cache = ContainerCache::new();
        let state = dispersion
            .d4srev_source_state_from_charge(&structure, &mut cache, &q)
            .unwrap_or_else(|error| panic!("{owner} D4S-rev source state: {error}"));
        let error = (state.atm_energy - expected_energy).abs();
        eprintln!(
            "O10.5a {owner}: actual={:.16e} released={expected_energy:.16e} error={error:.3e}",
            state.atm_energy,
        );
        assert!(
            error <= 1.0e-12,
            "{owner} D4S-rev non-self-consistent energy error {error:.16e}"
        );
    }
}

#![cfg(feature = "gxtb-audit")]

//! Stage-0 component-boundary fixtures: released TB3 shell-only cubic and
//! frozen SO₂ / SF₆ restart availability.

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{Array1, Array2};
use std::path::PathBuf;
use tb::basis::BasisSet;
use tb::xtb::gxtb::charge::GxtbThirdOrderShellTb;

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb")
}

const MCTC_BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;

/// SO₂ fixture geometry (xyz is Angstrom; Structure stores Bohr).
fn so2_structure() -> Structure {
    Structure::new(
        vec![Element::Sulfur, Element::Oxygen, Element::Oxygen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(
                1.235_975_841 * MCTC_BOHR_PER_ANGSTROM,
                0.0,
                0.720_799_806 * MCTC_BOHR_PER_ANGSTROM,
            ),
            Point3::new(
                -1.235_975_841 * MCTC_BOHR_PER_ANGSTROM,
                0.0,
                0.720_799_806 * MCTC_BOHR_PER_ANGSTROM,
            ),
        ],
    )
    .unwrap()
}

/// SF₆ fixture geometry (xyz is Angstrom; Structure stores Bohr).
fn sf6_structure() -> Structure {
    let r = 1.564 * MCTC_BOHR_PER_ANGSTROM;
    Structure::new(
        vec![
            Element::Sulfur,
            Element::Fluorine,
            Element::Fluorine,
            Element::Fluorine,
            Element::Fluorine,
            Element::Fluorine,
            Element::Fluorine,
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(r, 0.0, 0.0),
            Point3::new(-r, 0.0, 0.0),
            Point3::new(0.0, r, 0.0),
            Point3::new(0.0, -r, 0.0),
            Point3::new(0.0, 0.0, r),
            Point3::new(0.0, 0.0, -r),
        ],
    )
    .unwrap()
}

fn water_structure_bohr() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(
                0.758_602 * MCTC_BOHR_PER_ANGSTROM,
                0.0,
                0.504_284 * MCTC_BOHR_PER_ANGSTROM,
            ),
            Point3::new(
                -0.758_602 * MCTC_BOHR_PER_ANGSTROM,
                0.0,
                0.504_284 * MCTC_BOHR_PER_ANGSTROM,
            ),
        ],
    )
    .unwrap()
}

fn owner_panel_structure_from_xyz(path: &std::path::Path, atomic_numbers: &[usize]) -> Structure {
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
                fields[1].parse::<Real>().unwrap() * MCTC_BOHR_PER_ANGSTROM,
                fields[2].parse::<Real>().unwrap() * MCTC_BOHR_PER_ANGSTROM,
                fields[3].parse::<Real>().unwrap() * MCTC_BOHR_PER_ANGSTROM,
            )
        })
        .collect::<Vec<_>>();
    let elements = atomic_numbers
        .iter()
        .map(|&atomic_number| Element::from_atomic_number(atomic_number as u8).unwrap())
        .collect::<Vec<_>>();
    Structure::new(elements, positions).unwrap()
}

fn assert_close(actual: Real, expected: Real, tol: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual}, expected={expected}, tol={tol}"
    );
}

const O8_OWNER_LABELS: [&str; 8] = [
    "h0_acp",
    "tb1",
    "tb2",
    "tb3",
    "tb4",
    "aes",
    "released_exchange",
    "spin",
];

fn validate_o8_released_electronic_subtotal_fixture(
    fixture: &serde_json::Value,
    owner_name: &str,
    owner: &serde_json::Value,
) -> Result<(), String> {
    if fixture["schema_version"].as_u64() != Some(1) {
        return Err("O8.3 fixture schema_version must be 1".to_string());
    }
    if fixture["owner_fixture"].as_str() != Some(owner_name) {
        return Err(format!("O8.3 owner fixture must be {owner_name}"));
    }
    for field in [
        "accepted_density_sha256",
        "invocation_state_sha256",
        "source_hashes_sha256",
    ] {
        if fixture[field] != owner[field] {
            return Err(format!("O8.3 {field} does not bind the O0 owner"));
        }
    }

    let labels = fixture["owner_labels"]
        .as_array()
        .ok_or_else(|| "O8.3 owner_labels must be an array".to_string())?;
    let actual_labels = labels
        .iter()
        .map(|label| {
            label
                .as_str()
                .ok_or_else(|| "O8.3 owner label must be a string".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    if actual_labels != O8_OWNER_LABELS {
        return Err(format!(
            "O8.3 owner labels must be exactly {O8_OWNER_LABELS:?}, got {actual_labels:?}"
        ));
    }

    let components = fixture["component_energies_hartree"]
        .as_array()
        .ok_or_else(|| "O8.3 component_energies_hartree must be an array".to_string())?;
    if components.len() != O8_OWNER_LABELS.len() {
        return Err(format!(
            "O8.3 has {} component energies, expected {}",
            components.len(),
            O8_OWNER_LABELS.len()
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut recomposed = 0.0;
    for component in components {
        let label = component["owner"]
            .as_str()
            .ok_or_else(|| "O8.3 component owner must be a string".to_string())?;
        if !O8_OWNER_LABELS.contains(&label) {
            return Err(format!("O8.3 unknown component owner {label}"));
        }
        if !seen.insert(label) {
            return Err(format!("O8.3 duplicate component owner {label}"));
        }
        let value = component["energy_hartree"]
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| format!("O8.3 {label} energy must be finite"))?;
        let writer = component["binary_writer"]
            .as_str()
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| format!("O8.3 {label} needs a binary writer"))?;
        let return_pc = component["return_pc"]
            .as_str()
            .filter(|value| value.starts_with("0x"))
            .ok_or_else(|| format!("O8.3 {label} needs a return PC"))?;
        let _ = (writer, return_pc);
        recomposed += value;
    }
    if seen.len() != O8_OWNER_LABELS.len() {
        return Err("O8.3 is missing a named component owner".to_string());
    }
    let subtotal = fixture["electronic_subtotal_hartree"]
        .as_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| "O8.3 electronic subtotal must be finite".to_string())?;
    if (recomposed - subtotal).abs() > 1.0e-12 {
        return Err(format!(
            "O8.3 component sum {recomposed:.16e} does not recompose subtotal {subtotal:.16e}"
        ));
    }

    let boundary = &fixture["binary_boundary"];
    if boundary["function"].as_str() != Some("tblite_scf_iterator_mp_next_scf_.A")
        || boundary["function_entry_pc"].as_str() != Some("0x1223c30")
        || boundary["post_spin_pc"].as_str() != Some("0x1224c97")
        || boundary["next_writer"].as_str() != Some("interactions")
        || boundary["next_writer_call_pc"].as_str() != Some("0x1224d21")
    {
        return Err(
            "O8.3 capture is outside the released post-spin/pre-interactions boundary".to_string(),
        );
    }
    let call_order = boundary["writer_call_order"]
        .as_array()
        .ok_or_else(|| "O8.3 writer_call_order must be an array".to_string())?
        .iter()
        .map(|entry| entry.as_str().unwrap_or_default())
        .collect::<Vec<_>>();
    let expected_order = [
        "h0_trace",
        "coulomb",
        "dispersion",
        "exchange",
        "repulsion",
        "spin",
        "interactions",
    ];
    if call_order != expected_order {
        return Err(format!(
            "O8.3 released writer order must be {expected_order:?}, got {call_order:?}"
        ));
    }
    if boundary["subtotal_construction"].as_str()
        != Some("electronic_writer_deltas_excluding_interleaved_dispersion_and_repulsion")
    {
        return Err("O8.3 must explicitly exclude interleaved classical writers".to_string());
    }

    let provenance = &fixture["x86_capture_provenance"];
    for field in ["binary_sha256", "gdb_script_sha256", "transcript_sha256"] {
        let digest = provenance[field]
            .as_str()
            .ok_or_else(|| format!("O8.3 x86 provenance needs {field}"))?;
        if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(format!("O8.3 x86 provenance has invalid {field}"));
        }
    }
    if provenance["omp_num_threads"].as_u64() != Some(1)
        || provenance["docker_flags"]
            != serde_json::json!([
                "--privileged",
                "--cap-add=SYS_PTRACE",
                "--security-opt seccomp=unconfined",
                "--security-opt apparmor=unconfined"
            ])
    {
        return Err("O8.3 x86 capture must use the unrestricted ptrace route".to_string());
    }

    let density = &fixture["density_replay"];
    if density["restore_pc"].as_str() != Some("0x1224707")
        || density["accepted_density_sha256"] != fixture["accepted_density_sha256"]
        || density["restored_density_sha256"] != fixture["accepted_density_sha256"]
        || density["energy_density_sha256"] != fixture["accepted_density_sha256"]
    {
        return Err("O8.3 energy writers are not bound to the restored O0 density".to_string());
    }
    if density["max_abs_restore_change"]
        .as_f64()
        .filter(|value| value.is_finite() && *value > 0.0)
        .is_none()
    {
        return Err("O8.3 density restore proof is vacuous".to_string());
    }

    let writer_trace = fixture["binary_writer_trace"]
        .as_array()
        .ok_or_else(|| "O8.3 binary_writer_trace must be an array".to_string())?;
    let expected_trace = [
        "h0_trace",
        "tb1",
        "tb2",
        "aes",
        "tb3",
        "tb4",
        "dispersion",
        "exchange",
        "repulsion",
        "spin",
        "interactions",
    ];
    if writer_trace.len() != expected_trace.len()
        || writer_trace
            .iter()
            .zip(expected_trace)
            .any(|(entry, expected)| entry["writer"].as_str() != Some(expected))
    {
        return Err("O8.3 binary writer trace is incomplete or reordered".to_string());
    }
    let excluded = &fixture["excluded_interleaved_writers_hartree"];
    let full_recomposition = subtotal
        + excluded["entropy"].as_f64().unwrap_or(f64::NAN)
        + excluded["dispersion"].as_f64().unwrap_or(f64::NAN)
        + excluded["repulsion"].as_f64().unwrap_or(f64::NAN)
        + excluded["interactions"].as_f64().unwrap_or(f64::NAN);
    let post_interactions = fixture["post_interactions_total_hartree"]
        .as_f64()
        .unwrap_or(f64::NAN);
    if !full_recomposition.is_finite()
        || !post_interactions.is_finite()
        || (full_recomposition - post_interactions).abs() > 1.0e-12
        || fixture["full_writer_recomposition_max_abs"]
            .as_f64()
            .filter(|value| value.is_finite() && *value <= 1.0e-12)
            .is_none()
    {
        return Err("O8.3 full binary writer trace does not recompose".to_string());
    }
    Ok(())
}

fn read_fortran_records(path: &std::path::Path) -> Vec<Vec<u8>> {
    let bytes = std::fs::read(path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    let mut records = Vec::new();
    let mut cursor = 0;
    while cursor < bytes.len() {
        assert!(cursor + 4 <= bytes.len(), "truncated leading record marker");
        let width = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        assert!(
            cursor + width + 4 <= bytes.len(),
            "truncated Fortran record payload"
        );
        let payload = bytes[cursor..cursor + width].to_vec();
        cursor += width;
        let trailing = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
        cursor += 4;
        assert_eq!(trailing, width, "Fortran record marker mismatch");
        records.push(payload);
    }
    records
}

fn f64_record(payload: &[u8]) -> Vec<Real> {
    assert_eq!(payload.len() % 8, 0, "f64 record byte width");
    payload
        .chunks_exact(8)
        .map(|chunk| Real::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

#[test]
fn so2_and_sf6_frozen_restarts_exist_byte_stable() {
    for name in ["so2", "sf6"] {
        let restart = fixture_root().join(name).join("reference/xtbrestart");
        assert!(
            restart.is_file(),
            "missing frozen restart {}",
            restart.display()
        );
        let bytes = std::fs::metadata(&restart).unwrap().len();
        assert!(bytes > 100, "{name} restart too small ({bytes} bytes)");
        let stdout = fixture_root().join(name).join("reference/stdout.txt");
        assert!(stdout.is_file(), "missing binary stdout for {name}");
    }
}

#[test]
fn water_accepted_density_solve_fock_fixture_is_strict_and_symmetric() {
    let path = fixture_root().join("water/solve_fock.json");
    let fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display())),
    )
    .expect("parse water solve-Fock fixture");
    assert_eq!(fixture["schema_version"].as_u64(), Some(1));
    assert_eq!(fixture["nao"].as_u64(), Some(6));
    assert_eq!(fixture["nspin"].as_u64(), Some(1));
    assert_eq!(fixture["source"]["probe"].as_str(), Some("scf-get-density"));
    for field in ["binary", "xyz", "restart"] {
        let digest = fixture["source_hashes_sha256"][field]
            .as_str()
            .unwrap_or_else(|| panic!("water solve-Fock fixture missing {field} SHA-256"));
        assert_eq!(digest.len(), 64, "{field} SHA-256 width");
        assert!(
            digest.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "{field} SHA-256 must be hexadecimal"
        );
    }

    let record = fixture["descriptors"]
        .as_array()
        .and_then(|records| records.first())
        .expect("water solve-Fock call record");
    assert_eq!(record["call_index"].as_u64(), Some(1));
    assert_eq!(record["solve_fock_shape"], serde_json::json!([6, 6, 1]));
    assert_eq!(record["overlap_shape"], serde_json::json!([6, 6]));
    assert_eq!(record["density_shape"], serde_json::json!([6, 6, 1]));
    for name in ["solve_fock", "overlap", "density"] {
        let values = record[name]
            .as_array()
            .unwrap_or_else(|| panic!("water solve-Fock fixture missing {name}"));
        assert_eq!(values.len(), 36, "{name} extent");
        for col in 0..6 {
            for row in 0..6 {
                let left = values[col * 6 + row].as_f64().expect("finite matrix value");
                let right = values[row * 6 + col].as_f64().expect("finite matrix value");
                assert!(
                    (left - right).abs() <= 1.0e-12,
                    "{name} must be symmetric at ({row},{col}): {left} vs {right}"
                );
            }
        }
    }

    let restart_path = fixture_root().join("water/reference/xtbrestart");
    let restart_records = read_fortran_records(&restart_path);
    assert_eq!(restart_records.len(), 5, "water restart record count");
    let restart_density = f64_record(&restart_records[4]);
    let captured_density = record["density"]
        .as_array()
        .expect("water captured density")
        .iter()
        .map(|value| value.as_f64().expect("finite captured density"))
        .collect::<Vec<_>>();
    let max_abs = captured_density
        .iter()
        .zip(&restart_density)
        .map(|(captured, restart)| (captured - restart).abs())
        .fold(0.0_f64, Real::max);
    assert!(
        max_abs <= 1.0e-15,
        "captured solve-Fock call must consume the frozen accepted density; max_abs={max_abs:.16e}"
    );
}

#[test]
fn owner_panel_solve_fock_fixtures_match_frozen_restart_densities() {
    let cases = [
        (
            "water",
            6_usize,
            1_usize,
            0_i64,
            0_i64,
            false,
            false,
            vec![8, 1, 1],
        ),
        ("methane", 8, 1, 0, 0, false, false, vec![6, 1, 1, 1, 1]),
        ("water_cation", 6, 2, 1, 1, true, true, vec![8, 1, 1]),
        ("hydroxyl_radical", 5, 2, 0, 1, true, true, vec![8, 1]),
        // The released heavy-element runs retain two solve channels even at
        // uhf=0; channel count is therefore not inferred from unpaired count.
        ("so2", 17, 2, 0, 0, true, true, vec![16, 8, 8]),
        ("sf6", 33, 2, 0, 0, true, true, vec![16, 9, 9, 9, 9, 9, 9]),
    ];

    for (name, nao, nspin, charge, unpaired, charge_explicit, unpaired_explicit, atomic_numbers) in
        cases
    {
        let path = fixture_root().join(name).join("solve_fock.json");
        assert!(
            path.is_file(),
            "missing O0 solve-Fock fixture {}",
            path.display()
        );
        let fixture: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display())),
        )
        .unwrap_or_else(|err| panic!("failed to parse {}: {err}", path.display()));
        assert_eq!(fixture["schema_version"].as_u64(), Some(1), "{name} schema");
        assert_eq!(fixture["nao"].as_u64(), Some(nao as u64), "{name} nao");
        assert_eq!(
            fixture["nspin"].as_u64(),
            Some(nspin as u64),
            "{name} nspin"
        );
        assert_eq!(
            fixture["source"]["charge"].as_i64(),
            Some(charge),
            "{name} charge"
        );
        assert_eq!(
            fixture["source"]["unpaired"].as_i64(),
            Some(unpaired),
            "{name} unpaired"
        );
        assert_eq!(
            fixture["source"]["charge_flag_explicit"].as_bool(),
            Some(charge_explicit),
            "{name} charge flag presence"
        );
        assert_eq!(
            fixture["source"]["unpaired_flag_explicit"].as_bool(),
            Some(unpaired_explicit),
            "{name} unpaired flag presence"
        );
        assert_eq!(
            fixture["atomic_numbers"],
            serde_json::json!(atomic_numbers),
            "{name} atomic numbers"
        );
        for field in ["binary", "xyz", "restart"] {
            let digest = fixture["source_hashes_sha256"][field]
                .as_str()
                .unwrap_or_else(|| panic!("{name} missing {field} SHA-256"));
            assert_eq!(digest.len(), 64, "{name} {field} SHA-256 width");
        }

        let record = fixture["descriptors"]
            .as_array()
            .and_then(|records| records.first())
            .unwrap_or_else(|| panic!("{name} solve-Fock record"));
        assert_eq!(
            record["call_index"].as_u64(),
            Some(1),
            "{name} accepted call"
        );
        assert_eq!(
            record["solve_fock_shape"],
            serde_json::json!([nao, nao, nspin]),
            "{name} solve-Fock shape"
        );
        assert_eq!(
            record["density_shape"],
            serde_json::json!([nao, nao, nspin]),
            "{name} density shape"
        );
        assert_eq!(
            record["overlap_shape"],
            serde_json::json!([nao, nao]),
            "{name} overlap shape"
        );
        let expected_matrix_values = nao * nao * nspin;
        for matrix in ["solve_fock", "density"] {
            assert_eq!(
                record[matrix].as_array().map(Vec::len),
                Some(expected_matrix_values),
                "{name} {matrix} extent"
            );
        }
        assert_eq!(
            record["overlap"].as_array().map(Vec::len),
            Some(nao * nao),
            "{name} overlap extent"
        );

        let restart_path = fixture_root().join(name).join("reference/xtbrestart");
        let restart_records = read_fortran_records(&restart_path);
        assert_eq!(restart_records.len(), 5, "{name} restart record count");
        let restart_density = f64_record(&restart_records[4]);
        let captured_density = record["density"]
            .as_array()
            .unwrap_or_else(|| panic!("{name} captured density"))
            .iter()
            .map(|value| value.as_f64().expect("finite captured density"))
            .collect::<Vec<_>>();
        assert_eq!(
            captured_density.len(),
            restart_density.len(),
            "{name} density extent"
        );
        let max_abs = captured_density
            .iter()
            .zip(&restart_density)
            .map(|(captured, restart)| (captured - restart).abs())
            .fold(0.0_f64, Real::max);
        assert!(
            max_abs <= 1.0e-12,
            "{name} captured density must match frozen restart; max_abs={max_abs:.16e}"
        );
    }
}

#[test]
fn owner_panel_kfock_fixtures_are_density_matched_and_reconstruct_final_fock() {
    let cases = [
        ("water", 6_usize, 1_usize),
        ("methane", 8, 1),
        ("water_cation", 6, 2),
        ("hydroxyl_radical", 5, 2),
        ("so2", 17, 2),
        ("sf6", 33, 2),
    ];

    for (name, nao, nspin) in cases {
        let solve_path = fixture_root().join(name).join("solve_fock.json");
        let solve: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&solve_path).expect("read solve-Fock fixture"),
        )
        .expect("parse solve-Fock fixture");
        let solve_record = solve["descriptors"]
            .as_array()
            .and_then(|records| records.first())
            .expect("solve-Fock record");
        let solve_values = solve_record["solve_fock"]
            .as_array()
            .expect("solve-Fock values");
        let block = nao * nao;

        for spin in 0..nspin {
            let file = if nspin == 1 {
                "kfock.json".to_string()
            } else {
                format!("kfock_spin{spin}.json")
            };
            let path = fixture_root().join(name).join(file);
            assert!(
                path.is_file(),
                "missing O1 KFOCK fixture {}",
                path.display()
            );
            let fixture: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(&path)
                    .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display())),
            )
            .unwrap_or_else(|err| panic!("failed to parse {}: {err}", path.display()));
            assert_eq!(fixture["schema_version"].as_u64(), Some(2), "{name} schema");
            assert_eq!(
                fixture["owner_fixture"].as_str(),
                Some(name),
                "{name} owner"
            );
            assert_eq!(fixture["nao"].as_u64(), Some(nao as u64), "{name} nao");
            assert_eq!(
                fixture["nspin"].as_u64(),
                Some(nspin as u64),
                "{name} nspin"
            );
            assert_eq!(
                fixture["spin_index"].as_u64(),
                Some(spin as u64),
                "{name} spin"
            );
            assert_eq!(fixture["accepted_scf_call_index"].as_u64(), Some(1));
            assert_eq!(fixture["matched_kfock_call_index"].as_u64(), Some(1));
            assert!(
                fixture["density_match_max_abs"].as_f64().unwrap() <= 1.0e-12,
                "{name} spin {spin} density match"
            );
            for digest in ["accepted_density_sha256", "invocation_state_sha256"] {
                assert_eq!(
                    fixture[digest].as_str().map(str::len),
                    Some(64),
                    "{name} spin {spin} {digest}"
                );
            }

            let matrices = ["kfock_delta", "final_solve_fock", "pre_exchange_fock"];
            for matrix in matrices {
                let rows = fixture[matrix]
                    .as_array()
                    .unwrap_or_else(|| panic!("{name} spin {spin} missing {matrix}"));
                assert_eq!(rows.len(), nao, "{name} spin {spin} {matrix} rows");
                for row in 0..nao {
                    assert_eq!(
                        rows[row].as_array().map(Vec::len),
                        Some(nao),
                        "{name} spin {spin} {matrix} row {row}"
                    );
                    for col in 0..nao {
                        let left = rows[row][col].as_f64().expect("finite matrix value");
                        let right = rows[col][row].as_f64().expect("finite matrix value");
                        assert!(
                            (left - right).abs() <= 1.0e-12,
                            "{name} spin {spin} {matrix} asymmetric at ({row},{col})"
                        );
                    }
                }
            }

            let mut final_match_max = 0.0_f64;
            let mut reconstruction_max = 0.0_f64;
            for row in 0..nao {
                for col in 0..nao {
                    let flat = spin * block + row * nao + col;
                    let expected_final = solve_values[flat].as_f64().unwrap();
                    let final_value = fixture["final_solve_fock"][row][col].as_f64().unwrap();
                    let pre = fixture["pre_exchange_fock"][row][col].as_f64().unwrap();
                    let delta = fixture["kfock_delta"][row][col].as_f64().unwrap();
                    final_match_max = final_match_max.max((final_value - expected_final).abs());
                    reconstruction_max =
                        reconstruction_max.max(((pre + delta) - final_value).abs());
                }
            }
            assert!(
                final_match_max <= 1.0e-12,
                "{name} spin {spin} final Fock match"
            );
            assert!(
                reconstruction_max <= 1.0e-12,
                "{name} spin {spin} pre-exchange reconstruction"
            );
        }
    }
}

#[test]
fn owner_panel_one_electron_fixtures_are_provenance_bound_and_exactly_recompose() {
    let cases = [
        ("water", 6_usize, 1_usize, vec![8, 1, 1]),
        ("methane", 8, 1, vec![6, 1, 1, 1, 1]),
        ("water_cation", 6, 2, vec![8, 1, 1]),
        ("hydroxyl_radical", 5, 2, vec![8, 1]),
        ("so2", 17, 2, vec![16, 8, 8]),
        ("sf6", 33, 2, vec![16, 9, 9, 9, 9, 9, 9]),
    ];

    for (name, nao, nspin, atomic_numbers) in cases {
        let owner_path = fixture_root().join(name).join("one_electron.json");
        let solve_path = fixture_root().join(name).join("solve_fock.json");
        assert!(
            owner_path.is_file(),
            "missing O2 one-electron fixture {}",
            owner_path.display()
        );
        let owner: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&owner_path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", owner_path.display())),
        )
        .unwrap_or_else(|err| panic!("failed to parse {}: {err}", owner_path.display()));
        let solve: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&solve_path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", solve_path.display())),
        )
        .unwrap_or_else(|err| panic!("failed to parse {}: {err}", solve_path.display()));

        assert_eq!(owner["schema_version"].as_u64(), Some(2), "{name} schema");
        assert_eq!(owner["owner_fixture"].as_str(), Some(name), "{name} owner");
        assert_eq!(owner["method"].as_str(), Some("g-xTB"), "{name} method");
        assert_eq!(owner["nao"].as_u64(), Some(nao as u64), "{name} nao");
        assert_eq!(owner["nspin"].as_u64(), Some(nspin as u64), "{name} nspin");
        assert_eq!(owner["atomic_numbers"], serde_json::json!(&atomic_numbers));
        assert_eq!(owner["accepted_scf_call_index"].as_u64(), Some(1));
        assert_eq!(
            owner["h0_source"]["symbol"].as_str(),
            Some("___tblite_xtb_h0_MOD_get_hamiltonian"),
            "{name} H_EHT producer"
        );
        assert_eq!(
            owner["acp_source"]["probe"].as_str(),
            Some("acp-get-acp"),
            "{name} H_ACP producer"
        );
        assert_eq!(
            owner["source_hashes_sha256"], solve["source_hashes_sha256"],
            "{name} O0 invocation provenance"
        );
        let lattr = owner["binary_lattr"]
            .as_array()
            .unwrap_or_else(|| panic!("{name} missing H0 x7 atom-vector input"));
        assert_eq!(lattr.len(), atomic_numbers.len(), "{name} lattr atoms");
        for (atom, vector) in lattr.iter().enumerate() {
            assert_eq!(
                vector.as_array().map(Vec::len),
                Some(3),
                "{name} lattr atom {atom} components"
            );
            for component in 0..3 {
                assert!(
                    vector[component].as_f64().is_some_and(Real::is_finite),
                    "{name} lattr atom {atom} component {component} finite"
                );
            }
        }
        for digest in ["accepted_density_sha256", "invocation_state_sha256"] {
            let value = owner[digest]
                .as_str()
                .unwrap_or_else(|| panic!("{name} missing {digest}"));
            assert_eq!(value.len(), 64, "{name} {digest} width");
            assert!(
                value.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "{name} {digest} must be hexadecimal"
            );
        }

        let matrices = ["h0_return", "h_acp", "h0_return_plus_acp"];
        for matrix in matrices {
            let rows = owner[matrix]
                .as_array()
                .unwrap_or_else(|| panic!("{name} missing {matrix}"));
            assert_eq!(rows.len(), nao, "{name} {matrix} rows");
            for row in 0..nao {
                assert_eq!(
                    rows[row].as_array().map(Vec::len),
                    Some(nao),
                    "{name} {matrix} row {row}"
                );
                for col in 0..nao {
                    let left = rows[row][col]
                        .as_f64()
                        .unwrap_or_else(|| panic!("{name} {matrix}[{row},{col}] finite"));
                    let right = rows[col][row]
                        .as_f64()
                        .unwrap_or_else(|| panic!("{name} {matrix}[{col},{row}] finite"));
                    assert!(
                        left.is_finite(),
                        "{name} {matrix}[{row},{col}] must be finite"
                    );
                    assert!(
                        (left - right).abs() <= 1.0e-12,
                        "{name} {matrix} asymmetric at ({row},{col})"
                    );
                }
            }
        }

        let mut reconstruction_max = 0.0_f64;
        for row in 0..nao {
            for col in 0..nao {
                let h0_return = owner["h0_return"][row][col].as_f64().unwrap();
                let h_acp = owner["h_acp"][row][col].as_f64().unwrap();
                let combined = owner["h0_return_plus_acp"][row][col].as_f64().unwrap();
                reconstruction_max = reconstruction_max.max(((h0_return + h_acp) - combined).abs());
            }
        }
        assert!(
            reconstruction_max <= 1.0e-12,
            "{name} H0 return + H_ACP reconstruction max={reconstruction_max:.16e}"
        );
    }
}

#[test]
fn water_dynamic_h1_rank_fixtures_are_o0_bound_ordered_and_spin_exact() {
    for (name, nspin) in [("water", 1usize), ("water_cation", 2usize)] {
        let rank_path = fixture_root().join(name).join("dynamic_h1_ranks.json");
        let owner_path = fixture_root().join(name).join("one_electron.json");
        let rank_fixture: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&rank_path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", rank_path.display())),
        )
        .expect("parse dynamic H1 rank fixture");
        let owner: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&owner_path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", owner_path.display())),
        )
        .expect("parse one-electron owner fixture");

        assert_eq!(rank_fixture["schema_version"].as_u64(), Some(2));
        assert_eq!(rank_fixture["owner_fixture"].as_str(), Some(name));
        assert_eq!(rank_fixture["nao"].as_u64(), Some(6));
        assert_eq!(rank_fixture["nat"].as_u64(), Some(3));
        assert_eq!(rank_fixture["nspin"].as_u64(), Some(nspin as u64));
        for field in [
            "accepted_density_sha256",
            "invocation_state_sha256",
            "source_hashes_sha256",
        ] {
            assert_eq!(
                rank_fixture[field], owner[field],
                "{name} dynamic H1 {field} must bind the same O0 state"
            );
        }

        let ranks = rank_fixture["ranks"].as_array().expect("rank array");
        assert_eq!(ranks.len(), 2);
        for (rank_index, (rank_name, components, offset)) in [
            ("dipole", 3usize, 0x410u64),
            ("quadrupole", 6usize, 0x438u64),
        ]
        .into_iter()
        .enumerate()
        {
            let rank = &ranks[rank_index];
            assert_eq!(rank["rank"].as_str(), Some(rank_name));
            assert_eq!(rank["components"].as_u64(), Some(components as u64));
            assert_eq!(rank["symbol_offset"].as_u64(), Some(offset));
            assert_eq!(
                rank["integral_shape"],
                serde_json::json!([components, 6, 6])
            );
            assert_eq!(
                rank["potential_shape"],
                serde_json::json!([components, 3, nspin])
            );
            assert_eq!(rank["h1_shape"], serde_json::json!([6, 6, nspin]));
            assert_eq!(rank["h1_strides"], serde_json::json!([1, 6, 36]));
            assert!(rank["potential_change_max_abs"].as_f64().unwrap() > 0.0);
            assert!(rank["ao_delta_change_max_abs"].as_f64().unwrap() > 0.0);

            let calls = rank["calls"].as_array().expect("rank call array");
            assert_eq!(calls.len(), 2);
            for (call_position, call) in calls.iter().enumerate() {
                assert_eq!(
                    call["call_index"].as_u64(),
                    Some((call_position + 1) as u64)
                );
                assert_eq!(call["integral"].as_array().unwrap().len(), components * 36);
                assert_eq!(
                    call["potential"].as_array().unwrap().len(),
                    components * 3 * nspin
                );
                let entry = call["h1_entry"].as_array().unwrap();
                let returned = call["h1_return"].as_array().unwrap();
                let delta = call["h1_delta"].as_array().unwrap();
                assert_eq!(entry.len(), 36 * nspin);
                assert_eq!(returned.len(), entry.len());
                assert_eq!(delta.len(), entry.len());
                let mut max_reconstruction_error = 0.0_f64;
                for index in 0..entry.len() {
                    let error = (entry[index].as_f64().unwrap() + delta[index].as_f64().unwrap()
                        - returned[index].as_f64().unwrap())
                    .abs();
                    max_reconstruction_error = max_reconstruction_error.max(error);
                }
                assert!(max_reconstruction_error <= 1.0e-12);
                for spin in 0..nspin {
                    let start = spin * 36;
                    for col in 0..6 {
                        for row in 0..col {
                            let upper = delta[start + col * 6 + row].as_f64().unwrap();
                            let lower = delta[start + row * 6 + col].as_f64().unwrap();
                            assert!((upper - lower).abs() <= 1.0e-12);
                        }
                    }
                }
            }
        }

        if nspin == 2 {
            for rank in ranks {
                let accepted = rank["calls"][0]["h1_delta"].as_array().unwrap();
                assert!(accepted[..36]
                    .iter()
                    .any(|value| value.as_f64().unwrap().abs() > 1.0e-12));
                assert!(accepted[36..]
                    .iter()
                    .all(|value| value.as_f64().unwrap() == 0.0));
                let potential = rank["calls"][0]["potential"].as_array().unwrap();
                let components = rank["components"].as_u64().unwrap() as usize;
                assert!(potential[components * 3..]
                    .iter()
                    .all(|value| value.as_f64().unwrap() == 0.0));
            }
        }
    }
}

#[test]
fn owner_panel_scalar_writer_chains_are_o0_bound_complete_and_exactly_recompose() {
    for name in ["water", "methane", "so2", "sf6"] {
        let chain_path = fixture_root().join(name).join("scalar_writer_chain.json");
        let owner_path = fixture_root().join(name).join("one_electron.json");
        let chain: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&chain_path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", chain_path.display())),
        )
        .expect("parse scalar writer chain fixture");
        let owner: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&owner_path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", owner_path.display())),
        )
        .expect("parse water O0 owner fixture");

        assert_eq!(chain["schema_version"].as_u64(), Some(2));
        assert_eq!(chain["owner_fixture"].as_str(), Some(name));
        let nat = chain["nat"].as_u64().expect("scalar-chain atom count") as usize;
        let nsh = chain["nsh"].as_u64().expect("scalar-chain shell count") as usize;
        let nspin = chain["nspin"].as_u64().expect("scalar-chain spin count") as usize;
        assert_eq!(nat, chain["atomic_numbers"].as_array().unwrap().len());
        assert!(nsh > 0);
        assert!(matches!(nspin, 1 | 2));
        for field in [
            "accepted_density_sha256",
            "invocation_state_sha256",
            "source_hashes_sha256",
        ] {
            assert_eq!(
                chain[field], owner[field],
                "scalar chain {field} O0 binding"
            );
        }
        let expected_order = serde_json::json!([
            "tb1_firstorder",
            "tb2_charge_type",
            "aes_multipole",
            "tb3_twobody",
            "tb4_fourthorder",
            "d4s_rev",
            "post_d4_with_overlap",
            "post_d4_plain",
            "spin_polarization"
        ]);
        assert_eq!(chain["writer_order"], expected_order);
        assert_eq!(
            chain["absent_writer_symbols"],
            serde_json::json!(["tb3_onsite", "interaction_list", "local_residual"])
        );

        let cycles = chain["cycles"].as_array().expect("scalar writer cycles");
        assert_eq!(cycles.len(), 2);
        for (cycle_position, cycle) in cycles.iter().enumerate() {
            assert_eq!(
                cycle["cycle_index"].as_u64(),
                Some((cycle_position + 1) as u64)
            );
            assert!(cycle["adjacency_max_abs"].as_f64().unwrap() <= 1.0e-12);
            assert!(cycle["recomposition_max_abs"].as_f64().unwrap() <= 1.0e-12);
            let writers = cycle["writers"].as_array().expect("scalar writers");
            assert_eq!(writers.len(), 9);
            assert_eq!(
                serde_json::Value::Array(
                    writers
                        .iter()
                        .map(|writer| writer["writer"].clone())
                        .collect()
                ),
                expected_order
            );

            for (left, right) in writers.iter().zip(writers.iter().skip(1)) {
                for channel in ["vat", "vsh"] {
                    let returned = left[format!("{channel}_return")]
                        .as_array()
                        .expect("returned scalar channel");
                    let entered = right[format!("{channel}_entry")]
                        .as_array()
                        .expect("entered scalar channel");
                    assert_eq!(returned.len(), entered.len());
                    let max_abs = returned
                        .iter()
                        .zip(entered)
                        .map(|(lhs, rhs)| (lhs.as_f64().unwrap() - rhs.as_f64().unwrap()).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(max_abs <= 1.0e-12, "{channel} writer adjacency");
                }
            }

            for channel in ["vat", "vsh"] {
                let initial = writers[0][format!("{channel}_entry")]
                    .as_array()
                    .expect("initial scalar channel");
                let final_values = cycle[format!("final_{channel}")]
                    .as_array()
                    .expect("final scalar channel");
                for index in 0..initial.len() {
                    let recomposed = initial[index].as_f64().unwrap()
                        + writers
                            .iter()
                            .map(|writer| {
                                writer[format!("{channel}_delta")][index].as_f64().unwrap()
                            })
                            .sum::<f64>();
                    assert!(
                        (recomposed - final_values[index].as_f64().unwrap()).abs() <= 1.0e-12,
                        "{channel} cycle recomposition at {index}"
                    );
                }
            }

            let aes = &writers[2];
            assert!(aes["vat_delta"]
                .as_array()
                .unwrap()
                .iter()
                .any(|value| value.as_f64().unwrap().abs() > 1.0e-12));
            assert!(aes["vsh_delta"]
                .as_array()
                .unwrap()
                .iter()
                .all(|value| value.as_f64().unwrap() == 0.0));
            for writer in [&writers[1], &writers[3], &writers[4]] {
                assert!(writer["vat_delta"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|value| value.as_f64().unwrap() == 0.0));
            }
            assert_eq!(cycle["post_last_writer_change_max_abs"].as_f64(), Some(0.0));
            assert_eq!(
                writers[6]["virtual_target"]["symbol"].as_str(),
                Some("__tblite_exchange_type_MOD_get_potential_w_overlap")
            );
            assert_eq!(
                writers[7]["virtual_target"]["symbol"].as_str(),
                Some("__tblite_repulsion_gxtb_MOD_get_potential")
            );

            let exchange = &writers[6];
            assert_eq!(exchange["qsh"], cycle["qsh"]);
            assert_eq!(exchange["qat"], cycle["qat"]);
            assert_eq!(exchange["qsh"].as_array().unwrap().len(), nsh * nspin);
            assert_eq!(exchange["qat"].as_array().unwrap().len(), nat * nspin);
            assert!(exchange["reconstruction_max_abs"].as_f64().unwrap() <= 1.0e-15);
            assert!(exchange["vat_delta"]
                .as_array()
                .unwrap()
                .iter()
                .all(|value| value.as_f64().unwrap() == 0.0));
            let exchange_vsh = exchange["vsh_delta"].as_array().unwrap();
            assert!(exchange_vsh[..nsh]
                .iter()
                .any(|value| value.as_f64().unwrap().abs() > 1.0e-12));
            if nspin == 2 {
                assert!(exchange_vsh[nsh..]
                    .iter()
                    .all(|value| value.as_f64().unwrap() == 0.0));
            }
        }
    }
}

#[test]
fn water_exchange_scalar_cache_is_dense_kfock_owned_and_matches_writer_delta() {
    let cache_path = fixture_root().join("water/exchange_scalar_cache.json");
    let chain_path = fixture_root().join("water/scalar_writer_chain.json");
    let cache: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&cache_path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", cache_path.display())),
    )
    .expect("parse exchange scalar cache fixture");
    let chain: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&chain_path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", chain_path.display())),
    )
    .expect("parse scalar writer chain fixture");

    assert_eq!(cache["schema_version"].as_u64(), Some(1));
    assert_eq!(cache["owner_fixture"], chain["owner_fixture"]);
    assert_eq!(
        cache["accepted_density_sha256"],
        chain["accepted_density_sha256"]
    );
    assert_eq!(
        cache["invocation_state_sha256"],
        chain["invocation_state_sha256"]
    );
    assert_eq!(cache["cache_descriptor"]["offset_hex"], "0x428");
    assert_eq!(cache["cache_descriptor"]["potential_offset_hex"], "0x68");
    assert_eq!(
        cache["cache_descriptor"]["shape"],
        serde_json::json!([4, 1])
    );
    assert_eq!(cache["cache_descriptor"]["rank"].as_u64(), Some(2));
    assert_eq!(cache["dense_ao_cache_descriptor"]["offset_hex"], "0x3b0");
    assert_eq!(
        cache["dense_ao_cache_descriptor"]["shape"],
        serde_json::json!([6, 6, 1])
    );

    let onsite = cache["cache_descriptor"]["after_onsite_values"]
        .as_array()
        .expect("after-onsite cache values");
    let after_kfock = cache["cache_descriptor"]["after_kfock_values"]
        .as_array()
        .expect("after-KFOCK cache values");
    let writer_delta = chain["cycles"][0]["writers"][6]["vsh_delta"]
        .as_array()
        .expect("released scalar writer delta");
    assert_eq!(onsite.len(), 4);
    assert_eq!(after_kfock.len(), 4);
    assert_eq!(writer_delta.len(), 4);

    let onsite_error = onsite
        .iter()
        .zip(writer_delta)
        .map(|(actual, expected)| (actual.as_f64().unwrap() - expected.as_f64().unwrap()).abs())
        .fold(0.0_f64, f64::max);
    let kfock_error = after_kfock
        .iter()
        .zip(writer_delta)
        .map(|(actual, expected)| (actual.as_f64().unwrap() - expected.as_f64().unwrap()).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        onsite_error > 1.0e-2,
        "onsite cache unexpectedly owns final vsh"
    );
    assert!(
        kfock_error <= 1.0e-12,
        "dense KFOCK cache-to-vsh error {kfock_error:.3e}"
    );
    let recorded_error = cache["cache_descriptor"]["after_kfock_matches_writer_max_abs"]
        .as_f64()
        .expect("recorded cache-to-writer error");
    assert!((recorded_error - kfock_error).abs() <= 1.0e-30);
}

#[test]
fn water_exchange_scalar_worker_store_map_is_complete() {
    use tb::audit::exchange_recovery::gxtb_get_gons_released_cache_fields_from_shell_charges;
    use tb::xtb::GxtbModel;

    let worker_path = fixture_root().join("water/exchange_scalar_worker.json");
    let cache_path = fixture_root().join("water/exchange_scalar_cache.json");
    let chain_path = fixture_root().join("water/scalar_writer_chain.json");
    let solve_path = fixture_root().join("water/solve_fock.json");
    let load = |path: &std::path::Path| -> serde_json::Value {
        serde_json::from_str(
            &std::fs::read_to_string(path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display())),
        )
        .unwrap_or_else(|err| panic!("failed to parse {}: {err}", path.display()))
    };
    let worker = load(&worker_path);
    let cache = load(&cache_path);
    let chain = load(&chain_path);
    let solve = load(&solve_path);
    let values = |value: &serde_json::Value| -> Vec<Real> {
        value
            .as_array()
            .expect("numeric fixture array")
            .iter()
            .map(|entry| entry.as_f64().expect("finite fixture scalar"))
            .collect()
    };

    assert_eq!(worker["schema_version"].as_u64(), Some(1));
    assert_eq!(worker["owner_fixture"], cache["owner_fixture"]);
    assert_eq!(
        worker["accepted_density_sha256"],
        cache["accepted_density_sha256"]
    );
    assert_eq!(
        worker["invocation_state_sha256"],
        cache["invocation_state_sha256"]
    );
    assert_eq!(worker["x86_binary"], cache["x86_binary"]);
    assert_eq!(worker["worker"]["entry_pc"], "0x1bd2412");
    assert_eq!(worker["worker"]["accepted_worker_call"].as_u64(), Some(10));
    assert_eq!(worker["worker"]["spin_count"].as_u64(), Some(1));
    assert_close(
        worker["worker"]["spin_scale"].as_f64().unwrap(),
        0.5,
        0.0,
        "released restricted KFOCK spin scale",
    );
    assert_eq!(
        worker["recovery_environment"]["docker_flags"],
        serde_json::json!([
            "--privileged",
            "--cap-add=SYS_PTRACE",
            "--security-opt seccomp=unconfined",
            "--security-opt apparmor=unconfined"
        ])
    );
    assert_eq!(
        worker["recovery_environment"]["omp_num_threads"].as_u64(),
        Some(1)
    );

    let sites = worker["worker"]["store_sites"]
        .as_array()
        .expect("scalar worker store sites");
    assert_eq!(sites.len(), 3);
    assert_eq!(
        sites
            .iter()
            .map(|site| site["pc"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["0x1bd3637", "0x1bd366c", "0x1bd3678"]
    );
    assert_eq!(
        sites
            .iter()
            .map(|site| site["hits_per_worker"].as_u64().unwrap())
            .sum::<u64>(),
        8,
        "all eight water scalar-cache writes must be assigned to a proven PC"
    );

    let structure = water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let basis = &prepared.acp_basis;
    let index = &worker["index_ownership"];
    assert_eq!(index["natoms"].as_u64(), Some(structure.natoms as u64));
    assert_eq!(index["atom_species_1based"], serde_json::json!([1, 2, 2]));
    assert_eq!(
        index["atomic_numbers_by_species"],
        serde_json::json!([8, 1])
    );
    assert_eq!(values(&index["nlocal_shells_by_species"]), vec![2.0, 1.0]);
    assert_eq!(
        values(&index["shell_start_by_atom_0based"]),
        basis
            .ish_at
            .iter()
            .map(|&value| value as Real)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        values(&index["nao_by_shell"]),
        basis
            .nao_sh
            .iter()
            .map(|&value| value as Real)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        values(&index["ao_start_by_shell_0based"]),
        basis
            .iao_sh
            .iter()
            .map(|&value| value as Real)
            .collect::<Vec<_>>()
    );

    let exchange_qsh = values(&chain["cycles"][0]["writers"][6]["qsh"]);
    let fields = gxtb_get_gons_released_cache_fields_from_shell_charges(
        &structure,
        basis,
        ndarray::ArrayView1::from(&exchange_qsh),
    )
    .unwrap();
    let captured_218 = values(&worker["cache_inputs"]["cache_218"]["values_fortran"]);
    let captured_2f0 = values(&worker["cache_inputs"]["cache_2f0"]["values_fortran"]);
    assert_eq!(
        worker["cache_inputs"]["cache_218"]["shape"],
        serde_json::json!([2, 2, 4])
    );
    assert_eq!(
        worker["cache_inputs"]["cache_2f0"]["shape"],
        serde_json::json!([2, 4])
    );
    for differentiated_shell in 0..4 {
        for source_local in 0..2 {
            for target_local in 0..2 {
                let fortran_slot = target_local + 2 * (source_local + 2 * differentiated_shell);
                assert_close(
                    fields.cache_218_charge_derivative
                        [[target_local, source_local, differentiated_shell]],
                    captured_218[fortran_slot],
                    3.0e-16,
                    &format!("cache+0x218 ({target_local},{source_local},{differentiated_shell})"),
                );
            }
        }
        for local_shell in 0..2 {
            let fortran_slot = local_shell + 2 * differentiated_shell;
            assert_close(
                fields.cache_2f0_rotational_same_shell_charge_derivative
                    [[local_shell, differentiated_shell]],
                captured_2f0[fortran_slot],
                3.0e-16,
                &format!("cache+0x2f0 ({local_shell},{differentiated_shell})"),
            );
        }
    }

    let accepted = &solve["descriptors"][0];
    let density = values(&accepted["density"]);
    let overlap = values(&accepted["overlap"]);
    assert_eq!(density.len(), 36);
    assert_eq!(overlap.len(), 36);
    let idx = |row: usize, col: usize| row + 6 * col;
    let mut sp = vec![0.0; 36];
    let mut sps = vec![0.0; 36];
    for row in 0..6 {
        for col in 0..6 {
            sp[idx(row, col)] = (0..6)
                .map(|inner| overlap[idx(row, inner)] * density[idx(inner, col)])
                .sum();
        }
    }
    for row in 0..6 {
        for col in 0..6 {
            sps[idx(row, col)] = (0..6)
                .map(|inner| sp[idx(row, inner)] * overlap[idx(inner, col)])
                .sum();
        }
    }
    let captured_sp = values(&worker["density_contractions"]["sp"]["values_fortran"]);
    let captured_diag_p = values(&worker["density_contractions"]["diag_p"]["values"]);
    let captured_diag_sp = values(&worker["density_contractions"]["diag_sp"]["values"]);
    let captured_diag_sps = values(&worker["density_contractions"]["diag_sps"]["values"]);
    let captured_half_sps =
        values(&worker["density_contractions"]["half_sps_cache_3b0"]["values_fortran"]);
    let mut contraction_error = 0.0_f64;
    for slot in 0..36 {
        contraction_error = contraction_error.max((captured_sp[slot] - sp[slot]).abs());
        contraction_error =
            contraction_error.max((captured_half_sps[slot] - 0.5 * sps[slot]).abs());
    }
    for diagonal in 0..6 {
        contraction_error = contraction_error
            .max((captured_diag_p[diagonal] - density[idx(diagonal, diagonal)]).abs())
            .max((captured_diag_sp[diagonal] - sp[idx(diagonal, diagonal)]).abs())
            .max((captured_diag_sps[diagonal] - sps[idx(diagonal, diagonal)]).abs());
    }
    assert!(
        contraction_error <= 1.0e-12,
        "released scalar-worker density contraction error {contraction_error:.3e}"
    );

    let final_values = values(&worker["scalar_output"]["final_values"]);
    let frozen_values = values(&cache["cache_descriptor"]["after_kfock_values"]);
    let output_error = final_values
        .iter()
        .zip(&frozen_values)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    assert!(output_error <= 1.0e-12);
    assert_close(
        output_error,
        worker["scalar_output"]["frozen_cache_max_abs"]
            .as_f64()
            .unwrap(),
        1.0e-30,
        "recorded scalar-worker output error",
    );
}

#[test]
fn water_exchange_scalar_worker_causal_mutations_recompose() {
    let path = fixture_root().join("water/exchange_scalar_worker.json");
    let fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display())),
    )
    .expect("parse scalar-worker fixture");
    let mutation = &fixture["causal_mutations"];
    let values = |name: &str| -> Vec<Real> {
        mutation[name]["cache_428_return"]
            .as_array()
            .unwrap_or_else(|| panic!("missing {name} cache return"))
            .iter()
            .map(|value| value.as_f64().expect("finite mutation output"))
            .collect()
    };
    let baseline = values("baseline");
    let zero_218 = values("zero_cache_218");
    let zero_2f0 = values("zero_cache_2f0");
    let zero_both = values("zero_both");
    assert_eq!(baseline.len(), 4);
    assert_eq!(zero_218.len(), 4);
    assert_eq!(zero_2f0.len(), 4);
    assert_eq!(zero_both, vec![0.0; 4]);
    assert!(
        zero_218.iter().any(|value| value.abs() > 1.0e-12),
        "cache+0x2f0 must have a causal scalar-output contribution"
    );
    assert!(
        zero_2f0.iter().any(|value| value.abs() > 1.0e-12),
        "cache+0x218 must have a causal scalar-output contribution"
    );
    let mut max_abs = 0.0_f64;
    for shell in 0..4 {
        let recomposed = zero_2f0[shell] + zero_218[shell] - zero_both[shell];
        max_abs = max_abs.max((recomposed - baseline[shell]).abs());
    }
    assert!(
        max_abs <= 1.0e-12,
        "causal recomposition error {max_abs:.3e}"
    );
    assert_close(
        mutation["recomposition_max_abs"].as_f64().unwrap(),
        max_abs,
        1.0e-30,
        "recorded causal recomposition",
    );
}

#[test]
fn water_exchange_scalar_worker_replay_matches_released_cache() {
    use tb::audit::exchange_recovery::{
        gxtb_get_gons_released_cache_fields_from_shell_charges,
        gxtb_get_kfock_scalar_response_replay,
    };
    use tb::xtb::GxtbModel;

    let fixture_path = fixture_root().join("water/exchange_scalar_worker.json");
    let chain_path = fixture_root().join("water/scalar_writer_chain.json");
    let solve_path = fixture_root().join("water/solve_fock.json");
    let load = |path: &std::path::Path| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap())
            .unwrap_or_else(|err| panic!("failed to parse {}: {err}", path.display()))
    };
    let fixture = load(&fixture_path);
    let chain = load(&chain_path);
    let solve = load(&solve_path);
    let values = |value: &serde_json::Value| -> Vec<Real> {
        value
            .as_array()
            .expect("numeric fixture array")
            .iter()
            .map(|entry| entry.as_f64().expect("finite fixture scalar"))
            .collect()
    };

    let structure = water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let basis = &prepared.acp_basis;
    let density_values = values(&solve["descriptors"][0]["density"]);
    let overlap_values = values(&solve["descriptors"][0]["overlap"]);
    let mut density = ndarray::Array2::<Real>::zeros((basis.nao, basis.nao));
    let mut overlap = ndarray::Array2::<Real>::zeros((basis.nao, basis.nao));
    for col in 0..basis.nao {
        for row in 0..basis.nao {
            density[[row, col]] = density_values[row + basis.nao * col];
            overlap[[row, col]] = overlap_values[row + basis.nao * col];
        }
    }
    let qsh = values(&chain["cycles"][0]["writers"][6]["qsh"]);
    let fields = gxtb_get_gons_released_cache_fields_from_shell_charges(
        &structure,
        basis,
        ndarray::ArrayView1::from(&qsh),
    )
    .unwrap();
    let actual = gxtb_get_kfock_scalar_response_replay(
        basis,
        density.view(),
        overlap.view(),
        &fields,
        fixture["worker"]["spin_scale"].as_f64().unwrap(),
    )
    .unwrap();
    let expected = values(&fixture["scalar_output"]["final_values"]);
    assert_eq!(actual.len(), expected.len());
    let max_abs = actual
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    eprintln!("water_exchange_scalar_worker_replay_max_abs={max_abs:.16e}");
    assert!(max_abs <= 1.0e-12);
}

#[test]
fn historical_water_kfock_call2_is_not_the_o0_accepted_density() {
    let old_path = fixture_root().join("water/mfx_get_kfock_call2.json");
    let solve_path = fixture_root().join("water/solve_fock.json");
    let old: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(old_path).unwrap()).unwrap();
    let solve: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(solve_path).unwrap()).unwrap();
    let old_density = old["density"].as_array().unwrap();
    let accepted = solve["descriptors"][0]["density"].as_array().unwrap();
    let mut max_abs = 0.0_f64;
    for row in 0..6 {
        for col in 0..6 {
            let old_value = old_density[row][col].as_f64().unwrap();
            let accepted_value = accepted[row * 6 + col].as_f64().unwrap();
            max_abs = max_abs.max((old_value - accepted_value).abs());
        }
    }
    assert!(
        max_abs > 0.1,
        "historical call-2 density unexpectedly became the O0 accepted density"
    );
}

#[test]
fn released_tb3_shell_only_is_element_generic_for_so2_and_sf6_shell_layouts() {
    for (label, structure, shell_seed) in [
        ("so2", so2_structure(), 0.05_f64),
        ("sf6", sf6_structure(), -0.03_f64),
    ] {
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let cn = vec![2.0_f64; structure.natoms];
        let tb3 =
            GxtbThirdOrderShellTb::from_gxtb_tables(&structure, &basis, &cn).expect("build TB3");
        let mut qsh = Array1::<Real>::zeros(basis.nsh);
        for ish in 0..basis.nsh {
            qsh[ish] = shell_seed * (1.0 + 0.1 * (ish as Real));
        }
        // Normalize shell charge sum to zero for neutral systems.
        let mean = qsh.mean().unwrap();
        qsh.mapv_inplace(|v| v - mean);

        let energy = tb3
            .shell_resolved_energy(&basis, qsh.view())
            .expect("current-release energy");
        let mut vsh = Array1::zeros(basis.nsh);
        tb3.accumulate_shell_resolved_potential_into(&basis, qsh.view(), vsh.view_mut())
            .expect("current-release potential");

        // Algebraic oracle for the directed current-release cubic.
        let mut expected_energy = 0.0;
        let mut expected_v = Array1::zeros(basis.nsh);
        for ish in 0..basis.nsh {
            let qi = qsh[ish];
            let gamma_i = tb3.shell_hubbard_derivatives()[ish];
            for jsh in 0..basis.nsh {
                expected_energy +=
                    gamma_i * tb3.tau_matrix()[[ish, jsh]] * qi * qi * qsh[jsh] / 3.0;
            }
            let tau_q: Real = (0..basis.nsh)
                .map(|jsh| tb3.tau_matrix()[[ish, jsh]] * qsh[jsh])
                .sum();
            let tau_w: Real = (0..basis.nsh)
                .map(|jsh| {
                    let qj = qsh[jsh];
                    tb3.tau_matrix()[[jsh, ish]] * tb3.shell_hubbard_derivatives()[jsh] * qj * qj
                })
                .sum();
            expected_v[ish] = (2.0 / 3.0) * qi * gamma_i * tau_q + tau_w / 3.0;
        }
        assert_close(
            energy,
            expected_energy,
            1.0e-12,
            &format!("{label} released E3"),
        );
        for ish in 0..basis.nsh {
            assert_close(
                vsh[ish],
                expected_v[ish],
                1.0e-12,
                &format!("{label} released V3 shell {ish}"),
            );
        }
        // Atom writeback remains zero on production accumulate path.
        let mut vat = Array1::zeros(structure.natoms);
        let mut vsh2 = Array1::zeros(basis.nsh);
        let qat = Array1::zeros(structure.natoms);
        tb3.accumulate_potential_into(
            &basis,
            qat.view(),
            qsh.view(),
            vat.view_mut(),
            vsh2.view_mut(),
        )
        .unwrap();
        assert!(
            vat.iter().all(|v| v.abs() < 1.0e-15),
            "{label}: released mode must suppress SI Eq. 138 atom writeback"
        );
    }
}

#[test]
fn tb1_runtime_source_has_no_redundant_atom_derivative_selector() {
    let source = include_str!("../src/xtb/gxtb/charge/mod.rs");
    let selector = ["TB_GXTB_TB1_ATOM", "_DERIVATIVE_SCALE"].concat();
    assert!(
        !source.contains(&selector),
        "released BinaryHalf TB1 owns the atom derivative without a second runtime scale"
    );
}

#[test]
fn tb2_runtime_source_has_no_user_selectable_kernel_route() {
    let source = include_str!("../src/xtb/gxtb/charge/mod.rs");
    let selector = ["TB_GXTB_TB2", "_KERNEL"].concat();
    assert!(
        !source.contains(&selector),
        "finite/PBC TB2 dispatch must be geometry-owned"
    );
}

#[test]
fn tb3_runtime_source_has_no_mode_or_fock_scale_selector() {
    let source = include_str!("../src/xtb/gxtb/charge/mod.rs");
    for selector in [
        ["TB_GXTB_TB3", "_MODE"].concat(),
        ["TB_GXTB_TB3", "_SHELL_FOCK_SCALE"].concat(),
    ] {
        assert!(
            !source.contains(&selector),
            "released finite TB3 production ownership must be unconditional"
        );
    }
}

#[test]
fn tb4_runtime_source_has_no_owner_mode_selector() {
    let source = include_str!("../src/xtb/gxtb/charge/mod.rs");
    let selector = ["TB_GXTB_TB4", "_MODE"].concat();
    assert!(
        !source.contains(&selector),
        "released binary-shell TB4 ownership must be unconditional"
    );
}

#[test]
fn released_scalar_chain_has_no_local_residual_runtime_selector_or_component() {
    let shell_tb_source = include_str!("../src/xtb/gxtb/charge/mod.rs");
    for selector in [
        ["TB_GXTB_ONE_CENTER_LOCAL_SHELL", "_RESIDUAL_SCALE"].concat(),
        [
            "TB_GXTB_OPEN_SHELL_ONE_CENTER_LOCAL_SHELL",
            "_RESIDUAL_SCALE",
        ]
        .concat(),
    ] {
        assert!(
            !shell_tb_source.contains(&selector),
            "released scalar ownership must not expose a local-residual scale"
        );
    }
    let runtime_component = ["one_center_local", "_residual:"].concat();
    assert!(
        !shell_tb_source.contains(&runtime_component),
        "the diagnostic polynomial must not be a live shell-TB energy component"
    );
    let model_source = include_str!("../src/xtb/gxtb/model.rs");
    let fixed_density_component = ["local_scalar", "_residual"].concat();
    assert!(
        !model_source.contains(&fixed_density_component),
        "the diagnostic polynomial must not enter fixed-density production totals"
    );
}

#[test]
fn o8_1_fixed_density_runtime_owner_inventory_is_explicit() {
    use tb::xtb::singlepoint::{
        gxtb_fixed_density_runtime_owner_inventory,
        validate_gxtb_fixed_density_runtime_owner_inventory, GxtbFixedDensityOwnerComponent,
    };

    let owners = gxtb_fixed_density_runtime_owner_inventory().expect("validated O8.1 inventory");
    let expected = [
        GxtbFixedDensityOwnerComponent::H0Acp,
        GxtbFixedDensityOwnerComponent::Tb1,
        GxtbFixedDensityOwnerComponent::Tb2,
        GxtbFixedDensityOwnerComponent::Tb3,
        GxtbFixedDensityOwnerComponent::Tb4,
        GxtbFixedDensityOwnerComponent::Aes,
        GxtbFixedDensityOwnerComponent::ReleasedExchange,
        GxtbFixedDensityOwnerComponent::Spin,
    ];
    assert_eq!(owners.len(), expected.len(), "O8.1 inventory row count");
    for component in expected {
        assert_eq!(
            owners
                .iter()
                .filter(|owner| owner.component == component)
                .count(),
            1,
            "O8.1 exactly-one row for {component:?}"
        );
    }
    assert!(owners.iter().all(|owner| owner.runtime_weight != 0.0));
    assert!(owners
        .iter()
        .all(|owner| !owner.diagnostic_fallback_enabled));

    let released = owners
        .iter()
        .find(|owner| owner.component == GxtbFixedDensityOwnerComponent::ReleasedExchange)
        .unwrap();
    assert_eq!(
        released.fock_channels,
        &["scalar_overlap_response", "dense_kfock_cache"],
        "scalar exchange and dense KFOCK are two writeback channels of one released energy owner"
    );

    assert!(
        validate_gxtb_fixed_density_runtime_owner_inventory(&owners[..owners.len() - 1]).is_err(),
        "O8.1 must reject a missing row"
    );

    let mut invalid = owners.to_vec();
    invalid[1].component = invalid[0].component;
    assert!(
        validate_gxtb_fixed_density_runtime_owner_inventory(&invalid).is_err(),
        "O8.1 must reject a duplicate row"
    );

    let mut invalid = owners.to_vec();
    invalid[1].energy_producer = invalid[0].energy_producer;
    assert!(
        validate_gxtb_fixed_density_runtime_owner_inventory(&invalid).is_err(),
        "O8.1 must reject a duplicate producer"
    );

    let mut invalid = owners.to_vec();
    invalid[0].energy_producer = "";
    assert!(
        validate_gxtb_fixed_density_runtime_owner_inventory(&invalid).is_err(),
        "O8.1 must reject an unnamed producer"
    );

    let mut invalid = owners.to_vec();
    invalid[0].runtime_weight = 0.0;
    assert!(
        validate_gxtb_fixed_density_runtime_owner_inventory(&invalid).is_err(),
        "O8.1 must reject a zero-weight normal-runtime row"
    );

    let mut invalid = owners.to_vec();
    invalid[0].diagnostic_fallback_enabled = true;
    assert!(
        validate_gxtb_fixed_density_runtime_owner_inventory(&invalid).is_err(),
        "O8.1 must reject a diagnostic fallback"
    );
}

#[test]
fn o8_2_h0_acp_owner_has_one_combined_energy_fock_surface() {
    let model_source = include_str!("../src/xtb/gxtb/model.rs");
    assert!(
        model_source.contains("pub fn h0_acp_energy_for_density_channels("),
        "O8.2 requires one combined normal-runtime H0/ACP energy owner"
    );
    assert!(
        model_source.contains("pub fn h0_acp_density_derivative_focks("),
        "O8.2 requires the matching combined normal-runtime H0/ACP Fock owner"
    );
}

#[test]
fn o8_2_shell_tb_owners_have_one_isolated_component_surface() {
    let model_source = include_str!("../src/xtb/gxtb/model.rs");
    assert!(
        model_source.contains("pub struct GxtbFixedDensityShellTbComponentSet"),
        "O8.2 requires one explicit TB1-TB4 component owner set"
    );
    assert!(
        model_source.contains(
            "pub fn fixed_density_shell_tb_components_from_spin_densities_pre_scf_state("
        ),
        "O8.2 requires an isolated density-bound TB1-TB4 energy/Fock surface"
    );
}

#[test]
fn o8_2_released_exchange_owner_has_one_joint_energy_fock_surface() {
    let model_source = include_str!("../src/xtb/gxtb/model.rs");
    assert!(
        model_source.contains(
            "pub fn fixed_density_released_exchange_component_from_spin_densities_pre_scf_state("
        ),
        "O8.2 requires one joint scalar-overlap/dense-KFOCK energy/Fock owner surface"
    );
}

#[test]
fn o8_3_owner_panel_released_electronic_subtotal_fixtures_are_provenance_bound_and_exact() {
    for owner_name in [
        "water",
        "methane",
        "water_cation",
        "hydroxyl_radical",
        "so2",
        "sf6",
    ] {
        let root = fixture_root().join(owner_name);
        let fixture_path = root.join("electronic_subtotal.json");
        let owner_path = root.join("one_electron.json");
        let fixture: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&fixture_path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", fixture_path.display())),
        )
        .unwrap_or_else(|err| panic!("failed to parse {}: {err}", fixture_path.display()));
        let owner: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&owner_path)
                .unwrap_or_else(|err| panic!("failed to read {}: {err}", owner_path.display())),
        )
        .unwrap_or_else(|err| panic!("failed to parse {}: {err}", owner_path.display()));

        validate_o8_released_electronic_subtotal_fixture(&fixture, owner_name, &owner)
            .unwrap_or_else(|err| panic!("{owner_name} O8.3 fixture: {err}"));

        let mut missing = fixture.clone();
        missing["component_energies_hartree"]
            .as_array_mut()
            .unwrap()
            .pop();
        assert!(
            validate_o8_released_electronic_subtotal_fixture(&missing, owner_name, &owner).is_err(),
            "O8.3 must reject a missing component"
        );

        let mut duplicate = fixture.clone();
        duplicate["component_energies_hartree"][1]["owner"] =
            duplicate["component_energies_hartree"][0]["owner"].clone();
        assert!(
            validate_o8_released_electronic_subtotal_fixture(&duplicate, owner_name, &owner)
                .is_err(),
            "O8.3 must reject a duplicate owner"
        );

        let mut wrong_sum = fixture.clone();
        let subtotal = wrong_sum["electronic_subtotal_hartree"].as_f64().unwrap();
        wrong_sum["electronic_subtotal_hartree"] = serde_json::json!(subtotal + 1.0e-6);
        assert!(
            validate_o8_released_electronic_subtotal_fixture(&wrong_sum, owner_name, &owner)
                .is_err(),
            "O8.3 must reject a non-recomposing subtotal"
        );

        let mut wrong_boundary = fixture.clone();
        wrong_boundary["binary_boundary"]["post_spin_pc"] = serde_json::json!("0x1224c08");
        assert!(
            validate_o8_released_electronic_subtotal_fixture(&wrong_boundary, owner_name, &owner,)
                .is_err(),
            "O8.3 must reject a capture outside the adjacent writer boundary"
        );
    }
}

#[test]
fn o8_owner_panel_fixed_density_electronic_energy_is_exactly_owned_and_dual() {
    use tb::xtb::GxtbModel;

    let mut owner_count = 0usize;
    let mut component_count = 0usize;
    let mut worst_component_error = 0.0_f64;
    let mut worst_subtotal_error = 0.0_f64;
    let mut worst_case = None;

    for (owner_name, xyz_name, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(owner_name);
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let released: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("electronic_subtotal.json")).unwrap(),
        )
        .unwrap();
        let atomic_numbers = solve["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let nao = solve["nao"].as_u64().unwrap() as usize;
        let nspin = solve["nspin"].as_u64().unwrap() as usize;
        let density_values = solve["descriptors"][0]["density"].as_array().unwrap();
        let density = (0..nspin)
            .map(|spin| {
                let offset = spin * nao * nao;
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[offset + row + nao * col].as_f64().unwrap()
                })
            })
            .collect::<Vec<_>>();

        let mut structure = owner_panel_structure_from_xyz(&root.join(xyz_name), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let source = model
            .qvszp_h0_source_generator_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let components = model
            .fixed_density_electronic_component_set_from_spin_densities_pre_scf_state(
                &structure,
                &source.acp_basis,
                &source.scf_integrals,
                &source.state,
                &source.one_electron,
                &density,
            )
            .unwrap();
        let shell_wfn = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                &source.acp_basis,
                &source.scf_integrals,
                &density,
            )
            .unwrap();
        let mut shell_runtime = model
            .shell_tb_runtime_from_pre_scf_state(&structure, &source.acp_basis, &source.state)
            .unwrap();
        let shell_energy = shell_runtime.energy(&source.acp_basis, &shell_wfn).unwrap();
        assert_close(
            components.e1.energy,
            shell_energy.first_order_onsite,
            1.0e-15,
            &format!("{owner_name} released TB1 onsite writer ownership"),
        );
        assert_close(
            components.e2.energy,
            shell_energy.first_order_offsite + shell_energy.second_order,
            1.0e-15,
            &format!("{owner_name} released TB2 charge writer ownership"),
        );
        let actual = [
            components.eeht.energy + components.eh1_static.energy + components.eacp.energy,
            components.e1.energy,
            components.e2.energy,
            components.e3.energy,
            components.e4.energy,
            components.eaes.energy,
            components.ekfock.energy,
            components.espin.energy,
        ];
        assert!(components.emfx.energy.abs() <= f64::EPSILON);
        assert!(components.eofx.energy.abs() <= f64::EPSILON);

        let expected_components = released["component_energies_hartree"]
            .as_array()
            .expect("released O8.3 components");
        assert_eq!(expected_components.len(), O8_OWNER_LABELS.len());
        for (index, label) in O8_OWNER_LABELS.iter().enumerate() {
            assert_eq!(expected_components[index]["owner"].as_str(), Some(*label));
            let expected = expected_components[index]["energy_hartree"]
                .as_f64()
                .unwrap();
            let error = (actual[index] - expected).abs();
            if error > worst_component_error {
                worst_component_error = error;
                worst_case = Some((owner_name, *label, actual[index], expected));
            }
            component_count += 1;
        }
        let expected_subtotal = released["electronic_subtotal_hartree"].as_f64().unwrap();
        let subtotal_error = (components.total_energy - expected_subtotal).abs();
        worst_subtotal_error = worst_subtotal_error.max(subtotal_error);
        eprintln!(
            "O8.3 {owner_name}: rust={:.16e} released={:.16e} subtotal_error={subtotal_error:.16e}",
            components.total_energy, expected_subtotal
        );
        owner_count += 1;
    }

    eprintln!(
        "O8.3 owner panel: owners={owner_count} components={component_count} worst_component_error={worst_component_error:.16e} worst_subtotal_error={worst_subtotal_error:.16e} worst_case={worst_case:?}"
    );
    assert_eq!(owner_count, 6, "O8.3 owner count");
    assert_eq!(component_count, 48, "O8.3 named component count");
    assert!(
        worst_component_error <= 1.0e-10,
        "O8.3 released named component mismatch: {worst_component_error:.16e}, {worst_case:?}"
    );
    assert!(
        worst_subtotal_error <= 1.0e-10,
        "O8.3 released electronic subtotal mismatch: {worst_subtotal_error:.16e}"
    );
}

#[test]
fn o8_4_fixed_density_electronic_and_full_ledgers_have_explicit_exclusive_routes() {
    let source = include_str!("../src/xtb/singlepoint/fixed_density.rs");
    assert!(
        !source.contains("TB_GXTB_FIXED_DENSITY_INCLUDE_CLASSICAL_DYNAMIC"),
        "O8.4 forbids an environment-selected classical accounting fallback"
    );
    assert!(
        !source.contains("fn gxtb_fixed_density_include_classical_dynamic_hooks"),
        "O8.4 requires explicit electronic-only/full ledger APIs"
    );
    assert!(source.contains("pub fn xtb_gxtb_fixed_density_electronic_ledger("));
    assert!(source.contains("pub fn xtb_gxtb_fixed_density_full_ledger("));
}

#[test]
fn o8_2_owner_panel_h0_acp_energy_is_exactly_owned_and_dual() {
    use tb::xtb::GxtbModel;

    let mut worst_duality = 0.0_f64;
    let mut perturbation_count = 0usize;
    let mut owner_count = 0usize;
    let epsilon = 1.0e-3;

    for (owner, xyz_name, charge, unpaired) in [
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
        let nao = fixture["nao"].as_u64().unwrap() as usize;
        let nspin = fixture["nspin"].as_u64().unwrap() as usize;
        let density_values = fixture["descriptors"][0]["density"].as_array().unwrap();
        assert_eq!(density_values.len(), nao * nao * nspin);
        let density = (0..nspin)
            .map(|spin| {
                let offset = spin * nao * nao;
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[offset + row + nao * col].as_f64().unwrap()
                })
            })
            .collect::<Vec<_>>();

        let mut structure = owner_panel_structure_from_xyz(&root.join(xyz_name), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let source = model
            .qvszp_h0_source_generator_with_gxtb_defaults(&structure, charge)
            .unwrap();
        assert_eq!(source.one_electron.hamiltonian.dim(), (nao, nao));
        let focks = source
            .one_electron
            .h0_acp_density_derivative_focks(nspin)
            .unwrap();
        assert_eq!(focks.len(), nspin, "{owner} H0/ACP spin extent");
        for (spin, fock) in focks.iter().enumerate() {
            let matrix_error = fock
                .iter()
                .zip(source.one_electron.hamiltonian.iter())
                .fold(0.0_f64, |worst, (actual, expected)| {
                    worst.max((actual - expected).abs())
                });
            assert!(
                matrix_error <= f64::EPSILON,
                "{owner} spin {spin} H0/ACP derivative matrix mismatch: {matrix_error:.16e}"
            );
        }

        for spin in 0..nspin {
            for row in 0..nao {
                for col in row..nao {
                    let mut plus = density.clone();
                    let mut minus = density.clone();
                    plus[spin][[row, col]] += epsilon;
                    minus[spin][[row, col]] -= epsilon;
                    if row != col {
                        plus[spin][[col, row]] += epsilon;
                        minus[spin][[col, row]] -= epsilon;
                    }
                    let plus_energy = source
                        .one_electron
                        .h0_acp_energy_for_density_channels(&plus)
                        .unwrap();
                    let minus_energy = source
                        .one_electron
                        .h0_acp_energy_for_density_channels(&minus)
                        .unwrap();
                    let finite_difference = (plus_energy - minus_energy) / (2.0 * epsilon);
                    let analytic = if row == col {
                        focks[spin][[row, col]]
                    } else {
                        focks[spin][[row, col]] + focks[spin][[col, row]]
                    };
                    worst_duality = worst_duality.max((finite_difference - analytic).abs());
                    perturbation_count += 1;
                }
            }
        }
        owner_count += 1;
    }

    eprintln!(
        "O8.2 combined H0/ACP owner panel: owners={owner_count} perturbations={perturbation_count} worst_duality={worst_duality:.16e}"
    );
    assert_eq!(owner_count, 6, "O8.2 H0/ACP owner count");
    assert_eq!(perturbation_count, 1557, "O8.2 H0/ACP perturbation count");
    assert!(
        worst_duality <= 1.0e-10,
        "O8.2 combined H0/ACP density duality mismatch: {worst_duality:.16e}"
    );
}

#[test]
fn o8_2_owner_panel_tb1_tb4_energies_are_exactly_owned_and_dual() {
    use tb::xtb::GxtbModel;

    let mut worst_duality = [0.0_f64; 4];
    let mut worst_case = [None; 4];
    let mut perturbation_count = 0usize;
    let mut owner_count = 0usize;
    // TB3/TB4 are cubic/quartic in the Mulliken charges. Step scaling at
    // 2e-4, 1e-4, and 5e-5 showed the expected O(h^2) central-difference
    // truncation; 2.5e-5 keeps that error below roundoff amplification while
    // preserving a wide margin to the fixed 1e-10 gate.
    let epsilon = 2.5e-5;

    for (owner, xyz_name, charge, unpaired) in [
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
        let nao = fixture["nao"].as_u64().unwrap() as usize;
        let nspin = fixture["nspin"].as_u64().unwrap() as usize;
        let density_values = fixture["descriptors"][0]["density"].as_array().unwrap();
        let density = (0..nspin)
            .map(|spin| {
                let offset = spin * nao * nao;
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[offset + row + nao * col].as_f64().unwrap()
                })
            })
            .collect::<Vec<_>>();

        let mut structure = owner_panel_structure_from_xyz(&root.join(xyz_name), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let source = model
            .qvszp_h0_source_generator_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let baseline = model
            .fixed_density_shell_tb_components_from_spin_densities_pre_scf_state(
                &structure,
                &source.acp_basis,
                &source.scf_integrals,
                &source.state,
                &density,
            )
            .unwrap();
        for spin in 0..nspin {
            for row in 0..nao {
                for col in row..nao {
                    let mut plus = density.clone();
                    let mut minus = density.clone();
                    plus[spin][[row, col]] += epsilon;
                    minus[spin][[row, col]] -= epsilon;
                    if row != col {
                        plus[spin][[col, row]] += epsilon;
                        minus[spin][[col, row]] -= epsilon;
                    }
                    let plus_components = model
                        .fixed_density_shell_tb_components_from_spin_densities_pre_scf_state(
                            &structure,
                            &source.acp_basis,
                            &source.scf_integrals,
                            &source.state,
                            &plus,
                        )
                        .unwrap();
                    let minus_components = model
                        .fixed_density_shell_tb_components_from_spin_densities_pre_scf_state(
                            &structure,
                            &source.acp_basis,
                            &source.scf_integrals,
                            &source.state,
                            &minus,
                        )
                        .unwrap();
                    let plus_energies = [
                        plus_components.e1.energy,
                        plus_components.e2.energy,
                        plus_components.e3.energy,
                        plus_components.e4.energy,
                    ];
                    let minus_energies = [
                        minus_components.e1.energy,
                        minus_components.e2.energy,
                        minus_components.e3.energy,
                        minus_components.e4.energy,
                    ];
                    let focks = [
                        &baseline.e1.fock[spin],
                        &baseline.e2.fock[spin],
                        &baseline.e3.fock[spin],
                        &baseline.e4.fock[spin],
                    ];
                    for component in 0..4 {
                        let finite_difference = (plus_energies[component]
                            - minus_energies[component])
                            / (2.0 * epsilon);
                        let analytic = if row == col {
                            focks[component][[row, col]]
                        } else {
                            focks[component][[row, col]] + focks[component][[col, row]]
                        };
                        let error = (finite_difference - analytic).abs();
                        if error > worst_duality[component] {
                            worst_duality[component] = error;
                            worst_case[component] =
                                Some((owner, spin, row, col, finite_difference, analytic));
                        }
                    }
                    perturbation_count += 1;
                }
            }
        }
        owner_count += 1;
    }

    eprintln!(
        "O8.2 TB owner panel: step={epsilon:.16e} owners={owner_count} perturbations={perturbation_count} TB1={:.16e} TB2={:.16e} TB3={:.16e} TB4={:.16e}",
        worst_duality[0], worst_duality[1], worst_duality[2], worst_duality[3]
    );
    for (component, case) in ["TB1", "TB2", "TB3", "TB4"].into_iter().zip(worst_case) {
        eprintln!("O8.2 {component} worst case: {case:?}");
    }
    assert_eq!(owner_count, 6, "O8.2 TB owner count");
    assert_eq!(perturbation_count, 1557, "O8.2 TB perturbation count");
    for (component, error) in ["TB1", "TB2", "TB3", "TB4"].into_iter().zip(worst_duality) {
        assert!(
            error <= 1.0e-10,
            "O8.2 {component} density duality mismatch: {error:.16e}"
        );
    }
}

#[test]
fn o8_2_owner_panel_released_exchange_energy_is_exactly_owned_and_dual() {
    use tb::xtb::GxtbModel;

    let mut worst_duality = 0.0_f64;
    let mut worst_case = None;
    let mut perturbation_count = 0usize;
    let mut owner_count = 0usize;
    // The exchange energy is large enough on SF6 that smaller steps amplify
    // subtraction roundoff. Direct step scaling at the worst element gives
    // 1.42e-11 at 2e-4 versus 3.81e-10 at 2.5e-5, while the other five owner
    // worst points remain below 4.28e-11 at 2e-4.
    let epsilon = 2.0e-4;

    for (owner, xyz_name, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let mut owner_worst = 0.0_f64;
        let mut owner_worst_case = None;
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
        let nao = fixture["nao"].as_u64().unwrap() as usize;
        let nspin = fixture["nspin"].as_u64().unwrap() as usize;
        let density_values = fixture["descriptors"][0]["density"].as_array().unwrap();
        let density = (0..nspin)
            .map(|spin| {
                let offset = spin * nao * nao;
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[offset + row + nao * col].as_f64().unwrap()
                })
            })
            .collect::<Vec<_>>();

        let mut structure = owner_panel_structure_from_xyz(&root.join(xyz_name), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let source = model
            .qvszp_h0_source_generator_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let baseline = model
            .fixed_density_released_exchange_component_from_spin_densities_pre_scf_state(
                &structure,
                &source.acp_basis,
                &source.scf_integrals,
                &source.state,
                &density,
            )
            .unwrap();
        let baseline_wfn = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                &source.acp_basis,
                &source.scf_integrals,
                &density,
            )
            .unwrap();
        let mut exchange = model
            .mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
                &structure,
                &source.acp_basis,
                &source.state,
            )
            .unwrap();
        let exchange_sources = exchange
            .source_generator_for_density_with_shell_charges(
                &structure,
                &source.acp_basis,
                &source.scf_integrals.overlap,
                &density,
                nspin,
                baseline_wfn.qsh.first().map(|charges| charges.view()),
            )
            .unwrap();
        assert!(baseline.emfx.energy.abs() <= f64::EPSILON);
        assert!(baseline.eofx.energy.abs() <= f64::EPSILON);
        assert!(baseline
            .emfx
            .fock
            .iter()
            .flat_map(|matrix| matrix.iter())
            .all(|value| value.abs() <= f64::EPSILON));
        assert!(baseline
            .eofx
            .fock
            .iter()
            .flat_map(|matrix| matrix.iter())
            .all(|value| value.abs() <= f64::EPSILON));

        for spin in 0..nspin {
            for row in 0..nao {
                for col in row..nao {
                    let mut plus = density.clone();
                    let mut minus = density.clone();
                    plus[spin][[row, col]] += epsilon;
                    minus[spin][[row, col]] -= epsilon;
                    if row != col {
                        plus[spin][[col, row]] += epsilon;
                        minus[spin][[col, row]] -= epsilon;
                    }
                    let plus_energy = model
                        .fixed_density_released_exchange_component_from_spin_densities_pre_scf_state(
                            &structure,
                            &source.acp_basis,
                            &source.scf_integrals,
                            &source.state,
                            &plus,
                        )
                        .unwrap()
                        .ekfock
                        .energy;
                    let minus_energy = model
                        .fixed_density_released_exchange_component_from_spin_densities_pre_scf_state(
                            &structure,
                            &source.acp_basis,
                            &source.scf_integrals,
                            &source.state,
                            &minus,
                        )
                        .unwrap()
                        .ekfock
                        .energy;
                    let finite_difference = (plus_energy - minus_energy) / (2.0 * epsilon);
                    let fock = &baseline.ekfock.fock[spin];
                    let analytic = if row == col {
                        fock[[row, col]]
                    } else {
                        fock[[row, col]] + fock[[col, row]]
                    };
                    let error = (finite_difference - analytic).abs();
                    if error > worst_duality {
                        worst_duality = error;
                        let dense = exchange_sources.recovered_kfock_hadamard[spin][[row, col]];
                        worst_case = Some((
                            owner,
                            spin,
                            row,
                            col,
                            finite_difference,
                            analytic,
                            dense,
                            analytic - dense,
                        ));
                    }
                    if error > owner_worst {
                        owner_worst = error;
                        let dense = exchange_sources.recovered_kfock_hadamard[spin][[row, col]];
                        owner_worst_case = Some((
                            spin,
                            row,
                            col,
                            finite_difference,
                            analytic,
                            dense,
                            analytic - dense,
                        ));
                    }
                    perturbation_count += 1;
                }
            }
        }
        eprintln!(
            "O8.2 released-exchange {owner}: step={epsilon:.16e} worst_duality={owner_worst:.16e} worst_case={owner_worst_case:?}"
        );
        owner_count += 1;
    }

    eprintln!(
        "O8.2 released-exchange owner panel: owners={owner_count} perturbations={perturbation_count} worst_duality={worst_duality:.16e} worst_case={worst_case:?}"
    );
    assert_eq!(owner_count, 6, "O8.2 released-exchange owner count");
    assert_eq!(
        perturbation_count, 1557,
        "O8.2 released-exchange perturbation count"
    );
    assert!(
        worst_duality <= 1.0e-10,
        "O8.2 released-exchange density duality mismatch: {worst_duality:.16e}"
    );
}

#[test]
fn water_tb3_constructor_and_potential_match_accepted_density_binary_call1() {
    use ndarray::array;
    use tb::xtb::GxtbModel;

    let structure = water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).expect("g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("g-xTB pre-SCF state");
    let basis = &prepared.acp_basis;
    let tb3 = GxtbThirdOrderShellTb::from_gxtb_tables(
        &structure,
        basis,
        prepared.state.coordination_numbers().internal(),
    )
    .expect("build binary TB3 constructor state");
    let expected_gamma = array![-0.58, -0.667, -0.4, -0.4];
    let expected_tau = array![
        [
            -0.10183837515133781,
            -0.06865908975026487,
            -0.14027767221908094,
            -0.14027767221908094
        ],
        [
            -0.06865908975026487,
            -0.049401513951305605,
            -0.1284499704683896,
            -0.1284499704683896
        ],
        [
            -0.14027767221908094,
            -0.1284499704683896,
            -0.08734419651112221,
            -0.060027987987154155
        ],
        [
            -0.14027767221908094,
            -0.1284499704683896,
            -0.060027987987154155,
            -0.08734419651112221
        ],
    ];
    for ish in 0..basis.nsh {
        assert_close(
            tb3.shell_hubbard_derivatives()[ish],
            expected_gamma[ish],
            1.0e-14,
            &format!("water binary TB3 Gamma shell {ish}"),
        );
        for jsh in 0..basis.nsh {
            assert_close(
                tb3.tau_matrix()[[ish, jsh]],
                expected_tau[[ish, jsh]],
                1.0e-13,
                &format!("water binary TB3 tau ({ish},{jsh})"),
            );
        }
    }

    let qsh = array![
        -0.11614711314564685,
        -0.5391613386736278,
        0.3276542259096362,
        0.3276542259096359,
    ];
    let expected_vsh = array![
        0.006784408407520259,
        -0.004833630544675449,
        0.007521602390533705,
        0.007521602390533705,
    ];
    let mut actual_vsh = Array1::zeros(basis.nsh);
    tb3.accumulate_shell_resolved_potential_into(basis, qsh.view(), actual_vsh.view_mut())
        .expect("evaluate current-release TB3 potential");
    for ish in 0..basis.nsh {
        assert_close(
            actual_vsh[ish],
            expected_vsh[ish],
            1.0e-13,
            &format!("water binary TB3 potential shell {ish}"),
        );
    }
}

#[test]
fn g1_water_production_h0_and_normal_qvszp_overlap_split_is_measured() {
    use tb::scf::build_integral_bundle_for_structure;
    use tb::xtb::GxtbModel;

    let structure = water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).expect("gxtb model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("pre-scf components");
    // Production SCF S uses the normal descriptor q-vSZP (`acp_basis`).
    // H0-adapted CGTO is the EHT producer only (prepared.integrals).
    let s_h0 = &prepared.integrals.overlap;
    let descriptor_integrals = build_integral_bundle_for_structure(&prepared.acp_basis, &structure)
        .expect("descriptor SCF integrals");
    let s_normal = &descriptor_integrals.overlap;

    let frobenius =
        |m: &ndarray::Array2<Real>| -> Real { m.iter().map(|v| v * v).sum::<Real>().sqrt() };
    let f_h0 = frobenius(s_h0);
    let f_normal = frobenius(s_normal);
    eprintln!("g1_water_S_h0_frobenius={f_h0:.16e}");
    eprintln!("g1_water_S_descriptor_qvszp_frobenius={f_normal:.16e}");
    assert!(f_h0.is_finite() && f_h0 > 0.0);
    assert!(f_normal.is_finite() && f_normal > 0.0);

    // Binary H0 fixture S (same geometry) is the released H0-export path.
    let fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_root().join("water/h0_matrix.json")).unwrap(),
    )
    .unwrap();
    let nao = fixture["nao"].as_u64().unwrap() as usize;
    assert_eq!(s_h0.nrows(), nao);
    let mut s_bin = ndarray::Array2::<Real>::zeros((nao, nao));
    for i in 0..nao {
        for j in 0..nao {
            s_bin[[i, j]] = fixture["overlap"][i][j].as_f64().unwrap();
        }
    }
    let mut delta2 = 0.0;
    let mut ref2 = 0.0;
    for i in 0..nao {
        for j in 0..nao {
            let d = s_h0[[i, j]] - s_bin[[i, j]];
            delta2 += d * d;
            ref2 += s_bin[[i, j]] * s_bin[[i, j]];
        }
    }
    let relative = delta2.sqrt() / ref2.sqrt();
    eprintln!("g1_water_S_h0_vs_binary_fixture_relative_frobenius={relative:.16e}");
    // Production H0 q-vSZP S is intentionally not the Molden/export SCF basis
    // (h0_matrix.json overlap is the normal descriptor SCF S). H0 producer
    // residual is expected (~ few percent) and is not the G1 SCF-S owner.
    assert!(relative.is_finite());
    assert!(relative > 1.0e-6, "H0 S unexpectedly matches SCF S fixture");
    assert!(
        relative < 0.1,
        "G1 water H0 S relative exploded: {relative}"
    );

    // G1 SCF owner: normal descriptor (acp) basis vs binary export S.
    let mut d2 = 0.0;
    let mut r2 = 0.0;
    for i in 0..nao {
        for j in 0..nao {
            let d = s_normal[[i, j]] - s_bin[[i, j]];
            d2 += d * d;
            r2 += s_bin[[i, j]] * s_bin[[i, j]];
        }
    }
    let rel_normal = d2.sqrt() / r2.sqrt();
    eprintln!("g1_water_S_normal_descriptor_vs_binary_relative={rel_normal:.16e}");
    assert!(
        rel_normal < 1.0e-12,
        "G1 normal descriptor SCF S must match binary: {rel_normal}"
    );
}

#[test]
fn g1_water_mulliken_replay_s_vs_binary_export_is_measured() {
    use tb::audit::OneElectronResponseSource;
    use tb::xtb::GxtbModel;

    let structure = water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let s_prescf = &prepared.integrals.overlap;

    // Approximate accepted Mulliken charges from released water fixture charges
    // (binary stdout / restart family): O ~ -0.65, H ~ 0.33.
    let mulliken = [-0.65530845, 0.32765423, 0.32765422];
    let replay = model
        .one_electron_response_replay_from_atom_charges(
            &structure,
            &prepared.state,
            &mulliken,
            OneElectronResponseSource::AcceptedDensityMullikenAtomCharges,
        )
        .expect("mulliken one-electron replay");
    let s_mull = &replay.integrals.overlap;

    let fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            fixture_root().join("component_boundary/water_binary_overlap.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let nao = fixture["nao"].as_u64().unwrap() as usize;
    let mut s_bin = ndarray::Array2::<Real>::zeros((nao, nao));
    for i in 0..nao {
        for j in 0..nao {
            s_bin[[i, j]] = fixture["overlap"][i][j].as_f64().unwrap();
        }
    }
    let relative = |a: &ndarray::Array2<Real>, b: &ndarray::Array2<Real>| -> Real {
        let mut d2 = 0.0;
        let mut r2 = 0.0;
        for i in 0..nao {
            for j in 0..nao {
                let d = a[[i, j]] - b[[i, j]];
                d2 += d * d;
                r2 += b[[i, j]] * b[[i, j]];
            }
        }
        d2.sqrt() / r2.sqrt()
    };
    // Pre-SCF H0-path S is not the SCF owner; measure acp (descriptor) path.
    let s_acp = {
        use tb::scf::build_integral_bundle_for_structure;
        build_integral_bundle_for_structure(&prepared.acp_basis, &structure)
            .unwrap()
            .overlap
    };
    let rel_prescf_h0 = relative(s_prescf, &s_bin);
    let rel_acp = relative(&s_acp, &s_bin);
    let rel_mull = relative(s_mull, &s_bin);
    eprintln!("g1_water_S_prescf_h0_vs_binary_relative={rel_prescf_h0:.16e}");
    eprintln!("g1_water_S_prescf_acp_descriptor_vs_binary_relative={rel_acp:.16e}");
    eprintln!("g1_water_S_mulliken_replay_h0_vs_binary_relative={rel_mull:.16e}");
    assert!(rel_acp < 1.0e-12, "production descriptor S gate: {rel_acp}");
    assert!(rel_prescf_h0.is_finite() && rel_mull.is_finite());
}

#[test]
fn g1_water_production_s_vs_released_get_kfock_path_overlap() {
    use tb::xtb::GxtbModel;
    let fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            fixture_root().join("component_boundary/water_binary_overlap.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let nao = fixture["nao"].as_u64().unwrap() as usize;
    let mut s_bin = ndarray::Array2::<Real>::zeros((nao, nao));
    for i in 0..nao {
        for j in 0..nao {
            s_bin[[i, j]] = fixture["overlap"][i][j].as_f64().unwrap();
        }
    }
    let structure = water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let s_h0 = &prepared.integrals.overlap;
    assert_eq!(s_h0.dim(), (nao, nao));
    // SCF owner is the normal descriptor (acp) basis, not H0-scaled integrals.
    use tb::scf::build_integral_bundle_for_structure;
    let s_acp = build_integral_bundle_for_structure(&prepared.acp_basis, &structure)
        .unwrap()
        .overlap;
    assert_eq!(s_acp.dim(), (nao, nao));
    let relative = |a: &ndarray::Array2<Real>| -> Real {
        let mut d2 = 0.0;
        let mut r2 = 0.0;
        for i in 0..nao {
            for j in 0..nao {
                let d = a[[i, j]] - s_bin[[i, j]];
                d2 += d * d;
                r2 += s_bin[[i, j]] * s_bin[[i, j]];
            }
        }
        d2.sqrt() / r2.sqrt()
    };
    let rel_acp = relative(&s_acp);
    let rel_h0 = relative(s_h0);
    eprintln!("g1_water_S_descriptor_vs_get_kfock_path_relative_frobenius={rel_acp:.16e}");
    eprintln!("g1_water_S_h0_vs_get_kfock_path_relative_frobenius={rel_h0:.16e}");
    assert!(
        rel_acp < 1.0e-12,
        "G1 descriptor SCF S vs get_kfock must be machine-parity: {rel_acp}"
    );
    assert!(rel_h0 > 1.0e-6, "H0 S must remain distinct from SCF S");
}

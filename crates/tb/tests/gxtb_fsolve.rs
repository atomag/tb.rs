use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit};
use ndarray::{Array2, Axis};
use serde::Deserialize;
use serde_json::Value;
use tb::scf::solver::{solve_generalized_eigenvalue_with_solver, ScfEigensolver};
use tb::wavefunction::density::compute_density;
use tb::wavefunction::get_fermi_filling;
use tb::xtb::GxtbModel;

#[derive(Debug, Deserialize)]
struct GxtbFsolveCycleFixture {
    schema_version: u32,
    name: String,
    nao: usize,
    nat: usize,
    nsh: usize,
    nspin: usize,
    ao2sh: Vec<usize>,
    sh2at: Vec<usize>,
    ao2at: Vec<usize>,
    h0_binary: Vec<Vec<Real>>,
    overlap: Vec<Vec<Real>>,
    vat: Vec<Real>,
    vsh_before: Vec<Real>,
    vsh_after: Vec<Real>,
    vao: Vec<Real>,
    after_scalar_overlap: Vec<Vec<Real>>,
    after_vmp_dipole: Vec<Vec<Real>>,
    after_vmp_quadrupole: Vec<Vec<Real>>,
    kao: Vec<Vec<Real>>,
    fsolve: Vec<Vec<Real>>,
    orbital_energies: Vec<Real>,
    occupations_total: Vec<Real>,
    density: Vec<Vec<Real>>,
}

fn load_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    let payload = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("failed to read fixture {}: {error}", path.display()));
    serde_json::from_str(&payload)
        .unwrap_or_else(|error| panic!("failed to parse fixture {}: {error}", path.display()))
}

fn fixture_path(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("gxtb")
        .join("water")
        .join(name)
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

fn sha256_hex(bytes: &[u8]) -> String {
    const INITIAL: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let bit_len = (bytes.len() as u64) * 8;
    let mut padded = bytes.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut state = INITIAL;
    for block in padded.chunks_exact(64) {
        let mut words = [0_u32; 64];
        for index in 0..16 {
            words[index] = u32::from_be_bytes(
                block[4 * index..4 * index + 4]
                    .try_into()
                    .expect("SHA-256 word"),
            );
        }
        for index in 16..64 {
            let s0 = words[index - 15].rotate_right(7)
                ^ words[index - 15].rotate_right(18)
                ^ (words[index - 15] >> 3);
            let s1 = words[index - 2].rotate_right(17)
                ^ words[index - 2].rotate_right(19)
                ^ (words[index - 2] >> 10);
            words[index] = words[index - 16]
                .wrapping_add(s0)
                .wrapping_add(words[index - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for index in 0..64 {
            let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(sum1)
                .wrapping_add(choice)
                .wrapping_add(K[index])
                .wrapping_add(words[index]);
            let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = sum0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(value);
        }
    }

    let mut digest = String::with_capacity(64);
    for word in state {
        write!(&mut digest, "{word:08x}").expect("write digest");
    }
    digest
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

fn require_f64_hash(value: &Value, exact_hex: &Value, expected: &Value, label: &str) {
    require_sha256(expected, label);
    let bytes = decode_hex(exact_hex, label);
    assert_eq!(bytes.len() % 8, 0, "{label} f64 byte extent");
    let values = numeric_values(value, label);
    assert_eq!(bytes.len(), values.len() * 8, "{label} exact-byte extent");
    for (index, (chunk, parsed)) in bytes.chunks_exact(8).zip(values).enumerate() {
        let exact = Real::from_le_bytes(chunk.try_into().expect("f64 bytes"));
        let parse_error = (exact - parsed).abs();
        let parse_tolerance = 1.0e-15 * exact.abs().max(1.0);
        assert!(
            parse_error <= parse_tolerance,
            "{label}[{index}] parsed value differs from exact binary value: exact={exact:.16e}, parsed={parsed:.16e}, error={parse_error:.3e}"
        );
    }
    let actual = sha256_hex(&bytes);
    assert_eq!(expected.as_str(), Some(actual.as_str()), "{label} hash");
}

fn validate_vector_channels(value: &Value, nspin: usize, extent: usize, label: &str) {
    let channels = value
        .as_array()
        .unwrap_or_else(|| panic!("{label} must be a channel array"));
    assert_eq!(channels.len(), nspin, "{label} spin-channel count");
    for (spin, channel) in channels.iter().enumerate() {
        let values = channel
            .as_array()
            .unwrap_or_else(|| panic!("{label}[{spin}] must be an array"));
        assert_eq!(values.len(), extent, "{label}[{spin}] extent");
        assert!(
            values.iter().all(|entry| entry.as_f64().is_some()),
            "{label}[{spin}] contains a non-finite/non-numeric entry"
        );
    }
}

fn validate_symmetric_matrix_channels(value: &Value, nspin: usize, extent: usize, label: &str) {
    let channels = value
        .as_array()
        .unwrap_or_else(|| panic!("{label} must be a matrix-channel array"));
    assert_eq!(channels.len(), nspin, "{label} spin-channel count");
    for (spin, channel) in channels.iter().enumerate() {
        assert_eq!(
            channel["nrows"].as_u64(),
            Some(extent as u64),
            "{label}[{spin}] nrows"
        );
        assert_eq!(
            channel["ncols"].as_u64(),
            Some(extent as u64),
            "{label}[{spin}] ncols"
        );
        let values = channel["values_colmajor"]
            .as_array()
            .unwrap_or_else(|| panic!("{label}[{spin}] values_colmajor must be an array"));
        assert_eq!(
            values.len(),
            extent * extent,
            "{label}[{spin}] matrix extent"
        );
        let values = values
            .iter()
            .map(|entry| {
                entry
                    .as_f64()
                    .unwrap_or_else(|| panic!("{label}[{spin}] contains a non-numeric entry"))
            })
            .collect::<Vec<_>>();
        require_sha256(&channel["sha256"], &format!("{label}[{spin}].sha256"));
        require_f64_hash(
            &channel["values_colmajor"],
            &channel["values_le_hex"],
            &channel["sha256"],
            &format!("{label}[{spin}]"),
        );
        for col in 0..extent {
            for row in 0..extent {
                let lhs = values[col * extent + row];
                let rhs = values[row * extent + col];
                assert!(
                    (lhs - rhs).abs() <= 1.0e-12,
                    "{label}[{spin}] is not symmetric at ({row},{col}): {lhs:.16e} vs {rhs:.16e}"
                );
            }
        }
    }
}

fn validate_o9_released_cycle_fixture(owner: &str, fixture: &Value) {
    assert_eq!(
        fixture["schema_version"].as_u64(),
        Some(3),
        "{owner} schema"
    );
    assert_eq!(fixture["case"].as_str(), Some(owner), "{owner} case label");

    let dimensions = &fixture["dimensions"];
    let nao = dimensions["nao"]
        .as_u64()
        .unwrap_or_else(|| panic!("{owner} dimensions.nao missing")) as usize;
    let nat = dimensions["nat"]
        .as_u64()
        .unwrap_or_else(|| panic!("{owner} dimensions.nat missing")) as usize;
    let nsh = dimensions["nsh"]
        .as_u64()
        .unwrap_or_else(|| panic!("{owner} dimensions.nsh missing")) as usize;
    let nspin = dimensions["nspin"]
        .as_u64()
        .unwrap_or_else(|| panic!("{owner} dimensions.nspin missing")) as usize;
    assert!(nao > 0 && nat > 0 && nsh > 0 && (nspin == 1 || nspin == 2));

    let capture = &fixture["capture"];
    for field in [
        "binary_sha256",
        "geometry_sha256",
        "capture_script_sha256",
        "transcript_sha256",
        "invocation_sha256",
        "replay_tool_sha256",
        "replay_stdout_sha256",
    ] {
        require_sha256(&capture[field], &format!("{owner} capture.{field}"));
    }
    assert_eq!(capture["omp_num_threads"].as_str(), Some("1"));
    let docker_flags = capture["docker_flags"]
        .as_array()
        .unwrap_or_else(|| panic!("{owner} capture.docker_flags missing"));
    for required in [
        "--privileged",
        "--cap-add=SYS_PTRACE",
        "--security-opt=seccomp=unconfined",
        "--security-opt=apparmor=unconfined",
    ] {
        assert!(
            docker_flags
                .iter()
                .any(|flag| flag.as_str() == Some(required)),
            "{owner} capture is missing Docker flag {required}"
        );
    }

    let cycles = fixture["cycles"]
        .as_array()
        .unwrap_or_else(|| panic!("{owner} cycles missing"));
    assert_eq!(cycles.len(), 4, "{owner} must freeze cycles 1-3 and final");
    let fock_trajectory = &fixture["released_fock_mixer_trajectory"];
    assert_eq!(fock_trajectory["simple_damping"].as_f64(), Some(0.2));
    assert_eq!(fock_trajectory["diis_history"].as_u64(), Some(7));
    assert_eq!(fock_trajectory["first_history_cycle"].as_u64(), Some(3));
    assert_eq!(fock_trajectory["first_diis_cycle"].as_u64(), Some(4));
    let trajectory_cycles = fock_trajectory["cycles"]
        .as_array()
        .unwrap_or_else(|| panic!("{owner} released Fock trajectory missing"));
    assert!(
        trajectory_cycles.len() >= 4,
        "{owner} released Fock trajectory extent"
    );
    for (index, cycle) in trajectory_cycles.iter().enumerate() {
        assert_eq!(cycle["iteration"].as_u64(), Some((index + 1) as u64));
        assert_eq!(
            cycle["terminal"].as_bool(),
            Some(index + 1 == trajectory_cycles.len())
        );
        require_sha256(
            &cycle["error_vector_sha256"],
            &format!("{owner} trajectory cycle {} error", index + 1),
        );
        validate_symmetric_matrix_channels(
            &cycle["raw_pre_mixer_fock"],
            nspin,
            nao,
            "trajectory raw Fock",
        );
        validate_symmetric_matrix_channels(
            &cycle["mixed_solve_fock"],
            nspin,
            nao,
            "trajectory mixed Fock",
        );
        validate_symmetric_matrix_channels(
            &cycle["o8_electronic_fock"],
            nspin,
            nao,
            "trajectory O8 electronic Fock",
        );
        validate_symmetric_matrix_channels(
            &cycle["output_density"],
            nspin,
            nao,
            "trajectory output density",
        );
        validate_vector_channels(
            &cycle["orbital_energies"],
            nspin,
            nao,
            "trajectory energies",
        );
        validate_vector_channels(&cycle["occupations"], nspin, nao, "trajectory occupations");
        validate_vector_channels(&cycle["qsh"], nspin, nsh, "trajectory qsh");
        validate_vector_channels(&cycle["qat"], nspin, nat, "trajectory qat");
        let frozen = &cycle["frozen_classical_raw_pre_mixer_input"];
        assert_eq!(frozen["role"].as_str(), Some("frozen_oracle"));
        assert_eq!(
            frozen["source"].as_str(),
            Some("released_raw_pre_mixer_fock_minus_o8_electronic_fock")
        );
        require_sha256(
            &frozen["sha256"],
            &format!("{owner} trajectory cycle {} frozen classical", index + 1),
        );
        if index + 1 >= 4 {
            require_sha256(
                &cycle["diis_coefficients_sha256"],
                &format!("{owner} trajectory cycle {} coefficients", index + 1),
            );
        } else {
            assert!(cycle["diis_coefficients_sha256"].is_null());
            assert!(cycle["diis_coefficients_values_le_hex"].is_null());
        }
    }
    let mut selections = HashSet::new();
    let mut iterations = HashSet::new();
    for cycle in cycles {
        let selection = cycle["selection"]
            .as_str()
            .unwrap_or_else(|| panic!("{owner} cycle selection missing"));
        assert!(
            selections.insert(selection),
            "{owner} duplicate {selection}"
        );
        let iteration = cycle["iteration"]
            .as_u64()
            .unwrap_or_else(|| panic!("{owner} {selection} iteration missing"));
        assert!(
            iterations.insert(iteration),
            "{owner} duplicate iteration {iteration}"
        );
        match selection {
            "cycle_1" => assert_eq!(iteration, 1),
            "cycle_2" => assert_eq!(iteration, 2),
            "cycle_3" => assert_eq!(iteration, 3),
            "final" => assert!(iteration > 3, "{owner} final cycle is not terminal"),
            _ => panic!("{owner} unexpected cycle selection {selection}"),
        }

        validate_symmetric_matrix_channels(&cycle["input_fock"], nspin, nao, "input_fock");
        validate_symmetric_matrix_channels(&cycle["overlap"], 1, nao, "overlap");
        validate_symmetric_matrix_channels(&cycle["output_density"], nspin, nao, "density");
        validate_symmetric_matrix_channels(
            &cycle["o8_electronic_fock"],
            nspin,
            nao,
            "o8_electronic_fock",
        );
        validate_vector_channels(&cycle["occupations"], nspin, nao, "occupations");
        validate_vector_channels(&cycle["orbital_energies"], nspin, nao, "orbital_energies");
        validate_vector_channels(&cycle["qat"], nspin, nat, "qat");
        validate_vector_channels(&cycle["qsh"], nspin, nsh, "qsh");

        let mixer = &cycle["mixer"];
        assert_eq!(mixer["x86_configuration"]["charge"].as_u64(), Some(2));
        assert_eq!(mixer["x86_configuration"]["dipole"].as_u64(), Some(1));
        assert_eq!(mixer["x86_configuration"]["quadrupole"].as_u64(), Some(1));
        assert_eq!(mixer["x86_configuration"]["density"].as_u64(), Some(3));
        assert_eq!(
            mixer["invoked_before_fock"].as_bool(),
            Some(iteration > 1),
            "{owner} {selection} mixer invocation predicate"
        );
        let mixer_extent = nspin * (nsh + 3 * nat + 6 * nat + nao * nao);
        let mixer_input = mixer["input_pre_mixer"]
            .as_array()
            .unwrap_or_else(|| panic!("{owner} {selection} mixer input missing"));
        assert_eq!(mixer_input.len(), mixer_extent, "mixer input extent");
        for field in [
            "output_post_mixer",
            "raw_candidate_after_solve",
            "collected_residual",
            "applied_delta",
        ] {
            let values = mixer[field]
                .as_array()
                .unwrap_or_else(|| panic!("{owner} {selection} mixer {field} missing"));
            assert_eq!(
                values.len(),
                mixer_input.len(),
                "{owner} {selection} mixer {field} extent"
            );
        }
        assert!(mixer["residual_norm"].as_f64().is_some());
        let hashes = &cycle["value_hashes"];
        let exact_values = &cycle["value_le_hex"];
        for (field, extent) in [
            ("occupations", nao),
            ("orbital_energies", nao),
            ("qat", nat),
            ("qsh", nsh),
        ] {
            let channels = cycle[field].as_array().expect("vector channels");
            let channel_hashes = hashes[field].as_array().expect("vector hashes");
            let channel_hex = exact_values[field].as_array().expect("vector exact bytes");
            assert_eq!(channels.len(), nspin, "{field} channel count");
            assert_eq!(channel_hashes.len(), nspin, "{field} hash count");
            assert_eq!(channel_hex.len(), nspin, "{field} exact-byte count");
            for spin in 0..nspin {
                assert_eq!(channels[spin].as_array().unwrap().len(), extent);
                require_f64_hash(
                    &channels[spin],
                    &channel_hex[spin],
                    &channel_hashes[spin],
                    &format!("{owner} {selection} {field}[{spin}]"),
                );
            }
        }
        for (field, hash_field) in [
            ("input_pre_mixer", "mixer_input"),
            ("output_post_mixer", "mixer_output"),
            ("raw_candidate_after_solve", "mixer_raw_candidate"),
            ("collected_residual", "mixer_residual"),
            ("applied_delta", "mixer_applied_delta"),
        ] {
            require_f64_hash(
                &mixer[field],
                &exact_values[hash_field],
                &hashes[hash_field],
                &format!("{owner} {selection} mixer.{field}"),
            );
        }

        let fock_mixer = &cycle["fock_mixer"];
        assert_eq!(
            fock_mixer["layout"].as_str(),
            Some("spin_blocks_of_column_major_ao_matrices")
        );
        assert_eq!(
            fock_mixer["mixed_solve_fock_ref"].as_str(),
            Some("input_fock")
        );
        assert_eq!(
            fock_mixer["invoked_before_solve"].as_bool(),
            Some(iteration > 1)
        );
        validate_symmetric_matrix_channels(
            &fock_mixer["raw_pre_mixer_fock"],
            nspin,
            nao,
            "fock_mixer.raw_pre_mixer_fock",
        );
        if iteration == 1 {
            assert!(
                fock_mixer["previous_mixed_solve_fock"].is_null(),
                "{owner} {selection} cycle 1 previous mixed Fock"
            );
        } else {
            validate_symmetric_matrix_channels(
                &fock_mixer["previous_mixed_solve_fock"],
                nspin,
                nao,
                "fock_mixer.previous_mixed_solve_fock",
            );
        }
        assert_eq!(
            fock_mixer["error_denominator"].as_u64(),
            Some((nspin * nao * nao) as u64)
        );
        for field in ["reported_rmsd", "formula_rmsd"] {
            assert!(
                fock_mixer[field].as_f64().is_some(),
                "{owner} {selection} fock_mixer.{field}"
            );
        }
        for (field, hash_field) in [
            ("error_vector", "fock_mixer_error"),
            ("applied_delta", "fock_mixer_applied_delta"),
        ] {
            assert_eq!(
                fock_mixer[field].as_array().map(Vec::len),
                Some(nspin * nao * nao),
                "{owner} {selection} fock_mixer.{field} extent"
            );
            require_f64_hash(
                &fock_mixer[field],
                &exact_values[hash_field],
                &hashes[hash_field],
                &format!("{owner} {selection} fock_mixer.{field}"),
            );
        }
        let predicate = &fock_mixer["predicate"];
        assert_eq!(
            predicate["iteration_gt_one_required_for_density"].as_bool(),
            Some(true)
        );
        assert_eq!(predicate["energy_threshold"].as_f64(), Some(1.0e-6));
        assert_eq!(predicate["density_threshold"].as_f64(), Some(2.0e-5));
        assert_eq!(predicate["comparison"].as_str(), Some("strict_less_than"));

        let residuals = &cycle["residual_norms"];
        for field in [
            "energy_delta",
            "density_rmsd",
            "state_candidate_rmsd",
            "convergence_fock_rmsd",
        ] {
            assert!(
                residuals[field].as_f64().is_some(),
                "{owner} {selection} residual_norms.{field} missing"
            );
        }
        let convergence = &cycle["convergence"];
        for field in ["energy", "density", "combined"] {
            assert!(
                convergence[field].as_bool().is_some(),
                "{owner} {selection} convergence.{field} missing"
            );
        }
        assert!(convergence["reason"].as_str().is_some());
        if selection == "final" {
            assert_eq!(convergence["combined"].as_bool(), Some(true));
        }

        let classical = &cycle["frozen_classical_input"];
        assert_eq!(classical["role"].as_str(), Some("frozen_oracle"));
        assert_eq!(
            classical["source"].as_str(),
            Some("released_raw_pre_mixer_fock_minus_o8_electronic_fock"),
            "{owner} {selection} frozen classical input must be an explicit residual"
        );
        require_sha256(
            &classical["sha256"],
            &format!("{owner} {selection} frozen classical input"),
        );
        let classical_values = classical["values"]
            .as_array()
            .unwrap_or_else(|| panic!("{owner} {selection} frozen classical values missing"));
        assert_eq!(
            classical_values.len(),
            nspin * nao * nao,
            "{owner} {selection} frozen classical Fock extent"
        );
        require_f64_hash(
            &classical["values"],
            &classical["values_le_hex"],
            &classical["sha256"],
            &format!("{owner} {selection} frozen classical input"),
        );
        assert!(
            classical_values
                .iter()
                .any(|value| value.as_f64().unwrap().abs() > 1.0e-14),
            "{owner} {selection} frozen classical input is a zero placeholder"
        );

        let input_values = cycle["fock_mixer"]["raw_pre_mixer_fock"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|channel| numeric_values(&channel["values_colmajor"], "input_fock"))
            .collect::<Vec<_>>();
        let electronic_values = cycle["o8_electronic_fock"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|channel| numeric_values(&channel["values_colmajor"], "o8_electronic_fock"))
            .collect::<Vec<_>>();
        let classical_values = numeric_values(&classical["values"], "frozen classical input");
        let recompose_max_abs = input_values
            .iter()
            .zip(electronic_values.iter().zip(classical_values.iter()))
            .map(|(released, (electronic, classical))| (released - electronic - classical).abs())
            .fold(0.0_f64, Real::max);
        assert!(
            recompose_max_abs <= 1.0e-12,
            "{owner} {selection} released raw pre-mixer Fock = electronic + frozen classical mismatch {recompose_max_abs:.16e}"
        );

        let exchange = &cycle["exchange_handoff_evidence"];
        assert_eq!(
            exchange["released_boundary"].as_str(),
            Some("get_potential_w_overlap_common_return_0x1c0d06f")
        );
        require_sha256(
            &exchange["released_dense_sha256"],
            &format!("{owner} {selection} released dense exchange"),
        );
        require_sha256(
            &exchange["released_scalar_sha256"],
            &format!("{owner} {selection} released scalar exchange"),
        );
        for field in [
            "rust_dense_max_abs",
            "rust_scalar_max_abs",
            "rust_joint_lowered_max_abs",
        ] {
            let error = exchange[field]
                .as_f64()
                .unwrap_or_else(|| panic!("{owner} {selection} exchange {field} missing"));
            assert!(
                error <= 1.0e-12,
                "{owner} {selection} exchange {field}={error:.16e}"
            );
        }

        require_sha256(
            &cycle["record_sha256"],
            &format!("{owner} {selection} record"),
        );
    }
    assert_eq!(
        selections,
        HashSet::from(["cycle_1", "cycle_2", "cycle_3", "final"]),
        "{owner} selected cycle set"
    );
}

#[test]
fn o9_1_six_case_released_cycle_fixtures_are_complete_hashed_and_symmetric() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "test-side SHA-256 implementation"
    );
    assert_eq!(
        sha256_hex(&[b'a'; 64]),
        "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
        "test-side multi-block SHA-256 implementation"
    );
    for owner in [
        "water_normal",
        "co2_linear",
        "nacl_236",
        "h2s_bent",
        "so2_bent",
        "sf6_octa",
    ] {
        let path = owner_fixture_path(owner, "scf_cycles.json");
        let fixture: Value = load_json(&path);
        validate_o9_released_cycle_fixture(owner, &fixture);
    }
}

#[test]
fn o9_2_six_case_cycle1_eigensolve_occupation_density_projection_match() {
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
        let cycle = fixture["cycles"]
            .as_array()
            .expect("cycles")
            .iter()
            .find(|cycle| cycle["selection"].as_str() == Some("cycle_1"))
            .expect("cycle 1");
        let nao = fixture["dimensions"]["nao"].as_u64().unwrap() as usize;
        let expected_energies = exact_f64_values(
            &cycle["value_le_hex"]["orbital_energies"][0],
            "orbital energies",
        );
        let expected_occupations =
            exact_f64_values(&cycle["value_le_hex"]["occupations"][0], "occupations");
        let fock = exact_matrix_channel(&cycle["input_fock"][0], nao, "input Fock");
        let overlap = exact_matrix_channel(&cycle["overlap"][0], nao, "overlap");
        let (energies, coefficients) =
            solve_generalized_eigenvalue_with_solver(&fock, &overlap, ScfEigensolver::Sygvd)
                .unwrap_or_else(|error| panic!("{owner} cycle-1 eigensolve: {error}"));

        for (index, (actual, expected)) in energies.iter().zip(&expected_energies).enumerate() {
            let error = (actual - expected).abs();
            if error > energy_max.0 {
                energy_max = (error, format!("{owner} orbital {index}"));
            }
        }

        let electron_occupation = expected_occupations.iter().sum::<Real>();
        let (_, raw_occupations, _) = get_fermi_filling(0.5 * electron_occupation, 0.0, &energies);
        let logical_occupations = raw_occupations.mapv(|occupation| 2.0 * occupation);
        for (index, (actual, expected)) in logical_occupations
            .iter()
            .zip(&expected_occupations)
            .enumerate()
        {
            let error = (actual - expected).abs();
            if error > occupation_max.0 {
                occupation_max = (error, format!("{owner} orbital {index}"));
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
        let error = density
            .iter()
            .zip(expected_density.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, Real::max);
        if error > density_max.0 {
            density_max = (error, owner.to_string());
        }

        let mut structure =
            read_structure(&owner_geometry_path(owner), None, CoordinateUnit::Angstrom)
                .unwrap_or_else(|error| panic!("{owner} geometry: {error}"));
        structure.total_charge = 0.0;
        structure.num_unpaired = 0;
        let model = GxtbModel::from_gxtb_tables(&structure)
            .unwrap_or_else(|error| panic!("{owner} g-xTB model: {error}"));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
            .unwrap_or_else(|error| panic!("{owner} prepared pre-SCF state: {error}"));
        let projected = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                &prepared.acp_basis,
                &prepared.scf_integrals,
                std::slice::from_ref(&density),
            )
            .unwrap_or_else(|error| panic!("{owner} density projection: {error}"));
        let expected_qsh = exact_f64_values(&cycle["value_le_hex"]["qsh"][0], "expected qsh");
        let expected_qat = exact_f64_values(&cycle["value_le_hex"]["qat"][0], "expected qat");
        for (index, (actual, expected)) in projected.qsh[0].iter().zip(expected_qsh).enumerate() {
            let error = (actual - expected).abs();
            if error > qsh_max.0 {
                qsh_max = (error, format!("{owner} shell {index}"));
            }
        }
        for (index, (actual, expected)) in projected.qat[0].iter().zip(expected_qat).enumerate() {
            let error = (actual - expected).abs();
            if error > qat_max.0 {
                qat_max = (error, format!("{owner} atom {index}"));
            }
        }
    }

    assert!(
        energy_max.0 <= 1.0e-10,
        "cycle-1 orbital energies first failing field: {:.16e} at {}",
        energy_max.0,
        energy_max.1
    );
    assert!(
        occupation_max.0 <= 1.0e-12,
        "cycle-1 occupations first failing field: {:.16e} at {}",
        occupation_max.0,
        occupation_max.1
    );
    assert!(
        density_max.0 <= 1.0e-10,
        "cycle-1 density first failing field: {:.16e} at {}",
        density_max.0,
        density_max.1
    );
    assert!(
        qsh_max.0 <= 1.0e-10,
        "cycle-1 qsh first failing field: {:.16e} at {}",
        qsh_max.0,
        qsh_max.1
    );
    assert!(
        qat_max.0 <= 1.0e-10,
        "cycle-1 qat first failing field: {:.16e} at {}",
        qat_max.0,
        qat_max.1
    );
}

#[test]
fn o9_3_six_case_fock_mixer_residual_and_convergence_predicate_match() {
    let mut fock_error_max = 0.0_f64;
    let mut mixed_fock_max = 0.0_f64;
    let mut state_error_max = 0.0_f64;
    let mut rms_max = 0.0_f64;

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
        let nspin = fixture["dimensions"]["nspin"].as_u64().unwrap() as usize;
        for cycle in fixture["cycles"].as_array().expect("cycles") {
            let selection = cycle["selection"].as_str().expect("selection");
            let iteration = cycle["iteration"].as_u64().expect("iteration") as usize;
            let fock_mixer = &cycle["fock_mixer"];
            let raw_pre_mixer = exact_matrix_channels_values(
                &fock_mixer["raw_pre_mixer_fock"],
                nspin,
                nao,
                "raw pre-mixer Fock",
            );
            let mixed_solve =
                exact_matrix_channels_values(&cycle["input_fock"], nspin, nao, "mixed solve Fock");
            let captured_error = exact_f64_values(
                &cycle["value_le_hex"]["fock_mixer_error"],
                "captured Fock mixer error",
            );
            let captured_applied_delta = exact_f64_values(
                &cycle["value_le_hex"]["fock_mixer_applied_delta"],
                "captured Fock mixer applied delta",
            );
            let expected_error = if iteration == 1 {
                vec![0.0; raw_pre_mixer.len()]
            } else {
                let previous_mixed = exact_matrix_channels_values(
                    &fock_mixer["previous_mixed_solve_fock"],
                    nspin,
                    nao,
                    "previous mixed solve Fock",
                );
                raw_pre_mixer
                    .iter()
                    .zip(previous_mixed)
                    .map(|(raw, previous)| raw - previous)
                    .collect()
            };
            assert_eq!(
                captured_error.len(),
                expected_error.len(),
                "{owner} {selection} Fock error extent"
            );
            for (captured, expected) in captured_error.iter().zip(&expected_error) {
                fock_error_max = fock_error_max.max((captured - expected).abs());
            }

            let expected_applied_delta = mixed_solve
                .iter()
                .zip(&raw_pre_mixer)
                .map(|(mixed, raw)| mixed - raw)
                .collect::<Vec<_>>();
            for (captured, expected) in captured_applied_delta.iter().zip(&expected_applied_delta) {
                mixed_fock_max = mixed_fock_max.max((captured - expected).abs());
            }

            let state_mixer = &cycle["mixer"];
            let state_input =
                exact_f64_values(&cycle["value_le_hex"]["mixer_input"], "state mixer input");
            let state_output =
                exact_f64_values(&cycle["value_le_hex"]["mixer_output"], "state mixer output");
            let state_candidate = exact_f64_values(
                &cycle["value_le_hex"]["mixer_raw_candidate"],
                "state mixer candidate",
            );
            let state_delta = exact_f64_values(
                &cycle["value_le_hex"]["mixer_applied_delta"],
                "state mixer applied delta",
            );
            let state_residual = exact_f64_values(
                &cycle["value_le_hex"]["mixer_residual"],
                "state mixer residual",
            );
            for index in 0..state_input.len() {
                state_error_max = state_error_max
                    .max((state_delta[index] - (state_output[index] - state_input[index])).abs())
                    .max(
                        (state_residual[index] - (state_candidate[index] - state_output[index]))
                            .abs(),
                    );
            }
            let state_rmsd = (state_residual
                .iter()
                .map(|value| value * value)
                .sum::<Real>()
                / state_residual.len() as Real)
                .sqrt();
            rms_max = rms_max.max(
                (state_rmsd
                    - cycle["residual_norms"]["state_candidate_rmsd"]
                        .as_f64()
                        .unwrap())
                .abs(),
            );
            assert_eq!(
                state_mixer["invoked_before_fock"].as_bool(),
                Some(iteration > 1)
            );

            let fock_rmsd = (captured_error
                .iter()
                .map(|value| value * value)
                .sum::<Real>()
                / captured_error.len() as Real)
                .sqrt();
            let reported_rmsd = fock_mixer["reported_rmsd"].as_f64().unwrap();
            rms_max = rms_max
                .max((fock_rmsd - reported_rmsd).abs())
                .max((fock_rmsd - fock_mixer["formula_rmsd"].as_f64().unwrap()).abs());

            let predicate = &fock_mixer["predicate"];
            let energy_threshold = predicate["energy_threshold"].as_f64().unwrap();
            let density_threshold = predicate["density_threshold"].as_f64().unwrap();
            let delta_energy = cycle["residual_norms"]["energy_delta"].as_f64().unwrap();
            let energy_converged = delta_energy.abs() < energy_threshold;
            let density_converged = iteration > 1 && fock_rmsd < density_threshold;
            let convergence = &cycle["convergence"];
            assert_eq!(
                convergence["energy"].as_bool(),
                Some(energy_converged),
                "{owner} {selection} strict energy predicate"
            );
            assert_eq!(
                convergence["density"].as_bool(),
                Some(density_converged),
                "{owner} {selection} strict Fock-RMS predicate"
            );
            assert_eq!(
                convergence["combined"].as_bool(),
                Some(energy_converged && density_converged),
                "{owner} {selection} combined predicate"
            );

            let expected_slots = if iteration == 1 {
                (1, -1, 1)
            } else if iteration <= 3 {
                (1, 2, 1)
            } else {
                (2, -1, 2)
            };
            let slots = &fock_mixer["slot_schedule"];
            assert_eq!(slots["primary"].as_i64(), Some(expected_slots.0));
            assert_eq!(slots["secondary"].as_i64(), Some(expected_slots.1));
            assert_eq!(
                slots["convergence_primary"].as_i64(),
                Some(expected_slots.2)
            );
        }
    }

    eprintln!(
        "O9.3 six-case maxima: fock_error={fock_error_max:.3e} mixed_fock={mixed_fock_max:.3e} state_vector={state_error_max:.3e} rms={rms_max:.3e}"
    );
    assert_eq!(
        fock_error_max, 0.0,
        "released Fock convergence error must be raw Fock minus previous mixed Fock exactly"
    );
    assert_eq!(
        mixed_fock_max, 0.0,
        "released mixed solve Fock delta must recompose exactly"
    );
    assert_eq!(
        state_error_max, 0.0,
        "released state mixer input/output/residual vectors must recompose exactly"
    );
    assert!(
        rms_max <= 5.0e-16,
        "released scalar RMS replay differs by {rms_max:.16e}"
    );
}

#[test]
fn o9_4_six_case_transitions_one_to_two_and_two_to_three_match() {
    let mut fock_recompose_max = (0.0_f64, String::new());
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
        let mut structure =
            read_structure(&owner_geometry_path(owner), None, CoordinateUnit::Angstrom)
                .unwrap_or_else(|error| panic!("{owner} geometry: {error}"));
        structure.total_charge = 0.0;
        structure.num_unpaired = 0;
        let model = GxtbModel::from_gxtb_tables(&structure)
            .unwrap_or_else(|error| panic!("{owner} g-xTB model: {error}"));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
            .unwrap_or_else(|error| panic!("{owner} prepared pre-SCF state: {error}"));

        for selection in ["cycle_2", "cycle_3"] {
            let cycle = fixture["cycles"]
                .as_array()
                .expect("cycles")
                .iter()
                .find(|cycle| cycle["selection"].as_str() == Some(selection))
                .unwrap_or_else(|| panic!("{owner} missing {selection}"));
            let electronic = exact_matrix_channels_values(
                &cycle["o8_electronic_fock"],
                1,
                nao,
                "O8 electronic Fock",
            );
            let classical = exact_f64_values(
                &cycle["frozen_classical_input"]["values_le_hex"],
                "frozen classical Fock",
            );
            let released_raw = exact_matrix_channels_values(
                &cycle["fock_mixer"]["raw_pre_mixer_fock"],
                1,
                nao,
                "released raw pre-mixer Fock",
            );
            let recomposed = electronic
                .iter()
                .zip(&classical)
                .map(|(electronic, classical)| electronic + classical)
                .collect::<Vec<_>>();
            for (index, (actual, expected)) in recomposed.iter().zip(&released_raw).enumerate() {
                let error = (actual - expected).abs();
                if error > fock_recompose_max.0 {
                    fock_recompose_max = (error, format!("{owner} {selection} element {index}"));
                }
            }
            let released_solve = exact_matrix_channels_values(
                &cycle["input_fock"],
                1,
                nao,
                "released mixed solve Fock",
            );
            let fock =
                Array2::from_shape_fn((nao, nao), |(row, col)| released_solve[col * nao + row]);
            let overlap = exact_matrix_channel(&cycle["overlap"][0], nao, "overlap");
            let (energies, coefficients) =
                solve_generalized_eigenvalue_with_solver(&fock, &overlap, ScfEigensolver::Sygvd)
                    .unwrap_or_else(|error| panic!("{owner} {selection} eigensolve: {error}"));
            let expected_energies = exact_f64_values(
                &cycle["value_le_hex"]["orbital_energies"][0],
                "orbital energies",
            );
            for (index, (actual, expected)) in energies.iter().zip(&expected_energies).enumerate() {
                let error = (actual - expected).abs();
                if error > energy_max.0 {
                    energy_max = (error, format!("{owner} {selection} orbital {index}"));
                }
            }

            let expected_occupations =
                exact_f64_values(&cycle["value_le_hex"]["occupations"][0], "occupations");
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
                    occupation_max = (error, format!("{owner} {selection} orbital {index}"));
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
                    density_max = (error, format!("{owner} {selection} element {index}"));
                }
            }

            let projected = model
                .fixed_density_wavefunction_from_density_channels(
                    &structure,
                    &prepared.acp_basis,
                    &prepared.scf_integrals,
                    std::slice::from_ref(&density),
                )
                .unwrap_or_else(|error| panic!("{owner} {selection} density projection: {error}"));
            let expected_qsh = exact_f64_values(&cycle["value_le_hex"]["qsh"][0], "expected qsh");
            let expected_qat = exact_f64_values(&cycle["value_le_hex"]["qat"][0], "expected qat");
            for (index, (actual, expected)) in projected.qsh[0].iter().zip(expected_qsh).enumerate()
            {
                let error = (actual - expected).abs();
                if error > qsh_max.0 {
                    qsh_max = (error, format!("{owner} {selection} shell {index}"));
                }
            }
            for (index, (actual, expected)) in projected.qat[0].iter().zip(expected_qat).enumerate()
            {
                let error = (actual - expected).abs();
                if error > qat_max.0 {
                    qat_max = (error, format!("{owner} {selection} atom {index}"));
                }
            }
        }
    }

    eprintln!(
        "O9.4 six-case maxima: recompose={:.3e} energies={:.3e} occupations={:.3e} density={:.3e} qsh={:.3e} qat={:.3e}",
        fock_recompose_max.0,
        energy_max.0,
        occupation_max.0,
        density_max.0,
        qsh_max.0,
        qat_max.0,
    );
    assert!(
        fock_recompose_max.0 <= 1.0e-12,
        "O8 electronic + frozen classical Fock first failure: {:.16e} at {}",
        fock_recompose_max.0,
        fock_recompose_max.1
    );
    assert!(
        energy_max.0 <= 1.0e-10,
        "transition orbital energies first failure: {:.16e} at {}",
        energy_max.0,
        energy_max.1
    );
    assert!(
        occupation_max.0 <= 1.0e-12,
        "transition occupations first failure: {:.16e} at {}",
        occupation_max.0,
        occupation_max.1
    );
    assert!(
        density_max.0 <= 1.0e-10,
        "transition density first failure: {:.16e} at {}",
        density_max.0,
        density_max.1
    );
    assert!(
        qsh_max.0 <= 1.0e-10,
        "transition qsh first failure: {:.16e} at {}",
        qsh_max.0,
        qsh_max.1
    );
    assert!(
        qat_max.0 <= 1.0e-10,
        "transition qat first failure: {:.16e} at {}",
        qat_max.0,
        qat_max.1
    );
}

#[test]
fn o9_5_six_case_terminal_electronic_trajectories_match() {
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
        let model = GxtbModel::from_gxtb_tables(&structure)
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

fn matrix_from_rows(rows: &[Vec<Real>], n: usize, label: &str) -> Array2<Real> {
    assert_eq!(rows.len(), n, "{label} row count");
    let mut out = Array2::zeros((n, n));
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), n, "{label} column count at row {i}");
        for (j, value) in row.iter().enumerate() {
            out[[i, j]] = *value;
        }
    }
    out
}

fn assert_vec_close(actual: &[Real], expected: &[Real], tolerance: Real, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    let mut max_diff = 0.0;
    let mut max_pos = 0;
    for (idx, (&lhs, &rhs)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (lhs - rhs).abs();
        if diff > max_diff {
            max_diff = diff;
            max_pos = idx;
        }
    }
    assert!(
        max_diff <= tolerance,
        "{label}: max diff {max_diff:.16e} at {max_pos}, actual={:.16e}, expected={:.16e}, tolerance={tolerance:.1e}",
        actual[max_pos],
        expected[max_pos],
    );
}

fn assert_matrix_close(
    actual: &Array2<Real>,
    expected: &Array2<Real>,
    tolerance: Real,
    label: &str,
) {
    assert_eq!(actual.dim(), expected.dim(), "{label} dimensions");
    let mut max_diff = 0.0;
    let mut max_pos = (0, 0);
    for row in 0..actual.nrows() {
        for col in 0..actual.ncols() {
            let diff = (actual[[row, col]] - expected[[row, col]]).abs();
            if diff > max_diff {
                max_diff = diff;
                max_pos = (row, col);
            }
        }
    }
    assert!(
        max_diff <= tolerance,
        "{label}: max diff {max_diff:.16e} at ({}, {}), actual={:.16e}, expected={:.16e}, tolerance={tolerance:.1e}",
        max_pos.0,
        max_pos.1,
        actual[[max_pos.0, max_pos.1]],
        expected[[max_pos.0, max_pos.1]],
    );
}

#[test]
fn gxtb_water_cycle1_fsolve_replays_binary_add_pot_to_h1_boundary() {
    let fx: GxtbFsolveCycleFixture = load_json(&fixture_path("fsolve_cycle1.json"));
    assert_eq!(fx.schema_version, 1);
    assert_eq!(fx.name, "water_symmetric_gxtb_binary_cycle1_fsolve");
    assert_eq!(fx.nao, 6);
    assert_eq!(fx.nat, 3);
    assert_eq!(fx.nsh, 4);
    assert_eq!(fx.nspin, 1);
    assert_eq!(fx.ao2sh.len(), fx.nao);
    assert_eq!(fx.sh2at.len(), fx.nsh);
    assert_eq!(fx.ao2at.len(), fx.nao);

    let h0 = matrix_from_rows(&fx.h0_binary, fx.nao, "h0_binary");
    let overlap = matrix_from_rows(&fx.overlap, fx.nao, "overlap");
    let after_scalar_expected =
        matrix_from_rows(&fx.after_scalar_overlap, fx.nao, "after_scalar_overlap");
    let after_vmp_dipole_expected =
        matrix_from_rows(&fx.after_vmp_dipole, fx.nao, "after_vmp_dipole");
    let after_vmp_quadrupole_expected =
        matrix_from_rows(&fx.after_vmp_quadrupole, fx.nao, "after_vmp_quadrupole");
    let kao = matrix_from_rows(&fx.kao, fx.nao, "kao");
    let fsolve_expected = matrix_from_rows(&fx.fsolve, fx.nao, "fsolve");

    let mut vsh = fx.vsh_before.clone();
    for (ish, &iat) in fx.sh2at.iter().enumerate() {
        vsh[ish] += fx.vat[iat];
    }
    assert_vec_close(
        &vsh,
        &fx.vsh_after,
        1.0e-15,
        "vsh_after = vsh_before + vat[sh2at]",
    );

    let mut vao = vec![0.0; fx.nao];
    for (iao, &ish) in fx.ao2sh.iter().enumerate() {
        vao[iao] = vsh[ish];
    }
    assert_vec_close(&vao, &fx.vao, 1.0e-15, "vao = vsh[ao2sh]");

    let mut after_scalar = h0.clone();
    for mu in 0..fx.nao {
        for nu in 0..fx.nao {
            after_scalar[[mu, nu]] -= 0.5 * overlap[[mu, nu]] * (vao[mu] + vao[nu]);
        }
    }
    assert_matrix_close(
        &after_scalar,
        &after_scalar_expected,
        1.0e-15,
        "binary add_vao_to_h1 scalar-overlap insertion",
    );

    let binary_dipole_delta = &after_vmp_dipole_expected - &after_scalar_expected;
    let after_dipole = &after_scalar + &binary_dipole_delta;
    assert_matrix_close(
        &after_dipole,
        &after_vmp_dipole_expected,
        1.0e-15,
        "binary first add_vmp_to_h1 dipole delta",
    );

    let binary_quadrupole_delta = &after_vmp_quadrupole_expected - &after_vmp_dipole_expected;
    let after_quadrupole = &after_dipole + &binary_quadrupole_delta;
    assert_matrix_close(
        &after_quadrupole,
        &after_vmp_quadrupole_expected,
        1.0e-15,
        "binary second add_vmp_to_h1 quadrupole delta",
    );

    let after_kao = &after_quadrupole + &kao;
    assert_matrix_close(
        &kao,
        &Array2::zeros((fx.nao, fx.nao)),
        0.0,
        "cycle-1 KAO exchange addend is binary-zero",
    );
    assert_matrix_close(
        &after_kao,
        &fsolve_expected,
        1.0e-15,
        "binary get_density entry F^solve",
    );
}

#[test]
fn gxtb_water_cycle1_fsolve_diagonalizes_to_binary_density() {
    let fx: GxtbFsolveCycleFixture = load_json(&fixture_path("fsolve_cycle1.json"));
    let fsolve = matrix_from_rows(&fx.fsolve, fx.nao, "fsolve");
    let overlap = matrix_from_rows(&fx.overlap, fx.nao, "overlap");
    let density_expected = matrix_from_rows(&fx.density, fx.nao, "density");

    let (evals, coeffs) =
        solve_generalized_eigenvalue_with_solver(&fsolve, &overlap, ScfEigensolver::Sygvd)
            .expect("generalized eigensolve");

    assert_vec_close(
        evals.as_slice().unwrap(),
        &fx.orbital_energies,
        1.0e-11,
        "binary orbital energies from F^solve",
    );

    let mut density = Array2::zeros((fx.nao, fx.nao));
    for (imo, occ) in fx.occupations_total.iter().copied().enumerate() {
        if occ == 0.0 {
            continue;
        }
        let col = coeffs.index_axis(Axis(1), imo);
        for mu in 0..fx.nao {
            for nu in 0..fx.nao {
                density[[mu, nu]] += occ * col[mu] * col[nu];
            }
        }
    }

    assert_matrix_close(
        &density,
        &density_expected,
        1.0e-9,
        "binary density reconstructed from F^solve eigenvectors",
    );
}

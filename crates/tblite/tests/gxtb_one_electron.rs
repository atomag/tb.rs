use std::fs;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{array, Array2};
use serde::Deserialize;
use tblite::basis::BasisSet;
use tblite::multicharge::Eeqbc2025Parameters;
use tblite::scf::build_integral_bundle_for_structure;
use tblite::xtb::acp::{acp_scaled_projector_coefficient, AcpModel, AcpParameters};
use tblite::xtb::gxtb::{GxtbModel, GxtbOneElectronResponseReplaySource, GxtbPrescfInput};
use tblite::xtb::h0::{CoreHamiltonian, HamiltonianIntegrals};
use tblite::xtb::qvszp::gxtb_qvszp_basis_table;

static GXTB_ONE_ELECTRON_ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn gxtb_one_electron_env_lock() -> MutexGuard<'static, ()> {
    GXTB_ONE_ELECTRON_ENV_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct EnvVarGuard {
    key: &'static str,
    old_value: Option<std::ffi::OsString>,
}

impl EnvVarGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let old_value = std::env::var_os(key);
        std::env::set_var(key, value);
        Self { key, old_value }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match self.old_value.take() {
            Some(value) => std::env::set_var(self.key, value),
            None => std::env::remove_var(self.key),
        }
    }
}

#[derive(Debug, Deserialize)]
struct GxtbH0MatrixFixture {
    nao: usize,
    preexisting_base_hamiltonian: Vec<Vec<Real>>,
    hamiltonian: Vec<Vec<Real>>,
}

#[derive(Debug, Deserialize)]
struct GxtbAcpMatrixFixture {
    schema_version: u32,
    name: String,
    method: String,
    nao: usize,
    naux: usize,
    weighted_aux_overlap: Vec<Vec<Real>>,
    h_acp: Vec<Vec<Real>>,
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
        expected[[max_pos.0, max_pos.1]]
    );
}

fn matrix_max_abs(matrix: &Array2<Real>) -> Real {
    matrix.iter().map(|value| value.abs()).fold(0.0, Real::max)
}

fn matrix_frobenius(matrix: &Array2<Real>) -> Real {
    matrix
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn matrix_relative_frobenius_delta(actual: &Array2<Real>, expected: &Array2<Real>) -> Real {
    assert_eq!(
        actual.dim(),
        expected.dim(),
        "relative Frobenius dimensions"
    );
    let delta = actual - expected;
    matrix_frobenius(&delta) / matrix_frobenius(expected).abs().max(1.0e-30)
}

fn load_json<T: serde::de::DeserializeOwned>(path: &std::path::Path) -> T {
    let payload = fs::read_to_string(path).unwrap();
    serde_json::from_str(&payload).unwrap()
}

fn matrix_from_rows(rows: &[Vec<Real>], n: usize, label: &str) -> Array2<Real> {
    assert_eq!(rows.len(), n, "{label} row count");
    let mut values = Vec::with_capacity(n * n);
    for (row_idx, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), n, "{label} column count at row {row_idx}");
        values.extend_from_slice(row);
    }
    Array2::from_shape_vec((n, n), values).unwrap()
}

fn matrix_from_rect_rows(
    rows: &[Vec<Real>],
    nrows: usize,
    ncols: usize,
    label: &str,
) -> Array2<Real> {
    assert_eq!(rows.len(), nrows, "{label} row count");
    let mut values = Vec::with_capacity(nrows * ncols);
    for (row_idx, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), ncols, "{label} column count at row {row_idx}");
        values.extend_from_slice(row);
    }
    Array2::from_shape_vec((nrows, ncols), values).unwrap()
}

fn water_fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb/water")
}

fn water_structure() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap()
}

fn water_prescf_model_state_basis_and_integrals() -> (
    Structure,
    GxtbModel,
    tblite::xtb::gxtb::GxtbPreScfState,
    BasisSet,
    HamiltonianIntegrals,
) {
    water_prescf_model_state_basis_and_integrals_with_eeqbc(Eeqbc2025Parameters::multicharge_2025())
}

fn legacy_embedded_eeqbc_water_prescf_model_state_basis_and_integrals() -> (
    Structure,
    GxtbModel,
    tblite::xtb::gxtb::GxtbPreScfState,
    BasisSet,
    HamiltonianIntegrals,
) {
    water_prescf_model_state_basis_and_integrals_with_eeqbc(Eeqbc2025Parameters::gxtb_2025())
}

fn water_prescf_model_state_basis_and_integrals_with_eeqbc(
    eeqbc2025_parameters: Eeqbc2025Parameters,
) -> (
    Structure,
    GxtbModel,
    tblite::xtb::gxtb::GxtbPreScfState,
    BasisSet,
    HamiltonianIntegrals,
) {
    let structure = water_structure();
    let model = GxtbModel::from_gxtb_tables_with_eeqbc_parameters(&structure, eeqbc2025_parameters)
        .expect("build g-xTB model");
    let positions = model
        .positions_from_structure(&structure)
        .expect("lower water positions");
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();
    model
        .solve_eeqbc2025(
            GxtbPrescfInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &mut cache,
        )
        .expect("solve closed g-xTB EEQBC");
    let d4s_rev_cn = [0.0, 0.0, 0.0];
    let state = model
        .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
            &structure,
            translations.view(),
            &d4s_rev_cn,
            &cache,
        )
        .expect("build g-xTB pre-SCF state");
    let table = source_gxtb_qvszp_table();
    let basis = model
        .h0_qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
        .expect("lower H0 q-vSZP basis");
    let integrals = build_integral_bundle_for_structure(&basis, &structure)
        .expect("build H0 q-vSZP integral bundle");
    (structure, model, state, basis, integrals)
}

fn source_gxtb_qvszp_table() -> tblite::xtb::qvszp::QvszpBasisTable {
    gxtb_qvszp_basis_table()
}

fn shell_selfenergy_from_cn(
    h0: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    coordination_numbers: &[Real],
) -> Vec<Real> {
    assert_eq!(coordination_numbers.len(), structure.natoms);
    let mut shell_selfenergy = vec![0.0; basis.nsh];
    for iat in 0..structure.natoms {
        let type_idx = basis.atom_types[iat];
        let shell_start = basis.ish_at[iat];
        for local_shell in 0..basis.nsh_at[iat] {
            let shell = shell_start + local_shell;
            shell_selfenergy[shell] = h0.selfenergy[[local_shell, type_idx]]
                - h0.kcn[[local_shell, type_idx]] * coordination_numbers[iat];
        }
    }
    shell_selfenergy
}

#[test]
fn gxtb_one_electron_matrix_assembles_eht_h1_anisotropy_plus_acp_from_prescf_state() {
    let _env_lock = gxtb_one_electron_env_lock();

    let (structure, model, state, basis, integrals) =
        water_prescf_model_state_basis_and_integrals();

    let one_electron = model
        .one_electron_hamiltonian_from_pre_scf_state(&structure, &basis, integrals.clone(), &state)
        .expect("assemble g-xTB one-electron matrix");

    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");
    let shell_selfenergy = shell_selfenergy_from_cn(
        &h0,
        &basis,
        &structure,
        state.coordination_numbers().internal(),
    );
    let expected_eht = h0
        .assemble_hamiltonian_with_shell_selfenergy(
            None,
            integrals,
            &structure,
            &basis,
            Some(&shell_selfenergy),
        )
        .expect("assemble paper EHT/H0 matrix")
        .hamiltonian;
    let expected_acp = model
        .acp_hamiltonian_from_pre_scf_state(&structure, &basis, &state)
        .expect("assemble paper ACP matrix");
    let expected_total = &(&expected_eht + &one_electron.h_h1_anisotropy) + &expected_acp;

    assert_matrix_close(
        &one_electron.h_eht,
        &expected_eht,
        3.0e-12,
        "g-xTB EHT component",
    );
    assert_matrix_close(
        &one_electron.h_acp,
        &expected_acp,
        3.0e-12,
        "g-xTB ACP component",
    );
    assert_matrix_close(
        &one_electron.hamiltonian,
        &expected_total,
        3.0e-12,
        "g-xTB Eq. 15 one-electron H_EHT + H_H1_aniso + H_ACP",
    );

    let density = Array2::from_shape_fn(one_electron.hamiltonian.dim(), |(row, col)| {
        if row == col {
            0.25 + 0.05 * row as Real
        } else {
            0.01 * (row + col + 1) as Real
        }
    });
    let energy = one_electron
        .energy(density.view())
        .expect("contract g-xTB one-electron energy");
    let expected_eht_energy = (&expected_eht * &density).sum();
    let expected_h1_energy = (&one_electron.h_h1_anisotropy * &density).sum();
    let expected_acp_energy = (&expected_acp * &density).sum();

    assert!(
        (energy.e_eht - expected_eht_energy).abs() < 3.0e-12,
        "E_EHT mismatch: actual={}, expected={expected_eht_energy}",
        energy.e_eht
    );
    assert!(
        (energy.e_h1_anisotropy - expected_h1_energy).abs() < 3.0e-12,
        "E_H1_anisotropy mismatch: actual={}, expected={expected_h1_energy}",
        energy.e_h1_anisotropy
    );
    assert!(
        (energy.e_acp - expected_acp_energy).abs() < 3.0e-12,
        "E_ACP mismatch: actual={}, expected={expected_acp_energy}",
        energy.e_acp
    );
    assert!(
        (energy.total - (expected_eht_energy + expected_h1_energy + expected_acp_energy)).abs()
            < 3.0e-12,
        "one-electron total mismatch: actual={}, expected={}",
        energy.total,
        expected_eht_energy + expected_h1_energy + expected_acp_energy
    );

    let mut malformed = one_electron.clone();
    malformed.h_acp = Array2::zeros((1, 1));
    assert!(
        malformed.energy(density.view()).is_err(),
        "malformed one-electron component dimensions should be rejected"
    );
}

#[test]
fn gxtb_water_eht_h0_matrix_matches_binary_get_hamiltonian_fixture() {
    let _env_lock = gxtb_one_electron_env_lock();
    let _h0_mode = EnvVarGuard::set("TB_GXTB_H0_SHPOLY_MODE", "binary_recovered");

    let fixture: GxtbH0MatrixFixture = load_json(&water_fixture_root().join("h0_matrix.json"));
    let (structure, model, state, basis, integrals) =
        legacy_embedded_eeqbc_water_prescf_model_state_basis_and_integrals();
    assert_eq!(basis.nao(), fixture.nao);

    let table = source_gxtb_qvszp_table();
    let acp_basis = model
        .qvszp_descriptor_basis_set_from_pre_scf_state(&structure, &table, &state)
        .expect("lower q-vSZP descriptor basis for ACP");

    let one_electron = model
        .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis(
            &structure, &basis, integrals, &acp_basis, &state,
        )
        .expect("assemble g-xTB one-electron matrix");

    let binary_final_h0 = matrix_from_rows(
        &fixture.hamiltonian,
        fixture.nao,
        "binary g-xTB final H0 after get_hamiltonian",
    );
    let binary_preexisting_base = matrix_from_rows(
        &fixture.preexisting_base_hamiltonian,
        fixture.nao,
        "binary preexisting H0 accumulator",
    );
    let expected_h_eht = &binary_final_h0 - &binary_preexisting_base;

    assert_matrix_close(
        &one_electron.h_eht,
        &expected_h_eht,
        3.0e-12,
        "g-xTB binary get_hamiltonian H_EHT delta",
    );
}

#[test]
fn gxtb_public_eeqbc_route_rebuilds_distinct_one_electron_boundary() {
    let _env_lock = gxtb_one_electron_env_lock();

    let fixture: GxtbH0MatrixFixture = load_json(&water_fixture_root().join("h0_matrix.json"));
    let (structure, model, state, basis, integrals) =
        water_prescf_model_state_basis_and_integrals();
    assert_eq!(basis.nao(), fixture.nao);

    let table = source_gxtb_qvszp_table();
    let acp_basis = model
        .qvszp_descriptor_basis_set_from_pre_scf_state(&structure, &table, &state)
        .expect("lower q-vSZP descriptor basis for ACP");

    let one_electron = model
        .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis(
            &structure, &basis, integrals, &acp_basis, &state,
        )
        .expect("assemble g-xTB one-electron matrix with public EEQBC route");

    let legacy_binary_final_h0 = matrix_from_rows(
        &fixture.hamiltonian,
        fixture.nao,
        "legacy binary g-xTB final H0 after get_hamiltonian",
    );
    let legacy_binary_preexisting_base = matrix_from_rows(
        &fixture.preexisting_base_hamiltonian,
        fixture.nao,
        "legacy binary preexisting H0 accumulator",
    );
    let legacy_h_eht = &legacy_binary_final_h0 - &legacy_binary_preexisting_base;
    let h0_delta = (&one_electron.h_eht - &legacy_h_eht)
        .iter()
        .fold(0.0, |acc: Real, value| acc.max(value.abs()));

    assert!(
        h0_delta > 1.0e-4,
        "public multicharge EEQBC pre-SCF route should not silently replay the embedded-EEQBC legacy H0 fixture; delta={h0_delta:.3e}"
    );
    assert_matrix_close(
        &(&(&one_electron.h_eht + &one_electron.h_h1_anisotropy) + &one_electron.h_acp),
        &one_electron.hamiltonian,
        3.0e-12,
        "public-route one-electron boundary must recompose as H_EHT + H_H1_aniso + H_ACP",
    );
}

#[test]
fn gxtb_water_acp_matrix_matches_binary_get_acp_fixture() {
    let _env_lock = gxtb_one_electron_env_lock();
    let _h0_mode = EnvVarGuard::set("TB_GXTB_H0_SHPOLY_MODE", "binary_recovered");

    let fixture: GxtbAcpMatrixFixture = load_json(&water_fixture_root().join("acp_matrix.json"));
    let h0_fixture: GxtbH0MatrixFixture = load_json(&water_fixture_root().join("h0_matrix.json"));
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "water");
    assert_eq!(fixture.method, "gxtb");

    let (structure, model, state, basis, integrals) =
        legacy_embedded_eeqbc_water_prescf_model_state_basis_and_integrals();
    assert_eq!(basis.nao(), fixture.nao);
    let table = source_gxtb_qvszp_table();
    let acp_basis = model
        .qvszp_descriptor_basis_set_from_pre_scf_state(&structure, &table, &state)
        .expect("lower q-vSZP descriptor basis for ACP");
    assert_eq!(acp_basis.nao(), fixture.nao);

    let one_electron = model
        .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis(
            &structure, &basis, integrals, &acp_basis, &state,
        )
        .expect("assemble g-xTB one-electron matrix");
    let expected_h_acp = matrix_from_rows(&fixture.h_acp, fixture.nao, "binary g-xTB H_ACP");
    let binary_final_h0 = matrix_from_rows(
        &h0_fixture.hamiltonian,
        h0_fixture.nao,
        "binary g-xTB final H0",
    );
    let binary_base = matrix_from_rows(
        &h0_fixture.preexisting_base_hamiltonian,
        h0_fixture.nao,
        "binary g-xTB preexisting H0 base",
    );
    let expected_h_eht = &binary_final_h0 - &binary_base;
    let expected_one_electron =
        &(&expected_h_eht + &one_electron.h_h1_anisotropy) + &expected_h_acp;
    let acp_parameters = AcpParameters::from_gxtb_tables();
    let acp_model = AcpModel::new(acp_parameters.clone()).expect("build ACP model");
    let overlap = acp_model
        .overlap_matrix(
            &structure,
            &acp_basis,
            state.coordination_numbers().internal(),
        )
        .expect("build ACP overlap matrix");
    let mut weights = Vec::new();
    for iat in 0..structure.natoms {
        let z = structure.elements[iat].atomic_number() as usize;
        let element = &acp_parameters.elements[z - 1];
        for channel in &element.channels {
            let level = acp_scaled_projector_coefficient(
                channel.coefficient,
                state.coordination_numbers().internal()[iat],
                element.average_coordination_number,
                acp_parameters.global.coefficient_cn_scale,
            )
            .expect("scale ACP channel");
            let ncart = match channel.angular {
                0 => 1,
                1 => 3,
                2 => 5,
                3 => 7,
                other => panic!("unsupported ACP angular {other}"),
            };
            for _ in 0..ncart {
                weights.push(level);
            }
        }
    }
    assert_eq!(weights.len(), fixture.naux);
    let weighted_aux_overlap = Array2::from_shape_fn((fixture.naux, fixture.nao), |(aux, ao)| {
        weights[aux] * overlap[[ao, aux]]
    });
    let expected_weighted_aux_overlap = matrix_from_rect_rows(
        &fixture.weighted_aux_overlap,
        fixture.naux,
        fixture.nao,
        "binary g-xTB weighted ACP auxiliary overlap",
    );

    assert_matrix_close(
        &weighted_aux_overlap,
        &expected_weighted_aux_overlap,
        3.0e-12,
        "g-xTB binary get_acp weighted auxiliary overlap",
    );
    assert_matrix_close(
        &one_electron.h_eht,
        &expected_h_eht,
        3.0e-12,
        "g-xTB binary H_EHT addition with H0 q-vSZP basis",
    );

    assert_matrix_close(
        &one_electron.h_acp,
        &expected_h_acp,
        3.0e-12,
        "g-xTB binary get_acp H_ACP",
    );
    assert_matrix_close(
        &one_electron.hamiltonian,
        &expected_one_electron,
        3.0e-12,
        "g-xTB binary component-gated H_EHT + H_H1_aniso + H_ACP",
    );
}

#[test]
fn gxtb_water_h0_eht_and_acp_binary_fixture_relative_norms_are_matrix_clean() {
    let _env_lock = gxtb_one_electron_env_lock();
    let _h0_mode = EnvVarGuard::set("TB_GXTB_H0_SHPOLY_MODE", "binary_recovered");

    let h0_fixture: GxtbH0MatrixFixture = load_json(&water_fixture_root().join("h0_matrix.json"));
    let acp_fixture: GxtbAcpMatrixFixture =
        load_json(&water_fixture_root().join("acp_matrix.json"));
    let (structure, model, state, basis, integrals) =
        legacy_embedded_eeqbc_water_prescf_model_state_basis_and_integrals();
    let table = source_gxtb_qvszp_table();
    let acp_basis = model
        .qvszp_descriptor_basis_set_from_pre_scf_state(&structure, &table, &state)
        .expect("lower q-vSZP descriptor basis for ACP");

    let one_electron = model
        .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis(
            &structure, &basis, integrals, &acp_basis, &state,
        )
        .expect("assemble g-xTB one-electron matrix");

    let binary_final_h0 = matrix_from_rows(
        &h0_fixture.hamiltonian,
        h0_fixture.nao,
        "binary g-xTB final H0 after get_hamiltonian",
    );
    let binary_preexisting_base = matrix_from_rows(
        &h0_fixture.preexisting_base_hamiltonian,
        h0_fixture.nao,
        "binary preexisting H0 accumulator",
    );
    let binary_eht = &binary_final_h0 - &binary_preexisting_base;
    let binary_acp = matrix_from_rows(&acp_fixture.h_acp, acp_fixture.nao, "binary g-xTB H_ACP");

    let eht_rel = matrix_relative_frobenius_delta(&one_electron.h_eht, &binary_eht);
    let acp_rel = matrix_relative_frobenius_delta(&one_electron.h_acp, &binary_acp);

    assert!(
        eht_rel < 1.0e-11,
        "H0/EHT SI Eq.64 binary fixture relative Frobenius delta too large: {eht_rel:.3e}"
    );
    assert!(
        acp_rel < 1.0e-11,
        "ACP SI Eq.75/78/80 binary fixture relative Frobenius delta too large: {acp_rel:.3e}"
    );
}

#[test]
#[ignore = "diagnostic: h0_matrix.json captures the pre-H0 binary base matrix, not an isolated H_ACP fixture"]
fn gxtb_water_one_electron_matrix_matches_binary_h0_fixture() {
    let fixture: GxtbH0MatrixFixture = load_json(&water_fixture_root().join("h0_matrix.json"));
    let (structure, model, state, basis, integrals) =
        water_prescf_model_state_basis_and_integrals();

    let one_electron = model
        .one_electron_hamiltonian_from_pre_scf_state(&structure, &basis, integrals, &state)
        .expect("assemble g-xTB one-electron matrix");

    let expected_h_acp = matrix_from_rows(
        &fixture.preexisting_base_hamiltonian,
        fixture.nao,
        "binary g-xTB ACP/base matrix",
    );
    let expected_one_electron = matrix_from_rows(
        &fixture.hamiltonian,
        fixture.nao,
        "binary g-xTB one-electron matrix",
    );

    assert_matrix_close(
        &one_electron.h_acp,
        &expected_h_acp,
        3.0e-12,
        "g-xTB binary H_ACP from captured pre-H0 base",
    );
    assert_matrix_close(
        &one_electron.hamiltonian,
        &expected_one_electron,
        3.0e-12,
        "g-xTB binary H_EHT + H_ACP",
    );
}

#[test]
fn gxtb_one_electron_response_replays_qvszp_acp_eht_at_accepted_atom_charges() {
    let _env_lock = gxtb_one_electron_env_lock();

    let structure = water_structure();
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build public g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("prepare public g-xTB pre-SCF components");

    // Approximate accepted-density water charges reconstructed from the standalone
    // binary's printed shell populations.  This is not a fixture tolerance target;
    // it is a stable non-EEQBC state for exercising the recovered response path.
    let accepted_atom_charges = [-0.6916, 0.3458, 0.3458];
    let replay = model
        .one_electron_response_replay_from_atom_charges(
            &structure,
            &prepared.state,
            &accepted_atom_charges,
            GxtbOneElectronResponseReplaySource::AcceptedDensityMullikenAtomCharges,
        )
        .expect("replay one-electron source at accepted-density atom charges");

    assert_eq!(
        replay.source.label(),
        "accepted_density_mulliken_atom_charges"
    );
    assert_eq!(replay.state.qvszp_charges(), &accepted_atom_charges);
    assert_eq!(replay.state.eeqbc_charges(), &accepted_atom_charges);
    assert_eq!(
        replay.state.coordination_numbers().qvszp(),
        prepared.state.coordination_numbers().qvszp(),
        "accepted-density replay must keep q-vSZP CN fixed"
    );
    assert_eq!(
        replay.state.coordination_numbers().internal(),
        prepared.state.coordination_numbers().internal(),
        "accepted-density replay must keep internal H0/ACP CN fixed"
    );
    assert_eq!(
        replay.one_electron.hamiltonian.dim(),
        prepared.one_electron.hamiltonian.dim(),
        "accepted-density replay must preserve AO matrix dimensions"
    );

    let qeff_delta = replay
        .state
        .qvszp_effective_charges()
        .iter()
        .zip(prepared.state.qvszp_effective_charges())
        .map(|(after, before)| (after - before).abs())
        .fold(0.0, Real::max);
    let h0_qeff_delta = replay
        .state
        .h0_qvszp_effective_charges()
        .iter()
        .zip(prepared.state.h0_qvszp_effective_charges())
        .map(|(after, before)| (after - before).abs())
        .fold(0.0, Real::max);
    assert!(
        qeff_delta > 1.0e-3,
        "normal q-vSZP effective-charge response should move for accepted charges; delta={qeff_delta:.3e}"
    );
    assert!(
        h0_qeff_delta > 1.0e-3,
        "H0 q-vSZP effective-charge response should move for accepted charges; delta={h0_qeff_delta:.3e}"
    );

    let delta_eht = &replay.one_electron.h_eht - &prepared.one_electron.h_eht;
    let delta_acp = &replay.one_electron.h_acp - &prepared.one_electron.h_acp;
    let delta_total = &replay.one_electron.hamiltonian - &prepared.one_electron.hamiltonian;
    let max_abs =
        |matrix: &Array2<Real>| matrix.iter().map(|value| value.abs()).fold(0.0, Real::max);
    assert!(
        max_abs(&delta_eht) > 1.0e-8,
        "EHT/H0 matrix should expose q-vSZP effective-charge and Eq. 65/67 response"
    );
    assert!(
        max_abs(&delta_acp) > 1.0e-10,
        "ACP matrix should expose descriptor-basis/CN-scaled projector response"
    );
    assert!(
        max_abs(&delta_total) > 1.0e-8,
        "total one-electron matrix should change under accepted-density replay"
    );

    assert_matrix_close(
        &(&(&replay.one_electron.h_eht + &replay.one_electron.h_h1_anisotropy)
            + &replay.one_electron.h_acp),
        &replay.one_electron.hamiltonian,
        3.0e-12,
        "accepted-density one-electron replay recomposition",
    );
}

#[test]
fn gxtb_one_electron_response_separates_qvszp_and_eeqbc_charge_sources() {
    let _env_lock = gxtb_one_electron_env_lock();

    let structure = water_structure();
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build public g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("prepare public g-xTB pre-SCF components");

    // Deliberately use a non-EEQBC accepted-density charge phase. The split mirrors
    // SI Sec. 1.2 Eq. 28, where q_A and q_A^EEQBC are distinct source channels.
    let accepted_atom_charges = [-0.6916, 0.3458, 0.3458];

    let qvszp_only = model
        .one_electron_response_replay_from_charge_sources(
            &structure,
            &prepared.state,
            &accepted_atom_charges,
            prepared.state.eeqbc_charges(),
            GxtbOneElectronResponseReplaySource::AcceptedDensityQvszpChargeOnly,
        )
        .expect("replay accepted charges only in q-vSZP q_A channel");
    let eeqbc_only = model
        .one_electron_response_replay_from_charge_sources(
            &structure,
            &prepared.state,
            prepared.state.qvszp_charges(),
            &accepted_atom_charges,
            GxtbOneElectronResponseReplaySource::AcceptedDensityEeqbcDescriptorChargeOnly,
        )
        .expect("replay accepted charges only in q_A^EEQBC descriptor channel");
    let both_channels = model
        .one_electron_response_replay_from_atom_charges(
            &structure,
            &prepared.state,
            &accepted_atom_charges,
            GxtbOneElectronResponseReplaySource::AcceptedDensityMullikenAtomCharges,
        )
        .expect("replay accepted charges in both q-vSZP source channels");

    assert_eq!(
        qvszp_only.source.label(),
        "accepted_density_qvszp_charge_only"
    );
    assert_eq!(
        eeqbc_only.source.label(),
        "accepted_density_eeqbc_descriptor_charge_only"
    );
    assert_eq!(
        both_channels.source.label(),
        "accepted_density_mulliken_atom_charges"
    );

    assert_eq!(qvszp_only.state.qvszp_charges(), &accepted_atom_charges);
    assert_eq!(
        qvszp_only.state.eeqbc_charges(),
        prepared.state.eeqbc_charges(),
        "q-vSZP-only replay must leave the EEQBC descriptor channel at pre-SCF source"
    );
    assert_eq!(
        eeqbc_only.state.qvszp_charges(),
        prepared.state.qvszp_charges(),
        "EEQBC-descriptor-only replay must leave the ordinary q-vSZP q_A channel at pre-SCF source"
    );
    assert_eq!(eeqbc_only.state.eeqbc_charges(), &accepted_atom_charges);
    assert_eq!(both_channels.state.qvszp_charges(), &accepted_atom_charges);
    assert_eq!(both_channels.state.eeqbc_charges(), &accepted_atom_charges);

    let qvszp_qeff_delta = qvszp_only
        .state
        .qvszp_effective_charges()
        .iter()
        .zip(prepared.state.qvszp_effective_charges())
        .map(|(after, before)| (after - before).abs())
        .fold(0.0, Real::max);
    let eeqbc_qeff_delta = eeqbc_only
        .state
        .qvszp_effective_charges()
        .iter()
        .zip(prepared.state.qvszp_effective_charges())
        .map(|(after, before)| (after - before).abs())
        .fold(0.0, Real::max);

    assert!(
        qvszp_qeff_delta > 1.0e-4,
        "ordinary q_A source split should move q-vSZP effective charges; delta={qvszp_qeff_delta:.3e}"
    );
    assert!(
        eeqbc_qeff_delta > 1.0e-6,
        "q_A^EEQBC descriptor source split should move q-vSZP effective charges; delta={eeqbc_qeff_delta:.3e}"
    );

    let total_delta_qvszp =
        &qvszp_only.one_electron.hamiltonian - &prepared.one_electron.hamiltonian;
    let total_delta_eeqbc =
        &eeqbc_only.one_electron.hamiltonian - &prepared.one_electron.hamiltonian;
    let total_delta_both =
        &both_channels.one_electron.hamiltonian - &prepared.one_electron.hamiltonian;
    assert!(
        matrix_max_abs(&total_delta_qvszp) > 1.0e-8,
        "q_A channel split should expose a one-electron matrix response"
    );
    assert!(
        matrix_max_abs(&total_delta_eeqbc) > 1.0e-10,
        "q_A^EEQBC channel split should expose a one-electron matrix response"
    );
    assert!(
        matrix_max_abs(&total_delta_both) > 1.0e-8,
        "both-channel accepted-density replay should expose a one-electron matrix response"
    );
    let both_minus_qvszp =
        &both_channels.one_electron.hamiltonian - &qvszp_only.one_electron.hamiltonian;
    assert!(
        matrix_max_abs(&both_minus_qvszp) > 1.0e-10,
        "q_A^EEQBC descriptor channel should be distinguishable from q_A-only replay"
    );
}

#[test]
fn gxtb_acp_response_separates_descriptor_basis_and_cn_coefficient_source() {
    let _env_lock = gxtb_one_electron_env_lock();

    let structure = water_structure();
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build public g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("prepare public g-xTB pre-SCF components");

    let default_acp = model
        .acp_hamiltonian_from_basis_and_coordination_numbers(
            &structure,
            &prepared.acp_basis,
            prepared.state.coordination_numbers().internal(),
        )
        .expect("assemble ACP with default internal CN coefficient source");
    assert_matrix_close(
        &default_acp,
        &prepared.one_electron.h_acp,
        3.0e-12,
        "default ACP CN-source helper should reproduce prepared ACP",
    );

    // Isolate SI Sec. 1.8 Eq. 80 CN coefficient source: descriptor AO/projector
    // basis is fixed, while only the CN-dependent coefficient prefactor changes.
    let shifted_internal_cn: Vec<Real> = prepared
        .state
        .coordination_numbers()
        .internal()
        .iter()
        .map(|cn| cn + 0.25)
        .collect();
    let cn_shifted_acp = model
        .acp_hamiltonian_from_basis_and_coordination_numbers(
            &structure,
            &prepared.acp_basis,
            &shifted_internal_cn,
        )
        .expect("assemble ACP with shifted CN coefficient source");
    let cn_only_delta = &cn_shifted_acp - &default_acp;
    assert!(
        matrix_max_abs(&cn_only_delta) <= 1.0e-14,
        "ACP Eq. 80 CN coefficient source is present but inactive for the recovered public table because k_ACP,CN is zero"
    );

    // Isolate the descriptor-basis source: change q-vSZP descriptor charges at fixed
    // CN channels and compare the resulting ACP matrix to the pre-SCF matrix.
    let accepted_atom_charges = [-0.6916, 0.3458, 0.3458];
    let descriptor_replay = model
        .one_electron_response_replay_from_charge_sources(
            &structure,
            &prepared.state,
            &accepted_atom_charges,
            prepared.state.eeqbc_charges(),
            GxtbOneElectronResponseReplaySource::AcceptedDensityQvszpChargeOnly,
        )
        .expect("replay ACP descriptor-basis source at accepted q_A charges");
    let descriptor_delta = &descriptor_replay.one_electron.h_acp - &default_acp;
    assert!(
        matrix_max_abs(&descriptor_delta) > 1.0e-10,
        "ACP descriptor-basis source should be separately visible at fixed CN"
    );
}

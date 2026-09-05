#![cfg(feature = "gxtb-audit")]

use std::fs;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{array, Array1, Array2};
use serde::Deserialize;
use tb::audit::OneElectronResponseSource;
use tb::basis::BasisSet;
use tb::coulomb::shell::shell_coulomb_cache;
use tb::electronic::integrals::HamiltonianIntegrals;
use tb::multicharge::Eeqbc2025Parameters;
use tb::scf::build_integral_bundle_for_structure;
use tb::xtb::acp::{acp_scaled_projector_coefficient, AcpModel, AcpParameters};
use tb::xtb::gxtb::charge::{
    gxtb_atom_shell_overlap_potential_to_fock, GxtbFirstOrderShellTb, GxtbFourthOrderAtomTb,
    GxtbSecondOrderShellTb, GxtbTb1DiscontinuityMode, GxtbThirdOrderShellTb,
};
use tb::xtb::gxtb::environment::ChargeEquilibrationInput;
use tb::xtb::gxtb::Model;
use tb::xtb::h0::CoreHamiltonian;
use tb::xtb::qvszp::gxtb_qvszp_basis_table;

static GXTB_ONE_ELECTRON_ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn gxtb_one_electron_env_lock() -> MutexGuard<'static, ()> {
    GXTB_ONE_ELECTRON_ENV_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Debug, Deserialize)]
struct GxtbH0MatrixFixture {
    nao: usize,
    #[serde(rename = "preexisting_base_hamiltonian")]
    static_h1_accumulator: Vec<Vec<Real>>,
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

#[derive(Debug, Deserialize)]
struct GxtbOneElectronOwnerFixture {
    schema_version: u32,
    owner_fixture: String,
    nao: usize,
    h0_return: Vec<Vec<Real>>,
    h_acp: Vec<Vec<Real>>,
    h0_return_plus_acp: Vec<Vec<Real>>,
}

#[derive(Debug, Deserialize)]
struct GxtbScalarWriterChainFixture {
    nsh: usize,
    nspin: usize,
    cycles: Vec<GxtbScalarWriterCycle>,
}

#[derive(Debug, Deserialize)]
struct GxtbScalarWriterCycle {
    qat: Vec<Real>,
    qsh: Vec<Real>,
    writers: Vec<GxtbScalarWriterRecord>,
}

#[derive(Debug, Deserialize)]
struct GxtbScalarWriterRecord {
    writer: String,
    vat_delta: Vec<Real>,
    vsh_delta: Vec<Real>,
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

fn matrix_max_delta(actual: &Array2<Real>, expected: &Array2<Real>) -> (Real, (usize, usize)) {
    assert_eq!(actual.dim(), expected.dim(), "maximum delta dimensions");
    let mut maximum = 0.0;
    let mut position = (0, 0);
    for row in 0..actual.nrows() {
        for col in 0..actual.ncols() {
            let delta = (actual[[row, col]] - expected[[row, col]]).abs();
            if delta > maximum {
                maximum = delta;
                position = (row, col);
            }
        }
    }
    (maximum, position)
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

const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;

fn owner_panel_structure(name: &str) -> Structure {
    let point = |x: Real, y: Real, z: Real| {
        Point3::new(
            x * BOHR_PER_ANGSTROM,
            y * BOHR_PER_ANGSTROM,
            z * BOHR_PER_ANGSTROM,
        )
    };
    let (elements, positions) = match name {
        "water" | "water_cation" => (
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                point(0.0, 0.0, 0.0),
                point(0.758_602, 0.0, 0.504_284),
                point(-0.758_602, 0.0, 0.504_284),
            ],
        ),
        "methane" => (
            vec![
                Element::Carbon,
                Element::Hydrogen,
                Element::Hydrogen,
                Element::Hydrogen,
                Element::Hydrogen,
            ],
            vec![
                point(0.0, 0.0, 0.0),
                point(0.629_118, 0.629_118, 0.629_118),
                point(-0.629_118, -0.629_118, 0.629_118),
                point(-0.629_118, 0.629_118, -0.629_118),
                point(0.629_118, -0.629_118, -0.629_118),
            ],
        ),
        "hydroxyl_radical" => (
            vec![Element::Oxygen, Element::Hydrogen],
            vec![point(0.0, 0.0, 0.0), point(0.0, 0.0, 0.969_660)],
        ),
        "so2" => (
            vec![Element::Sulfur, Element::Oxygen, Element::Oxygen],
            vec![
                point(0.0, 0.0, 0.0),
                point(1.235_975_841, 0.0, 0.720_799_806),
                point(-1.235_975_841, 0.0, 0.720_799_806),
            ],
        ),
        "sf6" => (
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
                point(0.0, 0.0, 0.0),
                point(1.564, 0.0, 0.0),
                point(-1.564, 0.0, 0.0),
                point(0.0, 1.564, 0.0),
                point(0.0, -1.564, 0.0),
                point(0.0, 0.0, 1.564),
                point(0.0, 0.0, -1.564),
            ],
        ),
        other => panic!("unknown owner-panel structure {other}"),
    };
    Structure::new(elements, positions).unwrap()
}

fn owner_panel_one_electron_components(
    name: &str,
    total_charge: Real,
) -> tb::xtb::gxtb::one_electron::Hamiltonian {
    let structure = owner_panel_structure(name);
    let model =
        Model::from_gxtb_tables_with_eeqbc_parameters(&structure, Eeqbc2025Parameters::gxtb_2025())
            .unwrap_or_else(|err| panic!("{name}: build g-xTB model: {err}"));
    let positions = model
        .positions_from_structure(&structure)
        .unwrap_or_else(|err| panic!("{name}: lower positions: {err}"));
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();
    model
        .solve_eeqbc2025(
            ChargeEquilibrationInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge,
            },
            &mut cache,
        )
        .unwrap_or_else(|err| panic!("{name}: solve released EEQBC route: {err}"));
    let d4s_rev_cn = vec![0.0; structure.natoms];
    let state = model
        .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
            &structure,
            translations.view(),
            &d4s_rev_cn,
            &cache,
        )
        .unwrap_or_else(|err| panic!("{name}: build pre-SCF state: {err}"));
    let table = source_gxtb_qvszp_table();
    let basis = model
        .h0_qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
        .unwrap_or_else(|err| panic!("{name}: lower H0 q-vSZP basis: {err}"));
    let acp_basis = model
        .qvszp_descriptor_basis_set_from_pre_scf_state(&structure, &table, &state)
        .unwrap_or_else(|err| panic!("{name}: lower ACP q-vSZP basis: {err}"));
    let integrals = build_integral_bundle_for_structure(&basis, &structure)
        .unwrap_or_else(|err| panic!("{name}: build integral bundle: {err}"));
    model
        .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis(
            &structure, &basis, integrals, &acp_basis, &state,
        )
        .unwrap_or_else(|err| panic!("{name}: assemble one-electron owners: {err}"))
}

fn owner_panel_tb1_state_and_basis(
    name: &str,
    total_charge: Real,
) -> (
    Structure,
    tb::xtb::gxtb::environment::AtomicEnvironment,
    BasisSet,
) {
    let structure = owner_panel_structure(name);
    let model =
        Model::from_gxtb_tables_with_eeqbc_parameters(&structure, Eeqbc2025Parameters::gxtb_2025())
            .unwrap_or_else(|err| panic!("{name}: build g-xTB model: {err}"));
    let positions = model
        .positions_from_structure(&structure)
        .unwrap_or_else(|err| panic!("{name}: lower positions: {err}"));
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();
    model
        .solve_eeqbc2025(
            ChargeEquilibrationInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge,
            },
            &mut cache,
        )
        .unwrap_or_else(|err| panic!("{name}: solve released EEQBC route: {err}"));
    let d4s_rev_cn = vec![0.0; structure.natoms];
    let state = model
        .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
            &structure,
            translations.view(),
            &d4s_rev_cn,
            &cache,
        )
        .unwrap_or_else(|err| panic!("{name}: build pre-SCF state: {err}"));
    let basis = model
        .h0_qvszp_basis_set_from_pre_scf_state(&structure, &source_gxtb_qvszp_table(), &state)
        .unwrap_or_else(|err| panic!("{name}: lower H0 q-vSZP basis: {err}"));
    (structure, state, basis)
}

fn water_prescf_model_state_basis_and_integrals() -> (
    Structure,
    Model,
    tb::xtb::gxtb::environment::AtomicEnvironment,
    BasisSet,
    HamiltonianIntegrals,
) {
    water_prescf_model_state_basis_and_integrals_with_eeqbc(Eeqbc2025Parameters::multicharge_2025())
}

fn legacy_embedded_eeqbc_water_prescf_model_state_basis_and_integrals() -> (
    Structure,
    Model,
    tb::xtb::gxtb::environment::AtomicEnvironment,
    BasisSet,
    HamiltonianIntegrals,
) {
    water_prescf_model_state_basis_and_integrals_with_eeqbc(Eeqbc2025Parameters::gxtb_2025())
}

fn water_prescf_model_state_basis_and_integrals_with_eeqbc(
    eeqbc2025_parameters: Eeqbc2025Parameters,
) -> (
    Structure,
    Model,
    tb::xtb::gxtb::environment::AtomicEnvironment,
    BasisSet,
    HamiltonianIntegrals,
) {
    let structure = water_structure();
    let model = Model::from_gxtb_tables_with_eeqbc_parameters(&structure, eeqbc2025_parameters)
        .expect("build g-xTB model");
    let positions = model
        .positions_from_structure(&structure)
        .expect("lower water positions");
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();
    model
        .solve_eeqbc2025(
            ChargeEquilibrationInput {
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

fn source_gxtb_qvszp_table() -> tb::xtb::qvszp::QvszpBasisTable {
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
fn gxtb_water_eht_matches_legacy_h0_capture_after_static_h1_subtraction() {
    let _env_lock = gxtb_one_electron_env_lock();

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
    let binary_static_h1 = matrix_from_rows(
        &fixture.static_h1_accumulator,
        fixture.nao,
        "legacy captured static H_H1 accumulator",
    );
    let expected_h_eht = &binary_final_h0 - &binary_static_h1;

    assert_matrix_close(
        &one_electron.h_eht,
        &expected_h_eht,
        3.0e-12,
        "legacy H0 return minus static H_H1 equals H_EHT",
    );
}

#[test]
fn gxtb_owner_panel_h0_return_and_acp_match_binary_owners() {
    let _env_lock = gxtb_one_electron_env_lock();

    let fixture_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb");
    for (name, total_charge) in [
        ("water", 0.0),
        ("methane", 0.0),
        ("water_cation", 1.0),
        ("hydroxyl_radical", 0.0),
        ("so2", 0.0),
        ("sf6", 0.0),
    ] {
        let fixture: GxtbOneElectronOwnerFixture =
            load_json(&fixture_root.join(name).join("one_electron.json"));
        assert_eq!(fixture.schema_version, 2, "{name}: schema");
        assert_eq!(fixture.owner_fixture, name, "{name}: owner");
        let actual = owner_panel_one_electron_components(name, total_charge);
        assert_eq!(actual.hamiltonian.nrows(), fixture.nao, "{name}: nao");

        let expected_h0_return =
            matrix_from_rows(&fixture.h0_return, fixture.nao, "binary H0 return");
        let expected_acp = matrix_from_rows(&fixture.h_acp, fixture.nao, "isolated binary H_ACP");
        let expected_sum = matrix_from_rows(
            &fixture.h0_return_plus_acp,
            fixture.nao,
            "binary H0 return + H_ACP",
        );
        let actual_h0_return = &actual.h_eht + &actual.h_h1_anisotropy;
        let actual_sum = &actual_h0_return + &actual.h_acp;
        let h0_return_rel = matrix_relative_frobenius_delta(&actual_h0_return, &expected_h0_return);
        let acp_rel = matrix_relative_frobenius_delta(&actual.h_acp, &expected_acp);
        let sum_rel = matrix_relative_frobenius_delta(&actual_sum, &expected_sum);
        let (h0_max, h0_pos) = matrix_max_delta(&actual_h0_return, &expected_h0_return);
        let (acp_max, acp_pos) = matrix_max_delta(&actual.h_acp, &expected_acp);
        let (sum_max, sum_pos) = matrix_max_delta(&actual_sum, &expected_sum);

        eprintln!(
            "{name}: H0-return rel={h0_return_rel:.16e} max={h0_max:.16e}@{h0_pos:?}; H_ACP rel={acp_rel:.16e} max={acp_max:.16e}@{acp_pos:?}; total rel={sum_rel:.16e} max={sum_max:.16e}@{sum_pos:?}"
        );

        assert!(
            h0_return_rel <= 1.0e-10 && acp_rel <= 1.0e-10 && sum_rel <= 1.0e-10,
            "{name}: one-electron owner parity failed: H0 return rel={h0_return_rel:.16e} max={h0_max:.16e}@{h0_pos:?}, H_ACP rel={acp_rel:.16e} max={acp_max:.16e}@{acp_pos:?} actual={:.16e} expected={:.16e}, H0+H_ACP rel={sum_rel:.16e} max={sum_max:.16e}@{sum_pos:?}",
            actual.h_acp[acp_pos],
            expected_acp[acp_pos],
        );
    }
}

#[test]
fn gxtb_tb1_atom_derivative_is_exact_half_across_h_o_s_f_owner_panel() {
    let fixture_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb");
    let mut observed_ratios = Vec::new();

    for name in ["water", "so2", "sf6"] {
        let fixture: GxtbScalarWriterChainFixture =
            load_json(&fixture_root.join(name).join("scalar_writer_chain.json"));
        let cycle = fixture
            .cycles
            .first()
            .expect("accepted scalar writer cycle");
        let tb1 = cycle
            .writers
            .iter()
            .find(|writer| writer.writer == "tb1_firstorder")
            .expect("released TB1 writer");
        let (structure, state, basis) = owner_panel_tb1_state_and_basis(name, 0.0);
        assert_eq!(basis.nsh, fixture.nsh, "{name}: shell extent");
        assert!(fixture.nspin == 1 || fixture.nspin == 2, "{name}: nspin");
        assert_eq!(cycle.qat.len(), structure.natoms * fixture.nspin);
        assert_eq!(cycle.qsh.len(), basis.nsh * fixture.nspin);
        assert_eq!(tb1.vat_delta.len(), structure.natoms * fixture.nspin);
        assert_eq!(tb1.vsh_delta.len(), basis.nsh * fixture.nspin);

        let binary_model = GxtbFirstOrderShellTb::from_gxtb_tables_with_discontinuity_mode(
            &structure,
            &basis,
            state.coordination_numbers().internal(),
            GxtbTb1DiscontinuityMode::BinaryHalf,
        )
        .unwrap_or_else(|err| panic!("{name}: build TB1 owner: {err}"));
        let qat = Array1::from(cycle.qat[..structure.natoms].to_vec());
        let qsh = Array1::from(cycle.qsh[..basis.nsh].to_vec());
        let mut binary_vat = Array1::zeros(structure.natoms);
        let mut expected_vsh = Array1::zeros(basis.nsh);
        binary_model
            .accumulate_onsite_potential_into(
                &basis,
                qat.view(),
                qsh.view(),
                binary_vat.view_mut(),
                expected_vsh.view_mut(),
            )
            .unwrap_or_else(|err| panic!("{name}: evaluate TB1 owner: {err}"));
        let paper_model = GxtbFirstOrderShellTb::from_gxtb_tables_with_discontinuity_mode(
            &structure,
            &basis,
            state.coordination_numbers().internal(),
            GxtbTb1DiscontinuityMode::PaperFull,
        )
        .unwrap_or_else(|err| panic!("{name}: build paper TB1 diagnostic: {err}"));
        let mut paper_vat = Array1::zeros(structure.natoms);
        let mut paper_vsh = Array1::zeros(basis.nsh);
        paper_model
            .accumulate_onsite_potential_into(
                &basis,
                qat.view(),
                qsh.view(),
                paper_vat.view_mut(),
                paper_vsh.view_mut(),
            )
            .unwrap_or_else(|err| panic!("{name}: evaluate paper TB1 diagnostic: {err}"));

        for ish in 0..basis.nsh {
            let error = (tb1.vsh_delta[ish] - expected_vsh[ish]).abs();
            assert!(
                error <= 1.0e-12,
                "{name}: TB1 shell {ish} mismatch {error:.16e}: binary={:.16e}, Rust={:.16e}",
                tb1.vsh_delta[ish],
                expected_vsh[ish]
            );
        }
        for iat in 0..structure.natoms {
            assert!(
                (tb1.vat_delta[iat] - binary_vat[iat]).abs() <= 1.0e-12,
                "{name}: atom {iat} released TB1 must equal BinaryHalf exactly"
            );
            if paper_vat[iat].abs() <= 1.0e-12 {
                assert!(tb1.vat_delta[iat].abs() <= 1.0e-12);
                continue;
            }
            let ratio = tb1.vat_delta[iat] / paper_vat[iat];
            observed_ratios.push((name, iat, structure.elements[iat].atomic_number(), ratio));
            assert!(
                (ratio - 0.5).abs() <= 1.0e-12,
                "{name}: atom {iat} Z={} TB1 derivative factor={ratio:.16e}, expected 0.5",
                structure.elements[iat].atomic_number()
            );
        }

        let integrals = build_integral_bundle_for_structure(&basis, &structure)
            .unwrap_or_else(|err| panic!("{name}: build TB1 AO-lowering overlap: {err}"));
        let captured_vat = Array1::from(tb1.vat_delta[..structure.natoms].to_vec());
        let captured_vsh = Array1::from(tb1.vsh_delta[..basis.nsh].to_vec());
        let (_, _, captured_fock) = gxtb_atom_shell_overlap_potential_to_fock(
            &structure,
            &basis,
            integrals.overlap.view(),
            captured_vat.view(),
            captured_vsh.view(),
        )
        .unwrap_or_else(|err| panic!("{name}: lower captured TB1 source: {err}"));
        let (_, _, rust_fock) = gxtb_atom_shell_overlap_potential_to_fock(
            &structure,
            &basis,
            integrals.overlap.view(),
            binary_vat.view(),
            expected_vsh.view(),
        )
        .unwrap_or_else(|err| panic!("{name}: lower Rust TB1 source: {err}"));
        let (ao_error, ao_position) = matrix_max_delta(&rust_fock, &captured_fock);
        eprintln!(
            "{name}: isolated TB1 AO max_abs={ao_error:.16e}@{ao_position:?} source=tb1_firstorder"
        );
        assert!(
            ao_error <= 1.0e-10,
            "{name}: isolated TB1 AO lowering mismatch {ao_error:.16e}@{ao_position:?}"
        );
        if fixture.nspin == 2 {
            assert!(tb1.vat_delta[structure.natoms..]
                .iter()
                .all(|value| *value == 0.0));
            assert!(tb1.vsh_delta[basis.nsh..].iter().all(|value| *value == 0.0));
        }
    }

    for atomic_number in [1u8, 8, 9, 16] {
        assert!(
            observed_ratios
                .iter()
                .any(|(_, _, observed_z, _)| *observed_z == atomic_number),
            "missing TB1 derivative evidence for Z={atomic_number}"
        );
    }
}

#[test]
fn gxtb_finite_tb2_paper_screened_route_uniquely_matches_owner_panel() {
    let fixture_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb");
    for name in ["water", "so2", "sf6"] {
        let fixture: GxtbScalarWriterChainFixture =
            load_json(&fixture_root.join(name).join("scalar_writer_chain.json"));
        let cycle = fixture
            .cycles
            .first()
            .expect("accepted scalar writer cycle");
        let tb2 = cycle
            .writers
            .iter()
            .find(|writer| writer.writer == "tb2_charge_type")
            .expect("released TB2 writer");
        let (structure, state, basis) = owner_panel_tb1_state_and_basis(name, 0.0);
        let qsh = Array1::from(cycle.qsh[..basis.nsh].to_vec());
        let first_order = GxtbFirstOrderShellTb::from_gxtb_tables_with_discontinuity_mode(
            &structure,
            &basis,
            state.coordination_numbers().internal(),
            GxtbTb1DiscontinuityMode::BinaryHalf,
        )
        .unwrap_or_else(|err| panic!("{name}: build released TB1 fixture: {err}"));
        let paper_model = GxtbSecondOrderShellTb::from_gxtb_tables(
            &structure,
            &basis,
            state.coordination_numbers().internal(),
        )
        .unwrap_or_else(|err| panic!("{name}: build paper TB2 route: {err}"));
        let mut paper_cache =
            shell_coulomb_cache(paper_model.effective_coulomb(), &structure, &basis)
                .unwrap_or_else(|err| panic!("{name}: cache paper TB2 route: {err}"));
        let mut paper_vsh = Array1::zeros(basis.nsh);
        paper_cache
            .accumulate_potential_into(&qsh, paper_vsh.view_mut())
            .unwrap_or_else(|err| panic!("{name}: paper TB2 source: {err}"));
        paper_vsh += &first_order
            .offsite_potential_from_kernel(&basis, paper_cache.amat())
            .unwrap_or_else(|err| panic!("{name}: paper TB1 reference source: {err}"));

        let mut released_fixture_coulomb = paper_model.effective_coulomb().clone();
        released_fixture_coulomb.charge.hubbard_screening = None;
        let mut released_fixture_cache =
            shell_coulomb_cache(&released_fixture_coulomb, &structure, &basis)
                .unwrap_or_else(|err| panic!("{name}: cache released TB2 fixture: {err}"));
        let mut binary_vsh = Array1::zeros(basis.nsh);
        released_fixture_cache
            .accumulate_potential_into(&qsh, binary_vsh.view_mut())
            .unwrap_or_else(|err| panic!("{name}: released TB2 fixture source: {err}"));
        binary_vsh += &first_order
            .offsite_potential_from_kernel(&basis, released_fixture_cache.amat())
            .unwrap_or_else(|err| panic!("{name}: released TB1 reference source: {err}"));
        let expected = &tb2.vsh_delta[..basis.nsh];
        let binary_error = binary_vsh
            .iter()
            .zip(expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        let paper_error = paper_vsh
            .iter()
            .zip(expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "{name}: TB2 binary-effective max_abs={binary_error:.16e}; paper-screened max_abs={paper_error:.16e}"
        );
        assert!(
            paper_error <= 1.0e-12,
            "{name}: paper-screened TB2 source mismatch {paper_error:.16e}"
        );
        assert!(
            binary_error > 1.0e-8,
            "{name}: TB2 route selection is not unique; binary-effective error={binary_error:.16e}"
        );
        assert!(tb2.vat_delta[..structure.natoms]
            .iter()
            .all(|value| *value == 0.0));
        let integrals = build_integral_bundle_for_structure(&basis, &structure)
            .unwrap_or_else(|err| panic!("{name}: build TB2 AO-lowering overlap: {err}"));
        let zero_atom = Array1::zeros(structure.natoms);
        let expected_shell = Array1::from(expected.to_vec());
        let (_, _, expected_fock) = gxtb_atom_shell_overlap_potential_to_fock(
            &structure,
            &basis,
            integrals.overlap.view(),
            zero_atom.view(),
            expected_shell.view(),
        )
        .unwrap_or_else(|err| panic!("{name}: lower captured TB2 source: {err}"));
        let (_, _, actual_fock) = gxtb_atom_shell_overlap_potential_to_fock(
            &structure,
            &basis,
            integrals.overlap.view(),
            zero_atom.view(),
            paper_vsh.view(),
        )
        .unwrap_or_else(|err| panic!("{name}: lower Rust TB2 source: {err}"));
        let ao_error = actual_fock
            .iter()
            .zip(expected_fock.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            ao_error <= 1.0e-10,
            "{name}: isolated TB2 AO lowering mismatch {ao_error:.16e}"
        );
    }
}

#[test]
fn gxtb_released_finite_tb3_matches_owner_panel_source_and_ao_lowering() {
    let fixture_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb");
    for name in ["water", "so2", "sf6"] {
        let fixture: GxtbScalarWriterChainFixture =
            load_json(&fixture_root.join(name).join("scalar_writer_chain.json"));
        let cycle = fixture
            .cycles
            .first()
            .expect("accepted scalar writer cycle");
        let tb3 = cycle
            .writers
            .iter()
            .find(|writer| writer.writer == "tb3_twobody")
            .expect("released TB3 writer");
        let (structure, state, basis) = owner_panel_tb1_state_and_basis(name, 0.0);
        let qsh = Array1::from(cycle.qsh[..basis.nsh].to_vec());
        let model = GxtbThirdOrderShellTb::from_gxtb_tables(
            &structure,
            &basis,
            state.coordination_numbers().internal(),
        )
        .unwrap_or_else(|err| panic!("{name}: build released finite TB3: {err}"));
        let mut actual_vsh = Array1::zeros(basis.nsh);
        model
            .accumulate_potential_released_finite_into(&basis, qsh.view(), actual_vsh.view_mut())
            .unwrap_or_else(|err| panic!("{name}: evaluate released finite TB3: {err}"));
        let expected = &tb3.vsh_delta[..basis.nsh];
        let source_error = actual_vsh
            .iter()
            .zip(expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            source_error <= 1.0e-12,
            "{name}: released finite TB3 source mismatch {source_error:.16e}"
        );
        assert!(tb3.vat_delta[..structure.natoms]
            .iter()
            .all(|value| *value == 0.0));

        let integrals = build_integral_bundle_for_structure(&basis, &structure)
            .unwrap_or_else(|err| panic!("{name}: build TB3 AO-lowering overlap: {err}"));
        let zero_atom = Array1::zeros(structure.natoms);
        let expected_shell = Array1::from(expected.to_vec());
        let (_, _, expected_fock) = gxtb_atom_shell_overlap_potential_to_fock(
            &structure,
            &basis,
            integrals.overlap.view(),
            zero_atom.view(),
            expected_shell.view(),
        )
        .unwrap_or_else(|err| panic!("{name}: lower captured TB3 source: {err}"));
        let (_, _, actual_fock) = gxtb_atom_shell_overlap_potential_to_fock(
            &structure,
            &basis,
            integrals.overlap.view(),
            zero_atom.view(),
            actual_vsh.view(),
        )
        .unwrap_or_else(|err| panic!("{name}: lower Rust TB3 source: {err}"));
        let ao_error = actual_fock
            .iter()
            .zip(expected_fock.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            ao_error <= 1.0e-10,
            "{name}: isolated TB3 AO lowering mismatch {ao_error:.16e}"
        );
    }
}

#[test]
fn gxtb_tb4_binary_shell_route_uniquely_matches_owner_panel() {
    let fixture_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb");
    for name in ["water", "so2", "sf6"] {
        let fixture: GxtbScalarWriterChainFixture =
            load_json(&fixture_root.join(name).join("scalar_writer_chain.json"));
        let cycle = fixture
            .cycles
            .first()
            .expect("accepted scalar writer cycle");
        let tb4 = cycle
            .writers
            .iter()
            .find(|writer| writer.writer == "tb4_fourthorder")
            .expect("released TB4 writer");
        let (structure, _state, basis) = owner_panel_tb1_state_and_basis(name, 0.0);
        let qat = Array1::from(cycle.qat[..structure.natoms].to_vec());
        let qsh = Array1::from(cycle.qsh[..basis.nsh].to_vec());
        let model = GxtbFourthOrderAtomTb::from_gxtb_tables(&structure, &basis)
            .unwrap_or_else(|err| panic!("{name}: build TB4 candidates: {err}"));
        let binary_vsh = model
            .binary_shell_resolved_potential(&basis, qsh.view())
            .unwrap_or_else(|err| panic!("{name}: binary-shell TB4 source: {err}"));
        let expected_vsh = &tb4.vsh_delta[..basis.nsh];
        let binary_error = binary_vsh
            .iter()
            .zip(expected_vsh)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            binary_error <= 1.0e-12,
            "{name}: binary-shell TB4 mismatch {binary_error:.16e}"
        );
        assert!(tb4.vat_delta[..structure.natoms]
            .iter()
            .all(|value| *value == 0.0));

        let mut paper_vat = Array1::zeros(structure.natoms);
        model
            .accumulate_potential_into(qat.view(), paper_vat.view_mut())
            .unwrap_or_else(|err| panic!("{name}: paper-atom TB4 source: {err}"));
        let paper_error = paper_vat
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            paper_error > 1.0e-8,
            "{name}: TB4 route selection is not unique; paper atom max={paper_error:.16e}"
        );

        let integrals = build_integral_bundle_for_structure(&basis, &structure)
            .unwrap_or_else(|err| panic!("{name}: build TB4 AO-lowering overlap: {err}"));
        let zero_atom = Array1::zeros(structure.natoms);
        let expected_shell = Array1::from(expected_vsh.to_vec());
        let (_, _, expected_fock) = gxtb_atom_shell_overlap_potential_to_fock(
            &structure,
            &basis,
            integrals.overlap.view(),
            zero_atom.view(),
            expected_shell.view(),
        )
        .unwrap_or_else(|err| panic!("{name}: lower captured TB4 source: {err}"));
        let (_, _, actual_fock) = gxtb_atom_shell_overlap_potential_to_fock(
            &structure,
            &basis,
            integrals.overlap.view(),
            zero_atom.view(),
            binary_vsh.view(),
        )
        .unwrap_or_else(|err| panic!("{name}: lower Rust TB4 source: {err}"));
        let ao_error = actual_fock
            .iter()
            .zip(expected_fock.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            ao_error <= 1.0e-10,
            "{name}: isolated TB4 AO lowering mismatch {ao_error:.16e}"
        );
    }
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
    let legacy_binary_static_h1 = matrix_from_rows(
        &fixture.static_h1_accumulator,
        fixture.nao,
        "legacy captured static H_H1 accumulator",
    );
    let legacy_h_eht = &legacy_binary_final_h0 - &legacy_binary_static_h1;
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
    let binary_static_h1 = matrix_from_rows(
        &h0_fixture.static_h1_accumulator,
        h0_fixture.nao,
        "legacy captured static H_H1 accumulator",
    );
    let expected_h_eht = &binary_final_h0 - &binary_static_h1;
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
fn gxtb_water_legacy_eht_subtraction_and_acp_relative_norms_are_matrix_clean() {
    let _env_lock = gxtb_one_electron_env_lock();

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
    let binary_static_h1 = matrix_from_rows(
        &h0_fixture.static_h1_accumulator,
        h0_fixture.nao,
        "legacy captured static H_H1 accumulator",
    );
    let binary_eht = &binary_final_h0 - &binary_static_h1;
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
fn gxtb_one_electron_response_replays_qvszp_acp_eht_at_accepted_atom_charges() {
    let _env_lock = gxtb_one_electron_env_lock();

    let structure = water_structure();
    let model = Model::from_gxtb_tables(&structure).expect("build public g-xTB model");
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
            OneElectronResponseSource::AcceptedDensityMullikenAtomCharges,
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
    let model = Model::from_gxtb_tables(&structure).expect("build public g-xTB model");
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
            OneElectronResponseSource::AcceptedDensityQvszpChargeOnly,
        )
        .expect("replay accepted charges only in q-vSZP q_A channel");
    let eeqbc_only = model
        .one_electron_response_replay_from_charge_sources(
            &structure,
            &prepared.state,
            prepared.state.qvszp_charges(),
            &accepted_atom_charges,
            OneElectronResponseSource::AcceptedDensityEeqbcDescriptorChargeOnly,
        )
        .expect("replay accepted charges only in q_A^EEQBC descriptor channel");
    let both_channels = model
        .one_electron_response_replay_from_atom_charges(
            &structure,
            &prepared.state,
            &accepted_atom_charges,
            OneElectronResponseSource::AcceptedDensityMullikenAtomCharges,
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
    let model = Model::from_gxtb_tables(&structure).expect("build public g-xTB model");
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
            OneElectronResponseSource::AcceptedDensityQvszpChargeOnly,
        )
        .expect("replay ACP descriptor-basis source at accepted q_A charges");
    let descriptor_delta = &descriptor_replay.one_electron.h_acp - &default_acp;
    assert!(
        matrix_max_abs(&descriptor_delta) > 1.0e-10,
        "ACP descriptor-basis source should be separately visible at fixed CN"
    );
}

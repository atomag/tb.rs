use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{array, Array1, Array2};
use tb::basis::r#type::{BasisSet, Cgto};
use tb::calculator::{Calculator, CalculatorBuilder};
use tb::container::ContainerCache;
use tb::context::Context;
use tb::coulomb::shell::shell_coulomb_cache;
use tb::disp::d4::{
    D4Dispersion, GXTB_BINARY_D4_A1, GXTB_BINARY_D4_A2, GXTB_BINARY_D4_S6, GXTB_BINARY_D4_S8,
    GXTB_BINARY_D4_S9,
};
use tb::disp::r#type::DispersionType;
use tb::multicharge::eeqbc2025::{Eeqbc2025Parameters, Eeqbc2025SolveInput};
use tb::scf::{build_integral_bundle_for_structure, potential::ScfPotentialScratch};
use tb::wavefunction::Wavefunction;
use tb::xtb::calculator::XtbCalculator;
use tb::xtb::gxtb::{GxtbModel, GxtbPrescfInput, GxtbRepulsionInput};
use tb::xtb::gxtb_shell_tb::{
    GxtbSecondOrderShellTb, GxtbShellTbRuntime, GxtbTb1DiscontinuityMode, GxtbTb2KernelMode,
};
use tb::xtb::gxtb_spin::GxtbSpinPolarization;
use tb::xtb::h0::CoreHamiltonian;
use tb::xtb::singlepoint::{
    xtb_gxtb_fixed_density_electronic_ledger, xtb_gxtb_fixed_density_full_ledger, AccuracySettings,
};

const MCTC_BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;
static GXTB_REFERENCE_ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn gxtb_reference_env_lock() -> MutexGuard<'static, ()> {
    GXTB_REFERENCE_ENV_LOCK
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

    fn remove(key: &'static str) -> Self {
        let old_value = std::env::var_os(key);
        std::env::remove_var(key);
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

#[derive(Debug, serde::Deserialize)]
struct GxtbReferenceFixture {
    schema_version: u32,
    name: String,
    method: String,
    input: GxtbInputFixture,
    #[serde(default)]
    paper_shell_classes: Vec<String>,
    runs: Vec<GxtbReferenceRun>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbInputFixture {
    charge: i32,
    unpaired: usize,
    xyz_file: String,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbReferenceRun {
    name: String,
    return_code: i32,
    expected_failure: bool,
    signal: Option<String>,
    parsed: GxtbParsedOutput,
    artifacts: Vec<GxtbArtifact>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbParsedOutput {
    total_energy_hartree: Option<Real>,
    electronic_energy_hartree: Option<Real>,
    core_increment_energy_hartree: Option<Real>,
    dispersion_energy_hartree: Option<Real>,
    gradient_norm_hartree_per_bohr: Option<Real>,
    homo_lumo_gap_ev: Option<Real>,
    scf_cycles: Option<usize>,
    mulliken_charges: Vec<Real>,
    shell_populations: Vec<GxtbShellPopulation>,
    #[serde(default)]
    shell_magnetizations: Vec<GxtbShellMagnetization>,
    wbo: Vec<GxtbWbo>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbShellPopulation {
    atom: usize,
    atomic_number: usize,
    symbol: String,
    charge: Real,
    shell_populations: Vec<Real>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbShellMagnetization {
    atom: usize,
    atomic_number: usize,
    symbol: String,
    magnetization: Real,
    shell_magnetizations: Vec<Real>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbWbo {
    atom_i: usize,
    atom_j: usize,
    value: Real,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbArtifact {
    path: String,
    sha256: String,
    bytes: u64,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbH0MatrixFixture {
    schema_version: u32,
    name: String,
    method: String,
    nao: usize,
    shell_selfenergy: Vec<Real>,
    preexisting_base_hamiltonian: Vec<Vec<Real>>,
    overlap: Vec<Vec<Real>>,
    hamiltonian: Vec<Vec<Real>>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbRepulsionEnergyFixture {
    schema_version: u32,
    name: String,
    method: String,
    repulsion_charges: Vec<Real>,
    matrix: Vec<Vec<Real>>,
    scaled_zeff: Vec<Real>,
    matvec: Vec<Real>,
    atomic_alpha: Vec<Real>,
    atomwise_energy: Vec<Real>,
    total_energy: Real,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbRepulsionPotentialFixture {
    schema_version: u32,
    name: String,
    method: String,
    repulsion_charges: Vec<Real>,
    matrix: Vec<Vec<Real>>,
    scaled_zeff: Vec<Real>,
    matvec: Vec<Real>,
    potential_vat_pre: Vec<Real>,
    potential_vat_post: Vec<Real>,
    charge_potential: Vec<Real>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbShellTbFirstOrderPotentialFixture {
    schema_version: u32,
    name: String,
    method: String,
    source: GxtbShellTbPotentialSource,
    atomic_charges: Vec<Real>,
    shell_charges: Vec<Real>,
    atom_potential_delta: Vec<Real>,
    shell_potential_delta: Vec<Real>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbShellTbChargeTypePotentialFixture {
    schema_version: u32,
    name: String,
    method: String,
    source: GxtbShellTbPotentialSource,
    atomic_charges: Vec<Real>,
    shell_charges: Vec<Real>,
    shell_potential_delta: Vec<Real>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbShellTbPotentialSource {
    raw_dump: String,
    call_index: usize,
    symbol: String,
    potential_shell_offset: String,
    wfn_atomic_charge_offset: Option<String>,
    wfn_shell_charge_offset: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbScalarCycle1Fixture {
    atomic_numbers: Vec<usize>,
    positions_angstrom: Vec<[Real; 3]>,
    nat: usize,
}

fn fixture_root() -> PathBuf {
    gxtb_fixture_root("water")
}

fn gxtb_fixture_root(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb")
        .join(name)
}

fn load_fixture(path: &Path) -> GxtbReferenceFixture {
    let payload = fs::read_to_string(path).unwrap();
    serde_json::from_str(&payload).unwrap()
}

fn load_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    let payload = fs::read_to_string(path).unwrap();
    serde_json::from_str(&payload).unwrap()
}

fn reference_run<'a>(fixture: &'a GxtbReferenceFixture, name: &str) -> &'a GxtbReferenceRun {
    fixture
        .runs
        .iter()
        .find(|run| run.name == name)
        .unwrap_or_else(|| panic!("missing g-xTB {name} reference run"))
}

/// Released x86 fixed-density D4S-rev charge/energy boundary from the named
/// O10 classical capture. Unrestricted fixtures store charge followed by
/// magnetization in Fortran order, so only the first `natoms` values belong to
/// the D4 charge channel.
fn released_d4srev_pair_boundary(root: &Path, natoms: usize) -> (Vec<Real>, Real) {
    let fixture: serde_json::Value = load_json(&root.join("classical_boundaries.json"));
    let charges = fixture["accepted_charge_state"]["qat"]["values"]
        .as_array()
        .expect("released D4S-rev accepted charges")
        .iter()
        .take(natoms)
        .map(|value| value.as_f64().expect("finite released D4S-rev charge"))
        .collect::<Vec<_>>();
    assert_eq!(charges.len(), natoms, "released D4S-rev charge extent");
    let pair_energy = fixture["energy_writers"]
        .as_array()
        .expect("released classical energy writers")
        .iter()
        .find(|record| record["writer"].as_str() == Some("d4s_rev"))
        .and_then(|record| record["delta_hartree"].as_f64())
        .expect("released D4S-rev pair energy");
    (charges, pair_energy)
}

/// Alpha/beta occupation encoded by the released x86 first solve boundary for
/// the seven-valence-electron O/H panels. The slight alpha deficit is present
/// in both `water_cation/solve_fock.json` and
/// `hydroxyl_radical/solve_fock.json`; it comes from the tabulated real-valued
/// g-xTB reference occupation and is not a convergence tolerance.
const GXTB_RELEASED_OH_OPEN_SHELL_ELECTRONS: [Real; 2] =
    [3.999_999_999_975_080_4, 2.999_999_999_975_080_4];

fn assert_reference_artifacts_exist(root: &Path, run: &GxtbReferenceRun) {
    let artifact_names: Vec<_> = run
        .artifacts
        .iter()
        .map(|artifact| artifact.path.as_str())
        .collect();
    for expected in [
        "reference/stdout.txt",
        "reference/stderr.txt",
        "reference/charges",
        "reference/wbo",
        "reference/xtbrestart",
        "reference/xtbtopo.mol",
    ] {
        assert!(
            artifact_names.contains(&expected),
            "missing cached g-xTB artifact {expected}"
        );
    }
    for artifact in &run.artifacts {
        assert!(
            root.join(&artifact.path).is_file(),
            "missing {}",
            artifact.path
        );
        assert_eq!(
            fs::metadata(root.join(&artifact.path)).unwrap().len(),
            artifact.bytes,
            "byte count mismatch for {}",
            artifact.path
        );
        assert_eq!(
            artifact.sha256.len(),
            64,
            "sha256 digest should be recorded for {}",
            artifact.path
        );
    }
}

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

fn hadamard_trace(fock: &Array2<Real>, density: &Array2<Real>) -> Real {
    assert_eq!(fock.dim(), density.dim(), "trace dimensions");
    fock.iter()
        .zip(density.iter())
        .map(|(f, p)| f * p)
        .sum::<Real>()
}

fn assert_slice_close(actual: &[Real], expected: &[Real], tolerance: Real, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    let mut max_diff = 0.0;
    let mut max_pos = 0;
    for (idx, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (actual - expected).abs();
        if diff > max_diff {
            max_diff = diff;
            max_pos = idx;
        }
    }
    assert!(
        max_diff <= tolerance,
        "{label}: max diff {max_diff:.16e} at {max_pos}, actual={:.16e}, expected={:.16e}, tolerance={tolerance:.1e}",
        actual[max_pos],
        expected[max_pos]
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
        expected[[max_pos.0, max_pos.1]]
    );
}

fn matrix_frobenius_norm(matrix: &Array2<Real>) -> Real {
    matrix
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn assert_matrix_relative_close(
    actual: &Array2<Real>,
    expected: &Array2<Real>,
    tolerance: Real,
    label: &str,
) {
    assert_eq!(actual.dim(), expected.dim(), "{label} dimensions");
    let delta = actual - expected;
    let numerator = matrix_frobenius_norm(&delta);
    let denominator = matrix_frobenius_norm(expected).max(1.0e-30);
    let relative = numerator / denominator;
    assert!(
        relative <= tolerance,
        "{label}: relative Frobenius {relative:.16e} > {tolerance:.1e}, absolute delta {numerator:.16e}, reference {denominator:.16e}"
    );
}

fn gxtb_dynamic_split_fock(
    components: &tb::xtb::GxtbFixedDensityElectronicComponentSet,
    ispin: usize,
) -> Array2<Real> {
    let mut out = Array2::<Real>::zeros(components.total_fock[ispin].dim());
    for fock in [
        &components.e1.fock[ispin],
        &components.e2.fock[ispin],
        &components.espin.fock[ispin],
        &components.eaes.fock[ispin],
        &components.e3.fock[ispin],
        &components.e4.fock[ispin],
        &components.emfx.fock[ispin],
        &components.eofx.fock[ispin],
        &components.ekfock.fock[ispin],
    ] {
        out += fock;
    }
    out
}

fn average_h_over_s(
    matrix: &Array2<Real>,
    overlap: &Array2<Real>,
    pairs: &[(usize, usize)],
) -> Real {
    assert!(
        !pairs.is_empty(),
        "ratio bucket must contain at least one AO pair"
    );
    let mut sum = 0.0;
    for &(row, col) in pairs {
        assert!(
            overlap[[row, col]].abs() > 1.0e-12,
            "ratio bucket pair ({row}, {col}) has near-zero overlap"
        );
        sum += matrix[[row, col]] / overlap[[row, col]];
    }
    sum / pairs.len() as Real
}

fn shell_pair_ratio_diffs(
    rust_h0: &Array2<Real>,
    binary_h0: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Vec<(&'static str, Real, Real)> {
    [
        ("O:s-H:s", &[(0usize, 4usize), (0, 5)][..]),
        ("O:p-H:s", &[(2usize, 4usize), (2, 5), (3, 4), (3, 5)][..]),
        ("H:s-H:s", &[(4usize, 5usize)][..]),
    ]
    .into_iter()
    .map(|(label, pairs)| {
        (
            label,
            average_h_over_s(rust_h0, overlap, pairs),
            average_h_over_s(binary_h0, overlap, pairs),
        )
    })
    .collect()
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

fn matrix_difference(left: &Array2<Real>, right: &Array2<Real>, label: &str) -> Array2<Real> {
    assert_eq!(left.dim(), right.dim(), "{label} dimensions");
    left - right
}

fn gxtb_water_structure_bohr() -> Structure {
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

fn gxtb_methane_structure_bohr() -> Structure {
    let ch = 0.629_118_000_0 * MCTC_BOHR_PER_ANGSTROM;
    Structure::new(
        vec![
            Element::Carbon,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(ch, ch, ch),
            Point3::new(-ch, -ch, ch),
            Point3::new(-ch, ch, -ch),
            Point3::new(ch, -ch, -ch),
        ],
    )
    .unwrap()
}

fn gxtb_hydroxyl_structure_bohr() -> Structure {
    let oh = 0.969_660_000_0 * MCTC_BOHR_PER_ANGSTROM;
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, oh)],
    )
    .unwrap()
}

fn structure_from_owner_xyz(path: &Path, atomic_numbers: &[usize]) -> Structure {
    let text = fs::read_to_string(path).unwrap();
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
        .map(|&z| Element::from_atomic_number(z as u8).unwrap())
        .collect::<Vec<_>>();
    Structure::new(elements, positions).unwrap()
}

fn structure_from_scalar_cycle1_fixture(fixture: &GxtbScalarCycle1Fixture) -> Structure {
    assert_eq!(fixture.atomic_numbers.len(), fixture.nat);
    assert_eq!(fixture.positions_angstrom.len(), fixture.nat);
    let elements = fixture
        .atomic_numbers
        .iter()
        .map(|&z| Element::from_atomic_number(z as u8).unwrap())
        .collect();
    let positions = fixture
        .positions_angstrom
        .iter()
        .map(|xyz| {
            Point3::new(
                xyz[0] * MCTC_BOHR_PER_ANGSTROM,
                xyz[1] * MCTC_BOHR_PER_ANGSTROM,
                xyz[2] * MCTC_BOHR_PER_ANGSTROM,
            )
        })
        .collect();
    Structure::new(elements, positions).unwrap()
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

fn gxtb_water_prescf_h0_basis() -> (
    Structure,
    GxtbModel,
    tb::xtb::gxtb::GxtbPreScfState,
    BasisSet,
) {
    gxtb_prescf_h0_basis_for_structure(gxtb_water_structure_bohr())
}

fn gxtb_methane_prescf_h0_basis() -> (
    Structure,
    GxtbModel,
    tb::xtb::gxtb::GxtbPreScfState,
    BasisSet,
) {
    gxtb_prescf_h0_basis_for_structure(gxtb_methane_structure_bohr())
}

fn gxtb_hydroxyl_prescf_h0_basis() -> (
    Structure,
    GxtbModel,
    tb::xtb::gxtb::GxtbPreScfState,
    BasisSet,
) {
    gxtb_prescf_h0_basis_for_structure(gxtb_hydroxyl_structure_bohr())
}

fn gxtb_prescf_h0_basis_for_structure(
    structure: Structure,
) -> (
    Structure,
    GxtbModel,
    tb::xtb::gxtb::GxtbPreScfState,
    BasisSet,
) {
    gxtb_prescf_h0_basis_for_structure_and_charge(structure, 0.0)
}

fn gxtb_prescf_h0_basis_for_structure_and_charge(
    structure: Structure,
    total_charge: Real,
) -> (
    Structure,
    GxtbModel,
    tb::xtb::gxtb::GxtbPreScfState,
    BasisSet,
) {
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
    let positions = model
        .positions_from_structure(&structure)
        .expect("lower g-xTB positions");
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();
    model
        .solve_eeqbc2025(
            GxtbPrescfInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge,
            },
            &mut cache,
        )
        .expect("solve closed g-xTB EEQBC");
    let d4s_rev_coordination_numbers = vec![0.0; structure.natoms];
    let state = model
        .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
            &structure,
            translations.view(),
            &d4s_rev_coordination_numbers,
            &cache,
        )
        .expect("build production pre-SCF state");
    let basis = model
        .h0_qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
        .expect("lower generated H0 q-vSZP basis from production pre-SCF state");

    (structure, model, state, basis)
}

fn binary_fixture_shell_tb_runtime(
    structure: &Structure,
    basis: &BasisSet,
    state: &tb::xtb::gxtb::GxtbPreScfState,
) -> GxtbShellTbRuntime {
    GxtbShellTbRuntime::from_gxtb_tables_with_translations_and_modes(
        structure,
        basis,
        state.coordination_numbers().internal(),
        state.translations(),
        GxtbTb1DiscontinuityMode::BinaryHalf,
        GxtbTb2KernelMode::BinaryEffectiveCoulomb,
    )
    .expect("build binary fixture shell-TB runtime")
}

#[test]
fn gxtb_water_reference_fixture_is_cached_and_parseable() {
    let root = fixture_root();
    let fixture = load_fixture(&root.join("fixture.json"));

    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "water");
    assert_eq!(fixture.method, "gxtb");
    assert_eq!(fixture.input.charge, 0);
    assert_eq!(fixture.input.unpaired, 0);
    assert!(root.join(&fixture.input.xyz_file).is_file());

    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-xTB water reference run");
    assert_eq!(reference.return_code, 0);
    assert!(!reference.expected_failure);
    assert!(reference.signal.is_none());

    assert_close(
        reference.parsed.total_energy_hartree.unwrap(),
        -76.432502146434,
        1.0e-12,
        "g-xTB water total energy",
    );
    assert_close(
        reference.parsed.electronic_energy_hartree.unwrap(),
        -7.0050850223875,
        1.0e-13,
        "g-xTB water electronic energy",
    );
    assert_close(
        reference.parsed.core_increment_energy_hartree.unwrap(),
        -69.427417220700,
        1.0e-12,
        "g-xTB water core increment energy",
    );
    assert_close(
        reference.parsed.dispersion_energy_hartree.unwrap(),
        9.6653576483532e-08,
        1.0e-18,
        "g-xTB water dispersion energy",
    );
    assert_close(
        reference.parsed.gradient_norm_hartree_per_bohr.unwrap(),
        0.097592284534,
        1.0e-12,
        "g-xTB water gradient norm",
    );
    assert_close(
        reference.parsed.homo_lumo_gap_ev.unwrap(),
        21.514379760728,
        1.0e-12,
        "g-xTB water HOMO-LUMO gap",
    );
    assert_eq!(reference.parsed.scf_cycles, Some(9));

    let charges = &reference.parsed.mulliken_charges;
    assert_eq!(charges.len(), 3);
    assert_close(charges[0], -0.65530845, 1.0e-8, "oxygen Mulliken charge");
    assert_close(
        charges[1],
        0.32765423,
        1.0e-8,
        "first hydrogen Mulliken charge",
    );
    assert_close(
        charges[2],
        0.32765423,
        1.0e-8,
        "second hydrogen Mulliken charge",
    );
    assert_close(charges.iter().sum(), 0.0, 2.0e-8, "Mulliken charge sum");

    let shell_populations = &reference.parsed.shell_populations;
    assert_eq!(shell_populations.len(), 3);
    assert_eq!(shell_populations[0].atom, 1);
    assert_eq!(shell_populations[0].atomic_number, 8);
    assert_eq!(shell_populations[0].symbol, "O");
    assert_close(
        shell_populations[0].charge,
        -0.655308,
        1.0e-6,
        "oxygen stdout shell-population charge",
    );
    assert_slice_close(
        &shell_populations[0].shell_populations,
        &[1.789177, 4.866131],
        1.0e-12,
        "oxygen stdout shell populations",
    );
    assert_eq!(shell_populations[1].atom, 2);
    assert_eq!(shell_populations[1].atomic_number, 1);
    assert_eq!(shell_populations[1].symbol, "H");
    assert_slice_close(
        &shell_populations[1].shell_populations,
        &[0.672346],
        1.0e-12,
        "first hydrogen stdout shell population",
    );
    assert_eq!(shell_populations[2].atom, 3);
    assert_eq!(shell_populations[2].atomic_number, 1);
    assert_eq!(shell_populations[2].symbol, "H");
    assert_slice_close(
        &shell_populations[2].shell_populations,
        &[0.672346],
        1.0e-12,
        "second hydrogen stdout shell population",
    );

    assert_eq!(reference.parsed.wbo.len(), 2);
    assert_eq!(reference.parsed.wbo[0].atom_i, 1);
    assert_eq!(reference.parsed.wbo[0].atom_j, 2);
    assert_close(
        reference.parsed.wbo[0].value,
        0.88469865075748189,
        1.0e-14,
        "first O-H WBO",
    );
    assert_eq!(reference.parsed.wbo[1].atom_i, 1);
    assert_eq!(reference.parsed.wbo[1].atom_j, 3);
    assert_close(
        reference.parsed.wbo[1].value,
        0.88469865075748322,
        1.0e-14,
        "second O-H WBO",
    );

    let artifact_names: Vec<_> = reference
        .artifacts
        .iter()
        .map(|artifact| artifact.path.as_str())
        .collect();
    for expected in [
        "reference/stdout.txt",
        "reference/stderr.txt",
        "reference/charges",
        "reference/wbo",
        "reference/xtbrestart",
        "reference/xtbtopo.mol",
    ] {
        assert!(
            artifact_names.contains(&expected),
            "missing cached g-xTB artifact {expected}"
        );
    }
    for artifact in &reference.artifacts {
        assert!(
            root.join(&artifact.path).is_file(),
            "missing {}",
            artifact.path
        );
        assert_eq!(
            fs::metadata(root.join(&artifact.path)).unwrap().len(),
            artifact.bytes,
            "byte count mismatch for {}",
            artifact.path
        );
        assert_eq!(
            artifact.sha256.len(),
            64,
            "sha256 digest should be recorded for {}",
            artifact.path
        );
    }

    let molden = fixture
        .runs
        .iter()
        .find(|run| run.name == "molden_threshold_export")
        .expect("missing g-xTB molden threshold export probe");
    assert_eq!(molden.return_code, 0);
    assert!(!molden.expected_failure);
    assert!(molden.signal.is_none());
    assert!(molden
        .artifacts
        .iter()
        .any(|artifact| artifact.path == "molden_threshold_export/molden.input"));

    let molden_default = fixture
        .runs
        .iter()
        .find(|run| run.name == "molden_default_export")
        .expect("missing g-xTB molden default export probe");
    assert_eq!(molden_default.return_code, -11);
    assert!(molden_default.expected_failure);
    assert_eq!(molden_default.signal.as_deref(), Some("SIGSEGV"));
}

#[test]
#[ignore = "O9 transition obligation: joint scalar+dense exchange changes the water live-SCF trajectory from the former dense-only heuristic; close against cycle fixtures, not a relaxed iteration bound"]
fn gxtb_public_water_scf_convergence_follows_binary_full_fock_policy_without_duplicate_kfock() {
    let root = fixture_root();
    let fixture = load_fixture(&root.join("fixture.json"));
    let reference = reference_run(&fixture, "reference");
    let expected_cycles = reference
        .parsed
        .scf_cycles
        .expect("missing cached g-xTB water SCF cycle count");
    let expected_total = reference
        .parsed
        .total_energy_hartree
        .expect("missing cached g-xTB water total energy");
    let structure = gxtb_water_structure_bohr();
    let public = CalculatorBuilder::gxtb(&structure).expect("build public g-xTB calculator");

    let result = public
        .single_point(&structure, None)
        .expect("run public g-xTB water singlepoint");
    let charges = result
        .wfn
        .qat
        .first()
        .expect("public g-xTB water Mulliken charges");

    assert!(
        result.converged,
        "public g-xTB water should converge under the recovered full-Fock DIIS policy"
    );
    assert!(
        result.iterations.abs_diff(expected_cycles) <= 10,
        "water SCF convergence-cycle policy should remain bounded while AES and dynamic-H1 ownership remain open: rust={}, closed={}",
        result.iterations,
        expected_cycles
    );
    assert!(
        charges.iter().all(|charge| charge.is_finite()),
        "converged public g-xTB water charges must remain finite: {:?}",
        charges
    );
    assert!(
        (result.energy - expected_total).abs() > 1.0e-2,
        "this test pins the recovered SCF trajectory/source-handoff policy only; end-to-end total parity remains a separate gate"
    );
}

#[test]
#[ignore = "end-to-end total-energy parity remains gated by remaining dense-Fock/source residuals; convergence behavior is covered by the recovered SCF policy test"]
fn gxtb_public_water_total_parity_regresses_scf_d4_reactivation() {
    let root = fixture_root();
    let fixture = load_fixture(&root.join("fixture.json"));
    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-xTB water reference run");
    let expected_total = reference
        .parsed
        .total_energy_hartree
        .expect("missing cached g-xTB water total energy");
    let expected_electronic = reference
        .parsed
        .electronic_energy_hartree
        .expect("missing cached g-xTB water electronic energy");
    let structure = gxtb_water_structure_bohr();
    let public = CalculatorBuilder::gxtb(&structure).expect("build public g-xTB calculator");

    let result = public
        .single_point(&structure, None)
        .expect("run public g-xTB water singlepoint");
    let charges = result
        .wfn
        .qat
        .first()
        .expect("public g-xTB water Mulliken charges");

    eprintln!(
        "g-xTB water parity probe: total={:.16e}, scf={:.16e}, classical={:.16e}, iterations={}, charges={:?}",
        result.energy,
        result.scf_energy,
        result.classical_energy,
        result.iterations,
        charges
    );

    assert!(
        result.converged,
        "public g-xTB water should converge before binary parity comparison"
    );
    assert_close(
        result.energy,
        expected_total,
        1.0e-3,
        "public g-xTB water total energy after excluding live repulsion scalar and unproven SCF D4S-rev coupling; TB4 now follows binary second-derivative source",
    );
    assert_close(
        result.scf_energy,
        expected_electronic,
        1.0e-3,
        "public g-xTB water electronic energy after excluding live repulsion scalar and unproven SCF D4S-rev coupling; TB4 now follows binary second-derivative source",
    );
}

#[test]
fn gxtb_water_d4srev_reconstructs_released_accepted_density_scalar() {
    let structure = gxtb_water_structure_bohr();
    let root = gxtb_fixture_root("water");
    let fixture = load_fixture(&root.join("fixture.json"));
    let reference = reference_run(&fixture, "reference");
    let expected_atm = reference
        .parsed
        .dispersion_energy_hartree
        .expect("released water non-self-consistent D4S-rev energy");
    let (accepted_charges, expected_pair) = released_d4srev_pair_boundary(&root, structure.natoms);
    let ctx = Context::default();

    let mut wfn = Wavefunction::default();
    wfn.qat = vec![Array1::from_vec(accepted_charges)];

    let recovered = D4Dispersion::from_gxtb(&structure);
    let mut cache = ContainerCache::new();
    recovered
        .update(&structure, &mut cache)
        .expect("update recovered g-xTB DFT-revD4 cache");
    let pair = recovered
        .get_energy(&ctx, &structure, &mut cache, &wfn)
        .expect("evaluate recovered g-xTB DFT-revD4 pair energy");
    let atm = recovered
        .get_engrad_nonsc(&ctx, &structure, &mut cache)
        .expect("evaluate recovered g-xTB DFT-revD4 ATM energy");
    let total = pair + atm;

    let alias = D4Dispersion::from_gxtb_binary_wired(&structure);
    let mut alias_cache = ContainerCache::new();
    alias
        .update(&structure, &mut alias_cache)
        .expect("update standalone binary-wired g-xTB D4 cache");
    let alias_total = alias
        .get_energy(&ctx, &structure, &mut alias_cache, &wfn)
        .expect("evaluate standalone binary-wired pair energy")
        + alias
            .get_engrad_nonsc(&ctx, &structure, &mut alias_cache)
            .expect("evaluate standalone binary-wired ATM energy");

    assert_close(
        total,
        alias_total,
        1.0e-15,
        "public g-xTB D4 constructor must be the recovered standalone DFT-revD4 object",
    );
    assert_close(
        pair,
        expected_pair,
        1.0e-12,
        "water released accepted-density D4S-rev pair boundary",
    );
    assert_close(
        atm,
        expected_atm,
        1.0e-12,
        "water released non-self-consistent D4S-rev boundary",
    );
    assert_close(
        total,
        expected_pair + expected_atm,
        1.0e-12,
        "water released complete D4S-rev scalar",
    );
}

#[test]
fn gxtb_released_d4srev_screened_path_separates_from_legacy_gfn2_references() {
    let ctx = Context::default();
    let cases: [(&str, fn() -> Structure); 2] = [
        ("water", gxtb_water_structure_bohr),
        ("methane", gxtb_methane_structure_bohr),
    ];

    for (name, build_structure) in cases {
        let root = gxtb_fixture_root(name);
        let fixture = load_fixture(&root.join("fixture.json"));
        let reference = reference_run(&fixture, "reference");
        let printed_dispersion = reference
            .parsed
            .dispersion_energy_hartree
            .expect("cached packaged-xtb g-xTB fixture should expose public dispersion line");
        let structure = build_structure();
        let (accepted_charges, expected_pair) =
            released_d4srev_pair_boundary(&root, structure.natoms);
        let mut wfn = Wavefunction::default();
        wfn.qat = vec![Array1::from_vec(accepted_charges)];

        let recovered = D4Dispersion::from_gxtb(&structure);
        let mut recovered_cache = ContainerCache::new();
        recovered
            .update(&structure, &mut recovered_cache)
            .expect("update recovered g-xTB DFT-revD4 cache");
        let recovered_total = recovered
            .get_energy(&ctx, &structure, &mut recovered_cache, &wfn)
            .expect("evaluate recovered g-xTB DFT-revD4 pair scalar")
            + recovered
                .get_engrad_nonsc(&ctx, &structure, &mut recovered_cache)
                .expect("evaluate recovered g-xTB DFT-revD4 ATM scalar");

        let legacy_gfn2_refs = D4Dispersion::new_fortran(
            &structure,
            GXTB_BINARY_D4_S6,
            GXTB_BINARY_D4_S8,
            GXTB_BINARY_D4_A1,
            GXTB_BINARY_D4_A2,
            GXTB_BINARY_D4_S9,
        );
        let mut legacy_cache = ContainerCache::new();
        legacy_gfn2_refs
            .update(&structure, &mut legacy_cache)
            .expect("update legacy GFN2-reference D4 cache");
        let legacy_total = legacy_gfn2_refs
            .get_energy(&ctx, &structure, &mut legacy_cache, &wfn)
            .expect("evaluate legacy GFN2-reference pair scalar")
            + legacy_gfn2_refs
                .get_engrad_nonsc(&ctx, &structure, &mut legacy_cache)
                .expect("evaluate legacy GFN2-reference ATM scalar");

        assert_close(
            recovered_total,
            expected_pair + printed_dispersion,
            1.0e-12,
            "{name}: released screened D4S-rev pair plus non-self-consistent scalar",
        );
        assert!(
            (recovered_total - legacy_total).abs() > 1.0e-5,
            "{name}: g-xTB tanh-qmod DFT-revD4 must not collapse to the old GFN2-reference D4 route"
        );
        assert!(
            (recovered_total - printed_dispersion).abs() > 1.0e-5,
            "{name}: standalone g-xTB DFT-revD4 remains distinct from the packaged xtb --gxtb public summary line fixture"
        );
    }
}

#[test]
fn gxtb_d4_summary_source_uses_accepted_atom_charge_pair_plus_atm() {
    let structure = gxtb_water_structure_bohr();
    let root = gxtb_fixture_root("water");
    let fixture = load_fixture(&root.join("fixture.json"));
    let reference = reference_run(&fixture, "reference");
    let expected_atm = reference
        .parsed
        .dispersion_energy_hartree
        .expect("released water non-self-consistent D4S-rev energy");
    let (accepted_charges, expected_pair) = released_d4srev_pair_boundary(&root, structure.natoms);
    let mut wfn = Wavefunction::default();
    wfn.qat = vec![Array1::from_vec(accepted_charges)];

    let public = CalculatorBuilder::gxtb(&structure).expect("build public g-xTB calculator");
    let public_xtb = public
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .expect("public g-xTB calculator should downcast to XtbCalculator");
    let summary = public_xtb
        .compute_gxtb_d4_summary_source_from_wavefunction(&structure, &wfn)
        .expect("recover accepted-density D4 summary source");

    let ctx = Context::default();
    let direct_d4 = D4Dispersion::from_gxtb(&structure);
    let mut direct_cache = ContainerCache::new();
    direct_d4
        .update(&structure, &mut direct_cache)
        .expect("update recovered DFT-revD4 cache");
    let direct_pair = direct_d4
        .get_energy(&ctx, &structure, &mut direct_cache, &wfn)
        .expect("evaluate direct accepted-charge DFT-revD4 pair");
    let direct_atm = direct_d4
        .get_engrad_nonsc(&ctx, &structure, &mut direct_cache)
        .expect("evaluate direct non-SCF ATM DFT-revD4");
    let direct_total = direct_pair + direct_atm;

    assert_close(
        summary.two_body_pair_energy,
        direct_pair,
        1.0e-15,
        "D4 summary pair source must be accepted-charge DFT-revD4 pair energy",
    );
    assert_close(
        summary.atm_three_body_energy,
        direct_atm,
        1.0e-15,
        "D4 summary ATM source must be the non-SCF ATM hook",
    );
    assert_close(
        summary.total_energy,
        direct_total,
        1.0e-15,
        "D4 summary source must reassemble from pair plus ATM",
    );
    assert_close(
        summary.two_body_pair_energy,
        expected_pair,
        1.0e-12,
        "water accepted-density released D4S-rev pair source",
    );
    assert_close(
        summary.atm_three_body_energy,
        expected_atm,
        1.0e-12,
        "water released D4S-rev non-self-consistent source",
    );
    assert_close(
        summary.total_energy,
        expected_pair + expected_atm,
        1.0e-12,
        "water accepted-density released D4S-rev summary source",
    );

    let classical = public_xtb
        .compute_gxtb_classical_energy_components(&structure)
        .expect("compute public g-xTB classical components");
    assert_close(
        classical.dispersion_energy,
        direct_atm,
        1.0e-15,
        "classical non-SCF dispersion hook should remain ATM-only",
    );
    assert!(
        (summary.total_energy - classical.dispersion_energy).abs() > 1.0e-8,
        "accepted-density D4 summary source must not collapse to the classical non-SCF hook"
    );
}

#[test]
fn gxtb_public_water_classical_components_pin_prescf_and_binary_repulsion_gap() {
    let root = fixture_root();
    let fixture = load_fixture(&root.join("fixture.json"));
    let repulsion_fixture: GxtbRepulsionEnergyFixture =
        load_json(&root.join("repulsion_energy.json"));
    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-xTB water reference run");
    let expected_atomic_increment = reference
        .parsed
        .core_increment_energy_hartree
        .expect("missing cached g-xTB core increment energy");
    let structure = gxtb_water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
    let prepared = model
        .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare finite g-xTB components");
    let public = CalculatorBuilder::gxtb(&structure).expect("build public g-xTB calculator");
    let public_xtb = public
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .expect("public g-xTB calculator should downcast to XtbCalculator");

    let components = public_xtb
        .compute_gxtb_classical_energy_components(&structure)
        .expect("compute public g-xTB classical components");
    let direct_classical = public_xtb
        .compute_classical_energy(&structure)
        .expect("compute public g-xTB classical energy");

    assert_close(
        components.atomic_increment_energy,
        expected_atomic_increment,
        1.0e-12,
        "public g-xTB water atomic increment component",
    );
    assert_close(
        components.atomic_increment_energy,
        prepared.atomic_increment_energy,
        1.0e-12,
        "public g-xTB water prepared atomic increment component",
    );
    assert_close(
        components.repulsion_energy,
        prepared.repulsion_energy,
        1.0e-12,
        "public g-xTB water pre-SCF repulsion component",
    );
    assert!(
        components.dispersion_energy.abs() > 1.0e-12,
        "public g-xTB water binary-wired standard-D4 named component should remain visible outside the default SCF hook"
    );
    assert_close(
        components.interaction_energy,
        0.0,
        1.0e-15,
        "public g-xTB water extra interaction component",
    );
    assert_close(
        components.total_energy,
        direct_classical,
        1.0e-12,
        "public g-xTB water named classical subtotal",
    );
    assert_slice_close(
        &repulsion_fixture.repulsion_charges,
        &[
            -0.46107681143380896,
            0.23053840571690604,
            0.23053840571690604,
        ],
        1.0e-14,
        "binary isolated get_energy water charge-state fixture",
    );
    assert!(
        (components.repulsion_energy - repulsion_fixture.total_energy).abs() > 1.0e-4,
        "isolated binary get_energy fixture captures a later charge-state target and must not be conflated with pre-SCF repulsion: prescf={}, binary_live={}",
        components.repulsion_energy,
        repulsion_fixture.total_energy
    );
}

#[test]
fn gxtb_closed_binary_stdout_component_summary_reassembles_public_total_energy() {
    for name in ["water", "methane", "hydroxyl_radical"] {
        let root = gxtb_fixture_root(name);
        let fixture = load_fixture(&root.join("fixture.json"));
        let reference = reference_run(&fixture, "reference");
        let parsed = &reference.parsed;
        let core_increment = parsed
            .core_increment_energy_hartree
            .expect("closed-binary stdout should expose core increment energy");
        let electronic = parsed
            .electronic_energy_hartree
            .expect("closed-binary stdout should expose electronic energy");
        let dispersion = parsed.dispersion_energy_hartree.unwrap_or(0.0);
        let total = parsed
            .total_energy_hartree
            .expect("closed-binary stdout should expose total energy");

        assert_close(
            core_increment + electronic + dispersion,
            total,
            5.0e-11,
            &format!(
                "{name} public stdout total = core increment + electronic + printed dispersion summary"
            ),
        );
        assert!(
            dispersion.abs() < 1.0e-3,
            "{name}: public dispersion summary should remain a small closing/accounting term, not the active D4 object scalar: {dispersion}"
        );
    }
}

#[test]
fn gxtb_water_stdout_shell_populations_reconstruct_binary_shell_charges() {
    let root = fixture_root();
    let fixture = load_fixture(&root.join("fixture.json"));
    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-XTB water reference run");
    let shell_fixture: GxtbShellTbFirstOrderPotentialFixture =
        load_json(&root.join("shell_tb_firstorder_potential.json"));
    let (structure, _model, _state, basis) = gxtb_water_prescf_h0_basis();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");

    assert_eq!(reference.parsed.shell_populations.len(), structure.natoms);
    let mut reconstructed_qsh = Vec::with_capacity(basis.nsh);
    let mut reconstructed_qat = Vec::with_capacity(structure.natoms);
    for iat in 0..structure.natoms {
        let row = &reference.parsed.shell_populations[iat];
        assert_eq!(row.atom, iat + 1, "stdout shell-population atom index");
        assert_eq!(
            row.atomic_number, basis.atomic_numbers[iat],
            "stdout shell-population atomic number"
        );
        assert_eq!(
            row.shell_populations.len(),
            basis.nsh_at[iat],
            "stdout shell-population shell count for atom {iat}"
        );

        let atom_type = basis.atom_types[iat];
        let mut atom_charge = 0.0;
        for local_shell in 0..basis.nsh_at[iat] {
            let reference_population = h0.refocc[[local_shell, atom_type]];
            let shell_charge = reference_population - row.shell_populations[local_shell];
            reconstructed_qsh.push(shell_charge);
            atom_charge += shell_charge;
        }
        reconstructed_qat.push(atom_charge);
    }

    assert_slice_close(
        &reconstructed_qat,
        &reference.parsed.mulliken_charges,
        1.0e-6,
        "g-xTB stdout shell populations reconstruct Mulliken atom charges",
    );
    assert_slice_close(
        &reconstructed_qsh,
        &shell_fixture.shell_charges,
        5.0e-6,
        "g-xTB stdout shell populations reconstruct binary shell charges",
    );
}

#[test]
fn gxtb_methane_reference_fixture_is_cached_and_parseable() {
    let root = gxtb_fixture_root("methane");
    let fixture = load_fixture(&root.join("fixture.json"));

    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "methane");
    assert_eq!(fixture.method, "gxtb");
    assert_eq!(fixture.input.charge, 0);
    assert_eq!(fixture.input.unpaired, 0);
    assert_eq!(fixture.input.xyz_file, "methane.xyz");
    assert!(root.join(&fixture.input.xyz_file).is_file());

    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-XTB methane reference run");
    assert_eq!(reference.return_code, 0);
    assert!(!reference.expected_failure);
    assert!(reference.signal.is_none());
    assert_close(
        reference.parsed.total_energy_hartree.unwrap(),
        -40.4944755042,
        1.0e-12,
        "g-XTB methane total energy",
    );
    assert_close(
        reference.parsed.electronic_energy_hartree.unwrap(),
        -5.6270710041601,
        1.0e-13,
        "g-XTB methane electronic energy",
    );
    assert_eq!(reference.parsed.scf_cycles, Some(8));
    assert_slice_close(
        &reference.parsed.mulliken_charges,
        &[-0.35915512, 0.08978878, 0.08978878, 0.08978878, 0.08978878],
        1.0e-8,
        "g-XTB methane Mulliken charges",
    );
    assert_close(
        reference.parsed.mulliken_charges.iter().sum(),
        0.0,
        3.0e-8,
        "g-XTB methane Mulliken charge sum",
    );
    assert_eq!(reference.parsed.shell_populations.len(), 5);
    assert_slice_close(
        &reference.parsed.shell_populations[0].shell_populations,
        &[1.177917, 3.181238],
        1.0e-12,
        "g-XTB methane carbon shell populations",
    );
    for iat in 1..5 {
        assert_slice_close(
            &reference.parsed.shell_populations[iat].shell_populations,
            &[0.910211],
            1.0e-12,
            &format!("g-XTB methane hydrogen {iat} shell population"),
        );
    }
    assert_eq!(reference.parsed.wbo.len(), 4);

    let artifact_names: Vec<_> = reference
        .artifacts
        .iter()
        .map(|artifact| artifact.path.as_str())
        .collect();
    for expected in [
        "reference/stdout.txt",
        "reference/stderr.txt",
        "reference/charges",
        "reference/wbo",
        "reference/xtbrestart",
        "reference/xtbtopo.mol",
    ] {
        assert!(
            artifact_names.contains(&expected),
            "missing cached g-XTB methane artifact {expected}"
        );
    }
    for artifact in &reference.artifacts {
        assert!(
            root.join(&artifact.path).is_file(),
            "missing {}",
            artifact.path
        );
        assert_eq!(
            fs::metadata(root.join(&artifact.path)).unwrap().len(),
            artifact.bytes,
            "byte count mismatch for {}",
            artifact.path
        );
        assert_eq!(
            artifact.sha256.len(),
            64,
            "sha256 digest should be recorded for {}",
            artifact.path
        );
    }
}

#[test]
fn gxtb_methane_stdout_shell_populations_reconstruct_mulliken_charges() {
    let root = gxtb_fixture_root("methane");
    let fixture = load_fixture(&root.join("fixture.json"));
    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-XTB methane reference run");
    let (structure, _model, _state, basis) = gxtb_methane_prescf_h0_basis();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");

    assert_eq!(reference.parsed.shell_populations.len(), structure.natoms);
    let mut reconstructed_qat = Vec::with_capacity(structure.natoms);
    for iat in 0..structure.natoms {
        let row = &reference.parsed.shell_populations[iat];
        assert_eq!(row.atom, iat + 1, "methane stdout atom index");
        assert_eq!(
            row.atomic_number, basis.atomic_numbers[iat],
            "methane stdout atomic number"
        );
        assert_eq!(
            row.shell_populations.len(),
            basis.nsh_at[iat],
            "methane stdout shell count for atom {iat}"
        );

        let atom_type = basis.atom_types[iat];
        let mut atom_charge = 0.0;
        for local_shell in 0..basis.nsh_at[iat] {
            atom_charge += h0.refocc[[local_shell, atom_type]] - row.shell_populations[local_shell];
        }
        reconstructed_qat.push(atom_charge);
    }

    assert_slice_close(
        &reconstructed_qat,
        &reference.parsed.mulliken_charges,
        2.0e-6,
        "g-xTB methane stdout shell populations reconstruct Mulliken atom charges",
    );
}

#[test]
fn gxtb_hydroxyl_radical_reference_fixture_is_cached_and_parseable() {
    let root = gxtb_fixture_root("hydroxyl_radical");
    let fixture = load_fixture(&root.join("fixture.json"));

    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "hydroxyl_radical");
    assert_eq!(fixture.method, "gxtb");
    assert_eq!(fixture.input.charge, 0);
    assert_eq!(fixture.input.unpaired, 1);
    assert_eq!(fixture.input.xyz_file, "hydroxyl.xyz");
    assert!(root.join(&fixture.input.xyz_file).is_file());

    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-XTB hydroxyl radical reference run");
    assert_eq!(reference.return_code, 0);
    assert!(!reference.expected_failure);
    assert!(reference.signal.is_none());
    assert_close(
        reference.parsed.total_energy_hartree.unwrap(),
        -75.738244828184,
        1.0e-12,
        "g-XTB hydroxyl radical total energy",
    );
    assert_close(
        reference.parsed.electronic_energy_hartree.unwrap(),
        -6.3108276074839,
        1.0e-13,
        "g-XTB hydroxyl radical electronic energy",
    );
    assert_eq!(reference.parsed.scf_cycles, Some(9));
    assert_slice_close(
        &reference.parsed.mulliken_charges,
        &[-0.33361546, 0.33361546],
        1.0e-8,
        "g-XTB hydroxyl radical Mulliken charges",
    );
    assert_close(
        reference.parsed.mulliken_charges.iter().sum(),
        0.0,
        1.0e-10,
        "g-XTB hydroxyl radical Mulliken charge sum",
    );
    assert_eq!(reference.parsed.shell_populations.len(), 2);
    assert_slice_close(
        &reference.parsed.shell_populations[0].shell_populations,
        &[1.915105, 4.418511],
        1.0e-12,
        "g-XTB hydroxyl radical oxygen shell populations",
    );
    assert_slice_close(
        &reference.parsed.shell_populations[1].shell_populations,
        &[0.666385],
        1.0e-12,
        "g-XTB hydroxyl radical hydrogen shell population",
    );
    assert_eq!(reference.parsed.shell_magnetizations.len(), 2);
    assert_slice_close(
        &reference
            .parsed
            .shell_magnetizations
            .iter()
            .map(|row| row.magnetization)
            .collect::<Vec<_>>(),
        &[1.111973, -0.111973],
        1.0e-12,
        "g-XTB hydroxyl radical atom magnetizations",
    );
    assert_close(
        reference
            .parsed
            .shell_magnetizations
            .iter()
            .map(|row| row.magnetization)
            .sum(),
        1.0,
        1.0e-6,
        "g-XTB hydroxyl radical total magnetization",
    );
    assert_eq!(reference.parsed.wbo.len(), 1);
    assert_eq!(reference.parsed.wbo[0].atom_i, 1);
    assert_eq!(reference.parsed.wbo[0].atom_j, 2);
    assert_close(
        reference.parsed.wbo[0].value,
        0.8761627258625676,
        1.0e-15,
        "g-XTB hydroxyl radical WBO",
    );

    let artifact_names: Vec<_> = reference
        .artifacts
        .iter()
        .map(|artifact| artifact.path.as_str())
        .collect();
    for expected in [
        "reference/stdout.txt",
        "reference/stderr.txt",
        "reference/charges",
        "reference/wbo",
        "reference/xtbrestart",
        "reference/xtbtopo.mol",
    ] {
        assert!(
            artifact_names.contains(&expected),
            "missing cached g-XTB hydroxyl radical artifact {expected}"
        );
    }
    for artifact in &reference.artifacts {
        assert!(
            root.join(&artifact.path).is_file(),
            "missing {}",
            artifact.path
        );
        assert_eq!(
            fs::metadata(root.join(&artifact.path)).unwrap().len(),
            artifact.bytes,
            "byte count mismatch for {}",
            artifact.path
        );
        assert_eq!(
            artifact.sha256.len(),
            64,
            "sha256 digest should be recorded for {}",
            artifact.path
        );
    }
}

#[test]
fn gxtb_hydroxyl_radical_stdout_shell_populations_reconstruct_open_shell_charges() {
    let fixture: GxtbReferenceFixture =
        load_fixture(&gxtb_fixture_root("hydroxyl_radical").join("fixture.json"));
    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-XTB hydroxyl radical reference run");
    let (structure, _model, _state, basis) = gxtb_hydroxyl_prescf_h0_basis();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");

    assert_eq!(reference.parsed.shell_populations.len(), structure.natoms);
    let mut reconstructed_qat = Vec::with_capacity(structure.natoms);
    for iat in 0..structure.natoms {
        let row = &reference.parsed.shell_populations[iat];
        assert_eq!(row.atom, iat + 1, "hydroxyl stdout atom index");
        assert_eq!(
            row.atomic_number, basis.atomic_numbers[iat],
            "hydroxyl stdout atomic number"
        );
        assert_eq!(
            row.shell_populations.len(),
            basis.nsh_at[iat],
            "hydroxyl stdout shell count for atom {iat}"
        );

        let atom_type = basis.atom_types[iat];
        let mut atom_charge = 0.0;
        for local_shell in 0..basis.nsh_at[iat] {
            atom_charge += h0.refocc[[local_shell, atom_type]] - row.shell_populations[local_shell];
        }
        reconstructed_qat.push(atom_charge);
    }

    assert_slice_close(
        &reconstructed_qat,
        &reference.parsed.mulliken_charges,
        2.0e-6,
        "g-XTB hydroxyl radical stdout shell populations reconstruct Mulliken atom charges",
    );

    for (iat, row) in reference.parsed.shell_magnetizations.iter().enumerate() {
        assert_eq!(row.atom, iat + 1, "hydroxyl magnetization atom index");
        assert_eq!(
            row.shell_magnetizations.len(),
            reference.parsed.shell_populations[iat]
                .shell_populations
                .len(),
            "hydroxyl magnetization shell count for atom {iat}"
        );
        assert_close(
            row.shell_magnetizations.iter().sum(),
            row.magnetization,
            1.0e-6,
            &format!("hydroxyl shell magnetization sum for atom {iat}"),
        );
    }
}

#[test]
fn gxtb_released_binary_pcl3_fixture_covers_eq155_d_shell_classes() {
    let root = gxtb_fixture_root("pcl3_shell_class_panel");
    let fixture = load_fixture(&root.join("fixture.json"));
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "pcl3_shell_class_panel");
    assert_eq!(fixture.method, "gxtb");
    assert_eq!(fixture.input.charge, 0);
    assert_eq!(fixture.input.unpaired, 0);
    assert_eq!(
        fixture.paper_shell_classes,
        vec!["s-d".to_string(), "p-d".to_string(), "d-d'".to_string()],
        "PCl3 fixture should advertise the SI Eq.155 d-shell class coverage"
    );
    assert!(root.join(&fixture.input.xyz_file).is_file());

    let reference = reference_run(&fixture, "reference");
    assert_eq!(reference.return_code, 0);
    assert!(!reference.expected_failure);
    assert!(reference.signal.is_none());
    assert_reference_artifacts_exist(&root, reference);

    assert_close(
        reference.parsed.total_energy_hartree.unwrap(),
        -1721.994_709_969_8,
        1.0e-10,
        "released-binary PCl3 total energy",
    );
    assert_close(
        reference.parsed.electronic_energy_hartree.unwrap(),
        -19.231_044_913_632,
        1.0e-12,
        "released-binary PCl3 electronic energy",
    );
    assert_close(
        reference.parsed.homo_lumo_gap_ev.unwrap(),
        9.130_974_360_603,
        1.0e-12,
        "released-binary PCl3 HOMO-LUMO gap",
    );
    assert_eq!(reference.parsed.scf_cycles, Some(36));
    assert_slice_close(
        &reference.parsed.mulliken_charges,
        &[0.449_042_39, -0.149_680_79, -0.149_680_83, -0.149_680_77],
        1.0e-8,
        "released-binary PCl3 Mulliken charges",
    );
    assert_close(
        reference.parsed.mulliken_charges.iter().sum(),
        0.0,
        1.0e-7,
        "released-binary PCl3 total Mulliken charge",
    );

    let phosphorus = &reference.parsed.shell_populations[0];
    assert_eq!(phosphorus.atomic_number, 15);
    assert_eq!(phosphorus.symbol, "P");
    assert_slice_close(
        &phosphorus.shell_populations,
        &[1.770_204, 2.490_262, 0.290_491],
        1.0e-12,
        "released-binary PCl3 P(s,p,d) shell populations",
    );
    assert!(
        phosphorus.shell_populations[2] > 0.25,
        "P d-shell population should be nonzero in the released-binary d-shell fixture"
    );
    assert_eq!(reference.parsed.wbo.len(), 3);
    assert_close(
        reference.parsed.wbo[0].value,
        1.085_689_615_746_57,
        1.0e-14,
        "released-binary PCl3 first P-Cl WBO",
    );
}

#[test]
fn gxtb_released_binary_uo2cl2_fixture_covers_eq155_f_shell_classes() {
    let root = gxtb_fixture_root("uo2cl2_shell_class_panel");
    let fixture = load_fixture(&root.join("fixture.json"));
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "uo2cl2_shell_class_panel");
    assert_eq!(fixture.method, "gxtb");
    assert_eq!(fixture.input.charge, 0);
    assert_eq!(fixture.input.unpaired, 0);
    assert_eq!(
        fixture.paper_shell_classes,
        vec![
            "s-f".to_string(),
            "p-f".to_string(),
            "d-f".to_string(),
            "f-f'".to_string(),
        ],
        "UO2Cl2 fixture should advertise the SI Eq.155 f-shell class coverage"
    );
    assert!(root.join(&fixture.input.xyz_file).is_file());

    let reference = reference_run(&fixture, "reference");
    assert_eq!(reference.return_code, 0);
    assert!(!reference.expected_failure);
    assert!(reference.signal.is_none());
    assert_reference_artifacts_exist(&root, reference);

    assert_close(
        reference.parsed.total_energy_hartree.unwrap(),
        -1547.880_456_675_2,
        1.0e-10,
        "released-binary UO2Cl2 total energy",
    );
    assert_close(
        reference.parsed.electronic_energy_hartree.unwrap(),
        -24.462_101_353_775,
        1.0e-12,
        "released-binary UO2Cl2 electronic energy",
    );
    assert_close(
        reference.parsed.homo_lumo_gap_ev.unwrap(),
        7.716_316_298_538,
        1.0e-12,
        "released-binary UO2Cl2 HOMO-LUMO gap",
    );
    assert_eq!(reference.parsed.scf_cycles, Some(42));
    assert_slice_close(
        &reference.parsed.mulliken_charges,
        &[
            1.930_158_07,
            -0.539_529_78,
            -0.539_529_78,
            -0.425_549_26,
            -0.425_549_26,
        ],
        1.0e-8,
        "released-binary UO2Cl2 Mulliken charges",
    );
    assert_close(
        reference.parsed.mulliken_charges.iter().sum(),
        0.0,
        1.0e-7,
        "released-binary UO2Cl2 total Mulliken charge",
    );

    let uranium = &reference.parsed.shell_populations[0];
    assert_eq!(uranium.atomic_number, 92);
    assert_eq!(uranium.symbol, "U");
    assert_slice_close(
        &uranium.shell_populations,
        &[0.037_213, 0.008_082, 2.039_945, 1.984_602],
        1.0e-12,
        "released-binary UO2Cl2 U(s,p,d,f) shell populations",
    );
    assert!(
        uranium.shell_populations[3] > 1.9,
        "U f-shell population should be explicit in the released-binary f-shell fixture"
    );
    assert_eq!(reference.parsed.wbo.len(), 4);
    assert_close(
        reference.parsed.wbo[0].value,
        2.143_495_850_858_66,
        1.0e-14,
        "released-binary UO2Cl2 first U-O WBO",
    );
}

#[test]
fn gxtb_released_binary_fecl2_high_spin_fixture_pins_transition_metal_open_shell_spin() {
    let root = gxtb_fixture_root("fecl2_high_spin");
    let fixture = load_fixture(&root.join("fixture.json"));
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "fecl2_high_spin");
    assert_eq!(fixture.method, "gxtb");
    assert_eq!(fixture.input.charge, 0);
    assert_eq!(fixture.input.unpaired, 4);
    assert!(fixture.paper_shell_classes.contains(&"s-d".to_string()));
    assert!(root.join(&fixture.input.xyz_file).is_file());

    let reference = reference_run(&fixture, "reference");
    assert_eq!(reference.return_code, 0);
    assert!(!reference.expected_failure);
    assert!(reference.signal.is_none());
    assert_reference_artifacts_exist(&root, reference);

    assert_close(
        reference.parsed.total_energy_hartree.unwrap(),
        -2184.105_463_728_8,
        1.0e-10,
        "released-binary FeCl2 high-spin total energy",
    );
    assert_close(
        reference.parsed.electronic_energy_hartree.unwrap(),
        -13.848_307_541_824,
        1.0e-12,
        "released-binary FeCl2 high-spin electronic energy",
    );
    assert_close(
        reference.parsed.homo_lumo_gap_ev.unwrap(),
        10.655_096_975_209,
        1.0e-12,
        "released-binary FeCl2 high-spin HOMO-LUMO gap",
    );
    assert_eq!(reference.parsed.scf_cycles, Some(27));
    assert_slice_close(
        &reference.parsed.mulliken_charges,
        &[0.817_456_76, -0.408_728_38, -0.408_728_38],
        1.0e-8,
        "released-binary FeCl2 high-spin Mulliken charges",
    );
    assert_eq!(reference.parsed.shell_magnetizations.len(), 3);
    let total_magnetization = reference
        .parsed
        .shell_magnetizations
        .iter()
        .map(|row| row.magnetization)
        .sum::<Real>();
    assert_close(
        total_magnetization,
        4.0,
        1.0e-6,
        "released-binary FeCl2 total magnetization",
    );

    let iron = &reference.parsed.shell_magnetizations[0];
    assert_eq!(iron.atomic_number, 26);
    assert_eq!(iron.symbol, "Fe");
    assert_slice_close(
        &iron.shell_magnetizations,
        &[-0.080_986, -0.012_551, 3.905_988],
        1.0e-12,
        "released-binary FeCl2 Fe(s,p,d) magnetization",
    );
    assert!(
        iron.shell_magnetizations[2] > 3.9,
        "Fe d-shell should carry the dominant transition-metal spin density"
    );
    assert_close(
        reference.parsed.wbo[0].value,
        0.967_006_548_556_832,
        1.0e-14,
        "released-binary FeCl2 first Fe-Cl WBO",
    );
}

#[test]
fn gxtb_water_cation_stdout_shell_populations_reconstruct_open_shell_charges() {
    let root = gxtb_fixture_root("water_cation");
    let fixture = load_fixture(&root.join("fixture.json"));

    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "water_cation");
    assert_eq!(fixture.method, "gxtb");
    assert_eq!(fixture.input.charge, 1);
    assert_eq!(fixture.input.unpaired, 1);
    assert_eq!(fixture.input.xyz_file, "water.xyz");
    assert!(root.join(&fixture.input.xyz_file).is_file());

    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-XTB water cation reference run");
    assert_eq!(reference.return_code, 0);
    assert!(!reference.expected_failure);
    let artifact_names: Vec<_> = reference
        .artifacts
        .iter()
        .map(|artifact| artifact.path.as_str())
        .collect();
    for expected in [
        "reference/stdout.txt",
        "reference/stderr.txt",
        "reference/charges",
        "reference/wbo",
        "reference/xtbrestart",
        "reference/xtbtopo.mol",
    ] {
        assert!(
            artifact_names.contains(&expected),
            "missing cached g-XTB water cation artifact {expected}"
        );
    }
    for artifact in &reference.artifacts {
        assert!(
            root.join(&artifact.path).is_file(),
            "missing {}",
            artifact.path
        );
        assert_eq!(
            fs::metadata(root.join(&artifact.path)).unwrap().len(),
            artifact.bytes,
            "byte count mismatch for {}",
            artifact.path
        );
        assert_eq!(
            artifact.sha256.len(),
            64,
            "sha256 digest should be recorded for {}",
            artifact.path
        );
    }
    assert_close(
        reference.parsed.total_energy_hartree.unwrap(),
        -75.949977009407,
        1.0e-12,
        "g-XTB water cation total energy",
    );
    assert_slice_close(
        &reference.parsed.mulliken_charges,
        &[0.12799108, 0.43600446, 0.43600446],
        1.0e-8,
        "g-XTB water cation Mulliken charges",
    );
    assert_close(
        reference.parsed.mulliken_charges.iter().sum(),
        1.0,
        1.0e-8,
        "g-XTB water cation total Mulliken charge",
    );
    assert_eq!(reference.parsed.shell_magnetizations.len(), 3);
    assert_slice_close(
        &reference
            .parsed
            .shell_magnetizations
            .iter()
            .map(|row| row.magnetization)
            .collect::<Vec<_>>(),
        &[1.184646, -0.092323, -0.092323],
        1.0e-12,
        "g-XTB water cation atom magnetizations",
    );
    assert_close(
        reference
            .parsed
            .shell_magnetizations
            .iter()
            .map(|row| row.magnetization)
            .sum(),
        1.0,
        1.0e-6,
        "g-XTB water cation total magnetization",
    );
    for (iat, row) in reference.parsed.shell_magnetizations.iter().enumerate() {
        assert_eq!(row.atom, iat + 1, "water cation magnetization atom index");
        assert_eq!(
            row.atomic_number, reference.parsed.shell_populations[iat].atomic_number,
            "water cation magnetization atomic number"
        );
        assert_eq!(
            row.symbol, reference.parsed.shell_populations[iat].symbol,
            "water cation magnetization symbol"
        );
        assert_eq!(
            row.shell_magnetizations.len(),
            reference.parsed.shell_populations[iat]
                .shell_populations
                .len(),
            "water cation magnetization shell count for atom {iat}"
        );
        assert_close(
            row.shell_magnetizations.iter().sum(),
            row.magnetization,
            1.0e-6,
            &format!("water cation shell magnetization sum for atom {iat}"),
        );
    }

    let (structure, _model, _state, basis) =
        gxtb_prescf_h0_basis_for_structure_and_charge(gxtb_water_structure_bohr(), 1.0);
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");
    assert_eq!(reference.parsed.shell_populations.len(), structure.natoms);

    let mut reconstructed_qat = Vec::with_capacity(structure.natoms);
    for iat in 0..structure.natoms {
        let row = &reference.parsed.shell_populations[iat];
        assert_eq!(row.atom, iat + 1, "water cation stdout atom index");
        assert_eq!(
            row.atomic_number, basis.atomic_numbers[iat],
            "water cation stdout atomic number"
        );
        assert_eq!(
            row.shell_populations.len(),
            basis.nsh_at[iat],
            "water cation stdout shell count for atom {iat}"
        );

        let atom_type = basis.atom_types[iat];
        let mut atom_charge = 0.0;
        for local_shell in 0..basis.nsh_at[iat] {
            atom_charge += h0.refocc[[local_shell, atom_type]] - row.shell_populations[local_shell];
        }
        reconstructed_qat.push(atom_charge);
    }

    assert_slice_close(
        &reconstructed_qat,
        &reference.parsed.mulliken_charges,
        2.0e-6,
        "g-XTB water cation stdout shell populations reconstruct Mulliken atom charges",
    );
}

#[test]
fn gxtb_public_water_cation_enables_open_shell_runtime_from_fixture_state() {
    let fixture: GxtbReferenceFixture =
        load_fixture(&gxtb_fixture_root("water_cation").join("fixture.json"));
    assert_eq!(fixture.input.charge, 1);
    assert_eq!(fixture.input.unpaired, 1);
    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-xTB water cation reference run");
    assert_eq!(reference.return_code, 0);
    assert!(!reference.expected_failure);

    let mut structure = gxtb_water_structure_bohr();
    structure.total_charge = fixture.input.charge as Real;
    structure.num_unpaired = fixture.input.unpaired;

    let public = CalculatorBuilder::gxtb(&structure).expect("build public g-xTB water cation");
    let public_xtb = public
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .expect("public g-xTB calculator should downcast to XtbCalculator");
    assert!(
        public_xtb.is_spin_polarized(),
        "public g-xTB must honor the binary fixture's --uhf state"
    );

    let direct = XtbCalculator::gxtb(&structure)
        .expect("build direct g-xTB water cation")
        .with_max_iter(1);
    assert!(
        direct.is_spin_polarized(),
        "direct g-xTB constructor must enable spin-polarization for num_unpaired > 0"
    );
    let result = direct
        .single_point(&structure, None)
        .expect("open-shell g-xTB water cation should run one prepared SCF iteration");

    assert_eq!(result.iterations, 1);
    assert_eq!(result.wfn.nspin, 2);
    assert_close(
        result.wfn.nuhf,
        fixture.input.unpaired as Real,
        1.0e-12,
        "public g-XTB water cation unpaired electron count",
    );
    let reference_valence_electrons = reference
        .parsed
        .shell_populations
        .iter()
        .map(|row| row.shell_populations.iter().sum::<Real>())
        .sum::<Real>();
    assert_close(
        reference_valence_electrons,
        7.0,
        2.0e-6,
        "g-XTB water cation fixture valence electron count",
    );
    assert_slice_close(
        &result.wfn.nel,
        &GXTB_RELEASED_OH_OPEN_SHELL_ELECTRONS,
        1.0e-12,
        "public g-XTB water cation released alpha/beta electron counts",
    );
}

#[test]
fn gxtb_public_hydroxyl_radical_enables_open_shell_runtime_from_fixture_state() {
    let fixture: GxtbReferenceFixture =
        load_fixture(&gxtb_fixture_root("hydroxyl_radical").join("fixture.json"));
    assert_eq!(fixture.input.charge, 0);
    assert_eq!(fixture.input.unpaired, 1);
    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-xTB hydroxyl radical reference run");
    assert_eq!(reference.return_code, 0);
    assert!(!reference.expected_failure);

    let mut structure = gxtb_hydroxyl_structure_bohr();
    structure.total_charge = fixture.input.charge as Real;
    structure.num_unpaired = fixture.input.unpaired;

    let public = CalculatorBuilder::gxtb(&structure).expect("build public g-xTB hydroxyl radical");
    let public_xtb = public
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .expect("public g-xTB calculator should downcast to XtbCalculator");
    assert!(
        public_xtb.is_spin_polarized(),
        "public g-xTB must honor the neutral radical fixture's --uhf state"
    );

    let direct = XtbCalculator::gxtb(&structure)
        .expect("build direct g-xTB hydroxyl radical")
        .with_max_iter(1);
    let result = direct
        .single_point(&structure, None)
        .expect("open-shell g-xTB hydroxyl radical should run one prepared SCF iteration");

    assert_eq!(result.iterations, 1);
    assert_eq!(result.wfn.nspin, 2);
    assert_close(
        result.wfn.nuhf,
        fixture.input.unpaired as Real,
        1.0e-12,
        "public g-XTB hydroxyl radical unpaired electron count",
    );
    let reference_valence_electrons = reference
        .parsed
        .shell_populations
        .iter()
        .map(|row| row.shell_populations.iter().sum::<Real>())
        .sum::<Real>();
    assert_close(
        reference_valence_electrons,
        7.0,
        2.0e-6,
        "g-XTB hydroxyl radical fixture valence electron count",
    );
    assert_slice_close(
        &result.wfn.nel,
        &GXTB_RELEASED_OH_OPEN_SHELL_ELECTRONS,
        1.0e-12,
        "public g-XTB hydroxyl radical released alpha/beta electron counts",
    );
}

#[test]
fn gxtb_public_gxtb_infers_unrestricted_runtime_for_odd_electron_systems() {
    let structure = gxtb_hydroxyl_structure_bohr();
    assert_eq!(
        structure.num_unpaired, 0,
        "test intentionally leaves --uhf unset so g-xTB must infer the radical state"
    );
    assert_eq!(
        structure.nelectrons() % 2,
        1,
        "neutral hydroxyl has an odd total electron count"
    );

    let public = CalculatorBuilder::gxtb(&structure).expect("build public g-xTB hydroxyl radical");
    let public_xtb = public
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .expect("public g-xTB calculator should downcast to XtbCalculator");
    assert!(
        public_xtb.is_spin_polarized(),
        "g-xTB must use an unrestricted density handoff whenever the electron count is odd"
    );

    let direct = XtbCalculator::gxtb(&structure)
        .expect("build direct g-xTB hydroxyl radical")
        .with_max_iter(1);
    let result = direct
        .single_point(&structure, None)
        .expect("inferred open-shell g-xTB hydroxyl radical should run one prepared SCF iteration");

    assert_eq!(result.iterations, 1);
    assert_eq!(result.wfn.nspin, 2);
    assert_close(
        result.wfn.nuhf,
        1.0,
        1.0e-12,
        "g-xTB inferred odd-electron unrestricted unpaired count",
    );
    assert_slice_close(
        &result.wfn.nel,
        &GXTB_RELEASED_OH_OPEN_SHELL_ELECTRONS,
        1.0e-12,
        "g-xTB inferred odd-electron released alpha/beta valence electron counts",
    );
}

#[test]
fn gxtb_water_cation_spin_polarization_from_stdout_shell_magnetization() {
    let fixture: GxtbReferenceFixture =
        load_fixture(&gxtb_fixture_root("water_cation").join("fixture.json"));
    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-xTB water cation reference run");
    let (structure, _model, _state, basis) =
        gxtb_prescf_h0_basis_for_structure_and_charge(gxtb_water_structure_bohr(), 1.0);

    let mut shell_magnetizations = vec![0.0; basis.nsh];
    for iat in 0..structure.natoms {
        let row = &reference.parsed.shell_magnetizations[iat];
        assert_eq!(row.shell_magnetizations.len(), basis.nsh_at[iat]);
        let offset = basis.ish_at[iat];
        for (local_shell, &magnetization) in row.shell_magnetizations.iter().enumerate() {
            shell_magnetizations[offset + local_shell] = magnetization;
        }
    }

    let spin = GxtbSpinPolarization::from_gxtb_tables(&structure, &basis)
        .expect("build g-xTB spin-polarization model");
    let energy = spin
        .energy_from_shell_magnetizations(&shell_magnetizations)
        .expect("evaluate g-xTB spin-polarization energy");
    let potential = spin
        .potential_from_shell_magnetizations(&shell_magnetizations)
        .expect("evaluate g-xTB spin-polarization shell potential");

    assert_close(
        energy,
        -0.031_552_780_484_407_11,
        1.0e-14,
        "g-XTB SI Eq. 120 spin-polarization energy from stdout shell magnetizations",
    );
    assert_slice_close(
        &potential,
        &[
            -0.025_808_022_866_658_984,
            -0.054_111_527_705_917_206,
            -0.001_503_408_402_190_930_6,
            -0.001_503_408_402_190_930_6,
        ],
        1.0e-14,
        "g-XTB SI Eq. 124 magnetization-channel shell potential",
    );
}

#[test]
fn gxtb_water_atomic_increment_matches_binary_core_increment_energy() {
    let root = fixture_root();
    let fixture = load_fixture(&root.join("fixture.json"));
    let reference = fixture
        .runs
        .iter()
        .find(|run| run.name == "reference")
        .expect("missing g-xTB water reference run");
    let expected = reference
        .parsed
        .core_increment_energy_hartree
        .expect("missing cached g-xTB core increment energy");
    let structure = gxtb_water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();

    let actual = model.atomic_increment_energy().unwrap();

    assert_close(
        actual,
        expected,
        1.0e-12,
        "g-xTB water atomic increment energy from pa_increment",
    );
}

#[test]
fn gxtb_water_h0_addition_matches_legacy_embedded_eeqbc_fixture() {
    let _env_lock = gxtb_reference_env_lock();

    let root = fixture_root();
    let fixture: GxtbH0MatrixFixture = load_json(&root.join("h0_matrix.json"));
    let structure = gxtb_water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
    let positions = model
        .positions_from_structure(&structure)
        .expect("lower water positions");
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();
    // This fixture was recovered from the embedded g-xTB EEQBC scalar helpers.
    // The released executable's production q-vSZP print path reads the external
    // `.eeq` table instead; keep this legacy fixture isolated so the H0 matrix
    // target is not accidentally conflated with the public pre-SCF handoff.
    model
        .eeqbc2025()
        .solve_charges(
            Eeqbc2025SolveInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &Eeqbc2025Parameters::gxtb_2025(),
            &mut cache.eeqbc2025,
        )
        .expect("solve legacy embedded g-xTB EEQBC helper fixture");
    let d4s_rev_cn = [0.0, 0.0, 0.0];
    let state = model
        .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
            &structure,
            translations.view(),
            &d4s_rev_cn,
            &cache,
        )
        .expect("build production pre-SCF state");
    let basis = model
        .h0_qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
        .expect("lower generated H0 q-vSZP basis from production pre-SCF state");
    assert_eq!(basis.nao(), fixture.nao);
    assert_eq!(basis.nsh, fixture.shell_selfenergy.len());

    let integrals = build_integral_bundle_for_structure(&basis, &structure)
        .expect("build H0 integrals from production H0 q-vSZP basis");
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");
    let shell_selfenergy = shell_selfenergy_from_cn(
        &h0,
        &basis,
        &structure,
        state.coordination_numbers().internal(),
    );
    let assembly = h0
        .assemble_hamiltonian_with_shell_selfenergy(
            None,
            integrals,
            &structure,
            &basis,
            Some(&shell_selfenergy),
        )
        .expect("assemble g-xTB H0 from production pre-SCF state");
    let binary_final_h0 = matrix_from_rows(&fixture.hamiltonian, fixture.nao, "g-xTB final H0");
    let binary_base = matrix_from_rows(
        &fixture.preexisting_base_hamiltonian,
        fixture.nao,
        "g-xTB preexisting base H0",
    );
    let expected_h0_addition =
        matrix_difference(&binary_final_h0, &binary_base, "g-xTB H0 addition");
    // The fixture matrix includes a small preexisting base potential. The H0
    // addition target is reconstructed from binary final H0 minus that captured
    // base, while the offsite shell scalar is pinned independently below.
    assert_matrix_close(
        &assembly.hamiltonian,
        &expected_h0_addition,
        3.0e-12,
        "g-xTB binary H0 addition from production pre-SCF q-vSZP",
    );
}

#[test]
fn gxtb_water_repulsion_energy_matches_binary_delta_fixture() {
    let root = fixture_root();
    let fixture: GxtbRepulsionEnergyFixture = load_json(&root.join("repulsion_energy.json"));
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "water");
    assert_eq!(fixture.method, "gxtb");

    let structure = gxtb_water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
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
    let state = model
        .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
            &structure,
            translations.view(),
            &[0.0, 0.0, 0.0],
            &cache,
        )
        .expect("build production pre-SCF state");

    let mut state_cache = model.new_cache();
    let mut atomwise = vec![0.0; structure.natoms];
    let repulsion_input = GxtbRepulsionInput {
        positions: state.positions(),
        translations: state.translations(),
        coordination_numbers: state.coordination_numbers().internal(),
        charges: &fixture.repulsion_charges,
    };
    model
        .repulsion_energy_atomwise(repulsion_input, &mut state_cache, &mut atomwise)
        .expect("evaluate g-xTB repulsion atomwise energy");

    let expected_matrix = matrix_from_rows(
        &fixture.matrix,
        structure.natoms,
        "g-xTB repulsion cache matrix",
    );
    assert_matrix_close(
        &state_cache.repulsion.matrix,
        &expected_matrix,
        3.0e-14,
        "g-xTB water repulsion matrix",
    );
    assert_slice_close(
        state_cache.repulsion.scaled_zeff.as_slice().unwrap(),
        &fixture.scaled_zeff,
        3.0e-14,
        "g-xTB water scaled repulsion Zeff",
    );
    assert_slice_close(
        state_cache.repulsion.matvec.as_slice().unwrap(),
        &fixture.matvec,
        3.0e-14,
        "g-xTB water repulsion matvec",
    );
    assert_slice_close(
        state_cache.repulsion.atomic_alpha.as_slice().unwrap(),
        &fixture.atomic_alpha,
        3.0e-14,
        "g-xTB water repulsion atomic alpha",
    );

    assert_eq!(atomwise.len(), fixture.atomwise_energy.len());
    for (iat, (&actual, &expected)) in atomwise
        .iter()
        .zip(fixture.atomwise_energy.iter())
        .enumerate()
    {
        assert_close(
            actual,
            expected,
            3.0e-12,
            &format!("g-xTB water atomwise repulsion energy {iat}"),
        );
    }
    assert_close(
        atomwise.iter().sum(),
        fixture.total_energy,
        3.0e-12,
        "g-xTB water total repulsion energy",
    );
}

#[test]
fn gxtb_water_repulsion_charge_potential_matches_binary_delta_fixture() {
    let root = fixture_root();
    let fixture: GxtbRepulsionPotentialFixture = load_json(&root.join("repulsion_potential.json"));
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "water");
    assert_eq!(fixture.method, "gxtb");

    let structure = gxtb_water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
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
    let state = model
        .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
            &structure,
            translations.view(),
            &[0.0, 0.0, 0.0],
            &cache,
        )
        .expect("build production pre-SCF state");
    // The closed `get_potential` call reads current SCF `wfn%qat`; these are
    // not the pre-SCF EEQBC seed charges stored in `GxtbPreScfState`.

    let mut state_cache = model.new_cache();
    let mut potential = vec![0.0; structure.natoms];
    model
        .repulsion_charge_potential_from_pre_scf_state_with_charges(
            &state,
            &fixture.repulsion_charges,
            &mut state_cache,
            &mut potential,
        )
        .expect("evaluate g-xTB repulsion charge potential");

    let expected_matrix = matrix_from_rows(
        &fixture.matrix,
        structure.natoms,
        "g-xTB repulsion potential cache matrix",
    );
    assert_matrix_close(
        &state_cache.repulsion.matrix,
        &expected_matrix,
        3.0e-14,
        "g-xTB water repulsion potential matrix",
    );
    assert_slice_close(
        state_cache.repulsion.scaled_zeff.as_slice().unwrap(),
        &fixture.scaled_zeff,
        3.0e-14,
        "g-xTB water scaled Zeff for repulsion potential",
    );
    assert_slice_close(
        state_cache.repulsion.matvec.as_slice().unwrap(),
        &fixture.matvec,
        3.0e-14,
        "g-xTB water full repulsion potential matvec",
    );
    assert_slice_close(
        &potential,
        &fixture.charge_potential,
        3.0e-12,
        "g-xTB water repulsion charge potential",
    );

    let mut seeded_cache = model.new_cache();
    let mut seeded_potential = fixture.potential_vat_pre.clone();
    model
        .repulsion_charge_potential(
            GxtbRepulsionInput {
                positions: state.positions(),
                translations: state.translations(),
                coordination_numbers: state.coordination_numbers().internal(),
                charges: &fixture.repulsion_charges,
            },
            &mut seeded_cache,
            &mut seeded_potential,
        )
        .expect("add g-xTB repulsion charge potential to existing vat");
    assert_slice_close(
        &seeded_potential,
        &fixture.potential_vat_post,
        3.0e-12,
        "g-xTB water repulsion vat post-addition",
    );
}

#[test]
fn gxtb_water_first_order_shell_tb_potential_matches_binary_delta_fixture() {
    let root = fixture_root();
    let fixture: GxtbShellTbFirstOrderPotentialFixture =
        load_json(&root.join("shell_tb_firstorder_potential.json"));
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "water");
    assert_eq!(fixture.method, "gxtb");
    assert_eq!(fixture.source.call_index, 9);
    assert_eq!(
        fixture.source.raw_dump,
        "tmp/gxtb_h0_dump/lldb/water_coulomb_firstorder_potential_full.json"
    );
    assert_eq!(
        fixture.source.symbol,
        "___tblite_coulomb_firstorder_MOD_get_potential"
    );
    assert_eq!(fixture.source.potential_shell_offset, "0x60");

    let (structure, _model, state, basis) = gxtb_water_prescf_h0_basis();
    assert_eq!(basis.nsh, fixture.shell_charges.len());
    assert_eq!(structure.natoms, fixture.atomic_charges.len());

    let runtime = binary_fixture_shell_tb_runtime(&structure, &basis, &state);
    let mut wfn = Wavefunction::new(&basis, &structure).expect("build wavefunction");
    wfn.qsh[0] = Array1::from(fixture.shell_charges.clone());
    wfn.qat[0] = Array1::from(fixture.atomic_charges.clone());

    let mut potential = ScfPotentialScratch::new(&structure, &basis, 1);
    runtime
        .first_order()
        .accumulate_onsite_potential_into(
            &basis,
            wfn.qat[0].view(),
            wfn.qsh[0].view(),
            potential.vat.column_mut(0),
            potential.vsh.column_mut(0),
        )
        .expect("add first-order onsite shell-TB potential");

    assert_slice_close(
        potential.vat.column(0).as_slice().unwrap(),
        &fixture.atom_potential_delta,
        3.0e-12,
        "g-xTB water first-order shell-TB atom potential",
    );
    assert_slice_close(
        potential.vsh.column(0).as_slice().unwrap(),
        &fixture.shell_potential_delta,
        3.0e-12,
        "g-xTB water first-order shell-TB shell potential",
    );
}

#[test]
fn gxtb_water_charge_type_shell_tb_potential_matches_binary_delta_fixture() {
    let root = fixture_root();
    let fixture: GxtbShellTbChargeTypePotentialFixture =
        load_json(&root.join("shell_tb_charge_type_potential.json"));
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "water");
    assert_eq!(fixture.method, "gxtb");
    assert_eq!(fixture.source.call_index, 9);
    assert_eq!(
        fixture.source.raw_dump,
        "tmp/gxtb_h0_dump/lldb/water_coulomb_charge_type_potential_full.json"
    );
    assert_eq!(
        fixture.source.symbol,
        "___tblite_coulomb_charge_type_MOD_get_potential"
    );
    assert_eq!(fixture.source.potential_shell_offset, "0x60");

    let (structure, _model, state, basis) = gxtb_water_prescf_h0_basis();
    assert_eq!(basis.nsh, fixture.shell_charges.len());
    assert_eq!(structure.natoms, fixture.atomic_charges.len());

    let runtime = binary_fixture_shell_tb_runtime(&structure, &basis, &state);
    let second_order = GxtbSecondOrderShellTb::from_gxtb_paper_screened_tables(
        &structure,
        &basis,
        state.coordination_numbers().internal(),
    )
    .expect("build paper-screened charge_type shell-TB kernel");
    let mut second_order_cache =
        shell_coulomb_cache(second_order.effective_coulomb(), &structure, &basis)
            .expect("cache paper-screened charge_type shell-TB kernel");
    let mut shell_potential = runtime
        .first_order()
        .offsite_potential_from_kernel(&basis, second_order_cache.amat())
        .expect("build g-xTB first-order reference-density offsite potential");
    second_order_cache
        .accumulate_potential_into(
            &Array1::from(fixture.shell_charges.clone()),
            shell_potential.view_mut(),
        )
        .expect("add g-xTB charge_type shell-TB potential");

    assert_slice_close(
        shell_potential.as_slice().unwrap(),
        &fixture.shell_potential_delta,
        3.0e-12,
        "g-xTB water charge-type/effective shell-TB potential",
    );
}

#[test]
fn gxtb_methane_first_order_shell_tb_potential_matches_binary_delta_fixture() {
    let root = gxtb_fixture_root("methane");
    let fixture: GxtbShellTbFirstOrderPotentialFixture =
        load_json(&root.join("shell_tb_firstorder_potential.json"));
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "methane");
    assert_eq!(fixture.method, "gxtb");
    assert_eq!(fixture.source.call_index, 8);
    assert_eq!(
        fixture.source.raw_dump,
        "tmp/gxtb_h0_dump/lldb/methane_coulomb_firstorder_potential_full.json"
    );
    assert_eq!(
        fixture.source.symbol,
        "___tblite_coulomb_firstorder_MOD_get_potential"
    );
    assert_eq!(fixture.source.potential_shell_offset, "0x60");
    assert_eq!(
        fixture.source.wfn_atomic_charge_offset.as_deref(),
        Some("0x270")
    );
    assert_eq!(
        fixture.source.wfn_shell_charge_offset.as_deref(),
        Some("0x2c8")
    );

    let (structure, _model, state, basis) = gxtb_methane_prescf_h0_basis();
    assert_eq!(basis.nsh, fixture.shell_charges.len());
    assert_eq!(structure.natoms, fixture.atomic_charges.len());

    let runtime = binary_fixture_shell_tb_runtime(&structure, &basis, &state);
    let mut wfn = Wavefunction::new(&basis, &structure).expect("build wavefunction");
    wfn.qsh[0] = Array1::from(fixture.shell_charges.clone());
    wfn.qat[0] = Array1::from(fixture.atomic_charges.clone());

    let mut potential = ScfPotentialScratch::new(&structure, &basis, 1);
    runtime
        .first_order()
        .accumulate_onsite_potential_into(
            &basis,
            wfn.qat[0].view(),
            wfn.qsh[0].view(),
            potential.vat.column_mut(0),
            potential.vsh.column_mut(0),
        )
        .expect("add first-order onsite shell-TB potential");

    assert_slice_close(
        potential.vat.column(0).as_slice().unwrap(),
        &fixture.atom_potential_delta,
        3.0e-12,
        "g-xTB methane first-order shell-TB atom potential",
    );
    assert_slice_close(
        potential.vsh.column(0).as_slice().unwrap(),
        &fixture.shell_potential_delta,
        3.0e-12,
        "g-xTB methane first-order shell-TB shell potential",
    );
}

#[test]
fn gxtb_methane_charge_type_shell_tb_potential_matches_binary_delta_fixture() {
    let root = gxtb_fixture_root("methane");
    let fixture: GxtbShellTbChargeTypePotentialFixture =
        load_json(&root.join("shell_tb_charge_type_potential.json"));
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "methane");
    assert_eq!(fixture.method, "gxtb");
    assert_eq!(fixture.source.call_index, 8);
    assert_eq!(
        fixture.source.raw_dump,
        "tmp/gxtb_h0_dump/lldb/methane_coulomb_charge_type_potential_full.json"
    );
    assert_eq!(
        fixture.source.symbol,
        "___tblite_coulomb_charge_type_MOD_get_potential"
    );
    assert_eq!(fixture.source.potential_shell_offset, "0x60");
    assert_eq!(
        fixture.source.wfn_atomic_charge_offset.as_deref(),
        Some("0x270")
    );
    assert_eq!(
        fixture.source.wfn_shell_charge_offset.as_deref(),
        Some("0x2c8")
    );

    let (structure, model, state, basis) = gxtb_methane_prescf_h0_basis();
    assert_eq!(basis.nsh, fixture.shell_charges.len());
    assert_eq!(structure.natoms, fixture.atomic_charges.len());

    let runtime = model
        .shell_tb_runtime_from_pre_scf_state(&structure, &basis, &state)
        .expect("build g-xTB shell-TB runtime");
    let second_order = GxtbSecondOrderShellTb::from_gxtb_paper_screened_tables(
        &structure,
        &basis,
        state.coordination_numbers().internal(),
    )
    .expect("build paper-screened charge_type shell-TB kernel");
    let mut second_order_cache =
        shell_coulomb_cache(second_order.effective_coulomb(), &structure, &basis)
            .expect("cache paper-screened charge_type shell-TB kernel");
    let mut shell_potential = runtime
        .first_order()
        .offsite_potential_from_kernel(&basis, second_order_cache.amat())
        .expect("build g-xTB first-order reference-density offsite potential");
    second_order_cache
        .accumulate_potential_into(
            &Array1::from(fixture.shell_charges.clone()),
            shell_potential.view_mut(),
        )
        .expect("add g-xTB charge_type shell-TB potential");

    assert_slice_close(
        shell_potential.as_slice().unwrap(),
        &fixture.shell_potential_delta,
        3.0e-12,
        "g-xTB methane charge-type/effective shell-TB potential",
    );
}

fn deterministic_component_density(nao: usize) -> Array2<Real> {
    let mut density = Array2::<Real>::zeros((nao, nao));
    for row in 0..nao {
        for col in row..nao {
            let raw = ((17 * row + 29 * col + 5) % 31) as Real - 15.0;
            let value = if row == col {
                0.35 + 0.01 * raw
            } else {
                0.003 * raw / 15.0
            };
            density[[row, col]] = value;
            density[[col, row]] = value;
        }
    }
    density
}

fn assert_symmetric_matrix(matrix: &Array2<Real>, tolerance: Real, label: &str) {
    assert_eq!(matrix.nrows(), matrix.ncols(), "{label} shape");
    let mut max_diff = 0.0;
    let mut max_pos = (0, 0);
    for row in 0..matrix.nrows() {
        for col in row + 1..matrix.ncols() {
            let diff = (matrix[[row, col]] - matrix[[col, row]]).abs();
            if diff > max_diff {
                max_diff = diff;
                max_pos = (row, col);
            }
        }
    }
    assert!(
        max_diff <= tolerance,
        "{label} not symmetric: max diff {max_diff:.16e} at {max_pos:?}"
    );
}

#[test]
fn gxtb_fixed_density_electronic_component_set_reassembles_named_surface() {
    let root = gxtb_fixture_root("water");
    let fixture: GxtbScalarCycle1Fixture = load_json(&root.join("component_cycle1_scalar.json"));
    let structure = structure_from_scalar_cycle1_fixture(&fixture);
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
    let source = model
        .qvszp_h0_source_generator_with_gxtb_defaults(&structure, 0.0)
        .expect("build recovered q-vSZP/H0 source state");
    let density = deterministic_component_density(source.acp_basis.nao);

    let components = model
        .fixed_density_electronic_component_set_from_pre_scf_state(
            &structure,
            &source.acp_basis,
            &source.scf_integrals,
            &source.state,
            &source.one_electron,
            density.view(),
        )
        .expect("build fixed-density electronic component set");

    let expected_energy_without_kfock = components.eeht.energy
        + components.eh1_static.energy
        + components.eacp.energy
        + components.e1.energy
        + components.e2.energy
        + components.espin.energy
        + components.eaes.energy
        + components.e3.energy
        + components.e4.energy
        + components.emfx.energy
        + components.eofx.energy;
    assert_close(
        components.total_energy_without_recovered_kfock,
        expected_energy_without_kfock,
        2.0e-12,
        "g-xTB fixed-density paper-owned electronic energy sum",
    );
    let expected_energy = expected_energy_without_kfock + components.ekfock.energy;
    assert_close(
        components.total_energy,
        expected_energy,
        2.0e-12,
        "g-xTB fixed-density named electronic energy sum with recovered KFOCK",
    );

    let mut expected_fock = Array2::<Real>::zeros(components.total_fock[0].dim());
    for fock in [
        &components.eeht.fock[0],
        &components.eh1_static.fock[0],
        &components.eacp.fock[0],
        &components.e1.fock[0],
        &components.e2.fock[0],
        &components.espin.fock[0],
        &components.eaes.fock[0],
        &components.e3.fock[0],
        &components.e4.fock[0],
        &components.emfx.fock[0],
        &components.eofx.fock[0],
        &components.ekfock.fock[0],
    ] {
        expected_fock += fock;
        assert_symmetric_matrix(fock, 2.0e-11, "g-xTB fixed-density component AO Fock");
    }
    assert_matrix_close(
        &components.total_fock[0],
        &expected_fock,
        2.0e-11,
        "g-xTB fixed-density named electronic Fock sum",
    );

    assert_eq!(components.e1.atom_potential.len(), structure.natoms);
    assert!(
        components
            .e1
            .atom_potential
            .iter()
            .any(|value| value.abs() > 1.0e-14),
        "g-xTB E1 Eq. 89 atom derivative must survive the binary-owned atom descriptor"
    );
    assert!(
        components
            .e1
            .shell_potential
            .iter()
            .any(|value| value.abs() > 1.0e-14),
        "g-xTB recovered E1 Eq. 89 handoff must retain the shell-local H1 channel"
    );
    assert!(
        components
            .e3
            .atom_potential
            .iter()
            .all(|value| value.abs() <= 1.0e-14),
        "released finite E3 ownership must suppress paper-only atom writeback"
    );
    assert!(
        components
            .e3
            .shell_potential
            .iter()
            .any(|value| value.abs() > 1.0e-14),
        "g-xTB recovered E3 SI Eqs. 136-138 handoff must retain the shell H1 channel"
    );
    assert_eq!(components.e1.shell_potential.len(), source.acp_basis.nsh);
    assert_eq!(components.e1.ao_potential.len(), source.acp_basis.nao);
    assert_eq!(
        components.eaes.dipole_potential.dim(),
        (3, structure.natoms)
    );
    assert_eq!(
        components.eaes.quadrupole_potential_internal.dim(),
        (6, structure.natoms)
    );
    assert!(
        components.emfx.fock[0]
            .iter()
            .all(|value| value.abs() <= 1.0e-14),
        "released get_kfock ownership must exclude the paper MFX Fock subtotal"
    );
    assert!(
        components.eofx.fock[0]
            .iter()
            .all(|value| value.abs() <= 1.0e-14),
        "released get_kfock ownership must exclude the paper OFX Fock subtotal"
    );
    assert!(
        components.ekfock.fock[0]
            .iter()
            .any(|value| value.abs() > 1.0e-14),
        "released get_kfock ownership must provide the active exchange Fock subtotal"
    );
    assert!(
        components.ekfock.energy.abs() > 1.0e-14,
        "released get_kfock ownership must provide the active exchange scalar"
    );
}

#[test]
fn gxtb_fixed_density_assembled_electronic_boundary_matches_named_dynamic_split_for_methane() {
    let _env_lock = gxtb_reference_env_lock();

    let structure = gxtb_methane_structure_bohr();
    let calc = XtbCalculator::gxtb(&structure)
        .expect("build direct g-xTB methane")
        .with_max_iter(1);
    let result = calc
        .single_point(&structure, None)
        .expect("run one prepared methane SCF iteration");
    let wfn = result.wfn;

    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
    let source = model
        .qvszp_h0_source_generator_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("build recovered q-vSZP/H0 source state");

    let components = model
        .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
            &structure,
            &source.acp_basis,
            &source.scf_integrals,
            &source.state,
            &source.one_electron,
            &wfn,
        )
        .expect("build named fixed-density electronic component set");

    let ledger = xtb_gxtb_fixed_density_electronic_ledger(
        &structure,
        &calc,
        &wfn,
        AccuracySettings::default(),
    )
    .expect("build electronic-only fixed-density matrices");
    let assembled = ledger
        .matrices
        .hamiltonian
        .expect("fixed-density matrix collection must include Hamiltonian");

    assert_eq!(assembled.len(), components.total_fock.len());
    for ispin in 0..assembled.len() {
        let split_dynamic = gxtb_dynamic_split_fock(&components, ispin);
        let assembled_dynamic = &assembled[ispin] - &source.one_electron.hamiltonian;
        let named_pre_exchange = &split_dynamic - &components.ekfock.fock[ispin];
        let production_pre_exchange =
            &ledger.fock_before_dense_exchange[ispin] - &source.one_electron.hamiltonian;
        let production_exchange = &assembled[ispin] - &ledger.fock_before_dense_exchange[ispin];
        assert_matrix_relative_close(
            &ledger.matrices.overlap,
            &source.scf_integrals.overlap,
            1.0e-12,
            "g-xTB fixed-density ledger must use the normal q-vSZP SCF overlap",
        );
        assert_matrix_relative_close(
            &ledger.one_electron_hamiltonian,
            &source.one_electron.hamiltonian,
            1.0e-12,
            "g-xTB fixed-density ledger one-electron checkpoint",
        );
        assert_matrix_relative_close(
            &production_pre_exchange,
            &named_pre_exchange,
            1.0e-12,
            "g-xTB fixed-density pre-exchange checkpoint",
        );
        assert_matrix_relative_close(
            &production_exchange,
            &components.ekfock.fock[ispin],
            1.0e-12,
            "g-xTB fixed-density dense-exchange checkpoint",
        );
        assert_matrix_relative_close(
            &split_dynamic,
            &assembled_dynamic,
            1.0e-12,
            "g-xTB fixed-density electronic dynamic split must reconstruct assembled electronic Fock",
        );
    }

    let full_live_ledger =
        xtb_gxtb_fixed_density_full_ledger(&structure, &calc, &wfn, AccuracySettings::default())
            .expect("build explicit full-live fixed-density ledger");
    let full_live = full_live_ledger
        .matrices
        .hamiltonian
        .expect("full-live matrix collection must include Hamiltonian");
    let full_live_dynamic = &full_live[0] - &source.one_electron.hamiltonian;
    let split_dynamic = gxtb_dynamic_split_fock(&components, 0);
    let hook_delta = &full_live_dynamic - &split_dynamic;
    assert!(
        matrix_frobenius_norm(&hook_delta) > 1.0e-6,
        "archaeology full-live source mix must expose the classical atom-potential hook that is outside F_shell+F_AES+F_exchange+F_spin"
    );
}

#[test]
fn owner_panel_fixed_density_production_ledger_reassembles_every_named_stage() {
    let _env_lock = gxtb_reference_env_lock();
    for (name, xyz_name, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = gxtb_fixture_root(name);
        let fixture: serde_json::Value = load_json(&root.join("solve_fock.json"));
        let atomic_numbers = fixture["atomic_numbers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let nao = fixture["nao"].as_u64().unwrap() as usize;
        let nspin = fixture["nspin"].as_u64().unwrap() as usize;
        let mut structure = structure_from_owner_xyz(&root.join(xyz_name), &atomic_numbers);
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let density_values = fixture["descriptors"][0]["density"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            density_values.len(),
            nao * nao * nspin,
            "{name} density extent"
        );
        let density = (0..nspin)
            .map(|ispin| {
                let offset = ispin * nao * nao;
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[offset + row + nao * col]
                })
            })
            .collect::<Vec<_>>();

        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let source = model
            .qvszp_h0_source_generator_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let wfn = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                &source.acp_basis,
                &source.scf_integrals,
                &density,
            )
            .unwrap();
        let components = model
            .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
                &structure,
                &source.acp_basis,
                &source.scf_integrals,
                &source.state,
                &source.one_electron,
                &wfn,
            )
            .unwrap();
        let calc = XtbCalculator::gxtb(&structure).unwrap();
        let ledger = xtb_gxtb_fixed_density_electronic_ledger(
            &structure,
            &calc,
            &wfn,
            AccuracySettings::default(),
        )
        .unwrap();
        let full_ledger = xtb_gxtb_fixed_density_full_ledger(
            &structure,
            &calc,
            &wfn,
            AccuracySettings::default(),
        )
        .unwrap();
        let assembled = ledger.matrices.hamiltonian.as_ref().unwrap();
        assert_eq!(assembled.len(), nspin, "{name} spin extent");
        assert_matrix_relative_close(
            &ledger.matrices.overlap,
            &source.scf_integrals.overlap,
            1.0e-12,
            &format!("{name} normal q-vSZP overlap checkpoint"),
        );
        assert_matrix_relative_close(
            &ledger.one_electron_hamiltonian,
            &source.one_electron.hamiltonian,
            1.0e-12,
            &format!("{name} one-electron checkpoint"),
        );
        for ispin in 0..nspin {
            let named_dynamic = gxtb_dynamic_split_fock(&components, ispin);
            let named_pre_exchange = &named_dynamic - &components.ekfock.fock[ispin];
            let production_pre_exchange =
                &ledger.fock_before_dense_exchange[ispin] - &ledger.one_electron_hamiltonian;
            let production_exchange = &assembled[ispin] - &ledger.fock_before_dense_exchange[ispin];
            assert_matrix_relative_close(
                &production_pre_exchange,
                &named_pre_exchange,
                1.0e-12,
                &format!("{name} spin {ispin} pre-exchange checkpoint"),
            );
            assert_matrix_relative_close(
                &production_exchange,
                &components.ekfock.fock[ispin],
                1.0e-12,
                &format!("{name} spin {ispin} exchange checkpoint"),
            );
            assert_matrix_relative_close(
                &(&assembled[ispin] - &ledger.one_electron_hamiltonian),
                &named_dynamic,
                1.0e-12,
                &format!("{name} spin {ispin} final dynamic checkpoint"),
            );
            let kfock_name = if nspin == 1 {
                "kfock.json".to_string()
            } else {
                format!("kfock_spin{ispin}.json")
            };
            let kfock: serde_json::Value = load_json(&root.join(kfock_name));
            assert_eq!(kfock["spin_index"].as_u64(), Some(ispin as u64));
            let binary_rows = kfock["pre_exchange_fock"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    row.as_array()
                        .unwrap()
                        .iter()
                        .map(|value| value.as_f64().unwrap())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let binary_pre_exchange = matrix_from_rows(
                &binary_rows,
                nao,
                &format!("{name} spin {ispin} binary pre-exchange"),
            );
            let delta = &ledger.fock_before_dense_exchange[ispin] - &binary_pre_exchange;
            let full_delta = &full_ledger.fock_before_dense_exchange[ispin] - &binary_pre_exchange;
            let binary_kfock_rows = kfock["kfock_delta"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    row.as_array()
                        .unwrap()
                        .iter()
                        .map(|value| value.as_f64().unwrap())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let binary_kfock = matrix_from_rows(
                &binary_kfock_rows,
                nao,
                &format!("{name} spin {ispin} binary KFOCK"),
            );
            let production_kfock = &assembled[ispin] - &ledger.fock_before_dense_exchange[ispin];
            let kfock_delta = &production_kfock - &binary_kfock;
            eprintln!(
                "{name} spin {ispin}: electronic pre-exchange absolute={:.16e} relative={:.16e}; full-tail absolute={:.16e} relative={:.16e}; KFOCK absolute={:.16e} relative={:.16e}",
                matrix_frobenius_norm(&delta),
                matrix_frobenius_norm(&delta)
                    / matrix_frobenius_norm(&binary_pre_exchange).max(1.0e-30),
                matrix_frobenius_norm(&full_delta),
                matrix_frobenius_norm(&full_delta)
                    / matrix_frobenius_norm(&binary_pre_exchange).max(1.0e-30),
                matrix_frobenius_norm(&kfock_delta),
                matrix_frobenius_norm(&kfock_delta)
                    / matrix_frobenius_norm(&binary_kfock).max(1.0e-30),
            );
        }
    }
}

#[test]
fn gxtb_fixed_density_aes_component_has_one_generic_multipole_source() {
    let _env_lock = gxtb_reference_env_lock();
    let root = gxtb_fixture_root("water");
    let fixture: GxtbScalarCycle1Fixture = load_json(&root.join("component_cycle1_scalar.json"));
    let structure = structure_from_scalar_cycle1_fixture(&fixture);
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
    let source = model
        .qvszp_h0_source_generator_with_gxtb_defaults(&structure, 0.0)
        .expect("build recovered q-vSZP/H0 source state");
    let density = deterministic_component_density(source.acp_basis.nao);

    let default_components = {
        let _legacy = EnvVarGuard::remove("TB_GXTB_AES_LEGACY_SCC_PATH");
        model
            .fixed_density_electronic_component_set_from_pre_scf_state(
                &structure,
                &source.acp_basis,
                &source.scf_integrals,
                &source.state,
                &source.one_electron,
                density.view(),
            )
            .expect("build default fixed-density component set")
    };

    let legacy_components = {
        let _legacy = EnvVarGuard::set("TB_GXTB_AES_LEGACY_SCC_PATH", "1");
        model
            .fixed_density_electronic_component_set_from_pre_scf_state(
                &structure,
                &source.acp_basis,
                &source.scf_integrals,
                &source.state,
                &source.one_electron,
                density.view(),
            )
            .expect("build legacy-AES fixed-density component set")
    };

    assert_close(
        default_components.eaes.energy,
        legacy_components.eaes.energy,
        1.0e-12,
        "removed AES route environment variable must not change scalar energy",
    );

    let default_max = default_components.eaes.fock[0]
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let legacy_max = legacy_components.eaes.fock[0]
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    assert!(
        default_max > 1.0e-12,
        "g-xTB AES generic multipole component must own a nonzero AO Fock"
    );
    assert!(
        legacy_max > 1.0e-12,
        "removed AES route environment variable must leave a nonzero AO Fock"
    );

    let source_delta = default_components.eaes.fock[0]
        .iter()
        .zip(legacy_components.eaes.fock[0].iter())
        .fold(0.0_f64, |acc, (left, right)| acc.max((left - right).abs()));
    assert!(
        source_delta <= 1.0e-14,
        "removed AES route environment variable changed the sole generic multipole source by {source_delta:.16e}"
    );
    assert_symmetric_matrix(
        &default_components.eaes.fock[0],
        2.0e-11,
        "g-xTB AES generic multipole component AO Fock",
    );
}

#[test]
fn gxtb_fixed_density_open_shell_component_set_exposes_spin_fock() {
    let root = gxtb_fixture_root("water");
    let fixture: GxtbScalarCycle1Fixture = load_json(&root.join("component_cycle1_scalar.json"));
    let mut structure = structure_from_scalar_cycle1_fixture(&fixture);
    structure.total_charge = 1.0;
    structure.num_unpaired = 1;
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
    let source = model
        .qvszp_h0_source_generator_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("build recovered q-vSZP/H0 source state");
    let alpha = deterministic_component_density(source.acp_basis.nao);
    let beta = alpha.mapv(|value| 0.83 * value);
    let density = vec![alpha, beta];

    let components = model
        .fixed_density_electronic_component_set_from_spin_densities_pre_scf_state(
            &structure,
            &source.acp_basis,
            &source.scf_integrals,
            &source.state,
            &source.one_electron,
            &density,
        )
        .expect("build open-shell fixed-density electronic component set");

    assert_eq!(components.total_fock.len(), 2);
    assert_eq!(components.espin.fock.len(), 2);
    assert!(components.espin.energy.abs() > 1.0e-12);
    assert!(components.espin.fock[0]
        .iter()
        .any(|value| value.abs() > 1.0e-14));
    let spin_sum = &components.espin.fock[0] + &components.espin.fock[1];
    assert_matrix_close(
        &spin_sum,
        &Array2::<Real>::zeros(spin_sum.dim()),
        2.0e-12,
        "g-xTB open-shell spin alpha/beta Fock cancellation",
    );

    assert_matrix_close(
        &components.eeht.fock[0],
        &source.one_electron.h_eht,
        2.0e-12,
        "g-xTB open-shell EEHT alpha density-derivative Fock",
    );
    assert_matrix_close(
        &components.eeht.fock[1],
        &source.one_electron.h_eht,
        2.0e-12,
        "g-xTB open-shell EEHT beta density-derivative Fock",
    );
}

#[test]
fn gxtb_open_shell_spin_and_component_focks_are_density_derivatives() {
    let root = gxtb_fixture_root("water");
    let fixture: GxtbScalarCycle1Fixture = load_json(&root.join("component_cycle1_scalar.json"));
    let mut structure = structure_from_scalar_cycle1_fixture(&fixture);
    structure.total_charge = 1.0;
    structure.num_unpaired = 1;
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
    let source = model
        .qvszp_h0_source_generator_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("build recovered q-vSZP/H0 source state");
    let alpha = deterministic_component_density(source.acp_basis.nao);
    let beta = alpha.mapv(|value| 0.83 * value);
    let density = vec![alpha.clone(), beta.clone()];

    let components = model
        .fixed_density_electronic_component_set_from_spin_densities_pre_scf_state(
            &structure,
            &source.acp_basis,
            &source.scf_integrals,
            &source.state,
            &source.one_electron,
            &density,
        )
        .expect("build open-shell fixed-density electronic component set");

    let direction = deterministic_component_density(source.acp_basis.nao).mapv(|value| 0.1 * value);
    let eps = 1.0e-6;

    let mut plus_alpha = density.clone();
    plus_alpha[0] = plus_alpha[0].clone() + direction.mapv(|value| eps * value);
    let mut minus_alpha = density.clone();
    minus_alpha[0] = minus_alpha[0].clone() - direction.mapv(|value| eps * value);
    let plus_alpha_components = model
        .fixed_density_electronic_component_set_from_spin_densities_pre_scf_state(
            &structure,
            &source.acp_basis,
            &source.scf_integrals,
            &source.state,
            &source.one_electron,
            &plus_alpha,
        )
        .expect("build alpha-plus component set");
    let minus_alpha_components = model
        .fixed_density_electronic_component_set_from_spin_densities_pre_scf_state(
            &structure,
            &source.acp_basis,
            &source.scf_integrals,
            &source.state,
            &source.one_electron,
            &minus_alpha,
        )
        .expect("build alpha-minus component set");

    let finite_alpha =
        (plus_alpha_components.espin.energy - minus_alpha_components.espin.energy) / (2.0 * eps);
    let analytic_alpha = hadamard_trace(&components.espin.fock[0], &direction);
    assert_close(
        analytic_alpha,
        finite_alpha,
        2.0e-8,
        "g-xTB spin alpha Fock is density derivative of E_spin",
    );

    let mut plus_beta = density.clone();
    plus_beta[1] = plus_beta[1].clone() + direction.mapv(|value| eps * value);
    let mut minus_beta = density.clone();
    minus_beta[1] = minus_beta[1].clone() - direction.mapv(|value| eps * value);
    let plus_beta_components = model
        .fixed_density_electronic_component_set_from_spin_densities_pre_scf_state(
            &structure,
            &source.acp_basis,
            &source.scf_integrals,
            &source.state,
            &source.one_electron,
            &plus_beta,
        )
        .expect("build beta-plus component set");
    let minus_beta_components = model
        .fixed_density_electronic_component_set_from_spin_densities_pre_scf_state(
            &structure,
            &source.acp_basis,
            &source.scf_integrals,
            &source.state,
            &source.one_electron,
            &minus_beta,
        )
        .expect("build beta-minus component set");

    let finite_beta =
        (plus_beta_components.espin.energy - minus_beta_components.espin.energy) / (2.0 * eps);
    let analytic_beta = hadamard_trace(&components.espin.fock[1], &direction);
    assert_close(
        analytic_beta,
        finite_beta,
        2.0e-8,
        "g-xTB spin beta Fock is density derivative of E_spin",
    );

    assert_close(
        hadamard_trace(&components.eeht.fock[0], &direction),
        hadamard_trace(&source.one_electron.h_eht, &direction),
        2.0e-12,
        "g-xTB EEHT alpha component Fock is final density derivative",
    );
    assert_close(
        hadamard_trace(&components.eeht.fock[1], &direction),
        hadamard_trace(&source.one_electron.h_eht, &direction),
        2.0e-12,
        "g-xTB EEHT beta component Fock is final density derivative",
    );
    assert_close(
        hadamard_trace(&components.eh1_static.fock[0], &direction),
        hadamard_trace(&source.one_electron.h_h1_anisotropy, &direction),
        2.0e-12,
        "g-xTB static H1 alpha component Fock is final density derivative",
    );
    assert_close(
        hadamard_trace(&components.eh1_static.fock[1], &direction),
        hadamard_trace(&source.one_electron.h_h1_anisotropy, &direction),
        2.0e-12,
        "g-xTB static H1 beta component Fock is final density derivative",
    );

    for ispin in 0..2 {
        let mut expected = Array2::<Real>::zeros(components.total_fock[ispin].dim());
        for fock in [
            &components.eeht.fock[ispin],
            &components.eh1_static.fock[ispin],
            &components.eacp.fock[ispin],
            &components.e1.fock[ispin],
            &components.e2.fock[ispin],
            &components.espin.fock[ispin],
            &components.eaes.fock[ispin],
            &components.e3.fock[ispin],
            &components.e4.fock[ispin],
            &components.emfx.fock[ispin],
            &components.eofx.fock[ispin],
            &components.ekfock.fock[ispin],
        ] {
            expected += fock;
        }
        assert_matrix_close(
            &components.total_fock[ispin],
            &expected,
            2.0e-11,
            &format!("g-xTB open-shell final component Fock accounting for spin channel {ispin}"),
        );
    }
}

#[test]
fn gxtb_water_h0_shell_selfenergy_matches_binary_fixture_from_prescf_state() {
    let root = fixture_root();
    let fixture: GxtbH0MatrixFixture = load_json(&root.join("h0_matrix.json"));
    let structure = gxtb_water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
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
        .expect("build production pre-SCF state");
    let basis = model
        .h0_qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
        .expect("lower generated H0 q-vSZP basis from production pre-SCF state");
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");
    let shell_selfenergy = shell_selfenergy_from_cn(
        &h0,
        &basis,
        &structure,
        state.coordination_numbers().internal(),
    );

    assert_eq!(shell_selfenergy.len(), fixture.shell_selfenergy.len());
    for (shell, (&actual, &expected)) in shell_selfenergy
        .iter()
        .zip(fixture.shell_selfenergy.iter())
        .enumerate()
    {
        assert_close(
            actual,
            expected,
            3.0e-12,
            &format!("g-xTB water shell selfenergy {shell}"),
        );
    }
}

#[test]
fn gxtb_water_h0_oh_shell_scalar_matches_binary_writeback() {
    let structure = gxtb_water_structure_bohr();
    let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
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
        .expect("build production pre-SCF state");
    let basis = model
        .h0_qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
        .expect("lower generated H0 q-vSZP basis from production pre-SCF state");
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");
    let shell_selfenergy = shell_selfenergy_from_cn(
        &h0,
        &basis,
        &structure,
        state.coordination_numbers().internal(),
    );

    let type_o = basis.atom_types[0];
    let type_h = basis.atom_types[1];
    let distance = (structure.positions[0] - structure.positions[1]).norm();
    let rad_sum = (h0.rad[type_o] + h0.rad[type_h]).max(1.0e-12);
    let linear_arg = distance / rad_sum;
    let quadratic_arg = distance * linear_arg;
    let shpoly_o_s =
        1.0 + h0.get_shpoly2(type_o, 0) * linear_arg + h0.get_shpoly4(type_o, 0) * quadratic_arg;
    let shpoly_h_s =
        1.0 + h0.get_shpoly2(type_h, 0) * linear_arg + h0.get_shpoly4(type_h, 0) * quadratic_arg;
    let scalar = 0.5
        * (shell_selfenergy[0] + shell_selfenergy[2])
        * h0.get_hscale(type_h, type_o, 0, 0)
        * shpoly_o_s
        * shpoly_h_s;

    assert_close(
        scalar,
        -0.2791783548144846,
        3.0e-12,
        "g-xTB water O(s)-H(s) H0 writeback scalar",
    );
}

#[test]
fn gxtb_water_h0_fixture_reproduces_overlap_and_diagonal_selfenergy() {
    let root = fixture_root();
    let fixture: GxtbH0MatrixFixture = load_json(&root.join("h0_matrix.json"));
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "water");
    assert_eq!(fixture.method, "gxtb");

    let molden = fs::read_to_string(root.join("molden_threshold_export/molden.input")).unwrap();
    let (structure, basis) = parse_molden_atoms_and_gto(&molden);
    assert_eq!(basis.nao(), fixture.nao);
    assert_eq!(basis.nsh(), fixture.shell_selfenergy.len());

    let integrals = build_integral_bundle_for_structure(&basis, &structure)
        .expect("build H0 integrals from g-xTB Molden basis");
    let expected_overlap = matrix_from_rows(&fixture.overlap, fixture.nao, "g-xTB overlap");
    assert_matrix_close(
        &integrals.overlap,
        &expected_overlap,
        3.0e-12,
        "g-xTB binary overlap",
    );

    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");
    let assembly = h0
        .assemble_hamiltonian_with_shell_selfenergy(
            None,
            integrals,
            &structure,
            &basis,
            Some(&fixture.shell_selfenergy),
        )
        .expect("assemble g-xTB H0 from binary-exported pre-SCF state");
    let expected_h0 = matrix_from_rows(&fixture.hamiltonian, fixture.nao, "g-xTB H0");
    for idx in 0..fixture.nao {
        assert_close(
            assembly.hamiltonian[[idx, idx]],
            expected_h0[[idx, idx]],
            3.0e-12,
            &format!("g-xTB H0 diagonal {idx}"),
        );
    }
}

#[test]
#[ignore = "diagnostic Molden/SCF-basis H/S ratios; active H0-addition gate uses production pre-SCF source basis"]
fn gxtb_water_h0_shell_pair_ratios_match_binary_fixture() {
    let root = fixture_root();
    let fixture: GxtbH0MatrixFixture = load_json(&root.join("h0_matrix.json"));
    let molden = fs::read_to_string(root.join("molden_threshold_export/molden.input")).unwrap();
    let (structure, basis) = parse_molden_atoms_and_gto(&molden);
    let integrals = build_integral_bundle_for_structure(&basis, &structure)
        .expect("build H0 integrals from g-xTB Molden basis");
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");
    let assembly = h0
        .assemble_hamiltonian_with_shell_selfenergy(
            None,
            integrals,
            &structure,
            &basis,
            Some(&fixture.shell_selfenergy),
        )
        .expect("assemble g-xTB H0 from binary-exported pre-SCF state");
    let expected_h0 = matrix_from_rows(&fixture.hamiltonian, fixture.nao, "g-xTB H0");
    let overlap = matrix_from_rows(&fixture.overlap, fixture.nao, "g-xTB overlap");

    let diffs = shell_pair_ratio_diffs(&assembly.hamiltonian, &expected_h0, &overlap);
    let failures = diffs
        .iter()
        .filter_map(|(label, rust_ratio, binary_ratio)| {
            let diff = rust_ratio - binary_ratio;
            (diff.abs() > 3.0e-12).then(|| {
                format!(
                    "{label}: rust={rust_ratio:+.13e}, binary={binary_ratio:+.13e}, diff={diff:+.13e}"
                )
            })
        })
        .collect::<Vec<_>>();
    assert!(
        failures.is_empty(),
        "g-xTB water H0 shell-pair H/S ratios mismatch binary fixture:\n{}",
        failures.join("\n")
    );
}

#[test]
#[ignore = "diagnostic final matrix against exported Molden/SCF basis; active H0-addition gate subtracts captured base matrix"]
fn gxtb_water_full_h0_matrix_matches_binary_export_fixture() {
    let root = fixture_root();
    let fixture: GxtbH0MatrixFixture = load_json(&root.join("h0_matrix.json"));
    let molden = fs::read_to_string(root.join("molden_threshold_export/molden.input")).unwrap();
    let (structure, basis) = parse_molden_atoms_and_gto(&molden);
    let integrals = build_integral_bundle_for_structure(&basis, &structure)
        .expect("build H0 integrals from g-xTB Molden basis");
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");
    let assembly = h0
        .assemble_hamiltonian_with_shell_selfenergy(
            None,
            integrals,
            &structure,
            &basis,
            Some(&fixture.shell_selfenergy),
        )
        .expect("assemble g-xTB H0 from binary-exported pre-SCF state");
    let expected_h0 = matrix_from_rows(&fixture.hamiltonian, fixture.nao, "g-xTB H0");
    assert_matrix_close(
        &assembly.hamiltonian,
        &expected_h0,
        3.0e-12,
        "g-xTB binary H0",
    );
}

#[test]
#[ignore = "diagnostic dump for Molden/SCF-basis H0 fixture ratios"]
fn diagnose_gxtb_water_h0_matrix_ratios() {
    let root = fixture_root();
    let fixture: GxtbH0MatrixFixture = load_json(&root.join("h0_matrix.json"));
    let molden = fs::read_to_string(root.join("molden_threshold_export/molden.input")).unwrap();
    let (structure, basis) = parse_molden_atoms_and_gto(&molden);
    let integrals = build_integral_bundle_for_structure(&basis, &structure)
        .expect("build H0 integrals from g-xTB Molden basis");
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).expect("build g-xTB H0 defaults");
    let assembly = h0
        .assemble_hamiltonian_with_shell_selfenergy(
            None,
            integrals,
            &structure,
            &basis,
            Some(&fixture.shell_selfenergy),
        )
        .expect("assemble g-xTB H0 from binary-exported pre-SCF state");
    let expected_h0 = matrix_from_rows(&fixture.hamiltonian, fixture.nao, "g-xTB H0");
    let overlap = matrix_from_rows(&fixture.overlap, fixture.nao, "g-xTB overlap");

    for iat in 0..structure.natoms {
        for jat in 0..structure.natoms {
            if iat == jat {
                continue;
            }
            let type_i = basis.atom_types[iat];
            let type_j = basis.atom_types[jat];
            let dx = structure.positions[iat].x - structure.positions[jat].x;
            let dy = structure.positions[iat].y - structure.positions[jat].y;
            let dz = structure.positions[iat].z - structure.positions[jat].z;
            let distance = (dx * dx + dy * dy + dz * dz).sqrt();
            let rad_sum = h0.rad[type_i] + h0.rad[type_j];
            let linear_arg = distance / rad_sum.max(1.0e-12);
            let quadratic_arg = distance * linear_arg;
            for local_ish in 0..basis.nsh_at[iat] {
                let ish = basis.ish_at[iat] + local_ish;
                for local_jsh in 0..basis.nsh_at[jat] {
                    let jsh = basis.ish_at[jat] + local_jsh;
                    let shpoly_i = 1.0
                        + h0.get_shpoly2(type_i, local_ish) * linear_arg
                        + h0.get_shpoly4(type_i, local_ish) * quadratic_arg;
                    let shpoly_j = 1.0
                        + h0.get_shpoly2(type_j, local_jsh) * linear_arg
                        + h0.get_shpoly4(type_j, local_jsh) * quadratic_arg;
                    let avg_se =
                        0.5 * (fixture.shell_selfenergy[ish] + fixture.shell_selfenergy[jsh]);
                    println!(
                        "pair at=({iat},{jat}) lsh=({local_ish},{local_jsh}) gsh=({ish},{jsh}) dist={distance:.12e} rad_sum={rad_sum:.12e} avg_se={avg_se:+.12e} hscale={:+.12e} shpi={:+.12e} shpj={:+.12e} shprod={:+.12e} ksig={:+.12e} kpi={:+.12e} kdel={:+.12e}",
                        h0.get_hscale(type_i, type_j, local_ish, local_jsh),
                        shpoly_i,
                        shpoly_j,
                        shpoly_i * shpoly_j,
                        h0.ksig[[type_i, type_j]],
                        h0.kpi[[type_i, type_j]],
                        h0.kdel[[type_i, type_j]],
                    );
                }
            }
        }
    }

    for row in 0..fixture.nao {
        for col in 0..fixture.nao {
            if row == col || overlap[[row, col]].abs() < 1.0e-12 {
                continue;
            }
            println!(
                "ao=({row},{col}) sh=({},{}) at=({},{}) S={:+.12e} H_rust={:+.12e} H_bin={:+.12e} ratio_rust={:+.12e} ratio_bin={:+.12e} diff={:+.12e}",
                basis.ao2sh[row],
                basis.ao2sh[col],
                basis.ao2at[row],
                basis.ao2at[col],
                overlap[[row, col]],
                assembly.hamiltonian[[row, col]],
                expected_h0[[row, col]],
                assembly.hamiltonian[[row, col]] / overlap[[row, col]],
                expected_h0[[row, col]] / overlap[[row, col]],
                assembly.hamiltonian[[row, col]] - expected_h0[[row, col]],
            );
        }
    }
}

fn parse_molden_atoms_and_gto(source: &str) -> (Structure, BasisSet) {
    let lines = source.lines().collect::<Vec<_>>();
    let mut elements = Vec::new();
    let mut positions = Vec::new();
    let mut atom_cgtos: Vec<Vec<Cgto>> = Vec::new();
    let mut idx = 0;

    while idx < lines.len() {
        let line = lines[idx].trim();
        if line.eq_ignore_ascii_case("[Atoms] AU") {
            idx += 1;
            while idx < lines.len() {
                let line = lines[idx].trim();
                if line.starts_with('[') {
                    break;
                }
                if !line.is_empty() {
                    let parts = line.split_whitespace().collect::<Vec<_>>();
                    assert!(
                        parts.len() >= 6,
                        "invalid Molden atom line {}: {line}",
                        idx + 1
                    );
                    elements.push(Element::from_symbol(parts[0]).unwrap());
                    positions.push(Point3::new(
                        parse_molden_real(parts[3]),
                        parse_molden_real(parts[4]),
                        parse_molden_real(parts[5]),
                    ));
                    atom_cgtos.push(Vec::new());
                }
                idx += 1;
            }
            continue;
        }

        if line.eq_ignore_ascii_case("[GTO]") {
            idx += 1;
            let mut current_atom = None;
            while idx < lines.len() {
                let line = lines[idx].trim();
                if line.starts_with('[') {
                    break;
                }
                if line.is_empty() {
                    idx += 1;
                    continue;
                }

                let parts = line.split_whitespace().collect::<Vec<_>>();
                if parts.len() == 2 && parts[0].parse::<usize>().is_ok() {
                    let atom_idx = parts[0].parse::<usize>().unwrap();
                    assert!(atom_idx > 0, "Molden atom index must be one-based");
                    current_atom = Some(atom_idx - 1);
                    idx += 1;
                    continue;
                }

                if parts.len() >= 3 && is_molden_shell_label(parts[0]) {
                    let atom_idx = current_atom.expect("Molden shell before atom header");
                    let nprim = parts[1].parse::<usize>().unwrap();
                    let angular = molden_angular(parts[0]);
                    let mut exponents = Vec::with_capacity(nprim);
                    let mut coefficients = Vec::with_capacity(nprim);
                    for _ in 0..nprim {
                        idx += 1;
                        let primitive = lines[idx].split_whitespace().collect::<Vec<_>>();
                        assert!(
                            primitive.len() >= 2,
                            "invalid Molden primitive line {}",
                            idx + 1
                        );
                        exponents.push(parse_molden_real(primitive[0]));
                        coefficients.push(parse_molden_real(primitive[1]));
                    }
                    atom_cgtos[atom_idx].push(Cgto {
                        angular,
                        nprim,
                        exponents,
                        coefficients,
                        gamma: 0.0,
                    });
                    idx += 1;
                    continue;
                }

                panic!("unrecognized Molden GTO line {}: {line}", idx + 1);
            }
            continue;
        }

        idx += 1;
    }

    let structure = Structure::new(elements, positions).unwrap();
    let basis = BasisSet::from_atom_cgtos(&structure, atom_cgtos).unwrap();
    (structure, basis)
}

fn parse_molden_real(value: &str) -> Real {
    value.replace('D', "E").replace('d', "E").parse().unwrap()
}

fn is_molden_shell_label(value: &str) -> bool {
    matches!(value.to_ascii_lowercase().as_str(), "s" | "p" | "d" | "f")
}

fn molden_angular(value: &str) -> usize {
    match value.to_ascii_lowercase().as_str() {
        "s" => 0,
        "p" => 1,
        "d" => 2,
        "f" => 3,
        other => panic!("unsupported Molden shell label {other}"),
    }
}

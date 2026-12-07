use super::super::*;
use crate::xtb::gxtb;
use crate::xtb::gxtb::{Model, PreparedSystem, ResponseLevel};
use crate::xtb::singlepoint::ScfOptions;
use mctc::io::{read_structure, CoordinateUnit, Structure};
use ndarray::Array2;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy)]
struct RealFixture {
    name: &'static str,
    directory: &'static str,
    xyz: &'static str,
    charge: f64,
    unpaired: usize,
}

const REAL_FIXTURES: [RealFixture; 6] = [
    RealFixture {
        name: "water",
        directory: "water",
        xyz: "water.xyz",
        charge: 0.0,
        unpaired: 0,
    },
    RealFixture {
        name: "methane",
        directory: "methane",
        xyz: "methane.xyz",
        charge: 0.0,
        unpaired: 0,
    },
    RealFixture {
        name: "hydroxyl_radical",
        directory: "hydroxyl_radical",
        xyz: "hydroxyl.xyz",
        charge: 0.0,
        unpaired: 1,
    },
    RealFixture {
        name: "h2s_bent",
        directory: "h2s_bent",
        xyz: "h2s_bent.xyz",
        charge: 0.0,
        unpaired: 0,
    },
    RealFixture {
        name: "nacl_236",
        directory: "nacl_236",
        xyz: "nacl_236.xyz",
        charge: 0.0,
        unpaired: 0,
    },
    RealFixture {
        name: "fecl2_high_spin",
        directory: "fecl2_high_spin",
        xyz: "fecl2.xyz",
        charge: 0.0,
        unpaired: 4,
    },
];

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb")
}

fn prepare_fixture(case: RealFixture) -> (Structure, PreparedSystem) {
    let mut structure = read_structure(
        &fixture_root().join(case.directory).join(case.xyz),
        None,
        CoordinateUnit::Angstrom,
    )
    .unwrap_or_else(|error| panic!("read real fixture {}: {error}", case.name));
    structure.total_charge = case.charge;
    structure.num_unpaired = case.unpaired;
    let model = Model::from_gxtb_tables(&structure)
        .unwrap_or_else(|error| panic!("construct {} g-xTB model: {error}", case.name));
    let translations = Array2::zeros((1, 3));
    let prepared = model
        .prepare_pre_scf_components_with_explicit_translations_for_capability(
            &structure,
            case.charge,
            translations.view(),
            ResponseLevel::Energy,
        )
        .unwrap_or_else(|error| panic!("prepare {} g-xTB pre-SCF graph: {error}", case.name));
    (structure, prepared)
}

fn matrix_reference(matrix: &ndarray::Array2<f64>) -> Vec<f32> {
    matrix.iter().map(|value| *value as f32).collect()
}

fn assert_matrix_gate(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label} extent");
    let mut delta2 = 0.0_f64;
    let mut reference2 = 0.0_f64;
    let mut max_delta = 0.0_f32;
    let mut max_reference = 0.0_f32;
    for (&value, &reference) in actual.iter().zip(expected) {
        assert!(value.is_finite(), "{label} contains non-finite output");
        let delta = value - reference;
        delta2 += f64::from(delta) * f64::from(delta);
        reference2 += f64::from(reference) * f64::from(reference);
        max_delta = max_delta.max(delta.abs());
        max_reference = max_reference.max(reference.abs());
    }
    let relative = delta2.sqrt() / reference2.sqrt().max(1.0e-20);
    let max_tolerance = 6.0e-5 + 1.0e-3 * max_reference;
    assert!(
        relative <= 1.0e-3,
        "{label}: relative Frobenius error {relative:.6e} exceeds 1e-3; max error={max_delta:.6e}"
    );
    assert!(
        max_delta <= max_tolerance,
        "{label}: max error {max_delta:.6e} exceeds {max_tolerance:.6e}"
    );
}

fn assert_symmetric(label: &str, matrix: &[f32], nao: usize) {
    let tolerance = 8.0e-5;
    for row in 0..nao {
        for col in 0..nao {
            let delta = (matrix[row * nao + col] - matrix[col * nao + row]).abs();
            assert!(
                delta <= tolerance,
                "{label} symmetry ({row},{col}) error {delta:.6e} exceeds {tolerance:.6e}"
            );
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn resident_prepared_webgpu_one_readback_matches_six_real_fixtures_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping resident prepared real-fixture WebGPU test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    for case in REAL_FIXTURES {
        let (structure, prepared) = prepare_fixture(case);
        let buffers = context
            .gxtb_prepared_one_electron_buffers_f32(
                &structure,
                &prepared.state,
                &prepared.h0_basis,
                &prepared.acp_basis,
            )
            .unwrap_or_else(|error| panic!("resident WebGPU real fixture {}: {error}", case.name));
        let nao = prepared.h0_basis.nao();
        assert_eq!(buffers.nao, nao, "{} AO dimension", case.name);
        let (actual, _) = context
            .materialize_gxtb_one_electron(&prepared.acp_basis, &buffers)
            .unwrap();
        let actual: Vec<f32> = actual.hamiltonian.iter().map(|&value| value as f32).collect();
        assert_matrix_gate(
            &format!("resident WebGPU real fixture {} one-electron", case.name),
            &actual,
            &matrix_reference(&prepared.one_electron.hamiltonian),
        );
        assert_symmetric(
            &format!("resident WebGPU real fixture {} one-electron", case.name),
            &actual,
            nao,
        );
    }
}

/// A 0.01 Å geometry change exposed a 0.019 eV/Å error in the resident force.
///
/// Both backends run at the default SCF tolerance, so each carries
/// convergence noise of the same order: the default CPU force is already
/// several 1e-3 eV/Å from a tight CPU run, and the 5-iteration GPU restart is
/// 2.3e-2 eV/Å from it (measured on A100). The GPU restart is therefore
/// compared with
/// - the CPU restart at the same default tolerance (measured 5e-3 eV/Å,
///   bound 1e-2), which removes most of the shared noise and still catches a
///   resident-force bug of the 1.9e-2 eV/Å class, and
/// - the tight CPU reference (bound 3e-2), which covers the default-tolerance
///   noise of both runs and fails on gross errors.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn resident_molecular_caffeine_forces_match_cpu_after_geometry_change() {
    use crate::{ElectronicTemperature, Gxtb, StateReuse};
    let structure = read_structure(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench_data/caffeine.xyz"),
        None,
        CoordinateUnit::Angstrom,
    )
    .unwrap();
    let reference_options = ScfOptions {
        energy_tolerance: 1e-10,
        density_tolerance: 1e-8,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    };
    let options = ScfOptions {
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    };
    let prepare_cpu = || Gxtb::default().prepare(structure.clone()).unwrap();
    let mut cpu_tight = prepare_cpu();
    let mut cpu_default = prepare_cpu();
    let mut gpu = Gxtb::default()
        .with_execution(gxtb::scf::ExecutionPolicy::resident_webgpu_required())
        .prepare(structure.clone())
        .unwrap();
    assert!(gpu.gradient(&options).unwrap().energy.convergence.converged);
    cpu_default.gradient(&options).unwrap();
    let mut geometry = structure;
    geometry.positions[1].x += 0.01 / 0.529177210903;
    cpu_tight
        .replace_structure(geometry.clone(), StateReuse::Preserve)
        .unwrap();
    cpu_default
        .replace_structure(geometry.clone(), StateReuse::Preserve)
        .unwrap();
    gpu.replace_structure(geometry, StateReuse::Preserve).unwrap();
    let actual = gpu.gradient(&options).unwrap();
    let tight = cpu_tight.gradient(&reference_options).unwrap();
    let default = cpu_default.gradient(&options).unwrap();
    assert!(tight.energy.convergence.converged && actual.energy.convergence.converged);
    assert!((tight.energy.total - actual.energy.total).abs() < 2e-5);
    let error = |reference: &crate::xtb::GradientResult| {
        reference
            .gradient
            .iter()
            .zip(&actual.gradient)
            .map(|(a, b)| (a - b).abs() * 51.4220674763)
            .fold(0.0_f64, f64::max)
    };
    let (vs_tight, vs_default) = (error(&tight), error(&default));
    eprintln!("CAFFEINE_RESTART_FORCE vs_tight={vs_tight:e} vs_cpu_default={vs_default:e} eV/A");
    assert!(vs_default < 1e-3, "resident force differs from the CPU at equal tolerance: {vs_default:e} eV/Å");
    assert!(vs_tight < 2e-3, "resident force error {vs_tight:e} eV/Å");
}

#[test]
fn molecular_caffeine_cpu_default_force_requires_physical_stationarity() {
    let structure = read_structure(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench_data/caffeine.xyz"),
        None, CoordinateUnit::Angstrom,
    ).unwrap();
    let options = ScfOptions {
        electronic_temperature: crate::ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    };
    let reference_options = ScfOptions { energy_tolerance: 1e-10,
        density_tolerance: 1e-8, ..options.clone() };
    let reference = crate::Gxtb::default().prepare(structure.clone()).unwrap()
        .gradient(&reference_options).unwrap();
    let actual = crate::Gxtb::default().prepare(structure).unwrap().gradient(&options).unwrap();
    assert!(actual.energy.convergence.converged && reference.energy.convergence.converged);
    let error = reference.gradient.iter().zip(actual.gradient.iter())
        .map(|(a,b)| (a-b).abs()*51.4220674763).fold(0.0_f64, f64::max);
    assert!(error < 2e-3, "default CPU force error {error:e} eV/A");
}


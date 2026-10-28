use super::super::*;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::electronic::ElectronicState;
use crate::scf::model::ScfMethodInput;
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::gxtb;
use crate::xtb::gxtb::charge::Expansion;
use crate::xtb::gxtb::multipole::Electrostatics;

use crate::xtb::gxtb::spin::Polarization;
use crate::xtb::gxtb::{Model, PreparedSystem, ResponseLevel};
use crate::xtb::singlepoint::{xtb_singlepoint, ScfOptions};
use mctc::io::{read_structure, CoordinateUnit, Lattice, PeriodicBoundary, Structure};
use nalgebra::Matrix3;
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

fn metric_density_moments(density: &Array2<f64>, overlap: &Array2<f64>) -> [f64; 3] {
    assert_eq!(density.dim(), overlap.dim());
    let ps = density.dot(overlap);
    let ps2 = ps.dot(&ps);
    let ps3 = ps2.dot(&ps);
    [ps.diag().sum(), ps2.diag().sum(), ps3.diag().sum()]
}

fn assert_density_matrix_gate(label: &str, actual: &Array2<f64>, expected: &Array2<f64>) {
    assert_eq!(actual.dim(), expected.dim(), "{label} extent");
    let mut delta2 = 0.0_f64;
    let mut reference2 = 0.0_f64;
    let mut max_delta = 0.0_f64;
    for (&value, &reference) in actual.iter().zip(expected) {
        assert!(value.is_finite(), "{label} contains non-finite output");
        let delta = value - reference;
        delta2 += delta * delta;
        reference2 += reference * reference;
        max_delta = max_delta.max(delta.abs());
    }
    let relative = delta2.sqrt() / reference2.sqrt().max(1.0e-20);
    assert!(
        relative <= 3.0e-2 && max_delta <= 4.0e-2,
        "{label}: native-f32 SCF density relative error {relative:.6e}, max error {max_delta:.6e}"
    );
}

fn assert_population_gate(
    label: &str,
    actual: &ndarray::Array1<f64>,
    expected: &ndarray::Array1<f64>,
    local_tolerance: f64,
) {
    assert_eq!(actual.len(), expected.len(), "{label} extent");
    let mut delta2 = 0.0_f64;
    let mut max_delta = 0.0_f64;
    for (&value, &reference) in actual.iter().zip(expected) {
        assert!(value.is_finite(), "{label} contains non-finite output");
        let delta = value - reference;
        delta2 += delta * delta;
        max_delta = max_delta.max(delta.abs());
    }
    let rms = (delta2 / actual.len().max(1) as f64).sqrt();
    let total_delta = (actual.sum() - expected.sum()).abs();
    assert!(
        max_delta <= local_tolerance && rms <= 0.75 * local_tolerance,
        "{label}: local population max error {max_delta:.6e}, RMS error {rms:.6e}, tolerance {local_tolerance:.6e}"
    );
    assert!(
        total_delta <= 5.0e-4,
        "{label}: conserved total differs by {total_delta:.6e}"
    );
}

fn assert_metric_density_gate(
    label: &str,
    actual: &Array2<f64>,
    expected: &Array2<f64>,
    overlap: &Array2<f64>,
) {
    let actual_moments = metric_density_moments(actual, overlap);
    let expected_moments = metric_density_moments(expected, overlap);
    for order in 0..3 {
        let scale = expected_moments[order].abs().max(1.0);
        let error = (actual_moments[order] - expected_moments[order]).abs();
        assert!(
            error <= 2.0e-3 * scale,
            "{label} metric moment {} mismatch: actual={:.12e}, expected={:.12e}, error={error:.3e}",
            order + 1,
            actual_moments[order],
            expected_moments[order]
        );
    }
}

fn assert_wavefunction_gate(
    label: &str,
    actual: &ElectronicState,
    expected: &ElectronicState,
    overlap: &Array2<f64>,
    allow_degenerate_gauge: bool,
) {
    assert_eq!(
        actual.density.len(),
        expected.density.len(),
        "{label} density channels"
    );
    for (spin, (actual_density, expected_density)) in
        actual.density.iter().zip(&expected.density).enumerate()
    {
        if allow_degenerate_gauge {
            assert_metric_density_gate(
                &format!("{label} density spin {spin}"),
                actual_density,
                expected_density,
                overlap,
            );
        } else {
            assert_density_matrix_gate(
                &format!("{label} density spin {spin}"),
                actual_density,
                expected_density,
            );
        }
    }
    for (name, actual_channels, expected_channels) in [
        ("atomic charge", &actual.qat, &expected.qat),
        ("shell charge", &actual.qsh, &expected.qsh),
    ] {
        assert_eq!(
            actual_channels.len(),
            expected_channels.len(),
            "{label} {name} channels"
        );
        for (channel, (actual_values, expected_values)) in
            actual_channels.iter().zip(expected_channels).enumerate()
        {
            let local_tolerance = if name == "atomic charge" {
                3.0e-2
            } else {
                5.0e-2
            };
            assert_population_gate(
                &format!("{label} {name} channel {channel}"),
                actual_values,
                expected_values,
                local_tolerance,
            );
        }
    }
}

fn assert_f64_tensor_gate(label: &str, actual: Vec<f64>, expected: Vec<f64>) {
    assert_eq!(actual.len(), expected.len(), "{label} extent");
    let mut delta2 = 0.0_f64;
    let mut reference2 = 0.0_f64;
    let mut max_delta = 0.0_f64;
    let mut max_reference = 0.0_f64;
    for (value, reference) in actual.into_iter().zip(expected) {
        assert!(value.is_finite(), "{label} contains non-finite output");
        let delta = value - reference;
        delta2 += delta * delta;
        reference2 += reference * reference;
        max_delta = max_delta.max(delta.abs());
        max_reference = max_reference.max(reference.abs());
    }
    let relative = delta2.sqrt() / reference2.sqrt().max(1.0e-20);
    let max_tolerance = 2.0e-5 + 2.0e-3 * max_reference;
    assert!(
        relative <= 2.0e-3 || max_delta <= 2.0e-5,
        "{label}: relative error {relative:.6e}, max error {max_delta:.6e}"
    );
    assert!(
        max_delta <= max_tolerance,
        "{label}: max error {max_delta:.6e} exceeds {max_tolerance:.6e}"
    );
}

fn assert_gradient_gate(label: &str, actual: &Array2<f64>, expected: &Array2<f64>) {
    assert_eq!(actual.dim(), expected.dim(), "{label} extent");
    let mut delta2 = 0.0_f64;
    let mut reference2 = 0.0_f64;
    let mut max_delta = 0.0_f64;
    for (&value, &reference) in actual.iter().zip(expected) {
        assert!(value.is_finite(), "{label} contains non-finite output");
        let delta = value - reference;
        delta2 += delta * delta;
        reference2 += reference * reference;
        max_delta = max_delta.max(delta.abs());
    }
    let relative = delta2.sqrt() / reference2.sqrt().max(1.0e-12);
    assert!(
        relative <= 8.0e-2 || max_delta <= 5.0e-4,
        "{label}: relative gradient error {relative:.6e}, max error {max_delta:.6e}"
    );
    assert!(
        max_delta <= 5.0e-3,
        "{label}: max gradient error {max_delta:.6e} exceeds 5e-3 Ha/bohr"
    );
    for axis in 0..actual.ncols().min(3) {
        let translational_residual = actual.column(axis).sum().abs();
        assert!(
            translational_residual <= 2.0e-5,
            "{label}: translational residual on axis {axis} is {translational_residual:.6e} Ha/bohr"
        );
    }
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

fn assert_prepared_output(
    prefix: &str,
    actual: &GxtbPreparedOneElectronOutputF32,
    prepared: &PreparedSystem,
) {
    let nao = prepared.h0_basis.nao();
    assert_eq!(actual.nao as usize, nao, "{prefix} AO dimension");
    assert_matrix_gate(
        &format!("{prefix} H_EHT"),
        &actual.h_eht,
        &matrix_reference(&prepared.one_electron.h_eht),
    );
    assert_matrix_gate(
        &format!("{prefix} H_H1"),
        &actual.h_h1_anisotropy,
        &matrix_reference(&prepared.one_electron.h_h1_anisotropy),
    );
    assert_matrix_gate(
        &format!("{prefix} H_ACP"),
        &actual.h_acp,
        &matrix_reference(&prepared.one_electron.h_acp),
    );
    assert_matrix_gate(
        &format!("{prefix} one-electron Hamiltonian"),
        &actual.hamiltonian,
        &matrix_reference(&prepared.one_electron.hamiltonian),
    );
    assert_symmetric(&format!("{prefix} H_EHT"), &actual.h_eht, nao);
    assert_symmetric(&format!("{prefix} H_ACP"), &actual.h_acp, nao);
    assert_symmetric(
        &format!("{prefix} one-electron Hamiltonian"),
        &actual.hamiltonian,
        nao,
    );
}

#[test]
fn prepared_native_f32_matches_six_maintained_real_fixtures() {
    for case in REAL_FIXTURES {
        let (structure, prepared) = prepare_fixture(case);
        let actual = gxtb_prepared_one_electron_f32(&structure, &prepared)
            .unwrap_or_else(|error| panic!("native-f32 real fixture {}: {error}", case.name));
        assert_prepared_output(
            &format!("native-f32 real fixture {}", case.name),
            &actual,
            &prepared,
        );
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn prepared_webgpu_matches_six_maintained_real_fixtures_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping prepared real-fixture WebGPU test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    for case in REAL_FIXTURES {
        let (structure, prepared) = prepare_fixture(case);
        let actual = context
            .gxtb_prepared_one_electron_f32(&structure, &prepared)
            .unwrap_or_else(|error| panic!("WebGPU real fixture {}: {error}", case.name));
        assert_prepared_output(
            &format!("WebGPU real fixture {}", case.name),
            &actual,
            &prepared,
        );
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
        let actual = context
            .gxtb_prepared_one_electron_resident_f32(&structure, &prepared)
            .unwrap_or_else(|error| panic!("resident WebGPU real fixture {}: {error}", case.name));
        let nao = prepared.h0_basis.nao();
        assert_eq!(actual.nao as usize, nao, "{} AO dimension", case.name);
        assert_matrix_gate(
            &format!("resident WebGPU real fixture {} one-electron", case.name),
            &actual.hamiltonian,
            &matrix_reference(&prepared.one_electron.hamiltonian),
        );
        assert_symmetric(
            &format!("resident WebGPU real fixture {} one-electron", case.name),
            &actual.hamiltonian,
            nao,
        );
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn production_webgpu_method_potential_matches_cpu_on_real_fixtures() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping production WebGPU potential parity test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);

    for case in REAL_FIXTURES {
        let (structure, prepared) = prepare_fixture(case);
        let calculator = crate::xtb::gxtb::GxtbSystem::new(
            &structure,
            crate::xtb::gxtb::ResponseLevel::Gradient,
        )
        .unwrap_or_else(|error| panic!("construct potential {} calculator: {error}", case.name));
        let mut wavefunction =
            ElectronicState::new(calculator.basis(), &structure).unwrap_or_else(|error| {
                panic!("construct potential {} wavefunction: {error}", case.name)
            });
        xtb_singlepoint(
            &structure,
            &calculator,
            &mut wavefunction,
            ScfOptions {
                max_iterations: 400,
                ..ScfOptions::default()
            },
        )
        .unwrap_or_else(|error| panic!("converge potential fixture {}: {error}", case.name));

        let coordination_numbers = prepared.state.coordination_numbers().internal();
        let mut cpu_shell = Expansion::from_gxtb_tables_with_translations(
            &structure,
            calculator.basis(),
            coordination_numbers,
            prepared.state.translations(),
        )
        .unwrap_or_else(|error| panic!("CPU shell runtime {}: {error}", case.name));
        let mut gpu_shell = Expansion::from_gxtb_tables_with_translations(
            &structure,
            calculator.basis(),
            coordination_numbers,
            prepared.state.translations(),
        )
        .unwrap_or_else(|error| panic!("GPU shell runtime {}: {error}", case.name));
        let aes = Electrostatics::from_gxtb_tables_with_coordination_numbers(
            &structure,
            coordination_numbers,
        )
        .unwrap_or_else(|error| panic!("AES runtime {}: {error}", case.name));
        let spin = Polarization::from_gxtb_tables(&structure, calculator.basis())
            .unwrap_or_else(|error| panic!("spin runtime {}: {error}", case.name));
        let nspin = wavefunction.nspin.max(1);
        let mut cpu_potential = ScfPotentialScratch::new(&structure, calculator.basis(), nspin);
        let mut gpu_potential = ScfPotentialScratch::new(&structure, calculator.basis(), nspin);

        spin.add_potential_into(&wavefunction, &mut cpu_potential)
            .unwrap_or_else(|error| panic!("CPU spin potential {}: {error}", case.name));
        if structure.natoms > 0 {
            let mut multipole_input = MultipoleInputScratch::default();
            let multipoles = multipole_input
                .prepare(&wavefunction, structure.natoms, 0)
                .unwrap_or_else(|error| panic!("CPU multipoles {}: {error}", case.name));
            aes.accumulate_potential_into(
                &structure,
                multipoles.charges.as_ref(),
                multipoles.dipoles,
                multipoles.quadrupoles_fortran,
                &mut cpu_potential,
                0,
            )
            .unwrap_or_else(|error| panic!("CPU AES potential {}: {error}", case.name));
        }
        cpu_shell
            .add_potential_into(
                &structure,
                calculator.basis(),
                &wavefunction,
                &mut cpu_potential,
            )
            .unwrap_or_else(|error| panic!("CPU shell potential {}: {error}", case.name));

        let mut gpu_multipole_input = MultipoleInputScratch::default();
        crate::xtb::gxtb::scf::webgpu::add_potential(
            &context,
            &aes,
            &mut gpu_shell,
            &spin,
            ScfMethodInput {
                structure: &structure,
                basis: calculator.basis(),
                wavefunction: &wavefunction,
            },
            &mut gpu_potential,
            &mut gpu_multipole_input,
        )
        .unwrap_or_else(|error| panic!("WebGPU method potential {}: {error}", case.name));

        for (name, actual, expected) in [
            (
                "vat",
                gpu_potential.vat.iter().copied().collect(),
                cpu_potential.vat.iter().copied().collect(),
            ),
            (
                "vsh",
                gpu_potential.vsh.iter().copied().collect(),
                cpu_potential.vsh.iter().copied().collect(),
            ),
            (
                "vdp",
                gpu_potential.vdp.iter().copied().collect(),
                cpu_potential.vdp.iter().copied().collect(),
            ),
            (
                "vqp",
                gpu_potential.vqp.iter().copied().collect(),
                cpu_potential.vqp.iter().copied().collect(),
            ),
        ] {
            assert_f64_tensor_gate(
                &format!("production WebGPU potential {} {name}", case.name),
                actual,
                expected,
            );
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn production_required_webgpu_policy_matches_cpu_on_real_fixtures() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping production WebGPU policy test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    drop(context);

    for case in REAL_FIXTURES {
        let (structure, prepared) = prepare_fixture(case);
        let calculator = crate::xtb::gxtb::GxtbSystem::new(
            &structure,
            crate::xtb::gxtb::ResponseLevel::Gradient,
        )
        .unwrap_or_else(|error| panic!("construct production {} calculator: {error}", case.name));
        let mut cpu_wavefunction = ElectronicState::new(calculator.basis(), &structure)
            .unwrap_or_else(|error| panic!("construct CPU {} wavefunction: {error}", case.name));
        let mut gpu_wavefunction = ElectronicState::new(calculator.basis(), &structure)
            .unwrap_or_else(|error| panic!("construct GPU {} wavefunction: {error}", case.name));

        let cpu_settings = ScfOptions {
            max_iterations: 400,
            ..ScfOptions::default()
        };
        let mut gpu_settings = cpu_settings.clone();
        gpu_settings.gxtb_execution = gxtb::scf::ExecutionPolicy {
            one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
            scf: gxtb::scf::IterationPolicy::WebGpuF32Required,
            ..gxtb::scf::ExecutionPolicy::default()
        };
        let cpu = xtb_singlepoint(&structure, &calculator, &mut cpu_wavefunction, cpu_settings)
            .unwrap_or_else(|error| panic!("CPU production fixture {}: {error}", case.name));
        let gpu = xtb_singlepoint(&structure, &calculator, &mut gpu_wavefunction, gpu_settings)
            .unwrap_or_else(|error| panic!("WebGPU production fixture {}: {error}", case.name));

        assert_eq!(
            gpu.converged, cpu.converged,
            "{} convergence state",
            case.name
        );
        let energy_delta = (gpu.energy - cpu.energy).abs();
        let scf_delta = (gpu.scf_energy - cpu.scf_energy).abs();
        assert!(
            energy_delta <= 1.0e-3,
            "{} total-energy delta {energy_delta:.6e} exceeds 1e-3 Ha",
            case.name
        );
        assert!(
            scf_delta <= 1.0e-3,
            "{} SCF-energy delta {scf_delta:.6e} exceeds 1e-3 Ha",
            case.name
        );
        assert_wavefunction_gate(
            &format!("production WebGPU fixture {}", case.name),
            &gpu_wavefunction,
            &cpu_wavefunction,
            &prepared.scf_integrals.overlap,
            case.unpaired > 0,
        );
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn production_fused_hybrid_matches_webgpu_bridge_on_closed_and_open_shell_fixtures() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping production fused-hybrid policy test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    drop(context);

    for case in [REAL_FIXTURES[0], REAL_FIXTURES[2]] {
        let (structure, prepared) = prepare_fixture(case);
        let calculator = crate::xtb::gxtb::GxtbSystem::new(
            &structure,
            crate::xtb::gxtb::ResponseLevel::Gradient,
        )
        .unwrap_or_else(|error| panic!("construct fused {} calculator: {error}", case.name));
        let mut legacy_wavefunction = ElectronicState::new(calculator.basis(), &structure)
            .unwrap_or_else(|error| panic!("construct legacy {} wavefunction: {error}", case.name));
        let mut fused_wavefunction = ElectronicState::new(calculator.basis(), &structure)
            .unwrap_or_else(|error| panic!("construct fused {} wavefunction: {error}", case.name));

        let base = ScfOptions {
            max_iterations: 400,
            ..ScfOptions::default()
        };
        let mut legacy_settings = base.clone();
        legacy_settings.gxtb_execution = gxtb::scf::ExecutionPolicy {
            one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
            scf: gxtb::scf::IterationPolicy::WebGpuF32Required,
            ..gxtb::scf::ExecutionPolicy::default()
        };
        let mut fused_settings = base;
        fused_settings.gxtb_execution = gxtb::scf::ExecutionPolicy {
            one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
            scf: gxtb::scf::IterationPolicy::WebGpuF32FusedHybridRequired,
            ..gxtb::scf::ExecutionPolicy::default()
        };

        let legacy = xtb_singlepoint(
            &structure,
            &calculator,
            &mut legacy_wavefunction,
            legacy_settings,
        )
        .unwrap_or_else(|error| panic!("legacy WebGPU fixture {}: {error}", case.name));
        let fused = xtb_singlepoint(
            &structure,
            &calculator,
            &mut fused_wavefunction,
            fused_settings,
        )
        .unwrap_or_else(|error| panic!("fused WebGPU fixture {}: {error}", case.name));

        assert_eq!(
            fused.converged, legacy.converged,
            "{} convergence",
            case.name
        );
        assert_eq!(
            fused.iterations, legacy.iterations,
            "{} iterations",
            case.name
        );
        let total_delta = (fused.energy - legacy.energy).abs();
        let scf_delta = (fused.scf_energy - legacy.scf_energy).abs();
        assert!(
            total_delta <= 1.0e-6,
            "{} fused total-energy delta {total_delta:.6e} exceeds 1e-6 Ha",
            case.name
        );
        assert!(
            scf_delta <= 1.0e-6,
            "{} fused SCF-energy delta {scf_delta:.6e} exceeds 1e-6 Ha",
            case.name
        );
        assert_wavefunction_gate(
            &format!("fused-hybrid fixture {}", case.name),
            &fused_wavefunction,
            &legacy_wavefunction,
            &prepared.scf_integrals.overlap,
            case.unpaired > 0,
        );
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn production_required_webgpu_analytical_gradients_match_cpu() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping production WebGPU gradient parity test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    drop(context);

    for case in [
        REAL_FIXTURES[0],
        REAL_FIXTURES[2],
        REAL_FIXTURES[3],
        REAL_FIXTURES[5],
    ] {
        let (structure, _) = prepare_fixture(case);
        let calculator = crate::xtb::gxtb::GxtbSystem::new(
            &structure,
            crate::xtb::gxtb::ResponseLevel::Gradient,
        )
        .unwrap_or_else(|error| panic!("construct gradient {} calculator: {error}", case.name));
        let mut cpu_wavefunction = ElectronicState::new(calculator.basis(), &structure)
            .unwrap_or_else(|error| {
                panic!("construct CPU gradient {} wavefunction: {error}", case.name)
            });
        let mut gpu_wavefunction = ElectronicState::new(calculator.basis(), &structure)
            .unwrap_or_else(|error| {
                panic!("construct GPU gradient {} wavefunction: {error}", case.name)
            });
        let cpu_settings = ScfOptions {
            compute_gradient: true,
            max_iterations: 400,
            ..ScfOptions::default()
        };
        let mut gpu_settings = cpu_settings.clone();
        gpu_settings.gxtb_execution = gxtb::scf::ExecutionPolicy {
            one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
            scf: gxtb::scf::IterationPolicy::WebGpuF32Required,
            ..gxtb::scf::ExecutionPolicy::default()
        };
        let cpu = xtb_singlepoint(&structure, &calculator, &mut cpu_wavefunction, cpu_settings)
            .unwrap_or_else(|error| panic!("CPU analytical gradient {}: {error}", case.name));
        let gpu = xtb_singlepoint(&structure, &calculator, &mut gpu_wavefunction, gpu_settings)
            .unwrap_or_else(|error| panic!("WebGPU analytical gradient {}: {error}", case.name));
        assert_eq!(
            gpu.converged, cpu.converged,
            "{} gradient convergence",
            case.name
        );
        assert!(
            (gpu.energy - cpu.energy).abs() <= 1.0e-3,
            "{} gradient-state energy delta is {:.6e} Ha",
            case.name,
            (gpu.energy - cpu.energy).abs()
        );
        let cpu_gradient = cpu
            .gradient
            .as_ref()
            .unwrap_or_else(|| panic!("CPU gradient missing for {}", case.name));
        let gpu_gradient = gpu
            .gradient
            .as_ref()
            .unwrap_or_else(|| panic!("WebGPU gradient missing for {}", case.name));
        assert_gradient_gate(
            &format!("production WebGPU analytical gradient {}", case.name),
            gpu_gradient,
            cpu_gradient,
        );
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn production_webgpu_iterative_analytical_gradient_matches_central_difference() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping WebGPU analytical-gradient finite difference: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    drop(context);

    let case = REAL_FIXTURES[0];
    let (structure, _) = prepare_fixture(case);
    let execution = gxtb::scf::ExecutionPolicy {
        one_electron: gxtb::scf::OneElectronPolicy::CpuF64,
        scf: gxtb::scf::IterationPolicy::WebGpuF32Required,
        ..gxtb::scf::ExecutionPolicy::default()
    };
    let calculator =
        crate::xtb::gxtb::GxtbSystem::new(&structure, crate::xtb::gxtb::ResponseLevel::Gradient)
            .unwrap();
    let mut wavefunction = ElectronicState::new(calculator.basis(), &structure).unwrap();
    let analytical_result = xtb_singlepoint(
        &structure,
        &calculator,
        &mut wavefunction,
        ScfOptions {
            compute_gradient: true,
            max_iterations: 400,
            gxtb_execution: execution,
            ..ScfOptions::default()
        },
    )
    .expect("required WebGPU iterative analytical gradient");
    let analytical = analytical_result
        .gradient
        .as_ref()
        .expect("required WebGPU analytical gradient is present")[[1, 0]];

    assert!(!wavefunction.xmat.is_empty());
    let weighted_density = &wavefunction.xmat[0];
    assert!(weighted_density.iter().all(|value| value.is_finite()));
    assert!(weighted_density.iter().any(|value| value.abs() > 1.0e-8));
    for row in 0..weighted_density.nrows() {
        for col in 0..weighted_density.ncols() {
            assert!(
                (weighted_density[[row, col]] - weighted_density[[col, row]]).abs() <= 2.0e-5,
                "WebGPU energy-weighted density is asymmetric at ({row},{col})"
            );
        }
    }

    let step = 1.0e-3;
    let displaced_energy = |delta: f64| {
        let mut displaced = structure.clone();
        displaced.positions[1].x += delta;
        let displaced_calculator = crate::xtb::gxtb::GxtbSystem::new(
            &displaced,
            crate::xtb::gxtb::ResponseLevel::Gradient,
        )
        .unwrap();
        let mut displaced_wavefunction =
            ElectronicState::new(displaced_calculator.basis(), &displaced).unwrap();
        xtb_singlepoint(
            &displaced,
            &displaced_calculator,
            &mut displaced_wavefunction,
            ScfOptions {
                max_iterations: 400,
                gxtb_execution: execution,
                ..ScfOptions::default()
            },
        )
        .unwrap_or_else(|error| panic!("WebGPU displaced water energy at {delta:+.3e}: {error}"))
        .energy
    };
    let numerical = (displaced_energy(step) - displaced_energy(-step)) / (2.0 * step);
    let error = (analytical - numerical).abs();
    eprintln!(
        "WebGPU water H(1)-x analytical={analytical:.12e} numerical={numerical:.12e} error={error:.6e} Ha/bohr"
    );
    assert!(
        error <= 2.0e-4,
        "WebGPU water H(1)-x analytical-gradient error {error:.6e} exceeds 2e-4 Ha/bohr"
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn production_webgpu_policy_has_explicit_gradient_fallback_and_periodic_boundary() {
    let case = REAL_FIXTURES[0];
    let (structure, _) = prepare_fixture(case);
    let calculator =
        crate::xtb::gxtb::GxtbSystem::new(&structure, crate::xtb::gxtb::ResponseLevel::Gradient)
            .unwrap();
    let required_execution = gxtb::scf::ExecutionPolicy {
        one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
        scf: gxtb::scf::IterationPolicy::WebGpuF32Required,
        ..gxtb::scf::ExecutionPolicy::default()
    };

    let mut fallback_wavefunction = ElectronicState::new(calculator.basis(), &structure).unwrap();
    let fallback = xtb_singlepoint(
        &structure,
        &calculator,
        &mut fallback_wavefunction,
        ScfOptions {
            compute_gradient: true,
            gxtb_execution: gxtb::scf::ExecutionPolicy {
                one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32WithCpuFallback,
                scf: gxtb::scf::IterationPolicy::WebGpuF32WithCpuFallback,
                ..gxtb::scf::ExecutionPolicy::default()
            },
            ..ScfOptions::default()
        },
    )
    .expect("explicit gradient fallback must complete analytically");
    assert!(fallback.gradient.is_some());

    let periodic_structure = structure.clone().with_lattice(
        Lattice::new(Matrix3::identity() * 18.0),
        PeriodicBoundary::Bulk,
    );
    let periodic_calculator = crate::xtb::gxtb::GxtbSystem::new(
        &periodic_structure,
        crate::xtb::gxtb::ResponseLevel::Gradient,
    )
    .unwrap();
    let mut periodic_wavefunction =
        ElectronicState::new(periodic_calculator.basis(), &periodic_structure).unwrap();
    let periodic_error = xtb_singlepoint(
        &periodic_structure,
        &periodic_calculator,
        &mut periodic_wavefunction,
        ScfOptions {
            gxtb_execution: required_execution,
            ..ScfOptions::default()
        },
    )
    .expect_err("required finite WebGPU execution must reject periodic structures");
    assert!(periodic_error
        .to_string()
        .contains("finite structures only"));
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn finite_gxtb_required_webgpu_scf_analytical_gradient_matches_cpu() {
    let case = REAL_FIXTURES[0];
    let (structure, _) = prepare_fixture(case);
    let calculator =
        crate::xtb::gxtb::GxtbSystem::new(&structure, crate::xtb::gxtb::ResponseLevel::Gradient)
            .unwrap();
    let required_execution = gxtb::scf::ExecutionPolicy {
        scf: gxtb::scf::IterationPolicy::WebGpuF32Required,
        ..gxtb::scf::ExecutionPolicy::default()
    };

    let mut fallback_wavefunction = ElectronicState::new(calculator.basis(), &structure).unwrap();
    let fallback = xtb_singlepoint(
        &structure,
        &calculator,
        &mut fallback_wavefunction,
        ScfOptions {
            compute_gradient: true,
            gxtb_execution: gxtb::scf::ExecutionPolicy {
                scf: gxtb::scf::IterationPolicy::WebGpuF32Required,
                ..gxtb::scf::ExecutionPolicy::default()
            },
            ..ScfOptions::default()
        },
    )
    .expect("explicit gradient fallback must complete analytically");
    assert!(fallback.gradient.is_some());

    let periodic_structure = structure.clone().with_lattice(
        Lattice::new(Matrix3::identity() * 18.0),
        PeriodicBoundary::Bulk,
    );
    let periodic_calculator = crate::xtb::gxtb::GxtbSystem::new(
        &periodic_structure,
        crate::xtb::gxtb::ResponseLevel::Gradient,
    )
    .unwrap();
    let mut periodic_wavefunction =
        ElectronicState::new(periodic_calculator.basis(), &periodic_structure).unwrap();
    let periodic_error = xtb_singlepoint(
        &periodic_structure,
        &periodic_calculator,
        &mut periodic_wavefunction,
        ScfOptions {
            gxtb_execution: required_execution,
            ..ScfOptions::default()
        },
    )
    .expect_err("required finite WebGPU execution must reject periodic structures");
    assert!(periodic_error
        .to_string()
        .contains("finite structures only"));
}

/// The molecular resident route used to stop on historical mixed-Fock criteria
/// without checking the physical F[P] orbital gradient or metric. A 0.01 A
/// displacement in caffeine exposed forces off by 0.019 eV/A while energy and
/// the historical convergence flag both passed. The CPU reference is checked
/// against independent total-energy finite differences at two step sizes.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn resident_molecular_caffeine_forces_follow_stationary_energy_after_geometry_change() {
    use crate::{ElectronicTemperature, Gxtb, StateReuse};
    let structure = read_structure(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench_data/caffeine.xyz"),
        None, CoordinateUnit::Angstrom,
    ).unwrap();
    let reference_options = ScfOptions {
        energy_threshold: 1e-10, density_threshold: 1e-8,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    };
    let options = ScfOptions {
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    };
    let mut cpu = Gxtb::default().prepare(structure.clone()).unwrap();
    let mut gpu = Gxtb::default().with_execution(gxtb::scf::ExecutionPolicy {
        one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
        scf: gxtb::scf::IterationPolicy::WebGpuF32ResidentScfRequired,
    }).prepare(structure.clone()).unwrap();
    for stage in 0..2 {
        if stage == 1 {
            let mut geometry = structure.clone();
            geometry.positions[1].x += 0.01 / 0.529177210903;
            cpu.replace_structure(geometry.clone(), StateReuse::Preserve).unwrap();
            gpu.replace_structure(geometry, StateReuse::Preserve).unwrap();
        }
        let actual = gpu.gradient(&options).unwrap();
        // The cold call establishes the retained state; the regression is the
        // following geometry change, independently qualified below.
        if stage == 0 { assert!(actual.energy.convergence.converged); continue; }
        let reference = cpu.gradient(&reference_options).unwrap();
        assert!(reference.energy.convergence.converged && actual.energy.convergence.converged,
            "stage {stage}: a force requires a stationary electronic solution");
        assert!((reference.energy.total - actual.energy.total).abs() < 2e-5);
        let error = reference.gradient.iter().zip(actual.gradient.iter())
            .map(|(a,b)| (a-b).abs() * 51.4220674763).fold(0.0_f64, f64::max);
        assert!(error < 2e-3, "stage {stage}: resident force error {error:e} eV/A");
        // Independent CPU total-energy central differences at h=0.001 and
        // 0.0005 A: -0.03125081792181103 and -0.03125055480993556 Ha/Bohr.
        // Full regeneration is a release audit; keeping its captured oracle
        // here avoids four extra SCF builds in the bounded maintained test.
        for derivative in [-0.03125081792181103, -0.03125055480993556] {
            assert!((derivative-reference.gradient[[2,1]]).abs()*51.4220674763 < 1e-4);
            assert!((derivative-actual.gradient[[2,1]]).abs()*51.4220674763 < 2e-3);
        }
    }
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
    let reference_options = ScfOptions { energy_threshold: 1e-10,
        density_threshold: 1e-8, ..options.clone() };
    let reference = crate::Gxtb::default().prepare(structure.clone()).unwrap()
        .gradient(&reference_options).unwrap();
    let actual = crate::Gxtb::default().prepare(structure).unwrap().gradient(&options).unwrap();
    assert!(actual.energy.convergence.converged && reference.energy.convergence.converged);
    let error = reference.gradient.iter().zip(actual.gradient.iter())
        .map(|(a,b)| (a-b).abs()*51.4220674763).fold(0.0_f64, f64::max);
    assert!(error < 2e-3, "default CPU force error {error:e} eV/A");
}

/// Manual component-level accuracy probe for a caller-supplied finite g-xTB geometry.
///
/// Run with, for example:
/// `TB_GXTB_ACCURACY_GEOMETRY=/path/to/input.xyz \
///  cargo test -p tb --features webgpu accuracy_audit_external_geometry_component_errors \
///  --release --offline -- --ignored --nocapture`
#[test]
#[ignore = "manual native-f32 component accuracy audit"]
#[cfg(not(target_arch = "wasm32"))]
fn accuracy_audit_external_geometry_component_errors() {
    use serde_json::json;
    use std::env;

    let geometry = env::var("TB_GXTB_ACCURACY_GEOMETRY")
        .expect("TB_GXTB_ACCURACY_GEOMETRY must name an XYZ geometry");
    let charge = env::var("TB_GXTB_ACCURACY_CHARGE")
        .ok()
        .map(|value| value.parse::<f64>().expect("parse TB_GXTB_ACCURACY_CHARGE"))
        .unwrap_or(0.0);
    let unpaired = env::var("TB_GXTB_ACCURACY_UNPAIRED")
        .ok()
        .map(|value| {
            value
                .parse::<usize>()
                .expect("parse TB_GXTB_ACCURACY_UNPAIRED")
        })
        .unwrap_or(0);

    let mut structure = read_structure(Path::new(&geometry), None, CoordinateUnit::Angstrom)
        .unwrap_or_else(|error| panic!("read accuracy-audit geometry {geometry}: {error}"));
    structure.total_charge = charge;
    structure.num_unpaired = unpaired;
    let model = Model::from_gxtb_tables(&structure)
        .unwrap_or_else(|error| panic!("construct accuracy-audit model: {error}"));
    let translations = Array2::zeros((1, 3));
    let prepared = model
        .prepare_pre_scf_components_with_explicit_translations_for_capability(
            &structure,
            charge,
            translations.view(),
            ResponseLevel::Energy,
        )
        .unwrap_or_else(|error| panic!("prepare accuracy-audit system: {error}"));

    let context = WebGpuContext::request_blocking()
        .unwrap_or_else(|error| panic!("request accuracy-audit WebGPU context: {error}"));
    let actual = context
        .gxtb_prepared_one_electron_f32(&structure, &prepared)
        .unwrap_or_else(|error| panic!("execute accuracy-audit one-electron graph: {error}"));

    let calculator =
        crate::xtb::gxtb::GxtbSystem::new(&structure, crate::xtb::gxtb::ResponseLevel::Gradient)
            .unwrap_or_else(|error| panic!("construct accuracy-audit calculator: {error}"));
    let mut wavefunction = ElectronicState::new(calculator.basis(), &structure)
        .unwrap_or_else(|error| panic!("construct accuracy-audit wavefunction: {error}"));
    let result = xtb_singlepoint(
        &structure,
        &calculator,
        &mut wavefunction,
        ScfOptions {
            max_iterations: 400,
            ..ScfOptions::default()
        },
    )
    .unwrap_or_else(|error| panic!("converge accuracy-audit CPU reference: {error}"));
    assert!(
        result.converged,
        "accuracy-audit CPU reference did not converge"
    );

    let nao = calculator.basis().nao;
    let mut density = Array2::<f64>::zeros((nao, nao));
    for channel in &wavefunction.density {
        density += channel;
    }

    let matrix_stats = |name: &str, values: &[f32], reference: &Array2<f64>| {
        assert_eq!(values.len(), reference.len(), "{name} extent");
        let mut error2 = 0.0_f64;
        let mut reference2 = 0.0_f64;
        let mut max_abs = 0.0_f64;
        let mut density_weighted = 0.0_f64;
        let mut density_weighted_abs = 0.0_f64;
        for row in 0..nao {
            for col in 0..nao {
                let delta = f64::from(values[row * nao + col]) - reference[[row, col]];
                error2 += delta * delta;
                reference2 += reference[[row, col]] * reference[[row, col]];
                max_abs = max_abs.max(delta.abs());
                let weighted = density[[col, row]] * delta;
                density_weighted += weighted;
                density_weighted_abs += weighted.abs();
            }
        }
        json!({
            "component": name,
            "max_abs_hartree": max_abs,
            "rms_hartree": (error2 / values.len().max(1) as f64).sqrt(),
            "relative_frobenius": error2.sqrt() / reference2.sqrt().max(1.0e-300),
            "density_weighted_signed_hartree": density_weighted,
            "density_weighted_absolute_hartree": density_weighted_abs,
        })
    };

    let report = json!({
        "geometry": geometry,
        "charge": charge,
        "unpaired": unpaired,
        "natoms": structure.natoms,
        "nao": nao,
        "nsh": calculator.basis().nsh,
        "cpu_energy_hartree": result.energy,
        "cpu_iterations": result.iterations,
        "components": [
            matrix_stats("h_eht", &actual.h_eht, &prepared.one_electron.h_eht),
            matrix_stats(
                "h_h1_anisotropy",
                &actual.h_h1_anisotropy,
                &prepared.one_electron.h_h1_anisotropy,
            ),
            matrix_stats("h_acp", &actual.h_acp, &prepared.one_electron.h_acp),
            matrix_stats(
                "one_electron_total",
                &actual.hamiltonian,
                &prepared.one_electron.hamiltonian,
            ),
        ],
    });
    eprintln!("GXTB_NATIVE_F32_COMPONENT_AUDIT {}", report);
}

//! Periodic resident acceptance: CPU physical oracle and device-owned recurrence.
#[path = "pbc_stress_physical_tests.rs"]
mod physical_stress_tests;

use crate::xtb::gxtb;
use crate::xtb::gxtb::ResponseLevel;
use crate::xtb::{Gxtb, GxtbCalculation, ScfOptions, StateReuse};
use mctc::io::{read_structure, CoordinateUnit, Structure};

fn tio2() -> Structure {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity_systems/TiO2_rutile.poscar");
    read_structure(&path, None, CoordinateUnit::Angstrom).expect("periodic TiO2 fixture")
}

fn certify_state(gpu: &GxtbCalculation, cpu: &GxtbCalculation, options: &ScfOptions) {
    let state = gpu.state().unwrap().expect("periodic public state");
    let before = gpu.gpu_telemetry().unwrap();
    assert!(std::ptr::eq(state, gpu.state().unwrap().unwrap()));
    assert_eq!(gpu.gpu_telemetry().unwrap().delta_since(before).readback_bytes, 0);
    let ledger = cpu.fixed_density_full_ledger_from_density(state.density[0].view(), options)
        .expect("independent periodic f64 Fock from accepted GPU density");
    let fock = &ledger.matrices.hamiltonian.as_ref().unwrap()[0];
    let overlap = gpu.overlap().unwrap();
    let coefficients = &state.coeff[0];
    let n = coefficients.ncols();
    let sc = overlap.dot(coefficients);
    let residual = fock.dot(coefficients) - &sc * &state.emo[0];
    let metric = coefficients.t().dot(&sc) - ndarray::Array2::<f64>::eye(n);
    let occupied = state.nel[0].round() as usize;
    let co = coefficients.slice(ndarray::s![.., ..occupied]);
    let projector = 2.0 * co.dot(&co.t()) - &state.density[0];
    let max_abs = |a: &ndarray::Array2<f64>| a.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let r = max_abs(&residual);
    let m = max_abs(&metric);
    let p = max_abs(&projector);
    let electrons = state.density[0].iter().zip(overlap.t().iter())
        .map(|(&p, &s)| p * s).sum::<f64>();
    let charge = (electrons - state.nel.iter().sum::<f64>()).abs();
    eprintln!("PBC_CANONICAL n={n} residual={r:e} metric={m:e} projector={p:e} electrons={charge:e}");
    assert!(residual.iter().chain(metric.iter()).chain(projector.iter())
        .chain(state.emo[0].iter()).all(|value| value.is_finite()));
    assert!(r <= 2.0e-5 && m <= 2.0e-6 && p <= 2.0e-6 && charge <= 5.0e-5);
    assert!(state.emo[0].windows(2).into_iter().all(|pair| pair[0] <= pair[1]));
}

fn resident_method() -> Gxtb {
    Gxtb::default()
        .with_response_level(ResponseLevel::Energy)
        .with_execution(gxtb::scf::ExecutionPolicy::resident_webgpu_required())
}

#[test]
fn periodic_resident_gradient_and_stress_match_cpu() {
    let mut structure = tio2();
    structure.positions[2].x += 0.037;
    structure.positions[4].y -= 0.021;
    let options = ScfOptions::default();
    let radii = [2.0, 2.5];
    let mut cpu = Gxtb::default()
        .with_gamma_exchange_truncation(radii[0], radii[1])
        .unwrap()
        .prepare(structure.clone())
        .unwrap();
    let reference = cpu.gradient(&options).expect("CPU periodic analytical response");
    assert!(reference.energy.convergence.converged);
    assert!(reference.gradient.iter().any(|g| g.abs() > 1.0e-4), "non-vacuous force oracle");
    let mut gpu = resident_method()
        .with_gamma_exchange_truncation(radii[0], radii[1])
        .unwrap()
        .with_response_level(ResponseLevel::NuclearDerivatives)
        .prepare(structure)
        .expect("resident periodic response preparation");
    let actual = gpu.gradient(&options).expect("resident periodic response");
    assert!(actual.energy.convergence.converged);
    let max_error = |a: &ndarray::Array2<f64>, b: &ndarray::Array2<f64>| {
        assert_eq!(a.dim(), b.dim());
        assert!(a.iter().chain(b.iter()).all(|x| x.is_finite()));
        a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
    };
    let dg = max_error(&actual.gradient, &reference.gradient);
    let ds = max_error(actual.stress.as_ref().expect("GPU stress"), reference.stress.as_ref().expect("CPU stress"));
    assert!(dg < 3.0e-5 && ds < 1.0e-4, "periodic response mismatch: gradient={dg:e} stress={ds:e}");
    gpu.reset_state();
    let before = gpu.gpu_telemetry().unwrap();
    let repeated = gpu.gradient(&options).expect("reset resident response");
    let io = gpu.gpu_telemetry().unwrap().delta_since(before);
    assert_eq!(actual.gradient, repeated.gradient);
    assert_eq!(actual.stress, repeated.stress);
    assert_eq!(io.device_requests, 0);
    assert_eq!(io.pipeline_compilations, 0);
    assert_eq!(io.buffer_allocations, 0);
    assert!(io.readback_bytes < (gpu.basis().nao().pow(2) * size_of::<f32>()) as u64,
        "response must not download square electronic matrices: {io:?}");
    let memory = gpu.gpu_response_storage_bytes().expect("prepared response footprint");
    let restarted = gpu.gradient(&options).expect("same-device gradient restart");
    assert!(max_error(&restarted.gradient, &reference.gradient) < 3.0e-5);
    assert!(max_error(restarted.stress.as_ref().unwrap(), reference.stress.as_ref().unwrap()) < 1.0e-4);
    assert_eq!(gpu.gpu_response_storage_bytes(), Some(memory));
    let before = gpu.gpu_telemetry().unwrap();
    certify_state(&gpu, &cpu, &options);
    assert!(gpu.gpu_telemetry().unwrap().delta_since(before).readback_bytes
        >= (2 * gpu.basis().nao().pow(2) * size_of::<f32>()) as u64,
        "explicit state observation must materialize its requested AO matrices");
    let after_observation = gpu.gradient(&options).expect("gradient after explicit state observation");
    assert!(max_error(&after_observation.gradient, &reference.gradient) < 3.0e-5);
}


//! Hardware-required regression tests for the opt-in revgxtb WGSL backend.
#![cfg(feature = "webgpu")]

#[path = "revgxtb_webgpu/budget.rs"]
mod budget;
#[path = "revgxtb_webgpu/full_timing.rs"]
mod full_timing;
#[path = "revgxtb_webgpu/resident.rs"]
mod resident;
#[path = "revgxtb_webgpu/timing.rs"]
mod timing;

use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::xtb::{Gxtb, RevGxtb, RevGxtbSpace, ScfOptions};

fn options() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 200,
        ..Default::default()
    }
}

fn max_error(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn revgxtb_webgpu_water_gradient() {
    let mol = Structure::new(
        vec![Element::Oxygen, Element::H, Element::H],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.43, 1.107),
            Point3::new(0.0, -1.43, 1.107),
        ],
    )
    .unwrap();
    let opts = options();
    let mut native = Gxtb::default().prepare(mol).unwrap();
    assert!(native.energy(&opts).unwrap().convergence.converged);
    let state = native.state().unwrap().unwrap();
    let cpu_space = RevGxtbSpace::from_native(&native, &[1.0], 0).unwrap();
    assert!(cpu_space.physical.webgpu_adapter_name().is_none());
    let gpu_space = cpu_space
        .clone()
        .with_webgpu()
        .expect("hardware WebGPU required");
    eprintln!(
        "revgxtb adapter: {}",
        gpu_space.physical.webgpu_adapter_name().unwrap()
    );
    let cpu = RevGxtb::prepare_from_space(&native, &opts, state, &cpu_space).unwrap();
    let gpu = RevGxtb::prepare_from_space(&native, &opts, state, &gpu_space).unwrap();
    let x: Vec<_> = (0..cpu.dimension())
        .map(|i| 0.015 * ((i + 1) as f64).sin())
        .collect();
    let field = Some(&cpu_space.dipoles[2]);
    let reference = cpu.evaluate(&x, field).unwrap();
    let actual = gpu.evaluate(&x, field).unwrap();
    let de = (reference.energy_hartree - actual.energy_hartree).abs();
    let dg = max_error(&reference.gradient, &actual.gradient);
    eprintln!("water CPU/GPU |dE|={de:.3e} Ha, max|dgradient|={dg:.3e}");
    assert!(de < 1e-9);
    assert!(dg < 1e-8);
    assert!(actual.gradient.iter().any(|g| g.abs() > 1e-3));
    assert_eq!(reference.density, actual.density);
    // The probe contraction now executes on GPU with a different reduction order.
    assert!(
        (reference.probe_energy_hartree - actual.probe_energy_hartree).abs()
            < 8.0 * f64::EPSILON * (1.0 + reference.probe_energy_hartree.abs())
    );
    let repeat = gpu.evaluate(&x, field).unwrap();
    assert!((repeat.energy_hartree - actual.energy_hartree).abs() < 1e-12);
    let mut retained = vec![0.0; gpu.dimension()];
    retained[0] = 0.025;
    assert_eq!(
        gpu.evaluate(&retained, None)
            .unwrap()
            .external_increment_hartree,
        0.0
    );
    // Clones share geometry, while each evaluation keeps its own transient buffers.
    let cloned_space = gpu_space.clone().with_webgpu().unwrap();
    let cloned = RevGxtb::prepare_from_space(&native, &opts, state, &cloned_space).unwrap();
    assert!(
        (cloned.evaluate(&x, field).unwrap().energy_hartree - actual.energy_hartree).abs() < 1e-12
    );
}

#[test]
fn revgxtb_webgpu_minimum_ccsdt() {
    let mol = Structure::new(
        vec![Element::H, Element::H],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 1.4)],
    )
    .unwrap();
    let opts = options();
    let mut native = Gxtb::default().prepare(mol).unwrap();
    assert!(native.energy(&opts).unwrap().convergence.converged);
    let state = native.state().unwrap().unwrap();
    let cpu_space = RevGxtbSpace::from_native(&native, &[1.0], 0).unwrap();
    let gpu_space = cpu_space
        .clone()
        .with_webgpu()
        .expect("hardware WebGPU required");
    let cpu = RevGxtb::prepare_from_space(&native, &opts, state, &cpu_space).unwrap();
    let gpu = RevGxtb::prepare_from_space(&native, &opts, state, &gpu_space).unwrap();
    let initial = vec![0.0; cpu.dimension()];
    let (xc, ec, ic) = cpu.minimize(&initial, None, 1e-5, 50).unwrap();
    let (xg, eg, ig) = gpu.minimize(&initial, None, 1e-5, 50).unwrap();
    let de = (ec.energy_hartree - eg.energy_hartree).abs();
    let dp = max_error(
        ec.density.as_slice().unwrap(),
        eg.density.as_slice().unwrap(),
    );
    eprintln!("H2 CPU/GPU minimum |dE|={de:.3e} Ha, max|dP|={dp:.3e}, iterations={ic}/{ig}");
    assert!(de < 1e-8);
    assert!(dp < 1e-7);
    assert!(max_error(&xc, &xg) < 1e-7);
    let uncorrected = gpu.evaluate(&xg, None).unwrap();
    assert!(
        (eg.energy_hartree - uncorrected.energy_hartree).abs() > 1e-6,
        "default RCCSD(T) correction must remain enabled"
    );
}

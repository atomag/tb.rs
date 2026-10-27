#![cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use dftd4::{
    charges::Eeq2019State,
    webgpu::{GpuD4Context, GpuEeq2019},
    Element, Point3, Structure,
};
use std::sync::Arc;

fn fixture(n: usize) -> Structure {
    let atoms = [
        Element::Carbon,
        Element::Oxygen,
        Element::Nitrogen,
        Element::Hydrogen,
    ];
    let mut s = Structure::new(
        (0..n).map(|i| atoms[i % 4]).collect(),
        (0..n)
            .map(|i| {
                Point3::new(
                    3.1 * (i % 8) as f64,
                    3.3 * ((i / 8) % 8) as f64,
                    3.7 * (i / 64) as f64,
                )
            })
            .collect(),
    )
    .unwrap();
    s.total_charge = 0.2;
    s
}
fn test_case(ctx: Arc<GpuD4Context>, n: usize) {
    let s = fixture(n);
    let reference = Eeq2019State::new(&s, s.total_charge).unwrap();
    let mut gpu = GpuEeq2019::new(ctx, &s).unwrap();
    let q = gpu.solve_charges().unwrap().to_vec();
    let err = q
        .iter()
        .zip(reference.charges())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let total = q.iter().sum::<f64>();
    eprintln!(
        "GPU_EEQ_CHARGES n={n} max_abs_error={err:e} sum={total} retained={}B",
        gpu.allocated_bytes()
    );
    assert!((total - s.total_charge).abs() < 1e-5);
    assert!(err < 2e-4, "GPU EEQ f32 charge inaccurate: {err}");
    let potential: Vec<_> = (0..n).map(|i| 0.004 * ((i % 7) as f64 - 3.0)).collect();
    let (gradient, virial) = gpu.contract_response(&potential).unwrap();
    let reference_response = reference.contract_response(&potential).unwrap();
    let gerr = gradient
        .iter()
        .zip(&reference_response.gradient)
        .flat_map(|(g, v)| (0..3).map(move |k| (g[k] - v[k]).abs()))
        .fold(0.0_f64, f64::max);
    let verr = (0..3)
        .flat_map(|a| (0..3).map(move |b| (virial[a][b] - reference_response.virial[(a, b)]).abs()))
        .fold(0.0_f64, f64::max);
    eprintln!("GPU_EEQ_RESPONSE n={n} gradient_max={gerr:e} virial_max={verr:e}");
    assert!(gerr < 3e-4, "gradient error {gerr:e}");
    assert!(verr < 3e-4, "virial error {verr:e}");
}
#[test]
fn molecular_charge_and_adjoint_gpu_match_f64() {
    let ctx = pollster::block_on(GpuD4Context::request()).unwrap();
    for n in [3, 65, 256] {
        test_case(ctx.clone(), n);
    }
}

#[test]
#[ignore = "large CPU/GPU oracle: run in release mode"]
fn large_molecular_charge_and_adjoint_gpu_match_f64() {
    let ctx = pollster::block_on(GpuD4Context::request()).unwrap();
    for n in [512, 1025] {
        test_case(ctx.clone(), n);
    }
}

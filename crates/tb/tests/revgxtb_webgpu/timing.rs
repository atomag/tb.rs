use super::*;
use std::time::Instant;

#[test]
#[ignore = "opt-in hardware timing; no speed claim is inferred from correctness"]
fn benchmark_revgxtb_webgpu_matched() {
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
    for level in [0, 1, 2] {
        let t = Instant::now();
        let cpu_space = RevGxtbSpace::from_native(&native, &[1.0], level).unwrap();
        let preparation = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let gpu_space = cpu_space
            .clone()
            .with_webgpu()
            .expect("hardware WebGPU required");
        let activation = t.elapsed().as_secs_f64();
        let cpu = RevGxtb::prepare_from_space(&native, &opts, state, &cpu_space).unwrap();
        let gpu = RevGxtb::prepare_from_space(&native, &opts, state, &gpu_space).unwrap();
        let mut x = vec![0.0; cpu.dimension()];
        for (i, value) in x[cpu.retained_dimension()..].iter_mut().enumerate() {
            *value = 0.015 * ((i + 1) as f64).sin();
        }
        cpu.evaluate(&x, None).unwrap();
        gpu.evaluate(&x, None).unwrap();
        let mut cpu_times = Vec::new();
        let mut gpu_times = Vec::new();
        let mut energy_error = 0.0_f64;
        let mut gradient_error = 0.0_f64;
        for repeat in 0..7 {
            x[cpu.retained_dimension()] += 0.001;
            let mut run_cpu = || {
                let t = Instant::now();
                let result = cpu.evaluate(&x, None).unwrap();
                cpu_times.push(t.elapsed().as_secs_f64());
                result
            };
            let mut run_gpu = || {
                let t = Instant::now();
                let result = gpu.evaluate(&x, None).unwrap();
                gpu_times.push(t.elapsed().as_secs_f64());
                result
            };
            let (reference, actual) = if repeat % 2 == 0 {
                (run_cpu(), run_gpu())
            } else {
                let actual = run_gpu();
                (run_cpu(), actual)
            };
            energy_error =
                energy_error.max((reference.energy_hartree - actual.energy_hartree).abs());
            gradient_error = gradient_error.max(max_error(&reference.gradient, &actual.gradient));
        }
        assert!(energy_error < 1e-9);
        assert!(gradient_error < 1e-8);
        cpu_times.sort_by(f64::total_cmp);
        gpu_times.sort_by(f64::total_cmp);
        eprintln!("MATCHED_WARM water level={level} nao={} prepare_ms={:.3} gpu_enable_ms={:.3} cpu_ms={:.3} gpu_ms={:.3} speedup={:.3} max_dE={energy_error:.3e} max_dgradient={gradient_error:.3e}",
            cpu_space.physical.dimension(), 1000.0*preparation, 1000.0*activation,
            1000.0*cpu_times[3], 1000.0*gpu_times[3], cpu_times[3]/gpu_times[3]);
    }
}

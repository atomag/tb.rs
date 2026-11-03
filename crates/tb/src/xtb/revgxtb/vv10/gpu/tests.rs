use super::*;

fn context() -> RevgxtbGpu {
    RevgxtbGpu::new(1, 1, &[1.0; 4], &[1.0]).expect("hardware WebGPU required")
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() < 2e-10 * (1.0 + b.abs()), "{i}: {a} != {b}");
    }
}

#[test]
fn revgxtb_gpu_vv10_potentials() {
    let gpu = context();
    let n = 129;
    let coords: Vec<_> = (0..n)
        .map(|i| {
            [
                if i < 64 { 0.0 } else { 1e4 } + (i % 7) as f64 * 0.3,
                (i % 11) as f64 * 0.17,
                (i % 13) as f64 * 0.11,
            ]
        })
        .collect();
    let weights: Vec<_> = (0..n)
        .map(|i| (0.1 + i as f64 * 0.002) * if i % 11 == 0 { -1.0 } else { 1.0 })
        .collect();
    let mut rho: Vec<_> = (0..n).map(|i| 0.02 + (i % 31) as f64 * 0.01).collect();
    rho[..4].copy_from_slice(&[0.0, -0.1, 1e-9, 1e-8]);
    let sigma: Vec<_> = (0..n).map(|i| (i % 17) as f64 * 0.001).collect();
    let plan = Vv10Plan::new(&coords).unwrap();
    let params = Vv10Parameters::WB97M_V;
    for tolerance in [0.0, 1e-10] {
        let (cpu, cs) = plan
            .evaluate(params, tolerance, &weights, &rho, &sigma)
            .unwrap();
        let (actual, gs) = plan
            .evaluate_webgpu(&gpu, params, tolerance, &weights, &rho, &sigma)
            .unwrap();
        close(&[actual.energy], &[cpu.energy]);
        close(&actual.exc, &cpu.exc);
        close(&actual.vrho, &cpu.vrho);
        close(&actual.vsigma, &cpu.vsigma);
        assert!(actual.vrho.iter().any(|v| v.abs() > 1e-4));
        assert!(actual.vsigma.iter().any(|v| v.abs() > 1e-4));
        assert_eq!(cs.active_points, gs.active_points);
        assert_eq!(cs.evaluated_pairs, gs.evaluated_pairs);
        assert_eq!(cs.omitted_pairs, gs.omitted_pairs);
        assert_eq!(cs.energy_error_bound, gs.energy_error_bound);
        assert_eq!(cs.vrho_error_bound, gs.vrho_error_bound);
        assert_eq!(cs.vsigma_error_bound, gs.vsigma_error_bound);
        if tolerance > 0.0 {
            assert!(gs.omitted_pairs > 0);
        }
        eprintln!(
            "VV10 tolerance={tolerance:e}: |dE|={:.3e}, evaluated={}, omitted={}",
            (actual.energy - cpu.energy).abs(),
            gs.evaluated_pairs,
            gs.omitted_pairs
        );
    }
}

#[test]
fn revgxtb_gpu_vv10_edges() {
    let gpu = context();
    let params = Vv10Parameters::WB97M_V;
    for n in [0, 1, 33] {
        let coords = vec![[0.0; 3]; n];
        let plan = Vv10Plan::new(&coords).unwrap();
        let (empty, stats) = plan
            .evaluate_webgpu(
                &gpu,
                params,
                0.0,
                &vec![1.0; n],
                &vec![0.0; n],
                &vec![0.0; n],
            )
            .unwrap();
        assert_eq!(empty.energy, 0.0);
        assert_eq!(stats.active_points, 0);
        let no_gap = Vv10Parameters { c: 0.0, ..params };
        let cpu = plan
            .evaluate(no_gap, 0.0, &vec![1.0; n], &vec![0.4; n], &vec![0.0; n])
            .unwrap()
            .0;
        let actual = plan
            .evaluate_webgpu(
                &gpu,
                no_gap,
                0.0,
                &vec![1.0; n],
                &vec![0.4; n],
                &vec![0.0; n],
            )
            .unwrap()
            .0;
        close(&[actual.energy], &[cpu.energy]);
        close(&actual.vrho, &cpu.vrho);
        assert_eq!(actual.vsigma, vec![0.0; n]);
        assert!(plan
            .evaluate_webgpu(
                &gpu,
                params,
                -1.0,
                &vec![1.0; n],
                &vec![0.0; n],
                &vec![0.0; n]
            )
            .is_err());
    }
}

#[test]
#[ignore = "opt-in CPU/GPU timing; correctness is checked by the normal tests"]
fn benchmark_revgxtb_gpu_vv10() {
    use std::time::Instant;
    let gpu = context();
    for n in [1024, 4096] {
        let coords: Vec<_> = (0..n)
            .map(|i| {
                [
                    (i % 16) as f64 * 0.5,
                    ((i / 16) % 16) as f64 * 0.5,
                    (i / 256) as f64 * 0.5,
                ]
            })
            .collect();
        let plan = Vv10Plan::new(&coords).unwrap();
        let rho: Vec<_> = (0..n).map(|i| 0.05 + (i % 31) as f64 * 0.01).collect();
        let sigma = vec![0.01; n];
        let weights = vec![0.1; n];
        let params = Vv10Parameters::WB97M_V;
        plan.evaluate_webgpu(&gpu, params, 1e-10, &weights, &rho, &sigma)
            .unwrap();
        let mut cpu_times = Vec::new();
        let mut gpu_times = Vec::new();
        for _ in 0..3 {
            let t = Instant::now();
            let cpu = plan
                .evaluate(params, 1e-10, &weights, &rho, &sigma)
                .unwrap()
                .0;
            cpu_times.push(t.elapsed().as_secs_f64());
            let t = Instant::now();
            let actual = plan
                .evaluate_webgpu(&gpu, params, 1e-10, &weights, &rho, &sigma)
                .unwrap()
                .0;
            gpu_times.push(t.elapsed().as_secs_f64());
            close(&[cpu.energy], &[actual.energy]);
        }
        cpu_times.sort_by(f64::total_cmp);
        gpu_times.sort_by(f64::total_cmp);
        eprintln!(
            "VV10 n={n} cpu_ms={:.3} gpu_ms={:.3} speedup={:.3}",
            1000.0 * cpu_times[1],
            1000.0 * gpu_times[1],
            cpu_times[1] / gpu_times[1]
        );
    }
}

use super::resident::molecule;
use super::*;
use std::time::Instant;

struct Timing {
    native: f64,
    space: f64,
    upload: f64,
    model: f64,
    solve: f64,
    total: f64,
    energy: f64,
    density: Vec<f64>,
    gradient: Vec<f64>,
    coordinates: Vec<f64>,
    iterations: usize,
    control_bytes: usize,
}
fn run(name: &str, level: usize, on_gpu: bool) -> Timing {
    let started = Instant::now();
    let t = Instant::now();
    let opts = options();
    let mut native = Gxtb::default().prepare(molecule(name)).unwrap();
    assert!(native.energy(&opts).unwrap().convergence.converged);
    let native_time = t.elapsed().as_secs_f64();
    let state = native.state().unwrap().unwrap();
    let t = Instant::now();
    let space = RevGxtbSpace::from_native(&native, &[1.0], level).unwrap();
    let space_time = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let space = if on_gpu {
        space.with_webgpu().expect("hardware WebGPU required")
    } else {
        space
    };
    let upload = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let model = RevGxtb::prepare_from_space(&native, &opts, state, &space).unwrap();
    let model_time = t.elapsed().as_secs_f64();
    let initial = vec![0.0; model.dimension()];
    let t = Instant::now();
    let (coordinates, evaluation, iterations, control_bytes) = if on_gpu {
        let (x, e, it, report) = model.minimize_resident_webgpu(&initial, 1e-5, 80).unwrap();
        (x, e, it, report.control_readback_bytes)
    } else {
        let (x, e, it) = model.minimize(&initial, None, 1e-5, 80).unwrap();
        (x, e, it, 0)
    };
    let solve = t.elapsed().as_secs_f64();
    let total = started.elapsed().as_secs_f64();
    Timing {
        native: native_time,
        space: space_time,
        upload,
        model: model_time,
        solve,
        total,
        energy: evaluation.energy_hartree,
        density: evaluation.density.iter().copied().collect(),
        gradient: evaluation.gradient,
        coordinates,
        iterations,
        control_bytes,
    }
}
fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}
#[test]
#[ignore = "full revgxtb CPU/GPU acceptance timing including native preparation, WB97M-V, optimizer and RCCSD(T)"]
fn benchmark_revgxtb_resident_full() {
    for (name, level) in [
        ("H2O", 0),
        ("H2O", 2),
        ("CH4", 1),
        ("H2O-dimer", 1),
        ("C3H8", 1),
        ("CH4-dimer", 1),
    ] {
        let cold_cpu = run(name, level, false);
        let cold_gpu = run(name, level, true);
        // Only the first case starts with a new process-wide GPU context.
        eprintln!(
            "FULL_FIRST {name} grid={level} cpu_total_ms={:.3} gpu_total_ms={:.3}",
            cold_cpu.total * 1e3,
            cold_gpu.total * 1e3
        );
        let mut cpu = Vec::new();
        let mut gpu = Vec::new();
        let mut de = 0.0_f64;
        let mut dp = 0.0_f64;
        let mut dx = 0.0_f64;
        let mut dg = 0.0_f64;
        for repeat in 0..5 {
            let (c, g) = if repeat % 2 == 0 {
                (run(name, level, false), run(name, level, true))
            } else {
                let g = run(name, level, true);
                (run(name, level, false), g)
            };
            de = de.max((c.energy - g.energy).abs());
            dp = dp.max(max_error(&c.density, &g.density));
            dx = dx.max(max_error(&c.coordinates, &g.coordinates));
            dg = dg.max(max_error(&c.gradient, &g.gradient));
            assert!(de < 1e-8, "{name} energy {de}");
            assert!(dp < 1e-7, "{name} density {dp}");
            assert!(dx < 1e-7, "{name} coordinates {dx}");
            assert!(dg < 1e-7, "{name} gradient {dg}");
            assert_eq!(c.iterations, g.iterations);
            cpu.push(c);
            gpu.push(g);
        }
        let med = |runs: &[Timing], field: fn(&Timing) -> f64| {
            median(&mut runs.iter().map(field).collect::<Vec<_>>()) * 1e3
        };
        eprintln!("FULL_WARM {name} grid={level} samples=5 cpu_total_ms={:.6} gpu_total_ms={:.6} total_speedup={:.6} cpu_solve_cc_ms={:.6} gpu_solve_cc_ms={:.6} solve_speedup={:.6} cpu_native_ms={:.6} gpu_native_ms={:.6} cpu_space_ms={:.6} gpu_space_ms={:.6} gpu_upload_ms={:.6} cpu_model_ms={:.6} gpu_model_ms={:.6} dE={de:.3e} dP={dp:.3e} dx={dx:.3e} dg={dg:.3e} iterations={}/{} control_bytes={}",
            med(&cpu,|x|x.total),med(&gpu,|x|x.total),med(&cpu,|x|x.total)/med(&gpu,|x|x.total),
            med(&cpu,|x|x.solve),med(&gpu,|x|x.solve),med(&cpu,|x|x.solve)/med(&gpu,|x|x.solve),
            med(&cpu,|x|x.native),med(&gpu,|x|x.native),med(&cpu,|x|x.space),med(&gpu,|x|x.space),
            med(&gpu,|x|x.upload),med(&cpu,|x|x.model),med(&gpu,|x|x.model),cpu[0].iterations,gpu[0].iterations,gpu[0].control_bytes);
    }
}

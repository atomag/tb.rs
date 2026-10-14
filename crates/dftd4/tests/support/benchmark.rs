//! Opt-in hardware timing. Setup, encoding, resident throughput and readback are separate.
use super::*;
use std::time::{Duration, Instant};

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

#[test]
#[ignore = "explicit isolated before/after D4 performance measurement"]
fn gpu_dedup_benchmark() {
    let variable =
        |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.into());
    let n = variable("D4_BENCH_N", "256").parse::<usize>().unwrap();
    assert!((3..=512).contains(&n));
    let kind = variable("D4_BENCH_KIND", "d4");
    let mixed = variable("D4_BENCH_MIXED", "0") == "1";
    let atm = variable("D4_BENCH_ATM", "neutral");
    let precision = if variable("D4_BENCH_PRECISION", "compensated") == "f32" {
        Precision::F32
    } else {
        Precision::Compensated
    };
    let start = Instant::now();
    let ctx = context();
    let context_ms = start.elapsed().as_secs_f64() * 1e3;
    let elements = [
        Element::Carbon,
        Element::Oxygen,
        Element::Nitrogen,
        Element::Hydrogen,
    ];
    let s = Structure::new(
        (0..n)
            .map(|i| elements[if mixed { i % 4 } else { 0 }])
            .collect(),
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
    let q = (0..n)
        .map(|i| 0.025 * ((i % 9) as f64 - 4.0))
        .collect::<Vec<_>>();
    let m = match kind.as_str() {
        "d4" => Model::from(D4Model::new(&s, D4QMod::Gfn2)),
        "d4s" => Model::from(D4SModel::new(&s, D4QMod::Gfn2)),
        "revd4" => Model::from(RevD4Model::new(&s)),
        _ => panic!("unknown model"),
    };
    let mut options = if kind == "revd4" {
        Options::gxtb()
    } else {
        Options::gfn2()
    };
    options.precision = precision;
    options.cutoff.disp2 = 12.0;
    options.cutoff.disp3 = 6.0;
    options.widths = [2.0, 1.0];
    match atm.as_str() {
        "neutral" => options.atm_charges = AtmCharges::Neutral,
        "provided" => options.atm_charges = AtmCharges::Provided,
        "off" => match &mut options.damping {
            Damping::Rational(p) => p.s9 = 0.0,
            Damping::Screened(p) => p.s9 = 0.0,
        },
        _ => panic!("unknown ATM policy"),
    }
    let expected = total(&s, &m, &q, options);
    let start = Instant::now();
    let mut gpu = GpuD4::new(ctx.clone(), &s, &m, options, &q).unwrap();
    let prepare_ms = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    let original = gpu.evaluate().unwrap();
    let cold_ms = start.elapsed().as_secs_f64() * 1e3;
    close(original.energy, expected, 2e-6, "dedup f64 energy");
    let bytes = gpu.allocated_bytes();
    let result = gpu.result_buffer().clone();
    let mut encode = Vec::new();
    let mut resident = Vec::new();
    let mut host = Vec::new();
    // Warm compilation and residency before measuring retained execution.
    for _ in 0..3 {
        gpu.evaluate().unwrap();
    }
    let batch = 8;
    for _ in 0..7 {
        let start = Instant::now();
        let mut encoder = ctx.device().create_command_encoder(&Default::default());
        for _ in 0..batch {
            gpu.encode(&mut encoder);
        }
        let command = encoder.finish();
        encode.push(start.elapsed().as_secs_f64() * 1e6 / batch as f64);
        let submission = ctx.queue().submit([command]);
        ctx.device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(8)),
            })
            .unwrap();
        resident.push(start.elapsed().as_secs_f64() * 1e6 / batch as f64);
        let start = Instant::now();
        let out = gpu.evaluate().unwrap();
        host.push(start.elapsed().as_secs_f64() * 1e6);
        assert_eq!(out.energy, original.energy);
        assert_eq!(out.gradient, original.gradient);
        assert_eq!(gpu.allocated_bytes(), bytes);
        assert_eq!(gpu.result_buffer(), &result);
    }
    eprintln!("D4_DEDUP kind={kind} n={n} mixed={mixed} atm={atm} precision={precision:?} bytes={bytes} c6_bytes={} context_ms={context_ms:.6} prepare_ms={prepare_ms:.6} cold_ms={cold_ms:.6} encode_us={:.6} resident_us={:.6} host_us={:.6} energy_error={:.12e}",
        gpu.c6_buffer().size(), median(&mut encode), median(&mut resident), median(&mut host), (original.energy - expected).abs());
    eprintln!("D4_DEDUP_RAW encode={encode:?} resident={resident:?} host={host:?}");
    eprintln!("D4_DEDUP_OBSERVABLES {:?}", original);
}
#[test]
#[ignore = "explicit serial resident GPU performance acceptance"]
fn gpu_resident_benchmark() {
    let n = std::env::var("D4_BENCH_N")
        .unwrap_or_else(|_| "65".into())
        .parse::<usize>()
        .unwrap();
    assert!((3..=256).contains(&n));
    let kind = std::env::var("D4_BENCH_KIND").unwrap_or_else(|_| "revd4".into());
    assert!(kind == "d4" || kind == "revd4");
    let start = Instant::now();
    let ctx = context();
    let context_ms = start.elapsed().as_secs_f64() * 1e3;
    let s = Structure::new(
        vec![Element::Carbon; n],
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
    let q = (0..n)
        .map(|i| 0.025 * ((i % 9) as f64 - 4.0))
        .collect::<Vec<_>>();
    let m = if kind == "d4" {
        Model::from(D4Model::new(&s, D4QMod::Gfn2))
    } else {
        Model::from(RevD4Model::new(&s))
    };
    let mut options = if kind == "d4" {
        Options::gfn2()
    } else {
        Options::gxtb()
    };
    options.cutoff.disp2 = 12.0;
    options.cutoff.disp3 = 6.0;
    options.widths = [2.0, 1.0];
    let expected = total(&s, &m, &q, options);
    let mut passes = Vec::new();
    for mode in [Precision::F32, Precision::Compensated] {
        options.precision = mode;
        let start = Instant::now();
        let mut pass = GpuD4::new(ctx.clone(), &s, &m, options, &q).unwrap();
        let prepare_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let out = pass.evaluate().unwrap();
        let cold_ms = start.elapsed().as_secs_f64() * 1e3;
        close(out.energy, expected, 2e-6, "benchmark f64 energy");
        eprintln!("D4_BENCH_SETUP kind={kind} n={n} mode={mode:?} context_ms={context_ms:.6} prepare_ms={prepare_ms:.6} cold_ms={cold_ms:.6} energy_error={:.10e} bytes={}",
            (out.energy-expected).abs(),pass.allocated_bytes());
        passes.push(pass);
    }
    let batch = 8usize;
    let samples = 5usize;
    let mut encode = [Vec::new(), Vec::new()];
    let mut resident = [Vec::new(), Vec::new()];
    let mut materialize = [Vec::new(), Vec::new()];
    for sample in 0..samples {
        let order = if sample % 2 == 0 {
            [0usize, 1]
        } else {
            [1usize, 0]
        };
        for index in order {
            let pass = &mut passes[index];
            let bytes = pass.allocated_bytes();
            let output = pass.result_buffer().clone();
            let start = Instant::now();
            let mut encoder = ctx.device().create_command_encoder(&Default::default());
            for _ in 0..batch {
                pass.encode(&mut encoder);
            }
            let command = encoder.finish();
            encode[index].push(start.elapsed().as_secs_f64() * 1e6 / batch as f64);
            let submission = ctx.queue().submit([command]);
            ctx.device()
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: Some(Duration::from_secs(8)),
                })
                .unwrap();
            resident[index].push(start.elapsed().as_secs_f64() * 1e6 / batch as f64);
            let start = Instant::now();
            let out = pass.evaluate().unwrap();
            materialize[index].push(start.elapsed().as_secs_f64() * 1e6);
            close(out.energy, expected, 2e-6, "warm benchmark f64 energy");
            assert_eq!(pass.allocated_bytes(), bytes);
            assert_eq!(pass.result_buffer(), &output);
        }
    }
    for (index, mode) in [Precision::F32, Precision::Compensated]
        .into_iter()
        .enumerate()
    {
        let e = median(&mut encode[index]);
        let r = median(&mut resident[index]);
        let h = median(&mut materialize[index]);
        eprintln!("D4_BENCH_RESULT kind={kind} n={n} mode={mode:?} samples={samples} batch={batch} encode_us={e:.6} resident_us={r:.6} evaluate_readback_us={h:.6} dispatches_per_evaluation=6 input_copy_bytes=0 resident_readback_bytes=0");
        eprintln!("D4_BENCH_RAW kind={kind} n={n} mode={mode:?} encode={:?} resident={:?} materialize={:?}",encode[index],resident[index],materialize[index]);
    }
}

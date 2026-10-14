//! Reproducible cost comparison; equivalent input workloads with different physics.
//! D3=PBE-BJ charge independent, D4=GFN2 charged; neither result is a speedup guarantee.
use dftd3::{
    webgpu::{GpuD3, GpuD3Context},
    D3Cutoff, D3Dispersion, D3Parameters,
};
use dftd4::{
    compute_dispersion_energy,
    webgpu::{Damping, GpuD4, GpuD4Context, Options, Precision},
    D4Model, D4QMod, Element, Model, Point3, RationalDampingParameters, RealspaceCutoff, Structure,
};
use std::{
    hint::black_box,
    sync::Arc,
    time::{Duration, Instant},
};

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn sync_gpu(
    context: &GpuD3Context,
    submission: wgpu::SubmissionIndex,
) -> Result<(), Box<dyn std::error::Error>> {
    context.device().poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: Some(Duration::from_secs(8)),
    })?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n = std::env::args()
        .nth(1)
        .as_deref()
        .unwrap_or("65")
        .parse::<usize>()?;
    assert!((3..=512).contains(&n));
    let atm = std::env::args().nth(2).as_deref() != Some("pair");
    let elements = [
        Element::Carbon,
        Element::Oxygen,
        Element::Nitrogen,
        Element::Hydrogen,
    ];
    let structure = Structure::new(
        (0..n).map(|i| elements[i % 4]).collect(),
        (0..n)
            .map(|i| {
                Point3::new(
                    3.1 * (i % 8) as f64,
                    3.3 * ((i / 8) % 8) as f64,
                    3.7 * (i / 64) as f64,
                )
            })
            .collect(),
    )?;
    let charges = (0..n)
        .map(|i| 0.025 * ((i % 9) as f64 - 4.0))
        .collect::<Vec<_>>();
    let cutoff = RealspaceCutoff {
        cn: 30.0,
        disp2: 12.0,
        disp3: 6.0,
    };
    let d3_cutoff = D3Cutoff::new(cutoff.cn, cutoff.disp2, cutoff.disp3);
    let d3_params = D3Parameters::PBE_BJ.with_s9(if atm { 1.0 } else { 0.0 });
    let mut d4_params = RationalDampingParameters::GFN2_XTB;
    if !atm {
        d4_params.s9 = 0.0;
    }
    let d4_model = Model::from(D4Model::new(&structure, D4QMod::Gfn2));
    let mut options = Options::gfn2();
    options.cutoff = cutoff;
    options.widths = [0.0, 0.0];
    if !atm {
        if let Damping::Rational(ref mut p) = options.damping {
            p.s9 = 0.0;
        }
    }

    let start = Instant::now();
    let d3_context = pollster::block_on(GpuD3Context::request())?;
    let d3_context_ms = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    let d4_context = pollster::block_on(GpuD4Context::from_device(
        d3_context.device().clone(),
        d3_context.queue().clone(),
    ))?;
    let d4_context_ms = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    let d3 = GpuD3::new(Arc::clone(&d3_context), &structure, d3_params, d3_cutoff)?;
    let prepare_d3_ms = start.elapsed().as_secs_f64() * 1e3;
    options.precision = Precision::F32;
    let start = Instant::now();
    let mut d4_f32 = GpuD4::new(
        Arc::clone(&d4_context),
        &structure,
        &d4_model,
        options,
        &charges,
    )?;
    let prepare_d4_ms = start.elapsed().as_secs_f64() * 1e3;
    options.precision = Precision::Compensated;
    let mut d4_comp = GpuD4::new(
        Arc::clone(&d4_context),
        &structure,
        &d4_model,
        options,
        &charges,
    )?;

    for _ in 0..3 {
        sync_gpu(&d3_context, d3.submit())?;
        sync_gpu(&d3_context, d4_f32.submit())?;
        sync_gpu(&d3_context, d4_comp.submit())?;
    }
    let mut samples = [Vec::<f64>::new(), Vec::new(), Vec::new()];
    const BATCH: usize = 8;
    const ROUNDS: usize = 9;
    for round in 0..ROUNDS {
        let orders = [[0, 1, 2], [2, 1, 0], [1, 2, 0]];
        for &which in &orders[round % orders.len()] {
            let start = Instant::now();
            let mut encoder = d3_context
                .device()
                .create_command_encoder(&Default::default());
            for _ in 0..BATCH {
                match which {
                    0 => d3.encode(&mut encoder),
                    1 => d4_f32.encode(&mut encoder),
                    _ => d4_comp.encode(&mut encoder),
                }
            }
            let submission = d3_context.queue().submit([encoder.finish()]);
            sync_gpu(&d3_context, submission)?;
            samples[which].push(start.elapsed().as_secs_f64() * 1e6 / BATCH as f64);
        }
    }
    let d3_result = d3.readback()?;
    let d4_f32_result = d4_f32.readback()?;
    let d4_comp_result = d4_comp.readback()?;

    // CPU f64 energy includes construction-independent per-call work; D4 solves EEQ.
    let cpu_d3 = D3Dispersion::new(d3_params, &structure)?
        .with_cutoff(d3_cutoff)?
        .with_num_threads(1)?;
    let mut cpu_d3_us = Vec::new();
    let mut cpu_d4_us = Vec::new();
    for _ in 0..5 {
        let start = Instant::now();
        black_box(cpu_d3.energy(&structure)?);
        cpu_d3_us.push(start.elapsed().as_secs_f64() * 1e6);
        let start = Instant::now();
        black_box(compute_dispersion_energy(
            &structure,
            d4_model.as_standard().expect("standard D4"),
            &d4_params,
            &cutoff,
        ));
        cpu_d4_us.push(start.elapsed().as_secs_f64() * 1e6);
    }
    let d3_us = median(&mut samples[0]);
    let d4_f32_us = median(&mut samples[1]);
    let d4_comp_us = median(&mut samples[2]);
    println!("D3_D4_DEVICE {:?}", d3_context.adapter_info());
    println!(
        "D3_D4_CASE atoms={n} atm={} cn_bohr={} pair_bohr={} atm_bohr={} batch={} rounds={}",
        atm, cutoff.cn, cutoff.disp2, cutoff.disp3, BATCH, ROUNDS
    );
    println!("D3_D4_RESIDENT D3_F32_us={d3_us:.3} D4_F32_us={d4_f32_us:.3} D4_COMP_us={d4_comp_us:.3} D4_to_D3_F32={:.3} D4_to_D3_COMP={:.3}",
         d4_f32_us / d3_us, d4_comp_us / d3_us);
    println!("D3_D4_BYTES D3={} D4_F32={} D4_COMP={} d3_excludes_readback_staging=true d4_includes_retained_readback_staging=true",
         d3.allocated_bytes(), d4_f32.allocated_bytes(), d4_comp.allocated_bytes());
    println!("D3_D4_SETUP context_d3_ms={d3_context_ms:.3} context_d4_shared_ms={d4_context_ms:.3} prepare_d3_ms={prepare_d3_ms:.3} prepare_d4_ms={prepare_d4_ms:.3}");
    println!(
        "D3_D4_CPU_ENERGY f64_D3_us={:.3} f64_D4_EEQ_us={:.3}",
        median(&mut cpu_d3_us),
        median(&mut cpu_d4_us)
    );
    println!(
        "D3_D4_ENERGIES D3={} D4_F32={} D4_COMP={}",
        d3_result.energy, d4_f32_result.energy, d4_comp_result.energy
    );
    Ok(())
}

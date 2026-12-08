//! Equal-work timing of the resident periodic D3 public API.
//! Usage: input.pbc bj|cso|z resident|external|latency|host|init|context iterations samples
#[path = "d3_periodic_benchmark/acceptance.rs"]
mod acceptance;

use dftd3::{
    webgpu::{GpuD3Context, GpuPeriodicD3},
    D3Cutoff, D3DampingParameters, D3DampingScheme, D3Parameters, D3ZParameters,
};
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::Matrix3;
use std::{
    error::Error,
    hint::black_box,
    sync::Arc,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
fn wait(context: &GpuD3Context, submission: wgpu::SubmissionIndex) -> Result<()> {
    context.device().poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: Some(Duration::from_secs(8)),
    })?;
    Ok(())
}
fn input(path: &str) -> Result<(Structure, D3Parameters, D3Cutoff)> {
    let text = std::fs::read_to_string(path)?;
    let values: Vec<f64> = text
        .split_whitespace()
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    if values.len() < 22 || values.iter().any(|x| !x.is_finite()) {
        return Err("invalid benchmark input".into());
    }
    let n = values[0] as usize;
    if n == 0 || values[0] != n as f64 || values.len() != 22 + 4 * n {
        return Err("invalid atom count".into());
    }
    if values[1..4] != [1.0, 1.0, 1.0] {
        return Err("benchmark expects bulk periodicity".into());
    }
    let cut = D3Cutoff::new(values[4], values[5], values[6]);
    let par = D3Parameters::new(values[7], values[8], values[9], values[10], values[11])
        .with_alp(values[12]);
    let lattice = Lattice::new(Matrix3::from_column_slice(&values[13..22]));
    let mut elements = Vec::with_capacity(n);
    let mut positions = Vec::with_capacity(n);
    for atom in 0..n {
        let start = 22 + 4 * atom;
        elements.push(match values[start] {
            22.0 => Element::Titanium,
            8.0 => Element::Oxygen,
            _ => return Err("unexpected benchmark element".into()),
        });
        positions.push([values[start + 1], values[start + 2], values[start + 3]].into());
    }
    Ok((
        Structure::new(elements, positions)?.with_lattice(lattice, PeriodicBoundary::Bulk),
        par,
        cut,
    ))
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.get(1).is_some_and(|mode| mode == "acceptance") {
        return acceptance::run(&args[2..]);
    }
    if args.len() != 6 {
        return Err("input scheme mode iterations samples required".into());
    }
    let scheme = args[2].as_str();
    if !["bj", "cso", "z"].contains(&scheme) {
        return Err("scheme must be bj, cso, or z".into());
    }
    let mode = args[3].as_str();
    if !["resident", "external", "latency", "host", "init", "context"].contains(&mode) {
        return Err("invalid mode".into());
    }
    let iterations: usize = args[4].parse()?;
    let samples: usize = args[5].parse()?;
    if !(1..=128).contains(&iterations) || !(1..=9).contains(&samples) {
        return Err("invalid counts".into());
    }
    let (molecule, par, cut) = input(&args[1])?;
    let damping = match scheme {
        "bj" => D3DampingParameters::Bj(par),
        "cso" => D3DampingParameters::from_method("PBE", D3DampingScheme::Cso)?,
        "z" => D3DampingParameters::Z(D3ZParameters::new(1.0, 1.0, 1.0, 200770.0)),
        _ => unreachable!(),
    };
    let start = Instant::now();
    let context = pollster::block_on(GpuD3Context::request())?;
    let context_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!("ADAPTER {:?}", context.adapter_info());
    println!("CONTEXT_MS {context_ms:.9}");
    if mode == "context" {
        return Ok(());
    }
    let start = Instant::now();
    let gpu = pollster::block_on(GpuPeriodicD3::new_with_damping(
        Arc::clone(&context),
        &molecule,
        damping,
        cut,
    ))?;
    let encoder = context.device().create_command_encoder(&Default::default());
    wait(&context, context.queue().submit([encoder.finish()]))?;
    println!("INIT_MS {:.9}", start.elapsed().as_secs_f64() * 1000.0);
    println!("SCHEME {}", damping.scheme().name());
    println!("ATOMS {}", gpu.natoms());
    println!("OWNED_BYTES {}", gpu.allocated_bytes());
    if mode == "init" {
        return Ok(());
    }
    let external = if mode == "external" {
        let usage = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let positions = context.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("external resident positions"),
            size: gpu.positions_buffer().size(),
            usage,
            mapped_at_creation: false,
        });
        let cell = context.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("external resident cell"),
            size: 48,
            usage,
            mapped_at_creation: false,
        });
        let mut encoder = context.device().create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(gpu.positions_buffer(), 0, &positions, 0, positions.size());
        encoder.copy_buffer_to_buffer(gpu.cell_buffer(), 0, &cell, 0, 48);
        wait(&context, context.queue().submit([encoder.finish()]))?;
        Some((positions, cell))
    } else {
        None
    };
    let submit_once = |external: Option<&(wgpu::Buffer, wgpu::Buffer)>| -> Result<()> {
        if let Some((positions, cell)) = external {
            let mut encoder = context.device().create_command_encoder(&Default::default());
            gpu.encode_from_buffers(&mut encoder, positions, cell)?;
            wait(&context, context.queue().submit([encoder.finish()]))?;
        } else {
            wait(&context, gpu.submit())?;
        }
        Ok(())
    };
    let start = Instant::now();
    submit_once(external.as_ref())?;
    println!("FIRST_MS {:.9}", start.elapsed().as_secs_f64() * 1000.0);
    let start = Instant::now();
    let first = gpu.readback()?;
    println!(
        "FIRST_READBACK_MS {:.9}",
        start.elapsed().as_secs_f64() * 1000.0
    );
    for _ in 0..3 {
        submit_once(external.as_ref())?;
    }
    for _ in 0..samples {
        let start = Instant::now();
        match mode {
            "resident" => {
                let mut encoder = context.device().create_command_encoder(&Default::default());
                for _ in 0..iterations {
                    gpu.encode(&mut encoder);
                }
                wait(&context, context.queue().submit([encoder.finish()]))?;
            }
            "external" => {
                let (positions, cell) = external.as_ref().expect("external buffers initialized");
                let mut encoder = context.device().create_command_encoder(&Default::default());
                for _ in 0..iterations {
                    gpu.encode_from_buffers(&mut encoder, positions, cell)?;
                }
                wait(&context, context.queue().submit([encoder.finish()]))?;
            }
            "latency" => {
                for _ in 0..iterations {
                    wait(&context, gpu.submit())?;
                }
            }
            "host" => {
                for _ in 0..iterations {
                    gpu.submit();
                    black_box(gpu.readback()?);
                }
            }
            _ => unreachable!(),
        }
        println!(
            "SAMPLE_MS {:.12}",
            start.elapsed().as_secs_f64() * 1000.0 / iterations as f64
        );
    }
    let actual = gpu.readback()?;
    if actual.energy != first.energy
        || actual.gradient != first.gradient
        || actual.sigma != first.sigma
    {
        return Err("results changed during repeated evaluation".into());
    }
    print!("RESULT {:.17e}", actual.energy);
    for value in actual
        .gradient
        .as_flattened()
        .iter()
        .chain(actual.sigma.as_flattened())
    {
        print!(" {value:.17e}");
    }
    println!();
    Ok(())
}

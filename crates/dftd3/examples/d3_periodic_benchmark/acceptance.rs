//! Hardware parity and latency for periodic PBE-D3(BJ) with analytic ATM derivatives.
use super::Result;
use dftd3::{
    webgpu::{GpuD3Context, GpuPeriodicD3},
    D3Cutoff, D3Dispersion, D3Parameters,
};
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Vector3};
use std::{path::PathBuf, process::Command, sync::Arc, time::Instant};

const BOHR: f64 = 1.8897261246257702;

fn fixture(name: &str) -> Result<Structure> {
    let root = std::env::var_os("P05_D3_INPUTS")
        .map(PathBuf::from)
        .unwrap_or_else(|| "/private/tmp/p05-d3gpu".into());
    let data = std::fs::read_to_string(root.join(name))?;
    let mut lines = data.lines();
    let head: Vec<f64> = lines
        .next()
        .ok_or("missing cell")?
        .split_whitespace()
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    if head.len() != 4 {
        return Err("expected periodic dimensions and three cell lengths".into());
    }
    let lattice = Lattice::new(Matrix3::from_diagonal(&Vector3::from_row_slice(&head[1..])) * BOHR);
    let axes = match head[0] {
        3.0 => PeriodicBoundary::Bulk,
        2.0 => PeriodicBoundary::Slab,
        _ => return Err("expected slab or bulk".into()),
    };
    let mut elements = Vec::new();
    let mut positions = Vec::new();
    for line in lines {
        let mut fields = line.split_whitespace();
        elements.push(Element::from_atomic_number(
            fields.next().ok_or("missing element")?.parse()?,
        )?);
        let point: Vec<f64> = fields
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()?;
        if point.len() != 3 {
            return Err("expected three Cartesian coordinates".into());
        }
        positions.push((Vector3::from_row_slice(&point) * BOHR).into());
    }
    Ok(Structure::new(elements, positions)?.with_lattice(lattice, axes))
}

fn gold_bulk() -> Result<Structure> {
    let mut positions = Vec::new();
    let a = 4.078 * BOHR;
    for x in 0..10 {
        for y in 0..10 {
            for z in 0..10 {
                for v in [[0., 0., 0.], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]] {
                    positions.push(
                        (Vector3::new(x as f64 + v[0], y as f64 + v[1], z as f64 + v[2]) * a)
                            .into(),
                    );
                }
            }
        }
    }
    Ok(
        Structure::new(vec![Element::from_atomic_number(79)?; 4000], positions)?.with_lattice(
            Lattice::new(Matrix3::identity() * (10.0 * a)),
            PeriodicBoundary::Bulk,
        ),
    )
}

#[derive(Default)]
struct Values {
    energy: f64,
    gradient: Vec<f64>,
    sigma: Vec<f64>,
}

impl Values {
    fn subtract(&mut self, bare: &Self, indices: &[usize]) {
        self.energy -= bare.energy;
        for (local, &atom) in indices.iter().enumerate() {
            for c in 0..3 {
                self.gradient[3 * atom + c] -= bare.gradient[3 * local + c];
            }
        }
        for (total, term) in self.sigma.iter_mut().zip(&bare.sigma) {
            *total -= term;
        }
    }
}

fn relative(actual: &[f64], reference: &[f64]) -> f64 {
    assert_eq!(actual.len(), reference.len());
    let delta: f64 = actual
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    let norm: f64 = reference.iter().map(|x| x * x).sum();
    (delta / norm).sqrt()
}

fn compare(label: &str, gpu: &Values, cpu: &Values) -> bool {
    let e = ((gpu.energy - cpu.energy) / cpu.energy).abs();
    let f = relative(&gpu.gradient, &cpu.gradient);
    let s = relative(&gpu.sigma, &cpu.sigma);
    println!(
        "{label} cpu_E={:.12e} gpu_E={:.12e} E_rel={e:.6e} F_rel={f:.6e} sigma_rel={s:.6e}",
        cpu.energy, gpu.energy
    );
    e <= 1e-6 && f <= 1e-4 && s <= 1e-5
}

fn evaluate(
    context: &Arc<GpuD3Context>,
    mol: &Structure,
    cut: D3Cutoff,
) -> Result<(Values, Values, u64, f64, f64)> {
    let start = Instant::now();
    let gpu = pollster::block_on(GpuPeriodicD3::new(
        Arc::clone(context),
        mol,
        D3Parameters::PBE_BJ,
        cut,
    ))?;
    // Atomli uploads the current structure after replacing the resident topology.
    gpu.update_geometry(mol)?;
    gpu.submit();
    let actual = gpu.readback()?;
    let rebuilt_ms = start.elapsed().as_secs_f64() * 1000.;
    let now = Instant::now();
    let cpu = D3Dispersion::pbe_bj(mol)?.with_cutoff(cut)?;
    let (energy, _, grad, sigma) = cpu.energy_atomwise_gradient_sigma(mol)?;
    let cpu_ms = now.elapsed().as_secs_f64() * 1000.;
    let device = Values {
        energy: f64::from(actual.energy),
        gradient: actual
            .gradient
            .iter()
            .flatten()
            .copied()
            .map(f64::from)
            .collect(),
        sigma: actual
            .sigma
            .iter()
            .flatten()
            .copied()
            .map(f64::from)
            .collect(),
    };
    let reference = Values {
        energy,
        gradient: grad.iter().copied().collect(),
        sigma: sigma.iter().copied().collect(),
    };
    let mut times = Vec::new();
    for _ in 0..if cut.three_body < 20.0 { 3 } else { 1 } {
        let start = Instant::now();
        gpu.update_geometry(mol)?;
        gpu.submit();
        let repeated = gpu.readback()?;
        times.push(start.elapsed().as_secs_f64() * 1000.);
        if actual.energy != repeated.energy
            || actual.gradient != repeated.gradient
            || actual.sigma != repeated.sigma
        {
            return Err("repeated geometry changed the device result".into());
        }
    }
    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    let bytes = gpu.allocated_bytes();
    println!("atoms={} device_bytes={bytes} rebuild_upload_force_sigma_ms={rebuilt_ms:.3} resident_upload_force_sigma_ms={median:.3} cpu_ms={cpu_ms:.3}",mol.natoms);
    Ok((device, reference, bytes, median, rebuilt_ms))
}

fn subset(full: &Structure, indices: &[usize]) -> Result<Structure> {
    Ok(Structure::new(
        indices.iter().map(|&i| full.elements[i]).collect(),
        indices.iter().map(|&i| full.positions[i]).collect(),
    )?
    .with_lattice(
        full.lattice.clone().ok_or("missing lattice")?,
        full.periodic,
    ))
}

fn single(name: &str, mode: &str) -> Result<()> {
    let cut = match mode {
        "production" => D3Cutoff::new(15., 22.7, 15.),
        "legacy" => D3Cutoff::new(40., 60., 40.),
        _ => return Err("expected production or legacy".into()),
    };
    println!("EXPECT {name} {mode} s9=1 E_rel<=1e-6 F_rel<=1e-4 sigma_rel<=1e-5 stack_bytes<1e9 A100_production_three_calls_ms<=30");
    let context = pollster::block_on(GpuD3Context::request())?;
    println!("adapter={:?}", context.adapter_info());
    if name == "admit" {
        let bulk = gold_bulk()?;
        let gpu = pollster::block_on(GpuPeriodicD3::new(
            context,
            &bulk,
            D3Parameters::PBE_BJ,
            cut,
        ))?;
        println!(
            "admitted_atoms={} device_bytes={}",
            gpu.natoms(),
            gpu.allocated_bytes()
        );
        return Ok(());
    }
    let mol = fixture(name)?;
    let n = match name {
        "metal" => 108,
        "slab" => 16,
        "pmma" => 1504,
        "stack" => 1564,
        _ => return Err("unknown fixture".into()),
    };
    assert_eq!(mol.natoms, n);
    // Compile the shared periodic pipelines before measuring topology replacement.
    let warm = fixture("slab")?;
    drop(pollster::block_on(GpuPeriodicD3::new(
        Arc::clone(&context),
        &warm,
        D3Parameters::PBE_BJ,
        cut,
    ))?);
    let (mut actual, mut reference, mut bytes, mut resident, mut rebuilt) =
        evaluate(&context, &mol, cut)?;
    let mut passed = compare(name, &actual, &reference);
    if name == "stack" {
        for (z, count) in [(79, 432), (14, 512)] {
            let ids: Vec<_> = (0..n)
                .filter(|&i| mol.elements[i].atomic_number() == z)
                .collect();
            assert_eq!(ids.len(), count);
            let (a, r, b, t, u) = evaluate(&context, &subset(&mol, &ids)?, cut)?;
            actual.subtract(&a, &ids);
            reference.subtract(&r, &ids);
            bytes += b;
            resident += t;
            rebuilt += u;
        }
        passed &= compare("partitioned", &actual, &reference);
        println!("three_calls resident_model_sum_bytes={bytes} resident_ms={resident:.3} topology_rebuild_ms={rebuilt:.3}");
        passed &= bytes < 1_000_000_000;
        if mode == "production"
            && context
                .adapter_info()
                .is_some_and(|info| info.name.contains("A100"))
        {
            passed &= rebuilt <= 30.;
        }
    }
    if !passed {
        return Err(format!("{name} {mode} failed acceptance").into());
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    if let [name, mode] = args {
        return single(name, mode);
    }
    if !args.is_empty() {
        return Err("expected acceptance [fixture cutoff]".into());
    }
    let exe = std::env::current_exe()?;
    let mut failures = Vec::new();
    for mode in ["production", "legacy"] {
        for name in ["metal", "slab", "pmma", "stack", "admit"] {
            if name == "admit" && mode == "legacy" {
                continue;
            }
            let status = Command::new("timeout")
                .arg("120")
                .arg(&exe)
                .args(["acceptance", name, mode])
                .status()?;
            if !status.success() {
                failures.push(format!("{name}/{mode} ({status})"));
            }
        }
    }
    if !failures.is_empty() {
        return Err(failures.join(", ").into());
    }
    Ok(())
}

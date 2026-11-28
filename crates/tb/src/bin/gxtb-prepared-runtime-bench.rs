use std::path::Path;
use std::time::Instant;
use tb::xtb::gxtb;

use anyhow::{bail, Context, Result};
use mctc::io::{read_structure, CoordinateUnit};
use tb::scf::{InitialGuess, ScfEigensolver};

use tb::xtb::Gxtb;
use tb::ScfOptions;

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if !(5..=8).contains(&args.len()) {
        bail!("usage: {} INPUT.xyz CHARGE UNPAIRED REPS [iterative|resident] [energy|gradient] [warm|restart|geometry]", args[0]);
    }
    let mut structure = read_structure(Path::new(&args[1]), None, CoordinateUnit::Angstrom)
        .with_context(|| format!("read {}", args[1]))?;
    structure.total_charge = args[2].parse::<f64>().context("parse charge")?;
    structure.num_unpaired = args[3].parse::<usize>().context("parse unpaired")?;
    let reps = args[4].parse::<usize>().context("parse reps")?;
    let resident = match args.get(5).map(String::as_str).unwrap_or("iterative") {
        "iterative" => false,
        "resident" => true,
        other => bail!("unknown execution mode: {other}"),
    };
    let gradient = match args.get(6).map(String::as_str).unwrap_or("energy") {
        "energy" => false,
        "gradient" => true,
        other => bail!("unknown property: {other}"),
    };
    let lifecycle = args.get(7).map(String::as_str).unwrap_or("warm");
    if !["warm", "restart", "geometry"].contains(&lifecycle) {
        bail!("unknown lifecycle: {lifecycle}");
    }
    let execution = gxtb::scf::ExecutionPolicy {
        one_electron: gxtb::scf::OneElectronPolicy::WebGpuF32Required,
        scf: if resident {
            gxtb::scf::IterationPolicy::WebGpuF32ResidentScfRequired
        } else {
            gxtb::scf::IterationPolicy::WebGpuF32GenerationPipelineRequired
        },
    };
    let options = ScfOptions {
        initial_guess: Some(InitialGuess::Sad),
        eigensolver: ScfEigensolver::Sygvd,
        max_iter: 400,
        ..ScfOptions::default()
    };
    let mut calculation = Gxtb::default()
        .with_execution(execution)
        .prepare(structure.clone())?;
    for repetition in 0..reps {
        let started = Instant::now();
        if repetition > 0 {
            match lifecycle {
                "restart" => calculation.reset_state(),
                "geometry" => {
                    let mut moved = structure.clone();
                    moved.positions[1].x += if repetition % 2 == 0 { 0.001 } else { -0.001 };
                    calculation.replace_structure(moved, tb::StateReuse::Preserve)?;
                }
                _ => {}
            }
        }
        let result = if gradient {
            let result = calculation.gradient(&options)?;
            if result.gradient.iter().any(|value| !value.is_finite()) {
                bail!("nonfinite gradient");
            }
            result.energy
        } else {
            calculation.energy(&options)?
        };
        if !result.convergence.converged || !result.total.is_finite() {
            bail!("invalid SCF result");
        }
        println!(
            "rep={repetition} wall_ms={:.6} energy={:.15} iterations={} converged={}",
            1.0e3 * started.elapsed().as_secs_f64(),
            result.total,
            result.convergence.iterations,
            result.convergence.converged,
        );
    }
    Ok(())
}

//! Compare cold preparation, persistent fresh-state, and SCF-restart modes.

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use mctc::io::{read_structure, CoordinateUnit};
use tb::xtb::Gxtb;
use tb::xtb::gxtb::scf::{GxtbExecutionPolicy, ScfGxtbScfPolicy};
use tb::ScfOptions;

fn parse_repetitions(value: Option<String>) -> Result<usize, Box<dyn Error>> {
    Ok(value
        .map(|text| text.parse::<usize>())
        .transpose()?
        .unwrap_or(3)
        .max(1))
}

fn execution_policy() -> GxtbExecutionPolicy {
    GxtbExecutionPolicy {
        scf: ScfGxtbScfPolicy::WebGpuF32Required,
        ..GxtbExecutionPolicy::default()
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let geometry = args
        .next()
        .ok_or("usage: gxtb-pipeline-modes GEOMETRY [REPETITIONS]")?;
    let repetitions = parse_repetitions(args.next())?;
    let structure = read_structure(Path::new(&geometry), None, CoordinateUnit::Angstrom)?;
    let options = ScfOptions::default();

    for repetition in 0..repetitions {
        let started = Instant::now();
        let mut calculation = Gxtb::default()
            .with_execution(execution_policy())
            .prepare(structure.clone())?;
        let result = calculation.energy(&options)?;
        println!(
            "mode=cold_session rep={repetition} elapsed_ms={:.6} iterations={} energy={:.16e}",
            1.0e3 * started.elapsed().as_secs_f64(),
            result.convergence.iterations,
            result.total,
        );
    }

    let mut persistent_fresh = Gxtb::default()
        .with_execution(execution_policy())
        .prepare(structure.clone())?;
    for repetition in 0..repetitions {
        persistent_fresh.reset_state();
        let started = Instant::now();
        let result = persistent_fresh.energy(&options)?;
        println!(
            "mode=persistent_fresh_state rep={repetition} elapsed_ms={:.6} iterations={} energy={:.16e}",
            1.0e3 * started.elapsed().as_secs_f64(),
            result.convergence.iterations,
            result.total,
        );
    }

    let mut persistent_restart = Gxtb::default()
        .with_execution(execution_policy())
        .prepare(structure)?;
    for repetition in 0..repetitions {
        let started = Instant::now();
        let result = persistent_restart.energy(&options)?;
        println!(
            "mode=persistent_restart rep={repetition} elapsed_ms={:.6} iterations={} energy={:.16e}",
            1.0e3 * started.elapsed().as_secs_f64(),
            result.convergence.iterations,
            result.total,
        );
    }
    Ok(())
}

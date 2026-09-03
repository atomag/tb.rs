use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use mctc::io::{read_structure, CoordinateUnit};
use tb::scf::{InitialGuess, ScfEigensolver};
use tb::xtb::gxtb::scf::{
    GxtbExecutionPolicy, ScfGxtbOneElectronPolicy, ScfGxtbScfPolicy,
};
use tb::{CalculationOptions, PreparedCalculation, XtbCalculator};

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() != 5 {
        bail!("usage: {} INPUT.xyz CHARGE UNPAIRED REPS", args[0]);
    }
    let mut structure = read_structure(Path::new(&args[1]), None, CoordinateUnit::Angstrom)
        .with_context(|| format!("read {}", args[1]))?;
    structure.total_charge = args[2].parse::<f64>().context("parse charge")?;
    structure.num_unpaired = args[3].parse::<usize>().context("parse unpaired")?;
    let reps = args[4].parse::<usize>().context("parse reps")?;
    let calculator = XtbCalculator::gxtb(&structure)?;
    let options = CalculationOptions {
        initial_guess: Some(InitialGuess::Sad),
        eigensolver: ScfEigensolver::Sygvd,
        max_iterations: 400,
        gxtb_execution: GxtbExecutionPolicy {
            one_electron: ScfGxtbOneElectronPolicy::WebGpuF32Required,
            scf: ScfGxtbScfPolicy::WebGpuF32Required,
        },
        ..CalculationOptions::default()
    };
    let mut calculation = PreparedCalculation::with_options(calculator, structure, options)?;
    for repetition in 0..reps {
        let started = Instant::now();
        let result = calculation.run()?;
        println!(
            "rep={repetition} wall_ms={:.6} energy={:.15} iterations={} converged={}",
            1.0e3 * started.elapsed().as_secs_f64(),
            result.energy,
            result.iterations,
            result.converged,
        );
    }
    Ok(())
}

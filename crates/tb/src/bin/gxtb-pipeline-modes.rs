//! Compare calculator, runtime, and SCF-restart reuse modes.

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use mctc::io::{read_structure, CoordinateUnit};
use tb::wavefunction::Wavefunction;
use tb::xtb::gxtb::scf::{GxtbExecutionPolicy, ScfGxtbScfPolicy};
use tb::xtb::singlepoint::xtb_singlepoint;
use tb::{CalculationOptions, PreparedCalculation, XtbCalculator};

fn parse_repetitions(value: Option<String>) -> Result<usize, Box<dyn Error>> {
    Ok(value
        .map(|text| text.parse::<usize>())
        .transpose()?
        .unwrap_or(3)
        .max(1))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let geometry = args
        .next()
        .ok_or("usage: gxtb-pipeline-modes GEOMETRY [REPETITIONS]")?;
    let repetitions = parse_repetitions(args.next())?;
    let structure = read_structure(Path::new(&geometry), None, CoordinateUnit::Angstrom)?;
    let options = CalculationOptions {
        gxtb_execution: GxtbExecutionPolicy {
            scf: ScfGxtbScfPolicy::WebGpuF32Required,
            ..GxtbExecutionPolicy::default()
        },
        ..CalculationOptions::default()
    };

    let calculator_only = XtbCalculator::gxtb(&structure)?;
    for repetition in 0..repetitions {
        let mut wavefunction = Wavefunction::new(calculator_only.basis(), &structure)?;
        let started = Instant::now();
        let result = xtb_singlepoint(
            &structure,
            &calculator_only,
            &mut wavefunction,
            options.clone(),
        )?;
        println!(
            "mode=calculator_only rep={repetition} elapsed_ms={:.6} iterations={} energy={:.16e}",
            1.0e3 * started.elapsed().as_secs_f64(),
            result.iterations,
            result.energy,
        );
    }

    let restart_calculator = XtbCalculator::gxtb(&structure)?;
    let mut restart_wavefunction = Wavefunction::new(restart_calculator.basis(), &structure)?;
    for repetition in 0..repetitions {
        let started = Instant::now();
        let result = xtb_singlepoint(
            &structure,
            &restart_calculator,
            &mut restart_wavefunction,
            options.clone(),
        )?;
        println!(
            "mode=restart_fresh_runtime rep={repetition} elapsed_ms={:.6} iterations={} energy={:.16e}",
            1.0e3 * started.elapsed().as_secs_f64(), result.iterations, result.energy,
        );
    }

    let fresh_session_calculator = XtbCalculator::gxtb(&structure)?;
    let mut persistent_fresh = PreparedCalculation::with_options(
        fresh_session_calculator,
        structure.clone(),
        options.clone(),
    )?;
    for repetition in 0..repetitions {
        persistent_fresh.reset_electronic_state()?;
        let started = Instant::now();
        let result = persistent_fresh.run()?;
        println!(
            "mode=persistent_runtime_fresh_state rep={repetition} elapsed_ms={:.6} iterations={} energy={:.16e}",
            1.0e3 * started.elapsed().as_secs_f64(), result.iterations, result.energy,
        );
    }

    let restart_session_calculator = XtbCalculator::gxtb(&structure)?;
    let mut persistent_restart =
        PreparedCalculation::with_options(restart_session_calculator, structure, options)?;
    for repetition in 0..repetitions {
        let started = Instant::now();
        let result = persistent_restart.run()?;
        println!(
            "mode=persistent_runtime_restart rep={repetition} elapsed_ms={:.6} iterations={} energy={:.16e}",
            1.0e3 * started.elapsed().as_secs_f64(), result.iterations, result.energy,
        );
    }
    Ok(())
}

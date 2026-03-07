use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, ValueEnum};
use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit, Structure};
use tblite::scf::iterator::InitialGuess;
use tblite::wavefunction::Wavefunction;
use tblite::xtb::calculator::XtbCalculator;
use tblite::xtb::singlepoint::{xtb_singlepoint, AccuracySettings};

#[derive(Parser)]
#[command(name = "parity_properties")]
struct Cli {
    #[arg(value_name = "FILE")]
    input: PathBuf,

    #[arg(short, long, value_enum, default_value = "gfn2")]
    method: Method,

    #[arg(short, long, default_value = "0")]
    charge: i32,

    #[arg(short = 'U', long, default_value = "0")]
    unpaired: usize,

    #[arg(long, value_enum, default_value = "sad")]
    guess: Guess,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Method {
    Gfn2,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Guess {
    Sad,
    Core,
    Atomic,
    Eeq,
}

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let mut structure = read_structure(&cli.input, None, CoordinateUnit::Angstrom)
        .with_context(|| format!("failed to read input geometry {}", cli.input.display()))?;
    apply_electronic_state(&mut structure, cli.charge, cli.unpaired);

    let calc = match cli.method {
        Method::Gfn2 => XtbCalculator::new_gfn2(&structure)?,
    };

    let mut wfn = Wavefunction::new(&calc.basis, &structure)?;
    let settings = AccuracySettings {
        compute_gradient: true,
        initial_guess: Some(map_initial_guess(cli.guess)),
        ..AccuracySettings::default()
    };
    let result = xtb_singlepoint(&structure, &calc, &mut wfn, settings)?;

    println!("total_energy_ha={:.16}", result.energy);
    println!("scf_energy_ha={:.16}", result.scf_energy);
    println!("classical_energy_ha={:.16}", result.classical_energy);
    println!("converged={}", result.converged);
    println!("iterations={}", result.iterations);
    print_matrix("gradient", result.gradient.as_ref())?;
    print_matrix("stress", result.stress.as_ref())?;

    Ok(())
}

fn apply_electronic_state(structure: &mut Structure, charge: i32, unpaired: usize) {
    structure.total_charge = charge as Real;
    structure.num_unpaired = unpaired;
}

fn map_initial_guess(guess: Guess) -> InitialGuess {
    match guess {
        Guess::Sad => InitialGuess::Sad,
        Guess::Core => InitialGuess::Core,
        Guess::Atomic => InitialGuess::Atomic,
        Guess::Eeq => InitialGuess::Eeq,
    }
}

fn print_matrix(name: &str, matrix: Option<&ndarray::Array2<Real>>) -> Result<()> {
    let Some(matrix) = matrix else {
        println!("{name}_rows=0");
        println!("{name}_cols=0");
        println!("{name}_data=");
        return Ok(());
    };

    let rows = matrix.nrows();
    let cols = matrix.ncols();
    let data = matrix
        .iter()
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(",");
    if rows * cols != matrix.len() {
        return Err(anyhow!("invalid {name} shape"));
    }

    println!("{name}_rows={rows}");
    println!("{name}_cols={cols}");
    println!("{name}_data={data}");
    Ok(())
}

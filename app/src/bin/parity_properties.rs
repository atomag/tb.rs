use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{ArgAction, Parser, ValueEnum};
use mctc::env::Real;
use tblite::scf::ScfEigensolver;
use tblite::xtb::fixture::{
    write_singlepoint_legacy_key_values_from_file, FixtureDispersion, FixtureGuess,
    FixtureInputFormat, FixtureInputUnit, FixtureMethod, SinglepointFixtureRequest,
};

#[derive(Parser)]
#[command(name = "parity_properties")]
struct Cli {
    #[arg(value_name = "FILE")]
    input: PathBuf,

    #[arg(short, long, value_enum, default_value = "gfn2")]
    method: Method,

    #[arg(long, value_enum, default_value = "default")]
    dispersion: Dispersion,

    #[arg(long, value_enum, default_value = "auto")]
    input_format: InputFormat,

    #[arg(long, value_enum, default_value = "angstrom")]
    input_unit: InputUnit,

    #[arg(short, long, default_value = "0")]
    charge: i32,

    #[arg(short = 'U', long, default_value = "0")]
    unpaired: usize,

    #[arg(long)]
    spin_polarized: bool,

    #[arg(long, value_enum, default_value = "sygvd")]
    solver: Solver,

    #[arg(long)]
    iterations: Option<usize>,

    #[arg(long)]
    accuracy: Option<Real>,

    #[arg(long)]
    etemp: Option<Real>,

    #[arg(long, value_enum, default_value = "sad")]
    guess: Guess,

    #[arg(long)]
    dump_d4_state: bool,

    #[arg(long = "no-gradient", action = ArgAction::SetFalse, default_value_t = true)]
    compute_gradient: bool,

    #[arg(long, value_name = "FILE")]
    d4_override_q_file: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Method {
    Gfn2,
    Gxtb,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Dispersion {
    Default,
    None,
    D4,
    D4S,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum InputFormat {
    Auto,
    Xyz,
    Coord,
    Sdf,
    Poscar,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum InputUnit {
    Angstrom,
    Bohr,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Guess {
    Sad,
    Eeq,
    Ceh,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Solver {
    Sygvr,
    Sygvd,
}

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let request = SinglepointFixtureRequest {
        method: map_method(cli.method),
        dispersion: map_dispersion(cli.dispersion),
        input_format: map_input_format(cli.input_format),
        input_unit: map_input_unit(cli.input_unit),
        charge: cli.charge,
        unpaired: cli.unpaired,
        spin_polarized: cli.spin_polarized,
        solver: map_solver(cli.solver),
        max_iterations: cli.iterations,
        accuracy: cli.accuracy,
        electronic_temperature_kelvin: cli.etemp,
        guess: map_guess(cli.guess),
        compute_gradient: cli.compute_gradient,
        dump_d4_state: cli.dump_d4_state,
        d4_override_charges: cli
            .d4_override_q_file
            .as_ref()
            .map(parse_q_file)
            .transpose()?,
    };
    let stdout = std::io::stdout();
    let handle = std::io::BufWriter::new(stdout.lock());
    write_singlepoint_legacy_key_values_from_file(&cli.input, &request, handle).with_context(
        || {
            format!(
                "failed to generate parity fixture from {}",
                cli.input.display()
            )
        },
    )?;

    Ok(())
}

fn map_method(method: Method) -> FixtureMethod {
    match method {
        Method::Gfn2 => FixtureMethod::Gfn2,
        Method::Gxtb => FixtureMethod::Gxtb,
    }
}

fn map_dispersion(dispersion: Dispersion) -> FixtureDispersion {
    match dispersion {
        Dispersion::Default => FixtureDispersion::Default,
        Dispersion::None => FixtureDispersion::None,
        Dispersion::D4 => FixtureDispersion::D4,
        Dispersion::D4S => FixtureDispersion::D4S,
    }
}

fn map_input_format(format: InputFormat) -> FixtureInputFormat {
    match format {
        InputFormat::Auto => FixtureInputFormat::Auto,
        InputFormat::Xyz => FixtureInputFormat::Xyz,
        InputFormat::Coord => FixtureInputFormat::Coord,
        InputFormat::Sdf => FixtureInputFormat::Sdf,
        InputFormat::Poscar => FixtureInputFormat::Poscar,
    }
}

fn map_input_unit(unit: InputUnit) -> FixtureInputUnit {
    match unit {
        InputUnit::Angstrom => FixtureInputUnit::Angstrom,
        InputUnit::Bohr => FixtureInputUnit::Bohr,
    }
}

fn map_guess(guess: Guess) -> FixtureGuess {
    match guess {
        Guess::Sad => FixtureGuess::Sad,
        Guess::Eeq => FixtureGuess::Eeq,
        Guess::Ceh => FixtureGuess::Ceh,
    }
}

fn map_solver(solver: Solver) -> ScfEigensolver {
    match solver {
        Solver::Sygvr => ScfEigensolver::Sygvr,
        Solver::Sygvd => ScfEigensolver::Sygvd,
    }
}

fn parse_q_file(path: &PathBuf) -> Result<Vec<Real>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read D4 override charge file {}", path.display()))?;
    let values = raw
        .split(|ch: char| ch.is_ascii_whitespace() || ch == ',' || ch == ';')
        .filter(|token| !token.is_empty())
        .map(|token| {
            token.parse::<Real>().with_context(|| {
                format!(
                    "failed to parse charge value `{token}` in {}",
                    path.display()
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_properties_default_solver_is_sygvd() {
        let cli = Cli::try_parse_from(["parity_properties", "tests/parity_systems/CeCl3.xyz"])
            .expect("default parity_properties invocation should parse");

        assert!(matches!(cli.solver, Solver::Sygvd));
    }

    #[test]
    fn parity_properties_accepts_gxtb_method() {
        let cli = Cli::try_parse_from([
            "parity_properties",
            "tests/parity_systems/water.xyz",
            "--method",
            "gxtb",
        ])
        .expect("parity_properties should accept g-xTB fixture generation");

        assert!(matches!(cli.method, Method::Gxtb));
    }

    #[test]
    fn parity_properties_accepts_ceh_guess() {
        let parsed = Cli::try_parse_from([
            "parity_properties",
            "tests/parity_systems/BF3.xyz",
            "--guess",
            "ceh",
        ]);

        if let Err(err) = parsed {
            panic!("parity_properties should accept the Fortran CEH guess option: {err}");
        }
    }

    #[test]
    fn parity_properties_accepts_energy_only_mode() {
        let parsed = Cli::try_parse_from([
            "parity_properties",
            "tests/parity_systems/water.xyz",
            "--method",
            "gxtb",
            "--dispersion",
            "none",
            "--no-gradient",
        ])
        .expect("parity_properties should accept energy-only g-xTB fixture generation");

        assert!(matches!(parsed.method, Method::Gxtb));
        assert!(matches!(parsed.dispersion, Dispersion::None));
        assert!(!parsed.compute_gradient);
    }
}

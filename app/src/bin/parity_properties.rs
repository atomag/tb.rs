use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, ValueEnum};
use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit, Structure};
use tblite::scf::iterator::InitialGuess;
use tblite::wavefunction::{get_molecular_dipole_moment, Wavefunction};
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
    print_final_state(&structure, &wfn)?;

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

fn print_final_state(structure: &Structure, wfn: &Wavefunction) -> Result<()> {
    let nat = structure.natoms;
    let positions = ndarray::Array2::from_shape_vec(
        (nat, 3),
        structure
            .positions
            .iter()
            .flat_map(|pos| [pos.x, pos.y, pos.z])
            .collect(),
    )
    .map_err(|e| anyhow!("invalid position shape for final-state dump: {e}"))?;

    let qat_charge = wfn
        .qat
        .first()
        .cloned()
        .unwrap_or_else(|| ndarray::Array1::zeros(nat));
    let qat_spin = if wfn.qat.len() > 1 {
        wfn.qat[1].clone()
    } else {
        ndarray::Array1::zeros(nat)
    };
    let dpat_charge = wfn
        .dpat
        .first()
        .cloned()
        .unwrap_or_else(|| ndarray::Array2::zeros((3, nat)));
    let dipole = get_molecular_dipole_moment(&qat_charge, &positions, &dpat_charge);
    let dipole_norm = dipole.iter().map(|x| x * x).sum::<Real>().sqrt();

    println!(
        "DBG_FINAL_STATE nspin={} nat={} nao={} qat_charge_norm={:.16e} qat_spin_norm={:.16e} dipole_norm={:.16e} dipx={:.16e} dipy={:.16e} dipz={:.16e}",
        wfn.nspin,
        nat,
        wfn.emo.first().map(|x| x.len()).unwrap_or(0),
        qat_charge.iter().map(|x| x * x).sum::<Real>().sqrt(),
        qat_spin.iter().map(|x| x * x).sum::<Real>().sqrt(),
        dipole_norm,
        dipole[0],
        dipole[1],
        dipole[2]
    );
    print_dbg_vector("DBG_FINAL_QAT", "charge", &qat_charge);
    print_dbg_vector("DBG_FINAL_QAT", "spin", &qat_spin);

    for ispin in 0..wfn.nspin.min(wfn.emo.len()).min(wfn.focc.len()) {
        let (homo, lumo) = frontier_indices(&wfn.focc[ispin]);
        let homo_e = homo
            .and_then(|idx| wfn.emo[ispin].get(idx).copied())
            .unwrap_or(0.0);
        let lumo_e = lumo
            .and_then(|idx| wfn.emo[ispin].get(idx).copied())
            .unwrap_or(0.0);
        let homo_occ = homo
            .and_then(|idx| wfn.focc[ispin].get(idx).copied())
            .unwrap_or(0.0);
        let lumo_occ = lumo
            .and_then(|idx| wfn.focc[ispin].get(idx).copied())
            .unwrap_or(0.0);
        let gap = if homo.is_some() && lumo.is_some() {
            lumo_e - homo_e
        } else {
            0.0
        };
        println!(
            "DBG_FINAL_FRONTIER spin={} homo={} lumo={} homo_e={:.16e} lumo_e={:.16e} homo_occ={:.16e} lumo_occ={:.16e} gap={:.16e}",
            ispin,
            homo.map(|i| i as i64).unwrap_or(-1),
            lumo.map(|i| i as i64).unwrap_or(-1),
            homo_e,
            lumo_e,
            homo_occ,
            lumo_occ,
            gap
        );
    }

    Ok(())
}

fn print_dbg_vector(prefix: &str, label: &str, values: &ndarray::Array1<Real>) {
    let data = values
        .iter()
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(" ");
    println!("{prefix} label={label} n={} {}", values.len(), data);
}

fn frontier_indices(occupations: &ndarray::Array1<Real>) -> (Option<usize>, Option<usize>) {
    let homo = occupations.iter().rposition(|occ| occ.abs() > 1.0e-8);
    let lumo = homo.and_then(|idx| {
        if idx + 1 < occupations.len() {
            Some(idx + 1)
        } else {
            None
        }
    });
    (homo, lumo)
}

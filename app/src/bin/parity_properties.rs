use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, ValueEnum};
use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit, Structure};
use ndarray::{Array1, Array2};
use tblite::container::ContainerCache;
use tblite::disp::d4::{D4DebugState, D4Dispersion};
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

    #[arg(long)]
    spin_polarized: bool,

    #[arg(long, value_enum, default_value = "sad")]
    guess: Guess,

    #[arg(long)]
    dump_d4_state: bool,

    #[arg(long, value_name = "FILE")]
    d4_override_q_file: Option<PathBuf>,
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
        Method::Gfn2 => {
            let calc = XtbCalculator::new_gfn2(&structure)?;
            if cli.spin_polarized {
                calc.with_spin_polarization(&structure)
            } else {
                calc
            }
        }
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
    if cli.dump_d4_state {
        print_d4_state(
            &structure,
            cli.method,
            &wfn,
            cli.d4_override_q_file.as_ref(),
        )?;
    }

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

fn print_d4_state(
    structure: &Structure,
    method: Method,
    wfn: &Wavefunction,
    override_q_file: Option<&PathBuf>,
) -> Result<()> {
    let d4 = match method {
        Method::Gfn2 => D4Dispersion::from_gfn2(structure),
    };
    let mut cache = ContainerCache::new();
    let q = if let Some(path) = override_q_file {
        parse_q_file(path, structure.natoms)?
    } else {
        wfn.qat
            .first()
            .cloned()
            .unwrap_or_else(|| Array1::zeros(structure.natoms))
    };
    let state = d4.debug_state_from_charge(structure, &mut cache, &q)?;
    print_d4_debug_state(&state);
    Ok(())
}

fn parse_q_file(path: &PathBuf, nat: usize) -> Result<Array1<Real>> {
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
    if values.len() != nat {
        return Err(anyhow!(
            "D4 override charge file {} has {} values, expected {}",
            path.display(),
            values.len(),
            nat
        ));
    }
    Ok(Array1::from_vec(values))
}

fn print_d4_debug_state(state: &D4DebugState) {
    let vat_norm = state.vat.iter().map(|x| x * x).sum::<Real>().sqrt();
    let pair_sigma_norm = matrix_norm(&state.pair_sigma);
    let chain_sigma_norm = matrix_norm(&state.chain_sigma);
    println!(
        "DBG_D4_POT q_norm={:.12e} q1={:.12e} q2={:.12e} gw_norm={:.12e} gw11={:.12e} gw21={:.12e} dq_norm={:.12e} dq11={:.12e} dq21={:.12e} vv_norm={:.12e} vv11={:.12e} vv21={:.12e} vat_norm={:.12e} vat1={:.12e} vat2={:.12e}",
        vector_norm(&state.q),
        state.q.get(0).copied().unwrap_or(0.0),
        state.q.get(1).copied().unwrap_or(0.0),
        matrix_norm(&state.gwvec),
        matrix_value(&state.gwvec, 0, 0),
        matrix_value(&state.gwvec, 1, 0),
        matrix_norm(&state.dgwdq),
        matrix_value(&state.dgwdq, 0, 0),
        matrix_value(&state.dgwdq, 1, 0),
        matrix_norm(&state.vvec_eff),
        matrix_value(&state.vvec_eff, 0, 0),
        matrix_value(&state.vvec_eff, 1, 0),
        vat_norm,
        state.vat.get(0).copied().unwrap_or(0.0),
        state.vat.get(1).copied().unwrap_or(0.0),
    );
    println!(
        "DBG_D4_DERIV q_norm={:.12e} q1={:.12e} q2={:.12e} gcn_norm={:.12e} gcn11={:.12e} gcn21={:.12e} dc6cn_norm={:.12e} dc611={:.12e} dc612={:.12e} dc621={:.12e} dc6q_norm={:.12e} dc6q11={:.12e} dedcn_norm={:.12e} dedcn1={:.12e} dedcn2={:.12e} pair_sigma_norm={:.12e} pair_s11={:.12e} chain_sigma_norm={:.12e} chain_s11={:.12e}",
        vector_norm(&state.q),
        state.q.get(0).copied().unwrap_or(0.0),
        state.q.get(1).copied().unwrap_or(0.0),
        matrix_norm(&state.gwdcn),
        matrix_value(&state.gwdcn, 0, 0),
        matrix_value(&state.gwdcn, 1, 0),
        matrix_norm(&state.dc6dcn),
        matrix_value(&state.dc6dcn, 0, 0),
        matrix_value(&state.dc6dcn, 0, 1),
        matrix_value(&state.dc6dcn, 1, 0),
        matrix_norm(&state.dc6dq),
        matrix_value(&state.dc6dq, 0, 0),
        vector_norm(&state.dedcn),
        state.dedcn.get(0).copied().unwrap_or(0.0),
        state.dedcn.get(1).copied().unwrap_or(0.0),
        pair_sigma_norm,
        matrix_value(&state.pair_sigma, 0, 0),
        chain_sigma_norm,
        matrix_value(&state.chain_sigma, 0, 0),
    );
}

fn matrix_norm(matrix: &Array2<Real>) -> Real {
    matrix.iter().map(|x| x * x).sum::<Real>().sqrt()
}

fn vector_norm(vector: &Array1<Real>) -> Real {
    vector.iter().map(|x| x * x).sum::<Real>().sqrt()
}

fn matrix_value(matrix: &Array2<Real>, row: usize, col: usize) -> Real {
    matrix.get((row, col)).copied().unwrap_or(0.0)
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

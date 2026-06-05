use ase::{Atoms, Calculation, Calculator, MolecularDynamics};
use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit, PeriodicBoundary};
use ndarray::{Array1, Array2};
use std::env;
use std::path::PathBuf;

const BOHR_TO_ANGSTROM: Real = 0.529_177_210_92;
const FS_TO_AU: Real = 1.0 / 0.024_188_843_265_05;

#[derive(Debug, Clone)]
struct ZeroCalculator;

impl Calculator for ZeroCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        let forces = Array2::<Real>::zeros((atoms.len(), 3));
        Ok(Calculation {
            energy: 0.0,
            energies: Array1::zeros(atoms.len()),
            classical_energy: 0.0,
            scf_energy: 0.0,
            gradient: properties
                .iter()
                .any(|property| *property == "forces" || *property == "gradient")
                .then(|| forces.mapv(|value| -value)),
            forces: properties
                .iter()
                .any(|property| *property == "forces")
                .then_some(forces),
            stress: properties
                .iter()
                .any(|property| *property == "stress")
                .then(|| Array2::zeros((3, 3))),
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

fn parse_periodic(value: &str) -> Result<PeriodicBoundary, String> {
    match value {
        "none" => Ok(PeriodicBoundary::None),
        "chain" => Ok(PeriodicBoundary::Chain),
        "slab" => Ok(PeriodicBoundary::Slab),
        "bulk" => Ok(PeriodicBoundary::Bulk),
        other => Err(format!("invalid periodic mode '{other}'")),
    }
}

fn parse_bool(value: &str) -> Result<bool, String> {
    match value {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        other => Err(format!("invalid bool '{other}'")),
    }
}

fn parse_velocities(value: &str, natoms: usize) -> Result<Vec<[Real; 3]>, String> {
    let rows = value
        .split(';')
        .filter(|row| !row.trim().is_empty())
        .map(|row| {
            let values = row
                .split(',')
                .map(|item| {
                    item.trim()
                        .parse::<Real>()
                        .map_err(|err| format!("invalid velocity '{item}': {err}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            if values.len() != 3 {
                return Err(format!("velocity row '{row}' does not have three columns"));
            }
            Ok([
                values[0] / BOHR_TO_ANGSTROM / FS_TO_AU,
                values[1] / BOHR_TO_ANGSTROM / FS_TO_AU,
                values[2] / BOHR_TO_ANGSTROM / FS_TO_AU,
            ])
        })
        .collect::<Result<Vec<_>, _>>()?;
    if rows.len() != natoms {
        return Err(format!(
            "velocity row count mismatch: got {}, expected {}",
            rows.len(),
            natoms
        ));
    }
    Ok(rows)
}

fn flatten_positions(atoms: &Atoms) -> String {
    atoms
        .positions()
        .iter()
        .flat_map(|position| {
            [
                position.x * BOHR_TO_ANGSTROM,
                position.y * BOHR_TO_ANGSTROM,
                position.z * BOHR_TO_ANGSTROM,
            ]
        })
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn flatten_velocities(atoms: &Atoms) -> String {
    atoms
        .velocities()
        .iter()
        .flat_map(|velocity| {
            [
                velocity.x * BOHR_TO_ANGSTROM * FS_TO_AU,
                velocity.y * BOHR_TO_ANGSTROM * FS_TO_AU,
                velocity.z * BOHR_TO_ANGSTROM * FS_TO_AU,
            ]
        })
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn flatten_cell(atoms: &Atoms) -> String {
    atoms
        .cell()
        .map(|cell| {
            (0..3)
                .flat_map(|col| (0..3).map(move |row| cell[(row, col)] * BOHR_TO_ANGSTROM))
                .map(|value| format!("{value:.16e}"))
                .collect::<Vec<_>>()
                .join(",")
        })
        .unwrap_or_default()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = env::args().collect::<Vec<_>>();
    if args.len() != 16 {
        eprintln!(
            "usage: {} <input> <periodic> <mode> <steps> <dt_fs> <temperature_k> <taut_fs> <taup_fs> <pressure_ev_a3> <compressibility_a3_ev> <friction_per_fs> <andersen_prob> <fix_com> <seed> <velocities_csv>",
            args[0]
        );
        std::process::exit(2);
    }

    let input = PathBuf::from(&args[1]);
    let periodic = parse_periodic(&args[2])?;
    let mode = args[3].as_str();
    let steps = args[4].parse::<usize>()?;
    let dt_fs = args[5].parse::<Real>()?;
    let temperature_k = args[6].parse::<Real>()?;
    let taut_fs = args[7].parse::<Real>()?;
    let taup_fs = args[8].parse::<Real>()?;
    let pressure = args[9].parse::<Real>()?;
    let compressibility = args[10].parse::<Real>()?;
    let friction = args[11].parse::<Real>()?;
    let andersen_probability = args[12].parse::<Real>()?;
    let fix_com = parse_bool(&args[13])?;
    let seed = args[14].parse::<u64>()?;

    let mut structure = read_structure(&input, None, CoordinateUnit::Angstrom)?;
    structure.periodic = periodic;
    let mut atoms = Atoms::from_structure(structure);
    let velocities = parse_velocities(&args[15], atoms.len())?;
    atoms.set_velocities_bohr_per_au(&velocities)?;

    let md = match mode {
        "velocity-verlet" => MolecularDynamics::velocity_verlet(),
        "nvt-berendsen" => MolecularDynamics::nvt_berendsen(),
        "npt-berendsen" => MolecularDynamics::npt_berendsen(),
        "langevin" => MolecularDynamics::langevin(),
        "andersen" => MolecularDynamics::andersen(),
        other => return Err(format!("invalid MD mode '{other}'").into()),
    }
    .with_steps(steps)
    .with_timestep_fs(dt_fs)
    .with_temperature_k(temperature_k)
    .with_taut_fs(taut_fs)
    .with_taup_fs(taup_fs)
    .with_pressure_ev_per_angstrom3(pressure)
    .with_compressibility_angstrom3_per_ev(compressibility)
    .with_friction_per_fs(friction)
    .with_andersen_probability(andersen_probability)
    .with_fix_com(fix_com)
    .with_seed(seed);

    let mut calc = ZeroCalculator;
    let result = md.run(&mut atoms, &mut calc)?;

    println!("steps={}", result.steps);
    println!("final_kinetic_ha={:.16e}", result.final_kinetic_energy);
    println!("final_temperature_k={:.16e}", result.final_temperature_k);
    println!("positions_angstrom={}", flatten_positions(&atoms));
    println!("velocities_angstrom_per_fs={}", flatten_velocities(&atoms));
    println!("cell_angstrom={}", flatten_cell(&atoms));

    Ok(())
}

use ase::{Atoms, FixAtoms, Method, TbCalculator, TbOptimizer};
use mctc::io::{read_poscar, write_structure, CoordinateUnit, PeriodicBoundary};
use std::env;
use std::fs::File;
use std::path::PathBuf;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_92;
const HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: f64 = HARTREE_TO_EV / BOHR_TO_ANGSTROM;

fn parse_periodic(value: &str) -> Result<PeriodicBoundary, String> {
    match value {
        "none" => Ok(PeriodicBoundary::None),
        "chain" => Ok(PeriodicBoundary::Chain),
        "slab" => Ok(PeriodicBoundary::Slab),
        "bulk" => Ok(PeriodicBoundary::Bulk),
        other => Err(format!(
            "invalid periodic mode '{other}', expected none|chain|slab|bulk"
        )),
    }
}

fn parse_fixed_indices(value: &str) -> Result<Vec<usize>, String> {
    if value.trim().is_empty() || value == "-" {
        return Ok(Vec::new());
    }
    value
        .split(',')
        .filter(|item| !item.trim().is_empty())
        .map(|item| {
            item.trim()
                .parse::<usize>()
                .map_err(|err| format!("invalid fixed atom index '{item}': {err}"))
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = env::args().collect::<Vec<_>>();
    if args.len() < 6 || args.len() > 10 {
        eprintln!(
            "usage: {} <input.poscar> <output.poscar> <periodic> <max_steps> <fmax_ev_per_angstrom> [maxstep_angstrom] [alpha] [lbfgs|lbfgs-line-search] [fixed_indices_csv]",
            args[0]
        );
        std::process::exit(2);
    }

    let input = PathBuf::from(&args[1]);
    let output = PathBuf::from(&args[2]);
    let periodic = parse_periodic(&args[3])?;
    let max_steps = args[4].parse::<usize>()?;
    let fmax_ev_per_angstrom = args[5].parse::<f64>()?;
    let maxstep_angstrom = args
        .get(6)
        .map(|value| value.parse::<f64>())
        .transpose()?
        .unwrap_or(0.2);
    let alpha = args
        .get(7)
        .map(|value| value.parse::<f64>())
        .transpose()?
        .unwrap_or(70.0);
    let optimizer_name = args
        .get(8)
        .map(String::as_str)
        .unwrap_or("lbfgs-line-search");
    let fixed_indices = args
        .get(9)
        .map(|value| parse_fixed_indices(value))
        .transpose()?
        .unwrap_or_default();
    let fmax_ha_per_bohr = fmax_ev_per_angstrom / HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;

    let file = File::open(&input)?;
    let mut structure = read_poscar(file, CoordinateUnit::Angstrom)?;
    structure.periodic = periodic;
    let mut atoms = Atoms::from_structure(structure);
    if !fixed_indices.is_empty() {
        atoms.set_constraint(FixAtoms::indices(fixed_indices.clone()))?;
    }
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;
    let initial_energy = atoms.get_potential_energy(&mut calc)?;

    let optimizer = match optimizer_name {
        "lbfgs" => TbOptimizer::lbfgs(),
        "lbfgs-line-search" => TbOptimizer::lbfgs_line_search(),
        other => {
            return Err(
                format!("invalid optimizer '{other}', expected lbfgs|lbfgs-line-search").into(),
            )
        }
    };

    let result = optimizer
        .with_max_steps(max_steps)
        .with_fmax(fmax_ha_per_bohr)
        .with_maxstep_angstrom(maxstep_angstrom)
        .with_alpha(alpha)
        .with_optimize_cell(false)
        .run(&mut atoms, &mut calc)?;

    write_structure(&output, atoms.structure(), None, CoordinateUnit::Angstrom)?;

    println!("backend=rust-ase-tblite");
    println!("optimizer={optimizer_name}");
    println!("maxstep_angstrom={maxstep_angstrom:.16}");
    println!("alpha={alpha:.16}");
    println!("initial_energy_ha={initial_energy:.16}");
    println!("final_energy_ha={:.16}", result.final_energy);
    println!("initial_energy_ev={:.16}", initial_energy * HARTREE_TO_EV);
    println!(
        "final_energy_ev={:.16}",
        result.final_energy * HARTREE_TO_EV
    );
    println!("converged={}", result.converged);
    println!("steps={}", result.steps);
    println!("evaluations={}", result.evaluations);
    println!("fixed_atoms={}", fixed_indices.len());
    println!(
        "final_force_max_ha_per_bohr={:.16e}",
        result.final_force_max
    );
    println!(
        "final_force_rms_ha_per_bohr={:.16e}",
        result.final_force_rms
    );
    println!(
        "final_force_max_ev_per_angstrom={:.16e}",
        result.final_force_max * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
    );
    println!(
        "final_force_rms_ev_per_angstrom={:.16e}",
        result.final_force_rms * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
    );
    println!("natoms={}", atoms.len());
    println!("output={}", output.display());
    for entry in &result.trace {
        println!(
            "trace step={} evals={} energy_ev={:.16} fmax_ev_per_angstrom={:.16e} alpha={:.16e} max_displacement_angstrom={:.16e} history={} curvature_ha={:.16e}",
            entry.step,
            entry.evaluations,
            entry.value * HARTREE_TO_EV,
            entry.gradient_norm * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
            entry.alpha,
            entry.max_displacement * BOHR_TO_ANGSTROM,
            entry.history_len,
            entry.curvature,
        );
    }

    Ok(())
}

use ase::{
    Atoms, Calculator, ClimbingImageNeb, FixAtoms, Method, NebMethod, NebOptimizable, TbCalculator,
    BFGS,
};
use mctc::env::Real;
use ndarray::Array2;
use std::env;
use tblite::xtb::singlepoint::AccuracySettings;

const BOHR_TO_ANGSTROM: Real = 0.529_177_210_92;
const HARTREE_TO_EV: Real = 27.211_386_245_988;
const HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: Real = HARTREE_TO_EV / BOHR_TO_ANGSTROM;

struct CountingTbCalculator {
    inner: TbCalculator,
}

impl CountingTbCalculator {
    fn new(atoms: &Atoms, acc: Real) -> ase::Result<Self> {
        let mut accuracy = AccuracySettings::default();
        accuracy.energy_threshold = 1.0e-6 * acc;
        accuracy.density_threshold = 2.0e-5 * acc;
        accuracy.integral_cutoff = acc;
        Ok(Self {
            inner: TbCalculator::new(Method::Gfn2, atoms)?.with_accuracy(accuracy),
        })
    }

    fn evaluations(&self) -> usize {
        self.inner.evaluations()
    }
}

impl Calculator for CountingTbCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<ase::Calculation> {
        self.inner.calculate(atoms, properties)
    }
}

fn parse_arg(args: &[String], index: usize, default: Real) -> ase::Result<Real> {
    args.get(index)
        .map(|value| {
            value
                .parse::<Real>()
                .map_err(|err| ase::Error::InvalidInput(format!("invalid argument {index}: {err}")))
        })
        .transpose()
        .map(|value| value.unwrap_or(default))
}

fn parse_usize_arg(args: &[String], index: usize, default: usize) -> ase::Result<usize> {
    args.get(index)
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|err| ase::Error::InvalidInput(format!("invalid argument {index}: {err}")))
        })
        .transpose()
        .map(|value| value.unwrap_or(default))
}

fn make_image(h_x_angstrom: Real, h_y_angstrom: Real) -> ase::Result<Atoms> {
    let symbols = ["O", "O", "H"];
    let positions_angstrom = [
        [-1.5, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [h_x_angstrom, h_y_angstrom, 0.0],
    ];
    let positions_bohr = positions_angstrom.map(|position| {
        [
            position[0] / BOHR_TO_ANGSTROM,
            position[1] / BOHR_TO_ANGSTROM,
            position[2] / BOHR_TO_ANGSTROM,
        ]
    });
    let mut atoms =
        Atoms::from_symbols_positions_bohr(&symbols, &positions_bohr)?.with_charge(-1.0);
    atoms.set_constraint(FixAtoms::indices([0, 1]))?;
    Ok(atoms)
}

fn make_images() -> ase::Result<Vec<Atoms>> {
    [(-0.55, 0.0), (0.0, 0.18), (0.55, 0.0)]
        .into_iter()
        .map(|(x, y)| make_image(x, y))
        .collect()
}

fn force_metrics(forces: &Array2<Real>) -> (Real, Real) {
    let mut max_norm = 0.0;
    let mut sum_sq = 0.0;
    for row in 0..forces.nrows() {
        let norm = (forces[[row, 0]] * forces[[row, 0]]
            + forces[[row, 1]] * forces[[row, 1]]
            + forces[[row, 2]] * forces[[row, 2]])
        .sqrt();
        max_norm = Real::max(max_norm, norm);
        sum_sq += norm * norm;
    }
    (max_norm, (sum_sq / forces.nrows() as Real).sqrt())
}

fn print_forces(prefix: &str, forces: &Array2<Real>) {
    println!("{prefix}_rows={}", forces.nrows());
    for row in 0..forces.nrows() {
        println!(
            "{prefix}_{row}={:.16e},{:.16e},{:.16e}",
            forces[[row, 0]],
            forces[[row, 1]],
            forces[[row, 2]]
        );
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = env::args().collect::<Vec<_>>();
    let max_steps = parse_usize_arg(&args, 1, 80)?;
    let fmax_ev_per_angstrom = parse_arg(&args, 2, 0.05)?;
    let maxstep_angstrom = parse_arg(&args, 3, 0.05)?;
    let alpha_ev_per_angstrom2 = parse_arg(&args, 4, 70.0)?;
    let acc = parse_arg(&args, 5, 0.001)?;
    let fmax = fmax_ev_per_angstrom / HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
    let alpha = alpha_ev_per_angstrom2 * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM / HARTREE_TO_EV;

    let images = make_images()?;
    let mut calculators = images
        .iter()
        .map(|image| CountingTbCalculator::new(image, acc))
        .collect::<ase::Result<Vec<_>>>()?;
    let mut neb = ClimbingImageNeb::new(images)
        .with_climb(true)
        .with_method(NebMethod::String)
        .with_spring_constant(0.1);

    let initial_forces = neb.get_forces(&mut calculators)?;
    let (initial_fmax, initial_frms) = force_metrics(&initial_forces);
    print_forces("initial_force_ha_per_bohr", &initial_forces);
    println!(
        "initial_neb_residual_ha_per_bohr={:.16e}",
        neb.residual().unwrap_or(initial_fmax)
    );
    println!("initial_fmax_ha_per_bohr={initial_fmax:.16e}");
    println!("initial_frms_ha_per_bohr={initial_frms:.16e}");
    println!("initial_saddle_image={}", neb.highest_image().unwrap_or(0));
    println!("initial_saddle_energy_ha={:.16e}", neb.potential_energy());

    let result = {
        let mut optimizable = NebOptimizable::new(&mut neb, &mut calculators);
        BFGS::new()
            .with_max_steps(max_steps)
            .with_fmax(fmax)
            .with_maxstep_angstrom(maxstep_angstrom)
            .with_alpha(alpha)
            .run(&mut optimizable)?
    };

    let saddle = neb.highest_image().unwrap_or(0);
    let saddle_h = neb.images()[saddle].positions()[2];
    let residual = neb.residual().unwrap_or(result.final_fmax);
    let total_evaluations = calculators
        .iter()
        .map(|calculator| calculator.evaluations())
        .sum::<usize>();

    println!("backend=rust-ase-tb-rs");
    println!("method=gfn2");
    println!("neb_method=string");
    println!("charge=-1");
    println!("acc={acc:.16e}");
    println!("max_steps={max_steps}");
    println!("fmax_ev_per_angstrom={fmax_ev_per_angstrom:.16e}");
    println!("maxstep_angstrom={maxstep_angstrom:.16e}");
    println!("alpha_ev_per_angstrom2={alpha_ev_per_angstrom2:.16e}");
    println!("converged={}", result.converged);
    println!("steps={}", result.steps);
    println!("evaluations={total_evaluations}");
    println!("saddle_image={saddle}");
    println!("saddle_energy_ha={:.16e}", neb.potential_energy());
    println!(
        "saddle_energy_ev={:.16e}",
        neb.potential_energy() * HARTREE_TO_EV
    );
    println!(
        "saddle_h_angstrom={:.16e},{:.16e},{:.16e}",
        saddle_h.x * BOHR_TO_ANGSTROM,
        saddle_h.y * BOHR_TO_ANGSTROM,
        saddle_h.z * BOHR_TO_ANGSTROM
    );
    println!("final_fmax_ha_per_bohr={:.16e}", result.final_fmax);
    println!("final_neb_residual_ha_per_bohr={residual:.16e}");
    println!(
        "final_neb_residual_ev_per_angstrom={:.16e}",
        residual * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
    );

    Ok(())
}

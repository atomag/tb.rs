use ase::{
    Atoms, AtomsOptimizable, Calculator, ClimbingImageNeb, DimerControl, FixAtoms, MinModeAtoms,
    MinModeTranslate, MolecularDynamics, NebMethod, NebOptimizable, Vibrations, BFGS,
};
use mctc::env::Real;
use nalgebra::Vector3;
use ndarray::{Array1, Array2};

const HARTREE_TO_EV: Real = 27.211_386_245_988;
const BOHR_TO_ANGSTROM: Real = 0.529_177_210_92;
const HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: Real = HARTREE_TO_EV / BOHR_TO_ANGSTROM;
const FS_TO_AU: Real = 1.0 / 0.024_188_843_265_05;

const A: Real = 0.55;
const BARRIER: Real = 0.25;
const KY: Real = 4.0;
const KZ: Real = 5.0;
const FMAX_EV_PER_ANGSTROM: Real = 0.01;
const MAXSTEP_ANGSTROM: Real = 0.05;
const ALPHA_EV_PER_ANGSTROM2: Real = 70.0;
const GROUND_STEPS: usize = 80;
const NEB_STEPS: usize = 80;
const DIMER_STEPS: usize = 60;
const MD_TIMESTEP_FS: Real = 0.2;
const MD_STEPS: usize = 8;

#[derive(Debug, Clone)]
struct AnalyticTransferCalculator {
    evaluations: usize,
}

impl AnalyticTransferCalculator {
    fn new() -> Self {
        Self { evaluations: 0 }
    }
}

impl Calculator for AnalyticTransferCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<ase::Calculation> {
        self.evaluations += 1;
        let h = atoms.positions()[2];
        let x = h.x * BOHR_TO_ANGSTROM;
        let y = h.y * BOHR_TO_ANGSTROM;
        let z = h.z * BOHR_TO_ANGSTROM;
        let reduced = x / A;
        let energy_ev =
            BARRIER * (reduced * reduced - 1.0).powi(2) + 0.5 * KY * y * y + 0.5 * KZ * z * z;
        let mut forces = Array2::<Real>::zeros((atoms.len(), 3));
        let fx_ev_per_angstrom = 4.0 * BARRIER * x / (A * A) * (1.0 - reduced * reduced);
        let fy_ev_per_angstrom = -KY * y;
        let fz_ev_per_angstrom = -KZ * z;
        forces[[2, 0]] = fx_ev_per_angstrom / HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
        forces[[2, 1]] = fy_ev_per_angstrom / HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
        forces[[2, 2]] = fz_ev_per_angstrom / HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
        Ok(ase::Calculation {
            energy: energy_ev / HARTREE_TO_EV,
            energies: Array1::zeros(atoms.len()),
            classical_energy: energy_ev / HARTREE_TO_EV,
            scf_energy: 0.0,
            gradient: wants_forces.then(|| forces.mapv(|value| -value)),
            forces: wants_forces.then_some(forces),
            stress: None,
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

fn make_atoms(hx_angstrom: Real, hy_angstrom: Real, hz_angstrom: Real) -> ase::Result<Atoms> {
    let symbols = ["O", "O", "H"];
    let positions = [
        [-1.5 / BOHR_TO_ANGSTROM, 0.0, 0.0],
        [1.5 / BOHR_TO_ANGSTROM, 0.0, 0.0],
        [
            hx_angstrom / BOHR_TO_ANGSTROM,
            hy_angstrom / BOHR_TO_ANGSTROM,
            hz_angstrom / BOHR_TO_ANGSTROM,
        ],
    ];
    let mut atoms = Atoms::from_symbols_positions_bohr(&symbols, &positions)?;
    atoms.set_constraint(FixAtoms::indices([0, 1]))?;
    Ok(atoms)
}

fn optimize_ground(mut atoms: Atoms) -> ase::Result<(Atoms, usize, usize)> {
    let mut calc = AnalyticTransferCalculator::new();
    let result = {
        let mut optimizable = AtomsOptimizable::new(&mut atoms, &mut calc);
        BFGS::new()
            .with_max_steps(GROUND_STEPS)
            .with_fmax(fmax_internal())
            .with_maxstep_angstrom(MAXSTEP_ANGSTROM)
            .with_alpha(alpha_internal())
            .run(&mut optimizable)?
    };
    Ok((atoms, result.steps, calc.evaluations))
}

fn run_md(left: &Atoms) -> ase::Result<(Atoms, usize, Real)> {
    let mut atoms = left.clone();
    let mut velocities = vec![[0.0; 3]; atoms.len()];
    let v_angstrom_per_fs = 0.015;
    velocities[2][1] = v_angstrom_per_fs / (BOHR_TO_ANGSTROM * FS_TO_AU);
    atoms.set_velocities_bohr_per_au(&velocities)?;
    let mut calc = AnalyticTransferCalculator::new();
    let result = MolecularDynamics::velocity_verlet()
        .with_timestep_fs(MD_TIMESTEP_FS)
        .with_steps(MD_STEPS)
        .with_store_frames(false)
        .run(&mut atoms, &mut calc)?;
    Ok((atoms, calc.evaluations, result.final_energy * HARTREE_TO_EV))
}

fn run_neb(left: &Atoms, right: &Atoms) -> ase::Result<(ClimbingImageNeb, usize, usize, bool)> {
    let images = vec![left.clone(), make_atoms(0.0, 0.18, 0.0)?, right.clone()];
    let mut calculators = vec![
        AnalyticTransferCalculator::new(),
        AnalyticTransferCalculator::new(),
        AnalyticTransferCalculator::new(),
    ];
    let mut neb = ClimbingImageNeb::new(images)
        .with_climb(true)
        .with_method(NebMethod::ImprovedTangent)
        .with_spring_constant(0.1);
    let result = {
        let mut optimizable = NebOptimizable::new(&mut neb, &mut calculators);
        BFGS::new()
            .with_max_steps(NEB_STEPS)
            .with_fmax(fmax_internal())
            .with_maxstep_angstrom(MAXSTEP_ANGSTROM)
            .with_alpha(alpha_internal())
            .run(&mut optimizable)?
    };
    let evaluations = calculators
        .iter()
        .map(|calc| calc.evaluations)
        .sum::<usize>();
    Ok((neb, result.steps, evaluations, result.converged))
}

fn run_dimer(saddle: &Atoms) -> ase::Result<(Atoms, usize, usize, Real, bool)> {
    let mut calc = AnalyticTransferCalculator::new();
    let mut start = saddle.clone();
    start.positions_mut()[2].y += 0.05 / BOHR_TO_ANGSTROM;
    let eigenmode = vec![
        Vector3::zeros(),
        Vector3::zeros(),
        Vector3::new(1.0, 0.0, 0.0),
    ];
    let control = DimerControl::new()
        .with_initial_eigenmode_method("displacement")
        .with_displacement_method("vector")
        .with_mask(vec![false, false, true])
        .with_max_num_rot(3)
        .with_maximum_translation(MAXSTEP_ANGSTROM / BOHR_TO_ANGSTROM);
    let mut dimeratoms = MinModeAtoms::new(start, control).with_eigenmode(eigenmode);
    let result =
        MinModeTranslate::new().run(&mut dimeratoms, &mut calc, fmax_internal(), DIMER_STEPS)?;
    Ok((
        dimeratoms.atoms().clone(),
        result.steps,
        calc.evaluations,
        dimeratoms.curvature(),
        result.converged,
    ))
}

fn run_vibrations(saddle: &Atoms) -> ase::Result<(usize, Real, usize)> {
    let mut calc = AnalyticTransferCalculator::new();
    let data = Vibrations::new(saddle)
        .with_indices([2])
        .with_delta_bohr(0.01 / BOHR_TO_ANGSTROM)
        .calculate(saddle, &mut calc)?;
    let frequencies = data.frequencies_cm_inv();
    let imaginary = frequencies
        .iter()
        .filter(|frequency| frequency.imaginary.abs() > 0.0)
        .count();
    let lowest = frequencies
        .iter()
        .map(|frequency| {
            if frequency.imaginary.abs() > 0.0 {
                -frequency.imaginary.abs()
            } else {
                frequency.real
            }
        })
        .fold(Real::INFINITY, Real::min);
    Ok((imaginary, lowest, calc.evaluations))
}

fn h_position_angstrom(atoms: &Atoms) -> [Real; 3] {
    let h = atoms.positions()[2];
    [
        h.x * BOHR_TO_ANGSTROM,
        h.y * BOHR_TO_ANGSTROM,
        h.z * BOHR_TO_ANGSTROM,
    ]
}

fn print_vec(key: &str, values: [Real; 3]) {
    println!(
        "{key}={:.16e},{:.16e},{:.16e}",
        values[0], values[1], values[2]
    );
}

fn fmax_internal() -> Real {
    FMAX_EV_PER_ANGSTROM / HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
}

fn alpha_internal() -> Real {
    ALPHA_EV_PER_ANGSTROM2 * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM / HARTREE_TO_EV
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (left, left_steps, left_evals) = optimize_ground(make_atoms(-0.80, 0.20, 0.0)?)?;
    let (right, right_steps, right_evals) = optimize_ground(make_atoms(0.80, -0.20, 0.0)?)?;
    let (md_atoms, md_evals, md_energy_ev) = run_md(&left)?;
    let (neb, neb_steps, neb_evals, neb_converged) = run_neb(&left, &right)?;
    let saddle_image = neb.highest_image().unwrap_or(1);
    let neb_saddle = neb.images()[saddle_image].clone();
    let (dimer_atoms, dimer_steps, dimer_evals, dimer_curvature, dimer_converged) =
        run_dimer(&neb_saddle)?;
    let (imaginary_modes, lowest_frequency_cm, vib_evals) = run_vibrations(&dimer_atoms)?;
    let dimer_energy_ev = {
        let mut calc = AnalyticTransferCalculator::new();
        dimer_atoms.get_potential_energy(&mut calc)? * HARTREE_TO_EV
    };

    println!("backend=rust-ase-analytic");
    println!("left_steps={left_steps}");
    println!("right_steps={right_steps}");
    println!("ground_evaluations={}", left_evals + right_evals);
    print_vec("left_h_angstrom", h_position_angstrom(&left));
    print_vec("right_h_angstrom", h_position_angstrom(&right));

    println!("md_steps={MD_STEPS}");
    println!("md_evaluations={md_evals}");
    print_vec("md_h_angstrom", h_position_angstrom(&md_atoms));
    println!("md_energy_ev={md_energy_ev:.16e}");

    println!("neb_converged={neb_converged}");
    println!("neb_steps={neb_steps}");
    println!("neb_evaluations={neb_evals}");
    println!("saddle_image={saddle_image}");
    print_vec("neb_saddle_h_angstrom", h_position_angstrom(&neb_saddle));
    println!(
        "neb_saddle_energy_ev={:.16e}",
        neb.potential_energy() * HARTREE_TO_EV
    );

    println!("dimer_converged={dimer_converged}");
    println!("dimer_steps={dimer_steps}");
    println!("dimer_evaluations={dimer_evals}");
    print_vec("dimer_h_angstrom", h_position_angstrom(&dimer_atoms));
    println!("dimer_energy_ev={dimer_energy_ev:.16e}");
    println!(
        "dimer_curvature={:.16e}",
        dimer_curvature * HARTREE_TO_EV / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM)
    );

    println!("imaginary_modes={imaginary_modes}");
    println!("lowest_frequency_cm={lowest_frequency_cm:.16e}");
    println!("vibration_evaluations={vib_evals}");
    Ok(())
}

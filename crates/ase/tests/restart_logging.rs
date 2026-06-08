use ase::{
    Atoms, AtomsOptimizable, BfgsRestart, Calculation, Calculator, MolecularDynamics,
    MolecularDynamicsRestart, OptimizerLog, XyzTrajectory, BFGS,
};
use mctc::env::Real;
use nalgebra::Point3;
use ndarray::{Array1, Array2};
use std::fs;

#[derive(Debug, Clone)]
struct HarmonicCalculator {
    target: Vec<Point3<Real>>,
    spring: Real,
}

impl HarmonicCalculator {
    fn new(target: Vec<Point3<Real>>, spring: Real) -> Self {
        Self { target, spring }
    }
}

impl Calculator for HarmonicCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
        let mut energy = 0.0;
        let mut forces = Array2::<Real>::zeros((atoms.len(), 3));
        for (iat, position) in atoms.positions().iter().enumerate() {
            let displacement = position - self.target[iat];
            energy += 0.5 * self.spring * displacement.norm_squared();
            let force = -self.spring * displacement;
            forces[[iat, 0]] = force.x;
            forces[[iat, 1]] = force.y;
            forces[[iat, 2]] = force.z;
        }
        Ok(Calculation {
            energy,
            energies: Array1::zeros(atoms.len()),
            classical_energy: energy,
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

fn h2_atoms() -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H", "H"], &[[2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
}

fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("ase_rs_restart_{}_{}", std::process::id(), name))
}

#[test]
fn bfgs_writes_log_and_restart_continues_optimization() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    let mut calc = HarmonicCalculator::new(vec![Point3::origin(), Point3::origin()], 1.0);
    let log_path = temp_path("bfgs.log");
    let restart_path = temp_path("bfgs.restart");
    let mut optimizer = BFGS::new()
        .with_alpha(4.0)
        .with_maxstep_bohr(0.5)
        .with_fmax(1.0e-10)
        .with_max_steps(1)
        .with_log(OptimizerLog::create(&log_path)?);

    let first = {
        let mut optimizable = AtomsOptimizable::new(&mut atoms, &mut calc);
        optimizer.run(&mut optimizable)?
    };
    assert!(!first.converged);
    let restart = optimizer.restart();
    restart.save(&restart_path)?;
    let loaded = BfgsRestart::load(&restart_path)?;

    let resumed = {
        let mut optimizable = AtomsOptimizable::new(&mut atoms, &mut calc);
        BFGS::from_restart(loaded)
            .with_max_steps(20)
            .run(&mut optimizable)?
    };

    let log = fs::read_to_string(&log_path)?;
    let _ = fs::remove_file(&log_path);
    let _ = fs::remove_file(&restart_path);

    assert!(log.contains("step"));
    assert!(log.contains("fmax"));
    assert!(resumed.final_fmax < first.final_fmax);
    Ok(())
}

#[test]
fn md_writes_log_trajectory_and_restart_snapshot() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    atoms.set_velocities_bohr_per_au(&[[0.001, 0.0, 0.0], [-0.001, 0.0, 0.0]])?;
    let mut calc = HarmonicCalculator::new(vec![Point3::origin(), Point3::origin()], 0.0);
    let log_path = temp_path("md.log");
    let traj_path = temp_path("md.xyz");
    let restart_path = temp_path("md.restart");
    let mut traj = XyzTrajectory::create(&traj_path)?;

    let result = MolecularDynamics::velocity_verlet()
        .with_timestep_fs(0.25)
        .with_steps(3)
        .with_store_frames(false)
        .with_log_path(&log_path)
        .run_with_writer(&mut atoms, &mut calc, Some(&mut traj))?;

    result.restart.save(&restart_path)?;
    let loaded = MolecularDynamicsRestart::load(&restart_path)?;
    let log = fs::read_to_string(&log_path)?;
    let traj_text = fs::read_to_string(&traj_path)?;
    let _ = fs::remove_file(&log_path);
    let _ = fs::remove_file(&traj_path);
    let _ = fs::remove_file(&restart_path);

    assert_eq!(result.trace.len(), 3);
    assert_eq!(loaded.step, 3);
    assert_eq!(loaded.atoms.len(), atoms.len());
    assert_eq!(loaded.atoms.velocities(), atoms.velocities());
    assert!(log.contains("temperature_k"));
    assert!(traj_text.contains("tb.rs ASE step=1"));
    Ok(())
}

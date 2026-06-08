use ase::{
    Atoms, AtomsOptimizable, Calculation, Calculator, FixCartesian, Optimizable, OptimizerCore,
    BFGS,
};
use mctc::env::Real;
use nalgebra::{Point3, Vector3};
use ndarray::{Array1, Array2};
use std::cell::Cell;
use std::rc::Rc;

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

#[derive(Debug, Clone)]
struct CountingHarmonicCalculator {
    target: Vec<Point3<Real>>,
    spring: Real,
    calls: Rc<Cell<usize>>,
}

impl CountingHarmonicCalculator {
    fn new(target: Vec<Point3<Real>>, spring: Real, calls: Rc<Cell<usize>>) -> Self {
        Self {
            target,
            spring,
            calls,
        }
    }
}

impl Calculator for CountingHarmonicCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        self.calls.set(self.calls.get() + 1);
        HarmonicCalculator::new(self.target.clone(), self.spring).calculate(atoms, properties)
    }
}

fn h2_atoms() -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H", "H"], &[[2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
}

#[test]
fn bfgs_runs_on_generic_atoms_optimizable() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    let target = vec![Point3::origin(), Point3::origin()];
    let mut calc = HarmonicCalculator::new(target, 1.0);

    let result = {
        let mut optimizable = AtomsOptimizable::new(&mut atoms, &mut calc);
        BFGS::new()
            .with_alpha(1.0)
            .with_maxstep_bohr(10.0)
            .with_fmax(1.0e-10)
            .with_max_steps(5)
            .run(&mut optimizable)?
    };

    assert!(result.converged, "{result:?}");
    assert!(atoms.positions()[0].coords.norm() < 1.0e-8);
    assert!(atoms.positions()[1].coords.norm() < 1.0e-8);
    Ok(())
}

#[test]
fn bfgs_reuses_energy_from_force_evaluations() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    let target = vec![Point3::origin(), Point3::origin()];
    let calls = Rc::new(Cell::new(0));
    let mut calc = CountingHarmonicCalculator::new(target, 1.0, calls.clone());

    let result = {
        let mut optimizable = AtomsOptimizable::new(&mut atoms, &mut calc);
        BFGS::new()
            .with_alpha(1.0)
            .with_maxstep_bohr(10.0)
            .with_fmax(1.0e-10)
            .with_max_steps(5)
            .run(&mut optimizable)?
    };

    assert_eq!(result.steps, 1, "{result:?}");
    assert_eq!(calls.get(), result.steps + 1);
    Ok(())
}

#[test]
fn bfgs_respects_fix_cartesian_component_constraints() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    let initial = atoms.positions()[0];
    atoms.set_constraint(FixCartesian::new([0], [true, false, true]))?;
    let target = vec![Point3::new(0.0, 1.5, 0.0), Point3::origin()];
    let mut calc = HarmonicCalculator::new(target, 1.0);

    {
        let mut optimizable = AtomsOptimizable::new(&mut atoms, &mut calc);
        BFGS::new()
            .with_alpha(1.0)
            .with_maxstep_bohr(10.0)
            .with_fmax(1.0e-10)
            .with_max_steps(8)
            .run(&mut optimizable)?;
    }

    assert!((atoms.positions()[0].x - initial.x).abs() < 1.0e-12);
    assert!((atoms.positions()[0].z - initial.z).abs() < 1.0e-12);
    assert!((atoms.positions()[0].y - 1.5).abs() < 1.0e-8);
    assert!(atoms.positions()[1].coords.norm() < 1.0e-8);
    Ok(())
}

#[test]
fn optimizer_core_gradient_norm_matches_ase_max_atom_norm() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    let target = vec![Point3::origin(), Point3::origin()];
    let mut calc = HarmonicCalculator::new(target, 1.0);
    let optimizable = AtomsOptimizable::new(&mut atoms, &mut calc);

    let norms = optimizable.gradient_norms(&[3.0, 4.0, 0.0, 0.0, 0.0, 2.0]);

    assert_eq!(norms, vec![5.0, 2.0]);
    assert_eq!(
        OptimizerCore::max_gradient_norm(&optimizable, &[3.0, 4.0, 0.0, 0.0, 0.0, 2.0]),
        5.0
    );
    Ok(())
}

#[allow(dead_code)]
fn _assert_vector3_send_sync(_: Vector3<Real>) {}

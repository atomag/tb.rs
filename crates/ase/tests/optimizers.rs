use ase::{Atoms, AtomsOptimizable, Calculation, Calculator, MDMin, FIRE};
use mctc::env::Real;
use nalgebra::Point3;
use ndarray::{Array1, Array2};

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

fn displaced_atoms() -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H", "H"], &[[2.0, 0.0, 0.0], [-1.5, 0.5, 0.0]])
}

#[test]
fn fire_converges_generic_atoms_optimizable() -> ase::Result<()> {
    let mut atoms = displaced_atoms()?;
    let target = vec![Point3::origin(), Point3::origin()];
    let mut calc = HarmonicCalculator::new(target, 1.0);

    let result = {
        let mut optimizable = AtomsOptimizable::new(&mut atoms, &mut calc);
        FIRE::new()
            .with_dt(0.05)
            .with_dtmax(0.2)
            .with_maxstep_bohr(0.3)
            .with_fmax(1.0e-8)
            .with_max_steps(500)
            .run(&mut optimizable)?
    };

    assert!(result.converged, "{result:?}");
    assert!(result.steps > 1);
    assert!(result.final_fmax < 1.0e-8);
    assert!(atoms.positions()[0].coords.norm() < 1.0e-6);
    Ok(())
}

#[test]
fn mdmin_converges_generic_atoms_optimizable() -> ase::Result<()> {
    let mut atoms = displaced_atoms()?;
    let target = vec![Point3::origin(), Point3::origin()];
    let mut calc = HarmonicCalculator::new(target, 1.0);

    let result = {
        let mut optimizable = AtomsOptimizable::new(&mut atoms, &mut calc);
        MDMin::new()
            .with_dt(0.05)
            .with_maxstep_bohr(0.2)
            .with_fmax(1.0e-7)
            .with_max_steps(500)
            .run(&mut optimizable)?
    };

    assert!(result.converged, "{result:?}");
    assert!(result.final_fmax < 1.0e-7);
    assert!(atoms.positions()[1].coords.norm() < 1.0e-5);
    Ok(())
}

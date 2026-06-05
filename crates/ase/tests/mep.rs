use ase::{
    Atoms, Calculation, Calculator, ClimbingImageNeb, DimerControl, DimerEigenmodeSearch,
    MinModeAtoms, MinModeTranslate, NebMethod,
};
use mctc::env::Real;
use nalgebra::{Point3, Vector3};
use ndarray::{Array1, Array2};

#[derive(Debug, Clone)]
struct HillCalculator;

impl Calculator for HillCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        let x = atoms.positions()[0].x;
        let energy = -0.5 * x * x;
        let mut forces = Array2::<Real>::zeros((atoms.len(), 3));
        forces[[0, 0]] = x;
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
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
struct QuadraticBowl;

impl Calculator for QuadraticBowl {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        let position = atoms.positions()[0];
        let energy = 0.5 * position.coords.norm_squared();
        let mut forces = Array2::<Real>::zeros((atoms.len(), 3));
        forces[[0, 0]] = -position.x;
        forces[[0, 1]] = -position.y;
        forces[[0, 2]] = -position.z;
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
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

fn one_h(x: Real) -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H"], &[[x, 0.0, 0.0]])
}

#[test]
fn climbing_image_neb_inverts_parallel_force_on_highest_image() -> ase::Result<()> {
    let images = vec![one_h(-1.0)?, one_h(0.2)?, one_h(1.0)?];
    let mut calculators = vec![HillCalculator, HillCalculator, HillCalculator];
    let mut neb = ClimbingImageNeb::new(images)
        .with_method(NebMethod::ImprovedTangent)
        .with_spring_constant(0.1);

    let forces = neb.get_forces(&mut calculators)?;

    assert_eq!(forces.shape(), &[1, 3]);
    assert!((forces[[0, 0]] + 0.2).abs() < 1.0e-12);
    assert!(forces[[0, 1]].abs() < 1.0e-12);
    assert!(forces[[0, 2]].abs() < 1.0e-12);
    assert_eq!(neb.highest_image(), Some(1));
    Ok(())
}

#[test]
fn aseneb_climbing_projection_uses_actual_nonzero_tangent_magnitude() -> ase::Result<()> {
    let images = vec![one_h(-0.1)?, one_h(0.02)?, one_h(0.1)?];
    let mut calculators = vec![HillCalculator, HillCalculator, HillCalculator];
    let mut neb = ClimbingImageNeb::new(images)
        .with_method(NebMethod::Aseneb)
        .with_spring_constant(0.1);

    let forces = neb.get_forces(&mut calculators)?;

    assert!((forces[[0, 0]] + 0.02).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn neb_positions_only_expose_interior_images() -> ase::Result<()> {
    let images = vec![one_h(-1.0)?, one_h(0.0)?, one_h(1.0)?];
    let mut neb = ClimbingImageNeb::new(images);

    assert_eq!(neb.positions(), vec![[0.0, 0.0, 0.0]]);
    neb.set_positions(&[[0.4, 0.0, 0.0]])?;

    assert_eq!(neb.images()[0].positions()[0], Point3::new(-1.0, 0.0, 0.0));
    assert_eq!(neb.images()[1].positions()[0], Point3::new(0.4, 0.0, 0.0));
    assert_eq!(neb.images()[2].positions()[0], Point3::new(1.0, 0.0, 0.0));
    Ok(())
}

#[test]
fn dimer_projected_forces_follow_ase_positive_curvature_rule() -> ase::Result<()> {
    let atoms = one_h(1.0)?;
    let control = DimerControl::new();
    let mut minmode = MinModeAtoms::new(atoms, control)
        .with_eigenmode(vec![Vector3::new(1.0, 0.0, 0.0)])
        .with_curvature(1.0);
    let mut calc = QuadraticBowl;

    let projected = minmode.get_projected_forces(&mut calc)?;

    assert!((projected[[0, 0]] - 1.0).abs() < 1.0e-12);
    assert!(projected[[0, 1]].abs() < 1.0e-12);
    assert!(projected[[0, 2]].abs() < 1.0e-12);
    Ok(())
}

#[test]
fn dimer_translate_takes_forced_maximum_step_for_positive_curvature() -> ase::Result<()> {
    let atoms = one_h(1.0)?;
    let control = DimerControl::new().with_maximum_translation(0.1);
    let mut minmode = MinModeAtoms::new(atoms, control)
        .with_eigenmode(vec![Vector3::new(1.0, 0.0, 0.0)])
        .with_curvature(1.0);
    let mut calc = QuadraticBowl;
    let mut translate = MinModeTranslate::new();

    translate.step(&mut minmode, &mut calc)?;

    assert!((minmode.atoms().positions()[0].x - 1.1).abs() < 1.0e-12);
    assert!((minmode.potential_energy(&mut calc)? - 0.5 * 1.1 * 1.1).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn dimer_eigenmode_search_estimates_curvature_from_virtual_forces() -> ase::Result<()> {
    let atoms = one_h(0.0)?;
    let control = DimerControl::new()
        .with_dimer_separation(1.0e-3)
        .with_max_num_rot(0)
        .with_use_central_forces(false);
    let mut minmode =
        MinModeAtoms::new(atoms, control).with_eigenmode(vec![Vector3::new(1.0, 0.0, 0.0)]);
    let mut calc = QuadraticBowl;

    DimerEigenmodeSearch::new().converge_to_eigenmode(&mut minmode, &mut calc)?;

    assert!((minmode.curvature() - 1.0).abs() < 1.0e-8);
    Ok(())
}

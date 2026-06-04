use ase::{Atoms, FixAtoms, Method, MolecularDynamics, Optimizer, TbCalculator};
use mctc::io::PeriodicBoundary;
use nalgebra::Matrix3;

fn h2_atoms() -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
}

#[test]
fn atoms_exposes_ase_like_state_and_structure() -> ase::Result<()> {
    let mut atoms = h2_atoms()?.with_charge(1.0).with_unpaired(1);
    assert_eq!(atoms.len(), 2);
    assert_eq!(atoms.charge(), 1.0);
    assert_eq!(atoms.unpaired(), 1);
    assert_eq!(atoms.symbols(), vec!["H", "H"]);

    atoms.set_cell(Matrix3::identity(), PeriodicBoundary::Bulk);
    assert_eq!(atoms.pbc(), PeriodicBoundary::Bulk);
    assert!(atoms.cell().is_some());
    Ok(())
}

#[test]
fn tb_calculator_computes_energy_and_forces() -> ase::Result<()> {
    let atoms = h2_atoms()?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;

    let energy = atoms.get_potential_energy(&mut calc)?;
    assert!(energy.is_finite());

    let forces = atoms.get_forces(&mut calc)?;
    assert_eq!(forces.shape(), &[2, 3]);
    assert!(forces.iter().all(|value| value.is_finite()));
    Ok(())
}

#[test]
fn optimizer_and_md_interfaces_are_runnable() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;

    let opt = Optimizer::lbfgs().with_max_steps(1).with_fmax(1.0e-3);
    let opt_result = opt.run(&mut atoms, &mut calc)?;
    assert!(opt_result.steps <= 1);
    assert!(opt_result.final_energy.is_finite());

    let md = MolecularDynamics::velocity_verlet()
        .with_timestep_fs(0.5)
        .with_steps(1);
    let md_result = md.run(&mut atoms, &mut calc)?;
    assert_eq!(md_result.steps, 1);
    assert!(md_result.final_energy.is_finite());
    Ok(())
}

#[test]
fn optimizer_keeps_fixed_atoms_stationary() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    let fixed = atoms.positions()[0];
    atoms.set_constraint(FixAtoms::indices([0]))?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;

    let result = Optimizer::lbfgs_line_search()
        .with_max_steps(2)
        .with_fmax(1.0e-3)
        .run(&mut atoms, &mut calc)?;

    assert!(result.evaluations >= result.steps + 1);
    assert!((atoms.positions()[0] - fixed).norm() < 1.0e-12);
    Ok(())
}

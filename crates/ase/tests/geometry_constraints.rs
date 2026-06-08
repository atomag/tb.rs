use ase::constraints::{FixBondLength, FixBondLengths, FixCom, FixInternals, Hookean};
use ase::geometry::{
    angle, coordination_numbers, dihedral, distance, distance_mic, rdf, NeighborList,
};
use ase::{Atoms, Calculation, Calculator};
use mctc::env::Real;
use mctc::io::PeriodicBoundary;
use nalgebra::Matrix3;
use ndarray::{Array1, Array2};

#[derive(Debug, Clone)]
struct ZeroCalculator;

impl Calculator for ZeroCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
        let forces = Array2::<Real>::zeros((atoms.len(), 3));
        Ok(Calculation {
            energy: 0.0,
            energies: Array1::zeros(atoms.len()),
            classical_energy: 0.0,
            scf_energy: 0.0,
            gradient: wants_forces.then(|| forces.clone()),
            forces: wants_forces.then_some(forces),
            stress: None,
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

fn assert_close(left: Real, right: Real, tol: Real) {
    assert!(
        (left - right).abs() < tol,
        "left={left:.16e} right={right:.16e}"
    );
}

#[test]
fn geometry_distances_angles_dihedrals_and_mic_match_expected_values() -> ase::Result<()> {
    let mut atoms = Atoms::from_symbols_positions_bohr(
        &["H", "H", "H", "H"],
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
    )?;
    atoms.set_cell(Matrix3::identity() * 4.0, PeriodicBoundary::Bulk);

    assert_close(distance(&atoms, 0, 1)?, 1.0, 1.0e-12);
    atoms.positions_mut()[1].x = 3.8;
    assert_close(distance_mic(&atoms, 0, 1)?, 0.2, 1.0e-12);
    atoms.positions_mut()[1].x = 1.0;
    assert_close(angle(&atoms, 0, 1, 2)?, 90.0, 1.0e-12);
    assert_close(dihedral(&atoms, 0, 1, 2, 3)?.abs(), 90.0, 1.0e-12);
    Ok(())
}

#[test]
fn neighbor_list_rdf_and_coordination_use_minimum_image() -> ase::Result<()> {
    let mut atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.1, 0.0, 0.0], [3.9, 0.0, 0.0]])?;
    atoms.set_cell(Matrix3::identity() * 4.0, PeriodicBoundary::Bulk);

    let neighbors = NeighborList::new(0.3).build(&atoms)?;
    assert_eq!(neighbors.pairs().len(), 1);
    assert_close(neighbors.pairs()[0].distance, 0.2, 1.0e-12);
    assert_eq!(coordination_numbers(&atoms, 0.3)?, vec![1, 1]);

    let spectrum = rdf(&atoms, 0.5, 0.25)?;
    assert_eq!(spectrum.counts, vec![1.0, 0.0]);
    Ok(())
}

#[test]
fn fix_bond_length_and_fix_internals_adjust_positions_like_ase() -> ase::Result<()> {
    let mut atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])?;
    atoms.set_constraint(FixBondLength::new(0, 1))?;
    atoms.set_positions_bohr(&[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]])?;
    assert_close(distance(&atoms, 0, 1)?, 1.0, 1.0e-12);

    let mut tri = Atoms::from_symbols_positions_bohr(
        &["H", "H", "H"],
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )?;
    tri.set_constraint(FixInternals::bonds([(0, 1, 1.5)]))?;
    tri.set_positions_bohr(&[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])?;
    assert_close(distance(&tri, 0, 1)?, 1.5, 1.0e-12);
    Ok(())
}

#[test]
fn hookean_adds_restoring_forces_and_fix_com_preserves_center() -> ase::Result<()> {
    let mut atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])?;
    atoms.set_constraint(Hookean::new(0, 1, 1.0, 2.0))?;
    let forces = atoms.get_forces(&mut ZeroCalculator)?;
    assert!(forces[[0, 0]] > 0.0);
    assert!(forces[[1, 0]] < 0.0);

    let mut com =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])?;
    let initial = com.center_of_mass_bohr();
    com.set_constraint(FixCom::new())?;
    com.set_positions_bohr(&[[1.0, 0.0, 0.0], [4.0, 0.0, 0.0]])?;
    assert_close(com.center_of_mass_bohr().x, initial.x, 1.0e-12);

    com.clear_constraints();
    com.set_constraint(FixBondLengths::new([(0, 1)]))?;
    com.set_positions_bohr(&[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])?;
    assert_close(distance(&com, 0, 1)?, 3.0, 1.0e-12);
    Ok(())
}

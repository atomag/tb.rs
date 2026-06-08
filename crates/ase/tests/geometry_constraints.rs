use ase::constraints::{
    ExternalForce, FixBondLength, FixBondLengths, FixCom, FixInternals, FixScaled, FixSymmetry,
    FixedLine, FixedMode, FixedPlane, Hookean, SymmetryOperation,
};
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

#[derive(Debug, Clone)]
struct ConstantForceCalculator {
    forces: Array2<Real>,
}

impl Calculator for ConstantForceCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
        assert_eq!(self.forces.nrows(), atoms.len());
        Ok(Calculation {
            energy: 0.0,
            energies: Array1::zeros(atoms.len()),
            classical_energy: 0.0,
            scf_energy: 0.0,
            gradient: wants_forces.then(|| -&self.forces),
            forces: wants_forces.then(|| self.forces.clone()),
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

#[test]
fn fix_scaled_keeps_selected_reduced_coordinates() -> ase::Result<()> {
    let mut atoms = Atoms::from_symbols_positions_bohr(&["H"], &[[1.0, 1.5, 2.0]])?;
    atoms.set_cell(
        Matrix3::new(2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0),
        PeriodicBoundary::Bulk,
    );
    atoms.set_constraint(FixScaled::new([0], [true, false, true]))?;
    atoms.set_positions_bohr(&[[1.8, 0.6, 0.4]])?;

    assert_close(atoms.positions()[0].x, 1.0, 1.0e-12);
    assert_close(atoms.positions()[0].y, 0.6, 1.0e-12);
    assert_close(atoms.positions()[0].z, 2.0, 1.0e-12);
    Ok(())
}

#[test]
fn fix_scaled_matches_ase_for_skewed_cell_positions_forces_and_velocities() -> ase::Result<()> {
    let cell = Matrix3::new(4.0, 0.0, 0.0, 0.2, 5.0, 0.0, 0.3, 0.4, 6.0);
    let mut atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.5, 0.6, 0.7], [1.2, 1.4, 1.6]])?;
    atoms.set_cell(cell, PeriodicBoundary::Bulk);
    atoms.set_constraint(FixScaled::new([0, 1], [true, false, true]))?;

    // Reference generated with ASE.py FixScaled on the same skew cell.
    atoms.set_positions_bohr(&[[1.9, 2.1, 2.3], [2.2, 2.4, 2.6]])?;
    let expected_positions = [[0.5, 2.03, 0.8144], [1.2, 2.35, 1.676]];
    for (position, expected) in atoms.positions().iter().zip(expected_positions) {
        assert_close(position.x, expected[0], 1.0e-12);
        assert_close(position.y, expected[1], 1.0e-12);
        assert_close(position.z, expected[2], 1.0e-12);
    }

    let forces = atoms.get_forces(&mut ConstantForceCalculator {
        forces: Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
    })?;
    let expected_forces = [[0.0, 2.04, -0.136], [0.0, 5.16, -0.344]];
    for atom in 0..2 {
        for component in 0..3 {
            assert_close(
                forces[[atom, component]],
                expected_forces[atom][component],
                1.0e-12,
            );
        }
    }

    atoms.set_velocities_bohr_per_au(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])?;
    let expected_velocities = [[0.0, 1.95, 0.156], [0.0, 4.8, 0.384]];
    for (velocity, expected) in atoms.velocities().iter().zip(expected_velocities) {
        assert_close(velocity.x, expected[0], 1.0e-12);
        assert_close(velocity.y, expected[1], 1.0e-12);
        assert_close(velocity.z, expected[2], 1.0e-12);
    }
    Ok(())
}

#[test]
fn fixed_line_plane_and_mode_project_positions_and_forces() -> ase::Result<()> {
    let mut line = Atoms::from_symbols_positions_bohr(&["H"], &[[0.0, 0.0, 0.0]])?;
    line.set_constraint(FixedLine::new([0], [1.0, 0.0, 0.0])?)?;
    line.set_positions_bohr(&[[1.0, 2.0, 3.0]])?;
    assert_close(line.positions()[0].x, 1.0, 1.0e-12);
    assert_close(line.positions()[0].y, 0.0, 1.0e-12);
    assert_close(line.positions()[0].z, 0.0, 1.0e-12);

    let mut plane = Atoms::from_symbols_positions_bohr(&["H"], &[[0.0, 0.0, 0.0]])?;
    plane.set_constraint(FixedPlane::new([0], [0.0, 0.0, 1.0])?)?;
    plane.set_positions_bohr(&[[1.0, 2.0, 3.0]])?;
    assert_close(plane.positions()[0].x, 1.0, 1.0e-12);
    assert_close(plane.positions()[0].y, 2.0, 1.0e-12);
    assert_close(plane.positions()[0].z, 0.0, 1.0e-12);

    let mut mode =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])?;
    mode.set_constraint(FixedMode::new([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])?)?;
    mode.set_positions_bohr(&[[0.2, 0.0, 0.0], [0.8, 0.0, 0.0]])?;
    assert_close(mode.positions()[0].x, 0.0, 1.0e-12);
    assert_close(mode.positions()[1].x, 1.0, 1.0e-12);
    assert_eq!(mode.degrees_of_freedom(), 4);
    Ok(())
}

#[test]
fn external_force_adds_force_and_potential_energy_like_ase() -> ase::Result<()> {
    let mut atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])?;
    atoms.set_constraint(ExternalForce::new(0, 1, 3.0))?;

    let forces = atoms.get_forces(&mut ZeroCalculator)?;
    assert_close(forces[[0, 0]], -3.0, 1.0e-12);
    assert_close(forces[[1, 0]], 3.0, 1.0e-12);
    assert_close(
        atoms.get_potential_energy(&mut ZeroCalculator)?,
        -6.0,
        1.0e-12,
    );
    Ok(())
}

#[test]
fn fix_symmetry_averages_steps_and_forces_over_explicit_operations() -> ase::Result<()> {
    let mut atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])?;
    let inversion = SymmetryOperation::new(-Matrix3::identity(), [0.0, 0.0, 0.0], vec![1, 0])?;
    atoms.set_constraint(FixSymmetry::new(vec![
        SymmetryOperation::identity(2),
        inversion,
    ])?)?;
    atoms.set_positions_bohr(&[[-1.2, 0.0, 0.0], [1.0, 0.0, 0.0]])?;

    assert_close(atoms.positions()[0].x, -1.1, 1.0e-12);
    assert_close(atoms.positions()[1].x, 1.1, 1.0e-12);
    let forces = atoms.get_forces(&mut ConstantForceCalculator {
        forces: Array2::from_shape_vec((2, 3), vec![2.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
    })?;
    assert_close(forces[[0, 0]], 1.0, 1.0e-12);
    assert_close(forces[[1, 0]], -1.0, 1.0e-12);
    Ok(())
}

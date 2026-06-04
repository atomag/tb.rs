use ase::{Atoms, CellRelaxation, FixAtoms, FixCartesian, UnitCellFilter};
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3, Vector3};

fn cell_lengths(cell: &Matrix3<f64>) -> [f64; 3] {
    [
        cell.column(0).norm(),
        cell.column(1).norm(),
        cell.column(2).norm(),
    ]
}

fn cell_angles(cell: &Matrix3<f64>) -> [f64; 3] {
    let a = cell.column(0);
    let b = cell.column(1);
    let c = cell.column(2);
    [
        (b.dot(&c) / (b.norm() * c.norm())).acos(),
        (a.dot(&c) / (a.norm() * c.norm())).acos(),
        (a.dot(&b) / (a.norm() * b.norm())).acos(),
    ]
}

fn assert_matrix_close(actual: &Matrix3<f64>, expected: Matrix3<f64>) {
    assert!(
        (actual - expected).amax() < 1.0e-12,
        "actual={actual:?} expected={expected:?}"
    );
}

fn assert_point_close(actual: &Point3<f64>, expected: Point3<f64>) {
    assert!(
        (actual - expected).norm() < 1.0e-12,
        "actual={actual:?} expected={expected:?}"
    );
}

fn atoms_with_cell() -> Atoms {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Oxygen],
        vec![Point3::new(0.5, 0.6, 0.7), Point3::new(1.2, 1.4, 1.6)],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0)),
        PeriodicBoundary::Bulk,
    );
    Atoms::from_structure(structure)
}

fn atoms_with_skewed_cell() -> Atoms {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Oxygen],
        vec![Point3::new(0.5, 0.6, 0.7), Point3::new(1.2, 1.4, 1.6)],
    )
    .unwrap()
    .with_lattice(
        // Columns are lattice vectors; equivalent ASE rows are:
        // [[4.0, 0.2, 0.3], [0.0, 5.0, 0.4], [0.0, 0.0, 6.0]].
        Lattice::new(Matrix3::new(4.0, 0.0, 0.0, 0.2, 5.0, 0.0, 0.3, 0.4, 6.0)),
        PeriodicBoundary::Bulk,
    );
    Atoms::from_structure(structure)
}

fn atoms_with_three_atom_skewed_cell() -> Atoms {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Oxygen, Element::Titanium],
        vec![
            Point3::new(0.05, 0.10, 0.15),
            Point3::new(1.2, 1.4, 1.6),
            Point3::new(3.7, 0.3, 0.5),
        ],
    )
    .unwrap()
    .with_lattice(
        // Columns are lattice vectors; equivalent ASE rows are:
        // [[4.0, 0.2, 0.3], [0.0, 5.0, 0.4], [0.0, 0.0, 6.0]].
        Lattice::new(Matrix3::new(4.0, 0.0, 0.0, 0.2, 5.0, 0.0, 0.3, 0.4, 6.0)),
        PeriodicBoundary::Bulk,
    );
    Atoms::from_structure(structure)
}

fn set_full_cell_trial_positions(positions: &mut [[f64; 3]], cell_factor: f64) {
    let natoms = positions.len() - 3;
    positions[0] = [2.0, 2.0, 2.0];
    positions[1] = [1.5, 1.7, 1.9];
    positions[2] = [3.1, 0.8, 0.9];
    positions[natoms] = [1.08 * cell_factor, 0.04 * cell_factor, 0.02 * cell_factor];
    positions[natoms + 1] = [0.01 * cell_factor, 0.92 * cell_factor, 0.03 * cell_factor];
    positions[natoms + 2] = [0.02 * cell_factor, 0.05 * cell_factor, 1.12 * cell_factor];
}

fn set_partial_cell_trial_positions(positions: &mut [[f64; 3]], cell_factor: f64) {
    let natoms = positions.len() - 3;
    positions[0] = [0.4, 0.6, 0.8];
    positions[1] = [1.8, 1.1, 2.2];
    positions[2] = [2.9, 0.7, 1.1];
    positions[natoms] = [1.12 * cell_factor, 0.07 * cell_factor, 0.00];
    positions[natoms + 1] = [0.11 * cell_factor, 0.83 * cell_factor, 0.04 * cell_factor];
    positions[natoms + 2] = [0.09 * cell_factor, 0.03 * cell_factor, 1.05 * cell_factor];
}

#[test]
fn lengths_only_cell_filter_changes_lengths_and_preserves_angles() -> ase::Result<()> {
    let mut atoms = atoms_with_cell();
    let original_cell = *atoms.cell().unwrap();
    let filter = UnitCellFilter::new(&atoms, CellRelaxation::lengths_only())?;
    let cell_factor = filter.cell_factor();
    let mut positions = filter.positions(&atoms)?;

    positions[2] = [1.1 * cell_factor, 0.0, 0.0];
    positions[3] = [0.0, 0.9 * cell_factor, 0.0];
    positions[4] = [0.0, 0.0, 1.2 * cell_factor];
    filter.set_positions(&mut atoms, &positions)?;

    let new_cell = atoms.cell().unwrap();
    let old_lengths = cell_lengths(&original_cell);
    let new_lengths = cell_lengths(new_cell);
    assert!((new_lengths[0] / old_lengths[0] - 1.1).abs() < 1.0e-12);
    assert!((new_lengths[1] / old_lengths[1] - 0.9).abs() < 1.0e-12);
    assert!((new_lengths[2] / old_lengths[2] - 1.2).abs() < 1.0e-12);

    let old_angles = cell_angles(&original_cell);
    let new_angles = cell_angles(new_cell);
    for (old, new) in old_angles.iter().zip(new_angles.iter()) {
        assert!((old - new).abs() < 1.0e-12);
    }
    Ok(())
}

#[test]
fn edge_atom_fix_matches_ase_py_during_full_cell_relaxation() -> ase::Result<()> {
    let mut atoms = atoms_with_three_atom_skewed_cell();
    atoms.set_constraint(FixAtoms::indices([0]))?;

    let filter = UnitCellFilter::new(&atoms, CellRelaxation::full())?;
    let cell_factor = filter.cell_factor();
    let mut positions = filter.positions(&atoms)?;
    set_full_cell_trial_positions(&mut positions, cell_factor);
    filter.set_positions(&mut atoms, &positions)?;

    // Generated by ref/ase UnitCellFilter with FixAtoms([0]) and full mask.
    assert_matrix_close(
        atoms.cell().unwrap(),
        Matrix3::new(
            4.3340000000000005,
            0.20800000000000002,
            0.12,
            0.23300000000000004,
            4.612,
            0.18,
            0.42600000000000005,
            0.6980000000000002,
            6.720000000000001,
        ),
    );
    assert_point_close(
        &atoms.positions()[0],
        Point3::new(
            0.06100000000000001,
            0.09700000000000003,
            0.17400000000000002,
        ),
    );
    assert_point_close(
        &atoms.positions()[1],
        Point3::new(1.7260000000000002, 1.636, 2.2430000000000003),
    );
    assert_point_close(
        &atoms.positions()[2],
        Point3::new(3.398, 0.7940000000000002, 1.11),
    );
    Ok(())
}

#[test]
fn atom_fix_and_cell_fix_matches_ase_py() -> ase::Result<()> {
    let mut atoms = atoms_with_three_atom_skewed_cell();
    atoms.set_constraint(FixAtoms::indices([0]))?;

    let filter = UnitCellFilter::new(&atoms, CellRelaxation::fixed())?;
    let cell_factor = filter.cell_factor();
    let mut positions = filter.positions(&atoms)?;
    set_full_cell_trial_positions(&mut positions, cell_factor);
    filter.set_positions(&mut atoms, &positions)?;

    // Generated by ref/ase UnitCellFilter with FixAtoms([0]) and mask=[0; 6].
    assert_matrix_close(
        atoms.cell().unwrap(),
        Matrix3::new(4.0, 0.0, 0.0, 0.2, 5.0, 0.0, 0.3, 0.4, 6.0),
    );
    assert_point_close(&atoms.positions()[0], Point3::new(0.05, 0.1, 0.15));
    assert_point_close(&atoms.positions()[1], Point3::new(1.5, 1.7, 1.9));
    assert_point_close(&atoms.positions()[2], Point3::new(3.1, 0.8, 0.9));
    Ok(())
}

#[test]
fn fix_cartesian_and_partial_cell_mask_match_ase_py() -> ase::Result<()> {
    let mut atoms = atoms_with_three_atom_skewed_cell();
    atoms.set_constraint(FixCartesian::new([1], [true, false, true]))?;
    assert_eq!(atoms.degrees_of_freedom(), 7);
    atoms.set_velocities_bohr_per_au(&[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]])?;
    assert_eq!(atoms.velocities()[1], Vector3::new(0.0, 0.5, 0.0));

    let filter = UnitCellFilter::new(
        &atoms,
        CellRelaxation::strain_mask([true, false, false, false, false, true]),
    )?;
    let cell_factor = filter.cell_factor();
    let mut positions = filter.positions(&atoms)?;
    set_partial_cell_trial_positions(&mut positions, cell_factor);
    filter.set_positions(&mut atoms, &positions)?;

    // Generated by ref/ase UnitCellFilter with FixCartesian([1],
    // mask=[True, False, True]) and strain mask [1, 0, 0, 0, 0, 1].
    assert_matrix_close(
        atoms.cell().unwrap(),
        Matrix3::new(
            4.494000000000001,
            0.35000000000000003,
            0.0,
            0.64,
            5.0,
            0.0,
            0.3,
            0.4,
            6.0,
        ),
    );
    assert_point_close(
        &atoms.positions()[0],
        Point3::new(0.49000000000000005, 0.644, 0.8),
    );
    assert_point_close(
        &atoms.positions()[1],
        Point3::new(1.4420000000000002, 1.298, 1.6),
    );
    assert_point_close(&atoms.positions()[2], Point3::new(3.297, 1.019, 1.1));
    Ok(())
}

#[test]
fn fixed_atoms_follow_cell_scaling_during_unit_cell_filter_update() -> ase::Result<()> {
    let mut atoms = atoms_with_cell();
    let original_cell = *atoms.cell().unwrap();
    let fixed_position = atoms.positions()[0];
    atoms.set_constraint(FixAtoms::indices([0]))?;

    let filter = UnitCellFilter::new(&atoms, CellRelaxation::full())?;
    let cell_factor = filter.cell_factor();
    let mut positions = filter.positions(&atoms)?;
    positions[0] = [2.0, 2.0, 2.0];
    positions[1] = [1.5, 1.7, 1.9];
    positions[2] = [1.05 * cell_factor, 0.02 * cell_factor, 0.00];
    positions[3] = [0.03 * cell_factor, 0.95 * cell_factor, 0.01 * cell_factor];
    positions[4] = [0.00, 0.04 * cell_factor, 1.10 * cell_factor];
    filter.set_positions(&mut atoms, &positions)?;

    let new_cell = *atoms.cell().unwrap();
    let expected_fixed =
        Point3::from(new_cell * (original_cell.try_inverse().unwrap() * fixed_position.coords));
    assert_point_close(&atoms.positions()[0], expected_fixed);
    // Generated by ref/ase UnitCellFilter with the same structure,
    // FixAtoms([0]), mask=[1,1,1,1,1,1], and cell_factor=2.
    assert_point_close(&atoms.positions()[0], Point3::new(0.537, 0.592, 0.794));
    assert!((atoms.positions()[1] - Point3::from(Vector3::new(1.5, 1.7, 1.9))).norm() > 1.0e-3);
    Ok(())
}

#[test]
fn axis_length_mask_only_allows_selected_axis_length() -> ase::Result<()> {
    let mut atoms = atoms_with_cell();
    let original_cell = *atoms.cell().unwrap();
    let filter = UnitCellFilter::new(&atoms, CellRelaxation::axis_lengths([true, false, false]))?;
    let cell_factor = filter.cell_factor();
    let mut positions = filter.positions(&atoms)?;

    assert_eq!(positions.len(), atoms.len() + 3);
    positions[2] = [1.25 * cell_factor, 0.0, 0.0];
    positions[3] = [0.0, 0.75 * cell_factor, 0.0];
    positions[4] = [0.0, 0.0, 0.75 * cell_factor];
    filter.set_positions(&mut atoms, &positions)?;

    let old_lengths = cell_lengths(&original_cell);
    let new_lengths = cell_lengths(atoms.cell().unwrap());
    assert!((new_lengths[0] / old_lengths[0] - 1.25).abs() < 1.0e-12);
    assert!((new_lengths[1] / old_lengths[1] - 1.0).abs() < 1.0e-12);
    assert!((new_lengths[2] / old_lengths[2] - 1.0).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn full_cell_filter_matches_ase_py_for_skewed_cell() -> ase::Result<()> {
    let mut atoms = atoms_with_skewed_cell();
    let filter = UnitCellFilter::new(&atoms, CellRelaxation::full())?;
    let cell_factor = filter.cell_factor();
    let mut positions = filter.positions(&atoms)?;

    positions[0] = [2.0, 2.0, 2.0];
    positions[1] = [1.5, 1.7, 1.9];
    positions[2] = [1.05 * cell_factor, 0.02 * cell_factor, 0.00];
    positions[3] = [0.03 * cell_factor, 0.95 * cell_factor, 0.01 * cell_factor];
    positions[4] = [0.00, 0.04 * cell_factor, 1.10 * cell_factor];
    filter.set_positions(&mut atoms, &positions)?;

    // Generated by ref/ase UnitCellFilter. ASE stores lattice vectors as rows;
    // mctc/nalgebra stores them as columns, so this matrix is transposed.
    assert_matrix_close(
        atoms.cell().unwrap(),
        Matrix3::new(
            4.204,
            0.1,
            0.0,
            0.313,
            4.754,
            0.06,
            0.338,
            0.6400000000000001,
            6.6000000000000005,
        ),
    );
    assert_point_close(
        &atoms.positions()[0],
        Point3::new(2.14, 1.98, 2.2800000000000002),
    );
    assert_point_close(
        &atoms.positions()[1],
        Point3::new(1.6090000000000002, 1.6789999999999998, 2.158),
    );
    Ok(())
}

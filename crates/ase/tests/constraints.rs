use ase::{Constraint, FixCartesian};
use nalgebra::{Point3, Vector3};
use ndarray::arr2;

#[test]
fn fix_cartesian_matches_ase_component_mask_behavior() -> ase::Result<()> {
    let constraint = FixCartesian::new([0, 2], [true, false, true]);
    constraint.validate(3)?;

    let old = vec![
        Point3::new(0.0, 1.0, 2.0),
        Point3::new(3.0, 4.0, 5.0),
        Point3::new(6.0, 7.0, 8.0),
    ];
    let mut new = vec![
        Point3::new(10.0, 11.0, 12.0),
        Point3::new(13.0, 14.0, 15.0),
        Point3::new(16.0, 17.0, 18.0),
    ];
    constraint.adjust_positions(&old, &mut new);
    assert_eq!(new[0], Point3::new(0.0, 11.0, 2.0));
    assert_eq!(new[1], Point3::new(13.0, 14.0, 15.0));
    assert_eq!(new[2], Point3::new(6.0, 17.0, 8.0));

    let mut forces = arr2(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
    constraint.adjust_forces(&mut forces);
    assert_eq!(
        forces,
        arr2(&[[0.0, 2.0, 0.0], [4.0, 5.0, 6.0], [0.0, 8.0, 0.0]])
    );

    let mut velocities = vec![
        Vector3::new(0.1, 0.2, 0.3),
        Vector3::new(0.4, 0.5, 0.6),
        Vector3::new(0.7, 0.8, 0.9),
    ];
    constraint.adjust_velocities(&mut velocities);
    assert_eq!(velocities[0], Vector3::new(0.0, 0.2, 0.0));
    assert_eq!(velocities[1], Vector3::new(0.4, 0.5, 0.6));
    assert_eq!(velocities[2], Vector3::new(0.0, 0.8, 0.0));

    assert_eq!(constraint.removed_degrees_of_freedom(3), 4);
    let mut fixed_atoms = vec![false; 3];
    constraint.fixed_atoms(&mut fixed_atoms);
    assert_eq!(fixed_atoms, vec![false, false, false]);

    let full_constraint = FixCartesian::indices([1]);
    let mut fully_fixed_atoms = vec![false; 3];
    full_constraint.fixed_atoms(&mut fully_fixed_atoms);
    assert_eq!(fully_fixed_atoms, vec![false, true, false]);
    assert_eq!(full_constraint.removed_degrees_of_freedom(3), 3);
    Ok(())
}

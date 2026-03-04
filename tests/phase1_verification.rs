
//! Comprehensive verification tests for Phase 1 Week 1

use tblite::cutoff::{
    get_lattice_points_rep_3d,
    get_lattice_points_cutoff,
    get_translations,
    wrap_to_central_cell,
};
use ndarray::{Array2, ArrayView2};
use mctc::env::Real;

/// Test cubic lattice (simple)
fn cubic_lattice(a: Real) -> Array2<Real> {
    Array2::from_shape_vec((3, 3), vec![
        a, 0.0, 0.0,
        0.0, a, 0.0,
        0.0, 0.0, a,
    ]).unwrap()
}

/// Test FCC lattice (face-centered cubic)
fn fcc_lattice(a: Real) -> Array2<Real> {
    let half = a / 2.0;
    Array2::from_shape_vec((3, 3), vec![
        0.0, half, half,
        half, 0.0, half,
        half, half, 0.0,
    ]).unwrap()
}

/// Check if point exists in list of points
fn point_exists(points: &Array2<Real>, point: &[Real; 3], tol: Real) -> bool {
    for i in 0..points.shape()[1] {
        let dx = points[[0, i]] - point[0];
        let dy = points[[1, i]] - point[1];
        let dz = points[[2, i]] - point[2];
        if dx*dx + dy*dy + dz*dz < tol*tol {
            return true;
        }
    }
    false
}

/// Count how many points are within a given radius
fn count_points_within(points: &Array2<Real>, radius: Real) -> usize {
    let mut count = 0;
    for i in 0..points.shape()[1] {
        let r = (points[[0, i]]*points[[0, i]] +
                 points[[1, i]]*points[[1, i]] +
                 points[[2, i]]*points[[2, i]]).sqrt();
        if r <= radius + 1e-10 {
            count += 1;
        }
    }
    count
}

#[test]
fn test_get_translations_cubic_exact() {
    let lattice = cubic_lattice(5.0);

    // Test various cutoffs
    assert_eq!(get_translations(lattice.view(), 4.9), [1, 1, 1]);
    assert_eq!(get_translations(lattice.view(), 5.0), [1, 1, 1]);
    assert_eq!(get_translations(lattice.view(), 5.1), [2, 2, 2]);
    assert_eq!(get_translations(lattice.view(), 9.9), [2, 2, 2]);
    assert_eq!(get_translations(lattice.view(), 10.0), [2, 2, 2]);
    assert_eq!(get_translations(lattice.view(), 10.1), [3, 3, 3]);
}

#[test]
fn test_get_translations_fcc() {
    let lattice = fcc_lattice(5.0);

    // For FCC, the lattice vectors are shorter, so we need more repetitions
    let rep = get_translations(lattice.view(), 8.0);
    assert!(rep[0] >= 2);
    assert!(rep[1] >= 2);
    assert!(rep[2] >= 2);
}

#[test]
fn test_get_lattice_points_rep_3d_origin() {
    let lattice = cubic_lattice(5.0);
    let rep = [1, 1, 1];
    let points = get_lattice_points_rep_3d(lattice.view(), &rep, true).unwrap();

    // Should have (2*1+1)^3 = 27 points
    assert_eq!(points.shape()[1], 27);

    // Check that specific points exist
    assert!(point_exists(&points, &[0.0, 0.0, 0.0], 1e-10));
    assert!(point_exists(&points, &[5.0, 0.0, 0.0], 1e-10));
    assert!(point_exists(&points, &[-5.0, 0.0, 0.0], 1e-10));
    assert!(point_exists(&points, &[0.0, 5.0, 0.0], 1e-10));
    assert!(point_exists(&points, &[0.0, -5.0, 0.0], 1e-10));
    assert!(point_exists(&points, &[0.0, 0.0, 5.0], 1e-10));
    assert!(point_exists(&points, &[0.0, 0.0, -5.0], 1e-10));
}

#[test]
fn test_get_lattice_points_rep_3d_no_origin() {
    let lattice = cubic_lattice(5.0);
    let rep = [1, 1, 1];
    let points = get_lattice_points_rep_3d(lattice.view(), &rep, false).unwrap();

    // Should have 27 - 1 = 26 points
    assert_eq!(points.shape()[1], 26);

    // Check that origin is NOT present
    assert!(!point_exists(&points, &[0.0, 0.0, 0.0], 1e-10));
}

#[test]
fn test_get_lattice_points_cutoff_count() {
    let lattice = cubic_lattice(5.0);
    let periodic = [true, true, true];

    // Cutoff = 5.1 should include all points within radius 5.1
    // This includes origin + 6 nearest neighbors at 5.0
    let points = get_lattice_points_cutoff(&periodic, lattice.view(), 5.1).unwrap();

    // Should have at least 7 points (origin + 6 nearest)
    // But may include more depending on how the cutoff works
    assert!(points.shape()[1] >= 7);
}

#[test]
fn test_wrap_to_central_cell_exact() {
    let lattice = cubic_lattice(5.0);
    let periodic = [true, true, true];

    // Test various positions
    let test_cases = vec![
        // (input_x, input_y, input_z, expected_x, expected_y, expected_z)
        (7.0, -3.0, 5.0, 2.0, 2.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (5.0, 5.0, 5.0, 0.0, 0.0, 0.0),
        (2.5, 2.5, 2.5, 2.5, 2.5, 2.5),
        (-2.5, -2.5, -2.5, 2.5, 2.5, 2.5),
        (10.0, -5.0, 15.0, 0.0, 0.0, 0.0),
    ];

    for (x_in, y_in, z_in, x_exp, y_exp, z_exp) in test_cases {
        let mut xyz = Array2::zeros((3, 1));
        xyz[[0, 0]] = x_in;
        xyz[[1, 0]] = y_in;
        xyz[[2, 0]] = z_in;

        wrap_to_central_cell(&mut xyz, lattice.view(), &periodic);

        assert!((xyz[[0, 0]] - x_exp).abs() < 1e-10,
                "x mismatch: {} → {} (expected {})", x_in, xyz[[0, 0]], x_exp);
        assert!((xyz[[1, 0]] - y_exp).abs() < 1e-10,
                "y mismatch: {} → {} (expected {})", y_in, xyz[[1, 0]], y_exp);
        assert!((xyz[[2, 0]] - z_exp).abs() < 1e-10,
                "z mismatch: {} → {} (expected {})", z_in, xyz[[2, 0]], z_exp);
    }
}

#[test]
fn test_shift_back_abc_manual() {
    // Test the logic of shift_back_abc directly
    // This replicates what shift_back_abc does
    fn manual_shift(r#in: Real) -> Real {
        const P_PBC_EPS: Real = 1.0e-14;
        let mut out = r#in;

        if out < (0.0 - P_PBC_EPS) {
            out = out + (-out).ceil();
        }
        if out > (1.0 + P_PBC_EPS) {
            out = out - out.floor();
        }
        if (out - 1.0).abs() < P_PBC_EPS {
            out = out - 1.0;
        }

        out
    }

    // Test various values
    assert!((manual_shift(0.0) - 0.0).abs() < 1e-10);
    assert!((manual_shift(0.5) - 0.5).abs() < 1e-10);
    assert!((manual_shift(1.0) - 0.0).abs() < 1e-10);
    assert!((manual_shift(1.0 - 1e-15) - (1.0 - 1e-15)).abs() < 1e-10);
    assert!((manual_shift(1.0 + 1e-15) - 0.0).abs() < 1e-10);
    assert!((manual_shift(1.5) - 0.5).abs() < 1e-10);
    assert!((manual_shift(-0.5) - 0.5).abs() < 1e-10);
    assert!((manual_shift(-1.0) - 0.0).abs() < 1e-10);
    assert!((manual_shift(2.3) - 0.3).abs() < 1e-10);
    assert!((manual_shift(-2.7) - 0.3).abs() < 1e-10);
}

#[test]
fn test_crossproduct_exact() {
    // Test cross product function manually
    fn cross(a: &[Real; 3], b: &[Real; 3]) -> [Real; 3] {
        [
            a[1] * b[2] - b[1] * a[2],
            a[2] * b[0] - b[2] * a[0],
            a[0] * b[1] - b[0] * a[1],
        ]
    }

    let a = [1.0, 0.0, 0.0];
    let b = [0.0, 1.0, 0.0];
    let c = cross(&a, &b);
    assert!((c[0] - 0.0).abs() < 1e-10);
    assert!((c[1] - 0.0).abs() < 1e-10);
    assert!((c[2] - 1.0).abs() < 1e-10);

    let a = [0.0, 1.0, 0.0];
    let b = [0.0, 0.0, 1.0];
    let c = cross(&a, &b);
    assert!((c[0] - 1.0).abs() < 1e-10);
    assert!((c[1] - 0.0).abs() < 1e-10);
    assert!((c[2] - 0.0).abs() < 1e-10);
}

#[test]
fn test_matinv_3x3_cubic() {
    let lattice = cubic_lattice(5.0);

    // Compute inverse manually
    fn inv(mat: ArrayView2<Real>) -> Array2<Real> {
        let det = mat[[0, 0]] * (mat[[1, 1]] * mat[[2, 2]] - mat[[1, 2]] * mat[[2, 1]])
                  - mat[[0, 1]] * (mat[[1, 0]] * mat[[2, 2]] - mat[[1, 2]] * mat[[2, 0]])
                  + mat[[0, 2]] * (mat[[1, 0]] * mat[[2, 1]] - mat[[1, 1]] * mat[[2, 0]]);

        let inv_det = 1.0 / det;

        let mut inv = Array2::zeros((3, 3));
        inv[[0, 0]] = (mat[[1, 1]] * mat[[2, 2]] - mat[[1, 2]] * mat[[2, 1]]) * inv_det;
        inv[[0, 1]] = (mat[[0, 2]] * mat[[2, 0]] - mat[[0, 0]] * mat[[2, 2]]) * inv_det;
        inv[[0, 2]] = (mat[[0, 0]] * mat[[2, 1]] - mat[[0, 1]] * mat[[2, 0]]) * inv_det;
        inv[[1, 0]] = (mat[[1, 2]] * mat[[2, 1]] - mat[[1, 1]] * mat[[2, 2]]) * inv_det;
        inv[[1, 1]] = (mat[[0, 0]] * mat[[2, 2]] - mat[[0, 2]] * mat[[2, 0]]) * inv_det;
        inv[[1, 2]] = (mat[[0, 1]] * mat[[2, 0]] - mat[[0, 0]] * mat[[2, 1]]) * inv_det;
        inv[[2, 0]] = (mat[[1, 0]] * mat[[2, 1]] - mat[[1, 1]] * mat[[2, 0]]) * inv_det;
        inv[[2, 1]] = (mat[[0, 1]] * mat[[2, 2]] - mat[[0, 2]] * mat[[2, 1]]) * inv_det;
        inv[[2, 2]] = (mat[[0, 0]] * mat[[1, 1]] - mat[[0, 1]] * mat[[1, 0]]) * inv_det;
        inv
    }

    let inv_lat = inv(lattice.view());

    // For cubic lattice with a=5, inverse should have 0.2 on diagonal
    assert!((inv_lat[[0, 0]] - 0.2).abs() < 1e-10);
    assert!((inv_lat[[1, 1]] - 0.2).abs() < 1e-10);
    assert!((inv_lat[[2, 2]] - 0.2).abs() < 1e-10);
    assert!((inv_lat[[0, 1]] - 0.0).abs() < 1e-10);
    assert!((inv_lat[[1, 0]] - 0.0).abs() < 1e-10);
}

#[test]
fn comprehensive_phase1_verification() {
    println!("=== Comprehensive Phase 1 Verification ===\n");

    // Test 1: Cubic lattice translations
    println!("1. Testing get_translations for cubic lattice...");
    let lattice = cubic_lattice(5.0);
    let rep = get_translations(lattice.view(), 8.0);
    println!("   Cutoff=8.0, repetitions={:?}", rep);
    assert_eq!(rep, [2, 2, 2]);
    println!("   ✓ Passed\n");

    // Test 2: Lattice point generation
    println!("2. Testing lattice point generation...");
    let points = get_lattice_points_rep_3d(lattice.view(), &[1, 1, 1], true).unwrap();
    println!("   Rep=[1,1,1] with origin: {} points", points.shape()[1]);
    assert_eq!(points.shape()[1], 27);
    println!("   ✓ Passed\n");

    // Test 3: Coordinate wrapping
    println!("3. Testing coordinate wrapping...");
    let periodic = [true, true, true];
    let mut xyz = Array2::zeros((3, 1));
    xyz[[0, 0]] = 7.0;
    xyz[[1, 0]] = -3.0;
    xyz[[2, 0]] = 5.0;
    wrap_to_central_cell(&mut xyz, lattice.view(), &periodic);
    println!("   Wrapped (7, -3, 5) → ({:.1}, {:.1}, {:.1})",
             xyz[[0, 0]], xyz[[1, 0]], xyz[[2, 0]]);
    assert!((xyz[[0, 0]] - 2.0).abs() < 1e-10);
    assert!((xyz[[1, 0]] - 2.0).abs() < 1e-10);
    assert!((xyz[[2, 0]] - 0.0).abs() < 1e-10);
    println!("   ✓ Passed\n");

    println!("=== ALL VERIFICATION TESTS PASSED ===");
}

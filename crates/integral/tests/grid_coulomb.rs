//! Batched grid-point Coulomb matrices (`Basis::grid_coulomb`): per-point
//! equivalence to the negated single-point nuclear attraction.

use integral::{Basis, Shell};

/// Mixed s/p/d/f/g basis with contraction, repeated centers, and both
/// Cartesian and spherical shells (l up to 4, spherical included).
fn mixed_basis() -> Basis {
    Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.4, 0.5], vec![0.6, 0.5]).unwrap(),
        Shell::new(1, [0.6, -0.3, 0.2], vec![0.9, 0.3], vec![0.7, 0.4]).unwrap(),
        Shell::new_spherical(2, [-0.4, 0.7, -0.1], vec![1.1], vec![1.0]).unwrap(),
        Shell::new(3, [0.2, 0.5, -0.6], vec![0.8], vec![1.0]).unwrap(),
        Shell::new_spherical(4, [-0.3, -0.2, 0.4], vec![0.7], vec![1.0]).unwrap(),
    ])
}

fn grid_points() -> Vec<[f64; 3]> {
    // A small deterministic cloud around the molecule, including a point that
    // coincides with a shell center (the U → 0 Boys corner).
    let mut pts = vec![[0.0, 0.0, 0.0], [0.6, -0.3, 0.2]];
    let mut x = 0.123_f64;
    for _ in 0..10 {
        // Cheap deterministic pseudo-random walk (no dependencies).
        let next = |v: f64| (v * 997.0 + 0.371).sin() * 2.5;
        let p = [x, next(x), next(next(x))];
        pts.push(p);
        x = next(p[2]) + 0.17;
    }
    pts
}

/// Acceptance criterion 1: each `A^g` equals `−nuclear(&[(r_g, 1.0)])` to
/// 1e-12 relative on significant elements (mixed s/p/d/f/g, spherical
/// included), per point.
#[test]
fn matches_negated_single_point_nuclear() {
    let basis = mixed_basis();
    let points = grid_points();
    let nao = basis.nao();
    let a = basis.grid_coulomb(&points);
    assert_eq!(a.len(), points.len() * nao * nao);
    for (g, &p) in points.iter().enumerate() {
        let v = basis.nuclear(&[(p, 1.0)]);
        let mat = &a[g * nao * nao..(g + 1) * nao * nao];
        let peak = v.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
        for (idx, (&got, &nuc)) in mat.iter().zip(&v).enumerate() {
            let want = -nuc; // positive kernel vs the −Z attraction sign
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1e-3 * peak),
                "point {g} elem {idx}: {got} vs {want}"
            );
        }
    }
}

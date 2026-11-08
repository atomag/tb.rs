use super::*;
use mctc::io::Element;

#[test]
fn periodic_becke_weight_gradient_matches_displaced_grid() {
    let lattice = nalgebra::Matrix3::new(
        8.0, 0.4, 0.1,
        0.0, 9.0, 0.2,
        0.0, 0.0, 10.0,
    );
    let structure = Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![
            [0.4, 0.3, 0.5].into(),
            [6.95, 0.5, 0.65].into(),
            [0.55, 1.9, 0.42].into(),
        ],
    ).unwrap().with_lattice(mctc::io::Lattice::new(lattice), mctc::io::PeriodicBoundary::Bulk);
    let grid = MolecularGrid::build(&structure, 0, true).unwrap();
    let weights: Vec<f64> = grid.coords.iter().zip(&grid.atom_indices)
        .enumerate().map(|(index, (point, &host))| {
            let origin = &structure.positions[host];
            let r2 = (point[0] - origin[0]).powi(2)
                + (point[1] - origin[1]).powi(2)
                + (point[2] - origin[2]).powi(2);
            (-0.2 * r2).exp() * (1.0 + 0.3 * (index as f64 * 0.71).sin())
        }).collect();
    let mut analytic = ndarray::Array2::zeros((structure.natoms, 3));
    grid.accumulate_weight_nuclear_gradient(&structure, &weights, &mut analytic).unwrap();
    let scalar = |geometry: &Structure| {
        let displaced = MolecularGrid::build(geometry, 0, true).unwrap();
        assert_eq!(displaced.atom_indices, grid.atom_indices);
        displaced.weights.iter().zip(&weights).map(|(w, d)| w * d).sum::<f64>()
    };
    let h = 1e-5;
    let mut max_err = 0.0_f64;
    let mut signal = 0.0_f64;
    for atom in 0..structure.natoms {
        for axis in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            plus.positions[atom][axis] += h;
            minus.positions[atom][axis] -= h;
            let fd = (scalar(&plus) - scalar(&minus)) / (2.0 * h);
            max_err = max_err.max((analytic[[atom, axis]] - fd).abs());
            signal = signal.max(fd.abs());
        }
    }
    assert!(analytic.iter().all(|v| v.is_finite()));
    assert!(signal > 1e-4, "periodic Becke derivative signal is too small: {signal:e}");
    for axis in 0..3 {
        assert!(analytic.column(axis).sum().abs() < 1e-10);
    }
    println!("PERIODIC_BECKE_WEIGHT_FD signal={signal:.3e} max_err={max_err:.3e}");
    assert!(max_err < 2e-7, "periodic Becke weight derivative error {max_err:e}");
}

#[test]
fn becke_distance_screening_preserves_the_original_switch() {
    for adjustment in [-0.5, 0.0, 0.5] {
        let pair = BeckePair { left: 0, right: 1, centre_distance: 2.0, radius_adjustment: adjustment };
        for delta in [-4.0, -2.0, -1.9, -0.5, 0.0, 1.9, 2.0, 4.0] {
            for initial in [[1.0,1.0], [0.0,1.0], [1.0,0.0], [0.0,0.0]] {
                let distances = [5.0+delta, 5.0];
                let mut v = (delta / 2.0_f64).clamp(-1.0, 1.0);
                v += adjustment * (1.0-v*v);
                let s = becke_switch(v.clamp(-1.0, 1.0));
                let expected = [initial[0]*0.5*(1.0-s), initial[1]*0.5*(1.0+s)];
                let mut actual = initial;
                pair.apply(&distances, &mut actual);
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn becke_partition_rejects_overflowing_center_distances() {
    let structure = Structure::new(vec![Element::H; 2],
        vec![[f64::MAX,0.,0.].into(), [-f64::MAX,0.,0.].into()]).unwrap();
    assert!(MolecularGrid::build(&structure, 0, true).is_err());
}

fn double_factorial(n: i32) -> f64 {
    (1..=n).rev().step_by(2).map(f64::from).product()
}

fn spherical_moment(a: i32, b: i32, c: i32) -> f64 {
    if a % 2 != 0 || b % 2 != 0 || c % 2 != 0 {
        0.0
    } else {
        double_factorial(a - 1) * double_factorial(b - 1) * double_factorial(c - 1)
            / double_factorial(a + b + c + 1)
    }
}

#[test]
fn lebedev_nested_rules_integrate_their_polynomial_degree() {
    for n in [14, 26, 38, 50, 74, 86, 110, 146, 170, 194, 230, 266, 302, 350, 434] {
        let grid = make_angular_grid(n).unwrap();
        assert_eq!(grid.len(), n);
        let coarse = nested_angular_weights(&grid).unwrap();
        let count = coarse.iter().filter(|&&w| w != 0.0).count();
        assert!(count == 14 || count == 26);
        let degree = if count == 26 { 7 } else { 5 };
        for a in 0..=degree {
            for b in 0..=degree - a {
                for c in 0..=degree - a - b {
                    let expected = spherical_moment(a, b, c);
                    let got = grid.iter().zip(&coarse).map(|(p, w)| {
                        w * p[0].powi(a) * p[1].powi(b) * p[2].powi(c)
                    }).sum::<f64>();
                    assert!((got - expected).abs() < 3e-14,
                        "nested n={n} moment ({a},{b},{c}): {got} vs {expected}");
                    let full = grid.iter().map(|p| {
                        p[3] * p[0].powi(a) * p[1].powi(b) * p[2].powi(c)
                    }).sum::<f64>();
                    assert!((full - expected).abs() < 3e-14,
                        "full n={n} moment ({a},{b},{c}): {full} vs {expected}");
                }
            }
        }
    }
}

fn ammonia(h: f64) -> Structure {
    let radius = 1.8;
    let y = 3.0_f64.sqrt() * radius * 0.5;
    Structure::new(
        vec![Element::N, Element::H, Element::H, Element::H],
        vec![[0., 0., h].into(), [radius, 0., 0.].into(),
             [-radius / 2., y, 0.].into(), [-radius / 2., -y, 0.].into()],
    ).unwrap()
}

#[test]
fn molecular_and_nested_grid_membership_is_fixed_and_reflection_symmetric() {
    for level in 0..=2 {
        let a = MolecularGrid::build(&ammonia(0.01), level, true).unwrap();
        let b = MolecularGrid::build(&ammonia(0.02), level, true).unwrap();
        assert_eq!(a.atom_indices, b.atom_indices);
        assert_eq!(a.nlc_indices, b.nlc_indices);
        for ((pa, pb), &atom) in a.coords.iter().zip(&b.coords).zip(&a.atom_indices) {
            let dz = if atom == 0 { 0.01 } else { 0.0 };
            assert!((pb[0] - pa[0]).abs() < 1e-14);
            assert!((pb[1] - pa[1]).abs() < 1e-14);
            assert!((pb[2] - pa[2] - dz).abs() < 1e-14);
        }
        let mirrored = MolecularGrid::build(&ammonia(-0.01), level, true).unwrap();
        for nested in [false, true] {
            let points = |g: &MolecularGrid, flip: f64| {
                let indices: Vec<_> = if nested { g.nlc_indices.clone() }
                    else { (0..g.coords.len()).collect() };
                indices.iter().enumerate().map(|(k, &i)| {
                    let p = g.coords[i];
                    let key = (g.atom_indices[i], (p[0] * 1e10).round() as i64,
                        (p[1] * 1e10).round() as i64, (flip * p[2] * 1e10).round() as i64);
                    (key, if nested { g.nlc_weights[k] } else { g.weights[i] })
                }).collect::<BTreeMap<_, _>>()
            };
            let left = points(&a, -1.0);
            let right = points(&mirrored, 1.0);
            assert_eq!(left.len(), right.len());
            for (key, w) in left {
                let other = right.get(&key).expect("missing reflected quadrature node");
                assert!((w - other).abs() < 1e-11);
            }
        }
    }
}

#[test]
fn molecular_grid_preserves_signed_lebedev_weights() {
    let atom = Structure::new(vec![Element::N], vec![[0., 0., 0.].into()]).unwrap();
    let grid = MolecularGrid::build(&atom, 2, true).unwrap();
    assert!(grid.weights.iter().any(|&w| w < 0.0));
    let integral: f64 = grid.coords.iter().zip(&grid.weights).map(|(p, w)| {
        w * (-(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])).exp()
    }).sum();
    assert!((integral - PI.powf(1.5)).abs() < 1e-8, "{integral}");
}

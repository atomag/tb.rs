//! Explicit revD4 truncation controls; defaults retain historical hard cutoffs.
//! Switch source: DFT-D4 dftd4_cutoff::smooth_cutoff (quintic Hermite).
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::Array1;
use tb::container::ContainerCache;
use tb::disp::d4::{D4Dispersion, RealspaceCutoff};

fn pair(distance: f64) -> Structure {
    Structure::new(
        vec![Element::Carbon; 2],
        vec![Point3::origin(), Point3::new(distance, 0.0, 0.0)],
    )
    .unwrap()
}
fn owner(s: &Structure, radius: f64, widths: [f64; 2]) -> D4Dispersion {
    D4Dispersion::from_gxtb(s)
        .with_cutoff(RealspaceCutoff {
            cn: 30.0,
            disp2: radius,
            disp3: radius,
        })
        .unwrap()
        .with_cutoff_widths(widths)
        .unwrap()
}
fn energy(s: &Structure, q: &Array1<f64>, radius: f64, widths: [f64; 2]) -> f64 {
    owner(s, radius, widths)
        .d4srev_source_state_from_charge(s, &mut ContainerCache::new(), q)
        .unwrap()
        .total_energy
}
#[test]
fn historical_hard_pair_cutoff_has_a_nonzero_jump() {
    let q = Array1::from_vec(vec![0.2, -0.1]);
    let inside = energy(&pair(50.0 - 1e-5), &q, 50.0, [0.0, 0.0]);
    let outside = energy(&pair(50.0 + 1e-5), &q, 50.0, [0.0, 0.0]);
    assert!(inside.abs() > 1e-10);
    assert_eq!(outside, 0.0);
}
#[test]
fn explicit_revd4_pair_switch_is_continuous_and_differentiable() {
    let q = Array1::from_vec(vec![0.2, -0.1]);
    for distance in [45.0, 47.5, 49.999, 50.0, 50.001] {
        let s = pair(distance);
        let model = owner(&s, 50.0, [5.0, 0.0]);
        let d = model
            .d4srev_fixed_charge_derivative_components(&s, &q)
            .unwrap();
        let analytic = d.two_body_pair_gradient[[1, 0]] + d.two_body_cn_gradient[[1, 0]];
        let h = 1e-4;
        let fd = (energy(&pair(distance + h), &q, 50.0, [5.0, 0.0])
            - energy(&pair(distance - h), &q, 50.0, [5.0, 0.0]))
            / (2.0 * h);
        assert!(
            (analytic - fd).abs() < 1e-13,
            "r={distance} analytic={analytic} fd={fd}"
        );
        if distance == 47.5 {
            let hard = energy(&s, &q, 50.0, [0.0, 0.0]);
            assert!((d.two_body_energy - 0.5 * hard).abs() < 1e-16);
            assert!(analytic.abs() > 1e-10);
            for atom in 0..2 {
                let mut plus = q.clone();
                let mut minus = q.clone();
                plus[atom] += 1e-5;
                minus[atom] -= 1e-5;
                let dq = (energy(&s, &plus, 50.0, [5.0, 0.0])
                    - energy(&s, &minus, 50.0, [5.0, 0.0]))
                    / 2e-5;
                assert!((dq - d.two_body_charge_potential[atom]).abs() < 1e-14);
            }
        }
    }
    assert!(energy(&pair(50.0 - 1e-5), &q, 50.0, [5.0, 0.0]).abs() < 1e-22);
    assert_eq!(energy(&pair(50.0 + 1e-5), &q, 50.0, [5.0, 0.0]), 0.0);
}
#[test]
fn explicit_revd4_pair_and_atm_switch_preserve_all_derivative_owners() {
    let s = Structure::new(
        vec![Element::Carbon; 3],
        vec![
            Point3::origin(),
            Point3::new(4.5, 0.0, 0.0),
            Point3::new(2.1, 3.0, 0.2),
        ],
    )
    .unwrap();
    let q = Array1::from_vec(vec![0.2, -0.1, -0.1]);
    let model = owner(&s, 6.0, [2.0, 2.0]);
    let d = model
        .d4srev_fixed_charge_derivative_components(&s, &q)
        .unwrap();
    assert!(d.two_body_energy.abs() > 1e-5 && d.atm_energy.abs() > 1e-8);
    assert!(d.two_body_cn_gradient.iter().any(|x| x.abs() > 1e-8));
    assert!((energy(&s, &q, 6.0, [20.0, 20.0]) - energy(&s, &q, 6.0, [6.0, 6.0])).abs() < 1e-14);
    for atom in 0..3 {
        for axis in 0..3 {
            let h = 1e-5;
            let mut plus = s.clone();
            let mut minus = s.clone();
            plus.positions[atom][axis] += h;
            minus.positions[atom][axis] -= h;
            let fd = (energy(&plus, &q, 6.0, [2.0, 2.0]) - energy(&minus, &q, 6.0, [2.0, 2.0]))
                / (2.0 * h);
            let analytic = d.two_body_pair_gradient[[atom, axis]]
                + d.two_body_cn_gradient[[atom, axis]]
                + d.atm_gradient[[atom, axis]];
            assert!(
                (analytic - fd).abs() < 1e-8,
                "atom={atom} axis={axis} analytic={analytic} fd={fd}"
            );
        }
    }
    let mut shifted = s.clone();
    shifted.positions[1].x += 0.1;
    let rebuilt = model.rebuilt_for_geometry(&shifted).unwrap();
    let rebuilt_energy = rebuilt
        .d4srev_source_state_from_charge(&shifted, &mut ContainerCache::new(), &q)
        .unwrap()
        .total_energy;
    assert!((rebuilt_energy - energy(&shifted, &q, 6.0, [2.0, 2.0])).abs() < 1e-14);
}
#[test]
fn native_gxtb_explicit_cutoff_survives_geometry_replacement() {
    use tb::xtb::{Gxtb, ScfOptions, StateReuse};
    let s = Structure::new(
        vec![Element::Lithium; 2],
        vec![Point3::origin(), Point3::new(3.5, 3.5, 3.5)],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::identity() * 7.0),
        PeriodicBoundary::Bulk,
    );
    let cutoff = RealspaceCutoff {
        cn: 30.0,
        disp2: 12.0,
        disp3: 10.0,
    };
    let method = Gxtb::default()
        .with_dispersion_cutoff(cutoff, [3.0, 2.0])
        .unwrap();
    let options = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-9,
        ..ScfOptions::default()
    };
    let mut retained = method.clone().prepare(s.clone()).unwrap();
    let smooth = retained.gradient(&options).unwrap();
    assert!(smooth.energy.convergence.converged);
    let hard = Gxtb::default()
        .with_dispersion_cutoff(cutoff, [0.0, 0.0])
        .unwrap()
        .prepare(s.clone())
        .unwrap()
        .gradient(&options)
        .unwrap();
    assert!((hard.energy.total - smooth.energy.total).abs() > 1e-8);
    let pair_only = Gxtb::default()
        .with_dispersion_cutoff(cutoff, [3.0, 0.0])
        .unwrap()
        .prepare(s.clone())
        .unwrap()
        .gradient(&options)
        .unwrap();
    assert!(pair_only.energy.convergence.converged);
    assert!((pair_only.energy.pre_scf - hard.energy.pre_scf).abs() < 1e-12);
    assert!((pair_only.energy.electronic - hard.energy.electronic).abs() > 1e-8);
    let mut shifted = s.clone();
    shifted.positions[1].x += 0.02;
    retained
        .replace_structure(shifted.clone(), StateReuse::Reset)
        .unwrap();
    let actual = retained.gradient(&options).unwrap();
    let expected = method.prepare(shifted).unwrap().gradient(&options).unwrap();
    assert!(actual.energy.convergence.converged && expected.energy.convergence.converged);
    assert!((actual.energy.total - expected.energy.total).abs() < 1e-12);
    for (a, b) in actual.gradient.iter().zip(expected.gradient.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
    for (a, b) in actual
        .stress
        .unwrap()
        .iter()
        .zip(expected.stress.unwrap().iter())
    {
        assert!((a - b).abs() < 1e-12);
    }
    assert!(Gxtb::default()
        .with_dispersion_cutoff(cutoff, [-1.0, 0.0])
        .is_err());
    assert!(Gxtb::default()
        .without_dispersion()
        .with_dispersion_cutoff(cutoff, [1.0, 0.0])
        .is_err());
}
#[test]
fn explicit_revd4_self_image_switch_keeps_cell_virial() {
    let s = Structure::new(vec![Element::Carbon], vec![Point3::origin()])
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::from_diagonal(&nalgebra::Vector3::new(
                4.8, 40.0, 40.0,
            ))),
            PeriodicBoundary::Bulk,
        );
    let q = Array1::from_vec(vec![0.2]);
    let d = owner(&s, 6.0, [2.0, 2.0])
        .d4srev_fixed_charge_derivative_components(&s, &q)
        .unwrap();
    let analytic =
        d.two_body_pair_sigma[[0, 0]] + d.two_body_cn_sigma[[0, 0]] + d.atm_sigma[[0, 0]];
    assert!(analytic.abs() > 1e-5);
    assert!(d.two_body_pair_gradient.iter().all(|x| x.abs() < 1e-14));
    let h = 1e-5;
    let strained = |sign: f64| {
        let mut out = s.clone();
        let mut v = out.lattice.as_ref().unwrap().vectors;
        v[(0, 0)] *= 1.0 + sign * h;
        out.lattice = Some(Lattice::new(v));
        out
    };
    let fd = (energy(&strained(1.0), &q, 6.0, [2.0, 2.0])
        - energy(&strained(-1.0), &q, 6.0, [2.0, 2.0]))
        / (2.0 * h);
    assert!((analytic - fd).abs() < 1e-8, "analytic={analytic} fd={fd}");
}

use super::*;
use crate::{execution::Execution, molecular_atm};

fn cluster(n: usize) -> Structure {
    let elements = [
        Element::Carbon,
        Element::Nitrogen,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Titanium,
    ];
    Structure::new(
        (0..n).map(|i| elements[i % 5]).collect(),
        (0..n)
            .map(|i| {
                Point3::new(
                    2.8 * (i % 5) as f64 + 0.07 * (i % 3) as f64,
                    3.1 * ((i / 5) % 4) as f64 + 0.11 * (i % 2) as f64,
                    2.9 * (i / 20) as f64 + 0.13 * (i % 7) as f64,
                )
            })
            .collect(),
    )
    .unwrap()
}

fn near(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "nonfinite at {i}: {a} {b}");
        assert!((a - b).abs() <= tol, "index {i}: {a:e} vs {b:e}");
    }
}

#[test]
fn optimized_atm_matches_source_translation_and_thread_counts() {
    for (n, cutoff, alp) in [
        (4, 25.0, 14.0),
        (24, 8.0, 14.0),
        (80, 25.0, 14.0),
        (80, 25.0, 9.5),
        (24, 8.0, -1.5),
    ] {
        let mol = cluster(n);
        let d3 = D3Dispersion::pbe_bj(&mol).unwrap();
        let cn = d3.coordination_numbers(&mol).unwrap();
        let c6 = d3.model.atomic_c6_with_derivatives(cn.as_slice().unwrap());
        let params = D3Parameters::PBE_BJ.with_alp(alp);
        let mut expected = vec![0.0; n];
        let mut dedcn = vec![0.0; n];
        let mut gradient = Array2::zeros((n, 3));
        let mut sigma = Array2::zeros((3, 3));
        atm::add_three_body_derivatives(
            params.s9,
            params.alp,
            false,
            &mol,
            &ORIGIN_TRANSLATIONS,
            cutoff,
            &d3.model,
            &c6,
            &mut expected,
            &mut dedcn,
            &mut gradient,
            &mut sigma,
        );
        assert!(expected.iter().any(|v| v.abs() > 1e-15));
        let mut serial: Option<molecular_atm::AtmResult> = None;
        for threads in [1, 2, 4, 8] {
            let execution = Execution::new(threads).unwrap();
            let actual = molecular_atm::evaluate::<true>(
                params.s9,
                params.alp,
                &mol,
                cutoff,
                &d3.model,
                &c6.values,
                &c6.derivatives,
                &execution,
            )
            .unwrap();
            let energy = molecular_atm::evaluate::<false>(
                params.s9,
                params.alp,
                &mol,
                cutoff,
                &d3.model,
                &c6.values,
                &[],
                &execution,
            )
            .unwrap();
            near(&actual.energies, &expected, 2e-13);
            near(&actual.dedcn, &dedcn, 2e-13);
            near(
                actual.gradient.as_flattened(),
                gradient.as_slice().unwrap(),
                2e-13,
            );
            near(
                actual.sigma.as_flattened(),
                sigma.as_slice().unwrap(),
                2e-12,
            );
            near(&energy.energies, &actual.energies, 2e-14);
            if let Some(ref s) = serial {
                assert_eq!(actual.energies, s.energies);
                assert_eq!(actual.gradient, s.gradient);
                assert_eq!(actual.dedcn, s.dedcn);
                assert_eq!(actual.sigma, s.sigma);
            } else {
                serial = Some(actual);
            }
        }
    }
}

#[test]
fn optimized_atm_handles_disabled_empty_and_cutoff_boundary_cases() {
    for n in [1, 2, 3, 24] {
        let mol = cluster(n);
        let d3 = D3Dispersion::pbe_bj(&mol).unwrap();
        let c6 = d3
            .model
            .atomic_c6_with_derivatives(d3.coordination_numbers(&mol).unwrap().as_slice().unwrap());
        for (cutoff, s9) in [(0.1, 1.0), (25.0, 0.0), (6.0, -0.7)] {
            let mut params = D3Parameters::PBE_BJ;
            params.s9 = s9;
            let mut expected = vec![0.0; n];
            atm::add_three_body_energy(
                params.s9,
                params.alp,
                &mol,
                &ORIGIN_TRANSLATIONS,
                cutoff,
                &d3.model,
                &c6.values,
                &mut expected,
            );
            let actual = molecular_atm::evaluate::<false>(
                params.s9,
                params.alp,
                &mol,
                cutoff,
                &d3.model,
                &c6.values,
                &[],
                &Execution::new(1).unwrap(),
            )
            .unwrap();
            near(&actual.energies, &expected, 2e-14);
        }
    }
}

#[test]
fn public_parallel_gradient_virial_and_geometry_refresh() {
    let mol = cluster(80);
    let d3 = D3Dispersion::pbe_bj(&mol)
        .unwrap()
        .with_num_threads(8)
        .unwrap();
    assert_eq!(d3.num_threads(), 8);
    let (energy, atoms, gradient, sigma) = d3.energy_atomwise_gradient_sigma(&mol).unwrap();
    assert_eq!(atoms.sum(), energy);
    let serial = d3
        .clone()
        .with_num_threads(1)
        .unwrap()
        .energy_gradient_sigma(&mol)
        .unwrap();
    assert_eq!(energy, serial.0);
    assert_eq!(gradient, serial.1);
    assert_eq!(sigma, serial.2);
    let pair = d3.pairwise_energies(&mol).unwrap();
    assert!((pair.0.sum() + pair.1.sum() - energy).abs() < 5e-12);
    let h = 1e-5;
    for atom in [0, 37, 79] {
        for c in 0..3 {
            let mut plus = mol.clone();
            let mut minus = mol.clone();
            plus.positions[atom][c] += h;
            minus.positions[atom][c] -= h;
            let fd = (d3.energy(&plus).unwrap() - d3.energy(&minus).unwrap()) / (2.0 * h);
            assert!(
                (fd - gradient[[atom, c]]).abs() < 3e-9,
                "gradient {atom} {c}: {fd} {}",
                gradient[[atom, c]]
            );
        }
    }
    for r in 0..3 {
        for c in 0..3 {
            let mut plus = mol.clone();
            let mut minus = mol.clone();
            for a in 0..mol.natoms {
                plus.positions[a][r] += h * mol.positions[a][c];
                minus.positions[a][r] -= h * mol.positions[a][c];
            }
            let fd = (d3.energy(&plus).unwrap() - d3.energy(&minus).unwrap()) / (2.0 * h);
            assert!(
                (fd - sigma[[r, c]]).abs() < 3e-8,
                "sigma {r} {c}: {fd} {}",
                sigma[[r, c]]
            );
        }
    }
    let mut moved = mol.clone();
    moved.positions[0].x += 2.0;
    assert!((d3.energy(&moved).unwrap() - energy).abs() > 1e-8);
    assert_eq!(d3.energy(&mol).unwrap(), energy);
}

#[test]
fn invalid_geometry_and_thread_budgets_return_errors() {
    let mol = cluster(80);
    let d3 = D3Dispersion::pbe_bj(&mol)
        .unwrap()
        .with_num_threads(8)
        .unwrap();
    assert!(d3.clone().with_num_threads(0).is_err());
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut invalid = mol.clone();
        invalid.positions[2].y = bad;
        assert!(d3.energy(&invalid).is_err());
        assert!(d3.energy_gradient_sigma(&invalid).is_err());
        assert!(d3.pairwise_energies(&invalid).is_err());
        assert!(D3Dispersion::pbe_bj(&invalid).is_err());
    }
    let mut invalid = mol.clone();
    invalid.positions.pop();
    assert!(d3.energy(&invalid).is_err());
    let mut changed = mol.clone();
    changed.elements[0] = Element::Hydrogen;
    assert!(d3.energy(&changed).is_err());
    assert!(d3.energy(&mol).unwrap().is_finite());
}

#[test]
fn shared_calculator_calls_are_reentrant() {
    let mol = cluster(80);
    let d3 = D3Dispersion::pbe_bj(&mol)
        .unwrap()
        .with_num_threads(4)
        .unwrap();
    let expected = d3.energy_gradient_sigma(&mol).unwrap();
    std::thread::scope(|scope| {
        let a = scope.spawn(|| d3.energy_gradient_sigma(&mol).unwrap());
        let b = scope.spawn(|| d3.energy_gradient_sigma(&mol).unwrap());
        assert_eq!(a.join().unwrap(), expected);
        assert_eq!(b.join().unwrap(), expected);
    });
}

#[test]
fn extreme_pair_powers_retain_finite_combined_expression() {
    let mol = Structure::new(
        vec![Element::Hydrogen; 3],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.02, 0.0, 0.0),
            Point3::new(0.0, 100.0, 0.0),
        ],
    )
    .unwrap();
    let d3 = D3Dispersion::pbe_bj(&mol).unwrap();
    let c6 = d3
        .model
        .atomic_c6_with_derivatives(d3.coordination_numbers(&mol).unwrap().as_slice().unwrap());
    let params = D3Parameters::PBE_BJ.with_alp(598.0);
    let mut e = vec![0.0; 3];
    let mut dc = vec![0.0; 3];
    let mut g = Array2::zeros((3, 3));
    let mut s = Array2::zeros((3, 3));
    atm::add_three_body_derivatives(
        params.s9,
        params.alp,
        false,
        &mol,
        &ORIGIN_TRANSLATIONS,
        200.0,
        &d3.model,
        &c6,
        &mut e,
        &mut dc,
        &mut g,
        &mut s,
    );
    assert!(e.iter().any(|v| v.abs() > 1e-20));
    let actual = molecular_atm::evaluate::<true>(
        params.s9,
        params.alp,
        &mol,
        200.0,
        &d3.model,
        &c6.values,
        &c6.derivatives,
        &Execution::new(1).unwrap(),
    )
    .unwrap();
    near(&actual.energies, &e, 1e-15);
    near(&actual.dedcn, &dc, 1e-15);
    near(actual.gradient.as_flattened(), g.as_slice().unwrap(), 1e-15);
    near(actual.sigma.as_flattened(), s.as_slice().unwrap(), 1e-15);
}

#[test]
fn cutoff_is_inclusive_at_exact_pair_distance() {
    let mol = Structure::new(
        vec![Element::Hydrogen; 3],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(3.0, 0.0, 0.0),
            Point3::new(0.0, 4.0, 0.0),
        ],
    )
    .unwrap();
    let d3 = D3Dispersion::pbe_bj(&mol).unwrap();
    let c6 = d3
        .model
        .atomic_c6_values(d3.coordination_numbers(&mol).unwrap().as_slice().unwrap());
    let run = |cutoff| {
        molecular_atm::evaluate::<false>(
            D3Parameters::PBE_BJ.s9,
            D3Parameters::PBE_BJ.alp,
            &mol,
            cutoff,
            &d3.model,
            &c6,
            &[],
            &Execution::new(1).unwrap(),
        )
        .unwrap()
        .energies
    };
    assert_eq!(run(5.0_f64.next_down()), vec![0.0; 3]);
    assert!(run(5.0).iter().all(|v| v.abs() > 1e-15));
    assert_eq!(run(5.0), run(5.0_f64.next_up()));
}

#[test]
fn worker_budget_is_exact_and_zero_is_rejected() {
    assert!(Execution::new(0).is_err());
    #[cfg(not(target_arch = "wasm32"))]
    for n in [2, 4, 8] {
        let result = Execution::new(n)
            .unwrap()
            .map(32, |_| rayon::current_num_threads())
            .unwrap();
        assert!(result.iter().all(|&threads| threads == n));
    }
}

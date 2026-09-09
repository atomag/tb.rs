use super::*;
use std::{hint::black_box, time::Instant};

fn scalar_reference(d3: &D3Dispersion, mol: &Structure) -> D3Evaluation {
    let s = d3.validated_structure(mol).unwrap();
    let tr = D3TranslationLists::new(&s, d3.cutoff).unwrap();
    let cn = ncoord::coordination_numbers(
        &s,
        tr.coordination(),
        d3.cutoff.coordination,
        &d3.model.covalent_radii,
    );
    let c6 = d3.model.atomic_c6_with_derivatives(&cn);
    let mut energies = Array1::zeros(s.natoms);
    let mut dedcn = vec![0.0; s.natoms];
    let mut gradient = Array2::zeros((s.natoms, 3));
    let mut sigma = Array2::zeros((3, 3));
    two_body::add_two_body_derivatives(
        d3.damping,
        &s,
        tr.two_body(),
        d3.cutoff.two_body,
        &d3.model,
        &c6,
        energies.as_slice_mut().unwrap(),
        &mut dedcn,
        &mut gradient,
        &mut sigma,
    );
    atm::add_three_body_derivatives(
        d3.damping.s9(),
        d3.damping.alp(),
        d3.damping.atm_cartesian_multiplicity(),
        &s,
        tr.three_body(),
        d3.cutoff.three_body,
        &d3.model,
        &c6,
        energies.as_slice_mut().unwrap(),
        &mut dedcn,
        &mut gradient,
        &mut sigma,
    );
    ncoord::add_coordination_number_derivatives(
        &s,
        tr.coordination(),
        d3.cutoff.coordination,
        &d3.model.covalent_radii,
        &dedcn,
        &mut gradient,
        &mut sigma,
    );
    D3Evaluation {
        energies,
        gradient,
        sigma,
    }
}

fn check_components(actual: &D3Evaluation, reference: &D3Evaluation) -> [f64; 3] {
    let mut maxima = [0.0_f64; 3];
    for (slot, (a, b)) in maxima.iter_mut().zip([
        (
            actual.energies.as_slice().unwrap(),
            reference.energies.as_slice().unwrap(),
        ),
        (
            actual.gradient.as_slice().unwrap(),
            reference.gradient.as_slice().unwrap(),
        ),
        (
            actual.sigma.as_slice().unwrap(),
            reference.sigma.as_slice().unwrap(),
        ),
    ]) {
        assert_eq!(a.len(), b.len());
        for (&x, &y) in a.iter().zip(b) {
            assert!(x.is_finite() && y.is_finite());
            *slot = slot.max((x - y).abs());
        }
    }
    assert!(
        maxima[0] < 2e-12 && maxima[1] < 2e-11 && maxima[2] < 2e-10,
        "component errors {maxima:?}"
    );
    maxima
}

fn small_cell(periodic: PeriodicBoundary) -> Structure {
    probe().with_lattice(
        Lattice::new(Matrix3::new(9.1, 0.8, -0.2, 0.2, 8.9, 0.6, -0.1, 0.2, 10.3)),
        periodic,
    )
}
fn all_families() -> Vec<D3DampingParameters> {
    let mut parameters = [
        D3DampingScheme::Bj,
        D3DampingScheme::ModifiedBj,
        D3DampingScheme::Zero,
        D3DampingScheme::ModifiedZero,
        D3DampingScheme::OptimizedPower,
        D3DampingScheme::Cso,
    ]
    .into_iter()
    .map(|s| D3DampingParameters::from_method("PBE", s).unwrap())
    .collect::<Vec<_>>();
    parameters.push(D3DampingParameters::Z(D3ZParameters::new(
        1.0, 1.0, 1.0, 200770.0,
    )));
    parameters
}

#[test]
fn periodic_all_families_componentwise_and_worker_determinism() {
    for axes in [
        PeriodicBoundary::Chain,
        PeriodicBoundary::Slab,
        PeriodicBoundary::Bulk,
    ] {
        let mol = small_cell(axes);
        for damping in all_families() {
            let d3 = D3Dispersion::new_with_damping(damping, &mol)
                .unwrap()
                .with_cutoff(D3Cutoff::new(10.5, 13.3, 10.7))
                .unwrap()
                .with_num_threads(1)
                .unwrap();
            let reference = scalar_reference(&d3, &mol);
            let expected = d3.evaluate_derivatives(&mol).unwrap();
            check_components(&expected, &reference);
            for threads in [1, 4, 8] {
                let model = d3.clone().with_num_threads(threads).unwrap();
                let actual = model.evaluate_derivatives(&mol).unwrap();
                assert_eq!(actual.energies, expected.energies);
                assert_eq!(actual.gradient, expected.gradient);
                assert_eq!(actual.sigma, expected.sigma);
                assert!((model.energy(&mol).unwrap() - expected.energies.sum()).abs() < 1e-12);
                let (pair, atm) = model.pairwise_energies(&mol).unwrap();
                assert!((pair.sum() + atm.sum() - expected.energies.sum()).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn periodic_cso_z_full_finite_difference_with_atm() {
    let mol = small_cell(PeriodicBoundary::Bulk);
    for damping in all_families()
        .into_iter()
        .filter(|p| matches!(p, D3DampingParameters::Cso(_) | D3DampingParameters::Z(_)))
    {
        let d3 = D3Dispersion::new_with_damping(damping, &mol)
            .unwrap()
            .with_cutoff(D3Cutoff::new(10.5, 13.3, 10.7))
            .unwrap()
            .with_num_threads(8)
            .unwrap();
        let (_, g, s) = d3.energy_gradient_sigma(&mol).unwrap();
        let h = 1e-5;
        for a in 0..mol.natoms {
            for c in 0..3 {
                let mut plus = mol.clone();
                let mut minus = mol.clone();
                plus.positions[a][c] += h;
                minus.positions[a][c] -= h;
                let fd = (d3.energy(&plus).unwrap() - d3.energy(&minus).unwrap()) / (2.0 * h);
                assert!(
                    (g[[a, c]] - fd).abs() < 3e-9,
                    "{:?} g {a}:{c}",
                    damping.scheme()
                );
            }
        }
        for r in 0..3 {
            for c in 0..3 {
                let mut energies = [0.0; 2];
                for (value, sign) in energies.iter_mut().zip([-1.0, 1.0]) {
                    let mut f = Matrix3::identity();
                    f[(r, c)] += sign * h;
                    let mut moved = mol.clone();
                    moved.lattice = Some(Lattice::new(f * mol.lattice.as_ref().unwrap().vectors));
                    for p in &mut moved.positions {
                        *p = (f * p.coords).into();
                    }
                    *value = d3.energy(&moved).unwrap();
                }
                assert!((s[[r, c]] - (energies[1] - energies[0]) / (2.0 * h)).abs() < 3e-8);
            }
        }
    }
}

#[test]
fn periodic_self_images_disabled_atm_and_geometry_lifecycle() {
    let single = Structure::new(vec![Element::Titanium], vec![Point3::origin()])
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 8.0),
            PeriodicBoundary::Bulk,
        );
    for s9 in [0.0, 1.0] {
        let p = D3DampingParameters::Z(D3ZParameters::new(1.0, 1.0, s9, 200770.0));
        let d3 = D3Dispersion::new_with_damping(p, &single)
            .unwrap()
            .with_cutoff(D3Cutoff::new(10.5, 13.3, 11.7))
            .unwrap()
            .with_num_threads(8)
            .unwrap();
        let result = d3.evaluate_derivatives(&single).unwrap();
        check_components(&result, &scalar_reference(&d3, &single));
        assert!(result.gradient.iter().all(|x| x.abs() < 1e-14));
        assert!(result.sigma.iter().any(|x| x.abs() > 1e-10));
    }
    let mol = small_cell(PeriodicBoundary::Bulk);
    let d3 = D3Dispersion::for_method_with_damping("PBE", D3DampingScheme::Cso, &mol)
        .unwrap()
        .with_cutoff(D3Cutoff::new(10.5, 13.3, 10.7))
        .unwrap()
        .with_num_threads(8)
        .unwrap();
    let reference = d3.energy_gradient_sigma(&mol).unwrap();
    let mut moved = mol.clone();
    moved.positions[1].x += 0.05;
    moved.lattice = Some(Lattice::new(mol.lattice.as_ref().unwrap().vectors * 1.03));
    check_components(
        &d3.evaluate_derivatives(&moved).unwrap(),
        &scalar_reference(&d3, &moved),
    );
    assert_ne!(d3.energy(&moved).unwrap(), reference.0);
    assert_eq!(d3.energy_gradient_sigma(&mol).unwrap(), reference);
    std::thread::scope(|scope| {
        let a = scope.spawn(|| d3.energy_gradient_sigma(&mol).unwrap());
        let b = scope.spawn(|| d3.energy_gradient_sigma(&mol).unwrap());
        assert_eq!(a.join().unwrap(), reference);
        assert_eq!(b.join().unwrap(), reference);
    });
    let mut bad = mol.clone();
    bad.positions[0].x = f64::NAN;
    assert!(d3.energy(&bad).is_err());
}

#[test]
#[ignore = "release-only 192-atom scalar-reference acceptance"]
fn periodic_titanium_componentwise_acceptance() {
    let mol = titanium();
    for damping in all_families()
        .into_iter()
        .filter(|p| matches!(p, D3DampingParameters::Cso(_) | D3DampingParameters::Z(_)))
    {
        let d3 = D3Dispersion::new_with_damping(damping, &mol)
            .unwrap()
            .with_num_threads(1)
            .unwrap();
        let scalar = scalar_reference(&d3, &mol);
        let reference = d3.evaluate_derivatives(&mol).unwrap();
        let fortran = if damping.scheme() == D3DampingScheme::Cso {
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../benchmarks/d3-periodic-cpu-parallel-20260909/fortran-cso.txt"
            ))
        } else {
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../benchmarks/d3-periodic-cpu-parallel-20260909/fortran-z.txt"
            ))
        };
        let fortran: Vec<Real> = fortran
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(fortran.len(), 3 * mol.natoms + 10);
        assert!(fortran.iter().all(|v| v.is_finite()));
        for t in [1, 4, 8] {
            let model = d3.clone().with_num_threads(t).unwrap();
            let actual = model.evaluate_derivatives(&mol).unwrap();
            let errors = check_components(&actual, &scalar);
            assert_eq!(actual.energies, reference.energies);
            assert_eq!(actual.gradient, reference.gradient);
            assert_eq!(actual.sigma, reference.sigma);
            println!(
                "TIO2_ACCEPT {:?} T={t} MAX_ABS={errors:?} E={:.17e}",
                damping.scheme(),
                actual.energies.sum()
            );
            let energy_error = (actual.energies.sum() - fortran[0]).abs();
            assert!(energy_error < 2e-12);
            let metric = |a: &[Real], b: &[Real]| {
                let mut max_abs = 0.0_f64;
                let mut squared_error = 0.0;
                let mut squared_norm = 0.0;
                for (&x, &y) in a.iter().zip(b) {
                    assert!(x.is_finite() && y.is_finite());
                    max_abs = max_abs.max((x - y).abs());
                    squared_error += (x - y).powi(2);
                    squared_norm += y * y;
                }
                (max_abs, (squared_error / squared_norm).sqrt())
            };
            let g = metric(
                actual.gradient.as_slice().unwrap(),
                &fortran[1..1 + 3 * mol.natoms],
            );
            let s = metric(
                actual.sigma.as_slice().unwrap(),
                &fortran[1 + 3 * mol.natoms..],
            );
            assert!(g.0 < 2e-11 && s.0 < 2e-10);
            println!("FORTRAN_ACCEPT {:?} T={t} ENERGY_ABS={energy_error:.12e} ENERGY_REL={:.12e} GRADIENT={g:?} VIRIAL={s:?}",
                damping.scheme(), energy_error / fortran[0].abs());
        }
    }
}

fn titanium() -> Structure {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../benchmarks/d3-cso-z-cpu-20260909/inputs/tio2_perturbed192.bench"
    ))
    .unwrap();
    let v: Vec<f64> = text
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let mut elements = Vec::new();
    let mut positions = Vec::new();
    for a in 0..v[0] as usize {
        let k = 14 + 4 * a;
        elements.push(Element::from_atomic_number(v[k] as u8).unwrap());
        positions.push([v[k + 1], v[k + 2], v[k + 3]].into());
    }
    Structure::new(elements, positions).unwrap().with_lattice(
        Lattice::new(Matrix3::from_column_slice(&v[5..14])),
        PeriodicBoundary::Bulk,
    )
}

#[test]
#[ignore = "release-only periodic stage diagnostic"]
fn periodic_stage_profile() {
    let mol = titanium();
    for threads in [1, 4, 8] {
        let d3 = D3Dispersion::for_method_with_damping("PBE", D3DampingScheme::Cso, &mol)
            .unwrap()
            .with_num_threads(threads)
            .unwrap();
        for _ in 0..4 {
            black_box(d3.energy(&mol).unwrap());
        }
    }
    for threads in [1, 4, 8] {
        let d3 = D3Dispersion::for_method_with_damping("PBE", D3DampingScheme::Cso, &mol)
            .unwrap()
            .with_num_threads(threads)
            .unwrap();
        black_box(d3.energy_gradient_sigma(&mol).unwrap());
        d3.execution
            .install(|| {
                for _ in 0..3 {
                    let start = Instant::now();
                    let s = d3.validated_structure(&mol).unwrap();
                    let tr = D3TranslationLists::new(&s, d3.cutoff).unwrap();
                    let t0 = start.elapsed().as_secs_f64();
                    let cn = ncoord::coordination_numbers_parallel(
                        &s,
                        tr.coordination(),
                        d3.cutoff.coordination,
                        &d3.model.covalent_radii,
                        &d3.execution,
                    )
                    .unwrap();
                    let t1 = start.elapsed().as_secs_f64();
                    let c6 = d3.model.atomic_c6_with_derivatives(&cn);
                    let t2 = start.elapsed().as_secs_f64();
                    let mut e = vec![0.0; s.natoms];
                    let mut dc = vec![0.0; s.natoms];
                    let mut g = Array2::zeros((s.natoms, 3));
                    let mut sigma = Array2::zeros((3, 3));
                    two_body::add_two_body_derivatives_parallel(
                        d3.damping,
                        &s,
                        tr.two_body(),
                        d3.cutoff.two_body,
                        &d3.model,
                        &c6,
                        &mut e,
                        &mut dc,
                        &mut g,
                        &mut sigma,
                        &d3.execution,
                    )
                    .unwrap();
                    let t3 = start.elapsed().as_secs_f64();
                    black_box(
                        periodic_atm::evaluate::<true>(
                            d3.damping.s9(),
                            d3.damping.alp(),
                            true,
                            &s,
                            tr.three_body(),
                            d3.cutoff.three_body,
                            &d3.model,
                            &c6.values,
                            &c6.derivatives,
                            &d3.execution,
                        )
                        .unwrap(),
                    );
                    let t4 = start.elapsed().as_secs_f64();
                    ncoord::add_coordination_number_derivatives_parallel(
                        &s,
                        tr.coordination(),
                        d3.cutoff.coordination,
                        &d3.model.covalent_radii,
                        &dc,
                        &mut g,
                        &mut sigma,
                        &d3.execution,
                    )
                    .unwrap();
                    let t5 = start.elapsed().as_secs_f64();
                    println!(
                        "STAGES T={threads} canonical={} cn={} c6={} pair={} atm={} chain={}",
                        t0 * 1e3,
                        (t1 - t0) * 1e3,
                        (t2 - t1) * 1e3,
                        (t3 - t2) * 1e3,
                        (t4 - t3) * 1e3,
                        (t5 - t4) * 1e3
                    );
                }
                Ok(())
            })
            .unwrap();
    }
}

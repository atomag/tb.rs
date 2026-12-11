use super::*;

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

use super::*;
use mctc::io::{Element, Lattice};
use nalgebra::Point3;

fn fixture() -> (Structure, BasisSet) {
    let s = Structure::new(
        vec![Element::Hydrogen; 2],
        vec![Point3::new(0.2, 0.3, 0.4), Point3::new(3.5, 0.8, 0.6)],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(12.0, 3.0, 1.0, 0.0, 13.0, 2.0, 0.0, 0.0, 14.0)),
        PeriodicBoundary::Bulk,
    );
    let b = BasisSet::new_gfn2(&s).unwrap();
    (s, b)
}

fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

fn expand(shell: &Array2<f64>, b: &BasisSet) -> Array2<f64> {
    Array2::from_shape_fn((b.nao, b.nao), |(i, j)| shell[[b.ao2sh[i], b.ao2sh[j]]])
}

#[test]
fn gamma_truncated_radial_curvature_and_c2_boundaries() {
    use mctc::hyperdual::HyperDual;

    let k = mulliken::Kernel::gxtb_2025_defaults();
    let seed = |value| HyperDual {
        value,
        x: 1.0,
        y: 1.0,
        xy: 0.0,
    };
    let kernel = |distance: HyperDual, reference: f64, hardness: f64| {
        let beta = k.screening_intercept + k.screening_reference_distance_slope * reference;
        let numerator = HyperDual::constant(k.fock_exchange_fraction)
            + (distance * k.range_separation).erf() * (1.0 - k.fock_exchange_fraction);
        numerator / (distance + (distance * -beta).exp() * hardness.recip())
    };
    for hard in [0.02, 0.2, 1.4] {
        for r0 in [2.0, 5.0] {
            for r in [0.01, 0.3, 2.0, 8.0, 20.0] {
                let reference = kernel(seed(r), r0, hard);
                let analytic = mfx_screened_gamma_radial_second_derivative_from_effective_hardness(
                    r, r0, hard, k,
                )
                .unwrap();
                assert!((reference.xy - analytic).abs() < 1.0e-13);
            }
        }
    }
    let radii = Truncation::new(2.0, 5.0).unwrap();
    let radial = Radial::new(radii, 3.0, 0.4).unwrap();
    let width = radii.cutoff - radii.damping;
    let boundary = kernel(seed(radii.damping), 3.0, 0.4);
    let one = HyperDual::constant(1.0);
    for r in [radii.damping, 3.3, radii.cutoff] {
        let t = (seed(r) - HyperDual::constant(radii.damping)) * width.recip();
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t3 * t;
        let t5 = t4 * t;
        let expected = (one - t3 * 10.0 + t4 * 15.0 - t5 * 6.0) * boundary.value
            + (t - t3 * 6.0 + t4 * 8.0 - t5 * 3.0) * (width * boundary.x)
            + (t2 - t3 * 3.0 + t4 * 3.0 - t5) * (0.5 * width * width * boundary.xy);
        let (value, first) = radial.evaluate(r).unwrap();
        assert!((value - expected.value).abs() < 1.0e-14);
        assert!((first - expected.x).abs() < 1.0e-14);
        assert!((radial.second_derivative(r).unwrap() - expected.xy).abs() < 1.0e-14);
    }
    assert_eq!(radial.evaluate(5.0).unwrap(), (0.0, 0.0));
    assert_eq!(radial.evaluate(7.0).unwrap(), (0.0, 0.0));
    assert!(radial.evaluate(f64::NAN).is_err());
    assert!(Radial::new(Truncation::new(0.1, 20.0).unwrap(), 3.0, 0.4).is_err());
}

/// Independent Hermite basis in t=(r-Rd)/(Rc-Rd), with direct image enumeration.
fn reference_gamma(s: &Structure, b: &BasisSet, radii: Truncation) -> Array2<f64> {
    let k = mulliken::Kernel::gxtb_2025_defaults();
    let refs = gxtb_mfx_reference_distances_from_tables(s).unwrap();
    let mut result = Array2::zeros((b.nsh, b.nsh));
    for i in 0..b.nsh {
        for j in 0..b.nsh {
            let ia = b.sh2at[i];
            let ja = b.sh2at[j];
            for x in -6..=6 {
                for y in -6..=6 {
                    for z in -6..=6 {
                        let v = s.positions[ia] - s.positions[ja]
                            + s.lattice.as_ref().unwrap().vectors
                                * Vector3::new(x as f64, y as f64, z as f64);
                        let r = v.norm();
                        if r >= radii.cutoff {
                            continue;
                        }
                        let u = pair_hardness(s, b, i, j, ia == ja && [x, y, z] == [0; 3]).unwrap();
                        let f = |r| {
                            mfx_screened_gamma_from_effective_hardness(r, refs[[ia, ja]], u, k)
                                .unwrap()
                        };
                        let value = if r <= radii.damping {
                            f(r)
                        } else {
                            let w = radii.cutoff - radii.damping;
                            let t = (r - radii.damping) / w;
                            let d = mfx_screened_gamma_radial_derivative_from_effective_hardness(
                                radii.damping,
                                refs[[ia, ja]],
                                u,
                                k,
                            )
                            .unwrap();
                            let dd = mfx_screened_gamma_radial_second_derivative_from_effective_hardness(radii.damping, refs[[ia,ja]], u, k).unwrap();
                            f(radii.damping)
                                * (1.0 - 10.0 * t.powi(3) + 15.0 * t.powi(4) - 6.0 * t.powi(5))
                                + w * d * (t - 6.0 * t.powi(3) + 8.0 * t.powi(4) - 3.0 * t.powi(5))
                                + 0.5
                                    * w
                                    * w
                                    * dd
                                    * (t * t - 3.0 * t.powi(3) + 3.0 * t.powi(4) - t.powi(5))
                        };
                        result[[i, j]] += value;
                    }
                }
            }
        }
    }
    result
}

#[test]
fn gamma_truncated_matches_independent_images_energy_and_fock() {
    let (mut s, b) = fixture();
    let radii = Truncation::new(2.0, 4.9).unwrap();
    // This representative requires a noncentral image for the offsite pair.
    s.positions[1] += s.lattice.as_ref().unwrap().vectors * Vector3::new(3.0, -4.0, 2.0);
    let gamma = expand(&mfx(&s, &b, radii, None).unwrap().0, &b);
    let reference = expand(&reference_gamma(&s, &b, radii), &b);
    assert!(gamma[[0, 1]] > 1e-4);
    assert!(max_abs(&(&gamma - &reference)) < 1e-13);
    let p = ndarray::array![[0.7, 0.13], [0.13, 0.6]];
    let overlap = ndarray::array![[1.0, 0.21], [0.21, 1.0]];
    let fock = mfx_fock_matrix(overlap.view(), p.view(), gamma.view()).unwrap();
    let mut direct = Array2::<f64>::zeros((b.nao, b.nao));
    for mu in 0..b.nao {
        for nu in 0..b.nao {
            for a in 0..b.nao {
                for c in 0..b.nao {
                    direct[[mu, nu]] -= 0.125
                        * p[[a, c]]
                        * overlap[[mu, a]]
                        * overlap[[c, nu]]
                        * (reference[[mu, nu]]
                            + reference[[mu, c]]
                            + reference[[a, nu]]
                            + reference[[a, c]]);
                }
            }
        }
    }
    assert!(max_abs(&(&fock - &direct)) < 1e-13);
    let scalar = |density: &Array2<f64>| {
        let f = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();
        0.5 * (density * &f).sum()
    };
    assert!((scalar(&p) - 0.5 * (&p * &direct).sum()).abs() < 1e-13);
    for i in 0..b.nao {
        for j in 0..=i {
            let mut direction = Array2::zeros(p.dim());
            direction[[i, j]] = 1.0;
            direction[[j, i]] = 1.0;
            let dfock = mfx_fock_matrix(overlap.view(), direction.view(), gamma.view()).unwrap();
            let derivative = 0.5 * ((&p * &dfock).sum() + (&direction * &fock).sum());
            let expected = fock[[i, j]] * if i == j { 1.0 } else { 2.0 };
            assert!((derivative - expected).abs() < 1e-13);
        }
    }
}

#[test]
fn gamma_truncated_geometry_response_wrapping_and_molecular_limit() {
    let (s, b) = fixture();
    let radii = Truncation::new(2.0, 4.9).unwrap();
    let weights = ndarray::array![[0.31, -0.17], [0.08, 0.41]];
    let (gamma, gradient, sigma) = mfx(&s, &b, radii, Some(weights.view())).unwrap();
    assert!(max_abs(&gradient) > 1e-6);
    assert!(max_abs(&sigma) > 1e-6);
    let vector = s.positions[1] - s.positions[0];
    let r = vector.norm();
    let reference = gxtb_mfx_reference_distances_from_tables(&s).unwrap()[[1, 0]];
    let hardness = pair_hardness(&s, &b, 1, 0, false).unwrap();
    let radial = Radial::new(radii, reference, hardness).unwrap();
    let scale = (weights[[1, 0]] + weights[[0, 1]]) * radial.evaluate(r).unwrap().1 / r;
    for a in 0..3 {
        let g = scale * vector[a];
        assert!((gradient[[1, a]] - g).abs() < 1e-13);
        assert!((gradient[[0, a]] + g).abs() < 1e-13);
        for b in 0..3 {
            assert!((sigma[[a, b]] - g * vector[b]).abs() < 1e-13);
        }
    }
    let mut wrapped = s.clone();
    wrapped.positions[1] += s.lattice.as_ref().unwrap().vectors * Vector3::new(3.0, -4.0, 2.0);
    let (g, d, ds) = mfx(&wrapped, &b, radii, Some(weights.view())).unwrap();
    assert!(max_abs(&(g - gamma)) < 1e-13);
    assert!(max_abs(&(d - gradient)) < 1e-13);
    assert!(max_abs(&(ds - sigma)) < 1e-13);
    let mut dilute = s.clone();
    dilute.lattice = Some(Lattice::new(Matrix3::identity() * 100.0));
    let radii = Truncation::new(10.0, 20.0).unwrap();
    let reference_distances = gxtb_mfx_reference_distances_from_tables(&dilute).unwrap();
    let finite = gxtb_mfx_ao_gamma_from_tables(
        &dilute,
        &b,
        reference_distances.view(),
        mulliken::Kernel::gxtb_2025_defaults(),
    )
    .unwrap();
    assert!(max_abs(&(expand(&mfx(&dilute, &b, radii, None).unwrap().0, &b) - finite)) < 1e-14);
}

#[test]
fn gamma_truncated_skew_search_is_invariant_to_lattice_basis() {
    let (mut cubic, b) = fixture();
    cubic.lattice = Some(Lattice::new(Matrix3::identity() * 10.0));
    cubic.positions[1] = cubic.positions[0] + Vector3::new(0.1, 4.0, 0.0);
    let mut skew = cubic.clone();
    skew.lattice = Some(Lattice::new(Matrix3::new(
        10.0, 20.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0,
    )));
    let radii = Truncation::new(2.0, 4.9).unwrap();
    let weights = ndarray::array![[0.3, -0.17], [0.08, 0.4]];
    // Fractional rounding selects a vector longer than Rc in this basis.
    let cell = Cell::new(&skew, radii).unwrap();
    let mut f = cell.inverse * (skew.positions[1] - skew.positions[0]);
    f.apply(|x| *x -= x.round());
    assert!((cell.vectors * f).norm() > radii.cutoff);
    let reference = mfx(&cubic, &b, radii, Some(weights.view())).unwrap();
    let result = mfx(&skew, &b, radii, Some(weights.view())).unwrap();
    assert!(result.0[[0, 1]] > 1e-5);
    assert!(max_abs(&result.1) > 1e-6);
    assert!(max_abs(&(&reference.0 - &result.0)) < 1e-13);
    assert!(max_abs(&(&reference.1 - &result.1)) < 1e-13);
    assert!(max_abs(&(&reference.2 - &result.2)) < 1e-13);
    assert!(max_abs(&(&reference_gamma(&skew, &b, radii) - &result.0)) < 1e-13);
}

fn options() -> crate::xtb::ScfOptions {
    crate::xtb::ScfOptions {
        max_iter: 250,
        energy_tolerance: 1e-10,
        density_tolerance: 1e-8,
        electronic_temperature: crate::xtb::ElectronicTemperature::Explicit(0.0),
        temperature_anneal: None,
        ..Default::default()
    }
}

#[test]
fn gamma_truncated_public_state_and_geometry_rebuild_keep_radii() {
    use crate::xtb::common::PreparedXtbSystem;
    use crate::xtb::gxtb::CpuDensityRequest;
    use crate::xtb::session::StateReuse;
    let (s, _) = fixture();
    assert!(crate::xtb::Gxtb::default().prepare(s.clone()).is_err());
    let method = crate::xtb::Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 4.9)
        .unwrap();
    let mut calculation = method.clone().prepare(s.clone()).unwrap();
    let original = calculation.gradient(&options()).unwrap();
    assert!(original.energy.convergence.converged);
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let restart_path = std::env::temp_dir().join(format!("tb_gamma_radii_{unique}.h5"));
    crate::electronic::save_wavefunction(
        &restart_path,
        calculation.state().unwrap().unwrap(),
        &s,
        calculation.basis(),
    )
    .unwrap();
    let mut restarted = method.clone().prepare(s.clone()).unwrap();
    let state = crate::electronic::load_wavefunction(&restart_path, restarted.basis(), &s).unwrap();
    std::fs::remove_file(&restart_path).unwrap();
    restarted.replace_state(state).unwrap();
    let resumed = restarted.gradient(&options()).unwrap();
    assert!(resumed.energy.convergence.converged);
    assert!((resumed.energy.total - original.energy.total).abs() < 1e-9);
    assert!(max_abs(&(&resumed.gradient - &original.gradient)) < 1e-8);
    assert!(
        max_abs(
            &(resumed.deformation_derivative.unwrap()
                - original.deformation_derivative.as_ref().unwrap())
        ) < 1e-8
    );
    let mut energy_only = method
        .clone()
        .with_response_level(crate::xtb::gxtb::ResponseLevel::Energy)
        .prepare(s.clone())
        .unwrap();
    assert!((energy_only.energy(&options()).unwrap().total - original.energy.total).abs() < 1e-9);
    let upgraded = energy_only.gradient(&options()).unwrap();
    assert!((upgraded.energy.total - original.energy.total).abs() < 1e-9);
    assert!(max_abs(&(&upgraded.gradient - &original.gradient)) < 1e-8);
    assert!(
        max_abs(
            &(upgraded.deformation_derivative.unwrap()
                - original.deformation_derivative.as_ref().unwrap())
        ) < 1e-8
    );
    let density = calculation.state().unwrap().unwrap().density.clone();
    let fixed = calculation
        .evaluate_cpu_density(&density, &options(), CpuDensityRequest::EnergyAndFock)
        .unwrap();
    assert!((fixed.total_energy - original.energy.total).abs() < 1e-9);
    assert!(fixed.fock.is_some());
    let mut invalid = s.clone();
    invalid.lattice = Some(Lattice::new(Matrix3::identity() * 9.8));
    assert!(calculation
        .replace_structure(invalid.clone(), StateReuse::Reset)
        .is_err());
    assert_eq!(
        calculation.structure().lattice.as_ref().unwrap().vectors,
        s.lattice.as_ref().unwrap().vectors
    );
    assert!((calculation.energy(&options()).unwrap().total - original.energy.total).abs() < 1e-9);
    let mut changed = s.clone();
    changed.positions[1].x += 0.1;
    changed.lattice = Some(Lattice::new(s.lattice.as_ref().unwrap().vectors * 1.03));
    let model = method.model_for_structure(&s).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&s, s.total_charge)
        .unwrap();
    let system = crate::xtb::gxtb::GxtbSystem::from_prepared(&s, s.clone(), prepared).unwrap();
    assert!(system.rebuild(&invalid).is_err());
    let rebuilt = system.rebuild(&changed).unwrap();
    let prepared = rebuilt
        .prepared_gxtb_components(&changed, crate::xtb::gxtb::ResponseLevel::Gradient)
        .unwrap()
        .unwrap();
    assert_eq!(
        prepared.gamma_exchange_truncation,
        Some(Truncation::new(2.0, 4.9).unwrap())
    );
    calculation
        .replace_structure(changed.clone(), StateReuse::Preserve)
        .unwrap();
    let updated = calculation.gradient(&options()).unwrap();
    let fresh = method
        .clone()
        .prepare(changed.clone())
        .unwrap()
        .gradient(&options())
        .unwrap();
    assert!((updated.energy.total - fresh.energy.total).abs() < 1e-9);
    assert!(max_abs(&(updated.gradient - fresh.gradient)) < 1e-7);
    calculation.reset_state();
    assert!((calculation.energy(&options()).unwrap().total - fresh.energy.total).abs() < 1e-9);
    let different = crate::xtb::Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 5.5)
        .unwrap()
        .prepare(changed)
        .unwrap()
        .energy(&options())
        .unwrap();
    assert!(
        (different.total - fresh.energy.total).abs() > 1e-6,
        "the cutoff control must change this boundary fixture"
    );
    let mut molecule = s.clone();
    molecule.periodic = PeriodicBoundary::None;
    molecule.lattice = None;
    assert!(method.prepare(molecule).is_err());
    assert!(crate::xtb::Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 4.9)
        .unwrap()
        .with_periodic_sampling(crate::xtb::gxtb::PeriodicSampling {
            mesh: [2; 3],
            interaction_tail: 1e-12
        })
        .prepare(s)
        .is_err());
}

#[test]
fn gamma_truncated_unrestricted_scf_gradient_is_invariant_under_wrapping() {
    let mut s = Structure::new(
        vec![Element::Hydrogen; 3],
        vec![
            Point3::origin(),
            Point3::new(2.5, 0.2, 0.0),
            Point3::new(4.1, 1.3, 0.4),
        ],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::identity() * 12.0),
        PeriodicBoundary::Bulk,
    );
    s.num_unpaired = 1;
    let method = crate::xtb::Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 4.9)
        .unwrap();
    let mut calculation = method.clone().prepare(s.clone()).unwrap();
    let analytic = calculation.gradient(&options()).unwrap();
    assert!(analytic.energy.convergence.converged);
    assert_eq!(calculation.state().unwrap().unwrap().nspin, 2);
    assert!(analytic.gradient[[1, 0]].abs() > 1e-5);
    assert!(analytic
        .gradient
        .sum_axis(ndarray::Axis(0))
        .iter()
        .all(|v| v.abs() < 1e-10));
    s.positions[1] += s.lattice.as_ref().unwrap().vectors.column(0);
    let wrapped = method.prepare(s).unwrap().gradient(&options()).unwrap();
    assert!(wrapped.energy.convergence.converged);
    assert!((analytic.energy.total - wrapped.energy.total).abs() < 1e-10);
    assert!(max_abs(&(analytic.gradient - wrapped.gradient)) < 1e-10);
}

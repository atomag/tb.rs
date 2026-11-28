use super::*;
use mctc::io::{Element, Lattice};
use nalgebra::Point3;

mod acceptance;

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
    let h = 1e-5;
    for i in 0..b.nao {
        for j in 0..=i {
            let mut plus = p.clone();
            let mut minus = p.clone();
            plus[[i, j]] += h;
            minus[[i, j]] -= h;
            if i != j {
                plus[[j, i]] += h;
                minus[[j, i]] -= h;
            }
            let expected = fock[[i, j]] * if i == j { 1.0 } else { 2.0 };
            assert!(((scalar(&plus) - scalar(&minus)) / (2.0 * h) - expected).abs() < 1e-11);
        }
    }
}

#[test]
fn gamma_truncated_response_bounds_enclose_fixed_density_changes() {
    let (s, b) = fixture();
    let radii = Truncation::new(2.0, 4.9).unwrap();
    let overlap = ndarray::array![[1.0, 0.21], [0.21, 1.0]];
    let cases = [
        vec![ndarray::array![[0.7, 0.13], [0.13, 0.6]]],
        vec![
            ndarray::array![[0.45, 0.04], [0.04, 0.35]],
            ndarray::array![[0.25, 0.09], [0.09, 0.25]],
        ],
    ];
    for density in cases {
        let energy = |gamma: &Array2<f64>| {
            density
                .iter()
                .map(|p| {
                    let f = mfx_fock_matrix(overlap.view(), p.view(), gamma.view()).unwrap();
                    let scale = if density.len() == 1 { 1.0 } else { 2.0 };
                    scale * 0.5 * (p * &f).sum()
                })
                .sum::<f64>()
        };
        let weights = Array2::from_shape_fn((b.nao, b.nao), |(i, j)| {
            let mut unit = Array2::zeros((b.nao, b.nao));
            unit[[i, j]] = 1.0;
            energy(&unit)
        });
        let reference =
            super::super::super::wigner_seitz::mfx(&s, &b, Some(weights.view())).unwrap();
        let cut = mfx(&s, &b, radii, Some(weights.view())).unwrap();
        let bounds = diagnostics::response_bounds(&s, &b, radii, overlap.view(), &density).unwrap();
        let delta = energy(&expand(&cut.0, &b)) - energy(&expand(&reference.0, &b));
        assert!(delta.abs() > 1e-6);
        assert!((delta - bounds.energy_change).abs() < 1e-13);
        assert!(delta.abs() <= bounds.energy_bound + 1e-14);
        for atom in 0..s.natoms {
            let norm = (0..3)
                .map(|axis| (cut.1[[atom, axis]] - reference.1[[atom, axis]]).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(norm <= bounds.atom_gradient_bounds[atom] + 1e-13);
        }
        assert!(
            (&cut.2 - &reference.2)
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                <= bounds.deformation_bound + 1e-13
        );
        let along_shear = |t: f64| {
            let f = Matrix3::new(
                t.cosh(),
                t.sinh(),
                0.0,
                t.sinh(),
                t.cosh(),
                0.0,
                0.0,
                0.0,
                1.0,
            );
            let geometry = deformed(&s, f);
            let cut = mfx(&geometry, &b, radii, None).unwrap().0;
            let reference = super::super::super::wigner_seitz::mfx(&geometry, &b, None)
                .unwrap()
                .0;
            energy(&expand(&(cut - reference), &b))
        };
        let h = 1e-4;
        let curvature = (along_shear(h) + along_shear(-h) - 2.0 * along_shear(0.0)) / (h * h);
        assert!(curvature.abs() <= bounds.strain_curvature_bound + 1e-7);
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
    let scalar = |s: &Structure| (expand(&mfx(s, &b, radii, None).unwrap().0, &b) * &weights).sum();
    let h = 1e-5;
    let mut worst = 0.0_f64;
    for atom in 0..2 {
        for axis in 0..3 {
            let mut plus = s.clone();
            let mut minus = s.clone();
            plus.positions[atom][axis] += h;
            minus.positions[atom][axis] -= h;
            let fd = (scalar(&plus) - scalar(&minus)) / (2.0 * h);
            worst = worst.max((fd - gradient[[atom, axis]]).abs());
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            let deform = |step| {
                let mut f = Matrix3::identity();
                f[(i, j)] += step;
                deformed(&s, f)
            };
            let fd = (scalar(&deform(h)) - scalar(&deform(-h))) / (2.0 * h);
            worst = worst.max((fd - sigma[[i, j]]).abs());
        }
    }
    println!("GAMMA_TRUNCATED_PRIMITIVE_FD max_error={worst:e}");
    assert!(worst < 1e-9);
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
fn gamma_truncated_cutoff_crossings_and_fixed_cell_domain() {
    let (mut s, b) = fixture();
    let radii = Truncation::new(2.0, 4.9).unwrap();
    let weights = ndarray::array![[0.0, 0.2], [0.2, 0.0]];
    let evaluate = |r| {
        let mut t = s.clone();
        t.positions[1] = t.positions[0] + Vector3::new(r, 0.0, 0.0);
        let (g, d, _) = mfx(&t, &b, radii, Some(weights.view())).unwrap();
        (g[[0, 1]], d[[1, 0]])
    };
    for radius in [2.0, 4.9] {
        let mut previous = f64::INFINITY;
        for h in [1e-3, 1e-4, 1e-5] {
            let left = evaluate(radius - h);
            let right = evaluate(radius + h);
            let jump = (left.1 - right.1).abs();
            assert!(jump < 0.2 * previous);
            previous = jump;
            assert!((left.0 - right.0).abs() < 1e-4);
        }
    }
    assert_eq!(evaluate(4.9), (0.0, 0.0));
    assert_eq!(evaluate(6.0 - 1e-6), (0.0, 0.0));
    assert_eq!(evaluate(6.0 + 1e-6), (0.0, 0.0));
    s.lattice = Some(Lattice::new(Matrix3::identity() * 9.8));
    assert!(mfx(&s, &b, radii, None).is_err());
    s.lattice = Some(Lattice::new(Matrix3::new(
        10.0, 9.9, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 10.0,
    )));
    assert!(Cell::new(&s, Truncation::new(0.2, 0.6).unwrap()).is_err());
    assert!(Cell::new(&s, Truncation::new(0.2, 0.4).unwrap()).is_ok());
    for (rd, rc) in [
        (0.0, 1.0),
        (2.0, 1.0),
        (1.0, 1.0),
        (1.0, f64::INFINITY),
        (f64::NAN, 2.0),
    ] {
        assert!(Truncation::new(rd, rc).is_err());
    }
    let (mut s, b) = fixture();
    assert!(mfx(&s, &b, radii, Some(Array2::zeros((1, 1)).view())).is_err());
    assert!(mfx(
        &s,
        &b,
        radii,
        Some(Array2::from_elem((2, 2), f64::NAN).view())
    )
    .is_err());
    s.positions[1] = s.positions[0] + s.lattice.as_ref().unwrap().vectors.column(0);
    assert!(mfx(&s, &b, radii, None).is_err());
    s.lattice = Some(Lattice::new(Matrix3::zeros()));
    assert!(mfx(&s, &b, radii, None).is_err());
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

fn cscl(a: f64, repeats: usize) -> Structure {
    let mut elements = Vec::new();
    let mut positions = Vec::new();
    for x in 0..repeats {
        for y in 0..repeats {
            for z in 0..repeats {
                for (atomic_number, offset) in [(55, 0.0), (17, 0.5)] {
                    elements.push(Element::from_atomic_number(atomic_number).unwrap());
                    positions.push(Point3::new(
                        (x as f64 + offset) * a,
                        (y as f64 + offset) * a,
                        (z as f64 + offset) * a,
                    ));
                }
            }
        }
    }
    Structure::new(elements, positions).unwrap().with_lattice(
        Lattice::new(Matrix3::identity() * (a * repeats as f64)),
        PeriodicBoundary::Bulk,
    )
}

fn deformed(s: &Structure, f: Matrix3<f64>) -> Structure {
    let mut result = s.clone();
    result.lattice = Some(Lattice::new(f * s.lattice.as_ref().unwrap().vectors));
    for p in &mut result.positions {
        *p = Point3::from(f * p.coords);
    }
    result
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
fn gamma_truncated_optimizer_keeps_fixed_radii() {
    let (structure, _) = fixture();
    let method = crate::xtb::Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 4.9)
        .unwrap();
    let mut calculation = method.clone().prepare(structure.clone()).unwrap();
    let initial = calculation.gradient(&options()).unwrap();
    let settings = crate::xtb::OptimizationSettings {
        max_cycles: 2,
        max_cell_step_fraction: 0.01,
        force_rms_tolerance: 1e-12,
        force_max_tolerance: 1e-12,
        cell_rms_tolerance: 1e-12,
        cell_max_tolerance: 1e-12,
        accuracy: options(),
        ..Default::default()
    };
    let optimized = calculation.optimize(&settings).unwrap();
    assert_eq!(optimized.cycles, 2);
    assert!(optimized.final_result.energy.convergence.converged);
    assert!(optimized.final_result.energy.total < initial.energy.total - 1e-6);
    assert!(
        (optimized.structure.lattice.as_ref().unwrap().vectors
            - structure.lattice.as_ref().unwrap().vectors)
            .amax()
            > 1e-8
    );
    let fresh = method
        .prepare(optimized.structure)
        .unwrap()
        .gradient(&options())
        .unwrap();
    assert!((fresh.energy.total - optimized.final_result.energy.total).abs() < 1e-9);
    assert!(max_abs(&(&fresh.gradient - &optimized.final_result.gradient)) < 1e-7);
    assert!(
        max_abs(
            &(fresh.deformation_derivative.unwrap()
                - optimized.final_result.deformation_derivative.unwrap())
        ) < 1e-7
    );
    assert!((calculation.energy(&options()).unwrap().total - fresh.energy.total).abs() < 1e-9);
}

#[test]
fn gamma_truncated_unrestricted_scf_derivative() {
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
    let h = 1e-4;
    let energy = |offset| {
        let mut displaced = s.clone();
        displaced.positions[1].x += offset;
        let result = method
            .clone()
            .prepare(displaced)
            .unwrap()
            .energy(&options())
            .unwrap();
        assert!(result.convergence.converged);
        result.total
    };
    let fd = (energy(h) - energy(-h)) / (2.0 * h);
    assert!(analytic.gradient[[1, 0]].abs() > 1e-5);
    assert!(
        (fd - analytic.gradient[[1, 0]]).abs() < 2e-6,
        "unrestricted derivative: {fd} != {}",
        analytic.gradient[[1, 0]]
    );
}

#[test]
#[ignore = "Full Gamma SCF finite differences with nonzero truncated interatomic exchange"]
fn gamma_truncated_cscl_full_scf_derivatives() {
    let method = crate::xtb::Gxtb::default()
        .with_gamma_exchange_truncation(6.0, 8.0)
        .unwrap();
    let mut s = cscl(8.5, 2);
    s.positions[1].x += 0.03;
    let run = |s| {
        let mut calculation = method.clone().prepare(s).unwrap();
        let result = calculation.gradient(&options()).unwrap();
        assert!(result.energy.convergence.converged);
        result
    };
    let analytic = run(s.clone());
    let h = 1e-4;
    let mut plus = s.clone();
    let mut minus = s.clone();
    plus.positions[1].x += h;
    minus.positions[1].x -= h;
    let fd = (run(plus).energy.total - run(minus).energy.total) / (2.0 * h);
    let force_error = (fd - analytic.gradient[[1, 0]]).abs();
    let mut f = Matrix3::identity();
    f[(0, 0)] += h;
    let ep = run(deformed(&s, f)).energy.total;
    f[(0, 0)] -= 2.0 * h;
    let em = run(deformed(&s, f)).energy.total;
    let strain_error =
        ((ep - em) / (2.0 * h) - analytic.deformation_derivative.as_ref().unwrap()[[0, 0]]).abs();
    println!("GAMMA_TRUNCATED_SCF_FD force_error={force_error:e} strain_error={strain_error:e}");
    assert!(force_error < 2e-6);
    assert!(strain_error < 2e-6);
}

#[test]
#[ignore = "Full Gamma SCF coordinate and isochoric shear continuity"]
fn gamma_truncated_cscl_full_scf_continuity() {
    for (repeats, rd, rc) in [(1, 2.0, 3.5), (2, 6.0, 8.0)] {
        let method = crate::xtb::Gxtb::default()
            .with_gamma_exchange_truncation(rd, rc)
            .unwrap();
        let s = cscl(8.5, repeats);
        let run = |s| {
            let mut calculation = method.clone().prepare(s).unwrap();
            let result = calculation.gradient(&options()).unwrap();
            assert!(result.energy.convergence.converged);
            result
        };
        let mut previous_coordinate = f64::INFINITY;
        let mut previous_shear = f64::INFINITY;
        for h in [1e-3_f64, 1e-4, 1e-5] {
            let mut plus = s.clone();
            let mut minus = s.clone();
            plus.positions[1].x += h;
            minus.positions[1].x -= h;
            let plus = run(plus);
            let minus = run(minus);
            let coordinate_jump = (plus.gradient[[1, 0]] - minus.gradient[[1, 0]]).abs();
            assert!(coordinate_jump > 1e-10);
            assert!((plus.energy.total - minus.energy.total).abs() < 1e-8);
            assert!((plus.gradient[[1, 0]] + minus.gradient[[1, 0]]).abs() < 1e-6);
            assert!(coordinate_jump < 0.2 * previous_coordinate);
            previous_coordinate = coordinate_jump;
            let strain = |t: f64| {
                let f = Matrix3::new(
                    t.cosh(),
                    t.sinh(),
                    0.0,
                    t.sinh(),
                    t.cosh(),
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                );
                let result = run(deformed(&s, f));
                let sigma = result.deformation_derivative.unwrap();
                (result.energy.total, sigma[[0, 1]] + sigma[[1, 0]])
            };
            let plus = strain(h);
            let minus = strain(-h);
            let shear_jump = (plus.1 - minus.1).abs();
            assert!(shear_jump > 1e-10);
            assert!((plus.0 - minus.0).abs() < 1e-8);
            assert!((plus.1 + minus.1).abs() < 1e-6);
            assert!(shear_jump < 0.2 * previous_shear);
            previous_shear = shear_jump;
            println!("GAMMA_TRUNCATED_SCF_CONTINUITY repeats={repeats} h={h:e} coordinate_jump={coordinate_jump:e} shear_jump={shear_jump:e}");
        }
    }
}

#[test]
#[ignore = "Gamma characterization; compare reports against explicit acceptance thresholds"]
fn gamma_truncated_cscl_characterization() {
    let repeats = std::env::var("CTB_GAMMA_REPEATS").map_or(2, |s| s.parse::<usize>().unwrap());
    let rd = std::env::var("CTB_GAMMA_RD").map_or(6.0, |s| s.parse::<f64>().unwrap());
    let rc = std::env::var("CTB_GAMMA_RC").map_or(8.0, |s| s.parse::<f64>().unwrap());
    let method = crate::xtb::Gxtb::default()
        .with_gamma_exchange_truncation(rd, rc)
        .unwrap();
    let volumes = std::env::var("CTB_GAMMA_A")
        .map_or(vec![8.1, 8.5, 8.9], |s| vec![s.parse::<f64>().unwrap()]);
    let displacement =
        std::env::var("CTB_GAMMA_DISPLACEMENT").map_or(0.0, |s| s.parse::<f64>().unwrap());
    let formula_units = repeats.pow(3) as f64;
    for a in volumes {
        let mut s = cscl(a, repeats);
        for atom in (1..s.natoms).step_by(2) {
            s.positions[atom].x += displacement;
        }
        let start = std::time::Instant::now();
        let mut calculation = method.clone().prepare(s.clone()).unwrap();
        let preparation = start.elapsed().as_secs_f64();
        let nao = calculation.basis().nao();
        let result = calculation.gradient(&options()).unwrap();
        assert!(result.energy.convergence.converged);
        let bounds = diagnostics::response_bounds(
            &s,
            calculation.basis(),
            Truncation::new(rd, rc).unwrap(),
            calculation.overlap().unwrap().view(),
            &calculation.state().unwrap().unwrap().density,
        )
        .unwrap();
        println!("GAMMA_TRUNCATED_BOUNDS repeats={repeats} rd={rd} rc={rc} a={a} energy_change_per_formula={:e} energy_bound_per_formula={:e} max_radial_gradient_bound={:e} radial_deformation_bound_per_formula={:e} radial_curvature_bound_per_formula={:e} largest_energy_change_distance={:e}",
            bounds.energy_change/formula_units,bounds.energy_bound/formula_units,
            bounds.atom_gradient_bounds.iter().copied().fold(0.0_f64,f64::max),bounds.deformation_bound/formula_units,
            bounds.strain_curvature_bound/formula_units,bounds.largest_energy_change_distance);
        let sigma = result.deformation_derivative.as_ref().unwrap();
        let pressure =
            -(sigma[[0, 0]] + sigma[[1, 1]] + sigma[[2, 2]]) / (3.0 * (a * repeats as f64).powi(3));
        println!("GAMMA_TRUNCATED_CSCL repeats={repeats} natoms={} nao={nao} rd={rd} rc={rc} a={a} displacement={displacement} energy_per_formula={:.12} pressure_ha_bohr3={pressure:e} max_gradient={:e} prepare_seconds={preparation:.6} total_seconds={:.6} convergence={:?}",
            s.natoms, result.energy.total/formula_units, max_abs(&result.gradient), start.elapsed().as_secs_f64(), result.energy.convergence);
        if displacement == 0.0 {
            assert!(max_abs(&result.gradient) < 1e-6);
            for i in 0..3 {
                for j in 0..3 {
                    if i == j {
                        assert!((sigma[[i, i]] - sigma[[0, 0]]).abs() / formula_units < 1e-6);
                    } else {
                        assert!(sigma[[i, j]].abs() / formula_units < 1e-6);
                    }
                }
            }
        } else {
            assert!(max_abs(&result.gradient) > 1e-6);
            for atom in 0..s.natoms {
                for axis in 0..3 {
                    assert!(
                        (result.gradient[[atom, axis]] - result.gradient[[atom % 2, axis]]).abs()
                            < 1e-6
                    );
                }
            }
            println!("GAMMA_TRUNCATED_OPTICAL_FORCE repeats={repeats} rd={rd} rc={rc} a={a} displacement={displacement} force_cl_x={:e}", -result.gradient[[1,0]]);
        }
        if displacement == 0.0 && (a == 8.5 || std::env::var_os("CTB_GAMMA_SHEAR").is_some()) {
            let h: f64 = 1e-4;
            let f = Matrix3::new(
                h.cosh(),
                h.sinh(),
                0.0,
                h.sinh(),
                h.cosh(),
                0.0,
                0.0,
                0.0,
                1.0,
            );
            assert!((f.determinant() - 1.0).abs() < 1e-14);
            let mut calculation = method.clone().prepare(deformed(&s, f)).unwrap();
            let result = calculation.gradient(&options()).unwrap();
            assert!(result.energy.convergence.converged);
            let sigma = result.deformation_derivative.unwrap();
            let curvature = (sigma[[0, 1]] + sigma[[1, 0]]) / (h * formula_units);
            println!("GAMMA_TRUNCATED_ISOCHORIC repeats={repeats} rd={rd} rc={rc} a={a} curvature_ha_per_formula={curvature:e}");
        }
    }
}

#[test]
#[ignore = "Isolated coefficient and response cost at fixed Gamma cell size"]
fn gamma_truncated_coefficient_cost() {
    use std::{hint::black_box, time::Instant};
    for (repeats, rd, rc) in [(2, 6.0, 8.0), (3, 8.0, 12.0)] {
        let structure = cscl(8.5, repeats);
        let calculation = crate::xtb::Gxtb::default()
            .with_gamma_exchange_truncation(rd, rc)
            .unwrap()
            .prepare(structure.clone())
            .unwrap();
        let basis = calculation.basis();
        let radii = Truncation::new(rd, rc).unwrap();
        let weights = Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
            ((i + j + 1) as f64).sin() / basis.nao as f64
        });
        for response in [false, true] {
            for order in [[false, true], [true, false], [false, true], [true, false]] {
                for truncated in order {
                    let adjoint = response.then(|| weights.view());
                    let mut seconds = 0.0;
                    for iteration in 0..18 {
                        let start = Instant::now();
                        let result = if truncated {
                            mfx(&structure, basis, radii, adjoint).unwrap()
                        } else {
                            super::super::super::wigner_seitz::mfx(&structure, basis, adjoint)
                                .unwrap()
                        };
                        black_box(result);
                        if iteration >= 2 {
                            seconds += start.elapsed().as_secs_f64();
                        }
                    }
                    println!("GAMMA_TRUNCATED_COST repeats={repeats} nao={} nsh={} response={response} truncated={truncated} mean_seconds={:e} measured_calls=16",
                        basis.nao,basis.nsh,seconds/16.0);
                }
            }
        }
    }
}

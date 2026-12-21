use mctc::io::{read_xyz, CoordinateUnit, Element, Lattice, PeriodicBoundary, Structure};
use tb::xtb::{ElectronicTemperature, Gxtb, ScfOptions, XtbModel};

fn water() -> Structure {
    Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![
            [0., 0., 0.].into(),
            [1.43, 0., 1.10].into(),
            [-1.43, 0., 1.10].into(),
        ],
    )
    .unwrap()
}

#[test]
fn analytical_response_matches_committed_reference() {
    use nalgebra::{Matrix3, Point3};
    use tb::xtb::gxtb::scf::ExecutionPolicy;

    let options = ScfOptions {
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-10,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..Default::default()
    };
    let references = include_str!("fixtures/gxtb_nuclear_reference.txt");
    for (name, values) in references.split("\n\n").map(|case| case.split_once('\n').unwrap()) {
        let mut method = Gxtb::default().with_execution(ExecutionPolicy::cpu_reference());
        let structure = if name.starts_with("gamma") {
            let images = if name == "gamma" { 1 } else { 2 };
            let positions = (0..images).flat_map(|image| {
                let offset = 9.3 * image as f64;
                [Point3::new(offset, 0.0, 0.0), Point3::new(offset + 1.55, 0.24, 0.16)]
            }).collect();
            method = method.with_gamma_exchange_truncation(3.0, 4.0).unwrap();
            Structure::new(vec![Element::H; 2 * images], positions).unwrap().with_lattice(
                Lattice::new(Matrix3::from_diagonal(&[9.3 * images as f64, 12.0, 13.7].into())),
                PeriodicBoundary::Bulk,
            )
        } else {
            let mut molecule = Structure::new(
                vec![Element::O, Element::H, Element::H],
                [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]
                    .map(|point| Point3::from(point) * 1.889_726_124_620_440_4)
                    .to_vec(),
            ).unwrap();
            if name == "cation" {
                method = method.with_spin_polarization();
                molecule.total_charge = 1.0;
                molecule.num_unpaired = 1;
            }
            molecule
        };
        let mut calc = method.prepare(structure).unwrap();
        let (hessian, dipole) = calc.nuclear_orbital_response(&options).unwrap().into_derivatives();
        let expected = values.split_whitespace().map(|value| value.parse::<f64>().unwrap());
        let upper = hessian.indexed_iter().filter_map(|((i, j), &value)| (i <= j).then_some(value));
        assert_eq!(expected.clone().count(), hessian.nrows() * (hessian.nrows() + 1) / 2 + dipole.len());
        for (index, (value, expected)) in upper.chain(dipole.iter().copied()).zip(expected).enumerate() {
            assert!((value - expected).abs() < 1.0e-8, "{name}[{index}] = {value}, expected {expected}");
        }
    }
}

fn eeqbc_charge_curvature() {
    use ndarray::Array2;
    use tb::multicharge::eeqbc2025::{Eeqbc2025Model, Eeqbc2025Parameters, Eeqbc2025SolveInput};
    let molecule = water();
    let n = molecule.natoms;
    let positions = Array2::from_shape_fn((n, 3), |(i, a)| molecule.positions[i][a]);
    let translations = Array2::zeros((1, 3));
    let model = Eeqbc2025Model::from_structure(&molecule).unwrap();
    let parameters = Eeqbc2025Parameters::gxtb_2025();
    let input = Eeqbc2025SolveInput {
        positions: positions.view(),
        translations: translations.view(),
        external_potential: None,
        total_charge: 0.,
    };
    let value = model.molecular_charge_response(input, &parameters).unwrap();
    let descriptors = tb::xtb::qvszp::molecular_descriptor_response(&molecule, &value).unwrap();
    for desc in &descriptors {
        assert!(desc.second.iter().any(|v| v.abs() > 1e-4));
        for i in 0..n {
            for x in 0..3 * n {
                let atom = x / 3;
                let gradient = nalgebra::Vector3::from_fn(|a, _| desc.first[[i, 3 * atom + a]]);
                for axis in 0..3 {
                    let mut omega = nalgebra::Vector3::zeros();
                    omega[axis] = 1.;
                    let mut rotation = 0.;
                    let mut translation = 0.;
                    for b in 0..n {
                        translation += desc.second[[i, x, 3 * b + axis]];
                        let motion = omega.cross(&molecule.positions[b].coords);
                        for a in 0..3 {
                            rotation += desc.second[[i, x, 3 * b + a]] * motion[a];
                        }
                    }
                    assert!(translation.abs() < 1e-11);
                    assert!((rotation - omega.cross(&gradient)[x % 3]).abs() < 1e-11);
                }
            }
        }
    }
    let reference = model
        .solve_charges_with_derivatives(input, &parameters, &mut model.new_cache())
        .unwrap();
    assert!((&value.charges - &reference.charges)
        .iter()
        .all(|v| v.abs() < 1e-12));
    assert!(value.second.iter().any(|v| v.abs() > 1e-4));
    for x in 0..3 * n {
        for y in 0..3 * n {
            let charge_sum: f64 = (0..n).map(|i| value.second[[i, x, y]]).sum();
            assert!(charge_sum.abs() < 1e-11);
        }
        for i in 0..n {
            assert!((value.first[[i, x]] - reference.dqdr[[x % 3, x / 3, i]]).abs() < 1e-12);
            let gradient = nalgebra::Vector3::from_fn(|a, _| value.first[[i, 3 * (x / 3) + a]]);
            for a in 0..3 {
                let mut axis = nalgebra::Vector3::zeros();
                axis[a] = 1.;
                let mut rotation = 0.;
                let mut translation = 0.;
                for b in 0..n {
                    translation += value.second[[i, x, 3 * b + a]];
                    let v = axis.cross(&molecule.positions[b].coords);
                    for s in 0..3 {
                        rotation += value.second[[i, x, 3 * b + s]] * v[s];
                    }
                }
                assert!(translation.abs() < 1e-11);
                assert!((rotation - axis.cross(&gradient)[x % 3]).abs() < 1e-11);
            }
        }
    }
}

fn periodic_eeqbc_curvature_conserves_charge_and_translation() {
    use ndarray::{array, Array2};
    use tb::multicharge::eeqbc2025::{
        Eeqbc2025Model, Eeqbc2025Parameters, Eeqbc2025PeriodicSolveInput,
    };

    let molecule = water();
    let n = molecule.natoms;
    let positions = Array2::from_shape_fn((n, 3), |(i, a)| molecule.positions[i][a]);
    let lattice = array![[7.05, 0.0, 0.0], [0.35, 8.1, 0.0], [0.2, 0.1, 9.2]];
    let input = Eeqbc2025PeriodicSolveInput {
        positions: positions.view(),
        lattice: lattice.view(),
        periodic: [true; 3],
        external_potential: Some(&[0.1, 0.2, -0.3]),
        total_charge: 1.0,
    };
    let parameters = Eeqbc2025Parameters::gxtb_2025();
    let model = Eeqbc2025Model::from_structure(&molecule).unwrap();
    let response = model
        .periodic_cartesian_charge_response(input, &parameters)
        .unwrap();
    let reference = model
        .solve_charges_periodic_with_derivatives(input, &parameters, &mut model.new_cache())
        .unwrap();
    assert!((response.charges.sum() - input.total_charge).abs() < 1e-13);
    assert!((&response.charges - &reference.charges)
        .iter()
        .all(|v| v.abs() < 1e-13));
    assert!(response.second.iter().any(|v| v.abs() > 1e-4));
    for x in 0..3 * n {
        assert!(response.first.column(x).sum().abs() < 1e-13);
        for y in 0..3 * n {
            let charge_sum: f64 = (0..n).map(|i| response.second[[i, x, y]]).sum();
            assert!(charge_sum.abs() < 1e-13);
        }
        for i in 0..n {
            assert!((response.first[[i, x]] - reference.dqdr[[x % 3, x / 3, i]]).abs() < 1e-12);
            for a in 0..3 {
                let translation: f64 = (0..n).map(|j| response.second[[i, x, 3 * j + a]]).sum();
                assert!(translation.abs() < 1e-13);
            }
        }
    }
}

#[test]
fn periodic_repulsion_curvature_counts_self_images() {
    use ndarray::{array, Array2, Array3};
    use tb::repulsion::gxtb::{
        coordination_dependent_alpha, reduced_pair_alpha, repulsion_cartesian_curvature,
        repulsion_gradient_sigma_with_convention, repulsion_pair_kernel_derivatives,
        GxtbRepulsionCache, GxtbRepulsionChargeLaw, GxtbRepulsionDerivativeConvention,
        GxtbRepulsionPair,
    };
    use tb::xtb::gxtb::repulsion::RepulsionModel;

    let model = RepulsionModel::from_gxtb_tables_for_elements(&[1]).unwrap();
    let params = &model.element;
    let law = GxtbRepulsionChargeLaw::linear(&params.rep_zeff, &params.rep_q);
    let positions = array![[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]];
    let translations = array![[0.0, 0.0, 0.0], [0.0, 0.0, 3.8], [0.0, 0.0, -3.8]];
    let cn = [0.8, 0.9];
    let q = [0.2, -0.2];
    let dc = Array3::zeros((3, 2, 2));
    let strain = Array3::zeros((3, 3, 2));
    let mut dq = Array2::zeros((2, 6));
    dq[[0, 2]] = -0.13;
    dq[[0, 5]] = 0.13;
    dq[[1, 2]] = 0.13;
    dq[[1, 5]] = -0.13;
    let ddq = Array3::from_shape_fn((2, 6, 6), |(i, a, b)| {
        dq[[i, a]] * dq[[i, b]] * if i == 0 { 1.0 } else { -1.0 }
    });
    let response = repulsion_cartesian_curvature(
        positions.view(),
        translations.view(),
        &[0, 0],
        &[1, 1],
        &cn,
        dc.view(),
        &q,
        dq.view(),
        ddq.view(),
        &params.rep_alpha,
        &params.rep_cn,
        law,
        &model.parameters,
    )
    .unwrap();
    let mut gradient = Array2::zeros((2, 3));
    let mut sigma = Array2::zeros((3, 3));
    let dq_geometry = Array3::from_shape_fn((3, 2, 2), |(a, j, i)| dq[[i, 3 * j + a]]);
    let mut cache = GxtbRepulsionCache::new(2);
    let energy = repulsion_gradient_sigma_with_convention(
        positions.view(),
        &[0, 0],
        &[1, 1],
        &cn,
        dc.view(),
        strain.view(),
        &q,
        dq_geometry.view(),
        strain.view(),
        &params.rep_alpha,
        &params.rep_cn,
        law,
        translations.view(),
        &model.parameters,
        &mut cache,
        &mut gradient,
        &mut sigma,
        GxtbRepulsionDerivativeConvention::PeriodicPairEnergy,
    );
    assert!((energy - response.energy).abs() < 1e-14);
    assert!(cache.matrix[[0, 0]] > 1e-6);
    for (expected, actual) in gradient.iter().zip(&response.gradient) {
        assert!((expected - actual).abs() < 1e-14);
    }
    let alpha = cn.map(|c| coordination_dependent_alpha(params.rep_alpha[0], params.rep_cn[0], c));
    let param = model.parameters.pairs[[0, 0]];
    let pair = GxtbRepulsionPair {
        alpha: reduced_pair_alpha(alpha[0], alpha[1]),
        r_offset: param.r_offset,
        inverse: param.inverse,
        damping: param.damping,
    };
    let weight = law.scaled_effective_charge(0, q[0]) * law.scaled_effective_charge(0, q[1]);
    let transverse = translations
        .rows()
        .into_iter()
        .map(|image| {
            let r = (1.6_f64 - image[2]).abs();
            weight * repulsion_pair_kernel_derivatives(r, pair).1 / r
        })
        .sum::<f64>();
    assert!(transverse.abs() > 1e-3);
    assert!((response.hessian[[0, 0]] - transverse).abs() < 1e-14);
    assert!((response.hessian[[1, 1]] - transverse).abs() < 1e-14);
    for x in 0..6 {
        for a in 0..3 {
            assert!((response.hessian[[x, a]] + response.hessian[[x, 3 + a]]).abs() < 1e-14);
        }
        for y in 0..x {
            assert!((response.hessian[[x, y]] - response.hessian[[y, x]]).abs() < 1e-14);
        }
    }
}

#[test]
fn qvszp_normalization_curvature() {
    use tb::integral::overlap::overlap_cgto;
    use tb::xtb::qvszp::gxtb_qvszp_basis_table;
    let descriptors = gxtb_qvszp_basis_table()
        .gxtb_element_shell_descriptors(8)
        .unwrap();
    let mut largest = 0.0_f64;
    for desc in descriptors {
        let [c, d, dd] = desc.normalized_charge_response(-0.37).unwrap();
        let overlap = |a, b| overlap_cgto(a, b, 0., &[0.; 3], 1e12);
        let norm = overlap(&c, &c);
        let first = overlap(&c, &d);
        let second = overlap(&d, &d) + overlap(&c, &dd);
        assert!((norm - ndarray::Array2::<f64>::eye(first.nrows()))
            .iter()
            .all(|x: &f64| x.abs() < 1e-12));
        assert!(first.iter().chain(second.iter()).all(|x| x.abs() < 1e-12));
        largest = dd.coefficients.iter().fold(largest, |v, x| v.max(x.abs()));
    }
    assert!(largest > 1e-5);
}

#[test]
fn fixed_density_charge_curvature_obeys_diatomic_rotation() {
    let molecule = Structure::new(
        vec![Element::H, Element::H],
        vec![[0., 0., 0.].into(), [0., 0., 1.47].into()],
    )
    .unwrap();
    let mut calc = Gxtb::default().prepare(molecule).unwrap();
    let options = ScfOptions {
        electronic_temperature: ElectronicTemperature::Explicit(0.),
        ..Default::default()
    };
    let response = calc.nuclear_orbital_response(&options).unwrap();
    // All H2 AOs are s functions. Rotation holds at fixed AO density. For a
    // radial scalar E(r), both transverse Hessian eigenvalues equal E'(r)/r.
    for (label, term) in &response.fixed_density_terms {
        let transverse = term.gradient[5] / 1.47;
        for axis in [3, 4] {
            assert!(
                (term.hessian[[axis, axis]] - transverse).abs() < 1e-11,
                "{label}"
            );
        }
    }
    assert!(response.fixed_density_terms["current_charge_repulsion"].gradient[5].abs() > 1e-3);
    assert!(response.fixed_density_terms["acp"].gradient[5].abs() > 1e-6);
    assert!(response.fixed_density_terms["aes"].gradient[5].abs() > 1e-7);
    assert!(response.fixed_density_terms["h1_static"].gradient[5].abs() > 1e-6);
    assert!(response.fixed_density_terms["eht"].gradient[5].abs() > 1e-3);
    assert!(response.fixed_density_terms["combined_exchange"].gradient[5].abs() > 1e-4);
}

fn screened_atm_curvature_obeys_analytical_gradient_identities() {
    use tb::container::ContainerCache;
    use tb::disp::d4::{D4Dispersion, RealspaceCutoff};

    let molecule = water();
    let cutoff = RealspaceCutoff {
        cn: 30.0,
        disp2: 50.0,
        disp3: 3.5,
    };
    let widths = [0.0, 2.0];
    let mut calculation = Gxtb::default()
        .with_dispersion_cutoff(cutoff, widths)
        .unwrap()
        .prepare(molecule.clone())
        .unwrap();
    let response = calculation
        .nuclear_orbital_response(&ScfOptions::default())
        .unwrap();
    let term = &response.fixed_density_terms["d4_atm"];
    let dispersion = D4Dispersion::from_gxtb(&molecule)
        .with_cutoff(cutoff)
        .unwrap()
        .with_cutoff_widths(widths)
        .unwrap();
    let (energy, gradient, _) = dispersion
        .non_scf_full(&molecule, &mut ContainerCache::new())
        .unwrap();
    assert!(energy.abs() > 1e-9);
    assert!((term.energy - energy).abs() < 1e-15);
    assert!(term.hessian.iter().any(|h| h.abs() > 1e-8));
    for x in 0..term.gradient.len() {
        assert!((term.gradient[x] - gradient[[x / 3, x % 3]]).abs() < 1e-14);
        for a in 0..3 {
            let translation: f64 = (0..molecule.natoms)
                .map(|b| term.hessian[[x, 3 * b + a]])
                .sum();
            assert!(translation.abs() < 1e-14);
            let mut omega = nalgebra::Vector3::zeros();
            omega[a] = 1.0;
            let mut rotation = 0.0;
            for (b, position) in molecule.positions.iter().enumerate() {
                let tangent = omega.cross(&position.coords);
                for k in 0..3 {
                    let y = 3 * b + k;
                    assert!((term.hessian[[x, y]] - term.hessian[[y, x]]).abs() < 1e-14);
                    rotation += term.hessian[[x, y]] * tangent[k];
                }
            }
            let atom_gradient = nalgebra::Vector3::from_fn(|k, _| gradient[[x / 3, k]]);
            assert!((rotation - omega.cross(&atom_gradient)[x % 3]).abs() < 1e-14);
        }
    }
}

fn screened_pair_curvature_uses_the_fixed_density_charge_response() {
    use ndarray::Array2;
    use tb::container::ContainerCache;
    use tb::disp::d4::D4Dispersion;
    use tb::multicharge::eeqbc2025::{Eeqbc2025Model, Eeqbc2025Parameters, Eeqbc2025SolveInput};
    use tb::xtb::qvszp::{cartesian_metric_response, molecular_descriptor_response};

    let structure = water();
    let n = structure.natoms;
    let mut calculation = Gxtb::default().prepare(structure.clone()).unwrap();
    let response = calculation
        .nuclear_orbital_response(&ScfOptions::default())
        .unwrap();
    let term = &response.fixed_density_terms["d4_pair"];
    let state = calculation.state().unwrap().unwrap();
    let dispersion = D4Dispersion::from_gxtb(&structure);
    let mut cache = ContainerCache::new();
    dispersion.update(&structure, &mut cache).unwrap();
    let explicit = dispersion
        .scf_gradient(&structure, &mut cache, state)
        .unwrap();
    let potential = dispersion
        .scf_potential(&structure, &mut cache, state)
        .unwrap();
    let energy = dispersion
        .scf_energy(&structure, &mut cache, state)
        .unwrap();
    let positions = Array2::from_shape_fn((n, 3), |(i, a)| structure.positions[i][a]);
    let charges = Eeqbc2025Model::from_structure(&structure)
        .unwrap()
        .molecular_charge_response(
            Eeqbc2025SolveInput {
                positions: positions.view(),
                translations: Array2::zeros((1, 3)).view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &Eeqbc2025Parameters::gxtb_2025(),
        )
        .unwrap();
    let [descriptor, _] = molecular_descriptor_response(&structure, &charges).unwrap();
    let basis = calculation.basis();
    let density = &state.density[0];
    let metric = cartesian_metric_response(&structure, basis, &descriptor, false, density).unwrap();
    assert!(energy.abs() > 1e-6);
    assert!((term.energy - energy).abs() < 1e-14);
    assert!(term.hessian.iter().any(|h| h.abs() > 1e-6));
    let mut charge_chain_max = 0.0_f64;
    for (x, overlap) in metric.first.iter().enumerate() {
        let charge_chain = -density
            .indexed_iter()
            .map(|((i, j), &p)| p * overlap[[i, j]] * potential[basis.ao2at[j]])
            .sum::<f64>();
        charge_chain_max = charge_chain_max.max(charge_chain.abs());
        assert!((term.gradient[x] - explicit[[x / 3, x % 3]] - charge_chain).abs() < 1e-13);
        for a in 0..3 {
            let translation: f64 = (0..n).map(|j| term.hessian[[x, 3 * j + a]]).sum();
            assert!(translation.abs() < 1e-13);
        }
        for y in 0..x {
            assert!((term.hessian[[x, y]] - term.hessian[[y, x]]).abs() < 1e-13);
        }
    }
    assert!(charge_chain_max > 1e-8);
}

fn periodic_dispersion_curvature_matches_analytical_image_gradients() {
    use nalgebra::Matrix3;
    use ndarray::{array, Array2, Array3};
    use tb::container::ContainerCache;
    use tb::disp::d4::{D4Dispersion, RealspaceCutoff};
    use tb::electronic::ElectronicState;

    let structure = Structure::new(
        vec![Element::Carbon, Element::Oxygen],
        vec![[0.1, 0.2, 0.3].into(), [2.15, 0.43, 0.69].into()],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(5.2, 0.1, 0.2, 0.0, 5.7, 0.3, 0.0, 0.0, 6.1)),
        PeriodicBoundary::Bulk,
    );
    let cutoff = RealspaceCutoff {
        cn: 8.2,
        disp2: 7.5,
        disp3: 6.3,
    };
    let dispersion = D4Dispersion::from_gxtb(&structure)
        .with_cutoff(cutoff)
        .unwrap()
        .with_cutoff_widths([1.5, 1.3])
        .unwrap();
    let calculation = Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 2.5)
        .unwrap()
        .prepare(structure.clone())
        .unwrap();
    let mut state = ElectronicState::new(calculation.basis(), &structure).unwrap();
    let charges = array![0.25, -0.25];
    state.qat[0].assign(&charges);
    let mut dq = Array2::zeros((2, 6));
    for (x, value) in [0.03, -0.08, 0.17].into_iter().enumerate() {
        dq[[0, x]] = value;
        dq[[0, x + 3]] = -value;
        dq[[1, x]] = -value;
        dq[[1, x + 3]] = value;
    }
    let ddq = Array3::zeros((2, 6, 6));
    let [pair, atm] = dispersion
        .rev_nuclear_curvature(&structure, &charges, &dq, &ddq)
        .unwrap();
    let mut cache = ContainerCache::new();
    let (atm_energy, atm_gradient, _) = dispersion.non_scf_full(&structure, &mut cache).unwrap();
    let pair_energy = dispersion
        .scf_energy(&structure, &mut cache, &state)
        .unwrap();
    let pair_potential = dispersion
        .scf_potential(&structure, &mut cache, &state)
        .unwrap();
    let (pair_gradient, _) = dispersion
        .scf_gradient_sigma(&structure, &mut cache, &state)
        .unwrap();
    assert!(pair_energy.abs() > 1e-6 && atm_energy.abs() > 1e-9);
    assert!((pair.0 - pair_energy).abs() < 1e-13);
    assert!((atm.0 - atm_energy).abs() < 1e-13);
    for x in 0..6 {
        let expected = pair_gradient[[x / 3, x % 3]] + pair_potential.dot(&dq.column(x));
        assert!((pair.1[x] - expected).abs() < 1e-13);
        assert!((atm.1[x] - atm_gradient[[x / 3, x % 3]]).abs() < 1e-13);
    }
    for (_, _, hessian) in [pair, atm] {
        assert!(hessian.iter().any(|x| x.abs() > 1e-9));
        for x in 0..6 {
            for a in 0..3 {
                assert!((hessian[[x, a]] + hessian[[x, 3 + a]]).abs() < 1e-13);
            }
            for y in 0..x {
                assert!((hessian[[x, y]] - hessian[[y, x]]).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn periodic_shell_curvature_matches_explicit_gradient() {
    use nalgebra::Matrix3;
    use ndarray::{array, Array2, Array3};
    use tb::electronic::ElectronicState;
    use tb::xtb::gxtb::charge::Expansion;

    let structure = water().with_lattice(
        Lattice::new(Matrix3::new(7.4, 0.2, 0.3, 0.0, 8.1, 0.4, 0.0, 0.0, 8.8)),
        PeriodicBoundary::Bulk,
    );
    let calculation = Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 3.0)
        .unwrap()
        .prepare(structure.clone())
        .unwrap();
    let basis = calculation.basis();
    let mut state = ElectronicState::new(basis, &structure).unwrap();
    for (s, charge) in state.qsh[0].iter_mut().enumerate() {
        *charge = (s as f64 - (basis.nsh - 1) as f64 * 0.5) * 0.1;
        state.qat[0][basis.sh2at[s]] += *charge;
    }
    // Use a CN tangent that couples two centers at this geometry.
    let cn = [1.5, 0.8, 0.7];
    let cn_first = Array2::from_shape_fn((3, 9), |(i, x)| match x {
        0 => 0.05 * cn[i],
        3 => -0.05 * cn[i],
        _ => 0.0,
    });
    let cn_gradient = Array3::from_shape_fn((3, 3, 3), |(a, i, j)| cn_first[[j, 3 * i + a]]);
    let cn_second = Array3::zeros((3, 9, 9));
    let translations = array![[0.0, 0.0, 0.0], [7.4, 0.0, 0.0], [-7.4, 0.0, 0.0]];
    let mut runtime =
        Expansion::from_gxtb_tables_with_translations(&structure, basis, &cn, translations.view())
            .unwrap();
    let energy = runtime.energy(basis, &state).unwrap();
    let gradient = runtime
        .fixed_charge_explicit_gradient(
            &structure,
            basis,
            &cn,
            cn_gradient.view(),
            state.qat[0].view(),
            state.qsh[0].view(),
        )
        .unwrap();
    let mut q_tangent = state.qsh[0].mapv(|q| -0.8 * q);
    let mut atom_tangent = state.qat[0].mapv(|q| -0.8 * q);
    // Keep the electron count fixed and exercise distinct shell tangents.
    q_tangent[0] += 0.04;
    q_tangent[basis.nsh - 1] -= 0.04;
    atom_tangent[basis.sh2at[0]] += 0.04;
    atom_tangent[basis.sh2at[basis.nsh - 1]] -= 0.04;
    let mixed = runtime
        .fixed_charge_explicit_gradient_response(
            &structure,
            basis,
            &cn,
            cn_gradient.view(),
            state.qat[0].view(),
            state.qsh[0].view(),
            atom_tangent.view(),
            q_tangent.view(),
        )
        .unwrap();
    let direction = array![1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let evaluate = |factor: f64| {
        let charge_first = Array2::from_shape_fn((basis.nsh, 9), |(s, x)| {
            factor * q_tangent[s] * direction[x]
        });
        let charge_second = Array3::zeros((basis.nsh, 9, 9));
        let quadratic = runtime
            .second_order_cache()
            .cartesian_curvature(
                runtime.second_order(),
                &structure,
                basis,
                &cn,
                cn_first.view(),
                cn_second.view(),
                state.qsh[0].view(),
                charge_first.view(),
                charge_second.view(),
                runtime.first_order().reference_shell_charge().view(),
            )
            .unwrap();
        let cubic = runtime
            .third_order()
            .cartesian_curvature(
                runtime.second_order(),
                &structure,
                basis,
                translations.view(),
                &cn,
                cn_first.view(),
                cn_second.view(),
                state.qsh[0].view(),
                charge_first.view(),
                charge_second.view(),
            )
            .unwrap();
        [quadratic, cubic]
    };
    let fixed = evaluate(0.0);
    let forward = evaluate(1.0);
    let reverse = evaluate(-1.0);
    let references = [
        (
            energy.first_order_offsite + energy.second_order,
            &gradient.first_order_offsite + &gradient.second_order,
            &mixed.first_order_offsite + &mixed.second_order,
        ),
        (energy.third_order, gradient.third_order, mixed.third_order),
    ];
    for ((fixed, (forward, reverse)), (reference, explicit, cross)) in fixed
        .into_iter()
        .zip(forward.into_iter().zip(reverse))
        .zip(references)
    {
        assert!(fixed.energy.abs() > 1.0e-7);
        assert!((fixed.energy - reference).abs() < 1.0e-13);
        assert!(fixed.hessian.iter().any(|v| v.abs() > 1.0e-8));
        assert!(cross.iter().any(|v| v.abs() > 1.0e-8));
        for x in 0..9 {
            assert!((fixed.gradient[x] - explicit[[x / 3, x % 3]]).abs() < 1.0e-12);
            for a in 0..3 {
                let translation: f64 = (0..3).map(|j| fixed.hessian[[x, 3 * j + a]]).sum();
                assert!(translation.abs() < 1.0e-13);
            }
            for y in 0..9 {
                let expected =
                    direction[x] * cross[[y / 3, y % 3]] + direction[y] * cross[[x / 3, x % 3]];
                assert!(
                    ((forward.hessian[[x, y]] - reverse.hessian[[x, y]]) * 0.5 - expected).abs()
                        < 1.0e-12
                );
                assert!((fixed.hessian[[x, y]] - fixed.hessian[[y, x]]).abs() < 1.0e-13);
            }
        }
    }
}

fn molecular_overlap_curvature_obeys_rigid_motion() {
    use ndarray::Array2;
    use tb::multicharge::eeqbc2025::{Eeqbc2025Model, Eeqbc2025Parameters, Eeqbc2025SolveInput};
    use tb::xtb::qvszp::{cartesian_metric_response, molecular_descriptor_response};
    let molecule = water();
    let n = molecule.natoms;
    let calculation = Gxtb::default().prepare(molecule.clone()).unwrap();
    let basis = calculation.basis();
    let positions = Array2::from_shape_fn((n, 3), |(i, a)| molecule.positions[i][a]);
    let charges = Eeqbc2025Model::from_structure(&molecule)
        .unwrap()
        .molecular_charge_response(
            Eeqbc2025SolveInput {
                positions: positions.view(),
                translations: Array2::zeros((1, 3)).view(),
                external_potential: None,
                total_charge: 0.,
            },
            &Eeqbc2025Parameters::gxtb_2025(),
        )
        .unwrap();
    let [descriptor, _] = molecular_descriptor_response(&molecule, &charges).unwrap();
    // An AO weight restricted to s shells is invariant under physical rotation.
    let weights = Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
        if basis.nao_sh[basis.ao2sh[i]] == 1 && basis.nao_sh[basis.ao2sh[j]] == 1 {
            (1 + i + j) as f64 / 11.
        } else {
            0.
        }
    });
    let response =
        cartesian_metric_response(&molecule, basis, &descriptor, false, &weights).unwrap();
    let p = Array2::zeros(weights.dim());
    let mut op = calculation
        .fock_response(&p, &ScfOptions::default())
        .unwrap();
    let reference = op
        .explicit_nuclear_derivative_contraction(&p, &weights)
        .unwrap()
        .gradient;
    let h = &response.weighted_second;
    assert!(h.iter().any(|x| x.abs() > 1e-3));
    for x in 0..3 * n {
        assert!(((&response.first[x] * &weights).sum() - reference[[x / 3, x % 3]]).abs() < 1e-11);
        let gradient = nalgebra::Vector3::from_fn(|a, _| reference[[x / 3, a]]);
        for a in 0..3 {
            let mut omega = nalgebra::Vector3::zeros();
            omega[a] = 1.;
            let mut rotation = 0.;
            let mut translation = 0.;
            for (b, r) in molecule.positions.iter().enumerate() {
                let v = omega.cross(&r.coords);
                translation += h[[x, 3 * b + a]];
                for k in 0..3 {
                    rotation += h[[x, 3 * b + k]] * v[k];
                }
            }
            assert!(translation.abs() < 1e-11);
            assert!((rotation - omega.cross(&gradient)[x % 3]).abs() < 1e-11);
        }
    }
}

fn periodic_overlap_curvature_matches_the_analytical_metric_gradient() {
    use mctc::lattice::lattice_array;
    use nalgebra::Matrix3;
    use ndarray::Array2;
    use tb::integral::multipole::{image_multipole_basis_response, image_multipole_response};
    use tb::multicharge::eeqbc2025::{Eeqbc2025Model, Eeqbc2025PeriodicSolveInput};
    use tb::xtb::gxtb::Model;
    use tb::xtb::qvszp::{cartesian_metric_response, descriptor_response, gxtb_qvszp_basis_table};

    let structure = water()
        .with_lattice(
            Lattice::new(Matrix3::new(7.4, 0.2, 0.3, 0.0, 8.1, 0.4, 0.0, 0.0, 8.8)),
            PeriodicBoundary::Bulk,
        )
        .central_cell_canonicalized()
        .unwrap();
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_periodic_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let lattice = lattice_array(structure.lattice.as_ref().unwrap());
    let charge = Eeqbc2025Model::from_structure(&structure)
        .unwrap()
        .periodic_cartesian_charge_response(
            Eeqbc2025PeriodicSolveInput {
                positions: prepared.state.positions(),
                lattice: lattice.view(),
                periodic: [true; 3],
                external_potential: None,
                total_charge: 0.0,
            },
            model.eeqbc2025_parameters(),
        )
        .unwrap();
    let [normal, h0] =
        descriptor_response(&structure, prepared.state.translations(), &charge).unwrap();
    for (descriptor, expected) in [
        (&normal, prepared.state.qvszp_effective_charges()),
        (&h0, prepared.state.h0_qvszp_effective_charges()),
    ] {
        assert!(descriptor
            .effective
            .iter()
            .zip(expected)
            .all(|(&actual, &reference)| (actual - reference).abs() < 1.0e-13));
    }
    let basis = &prepared.acp_basis;
    let nao = basis.nao;
    let weights = Array2::from_shape_fn((nao, nao), |(i, j)| (1 + i + j) as f64 / 11.0);
    let response = cartesian_metric_response(&structure, basis, &normal, false, &weights).unwrap();
    let weight = |_, i, j| {
        let mut shell_pair = [0.0; 10];
        shell_pair[0] = weights[[i, j]];
        shell_pair
    };
    let (explicit, _) = image_multipole_response(basis, &structure, weight).unwrap();
    let table = gxtb_qvszp_basis_table();
    let derivatives: Vec<Vec<_>> = structure
        .elements
        .iter()
        .enumerate()
        .map(|(i, element)| {
            table
                .gxtb_element_shell_descriptors(element.atomic_number() as usize)
                .unwrap()
                .iter()
                .map(|shell| {
                    shell
                        .normalized_charge_response(normal.effective[i])
                        .unwrap()[1]
                        .clone()
                })
                .collect()
        })
        .collect();
    let coefficient_adjoint =
        image_multipole_basis_response(basis, &structure, &derivatives, weight).unwrap();
    let charge_chain = coefficient_adjoint.dot(&normal.first);
    assert!(charge_chain.iter().any(|x| x.abs() > 1.0e-3));
    let hessian = &response.weighted_second;
    assert!(hessian.iter().any(|x| x.abs() > 1.0e-3));
    for x in 0..9 {
        let error =
            (&response.first[x] * &weights).sum() - explicit[[x / 3, x % 3]] - charge_chain[x];
        assert!(
            error.abs() < 1.0e-13,
            "overlap gradient {x} error {error:e}"
        );
        for a in 0..3 {
            let translation: f64 = (0..3).map(|j| hessian[[x, 3 * j + a]]).sum();
            assert!(translation.abs() < 1.0e-11);
        }
        for y in 0..x {
            assert!((hessian[[x, y]] - hessian[[y, x]]).abs() < 1.0e-11);
        }
    }
}

fn unsupported_hessian_names_the_method() {
    let cell = Lattice::new(nalgebra::Matrix3::identity() * 12.);
    let options = ScfOptions::default();
    let field = ScfOptions {
        external_electric_field: Some([0.001, 0.0, 0.0]),
        ..ScfOptions::default()
    };
    for (model, structure, options) in [
        (XtbModel::gfn2(), water(), &options),
        (
            XtbModel::Gxtb(
                Gxtb::default()
                    .with_gamma_exchange_truncation(2., 3.)
                    .unwrap(),
            ),
            water().with_lattice(cell, PeriodicBoundary::Bulk),
            &field,
        ),
    ] {
        let mut calculation = model.prepare(structure).unwrap();
        assert!(calculation.nuclear_hessian(options).is_err());
    }
}

fn public_hessian_dispatch_supports_molecules_and_bulk_gamma() {
    let cell = Lattice::new(nalgebra::Matrix3::identity() * 16.0);
    let method = Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 3.0)
        .unwrap();
    let options = ScfOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        ..ScfOptions::default()
    };
    for (method, structure) in [
        (Gxtb::default(), water()),
        (method, water().with_lattice(cell, PeriodicBoundary::Bulk)),
    ] {
        let dof = 3 * structure.natoms;
        let mut calculation = XtbModel::Gxtb(method).prepare(structure).unwrap();
        let hessian = calculation.nuclear_hessian(&options).unwrap();
        assert_eq!(hessian.dim(), (dof, dof));
        assert!(hessian.diag().iter().any(|h| h.abs() > 1e-4));
        for row in 0..dof {
            for axis in 0..3 {
                let translation: f64 = (axis..dof).step_by(3).map(|col| hessian[[row, col]]).sum();
                assert!(translation.abs() < 1e-8);
            }
        }
    }
}

#[test]
fn nuclear_response_obeys_rigid_motion_identities() {
    // f shells (UO2Cl2), an unrestricted cation, and thermal occupations.
    let uo2cl2 = include_bytes!("fixtures/gxtb/uo2cl2_shell_class_panel/uo2cl2.xyz");
    let mut cation = water();
    cation.total_charge = 1.;
    cation.num_unpaired = 1;
    for (name, molecule, kt) in [
        ("UO2Cl2", read_xyz(&uo2cl2[..], CoordinateUnit::Angstrom).unwrap(), 0.0),
        ("water cation", cation, 0.0),
        ("thermal water", water(), 0.15),
    ] {
        check_nuclear_response(name, molecule, kt);
    }
}

#[test]
fn thermal_dipole_adjoint_matches_nuclear_perturbations() {
    for (charge, unpaired) in [(0.0, 0), (1.0, 1)] {
        let mut atoms = water();
        atoms.total_charge = charge;
        atoms.num_unpaired = unpaired;
        let method = if unpaired == 0 {
            Gxtb::default()
        } else {
            Gxtb::default().with_spin_polarization()
        };
        let options = ScfOptions {
            energy_tolerance: 1e-12,
            density_tolerance: 1e-10,
            electronic_temperature: ElectronicTemperature::Explicit(0.15),
            ..Default::default()
        };
        let mut calculation = method.prepare(atoms).unwrap();
        let (energy, dipole) = calculation.nuclear_dipole_derivatives(&options).unwrap();
        let state = calculation.state().unwrap().unwrap();
        assert!(state.focc[0].iter().any(|&f| f > 1e-3 && f < 1.0 - 1e-3));
        let response = calculation.nuclear_orbital_response(&options).unwrap();
        assert!((energy.total - response.reference_energy.total).abs() < 1e-10);
        let residual = (&dipole - &response.dipole_derivatives)
            .iter()
            .fold(0.0_f64, |max, v| max.max(v.abs()));
        assert!(
            residual < 1e-8,
            "charge {charge}, dipole residual {residual}"
        );
    }
}

#[test]
fn optimized_molecules_have_raw_rigid_modes_and_analytical_ir() {
    use nalgebra::{DMatrix, SymmetricEigen};
    use tb::xtb::optimization::OptimizationSettings;

    let hydrogen = Structure::new(
        vec![Element::H; 2],
        vec![[0.0; 3].into(), [1.4, 0.0, 0.0].into()],
    )
    .unwrap();
    let mut cation = water();
    cation.total_charge = 1.0;
    cation.num_unpaired = 1;
    let benzene = Structure::new(
        [vec![Element::C; 6], vec![Element::H; 6]].concat(),
        [2.64, 4.69]
            .into_iter()
            .flat_map(|radius| {
                (0..6).map(move |i| {
                    let angle = std::f64::consts::FRAC_PI_3 * i as f64;
                    [radius * angle.cos(), radius * angle.sin(), 0.0].into()
                })
            })
            .collect(),
    )
    .unwrap();
    let settings = OptimizationSettings {
        optimize_cell: false,
        force_rms_tolerance: 2.0e-8,
        force_max_tolerance: 2.0e-8,
        accuracy: ScfOptions {
            electronic_temperature: ElectronicTemperature::Explicit(0.0),
            energy_tolerance: 1.0e-13,
            density_tolerance: 1.0e-11,
            ..Default::default()
        },
        ..Default::default()
    };
    for (name, structure, rigid_modes, spin_channels, infrared_modes) in [
        ("hydrogen", hydrogen, 5, 1, 0),
        ("water cation", cation, 6, 2, 3),
        ("benzene", benzene, 6, 1, 7),
    ] {
        let method = if spin_channels == 2 {
            Gxtb::default().with_spin_polarization()
        } else {
            Gxtb::default()
        };
        let mut calculation = method.prepare(structure).unwrap();
        let optimized = calculation.optimize(&settings).unwrap();
        assert!(optimized.converged, "{name}: {:?}", optimized.metrics);
        let response = calculation
            .nuclear_orbital_response(&settings.accuracy)
            .unwrap();
        assert_eq!(
            calculation.state().unwrap().unwrap().density.len(),
            spin_channels
        );
        let mut hessian = response.metric + response.relaxation;
        for term in response.fixed_density_terms.values() {
            hessian += &term.hessian;
        }
        let masses = &optimized.structure.elements;
        let inverse_mass = |i: usize| masses[i / 3].mass().sqrt().recip();
        let d = hessian.nrows();
        let eigen = SymmetricEigen::new(DMatrix::from_fn(d, d, |i, j| {
            hessian[[i, j]] * inverse_mass(i) * inverse_mass(j)
        }));
        let mut rigid = 0;
        let mut infrared = 0;
        for (mode, &lambda) in eigen.eigenvalues.iter().enumerate() {
            if 5140.486 * lambda.abs().sqrt() < 1.0 {
                rigid += 1;
                continue;
            }
            assert!(lambda > 0.0, "{name}: mode {mode} has eigenvalue {lambda:e}");
            let intensity: f64 = (0..3)
                .map(|a| {
                    (0..d)
                        .map(|i| {
                            eigen.eigenvectors[(i, mode)]
                                * inverse_mass(i)
                                * response.dipole_derivatives[[i, a]]
                        })
                        .sum::<f64>()
                        .powi(2)
                })
                .sum();
            if intensity > 1.0e-5 {
                infrared += 1;
            } else {
                assert!(intensity < 1.0e-10, "{name}: mode {mode} has intensity {intensity:e}");
            }
        }
        assert_eq!(rigid, rigid_modes, "{name}");
        assert_eq!(infrared, infrared_modes, "{name}");
    }
}

#[test]
fn gamma_nuclear_hessian_preserves_raw_acoustic_modes() {
    check_gamma_nuclear_hessian(water(), 1);
    let mut cation = water();
    cation.total_charge = 1.0;
    cation.num_unpaired = 1;
    check_gamma_nuclear_hessian(cation, 2);
}

fn check_gamma_nuclear_hessian(structure: Structure, nspin: usize) {
    use nalgebra::{DMatrix, Matrix3, SymmetricEigen};

    let structure = structure.with_lattice(
        Lattice::new(Matrix3::new(15.0, 0.4, 0.6, 0.0, 16.8, 0.3, 0.0, 0.0, 18.0)),
        PeriodicBoundary::Bulk,
    );
    let options = ScfOptions {
        electronic_temperature: ElectronicTemperature::Explicit(0.15),
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-10,
        ..Default::default()
    };
    let radii = Gxtb::default()
        .with_gamma_exchange_truncation(3.0, 6.0)
        .unwrap();
    let method = if nspin == 2 {
        radii.with_spin_polarization()
    } else {
        radii
    };
    let mut calculation = method.prepare(structure.clone()).unwrap();
    let response = calculation.nuclear_orbital_response(&options).unwrap();
    let state = calculation.state().unwrap().unwrap();
    assert_eq!(state.density.len(), nspin);
    assert!(state.focc[0]
        .iter()
        .any(|&f| f > 1.0e-3 && f < 1.0 - 1.0e-3));
    assert!(response.dipole_derivatives.is_empty());
    assert!(response.residual_max < 1.0e-11);
    let ledger = calculation
        .evaluate_cpu_density(
            &state.density,
            &options,
            tb::xtb::gxtb::CpuDensityRequest::Energy,
        )
        .unwrap();
    let mut hessian = response.metric + response.relaxation;
    for (label, term) in response.fixed_density_terms {
        assert!(
            (term.energy - ledger.energy_terms[label]).abs() < 1.0e-10,
            "{label}"
        );
        hessian += &term.hessian;
    }
    let norm = |m: ndarray::ArrayView2<'_, f64>| m.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(norm((&hessian - &hessian.t()).view()) / norm(hessian.view()) < 1.0e-10);
    let d = 3 * structure.natoms;
    for row in hessian.rows() {
        for axis in 0..3 {
            let translation = (axis..d).step_by(3).map(|i| row[i]).sum::<f64>();
            assert!(translation.abs() < 1.0e-8);
        }
    }
    let mass_weighted = DMatrix::from_fn(d, d, |i, j| {
        hessian[[i, j]]
            / (structure.elements[i / 3].mass() * structure.elements[j / 3].mass()).sqrt()
    });
    // Hartree/Bohr²/amu to wavenumbers after the square root.
    let cm_per_au = 5140.486;
    let frequencies = SymmetricEigen::new(mass_weighted)
        .eigenvalues
        .map(|lambda| cm_per_au * lambda.abs().sqrt());
    assert_eq!(frequencies.iter().filter(|&&v| v < 1.0).count(), 3);
    assert!(frequencies.iter().any(|&v| v > 1000.0));
}

fn gamma_nuclear_response_rejects_fragment_eeqbc() {
    use nalgebra::Matrix3;
    use tb::multicharge::EeqbcFragmentSpec;

    let structure = water().with_lattice(
        Lattice::new(Matrix3::identity() * 16.0),
        PeriodicBoundary::Bulk,
    );
    let fragment = EeqbcFragmentSpec::single(structure.natoms, 0.0).unwrap();
    let mut calculation = Gxtb::default()
        .with_gamma_exchange_truncation(3.0, 6.0)
        .unwrap()
        .with_eeqbc_fragment(fragment)
        .prepare(structure)
        .unwrap();
    assert!(calculation
        .nuclear_orbital_response(&ScfOptions::default())
        .is_err());
}

#[test]
fn gamma_supercell_hessian_has_reciprocal_image_blocks() {
    use nalgebra::{DMatrix, Matrix3, Point3, SymmetricEigen, Vector3};
    use ndarray::s;

    let half_cell = Vector3::new(9.3, 0.0, 0.0);
    let positions = [Point3::new(0.0, 0.0, 0.0), Point3::new(1.55, 0.24, 0.16)];
    let structure = Structure::new(
        vec![Element::Hydrogen; 4],
        positions
            .into_iter()
            .chain(positions.map(|r| r + half_cell))
            .collect(),
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(18.6, 0.4, 0.6, 0.0, 13.1, 0.3, 0.0, 0.0, 14.4)),
        PeriodicBoundary::Bulk,
    );
    let options = ScfOptions {
        electronic_temperature: ElectronicTemperature::Explicit(0.01),
        energy_tolerance: 1.0e-12,
        density_tolerance: 1.0e-10,
        ..Default::default()
    };
    let mut calculation = Gxtb::default()
        .with_gamma_exchange_truncation(3.0, 6.0)
        .unwrap()
        .prepare(structure)
        .unwrap();
    let response = calculation.nuclear_orbital_response(&options).unwrap();
    let mut hessian = response.metric + response.relaxation;
    for term in response.fixed_density_terms.values() {
        hessian += &term.hessian;
    }
    assert!((&hessian - &hessian.t()).iter().all(|v| v.abs() < 1.0e-9));
    for row in hessian.rows() {
        for axis in 0..3 {
            let net = (axis..12).step_by(3).map(|i| row[i]).sum::<f64>();
            assert!(net.abs() < 1.0e-8);
        }
    }
    let onsite = hessian.slice(s![..6, ..6]);
    let image = hessian.slice(s![..6, 6..]);
    assert!(image.iter().any(|v| v.abs() > 1.0e-5));
    assert!((&onsite - &hessian.slice(s![6.., 6..]))
        .iter()
        .all(|v| v.abs() < 1.0e-9));
    assert!((&image - &hessian.slice(s![6.., ..6]))
        .iter()
        .all(|v| v.abs() < 1.0e-9));
    assert!((&image - &image.t()).iter().all(|v| v.abs() < 1.0e-9));

    // The two phases of a doubled cell are +1 at Gamma and -1 at the edge.
    let mass = Element::Hydrogen.mass();
    let spectrum = |matrix: DMatrix<f64>| {
        let mut modes = SymmetricEigen::new(matrix).eigenvalues.as_slice().to_vec();
        modes.sort_by(f64::total_cmp);
        modes
    };
    let gamma = spectrum(DMatrix::from_fn(6, 6, |i, j| {
        (onsite[[i, j]] + image[[i, j]]) / mass
    }));
    let edge = spectrum(DMatrix::from_fn(6, 6, |i, j| {
        (onsite[[i, j]] - image[[i, j]]) / mass
    }));
    assert_eq!(
        gamma
            .iter()
            .filter(|v| 5140.486 * v.abs().sqrt() < 1.0)
            .count(),
        3
    );
    assert!((gamma[0] - edge[0]).abs() > 1.0e-5);
    let mut folded = [gamma, edge].concat();
    folded.sort_by(f64::total_cmp);
    let full = spectrum(DMatrix::from_fn(12, 12, |i, j| hessian[[i, j]] / mass));
    for (a, b) in folded.into_iter().zip(full) {
        assert!((a - b).abs() < 1.0e-9);
    }
}

fn check_nuclear_response(name: &str, molecule: Structure, kt: f64) {
    let charge = molecule.total_charge;
    let positions = molecule.positions.clone();
    let nat = positions.len();
    let unrestricted = molecule.num_unpaired != 0;
    let method = if !unrestricted {
        Gxtb::default()
    } else {
        Gxtb::default().with_spin_polarization()
    };
    let mut calculation = method.prepare(molecule).unwrap();
    let options = ScfOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        electronic_temperature: ElectronicTemperature::Explicit(kt),
        ..Default::default()
    };
    let gradient = calculation.gradient(&options).unwrap();
    assert!(
        gradient.energy.convergence.converged,
        "{name} SCF convergence"
    );
    let state = calculation.state().unwrap().unwrap();
    assert_eq!(state.density.len(), if unrestricted { 2 } else { 1 });
    let adjoint_dipole = if kt == 0.0 {
        Some(calculation.analytical_dipole_derivatives(&options).unwrap())
    } else {
        assert_eq!(state.kt, kt);
        assert!(
            state.focc[0].iter().any(|&f| f > 1.0e-3 && f < 1.0 - 1.0e-3),
            "thermal occupations {:?}",
            state.focc[0]
        );
        None
    };
    let nuclear = calculation.nuclear_orbital_response(&options).unwrap();
    let state = calculation.state().unwrap().unwrap();
    let ledger = calculation
        .evaluate_cpu_density(
            &state.density,
            &options,
            tb::xtb::gxtb::CpuDensityRequest::Energy,
        )
        .unwrap();
    let mut hessian = &nuclear.metric + &nuclear.relaxation;
    for (label, term) in &nuclear.fixed_density_terms {
        hessian += &term.hessian;
        assert!(
            (term.energy - ledger.energy_terms[label]).abs() < 1e-10,
            "{name} {label} analytical energy {} ledger {}",
            term.energy,
            ledger.energy_terms[label]
        );
        for x in 0..3 * nat {
            for a in 0..3 {
                let t: f64 = (0..nat).map(|i| term.hessian[[x, 3 * i + a]]).sum();
                assert!(t.abs() < 1e-10, "{name} {label} translational residual {t}");
            }
        }
    }
    let norm = |a: ndarray::ArrayView2<'_, f64>| a.iter().map(|v| v * v).sum::<f64>().sqrt();
    let asymmetry = norm((&hessian - &hessian.t()).view()) / norm(hessian.view());
    assert!(asymmetry < 1e-10, "{name} Hessian asymmetry {asymmetry}");
    for i in 0..3 * nat {
        for a in 0..3 {
            let sum: f64 = (0..nat).map(|j| hessian[[i, 3 * j + a]]).sum();
            assert!(sum.abs() < 1e-8, "{name} Hessian translation {sum}");
        }
    }
    // The analytical gradient rotates as a vector field. Its derivative along
    // an infinitesimal rigid rotation is H times the rotation direction.
    use nalgebra::Vector3;
    use ndarray::Array1;
    for axis in [Vector3::x(), Vector3::y(), Vector3::z()] {
        let direction =
            Array1::from_shape_fn(3 * nat, |i| axis.cross(&positions[i / 3].coords)[i % 3]);
        let rotated = hessian.dot(&direction);
        for i in 0..nat {
            let gradient = Vector3::from_fn(|a, _| gradient.gradient[[i, a]]);
            let expected = axis.cross(&gradient);
            for a in 0..3 {
                let error = rotated[3 * i + a] - expected[a];
                assert!(error.abs() < 1e-8, "{name} Hessian rotation error {error}");
            }
        }
    }
    if let Some(derivatives) = adjoint_dipole {
        let dipole_error = (&derivatives - &nuclear.dipole_derivatives)
            .iter()
            .fold(0.0_f64, |max, value| max.max(value.abs()));
        assert!(
            dipole_error < 1e-7,
            "{name} nuclear–adjoint dipole error {dipole_error:.3e}"
        );
    }
    let mut acoustic = 0.0_f64;
    let mut symmetry = 0.0_f64;
    for row in 0..3 * nat {
        for axis in 0..3 {
            let sum: f64 = (0..nat)
                .map(|b| nuclear.relaxation[[row, 3 * b + axis]])
                .sum();
            acoustic = acoustic.max(sum.abs());
        }
        for col in 0..row {
            symmetry = symmetry
                .max((nuclear.relaxation[[row, col]] - nuclear.relaxation[[col, row]]).abs());
        }
    }
    assert!(
        nuclear.residual_max < 1e-11,
        "{name} CP-SCF residual {:.3e}",
        nuclear.residual_max
    );
    assert!(nuclear.relaxation.diag().iter().any(|&h| h < -1e-6));
    assert!(
        acoustic < 1e-8,
        "{name} relaxation translation residual {acoustic:.3e}"
    );
    assert!(
        symmetry < 1e-8,
        "{name} relaxation asymmetry {symmetry:.3e}"
    );
    let mut metric_translation = 0.0_f64;
    let mut metric_symmetry = 0.0_f64;
    for x in 0..3 * nat {
        for a in 0..3 {
            let sum: f64 = (0..nat).map(|i| nuclear.metric[[x, 3 * i + a]]).sum();
            metric_translation = metric_translation.max(sum.abs());
        }
        for y in 0..x {
            metric_symmetry =
                metric_symmetry.max((nuclear.metric[[x, y]] - nuclear.metric[[y, x]]).abs());
        }
    }
    assert!(nuclear.metric.iter().any(|v| v.abs() > 1e-4));
    assert!(
        metric_translation < 1e-8,
        "{name} metric translation residual {metric_translation:.3e}"
    );
    assert!(
        metric_symmetry < 1e-8,
        "{name} metric asymmetry {metric_symmetry:.3e}"
    );
    let derivatives = &nuclear.dipole_derivatives;
    assert_eq!(derivatives.dim(), (3 * nat, 3));
    assert!(derivatives.iter().all(|entry| entry.is_finite()));
    assert!(derivatives.iter().any(|entry| entry.abs() > 0.05));
    let mut residual = 0.0_f64;
    for axis in 0..3 {
        for beta in 0..3 {
            let total: f64 = (0..nat)
                .map(|atom| nuclear.dipole_derivatives[[3 * atom + axis, beta]])
                .sum();
            let expected = if axis == beta { charge } else { 0. };
            residual = residual.max((total - expected).abs());
        }
    }
    let mu = nalgebra::Vector3::from(calculation.dipole_moment(&options).unwrap());
    let mut rotation = 0.0_f64;
    for axis in 0..3 {
        let mut omega = nalgebra::Vector3::zeros();
        omega[axis] = 1.;
        let expected = omega.cross(&mu);
        let mut actual = nalgebra::Vector3::<f64>::zeros();
        for (atom, position) in positions.iter().enumerate() {
            let velocity = omega.cross(&position.coords);
            for dir in 0..3 {
                for beta in 0..3 {
                    actual[beta] +=
                        nuclear.dipole_derivatives[[3 * atom + dir, beta]] * velocity[dir];
                }
            }
        }
        rotation = rotation.max((actual - expected).amax());
    }
    assert!(
        residual < 1e-9,
        "{name} dipole translation residual {residual:.3e}"
    );
    assert!(
        rotation < 1e-7,
        "{name} dipole rotation residual {rotation:.3e}"
    );
}

#[test]
fn eeqbc_charge_curvature_molecular_and_periodic() {
    eeqbc_charge_curvature();
    periodic_eeqbc_curvature_conserves_charge_and_translation();
}

#[test]
fn d4_curvature_matches_analytical_gradients_molecular_and_periodic() {
    screened_atm_curvature_obeys_analytical_gradient_identities();
    screened_pair_curvature_uses_the_fixed_density_charge_response();
    periodic_dispersion_curvature_matches_analytical_image_gradients();
}

#[test]
fn overlap_metric_curvature_molecular_and_periodic() {
    molecular_overlap_curvature_obeys_rigid_motion();
    periodic_overlap_curvature_matches_the_analytical_metric_gradient();
}

#[test]
fn public_hessian_dispatch_supports_gxtb_and_rejects_unsupported_cases() {
    public_hessian_dispatch_supports_molecules_and_bulk_gamma();
    unsupported_hessian_names_the_method();
    gamma_nuclear_response_rejects_fragment_eeqbc();
}

#[test]
fn raman_polarizability_derivative_matches_finite_difference() {
    // Both analytic Raman routes, which run the generated field-pair kernels in
    // tb-gxtb-scalar, against a central difference of the analytic polarizability.
    let options = ScfOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..Default::default()
    };
    let alpha = |structure: Structure| {
        Gxtb::default().prepare(structure).unwrap().polarizability(&options).unwrap().tensor_au
    };
    let mut calculation = Gxtb::default().prepare(water()).unwrap();
    let amplitudes = calculation
        .molecular_vibration_response(&options)
        .unwrap()
        .polarizability_derivatives
        .unwrap();
    let (_, _, adjoints) = calculation.retained_molecular_raman_response(&options).unwrap();
    let step = 1e-3;
    let mut reference = ndarray::Array3::<f64>::zeros((9, 3, 3));
    for coordinate in 0..9 {
        let displaced = |sign: f64| {
            let mut structure = water();
            structure.positions[coordinate / 3][coordinate % 3] += sign * step;
            alpha(structure)
        };
        let (plus, minus) = (displaced(1.0), displaced(-1.0));
        for a in 0..3 {
            for b in 0..3 {
                reference[[coordinate, a, b]] = (plus[a][b] - minus[a][b]) / (2.0 * step);
            }
        }
    }
    let scale = reference.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (route, analytic) in [("vibration response", &amplitudes), ("Raman response", &adjoints)] {
        let error = (analytic - &reference).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        // The finite difference is good to about 3e-7 of the scale; the smallest kernel
        // contribution (repulsion) is about 4e-5 of it.
        assert!(error < 3e-6 * scale, "{route}: max error {error:e} vs scale {scale:e}");
    }
}

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
#[test]
#[ignore = "requires a native WebGPU adapter"]
fn resident_molecular_hessian_and_sph() {
    use tb::xtb::gxtb::scf::ExecutionPolicy;
    let options = ScfOptions {
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..Default::default()
    };
    // Planar water tests the reduced symmetry path and the near-zero
    // coordinate handling in GPU relaxation. Distorted NH3 exercises BᵀU.
    let planar = Structure::new(
        vec![Element::O, Element::H, Element::H],
        vec![
            [0., 0., 0.].into(),
            [2.04, 0., 0.].into(),
            [-0.45, 1.76, 0.].into(),
        ],
    )
    .unwrap();
    let asymmetric = Structure::new(
        vec![Element::N, Element::H, Element::H, Element::H],
        vec![
            [0., 0., 0.].into(),
            [1.76, 0., 0.66].into(),
            [-0.94, 1.51, 0.76].into(),
            [-0.85, -1.55, 0.64].into(),
        ],
    )
    .unwrap();
    for (structure, target) in [(planar, 0.04), (asymmetric, 0.03)] {
        let evaluate = |policy| {
            let mut calc = Gxtb::default()
                .with_execution(policy)
                .prepare(structure.clone())
                .unwrap();
            let h = calc.nuclear_hessian(&options).unwrap();
            let sph = calc.single_point_hessian(&options, target).unwrap();
            (h, sph)
        };
        let (reference, cpu_sph) = evaluate(ExecutionPolicy::cpu_reference());
        let (device, biased) = evaluate(ExecutionPolicy::resident_webgpu_required());
        assert!((biased.kpush - cpu_sph.kpush).abs() < 1e-6);
        assert!((biased.rmsd - cpu_sph.rmsd).abs() < 1e-4);
        for (actual, expected) in [(device, reference), (biased.hessian, cpu_sph.hessian)] {
            assert_eq!(actual.dim(), expected.dim());
            assert!(actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-4));
        }
    }
}

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
#[test]
#[ignore = "requires a native WebGPU adapter"]
fn resident_molecular_unrestricted_response() {
    use tb::xtb::gxtb::scf::ExecutionPolicy;
    let mut atoms = water();
    atoms.total_charge = 1.;
    atoms.num_unpaired = 1;
    let options = ScfOptions {
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..Default::default()
    };
    let hessian = |policy| {
        Gxtb::default()
            .with_spin_polarization()
            .with_execution(policy)
            .prepare(atoms.clone())
            .unwrap()
            .nuclear_hessian(&options)
            .unwrap()
    };
    let reference = hessian(ExecutionPolicy::cpu_reference());
    let device = hessian(ExecutionPolicy::resident_webgpu_required());
    assert_eq!(device.dim(), reference.dim());
    assert!(device.iter().zip(&reference).all(|(x, y)| (x - y).abs() < 1e-4));
}

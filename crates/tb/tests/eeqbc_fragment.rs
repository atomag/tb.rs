//! Independent acceptance tests for the explicitly selected fragment model.
//!
//! The published EEQBC2025 model remains the compatibility oracle for one
//! sector and for isolated fragments. Finite differences rebuild all geometry
//! inputs and exercise charged descriptors, including their graph response.
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{array, Array1, Array2};
use tb::multicharge::eeqbc2025::{
    Eeqbc2025Cache, Eeqbc2025Model, Eeqbc2025Parameters, Eeqbc2025PeriodicSolveInput,
    Eeqbc2025SolveInput, Eeqbc2025StateInput,
};
use tb::multicharge::{EeqbcFragmentModel, EeqbcFragmentSpec};

const BOHR: f64 = 1.889_726_124_620_440_4;

fn structure(elements: Vec<Element>, positions: &Array2<f64>) -> Structure {
    Structure::new(
        elements,
        positions.rows().into_iter()
            .map(|r| Point3::new(r[0], r[1], r[2])).collect(),
    ).unwrap()
}

fn water_li(distance_angstrom: f64) -> (Structure, Array2<f64>) {
    let positions = array![
        [0.0, 0.0, 0.0],
        [0.758602 * BOHR, 0.0, 0.504284 * BOHR],
        [-0.758602 * BOHR, 0.12 * BOHR, 0.504284 * BOHR],
        [0.31 * BOHR, 0.47 * BOHR, distance_angstrom * BOHR],
    ];
    let mol = structure(vec![
        Element::Oxygen, Element::Hydrogen, Element::Hydrogen, Element::Lithium,
    ], &positions);
    (mol, positions)
}

fn benzene_li(distance_angstrom: f64) -> (Structure, Array2<f64>) {
    let mut positions = Array2::zeros((13, 3));
    for atom in 0..12 {
        let angle = (atom % 6) as f64 * std::f64::consts::PI / 3.0;
        let radius = if atom < 6 { 1.397 } else { 2.479 };
        positions[[atom, 0]] = radius * BOHR * angle.cos();
        positions[[atom, 1]] = radius * BOHR * angle.sin();
    }
    positions[[12, 2]] = distance_angstrom * BOHR;
    let mut elements = vec![Element::Carbon; 6];
    elements.extend_from_slice(&[Element::Hydrogen; 6]);
    elements.push(Element::Lithium);
    (structure(elements, &positions), positions)
}

fn fragment_model(mol: &Structure, host_atoms: usize, charge: f64) -> EeqbcFragmentModel {
    let mut labels = vec![0; host_atoms + 1];
    labels[host_atoms] = 1;
    let mut charged = mol.clone();
    charged.total_charge = charge;
    EeqbcFragmentModel::from_structure(
        &charged, EeqbcFragmentSpec::new(labels, vec![0.0, charge]).unwrap(),
    ).unwrap()
}

fn finite(
    model: &EeqbcFragmentModel, positions: &Array2<f64>, charge: f64,
) -> Eeqbc2025Cache {
    let translations = Array2::zeros((1, 3));
    let mut cache = model.new_cache();
    model.solve_charges(Eeqbc2025SolveInput {
        positions: positions.view(), translations: translations.view(),
        external_potential: None, total_charge: charge,
    }, &Eeqbc2025Parameters::gxtb_2025(), &mut cache).unwrap();
    cache
}

fn periodic(
    model: &EeqbcFragmentModel, positions: &Array2<f64>,
    lattice: &Array2<f64>, charge: f64,
) -> Eeqbc2025Cache {
    let mut cache = model.new_cache();
    model.solve_charges_periodic(Eeqbc2025PeriodicSolveInput {
        positions: positions.view(), lattice: lattice.view(), periodic: [true; 3],
        external_potential: None, total_charge: charge,
    }, &Eeqbc2025Parameters::gxtb_2025(), &mut cache).unwrap();
    cache
}

fn close(actual: f64, expected: f64, tolerance: f64, label: &str) {
    assert!(actual.is_finite() && expected.is_finite());
    assert!((actual - expected).abs() <= tolerance,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, tolerance={tolerance:.3e}");
}

fn same_value(x: f64, y: f64) -> bool {
    (x - y).abs() <= 4.0 * f64::EPSILON * x.abs().max(y.abs())
}

fn max_difference(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0_f64, |err, (x, y)| err.max((x - y).abs()))
}

#[test]
fn fragment_spec_rejects_ambiguous_or_noninteger_charge_sectors() {
    assert!(EeqbcFragmentSpec::new(vec![], vec![]).is_err());
    assert!(EeqbcFragmentSpec::new(vec![0], vec![]).is_err());
    assert!(EeqbcFragmentSpec::new(vec![0, 2], vec![0.0, 0.0]).is_err());
    assert!(EeqbcFragmentSpec::new(vec![0, 0], vec![0.0, 0.0]).is_err());
    assert!(EeqbcFragmentSpec::new(vec![0], vec![f64::NAN]).is_err());
    assert!(EeqbcFragmentSpec::new(vec![0], vec![f64::INFINITY]).is_err());
    assert!(EeqbcFragmentSpec::new(vec![0], vec![0.5]).is_err());
    assert!(EeqbcFragmentSpec::single(0, 0.0).is_err());
    let (mol, positions) = water_li(3.0);
    let wrong_size = EeqbcFragmentSpec::single(3, 0.0).unwrap();
    assert!(EeqbcFragmentModel::from_structure(&mol, wrong_size).is_err());
    let model = fragment_model(&mol, 3, 1.0);
    let translations = Array2::zeros((1, 3));
    let mut cache = model.new_cache();
    assert!(model.solve_charges(Eeqbc2025SolveInput {
        positions: positions.view(), translations: translations.view(),
        external_potential: None, total_charge: 0.0,
    }, &Eeqbc2025Parameters::gxtb_2025(), &mut cache).is_err());
}

fn fragment_single_sector_preserves_legacy_finite_bits() {
    let (mut mol, positions) = water_li(2.6);
    mol.total_charge = 1.0;
    let legacy = Eeqbc2025Model::from_structure(&mol).unwrap();
    let model = EeqbcFragmentModel::from_structure(
        &mol, EeqbcFragmentSpec::single(4, 1.0).unwrap(),
    ).unwrap();
    let translations = Array2::zeros((1, 3));
    let potential = [0.01, -0.04, 0.03, 0.02];
    for parameters in [
        Eeqbc2025Parameters::gxtb_2025(), Eeqbc2025Parameters::multicharge_2025(),
    ] {
        let input = Eeqbc2025SolveInput {
            positions: positions.view(), translations: translations.view(),
            external_potential: Some(&potential), total_charge: 1.0,
        };
        let mut expected = legacy.new_cache();
        let mut actual = model.new_cache();
        legacy.solve_charges(input, &parameters, &mut expected).unwrap();
        model.solve_charges(input, &parameters, &mut actual).unwrap();
        for (x, y) in actual.charges.iter().zip(&expected.charges)
            .chain(actual.local_charges.iter().zip(&expected.local_charges))
            .chain(actual.amat.iter().zip(&expected.amat))
            .chain(actual.cmat.iter().zip(&expected.cmat))
            .chain(actual.xvec.iter().zip(&expected.xvec))
        {
            assert!(same_value(*x, *y), "{x:e} vs {y:e}");
        }
    }
}

fn fragment_separated_benzene_li_recovers_neutral_and_ionic_sources() {
    let (host_with_li, host_positions_with_li) = benzene_li(160.0);
    let host_positions = host_positions_with_li.slice(ndarray::s![0..12, ..]).to_owned();
    let host = structure(host_with_li.elements[..12].to_vec(), &host_positions);
    let legacy_host = Eeqbc2025Model::from_structure(&host).unwrap();
    let translations = Array2::zeros((1, 3));
    let parameters = Eeqbc2025Parameters::gxtb_2025();
    let mut host_cache = legacy_host.new_cache();
    legacy_host.solve_charges(Eeqbc2025SolveInput {
        positions: host_positions.view(), translations: translations.view(),
        external_potential: None, total_charge: 0.0,
    }, &parameters, &mut host_cache).unwrap();

    for distance in [160.0, 640.0] {
        for charge in [0.0, 1.0] {
            let (mol, positions) = benzene_li(distance);
            let model = fragment_model(&mol, 12, charge);
            let actual = finite(&model, &positions, charge);
            close(actual.charges[12], charge, 1.0e-12, "isolated Li sector");
            close(actual.charges.sum(), charge, 2.0e-12, "total charge");
            close(actual.local_charges[12], charge, 1.0e-13, "isolated Li local descriptor");
            for i in 0..12 {
                close(actual.charges[i], host_cache.charges[i], 2.0e-12, "isolated benzene charge");
                close(actual.local_charges[i], host_cache.local_charges[i], 1.0e-13, "isolated benzene descriptor");
                close(actual.potential[i], host_cache.potential[i], 1.0e-13, "isolated benzene electronegativity");
                close(actual.coordination_numbers[i], host_cache.coordination_numbers[i], 1.0e-13, "isolated benzene CN");
                for j in 0..12 {
                    close(actual.amat[[i, j]], host_cache.amat[[i, j]], 2.0e-12, "isolated A block");
                    close(actual.cmat[[i, j]], host_cache.cmat[[i, j]], 2.0e-12, "isolated C block");
                }
                assert_eq!(actual.cmat[[i, 12]], 0.0);
                assert_eq!(actual.amat[[i, 12]], 0.0);
            }

            // This control must fail the physical limit, so the fragment test
            // cannot pass merely because the source happened to be isolated.
            let legacy = Eeqbc2025Model::from_structure(&mol).unwrap();
            let mut old = legacy.new_cache();
            legacy.solve_charges(Eeqbc2025SolveInput {
                positions: positions.view(), translations: translations.view(),
                external_potential: None, total_charge: charge,
            }, &parameters, &mut old).unwrap();
            assert!((old.charges[12] - charge).abs() > 1.0e-3);
        }
    }
}

fn fragment_contact_retains_transfer_and_obeys_independent_two_sector_equations() {
    let (mol, positions) = water_li(2.7);
    let model = fragment_model(&mol, 3, 1.0);
    let cache = finite(&model, &positions, 1.0);
    let w: f64 = (0..3).map(|i| -cache.cmat[[i, 3]]).sum();
    assert!(w > 1.0e-4);
    assert!((cache.charges[3] - 1.0).abs() > 1.0e-4);
    close(cache.charges.sum(), 1.0, 2.0e-12, "contact charge conservation");
    let legacy = Eeqbc2025Model::from_structure(&mol).unwrap();
    let translations = Array2::zeros((1, 3));
    let en = legacy.coordination_state(Eeqbc2025StateInput {
        positions: positions.view(), translations: translations.view(), total_charge: 0.0,
    }, &Eeqbc2025Parameters::gxtb_2025()).unwrap();
    // Invert [[3+w,-w],[-w,1+w]] independently for Q0=(0,1).
    let determinant = 3.0 + 4.0 * w;
    let u = [w / determinant, (3.0 + w) / determinant];
    for i in 0..4 {
        close(cache.local_charges[i] - en.local_charges[i],
            u[usize::from(i == 3)], 2.0e-13, "continuous sector descriptor");
    }

    let residual: Vec<f64> = (0..4).map(|i| {
        cache.xvec[i] - (0..4).map(|j| cache.amat[[i, j]] * cache.charges[j]).sum::<f64>()
    }).collect();
    let lambda_host = residual[..3].iter().sum::<f64>() / 3.0;
    for &r in &residual[..3] {
        close(r, lambda_host, 2.0e-11, "one chemical potential within host sector");
    }
    let transfer = w * (lambda_host - residual[3]);
    close(cache.charges.slice(ndarray::s![..3]).sum(), transfer, 2.0e-11, "host graph constraint");
    close(cache.charges[3] + transfer, 1.0, 2.0e-11, "Li graph constraint");

    let direction = [0.3, -0.5, 0.7, -0.5];
    let mut curvature = 0.25 / w;
    for i in 0..4 {
        for j in 0..4 { curvature += direction[i] * cache.amat[[i, j]] * direction[j]; }
    }
    assert!(curvature > 0.0);
}

fn fragment_neutral_contact_has_physical_charge_exchange_channel() {
    let (mol, positions) = benzene_li(2.4);
    let model = fragment_model(&mol, 12, 0.0);
    let cache = finite(&model, &positions, 0.0);
    assert!(cache.charges[12].abs() > 1.0e-4, "neutral sectors must permit contact exchange");
    close(cache.charges.sum(), 0.0, 2.0e-12, "neutral contact total");
}

fn fragment_finite_charged_coordinate_response_conserves_charge() {
    let (mol, positions) = water_li(2.7);
    let model = fragment_model(&mol, 3, 1.0);
    let translations = Array2::zeros((1, 3));
    let mut cache = model.new_cache();
    let response = model.solve_charges_with_derivatives(Eeqbc2025SolveInput {
        positions: positions.view(), translations: translations.view(),
        external_potential: None, total_charge: 1.0,
    }, &Eeqbc2025Parameters::gxtb_2025(), &mut cache).unwrap();
    for moved in 0..4 {
        for cart in 0..3 {
            close((0..4).map(|atom| response.dqdr[[cart, moved, atom]]).sum(),
                0.0, 2.0e-11, "coordinate response total");
        }
    }
    let magnitude = response.dqdr.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(magnitude > 1.0e-4, "response fixture must exercise active transfer");
    for cart in 0..3 {
        for atom in 0..4 {
            close((0..4).map(|moved| response.dqdr[[cart, moved, atom]]).sum(),
                0.0, 2.0e-11, "rigid translation invariance");
        }
    }
}

fn fragment_finite_charged_adjoint_matches_tensor() {
    let (mol, positions) = water_li(2.7);
    let model = fragment_model(&mol, 3, 1.0);
    let translations = Array2::zeros((1, 3));
    let input = Eeqbc2025SolveInput {
        positions: positions.view(), translations: translations.view(),
        external_potential: None, total_charge: 1.0,
    };
    let parameters = Eeqbc2025Parameters::gxtb_2025();
    let adjoint = array![0.6, -0.4, 0.2, -0.9];
    let mut cache = model.new_cache();
    let full = model.solve_charges_with_derivatives(input, &parameters, &mut cache).unwrap();
    let reverse = model.solve_charges_with_contracted_derivatives(
        input, &parameters, adjoint.view(), &mut cache,
    ).unwrap();
    for moved in 0..4 {
        for cart in 0..3 {
            let expected = (0..4).map(|a| adjoint[a] * full.dqdr[[cart, moved, a]]).sum();
            close(reverse.gradient[[moved, cart]], expected, 3.0e-11, "finite charge adjoint");
        }
    }
    for row in 0..3 {
        for col in 0..3 {
            let expected = (0..4).map(|a| adjoint[a] * full.dqd_l[[row, col, a]]).sum();
            close(reverse.sigma[[row, col]], expected, 3.0e-11, "finite strain adjoint");
        }
    }
}

fn fragment_periodic_charged_adjoint_matches_tensor() {
    let (mol, positions) = water_li(2.7);
    let model = fragment_model(&mol, 3, 1.0);
    let lattice = array![[11.0, 0.7, 0.2], [0.0, 12.0, 0.9], [0.1, 0.0, 13.0]];
    let parameters = Eeqbc2025Parameters::gxtb_2025();
    let input = Eeqbc2025PeriodicSolveInput {
        positions: positions.view(), lattice: lattice.view(), periodic: [true; 3],
        external_potential: None, total_charge: 1.0,
    };
    let adjoint = array![0.6, -0.4, 0.2, -0.9];
    let mut cache = model.new_cache();
    let full = model.solve_charges_periodic_with_derivatives(input, &parameters, &mut cache).unwrap();
    let reverse = model.solve_charges_periodic_with_contracted_derivatives(
        input, &parameters, adjoint.view(), &mut cache,
    ).unwrap();
    let finite_q = finite(&model, &positions, 1.0).charges;
    assert!(max_difference(&cache.charges, &finite_q) > 1.0e-5,
        "periodic fixture must exercise real image contributions");
    for moved in 0..4 {
        for cart in 0..3 {
            let expected = (0..4).map(|a| adjoint[a] * full.dqdr[[cart, moved, a]]).sum();
            close(reverse.gradient[[moved, cart]], expected, 3.0e-11, "periodic charge adjoint");
            close((0..4).map(|a| full.dqdr[[cart, moved, a]]).sum(), 0.0,
                2.0e-11, "periodic response total");
        }
    }
    for row in 0..3 {
        for col in 0..3 {
            let expected = (0..4).map(|a| adjoint[a] * full.dqd_l[[row, col, a]]).sum();
            close(reverse.sigma[[row, col]], expected, 3.0e-11, "periodic strain adjoint");
        }
    }
}

fn fragment_periodic_dilute_cell_recovers_finite_separated_sectors() {
    let (mol, positions) = water_li(160.0);
    let model = fragment_model(&mol, 3, 1.0);
    let lattice = array![[1000.0, 0.0, 0.0], [0.0, 1000.0, 0.0], [0.0, 0.0, 1000.0]];
    let expected = finite(&model, &positions, 1.0);
    let actual = periodic(&model, &positions, &lattice, 1.0);
    assert!(max_difference(&actual.charges, &expected.charges) < 1.0e-10);
    assert!(max_difference(&actual.local_charges, &expected.local_charges) < 1.0e-12);
    close(actual.charges[3], 1.0, 1.0e-12, "periodic isolated Li+");
    close(actual.charges.slice(ndarray::s![..3]).sum(), 0.0, 1.0e-12, "periodic isolated water");
}

fn fragment_periodic_single_sector_preserves_legacy() {
    let (mut mol, positions) = water_li(2.7);
    mol.total_charge = 1.0;
    let lattice = array![[11.0, 0.7, 0.2], [0.0, 12.0, 0.9], [0.1, 0.0, 13.0]];
    let legacy = Eeqbc2025Model::from_structure(&mol).unwrap();
    let model = EeqbcFragmentModel::from_structure(
        &mol, EeqbcFragmentSpec::single(4, 1.0).unwrap(),
    ).unwrap();
    let input = Eeqbc2025PeriodicSolveInput {
        positions: positions.view(), lattice: lattice.view(), periodic: [true; 3],
        external_potential: None, total_charge: 1.0,
    };
    let mut expected = legacy.new_cache();
    let mut actual = model.new_cache();
    let parameters = Eeqbc2025Parameters::gxtb_2025();
    legacy.solve_charges_periodic(input, &parameters, &mut expected).unwrap();
    model.solve_charges_periodic(input, &parameters, &mut actual).unwrap();
    for (x, y) in actual.charges.iter().zip(&expected.charges)
        .chain(actual.local_charges.iter().zip(&expected.local_charges))
        .chain(actual.amat.iter().zip(&expected.amat))
    {
        assert!(same_value(*x, *y), "{x:e} vs {y:e}");
    }
}

fn fragment_remote_charged_third_sector_preserves_an_interacting_cluster() {
    let (mol, positions) = water_li(2.7);
    let model = fragment_model(&mol, 3, 1.0);
    let isolated = finite(&model, &positions, 1.0);
    let mut combined_positions = Array2::zeros((5, 3));
    for i in 0..4 {
        for cart in 0..3 { combined_positions[[i, cart]] = positions[[i, cart]]; }
    }
    combined_positions[[4, 0]] = 640.0 * BOHR;
    let mut elements = mol.elements.clone();
    elements.push(Element::Lithium);
    let mut combined = structure(elements, &combined_positions);
    combined.total_charge = 2.0;
    let joined = EeqbcFragmentModel::from_structure(
        &combined,
        EeqbcFragmentSpec::new(vec![0, 0, 0, 1, 2], vec![0.0, 1.0, 1.0]).unwrap(),
    ).unwrap();
    let actual = finite(&joined, &combined_positions, 2.0);
    for i in 0..4 {
        close(actual.charges[i], isolated.charges[i], 2.0e-12, "third-sector charge locality");
        close(actual.local_charges[i], isolated.local_charges[i], 2.0e-13, "third-sector descriptor locality");
    }
    close(actual.charges[4], 1.0, 1.0e-12, "charged third spectator");
    close(actual.charges.sum(), 2.0, 2.0e-12, "three-sector total charge");
}

#[test]
fn fragment_geometry_reuse_rebuilds_after_separation_and_return() {
    let (mol, contact) = water_li(2.7);
    let model = fragment_model(&mol, 3, 1.0);
    let (_, separated) = water_li(160.0);
    let parameters = Eeqbc2025Parameters::gxtb_2025();
    let translations = Array2::zeros((1, 3));
    let mut reused = model.new_cache();
    for positions in [&contact, &separated, &contact] {
        model.solve_charges(Eeqbc2025SolveInput {
            positions: positions.view(), translations: translations.view(),
            external_potential: None, total_charge: 1.0,
        }, &parameters, &mut reused).unwrap();
        let fresh = finite(&model, positions, 1.0);
        assert_eq!(reused.charges, fresh.charges);
        assert_eq!(reused.local_charges, fresh.local_charges);
    }
}

#[test]
fn fragment_single_sector_preserves_legacy_finite_and_periodic() {
    fragment_single_sector_preserves_legacy_finite_bits();
    fragment_periodic_single_sector_preserves_legacy();
}

#[test]
fn fragment_separated_sectors_recover_isolated_limits() {
    fragment_separated_benzene_li_recovers_neutral_and_ionic_sources();
    fragment_periodic_dilute_cell_recovers_finite_separated_sectors();
    fragment_remote_charged_third_sector_preserves_an_interacting_cluster();
}

#[test]
fn fragment_contact_exchanges_charge_and_obeys_two_sector_equations() {
    fragment_contact_retains_transfer_and_obeys_independent_two_sector_equations();
    fragment_neutral_contact_has_physical_charge_exchange_channel();
}

#[test]
fn fragment_charge_response_conserves_charge_and_adjoint_matches_tensor() {
    fragment_finite_charged_coordinate_response_conserves_charge();
    fragment_finite_charged_adjoint_matches_tensor();
    fragment_periodic_charged_adjoint_matches_tensor();
}

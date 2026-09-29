//! Regression net for the five-rank g-xTB AES derivative owners.
//!
//! The finite gradient assembly needs the five AES rank components separately
//! (`aes_charge_dipole` ... `aes_quadrupole_quadrupole`).  Historically each
//! one was produced by re-running the whole `O(N^2)` pair traversal with a
//! unit weight on one term and zeros on the other four.  These tests pin the
//! per-rank gradient, sigma, and dipole-response-scale adjoint of that
//! weight-selected traversal so any single-sweep replacement is held to it.

use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::Array2;
use tb::xtb::gxtb;
use tb::xtb::gxtb::multipole::electrostatics::{
    gxtb_aes_dipole_response_scales_from_tables, gxtb_aes_reference_distances_from_tables,
};

fn probe() -> Structure {
    Structure::new(
        vec![
            Element::Hydrogen,
            Element::Carbon,
            Element::Nitrogen,
            Element::Oxygen,
            Element::Fluorine,
            Element::Chlorine,
        ],
        vec![
            Point3::new(0.00, 0.00, 0.00),
            Point3::new(1.72, 0.13, -0.22),
            Point3::new(-1.34, 1.41, 0.31),
            Point3::new(0.22, -1.71, 0.58),
            Point3::new(2.61, 1.44, -0.37),
            Point3::new(-2.52, -1.31, -0.69),
        ],
    )
    .unwrap()
}

fn charges() -> Vec<Real> {
    vec![0.11, -0.27, 0.34, -0.19, 0.08, -0.07]
}

fn dipoles(nat: usize) -> Array2<Real> {
    let mut dipoles = Array2::<Real>::zeros((3, nat));
    for atom in 0..nat {
        for cart in 0..3 {
            let k = (atom * 3 + cart) as Real;
            dipoles[[cart, atom]] = 0.17 * ((k * 0.7).sin()) - 0.05 * ((k * 0.31).cos());
        }
    }
    dipoles
}

fn quadrupoles(nat: usize) -> Array2<Real> {
    let mut quadrupoles = Array2::<Real>::zeros((6, nat));
    for atom in 0..nat {
        for comp in 0..6 {
            let k = (atom * 6 + comp) as Real;
            quadrupoles[[comp, atom]] = 0.09 * ((k * 0.53).cos()) + 0.04 * ((k * 0.19).sin());
        }
    }
    quadrupoles
}

/// The five unit selectors used by the finite gradient assembly, in the order
/// `charge_dipole, dipole_dipole, charge_quadrupole, dipole_quadrupole,
/// quadrupole_quadrupole`.
fn unit_selectors() -> [gxtb::multipole::electrostatics::TermWeights; 5] {
    [
        gxtb::multipole::electrostatics::TermWeights {
            charge_dipole: 1.0,
            dipole_dipole: 0.0,
            charge_quadrupole: 0.0,
            dipole_quadrupole: 0.0,
            quadrupole_quadrupole: 0.0,
        },
        gxtb::multipole::electrostatics::TermWeights {
            charge_dipole: 0.0,
            dipole_dipole: 1.0,
            charge_quadrupole: 0.0,
            dipole_quadrupole: 0.0,
            quadrupole_quadrupole: 0.0,
        },
        gxtb::multipole::electrostatics::TermWeights {
            charge_dipole: 0.0,
            dipole_dipole: 0.0,
            charge_quadrupole: 1.0,
            dipole_quadrupole: 0.0,
            quadrupole_quadrupole: 0.0,
        },
        gxtb::multipole::electrostatics::TermWeights {
            charge_dipole: 0.0,
            dipole_dipole: 0.0,
            charge_quadrupole: 0.0,
            dipole_quadrupole: 1.0,
            quadrupole_quadrupole: 0.0,
        },
        gxtb::multipole::electrostatics::TermWeights {
            charge_dipole: 0.0,
            dipole_dipole: 0.0,
            charge_quadrupole: 0.0,
            dipole_quadrupole: 0.0,
            quadrupole_quadrupole: 1.0,
        },
    ]
}

fn model(structure: &Structure) -> gxtb::multipole::electrostatics::Electrostatics {
    let reference_distances = gxtb_aes_reference_distances_from_tables(structure).unwrap();
    let scales = gxtb_aes_dipole_response_scales_from_tables(structure).unwrap();
    gxtb::multipole::electrostatics::Electrostatics::from_reference_distances_with_dipole_response_scales(
        reference_distances,
        gxtb::multipole::electrostatics::DampingParameters::gxtb_2025_defaults(),
        gxtb::multipole::electrostatics::TermWeights::all_multipole_terms(),
        scales,
    )
    .unwrap()
}

struct RankDerivative {
    gradient: Array2<Real>,
    sigma: Array2<Real>,
    scale_adjoint: Vec<Real>,
}

/// The historical route: one full weight-selected pair traversal per rank.
fn weight_selected_ranks(structure: &Structure) -> Vec<RankDerivative> {
    let base = model(structure);
    let charges = charges();
    let dipoles = dipoles(structure.natoms);
    let quadrupoles = quadrupoles(structure.natoms);
    unit_selectors()
        .into_iter()
        .map(|weights| {
            let weighted = base.clone().with_term_weights(weights).unwrap();
            let mut gradient = Array2::<Real>::zeros((structure.natoms, 3));
            let mut sigma = Array2::<Real>::zeros((3, 3));
            weighted
                .gradient_sigma_into(
                    structure,
                    &charges,
                    &dipoles,
                    &quadrupoles,
                    &mut gradient,
                    &mut sigma,
                )
                .unwrap();
            let scale_adjoint = weighted
                .dipole_response_scale_energy_adjoint(structure, &charges, &dipoles, &quadrupoles)
                .unwrap()
                .to_vec();
            RankDerivative {
                gradient,
                sigma,
                scale_adjoint,
            }
        })
        .collect()
}

/// Signature reduction: sensitive to every entry, cheap to pin as a literal.
fn signature(values: impl Iterator<Item = Real>) -> Real {
    let mut acc = 0.0;
    for (index, value) in values.enumerate() {
        acc += value * (1.0 + index as Real).sqrt();
    }
    acc
}

fn rank_signatures(rank: &RankDerivative) -> [Real; 3] {
    [
        signature(rank.gradient.iter().copied()),
        signature(rank.sigma.iter().copied()),
        signature(rank.scale_adjoint.iter().copied()),
    ]
}

/// Captured from the weight-selected traversal before any single-sweep work.
/// Rows are the five ranks; columns are gradient, sigma, scale-adjoint.
const CAPTURED_RANK_SIGNATURES: [[Real; 3]; 5] = [
    [
        -3.158_457_932_381_133e-3,
        1.532_124_025_638_348_7e-2,
        9.853_662_626_423_71e-4,
    ],
    [
        8.937_228_801_959_504e-3,
        3.031_378_398_373_151e-2,
        2.366_009_199_453_764e-4,
    ],
    [-3.652_246_051_041_024e-4, 5.966_516_608_657e-4, 0.0],
    [
        -1.724_337_860_682_328_2e-3,
        1.886_034_880_542_396_6e-3,
        -3.006_796_752_286_231e-4,
    ],
    [4.603_316_419_989_52e-5, -2.031_537_346_565_905_5e-4, 0.0],
];

#[test]
fn captured_weight_selected_aes_rank_derivatives_are_stable() {
    let structure = probe();
    let ranks = weight_selected_ranks(&structure);
    assert_eq!(ranks.len(), 5);
    for (index, rank) in ranks.iter().enumerate() {
        let actual = rank_signatures(rank);
        if std::env::var_os("TB_TEST_PRINT_AES_SIGNATURES").is_some() {
            println!(
                "    [{:.17e}, {:.17e}, {:.17e}],",
                actual[0], actual[1], actual[2]
            );
            continue;
        }
        let expected = CAPTURED_RANK_SIGNATURES[index];
        for slot in 0..3 {
            let diff = (actual[slot] - expected[slot]).abs();
            assert!(
                diff <= 1.0e-14 * expected[slot].abs().max(1.0e-6),
                "AES rank {index} slot {slot} drifted: got {:.17e}, captured {:.17e}",
                actual[slot],
                expected[slot]
            );
        }
    }
}

#[test]
fn every_aes_rank_derivative_is_nonzero_where_the_rank_can_respond() {
    let structure = probe();
    let ranks = weight_selected_ranks(&structure);
    for (index, rank) in ranks.iter().enumerate() {
        assert!(
            rank.gradient.iter().any(|value| value.abs() > 1.0e-10),
            "AES rank {index} produced an all-zero gradient, so the pin is vacuous"
        );
        assert!(
            rank.sigma.iter().any(|value| value.abs() > 1.0e-10),
            "AES rank {index} produced an all-zero sigma, so the pin is vacuous"
        );
    }
    // Only the three dipole-carrying ranks feed the response-scale adjoint.
    for index in [0usize, 1, 3] {
        assert!(
            ranks[index]
                .scale_adjoint
                .iter()
                .any(|value| value.abs() > 1.0e-10),
            "AES rank {index} should drive the dipole response-scale adjoint"
        );
    }
    for index in [2usize, 4] {
        assert!(
            ranks[index].scale_adjoint.iter().all(|value| *value == 0.0),
            "AES rank {index} carries no dipole response scale"
        );
    }
}

/// The single-sweep producer must reproduce the weight-selected traversal
/// exactly, for every rank and every destination.
#[test]
fn fused_single_sweep_rank_derivatives_match_the_weight_selected_traversal() {
    let structure = probe();
    let legacy = weight_selected_ranks(&structure);
    let fused = model(&structure)
        .finite_rank_gradient_sigma_and_scale_adjoints(
            &structure,
            &charges(),
            &dipoles(structure.natoms),
            &quadrupoles(structure.natoms),
        )
        .unwrap();

    for rank in 0..5 {
        for (actual, expected) in fused.gradient[rank]
            .iter()
            .zip(legacy[rank].gradient.iter())
        {
            assert_eq!(
                actual, expected,
                "fused AES rank {rank} gradient {actual:.17e} != weight-selected {expected:.17e}"
            );
        }
        for (actual, expected) in fused.sigma[rank].iter().zip(legacy[rank].sigma.iter()) {
            assert_eq!(
                actual, expected,
                "fused AES rank {rank} sigma {actual:.17e} != weight-selected {expected:.17e}"
            );
        }
        for (actual, expected) in fused.scale_adjoint[rank]
            .iter()
            .zip(legacy[rank].scale_adjoint.iter())
        {
            assert_eq!(
                actual, expected,
                "fused AES rank {rank} scale adjoint {actual:.17e} != weight-selected {expected:.17e}"
            );
        }
    }
}

/// A two-atom probe with one strongly-charged centre keeps the sign
/// conventions of the response-scale adjoint under test in isolation.
#[test]
fn fused_rank_scale_adjoint_matches_on_an_asymmetric_diatomic() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen],
        vec![
            Point3::new(-0.31, 0.12, 0.05),
            Point3::new(1.44, -0.27, 0.63),
        ],
    )
    .unwrap();
    let charges = vec![-0.61, 0.61];
    let dipoles = dipoles(structure.natoms);
    let quadrupoles = quadrupoles(structure.natoms);
    let base = model(&structure);

    let fused = base
        .finite_rank_gradient_sigma_and_scale_adjoints(&structure, &charges, &dipoles, &quadrupoles)
        .unwrap();

    for (rank, weights) in unit_selectors().into_iter().enumerate() {
        let weighted = base.clone().with_term_weights(weights).unwrap();
        let expected = weighted
            .dipole_response_scale_energy_adjoint(&structure, &charges, &dipoles, &quadrupoles)
            .unwrap();
        for (actual, expected) in fused.scale_adjoint[rank].iter().zip(expected.iter()) {
            assert_eq!(actual, expected, "diatomic AES rank {rank} scale adjoint");
        }
    }
}

#[test]
fn fused_periodic_rank_derivatives_match_weight_selected_ewald_traversals() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Fluorine],
        vec![
            Point3::new(-0.3, 0.2, 0.1),
            Point3::new(1.4, -0.5, 0.8),
            Point3::new(-0.7, 1.1, -0.9),
        ],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(8.2, 0.1, -0.2, 0.0, 8.7, 0.3, 0.0, 0.0, 9.1)),
        PeriodicBoundary::Bulk,
    );
    let charges = vec![0.31, -0.27, -0.04];
    let dipoles = dipoles(structure.natoms);
    let quadrupoles = quadrupoles(structure.natoms);
    let base = model(&structure);
    let fused = base
        .periodic_rank_gradient_sigma_and_scale_adjoints(
            &structure,
            &charges,
            &dipoles,
            &quadrupoles,
        )
        .unwrap();

    for (rank, weights) in unit_selectors().into_iter().enumerate() {
        let weighted = base.clone().with_term_weights(weights).unwrap();
        let mut expected_gradient = Array2::<Real>::zeros((structure.natoms, 3));
        let mut expected_sigma = Array2::<Real>::zeros((3, 3));
        weighted
            .gradient_sigma_into(
                &structure,
                &charges,
                &dipoles,
                &quadrupoles,
                &mut expected_gradient,
                &mut expected_sigma,
            )
            .unwrap();
        let expected_scale = weighted
            .dipole_response_scale_energy_adjoint(&structure, &charges, &dipoles, &quadrupoles)
            .unwrap();
        for (actual, expected) in fused.gradient[rank].iter().zip(expected_gradient.iter()) {
            assert_eq!(actual, expected, "periodic AES rank {rank} gradient");
        }
        for (actual, expected) in fused.sigma[rank].iter().zip(expected_sigma.iter()) {
            assert_eq!(actual, expected, "periodic AES rank {rank} sigma");
        }
        for (actual, expected) in fused.scale_adjoint[rank].iter().zip(expected_scale.iter()) {
            assert_eq!(actual, expected, "periodic AES rank {rank} scale adjoint");
        }
    }
}

/// The sum of the five unit-selector traversals must reproduce the single
/// all-terms traversal.  This is the property a fused single-sweep producer
/// has to keep, and it is checked independently of the pinned literals.
#[test]
fn summed_unit_selector_ranks_reproduce_the_all_terms_traversal() {
    let structure = probe();
    let base = model(&structure);
    let charges = charges();
    let dipoles = dipoles(structure.natoms);
    let quadrupoles = quadrupoles(structure.natoms);

    let mut total_gradient = Array2::<Real>::zeros((structure.natoms, 3));
    let mut total_sigma = Array2::<Real>::zeros((3, 3));
    base.gradient_sigma_into(
        &structure,
        &charges,
        &dipoles,
        &quadrupoles,
        &mut total_gradient,
        &mut total_sigma,
    )
    .unwrap();

    let ranks = weight_selected_ranks(&structure);
    let mut summed_gradient = Array2::<Real>::zeros((structure.natoms, 3));
    let mut summed_sigma = Array2::<Real>::zeros((3, 3));
    for rank in &ranks {
        summed_gradient += &rank.gradient;
        summed_sigma += &rank.sigma;
    }

    for (actual, expected) in summed_gradient.iter().zip(total_gradient.iter()) {
        assert!(
            (actual - expected).abs() <= 1.0e-13 * expected.abs().max(1.0e-8),
            "summed AES rank gradient {actual:.17e} != all-terms {expected:.17e}"
        );
    }
    for (actual, expected) in summed_sigma.iter().zip(total_sigma.iter()) {
        assert!(
            (actual - expected).abs() <= 1.0e-13 * expected.abs().max(1.0e-8),
            "summed AES rank sigma {actual:.17e} != all-terms {expected:.17e}"
        );
    }
}

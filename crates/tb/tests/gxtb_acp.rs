#![cfg(feature = "gxtb-audit")]

use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{array, Array2};
use tb::basis::r#type::Cgto;
use tb::basis::BasisSet;
use tb::integral::overlap::overlap_cgto;
use tb::scf::build_integral_bundle_for_structure;
use tb::xtb::acp::{
    acp_energy, acp_energy_cn_derivative_from_projected_overlap,
    acp_energy_cn_derivative_from_weighted_overlap, acp_hamiltonian_from_overlap,
    acp_hamiltonian_from_weighted_overlap, acp_primitive_gaussian_normalization,
    acp_scaled_projector_coefficient, acp_scaled_projector_coefficient_cn_derivative,
    AcpChannelParameters, AcpElementParameters, AcpGlobalParameters, AcpModel, AcpParameters,
    GxtbPbcAcpContraction,
};
use tb::xtb::gxtb::environment::{
    gxtb_internal_coordination_numbers_with_derivatives, CoordinationView,
};
use tb::xtb::gxtb::Model;
use tb::xtb::gxtb_xtb_param_data;
use tb::xtb::qvszp::qvszp_primitive_gaussian_normalization;

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

fn assert_matrix_close(
    actual: &Array2<Real>,
    expected: &Array2<Real>,
    tolerance: Real,
    label: &str,
) {
    assert_eq!(actual.dim(), expected.dim(), "{label} dimensions");
    let mut max_diff = 0.0;
    let mut max_pos = (0, 0);
    for row in 0..actual.nrows() {
        for col in 0..actual.ncols() {
            let diff = (actual[[row, col]] - expected[[row, col]]).abs();
            if diff > max_diff {
                max_diff = diff;
                max_pos = (row, col);
            }
        }
    }
    assert!(
        max_diff <= tolerance,
        "{label}: max diff {max_diff:.16e} at ({}, {}), actual={:.16e}, expected={:.16e}, tolerance={tolerance:.1e}",
        max_pos.0,
        max_pos.1,
        actual[[max_pos.0, max_pos.1]],
        expected[[max_pos.0, max_pos.1]]
    );
}

#[test]
fn acp_scaled_projector_coefficient_matches_si_eq_80() {
    let actual = acp_scaled_projector_coefficient(2.0, 3.0, 6.0, -0.4).unwrap();
    let expected = 2.0 * (1.0 - 0.4 * 3.0 / 6.0);

    assert_close(actual, expected, 1.0e-15, "ACP CN-scaled coefficient");
}

#[test]
fn acp_scaled_projector_coefficient_cn_derivative_matches_si_eq_80() {
    let actual = acp_scaled_projector_coefficient_cn_derivative(2.0, 6.0, -0.4).unwrap();
    let expected = 2.0 * -0.4 / 6.0;

    assert_close(
        actual,
        expected,
        1.0e-15,
        "ACP CN derivative of SI Eq. 80 coefficient",
    );
}

#[test]
fn acp_hamiltonian_from_overlap_matches_si_eq_78c() {
    let overlap = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let hamiltonian = acp_hamiltonian_from_overlap(overlap.view());
    let expected = array![[5.0, 11.0, 17.0], [11.0, 25.0, 39.0], [17.0, 39.0, 61.0],];

    assert_eq!(hamiltonian, expected);
}

#[test]
fn acp_energy_cn_derivative_from_weighted_overlap_matches_si_eq_80_chain_rule() {
    let overlap = array![[1.0, -0.5, 2.0], [0.25, 1.5, -1.0]];
    let density = array![[0.7, 0.2], [-0.3, 0.4]];
    let weight_derivatives = array![[0.1, 0.0, -0.2], [0.0, 0.3, 0.4]];

    let actual = acp_energy_cn_derivative_from_weighted_overlap(
        overlap.view(),
        weight_derivatives.view(),
        density.view(),
    )
    .unwrap();

    let mut expected = [0.0, 0.0];
    for aux in 0..overlap.ncols() {
        let mut projection = 0.0;
        for row in 0..overlap.nrows() {
            for col in 0..overlap.nrows() {
                projection += overlap[[row, aux]] * density[[row, col]] * overlap[[col, aux]];
            }
        }
        expected[0] += weight_derivatives[[0, aux]] * projection;
        expected[1] += weight_derivatives[[1, aux]] * projection;
    }

    assert_close(
        actual[0],
        expected[0],
        1.0e-15,
        "ACP dE/dCN atom 0 from SI Eq. 80 chain rule",
    );
    assert_close(
        actual[1],
        expected[1],
        1.0e-15,
        "ACP dE/dCN atom 1 from SI Eq. 80 chain rule",
    );
}

#[test]
fn acp_cn_derivative_reuses_the_forward_density_projection() {
    let overlap = array![[1.0, -0.5, 2.0], [0.25, 1.5, -1.0]];
    let density = array![[0.7, 0.2], [-0.3, 0.4]];
    let weight_derivatives = array![[0.1, 0.0, -0.2], [0.0, 0.3, 0.4]];
    let projected = density.dot(&overlap);

    let direct = acp_energy_cn_derivative_from_weighted_overlap(
        overlap.view(),
        weight_derivatives.view(),
        density.view(),
    )
    .unwrap();
    let reused = acp_energy_cn_derivative_from_projected_overlap(
        overlap.view(),
        projected.view(),
        weight_derivatives.view(),
    )
    .unwrap();

    for atom in 0..direct.len() {
        assert_close(
            reused[atom],
            direct[atom],
            1.0e-15,
            "ACP dE/dCN from reused P*S",
        );
    }
}

#[test]
fn acp_hamiltonian_from_weighted_overlap_preserves_signed_binary_levels() {
    let overlap = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let weights = [-0.5, 0.25];
    let hamiltonian = acp_hamiltonian_from_weighted_overlap(overlap.view(), &weights).unwrap();
    let expected = array![[0.5, 0.5, 0.5], [0.5, -0.5, -1.5], [0.5, -1.5, -3.5],];

    assert_eq!(hamiltonian, expected);
}

#[test]
fn acp_model_builds_one_center_aux_overlap_hamiltonian() {
    let structure =
        Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
    let basis = BasisSet::from_atom_cgtos(
        &structure,
        vec![vec![Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![1.1],
            coefficients: vec![1.0],
            gamma: 0.0,
        }]],
    )
    .unwrap();
    let parameters = AcpParameters {
        global: AcpGlobalParameters {
            coefficient_cn_scale: 0.5,
        },
        elements: vec![AcpElementParameters {
            atomic_number: 1,
            average_coordination_number: 2.0,
            channels: vec![AcpChannelParameters {
                angular: 0,
                coefficient: 0.25,
                exponent: 0.7,
            }],
        }],
    };
    let model = AcpModel::new(parameters).unwrap();

    let hamiltonian = model.hamiltonian(&structure, &basis, &[1.0]).unwrap();
    let scaled_level = 0.25 * (1.0 + 0.5 * 1.0 / 2.0);
    let primitive_norm = qvszp_primitive_gaussian_normalization(0, 0.7).unwrap();
    let aux = Cgto {
        angular: 0,
        nprim: 1,
        exponents: vec![0.7],
        coefficients: vec![primitive_norm],
        gamma: 0.0,
    };
    let expected_overlap = overlap_cgto(
        &aux,
        &basis.cgtos[0][0],
        0.0,
        &[0.0, 0.0, 0.0],
        basis.intcut,
    )[[0, 0]];

    assert_eq!(hamiltonian.dim(), (1, 1));
    assert_close(
        hamiltonian[[0, 0]],
        scaled_level * expected_overlap * expected_overlap,
        1.0e-14,
        "one-center ACP Hamiltonian",
    );
}

#[test]
fn acp_model_expands_si_eq_80_cn_derivatives_by_auxiliary_atom() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Helium],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap();
    let parameters = AcpParameters {
        global: AcpGlobalParameters {
            coefficient_cn_scale: 0.5,
        },
        elements: vec![
            AcpElementParameters {
                atomic_number: 1,
                average_coordination_number: 2.0,
                channels: vec![AcpChannelParameters {
                    angular: 0,
                    coefficient: 0.25,
                    exponent: 0.7,
                }],
            },
            AcpElementParameters {
                atomic_number: 2,
                average_coordination_number: 4.0,
                channels: vec![AcpChannelParameters {
                    angular: 1,
                    coefficient: -0.4,
                    exponent: 0.8,
                }],
            },
        ],
    };
    let model = AcpModel::new(parameters).unwrap();

    let derivatives = model.auxiliary_weight_cn_derivatives(&structure).unwrap();

    assert_eq!(derivatives.dim(), (2, 4));
    assert_close(
        derivatives[[0, 0]],
        0.25 * 0.5 / 2.0,
        1.0e-15,
        "H s ACP auxiliary dweight/dCN",
    );
    assert_close(
        derivatives[[1, 1]],
        -0.4 * 0.5 / 4.0,
        1.0e-15,
        "He p ACP auxiliary dweight/dCN x",
    );
    assert_close(
        derivatives[[1, 2]],
        -0.4 * 0.5 / 4.0,
        1.0e-15,
        "He p ACP auxiliary dweight/dCN y",
    );
    assert_close(
        derivatives[[1, 3]],
        -0.4 * 0.5 / 4.0,
        1.0e-15,
        "He p ACP auxiliary dweight/dCN z",
    );
    assert_close(
        derivatives[[0, 1]],
        0.0,
        0.0,
        "H row must not receive He auxiliary derivatives",
    );
}

#[test]
fn gxtb_acp_parameters_match_extracted_x64_binary_tables() {
    let parameters = AcpParameters::from_gxtb_tables();
    AcpModel::new(parameters.clone()).unwrap();

    assert_eq!(parameters.elements.len(), gxtb_xtb_param_data::MAX_ELEM);
    assert_close(
        parameters.global.coefficient_cn_scale,
        gxtb_xtb_param_data::ACP_COEFFICIENT_CN_SCALE,
        0.0,
        "g-xTB ACP binary CN scale",
    );

    let hydrogen = &parameters.elements[0];
    assert_eq!(hydrogen.atomic_number, 1);
    assert_eq!(hydrogen.channels.len(), 4);
    assert_close(
        hydrogen.average_coordination_number,
        0.39211,
        1.0e-14,
        "hydrogen ACP average CN",
    );
    assert_eq!(
        hydrogen
            .channels
            .iter()
            .map(|channel| channel.angular)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 1]
    );
    assert_close(
        hydrogen.channels[0].exponent,
        0.5327194644,
        1.0e-14,
        "hydrogen ACP exponent",
    );
    assert_close(
        hydrogen.channels[0].coefficient,
        -0.1454617634,
        1.0e-14,
        "hydrogen ACP level",
    );

    let helium = &parameters.elements[1];
    assert_eq!(helium.atomic_number, 2);
    assert_eq!(helium.channels.len(), 3);
    assert_eq!(
        helium
            .channels
            .iter()
            .map(|channel| channel.angular)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );

    let oxygen = &parameters.elements[7];
    assert_eq!(oxygen.atomic_number, 8);
    assert_eq!(oxygen.channels.len(), 4);
    assert_eq!(
        oxygen
            .channels
            .iter()
            .map(|channel| channel.angular)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 1]
    );
    assert_close(
        oxygen.average_coordination_number,
        0.87181,
        1.0e-14,
        "oxygen ACP average CN",
    );
    assert_close(
        oxygen.channels[2].exponent,
        2.6590490707,
        1.0e-14,
        "oxygen d-channel ACP exponent",
    );
    assert_close(
        oxygen.channels[2].coefficient,
        -0.7143271768,
        1.0e-14,
        "oxygen d-channel ACP level",
    );

    let iron = &parameters.elements[25];
    assert_eq!(iron.atomic_number, 26);
    assert_eq!(
        iron.channels
            .iter()
            .map(|channel| channel.angular)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert_close(
        iron.channels[3].exponent,
        0.6150588582,
        1.0e-14,
        "iron f-channel ACP exponent",
    );
    assert_close(
        iron.channels[3].coefficient,
        -0.0001133359,
        1.0e-14,
        "iron f-channel ACP level",
    );
}

#[test]
fn gxtb_acp_projector_normalization_and_channel_ordering_match_binary_operator() {
    let parameters = AcpParameters::from_gxtb_tables();

    // Channel order is not a cosmetic detail: the closed binary copies NACPs,
    // angular channel IDs, exponents, and signed levels in order into
    // tblite_acp_type::new_acp.  Duplicated p channels for H/O are therefore a
    // real projector ordering surface, not a table simplification opportunity.
    let hydrogen = &parameters.elements[0];
    assert_eq!(
        hydrogen
            .channels
            .iter()
            .map(|channel| channel.angular)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 1],
        "hydrogen must preserve the duplicated p-channel order recovered from the binary",
    );
    let oxygen = &parameters.elements[7];
    assert_eq!(
        oxygen
            .channels
            .iter()
            .map(|channel| channel.angular)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 1],
        "oxygen must preserve the duplicated p-channel order recovered from the binary",
    );
    let sulfur = &parameters.elements[15];
    assert_eq!(
        sulfur
            .channels
            .iter()
            .map(|channel| channel.angular)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3],
        "sulfur must preserve the s/p/d/f channel order recovered from the binary",
    );

    let channel = sulfur.channels[3];
    let d_fact: Real = 15.0; // (2*l-1)!! for l=3.
    let expected = (2.0 * channel.exponent / std::f64::consts::PI).powf(0.75)
        * (4.0 * channel.exponent).powf(0.5 * channel.angular as Real)
        / d_fact.sqrt();
    let actual = acp_primitive_gaussian_normalization(channel.angular, channel.exponent).unwrap();
    assert_close(
        actual,
        expected,
        1.0e-14,
        "decompiled set_acp_prim_ primitive Gaussian normalization for sulfur f projector",
    );

    assert_close(
        parameters.global.coefficient_cn_scale,
        0.0,
        0.0,
        "current public g-xTB table keeps ACP CN coefficient response algorithmically present but inactive",
    );
}

#[test]
fn spherical_f_and_p_gaussians_are_orthogonal_at_the_same_center() {
    let exponent_f = 0.751_487_389_6;
    let exponent_p = 0.387_094_240_3;
    let f = Cgto {
        angular: 3,
        nprim: 1,
        exponents: vec![exponent_f],
        coefficients: vec![acp_primitive_gaussian_normalization(3, exponent_f).unwrap()],
        gamma: 0.0,
    };
    let p = Cgto {
        angular: 1,
        nprim: 1,
        exponents: vec![exponent_p],
        coefficients: vec![acp_primitive_gaussian_normalization(1, exponent_p).unwrap()],
        gamma: 0.0,
    };

    let overlap = overlap_cgto(&f, &p, 0.0, &[0.0, 0.0, 0.0], 30.0);
    let max_abs = overlap.iter().map(|value| value.abs()).fold(0.0, Real::max);
    assert!(
        max_abs <= 1.0e-14,
        "same-center spherical f-p overlap must vanish, max={max_abs:.16e}"
    );
}

#[test]
fn gxtb_h0_adjacent_tables_match_extracted_x64_binary_sentinels() {
    assert_eq!(gxtb_xtb_param_data::NSHELL[0], 1);
    assert_eq!(gxtb_xtb_param_data::NSHELL[25], 3);

    assert_close(
        gxtb_xtb_param_data::H0_SELFENERGY[0][0],
        -0.2089753705,
        1.0e-14,
        "hydrogen H0 selfenergy",
    );
    assert_close(
        gxtb_xtb_param_data::H0_CN_SHIFT[7][1],
        0.0466200127,
        1.0e-14,
        "oxygen H0 CN shift",
    );
    assert_close(
        gxtb_xtb_param_data::H0_REFERENCE_OCC[25][2],
        6.72743286700438,
        1.0e-13,
        "iron H0 reference occupation",
    );
    assert_close(
        gxtb_xtb_param_data::H0_QVSZP_EXP_SCALE[5][1],
        1.3138642534,
        1.0e-14,
        "carbon q-vSZP exponent scale",
    );
    assert_close(
        gxtb_xtb_param_data::H0_DIAT_SCALE[25][2],
        4.5,
        1.0e-14,
        "iron H0 diatomic scale",
    );
    assert_close(
        gxtb_xtb_param_data::H0_SHPOLY2_GLOBAL[3],
        2.5,
        1.0e-14,
        "global H0 shell polynomial scale",
    );
}

fn charged_water_structure() -> Structure {
    let mut structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();
    structure.total_charge = 1.0;
    structure
}

fn oxide_fragment_structure() -> Structure {
    Structure::new(
        vec![Element::Iron, Element::Oxygen, Element::Oxygen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.95, 0.0, 0.0),
            Point3::new(-1.45, 2.50, 0.0),
        ],
    )
    .unwrap()
}

fn fe_o_pbc_structure() -> Structure {
    let a = 7.8;
    let lattice = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
    let mut structure = Structure::new(
        vec![Element::Iron, Element::Oxygen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.5 * a, 0.5 * a, 0.5 * a),
        ],
    )
    .unwrap()
    .with_lattice(lattice, PeriodicBoundary::Bulk);
    structure.num_unpaired = 4;
    structure
}

fn acp_recovery_basis(structure: &Structure) -> BasisSet {
    let atoms = structure
        .elements
        .iter()
        .map(|element| match element {
            Element::Hydrogen => vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![0.95],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
            Element::Oxygen => vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.45],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.82],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ],
            Element::Iron => vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![0.96],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.78],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 2,
                    nprim: 1,
                    exponents: vec![1.18],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ],
            other => panic!("unexpected element in ACP recovery fixture: {other:?}"),
        })
        .collect::<Vec<_>>();
    BasisSet::from_atom_cgtos(structure, atoms).unwrap()
}

fn explicit_prescf_state(
    model: &Model,
    structure: &Structure,
    translations: &Array2<Real>,
    coordination_numbers: &[Real],
    charges: &[Real],
) -> tb::xtb::gxtb::environment::AtomicEnvironment {
    let positions = model.positions_from_structure(structure).unwrap();
    model
        .pre_scf_state(
            positions.view(),
            translations.view(),
            CoordinationView {
                eeqbc: coordination_numbers,
                qvszp: coordination_numbers,
                internal: coordination_numbers,
                d4s_rev: coordination_numbers,
            },
            charges,
            charges,
        )
        .unwrap()
}

#[test]
fn finite_acp_projector_source_reassembles_h0_addition_for_charged_and_oxide_fixtures() {
    let fixtures = vec![
        (
            "charged water",
            charged_water_structure(),
            vec![1.65, 0.74, 0.78],
            vec![0.62, 0.19, 0.19],
        ),
        (
            "finite FeO2 oxide",
            oxide_fragment_structure(),
            vec![1.35, 1.02, 0.98],
            vec![1.10, -0.55, -0.55],
        ),
    ];

    for (label, structure, coordination_numbers, charges) in fixtures {
        let basis = acp_recovery_basis(&structure);
        let acp_model = AcpModel::new(AcpParameters::from_gxtb_tables()).unwrap();
        let source = acp_model
            .projector_source(&structure, &basis, &coordination_numbers)
            .unwrap();
        assert_eq!(source.nao(), basis.nao(), "{label} ACP overlap rows");
        assert_eq!(source.weights.len(), source.naux(), "{label} ACP weights");
        assert!(
            source.weights.iter().any(|value| value.abs() > 1.0e-14),
            "{label} ACP weights must not be all zero"
        );

        let overlap = source.materialize_overlap();
        let sparse_hamiltonian = source.hamiltonian().unwrap();
        let recontracted = acp_hamiltonian_from_weighted_overlap(
            overlap.view(),
            source.weights.as_slice().unwrap(),
        )
        .unwrap();
        assert_matrix_close(
            &sparse_hamiltonian,
            &recontracted,
            1.0e-12,
            &format!("{label} finite ACP source product"),
        );

        let model = Model::from_gxtb_tables(&structure).unwrap();
        let translations = array![[0.0, 0.0, 0.0]];
        let state = explicit_prescf_state(
            &model,
            &structure,
            &translations,
            &coordination_numbers,
            &charges,
        );
        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let one_electron = model
            .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_and_translations(
                &structure,
                &basis,
                integrals,
                &basis,
                &state,
                translations.view(),
            )
            .unwrap();

        assert_matrix_close(
            &one_electron.h_acp,
            &sparse_hamiltonian,
            1.0e-10,
            &format!("{label} H_ACP from finite projector source"),
        );
        let expected_one_electron =
            &(&one_electron.h_eht + &one_electron.h_h1_anisotropy) + &one_electron.h_acp;
        assert_matrix_close(
            &one_electron.hamiltonian,
            &expected_one_electron,
            1.0e-12,
            &format!("{label} H_EHT + H_H1_anisotropy + H_ACP addition"),
        );
        assert!(
            one_electron.h_acp.iter().any(|value| value.abs() > 1.0e-12),
            "{label} finite ACP branch should produce a nonzero H_ACP"
        );
    }
}

#[test]
fn gxtb_acp_default_eq80_source_is_generic_binary_cn_zero_scale() {
    let cases = vec![
        ("charged water", charged_water_structure()),
        ("finite FeO2 oxide", oxide_fragment_structure()),
    ];

    for (label, structure) in cases {
        let basis = acp_recovery_basis(&structure);
        let parameters = AcpParameters::from_gxtb_tables();
        assert_eq!(
            parameters.global.coefficient_cn_scale, 0.0,
            "{label}: released g-xTB ACP Eq.80 CN coefficient scale is binary-zero by default"
        );
        let model = AcpModel::new(parameters).unwrap();

        let low_cn = vec![0.5; structure.natoms];
        let high_cn = vec![3.5; structure.natoms];
        let low_source = model.projector_source(&structure, &basis, &low_cn).unwrap();
        let high_source = model
            .projector_source(&structure, &basis, &high_cn)
            .unwrap();

        let low_hamiltonian = low_source.hamiltonian().unwrap();
        let high_hamiltonian = high_source.hamiltonian().unwrap();
        assert_matrix_close(
            &low_hamiltonian,
            &high_hamiltonian,
            1.0e-12,
            &format!(
                "{label} ACP H matrix must be independent of CN when binary Eq.80 scale is zero"
            ),
        );

        let low_overlap = low_source.materialize_overlap();
        let reconstructed = acp_hamiltonian_from_weighted_overlap(
            low_overlap.view(),
            low_source
                .weights
                .as_slice()
                .expect("ACP test weights are contiguous"),
        )
        .unwrap();
        assert_matrix_close(
            &low_hamiltonian,
            &reconstructed,
            1.0e-12,
            &format!("{label} ACP Eq.78 contraction"),
        );
    }
}

#[test]
fn acp_fixed_density_gradient_matches_central_difference_for_charged_water() {
    let structure = charged_water_structure();
    let basis = acp_recovery_basis(&structure);
    let model = AcpModel::new(AcpParameters::from_gxtb_tables()).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let (coordination_numbers, dcndr, _) =
        gxtb_internal_coordination_numbers_with_derivatives(&structure, translations.view())
            .unwrap();

    let mut density = Array2::zeros((basis.nao(), basis.nao()));
    for row in 0..basis.nao() {
        density[[row, row]] = 0.4 + 0.05 * row as Real;
        for col in 0..row {
            let value = 0.01 * (row + col + 1) as Real;
            density[[row, col]] = value;
            density[[col, row]] = value;
        }
    }

    let analytic = model
        .fixed_density_gradient(
            &structure,
            &basis,
            &coordination_numbers,
            density.view(),
            dcndr.view(),
        )
        .unwrap();

    let energy_at = |displaced: Structure| -> Real {
        let (cn, _, _) =
            gxtb_internal_coordination_numbers_with_derivatives(&displaced, translations.view())
                .unwrap();
        let hamiltonian = model.hamiltonian(&displaced, &basis, &cn).unwrap();
        acp_energy(hamiltonian.view(), density.view()).unwrap()
    };

    let step = 1.0e-5;
    let mut max_error: Real = 0.0;
    let mut max_reference: Real = 0.0;
    for atom in 0..structure.natoms {
        for dir in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            plus.positions[atom][dir] += step;
            minus.positions[atom][dir] -= step;
            let numeric = (energy_at(plus) - energy_at(minus)) / (2.0 * step);
            max_error = max_error.max((analytic[[atom, dir]] - numeric).abs());
            max_reference = max_reference.max(numeric.abs());
        }
    }

    assert!(
        max_error < 5.0e-5,
        "ACP fixed-density gradient mismatch: max_error={max_error:.3e}, max_reference={max_reference:.3e}"
    );
}

#[test]
fn pbc_acp_default_is_binary_zero_gate_while_paper_gamma_contraction_remains_available() {
    let structure = fe_o_pbc_structure();
    let basis = acp_recovery_basis(&structure);
    let coordination_numbers = vec![1.75, 1.42];
    let charges = vec![0.85, -0.85];
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let a = structure.lattice.as_ref().unwrap().vectors[(0, 0)];
    let translations = array![
        [0.0, 0.0, 0.0],
        [a, 0.0, 0.0],
        [-a, 0.0, 0.0],
        [0.0, a, 0.0],
        [0.0, -a, 0.0],
        [0.0, 0.0, a],
        [0.0, 0.0, -a],
    ];
    let state = explicit_prescf_state(
        &model,
        &structure,
        &translations,
        &coordination_numbers,
        &charges,
    );

    assert_eq!(
        GxtbPbcAcpContraction::binary_for_structure(&structure),
        GxtbPbcAcpContraction::Binary3dStubZero
    );

    let binary_default = model
        .acp_hamiltonian_from_pre_scf_state_with_translations(
            &structure,
            &basis,
            &state,
            translations.view(),
        )
        .unwrap();
    assert!(
        binary_default.iter().all(|value| value.abs() == 0.0),
        "PBC ACP default must preserve recovered binary zero gate"
    );

    let paper_gamma = model
        .acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
            &structure,
            &basis,
            &state,
            translations.view(),
            GxtbPbcAcpContraction::SumOverlapThenContract,
        )
        .unwrap();
    assert!(
        paper_gamma.iter().any(|value| value.abs() > 1.0e-12),
        "paper/Gamma ACP contraction should remain available and nonzero"
    );
}

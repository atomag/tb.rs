use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::array;
use tblite::basis::r#type::Cgto;
use tblite::basis::BasisSet;
use tblite::integral::overlap::overlap_cgto;
use tblite::xtb::acp::{
    acp_energy_cn_derivative_from_weighted_overlap, acp_hamiltonian_from_overlap,
    acp_hamiltonian_from_weighted_overlap, acp_scaled_projector_coefficient,
    acp_scaled_projector_coefficient_cn_derivative, AcpChannelParameters, AcpElementParameters,
    AcpGlobalParameters, AcpModel, AcpParameters,
};
use tblite::xtb::gxtb_xtb_param_data;
use tblite::xtb::qvszp::qvszp_primitive_gaussian_normalization;

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual}, expected={expected}, tolerance={tolerance}"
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

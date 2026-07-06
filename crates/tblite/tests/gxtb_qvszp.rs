use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::array;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tblite::basis::r#type::Cgto;
use tblite::multicharge::eeqbc2025::{Eeqbc2025Model, Eeqbc2025Parameters, Eeqbc2025SolveInput};
use tblite::xtb::gxtb::{GxtbModel, GxtbPrescfInput};
use tblite::xtb::gxtb_xtb_param_data;
use tblite::xtb::qvszp::{
    gxtb_h0_qvszp_effective_charge_parameters, gxtb_qvszp_basis_table,
    gxtb_qvszp_effective_charge_parameters, parse_qvszp_basis_table, qvszp_coordination_numbers,
    qvszp_effective_charge, qvszp_effective_charge_derivatives, qvszp_effective_charges,
    qvszp_gxtb_contraction_coefficient, qvszp_gxtb_contraction_coefficients,
    qvszp_primitive_gaussian_normalization, qvszp_shell_normalization_factor,
    qvszp_standalone_scaling_factor, QvszpDescriptorState, QvszpEffectiveChargeParameters,
    QvszpStandaloneScalingParameters,
};

#[test]
fn qvszp_effective_charge_applies_binary_quadratic_and_cn_charge_terms() {
    let parameters = QvszpEffectiveChargeParameters {
        k0: 1.2,
        k1: -0.3,
        k2: 0.4,
        k3: -0.5,
    };

    let charge: Real = 0.25;
    let coordination_number: Real = 2.25;
    let eeqbc_charge: Real = -0.1;
    let actual = qvszp_effective_charge(charge, coordination_number, eeqbc_charge, parameters);
    let expected: Real = 1.2 * (charge - (-0.3) * charge * charge)
        + 0.4 * ((coordination_number + 1.0e-12).sqrt() - 1.0e-6)
        + (-0.5) * coordination_number * eeqbc_charge;

    assert!(
        (actual - expected).abs() < 1.0e-14,
        "q-vSZP qeff mismatch: actual={actual}, expected={expected}"
    );
}

#[test]
fn qvszp_effective_charge_derivatives_follow_binary_formula() {
    let parameters = QvszpEffectiveChargeParameters {
        k0: 1.2,
        k1: -0.3,
        k2: 0.4,
        k3: -0.5,
    };
    let charge: Real = 0.25;
    let coordination_number: Real = 2.25;
    let eeqbc_charge: Real = -0.1;

    let actual =
        qvszp_effective_charge_derivatives(charge, coordination_number, eeqbc_charge, parameters)
            .expect("q-vSZP derivative inputs are valid");

    assert_close(
        actual.charge,
        parameters.k0 * (1.0 - 2.0 * parameters.k1 * charge),
        1.0e-15,
        "dqeff/dq",
    );
    assert_close(
        actual.coordination_number,
        0.5 * parameters.k2 / (coordination_number + 1.0e-12).sqrt() + parameters.k3 * eeqbc_charge,
        1.0e-15,
        "dqeff/dCN",
    );
    assert_close(
        actual.eeqbc_charge,
        parameters.k3 * coordination_number,
        1.0e-15,
        "dqeff/dq_EEQBC",
    );

    let step = 1.0e-6;
    let finite_charge =
        (qvszp_effective_charge(charge + step, coordination_number, eeqbc_charge, parameters)
            - qvszp_effective_charge(charge - step, coordination_number, eeqbc_charge, parameters))
            / (2.0 * step);
    let finite_cn =
        (qvszp_effective_charge(charge, coordination_number + step, eeqbc_charge, parameters)
            - qvszp_effective_charge(charge, coordination_number - step, eeqbc_charge, parameters))
            / (2.0 * step);
    let finite_eeqbc =
        (qvszp_effective_charge(charge, coordination_number, eeqbc_charge + step, parameters)
            - qvszp_effective_charge(charge, coordination_number, eeqbc_charge - step, parameters))
            / (2.0 * step);

    assert_close(
        actual.charge,
        finite_charge,
        1.0e-10,
        "finite diff dqeff/dq",
    );
    assert_close(
        actual.coordination_number,
        finite_cn,
        1.0e-10,
        "finite diff dqeff/dCN",
    );
    assert_close(
        actual.eeqbc_charge,
        finite_eeqbc,
        1.0e-10,
        "finite diff dqeff/dq_EEQBC",
    );
}

#[test]
fn qvszp_effective_charge_matches_arm64_get_qeff_formula() {
    let cases = [
        (
            QvszpEffectiveChargeParameters {
                k0: 1.0,
                k1: 0.0118176989,
                k2: 0.3137107221,
                k3: 0.1795566137,
            },
            -0.33341855227710043,
            1.0417325062067428,
            -0.07690875892375719,
            "O normal q-vSZP",
        ),
        (
            QvszpEffectiveChargeParameters {
                k0: 1.0,
                k1: 0.2272460655,
                k2: 0.4237989919,
                k3: -0.1482235383,
            },
            0.1667092761385502,
            0.5208662531033714,
            0.45338274732884193,
            "H normal q-vSZP",
        ),
        (
            QvszpEffectiveChargeParameters {
                k0: 0.776861648,
                k1: 0.0118176989,
                k2: 0.1734468897676697,
                k3: -0.13240985814388842,
            },
            -0.33341855227710043,
            1.0417325062067428,
            -0.03702146994098871,
            "O H0 q-vSZP",
        ),
        (
            QvszpEffectiveChargeParameters {
                k0: 0.7401773802,
                k1: 0.2272460655,
                k2: 0.2597680912355576,
                k3: 0.0002871218891349321,
            },
            0.1667092761385502,
            0.5208662531033714,
            0.3062218254099106,
            "H H0 q-vSZP",
        ),
    ];

    for (parameters, charge, coordination_number, expected, label) in cases {
        let actual = qvszp_effective_charge(charge, coordination_number, charge, parameters);
        assert_close(actual, expected, 2.0e-14, label);
    }
}

#[test]
fn gxtb_qvszp_effective_charge_parameters_use_ref_basis_tables() {
    let parameters = gxtb_qvszp_effective_charge_parameters();

    assert_eq!(parameters.len(), 103);
    assert_close(parameters[0].k0, 1.0, 1.0e-14, "H q-vSZP k0");
    assert_close(
        parameters[0].k1,
        0.22724606550000001,
        1.0e-14,
        "H q-vSZP k1",
    );
    assert_close(
        parameters[0].k2,
        0.42379899189999998,
        1.0e-14,
        "H q-vSZP k2",
    );
    assert_close(
        parameters[0].k3,
        -0.14822353830000001,
        1.0e-14,
        "H q-vSZP k3",
    );
    assert_close(parameters[7].k0, 1.0, 1.0e-14, "O q-vSZP k0");
    assert_close(parameters[7].k1, 0.0118176989, 1.0e-14, "O q-vSZP k1");
    assert_close(
        parameters[7].k2,
        0.31371072210000001,
        1.0e-14,
        "O q-vSZP k2",
    );
    assert_close(
        parameters[7].k3,
        0.17955661370000001,
        1.0e-14,
        "O q-vSZP k3",
    );

    let actual = qvszp_effective_charge(0.25, 2.25, -0.1, parameters[0]);
    let expected = 0.25 - 0.22724606550000001 * 0.25 * 0.25
        + 0.42379899189999998 * ((2.25 + 1.0e-12_f64).sqrt() - 1.0e-6)
        + (-0.14822353830000001) * 2.25 * -0.1;
    assert_close(
        actual,
        expected,
        1.0e-14,
        "H q-vSZP qeff from extracted table",
    );
}

#[test]
fn qvszp_effective_charges_index_parameters_by_atomic_number() {
    let mut parameters = vec![QvszpEffectiveChargeParameters::default(); 8];
    parameters[0] = QvszpEffectiveChargeParameters {
        k0: 1.0,
        k1: 0.5,
        k2: 0.25,
        k3: 2.0,
    };
    parameters[7] = QvszpEffectiveChargeParameters {
        k0: 0.75,
        k1: -0.2,
        k2: 0.1,
        k3: -0.4,
    };

    let qeff = qvszp_effective_charges(
        &[1, 8],
        &[0.2, -0.3],
        &[4.0, 9.0],
        &[0.05, -0.1],
        &parameters,
    )
    .unwrap();

    let expected_h = 1.0 * (0.2 - 0.5 * 0.2 * 0.2)
        + 0.25 * ((4.0 + 1.0e-12_f64).sqrt() - 1.0e-6)
        + 2.0 * 4.0 * 0.05;
    let expected_o = 0.75 * (-0.3 - (-0.2) * 0.09)
        + 0.1 * ((9.0 + 1.0e-12_f64).sqrt() - 1.0e-6)
        + (-0.4 * 9.0 * -0.1);

    assert_eq!(qeff.len(), 2);
    assert!((qeff[0] - expected_h).abs() < 1.0e-14);
    assert!((qeff[1] - expected_o).abs() < 1.0e-14);
}

#[test]
fn h0_qvszp_parameters_scale_only_paper_selected_terms() {
    let base = QvszpEffectiveChargeParameters {
        k0: 1.2,
        k1: -0.3,
        k2: 0.4,
        k3: -0.5,
    };

    let actual = gxtb_h0_qvszp_effective_charge_parameters(8, base)
        .expect("scale O q-vSZP parameters for H0");

    assert_close(
        actual.k0,
        base.k0 * gxtb_xtb_param_data::H0_QVSZP_K0_SCALE[7],
        1.0e-14,
        "H0 q-vSZP k0 scale",
    );
    assert_close(actual.k1, base.k1, 1.0e-14, "H0 q-vSZP k1 unchanged");
    assert_close(
        actual.k2,
        base.k2 * gxtb_xtb_param_data::H0_QVSZP_K2_SCALE[7],
        1.0e-14,
        "H0 q-vSZP k2 scale",
    );
    assert_close(
        actual.k3,
        base.k3 * gxtb_xtb_param_data::H0_QVSZP_K3_SCALE[7],
        1.0e-14,
        "H0 q-vSZP k3 scale",
    );
    assert!(gxtb_h0_qvszp_effective_charge_parameters(0, base).is_err());
}

#[test]
fn qvszp_effective_charges_reject_invalid_inputs() {
    let parameters = vec![QvszpEffectiveChargeParameters::default(); 1];

    assert!(qvszp_effective_charges(&[1], &[0.0], &[-1.0], &[0.0], &parameters).is_err());
    assert!(qvszp_effective_charges(&[2], &[0.0], &[0.0], &[0.0], &parameters).is_err());
    assert!(qvszp_effective_charges(&[1], &[0.0, 0.1], &[0.0], &[0.0], &parameters).is_err());
}

#[test]
fn h0_qvszp_shells_scale_exponents_and_remove_polarization_functions() {
    let table = parse_qvszp_basis_table(FULL_QVSZP_LIGHT_ELEMENT_TEST_TABLE)
        .expect("parse synthetic full q-vSZP light-element table");
    let qeff = -0.23;

    let hydrogen = table
        .gxtb_h0_element_shells(1, qeff)
        .expect("H H0-adapted q-vSZP shells");
    let full_hydrogen = table.element(1).expect("full H q-vSZP basis");
    assert_eq!(
        full_hydrogen
            .shells
            .iter()
            .map(|shell| shell.angular)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(hydrogen.len(), 1, "H p polarization shell must be removed");
    assert_eq!(hydrogen[0].angular, 0);
    assert_close(
        hydrogen[0].primitives[0].exponent,
        full_hydrogen.shells[0].primitives[0].exponent
            * gxtb_xtb_param_data::H0_QVSZP_EXP_SCALE[0][0],
        1.0e-12,
        "H0 H s exponent scale",
    );
    assert_close(
        hydrogen[0].primitives[0].coefficient,
        (full_hydrogen.shells[0].primitives[0].coefficient
            + qeff * full_hydrogen.shells[0].primitives[0].charge_coefficient)
            * qvszp_primitive_gaussian_normalization(
                full_hydrogen.shells[0].angular,
                full_hydrogen.shells[0].primitives[0].exponent
                    * gxtb_xtb_param_data::H0_QVSZP_EXP_SCALE[0][0],
            )
            .unwrap(),
        1.0e-14,
        "H0 H s primitive-normalized coefficient",
    );

    let oxygen = table
        .gxtb_h0_element_shells(8, qeff)
        .expect("O H0-adapted q-vSZP shells");
    let full_oxygen = table.element(8).expect("full O q-vSZP basis");
    assert_eq!(
        full_oxygen
            .shells
            .iter()
            .map(|shell| shell.angular)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(oxygen.len(), 2, "O d polarization shell must be removed");
    assert_eq!(oxygen[1].angular, 1);
    assert_close(
        oxygen[1].primitives[0].exponent,
        full_oxygen.shells[1].primitives[0].exponent
            * gxtb_xtb_param_data::H0_QVSZP_EXP_SCALE[7][1],
        1.0e-12,
        "H0 O p exponent scale",
    );
}

#[test]
fn h0_qvszp_coefficients_match_decoded_binary_primitive_normalization() {
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
            .expect("basisq_gxtb should be readable"),
    )
    .expect("parse g-xTB q-vSZP table");

    let h0_h_neutral = table
        .gxtb_h0_element_shells(1, 0.0)
        .expect("H H0-adapted q-vSZP shells");
    let h0_h_shifted = table
        .gxtb_h0_element_shells(1, 0.73)
        .expect("H H0-adapted q-vSZP shells with nonzero qeff");
    let h0_o = table
        .gxtb_h0_element_shells(8, 0.0)
        .expect("O H0-adapted q-vSZP shells");

    let h = table.element(1).expect("H q-vSZP basis");
    let o = table.element(8).expect("O q-vSZP basis");
    let cases = [
        (
            h,
            &h0_h_neutral,
            0,
            0,
            0.051598642424087099,
            "decoded H s first",
        ),
        (
            h,
            &h0_h_neutral,
            0,
            7,
            0.038731931331252370,
            "decoded H s last",
        ),
        (o, &h0_o, 0, 0, -1.1355455453403607, "decoded O s first"),
        (o, &h0_o, 1, 0, 3.1744607239317491, "decoded O p first"),
        (o, &h0_o, 1, 5, 0.038027124502690336, "decoded O p last"),
    ];

    for (element, adapted, shell_idx, primitive_idx, decoded, label) in cases {
        let shell = &element.shells[shell_idx];
        let primitive = &shell.primitives[primitive_idx];
        let exponent = primitive.exponent
            * gxtb_xtb_param_data::H0_QVSZP_EXP_SCALE[element.atomic_number - 1][shell_idx];
        let expected = primitive.coefficient
            * qvszp_primitive_gaussian_normalization(shell.angular, exponent).unwrap();
        assert_close(
            adapted[shell_idx].primitives[primitive_idx].exponent,
            exponent,
            1.0e-12,
            label,
        );
        assert_close(expected, decoded, 1.0e-12, label);
        assert_close(
            adapted[shell_idx].primitives[primitive_idx].coefficient,
            decoded,
            1.0e-12,
            label,
        );
    }

    for (iprim, primitive) in h.shells[0].primitives.iter().enumerate() {
        let exponent = primitive.exponent * gxtb_xtb_param_data::H0_QVSZP_EXP_SCALE[0][0];
        let expected = (primitive.coefficient + 0.73 * primitive.charge_coefficient)
            * qvszp_primitive_gaussian_normalization(h.shells[0].angular, exponent).unwrap();
        assert_close(
            h0_h_shifted[0].primitives[iprim].coefficient,
            expected,
            1.0e-14,
            "H0 H coefficients retain the q-vSZP linear qeff dependency before overlap_cgto",
        );
    }
}

#[test]
fn h0_qvszp_descriptor_state_materializes_binary_callback_coefficients() {
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
            .expect("basisq_gxtb should be readable"),
    )
    .expect("parse g-xTB q-vSZP table");

    let oxygen = table
        .gxtb_h0_element_shell_descriptors(8)
        .expect("O H0 q-vSZP descriptors");
    let hydrogen = table
        .gxtb_h0_element_shell_descriptors(1)
        .expect("H H0 q-vSZP descriptors");
    let normal_oxygen = table
        .gxtb_element_shell_descriptors(8)
        .expect("normal O q-vSZP descriptors");

    let overlap_o = QvszpDescriptorState {
        effective_charge: -0.03702146994098871,
        normalization: 1.1824487781924267,
        normalization_derivative: 0.045465854370721,
    };
    let overlap_h = QvszpDescriptorState {
        effective_charge: 0.3062218254099106,
        normalization: 0.5975241203560478,
        normalization_derivative: 0.1272014444471808,
    };
    let multipole_o = QvszpDescriptorState {
        effective_charge: -0.07690875892375719,
        normalization: 1.1806348695476747,
        normalization_derivative: 0.045485599542462334,
    };

    let oxygen_s_overlap = oxygen[0]
        .materialized_coefficients(overlap_o)
        .expect("materialize O(s) overlap coefficients");
    let oxygen_p_overlap = oxygen[1]
        .materialized_coefficients(QvszpDescriptorState {
            normalization: 0.6325434351211138,
            normalization_derivative: 0.03808697473148575,
            ..overlap_o
        })
        .expect("materialize O(p) overlap coefficients");
    let hydrogen_s_overlap = hydrogen[0]
        .materialized_coefficients(overlap_h)
        .expect("materialize H(s) overlap coefficients");
    let oxygen_s_multipole = normal_oxygen[0]
        .materialized_coefficients(multipole_o)
        .expect("materialize O(s) multipole coefficients");
    let computed_overlap_o = oxygen[0]
        .normalization_state(overlap_o.effective_charge)
        .expect("compute O(s) H0 overlap descriptor normalization");
    let computed_overlap_h = hydrogen[0]
        .normalization_state(overlap_h.effective_charge)
        .expect("compute H(s) H0 overlap descriptor normalization");
    let computed_multipole_o = normal_oxygen[0]
        .normalization_state(multipole_o.effective_charge)
        .expect("compute O(s) normal descriptor normalization");

    for (idx, &expected) in [-1.3426343930911839, 1.1402195984456169, 0.30141628011062471]
        .iter()
        .enumerate()
    {
        assert_close(
            oxygen_s_overlap[idx],
            expected,
            2.0e-12,
            "binary H0 overlap O(s) materialized coefficient",
        );
    }
    for (idx, &expected) in [2.0030395668688263, 2.4355527380660207, 1.7729375164291219]
        .iter()
        .enumerate()
    {
        assert_close(
            oxygen_p_overlap[idx],
            expected,
            2.0e-12,
            "binary H0 overlap O(p) materialized coefficient",
        );
    }
    for (idx, &expected) in [
        0.036515103352322935,
        0.063899161321904971,
        0.11411514905589239,
    ]
    .iter()
    .enumerate()
    {
        assert_close(
            hydrogen_s_overlap[idx],
            expected,
            2.0e-12,
            "binary H0 overlap H(s) materialized coefficient",
        );
    }
    assert_close(
        oxygen_s_multipole[0],
        -1.3130238995987369,
        2.0e-12,
        "binary H0-adjacent multipole O(s) materialized coefficient",
    );
    assert_close(
        computed_overlap_o.normalization,
        overlap_o.normalization,
        2.0e-12,
        "binary H0 overlap O(s) descriptor normalization",
    );
    assert_close(
        computed_overlap_h.normalization,
        overlap_h.normalization,
        2.0e-12,
        "binary H0 overlap H(s) descriptor normalization",
    );
    assert_close(
        computed_multipole_o.normalization,
        multipole_o.normalization,
        2.0e-12,
        "binary normal q-vSZP O(s) descriptor normalization",
    );
    assert!(
        (oxygen_s_multipole[0] - oxygen_s_overlap[0]).abs() > 1.0e-2,
        "H0 q-vSZP descriptor and callback state are path-specific"
    );
}

#[test]
fn standalone_scaling_factor_matches_ref_qvszp_fortran_expression() {
    let basis_file = workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb");
    let h = read_scaling_parameters(&basis_file, 1);
    let o = read_scaling_parameters(&basis_file, 8);
    let cases = [
        (0.2, 0.81, h),
        (-0.35, 2.25, o),
        (0.0, 0.0, h),
        (0.7, 4.0, o),
    ];
    let fortran = evaluate_fortran_standalone_scaling(&cases);

    for (idx, ((charge, cn, parameters), expected)) in cases.iter().zip(fortran.iter()).enumerate()
    {
        let actual = qvszp_standalone_scaling_factor(*charge, *cn, *parameters);
        assert!(
            (actual - expected).abs() < 2.0e-13,
            "case {idx} q-vSZP standalone scaling mismatch: actual={actual}, fortran={expected}"
        );
    }
}

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

#[test]
fn parses_real_qvszp_gxtb_basis_table() {
    let basis_file = workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb");
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(&basis_file).expect("basisq_gxtb should be readable"),
    )
    .expect("parse real q-vSZP gxtb basis table");

    let h = table.element(1).expect("H q-vSZP basis");
    assert_eq!(h.atomic_number, 1);
    assert_eq!(h.shells.len(), 1);
    assert_eq!(h.shells[0].angular, 0);
    assert_eq!(h.shells[0].primitives.len(), 8);
    assert!((h.scaling.sqrt_cn - 0.423798991900).abs() < 1.0e-12);
    assert!((h.scaling.charge_squared - 0.227246065500).abs() < 1.0e-12);
    assert!((h.scaling.cn_charge + 0.148223538300).abs() < 1.0e-12);
    assert!((h.shells[0].primitives[0].exponent - 337.005012218500).abs() < 1.0e-12);
    assert!((h.shells[0].primitives[0].coefficient - 0.000879795140).abs() < 1.0e-14);
    assert!((h.shells[0].primitives[0].charge_coefficient - 0.000529639723).abs() < 1.0e-14);

    let o = table.element(8).expect("O q-vSZP basis");
    assert_eq!(o.shells.len(), 2);
    assert_eq!(o.shells[0].angular, 0);
    assert_eq!(o.shells[1].angular, 1);
    assert_eq!(o.shells[1].primitives.len(), 6);
}

#[test]
fn generated_gxtb_qvszp_basis_table_matches_source_for_all_supported_elements() {
    let basis_file = workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb");
    let parsed = parse_qvszp_basis_table(
        &fs::read_to_string(&basis_file).expect("basisq_gxtb should be readable"),
    )
    .expect("parse real q-vSZP gxtb basis table");
    let generated = gxtb_qvszp_basis_table();

    assert_eq!(generated.elements.len(), 103);
    assert_eq!(generated, parsed);
    assert_eq!(
        generated
            .elements
            .iter()
            .map(|element| element.atomic_number)
            .collect::<Vec<_>>(),
        (1..=103).collect::<Vec<_>>()
    );
}

#[test]
fn adapted_qvszp_coefficients_use_ref_qvszp_formula_and_real_table() {
    let basis_file = workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb");
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(&basis_file).expect("basisq_gxtb should be readable"),
    )
    .expect("parse real q-vSZP gxtb basis table");

    let charge = -0.35;
    let coordination_number = 2.25;
    let adapted = table
        .adapted_element_shells(8, charge, coordination_number)
        .expect("adapt O q-vSZP shells");
    let oxygen = table.element(8).expect("O q-vSZP basis");
    let scale = qvszp_standalone_scaling_factor(charge, coordination_number, oxygen.scaling);
    let primitive = &oxygen.shells[1].primitives[5];
    let expected = primitive.coefficient + scale * primitive.charge_coefficient;

    assert_eq!(adapted.len(), oxygen.shells.len());
    assert_eq!(adapted[1].angular, 1);
    assert!((adapted[1].primitives[5].exponent - primitive.exponent).abs() < 1.0e-14);
    assert!(
        (adapted[1].primitives[5].coefficient - expected).abs() < 1.0e-14,
        "adapted q-vSZP coefficient mismatch: actual={}, expected={expected}",
        adapted[1].primitives[5].coefficient
    );
}

#[test]
fn gxtb_qvszp_coefficients_match_source_descriptor_update() {
    let qeff = 0.37;
    let normalization = 1.25;
    let base = [0.1, -0.2, 0.4];
    let qcoeff = [0.5, 0.25, -0.75];
    let actual = qvszp_gxtb_contraction_coefficients(&base, &qcoeff, qeff, normalization)
        .expect("compute g-xTB q-vSZP coefficients");

    for i in 0..base.len() {
        let expected = normalization * (base[i] + qeff * qcoeff[i]);
        assert!(
            (actual[i] - expected).abs() < 1.0e-14,
            "g-xTB q-vSZP coefficient {i} mismatch: actual={}, expected={expected}",
            actual[i]
        );
    }

    let scalar = qvszp_gxtb_contraction_coefficient(base[1], qcoeff[1], qeff, normalization);
    assert!((scalar - actual[1]).abs() < 1.0e-14);
    assert!(qvszp_gxtb_contraction_coefficients(&base, &qcoeff[..2], qeff, normalization).is_err());
}

#[test]
fn gxtb_qvszp_normalized_shells_match_existing_cgto_normalization() {
    let basis_file = workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb");
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(&basis_file).expect("basisq_gxtb should be readable"),
    )
    .expect("parse real q-vSZP gxtb basis table");
    let qeff = -0.23;
    let normalized = table
        .gxtb_normalized_element_shells(8, qeff)
        .expect("normalized O g-xTB q-vSZP shells");
    let oxygen = table.element(8).expect("O q-vSZP basis");
    let shell = &oxygen.shells[1];
    let unnormalized = shell
        .primitives
        .iter()
        .map(|primitive| primitive.coefficient + qeff * primitive.charge_coefficient)
        .collect::<Vec<_>>();
    let exponents = shell
        .primitives
        .iter()
        .map(|primitive| primitive.exponent)
        .collect::<Vec<_>>();
    let factor =
        qvszp_shell_normalization_factor(shell.angular, &exponents, &unnormalized).unwrap();
    let mut cgto = Cgto {
        angular: shell.angular,
        nprim: shell.primitives.len(),
        exponents,
        coefficients: unnormalized.clone(),
        gamma: 0.0,
    };
    cgto.normalize();

    for i in 0..shell.primitives.len() {
        let expected = unnormalized[i] * factor;
        assert!((normalized[1].primitives[i].coefficient - expected).abs() < 1.0e-14);
        assert!((normalized[1].primitives[i].coefficient - cgto.coefficients[i]).abs() < 1.0e-14);
    }
}

#[test]
fn lowers_gxtb_qvszp_shells_into_existing_basis_set() {
    let basis_file = workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb");
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(&basis_file).expect("basisq_gxtb should be readable"),
    )
    .expect("parse real q-vSZP gxtb basis table");
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.4, 1.1),
            Point3::new(0.0, -1.4, 1.1),
        ],
    )
    .unwrap();
    let qeff = [-0.21, 0.13, 0.41];

    let basis = table
        .gxtb_basis_set(&structure, &qeff)
        .expect("lower q-vSZP shells into BasisSet");

    assert_eq!(basis.atomic_numbers, vec![8, 1, 1]);
    assert_eq!(basis.atom_types, vec![0, 1, 2]);
    assert_eq!(basis.nsh_at, vec![2, 1, 1]);
    assert_eq!(basis.nsh, 4);
    assert_eq!(basis.nao, 6);
    assert_eq!(basis.nao_sh, vec![1, 3, 1, 1]);
    assert_eq!(basis.ish_at, vec![0, 2, 3]);
    assert_eq!(basis.ao2at, vec![0, 0, 0, 0, 1, 2]);

    let oxygen_shells = basis.get_atom_shells(0);
    assert_eq!(oxygen_shells.len(), 2);
    assert_eq!(oxygen_shells[1].cgto.angular, 1);
    assert_eq!(oxygen_shells[1].nfunc, 3);

    let h1 = basis.get_atom_shells(1);
    let h2 = basis.get_atom_shells(2);
    assert_eq!(h1.len(), 1);
    assert_eq!(h2.len(), 1);
    assert_ne!(
        h1[0].cgto.coefficients[0], h2[0].cgto.coefficients[0],
        "atom-specific qeff values must produce atom-specific q-vSZP CGTOs"
    );

    let expected_o = table.gxtb_normalized_element_shells(8, qeff[0]).unwrap();
    assert!(
        (oxygen_shells[1].cgto.coefficients[5] - expected_o[1].primitives[5].coefficient).abs()
            < 1.0e-14
    );

    assert!(table.gxtb_basis_set(&structure, &qeff[..2]).is_err());
}

#[test]
fn solved_eeqbc_state_feeds_gxtb_qvszp_basis_lowering() {
    let basis_file = workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb");
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(&basis_file).expect("basisq_gxtb should be readable"),
    )
    .expect("parse real q-vSZP gxtb basis table");
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.4, 1.1),
            Point3::new(0.0, -1.4, 1.1),
        ],
    )
    .unwrap();
    let positions = array![[0.0, 0.0, 0.0], [0.0, 1.4, 1.1], [0.0, -1.4, 1.1]];
    let translations = array![[0.0, 0.0, 0.0]];
    let eeqbc_model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let mut eeqbc_cache = eeqbc_model.new_cache();
    eeqbc_model
        .solve_charges(
            Eeqbc2025SolveInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &Eeqbc2025Parameters::multicharge_2025(),
            &mut eeqbc_cache,
        )
        .unwrap();

    let mut qparams = vec![QvszpEffectiveChargeParameters::default(); 8];
    qparams[0] = QvszpEffectiveChargeParameters {
        k0: 1.0,
        k1: 0.05,
        k2: 0.1,
        k3: -0.2,
    };
    qparams[7] = QvszpEffectiveChargeParameters {
        k0: 0.8,
        k1: -0.03,
        k2: 0.2,
        k3: 0.15,
    };

    let basis = table
        .gxtb_basis_set_from_state(
            &structure,
            eeqbc_cache.charges.as_slice().unwrap(),
            eeqbc_cache.coordination_numbers.as_slice().unwrap(),
            eeqbc_cache.charges.as_slice().unwrap(),
            &qparams,
        )
        .expect("lower q-vSZP basis from solved EEQBC state");
    let qeff = qvszp_effective_charges(
        &[8, 1, 1],
        eeqbc_cache.charges.as_slice().unwrap(),
        eeqbc_cache.coordination_numbers.as_slice().unwrap(),
        eeqbc_cache.charges.as_slice().unwrap(),
        &qparams,
    )
    .unwrap();
    let direct = table
        .gxtb_basis_set(&structure, qeff.as_slice().unwrap())
        .expect("direct q-vSZP lowering from qeff");

    assert_eq!(basis.nsh, direct.nsh);
    assert_eq!(basis.nao, direct.nao);
    assert_eq!(basis.atom_types, direct.atom_types);
    for iat in 0..structure.natoms {
        let actual_shells = basis.get_atom_shells(iat);
        let expected_shells = direct.get_atom_shells(iat);
        assert_eq!(actual_shells.len(), expected_shells.len());
        for (actual, expected) in actual_shells.iter().zip(expected_shells.iter()) {
            assert_eq!(actual.cgto.angular, expected.cgto.angular);
            assert_eq!(actual.cgto.exponents, expected.cgto.exponents);
            for (a, e) in actual
                .cgto
                .coefficients
                .iter()
                .zip(expected.cgto.coefficients.iter())
            {
                assert!((a - e).abs() < 1.0e-14);
            }
        }
    }
}

#[test]
fn qvszp_coordination_numbers_match_ref_ncoord_basq_water() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();

    let actual = qvszp_coordination_numbers(&structure).expect("compute q-vSZP CN");
    let expected = evaluate_fortran_qvszp_coordination_numbers(&structure);

    assert_eq!(actual.len(), expected.len());
    for (iat, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (actual - expected).abs() < 2.0e-14,
            "atom {iat} q-vSZP CN mismatch: actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn source_qvszp_prescf_handoff_matches_binary_water_fixture() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();
    model
        .solve_eeqbc2025(
            GxtbPrescfInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &mut cache,
        )
        .unwrap();
    let d4s_rev_cn = [0.0, 0.0, 0.0];

    let state = model
        .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
            &structure,
            translations.view(),
            &d4s_rev_cn,
            &cache,
        )
        .expect("build pre-SCF q-vSZP state from source-backed producers");

    let expected_qvszp_charges = [-0.2902287581598819, 0.14511437907994093, 0.1451143790799409];
    let expected_qvszp_cn = [1.0417325062067428, 0.5208662531033714, 0.5208662531033714];
    let expected_normal = [
        -0.025322003421983853,
        0.43498530599784824,
        0.4349853059978482,
    ];
    let expected_h0 = [
        -0.00917910333684939,
        0.29136718277629103,
        0.29136718277629103,
    ];

    for (iat, (&actual, &expected)) in state
        .qvszp_charges()
        .iter()
        .zip(expected_qvszp_charges.iter())
        .enumerate()
    {
        assert_close(
            actual,
            expected,
            2.0e-14,
            &format!("atom {iat} binary EEQBC q-vSZP charge handoff"),
        );
    }
    for (iat, (&actual, &expected)) in state
        .coordination_numbers()
        .qvszp()
        .iter()
        .zip(expected_qvszp_cn.iter())
        .enumerate()
    {
        assert_close(
            actual,
            expected,
            2.0e-14,
            &format!("atom {iat} binary q-vSZP CN channel"),
        );
    }
    for (iat, (&actual, &expected)) in state
        .qvszp_effective_charges()
        .iter()
        .zip(expected_normal.iter())
        .enumerate()
    {
        assert_close(
            actual,
            expected,
            2.0e-14,
            &format!("atom {iat} normal binary get_qeff"),
        );
    }
    for (iat, (&actual, &expected)) in state
        .h0_qvszp_effective_charges()
        .iter()
        .zip(expected_h0.iter())
        .enumerate()
    {
        assert_close(
            actual,
            expected,
            2.0e-14,
            &format!("atom {iat} H0 binary get_qeff"),
        );
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/tblite should be two levels below workspace root")
        .to_path_buf()
}

const FULL_QVSZP_LIGHT_ELEMENT_TEST_TABLE: &str = r#"
*
  1      0.423798991900      0.227246065500     -0.148223538300
           8 s
    337.005012218500      0.000879795140      0.000529639723
     53.310531051500      0.006917416526      0.001149545963
     12.208253481400      0.034245408476      0.016233460796
      3.418826909800      0.143386442786      0.042006873944
      1.108790125800      0.386719184972      0.197553361888
      0.478717798300      0.505046100202      0.000287838095
      0.212137087700      0.651854283196      0.000158775612
      0.069058108600      0.385592605553     -0.871138655487
           1 p
      0.400000000000      1.000000000000      0.000000000000
*
*
  8      0.313710722100      0.011817698900      0.179556613700
           6 s
      3.483594943100     -0.612049722250     -0.001108735200
      2.859865764400      0.602769917350      0.003814362200
      0.740681029000      0.439129658936      0.008980407401
      0.344926919200      0.215004797518      0.001262310300
      0.261978532900      0.128136927211      0.001008639900
      0.094616350400      0.081133050007     -0.064872880105
           6 p
     37.641471325500      0.017675587301      0.001175714700
      9.713088561700      0.116799288010      0.006114813801
      3.137177147600      0.349787505429      0.034481943203
      1.121380516200      0.612992037051      0.036592622203
      0.398077926500      0.643859539254      0.001278048100
      0.123047771000      0.270887166923     -0.271302489723
           1 d
      0.700000000000      1.000000000000      0.000000000000
*
*
"#;

fn read_scaling_parameters(path: &Path, atomic_number: usize) -> QvszpStandaloneScalingParameters {
    for line in fs::read_to_string(path)
        .expect("basisq_gxtb should be readable")
        .lines()
    {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.len() == 4 && fields[0].parse::<usize>().ok() == Some(atomic_number) {
            return QvszpStandaloneScalingParameters {
                sqrt_cn: fields[1].parse().expect("sqrt(CN) scaling parameter"),
                charge_squared: fields[2].parse().expect("q^2 scaling parameter"),
                cn_charge: fields[3].parse().expect("CN*q scaling parameter"),
            };
        }
    }
    panic!("missing q-vSZP scaling parameters for atomic number {atomic_number}");
}

fn evaluate_fortran_standalone_scaling(
    cases: &[(Real, Real, QvszpStandaloneScalingParameters)],
) -> Vec<Real> {
    let gfortran = std::env::var("GFORTRAN").unwrap_or_else(|_| "gfortran".to_string());
    let tmp = std::env::temp_dir().join(format!("ctb-qvszp-fortran-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("create q-vSZP Fortran parity temp dir");
    let source = tmp.join("qvszp_scaling.f90");
    let exe = tmp.join("qvszp_scaling");
    fs::write(&source, fortran_scaling_program(cases)).expect("write q-vSZP Fortran harness");

    let compile = Command::new(&gfortran)
        .arg(&source)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("run gfortran for q-vSZP parity");
    assert!(
        compile.status.success(),
        "gfortran failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&compile.stdout),
        String::from_utf8_lossy(&compile.stderr)
    );

    let output = Command::new(&exe)
        .output()
        .expect("run q-vSZP Fortran parity harness");
    assert!(
        output.status.success(),
        "q-vSZP Fortran harness failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .map(|value| value.parse().expect("Fortran q-vSZP scaling value"))
        .collect()
}

fn evaluate_fortran_qvszp_coordination_numbers(structure: &Structure) -> Vec<Real> {
    let gfortran = std::env::var("GFORTRAN").unwrap_or_else(|_| "gfortran".to_string());
    let tmp = std::env::temp_dir().join(format!("ctb-qvszp-cn-fortran-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("create q-vSZP CN Fortran parity temp dir");
    let source = tmp.join("qvszp_cn.f90");
    let exe = tmp.join("qvszp_cn");
    fs::write(&source, fortran_qvszp_cn_program(structure))
        .expect("write q-vSZP CN Fortran harness");

    let compile = Command::new(&gfortran)
        .arg(&source)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("run gfortran for q-vSZP CN parity");
    assert!(
        compile.status.success(),
        "gfortran failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&compile.stdout),
        String::from_utf8_lossy(&compile.stderr)
    );

    let output = Command::new(&exe)
        .output()
        .expect("run q-vSZP CN Fortran parity harness");
    assert!(
        output.status.success(),
        "q-vSZP CN Fortran harness failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .map(|value| value.parse().expect("Fortran q-vSZP CN value"))
        .collect()
}

fn fortran_qvszp_cn_program(structure: &Structure) -> String {
    let mut lines = vec![
        "program qvszp_cn".to_string(),
        "  implicit none".to_string(),
        "  integer, parameter :: wp = selected_real_kind(15, 307)".to_string(),
        format!("  integer, parameter :: nat = {}", structure.natoms),
        "  integer :: i, j".to_string(),
        "  integer :: num(nat)".to_string(),
        "  real(wp) :: xyz(3,nat), cn(nat), dx, dy, dz, r, rcovij, arg, tmp".to_string(),
        "  real(wp), parameter :: aatoau = 1.889725949_wp".to_string(),
        "  real(wp), parameter :: kn = -3.75_wp".to_string(),
    ];
    for (idx, element) in structure.elements.iter().enumerate() {
        lines.push(format!("  num({}) = {}", idx + 1, element.atomic_number()));
        let position = structure.positions[idx];
        lines.push(format!(
            "  xyz(1,{}) = {:.17e}_wp; xyz(2,{}) = {:.17e}_wp; xyz(3,{}) = {:.17e}_wp",
            idx + 1,
            position.x,
            idx + 1,
            position.y,
            idx + 1,
            position.z
        ));
    }
    lines.extend([
        "  cn = 0.0_wp".to_string(),
        "  do i = 1, nat".to_string(),
        "    do j = 1, i - 1".to_string(),
        "      dx = xyz(1,i) - xyz(1,j)".to_string(),
        "      dy = xyz(2,i) - xyz(2,j)".to_string(),
        "      dz = xyz(3,i) - xyz(3,j)".to_string(),
        "      r = sqrt(dx*dx + dy*dy + dz*dz)".to_string(),
        "      rcovij = qvszp_rcov(num(i)) + qvszp_rcov(num(j))".to_string(),
        "      arg = (r - rcovij) / rcovij".to_string(),
        "      tmp = 0.5_wp * (1.0_wp + erf(kn * arg))".to_string(),
        "      cn(i) = cn(i) + tmp".to_string(),
        "      cn(j) = cn(j) + tmp".to_string(),
        "    end do".to_string(),
        "  end do".to_string(),
        "  do i = 1, nat".to_string(),
        "    write(*,'(es26.17)') cn(i)".to_string(),
        "  end do".to_string(),
        "contains".to_string(),
        "  real(wp) function qvszp_rcov(z)".to_string(),
        "    integer, intent(in) :: z".to_string(),
        "    select case (z)".to_string(),
        "    case (1)".to_string(),
        "      qvszp_rcov = 0.29_wp * aatoau".to_string(),
        "    case (8)".to_string(),
        "      qvszp_rcov = 0.63_wp * aatoau".to_string(),
        "    case default".to_string(),
        "      error stop 'q-vSZP CN test harness only covers H/O'".to_string(),
        "    end select".to_string(),
        "  end function qvszp_rcov".to_string(),
        "end program qvszp_cn".to_string(),
    ]);
    lines.join("\n")
}

fn fortran_scaling_program(cases: &[(Real, Real, QvszpStandaloneScalingParameters)]) -> String {
    let mut lines = vec![
        "program qvszp_scaling".to_string(),
        "  implicit none".to_string(),
        "  integer, parameter :: wp = selected_real_kind(15, 307)".to_string(),
        "  real(wp) :: q, cn, p1, p2, p3, scalfac".to_string(),
    ];
    for (charge, cn, parameters) in cases {
        lines.push(format!(
            "  q = {:.17e}_wp; cn = {:.17e}_wp; p1 = {:.17e}_wp; p2 = {:.17e}_wp; p3 = {:.17e}_wp",
            charge, cn, parameters.sqrt_cn, parameters.charge_squared, parameters.cn_charge
        ));
        lines.push("  scalfac = q - (p2 * q**2) + (p1 * sqrt(cn)) + (p3 * cn * q)".to_string());
        lines.push("  write(*,'(es26.17)') scalfac".to_string());
    }
    lines.push("end program qvszp_scaling".to_string());
    lines.join("\n")
}

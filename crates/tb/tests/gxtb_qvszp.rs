#![cfg_attr(feature = "gxtb-audit", allow(unused_imports))]
#![cfg(feature = "gxtb-audit")]

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{array, Array2, Array3};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tb::basis::r#type::Cgto;
use tb::ceh::diat_trafo::diat_trafo_grad;
use tb::integral::multipole_grad::{multipole_grad_cgto, multipole_grad_cgto_gxtb_ordered};
use tb::integral::overlap::overlap_grad_cgto_gxtb_ordered;
use tb::multicharge::eeqbc2025::{Eeqbc2025Model, Eeqbc2025Parameters, Eeqbc2025SolveInput};
use tb::xtb::gxtb::environment::{
    gxtb_internal_coordination_numbers_with_derivatives, ChargeEquilibrationInput,
};
use tb::xtb::gxtb::repulsion::Input as RepulsionInput;
use tb::xtb::gxtb::Model;
use tb::xtb::gxtb_xtb_param_data;
use tb::xtb::qvszp::{
    gxtb_h0_qvszp_effective_charge_parameters, gxtb_qvszp_basis_table,
    gxtb_qvszp_effective_charge_parameters, parse_qvszp_basis_table, qvszp_coordination_numbers,
    qvszp_coordination_numbers_with_derivatives, qvszp_effective_charge,
    qvszp_effective_charge_derivatives, qvszp_effective_charges,
    qvszp_gxtb_contraction_coefficient, qvszp_gxtb_contraction_coefficients,
    qvszp_primitive_gaussian_normalization, qvszp_shell_normalization_factor,
    qvszp_standalone_scaling_factor, QvszpDescriptorPrimitive, QvszpDescriptorState,
    QvszpEffectiveChargeParameters, QvszpShellDescriptor, QvszpStandaloneScalingParameters,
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
    assert_close(parameters[0].k1, 0.227_246_065_5, 1.0e-14, "H q-vSZP k1");
    assert_close(parameters[0].k2, 0.423_798_991_9, 1.0e-14, "H q-vSZP k2");
    assert_close(parameters[0].k3, -0.148_223_538_3, 1.0e-14, "H q-vSZP k3");
    assert_close(parameters[7].k0, 1.0, 1.0e-14, "O q-vSZP k0");
    assert_close(parameters[7].k1, 0.0118176989, 1.0e-14, "O q-vSZP k1");
    assert_close(parameters[7].k2, 0.313_710_722_1, 1.0e-14, "O q-vSZP k2");
    assert_close(parameters[7].k3, 0.179_556_613_7, 1.0e-14, "O q-vSZP k3");

    let actual = qvszp_effective_charge(0.25, 2.25, -0.1, parameters[0]);
    let expected = 0.25 - 0.227_246_065_5 * 0.25 * 0.25
        + 0.423_798_991_9 * ((2.25 + 1.0e-12_f64).sqrt() - 1.0e-6)
        + (-0.148_223_538_3) * 2.25 * -0.1;
    assert_close(
        actual,
        expected,
        1.0e-14,
        "H q-vSZP qeff from extracted table",
    );
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive 103-element descriptor audit; run with --features slow-tests --release
fn o12_3c_10f_0_all_103_h0_descriptors_have_binary_structural_extent() {
    let table = gxtb_qvszp_basis_table();
    assert_eq!(table.elements.len(), gxtb_xtb_param_data::MAX_ELEM);

    let mut production_max_angular = 0;
    let mut f_elements = Vec::new();
    for atomic_number in 1..=gxtb_xtb_param_data::MAX_ELEM {
        let element = table
            .element(atomic_number)
            .unwrap_or_else(|| panic!("missing q-vSZP element Z={atomic_number}"));
        assert_eq!(element.atomic_number, atomic_number);

        let descriptors = table
            .gxtb_h0_element_shell_descriptors(atomic_number)
            .unwrap_or_else(|error| {
                panic!("failed to materialize H0 descriptors for Z={atomic_number}: {error}")
            });
        let expected_shells = gxtb_xtb_param_data::NSHELL[atomic_number - 1];
        assert_eq!(
            descriptors.len(),
            expected_shells,
            "binary NSHELL extent for Z={atomic_number}"
        );

        for (shell_index, descriptor) in descriptors.iter().enumerate() {
            assert_eq!(
                descriptor.angular, shell_index,
                "production H0 shells must be sequential for Z={atomic_number}"
            );
            assert!(
                !descriptor.primitives.is_empty(),
                "empty H0 descriptor shell for Z={atomic_number} l={shell_index}"
            );
            for (primitive_index, primitive) in descriptor.primitives.iter().enumerate() {
                assert!(
                    primitive.exponent.is_finite() && primitive.exponent > 0.0,
                    "invalid exponent for Z={atomic_number} l={shell_index} primitive={primitive_index}"
                );
                assert!(
                    primitive.base_coefficient.is_finite()
                        && primitive.charge_coefficient.is_finite(),
                    "invalid coefficient for Z={atomic_number} l={shell_index} primitive={primitive_index}"
                );
            }

            let state = descriptor
                .normalization_state(0.0)
                .unwrap_or_else(|error| {
                    panic!(
                        "failed to materialize neutral normalized H0 descriptor for Z={atomic_number} l={shell_index}: {error}"
                    )
                });
            assert!(
                state.normalization.is_finite()
                    && state.normalization > 0.0
                    && state.normalization_derivative.is_finite(),
                "invalid normalized H0 descriptor state for Z={atomic_number} l={shell_index}"
            );
            let coefficients = descriptor
                .materialized_coefficients(state)
                .unwrap_or_else(|error| {
                    panic!(
                        "failed to materialize H0 coefficients for Z={atomic_number} l={shell_index}: {error}"
                    )
                });
            assert!(
                coefficients.iter().all(|value| value.is_finite()),
                "non-finite materialized H0 coefficient for Z={atomic_number} l={shell_index}"
            );

            production_max_angular = production_max_angular.max(descriptor.angular);
        }

        if descriptors.iter().any(|descriptor| descriptor.angular == 3) {
            f_elements.push(atomic_number);
        }
    }

    let expected_f_elements = (58..=71).chain(89..=103).collect::<Vec<_>>();
    assert_eq!(production_max_angular, 3);
    assert_eq!(f_elements.len(), 29);
    assert_eq!(f_elements, expected_f_elements);
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive 29-element f-shell recurrence sweep; run with --features slow-tests --release
fn o12_3c_10f_4_all_29_f_elements_have_generic_coefficient_and_integral_response() {
    let table = gxtb_qvszp_basis_table();
    let heavy_elements = (58..=71).chain(89..=103).collect::<Vec<_>>();
    let mut checked_descriptors = 0usize;
    let mut checked_f_pairs = 0usize;

    for atomic_number in heavy_elements {
        let qeff = 0.19 - 7.5e-4 * atomic_number as Real;
        let step = 1.0e-5;
        let normal = table
            .gxtb_element_shell_descriptors(atomic_number)
            .unwrap_or_else(|error| panic!("normal descriptors Z={atomic_number}: {error}"));
        let h0 = table
            .gxtb_h0_element_shell_descriptors(atomic_number)
            .unwrap_or_else(|error| panic!("H0 descriptors Z={atomic_number}: {error}"));

        for (basis_mode, descriptors) in [("normal", normal), ("h0", h0)] {
            assert!(
                descriptors.iter().any(|descriptor| descriptor.angular == 3),
                "Z={atomic_number} {basis_mode} descriptor set must contain f"
            );
            let mut cgtos = Vec::with_capacity(descriptors.len());
            for descriptor in &descriptors {
                let state = descriptor
                    .normalization_state(qeff)
                    .unwrap_or_else(|error| {
                        panic!(
                            "Z={atomic_number} {basis_mode} l={} normalization: {error}",
                            descriptor.angular
                        )
                    });
                let coefficients =
                    descriptor
                        .materialized_coefficients(state)
                        .unwrap_or_else(|error| {
                            panic!(
                                "Z={atomic_number} {basis_mode} l={} coefficients: {error}",
                                descriptor.angular
                            )
                        });
                let derivatives = descriptor
                    .materialized_coefficient_derivatives(state)
                    .unwrap_or_else(|error| {
                        panic!(
                            "Z={atomic_number} {basis_mode} l={} derivatives: {error}",
                            descriptor.angular
                        )
                    });
                let plus = descriptor
                    .materialized_coefficients(
                        descriptor
                            .normalization_state(qeff + step)
                            .expect("plus normalization state"),
                    )
                    .expect("plus coefficients");
                let minus = descriptor
                    .materialized_coefficients(
                        descriptor
                            .normalization_state(qeff - step)
                            .expect("minus normalization state"),
                    )
                    .expect("minus coefficients");
                assert_eq!(coefficients.len(), descriptor.primitives.len());
                assert_eq!(derivatives.len(), descriptor.primitives.len());
                for primitive in 0..derivatives.len() {
                    let numerical = (plus[primitive] - minus[primitive]) / (2.0 * step);
                    let error = (derivatives[primitive] - numerical).abs();
                    let tolerance = 3.0e-8 * (1.0 + numerical.abs());
                    assert!(
                        error <= tolerance,
                        "Z={atomic_number} {basis_mode} l={} primitive={primitive} coefficient derivative error={error:.16e} tolerance={tolerance:.16e}",
                        descriptor.angular
                    );
                }
                checked_descriptors += 1;
                cgtos.push(Cgto {
                    angular: descriptor.angular,
                    nprim: descriptor.primitives.len(),
                    exponents: descriptor
                        .primitives
                        .iter()
                        .map(|primitive| primitive.exponent)
                        .collect(),
                    coefficients: coefficients.to_vec(),
                    gamma: 0.0,
                });
            }

            let f_index = cgtos
                .iter()
                .position(|cgto| cgto.angular == 3)
                .expect("heavy descriptor f shell");
            let vector = [0.61 + 5.0e-4 * atomic_number as Real, -0.37, 0.23];
            let r2 = vector.iter().map(|value| value * value).sum::<Real>();
            for partner in 0..cgtos.len() {
                for (row, col, orientation) in [
                    (&cgtos[f_index], &cgtos[partner], "f-row"),
                    (&cgtos[partner], &cgtos[f_index], "f-col"),
                ] {
                    let (expected_overlap, _, _, expected_gradient, _, _, _, _) =
                        multipole_grad_cgto_gxtb_ordered(row, col, r2, &vector, 40.0);
                    let (actual_overlap, actual_gradient) =
                        overlap_grad_cgto_gxtb_ordered(row, col, r2, &vector, 40.0);
                    let signal = expected_overlap
                        .iter()
                        .chain(expected_gradient.iter().flat_map(|matrix| matrix.iter()))
                        .map(|value| value.abs())
                        .fold(0.0_f64, Real::max);
                    let error = actual_overlap
                        .iter()
                        .zip(expected_overlap.iter())
                        .map(|(actual, expected)| (actual - expected).abs())
                        .chain(
                            actual_gradient
                                .iter()
                                .flat_map(|matrix| matrix.iter())
                                .zip(expected_gradient.iter().flat_map(|matrix| matrix.iter()))
                                .map(|(actual, expected)| (actual - expected).abs()),
                        )
                        .fold(0.0_f64, Real::max);
                    assert!(
                        signal > 1.0e-12,
                        "Z={atomic_number} {basis_mode} {orientation} l={}/{} response is vacuous",
                        row.angular,
                        col.angular
                    );
                    assert!(
                        error <= 2.0e-11 * (1.0 + signal),
                        "Z={atomic_number} {basis_mode} {orientation} l={}/{} overlap-gradient error={error:.16e} signal={signal:.16e}",
                        row.angular,
                        col.angular
                    );
                    checked_f_pairs += 1;
                }
            }
        }
    }

    assert_eq!(checked_descriptors, 29 * 2 * 4);
    assert_eq!(checked_f_pairs, 29 * 2 * 4 * 2);
}

#[test]
fn o12_3c_10f_4_uo2cl2_actinide_f_coefficient_callbacks_match_released_x86() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/gxtb/uo2cl2_shell_class_panel/f_coefficient_derivatives.json"
    ))
    .expect("parse UO2Cl2 f coefficient-derivative fixture");
    assert_eq!(
        fixture["schema"],
        "gxtb-o12-uo2cl2-f-coefficient-derivatives-v1"
    );
    assert_eq!(
        fixture["provenance"]["binary_sha256"],
        "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
    );
    for field in [
        "input_sha256",
        "capture_script_sha256",
        "capture_log_sha256",
    ] {
        let digest = fixture["provenance"][field]
            .as_str()
            .unwrap_or_else(|| panic!("UO2Cl2 {field} digest"));
        assert_eq!(digest.len(), 64);
        assert!(digest.bytes().all(|byte| byte.is_ascii_hexdigit()));
    }

    let atomic_number = fixture["atomic_number"].as_u64().expect("U atomic number") as usize;
    assert_eq!(atomic_number, 92);
    let table = gxtb_qvszp_basis_table();
    let normal = table
        .gxtb_element_shell_descriptors(atomic_number)
        .expect("U normal descriptors");
    let h0 = table
        .gxtb_h0_element_shell_descriptors(atomic_number)
        .expect("U H0 descriptors");
    let captures = fixture["captures"]
        .as_array()
        .expect("UO2Cl2 callback captures");
    assert_eq!(captures.len(), 2);

    for capture in captures {
        let basis_mode = capture["basis_mode"].as_str().expect("U basis mode");
        let (descriptors, expected_caller) = match basis_mode {
            "normal_multipole" => (
                &normal,
                "tblite_integral_multipole_mp_multipole_grad_cgto_[V]",
            ),
            "h0_adapted_overlap" => (&h0, "tblite_integral_overlap_mp_overlap_grad_cgto_[V]"),
            other => panic!("unexpected U basis mode {other}"),
        };
        assert_eq!(capture["caller_function"], expected_caller);
        let angular = capture["angular"].as_u64().expect("U f angular") as usize;
        assert_eq!(angular, 3);
        let descriptor = descriptors
            .iter()
            .find(|descriptor| descriptor.angular == angular)
            .expect("U f descriptor");
        assert_eq!(
            descriptor.primitives.len(),
            capture["nprim"].as_u64().expect("U f primitive count") as usize
        );
        let values = |name: &str| {
            capture[name]
                .as_array()
                .unwrap_or_else(|| panic!("U {basis_mode} {name}"))
                .iter()
                .map(|value| value.as_f64().expect("U callback real"))
                .collect::<Vec<_>>()
        };
        for (primitive, ((source, exponent), (base, charge))) in descriptor
            .primitives
            .iter()
            .zip(values("exponents"))
            .zip(
                values("base_coefficients")
                    .into_iter()
                    .zip(values("charge_coefficients")),
            )
            .enumerate()
        {
            assert_close(
                source.exponent,
                exponent,
                2.0e-13,
                &format!("x86 U {basis_mode} exponent[{primitive}]"),
            );
            assert_close(
                source.base_coefficient,
                base,
                2.0e-13,
                &format!("x86 U {basis_mode} base coefficient[{primitive}]"),
            );
            assert_close(
                source.charge_coefficient,
                charge,
                2.0e-13,
                &format!("x86 U {basis_mode} charge coefficient[{primitive}]"),
            );
        }

        let qeff = capture["coefficient_state"]["qeff"]
            .as_f64()
            .expect("U callback qeff");
        let state = descriptor
            .normalization_state(qeff)
            .expect("materialize U f normalization state");
        assert_close(
            state.normalization,
            capture["coefficient_state"]["normalization"]
                .as_f64()
                .expect("U callback normalization"),
            2.0e-15,
            &format!("x86 U {basis_mode} normalization"),
        );
        assert_close(
            state.normalization_derivative,
            capture["coefficient_state"]["normalization_derivative"]
                .as_f64()
                .expect("U callback normalization derivative"),
            2.0e-15,
            &format!("x86 U {basis_mode} normalization derivative"),
        );
        let expected_derivatives = values("materialized_coefficient_derivatives");
        for (primitive, (actual, expected)) in descriptor
            .materialized_coefficient_derivatives(state)
            .expect("materialize U f coefficient derivatives")
            .iter()
            .zip(expected_derivatives)
            .enumerate()
        {
            assert_close(
                *actual,
                expected,
                2.0e-13,
                &format!("x86 U {basis_mode} coefficient derivative[{primitive}]"),
            );
        }
    }
}

#[test]
fn o12_3c_10f_1_x86_h0_f_overlap_grad_cgto_primitive_parity() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/gxtb/pbc_o12/ce2o3_a_type/h0_f_overlap_grad_primitive.json"
    ))
    .expect("parse x86 H0 f-shell overlap-gradient fixture");

    assert_eq!(
        fixture["provenance"]["binary_sha256"],
        "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
    );
    assert_eq!(fixture["provenance"]["architecture"], "x86_64");

    let values = |value: &serde_json::Value| -> Vec<Real> {
        value
            .as_array()
            .expect("fixture array")
            .iter()
            .map(|value| value.as_f64().expect("fixture real"))
            .collect()
    };
    let cgto = |value: &serde_json::Value| Cgto {
        angular: value["angular"].as_u64().expect("CGTO angular") as usize,
        nprim: value["nprim"].as_u64().expect("CGTO primitive count") as usize,
        exponents: values(&value["exponents"]),
        coefficients: values(&value["materialized_coefficients"]),
        gamma: 0.0,
    };

    let row = cgto(&fixture["call"]["row"]);
    let col = cgto(&fixture["call"]["col"]);

    let h0_descriptors = gxtb_qvszp_basis_table()
        .gxtb_h0_element_shell_descriptors(58)
        .expect("Ce H0 q-vSZP descriptors");
    for (label, captured) in [
        ("row", &fixture["call"]["row"]),
        ("col", &fixture["call"]["col"]),
    ] {
        let angular = captured["angular"].as_u64().expect("captured angular") as usize;
        let descriptor = &h0_descriptors[angular];
        let qeff = captured["coefficient_state"]["qeff"]
            .as_f64()
            .expect("captured qeff");
        let state = descriptor
            .normalization_state(qeff)
            .unwrap_or_else(|error| panic!("materialize Ce {label} state: {error}"));
        assert_close(
            state.normalization,
            captured["coefficient_state"]["normalization"]
                .as_f64()
                .expect("captured normalization"),
            2.0e-15,
            &format!("x86 Ce {label} normalization"),
        );
        assert_close(
            state.normalization_derivative,
            captured["coefficient_state"]["normalization_derivative"]
                .as_f64()
                .expect("captured normalization derivative"),
            2.0e-15,
            &format!("x86 Ce {label} normalization derivative"),
        );
        let materialized = descriptor
            .materialized_coefficients(state)
            .unwrap_or_else(|error| panic!("materialize Ce {label} coefficients: {error}"));
        let materialized_derivatives = descriptor
            .materialized_coefficient_derivatives(state)
            .unwrap_or_else(|error| {
                panic!("materialize Ce {label} coefficient derivatives: {error}")
            });
        for (primitive, (actual, expected)) in materialized
            .iter()
            .zip(values(&captured["materialized_coefficients"]))
            .enumerate()
        {
            assert_close(
                *actual,
                expected,
                2.0e-13,
                &format!("x86 Ce {label} coefficient[{primitive}]"),
            );
        }
        for (primitive, (actual, expected)) in materialized_derivatives
            .iter()
            .zip(values(&captured["materialized_coefficient_derivatives"]))
            .enumerate()
        {
            assert_close(
                *actual,
                expected,
                2.0e-13,
                &format!("x86 Ce {label} coefficient derivative[{primitive}]"),
            );
        }
    }

    let r2 = fixture["call"]["r2"].as_f64().expect("squared distance");
    let vec_values = values(&fixture["call"]["vec_ri_minus_rj"]);
    let vec = [vec_values[0], vec_values[1], vec_values[2]];
    let intcut = fixture["call"]["intcut"].as_f64().expect("integral cutoff");

    let (overlap, _, _, doverlap, _, _, _, _) = multipole_grad_cgto(&row, &col, r2, &vec, intcut);
    let actual_overlap = overlap.iter().copied().collect::<Vec<_>>();
    let mut actual_doverlap = Vec::with_capacity(3 * overlap.len());
    for row_index in 0..overlap.nrows() {
        for col_index in 0..overlap.ncols() {
            for direction in &doverlap {
                actual_doverlap.push(direction[[row_index, col_index]]);
            }
        }
    }

    let expected_overlap = values(&fixture["outputs"]["overlap_fortran_column_major"]);
    let expected_doverlap = values(&fixture["outputs"]["doverlap_fortran_dir_row_col"]);
    assert_eq!(actual_overlap.len(), expected_overlap.len());
    assert_eq!(actual_doverlap.len(), expected_doverlap.len());

    let tolerance = 2.0e-15;
    for (index, (actual, expected)) in actual_overlap.iter().zip(&expected_overlap).enumerate() {
        assert_close(
            *actual,
            *expected,
            tolerance,
            &format!("x86 f-s overlap[{index}]"),
        );
    }
    for (index, (actual, expected)) in actual_doverlap.iter().zip(&expected_doverlap).enumerate() {
        assert_close(
            *actual,
            *expected,
            tolerance,
            &format!("x86 f-s doverlap[{index}]"),
        );
    }
}

#[test]
fn o12_3c_10f_2c3_x86_h0_p_p_primitive_and_diatomic_transform_parity() {
    let fixture_path = workspace_root()
        .join("crates/tb/tests/fixtures/gxtb/pbc_o12/ce2o3_a_type/h0_p_p_primitive_transform.json");
    let fixture: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(&fixture_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", fixture_path.display())),
    )
    .expect("parse x86 H0 p-p primitive/transform fixture");
    assert_eq!(fixture["schema"], "gxtb-o12-h0-p-p-primitive-transform-v1");
    assert_eq!(
        fixture["provenance"]["binary_sha256"],
        "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
    );

    let values = |value: &serde_json::Value| -> Vec<Real> {
        value
            .as_array()
            .expect("fixture array")
            .iter()
            .map(|value| value.as_f64().expect("fixture real"))
            .collect()
    };
    let call = &fixture["primitive"]["call"];
    let cgto = |value: &serde_json::Value| Cgto {
        angular: value["angular"].as_u64().expect("CGTO angular") as usize,
        nprim: value["nprim"].as_u64().expect("CGTO primitive count") as usize,
        exponents: values(&value["exponents"]),
        coefficients: values(&value["materialized_coefficients"]),
        gamma: 0.0,
    };
    let row = cgto(&call["row"]);
    let col = cgto(&call["col"]);
    let vec_values = values(&call["vec_ri_minus_rj"]);
    let vec = [vec_values[0], vec_values[1], vec_values[2]];
    let (overlap, _, _, doverlap, _, _, _, _) = multipole_grad_cgto(
        &row,
        &col,
        call["r2"].as_f64().expect("p-p squared distance"),
        &vec,
        call["intcut"].as_f64().expect("p-p integral cutoff"),
    );
    let raw_overlap = values(&fixture["primitive"]["outputs"]["overlap_fortran_column_major"]);
    let raw_doverlap = values(&fixture["primitive"]["outputs"]["doverlap_fortran_dir_row_col"]);
    for col_index in 0..3 {
        for row_index in 0..3 {
            let index = col_index * 3 + row_index;
            assert_close(
                overlap[[row_index, col_index]],
                raw_overlap[index],
                2.0e-15,
                &format!("x86 p-p raw overlap[{row_index},{col_index}]"),
            );
            for direction in 0..3 {
                assert_close(
                    doverlap[direction][[row_index, col_index]],
                    raw_doverlap[3 * index + direction],
                    2.0e-15,
                    &format!("x86 p-p raw doverlap[{direction},{row_index},{col_index}]"),
                );
            }
        }
    }

    let transform = &fixture["transform"];
    let mut block_overlap = Array2::<Real>::zeros((16, 16));
    let mut block_doverlap = Array3::<Real>::zeros((3, 16, 16));
    for col_index in 0..3 {
        for row_index in 0..3 {
            let index = col_index * 3 + row_index;
            block_overlap[[1 + row_index, 1 + col_index]] = raw_overlap[index];
            for direction in 0..3 {
                block_doverlap[[direction, 1 + row_index, 1 + col_index]] =
                    raw_doverlap[3 * index + direction];
            }
        }
    }
    diat_trafo_grad(
        &mut block_overlap,
        &mut block_doverlap,
        &vec,
        transform["ksig"].as_f64().expect("p-p ksig"),
        transform["kpi"].as_f64().expect("p-p kpi"),
        transform["kdel"].as_f64().expect("p-p kdel"),
        3,
        3,
    );
    let expected_overlap = values(&transform["output"]["p_p_overlap_fortran_column_major"]);
    let expected_doverlap = values(&transform["output"]["p_p_doverlap_fortran_dir_row_col"]);
    for col_index in 0..3 {
        for row_index in 0..3 {
            let index = col_index * 3 + row_index;
            assert_close(
                block_overlap[[1 + row_index, 1 + col_index]],
                expected_overlap[index],
                3.0e-15,
                &format!("x86 p-p transformed overlap[{row_index},{col_index}]"),
            );
            for direction in 0..3 {
                assert_close(
                    block_doverlap[[direction, 1 + row_index, 1 + col_index]],
                    expected_doverlap[3 * index + direction],
                    3.0e-15,
                    &format!("x86 p-p transformed doverlap[{direction},{row_index},{col_index}]"),
                );
            }
        }
    }
}

#[test]
fn o12_3c_10f_2_h0_f_s_diatomic_block_is_unscaled() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/gxtb/pbc_o12/ce2o3_a_type/h0_f_overlap_grad_primitive.json"
    ))
    .expect("parse x86 H0 f-shell overlap-gradient fixture");
    let values = |value: &serde_json::Value| -> Vec<Real> {
        value
            .as_array()
            .expect("fixture array")
            .iter()
            .map(|value| value.as_f64().expect("fixture real"))
            .collect()
    };

    // The rendered g-xTB SI Eq. 38 gives O_ff as the identity, and the
    // released/local tblite diatomic transform explicitly leaves f blocks
    // unscaled. Embed the captured x86 f-s primitive in its full spdf block
    // and use deliberately non-unit sigma/pi/delta factors to make the gate
    // sensitive to accidental scaling or mixing.
    let raw_overlap = values(&fixture["outputs"]["overlap_fortran_column_major"]);
    let raw_doverlap = values(&fixture["outputs"]["doverlap_fortran_dir_row_col"]);
    let vec_values = values(&fixture["call"]["vec_ri_minus_rj"]);
    let vec = [vec_values[0], vec_values[1], vec_values[2]];
    let mut block_overlap = Array2::zeros((16, 16));
    let mut block_doverlap = Array3::zeros((3, 16, 16));
    for row in 0..7 {
        block_overlap[[9 + row, 0]] = raw_overlap[row];
        for direction in 0..3 {
            block_doverlap[[direction, 9 + row, 0]] = raw_doverlap[3 * row + direction];
        }
    }
    let expected_overlap = block_overlap.clone();
    let expected_doverlap = block_doverlap.clone();

    diat_trafo_grad(
        &mut block_overlap,
        &mut block_doverlap,
        &vec,
        1.37,
        0.71,
        1.19,
        3,
        3,
    );

    let tolerance = 2.0e-15;
    for row in 0..16 {
        for col in 0..16 {
            assert_close(
                block_overlap[[row, col]],
                expected_overlap[[row, col]],
                tolerance,
                &format!("unscaled f-s overlap[{row},{col}]"),
            );
            for direction in 0..3 {
                assert_close(
                    block_doverlap[[direction, row, col]],
                    expected_doverlap[[direction, row, col]],
                    tolerance,
                    &format!("unscaled f-s doverlap[{direction},{row},{col}]"),
                );
            }
        }
    }
}

#[test]
fn o12_3c_10f_3_x86_normal_f_multipole_grad_cgto_primitive_parity() {
    for (pair_label, fixture_text) in [
        (
            "f-s",
            include_str!(
                "fixtures/gxtb/pbc_o12/ce2o3_a_type/normal_f_multipole_grad_primitive.json"
            ),
        ),
        (
            "f-f",
            include_str!(
                "fixtures/gxtb/pbc_o12/ce2o3_a_type/normal_f_f_multipole_grad_primitive.json"
            ),
        ),
    ] {
        let fixture: serde_json::Value = serde_json::from_str(fixture_text)
            .expect("parse x86 normal-basis f-shell multipole-gradient fixture");
        assert_eq!(
            fixture["provenance"]["binary_sha256"],
            "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
        );
        assert_eq!(fixture["provenance"]["architecture"], "x86_64");

        let values = |value: &serde_json::Value| -> Vec<Real> {
            value
                .as_array()
                .expect("fixture array")
                .iter()
                .map(|value| value.as_f64().expect("fixture real"))
                .collect()
        };
        let cgto = |value: &serde_json::Value| Cgto {
            angular: value["angular"].as_u64().expect("CGTO angular") as usize,
            nprim: value["nprim"].as_u64().expect("CGTO primitive count") as usize,
            exponents: values(&value["exponents"]),
            coefficients: values(&value["materialized_coefficients"]),
            gamma: 0.0,
        };
        let row = cgto(&fixture["call"]["row"]);
        let col = cgto(&fixture["call"]["col"]);

        let normal_descriptors = gxtb_qvszp_basis_table()
            .gxtb_element_shell_descriptors(58)
            .expect("Ce normal q-vSZP descriptors");
        for (label, captured) in [
            ("row", &fixture["call"]["row"]),
            ("col", &fixture["call"]["col"]),
        ] {
            let angular = captured["angular"].as_u64().expect("captured angular") as usize;
            let descriptor = &normal_descriptors[angular];
            let qeff = captured["coefficient_state"]["qeff"]
                .as_f64()
                .expect("captured qeff");
            let state = descriptor
                .normalization_state(qeff)
                .unwrap_or_else(|error| panic!("materialize normal Ce {label} state: {error}"));
            assert_close(
                state.normalization,
                captured["coefficient_state"]["normalization"]
                    .as_f64()
                    .expect("captured normalization"),
                2.0e-15,
                &format!("x86 normal Ce {label} normalization"),
            );
            assert_close(
                state.normalization_derivative,
                captured["coefficient_state"]["normalization_derivative"]
                    .as_f64()
                    .expect("captured normalization derivative"),
                2.0e-15,
                &format!("x86 normal Ce {label} normalization derivative"),
            );
            for (primitive, (actual, expected)) in descriptor
                .materialized_coefficients(state)
                .expect("materialize normal Ce coefficients")
                .iter()
                .zip(values(&captured["materialized_coefficients"]))
                .enumerate()
            {
                assert_close(
                    *actual,
                    expected,
                    2.0e-13,
                    &format!("x86 normal Ce {label} coefficient[{primitive}]"),
                );
            }
            for (primitive, (actual, expected)) in descriptor
                .materialized_coefficient_derivatives(state)
                .expect("materialize normal Ce coefficient derivatives")
                .iter()
                .zip(values(&captured["materialized_coefficient_derivatives"]))
                .enumerate()
            {
                assert_close(
                    *actual,
                    expected,
                    2.0e-13,
                    &format!("x86 normal Ce {label} coefficient derivative[{primitive}]"),
                );
            }
        }

        let vec_values = values(&fixture["call"]["vec_ri_minus_rj"]);
        let vec = [vec_values[0], vec_values[1], vec_values[2]];
        let (
            overlap,
            dipole,
            quadrupole,
            doverlap,
            ddipole_col,
            ddipole_row,
            dquadrupole_col,
            dquadrupole_row,
        ) = multipole_grad_cgto_gxtb_ordered(
            &row,
            &col,
            fixture["call"]["r2"].as_f64().expect("squared distance"),
            &vec,
            fixture["call"]["intcut"].as_f64().expect("integral cutoff"),
        );

        fn flatten_components<const N: usize>(components: &[Array2<Real>; N]) -> Vec<Real> {
            let mut values = Vec::with_capacity(N * components[0].len());
            for row in 0..components[0].nrows() {
                for col in 0..components[0].ncols() {
                    for component in components {
                        values.push(component[[row, col]]);
                    }
                }
            }
            values
        }
        fn flatten_gradient_components<const N: usize>(
            components: &[[Array2<Real>; N]; 3],
        ) -> Vec<Real> {
            let mut values = Vec::with_capacity(3 * N * components[0][0].len());
            for row in 0..components[0][0].nrows() {
                for col in 0..components[0][0].ncols() {
                    for component in 0..N {
                        for direction in components {
                            values.push(direction[component][[row, col]]);
                        }
                    }
                }
            }
            values
        }

        let actual = [
            (
                "overlap",
                overlap.iter().copied().collect::<Vec<_>>(),
                "overlap_fortran_column_major",
            ),
            (
                "dipole",
                flatten_components(&dipole),
                "dipole_fortran_component_row_col",
            ),
            (
                "quadrupole",
                flatten_components(&quadrupole),
                "quadrupole_fortran_component_row_col",
            ),
            (
                "doverlap",
                flatten_components(&doverlap),
                "doverlap_fortran_dir_row_col",
            ),
            (
                "ddipole-row",
                flatten_gradient_components(&ddipole_row),
                "ddipole_row_center_fortran_dir_component_row_col",
            ),
            (
                "dquadrupole-row",
                flatten_gradient_components(&dquadrupole_row),
                "dquadrupole_row_center_fortran_dir_component_row_col",
            ),
            (
                "ddipole-col",
                flatten_gradient_components(&ddipole_col),
                "ddipole_col_center_fortran_dir_component_row_col",
            ),
            (
                "dquadrupole-col",
                flatten_gradient_components(&dquadrupole_col),
                "dquadrupole_col_center_fortran_dir_component_row_col",
            ),
        ];
        let nrow = row.angular * 2 + 1;
        let ncol = col.angular * 2 + 1;
        for (label, actual, fixture_key) in actual {
            let expected_fortran = values(&fixture["call"]["outputs"][fixture_key]);
            let component_count = if label == "overlap" {
                1
            } else if label == "dipole" || label == "doverlap" {
                3
            } else if label == "quadrupole" {
                6
            } else if label.starts_with("ddipole") {
                9
            } else {
                18
            };
            // GDB reads the released Fortran buffers in native memory order:
            // component, row, column. Rust's ndarray comparison walks row,
            // column, component. Convert the AO-pair axes explicitly before
            // applying the separate quadrupole-component permutation below.
            let mut expected_row_major = vec![0.0; expected_fortran.len()];
            for row_index in 0..nrow {
                for col_index in 0..ncol {
                    for component in 0..component_count {
                        let fortran_index =
                            component + component_count * (row_index + nrow * col_index);
                        let rust_index =
                            component + component_count * (col_index + ncol * row_index);
                        expected_row_major[rust_index] = expected_fortran[fortran_index];
                    }
                }
            }
            // The released primitive returns tblite/Fortran quadrupole order
            // (xx,xy,yy,xz,yz,zz). Rust's public AO integral boundary stores the
            // equivalent internal order (xx,xy,xz,yy,yz,zz), matching its
            // Potential::vqp owner. Keep this explicit representation conversion
            // at the comparison boundary; it is a permutation, not a correction.
            let expected = if label == "quadrupole" {
                expected_row_major
                    .chunks_exact(6)
                    .flat_map(|components| {
                        [
                            components[0],
                            components[1],
                            components[3],
                            components[2],
                            components[4],
                            components[5],
                        ]
                    })
                    .collect::<Vec<_>>()
            } else if label.starts_with("dquadrupole") {
                expected_row_major
                    .chunks_exact(18)
                    .flat_map(|components| {
                        [0, 1, 3, 2, 4, 5]
                            .into_iter()
                            .flat_map(|component| {
                                let start = 3 * component;
                                components[start..start + 3].iter().copied()
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            } else {
                expected_row_major
            };
            assert_eq!(actual.len(), expected.len(), "{label} extent");
            for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert_close(
                    *actual,
                    expected,
                    3.0e-14,
                    &format!("x86 normal {pair_label} {label}[{index}]"),
                );
            }
        }
    }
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
    let table = gxtb_qvszp_basis_table();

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
            0.051_598_642_424_087_1,
            "decoded H s first",
        ),
        (
            h,
            &h0_h_neutral,
            0,
            7,
            0.038_731_931_331_252_37,
            "decoded H s last",
        ),
        (o, &h0_o, 0, 0, -1.1355455453403607, "decoded O s first"),
        (o, &h0_o, 1, 0, 3.174_460_723_931_749, "decoded O p first"),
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
    let table = gxtb_qvszp_basis_table();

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

    for (idx, &expected) in [
        -1.342_634_393_091_184,
        1.140_219_598_445_617,
        0.301_416_280_110_624_7,
    ]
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
    for (idx, &expected) in [
        2.0030395668688263,
        2.4355527380660207,
        1.772_937_516_429_122,
    ]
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
        0.063_899_161_321_904_97,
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
fn qvszp_descriptor_normalization_derivative_matches_central_difference() {
    let table = gxtb_qvszp_basis_table();
    let descriptors = table
        .gxtb_element_shell_descriptors(8)
        .expect("normal O q-vSZP descriptors");
    let descriptor = &descriptors[1];
    let qeff = -0.19;
    let step = 1.0e-6;

    let state = descriptor
        .normalization_state(qeff)
        .expect("normal descriptor state");
    let derivative = descriptor
        .materialized_coefficient_derivatives(state)
        .expect("coefficient derivative");
    let plus = descriptor
        .materialized_coefficients(
            descriptor
                .normalization_state(qeff + step)
                .expect("plus descriptor state"),
        )
        .expect("plus coefficients");
    let minus = descriptor
        .materialized_coefficients(
            descriptor
                .normalization_state(qeff - step)
                .expect("minus descriptor state"),
        )
        .expect("minus coefficients");

    assert!(
        state.normalization_derivative.abs() > 1.0e-8,
        "normalization response should be active for oxygen p descriptor"
    );
    for idx in 0..derivative.len() {
        let numerical = (plus[idx] - minus[idx]) / (2.0 * step);
        assert_close(
            derivative[idx],
            numerical,
            2.0e-9,
            &format!("q-vSZP normalized coefficient derivative primitive {idx}"),
        );
    }
}

#[test]
fn o12_3c_10b_nacl_qvszp_coeff_derivative_callbacks_match_released_x86() {
    // Native-x86 get_coeff_derivs callbacks captured inside the released
    // H0-gradient worker for accepted NaCl cycle 15.  These are the
    // H0-adapted multipole-kernel states (rendered SI Eqs. 26-28), not the
    // distinct normal-basis overlap/Pulay callbacks later in the same writer.
    let records = [
        (
            QvszpDescriptorState {
                effective_charge: 0.9465366052780626,
                normalization: 2.1717242080917054,
                normalization_derivative: 3.2730015629057863,
            },
            vec![
                (0.021431561533996883, 5.36166728660197e-5),
                (-0.10550008064559553, 1.7845765288643718e-5),
                (0.036672413829496084, 0.00014171742090339395),
                (0.04248233945500013, -0.03621859994046326),
            ],
            vec![
                0.07042808032176542,
                -0.3452078862966107,
                0.12077568174060593,
                -0.05181784129190164,
            ],
            "Na H0-adapted callback",
        ),
        (
            QvszpDescriptorState {
                effective_charge: 0.14863900878142933,
                normalization: 0.862790789841456,
                normalization_derivative: 0.04201965177685678,
            },
            vec![
                (0.11130723096211638, 0.0020542946238718226),
                (-0.4945728933790563, -0.00015152276849839113),
                (0.2638465042779105, 0.011797037383285225),
                (0.21341989612948825, 0.00042001770188084827),
                (0.03010059613578754, -0.011941921734972855),
            ],
            vec![
                0.006462348196307478,
                -0.020913459581926218,
                0.021338794891016973,
                0.009332840451872468,
                -0.009113149887844804,
            ],
            "Cl H0-adapted callback",
        ),
    ];

    for (state, primitive_columns, expected, label) in records {
        let descriptor = QvszpShellDescriptor {
            angular: 0,
            primitives: primitive_columns
                .into_iter()
                .map(
                    |(base_coefficient, charge_coefficient)| QvszpDescriptorPrimitive {
                        exponent: 1.0,
                        base_coefficient,
                        charge_coefficient,
                    },
                )
                .collect(),
        };
        let actual = descriptor
            .materialized_coefficient_derivatives(state)
            .expect("captured q-vSZP callback state is finite");
        assert_eq!(actual.len(), expected.len());
        for (primitive, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_close(
                actual,
                expected,
                2.0e-16,
                &format!("{label} primitive {primitive}"),
            );
        }
    }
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

#[test]
fn gxtb_repulsion_eeqbc_gradient_and_sigma_match_central_difference_water() {
    let bohr = 1.889_725_988_6;
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.9572 * bohr, 0.0, 0.0),
            Point3::new(-0.2399872 * bohr, 0.927297 * bohr, 0.0),
        ],
    )
    .unwrap();
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let components = model
        .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let (_, internal_dcndr, internal_dcnd_l) = gxtb_internal_coordination_numbers_with_derivatives(
        &structure,
        components.state.translations(),
    )
    .unwrap();
    let mut cache = model.new_cache();
    let charge_response = model
        .eeqbc2025()
        .solve_charges_with_derivatives(
            Eeqbc2025SolveInput {
                positions: components.state.positions(),
                translations: components.state.translations(),
                external_potential: None,
                total_charge: structure.total_charge,
            },
            model.eeqbc2025_parameters(),
            &mut cache.eeqbc2025,
        )
        .unwrap();

    let mut gradient = Array2::<Real>::zeros((structure.natoms, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    let analytic_energy = model
        .repulsion_gradient_sigma_from_pre_scf_state_with_derivatives(
            &components.state,
            internal_dcndr.view(),
            internal_dcnd_l.view(),
            charge_response.dqdr.view(),
            charge_response.dqd_l.view(),
            &mut cache,
            &mut gradient,
            &mut sigma,
        )
        .unwrap();
    assert_close(
        analytic_energy,
        components
            .repulsion_energy
            .expect("host-prepared repulsion"),
        1.0e-10,
        "g-xTB repulsion derivative scalar",
    );

    let step = 1.0e-5;
    for atom in 0..structure.natoms {
        for cart in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            plus.positions[atom][cart] += step;
            minus.positions[atom][cart] -= step;

            let plus_model = Model::from_gxtb_tables(&plus).unwrap();
            let plus_components = plus_model
                .prepare_finite_pre_scf_components_with_gxtb_defaults(&plus, 0.0)
                .unwrap();
            let minus_model = Model::from_gxtb_tables(&minus).unwrap();
            let minus_components = minus_model
                .prepare_finite_pre_scf_components_with_gxtb_defaults(&minus, 0.0)
                .unwrap();

            let numerical = (plus_components
                .repulsion_energy
                .expect("host-prepared repulsion")
                - minus_components
                    .repulsion_energy
                    .expect("host-prepared repulsion"))
                / (2.0 * step);
            let actual = gradient[[atom, cart]];
            assert!(
                (actual - numerical).abs() < 5.0e-6,
                "g-xTB EEQBC repulsion gradient mismatch atom={atom} cart={cart}: analytic={actual:.16e} numerical={numerical:.16e}"
            );
        }
    }

    let strain_step = 1.0e-5;
    for row in 0..3 {
        for col in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            for atom in 0..structure.natoms {
                let value = structure.positions[atom][col];
                plus.positions[atom][row] += strain_step * value;
                minus.positions[atom][row] -= strain_step * value;
            }
            let plus_model = Model::from_gxtb_tables(&plus).unwrap();
            let plus_components = plus_model
                .prepare_finite_pre_scf_components_with_gxtb_defaults(&plus, 0.0)
                .unwrap();
            let minus_model = Model::from_gxtb_tables(&minus).unwrap();
            let minus_components = minus_model
                .prepare_finite_pre_scf_components_with_gxtb_defaults(&minus, 0.0)
                .unwrap();

            let numerical = (plus_components
                .repulsion_energy
                .expect("host-prepared repulsion")
                - minus_components
                    .repulsion_energy
                    .expect("host-prepared repulsion"))
                / (2.0 * strain_step);
            let actual = sigma[[row, col]];
            assert!(
                (actual - numerical).abs() < 8.0e-6,
                "g-xTB EEQBC repulsion sigma mismatch row={row} col={col}: analytic={actual:.16e} numerical={numerical:.16e}"
            );
        }
    }
}

#[test]
fn gxtb_repulsion_fixed_current_charge_gradient_matches_central_difference_water() {
    let bohr = 1.889_725_988_6;
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.9572 * bohr, 0.0, 0.0),
            Point3::new(-0.2399872 * bohr, 0.927297 * bohr, 0.0),
        ],
    )
    .unwrap();
    let charges = vec![-0.37, 0.18, 0.19];

    let model = Model::from_gxtb_tables(&structure).unwrap();
    let components = model
        .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let (_, internal_dcndr, internal_dcnd_l) = gxtb_internal_coordination_numbers_with_derivatives(
        &structure,
        components.state.translations(),
    )
    .unwrap();

    let mut cache = model.new_cache();
    let mut gradient = Array2::<Real>::zeros((structure.natoms, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    let analytic_energy = model
        .repulsion_gradient_sigma_from_pre_scf_state_fixed_charges(
            &components.state,
            internal_dcndr.view(),
            internal_dcnd_l.view(),
            &charges,
            &mut cache,
            &mut gradient,
            &mut sigma,
        )
        .unwrap();

    let mut scalar_cache = model.new_cache();
    let scalar_energy = model
        .repulsion_energy_from_pre_scf_state_with_charges(
            &components.state,
            &charges,
            &mut scalar_cache,
        )
        .unwrap();
    assert_close(
        analytic_energy,
        scalar_energy,
        1.0e-10,
        "Route B fixed-current-charge repulsion scalar",
    );

    let step = 1.0e-5;
    for atom in 0..structure.natoms {
        for cart in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            plus.positions[atom][cart] += step;
            minus.positions[atom][cart] -= step;

            let plus_model = Model::from_gxtb_tables(&plus).unwrap();
            let plus_components = plus_model
                .prepare_finite_pre_scf_components_with_gxtb_defaults(&plus, 0.0)
                .unwrap();
            let mut plus_cache = plus_model.new_cache();
            let plus_energy = plus_model
                .repulsion_energy_from_pre_scf_state_with_charges(
                    &plus_components.state,
                    &charges,
                    &mut plus_cache,
                )
                .unwrap();

            let minus_model = Model::from_gxtb_tables(&minus).unwrap();
            let minus_components = minus_model
                .prepare_finite_pre_scf_components_with_gxtb_defaults(&minus, 0.0)
                .unwrap();
            let mut minus_cache = minus_model.new_cache();
            let minus_energy = minus_model
                .repulsion_energy_from_pre_scf_state_with_charges(
                    &minus_components.state,
                    &charges,
                    &mut minus_cache,
                )
                .unwrap();

            let numerical = (plus_energy - minus_energy) / (2.0 * step);
            let actual = gradient[[atom, cart]];
            assert!(
                (actual - numerical).abs() < 5.0e-6,
                "Route B fixed-current-charge repulsion gradient mismatch atom={atom} cart={cart}: analytic={actual:.16e} numerical={numerical:.16e}"
            );
        }
    }
}

#[test]
fn gxtb_periodic_repulsion_source_half_weight_stress_matches_central_difference() {
    let lattice = mctc::io::Lattice::new(nalgebra::Matrix3::new(
        7.0, 0.0, 0.0, 0.0, 7.3, 0.0, 0.0, 0.0, 7.6,
    ));
    let mut structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen],
        vec![Point3::new(1.1, 1.2, 1.3), Point3::new(2.0, 1.35, 1.25)],
    )
    .unwrap();
    structure.lattice = Some(lattice);
    structure.periodic = mctc::io::PeriodicBoundary::Bulk;

    let model = Model::from_gxtb_tables(&structure).unwrap();
    let components = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let (_, internal_dcndr, internal_dcnd_l) = gxtb_internal_coordination_numbers_with_derivatives(
        &structure,
        components.state.translations(),
    )
    .unwrap();

    let mut cache = model.new_cache();
    let mut gradient = Array2::<Real>::zeros((structure.natoms, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    let zero_charge_cart = Array3::<Real>::zeros((3, structure.natoms, structure.natoms));
    let zero_charge_strain = Array3::<Real>::zeros((3, 3, structure.natoms));
    let analytic = model
        .repulsion_gradient_sigma_from_pre_scf_state_with_derivatives(
            &components.state,
            internal_dcndr.view(),
            internal_dcnd_l.view(),
            zero_charge_cart.view(),
            zero_charge_strain.view(),
            &mut cache,
            &mut gradient,
            &mut sigma,
        )
        .unwrap();
    assert_close(
        analytic,
        components
            .repulsion_energy
            .expect("host-prepared repulsion"),
        1.0e-10,
        "periodic fixed-charge repulsion scalar",
    );

    let step = 1.0e-5;
    let mut plus = structure.clone();
    let mut minus = structure.clone();
    for atom in 0..structure.natoms {
        plus.positions[atom][0] *= 1.0 + step;
        minus.positions[atom][0] *= 1.0 - step;
    }
    let plus_lattice = mctc::io::Lattice::new(nalgebra::Matrix3::new(
        7.0 * (1.0 + step),
        0.0,
        0.0,
        0.0,
        7.3,
        0.0,
        0.0,
        0.0,
        7.6,
    ));
    let minus_lattice = mctc::io::Lattice::new(nalgebra::Matrix3::new(
        7.0 * (1.0 - step),
        0.0,
        0.0,
        0.0,
        7.3,
        0.0,
        0.0,
        0.0,
        7.6,
    ));
    plus.lattice = Some(plus_lattice);
    minus.lattice = Some(minus_lattice);

    let plus_model = Model::from_gxtb_tables(&plus).unwrap();
    let plus_components = plus_model
        .prepare_pre_scf_components_with_gxtb_defaults(&plus, 0.0)
        .unwrap();
    let mut plus_cache = plus_model.new_cache();
    let plus_energy = plus_model
        .repulsion_energy(
            RepulsionInput {
                positions: plus_components.state.positions(),
                translations: plus_components.state.translations(),
                coordination_numbers: plus_components.state.coordination_numbers().internal(),
                charges: components.state.eeqbc_charges(),
            },
            &mut plus_cache,
        )
        .unwrap();
    let minus_model = Model::from_gxtb_tables(&minus).unwrap();
    let minus_components = minus_model
        .prepare_pre_scf_components_with_gxtb_defaults(&minus, 0.0)
        .unwrap();
    let mut minus_cache = minus_model.new_cache();
    let minus_energy = minus_model
        .repulsion_energy(
            RepulsionInput {
                positions: minus_components.state.positions(),
                translations: minus_components.state.translations(),
                coordination_numbers: minus_components.state.coordination_numbers().internal(),
                charges: components.state.eeqbc_charges(),
            },
            &mut minus_cache,
        )
        .unwrap();
    // The released x86 matrix worker performs two unconditional symmetric
    // writes, even when both indices address the same diagonal element.  Its
    // scalar therefore contains twice the source-theory same-atom image term.
    // The released derivative retains the checked-in tblite source branch
    // (`ref/tblite/src/tblite/repulsion/effective.f90`) with weight 0.5.
    // Keep those contracts separate: remove exactly the doubled-diagonal
    // excess only for this source-theory finite-difference oracle.
    //
    // Released binary SHA256:
    // 1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26
    // Ghidra x86 matrix worker SHA256:
    // 7c50156d6a8622d9908bedbe876400adc8365ae7e1a69dd01b3a5f4d5bbc0e33
    // Ghidra x86 derivative worker SHA256:
    // 03bec1f986f0a9b7e70ebcfdad458ddc48bd424919da2a5a372ac4561f28e43d
    let plus_diagonal_excess = (0..structure.natoms)
        .map(|atom| {
            0.25 * plus_cache.repulsion.scaled_zeff[atom].powi(2)
                * plus_cache.repulsion.matrix[[atom, atom]]
        })
        .sum::<Real>();
    let minus_diagonal_excess = (0..structure.natoms)
        .map(|atom| {
            0.25 * minus_cache.repulsion.scaled_zeff[atom].powi(2)
                * minus_cache.repulsion.matrix[[atom, atom]]
        })
        .sum::<Real>();
    let released_numerical = (plus_energy - minus_energy) / (2.0 * step);
    let source_numerical = ((plus_energy - plus_diagonal_excess)
        - (minus_energy - minus_diagonal_excess))
        / (2.0 * step);

    assert!(
        (released_numerical - source_numerical).abs() > 1.0e-6,
        "periodic repulsion fixture must distinguish released doubled-diagonal scalar from tblite source half-weight: released={released_numerical:.16e} source={source_numerical:.16e}"
    );

    assert!(
        (sigma[[0, 0]] - source_numerical).abs() < 1.0e-7,
        "periodic g-xTB source-half-weight repulsion stress mismatch: analytic={:.16e} numerical={source_numerical:.16e}",
        sigma[[0, 0]]
    );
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
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive generated-table source audit; run with --features slow-tests --release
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
fn qvszp_coordination_number_derivatives_match_central_difference() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let (cn, dcndr, dcnd_l) =
        qvszp_coordination_numbers_with_derivatives(&structure, translations.view())
            .expect("q-vSZP CN derivatives");
    let direct = qvszp_coordination_numbers(&structure).expect("q-vSZP CN");

    assert_eq!(cn.len(), direct.len());
    for atom in 0..structure.natoms {
        assert_close(
            cn[atom],
            direct[atom],
            1.0e-14,
            "CN value from derivative API",
        );
    }

    let step = 1.0e-5;
    for &(moved_atom, direction, counted_atom) in &[(1usize, 0usize, 0usize), (0, 2, 1), (2, 1, 2)]
    {
        let mut plus = structure.clone();
        let mut minus = structure.clone();
        plus.positions[moved_atom][direction] += step;
        minus.positions[moved_atom][direction] -= step;
        let plus_cn = qvszp_coordination_numbers(&plus).expect("plus q-vSZP CN");
        let minus_cn = qvszp_coordination_numbers(&minus).expect("minus q-vSZP CN");
        let numerical = (plus_cn[counted_atom] - minus_cn[counted_atom]) / (2.0 * step);
        assert_close(
            dcndr[[direction, moved_atom, counted_atom]],
            numerical,
            2.0e-9,
            &format!(
                "q-vSZP dCN/dR moved={moved_atom} direction={direction} counted={counted_atom}"
            ),
        );
    }

    for counted_atom in 0..structure.natoms {
        for row in 0..3 {
            for col in 0..3 {
                assert!(
                    dcnd_l[[row, col, counted_atom]].is_finite(),
                    "q-vSZP strain derivative must be finite"
                );
            }
        }
    }

    for counted_atom in 0..structure.natoms {
        for direction in 0..3 {
            let total = (0..structure.natoms)
                .map(|moved_atom| dcndr[[direction, moved_atom, counted_atom]])
                .sum::<Real>();
            assert_close(
                total,
                0.0,
                1.0e-12,
                &format!(
                    "q-vSZP translational invariance counted={counted_atom} direction={direction}"
                ),
            );
        }
    }
}

#[test]
fn eeqbc_charge_derivatives_match_central_difference_water() {
    let bohr = 1.8897259886;
    let mut structure = Structure::new(
        vec![
            Element::from_symbol("O").unwrap(),
            Element::from_symbol("H").unwrap(),
            Element::from_symbol("H").unwrap(),
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.9572 * bohr, 0.0, 0.0),
            Point3::new(-0.2399872 * bohr, 0.927297 * bohr, 0.0),
        ],
    )
    .unwrap();

    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let parameters = Eeqbc2025Parameters::gxtb_2025();
    let translations = array![[0.0, 0.0, 0.0]];
    let positions = structure_positions_array(&structure);

    let mut cache = model.new_cache();
    let response = model
        .solve_charges_with_derivatives(
            Eeqbc2025SolveInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &parameters,
            &mut cache,
        )
        .unwrap();

    for moved_atom in 0..structure.natoms {
        for cart in 0..3 {
            let step = 1.0e-5;
            let saved = structure.positions[moved_atom][cart];
            structure.positions[moved_atom][cart] = saved + step;
            let plus = eeqbc_gxtb_charges(&structure);
            structure.positions[moved_atom][cart] = saved - step;
            let minus = eeqbc_gxtb_charges(&structure);
            structure.positions[moved_atom][cart] = saved;

            for atom in 0..structure.natoms {
                let numerical = (plus[atom] - minus[atom]) / (2.0 * step);
                let analytic = response.dqdr[[cart, moved_atom, atom]];
                assert!(
                    (analytic - numerical).abs() < 2.0e-6,
                    "EEQBC charge response mismatch moved={moved_atom} cart={cart} atom={atom}: analytic={analytic:.16e} numerical={numerical:.16e}"
                );
            }
            let charge_sum = (0..structure.natoms)
                .map(|atom| response.dqdr[[cart, moved_atom, atom]])
                .sum::<Real>();
            assert!(
                charge_sum.abs() < 2.0e-10,
                "EEQBC response must conserve total charge"
            );
        }
    }
}

#[test]
fn eeqbc_contracted_charge_derivatives_match_full_response_water() {
    let bohr = 1.8897259886;
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.9572 * bohr, 0.0, 0.0),
            Point3::new(-0.2399872 * bohr, 0.927297 * bohr, 0.0),
        ],
    )
    .unwrap();
    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let parameters = Eeqbc2025Parameters::gxtb_2025();
    let translations = array![[0.0, 0.0, 0.0]];
    let positions = structure_positions_array(&structure);
    let mut full_cache = model.new_cache();
    let full = model
        .solve_charges_with_derivatives(
            Eeqbc2025SolveInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &parameters,
            &mut full_cache,
        )
        .unwrap();
    let adjoint = array![0.37, -0.21, 0.83];
    let mut contracted_cache = model.new_cache();
    let contracted = model
        .solve_charges_with_contracted_derivatives(
            Eeqbc2025SolveInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &parameters,
            adjoint.view(),
            &mut contracted_cache,
        )
        .unwrap();

    for moved_atom in 0..structure.natoms {
        for cart in 0..3 {
            let expected = (0..structure.natoms)
                .map(|atom| adjoint[atom] * full.dqdr[[cart, moved_atom, atom]])
                .sum::<Real>();
            assert_close(
                contracted.gradient[[moved_atom, cart]],
                expected,
                2.0e-12,
                "contracted finite EEQBC Cartesian response",
            );
        }
    }
    for row in 0..3 {
        for col in 0..3 {
            let expected = (0..structure.natoms)
                .map(|atom| adjoint[atom] * full.dqd_l[[row, col, atom]])
                .sum::<Real>();
            assert_close(
                contracted.sigma[[row, col]],
                expected,
                2.0e-12,
                "contracted finite EEQBC strain response",
            );
        }
    }
}

#[test]
fn qvszp_effective_charge_response_includes_eeqbc_charge_response() {
    let bohr = 1.8897259886;
    let mut structure = Structure::new(
        vec![
            Element::from_symbol("C").unwrap(),
            Element::from_symbol("O").unwrap(),
            Element::from_symbol("H").unwrap(),
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.18 * bohr, 0.03 * bohr, 0.0),
            Point3::new(-0.65 * bohr, 0.84 * bohr, 0.0),
        ],
    )
    .unwrap();

    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let parameters = Eeqbc2025Parameters::gxtb_2025();
    let translations = array![[0.0, 0.0, 0.0]];
    let positions = structure_positions_array(&structure);
    let mut cache = model.new_cache();
    let eeqbc_response = model
        .solve_charges_with_derivatives(
            Eeqbc2025SolveInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &parameters,
            &mut cache,
        )
        .unwrap();
    let (qvszp_cn, qvszp_dcndr, _) =
        qvszp_coordination_numbers_with_derivatives(&structure, translations.view()).unwrap();
    let qvszp_parameters = gxtb_qvszp_effective_charge_parameters();

    let moved_atom = 1;
    let cart = 0;
    let step = 1.0e-5;
    let saved = structure.positions[moved_atom][cart];
    structure.positions[moved_atom][cart] = saved + step;
    let plus = qvszp_effective_charges_for_structure(&structure);
    structure.positions[moved_atom][cart] = saved - step;
    let minus = qvszp_effective_charges_for_structure(&structure);
    structure.positions[moved_atom][cart] = saved;

    for atom in 0..structure.natoms {
        let atomic_number = structure.elements[atom].atomic_number() as usize;
        let q = eeqbc_response.charges[atom];
        let derivatives = qvszp_effective_charge_derivatives(
            q,
            qvszp_cn[atom],
            q,
            qvszp_parameters[atomic_number - 1],
        )
        .unwrap();
        let analytic = (derivatives.charge + derivatives.eeqbc_charge)
            * eeqbc_response.dqdr[[cart, moved_atom, atom]]
            + derivatives.coordination_number * qvszp_dcndr[[cart, moved_atom, atom]];
        let numerical = (plus[atom] - minus[atom]) / (2.0 * step);
        assert!(
            (analytic - numerical).abs() < 3.0e-6,
            "q-vSZP effective-charge response mismatch atom={atom}: analytic={analytic:.16e} numerical={numerical:.16e}"
        );
    }
}

fn structure_positions_array(structure: &Structure) -> Array2<Real> {
    let mut positions = Array2::<Real>::zeros((structure.natoms, 3));
    for atom in 0..structure.natoms {
        positions[[atom, 0]] = structure.positions[atom].x;
        positions[[atom, 1]] = structure.positions[atom].y;
        positions[[atom, 2]] = structure.positions[atom].z;
    }
    positions
}

fn eeqbc_gxtb_charges(structure: &Structure) -> Vec<Real> {
    let model = Eeqbc2025Model::from_structure(structure).unwrap();
    let parameters = Eeqbc2025Parameters::gxtb_2025();
    let translations = array![[0.0, 0.0, 0.0]];
    let positions = structure_positions_array(structure);
    let mut cache = model.new_cache();
    model
        .solve_charges(
            Eeqbc2025SolveInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &parameters,
            &mut cache,
        )
        .unwrap();
    cache.charges.to_vec()
}

fn qvszp_effective_charges_for_structure(structure: &Structure) -> Vec<Real> {
    let charges = eeqbc_gxtb_charges(structure);
    let cn = qvszp_coordination_numbers(structure).unwrap();
    let parameters = gxtb_qvszp_effective_charge_parameters();
    let atomic_numbers = structure
        .elements
        .iter()
        .map(|element| element.atomic_number() as usize)
        .collect::<Vec<_>>();
    qvszp_effective_charges(
        &atomic_numbers,
        &charges,
        cn.as_slice().unwrap(),
        &charges,
        &parameters,
    )
    .unwrap()
    .to_vec()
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
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();
    model
        .solve_eeqbc2025(
            ChargeEquilibrationInput {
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

    // Production default is closed binary `gxtb_2025` EEQBC (not older .eeq /
    // multicharge_2025). Values match ARM64 LLDB q-vSZP charge / get_qeff probes.
    let expected_qvszp_charges = [-0.33341855227710043, 0.1667092761385502, 0.1667092761385502];
    let expected_qvszp_cn = [1.0417325062067428, 0.5208662531033714, 0.5208662531033714];
    let expected_normal = [
        -0.07690875892375719,
        0.45338274732884193,
        0.45338274732884193,
    ];
    let expected_h0 = [-0.03702146994098871, 0.3062218254099106, 0.3062218254099106];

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
        .expect("crates/tb should be two levels below workspace root")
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

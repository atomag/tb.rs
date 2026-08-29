use super::super::*;
use crate::xtb::acp::{AcpModel, AcpParameters};
use crate::xtb::gxtb::environment::gxtb_internal_coordination_numbers;
use crate::xtb::qvszp::gxtb_qvszp_basis_table;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;

fn close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    super::assert_close(label, actual, expected, tolerance);
}

fn weight_fixture() -> [GxtbAcpWeightInputF32; 4] {
    [
        GxtbAcpWeightInputF32 {
            base_coefficient: 0.25,
            coordination_number: 1.2,
            average_coordination_number: 2.4,
            coefficient_cn_scale: 0.5,
        },
        GxtbAcpWeightInputF32 {
            base_coefficient: -0.7,
            coordination_number: 3.1,
            average_coordination_number: 1.8,
            coefficient_cn_scale: -0.2,
        },
        GxtbAcpWeightInputF32 {
            base_coefficient: 1.3,
            coordination_number: 0.0,
            average_coordination_number: 4.2,
            coefficient_cn_scale: 0.0,
        },
        GxtbAcpWeightInputF32 {
            base_coefficient: -0.11,
            coordination_number: 6.0,
            average_coordination_number: 0.39211,
            coefficient_cn_scale: 0.03,
        },
    ]
}

fn contraction_fixture() -> GxtbAcpContractionF32 {
    let nao = 7usize;
    let naux = 11usize;
    let overlap = (0..nao)
        .flat_map(|row| {
            (0..naux).map(move |aux| {
                0.07 * (row + 1) as f32 - 0.031 * (aux + 1) as f32 + 0.0023 * (row * aux) as f32
            })
        })
        .collect();
    let weights = (0..naux)
        .map(|aux| {
            let magnitude = 0.08 * (aux + 1) as f32;
            if aux % 2 == 0 {
                magnitude
            } else {
                -magnitude
            }
        })
        .collect();
    GxtbAcpContractionF32 {
        nao: nao as u32,
        naux: naux as u32,
        overlap,
        weights,
    }
}

fn f64_contraction_reference(input: &GxtbAcpContractionF32) -> Vec<f32> {
    let nao = input.nao as usize;
    let naux = input.naux as usize;
    let mut output = vec![0.0_f32; nao * nao];
    for row in 0..nao {
        for col in 0..nao {
            let mut sum = 0.0_f64;
            for aux in 0..naux {
                sum += f64::from(input.overlap[row * naux + aux])
                    * f64::from(input.weights[aux])
                    * f64::from(input.overlap[col * naux + aux]);
            }
            output[row * nao + col] = sum as f32;
        }
    }
    output
}

#[test]
fn gxtb_acp_weights_match_si_eq_80_and_finite_difference() {
    let inputs = weight_fixture();
    let actual = gxtb_acp_weights_f32(&inputs).unwrap();
    for (index, (input, output)) in inputs.iter().zip(&actual).enumerate() {
        let expected_derivative =
            input.base_coefficient * input.coefficient_cn_scale / input.average_coordination_number;
        let expected_weight = input.base_coefficient
            * (1.0
                + input.coefficient_cn_scale * input.coordination_number
                    / input.average_coordination_number);
        close(
            &format!("ACP Eq. 80 weight {index}"),
            output.weight,
            expected_weight,
            2.0e-7,
        );
        close(
            &format!("ACP Eq. 80 CN derivative {index}"),
            output.cn_derivative,
            expected_derivative,
            2.0e-7,
        );

        let step = 2.0e-3;
        let mut plus = *input;
        let mut minus = *input;
        plus.coordination_number += step;
        minus.coordination_number = (minus.coordination_number - step).max(0.0);
        if input.coordination_number > step {
            let numeric = (gxtb_acp_weights_f32(&[plus]).unwrap()[0].weight
                - gxtb_acp_weights_f32(&[minus]).unwrap()[0].weight)
                / (2.0 * step);
            close(
                &format!("ACP Eq. 80 finite-difference derivative {index}"),
                output.cn_derivative,
                numeric,
                3.0e-5,
            );
        }
    }
}

#[test]
fn gxtb_acp_hamiltonian_matches_signed_f64_contraction_and_is_symmetric() {
    let input = contraction_fixture();
    let actual = gxtb_acp_hamiltonian_f32(&input).unwrap();
    let expected = f64_contraction_reference(&input);
    let nao = input.nao as usize;
    for row in 0..nao {
        for col in 0..nao {
            let index = row * nao + col;
            close(
                &format!("ACP signed contraction ({row},{col})"),
                actual[index],
                expected[index],
                3.0e-6,
            );
            close(
                &format!("ACP symmetry ({row},{col})"),
                actual[index],
                actual[col * nao + row],
                3.0e-6,
            );
        }
    }
}

#[test]
fn gxtb_acp_hamiltonian_matches_production_water_projector_source() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();
    let basis = gxtb_qvszp_basis_table()
        .gxtb_descriptor_basis_set(&structure, &[0.0, 0.0, 0.0])
        .unwrap();
    let translations = Array2::zeros((1, 3));
    let coordination_numbers =
        gxtb_internal_coordination_numbers(&structure, translations.view()).unwrap();
    let model = AcpModel::new(AcpParameters::from_gxtb_tables()).unwrap();
    let source = model
        .projector_source(
            &structure,
            &basis,
            coordination_numbers
                .as_slice()
                .expect("water internal CN must be contiguous"),
        )
        .unwrap();
    let overlap = source.materialize_overlap();
    let input = GxtbAcpContractionF32 {
        nao: source.nao() as u32,
        naux: source.naux() as u32,
        overlap: overlap.iter().map(|value| *value as f32).collect(),
        weights: source.weights.iter().map(|value| *value as f32).collect(),
    };
    let actual = gxtb_acp_hamiltonian_f32(&input).unwrap();
    let expected = source.hamiltonian().unwrap();
    for ((row, col), &reference) in expected.indexed_iter() {
        let tolerance = 2.0e-4 * (reference.abs() as f32).max(1.0);
        close(
            &format!("production water ACP ({row},{col})"),
            actual[row * source.nao() + col],
            reference as f32,
            tolerance,
        );
    }
}

#[test]
fn gxtb_acp_rejects_invalid_weight_and_contraction_inputs() {
    let invalid_weight = GxtbAcpWeightInputF32 {
        base_coefficient: 1.0,
        coordination_number: 1.0,
        average_coordination_number: 0.0,
        coefficient_cn_scale: 0.5,
    };
    assert!(gxtb_acp_weights_f32(&[invalid_weight]).is_err());

    let invalid_contraction = GxtbAcpContractionF32 {
        nao: 2,
        naux: 3,
        overlap: vec![0.0; 5],
        weights: vec![1.0; 3],
    };
    assert!(gxtb_acp_hamiltonian_f32(&invalid_contraction).is_err());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_gxtb_acp_matches_cpu_f32_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping g-xTB ACP Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let weight_inputs = weight_fixture();
    let cpu_weights = gxtb_acp_weights_f32(&weight_inputs).unwrap();
    let gpu_weights = context.gxtb_acp_weights_f32(&weight_inputs).unwrap();
    for (index, (actual, expected)) in gpu_weights.iter().zip(&cpu_weights).enumerate() {
        close(
            &format!("Metal ACP weight {index}"),
            actual.weight,
            expected.weight,
            2.0e-7,
        );
        close(
            &format!("Metal ACP CN derivative {index}"),
            actual.cn_derivative,
            expected.cn_derivative,
            2.0e-7,
        );
    }

    let contraction = contraction_fixture();
    let cpu_hamiltonian = gxtb_acp_hamiltonian_f32(&contraction).unwrap();
    let gpu_hamiltonian = context.gxtb_acp_hamiltonian_f32(&contraction).unwrap();
    for (index, (&actual, &expected)) in gpu_hamiltonian.iter().zip(&cpu_hamiltonian).enumerate() {
        close(
            &format!("Metal ACP Hamiltonian {index}"),
            actual,
            expected,
            4.0e-6,
        );
    }
}

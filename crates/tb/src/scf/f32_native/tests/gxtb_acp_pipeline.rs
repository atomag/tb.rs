use super::super::*;
use crate::xtb::acp::{AcpModel, AcpParameters};
use crate::xtb::gxtb::environment::gxtb_internal_coordination_numbers;
use crate::xtb::qvszp::{gxtb_qvszp_basis_table, QvszpShellDescriptor};
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;

fn shell_input(atom: u32, descriptor: &QvszpShellDescriptor) -> GxtbQvszpShellInputF32 {
    GxtbQvszpShellInputF32 {
        angular: descriptor.angular as u32,
        atom,
        primitives: descriptor
            .primitives
            .iter()
            .map(|primitive| GxtbQvszpPrimitiveF32 {
                exponent: primitive.exponent as f32,
                base_coefficient: primitive.base_coefficient as f32,
                charge_coefficient: primitive.charge_coefficient as f32,
            })
            .collect(),
    }
}

fn assert_vector_gate(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label} extent");
    let mut delta2 = 0.0_f64;
    let mut reference2 = 0.0_f64;
    let mut max_delta = 0.0_f32;
    let mut max_reference = 0.0_f32;
    for (&value, &reference) in actual.iter().zip(expected) {
        let delta = value - reference;
        delta2 += f64::from(delta) * f64::from(delta);
        reference2 += f64::from(reference) * f64::from(reference);
        max_delta = max_delta.max(delta.abs());
        max_reference = max_reference.max(reference.abs());
    }
    let relative = delta2.sqrt() / reference2.sqrt().max(1.0e-20);
    assert!(
        relative <= 1.0e-3,
        "{label}: relative Frobenius error {relative:.6e} exceeds 1e-3"
    );
    let max_tolerance = 4.0e-5 + 1.0e-3 * max_reference;
    assert!(
        max_delta <= max_tolerance,
        "{label}: max error {max_delta:.6e} exceeds {max_tolerance:.6e}"
    );
}

fn synthetic_fixture() -> (
    Vec<GxtbQvszpAtomF32>,
    Vec<[f32; 3]>,
    Vec<GxtbQvszpShellInputF32>,
    Vec<GxtbAcpProjectorF32>,
    f32,
) {
    let atoms = vec![
        GxtbQvszpAtomF32 {
            charge: -0.27,
            coordination_number: 1.9,
            eeqbc_charge: -0.22,
            parameters: [1.03, 0.11, 0.07, -0.021],
        },
        GxtbQvszpAtomF32 {
            charge: 0.34,
            coordination_number: 3.4,
            eeqbc_charge: 0.29,
            parameters: [0.96, -0.05, 0.12, 0.017],
        },
    ];
    let positions = vec![[0.1, -0.2, 0.3], [1.23, 0.47, -0.58]];
    let mut shells = Vec::new();
    let mut projectors = Vec::new();
    for atom in 0..2u32 {
        for angular in 0..=3u32 {
            shells.push(GxtbQvszpShellInputF32 {
                angular,
                atom,
                primitives: vec![
                    GxtbQvszpPrimitiveF32 {
                        exponent: 0.69 + 0.17 * angular as f32 + 0.06 * atom as f32,
                        base_coefficient: 0.51 - 0.027 * angular as f32,
                        charge_coefficient: 0.028 + 0.005 * angular as f32,
                    },
                    GxtbQvszpPrimitiveF32 {
                        exponent: 1.28 + 0.12 * angular as f32 + 0.04 * atom as f32,
                        base_coefficient: -0.16 + 0.014 * angular as f32,
                        charge_coefficient: -0.012 + 0.002 * angular as f32,
                    },
                ],
            });
            projectors.push(GxtbAcpProjectorF32 {
                atom,
                angular,
                exponent: 0.44 + 0.21 * angular as f32 + 0.08 * atom as f32,
                weight: GxtbAcpWeightInputF32 {
                    base_coefficient: if (atom + angular) % 2 == 0 {
                        0.18 + 0.031 * angular as f32
                    } else {
                        -0.14 - 0.027 * angular as f32
                    },
                    coordination_number: atoms[atom as usize].coordination_number,
                    average_coordination_number: 1.7 + 0.23 * angular as f32,
                    coefficient_cn_scale: 0.19,
                },
            });
        }
    }
    (atoms, positions, shells, projectors, 1.0e12)
}

fn water_fixture() -> (
    Vec<GxtbQvszpAtomF32>,
    Vec<[f32; 3]>,
    Vec<GxtbQvszpShellInputF32>,
    Vec<GxtbAcpProjectorF32>,
    f32,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
) {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();
    let positions = structure
        .positions
        .iter()
        .map(|position| [position.x as f32, position.y as f32, position.z as f32])
        .collect::<Vec<_>>();
    let table = gxtb_qvszp_basis_table();
    let effective_charges = vec![0.0; structure.natoms];
    let basis = table
        .gxtb_descriptor_basis_set(&structure, &effective_charges)
        .unwrap();
    let qvszp_atoms = (0..structure.natoms)
        .map(|_| GxtbQvszpAtomF32 {
            charge: 0.0,
            coordination_number: 0.0,
            eeqbc_charge: 0.0,
            parameters: [1.0, 0.0, 0.0, 0.0],
        })
        .collect::<Vec<_>>();
    let mut qvszp_shells = Vec::new();
    for atom in 0..structure.natoms {
        let atomic_number = structure.elements[atom].atomic_number() as usize;
        for descriptor in table.gxtb_element_shell_descriptors(atomic_number).unwrap() {
            qvszp_shells.push(shell_input(atom as u32, &descriptor));
        }
    }

    let translations = Array2::zeros((1, 3));
    let coordination_numbers =
        gxtb_internal_coordination_numbers(&structure, translations.view()).unwrap();
    let parameters = AcpParameters::from_gxtb_tables();
    let model = AcpModel::new(parameters.clone()).unwrap();
    let source = model
        .projector_source(
            &structure,
            &basis,
            coordination_numbers
                .as_slice()
                .expect("water internal CN must be contiguous"),
        )
        .unwrap();
    let mut projectors = Vec::new();
    for atom in 0..structure.natoms {
        let atomic_number = structure.elements[atom].atomic_number() as usize;
        let element = &parameters.elements[atomic_number - 1];
        for channel in &element.channels {
            projectors.push(GxtbAcpProjectorF32 {
                atom: atom as u32,
                angular: channel.angular as u32,
                exponent: channel.exponent as f32,
                weight: GxtbAcpWeightInputF32 {
                    base_coefficient: channel.coefficient as f32,
                    coordination_number: coordination_numbers[atom] as f32,
                    average_coordination_number: element.average_coordination_number as f32,
                    coefficient_cn_scale: parameters.global.coefficient_cn_scale as f32,
                },
            });
        }
    }
    let expected_overlap = source
        .materialize_overlap()
        .iter()
        .map(|value| *value as f32)
        .collect::<Vec<_>>();
    let expected_weights = source.weights.iter().map(|value| *value as f32).collect();
    let expected_hamiltonian = source
        .hamiltonian()
        .unwrap()
        .iter()
        .map(|value| *value as f32)
        .collect::<Vec<_>>();
    (
        qvszp_atoms,
        positions,
        qvszp_shells,
        projectors,
        basis.intcut as f32,
        expected_overlap,
        expected_weights,
        expected_hamiltonian,
    )
}

#[test]
fn resident_gxtb_acp_matches_production_water_overlap_weights_and_hamiltonian() {
    let (atoms, positions, shells, projectors, intcut, overlap, weights, hamiltonian) =
        water_fixture();
    let actual = gxtb_acp_from_qvszp_f32(&atoms, &positions, &shells, &projectors, intcut).unwrap();
    assert_vector_gate("resident CPU water ACP overlap", &actual.overlap, &overlap);
    assert_vector_gate("resident CPU water ACP weights", &actual.weights, &weights);
    assert_vector_gate(
        "resident CPU water ACP Hamiltonian",
        &actual.hamiltonian,
        &hamiltonian,
    );
    let nao = actual.nao as usize;
    for row in 0..nao {
        for col in 0..nao {
            let delta =
                (actual.hamiltonian[row * nao + col] - actual.hamiltonian[col * nao + row]).abs();
            assert!(
                delta <= 2.0e-5,
                "resident ACP symmetry ({row},{col})={delta:.6e}"
            );
        }
    }
}

#[test]
fn resident_gxtb_acp_rejects_unsupported_projector_angular_momentum() {
    let (atoms, positions, shells, mut projectors, intcut) = synthetic_fixture();
    projectors[0].angular = 4;
    assert!(gxtb_acp_from_qvszp_f32(&atoms, &positions, &shells, &projectors, intcut).is_err());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_gxtb_acp_matches_cpu_through_f_shells_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping resident g-xTB ACP Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let (atoms, positions, shells, projectors, intcut) = synthetic_fixture();
    let cpu = gxtb_acp_from_qvszp_f32(&atoms, &positions, &shells, &projectors, intcut).unwrap();
    let gpu = context
        .gxtb_acp_from_qvszp_f32(&atoms, &positions, &shells, &projectors, intcut)
        .unwrap();
    assert_eq!(gpu.nao, cpu.nao);
    assert_eq!(gpu.naux, cpu.naux);
    assert_vector_gate(
        "resident Metal s/p/d/f ACP Hamiltonian",
        &gpu.hamiltonian,
        &cpu.hamiltonian,
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_gxtb_acp_matches_production_water_hamiltonian() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping resident water ACP Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);

    let (atoms, positions, shells, projectors, intcut, _, _, expected) = water_fixture();
    let gpu = context
        .gxtb_acp_from_qvszp_f32(&atoms, &positions, &shells, &projectors, intcut)
        .unwrap();
    assert_vector_gate(
        "resident Metal water ACP Hamiltonian",
        &gpu.hamiltonian,
        &expected,
    );
}

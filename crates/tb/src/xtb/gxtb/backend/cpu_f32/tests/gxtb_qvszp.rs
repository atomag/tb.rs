use super::super::*;
use crate::basis::r#type::Cgto;
use crate::integral::overlap::overlap_cgto;
use crate::xtb::qvszp::{
    gxtb_h0_qvszp_effective_charge_parameters, gxtb_qvszp_basis_table,
    gxtb_qvszp_effective_charge_parameters, qvszp_effective_charge, QvszpEffectiveChargeParameters,
    QvszpShellDescriptor,
};

fn close_relative(label: &str, actual: f32, expected: f32, absolute: f32, relative: f32) {
    let error = (actual - expected).abs();
    let tolerance = absolute + relative * expected.abs();
    assert!(
        error <= tolerance,
        "{label}: actual={actual:.9e}, expected={expected:.9e}, error={error:.3e}, tolerance={tolerance:.3e}"
    );
}

fn atom_input(
    charge: f32,
    coordination_number: f32,
    eeqbc_charge: f32,
    parameters: QvszpEffectiveChargeParameters,
) -> GxtbQvszpAtomF32 {
    GxtbQvszpAtomF32 {
        charge,
        coordination_number,
        eeqbc_charge,
        parameters: [
            parameters.k0 as f32,
            parameters.k1 as f32,
            parameters.k2 as f32,
            parameters.k3 as f32,
        ],
    }
}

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

fn production_fixture() -> (
    Vec<GxtbQvszpAtomF32>,
    Vec<GxtbQvszpShellInputF32>,
    Vec<(usize, QvszpShellDescriptor)>,
) {
    let table = gxtb_qvszp_basis_table();
    let parameters = gxtb_qvszp_effective_charge_parameters();

    let oxygen_parameters = parameters[7];
    let iron_parameters = gxtb_h0_qvszp_effective_charge_parameters(26, parameters[25]).unwrap();
    let atoms = vec![
        atom_input(-0.37, 1.84, -0.29, oxygen_parameters),
        atom_input(0.43, 4.15, 0.31, iron_parameters),
    ];

    let mut shells = Vec::new();
    let mut descriptors = Vec::new();
    for descriptor in table.gxtb_element_shell_descriptors(8).unwrap() {
        shells.push(shell_input(0, &descriptor));
        descriptors.push((0, descriptor));
    }
    for descriptor in table.gxtb_h0_element_shell_descriptors(26).unwrap() {
        shells.push(shell_input(1, &descriptor));
        descriptors.push((1, descriptor));
    }
    (atoms, shells, descriptors)
}

#[test]
fn gxtb_qvszp_preparation_matches_normal_and_h0_source_descriptors() {
    let (atoms, shells, descriptors) = production_fixture();
    let actual = gxtb_qvszp_prepare_shells_f32(&atoms, &shells).unwrap();
    assert_eq!(actual.len(), descriptors.len());

    for (shell_index, (prepared, (atom_index, descriptor))) in
        actual.iter().zip(&descriptors).enumerate()
    {
        let atom = atoms[*atom_index];
        let parameters = QvszpEffectiveChargeParameters {
            k0: atom.parameters[0] as f64,
            k1: atom.parameters[1] as f64,
            k2: atom.parameters[2] as f64,
            k3: atom.parameters[3] as f64,
        };
        let effective_charge = qvszp_effective_charge(
            atom.charge as f64,
            atom.coordination_number as f64,
            atom.eeqbc_charge as f64,
            parameters,
        );
        let state = descriptor.normalization_state(effective_charge).unwrap();
        let coefficients = descriptor.materialized_coefficients(state).unwrap();
        let derivatives = descriptor
            .materialized_coefficient_derivatives(state)
            .unwrap();
        let self_overlap = 1.0 / (state.normalization * state.normalization);

        close_relative(
            &format!("q-vSZP shell {shell_index} effective charge"),
            prepared.effective_charge,
            effective_charge as f32,
            3.0e-7,
            3.0e-6,
        );
        close_relative(
            &format!("q-vSZP shell {shell_index} self overlap"),
            prepared.self_overlap,
            self_overlap as f32,
            3.0e-6,
            2.0e-4,
        );
        close_relative(
            &format!("q-vSZP shell {shell_index} normalization"),
            prepared.normalization,
            state.normalization as f32,
            3.0e-6,
            2.0e-4,
        );
        close_relative(
            &format!("q-vSZP shell {shell_index} normalization derivative"),
            prepared.normalization_derivative,
            state.normalization_derivative as f32,
            4.0e-6,
            4.0e-4,
        );
        for primitive in 0..descriptor.primitives.len() {
            close_relative(
                &format!("q-vSZP shell {shell_index} coefficient {primitive}"),
                prepared.coefficients[primitive],
                coefficients[primitive] as f32,
                4.0e-6,
                4.0e-4,
            );
            close_relative(
                &format!("q-vSZP shell {shell_index} derivative {primitive}"),
                prepared.coefficient_derivatives[primitive],
                derivatives[primitive] as f32,
                5.0e-6,
                6.0e-4,
            );
        }

        let cgto = Cgto {
            angular: descriptor.angular,
            nprim: prepared.exponents.len(),
            exponents: prepared
                .exponents
                .iter()
                .map(|value| *value as f64)
                .collect(),
            coefficients: prepared
                .coefficients
                .iter()
                .map(|value| *value as f64)
                .collect(),
            gamma: 0.0,
        };
        let derivative_cgto = Cgto {
            angular: descriptor.angular,
            nprim: prepared.exponents.len(),
            exponents: prepared
                .exponents
                .iter()
                .map(|value| *value as f64)
                .collect(),
            coefficients: prepared
                .coefficient_derivatives
                .iter()
                .map(|value| *value as f64)
                .collect(),
            gamma: 0.0,
        };
        let zero = [0.0_f64; 3];
        let normalized_overlap = overlap_cgto(&cgto, &cgto, 0.0, &zero, 1.0e12)[[0, 0]];
        let normalized_overlap_derivative =
            2.0 * overlap_cgto(&derivative_cgto, &cgto, 0.0, &zero, 1.0e12)[[0, 0]];
        assert!(
            (normalized_overlap - 1.0).abs() <= 6.0e-4,
            "q-vSZP shell {shell_index} is not normalized: {normalized_overlap:.9e}"
        );
        assert!(
            normalized_overlap_derivative.abs() <= 1.0e-3,
            "q-vSZP shell {shell_index} normalized response is nonzero: {normalized_overlap_derivative:.9e}"
        );
    }
}

#[test]
fn gxtb_qvszp_preparation_rejects_invalid_coordination_number() {
    let (mut atoms, shells, _) = production_fixture();
    atoms[0].coordination_number = -1.0;
    assert!(gxtb_qvszp_prepare_shells_f32(&atoms, &shells).is_err());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_gxtb_qvszp_preparation_matches_cpu_f32_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping g-xTB q-vSZP Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let (atoms, shells, _) = production_fixture();
    let cpu = gxtb_qvszp_prepare_shells_f32(&atoms, &shells).unwrap();
    let gpu = context
        .gxtb_qvszp_prepare_shells_f32(&atoms, &shells)
        .unwrap();
    for (shell_index, (actual, expected)) in gpu.iter().zip(&cpu).enumerate() {
        for (label, actual, expected) in [
            (
                "effective charge",
                actual.effective_charge,
                expected.effective_charge,
            ),
            ("self overlap", actual.self_overlap, expected.self_overlap),
            (
                "normalization",
                actual.normalization,
                expected.normalization,
            ),
            (
                "normalization derivative",
                actual.normalization_derivative,
                expected.normalization_derivative,
            ),
        ] {
            close_relative(
                &format!("Metal q-vSZP shell {shell_index} {label}"),
                actual,
                expected,
                5.0e-6,
                3.0e-4,
            );
        }
        for primitive in 0..actual.coefficients.len() {
            close_relative(
                &format!("Metal q-vSZP shell {shell_index} coefficient {primitive}"),
                actual.coefficients[primitive],
                expected.coefficients[primitive],
                5.0e-6,
                4.0e-4,
            );
            close_relative(
                &format!("Metal q-vSZP shell {shell_index} derivative {primitive}"),
                actual.coefficient_derivatives[primitive],
                expected.coefficient_derivatives[primitive],
                6.0e-6,
                6.0e-4,
            );
        }
    }
}

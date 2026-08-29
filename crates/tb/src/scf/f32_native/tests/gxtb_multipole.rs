use super::super::*;
use crate::basis::r#type::Cgto;
use crate::integral::multipole::{multipole_cgto_into, MultipoleCgtoWorkspace};
use crate::xtb::qvszp::gxtb_qvszp_basis_table;

fn close_gate(label: &str, actual: f32, expected: f32) {
    let error = (actual - expected).abs();
    let tolerance = 2.0e-5 + 1.0e-3 * expected.abs();
    assert!(
        error <= tolerance,
        "{label}: actual={actual:.9e}, expected={expected:.9e}, error={error:.3e}, tolerance={tolerance:.3e}"
    );
}

fn synthetic_shell(angular: u32) -> GxtbGaussianShellF32 {
    GxtbGaussianShellF32 {
        angular,
        exponents: vec![0.83 + 0.11 * angular as f32, 1.37 + 0.07 * angular as f32],
        coefficients: vec![0.72 - 0.03 * angular as f32, -0.21 + 0.02 * angular as f32],
    }
}

fn cgto(shell: &GxtbGaussianShellF32) -> Cgto {
    Cgto {
        angular: shell.angular as usize,
        nprim: shell.exponents.len(),
        exponents: shell.exponents.iter().map(|value| *value as f64).collect(),
        coefficients: shell
            .coefficients
            .iter()
            .map(|value| *value as f64)
            .collect(),
        gamma: 0.0,
    }
}

fn synthetic_fixture() -> (Vec<GxtbGaussianShellF32>, Vec<GxtbMultipolePairF32>) {
    let shells = (0..=3).map(synthetic_shell).collect::<Vec<_>>();
    let mut pairs = Vec::new();
    for row in 0..shells.len() {
        for col in 0..shells.len() {
            let index = row * shells.len() + col;
            pairs.push(GxtbMultipolePairF32 {
                row_shell: row as u32,
                col_shell: col as u32,
                displacement: [
                    0.73 + 0.017 * index as f32,
                    -0.41 + 0.013 * row as f32,
                    0.29 - 0.011 * col as f32,
                ],
                intcut: 1.0e12,
            });
        }
    }
    (shells, pairs)
}

fn compare_with_f64_reference(
    label: &str,
    shells: &[GxtbGaussianShellF32],
    pairs: &[GxtbMultipolePairF32],
    actual: &[GxtbMultipoleBlockF32],
) {
    assert_eq!(actual.len(), pairs.len());
    for (pair_index, (pair, block)) in pairs.iter().zip(actual).enumerate() {
        let row = cgto(&shells[pair.row_shell as usize]);
        let col = cgto(&shells[pair.col_shell as usize]);
        let vector = [
            pair.displacement[0] as f64,
            pair.displacement[1] as f64,
            pair.displacement[2] as f64,
        ];
        let r2 = vector.iter().map(|value| value * value).sum::<f64>();
        let mut reference = MultipoleCgtoWorkspace::default();
        multipole_cgto_into(&row, &col, r2, &vector, pair.intcut as f64, &mut reference);
        let rows = gxtb_spherical_count_f32(block.row_angular);
        let cols = gxtb_spherical_count_f32(block.col_angular);
        assert_eq!(block.values.len(), rows * cols);
        for row_index in 0..rows {
            for col_index in 0..cols {
                let index = row_index * cols + col_index;
                let value = block.values[index];
                close_gate(
                    &format!("{label} pair {pair_index} overlap ({row_index},{col_index})"),
                    value.overlap,
                    reference.overlap[[row_index, col_index]] as f32,
                );
                for component in 0..3 {
                    close_gate(
                        &format!(
                            "{label} pair {pair_index} dipole {component} ({row_index},{col_index})"
                        ),
                        value.dipole[component],
                        reference.dipole[component][[row_index, col_index]] as f32,
                    );
                }
                for component in 0..6 {
                    close_gate(
                        &format!(
                            "{label} pair {pair_index} quadrupole {component} ({row_index},{col_index})"
                        ),
                        value.quadrupole[component],
                        reference.quadrupole[component][[row_index, col_index]] as f32,
                    );
                }
                let trace = value.quadrupole[0] + value.quadrupole[3] + value.quadrupole[5];
                assert!(
                    trace.abs() <= 4.0e-5,
                    "{label} pair {pair_index} quadrupole trace ({row_index},{col_index})={trace:.9e}"
                );
            }
        }
    }
}

#[test]
fn gxtb_fused_multipole_matches_maintained_f64_through_f_shells() {
    let (shells, pairs) = synthetic_fixture();
    let actual = gxtb_multipole_shell_pairs_f32(&shells, &pairs).unwrap();
    compare_with_f64_reference("synthetic s/p/d/f", &shells, &pairs, &actual);
}

#[test]
fn gxtb_h0_qvszp_shells_flow_directly_into_fused_multipole() {
    let table = gxtb_qvszp_basis_table();
    let mut cgtos = Vec::new();
    for (atomic_number, effective_charge) in [(8usize, -0.24_f64), (1usize, 0.13_f64)] {
        for descriptor in table
            .gxtb_h0_element_shell_descriptors(atomic_number)
            .unwrap()
        {
            let state = descriptor.normalization_state(effective_charge).unwrap();
            cgtos.push(descriptor.materialized_cgto(state).unwrap());
        }
    }
    let shells = cgtos
        .iter()
        .map(GxtbGaussianShellF32::from_cgto)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let oxygen_shell_count = table.gxtb_h0_element_shell_descriptors(8).unwrap().len();
    let mut pairs = Vec::new();
    for oxygen_shell in 0..oxygen_shell_count {
        for hydrogen_shell in oxygen_shell_count..shells.len() {
            pairs.push(GxtbMultipolePairF32 {
                row_shell: hydrogen_shell as u32,
                col_shell: oxygen_shell as u32,
                displacement: [1.433_55, 0.0, 0.952_958_64],
                intcut: 1.0e12,
            });
        }
    }
    let actual = gxtb_multipole_shell_pairs_f32(&shells, &pairs).unwrap();
    compare_with_f64_reference("H0 q-vSZP O-H", &shells, &pairs, &actual);
}

#[test]
fn gxtb_fused_multipole_screening_and_validation_are_explicit() {
    let shell = synthetic_shell(0);
    let zero = gxtb_multipole_shell_pairs_f32(
        std::slice::from_ref(&shell),
        &[GxtbMultipolePairF32 {
            row_shell: 0,
            col_shell: 0,
            displacement: [20.0, 0.0, 0.0],
            intcut: 1.0,
        }],
    )
    .unwrap();
    assert!(zero[0]
        .values
        .iter()
        .all(|value| value == &GxtbMultipoleValueF32::default()));

    let invalid = GxtbGaussianShellF32 {
        angular: 4,
        exponents: vec![1.0],
        coefficients: vec![1.0],
    };
    assert!(gxtb_multipole_shell_pairs_f32(
        &[invalid],
        &[GxtbMultipolePairF32 {
            row_shell: 0,
            col_shell: 0,
            displacement: [1.0, 0.0, 0.0],
            intcut: 10.0,
        }],
    )
    .is_err());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_gxtb_fused_multipole_matches_cpu_f32_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping g-xTB fused multipole Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let (shells, pairs) = synthetic_fixture();
    let cpu = gxtb_multipole_shell_pairs_f32(&shells, &pairs).unwrap();
    let gpu = context
        .gxtb_multipole_shell_pairs_f32(&shells, &pairs)
        .unwrap();
    for (pair_index, (actual, expected)) in gpu.iter().zip(&cpu).enumerate() {
        for (value_index, (actual, expected)) in
            actual.values.iter().zip(&expected.values).enumerate()
        {
            for (label, actual, expected) in [
                ("overlap", actual.overlap, expected.overlap),
                ("dipole x", actual.dipole[0], expected.dipole[0]),
                ("dipole y", actual.dipole[1], expected.dipole[1]),
                ("dipole z", actual.dipole[2], expected.dipole[2]),
                ("qxx", actual.quadrupole[0], expected.quadrupole[0]),
                ("qxy", actual.quadrupole[1], expected.quadrupole[1]),
                ("qxz", actual.quadrupole[2], expected.quadrupole[2]),
                ("qyy", actual.quadrupole[3], expected.quadrupole[3]),
                ("qyz", actual.quadrupole[4], expected.quadrupole[4]),
                ("qzz", actual.quadrupole[5], expected.quadrupole[5]),
            ] {
                close_gate(
                    &format!("Metal pair {pair_index} value {value_index} {label}"),
                    actual,
                    expected,
                );
            }
        }
    }
}

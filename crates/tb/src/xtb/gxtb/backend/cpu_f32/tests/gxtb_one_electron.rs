use super::super::*;
use crate::xtb::gxtb::Model as GxtbModel;
use mctc::io::{Element, Structure};
use nalgebra::Point3;

fn close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    super::assert_close(label, actual, expected, tolerance);
}

fn fixture() -> GxtbOneElectronInputF32 {
    let nao = 5usize;
    let h_eht = (0..nao * nao)
        .map(|index| -0.51 + 0.013 * index as f32)
        .collect();
    let h_h1_anisotropy = (0..nao * nao)
        .map(|index| 0.007 * ((index % 7) as f32 - 3.0))
        .collect();
    let h_acp = (0..nao * nao)
        .map(|index| -0.004 * ((index % 5) as f32 + 1.0))
        .collect();
    GxtbOneElectronInputF32 {
        nao: nao as u32,
        h_eht,
        h_h1_anisotropy,
        h_acp,
    }
}

#[test]
fn gxtb_one_electron_recomposition_preserves_component_addition_order() {
    let input = fixture();
    let actual = gxtb_one_electron_hamiltonian_f32(&input).unwrap();
    for index in 0..actual.len() {
        let expected = (input.h_eht[index] + input.h_h1_anisotropy[index]) + input.h_acp[index];
        close(
            &format!("one-electron recomposition value {index}"),
            actual[index],
            expected,
            0.0,
        );
    }
}

#[test]
fn gxtb_one_electron_recomposition_matches_prepared_water_owner() {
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
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let one_electron = &prepared.one_electron;
    let nao = one_electron.hamiltonian.nrows();
    let input = GxtbOneElectronInputF32 {
        nao: nao as u32,
        h_eht: one_electron
            .h_eht
            .iter()
            .map(|value| *value as f32)
            .collect(),
        h_h1_anisotropy: one_electron
            .h_h1_anisotropy
            .iter()
            .map(|value| *value as f32)
            .collect(),
        h_acp: one_electron
            .h_acp
            .iter()
            .map(|value| *value as f32)
            .collect(),
    };
    let actual = gxtb_one_electron_hamiltonian_f32(&input).unwrap();
    for ((row, col), &expected) in one_electron.hamiltonian.indexed_iter() {
        close(
            &format!("prepared water one-electron ({row},{col})"),
            actual[row * nao + col],
            expected as f32,
            3.0e-6,
        );
    }
}

#[test]
fn gxtb_one_electron_recomposition_rejects_mismatched_component_extent() {
    let mut input = fixture();
    input.h_acp.pop();
    assert!(gxtb_one_electron_hamiltonian_f32(&input).is_err());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_gxtb_one_electron_recomposition_matches_cpu_f32_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping g-xTB one-electron Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let input = fixture();
    let cpu = gxtb_one_electron_hamiltonian_f32(&input).unwrap();
    let gpu = context.gxtb_one_electron_hamiltonian_f32(&input).unwrap();
    for (index, (&actual, &expected)) in gpu.iter().zip(&cpu).enumerate() {
        close(
            &format!("Metal one-electron value {index}"),
            actual,
            expected,
            0.0,
        );
    }
}

use super::super::*;

fn close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    super::assert_close(label, actual, expected, tolerance);
}

fn synthetic_fixture() -> GxtbH1FieldInputF32 {
    GxtbH1FieldInputF32 {
        atom_count: 3,
        offsets: vec![0, 2, 4, 6],
        terms: vec![
            GxtbH1FieldTermF32 {
                displacement: [1.2, -0.4, 0.7],
                pair_scale: 0.31,
                reference_distance: 2.1,
                sign: -1.0,
            },
            GxtbH1FieldTermF32 {
                displacement: [-0.8, 1.1, 0.3],
                pair_scale: -0.22,
                reference_distance: 1.7,
                sign: 1.0,
            },
            GxtbH1FieldTermF32 {
                displacement: [1.2, -0.4, 0.7],
                pair_scale: 0.31,
                reference_distance: 2.1,
                sign: 1.0,
            },
            GxtbH1FieldTermF32 {
                displacement: [0.5, 0.9, -1.3],
                pair_scale: 0.47,
                reference_distance: 2.4,
                sign: -1.0,
            },
            GxtbH1FieldTermF32 {
                displacement: [-0.8, 1.1, 0.3],
                pair_scale: -0.22,
                reference_distance: 1.7,
                sign: -1.0,
            },
            GxtbH1FieldTermF32 {
                displacement: [0.5, 0.9, -1.3],
                pair_scale: 0.47,
                reference_distance: 2.4,
                sign: 1.0,
            },
        ],
        steepness: 1.5,
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_released_gxtb_static_h1_field_matches_cpu_f32_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping released g-xTB static H1 field Metal test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let input = synthetic_fixture();
    let cpu = gxtb_h1_anisotropy_field_f32(&input).unwrap();
    let gpu = context.gxtb_h1_anisotropy_field_f32(&input).unwrap();
    for atom in 0..input.atom_count as usize {
        for component in 0..3 {
            close(
                &format!("Metal static H1 field atom {atom} component {component}"),
                gpu[atom][component],
                cpu[atom][component],
                2.0e-6,
            );
        }
    }
}

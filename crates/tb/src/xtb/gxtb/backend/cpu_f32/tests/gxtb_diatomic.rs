use super::super::*;
use crate::ceh::diat_trafo::diat_trafo_released_gxtb;
use ndarray::Array2;

fn close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    super::assert_close(label, actual, expected, tolerance);
}

fn patterned_values(rows: usize, cols: usize, seed: f32) -> Vec<f32> {
    let mut values = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            values.push(
                seed + 0.017 * (row + 1) as f32 - 0.013 * (col + 1) as f32
                    + 0.0011 * (row * col) as f32,
            );
        }
    }
    values
}

fn fixture() -> Vec<GxtbDiatomicOverlapBlockF32> {
    vec![
        GxtbDiatomicOverlapBlockF32 {
            row_shell_count: 1,
            col_shell_count: 1,
            displacement: [1.2, -0.3, 0.7],
            scales: [1.4, 0.9, 1.1],
            overlap: vec![0.53],
        },
        GxtbDiatomicOverlapBlockF32 {
            row_shell_count: 2,
            col_shell_count: 2,
            displacement: [1.3, -0.8, 0.4],
            scales: [1.7, 0.65, 1.2],
            overlap: patterned_values(4, 4, 0.08),
        },
        GxtbDiatomicOverlapBlockF32 {
            row_shell_count: 3,
            col_shell_count: 2,
            displacement: [-0.6, 1.1, 0.9],
            scales: [1.25, 0.82, 1.4],
            overlap: patterned_values(9, 4, -0.11),
        },
        GxtbDiatomicOverlapBlockF32 {
            row_shell_count: 3,
            col_shell_count: 3,
            displacement: [0.73, -0.41, 0.29],
            scales: [2.0, 1.5, 1.25],
            overlap: patterned_values(9, 9, 0.03),
        },
        GxtbDiatomicOverlapBlockF32 {
            row_shell_count: 4,
            col_shell_count: 4,
            displacement: [-0.52, 0.37, 1.21],
            scales: [1.33, 0.77, 1.09],
            overlap: patterned_values(16, 16, -0.04),
        },
    ]
}

fn released_f64_reference(block: &GxtbDiatomicOverlapBlockF32) -> Vec<f32> {
    let rows = gxtb_diatomic_dimension_f32(block.row_shell_count).unwrap();
    let cols = gxtb_diatomic_dimension_f32(block.col_shell_count).unwrap();
    let mut overlap = Array2::<f64>::zeros((rows, cols));
    for row in 0..rows {
        for col in 0..cols {
            overlap[[row, col]] = f64::from(block.overlap[row * cols + col]);
        }
    }
    diat_trafo_released_gxtb(
        &mut overlap,
        &block.displacement.map(f64::from),
        f64::from(block.scales[0]),
        f64::from(block.scales[1]),
        f64::from(block.scales[2]),
        block.row_shell_count as usize,
        block.col_shell_count as usize,
    );
    overlap.iter().map(|value| *value as f32).collect()
}

#[test]
fn gxtb_diatomic_native_f32_matches_released_f64_value_path_through_f_shells() {
    let blocks = fixture();
    let actual = gxtb_diatomic_scaled_overlap_blocks_f32(&blocks).unwrap();
    for (block_index, (input, output)) in blocks.iter().zip(&actual).enumerate() {
        let expected = released_f64_reference(input);
        for (value_index, (&value, &reference)) in output.overlap.iter().zip(&expected).enumerate()
        {
            close(
                &format!("g-xTB diatomic block {block_index} value {value_index}"),
                value,
                reference,
                3.5e-5,
            );
        }
    }
}

#[test]
fn gxtb_diatomic_matches_released_water_oh_boundary() {
    let mut overlap = vec![0.0_f32; 16];
    overlap[0] = 0.509584906987;
    overlap[2 * 4] = 0.235888760679;
    overlap[3 * 4] = 0.354851007823;
    let block = GxtbDiatomicOverlapBlockF32 {
        row_shell_count: 2,
        col_shell_count: 2,
        displacement: [1.433550017589, 0.0, 0.952958649028],
        scales: [2.5699512641058604, 0.0, 3.5],
        overlap,
    };
    let actual = gxtb_diatomic_scaled_overlap_blocks_f32(&[block]).unwrap();
    let first_column = [
        actual[0].overlap[0],
        actual[0].overlap[4],
        actual[0].overlap[8],
        actual[0].overlap[12],
    ];
    let expected = [1.309608375880, 0.0, 0.606222618696, 0.911949796123];
    for index in 0..4 {
        close(
            &format!("released water O-H diatomic value {index}"),
            first_column[index],
            expected[index],
            2.0e-6,
        );
    }
}

#[test]
fn unit_diatomic_scales_round_trip_every_supported_block_shape() {
    let mut blocks = fixture();
    for block in &mut blocks {
        block.scales = [1.0, 1.0, 1.0];
    }
    let actual = gxtb_diatomic_scaled_overlap_blocks_f32(&blocks).unwrap();
    for (block_index, (input, output)) in blocks.iter().zip(&actual).enumerate() {
        for (value_index, (&value, &reference)) in
            output.overlap.iter().zip(&input.overlap).enumerate()
        {
            close(
                &format!("unit-scale round trip block {block_index} value {value_index}"),
                value,
                reference,
                2.5e-5,
            );
        }
    }
}

#[test]
fn f_harmonics_remain_unscaled() {
    let mut overlap = vec![0.0_f32; 16 * 16];
    overlap[9 * 16 + 9] = 0.73;
    overlap[15 * 16 + 15] = -0.41;
    let block = GxtbDiatomicOverlapBlockF32 {
        row_shell_count: 4,
        col_shell_count: 4,
        displacement: [0.73, -0.41, 0.29],
        scales: [2.0, 1.5, 1.25],
        overlap,
    };
    let actual = gxtb_diatomic_scaled_overlap_blocks_f32(&[block]).unwrap();
    close("first f harmonic", actual[0].overlap[9 * 16 + 9], 0.73, 0.0);
    close(
        "last f harmonic",
        actual[0].overlap[15 * 16 + 15],
        -0.41,
        0.0,
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_diatomic_z_axis_is_finite_and_distance_scale_invariant() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let mut blocks = Vec::new();
    for shells in [2_u32, 3, 4] {
        for sign in [-1.0_f32, 1.0] {
            for distance in [1.0_f32, 1.8897262, 7.0 * 1.8897262, 26.456165, 31.234567] {
                let dimension = (shells * shells) as usize;
                blocks.push(GxtbDiatomicOverlapBlockF32 {
                    row_shell_count: shells,
                    col_shell_count: shells,
                    displacement: [0.0, 0.0, sign * distance],
                    scales: [1.4, 0.8, 1.2],
                    overlap: patterned_values(dimension, dimension, 0.04),
                });
            }
        }
    }
    let results = context
        .gxtb_diatomic_scaled_overlap_blocks_f32(&blocks)
        .unwrap();
    for (block, result) in blocks.iter().zip(&results) {
        // The exact z-axis transform depends on its sign, independently of the
        // distance. The unit-vector reference follows the existing f64
        // tblite/released-g-xTB harmonic matrix and needs no normalization.
        let mut unit = block.clone();
        unit.displacement[2] = block.displacement[2].signum();
        let reference = released_f64_reference(&unit);
        for (index, (&actual, expected)) in result.overlap.iter().zip(reference).enumerate() {
            assert!(
                actual.is_finite(),
                "nonfinite z-axis transform: displacement={:?}, index={index}",
                block.displacement
            );
            assert!((actual - expected).abs() < 3.5e-5,
                "z-axis scale invariance: displacement={:?}, index={index}, actual={actual}, expected={expected}", block.displacement);
        }
    }
}

#[test]
fn gxtb_diatomic_rejects_invalid_extents_and_zero_distance() {
    let invalid_extent = GxtbDiatomicOverlapBlockF32 {
        row_shell_count: 5,
        col_shell_count: 1,
        displacement: [1.0, 0.0, 0.0],
        scales: [1.0; 3],
        overlap: vec![0.0],
    };
    assert!(gxtb_diatomic_scaled_overlap_blocks_f32(&[invalid_extent]).is_err());

    let zero_distance = GxtbDiatomicOverlapBlockF32 {
        row_shell_count: 1,
        col_shell_count: 1,
        displacement: [0.0; 3],
        scales: [1.0; 3],
        overlap: vec![1.0],
    };
    assert!(gxtb_diatomic_scaled_overlap_blocks_f32(&[zero_distance]).is_err());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_gxtb_diatomic_matches_cpu_f32_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping g-xTB diatomic Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let blocks = fixture();
    let cpu = gxtb_diatomic_scaled_overlap_blocks_f32(&blocks).unwrap();
    let gpu = context
        .gxtb_diatomic_scaled_overlap_blocks_f32(&blocks)
        .unwrap();
    for (block_index, (actual, expected)) in gpu.iter().zip(&cpu).enumerate() {
        for (value_index, (&value, &reference)) in
            actual.overlap.iter().zip(&expected.overlap).enumerate()
        {
            close(
                &format!("Metal g-xTB diatomic block {block_index} value {value_index}"),
                value,
                reference,
                2.5e-5,
            );
        }
    }
}

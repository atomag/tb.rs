use super::super::*;

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_square_matmul_workgroup_variants_match_baseline() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping square-matmul workgroup parity test: {error}");
            return;
        }
    };
    for n in [31_usize, 66, 96, 132, 198, 256] {
        let square = n * n;
        let left = (0..square)
            .map(|index| ((index.wrapping_mul(17).wrapping_add(3) % 251) as f32 - 125.0) * 1.0e-3)
            .collect::<Vec<_>>();
        let right = (0..square)
            .map(|index| ((index.wrapping_mul(29).wrapping_add(11) % 257) as f32 - 128.0) * 8.0e-4)
            .collect::<Vec<_>>();
        let baseline = context
            .square_matmul_variant_f32(&left, &right, n, "square_matmul_tiled_main")
            .expect("baseline tiled square matrix product");
        for entry_point in [
            "square_matmul_tiled_16x8_main",
            "square_matmul_tiled_16x16_main",
        ] {
            let candidate = context
                .square_matmul_variant_f32(&left, &right, n, entry_point)
                .expect("specialized tiled square matrix product");
            assert_eq!(candidate.len(), baseline.len());
            for (index, (&actual, &expected)) in candidate.iter().zip(&baseline).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "n={n} entry={entry_point} output={index}: {actual:.9e} versus {expected:.9e}"
                );
            }
        }
    }
}

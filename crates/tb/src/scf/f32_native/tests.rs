use super::*;

#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_acp_pipeline.rs"]
mod gxtb_acp_pipeline;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_h0_pipeline.rs"]
mod gxtb_h0_pipeline;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_prepared.rs"]
mod gxtb_prepared;
#[path = "../../xtb/gxtb/backend/cpu_f32/tests/gxtb_scf.rs"]
mod gxtb_scf;

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_full_fock_diis_tracks_f64_on_correlated_history() {
    use crate::scf::fock_diis::{FockDiisMixer, GxtbScfPolicy};

    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    // Exercise one element per lane, a partial workgroup, and long strided dots.
    for n in [16usize, 33, 792] {
        let mut raw_focks = Vec::new();
        for cycle in 0..6usize {
            let mut matrix = vec![0.0_f32; n * n];
            for row in 0..n {
                for col in row..n {
                    let index = row * n + col;
                    let base = if row == col {
                        -1.2 + 0.015 * row as f64
                    } else {
                        ((index * 17 + 5) % 31) as f64 * 2.0e-4 - 3.0e-3
                    };
                    let mut value = base;
                    for mode in 0..9usize {
                        let pattern = (((row + 1) * (mode + 3) + (col + 2) * (mode * 5 + 1)) % 23)
                            as f64
                            - 11.0;
                        let decay = 0.79 - 0.031 * mode as f64;
                        let amplitude = 0.018 / (mode + 1) as f64;
                        value += amplitude * decay.powi(cycle as i32) * pattern;
                    }
                    let value = value as f32;
                    matrix[row * n + col] = value;
                    matrix[col * n + row] = value;
                }
            }
            raw_focks.push(matrix);
        }

        let references = raw_focks.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let gpu = context
            .resident_fock_diis_sequence_f32(&references)
            .expect("resident correlated-DIIS sequence");
        assert_eq!(gpu.len(), raw_focks.len());
        let mut cpu = FockDiisMixer::from_policy(n, 1, &GxtbScfPolicy::production_defaults());
        let mut coefficient_error_max = 0.0_f64;
        let mut mixed_error_max = 0.0_f64;
        for (cycle, (raw, actual)) in raw_focks.iter().zip(&gpu).enumerate() {
            let mut fock = ndarray::Array2::from_shape_vec(
                (n, n),
                raw.iter().copied().map(f64::from).collect(),
            )
            .expect("correlated DIIS matrix");
            cpu.extrapolate_for_cycle(cycle, std::slice::from_mut(&mut fock), None)
                .expect("f64 correlated-DIIS step");
            assert_eq!(actual.mixed_fock.len(), fock.len());
            assert!(actual.mixed_fock.iter().all(|value| value.is_finite()));
            let mixed_error = fock
                .iter()
                .zip(&actual.mixed_fock)
                .map(|(&expected, &value)| (expected - f64::from(value)).abs())
                .fold(0.0_f64, f64::max);
            if let Some(expected) = cpu.last_coefficients() {
                assert_eq!(expected.len(), actual.history_len);
                assert!(actual.coefficients.len() >= expected.len());
                assert!(actual.coefficients[expected.len()..]
                    .iter()
                    .all(|&value| value == 0.0));
                assert!(actual.coefficients.iter().all(|value| value.is_finite()));
                let coefficient_error = expected
                    .iter()
                    .zip(&actual.coefficients)
                    .map(|(&reference, &value)| (reference - f64::from(value)).abs())
                    .fold(0.0_f64, f64::max);
                eprintln!("CORRELATED_DIIS n={n} cycle={} coefficient_error={coefficient_error:e} mixed_error={mixed_error:e}", cycle + 1);
                coefficient_error_max = coefficient_error_max.max(coefficient_error);
            }
            mixed_error_max = mixed_error_max.max(mixed_error);
        }
        assert!(
            coefficient_error_max <= 2.0e-5,
            "n={n} coefficient error {coefficient_error_max:e}"
        );
        assert!(
            mixed_error_max <= 1.0e-6,
            "n={n} mixed-Fock error {mixed_error_max:e}"
        );
    }
}


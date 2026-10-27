//! Resident EEQBC preparation, solve and reverse-chain acceptance.
use super::*;
use ndarray::{Array1, Array2};
#[path = "gxtb_direct_eeqbc_geometry_tests.rs"]
mod geometry_tests;
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct EeqState {
    descriptor: [f32; 4],
    chain: [f32; 4],
    solve: [f32; 4],
    adjoints: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LuParams {
    counts: [u32; 4],
    values: [f32; 4],
}
struct LuGraph {
    steps: Vec<Step>,
    _params: Vec<wgpu::Buffer>,
    _factors: wgpu::Buffer,
    pivots: wgpu::Buffer,
}
impl LuGraph {
    fn new(
        context: &WebGpuContext,
        n: usize,
        matrix: &wgpu::Buffer,
        states: &wgpu::Buffer,
        status: &wgpu::Buffer,
    ) -> Self {
        Self::new_with_kkt_gauge(context, n, matrix, states, status, false)
    }
    fn new_with_kkt_gauge(
        context: &WebGpuContext,
        n: usize,
        matrix: &wgpu::Buffer,
        states: &wgpu::Buffer,
        status: &wgpu::Buffer,
        kkt_gauge: bool,
    ) -> Self {
        let factors = context
            .create_output::<f32>("resident LU factors", n * n)
            .unwrap();
        let pivots = context
            .create_output::<u32>("resident LU pivot permutation", n)
            .unwrap();
        let mut params = Vec::new();
        let mut steps = Vec::new();
        for (entry, k, groups) in std::iter::once((
            "gxtb_response_lu_copy_main",
            0,
            [2, (n * n).div_ceil(128) as u32, 1],
        ))
        .chain((0..n).flat_map(|k| {
            [
                ("gxtb_response_lu_pivot_main", k, [1, 1, 1]),
                (
                    "gxtb_response_lu_update_main",
                    k,
                    [n.div_ceil(8) as u32, n.div_ceil(8) as u32, 1],
                ),
            ]
        }))
        .chain((0..2).map(|transpose| ("gxtb_response_lu_solve_main", transpose, [1, 1, 1])))
        {
            let p = context.create_uniform(
                "resident LU immutable pivot parameters",
                &LuParams {
                    counts: [
                        n as u32,
                        k as u32,
                        if entry == "gxtb_response_lu_solve_main" {
                            k as u32
                        } else {
                            0
                        },
                        0,
                    ],
                    values: [1e-12, 4e-5, 1e-7, if kkt_gauge { 1.0 } else { 0.0 }],
                },
            );
            steps.push(shader_step(
                context,
                entry,
                &[
                    (0, &p),
                    (1, matrix),
                    (2, &factors),
                    (3, &pivots),
                    (4, states),
                    (5, status),
                ],
                groups,
            ));
            params.push(p);
        }
        Self {
            steps,
            _params: params,
            _factors: factors,
            pivots,
        }
    }
    fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        for s in &self.steps {
            s.encode(context, encoder);
        }
    }
}
fn lu_run(
    context: &WebGpuContext,
    graph: &LuGraph,
    states: &wgpu::Buffer,
    status: &wgpu::Buffer,
    n: usize,
) -> (Vec<EeqState>, Vec<u32>, u32) {
    let mut encoder = context
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.clear_buffer(status, 0, None);
    graph.encode(context, &mut encoder);
    context
        .begin_readback_many(
            encoder,
            &[(states, n * 64), (&graph.pivots, n * 4), (status, 4)],
            "LU test terminal results",
        )
        .unwrap()
        .wait_decode(|s| {
            Ok((
                pod_slice_from_bytes::<EeqState>(s[0], n, "LU state")?.to_vec(),
                pod_slice_from_bytes::<u32>(s[1], n, "LU pivots")?.to_vec(),
                pod_slice_from_bytes::<u32>(s[2], 1, "LU status")?[0],
            ))
        })
        .unwrap()
}
fn nonsymmetric_fixture(n: usize) -> (Vec<f32>, Vec<EeqState>) {
    let matrix = (0..n * n)
        .map(|k| {
            let i = k / n;
            let j = k % n;
            let original = (i + n - 1) % n;
            if original == j {
                2.0 + 0.01 * original as f32
            } else {
                0.031 * ((original * 13 + j * 7) as f32).sin()
            }
        })
        .collect::<Vec<_>>();
    let states = (0..n)
        .map(|i| {
            let mut s = EeqState::zeroed();
            s.solve = [
                0.3 * (i as f32 * 0.21).cos(),
                0.2 * (i as f32 * 0.17).sin(),
                0.0,
                0.0,
            ];
            s
        })
        .collect();
    (matrix, states)
}
#[test]
fn direct_wgsl_lu_normal_and_transpose_match_lapack_with_pivoting_and_tails() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let n = 67;
    let (matrix, input) = nonsymmetric_fixture(n);
    let a = context
        .create_output::<f32>("LU nonsymmetric matrix", n * n)
        .unwrap();
    context.write_buffer(&a, 0, bytemuck::cast_slice(&matrix));
    let states = context
        .create_output::<EeqState>("LU paired RHS", n)
        .unwrap();
    context.write_buffer(&states, 0, bytemuck::cast_slice(&input));
    let status = context
        .create_output::<u32>("LU acceptance status", 1)
        .unwrap();
    let graph = LuGraph::new(&context, n, &a, &states, &status);
    let (actual, pivots, flag) = lu_run(&context, &graph, &states, &status, n);
    assert_eq!(flag, 0);
    assert!(pivots.iter().enumerate().any(|(i, &p)| i != p as usize));
    let matrix =
        Array2::from_shape_vec((n, n), matrix.into_iter().map(f64::from).collect()).unwrap();
    let mut maximum = 0.0_f64;
    let mut residual = 0.0_f64;
    for transpose in [false, true] {
        let matrix = if transpose {
            matrix.t().to_owned()
        } else {
            matrix.clone()
        };
        let b = Array1::from_iter(
            input
                .iter()
                .map(|s| f64::from(s.solve[usize::from(transpose)])),
        );
        let expected = crate::lapack::solve_linear(&matrix, &b).unwrap();
        for i in 0..n {
            let error =
                (f64::from(actual[i].solve[2 + usize::from(transpose)]) - expected[i]).abs();
            maximum = maximum.max(error);
            residual = residual.max(f64::from(actual[i].adjoints[2 + usize::from(transpose)]));
            assert!(
                error < 2e-6,
                "LU transpose={transpose} row={i} actual={:?} expected={} abs_error={error:e}",
                actual[i],
                expected[i]
            );
        }
    }
    let before = context.telemetry.snapshot();
    assert_eq!(
        lu_run(&context, &graph, &states, &status, n),
        (actual, pivots, 0)
    );
    let io = context.telemetry.snapshot().delta_since(before);
    assert_eq!(io.upload_bytes, 0);
    assert_eq!(io.buffer_allocations, 0);
    assert_eq!(io.pipeline_compilations, 0);
    eprintln!(
        "DIRECT_WGSL lu n={n} max_abs_error={maximum:e} max_componentwise_residual={residual:e}"
    );
}
/// A constant atomic RHS of the constrained EEQ matrix belongs entirely to
/// its Lagrange multiplier. Charges are exactly zero, so the original
/// componentwise residual exposes cancellation that generic nonzero-RHS
/// fixtures cannot exercise. The perturbations retain a nonzero charge solve.
#[test]
fn direct_wgsl_lu_kkt_constant_and_perturbed_rhs_keep_original_residual() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let n = 3;
    let a = context.create_output::<f32>("LU KKT matrix", n * n).unwrap();
    let states = context.create_output::<EeqState>("LU KKT paired RHS", n).unwrap();
    let status = context.create_output::<u32>("LU KKT status", 1).unwrap();
    let graph = LuGraph::new_with_kkt_gauge(&context, n, &a, &states, &status, true);
    let mut rejected = Vec::new();
    let mut maximum_error = 0.0_f64;
    for (case, (diagonal, off_diagonal, common)) in [
        (1.7_f32, 0.31_f32, 0.37_f32),
        (2.314, 0.733, 0.113),
        (1.19, 0.27, 0.811),
        (3.17, 0.91, 1.2345),
    ].into_iter().enumerate() {
        let matrix = vec![
            diagonal, off_diagonal, 1.0,
            off_diagonal, diagonal, 1.0,
            1.0, 1.0, 0.0,
        ];
        let exact_matrix = Array2::from_shape_vec(
            (n, n), matrix.iter().copied().map(f64::from).collect(),
        ).unwrap();
        context.write_buffer(&a, 0, bytemuck::cast_slice(&matrix));
        for perturbation in [0.0_f32, 1.0e-5] {
            let mut input = vec![EeqState::zeroed(); n];
            input[0].solve = [common + perturbation, 0.73 * common - perturbation, 0.0, 0.0];
            input[1].solve = [common - perturbation, 0.73 * common + perturbation, 0.0, 0.0];
            context.write_buffer(&states, 0, bytemuck::cast_slice(&input));
            let (actual, pivots, flag) = lu_run(&context, &graph, &states, &status, n);
            for transpose in [false, true] {
                let channel = usize::from(transpose);
                let rhs = Array1::from_iter(input.iter().map(|state| f64::from(state.solve[channel])));
                let expected = crate::lapack::solve_linear(
                    &if transpose { exact_matrix.t().to_owned() } else { exact_matrix.clone() },
                    &rhs,
                ).unwrap();
                for row in 0..n {
                    maximum_error = maximum_error.max(
                        (f64::from(actual[row].solve[2 + channel]) - expected[row]).abs(),
                    );
                }
                let solution = actual.iter().map(|state| state.solve[2 + channel]).collect::<Vec<_>>();
                let residual = actual.iter().map(|state| state.adjoints[2 + channel]).collect::<Vec<_>>();
                eprintln!("KKT_LU case={case} perturbation={perturbation:e} transpose={transpose} flag={flag} pivots={pivots:?} rhs={rhs:?} actual={solution:?} expected={expected:?} row_residual={residual:?}");
            }
            if flag != 0 {
                rejected.push((case, perturbation, flag));
            }
        }
    }
    assert!(maximum_error < 2.0e-6, "KKT solution error {maximum_error:e}");
    assert!(rejected.is_empty(), "accurate KKT solves rejected by original residual test: {rejected:?}");
}

#[test]
fn direct_wgsl_lu_kkt_structure_validation_and_nonzero_constraint() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let n = 3;
    // B need not be symmetric. Both normal and transpose gauge identities
    // depend only on the validated final row/column.
    let matrix = vec![1.7_f32, 0.31, 1.0, 0.23, 2.3, 1.0, 1.0, 1.0, 0.0];
    let mut input = vec![EeqState::zeroed(); n];
    input[0].solve = [0.37, 0.23, 0.0, 0.0];
    input[1].solve = [0.371, 0.229, 0.0, 0.0];
    input[2].solve = [0.17, -0.11, 0.0, 0.0];
    let a = context.create_output::<f32>("LU validated KKT matrix", n * n).unwrap();
    context.write_buffer(&a, 0, bytemuck::cast_slice(&matrix));
    let states = context
        .create_output::<EeqState>("LU nonzero KKT constraint", n)
        .unwrap();
    context.write_buffer(&states, 0, bytemuck::cast_slice(&input));
    let status = context.create_output::<u32>("LU KKT validation status", 1).unwrap();
    let graph = LuGraph::new_with_kkt_gauge(&context, n, &a, &states, &status, true);
    let first = lu_run(&context, &graph, &states, &status, n);
    assert_eq!(first.2, 0);
    let exact_matrix = Array2::from_shape_vec(
        (n, n), matrix.iter().copied().map(f64::from).collect(),
    ).unwrap();
    for transpose in [false, true] {
        let channel = usize::from(transpose);
        let rhs = Array1::from_iter(input.iter().map(|state| f64::from(state.solve[channel])));
        let expected = crate::lapack::solve_linear(
            &if transpose { exact_matrix.t().to_owned() } else { exact_matrix.clone() }, &rhs,
        ).unwrap();
        for row in 0..n {
            assert!((f64::from(first.0[row].solve[2 + channel]) - expected[row]).abs() < 2.0e-6);
        }
    }
    for (index, value) in [(2, 0.5_f32), (6, 0.5), (8, 0.1)] {
        let mut invalid = matrix.clone();
        invalid[index] = value;
        context.write_buffer(&a, 0, bytemuck::cast_slice(&invalid));
        assert_ne!(lu_run(&context, &graph, &states, &status, n).2 & 2, 0,
            "explicit KKT mode must reject a nonunit constraint row/column or nonzero multiplier diagonal");
        context.write_buffer(&a, 0, bytemuck::cast_slice(&matrix));
        assert_eq!(lu_run(&context, &graph, &states, &status, n), first);
    }
}

#[test]
fn direct_wgsl_lu_singular_nonfinite_rejection_and_recovery() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let n = 5;
    let (matrix, input) = nonsymmetric_fixture(n);
    let a = context
        .create_output::<f32>("LU invalid matrix test", n * n)
        .unwrap();
    let states = context
        .create_output::<EeqState>("LU invalid test state", n)
        .unwrap();
    context.write_buffer(&a, 0, bytemuck::cast_slice(&matrix));
    context.write_buffer(&states, 0, bytemuck::cast_slice(&input));
    let status = context
        .create_output::<u32>("LU invalid status", 1)
        .unwrap();
    let graph = LuGraph::new(&context, n, &a, &states, &status);
    let first = lu_run(&context, &graph, &states, &status, n);
    assert_eq!(first.2, 0);
    let mut invalid = matrix.clone();
    for col in 0..n {
        invalid[n + col] = invalid[col];
    }
    context.write_buffer(&a, 0, bytemuck::cast_slice(&invalid));
    let failed = lu_run(&context, &graph, &states, &status, n);
    assert_ne!(
        failed.2 & (16 | 32),
        0,
        "singular or inaccurate solve must be rejected"
    );
    invalid[0] = f32::INFINITY;
    context.write_buffer(&a, 0, bytemuck::cast_slice(&invalid));
    assert_ne!(lu_run(&context, &graph, &states, &status, n).2 & 4, 0);
    context.write_buffer(&a, 0, bytemuck::cast_slice(&matrix));
    assert_eq!(lu_run(&context, &graph, &states, &status, n), first);
}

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
                    values: [1e-12, 4e-5, 1e-7, 0.0],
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

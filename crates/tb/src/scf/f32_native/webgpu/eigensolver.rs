use super::super::{GeneralizedEigenOutputF32, GxtbMullikenInputF32, ScfSpectralOutputF32};
use super::block_jacobi::{BlockJacobiGraph, MAX_BLOCK_JACOBI_N};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

const MAX_JACOBI_N: usize = 256;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "tests/metric_ablation.rs"]
mod metric_ablation;

/// Local polar refinement of an approximate S-orthonormal orbital basis.
/// For E=C^T S C-I, C'=C(I-E/2) gives E'=-3E^2/4+E^3/4 in exact arithmetic.
/// The twofold product and residual avoid cancellation at the identity.
struct MetricRepairGraph {
    overlap: wgpu::Buffer,
    product: wgpu::Buffer,
    error: wgpu::Buffer,
    n: usize,
}

impl MetricRepairGraph {
    fn new(
        context: &WebGpuContext,
        overlap: &wgpu::Buffer,
        n: usize,
        residual: Option<&wgpu::Buffer>,
    ) -> Result<Self> {
        let square = n
            .checked_mul(n)
            .ok_or_else(|| Error::InvalidInput("metric extent overflow".into()))?;
        if n == 0 || n > MAX_BLOCK_JACOBI_N || overlap.size() != (square * size_of::<f32>()) as u64
        {
            return Err(Error::InvalidInput("invalid spectral metric extent".into()));
        }
        if residual.is_some_and(|buffer| {
            buffer.size() != (square * size_of::<f32>()) as u64 || buffer == overlap
        }) {
            return Err(Error::InvalidInput(
                "invalid spectral residual scratch".into(),
            ));
        }
        let error = match residual {
            Some(buffer) => buffer.clone(),
            None => context.create_output::<f32>("spectral metric residual", square)?,
        };
        Ok(Self {
            overlap: overlap.clone(),
            product: context.create_output::<[f32; 2]>("spectral compensated S C", square)?,
            error,
            n,
        })
    }

    fn project(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
        params: &wgpu::Buffer,
        basis: &wgpu::Buffer,
        fock: &wgpu::Buffer,
        output: &wgpu::Buffer,
    ) -> Result<()> {
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_metric_product_main")?,
            &[(0, params), (1, basis), (2, fock), (3, &self.product)],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_rayleigh_main")?,
            &[(0, params), (1, basis), (3, &self.product), (5, output)],
            groups,
            cursor,
        );
        Ok(())
    }

    fn encode(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
        params: &wgpu::Buffer,
        coefficients: &wgpu::Buffer,
        output: &wgpu::Buffer,
    ) -> Result<()> {
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_metric_product_main")?,
            &[
                (0, params),
                (1, coefficients),
                (2, &self.overlap),
                (3, &self.product),
            ],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_metric_error_main")?,
            &[
                (0, params),
                (1, coefficients),
                (3, &self.product),
                (4, &self.error),
            ],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_metric_correct_main")?,
            &[
                (0, params),
                (1, coefficients),
                (4, &self.error),
                (5, output),
            ],
            groups,
            cursor,
        );
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn terminal_frame_kernels_cover_odd_tiles_and_match_f64() {
    use ndarray::{Array2, ArrayView2};
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for n in [2_usize, 17, 31] {
        let mut v = (0..n).map(|i| ((i * 7 + 3) % 19) as f64 - 9.0).collect::<Vec<_>>();
        let norm = v.iter().map(|x| x*x).sum::<f64>().sqrt();
        for value in &mut v { *value /= norm; }
        let q = Array2::from_shape_fn((n,n), |(i,j)| {
            ((if i == j { 1.0001 } else { 0.0 }) - 2.0*v[i]*v[j]
                + 0.0003*((i*5+j*17) as f64).sin()) as f32
        });
        let x = Array2::from_shape_fn((n,n), |(i,j)| {
            ((if i == j { 1.0 + 0.01*i as f64 } else { 0.0 })
                + 0.003*((i*11+j*3) as f64).cos()) as f32
        });
        let qb = context.create_storage("frame oracle Q", q.as_slice().unwrap()).unwrap();
        let xb = context.create_storage("frame oracle X", x.as_slice().unwrap()).unwrap();
        let metric = context.create_mutable_readback_storage("frame poison metric", &vec![f32::NAN;n*n]).unwrap();
        let product = context.create_mutable_readback_storage("frame poison product", &vec![f32::NAN;n*n]).unwrap();
        let copied = context.create_mutable_readback_storage("frame poison copy", &vec![f32::NAN;n*n]).unwrap();
        let params = context.create_uniform("frame oracle params", &MatrixParamsGpu {
            n:n as u32, m:n as u32, inner:1, cols:0, diagonal_floor:0.0,
            reserved0:0.0, reserved1:0.0, reserved2:0.0,
        });
        let mut encoder = context.device.create_command_encoder(&Default::default());
        let groups = [div_ceil(n as u32,16),div_ceil(n as u32,16),1];
        context.encode_dispatch(&mut encoder, find_kernel("spectral_terminal_frame_metric_main").unwrap(),
            &[(0,&params),(1,&qb),(3,&metric)], groups);
        context.encode_dispatch(&mut encoder, find_kernel("spectral_terminal_frame_materialize_main").unwrap(),
            &[(0,&params),(1,&xb),(2,&qb),(3,&product)], groups);
        context.encode_dispatch(&mut encoder, find_kernel("spectral_terminal_frame_copy_main").unwrap(),
            &[(0,&params),(1,&qb),(3,&copied)], linear_workgroups_2d(div_ceil((n*n) as u32,64)));
        let values = context.begin_readback_many(encoder,
            &[(&metric,n*n*4),(&product,n*n*4),(&copied,n*n*4)], "frame odd-tile oracle",
        ).unwrap().wait_decode(|b| {
            (0..3).map(|i|pod_vec_from_bytes::<f32>(b[i],n*n,"frame oracle")).collect::<Result<Vec<_>>>()
        }).unwrap();
        let q64 = q.mapv(f64::from);
        let expected_metric = q64.t().dot(&q64)-Array2::<f64>::eye(n);
        let expected_product = x.mapv(f64::from).dot(&q64);
        for (index, expected) in [expected_metric, expected_product].iter().enumerate() {
            let actual = ArrayView2::from_shape((n,n),&values[index]).unwrap();
            for (&a,&b) in actual.iter().zip(expected) {
                assert!(a.is_finite() && (f64::from(a)-b).abs()<3e-7,
                    "n={n} output={index} actual={a:e} reference={b:e}");
            }
        }
        assert_eq!(values[2].as_slice(),q.as_slice().unwrap(),"full copy write coverage n={n}");
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn flat_dispatches_beyond_one_dimension_cover_every_element() {
    // n^2 / 64 = 68908 > 65535 workgroups: a flat 1D dispatch would be invalid.
    let n = 2100_usize;
    let flat = div_ceil((n * n) as u32, 64);
    assert!(flat > PORTABLE_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION);
    assert!(check_workgroup_dimensions("flat", [flat, 1, 1]).is_err());
    let groups = linear_workgroups_2d(flat);
    assert!(check_workgroup_dimensions("tiled", groups).is_ok());
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let source: Vec<f32> = (0..n * n).map(|i| (i % 4093) as f32 + 1.0).collect();
    let input = context.create_storage("flat dispatch input", &source).unwrap();
    let output = context
        .create_mutable_readback_storage("flat dispatch output", &vec![0.0_f32; n * n])
        .unwrap();
    let params = context.create_uniform("flat dispatch params", &MatrixParamsGpu {
        n: n as u32, m: n as u32, inner: 1, cols: 0, diagonal_floor: 0.0,
        reserved0: 0.0, reserved1: 0.0, reserved2: 0.0,
    });
    let mut encoder = context.device.create_command_encoder(&Default::default());
    context.encode_dispatch(
        &mut encoder,
        find_kernel("spectral_terminal_frame_copy_main").unwrap(),
        &[(0, &params), (1, &input), (3, &output)],
        groups,
    );
    let copied = context
        .begin_readback_many(encoder, &[(&output, n * n * 4)], "flat dispatch copy")
        .unwrap()
        .wait_decode(|b| pod_vec_from_bytes::<f32>(b[0], n * n, "flat dispatch copy"))
        .unwrap();
    assert!(copied == source, "every element of a 2D-tiled flat dispatch is copied");
    // Indirect dispatches are not rejected by the host check: probe what the
    // device does with an over-limit X count.
    let indirect = context.create_buffer(&wgpu::BufferDescriptor {
        label: Some("flat dispatch indirect"),
        size: 12,
        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    context.write_buffer(&indirect, 0, bytemuck::cast_slice(&[flat, 1_u32, 1]));
    context.write_buffer(&output, 0, bytemuck::cast_slice(&vec![0.0_f32; n * n]));
    let pipeline = context.pipeline(find_kernel("spectral_terminal_frame_copy_main").unwrap());
    let bind_group = context.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("flat dispatch indirect"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: input.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: output.as_entire_binding() },
        ],
    });
    let mut encoder = context.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups_indirect(&indirect, 0);
    }
    let indirect_copy = context
        .begin_readback_many(encoder, &[(&output, n * n * 4)], "flat dispatch indirect copy")
        .unwrap()
        .wait_decode(|b| pod_vec_from_bytes::<f32>(b[0], n * n, "flat dispatch indirect copy"))
        .unwrap();
    let copied_elements = indirect_copy.iter().zip(&source).filter(|(a, b)| a == b).count();
    eprintln!("INDIRECT_OVER_LIMIT groups={flat} copied={copied_elements} of {}", n * n);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn terminal_subulp_rotation_preserves_realized_secant_displacement() {
    use ndarray::{Array2, ArrayView2};
    // Exact two-orbital block and native f32 X from the public Li failure.
    let c = [0.18851862847805023_f32, 4.786667346954346,
             0.18852470815181732, -4.7866668701171875];
    let s = [7.045156002044678_f32, 7.023333549499512,
             7.023333549499512, 7.045156002044678];
    let x = [3.5179901123046875_f32, -3.251380205154419,
             -3.251380205154419, 3.5179901123046875];
    let direction = [0.0_f32, 1.2518135008576792e-6,
                     -1.2518135008576792e-6, 0.0];
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let fock = context.create_mutable_storage("rotation F", &[1.0_f32,0.0,0.0,1.0]).unwrap();
    let overlap = context.create_storage("rotation S", &s).unwrap();
    let mut graph = ScfSpectralResident::new_with_fock_buffers(
        &context, &[&fock], &x, [1.0; 2], 1, 2, 12, 1e-6,
    ).unwrap();
    graph.enable_metric_repair(&context, &overlap).unwrap();
    let frame = context.create_output::<f32>("rotation frame", 4).unwrap();
    let mut previous = None;
    for _epoch in 0..2 {
        context.write_buffer(graph.coefficients(0).unwrap(), 0, bytemuck::cast_slice(&c));
        context.write_buffer(&graph.channels[0].sorted_vectors, 0, bytemuck::cast_slice(&direction));
        context.write_buffer(&frame, 0, bytemuck::cast_slice(&[f32::NAN; 4]));
        let mut encoder = context.device.create_command_encoder(&Default::default());
        graph.encode_terminal_frame_start(&context, &mut encoder, &frame).unwrap();
        for _ in 0..16 {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            graph.encode_terminal_frame_update(
                &context, &mut pass, &mut ResidentDispatchCursor::direct(), &frame,
            ).unwrap();
        }
        let actual = context.begin_readback_many(
            encoder, &[(graph.coefficients(0).unwrap(), 16)], "rotation result",
        ).unwrap().wait_decode(|b| pod_vec_from_bytes::<f32>(b[0], 4, "rotation C")).unwrap();
        let initial = ArrayView2::from_shape((2, 2), &c).unwrap().mapv(f64::from);
        let final_c = ArrayView2::from_shape((2, 2), &actual).unwrap().mapv(f64::from);
        let metric = ArrayView2::from_shape((2, 2), &s).unwrap().mapv(f64::from);
        let delta = initial.t().dot(&metric.dot(&(&final_c - &initial)));
        let realized = 0.5 * (delta[[0, 1]] - delta[[1, 0]]);
        let requested = -0.5 * f64::from(direction[1]) * 16.0;
        let defect = final_c.t().dot(&metric.dot(&final_c)) - Array2::<f64>::eye(2);
        let metric_error = defect.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        eprintln!("TERMINAL_REPRESENTED_ROTATION requested={requested:e} realized={realized:e} metric={metric_error:e}");
        assert!((realized-requested).abs() < 0.25 * requested.abs());
        assert!(metric_error < 1e-6);
        if let Some(expected) = &previous { assert_eq!(&actual, expected, "frame generation reset"); }
        previous = Some(actual);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn terminal_physical_metric_pair_rounding_matches_f64() {
    use ndarray::{Array2, ArrayView2};
    // Captured +1.25e-5 public Li after the first physical polar pass.
    let c = [0.18860138952732086_f32, 4.7888102531433105,
             0.18847019970417023, -4.788815021514893];
    let s = [7.044091701507568_f32, 7.022288799285889,
             7.022288799285889, 7.044091701507568];
    let cd = ArrayView2::from_shape((2,2), &c).unwrap().mapv(f64::from);
    let sd = ArrayView2::from_shape((2,2), &s).unwrap().mapv(f64::from);
    let error = cd.t().dot(&sd.dot(&cd)) - Array2::<f64>::eye(2);
    assert!(error[[0,1]].abs() > 1e-6, "nonvacuous physical metric red");
    let expected = (&cd - &cd.dot(&error).mapv(|v| 0.5*v)).mapv(|v| v as f32);
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let overlap = context.create_storage("pair S", &s).unwrap();
    let input = context.create_storage("pair C", &c).unwrap();
    let output = context.create_output::<f32>("pair corrected C", 4).unwrap();
    let params = context.create_uniform("pair params", &MatrixParamsGpu {
        n:2, m:2, inner:0, cols:0, diagonal_floor:0.0,
        reserved0:0.0, reserved1:0.0, reserved2:0.0,
    });
    let graph = MetricRepairGraph::new(&context, &overlap, 2, None).unwrap();
    let mut encoder = context.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        graph.encode(&context, &mut pass, &mut ResidentDispatchCursor::direct(),
            &params, &input, &output).unwrap();
    }
    let actual = context.begin_readback_many(encoder, &[(&output,16)], "pair result")
        .unwrap().wait_decode(|b| pod_vec_from_bytes::<f32>(b[0],4,"pair C")).unwrap();
    assert_eq!(actual, expected.as_slice().unwrap());
    let final_c = ArrayView2::from_shape((2,2), &actual).unwrap().mapv(f64::from);
    let defect = final_c.t().dot(&sd.dot(&final_c)) - Array2::<f64>::eye(2);
    assert!(defect.iter().all(|v| v.abs() < 7e-7));
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn compensated_metric_repair_matches_f64_and_removes_drift() {
    use ndarray::{Array2, ArrayView2};
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for n in [1_usize, 7, 16, 17, 33, 132] {
        let mut v: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 19) as f64 - 9.0).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut v {
            *x /= norm;
        }
        let s = Array2::from_shape_fn((n, n), |(i, j)| {
            ((if i == j { 1.0 } else { 0.0 }) + 0.5 * v[i] * v[j]) as f32
        });
        let mut c = Array2::from_shape_fn((n, n), |(i, j)| {
            ((if i == j { 1.0 } else { 0.0 }) + (1.0 / 1.5_f64.sqrt() - 1.0) * v[i] * v[j]) as f32
        });
        for i in 0..n {
            c[[i, i]] *= 1.0002;
            if i + 1 < n {
                c[[i, i + 1]] += 0.0001;
            }
        }
        let sd = s.mapv(f64::from);
        let cd = c.mapv(f64::from);
        let product = sd.dot(&cd);
        let error = cd.t().dot(&product) - Array2::<f64>::eye(n);
        let expected = &cd - &cd.dot(&error).mapv(|x| 0.5 * x);
        let overlap = context
            .create_storage("metric oracle S", s.as_slice().unwrap())
            .unwrap();
        let input = context
            .create_storage("metric oracle C", c.as_slice().unwrap())
            .unwrap();
        let out = context
            .create_output::<f32>("metric oracle corrected", n * n)
            .unwrap();
        let params = context.create_uniform(
            "metric oracle params",
            &MatrixParamsGpu {
                n: n as u32,
                m: n as u32,
                inner: 0,
                cols: 0,
                diagonal_floor: 0.0,
                reserved0: 0.0,
                reserved1: 0.0,
                reserved2: 0.0,
            },
        );
        let graph = MetricRepairGraph::new(&context, &overlap, n, None).unwrap();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            graph
                .encode(
                    &context,
                    &mut pass,
                    &mut ResidentDispatchCursor::direct(),
                    &params,
                    &input,
                    &out,
                )
                .unwrap();
        }
        let (actual, sc, e) = context
            .begin_readback_many(
                encoder,
                &[
                    (&out, n * n * 4),
                    (&graph.product, n * n * 8),
                    (&graph.error, n * n * 4),
                ],
                "metric oracle outputs",
            )
            .unwrap()
            .wait_decode(|s| {
                Ok((
                    pod_vec_from_bytes::<f32>(s[0], n * n, "metric C")?,
                    pod_vec_from_bytes::<[f32; 2]>(s[1], n * n, "metric SC")?,
                    pod_vec_from_bytes::<f32>(s[2], n * n, "metric E")?,
                ))
            })
            .unwrap();
        if n > 1 {
            assert!(
                sc.iter().any(|x| x[1] != 0.0),
                "product low components lost"
            );
        }
        for (i, ((&a, &want), (&got, &p))) in actual
            .iter()
            .zip(&expected)
            .zip(e.iter().zip(&product))
            .enumerate()
        {
            assert!((f64::from(a) - want).abs() < 1.0e-7, "n={n} C[{i}]");
            assert!(
                (f64::from(got) - error.as_slice().unwrap()[i]).abs() < 5.0e-11,
                "n={n} E[{i}]"
            );
            assert!(
                (f64::from(sc[i][0]) + f64::from(sc[i][1]) - p).abs() < 3.0e-12,
                "n={n} SC[{i}]"
            );
        }
        let a = ArrayView2::from_shape((n, n), &actual)
            .unwrap()
            .mapv(f64::from);
        let after = a.t().dot(&sd.dot(&a)) - Array2::<f64>::eye(n);
        let before = error.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let residual = after.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        eprintln!("METRIC_REPAIR n={n} before={before:e} after={residual:e}");
        assert!(before > 2.0e-4 && residual < 3.0e-7 && residual < 0.001 * before);
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            graph
                .project(
                    &context,
                    &mut pass,
                    &mut ResidentDispatchCursor::direct(),
                    &params,
                    &input,
                    &overlap,
                    &out,
                )
                .unwrap();
        }
        let actual = context
            .begin_readback_many(encoder, &[(&out, n * n * 4)], "Rayleigh oracle")
            .unwrap()
            .wait_decode(|s| pod_vec_from_bytes::<f32>(s[0], n * n, "Rayleigh"))
            .unwrap();
        let reference = cd.t().dot(&product);
        for (i, (&a, &b)) in actual.iter().zip(&reference).enumerate() {
            assert!(
                (f64::from(a) - b).abs() < 1.2e-7,
                "n={n}, Rayleigh entry={i}"
            );
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn precision_spectral_policy_and_standalone_metric_ownership() {
    assert!(!ScfSpectralResident::precision_aware_dimension(528));
    assert!(ScfSpectralResident::precision_aware_dimension(529));
    assert!(ScfSpectralResident::precision_aware_dimension(1024));
    assert!(ScfSpectralResident::precision_aware_dimension(2772));
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let n = 17;
    let mut f = vec![0.0_f32; n * n];
    let mut identity = vec![0.0_f32; n * n];
    for i in 0..n {
        f[i * n + i] = -1.0 + 0.1 * i as f32;
        identity[i * n + i] = 1.0;
    }
    let fock = context.create_mutable_storage("ownership F", &f).unwrap();
    let overlap = context.create_storage("ownership S", &identity).unwrap();
    let mut graph = ScfSpectralResident::new_with_fock_buffers(
        &context,
        &[&fock],
        &identity,
        [3.0; 2],
        1,
        n,
        8,
        1.0e-6,
    )
    .unwrap();
    graph.enable_metric_repair(&context, &overlap).unwrap();
    *context
        .spectral_resident
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(graph);
    let x: Vec<f32> = identity.iter().map(|v| 0.5 * v).collect();
    let output = context
        .generalized_scf_spectral_step_resident_f32(&[&f], &x, [3.0; 2], 1, n, 8, 1.0e-6)
        .unwrap();
    for i in 0..n {
        for j in 0..n {
            let expected = if i == j && i < 3 { 0.5 } else { 0.0 };
            assert!(
                (output.densities[0][i * n + j] - expected).abs() < 1.0e-6,
                "({i},{j})"
            );
        }
    }
    assert!(!context
        .spectral_resident
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .unwrap()
        .precision_reconditioned());
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn precision_spectral_clustered_warm_recurrence_refreshes_metric() {
    use ndarray::{s, Array2, ArrayView2};
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let n = 33;
    let occupied = 12;
    let identity = Array2::<f64>::eye(n);
    let mut v: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 19) as f64 - 9.0).collect();
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut v {
        *x /= norm;
    }
    let vv = Array2::from_shape_fn((n, n), |(i, j)| v[i] * v[j]);
    let mut graph: Option<ScfSpectralResident> = None;
    let fock_buffer = context
        .create_mutable_storage("warm oracle F", &vec![0.0_f32; n * n])
        .unwrap();
    let mut worst_metric = 0.0_f64;
    let mut worst_residual = 0.0_f64;
    for cycle in 0..24 {
        let alpha = if cycle < 12 { 0.125 } else { 0.25 };
        let y = &identity + &vv.mapv(|x| alpha * x);
        let x = &identity + &vv.mapv(|x| (1.0 / (1.0 + alpha) - 1.0) * x);
        let overlap = y.dot(&y).mapv(|x| x as f32);
        let mut w: Vec<f64> = (0..n)
            .map(|i| ((i * 11 + cycle * 3 + 5) % 31) as f64 - 15.0)
            .collect();
        let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut w {
            *x /= norm;
        }
        let q = &identity - &Array2::from_shape_fn((n, n), |(i, j)| 2.0 * w[i] * w[j]);
        // Exact threefold clusters remain within the same occupation block.
        let d = Array2::from_diag(&ndarray::Array1::from_iter(
            (0..n).map(|i| -1.0 + 0.15 * (i / 3) as f64),
        ));
        let fock = y.dot(&q.dot(&d).dot(&q.t())).dot(&y).mapv(|x| x as f32);
        context.write_buffer(
            &fock_buffer,
            0,
            bytemuck::cast_slice(fock.as_slice().unwrap()),
        );
        if cycle == 0 || cycle == 12 {
            let x = context
                .create_storage("warm oracle X", x.mapv(|x| x as f32).as_slice().unwrap())
                .unwrap();
            let overlap_buffer = context
                .create_storage("warm oracle S", overlap.as_slice().unwrap())
                .unwrap();
            if let Some(graph) = &mut graph {
                assert!(graph.rebind_device_buffers(
                    &[&fock_buffer],
                    &x,
                    [occupied as f32; 2],
                    1,
                    n,
                    12,
                    1.0e-6
                ));
                graph
                    .enable_metric_repair(&context, &overlap_buffer)
                    .unwrap();
            } else {
                let mut new = ScfSpectralResident::new_with_device_buffers(
                    &context,
                    &[&fock_buffer],
                    &x,
                    [occupied as f32; 2],
                    1,
                    n,
                    12,
                    1.0e-6,
                )
                .unwrap();
                new.enable_metric_repair(&context, &overlap_buffer).unwrap();
                graph = Some(new);
            }
        }
        let graph = graph.as_ref().unwrap();
        assert_eq!(graph.channels[0].temp, graph.channels[0].sorted_vectors);
        assert_eq!(
            graph.metric_repair.as_ref().unwrap().error,
            graph.channels[0].projected
        );
        // These values must be fully overwritten before use, even during warm
        // recurrence and same-size metric replacement. Never poison persistent C/P.
        for buffer in [&graph.channels[0].temp, &graph.channels[0].projected] {
            context.write_buffer(buffer, 0, bytemuck::cast_slice(&vec![f32::NAN; n * n]));
        }
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            graph
                .encode_in_pass_with_cursor_from_basis(
                    &context,
                    &mut pass,
                    &mut ResidentDispatchCursor::direct(),
                    cycle != 0 && cycle != 12,
                )
                .unwrap();
        }
        let (c, e, p, state) = context
            .begin_readback_many(
                encoder,
                &[
                    (graph.coefficients(0).unwrap(), n * n * 4),
                    (graph.eigenvalues(0).unwrap(), n * 4),
                    (graph.density(0).unwrap(), n * n * 4),
                    (
                        graph.decomposition_state(0).unwrap(),
                        size_of::<super::block_jacobi::BlockJacobiState>(),
                    ),
                ],
                "warm oracle state",
            )
            .unwrap()
            .wait_decode(|s| {
                Ok((
                    pod_vec_from_bytes::<f32>(s[0], n * n, "C")?,
                    pod_vec_from_bytes::<f32>(s[1], n, "epsilon")?,
                    pod_vec_from_bytes::<f32>(s[2], n * n, "P")?,
                    pod_slice_from_bytes::<super::block_jacobi::BlockJacobiState>(
                        s[3], 1, "status",
                    )?[0],
                ))
            })
            .unwrap();
        assert_eq!(state.flags[0], 0, "cycle={cycle}");
        assert!(c.iter().chain(&e).chain(&p).all(|x| x.is_finite()));
        let c = ArrayView2::from_shape((n, n), &c).unwrap().mapv(f64::from);
        let sc = overlap.mapv(f64::from).dot(&c);
        let fc = fock.mapv(f64::from).dot(&c);
        let metric = c.t().dot(&sc) - &identity;
        let exact_c = x.dot(&q);
        let occ = exact_c.slice(s![.., ..occupied]);
        let expected_p = 2.0 * occ.dot(&occ.t());
        for i in 0..n {
            for j in 0..n {
                worst_metric = worst_metric.max(metric[[i, j]].abs());
                worst_residual =
                    worst_residual.max((fc[[i, j]] - f64::from(e[j]) * sc[[i, j]]).abs());
                assert!(
                    (f64::from(p[i * n + j]) - expected_p[[i, j]]).abs() < 2.0e-5,
                    "cycle={cycle}, projector ({i},{j})"
                );
            }
        }
    }
    eprintln!("PRECISION_WARM metric={worst_metric:e} residual={worst_residual:e}");
    assert!(worst_metric < 5.0e-7);
    assert!(worst_residual < 2.0e-5);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn spectral_scratch_isolation_preserves_both_spin_projectors() {
    use ndarray::{s, Array2, ArrayView2};
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let n = 17;
    let counts = [3_usize, 2];
    let y = Array2::from_diag(&ndarray::Array1::from_iter(
        (0..n).map(|i| 1.0 + 0.01 * i as f64),
    ));
    let x = Array2::from_diag(&ndarray::Array1::from_iter(
        (0..n).map(|i| 1.0 / (1.0 + 0.01 * i as f64)),
    ));
    let overlap = y.dot(&y).mapv(|v| v as f32);
    let sb = context
        .create_storage("two-spin overlap", overlap.as_slice().unwrap())
        .unwrap();
    let xb = context
        .create_storage("two-spin X", x.mapv(|v| v as f32).as_slice().unwrap())
        .unwrap();
    let focks: Vec<_> = (0..2)
        .map(|_| context.create_output::<f32>("two-spin F", n * n).unwrap())
        .collect();
    let refs: Vec<_> = focks.iter().collect();
    let mut graph = ScfSpectralResident::new_with_device_buffers(
        &context,
        &refs,
        &xb,
        [3.0, 2.0],
        2,
        n,
        12,
        1.0e-6,
    )
    .unwrap();
    graph.enable_metric_repair(&context, &sb).unwrap();
    assert_ne!(graph.channels[0].temp, graph.channels[1].temp);
    assert_ne!(
        graph.channels[0].coefficients,
        graph.channels[1].coefficients
    );
    assert_ne!(graph.channels[0].density, graph.channels[1].density);
    assert_eq!(
        graph.metric_repair.as_ref().unwrap().error,
        graph.channels[0].projected
    );
    for cycle in 0..4 {
        let mut expected = Vec::new();
        let mut input_focks = Vec::new();
        for spin in 0..2 {
            let mut q = Array2::<f64>::eye(n);
            let angle = 0.2 + 0.11 * spin as f64 + 0.03 * cycle as f64;
            q[[0, 0]] = angle.cos();
            q[[8, 8]] = angle.cos();
            q[[0, 8]] = -angle.sin();
            q[[8, 0]] = angle.sin();
            let d = Array2::from_diag(&ndarray::Array1::from_iter(
                (0..n).map(|i| -1.0 + 0.15 * i as f64),
            ));
            let f = y.dot(&q.dot(&d).dot(&q.t())).dot(&y).mapv(|v| v as f32);
            context.write_buffer(&focks[spin], 0, bytemuck::cast_slice(f.as_slice().unwrap()));
            input_focks.push(f);
            let c = x.dot(&q);
            let occupied = c.slice(s![.., ..counts[spin]]);
            expected.push(occupied.dot(&occupied.t()));
            for scratch in [&graph.channels[spin].temp, &graph.channels[spin].projected] {
                context.write_buffer(scratch, 0, bytemuck::cast_slice(&vec![f32::NAN; n * n]));
            }
        }
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            graph
                .encode_in_pass_with_cursor_from_basis(
                    &context,
                    &mut pass,
                    &mut ResidentDispatchCursor::direct(),
                    cycle > 0,
                )
                .unwrap();
        }
        let result = context
            .begin_readback_many(
                encoder,
                &[
                    (graph.density(0).unwrap(), n * n * 4),
                    (graph.density(1).unwrap(), n * n * 4),
                    (graph.coefficients(0).unwrap(), n * n * 4),
                    (graph.coefficients(1).unwrap(), n * n * 4),
                    (graph.eigenvalues(0).unwrap(), n * 4),
                    (graph.eigenvalues(1).unwrap(), n * 4),
                ],
                "two-spin audit",
            )
            .unwrap()
            .wait_decode(|s| {
                (0..6)
                    .map(|i| {
                        pod_vec_from_bytes::<f32>(
                            s[i],
                            if i < 4 { n * n } else { n },
                            "two-spin field",
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .unwrap();
        for spin in 0..2 {
            let p = &result[spin];
            let c = ArrayView2::from_shape((n, n), &result[spin + 2])
                .unwrap()
                .mapv(f64::from);
            let sc = overlap.mapv(f64::from).dot(&c);
            let metric = c.t().dot(&sc) - Array2::<f64>::eye(n);
            let fc = input_focks[spin].mapv(f64::from).dot(&c);
            assert!(metric.iter().all(|v| v.abs() < 5e-7));
            for i in 0..n {
                for j in 0..n {
                    assert!((f64::from(p[i * n + j]) - expected[spin][[i, j]]).abs() < 2e-5);
                    assert!(
                        (fc[[i, j]] - f64::from(result[spin + 4][j]) * sc[[i, j]]).abs() < 2e-5
                    );
                }
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn terminal_newton_repairs_clustered_projectors_without_extra_jacobi() {
    use ndarray::{s, Array2, ArrayView2};
    let context = WebGpuContext::request_blocking().expect("native GPU required");
    for n in [17_usize, 33, 66] {
        let occupied = 6;
        let y = Array2::from_diag(&ndarray::Array1::from_iter(
            (0..n).map(|i| 1.0 + 0.005 * i as f64),
        ));
        let x = Array2::from_diag(&ndarray::Array1::from_iter(
            (0..n).map(|i| 1.0 / (1.0 + 0.005 * i as f64)),
        ));
        let overlap = y.dot(&y).mapv(|v| v as f32);
        let diagonal = Array2::from_diag(&ndarray::Array1::from_iter(
            (0..n).map(|i| -1.0 + 0.2 * (i / 3) as f64),
        ));
        let initial = y.dot(&diagonal).dot(&y).mapv(|v| v as f32);
        let fock = context
            .create_mutable_storage("Newton raw F", initial.as_slice().unwrap())
            .unwrap();
        let metric = context
            .create_storage("Newton S", overlap.as_slice().unwrap())
            .unwrap();
        let mut graph = ScfSpectralResident::new_with_fock_buffers(
            &context,
            &[&fock],
            x.mapv(|v| v as f32).as_slice().unwrap(),
            [occupied as f32; 2],
            1,
            n,
            12,
            1e-6,
        )
        .unwrap();
        graph.enable_metric_repair(&context, &metric).unwrap();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        graph.encode(&context, &mut encoder).unwrap();
        context.queue.submit([encoder.finish()]);
        let tiles = n.div_ceil(16).pow(2);
        let partials = context
            .create_output::<f32>("certificate oracle", 4 * tiles)
            .unwrap();
        let secant = context
            .create_mutable_readback_storage("Newton secant state", &[[1.0_f32, 0.0, 0.0, 0.0]])
            .unwrap();
        for generation in 1..=3 {
            let angle = 0.001 * generation as f64;
            let mut q = Array2::<f64>::eye(n);
            q[[0, 0]] = angle.cos();
            q[[12, 12]] = angle.cos();
            q[[0, 12]] = -angle.sin();
            q[[12, 0]] = angle.sin();
            let raw = y
                .dot(&q.dot(&diagonal).dot(&q.t()))
                .dot(&y)
                .mapv(|v| v as f32);
            context.write_buffer(&fock, 0, bytemuck::cast_slice(raw.as_slice().unwrap()));
            context.write_buffer(
                &secant,
                0,
                bytemuck::cast_slice(&[[1.0_f32, 0.0, 0.0, 0.0]]),
            );
            let mut encoder = context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            graph
                .encode_terminal_secant_with_cursor(
                    &context,
                    &mut encoder,
                    Some(&fock),
                    &secant,
                    &partials,
                    &mut ResidentDispatchCursor::direct(),
                )
                .unwrap();
            graph
                .encode_terminal_rayleigh(&context, &mut encoder, &fock)
                .unwrap();
            graph
                .encode_terminal_residual(
                    &context,
                    &mut encoder,
                    &fock,
                    &partials,
                    &mut ResidentDispatchCursor::direct(),
                )
                .unwrap();
            let data = context
                .begin_readback_many(
                    encoder,
                    &[
                        (graph.coefficients(0).unwrap(), n * n * 4),
                        (graph.density(0).unwrap(), n * n * 4),
                        (graph.eigenvalues(0).unwrap(), n * 4),
                        (&partials, tiles * 16),
                        (&graph.channels[0].basis, n * n * 4),
                    ],
                    "Newton oracle",
                )
                .unwrap()
                .wait_decode(|b| {
                    Ok((
                        pod_vec_from_bytes::<f32>(b[0], n * n, "C")?,
                        pod_vec_from_bytes::<f32>(b[1], n * n, "P")?,
                        pod_vec_from_bytes::<f32>(b[2], n, "epsilon")?,
                        pod_vec_from_bytes::<f32>(
                            b[3],
                            4 * tiles,
                            "residual and invariant maxima",
                        )?,
                        pod_vec_from_bytes::<f32>(b[4], n * n, "warm basis")?,
                    ))
                })
                .unwrap();
            assert!(
                data.0
                    .iter()
                    .zip(&data.4)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "terminal density rollover must preserve the corrected frame for warm restart"
            );
            let c = ArrayView2::from_shape((n, n), &data.0)
                .unwrap()
                .mapv(f64::from);
            let sc = overlap.mapv(f64::from).dot(&c);
            let error = c.t().dot(&sc) - Array2::<f64>::eye(n);
            let fc = raw.mapv(f64::from).dot(&c);
            let exact = x.dot(&q);
            let occ = exact.slice(s![.., ..occupied]);
            let expected = 2.0 * occ.dot(&occ.t());
            let mut residual = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    residual = residual.max((fc[[i, j]] - sc[[i, j]] * f64::from(data.2[j])).abs());
                    assert!((f64::from(data.1[i * n + j]) - expected[[i, j]]).abs() < 2e-6);
                }
            }
            assert!(error.iter().all(|v| v.abs() < 5e-7));
            assert!(
                residual < 2e-6,
                "n={n} generation={generation} residual={residual:e}"
            );
            let certified = data.3.chunks_exact(4).map(|v| v[0]).fold(0.0_f32, f32::max);
            let certified_metric = data.3.chunks_exact(4).map(|v| v[1]).fold(0.0_f32, f32::max);
            let electrons = data
                .3
                .chunks_exact(4)
                .map(|v| f64::from(v[2]) + f64::from(v[3]))
                .sum::<f64>();
            let reference_metric = error.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let reference_electrons = data
                .1
                .iter()
                .zip(overlap.t().iter())
                .map(|(&p, &s)| f64::from(p) * f64::from(s))
                .sum::<f64>();
            assert!((f64::from(certified_metric) - reference_metric).abs() < 2e-10);
            assert!((electrons - reference_electrons).abs() < 2e-9);
            assert!(
                (f64::from(certified) - residual).abs() < 2e-10,
                "certificate n={n}: GPU={certified:e} f64={residual:e}"
            );
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn terminal_secant_scaling_has_bounded_positive_curvature_and_reset() {
    let context = WebGpuContext::request_blocking().expect("native GPU required");
    let n = 17_usize;
    let params = context.create_uniform(
        "secant oracle parameters",
        &MatrixParamsGpu {
            n: n as u32,
            m: n as u32,
            inner: 6,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        },
    );
    let mut h = vec![0.0_f32; n * n];
    for i in 0..n {
        h[i * n + i] = if i < 6 { -1.0 } else { 1.0 };
    }
    h[12] = 1e-4;
    h[12 * n] = 1e-4;
    let eta = 0.0013810679_f64 * 2.0;
    let k = f64::from(h[12]) * 2.0 / (4.0 + eta * eta);
    let matrix = context.create_storage("secant H", &h).unwrap();
    let directions = context
        .create_output::<f32>("secant directions", n * n)
        .unwrap();
    let partials = context
        .create_output::<[f32; 4]>("secant reduction", n.div_ceil(16).pow(2))
        .unwrap();
    let state = context
        .create_mutable_readback_storage("secant scalar", &[[1.0_f32, 0.0, 0.0, 0.0]])
        .unwrap();
    for (valid, ratio, expected) in [
        (false, 0.8, 1.0),
        (true, 0.8, 4.0),
        (true, -0.5, 2.0 / 3.0),
        (true, 2.0, 1.0),
        (true, -10.0, 1.0 / 11.0),
        (true, -63.0, 1.0 / 64.0),
    ] {
        let mut previous = vec![if valid { 0.0 } else { f32::NAN }; n * n];
        previous[12] = (-2.0 * k / ratio) as f32;
        previous[12 * n] = (2.0 * k / ratio) as f32;
        context.write_buffer(&directions, 0, bytemuck::cast_slice(&previous));
        context.write_buffer(
            &state,
            0,
            bytemuck::cast_slice(&[1.0_f32, if valid { 1.0 } else { 0.0 }, 0.0, 0.0]),
        );
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        context.encode_dispatch(
            &mut encoder,
            find_kernel("spectral_terminal_secant_tangent_main").unwrap(),
            &[
                (0, &params),
                (1, &matrix),
                (2, &directions),
                (3, &partials),
                (4, &state),
            ],
            [div_ceil((n * n) as u32, 256), 1, 1],
        );
        context.encode_dispatch(
            &mut encoder,
            find_kernel("spectral_terminal_secant_reduce_main").unwrap(),
            &[(0, &params), (3, &partials), (4, &state)],
            [1, 1, 1],
        );
        context.encode_dispatch(
            &mut encoder,
            find_kernel("spectral_terminal_secant_scale_main").unwrap(),
            &[(0, &params), (2, &directions), (4, &state)],
            linear_workgroups_2d(div_ceil((n * n) as u32, 64)),
        );
        let (scale, d) = context
            .begin_readback_many(
                encoder,
                &[(&state, 16), (&directions, n * n * 4)],
                "secant oracle",
            )
            .unwrap()
            .wait_decode(|b| {
                Ok((
                    pod_vec_from_bytes::<f32>(b[0], 4, "alpha")?,
                    pod_vec_from_bytes::<f32>(b[1], n * n, "tangent")?,
                ))
            })
            .unwrap();
        assert!(
            (f64::from(scale[0]) - expected).abs() < 1e-3,
            "valid={valid} ratio={ratio} alpha={scale:?}"
        );
        assert!(d.iter().all(|v| v.is_finite()));
        assert!((f64::from(d[12]) + 2.0 * k * expected).abs() < 2e-7);
        assert_eq!(d[12], -d[12 * n]);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn terminal_secant_resolves_stiff_density_response_in_three_updates() {
    use ndarray::{s, Array2, ArrayView2};
    let context = WebGpuContext::request_blocking().expect("native GPU required");
    // Terminal corrections start near stationarity, inside the tangent trust
    // radius. Cover the original contractive model and a stiff positive mode.
    for (response, angle) in [(-0.4, 0.001_f64), (5.0, 1.0e-5_f64)] {
        let n = 17;
        let occupied = 6;
        let identity = Array2::<f64>::eye(n);
        let diagonal = Array2::from_diag(&ndarray::Array1::from_iter(
            (0..n).map(|i| -1.0 + 0.15 * i as f64),
        ));
        let fock = context
            .create_mutable_storage(
                "response F",
                diagonal.mapv(|v| v as f32).as_slice().unwrap(),
            )
            .unwrap();
        let overlap = context
            .create_storage(
                "response S",
                identity.mapv(|v| v as f32).as_slice().unwrap(),
            )
            .unwrap();
        let mut graph = ScfSpectralResident::new_with_fock_buffers(
            &context,
            &[&fock],
            identity.mapv(|v| v as f32).as_slice().unwrap(),
            [occupied as f32; 2],
            1,
            n,
            12,
            1e-6,
        )
        .unwrap();
        graph.enable_metric_repair(&context, &overlap).unwrap();
        let secant = context
            .create_mutable_readback_storage("response secant", &[[1.0_f32, 0.0, 0.0, 0.0]])
            .unwrap();
        let partials = context
            .create_output::<[f32; 4]>("response scratch", n.div_ceil(16).pow(2))
            .unwrap();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        graph.encode(&context, &mut encoder).unwrap();
        context.queue.submit([encoder.finish()]);
        let mut c = identity.clone();
        c[[0, 0]] = angle.cos();
        c[[12, 12]] = angle.cos();
        c[[0, 12]] = -angle.sin();
        c[[12, 0]] = angle.sin();
        context.write_buffer(
            graph.coefficients(0).unwrap(),
            0,
            bytemuck::cast_slice(c.mapv(|v| v as f32).as_slice().unwrap()),
        );
        let occ = c.slice(s![.., ..occupied]);
        let mut p = 2.0 * occ.dot(&occ.t());
        let coupling = response * (diagonal[[12, 12]] - diagonal[[0, 0]]);
        for _ in 0..3 {
            // These quadratic models have known linear response. The stiff
            // positive-curvature case needs an inverse step of 1/11; a 1/4
            // floor destabilizes it despite a well-conditioned AO metric.
            let mut raw = diagonal.clone();
            raw[[0, 12]] = coupling * p[[0, 12]];
            raw[[12, 0]] = raw[[0, 12]];
            context.write_buffer(
                &fock,
                0,
                bytemuck::cast_slice(raw.mapv(|v| v as f32).as_slice().unwrap()),
            );
            let mut encoder = context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            graph
                .encode_terminal_secant_with_cursor(
                    &context,
                    &mut encoder,
                    Some(&fock),
                    &secant,
                    &partials,
                    &mut ResidentDispatchCursor::direct(),
                )
                .unwrap();
            let density = context
                .begin_readback_many(
                    encoder,
                    &[(graph.density(0).unwrap(), n * n * 4)],
                    "response density",
                )
                .unwrap()
                .wait_decode(|b| pod_vec_from_bytes::<f32>(b[0], n * n, "P"))
                .unwrap();
            p = ArrayView2::from_shape((n, n), &density)
                .unwrap()
                .mapv(f64::from);
        }
        let mut raw = diagonal.clone();
        raw[[0, 12]] = coupling * p[[0, 12]];
        raw[[12, 0]] = raw[[0, 12]];
        context.write_buffer(
            &fock,
            0,
            bytemuck::cast_slice(raw.mapv(|v| v as f32).as_slice().unwrap()),
        );
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        graph
            .encode_terminal_rayleigh(&context, &mut encoder, &fock)
            .unwrap();
        let (coefficients, energies) = context
            .begin_readback_many(
                encoder,
                &[
                    (graph.coefficients(0).unwrap(), n * n * 4),
                    (graph.eigenvalues(0).unwrap(), n * 4),
                ],
                "response final",
            )
            .unwrap()
            .wait_decode(|b| {
                Ok((
                    pod_vec_from_bytes::<f32>(b[0], n * n, "C")?,
                    pod_vec_from_bytes::<f32>(b[1], n, "epsilon")?,
                ))
            })
            .unwrap();
        let c = ArrayView2::from_shape((n, n), &coefficients)
            .unwrap()
            .mapv(f64::from);
        let fc = raw.dot(&c);
        let mut residual = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                residual = residual.max((fc[[i, j]] - c[[i, j]] * f64::from(energies[j])).abs());
            }
        }
        assert!(residual < 2e-5, "stiff-response residual {residual:e}");
        assert!(p[[0, 12]].abs() < 1e-4);
        assert!((c.t().dot(&c) - identity).iter().all(|v| v.abs() < 5e-7));
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn terminal_multisecant_resolves_signed_modes_and_resets_history() {
    use ndarray::{s, Array2, ArrayView2};
    let context = WebGpuContext::request_blocking().expect("native GPU required");
    let n = 17;
    let occupied = 6;
    let identity = Array2::<f64>::eye(n);
    let diagonal = Array2::from_diag(&ndarray::Array1::from_iter(
        (0..n).map(|i| -1.0 + 0.15 * i as f64)));
    let fock = context.create_mutable_storage("multimode F", diagonal.mapv(|v| v as f32).as_slice().unwrap()).unwrap();
    let overlap = context.create_storage("multimode S", identity.mapv(|v| v as f32).as_slice().unwrap()).unwrap();
    let mut graph = ScfSpectralResident::new_with_fock_buffers(
        &context, &[&fock], identity.mapv(|v| v as f32).as_slice().unwrap(),
        [occupied as f32; 2], 1, n, 12, 1e-6,
    ).unwrap();
    graph.enable_metric_repair(&context, &overlap).unwrap();
    let history = context.create_output::<f32>("multimode inverse history",
        ScfSpectralResident::multisecant_state_len(n).unwrap()).unwrap();
    let frame = context.create_output::<f32>("multimode frame", n*n).unwrap();
    let partials = context.create_output::<[f32;4]>("multimode scratch", n.div_ceil(16).pow(2)).unwrap();
    let mut encoder = context.device.create_command_encoder(&Default::default());
    graph.encode(&context, &mut encoder).unwrap();
    context.queue.submit([encoder.finish()]);
    // Independent quadratic models have the known root P_ov=0. Slopes
    // 1+2*r include stiff, soft and negative-curvature response modes.
    let responses = [5.0, -0.7, 0.3, 12.0];
    let raw_fock = |p: &Array2<f64>| {
        let mut raw = diagonal.clone();
        for (i, &response) in responses.iter().enumerate() {
            let j = 10 + i;
            raw[[i,j]] = response * (diagonal[[j,j]] - diagonal[[i,i]]) * p[[i,j]];
            raw[[j,i]] = raw[[i,j]];
        }
        raw
    };
    for epoch in 0..2 {
        let mut c = identity.clone();
        for i in 0..4 {
            let j = 10 + i;
            let angle = (i as f64 + 1.0) * if epoch == 0 { 1e-5 } else { -1.7e-5 };
            c[[i,i]] = angle.cos(); c[[j,j]] = angle.cos();
            c[[i,j]] = -angle.sin(); c[[j,i]] = angle.sin();
        }
        context.write_buffer(graph.coefficients(0).unwrap(), 0, bytemuck::cast_slice(c.mapv(|v| v as f32).as_slice().unwrap()));
        // The previous solve's ring remains allocated. Resetting the header
        // alone must exclude its stale steps from the next solve.
        context.write_buffer(&history, 0, bytemuck::cast_slice(&[1.0_f32,0.0,0.0,0.0]));
        let mut reset = context.device.create_command_encoder(&Default::default());
        graph.encode_terminal_frame_start(&context, &mut reset, &frame).unwrap();
        context.queue.submit([reset.finish()]);
        let occ = c.slice(s![..,..occupied]);
        let mut p = 2.0 * occ.dot(&occ.t());
        for _ in 0..8 {
            let raw = raw_fock(&p);
            context.write_buffer(&fock,0,bytemuck::cast_slice(raw.mapv(|v| v as f32).as_slice().unwrap()));
            let mut encoder = context.device.create_command_encoder(&Default::default());
            graph.encode_terminal_multisecant_with_cursor(&context, &mut encoder,
                Some(&fock), &history, &partials, &mut ResidentDispatchCursor::direct(), &frame).unwrap();
            let density = context.begin_readback_many(encoder,
                &[(graph.density(0).unwrap(),n*n*4)], "independent quadratic response")
                .unwrap().wait_decode(|b| pod_vec_from_bytes::<f32>(b[0],n*n,"P")).unwrap();
            p = ArrayView2::from_shape((n,n), &density).unwrap().mapv(f64::from);
        }
        let raw = raw_fock(&p);
        let c = context.readback::<f32>(graph.coefficients(0).unwrap(),n*n,"multimode coefficients").unwrap();
        let c = ArrayView2::from_shape((n,n),&c).unwrap().mapv(f64::from);
        let h = c.t().dot(&raw).dot(&c);
        let residual = h.slice(s![..occupied,occupied..]).iter().fold(0.0_f64,|a,v| a.max(v.abs()));
        assert!(residual < 2e-5, "multimode residual epoch={epoch}: {residual:e}");
        assert!((c.t().dot(&c)-&identity).iter().all(|v| v.abs()<5e-7));
        assert!((p.diag().sum()-2.0*occupied as f64).abs()<5e-5);
        eprintln!("MULTISECANT_ORACLE epoch={epoch} residual={residual:e}");
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn terminal_stationarity_ignores_equal_occupation_gauge_and_detects_ov_coupling() {
    use ndarray::Array2;
    let context = WebGpuContext::request_blocking().expect("native GPU required");
    let n = 17_usize;
    let occupied = 6_usize;
    let identity = Array2::<f32>::eye(n);
    let mut diagonal = Array2::<f32>::zeros((n, n));
    for i in 0..n {
        diagonal[[i, i]] = -1.0 + 0.1 * i as f32;
    }
    let fock = context
        .create_mutable_storage("stationarity F", diagonal.as_slice().unwrap())
        .unwrap();
    let overlap = context
        .create_storage("stationarity S", identity.as_slice().unwrap())
        .unwrap();
    let mut graph = ScfSpectralResident::new_with_fock_buffers(
        &context,
        &[&fock],
        identity.as_slice().unwrap(),
        [occupied as f32; 2],
        1,
        n,
        12,
        1e-6,
    )
    .unwrap();
    graph.enable_metric_repair(&context, &overlap).unwrap();
    let tiles = n.div_ceil(16).pow(2);
    let compact = context
        .create_output::<f32>("compact stationarity maxima", 4 * tiles)
        .unwrap();
    let full = context
        .create_output::<f32>("full stationarity maxima", 4 * tiles)
        .unwrap();
    let schedule = ScfSpectralResident::terminal_ov_dispatches(n as u32, occupied as u32)
        .map(ResidentDispatchIndirectArgs::from);
    let work = context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("OV indirect test"),
        contents: bytemuck::cast_slice(&schedule),
        usage: wgpu::BufferUsages::INDIRECT,
    });
    let mut encoder = context
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    graph.encode(&context, &mut encoder).unwrap();
    context.queue.submit([encoder.finish()]);
    for (ov, angle) in [0.0_f32, 1.25e-5, 2.5e-5]
        .into_iter()
        .flat_map(|v| [0.0_f32, 0.37].into_iter().map(move |a| (v, a)))
    {
        let mut frame = identity.clone();
        for (i, j) in [(0, 1), (12, 13)] {
            frame[[i, i]] = angle.cos();
            frame[[j, j]] = angle.cos();
            frame[[i, j]] = -angle.sin();
            frame[[j, i]] = angle.sin();
        }
        context.write_buffer(
            graph.coefficients(0).unwrap(),
            0,
            bytemuck::cast_slice(frame.as_slice().unwrap()),
        );
        let mut raw = diagonal.clone();
        raw[[0, 1]] = 5e-4;
        raw[[1, 0]] = 5e-4; // large occupied-occupied gauge coupling
        raw[[0, 12]] = ov;
        raw[[12, 0]] = ov;
        raw[[1, 13]] = 2.0 * ov;
        raw[[13, 1]] = 2.0 * ov;
        context.write_buffer(&fock, 0, bytemuck::cast_slice(raw.as_slice().unwrap()));
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        graph
            .encode_terminal_ov_stationarity(
                &context,
                &mut encoder,
                &fock,
                &compact,
                &mut ResidentDispatchCursor::indirect(&work),
            )
            .unwrap();
        let compact_maxima = context
            .begin_readback_many(
                encoder,
                &[(&compact, 16 * tiles)],
                "compact stationarity oracle",
            )
            .unwrap()
            .wait_decode(|b| pod_vec_from_bytes::<f32>(b[0], 4 * tiles, "compact stationarity"))
            .unwrap();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        graph
            .encode_terminal_stationarity(
                &context,
                &mut encoder,
                &fock,
                &full,
                &mut ResidentDispatchCursor::direct(),
            )
            .unwrap();
        let full_maxima = context
            .begin_readback_many(encoder, &[(&full, 16 * tiles)], "full stationarity oracle")
            .unwrap()
            .wait_decode(|b| pod_vec_from_bytes::<f32>(b[0], 4 * tiles, "full stationarity"))
            .unwrap();
        let compact_measured = compact_maxima
            .chunks_exact(4)
            .map(|v| v[0])
            .sum::<f32>()
            .sqrt();
        let full_measured = full_maxima
            .chunks_exact(4)
            .map(|v| v[0])
            .sum::<f32>()
            .sqrt();
        let expected = 2.0 * ov;
        assert!((compact_measured-expected).abs()<2e-7,
            "rotation-invariant norm ov={ov:e} angle={angle} compact={compact_measured:e} expected={expected:e}");
        assert!(
            (compact_measured - full_measured).abs() < 2e-7,
            "ov={ov:e} compact={compact_measured:e} full={full_measured:e}"
        );
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn terminal_ov_fused_indirect_matches_direct_and_ao_oracle() {
    use ndarray::Array2;
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for (n, occupied) in [(31_usize, 23_usize), (512, 128)] {
        let identity = Array2::<f32>::eye(n);
        let fock = Array2::from_shape_fn((n, n), |(i, j)| {
            (if i == j { -1.0 + i as f32 / n as f32 } else { 0.0 })
                + 0.003 * ((i * 7 + j * 19) as f32).sin()
        });
        let fb = context.create_storage("indirect OV oracle F", fock.as_slice().unwrap()).unwrap();
        let sb = context.create_storage("indirect OV oracle S", identity.as_slice().unwrap()).unwrap();
        let mut graph = ScfSpectralResident::new_with_fock_buffers(
            &context, &[&fb], identity.as_slice().unwrap(), [occupied as f32; 2], 1, n, 12, 1e-6,
        ).unwrap();
        graph.enable_metric_repair(&context, &sb).unwrap();
        context.write_buffer(graph.coefficients(0).unwrap(), 0,
            bytemuck::cast_slice(identity.as_slice().unwrap()));
        let tiles = n.div_ceil(16).pow(2);
        let direct = context.create_output::<f32>("direct fused certificate", 4 * tiles).unwrap();
        let indirect = context.create_output::<f32>("indirect fused certificate", 4 * tiles).unwrap();
        let schedule = ScfSpectralResident::terminal_ov_dispatches(n as u32, occupied as u32)
            .map(ResidentDispatchIndirectArgs::from);
        let work = context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused certificate indirect schedule"),
            contents: bytemuck::cast_slice(&schedule),
            usage: wgpu::BufferUsages::INDIRECT,
        });
        let mut encoder = context.device.create_command_encoder(&Default::default());
        graph.encode_terminal_ov_stationarity(
            &context, &mut encoder, &fb, &direct, &mut ResidentDispatchCursor::direct(),
        ).unwrap();
        graph.encode_terminal_ov_stationarity(
            &context, &mut encoder, &fb, &indirect, &mut ResidentDispatchCursor::indirect(&work),
        ).unwrap();
        let (direct_values, indirect_values) = context.begin_readback_many(
            encoder, &[(&direct, 16 * tiles), (&indirect, 16 * tiles)], "fused indirect oracle",
        ).unwrap().wait_decode(|bytes| Ok((
            pod_vec_from_bytes::<f32>(bytes[0], 4 * tiles, "direct fused certificate")?,
            pod_vec_from_bytes::<f32>(bytes[1], 4 * tiles, "indirect fused certificate")?,
        ))).unwrap();
        assert_eq!(direct_values, indirect_values, "direct and indirect fused certificates");
        // With S=C=I, the certificate is the maximum squared row norm of
        // the symmetrically completed occupied-virtual block of F.
        let expected = (0..n).map(|row| {
            if row < occupied {
                (occupied..n).map(|v| f64::from(fock[[row, v]]).powi(2)).sum::<f64>()
            } else {
                (0..occupied).map(|o| f64::from(fock[[o, row]]).powi(2)).sum::<f64>()
            }
        }).fold(0.0_f64, f64::max);
        let actual = f64::from(indirect_values[0]);
        assert!(actual.is_finite() && (actual - expected).abs() <= 2e-6 * expected,
            "fused indirect AO certificate actual={actual:e} expected={expected:e}");
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn terminal_ov_dispatch_schedule_is_shape_general() {
    for (n, occupied, expected) in [
        (17, 1, [[3, 2, 1], [1, 1, 1], [2, 2, 1], [1, 1, 1]]),
        (31, 23, [[3, 2, 1], [1, 2, 1], [2, 2, 1], [1, 1, 1]]),
        (128, 32, [[10, 8, 1], [2, 6, 1], [8, 8, 1], [1, 1, 1]]),
        (256, 64, [[20, 16, 1], [4, 12, 1], [16, 16, 1], [1, 1, 1]]),
        (256, 160, [[22, 16, 1], [6, 10, 1], [16, 16, 1], [1, 1, 1]]),
        (512, 128, [[40, 32, 1], [8, 24, 1], [32, 32, 1], [1, 1, 1]]),
        (512, 171, [[43, 32, 1], [11, 22, 1], [32, 32, 1], [1, 1, 1]]),
    ] {
        assert_eq!(ScfSpectralResident::terminal_ov_dispatches(n, occupied), expected,
            "n={n} occupied={occupied}");
        assert!(2 * n * occupied.min(n - occupied) <= n * n);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn terminal_ov_fused_products_match_nonsymmetric_f64_and_preserve_scratch() {
    use ndarray::Array2;
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for (n, occupied) in [
        (2_usize, 1_usize), (5, 1), (5, 4), (17, 1), (31, 8), (31, 23), (32, 16), (37, 13),
    ] {
        let coefficients = Array2::from_shape_fn((n, n), |(i, j)| {
            (if i == j { 1.0 } else { 0.0 }) + 0.003 * ((i * 13 + j * 7) as f32).sin()
        });
        // Deliberate asymmetry requires the explicit F transpose on the occupied axis.
        let fock = Array2::from_shape_fn((n, n), |(i, j)| {
            (if i == j { -1.0 + i as f32 * 0.1 } else { 0.0 })
                + 0.02 * ((i * 3 + j * 17) as f32).sin()
        });
        let overlap = Array2::from_shape_fn((n, n), |(i, j)| {
            (if i == j { 1.0 } else { 0.0 }) + 0.002 * ((i + j * 3) as f32).cos()
        });
        let identity = Array2::<f32>::eye(n);
        let fb = context.create_storage("fused OV F", fock.as_slice().unwrap()).unwrap();
        let sb = context.create_storage("fused OV S", overlap.as_slice().unwrap()).unwrap();
        let mut graph = ScfSpectralResident::new_with_fock_buffers(
            &context, &[&fb], identity.as_slice().unwrap(), [occupied as f32; 2], 1, n, 12, 1e-6,
        ).unwrap();
        graph.enable_metric_repair(&context, &sb).unwrap();
        let channel = &graph.channels[0];
        let sentinel = (0..n*n).map(|i| 0.25 + i as f32 * 0.001).collect::<Vec<_>>();
        context.write_buffer(&channel.coefficients, 0, bytemuck::cast_slice(coefficients.as_slice().unwrap()));
        context.write_buffer(&channel.sorted_vectors, 0, bytemuck::cast_slice(&sentinel));
        context.write_buffer(&channel.projected, 0, bytemuck::cast_slice(&vec![f32::NAN; n*n]));
        let tiles = n.div_ceil(16).pow(2);
        let partials = context.create_output::<f32>("fused OV partials", 4 * tiles).unwrap();
        let mut encoder = context.device.create_command_encoder(&Default::default());
        let mut cursor = ResidentDispatchCursor::direct();
        graph.encode_terminal_ov_stationarity(&context, &mut encoder, &fb, &partials, &mut cursor).unwrap();
        assert_eq!(cursor.count(), 4);
        let repair = graph.metric_repair.as_ref().unwrap();
        let reference_sc = context.create_output::<[f32; 2]>("original scalar metric product", n*n).unwrap();
        context.encode_dispatch(
            &mut encoder, find_kernel("spectral_metric_product_main").unwrap(),
            &[(0,&graph.matrix_params),(1,&channel.coefficients),(2,&sb),(3,&reference_sc)],
            [div_ceil(n as u32,16),div_ceil(n as u32,16),1],
        );
        let (actual_h, actual_sc, actual_partials, history, reference_sc) = context.begin_readback_many(
            encoder,
            &[(&channel.projected,n*n*4),(&repair.product,n*n*8),(&partials,16*tiles),
              (&channel.sorted_vectors,n*n*4),(&reference_sc,n*n*8)],
            "fused OV oracle",
        ).unwrap().wait_decode(|b| Ok((
            pod_vec_from_bytes::<f32>(b[0],n*n,"Hov")?,
            pod_vec_from_bytes::<[f32;2]>(b[1],n*n,"SC")?,
            pod_vec_from_bytes::<f32>(b[2],4*tiles,"AO bound")?,
            pod_vec_from_bytes::<f32>(b[3],n*n,"secant history")?,
            pod_vec_from_bytes::<[f32;2]>(b[4],n*n,"original SC")?,
        ))).unwrap();
        assert_eq!(actual_sc, reference_sc, "twofold SC operation order n={n}");
        assert_eq!(history, sentinel, "live secant plane n={n}");
        let c64 = coefficients.mapv(f64::from);
        let expected_h = c64.t().dot(&fock.mapv(f64::from).dot(&c64));
        let expected_sc = overlap.mapv(f64::from).dot(&c64);
        let mut off = Array2::<f64>::zeros((n,n));
        for o in 0..occupied {
            for v in occupied..n {
                let value = f64::from(actual_h[o*n+v]);
                assert!(value.is_finite() && (value-expected_h[[o,v]]).abs()<3e-7,
                    "n={n} occupied={occupied} o={o} v={v} actual={value:e} expected={:e}", expected_h[[o,v]]);
                off[[o,v]] = expected_h[[o,v]];
                off[[v,o]] = expected_h[[o,v]];
            }
        }
        for i in 0..n {
            for j in 0..n {
                let pair = actual_sc[i*n+j];
                let actual = f64::from(pair[0]) + f64::from(pair[1]);
                assert!((actual-expected_sc[[i,j]]).abs()<2e-10, "SC n={n} ({i},{j})");
            }
        }
        let ao = expected_sc.dot(&off);
        let expected_bound = (0..n).flat_map(|i| [
            (0..occupied).map(|j| ao[[i,j]].powi(2)).sum::<f64>(),
            (occupied..n).map(|j| ao[[i,j]].powi(2)).sum::<f64>(),
        ]).fold(0.0_f64,f64::max);
        assert!((f64::from(actual_partials[0])-expected_bound).abs()
            <= 2e-6 * expected_bound.max(1e-12), "AO bound n={n}");
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
#[ignore = "paired one-context original-versus-fused GPU certificate timing"]
fn terminal_ov_paired_work_reduction_benchmark() {
    use ndarray::Array2;
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    // This legacy source is compiled only by this explicit test; it is absent
    // from the production catalog in both WGSL and precompiled shader builds.
    let reference_module = context.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("test-only original OV certificate"),
        source: wgpu::ShaderSource::Wgsl(include_str!("tests/terminal_ov_reference.wgsl").into()),
    });
    let reference_pipelines = [
        "spectral_terminal_fc_virtual_main", "spectral_terminal_ov_max_main",
    ].map(|entry| context.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry), layout: None, module: &reference_module,
        entry_point: Some(entry), compilation_options: Default::default(), cache: None,
    }));
    let dispatch_reference = |pass: &mut wgpu::ComputePass<'_>,
        pipeline: &wgpu::ComputePipeline, bindings: &[(u32, &wgpu::Buffer)],
        groups: [u32; 3], cursor: &mut ResidentDispatchCursor<'_>| {
        let layout = pipeline.get_bind_group_layout(0);
        let entries = bindings.iter().map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding, resource: buffer.as_entire_binding(),
        }).collect::<Vec<_>>();
        let group = context.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test-only original OV bindings"), layout: &layout, entries: &entries,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        cursor.dispatch(pass, groups);
        context.telemetry.record_dispatch();
    };
    for (n, occupied) in [(128_usize, 32_usize), (256, 64), (256, 160), (512, 128), (1024, 256), (512, 192)] {
        let virtuals = n - occupied;
        let identity = Array2::<f32>::eye(n);
        let fock = Array2::from_shape_fn((n, n), |(i, j)| {
            (if i == j { -1.0 + i as f32 / n as f32 } else { 0.0 })
                + 0.001 * ((i * 3 + j * 17) as f32).sin()
        });
        let fb = context.create_storage("paired OV F", fock.as_slice().unwrap()).unwrap();
        let sb = context.create_storage("paired OV S", identity.as_slice().unwrap()).unwrap();
        let mut graph = ScfSpectralResident::new_with_fock_buffers(
            &context, &[&fb], identity.as_slice().unwrap(), [occupied as f32; 2], 1, n, 12, 1e-6,
        ).unwrap();
        graph.enable_metric_repair(&context, &sb).unwrap();
        context.write_buffer(graph.coefficients(0).unwrap(), 0,
            bytemuck::cast_slice(identity.as_slice().unwrap()));
        let tiles = n.div_ceil(16).pow(2);
        let partials = context.create_output::<f32>("paired OV result", 4 * tiles).unwrap();
        // The original five-stage certificate: two unchanged virtual-side
        // projections, then the same three AO-bound stages as production.
        let encode_reference = |encoder: &mut wgpu::CommandEncoder| -> Result<()> {
            let repair = graph.metric_repair.as_ref().unwrap();
            let channel = &graph.channels[0];
            let mut cursor = ResidentDispatchCursor::direct();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            dispatch_reference(
                &mut pass, &reference_pipelines[0],
                &[(0, &graph.matrix_params), (1, &channel.coefficients), (2, &fb), (3, &repair.product)],
                [div_ceil(virtuals as u32, 16), div_ceil(n as u32, 16), 1], &mut cursor,
            );
            dispatch_reference(
                &mut pass, &reference_pipelines[1],
                &[(0, &graph.matrix_params), (1, &channel.coefficients), (3, &repair.product),
                  (4, &partials), (5, &channel.projected)],
                [div_ceil(virtuals as u32, 16), div_ceil(occupied as u32, 16), 1], &mut cursor,
            );
            graph.encode_terminal_ao_bound(&context, &mut pass, &partials, &mut cursor)
        };
        let expected = (0..n).map(|row| {
            if row < occupied {
                (occupied..n).map(|v| f64::from(fock[[row, v]]).powi(2)).sum::<f64>()
            } else {
                (0..occupied).map(|o| f64::from(fock[[o, row]]).powi(2)).sum::<f64>()
            }
        }).fold(0.0_f64, f64::max);
        let batch = 16;
        let mut baseline_times = Vec::new();
        let mut selected_times = Vec::new();
        let mut paired_reductions = Vec::new();
        let mut max_error = 0.0_f64;
        // One warm pair and exactly nine measured pairs; alternate their order.
        for round in 0..10 {
            let mut pair = [0.0; 2];
            for selected in [round % 2 == 0, round % 2 != 0] {
                let started = std::time::Instant::now();
                let mut encoder = context.device.create_command_encoder(&Default::default());
                for _ in 0..batch {
                    if selected {
                        graph.encode_terminal_ov_stationarity(
                            &context, &mut encoder, &fb, &partials, &mut ResidentDispatchCursor::direct(),
                        ).unwrap();
                    } else {
                        encode_reference(&mut encoder).unwrap();
                    }
                }
                let actual = context.begin_readback_many(
                    encoder, &[(&partials, 16 * tiles)], "paired OV readback",
                ).unwrap().wait_decode(|b| pod_vec_from_bytes::<f32>(b[0], 4 * tiles, "paired OV"))
                    .unwrap();
                pair[usize::from(selected)] = started.elapsed().as_secs_f64() / batch as f64;
                let error = (f64::from(actual[0]) - expected).abs();
                max_error = max_error.max(error);
                assert!(actual[0].is_finite() && error <= 2e-6 * expected.max(1e-12),
                    "n={n} occupied={occupied} selected={selected} actual={:e} expected={expected:e}", actual[0]);
            }
            if round > 0 {
                baseline_times.push(pair[0]);
                selected_times.push(pair[1]);
                paired_reductions.push(100.0 * (1.0 - pair[1] / pair[0]));
            }
        }
        baseline_times.sort_by(f64::total_cmp);
        selected_times.sort_by(f64::total_cmp);
        paired_reductions.sort_by(f64::total_cmp);
        let middle = baseline_times.len() / 2;
        println!("OV_CERT_PAIRED_BENCH n={n} occupied={occupied} virtuals={virtuals} stages=4 batch={batch} samples={} baseline_median_s={:.9} selected_median_s={:.9} paired_reduction_percent={:.6} max_error={max_error:.9e}",
            baseline_times.len(), baseline_times[middle], selected_times[middle], paired_reductions[middle]);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
#[ignore = "bounded production GPU certificate timing; run explicitly"]
fn terminal_ov_work_reduction_benchmark() {
    use ndarray::Array2;
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for (n, occupied) in [(128_usize, 32_usize), (256, 64), (512, 128), (256, 160), (512, 192), (1024, 256)] {
        let identity = Array2::<f32>::eye(n);
        let fock = Array2::from_shape_fn((n,n), |(i,j)| {
            (if i == j { -1.0 + i as f32 / n as f32 } else { 0.0 })
                + 0.001 * ((i*3+j*17) as f32).sin()
        });
        let fb = context.create_storage("OV benchmark F",fock.as_slice().unwrap()).unwrap();
        let sb = context.create_storage("OV benchmark S",identity.as_slice().unwrap()).unwrap();
        let mut graph = ScfSpectralResident::new_with_fock_buffers(
            &context,&[&fb],identity.as_slice().unwrap(),[occupied as f32;2],1,n,12,1e-6,
        ).unwrap();
        graph.enable_metric_repair(&context,&sb).unwrap();
        context.write_buffer(graph.coefficients(0).unwrap(),0,bytemuck::cast_slice(identity.as_slice().unwrap()));
        let tiles = n.div_ceil(16).pow(2);
        let partials = context.create_output::<f32>("OV benchmark result",4*tiles).unwrap();
        let mut expected = 0.0_f64;
        for row in 0..n {
            let row_norm = if row < occupied {
                (occupied..n).map(|v| f64::from(fock[[row,v]]).powi(2)).sum::<f64>()
            } else {
                (0..occupied).map(|o| f64::from(fock[[o,row]]).powi(2)).sum::<f64>()
            };
            expected = expected.max(row_norm);
        }
        let repetitions = 16;
        let mut times = Vec::new();
        let mut max_error = 0.0_f64;
        for round in 0..9 {
            let started = std::time::Instant::now();
            let mut encoder = context.device.create_command_encoder(&Default::default());
            for _ in 0..repetitions {
                graph.encode_terminal_ov_stationarity(
                    &context,&mut encoder,&fb,&partials,&mut ResidentDispatchCursor::direct(),
                ).unwrap();
            }
            let actual = context.begin_readback_many(encoder,&[(&partials,4*tiles*4)],"OV benchmark readback")
                .unwrap().wait_decode(|b|pod_vec_from_bytes::<f32>(b[0],4*tiles,"OV benchmark")).unwrap();
            let elapsed = started.elapsed().as_secs_f64() / repetitions as f64;
            let error = (f64::from(actual[0])-expected).abs();
            max_error = max_error.max(error);
            assert!(actual[0].is_finite() && error <= 2e-6*expected.max(1e-12),
                "n={n} occupied={occupied} measured={:e} expected={expected:e}",actual[0]);
            if round > 0 { times.push(elapsed); }
        }
        times.sort_by(f64::total_cmp);
        println!("OV_CERT_BENCH n={n} occupied={occupied} virtuals={} repetitions={repetitions} samples={} median_s={:.9} max_error={max_error:.9e}",
            n-occupied,times.len(),times[times.len()/2]);
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct JacobiParamsGpu {
    n: u32,
    rounds: u32,
    pairs_per_round: u32,
    max_sweeps: u32,
    tolerance: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct OccupationParamsGpu {
    n: u32,
    nspin: u32,
    reserved0: u32,
    reserved1: u32,
    alpha_electrons: f32,
    beta_electrons: f32,
    reserved2: f32,
    reserved3: f32,
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn resident_density_preserves_small_occupied_products() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for (n, m, occupied) in [
        (1usize, 129usize, 129usize),
        (17, 129, 129),
        (33, 137, 137),
        (33, 137, 35),
        (17, 129, 0),
    ] {
        let mut coefficients = vec![0.0_f32; n * m];
        for row in 0..n {
            for orbital in 0..m {
                coefficients[row * m + orbital] = if orbital == 0 {
                    1.0
                } else {
                    ((row + orbital) % 3 + 1) as f32 * 2.0_f32.powi(-13)
                };
            }
        }
        let occupations = (0..m)
            .map(|i| {
                if i < occupied {
                    [1.0_f32, 0.5, 1.5, 2.0][i % 4]
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let params = context.create_uniform(
            "density oracle parameters",
            &MatrixParamsGpu {
                n: n as u32,
                m: m as u32,
                inner: occupied as u32,
                cols: 0,
                diagonal_floor: 0.0,
                reserved0: 0.0,
                reserved1: 0.0,
                reserved2: 0.0,
            },
        );
        let input = context
            .create_storage("density oracle coefficients", &coefficients)
            .unwrap();
        let occupation = context
            .create_storage("density oracle occupations", &occupations)
            .unwrap();
        let output = context
            .create_output::<f32>("density oracle output", n * n)
            .unwrap();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        context.encode_dispatch(
            &mut encoder,
            find_kernel("density_compensated_main").unwrap(),
            &[(0, &params), (1, &input), (4, &occupation), (10, &output)],
            [div_ceil(n as u32, 16), div_ceil(n as u32, 16), 1],
        );
        let density = context
            .begin_readback_many(
                encoder,
                &[(&output, n * n * size_of::<f32>())],
                "density oracle readback",
            )
            .unwrap()
            .wait_decode(|slices| pod_vec_from_bytes::<f32>(slices[0], n * n, "density oracle"))
            .unwrap();
        // ref/tblite/src/tblite/wavefunction/type.f90::get_density_matrix.
        for row in 0..n {
            for col in 0..n {
                let expected = (0..m)
                    .map(|orbital| {
                        f64::from(coefficients[row * m + orbital])
                            * f64::from(occupations[orbital])
                            * f64::from(coefficients[col * m + orbital])
                    })
                    .sum::<f64>() as f32;
                assert_eq!(
                    density[row * n + col],
                    expected,
                    "n={n} m={m} ({row},{col})"
                );
                assert_eq!(density[row * n + col], density[col * n + row]);
            }
        }
    }
}

fn round_robin_schedule(n: usize) -> Result<(usize, usize, Vec<[u32; 2]>, Vec<[u32; 2]>)> {
    if n == 0 || n > MAX_JACOBI_N {
        return Err(Error::InvalidInput(format!(
            "WebGPU Jacobi dimension must be in 1..={MAX_JACOBI_N}, got {n}"
        )));
    }
    let participant_count = if n % 2 == 0 { n } else { n + 1 };
    let rounds = participant_count - 1;
    let pairs_per_round = participant_count / 2;
    let mut participants = (0..participant_count).collect::<Vec<_>>();
    let mut pairs = Vec::with_capacity(rounds * pairs_per_round);
    let mut mapping = vec![[u32::MAX, 0]; rounds * n];
    for round in 0..rounds {
        for pair_index in 0..pairs_per_round {
            let first = participants[pair_index];
            let second = participants[participant_count - 1 - pair_index];
            pairs.push([
                u32::try_from(first).map_err(|_| {
                    Error::InvalidInput("Jacobi pair index exceeds u32".to_string())
                })?,
                u32::try_from(second).map_err(|_| {
                    Error::InvalidInput("Jacobi pair index exceeds u32".to_string())
                })?,
            ]);
            if first < n && second < n {
                mapping[round * n + first] = [second as u32, pair_index as u32];
                mapping[round * n + second] = [first as u32, (pair_index as u32) | (1u32 << 31)];
            }
        }
        let last = participants
            .pop()
            .expect("nonempty Jacobi participant ring");
        participants.insert(1, last);
    }
    Ok((rounds, pairs_per_round, pairs, mapping))
}

#[path = "canonical.rs"]
mod canonical;
#[path = "ov_update.rs"]
mod ov_update;

pub(super) struct ScfSpectralChannelResident {
    fock: wgpu::Buffer,
    basis: wgpu::Buffer,
    temp: wgpu::Buffer,
    projected: wgpu::Buffer,
    jacobi: BlockJacobiGraph,
    jacobi_vectors: wgpu::Buffer,
    sorted_vectors: wgpu::Buffer,
    eigenvalues: wgpu::Buffer,
    coefficients: wgpu::Buffer,
    density: wgpu::Buffer,
    weighted_density: Option<wgpu::Buffer>,
}

pub(super) struct ScfSpectralResident {
    n: usize,
    nspin: usize,
    electron_counts: [f32; 2],
    max_sweeps: usize,
    tolerance: f32,
    matrix_params: wgpu::Buffer,
    /// SCF metric graph: occupied-first block correction (`reserved1`) and
    /// symmetric products with an uncompensated small-defect correction
    /// (`reserved2`), see spectral_metric_repair.wgsl.
    scf_metric_params: wgpu::Buffer,
    occupation_params: wgpu::Buffer,
    orthogonalizer: wgpu::Buffer,
    alpha_occupation: wgpu::Buffer,
    beta_occupation: wgpu::Buffer,
    logical0_occupation: wgpu::Buffer,
    logical1_occupation: wgpu::Buffer,
    channels: Vec<ScfSpectralChannelResident>,
    metric_repair: Option<MetricRepairGraph>,
    canonical: Option<canonical::CanonicalizationGraph>,
    /// Occupied-subspace Riccati update replacing warm full solves.
    occupied_update: Option<ov_update::OccupiedUpdateGraph>,
    pub(super) terminal_scratch: Option<super::gxtb_resident_scf::TerminalRefinementGraph>,
}

impl ScfSpectralResident {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_fock_buffers(
        context: &WebGpuContext,
        fock_channels: &[&wgpu::Buffer],
        orthogonalizer: &[f32],
        electron_counts: [f32; 2],
        nspin: usize,
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
    ) -> Result<Self> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("resident WebGPU spectral SCF shape overflows usize".to_string())
        })?;
        if orthogonalizer.len() != square || !orthogonalizer.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "resident spectral orthogonalizer is invalid".into(),
            ));
        }
        let orthogonalizer =
            context.create_mutable_storage("resident spectral orthogonalizer", orthogonalizer)?;
        Self::new_with_device_buffers(
            context,
            fock_channels,
            &orthogonalizer,
            electron_counts,
            nspin,
            n,
            max_sweeps,
            tolerance,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_device_buffers(
        context: &WebGpuContext,
        fock_channels: &[&wgpu::Buffer],
        orthogonalizer: &wgpu::Buffer,
        electron_counts: [f32; 2],
        nspin: usize,
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
    ) -> Result<Self> {
        let square = n
            .checked_mul(n)
            .ok_or_else(|| Error::InvalidInput("resident spectral extent overflows".into()))?;
        let matrix_bytes = square
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::InvalidInput("resident spectral byte extent overflows".into()))?
            as u64;
        if !(1..=2).contains(&nspin)
            || fock_channels.len() != nspin
            || n == 0
            || n > MAX_BLOCK_JACOBI_N
            || orthogonalizer.size() != matrix_bytes
            || max_sweeps == 0
            || !tolerance.is_finite()
            || tolerance <= 0.0
            || !electron_counts
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0 && *value <= n as f32)
            || fock_channels
                .iter()
                .any(|buffer| buffer.size() < matrix_bytes)
        {
            return Err(Error::InvalidInput(
                "resident WebGPU spectral SCF graph received inconsistent device inputs"
                    .to_string(),
            ));
        }

        let matrix_params = MatrixParamsGpu {
            n: to_u32(n, "resident spectral SCF dimension")?,
            m: to_u32(n, "resident spectral SCF orbital count")?,
            inner: electron_counts[0].max(electron_counts[1]).ceil() as u32,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let occupation_params = OccupationParamsGpu {
            n: matrix_params.n,
            nspin: to_u32(nspin, "resident spectral SCF spin count")?,
            reserved0: 0,
            reserved1: 0,
            alpha_electrons: electron_counts[0],
            beta_electrons: electron_counts[1],
            reserved2: 0.0,
            reserved3: 0.0,
        };
        let channels = fock_channels
            .iter()
            .enumerate()
            .map(|(spin, fock)| {
                let projected = context.create_output::<f32>(
                    &format!("resident spectral projected Fock {spin}"),
                    square,
                )?;
                let vectors = context.create_output::<f32>(
                    &format!("resident spectral Jacobi vectors {spin}"),
                    square,
                )?;
                let sorted_vectors = context.create_output::<f32>(
                    &format!("resident spectral sorted vectors {spin}"),
                    square,
                )?;
                let eigenvalues = context
                    .create_output::<f32>(&format!("resident spectral eigenvalues {spin}"), n)?;
                let jacobi = BlockJacobiGraph::new(
                    context,
                    &projected,
                    &vectors,
                    &sorted_vectors,
                    &eigenvalues,
                    n,
                    max_sweeps,
                    tolerance,
                )?;
                Ok(ScfSpectralChannelResident {
                    fock: (*fock).clone(),
                    basis: context.create_output::<f32>(
                        &format!("resident spectral warm basis {spin}"),
                        square,
                    )?,
                    // F*X is consumed before Jacobi starts; sorted eigenvectors
                    // are produced only after it ends. Neither value persists.
                    temp: sorted_vectors.clone(),
                    projected,
                    jacobi,
                    jacobi_vectors: vectors,
                    sorted_vectors,
                    eigenvalues,
                    coefficients: context.create_output::<f32>(
                        &format!("resident spectral coefficients {spin}"),
                        square,
                    )?,
                    density: context.create_output::<f32>(
                        &format!("resident spectral density {spin}"),
                        square,
                    )?,
                    weighted_density: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            n,
            nspin,
            electron_counts,
            max_sweeps,
            tolerance,
            matrix_params: context
                .create_uniform("resident spectral matrix params", &matrix_params),
            scf_metric_params: context.create_uniform(
                "resident spectral SCF metric params",
                &MatrixParamsGpu {
                    reserved1: 1.0,
                    reserved2: 1.0,
                    ..matrix_params
                },
            ),
            occupation_params: context
                .create_uniform("resident spectral occupation params", &occupation_params),
            orthogonalizer: orthogonalizer.clone(),
            alpha_occupation: context
                .create_output::<f32>("resident spectral alpha occupation", n)?,
            beta_occupation: context
                .create_output::<f32>("resident spectral beta occupation", n)?,
            logical0_occupation: context
                .create_output::<f32>("resident spectral logical occupation 0", n)?,
            logical1_occupation: context
                .create_output::<f32>("resident spectral logical occupation 1", n)?,
            channels,
            metric_repair: None,
            canonical: None,
            occupied_update: None,
            terminal_scratch: None,
        })
    }

    // Large-system acceptance is separate from the stricter small-system gate.
    // Keep the established small-matrix route until its numerical gate closes.
    pub(super) const fn precision_aware_dimension(n: usize) -> bool {
        n > 528
    }

    pub(super) fn precision_reconditioned(&self) -> bool {
        self.metric_repair.is_some()
    }

    /// Only explicit orbital materialization needs a canonical gauge. Keep the
    /// energy-only recurrence and its persistent density/basis untouched.
    pub(super) fn prepare_canonicalization(&mut self, context: &WebGpuContext) -> Result<()> {
        if self.canonical.is_none() {
            self.canonical = Some(canonical::CanonicalizationGraph::new(context, self)?);
        }
        Ok(())
    }

    pub(super) fn encode_canonicalization(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        fock: &wgpu::Buffer,
        control: &wgpu::Buffer,
    ) -> Result<()> {
        self.canonical
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("canonical workspace missing".into()))?
            .encode(context, encoder, self, fock, control)
    }

    pub(super) fn multisecant_state_len(n: usize) -> Result<usize> {
        n.checked_mul(n).and_then(|square| square.checked_mul(9))
            .and_then(|values| values.checked_add(12))
            .ok_or_else(|| Error::InvalidInput("terminal multisecant history extent overflow".into()))
    }

    /// Start a new coefficient generation in the native orthonormal frame.
    /// Recompute Q=X^T S C; no state survives a new terminal entry.
    pub(super) fn encode_terminal_frame_start(
        &self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::Buffer,
    ) -> Result<()> {
        let repair = self.metric_repair.as_ref()
            .ok_or_else(|| Error::InvalidInput("terminal frame metric missing".into()))?;
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        let mut pass = encoder.begin_compute_pass(&Default::default());
        let mut cursor = ResidentDispatchCursor::direct();
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass, find_kernel("spectral_metric_product_main")?,
            &[(0, &self.matrix_params), (1, &self.channels[0].coefficients),
              (2, &repair.overlap), (3, &repair.product)], groups, &mut cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass, find_kernel("spectral_rayleigh_main")?,
            &[(0, &self.matrix_params), (1, &self.orthogonalizer),
              (3, &repair.product), (5, frame)], groups, &mut cursor,
        );
        Ok(())
    }

    fn encode_terminal_frame_update(
        &self, context: &WebGpuContext, pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>, frame: &wgpu::Buffer,
    ) -> Result<()> {
        let channel = &self.channels[0];
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        context.encode_dispatch_in_pass_with_cursor(
            pass, find_kernel("spectral_metric_correct_main")?,
            &[(0, &self.matrix_params), (1, frame), (4, &channel.sorted_vectors),
              (5, &channel.basis)], groups, cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass, find_kernel("spectral_terminal_frame_metric_main")?,
            &[(0, &self.matrix_params), (1, &channel.basis),
              (3, &channel.projected)], groups, cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass, find_kernel("spectral_metric_correct_main")?,
            &[(0, &self.matrix_params), (1, &channel.basis),
              (4, &channel.projected), (5, frame)], groups, cursor,
        );
        // X is only approximately S-orthonormal in f32. The unchanged terminal
        // quality gate validates this materialized high C, never Q alone.
        context.encode_dispatch_in_pass_with_cursor(
            pass, find_kernel("spectral_terminal_frame_materialize_main")?,
            &[(0, &self.matrix_params), (1, &self.orthogonalizer),
              (2, frame), (3, &channel.basis)], groups, cursor,
        );
        let repair = self.metric_repair.as_ref().expect("terminal frame metric");
        // One physical polar pass corrects X and materialization roundoff.
        // The same defect acts on Q; never recompute Q from rounded C here.
        repair.encode(context, pass, cursor, &self.matrix_params,
            &channel.basis, &channel.coefficients)?;
        context.encode_dispatch_in_pass_with_cursor(
            pass, find_kernel("spectral_metric_correct_main")?,
            &[(0, &self.matrix_params), (1, frame),
              (4, &channel.projected), (5, &channel.basis)], groups, cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass, find_kernel("spectral_terminal_frame_copy_main")?,
            &[(0, &self.matrix_params), (1, &channel.basis), (3, frame)],
            linear_workgroups_2d(div_ceil((self.n * self.n) as u32, 64)), cursor,
        );
        // A second fixed physical pass handles asymmetric AO representability:
        // the first polar pass can lose one of a paired off-diagonal updates.
        // Recompute the defect of the actual published high C, and apply exactly
        // that same defect to Q. All physical consumers still use this high C.
        repair.encode(context, pass, cursor, &self.matrix_params,
            &channel.coefficients, &channel.basis)?;
        context.encode_dispatch_in_pass_with_cursor(
            pass, find_kernel("spectral_terminal_frame_copy_main")?,
            &[(0, &self.matrix_params), (1, &channel.basis), (3, &channel.coefficients)],
            linear_workgroups_2d(div_ceil((self.n * self.n) as u32, 64)), cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass, find_kernel("spectral_metric_correct_main")?,
            &[(0, &self.matrix_params), (1, frame),
              (4, &channel.projected), (5, &channel.basis)], groups, cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass, find_kernel("spectral_terminal_frame_copy_main")?,
            &[(0, &self.matrix_params), (1, &channel.basis), (3, frame)],
            linear_workgroups_2d(div_ceil((self.n * self.n) as u32, 64)), cursor,
        );
        Ok(())
    }

    pub(super) fn encode_terminal_multisecant_with_cursor(
        &self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder,
        raw_fock: Option<&wgpu::Buffer>, history: &wgpu::Buffer,
        partials: &wgpu::Buffer, cursor: &mut ResidentDispatchCursor<'_>,
        frame: &wgpu::Buffer,
    ) -> Result<()> {
        if history.size() < (Self::multisecant_state_len(self.n)? as u64) * 4 {
            return Err(Error::InvalidInput("terminal multisecant history buffer is too small".into()));
        }
        self.encode_terminal_correction_with_cursor(context, encoder, raw_fock, history, partials, cursor, true, Some(frame))
    }

    /// Near-stationary scalar secant correction retained as a reference algorithm.
    /// None reuses the preceding full stationarity projection; its Fock and
    /// coefficients must be unchanged and the quality check preserves it.
    pub(super) fn encode_terminal_secant_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        raw_fock: Option<&wgpu::Buffer>,
        secant: &wgpu::Buffer,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        self.encode_terminal_correction_with_cursor(context, encoder, raw_fock, secant, partials, cursor, false, None)
    }

    fn encode_terminal_correction_with_cursor(
        &self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder,
        raw_fock: Option<&wgpu::Buffer>, secant: &wgpu::Buffer,
        partials: &wgpu::Buffer, cursor: &mut ResidentDispatchCursor<'_>, multisecant: bool,
        frame: Option<&wgpu::Buffer>,
    ) -> Result<()> {
        let repair = self
            .metric_repair
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("terminal metric missing".into()))?;
        if self.nspin != 1 {
            return Err(Error::InvalidInput(
                "terminal Newton correction requires one restricted channel".into(),
            ));
        }
        let channel = &self.channels[0];
        let n = self.n as u32;
        let groups = [div_ceil(n, 16), div_ceil(n, 16), 1];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        if let Some(raw_fock) = raw_fock {
            repair.project(
                context,
                &mut pass,
                cursor,
                &self.matrix_params,
                &channel.coefficients,
                raw_fock,
                &channel.projected,
            )?;
        }
        if multisecant {
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass, find_kernel("spectral_terminal_multisecant_tangent_main")?,
                &[(0, &self.matrix_params), (1, &channel.projected), (2, &channel.sorted_vectors), (4, secant)],
                [div_ceil(n * n, 256), 1, 1], cursor,
            );
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass, find_kernel("spectral_terminal_multisecant_reduce_main")?,
                &[(0, &self.matrix_params), (4, secant)], [1, 1, 1], cursor,
            );
        } else {
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass, find_kernel("spectral_terminal_secant_tangent_main")?,
                &[(0, &self.matrix_params), (1, &channel.projected), (2, &channel.sorted_vectors), (3, partials), (4, secant)],
                [div_ceil(n * n, 256), 1, 1], cursor,
            );
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass, find_kernel("spectral_terminal_secant_reduce_main")?,
                &[(0, &self.matrix_params), (3, partials), (4, secant)], [1, 1, 1], cursor,
            );
        }
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel(if multisecant { "spectral_terminal_multisecant_scale_main" } else { "spectral_terminal_secant_scale_main" })?,
            &[
                (0, &self.matrix_params),
                (2, &channel.sorted_vectors),
                (4, secant),
            ],
            linear_workgroups_2d(div_ceil(n * n, 64)),
            cursor,
        );
        if let Some(frame) = frame {
            self.encode_terminal_frame_update(context, &mut pass, cursor, frame)?;
        } else {
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("spectral_metric_correct_main")?,
                &[
                    (0, &self.matrix_params),
                    (1, &channel.coefficients),
                    (4, &channel.sorted_vectors),
                    (5, &channel.basis),
                ],
                groups,
                cursor,
            );
            repair.encode(
                context,
                &mut pass,
                cursor,
                &self.matrix_params,
                &channel.basis,
                &channel.coefficients,
            )?;
        }
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("density_compensated_rollover_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (4, &self.logical0_occupation),
                (10, &channel.density),
                (11, &channel.basis),
            ],
            groups,
            cursor,
        );
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn encode_terminal_rayleigh(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        raw_fock: &wgpu::Buffer,
    ) -> Result<()> {
        self.encode_terminal_rayleigh_with_cursor(
            context,
            encoder,
            raw_fock,
            &mut ResidentDispatchCursor::direct(),
        )
    }

    #[cfg(test)]
    pub(super) fn encode_terminal_rayleigh_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        raw_fock: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let repair = self
            .metric_repair
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("terminal metric missing".into()))?;
        let channel = &self.channels[0];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        repair.project(
            context,
            &mut pass,
            cursor,
            &self.matrix_params,
            &channel.coefficients,
            raw_fock,
            &channel.projected,
        )?;
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_diagonal_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.projected),
                (3, &channel.eigenvalues),
            ],
            [div_ceil(self.n as u32, 64), 1, 1],
            cursor,
        );
        Ok(())
    }

    /// One four-stage certificate schedule for all dimensions and occupations.
    /// Matrix extents choose the algebraically smaller contraction axis.
    pub(super) fn terminal_ov_dispatches(n: u32, occupied: u32) -> [[u32; 3]; 4] {
        let inner = occupied.min(n - occupied);
        let outer = n - inner;
        let matrix = [div_ceil(n, 16), div_ceil(n, 16), 1];
        [
            [matrix[0] + div_ceil(inner, 16), matrix[1], 1],
            [div_ceil(inner, 16), div_ceil(outer, 16), 1],
            matrix,
            [1, 1, 1],
        ]
    }

    /// Initial physical certificate without constructing the full projected Fock.
    /// One producer dispatch covers full S*C and the smaller F*C block.
    /// Each workgroup evaluates one tile with one live twofold accumulator.
    /// Twofold F*C needs 2*N*min(Nocc,Nvirt) floats and fits in the dead Jacobi
    /// plane. Projection consumes it before the AO reduction reuses that plane.
    /// The full twofold S*C remains available for the physical quality checks;
    /// sorted_vectors retains live secant history throughout.
    pub(super) fn encode_terminal_ov_stationarity(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        fock: &wgpu::Buffer,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let repair = self
            .metric_repair
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("terminal metric missing".into()))?;
        let channel = &self.channels[0];
        let occupied = self.electron_counts[0].ceil() as u32;
        let n = self.n as u32;
        let nvirt = n.checked_sub(occupied).ok_or_else(|| {
            Error::InvalidInput("terminal occupied count exceeds dimension".into())
        })?;
        if occupied == 0 || nvirt == 0 {
            return Err(Error::InvalidInput(
                "terminal occupied-virtual certificate requires both subspaces".into(),
            ));
        }
        let [product_groups, projection_groups, _, _] = Self::terminal_ov_dispatches(n, occupied);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_products_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (2, fock),
                (3, &repair.product),
                (4, &channel.jacobi_vectors),
                (6, &repair.overlap),
            ],
            product_groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_projection_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (4, &channel.jacobi_vectors),
                (5, &channel.projected),
            ],
            projection_groups,
            cursor,
        );
        self.encode_terminal_ao_bound_from_metric(context, &mut pass, partials, cursor)?;
        Ok(())
    }

    /// Certify the density-changing part of the physical stationarity equation.
    /// Rebuild the full compensated Fock projection and certify each
    /// occupation block without touching the live secant direction.
    pub(super) fn encode_terminal_stationarity(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        fock: &wgpu::Buffer,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let repair = self
            .metric_repair
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("terminal metric missing".into()))?;
        let channel = &self.channels[0];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        repair.project(
            context,
            &mut pass,
            cursor,
            &self.matrix_params,
            &channel.coefficients,
            fock,
            &channel.projected,
        )?;
        self.encode_terminal_ao_bound(context, &mut pass, partials, cursor)?;
        Ok(())
    }

    fn encode_terminal_ao_bound(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let channel = &self.channels[0];
        let repair = self
            .metric_repair
            .as_ref()
            .expect("terminal metric validated");
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_metric_product_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (2, &repair.overlap),
                (3, &repair.product),
            ],
            groups,
            cursor,
        );
        self.encode_terminal_ao_bound_from_metric(context, pass, partials, cursor)
    }

    // Consume the current full twofold S*C after either projection producer.
    fn encode_terminal_ao_bound_from_metric(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let channel = &self.channels[0];
        let repair = self.metric_repair.as_ref().expect("terminal metric validated");
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_ao_stationarity_product_main")?,
            &[
                (0, &self.matrix_params),
                (1, &repair.product),
                (2, &channel.projected),
                (3, &channel.jacobi_vectors),
            ],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("spectral_ao_stationarity_reduce_main")?,
            &[
                (0, &self.matrix_params),
                (3, &channel.jacobi_vectors),
                (4, partials),
            ],
            [1, 1, 1],
            cursor,
        );
        Ok(())
    }

    /// Certify normalization and particle count immediately after stationarity.
    /// The preceding certificate leaves the current twofold S*C in product.
    /// Its row reduction and the intervening diagonal publication preserve it.
    /// Coefficients and product must remain unchanged until this call.
    /// Row partials are dead now: their Jacobi-vector plane holds the metric
    /// defect, preserving projected Fock and the live secant tangent separately.
    pub(super) fn encode_terminal_quality_from_stationarity(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let repair = self
            .metric_repair
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("terminal metric missing".into()))?;
        let channel = &self.channels[0];
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_metric_error_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (3, &repair.product),
                (4, &channel.jacobi_vectors),
            ],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_invariants_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.jacobi_vectors),
                (2, &channel.density),
                (3, &repair.overlap),
                (4, partials),
            ],
            groups,
            cursor,
        );
        Ok(())
    }

    /// Publish Rayleigh diagonal values from the most recent compensated H projection.
    pub(super) fn encode_terminal_projected_diagonal(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let channel = &self.channels[0];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_diagonal_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.projected),
                (3, &channel.eigenvalues),
            ],
            [div_ceil(self.n as u32, 64), 1, 1],
            cursor,
        );
        Ok(())
    }

    pub(super) fn encode_terminal_residual(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        fock: &wgpu::Buffer,
        partials: &wgpu::Buffer,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let repair = self
            .metric_repair
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("terminal metric missing".into()))?;
        let channel = &self.channels[0];
        let groups = [div_ceil(self.n as u32, 16), div_ceil(self.n as u32, 16), 1];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_metric_product_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (2, fock),
                (3, &repair.product),
            ],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_residual_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (2, &repair.overlap),
                (3, &repair.product),
                (4, &channel.eigenvalues),
                (5, partials),
            ],
            groups,
            cursor,
        );
        // The certificate kernel retained S*C after consuming F*C. Reuse it
        // for the full metric, without another product or square allocation.
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_metric_error_main")?,
            &[
                (0, &self.matrix_params),
                (1, &channel.coefficients),
                (3, &repair.product),
                (4, &repair.error),
            ],
            groups,
            cursor,
        );
        context.encode_dispatch_in_pass_with_cursor(
            &mut pass,
            find_kernel("spectral_terminal_invariants_main")?,
            &[
                (0, &self.matrix_params),
                (1, &repair.error),
                (2, &channel.density),
                (3, &repair.overlap),
                (4, partials),
            ],
            groups,
            cursor,
        );
        Ok(())
    }

    pub(super) fn enable_metric_repair(
        &mut self,
        context: &WebGpuContext,
        overlap: &wgpu::Buffer,
    ) -> Result<()> {
        if let Some(repair) = &mut self.metric_repair {
            if overlap.size() != (self.n * self.n * size_of::<f32>()) as u64
                || overlap == &repair.error
            {
                return Err(Error::InvalidInput("changed spectral metric extent".into()));
            }
            repair.overlap = overlap.clone();
        } else {
            // Projection/Jacobi A is dead after sorting and backtransformation.
            // Metric repair begins afterwards, so reuse its plane. Spin channels
            // execute serially and may share this residual scratch, not their C/P.
            self.metric_repair = Some(MetricRepairGraph::new(
                context,
                overlap,
                self.n,
                Some(&self.channels[0].projected),
            )?);
        }
        Ok(())
    }

    /// Couple every channel's Jacobi stopping test to the resident DIIS residual.
    pub(super) fn bind_adaptive_residual(
        &mut self,
        context: &WebGpuContext,
        diis_state: &wgpu::Buffer,
    ) -> Result<()> {
        for channel in &mut self.channels {
            channel.jacobi.bind_adaptive_residual(context, diis_state)?;
        }
        Ok(())
    }

    /// Prepare the occupied-subspace update for eligible SCF frames; call
    /// after metric repair and before the dispatch template is assembled.
    pub(super) fn prepare_occupied_update(&mut self, context: &WebGpuContext) -> Result<()> {
        if !ov_update::OccupiedUpdateGraph::eligible(self) {
            self.occupied_update = None;
        } else if !self.occupied_update.as_ref().is_some_and(|graph| graph.matches(self)) {
            self.occupied_update = Some(ov_update::OccupiedUpdateGraph::new(context, self)?);
        }
        Ok(())
    }

    /// Bind the occupied-subspace update to this SCF's DIIS state,
    /// controller and `[energy, density]` thresholds (no-op when the frame
    /// is not eligible).
    pub(super) fn bind_occupied_update(
        &mut self,
        context: &WebGpuContext,
        diis_state: &wgpu::Buffer,
        control: &wgpu::Buffer,
        thresholds: [f32; 2],
    ) -> Result<()> {
        if let Some(mut graph) = self.occupied_update.take() {
            let bound = graph.bind(context, self, diis_state, control, thresholds);
            self.occupied_update = Some(graph);
            bound?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rebind_device_buffers(
        &mut self,
        fock_channels: &[&wgpu::Buffer],
        orthogonalizer: &wgpu::Buffer,
        electron_counts: [f32; 2],
        nspin: usize,
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
    ) -> bool {
        if self.n != n
            || self.nspin != nspin
            || self.electron_counts != electron_counts
            || self.max_sweeps != max_sweeps
            || self.tolerance.to_bits() != tolerance.to_bits()
            || fock_channels.len() != nspin
            || orthogonalizer.size() != (n * n * size_of::<f32>()) as u64
            || fock_channels
                .iter()
                .any(|buffer| buffer.size() < (n * n * size_of::<f32>()) as u64)
        {
            return false;
        }
        self.orthogonalizer = orthogonalizer.clone();
        for (channel, fock) in self.channels.iter_mut().zip(fock_channels) {
            channel.fock = (*fock).clone();
        }
        true
    }

    pub(super) fn append_dispatches(
        &self,
        target: &mut Vec<ResidentDispatchIndirectArgs>,
    ) -> Result<()> {
        let n = to_u32(self.n, "resident spectral dispatch dimension")?;
        target.push([div_ceil(n, 64), 1, 1].into());
        for channel in &self.channels {
            target.push([div_ceil(n, 16), div_ceil(n, 16), 1].into());
            target.push([div_ceil(n, 16), div_ceil(n, 16), 1].into());
            if self.occupied_update.is_some() {
                // The update graph gates its solve, repair and density itself.
                ov_update::OccupiedUpdateGraph::append_dispatches(target);
                continue;
            }
            channel.jacobi.append_dispatches(target);
            target.push([div_ceil(n, 16), div_ceil(n, 16), 1].into());
            if self.metric_repair.is_some() {
                for _ in 0..3 {
                    target.push([div_ceil(n, 16), div_ceil(n, 16), 1].into());
                }
            }
            target.push([div_ceil(n, 16), div_ceil(n, 16), 1].into());
        }
        Ok(())
    }

    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident spectral update"),
            ..Default::default()
        });
        self.encode_in_pass_with_cursor(context, &mut pass, cursor)
    }

    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        self.encode_in_pass_with_cursor_from_basis(context, pass, cursor, false)
    }

    pub(super) fn encode_warm_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) -> Result<()> {
        self.encode_in_pass_with_cursor_from_basis(context, pass, cursor, true)
    }

    fn encode_in_pass_with_cursor_from_basis(
        &self,
        context: &WebGpuContext,
        mut pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
        warm_start: bool,
    ) -> Result<()> {
        let n = to_u32(self.n, "resident spectral dispatch dimension")?;
        context.encode_dispatch_in_pass_with_cursor(
            pass,
            find_kernel("aufbau_occupation_main")?,
            &[
                (0, &self.occupation_params),
                (1, &self.alpha_occupation),
                (2, &self.beta_occupation),
                (3, &self.logical0_occupation),
                (4, &self.logical1_occupation),
            ],
            [div_ceil(n, 64), 1, 1],
            cursor,
        );
        for (spin, channel) in self.channels.iter().enumerate() {
            let basis = if warm_start {
                &channel.basis
            } else {
                &self.orthogonalizer
            };
            if let Some(repair) = self.metric_repair.as_ref() {
                repair.project(
                    context,
                    &mut pass,
                    cursor,
                    &self.scf_metric_params,
                    basis,
                    &channel.fock,
                    &channel.projected,
                )?;
            } else {
                context.encode_dispatch_in_pass_with_cursor(
                    &mut pass,
                    find_kernel("square_matmul_tiled_main")?,
                    &[
                        (0, &self.matrix_params),
                        (1, &channel.fock),
                        (2, basis),
                        (7, &channel.temp),
                    ],
                    [div_ceil(n, 16), div_ceil(n, 16), 1],
                    cursor,
                );
                context.encode_dispatch_in_pass_with_cursor(
                    &mut pass,
                    find_kernel("transpose_left_matmul_tiled_main")?,
                    &[
                        (0, &self.matrix_params),
                        (1, basis),
                        (2, &channel.temp),
                        (7, &channel.projected),
                    ],
                    [div_ceil(n, 16), div_ceil(n, 16), 1],
                    cursor,
                );
            }
            if let Some(update) = &self.occupied_update {
                update.encode(context, pass, cursor, &channel.jacobi, warm_start)?;
                continue;
            }
            channel
                .jacobi
                .encode_solve_in_pass(context, &mut pass, cursor, warm_start);
            if self.metric_repair.is_some() {
                context.encode_dispatch_in_pass_with_cursor(
                    &mut pass,
                    find_kernel("spectral_terminal_frame_materialize_main")?,
                    &[
                        (0, &self.matrix_params),
                        (1, basis),
                        (2, &channel.sorted_vectors),
                        (3, &channel.coefficients),
                    ],
                    [div_ceil(n, 16), div_ceil(n, 16), 1],
                    cursor,
                );
            } else {
                context.encode_dispatch_in_pass_with_cursor(
                    &mut pass,
                    find_kernel("square_matmul_tiled_main")?,
                    &[
                        (0, &self.matrix_params),
                        (1, basis),
                        (2, &channel.sorted_vectors),
                        (7, &channel.coefficients),
                    ],
                    [div_ceil(n, 16), div_ceil(n, 16), 1],
                    cursor,
                );
            }
            let occupation = if spin == 0 {
                &self.logical0_occupation
            } else {
                &self.logical1_occupation
            };
            let (density_coefficients, rollover) = if let Some(repair) = &self.metric_repair {
                repair.encode(
                    context,
                    &mut pass,
                    cursor,
                    &self.scf_metric_params,
                    &channel.coefficients,
                    &channel.basis,
                )?;
                (&channel.basis, &channel.coefficients)
            } else {
                (&channel.coefficients, &channel.basis)
            };
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("density_compensated_rollover_main")?,
                &[
                    (0, &self.matrix_params),
                    (1, density_coefficients),
                    (4, occupation),
                    (10, &channel.density),
                    (11, rollover),
                ],
                [div_ceil(n, 16), div_ceil(n, 16), 1],
                cursor,
            );
        }
        Ok(())
    }

    pub(super) fn encode(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_with_cursor(context, encoder, &mut cursor)
    }

    pub(super) fn decomposition_state(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels.get(spin).map(|channel| &channel.jacobi.state)
    }

    pub(super) fn fock(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels.get(spin).map(|channel| &channel.fock)
    }

    pub(super) fn eigenvalues(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels.get(spin).map(|channel| &channel.eigenvalues)
    }

    #[cfg(test)]
    pub(super) fn terminal_diagnostic_buffers(&self) -> [&wgpu::Buffer; 4] {
        [&self.metric_repair.as_ref().expect("terminal metric").overlap,
         &self.channels[0].projected, &self.channels[0].sorted_vectors,
         &self.orthogonalizer]
    }

    pub(super) fn coefficients(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels.get(spin).map(|channel| &channel.coefficients)
    }

    pub(super) fn density(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels.get(spin).map(|channel| &channel.density)
    }

    pub(super) fn weighted_density(&self, spin: usize) -> Option<&wgpu::Buffer> {
        self.channels
            .get(spin)
            .and_then(|channel| channel.weighted_density.as_ref())
    }

    pub(super) fn prepare_weighted_density(&mut self, context: &WebGpuContext) -> Result<()> {
        for (spin, channel) in self.channels.iter_mut().enumerate() {
            if channel.weighted_density.is_none() {
                channel.weighted_density = Some(context.create_output::<f32>(
                    &format!("resident spectral weighted density {spin}"),
                    self.n * self.n,
                )?);
            }
        }
        Ok(())
    }

    pub(super) fn encode_weighted_density(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let n = to_u32(self.n, "weighted density dimension")?;
        for (spin, channel) in self.channels.iter().enumerate() {
            let output = channel.weighted_density.as_ref().ok_or_else(|| {
                Error::InvalidInput(
                    "weighted density was requested before storage preparation".into(),
                )
            })?;
            let occupation = if spin == 0 {
                &self.logical0_occupation
            } else {
                &self.logical1_occupation
            };
            context.encode_dispatch(
                encoder,
                find_kernel("energy_weighted_density_main")?,
                &[
                    (0, &self.matrix_params),
                    (1, &channel.coefficients),
                    (2, &channel.eigenvalues),
                    (4, occupation),
                    (10, output),
                ],
                [div_ceil(n, 8), div_ceil(n, 8), 1],
            );
        }
        Ok(())
    }

    pub(super) fn alpha_occupation(&self) -> &wgpu::Buffer {
        &self.alpha_occupation
    }

    pub(super) fn beta_occupation(&self) -> &wgpu::Buffer {
        &self.beta_occupation
    }
}

#[derive(Debug)]
pub(super) struct OverlapMetric {
    jacobi: BlockJacobiGraph,
    overlap: wgpu::Buffer,
    matrix: wgpu::Buffer,
    pub(super) result: wgpu::Buffer,
    pub(super) status: wgpu::Buffer,
    stages: [super::gxtb_resident_response::Step;4],
    #[cfg(feature="runtime-diagnostics")]
    spectrum: wgpu::Buffer,
}
impl OverlapMetric {
    pub(super) fn encode(&self, context:&WebGpuContext, encoder:&mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.overlap,0,&self.matrix,0,self.matrix.size());
        self.jacobi.encode_with_cursor(context,encoder,&mut ResidentDispatchCursor::direct());
        for stage in &self.stages {stage.encode(context,encoder);}
    }
}
impl WebGpuContext {
    pub(super) fn overlap_metric(&self,overlap:&wgpu::Buffer,n:usize)->Result<OverlapMetric> {
        let square = n
            .checked_mul(n)
            .ok_or_else(|| Error::InvalidInput("Löwdin extent overflows".into()))?;
        if n == 0 || n > MAX_BLOCK_JACOBI_N || overlap.size() != (square * size_of::<f32>()) as u64
        {
            return Err(Error::InvalidInput(
                "device Löwdin requires a supported square overlap".into(),
            ));
        }
        let matrix = self.create_output::<f32>("Löwdin Jacobi matrix", square)?;
        let vectors = self.create_output::<f32>("Löwdin Jacobi vectors", square)?;
        let sorted = self.create_output::<f32>("Löwdin sorted vectors", square)?;
        let eigenvalues = self.create_output::<f32>("Löwdin overlap eigenvalues", n)?;
        let output = self.create_output::<f32>("Löwdin orthogonalizer", square)?;
        let status = self.create_output::<u32>("Löwdin status and rank", 2)?;
        let params = self.create_uniform(
            "Löwdin params",
            &MatrixParamsGpu {
                n: to_u32(n, "Löwdin dimension")?,
                m: 0,
                inner: 0,
                cols: 0,
                diagonal_floor: 1.0e-12,
                reserved0: 0.0,
                reserved1: 0.0,
                reserved2: 0.0,
            },
        );
        let transpose_params = self.create_uniform(
            "Löwdin transpose product params",
            &MatrixParamsGpu {
                n: to_u32(n, "Löwdin dimension")?,
                m: 1,
                inner: 0,
                cols: 0,
                diagonal_floor: 1.0e-12,
                reserved0: 0.0,
                reserved1: 0.0,
                reserved2: 0.0,
            },
        );
        // Nearly repeated fragment spectra need more block sweeps than an SCF
        // Fock matrix. The device still stops at the unchanged residual bound.
        let jacobi = BlockJacobiGraph::new(
            self,
            &matrix,
            &vectors,
            &sorted,
            &eigenvalues,
            n,
            32,
            1.0e-7,
        )?;
        use super::gxtb_resident_response::Step;
        let groups=[div_ceil(n as u32,8),div_ceil(n as u32,8),1];
        let stages=[
            Step::new(self,"lowdin_main",&[(0,&params),(1,&sorted),(2,&eigenvalues),(3,&jacobi.state),(4,&output),(5,&status)],groups)?,
            Step::new(self,"lowdin_metric_main",&[(0,&params),(1,overlap),(2,&output),(7,&matrix)],groups)?,
            Step::new(self,"lowdin_metric_main",&[(0,&transpose_params),(1,&output),(2,&matrix),(7,&vectors)],groups)?,
            Step::new(self,"lowdin_refine_main",&[(0,&params),(1,&output),(2,&vectors),(3,&status),(7,&sorted)],groups)?,
        ];
        Ok(OverlapMetric{jacobi,overlap:overlap.clone(),matrix,result:sorted,status,stages,
            #[cfg(feature="runtime-diagnostics")] spectrum:eigenvalues})
    }
    pub(super) fn submit_metric(&self,metric:&OverlapMetric)->Result<()> {
        let mut encoder=self.device.create_command_encoder(&Default::default());
        metric.encode(self,&mut encoder);
        self.submit(encoder.finish());
        #[cfg(feature="runtime-diagnostics")]
        if std::env::var_os("TB_DEBUG_RESIDENT_PARITY").is_some() {
            let n=metric.spectrum.size() as usize/4;
            let state=self.readback::<u32>(&metric.jacobi.state,8,"Löwdin spectral diagnostic")?;
            let spectrum=self.readback::<f32>(&metric.spectrum,n,"Löwdin spectrum diagnostic")?;
            eprintln!("DEVICE_LOWDIN_SPECTRUM n={n} flags={:?} norms={:?} min={} max={}",&state[..4],
                state[4..].iter().copied().map(f32::from_bits).collect::<Vec<_>>(),spectrum[0],spectrum[n-1]);
        }
        Ok(())
    }
    pub(super) fn lowdin_from_overlap_f32(&self,overlap:&wgpu::Buffer,n:usize)->Result<(wgpu::Buffer,wgpu::Buffer)> {
        let metric=self.overlap_metric(overlap,n)?;
        self.submit_metric(&metric)?;
        Ok((metric.result,metric.status))
    }

    /// Solve `F C = S C ε` with a static host-prepared `X = S⁻¹ᐟ²` and a
    /// storage-resident cyclic Jacobi diagonalization of `Xᵀ F X`.
    pub(crate) fn generalized_eigh_with_orthogonalizer_f32(
        &self,
        fock: &[f32],
        orthogonalizer: &[f32],
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
    ) -> Result<GeneralizedEigenOutputF32> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU generalized eigensolver shape overflows usize".to_string())
        })?;
        if n == 0
            || n > MAX_JACOBI_N
            || fock.len() != square
            || orthogonalizer.len() != square
            || max_sweeps == 0
            || !tolerance.is_finite()
            || tolerance <= 0.0
            || !fock
                .iter()
                .chain(orthogonalizer)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU generalized eigensolver requires finite square F/X arrays, positive sweeps/tolerance, and n <= 256"
                    .to_string(),
            ));
        }
        let (rounds, pairs_per_round, pairs, mapping) = round_robin_schedule(n)?;
        let matrix_params = MatrixParamsGpu {
            n: to_u32(n, "generalized eigensolver dimension")?,
            m: 0,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let jacobi_params = JacobiParamsGpu {
            n: matrix_params.n,
            rounds: to_u32(rounds, "Jacobi round count")?,
            pairs_per_round: to_u32(pairs_per_round, "Jacobi pair count")?,
            max_sweeps: to_u32(max_sweeps, "Jacobi sweep count")?,
            tolerance,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let matrix_params_buffer =
            self.create_uniform("generalized eigensolver matrix params", &matrix_params);
        let jacobi_params_buffer =
            self.create_uniform("generalized eigensolver Jacobi params", &jacobi_params);
        let fock_buffer = self.create_storage("generalized eigensolver Fock", fock)?;
        let orthogonalizer_buffer =
            self.create_storage("generalized eigensolver orthogonalizer", orthogonalizer)?;
        let temp = self.create_output::<f32>("generalized eigensolver F X", square)?;
        let projected = self.create_output::<f32>("generalized eigensolver X^T F X", square)?;
        let scratch =
            self.create_output::<f32>("generalized eigensolver Jacobi scratch", square)?;
        let vectors =
            self.create_output::<f32>("generalized eigensolver Jacobi vectors", square)?;
        let sorted_vectors =
            self.create_output::<f32>("generalized eigensolver sorted vectors", square)?;
        let coefficients =
            self.create_output::<f32>("generalized eigensolver AO coefficients", square)?;
        let eigenvalues = self.create_output::<f32>("generalized eigensolver eigenvalues", n)?;
        let pairs_buffer = self.create_storage("generalized eigensolver Jacobi pairs", &pairs)?;
        let mapping_buffer =
            self.create_storage("generalized eigensolver Jacobi vertex map", &mapping)?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("generalized eigensolver graph"),
            });
        self.encode_dispatch(
            &mut encoder,
            find_kernel("square_matmul_main")?,
            &[
                (0, &matrix_params_buffer),
                (1, &fock_buffer),
                (2, &orthogonalizer_buffer),
                (7, &temp),
            ],
            [
                div_ceil(matrix_params.n, 8),
                div_ceil(matrix_params.n, 8),
                1,
            ],
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("transpose_left_matmul_main")?,
            &[
                (0, &matrix_params_buffer),
                (1, &orthogonalizer_buffer),
                (2, &temp),
                (7, &projected),
            ],
            [
                div_ceil(matrix_params.n, 8),
                div_ceil(matrix_params.n, 8),
                1,
            ],
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("jacobi_eigensolve_main")?,
            &[
                (0, &jacobi_params_buffer),
                (1, &projected),
                (2, &scratch),
                (3, &vectors),
                (4, &sorted_vectors),
                (5, &eigenvalues),
                (6, &pairs_buffer),
                (7, &mapping_buffer),
            ],
            [1, 1, 1],
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("square_matmul_main")?,
            &[
                (0, &matrix_params_buffer),
                (1, &orthogonalizer_buffer),
                (2, &sorted_vectors),
                (7, &coefficients),
            ],
            [
                div_ceil(matrix_params.n, 8),
                div_ceil(matrix_params.n, 8),
                1,
            ],
        );
        self.submit(encoder.finish());
        self.readback_many(
            &[
                (&eigenvalues, n * size_of::<f32>()),
                (&coefficients, square * size_of::<f32>()),
            ],
            "generalized eigensolver outputs",
            |slices| {
                Ok(GeneralizedEigenOutputF32 {
                    eigenvalues: pod_vec_from_bytes::<f32>(
                        slices[0],
                        n,
                        "generalized eigensolver eigenvalues",
                    )?,
                    coefficients: pod_vec_from_bytes::<f32>(
                        slices[1],
                        square,
                        "generalized eigensolver coefficients",
                    )?,
                })
            },
        )
    }

    /// Execute the bounded spectral SCF graph using session-resident static and
    /// channel work buffers. This first resident boundary excludes the optional
    /// Mulliken tail; that tail is integrated after the spectral state is pinned.
    pub(crate) fn generalized_scf_spectral_step_resident_f32(
        &self,
        fock_channels: &[&[f32]],
        orthogonalizer: &[f32],
        electron_counts: [f32; 2],
        nspin: usize,
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
    ) -> Result<ScfSpectralOutputF32> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("resident WebGPU spectral SCF shape overflows usize".to_string())
        })?;
        if !(1..=2).contains(&nspin)
            || fock_channels.len() != nspin
            || n == 0
            || n > MAX_BLOCK_JACOBI_N
            || orthogonalizer.len() != square
            || max_sweeps == 0
            || !tolerance.is_finite()
            || tolerance <= 0.0
            || !orthogonalizer.iter().all(|value| value.is_finite())
            || !electron_counts
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0 && *value <= n as f32)
            || fock_channels.iter().any(|channel| {
                channel.len() != square || !channel.iter().all(|value| value.is_finite())
            })
        {
            return Err(Error::InvalidInput(
                "resident WebGPU spectral SCF received inconsistent finite inputs".to_string(),
            ));
        }

        let mut resident_guard = self
            .spectral_resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rebuild = resident_guard
            .as_ref()
            .map(|resident| {
                // This standalone API receives X without S. A graph carrying
                // another owner's physical metric cannot be reused here.
                resident.metric_repair.is_some()
                    || resident.n != n
                    || resident.nspin != nspin
                    || resident.electron_counts != electron_counts
                    || resident.max_sweeps != max_sweeps
                    || resident.tolerance.to_bits() != tolerance.to_bits()
            })
            .unwrap_or(true);
        if rebuild {
            let fock_buffers = fock_channels
                .iter()
                .enumerate()
                .map(|(spin, fock)| {
                    self.create_mutable_storage(&format!("resident spectral Fock {spin}"), fock)
                })
                .collect::<Result<Vec<_>>>()?;
            let fock_buffer_refs = fock_buffers.iter().collect::<Vec<_>>();
            *resident_guard = Some(ScfSpectralResident::new_with_fock_buffers(
                self,
                &fock_buffer_refs,
                orthogonalizer,
                electron_counts,
                nspin,
                n,
                max_sweeps,
                tolerance,
            )?);
        } else {
            let resident = resident_guard
                .as_ref()
                .expect("resident spectral state exists above");
            // Fixed dimensions do not imply an unchanged overlap metric.
            self.write_buffer(
                &resident.orthogonalizer,
                0,
                bytemuck::cast_slice(orthogonalizer),
            );
            for (spin, fock) in fock_channels.iter().enumerate() {
                let buffer = resident.fock(spin).ok_or_else(|| {
                    Error::InvalidInput(
                        "resident spectral Fock channel disappeared after preparation".to_string(),
                    )
                })?;
                self.write_buffer(buffer, 0, bytemuck::cast_slice(fock));
            }
        }
        let resident = resident_guard
            .as_mut()
            .expect("resident spectral state initialized above");
        resident.prepare_weighted_density(self)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident spectral SCF graph"),
            });
        resident.encode(self, &mut encoder)?;
        resident.encode_weighted_density(self, &mut encoder)?;
        let mut sources = Vec::with_capacity(2 + 4 * nspin);
        sources.push((&resident.alpha_occupation, n * size_of::<f32>()));
        sources.push((&resident.beta_occupation, n * size_of::<f32>()));
        for channel in &resident.channels {
            sources.push((&channel.eigenvalues, n * size_of::<f32>()));
            sources.push((&channel.coefficients, square * size_of::<f32>()));
            sources.push((&channel.density, square * size_of::<f32>()));
            sources.push((
                channel
                    .weighted_density
                    .as_ref()
                    .expect("weighted density prepared above"),
                square * size_of::<f32>(),
            ));
        }
        self.begin_readback_many(encoder, &sources, "resident spectral SCF outputs")?
            .wait_decode(|slices| {
                let occupations = [
                    pod_vec_from_bytes::<f32>(slices[0], n, "resident spectral alpha occupation")?,
                    pod_vec_from_bytes::<f32>(slices[1], n, "resident spectral beta occupation")?,
                ];
                let mut eigenvalues = Vec::with_capacity(nspin);
                let mut coefficients = Vec::with_capacity(nspin);
                let mut densities = Vec::with_capacity(nspin);
                let mut weighted_densities = Vec::with_capacity(nspin);
                for spin in 0..nspin {
                    let offset = 2 + 4 * spin;
                    eigenvalues.push(pod_vec_from_bytes::<f32>(
                        slices[offset],
                        n,
                        "resident spectral eigenvalues",
                    )?);
                    coefficients.push(pod_vec_from_bytes::<f32>(
                        slices[offset + 1],
                        square,
                        "resident spectral coefficients",
                    )?);
                    densities.push(pod_vec_from_bytes::<f32>(
                        slices[offset + 2],
                        square,
                        "resident spectral density",
                    )?);
                    weighted_densities.push(pod_vec_from_bytes::<f32>(
                        slices[offset + 3],
                        square,
                        "resident spectral weighted density",
                    )?);
                }
                Ok(ScfSpectralOutputF32 {
                    occupations,
                    eigenvalues,
                    coefficients,
                    densities,
                    weighted_densities,
                    mulliken: None,
                })
            })
    }

    /// Execute generalized diagonalization, zero-temperature Aufbau occupation,
    /// density construction, and energy-weighted density construction as one
    /// WebGPU submission.  The only readback contains final SCF observables.
    pub(crate) fn generalized_scf_spectral_step_f32(
        &self,
        fock_channels: &[&[f32]],
        orthogonalizer: &[f32],
        electron_counts: [f32; 2],
        nspin: usize,
        n: usize,
        max_sweeps: usize,
        tolerance: f32,
        mulliken_input: Option<GxtbMullikenInputF32<'_>>,
    ) -> Result<ScfSpectralOutputF32> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU spectral SCF shape overflows usize".to_string())
        })?;
        if !(1..=2).contains(&nspin)
            || fock_channels.len() != nspin
            || n == 0
            || n > MAX_JACOBI_N
            || orthogonalizer.len() != square
            || max_sweeps == 0
            || !tolerance.is_finite()
            || tolerance <= 0.0
            || !orthogonalizer.iter().all(|value| value.is_finite())
            || !electron_counts
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0 && *value <= n as f32)
            || fock_channels.iter().any(|channel| {
                channel.len() != square || !channel.iter().all(|value| value.is_finite())
            })
        {
            return Err(Error::InvalidInput(
                "WebGPU spectral SCF requires one or two finite square Fock channels, finite X, valid electron counts, and n <= 256"
                    .to_string(),
            ));
        }
        let (rounds, pairs_per_round, pairs, mapping) = round_robin_schedule(n)?;
        let matrix_params = MatrixParamsGpu {
            n: to_u32(n, "spectral SCF dimension")?,
            m: to_u32(n, "spectral SCF orbital count")?,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let jacobi_params = JacobiParamsGpu {
            n: matrix_params.n,
            rounds: to_u32(rounds, "spectral Jacobi round count")?,
            pairs_per_round: to_u32(pairs_per_round, "spectral Jacobi pair count")?,
            max_sweeps: to_u32(max_sweeps, "spectral Jacobi sweep count")?,
            tolerance,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let occupation_params = OccupationParamsGpu {
            n: matrix_params.n,
            nspin: to_u32(nspin, "spectral SCF spin count")?,
            reserved0: 0,
            reserved1: 0,
            alpha_electrons: electron_counts[0],
            beta_electrons: electron_counts[1],
            reserved2: 0.0,
            reserved3: 0.0,
        };
        let matrix_params_buffer =
            self.create_uniform("spectral SCF matrix params", &matrix_params);
        let jacobi_params_buffer =
            self.create_uniform("spectral SCF Jacobi params", &jacobi_params);
        let occupation_params_buffer =
            self.create_uniform("spectral SCF occupation params", &occupation_params);
        let orthogonalizer_buffer =
            self.create_storage("spectral SCF orthogonalizer", orthogonalizer)?;
        let pairs_buffer = self.create_storage("spectral SCF Jacobi pairs", &pairs)?;
        let mapping_buffer = self.create_storage("spectral SCF Jacobi map", &mapping)?;
        let alpha_occupation = self.create_output::<f32>("spectral alpha occupation", n)?;
        let beta_occupation = self.create_output::<f32>("spectral beta occupation", n)?;
        let logical0_occupation = self.create_output::<f32>("spectral logical occupation 0", n)?;
        let logical1_occupation = self.create_output::<f32>("spectral logical occupation 1", n)?;

        struct ChannelBuffers {
            fock: wgpu::Buffer,
            temp: wgpu::Buffer,
            projected: wgpu::Buffer,
            scratch: wgpu::Buffer,
            vectors: wgpu::Buffer,
            sorted_vectors: wgpu::Buffer,
            eigenvalues: wgpu::Buffer,
            coefficients: wgpu::Buffer,
            density: wgpu::Buffer,
            weighted_density: wgpu::Buffer,
        }
        let mut channels = Vec::with_capacity(nspin);
        for (spin, fock) in fock_channels.iter().enumerate() {
            channels.push(ChannelBuffers {
                fock: self.create_storage(&format!("spectral Fock {spin}"), fock)?,
                temp: self.create_output::<f32>(&format!("spectral F X {spin}"), square)?,
                projected: self
                    .create_output::<f32>(&format!("spectral projected Fock {spin}"), square)?,
                scratch: self
                    .create_output::<f32>(&format!("spectral Jacobi scratch {spin}"), square)?,
                vectors: self
                    .create_output::<f32>(&format!("spectral Jacobi vectors {spin}"), square)?,
                sorted_vectors: self
                    .create_output::<f32>(&format!("spectral sorted vectors {spin}"), square)?,
                eigenvalues: self
                    .create_output::<f32>(&format!("spectral eigenvalues {spin}"), n)?,
                coefficients: self
                    .create_output::<f32>(&format!("spectral coefficients {spin}"), square)?,
                density: self.create_output::<f32>(&format!("spectral density {spin}"), square)?,
                weighted_density: self
                    .create_output::<f32>(&format!("spectral weighted density {spin}"), square)?,
            });
        }

        let mulliken_graph = mulliken_input
            .map(|input| self.prepare_gxtb_mulliken_graph(input, nspin, n))
            .transpose()?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spectral SCF graph"),
            });
        self.encode_dispatch(
            &mut encoder,
            find_kernel("aufbau_occupation_main")?,
            &[
                (0, &occupation_params_buffer),
                (1, &alpha_occupation),
                (2, &beta_occupation),
                (3, &logical0_occupation),
                (4, &logical1_occupation),
            ],
            [div_ceil(matrix_params.n, 64), 1, 1],
        );
        for (spin, channel) in channels.iter().enumerate() {
            self.encode_dispatch(
                &mut encoder,
                find_kernel("square_matmul_main")?,
                &[
                    (0, &matrix_params_buffer),
                    (1, &channel.fock),
                    (2, &orthogonalizer_buffer),
                    (7, &channel.temp),
                ],
                [
                    div_ceil(matrix_params.n, 8),
                    div_ceil(matrix_params.n, 8),
                    1,
                ],
            );
            self.encode_dispatch(
                &mut encoder,
                find_kernel("transpose_left_matmul_main")?,
                &[
                    (0, &matrix_params_buffer),
                    (1, &orthogonalizer_buffer),
                    (2, &channel.temp),
                    (7, &channel.projected),
                ],
                [
                    div_ceil(matrix_params.n, 8),
                    div_ceil(matrix_params.n, 8),
                    1,
                ],
            );
            self.encode_dispatch(
                &mut encoder,
                find_kernel("jacobi_eigensolve_main")?,
                &[
                    (0, &jacobi_params_buffer),
                    (1, &channel.projected),
                    (2, &channel.scratch),
                    (3, &channel.vectors),
                    (4, &channel.sorted_vectors),
                    (5, &channel.eigenvalues),
                    (6, &pairs_buffer),
                    (7, &mapping_buffer),
                ],
                [1, 1, 1],
            );
            self.encode_dispatch(
                &mut encoder,
                find_kernel("square_matmul_main")?,
                &[
                    (0, &matrix_params_buffer),
                    (1, &orthogonalizer_buffer),
                    (2, &channel.sorted_vectors),
                    (7, &channel.coefficients),
                ],
                [
                    div_ceil(matrix_params.n, 8),
                    div_ceil(matrix_params.n, 8),
                    1,
                ],
            );
            let occupation = if spin == 0 {
                &logical0_occupation
            } else {
                &logical1_occupation
            };
            self.encode_dispatch(
                &mut encoder,
                find_kernel("density_main")?,
                &[
                    (0, &matrix_params_buffer),
                    (1, &channel.coefficients),
                    (4, occupation),
                    (10, &channel.density),
                ],
                [
                    div_ceil(matrix_params.n, 8),
                    div_ceil(matrix_params.n, 8),
                    1,
                ],
            );
            self.encode_dispatch(
                &mut encoder,
                find_kernel("energy_weighted_density_main")?,
                &[
                    (0, &matrix_params_buffer),
                    (1, &channel.coefficients),
                    (2, &channel.eigenvalues),
                    (4, occupation),
                    (10, &channel.weighted_density),
                ],
                [
                    div_ceil(matrix_params.n, 8),
                    div_ceil(matrix_params.n, 8),
                    1,
                ],
            );
        }
        if let Some(graph) = &mulliken_graph {
            let density1 = if nspin == 2 {
                &channels[1].density
            } else {
                &channels[0].density
            };
            self.encode_gxtb_mulliken_graph(&mut encoder, graph, &channels[0].density, density1)?;
        }
        self.submit(encoder.finish());

        let mut sources =
            Vec::with_capacity(2 + 4 * nspin + 2 * usize::from(mulliken_graph.is_some()));
        sources.push((&alpha_occupation, n * size_of::<f32>()));
        sources.push((&beta_occupation, n * size_of::<f32>()));
        for channel in &channels {
            sources.push((&channel.eigenvalues, n * size_of::<f32>()));
            sources.push((&channel.coefficients, square * size_of::<f32>()));
            sources.push((&channel.density, square * size_of::<f32>()));
            sources.push((&channel.weighted_density, square * size_of::<f32>()));
        }
        if let Some(graph) = &mulliken_graph {
            sources.push((
                &graph.shell_output,
                graph.shell_count * size_of::<[f32; 4]>(),
            ));
            sources.push((
                &graph.atom_output,
                graph.atom_count * size_of::<super::gxtb_mulliken::AtomMullikenStateGpu>(),
            ));
        }
        self.readback_many(&sources, "spectral SCF outputs", |slices| {
            let occupations = [
                pod_vec_from_bytes::<f32>(slices[0], n, "spectral alpha occupation")?,
                pod_vec_from_bytes::<f32>(slices[1], n, "spectral beta occupation")?,
            ];
            let mut eigenvalues = Vec::with_capacity(nspin);
            let mut coefficients = Vec::with_capacity(nspin);
            let mut densities = Vec::with_capacity(nspin);
            let mut weighted_densities = Vec::with_capacity(nspin);
            for spin in 0..nspin {
                let offset = 2 + 4 * spin;
                eigenvalues.push(pod_vec_from_bytes::<f32>(
                    slices[offset],
                    n,
                    "spectral eigenvalues",
                )?);
                coefficients.push(pod_vec_from_bytes::<f32>(
                    slices[offset + 1],
                    square,
                    "spectral coefficients",
                )?);
                densities.push(pod_vec_from_bytes::<f32>(
                    slices[offset + 2],
                    square,
                    "spectral density",
                )?);
                weighted_densities.push(pod_vec_from_bytes::<f32>(
                    slices[offset + 3],
                    square,
                    "spectral weighted density",
                )?);
            }
            let mulliken = if let Some(graph) = &mulliken_graph {
                let offset = 2 + 4 * nspin;
                Some(super::gxtb_mulliken::decode_mulliken_state(
                    slices[offset],
                    slices[offset + 1],
                    graph.shell_count,
                    graph.atom_count,
                )?)
            } else {
                None
            };
            Ok(ScfSpectralOutputF32 {
                eigenvalues,
                coefficients,
                occupations,
                densities,
                weighted_densities,
                mulliken,
            })
        })
    }
}

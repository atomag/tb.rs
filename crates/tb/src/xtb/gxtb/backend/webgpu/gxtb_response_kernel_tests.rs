use super::*;
use ndarray::Array2;

fn ds_value(pair: [f32; 2]) -> f64 {
    f64::from(pair[0]) + f64::from(pair[1])
}
fn mutable_input<T: Pod>(
    context: &WebGpuContext,
    label: &'static str,
    values: &[T],
) -> wgpu::Buffer {
    let buffer = context.create_output::<T>(label, values.len()).unwrap();
    context.write_buffer(&buffer, 0, bytemuck::cast_slice(values));
    buffer
}
fn read_result(
    context: &WebGpuContext,
    encoder: wgpu::CommandEncoder,
    buffer: &wgpu::Buffer,
    count: usize,
    status: &wgpu::Buffer,
) -> (Vec<[f32; 2]>, u32) {
    context
        .begin_readback_many(
            encoder,
            &[(buffer, count * 8), (status, 4)],
            "response kernel test",
        )
        .unwrap()
        .wait_decode(|slices| {
            Ok((
                pod_slice_from_bytes::<[f32; 2]>(slices[0], count, "response kernel output")?
                    .to_vec(),
                pod_slice_from_bytes::<u32>(slices[1], 1, "response kernel status")?[0],
            ))
        })
        .unwrap()
}
fn encoder(context: &WebGpuContext) -> wgpu::CommandEncoder {
    context
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

#[test]
fn resident_response_sources_preserve_layout_low_words_and_reset_status() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let layout = Sources::new(67, 65, 17, 17).unwrap();
    let square = layout.nao * layout.nao;
    let density = (0..square)
        .map(|i| (i as f32 * 0.31).sin() * 0.1)
        .collect::<Vec<_>>();
    let mut weighted = density.iter().map(|v| -1.3 * v).collect::<Vec<_>>();
    let mut adjoint = density
        .iter()
        .map(|v| [0.3 * v, 2.0_f32.powi(-32)])
        .collect::<Vec<_>>();
    weighted[0] = 16_777_216.0;
    adjoint[0] = [-16_777_216.0, 0.125];
    let owners = (0..layout.nsh)
        .map(|i| ((i * 7) % layout.nat) as u32)
        .collect::<Vec<_>>();
    let shell = (0..layout.nsh)
        .map(|i| [(i as f32 * 0.19).sin(), 91.0, 92.0, 93.0])
        .collect::<Vec<_>>();
    let shell_potential = (0..layout.nsh)
        .map(|i| [0.37 * (i + 1) as f32, -91.0, -92.0, -93.0])
        .collect::<Vec<_>>();
    let exchange = (0..layout.nsh)
        .map(|i| 1.0e-7 * (i + 1) as f32)
        .collect::<Vec<_>>();
    let atom = (0..layout.nat)
        .map(|a| {
            std::array::from_fn::<_, 7, _>(|record| {
                std::array::from_fn::<_, 4, _>(|c| (a * 28 + record * 4 + c) as f32 * 0.003 - 0.51)
            })
        })
        .collect::<Vec<_>>();
    let potential = (0..layout.nat)
        .map(|a| {
            std::array::from_fn::<_, 6, _>(|record| {
                std::array::from_fn::<_, 4, _>(|c| (a * 24 + record * 4 + c) as f32 * 0.009 + 0.11)
            })
        })
        .collect::<Vec<_>>();
    let repulsion = (0..layout.nat)
        .map(|a| [1.1 + a as f32 * 0.7, 0.13, -0.031, 0.0])
        .collect::<Vec<_>>();
    let d4 = vec![[1.17, 0.41, -0.83, 0.09]; layout.nat];
    let switch_values = [1.9_f32, 0.23, 0.17, 0.91];
    let p = mutable_input(&context, "pack test P", &density);
    let w = context.create_storage("pack test W", &weighted).unwrap();
    let a = context.create_storage("pack test A", &adjoint).unwrap();
    let q = mutable_input(&context, "pack test shell", &shell);
    let atom_buffer = context.create_storage("pack test atom", &atom).unwrap();
    let vp = context
        .create_storage("pack test shell potential", &shell_potential)
        .unwrap();
    let ap = context
        .create_storage("pack test atom potential", &potential)
        .unwrap();
    let ex = context
        .create_storage("pack test scalar handoff", &exchange)
        .unwrap();
    let inputs = || ResidentSourceInputs {
        density: &p,
        weighted_density: &w,
        overlap_adjoint: &a,
        shell_state: &q,
        atom_state: &atom_buffer,
        shell_potential: &vp,
        atom_potential: &ap,
        exchange_scalar: &ex,
    };
    let graph = ResidentSources::new(
        &context,
        layout,
        &owners,
        &repulsion,
        &d4,
        switch_values,
        inputs(),
    )
    .unwrap();
    let run = || {
        let mut enc = encoder(&context);
        graph.encode(&context, &mut enc);
        read_result(&context, enc, &graph.output, layout.len, &graph.status)
    };
    let (first, status) = run();
    assert_eq!(status, 0);
    assert!(first.iter().flatten().all(|v| v.is_finite()));
    assert_eq!(first[0], [1.0, 0.0]);
    assert_eq!(ds_value(first[layout.weighted_density]), 0.125);
    let check = |slot: usize, expected: f64, tolerance: f64| {
        let actual = ds_value(first[slot]);
        assert!(
            (actual - expected).abs() <= tolerance,
            "slot={slot} actual={actual:e} expected={expected:e}"
        );
    };
    for i in 0..square {
        check(layout.density + i, density[i] as f64, 0.0);
        check(
            layout.weighted_density + i,
            weighted[i] as f64 + ds_value(adjoint[i]),
            2.0e-14,
        );
    }
    for i in 0..layout.nsh {
        let q = shell[i][0] as f64;
        let qa = atom[owners[i] as usize][0][0] as f64;
        let v = switch_values.map(f64::from);
        let sw =
            1.0 + v[2] * v[3] * (libm::erf((qa - v[1]) * v[0]) + libm::erf((qa + v[1]) * v[0]));
        check(layout.shell_charge + i, q, 0.0);
        check(layout.squared_shell_charge + i, q * q, 2.0e-14);
        check(layout.switched_shell_charge + i, q * sw, 3.0e-7);
        check(
            layout.scalar_potential + i,
            shell_potential[i][0] as f64 + exchange[i] as f64,
            2.0e-13,
        );
    }
    for i in 0..layout.nat {
        let qa = atom[i][0][0] as f64;
        check(layout.atom_charge + i, qa, 0.0);
        for c in 0..3 {
            check(layout.dipole + 3 * i + c, atom[i][1][c] as f64, 0.0);
            check(
                layout.dipole_potential + 3 * i + c,
                potential[i][0][c] as f64,
                0.0,
            );
        }
        for c in 0..6 {
            check(
                layout.quadrupole + 6 * i + c,
                atom[i][3 + c / 4][c % 4] as f64,
                0.0,
            );
            check(
                layout.quadrupole_potential + 6 * i + c,
                potential[i][2 + c / 4][c % 4] as f64,
                0.0,
            );
        }
        let r = repulsion[i].map(f64::from);
        check(
            layout.repulsion_scale + i,
            r[0] * (1.0 - r[1] * qa + r[2] * qa * qa),
            3.0e-12,
        );
        let d = d4[i].map(f64::from);
        check(
            layout.d4_weight + i,
            d[0] + d[1] * (d[2] * qa + d[3]).tanh(),
            3.0e-7,
        );
        check(layout.repulsion_cn_scale + i, 0.0, 0.0);
        check(layout.d4_cn_weight + i, 0.0, 0.0);
    }
    context.write_buffer(
        &graph.output,
        0,
        bytemuck::cast_slice(&vec![[f32::NAN; 2]; layout.len]),
    );
    let before = context.telemetry.snapshot();
    assert_eq!(run(), (first.clone(), 0));
    let io = context.telemetry.snapshot().delta_since(before);
    assert_eq!(io.buffer_allocations, 0);
    assert_eq!(io.pipeline_compilations, 0);
    assert_eq!(io.upload_bytes, 0);
    assert_eq!(io.readback_bytes, (8 * layout.len + 4) as u64);
    context.write_buffer(&p, ((square - 1) * 4) as u64, bytemuck::bytes_of(&f32::NAN));
    assert_ne!(run().1 & 1, 0);
    context.write_buffer(
        &p,
        ((square - 1) * 4) as u64,
        bytemuck::bytes_of(&density[square - 1]),
    );
    context.write_buffer(&q, 0, bytemuck::bytes_of(&f32::INFINITY));
    assert_ne!(run().1 & 2, 0);
    context.write_buffer(&q, 0, bytemuck::bytes_of(&shell[0][0]));
    assert_eq!(run(), (first, 0));
    let mut invalid = owners.clone();
    invalid[0] = layout.nat as u32;
    assert!(ResidentSources::new(
        &context,
        layout,
        &invalid,
        &repulsion,
        &d4,
        switch_values,
        inputs()
    )
    .is_err());
    let mut invalid = layout;
    invalid.weighted_density = invalid.density;
    assert!(ResidentSources::new(
        &context,
        invalid,
        &owners,
        &repulsion,
        &d4,
        switch_values,
        inputs()
    )
    .is_err());
    eprintln!(
        "RESPONSE_SOURCE_KERNEL nao={} nsh={} nat={} storage_bytes={} warm_io={io:?}",
        layout.nao, layout.nsh, layout.nat, graph.storage_bytes
    );
}

/// Independent f64 evaluation of the CPU derivative destination algebra.
fn exchange_reference(
    n: usize,
    p: &[f32],
    s: &[f32],
    scales: &[f32],
    lambda: &[f32],
) -> Vec<f64> {
    let p = Array2::from_shape_vec((n, n), p.iter().map(|&v| v as f64).collect()).unwrap();
    let s = Array2::from_shape_vec((n, n), s.iter().map(|&v| v as f64).collect()).unwrap();
    let ps = p.dot(&s);
    let d = Array2::from_shape_fn((n, n), |(r, c)| {
        let sp_scale = scales[r * n + c] as f64;
        let ps_scale = 0.5 * lambda[r * n + c] as f64;
        p[[r, c]] * (sp_scale + ps_scale)
    });
    let c = Array2::from_shape_fn((n, n), |(r, c)| {
        let sp_scale = scales[r * n + c] as f64;
        let ps_scale = 0.5 * lambda[r * n + c] as f64;
        sp_scale * ps[[c, r]] + ps_scale * ps[[r, c]]
    });
    let a = c + s.dot(&d);
    let mut b = p.dot(&a);
    for col in 0..n {
        let lp = (0..n)
            .map(|k| lambda[col * n + k] as f64 * p[[k, k]])
            .sum::<f64>();
        let lps = (0..n)
            .map(|k| lambda[col * n + k] as f64 * ps[[k, k]])
            .sum::<f64>();
        for row in 0..n {
            b[[row, col]] += 0.5 * (p[[row, col]] * lps + ps[[row, col]] * lp);
        }
    }
    (0..n * n)
        .map(|i| 0.125 * (b[[i / n, i % n]] + b[[i % n, i / n]]))
        .collect()
}

#[test]
fn resident_response_exchange_matches_f64_with_tails_and_reused_planes() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for n in [1_usize, 7, 9, 17, 65] {
        let square = n * n;
        let symmetric = |i: usize, phase: usize| {
            let (r, c) = ((i / n).min(i % n), (i / n).max(i % n));
            (((r * 7 + c * 19 + phase * 13) % 47) as f32 - 23.0) / 1024.0
        };
        let mut p = (0..square)
            .map(|i| symmetric(i, 0) + if i / n == i % n { 1.0 } else { 0.0 })
            .collect::<Vec<_>>();
        let s = (0..square)
            .map(|i| symmetric(i, 1) + if i / n == i % n { 1.0 } else { 0.0 })
            .collect::<Vec<_>>();
        let ao_shell = (0..n as u32).map(|i| if n > 9 { i.div_ceil(3) } else { i }).collect::<Vec<_>>();
        let nsh = *ao_shell.last().unwrap() as usize + 1;
        let shell_pairs = (0..nsh*nsh)
            .map(|i| {
                let (a, b) = (i / nsh, i % nsh);
                let lambda = if a / 6 == b / 6 {
                    0.071 + symmetric(a.min(b)*n + a.max(b), 2)
                } else { 0.0 };
                [if a / 3 == b / 3 { -0.053 } else { 0.0 }, lambda]
            })
            .collect::<Vec<_>>();
        let pair = |i: usize| shell_pairs[ao_shell[i / n] as usize * nsh + ao_shell[i % n] as usize];
        let lambda = (0..square).map(|i| pair(i)[1]).collect::<Vec<_>>();
        let scales = (0..square).map(|i| pair(i)[0]).collect::<Vec<_>>();
        let pb = mutable_input(&context, "exchange test P", &p);
        let sb = context.create_storage("exchange test S", &s).unwrap();
        let cb = context
            .create_storage("exchange test scales", &shell_pairs)
            .unwrap();
        let shells = context.create_storage("test AO shells", &ao_shell).unwrap();
        let graph = ResidentExchangeResponse::new(&context, n, &pb, &sb, &cb, nsh, &shells, 1.0).unwrap();
        assert_eq!(
            graph.storage_bytes,
            (7 * square * 8 + n * 16 + 16 + 4) as u64
        );
        let run = || {
            let mut enc = encoder(&context);
            graph.encode(&context, &mut enc);
            read_result(&context, enc, &graph.adjoint, square, &graph.status)
        };
        for phase in 0..3 {
            if phase != 0 {
                for (i, value) in p.iter_mut().enumerate() {
                    *value += symmetric(i, phase) * 0.1;
                }
                context.write_buffer(&pb, 0, bytemuck::cast_slice(&p));
            }
            let reference = exchange_reference(n, &p, &s, &scales, &lambda);
            let (actual, status) = run();
            assert_eq!(status, 0);
            let maximum = actual
                .iter()
                .zip(&reference)
                .map(|(&a, &b)| (ds_value(a) - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(reference.iter().any(|v| v.abs() > 1.0e-5));
            assert!(
                maximum < 3.0e-11,
                "n={n} phase={phase} adjoint_error={maximum:e}"
            );
            for i in 0..square {
                assert_eq!(actual[i], actual[(i % n) * n + i / n]);
            }
            // Differentiate the independent scalar exchange with respect to
            // Gamma. This tests sign, spin factor, orientation, and scratch reuse.
            let pm=Array2::from_shape_vec((n,n),p.iter().map(|&v|v as f64).collect()).unwrap();
            let sm=Array2::from_shape_vec((n,n),s.iter().map(|&v|v as f64).collect()).unwrap();
            let ps=pm.dot(&sm);let sps=sm.dot(&ps);
            let expected=Array2::from_shape_fn((n,n),|(i,j)|-0.125*(pm[[i,j]]*sps[[i,j]]+ps[[i,j]]*ps[[j,i]]));
            let (gamma, status)=read_result(&context,encoder(&context),&graph.gamma_adjoint,square,&graph.status);
            assert_eq!(status,0);
            let error=gamma.iter().zip(expected.iter()).map(|(&a,&b)|(ds_value(a)-b).abs()).fold(0.0_f64,f64::max);
            assert!(expected.iter().any(|v|v.abs()>1e-3));
            assert!(error<3e-11,"n={n} phase={phase} gamma_adjoint_error={error:e}");
            let before = context.telemetry.snapshot();
            assert_eq!(run(), (actual, 0));
            let io = context.telemetry.snapshot().delta_since(before);
            assert_eq!(io.buffer_allocations, 0);
            assert_eq!(io.pipeline_compilations, 0);
            assert_eq!(io.upload_bytes, 0);
            eprintln!(
                "RESPONSE_EXCHANGE_KERNEL n={n} phase={phase} error={maximum:e} storage_bytes={}",
                graph.storage_bytes
            );
        }
        context.write_buffer(&pb, 0, bytemuck::bytes_of(&f32::NAN));
        assert_ne!(run().1 & 4, 0);
        context.write_buffer(&pb, 0, bytemuck::bytes_of(&p[0]));
        assert_eq!(run().1, 0);
        assert!(ResidentExchangeResponse::new(&context, 0, &pb, &sb, &cb, nsh, &shells, 1.0).is_err());
        assert!(ResidentExchangeResponse::new(&context, n, &pb, &sb, &cb, nsh, &shells, f32::NAN).is_err());
        assert!(ResidentExchangeResponse::new(&context, n + 1, &pb, &sb, &cb, nsh, &shells, 1.0).is_err());
    }
}

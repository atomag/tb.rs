use super::*;

fn compare_with_f64(n: usize) {
    let context = WebGpuContext::request_blocking().expect("native GPU required");
    let params = context.create_uniform(
        "metric oracle params",
        &MatrixParamsGpu {
            n: n as u32,
            m: n as u32,
            inner: n as u32,
            cols: n as u32,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        },
    );
    let c: Vec<f32> = (0..n * n)
        .map(|i| ((i * 17 + 11) % 37) as f32 / 19.0 - 0.9)
        .collect();
    let a: Vec<f32> = (0..n * n)
        .map(|i| ((i * 13 + 5) % 31) as f32 / 17.0 - 0.8)
        .collect();
    let e: Vec<f32> = (0..n * n)
        .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.0001)
        .collect();
    let pairs: Vec<[f32; 2]> = a
        .iter()
        .enumerate()
        .map(|(i, &x)| [x, ((i % 7) as f32 - 3.0) * 2.0_f32.powi(-28)])
        .collect();
    let cb = context.create_storage("metric oracle C", &c).unwrap();
    let ab = context.create_storage("metric oracle A", &a).unwrap();
    let eb = context.create_storage("metric oracle error", &e).unwrap();
    let pb = context
        .create_storage("metric oracle pairs", &pairs)
        .unwrap();
    let groups = [n.div_ceil(16) as u32, n.div_ceil(16) as u32, 1];

    for (kind, name) in [
        "spectral_metric_product_main",
        "spectral_metric_error_main",
        "spectral_rayleigh_main",
        "spectral_metric_correct_main",
    ]
    .into_iter()
    .enumerate()
    {
        let words = n * n * if kind == 0 { 2 } else { 1 };
        let output = context
            .create_output::<f32>("metric oracle output", words)
            .unwrap();
        let bindings = match kind {
            0 => vec![(0, &params), (1, &cb), (2, &ab), (3, &output)],
            1 => vec![(0, &params), (1, &cb), (3, &pb), (4, &output)],
            2 => vec![(0, &params), (1, &cb), (3, &pb), (5, &output)],
            _ => vec![(0, &params), (1, &cb), (4, &eb), (5, &output)],
        };
        context.write_buffer(&output, 0, bytemuck::cast_slice(&vec![f32::NAN; words]));
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        context.encode_dispatch(&mut encoder, find_kernel(name).unwrap(), &bindings, groups);
        let values = context
            .begin_readback_many(encoder, &[(&output, words * 4)], "metric f64 oracle")
            .unwrap()
            .wait_decode(|s| pod_vec_from_bytes::<f32>(s[0], words, "metric output"))
            .unwrap();
        assert!(
            values.iter().all(|x| x.is_finite()),
            "unwritten/nonfinite n={n} {name}"
        );

        for index in 0..n * n {
            let row = index / n;
            let col = index % n;
            let sum: f64 = (0..n)
                .map(|k| match kind {
                    0 => f64::from(a[row * n + k]) * f64::from(c[k * n + col]),
                    1 | 2 => {
                        f64::from(c[k * n + row])
                            * (f64::from(pairs[k * n + col][0]) + f64::from(pairs[k * n + col][1]))
                    }
                    _ => f64::from(c[row * n + k]) * f64::from(e[k * n + col]),
                })
                .sum();
            let expected = match kind {
                1 => sum - if row == col { 1.0 } else { 0.0 },
                3 => f64::from(c[index]) - 0.5 * sum,
                _ => sum,
            };
            let value = if kind == 0 {
                f64::from(values[2 * index]) + f64::from(values[2 * index + 1])
            } else {
                f64::from(values[index])
            };
            let tolerance = if kind == 0 { 2e-10 } else { 2e-7 };
            assert!(
                (value - expected).abs() <= tolerance * (1.0 + expected.abs()),
                "f64 oracle n={n} {name} {index}: {value} != {expected}"
            );
        }
    }
}

#[test]
fn register_blocked_metric_kernels_match_f64_oracle() {
    for n in [1, 7, 16, 17, 33, 65] {
        compare_with_f64(n);
    }
}

use super::*;

#[test]
fn wgxtb_gpu_batched_upload() {
    let context = WebGpuContext::request_blocking().expect("hardware WebGPU required");
    for bad in [f64::NAN, f64::INFINITY, 1e40] {
        let mut values = vec![0.0; 8193];
        values[8192] = bad;
        assert!(upload_ds(&context, "invalid staged input", &values).is_err());
    }
    let boundary = UPLOAD_BATCH_BYTES / size_of::<Ds>();
    let values: Vec<_> = (0..boundary + 3).map(|i| (i % 127) as f64 / 137.0 + 1e-9).collect();
    let buffer = upload_ds(&context, "multiple upload batches", &values).unwrap();
    let indices = [boundary-1, boundary, boundary+1, boundary+2];
    let selected = context.create_output::<Ds>("upload boundary values", indices.len()).unwrap();
    let mut encoder = context.device.create_command_encoder(&Default::default());
    let shape = context.create_uniform("upload boundary shape", &[1u32, 1, 4, (boundary-1) as u32, 1, 0, 0, 0]);
    encoder.dispatch(&context, find_kernel("wgxtb_ccsd_unpack_main").unwrap(),
        &[(0, &shape), (1, &buffer), (2, &selected)], [1,1,1]);
    let actual = context.begin_readback_many(encoder, &[(&selected, indices.len()*8)], "upload boundary test")
        .unwrap().finish(|s| unpack(s[0], indices.len())).unwrap();
    for (&actual, &i) in actual.iter().zip(&indices) {
        assert!((actual-values[i]).abs() < 3e-15);
    }
}

#[test]
#[cfg(feature = "precompiled-shaders")]
fn wgxtb_gpu_module_keys() {
    let gpu = WgxtbGpu::new(1, 1, &[1.0; 4], &[1.0]).expect("hardware WebGPU required");
    let a = find_kernel("wgxtb_ccsd_unpack_main").unwrap();
    let b = find_kernel("wgxtb_ccsd_pack_main").unwrap();
    assert_eq!(a.source_name, b.source_name);
    for kernel in [a, b, b, a] {
        let _ = gpu.context.pipeline(kernel);
    }
    let modules = gpu.context.modules.lock().unwrap();
    assert!(modules.contains_key(&(a.source_name, a.entry_point)));
    assert!(modules.contains_key(&(b.source_name, b.entry_point)));
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < 2e-10 * (1.0 + b.abs()),
            "index {i}: {a} != {b}"
        );
    }
}

#[test]
fn wgxtb_gpu_grid_contractions() {
    for ng in [17, 128, 129, 257] {
        check_contractions(ng, 9, 3);
    }
    for occ in [1, 2, 4, 5, 10] {
        for ng in [17, 129] {
            check_contractions(ng, 18, occ);
        }
    }
}

fn check_contractions(ng: usize, n: usize, occ: usize) {
    let np = n * (n + 1) / 2;
    let vg: Vec<_> = (0..4 * ng * n)
        .map(|i| ((i * 13 % 37) as f64 - 18.0) / 41.0 + 1e-9)
        .collect();
    let kernel: Vec<_> = (0..np * (np + 1) / 2)
        .map(|i| ((i * 7 % 29) as f64 - 14.0) / 31.0)
        .collect();
    let c: Vec<_> = (0..n * occ)
        .map(|i| ((i * 5 % 17) as f64 - 8.0) / 19.0 + 1e-9)
        .collect();
    let p: Vec<_> = (0..np).map(|i| (i as f64 - 20.0) / 23.0).collect();
    let factors: Vec<_> = (0..ng * 5).map(|i| (i as f64 - 42.0) / 101.0).collect();
    let gpu = WgxtbGpu::new(n, ng, &vg, &kernel).expect("hardware WebGPU required");
    eprintln!("wgxtb adapter: {}", gpu.adapter_name());
    let first = gpu.begin(&c, occ, &p).unwrap();
    let expected_g: Vec<f64> = (0..np)
        .map(|row| {
            (0..np)
                .map(|col| {
                    let hi = row.max(col);
                    let lo = row.min(col);
                    kernel[hi * (hi + 1) / 2 + lo] * p[col]
                })
                .sum()
        })
        .collect();
    close(&first.packed_fock, &expected_g);
    let mut mo = vec![0.0; 4 * ng * occ];
    for row in 0..4 * ng {
        for i in 0..occ {
            mo[row * occ + i] = (0..n).map(|mu| vg[row * n + mu] * c[i * n + mu]).sum();
        }
    }
    let mut moments = vec![0.0; 6 * ng];
    for g in 0..ng {
        for i in 0..occ {
            let b = 4 * g * occ + i;
            let (psi, dx, dy, dz) = (mo[b], mo[b + occ], mo[b + 2 * occ], mo[b + 3 * occ]);
            moments[6 * g] += 2.0 * psi * psi;
            moments[6 * g + 1] += 4.0 * psi * dx;
            moments[6 * g + 2] += 4.0 * psi * dy;
            moments[6 * g + 3] += 4.0 * psi * dz;
            moments[6 * g + 5] += dx * dx + dy * dy + dz * dz;
        }
        moments[6 * g + 4] = moments[6 * g + 1..6 * g + 4].iter().map(|v| v * v).sum();
    }
    close(&first.moments, &moments);
    let mut expected = vec![0.0; n * occ];
    for g in 0..ng {
        let f = &factors[5 * g..5 * g + 5];
        for i in 0..occ {
            let b = 4 * g * occ + i;
            let (psi, dx, dy, dz) = (mo[b], mo[b + occ], mo[b + 2 * occ], mo[b + 3 * occ]);
            let weighted = [
                f[0] * psi + f[1] * dx + f[2] * dy + f[3] * dz,
                f[1] * psi + f[4] * dx,
                f[2] * psi + f[4] * dy,
                f[3] * psi + f[4] * dz,
            ];
            for mu in 0..n {
                for d in 0..4 {
                    expected[i * n + mu] += weighted[d] * vg[(4 * g + d) * n + mu];
                }
            }
        }
    }
    // A second forward call must leave the first call's resident orbital matrix intact.
    let zero = gpu.begin(&vec![0.0; c.len()], occ, &vec![0.0; np]).unwrap();
    close(&zero.moments, &vec![0.0; 6 * ng]);
    close(&zero.finish(&factors).unwrap(), &vec![0.0; n * occ]);
    close(&first.finish(&factors).unwrap(), &expected);
    close(
        &gpu.begin(&c, occ, &p).unwrap().finish(&factors).unwrap(),
        &expected,
    );
    assert!(gpu.begin(&c, 0, &p).is_err());
    assert!(gpu.begin(&c[..c.len() - 1], occ, &p).is_err());
    assert!(gpu.begin(&vec![f64::NAN; c.len()], occ, &p).is_err());
    assert!(gpu
        .begin(&c, occ, &p)
        .unwrap()
        .finish(&factors[..1])
        .is_err());
}

#[test]
fn wgxtb_gpu_upload_precision() {
    let gpu = WgxtbGpu::new(1, 1, &[1.0; 4], &[1.0]).expect("hardware WebGPU required");
    let one = upload_ds(&gpu.context, "upload test one", &[1.0]).unwrap();
    for len in [17, 8193] {
        let values: Vec<_> = (0..len).map(|i| (i as f64 - 37.0) / 103.0 + 1e-9).collect();
        let input = upload_ds(&gpu.context, "upload test input", &values).unwrap();
        let output = gpu.context.create_output::<Ds>("upload test output", len).unwrap();
        let mut encoder = gpu.context.device.create_command_encoder(&Default::default());
        gpu.encode(&mut encoder, "wgxtb_matmul_main", [1, len, 1, 0], &one, Some(&input), &output).unwrap();
        let actual = gpu.context.begin_readback_many(encoder, &[(&output, len * 8)], "upload test readback")
            .unwrap().finish(|s| unpack(s[0], len)).unwrap();
        close(&actual, &values);
        for invalid_value in [f64::NAN, f64::INFINITY, f64::MAX] {
            let mut invalid = values.clone();
            invalid[len-1] = invalid_value;
            assert!(upload_ds(&gpu.context, "invalid upload", &invalid).is_err());
        }
    }
}

#[test]
fn wgxtb_gpu_ds_abi() {
    let gpu = WgxtbGpu::new(1, 1, &[1.0; 4], &[1.0]).expect("hardware WebGPU required");
    let a = [1.000000001];
    let b = [1.000000003];
    let left = gpu
        .context
        .create_storage("test lhs", &pack(&a).unwrap())
        .unwrap();
    let right = gpu
        .context
        .create_storage("test rhs", &pack(&b).unwrap())
        .unwrap();
    let out = gpu.context.create_output::<Ds>("test output", 1).unwrap();
    let params = gpu
        .context
        .create_uniform("test legacy params", &[1u32, 0, 0, 0]);
    gpu.context.dispatch(
        find_kernel("gxtb_response_matmul_main").unwrap(),
        &[(0, &params), (1, &left), (2, &right), (3, &out)],
        [1, 1, 1],
    );
    let got = gpu
        .context
        .readback::<Ds>(&out, 1, "test legacy readback")
        .unwrap();
    close(
        &[f64::from(got[0][0]) + f64::from(got[0][1])],
        &[a[0] * b[0]],
    );
    assert!(
        (a[0] * b[0] - 1.0).abs() > 1e-9,
        "test must distinguish f32"
    );
    assert!(pack(&[f64::INFINITY]).is_err());
    assert!(pack(&[f64::MAX]).is_err());
    assert!(WgxtbGpu::new(0, 1, &[], &[]).is_err());
    assert!(WgxtbGpu::new(usize::MAX, 1, &[], &[]).is_err());
    assert!(WgxtbGpu::check_len(&gpu.context, usize::MAX, 2).is_err());
}

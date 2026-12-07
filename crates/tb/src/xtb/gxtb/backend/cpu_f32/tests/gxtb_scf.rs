use super::super::*;

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_complete_direct_kfock_graph_matches_cpu_reference() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping complete direct KFOCK graph test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let n = 5usize;
    let nspin = 1usize;
    let spin_scale = 0.5_f32;
    let shell_meta = [
        GxtbKfockShellMetaF32 {
            owner_local: [0, 0],
            ao_range: [0, 2],
            angular_pad: [0, 0],
            reserved: [0, 0],
        },
        GxtbKfockShellMetaF32 {
            owner_local: [0, 1],
            ao_range: [2, 1],
            angular_pad: [1, 0],
            reserved: [0, 0],
        },
        GxtbKfockShellMetaF32 {
            owner_local: [1, 0],
            ao_range: [3, 2],
            angular_pad: [0, 0],
            reserved: [0, 0],
        },
    ];
    let shell_count = shell_meta.len();
    let max_local = 2usize;
    let atom_count = 2usize;
    let mut density = vec![0.0_f32; n * n];
    let mut overlap = vec![0.0_f32; n * n];
    for row in 0..n {
        for col in 0..=row {
            let p = if row == col {
                0.62 - 0.04 * row as f32
            } else {
                0.015 * (((7 * row + 11 * col + 3) % 9) as f32 - 4.0)
            };
            let s = if row == col {
                1.0
            } else {
                0.012 * (((13 * row + 5 * col + 1) % 7) as f32 - 3.0)
            };
            density[row * n + col] = p;
            density[col * n + row] = p;
            overlap[row * n + col] = s;
            overlap[col * n + row] = s;
        }
    }
    let invariant_scale = (0..n * n)
        .map(|index| {
            let row = index / n;
            let col = index % n;
            0.18 + 0.013 * ((row + 2 * col) % 5) as f32
        })
        .collect::<Vec<_>>();
    let local_correction_scale_fields = (0..n * n)
        .map(|index| {
            let row = index / n;
            let col = index % n;
            [
                -0.21 + 0.009 * ((3 * row + col) % 7) as f32,
                0.04 + 0.006 * ((row + 5 * col) % 4) as f32,
            ]
        })
        .collect::<Vec<_>>();
    let ao_atom = [0usize, 0, 0, 1, 1];
    let onsite_lambda = (0..n * n)
        .map(|index| {
            let row = index / n;
            let col = index % n;
            if ao_atom[row] == ao_atom[col] {
                0.07 + 0.005 * ((row + col) % 5) as f32
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    let mut charge_derivative = vec![0.0_f32; max_local * max_local * shell_count];
    for target in 0..max_local {
        for source in 0..max_local {
            for differentiated in 0..shell_count {
                charge_derivative[(target * max_local + source) * shell_count + differentiated] =
                    0.003 * (1 + target + 2 * source + differentiated) as f32;
            }
        }
    }
    let mut rotational_derivative = vec![0.0_f32; max_local * shell_count];
    for target in 0..max_local {
        for differentiated in 0..shell_count {
            rotational_derivative[target * shell_count + differentiated] =
                -0.002 * (1 + 2 * target + differentiated) as f32;
        }
    }

    let matmul = |left: &[f32], right: &[f32]| {
        let mut result = vec![0.0_f32; n * n];
        for row in 0..n {
            for col in 0..n {
                result[row * n + col] =
                    (0..n).map(|k| left[row * n + k] * right[k * n + col]).sum();
            }
        }
        result
    };
    let ps = matmul(&density, &overlap);
    let mut ps_t = vec![0.0_f32; n * n];
    for row in 0..n {
        for col in 0..n {
            ps_t[row * n + col] = ps[col * n + row];
        }
    }
    let sps = matmul(&ps_t, &overlap);
    let mut product_source = vec![0.0_f32; n * n];
    let mut overlap_density_terms = vec![0.0_f32; n * n];
    let mut sandwiched_density_terms = vec![0.0_f32; n * n];
    for row in 0..n {
        for col in 0..n {
            let index = row * n + col;
            product_source[index] = invariant_scale[index] * density[index];
            overlap_density_terms[index] = local_correction_scale_fields[index][0]
                * ps[col * n + row]
                + local_correction_scale_fields[index][1] * ps[index];
            sandwiched_density_terms[index] = 0.5 * invariant_scale[index] * sps[index];
        }
    }
    let mut source_vectors = vec![[0.0_f32; 3]; n];
    for col in 0..n {
        source_vectors[col][0] = density[col * n + col];
        source_vectors[col][1] = ps[col * n + col];
        source_vectors[col][2] = (0..n)
            .map(|row| ps[row * n + col] * overlap[row * n + col])
            .sum();
    }
    let mut onsite_vectors = vec![[0.0_f32; 3]; n];
    for target in 0..n {
        for source in 0..n {
            let scale = onsite_lambda[target * n + source];
            for component in 0..3 {
                onsite_vectors[target][component] += scale * source_vectors[source][component];
            }
        }
    }
    let overlap_product_source = matmul(&overlap, &product_source);
    let mut source_accumulator = vec![0.0_f32; n * n];
    for row in 0..n {
        for col in 0..n {
            let index = row * n + col;
            source_accumulator[index] = overlap_density_terms[index]
                + 0.5 * overlap_product_source[index]
                + 0.25 * onsite_vectors[col][0] * overlap[index];
        }
    }
    let source_overlap = matmul(&source_accumulator, &overlap);
    let raw_value = |row: usize, col: usize| {
        let index = row * n + col;
        let mut value = sandwiched_density_terms[index]
            + source_overlap[index]
            + 0.5 * onsite_vectors[row][1] * overlap[index];
        if row == col {
            value += 0.25 * onsite_vectors[row][2];
        }
        value
    };
    let mut expected_fock = vec![0.0_f32; n * n];
    for row in 0..n {
        for col in 0..n {
            let index = row * n + col;
            expected_fock[index] = if row == col {
                -0.5 * spin_scale * raw_value(row, col)
            } else {
                -0.25 * spin_scale * (raw_value(row, col) + raw_value(col, row))
            };
        }
    }
    let mut expected_response = vec![0.0_f32; shell_count];
    for differentiated in 0..shell_count {
        let atom = shell_meta[differentiated].owner_local[0];
        for target_shell in 0..shell_count {
            let target = shell_meta[target_shell];
            if target.owner_local[0] != atom {
                continue;
            }
            let target_start = target.ao_range[0] as usize;
            let target_end = target_start + target.ao_range[1] as usize;
            for source_shell in 0..shell_count {
                let source = shell_meta[source_shell];
                if source.owner_local[0] != atom {
                    continue;
                }
                let source_start = source.ao_range[0] as usize;
                let source_end = source_start + source.ao_range[1] as usize;
                let mut sp_block_square = 0.0_f32;
                let mut density_half_sps = 0.0_f32;
                for mu in target_start..target_end {
                    for nu in source_start..source_end {
                        let sp_value = ps[nu * n + mu];
                        sp_block_square += sp_value * sp_value;
                        density_half_sps += density[mu * n + nu] * 0.5 * sps[mu * n + nu];
                    }
                }
                let trace = |matrix: &[f32], start: usize, end: usize| {
                    (start..end).map(|ao| matrix[ao * n + ao]).sum::<f32>()
                };
                let coefficient = -spin_scale * 0.125 * sp_block_square
                    - spin_scale
                        * 0.0625
                        * (trace(&density, target_start, target_end)
                            * trace(&sps, source_start, source_end)
                            + trace(&sps, target_start, target_end)
                                * trace(&density, source_start, source_end))
                    - spin_scale
                        * 0.125
                        * trace(&ps, target_start, target_end)
                        * trace(&ps, source_start, source_end)
                    - spin_scale * 0.25 * density_half_sps;
                let derivative_index = ((target.owner_local[1] as usize * max_local
                    + source.owner_local[1] as usize)
                    * shell_count)
                    + differentiated;
                expected_response[differentiated] +=
                    coefficient * charge_derivative[derivative_index];
            }
            let mut sp_same_shell_square = 0.0_f32;
            let mut density_half_sps_same_shell = 0.0_f32;
            for mu in target_start..target_end {
                for nu in target_start..target_end {
                    sp_same_shell_square += ps[nu * n + mu] * ps[mu * n + nu];
                    density_half_sps_same_shell += density[mu * n + nu] * 0.5 * sps[mu * n + nu];
                }
            }
            let rotational_coefficient =
                spin_scale * 0.5 * sp_same_shell_square + spin_scale * density_half_sps_same_shell;
            expected_response[differentiated] += rotational_coefficient
                * rotational_derivative
                    [target.owner_local[1] as usize * shell_count + differentiated];
        }
    }
    let expected_energy = 0.5
        * expected_fock
            .iter()
            .zip(&density)
            .map(|(fock, density)| fock * density)
            .sum::<f32>();

    context.reset_telemetry();
    let actual = context
        .gxtb_kfock_direct_f32(GxtbKfockDirectInputF32 {
            density: &density,
            overlap: &overlap,
            invariant_scale: &invariant_scale,
            local_correction_scale_fields: &local_correction_scale_fields,
            onsite_lambda: &onsite_lambda,
            shell_meta: &shell_meta,
            charge_derivative: &charge_derivative,
            rotational_derivative: &rotational_derivative,
            atom_count,
            max_local_shells: max_local,
            nspin,
            n,
        })
        .expect("complete direct WebGPU KFOCK graph");
    for (index, (&value, &expected)) in actual.fock.iter().zip(&expected_fock).enumerate() {
        assert!(
            (value - expected).abs() <= 3.0e-5,
            "complete direct KFOCK Fock {index}: {value:.9e} versus {expected:.9e}"
        );
    }
    for (shell, (&value, &expected)) in actual
        .scalar_response
        .iter()
        .zip(&expected_response)
        .enumerate()
    {
        assert!(
            (value - expected).abs() <= 3.0e-6,
            "complete direct KFOCK response {shell}: {value:.9e} versus {expected:.9e}"
        );
    }
    assert!((actual.energy - expected_energy).abs() <= 3.0e-6);
    let telemetry = context.telemetry_snapshot();
    assert_eq!(telemetry.submissions, 1);
    assert_eq!(telemetry.dispatches, 11);
    assert_eq!(telemetry.hard_waits, 1);
    assert_eq!(telemetry.readback_calls, 1);
}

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

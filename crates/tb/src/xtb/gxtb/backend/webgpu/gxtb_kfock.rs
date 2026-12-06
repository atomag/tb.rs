use super::*;

#[cfg(all(test, feature = "webgpu", not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn sparse_overlap_tiles_keep_distinct_row_and_column_support() {
        let n = 513;
        let mut overlap = vec![0.0; n * n];
        overlap[7 * n + 35] = 0.25;
        overlap[512 * n + 4] = -0.5;
        let packed = kfock_sparse_overlap_tiles(&overlap, n).unwrap();
        let tiles = n.div_ceil(16);
        let list = |offset: usize| {
            packed[packed[offset] as usize..packed[offset + 1] as usize].iter()
                .flat_map(|&run| (run & 0xfff)..(run >> 12)).collect::<Vec<_>>()
        };
        assert_eq!(list(4), vec![0]);
        assert_eq!(list(0), vec![32]);
        assert_eq!(list(2 * tiles), vec![2]);
        assert_eq!(list(2 * tiles + 64), vec![0]);
        assert_eq!(kfock_overlap_tile_count(&packed, n), 2);
        let counts = kfock_overlap_counts(&packed, n).unwrap();
        assert_eq!(counts[0] & 0xffff, 0x2000, "column zero contains only the tail");
        assert_eq!(counts[0] >> 16, 1, "row zero contains one complete tile");
        assert_eq!(counts[2] & 0xffff, 1);
        assert_eq!(counts[32] & 0xffff, 0);
        assert_eq!(counts[32] >> 16, 1);
        let dense = kfock_sparse_overlap_tiles(&vec![1.0; n * n], n).unwrap();
        assert_eq!(dense, kfock_full_overlap_tiles(n).unwrap());
        assert_eq!(dense.len(), 4 * tiles + 1, "dense support has one shared run");
        assert_eq!(kfock_overlap_tile_count(&dense, n), tiles * tiles);
        assert_eq!(kfock_sparse_overlap_tiles(&[1.0; 16], 4).unwrap().len(), 5);
    }

    #[test]
    fn overlap_runs_preserve_fragmented_and_tail_support() {
        for n in [1_usize, 16, 17, 35, 66, 513, 528, 529] {
            let tiles = n.div_ceil(16);
            for pattern in 0..4 {
                let active = |row: usize, col: usize| match pattern {
                    0 => false,
                    1 => (row + 2 * col) % 3 == 0,
                    2 => row / 3 == col / 2,
                    _ => (row == tiles - 1 && col % 3 == 0)
                        || (col == tiles - 1 && row % 2 == 0),
                };
                let packed = kfock_pack_overlap_tiles(n, active).unwrap();
                let counts = kfock_overlap_counts(&packed, n).unwrap();
                for orientation in 0..2 {
                    for outer in 0..tiles {
                        let expected: Vec<_> = (0..tiles).filter(|&inner| {
                            let (row, col) = if orientation == 0 {
                                (inner, outer)
                            } else { (outer, inner) };
                            active(row, col)
                        }).map(|tile| tile as u32).collect();
                        let offset = orientation * 2 * tiles + 2 * outer;
                        let begin = packed[offset] as usize;
                        let end = packed[offset + 1] as usize;
                        let mut previous_end = None;
                        for &run in &packed[begin..end] {
                            let (first, stop) = (run & 0xfff, run >> 12);
                            assert!(first < stop && stop <= tiles as u32);
                            assert!(previous_end.is_none_or(|old| old < first),
                                "adjacent tiles must belong to one maximal run");
                            previous_end = Some(stop);
                        }
                        let descriptor = (counts[outer] >> (16 * orientation)) & 0xffff;
                        let complete = descriptor & 0x1fff;
                        let tail = descriptor & 0x2000 != 0;
                        let mut cursor = begin;
                        let mut tile = 0u32;
                        let mut run_end = 0u32;
                        let mut actual = Vec::new();
                        // Emulate the shader's uniform-count, private-run iterator.
                        for _ in 0..complete {
                            if tile == run_end {
                                assert!(cursor < end, "run read crosses the descriptor");
                                let run = packed[cursor];
                                tile = run & 0xfff;
                                run_end = run >> 12;
                                cursor += 1;
                            }
                            actual.push(tile);
                            tile += 1;
                        }
                        if tail { actual.push((n / 16) as u32); }
                        assert_eq!(actual, expected, "n={n} pattern={pattern} orientation={orientation} outer={outer}");
                        if complete == 0 { assert_eq!(cursor, begin); }
                    }
                }
            }
        }
    }

    #[test]
    fn overlap_uniform_counts_cover_the_existing_ao_index_range() {
        for n in [1_usize, 16, 17, 65_520, 65_535] {
            let packed = kfock_full_overlap_tiles(n).unwrap();
            let counts = kfock_overlap_counts(&packed, n).unwrap();
            let tiles = n.div_ceil(16);
            let has_tail = n % 16 != 0;
            let complete = tiles - usize::from(has_tail);
            let descriptor = complete as u32 | (u32::from(has_tail) << 13);
            let expected = descriptor | (descriptor << 16);
            assert_eq!(counts.len() * size_of::<u32>(), 16_384);
            assert!(counts[..tiles].iter().all(|&value| value == expected));
            assert!(counts[tiles..].iter().all(|&value| value == 0));
        }
        let packed = kfock_full_overlap_tiles(65_536).unwrap();
        assert!(kfock_overlap_counts(&packed, 65_536).is_err());
    }

    #[test]
    #[ignore = "explicit paired resident GPU KFOCK timing benchmark"]
    fn resident_kfock_sparse_work_reduction_benchmark() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        for (n, block) in [(512_usize, 64_usize), (512, 256), (1024, 64), (1024, 256)] {
            let square = n * n;
            let overlap: Vec<f32> = (0..square).map(|i| {
                let (row, col) = (i / n, i % n);
                if row / block != col / block { 0.0 }
                else if row == col { 1.0 }
                else { ((row.min(col) * 13 + row.max(col) * 7) % 17) as f32 / 512.0 }
            }).collect();
            let density: Vec<f32> = (0..square).map(|i| ((i * 19) % 37) as f32 / 128.0 - 0.125).collect();
            let shells: Vec<u32> = (0..n as u32).collect();
            let meta: Vec<_> = (0..n).map(|i| GxtbKfockShellMetaF32 {
                owner_local: [(i / 3) as u32, (i % 3) as u32],
                ao_range: [i as u32, 1], angular_pad: [0; 2], reserved: [0; 2],
            }).collect();
            let base = context.create_storage("sparse benchmark base", &vec![0.0_f32; square]).unwrap();
            let density_buffer = context.create_storage("sparse benchmark density", &density).unwrap();
            let overlap_buffer = context.create_storage("sparse benchmark overlap", &overlap).unwrap();
            let dense = GxtbKfockResident::new_with_buffers(&context, &base, &density_buffer, &overlap_buffer,
                &meta, &shells, n.div_ceil(3), 3, n, None).unwrap();
            let sparse = GxtbKfockResident::new_with_density(&context, &base, &density_buffer, &overlap,
                &meta, &shells, n.div_ceil(3), 3, n, None).unwrap();
            assert_eq!(dense.passes.len(), sparse.passes.len());
            for graph in [&dense, &sparse] {
                context.write_buffer(&graph.invariant_scale, 0, bytemuck::cast_slice(&vec![0.125_f32; square]));
                context.write_buffer(&graph.shell_scales, 0, bytemuck::cast_slice(&vec![[0.03125_f32, 0.015625]; square]));
                context.write_buffer(&graph.charge_derivative, 0, bytemuck::cast_slice(&vec![0.00390625_f32; 9 * n]));
                context.write_buffer(&graph.rotational_derivative, 0, bytemuck::cast_slice(&vec![0.001953125_f32; 3 * n]));
            }
            let run = |graph: &GxtbKfockResident, cycles: usize| {
                let mut encoder = context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    for _ in 0..cycles { graph.encode_passes(&context, &mut pass); }
                }
                context.begin_readback_many(encoder, &[(&graph.combined_fock, square * 4)], "sparse timing")
                    .unwrap().wait_decode(|s| pod_vec_from_bytes::<f32>(s[0], square, "Fock")).unwrap()
            };
            assert_eq!(run(&dense, 1), run(&sparse, 1));
            let mut baseline = Vec::new();
            let mut prepared = Vec::new();
            for sample in 0..7 {
                for cached in [sample % 2 == 0, sample % 2 != 0] {
                    let started = std::time::Instant::now();
                    std::hint::black_box(run(if cached { &sparse } else { &dense }, 8));
                    let ms = started.elapsed().as_secs_f64() * 1000.0 / 8.0;
                    if cached { prepared.push(ms); } else { baseline.push(ms); }
                }
            }
            baseline.sort_by(f64::total_cmp);
            prepared.sort_by(f64::total_cmp);
            let tiles = n.div_ceil(16);
            let packed = kfock_sparse_overlap_tiles(&overlap, n).unwrap();
            let active = kfock_overlap_tile_count(&packed, n);
            eprintln!("KFOCK_GPU_BENCH n={n} block={block} active_tiles={active} dense_tiles={} baseline_ms={} sparse_ms={} time_reduction={}",
                tiles * tiles, baseline[3], prepared[3], 1.0 - prepared[3] / baseline[3]);
        }
    }


    #[test]
    #[ignore = "explicit same-context original versus unified KFOCK graph benchmark"]
    fn resident_kfock_original_graph_paired_benchmark() {
        type GraphOutput = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        const CYCLES: usize = 64;
        const PAIRS: usize = 12;
        for n in [5_usize, 6, 35, 66, 528] {
            let square = n * n;
            let overlap: Vec<f32> = (0..square).map(|i| {
                let (row, col) = (i / n, i % n);
                if row == col { 1.0 }
                else { ((row.min(col) * 13 + row.max(col) * 7) % 17) as f32 / 512.0 }
            }).collect();
            let density: Vec<f32> = (0..square)
                .map(|i| ((i * 19) % 37) as f32 / 128.0 - 0.125).collect();
            let shells: Vec<u32> = (0..n as u32).collect();
            let meta: Vec<_> = (0..n).map(|i| GxtbKfockShellMetaF32 {
                owner_local: [(i / 3) as u32, (i % 3) as u32],
                ao_range: [i as u32, 1], angular_pad: [0; 2], reserved: [0; 2],
            }).collect();
            let invariant = vec![0.125_f32; square];
            let shell_scales = vec![[0.03125_f32, 0.015625]; square];
            let derivative = vec![0.00390625_f32; 9 * n];
            let rotational = vec![0.001953125_f32; 3 * n];
            let direct_scales = vec![[0.03125_f32, 0.0078125]; square];
            let onsite = vec![0.015625_f32; square];
            let oracle = context.gxtb_kfock_direct_f32(GxtbKfockDirectInputF32 {
                density: &density, overlap: &overlap, invariant_scale: &invariant,
                local_correction_scale_fields: &direct_scales, onsite_lambda: &onsite,
                shell_meta: &meta, charge_derivative: &derivative,
                rotational_derivative: &rotational, atom_count: n.div_ceil(3),
                max_local_shells: 3, nspin: 1, n,
            }).unwrap();
            let base = context.create_storage("paired KFOCK base", &vec![0.0_f32; square]).unwrap();
            let input_density = context.create_storage("paired KFOCK density", &density).unwrap();
            let graph = GxtbKfockResident::new_with_density(
                &context, &base, &input_density, &overlap, &meta, &shells,
                n.div_ceil(3), 3, n, None,
            ).unwrap();
            for (buffer, values) in [
                (&graph.invariant_scale, invariant.as_slice()),
                (&graph.charge_derivative, derivative.as_slice()),
                (&graph.rotational_derivative, rotational.as_slice()),
            ] {
                context.write_buffer(buffer, 0, bytemuck::cast_slice(values));
            }
            context.write_buffer(&graph.shell_scales, 0, bytemuck::cast_slice(&shell_scales));

            // Test-only reconstruction of a129cf4's original resident graph.
            // Every pass uses the same physical buffers as the production graph.
            let matrix_groups = [div_ceil(n as u32, 16), div_ceil(n as u32, 16), 1];
            let square_groups = linear_workgroups_2d(div_ceil(square as u32, 64));
            let square_entry = square_matmul_entry_for_dimension(n);
            let (transpose_entry, transpose_tile) = if n <= 96 {
                ("transpose_left_matmul_main", 8)
            } else {
                ("transpose_left_matmul_tiled_main", 16)
            };
            let matmul = |entry: &'static str, left: &wgpu::Buffer,
                          right: &wgpu::Buffer, output: &wgpu::Buffer, groups| {
                resident_kfock_pass(&context, entry, &[
                    (0, &graph._matrix_params), (1, left), (2, right), (7, output),
                ], groups).unwrap()
            };
            let original_ps = matmul(square_entry, &graph.density, &graph._overlap,
                &graph._density_overlap, matrix_groups);
            let original_sps = matmul(transpose_entry, &graph._density_overlap, &graph._overlap,
                &graph._overlap_density_overlap,
                [div_ceil(n as u32, transpose_tile), div_ceil(n as u32, transpose_tile), 1]);
            let original_xs = matmul(square_entry, &graph._source_accumulator, &graph._overlap,
                &graph._source_overlap, matrix_groups);
            let original_source = if n > 256 {
                vec![resident_kfock_pass(&context, "gxtb_kfock_source_matmul_main", &[
                    (0, &graph._matrix_params), (1, &graph._overlap),
                    (2, &graph._product_source), (3, &graph._overlap_density_terms),
                    (4, &graph._onsite_vectors), (7, &graph._source_accumulator),
                ], matrix_groups).unwrap()]
            } else {
                vec![
                    matmul(square_entry, &graph._overlap, &graph._product_source,
                        &graph._overlap_product_source, matrix_groups),
                    resident_kfock_pass(&context, "gxtb_kfock_source_combine_main", &[
                        (0, &graph._params), (1, &graph._overlap_density_terms),
                        (2, &graph._overlap_product_source), (3, &graph._overlap),
                        (4, &graph._onsite_vectors), (5, &graph._source_accumulator),
                    ], square_groups).unwrap(),
                ]
            };
            let shell_groups = [div_ceil(n as u32, 64), 1, 1];
            let original_scalar = resident_kfock_pass(
                &context, "gxtb_kfock_scalar_response_local_main", &[
                    (0, &graph._scalar_params), (1, &graph.density),
                    (2, &graph._density_overlap), (3, &graph._overlap_density_overlap),
                    (4, &graph.charge_derivative), (5, &graph.rotational_derivative),
                    (6, &graph._shell_meta), (7, &graph.scalar_response),
                    (8, &graph._atom_shells),
                ], shell_groups).unwrap();
            let original_onsite = resident_kfock_pass(
                &context, "gxtb_kfock_onsite_shell_main", &[
                    (0, &graph._params), (3, &graph._onsite_vectors),
                    (4, &graph._shell_meta), (5, &graph.shell_scales),
                    (6, &graph._source_shells), (7, &graph.density),
                    (8, &graph._density_overlap), (9, &graph._overlap_density_overlap),
                ], shell_groups).unwrap();
            let original_finalize = resident_kfock_pass(
                &context, "gxtb_kfock_finalize_main", &[
                    (0, &graph._params), (1, &graph._sandwiched_density_terms),
                    (2, &graph._source_overlap), (3, &graph._overlap),
                    (4, &graph._onsite_vectors), (5, &graph._raw_fock),
                ], square_groups).unwrap();
            let original_combine = resident_kfock_pass(
                &context, "gxtb_scf_kfock_combine_main", &[
                    (0, &graph._params), (1, &base), (2, &graph._raw_fock),
                    (3, &graph._overlap), (4, &graph.ao_to_shell),
                    (5, &graph.scalar_response), (6, &graph.combined_fock),
                ], square_groups).unwrap();
            assert_eq!(graph.passes.len(), 8);
            assert_eq!(graph.passes[3].workgroups, [2 * shell_groups[0], 1, 1]);
            let unified: Vec<_> = graph.passes.iter().collect();
            let mut original = vec![&original_ps, &original_sps, &graph.passes[2],
                &original_scalar, &original_onsite];
            original.extend(original_source.iter());
            original.push(&original_xs);
            original.extend([&original_finalize, &graph.passes[graph.energy_pass], &original_combine]);
            assert_eq!(original.len(), if n > 256 { 10 } else { 11 });

            let run_probe = |passes: &[&KfockResidentPass], cycles: usize,
                             probe: &wgpu::Buffer| -> GraphOutput {
                let mut encoder = context.device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor::default());
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    for _ in 0..cycles {
                        for resident in passes {
                            pass.set_pipeline(&resident.pipeline);
                            pass.set_bind_group(0, &resident.bind_group, &[]);
                            let [x, y, z] = resident.workgroups;
                            pass.dispatch_workgroups(x, y, z);
                            context.telemetry.record_dispatch();
                        }
                    }
                }
                context.begin_readback_many(encoder, &[
                    (probe, square * 4), (&graph.scalar_response, n * 4),
                    (&graph.energy, 8), (&graph.combined_fock, square * 4),
                ], "paired KFOCK results").unwrap().wait_decode(|s| Ok((
                    pod_vec_from_bytes::<f32>(s[0], square, "raw")?,
                    pod_vec_from_bytes::<f32>(s[1], n, "scalar")?,
                    pod_vec_from_bytes::<f32>(s[2], 2, "energy")?,
                    pod_vec_from_bytes::<f32>(s[3], square, "complete")?,
                ))).unwrap()
            };
            let run = |passes: &[&KfockResidentPass], cycles: usize| {
                run_probe(passes, cycles, &graph._raw_fock)
            };
            let same = |label: &str, actual: &[f32], expected: &[f32]| {
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                    assert!(a == b, "{label} n={n} index={i} actual={a} expected={b}");
                }
            };
            let expected = run(&original, 1);
            let candidate = run(&unified, 1);
            let expected_energy: f64 = density.iter().zip(&oracle.fock)
                .map(|(&p, &k)| 0.5 * f64::from(p) * f64::from(k)).sum();
            let magnitude: f64 = density.iter().zip(&oracle.fock)
                .map(|(&p, &k)| (0.5 * f64::from(p) * f64::from(k)).abs()).sum();
            for output in [&expected, &candidate] {
                same("raw oracle", &output.0, &oracle.fock);
                same("scalar oracle", &output.1, &oracle.scalar_response);
                assert!((f64::from(output.2[0]) + f64::from(output.2[1]) - expected_energy).abs()
                    <= 2e-12 * magnitude.max(1.0), "energy oracle n={n}");
            }
            let check = |output: &GraphOutput| {
                same("raw repeated", &output.0, &expected.0);
                same("scalar repeated", &output.1, &expected.1);
                same("energy repeated", &output.2, &expected.2);
                same("complete repeated", &output.3, &expected.3);
            };
            check(&candidate);
            for _ in 0..4 {
                check(&run(&original, CYCLES));
                check(&run(&unified, CYCLES));
            }
            let mut original_times = Vec::with_capacity(PAIRS);
            let mut unified_times = Vec::with_capacity(PAIRS);
            let mut reductions = Vec::with_capacity(PAIRS);
            for sample in 0..PAIRS {
                let mut times = [0.0; 2];
                for current in [sample % 2 != 0, sample % 2 == 0] {
                    let started = std::time::Instant::now();
                    let output = run(if current { &unified } else { &original }, CYCLES);
                    times[usize::from(current)] = started.elapsed().as_secs_f64() * 1000.0 / CYCLES as f64;
                    check(&output);
                }
                original_times.push(times[0]);
                unified_times.push(times[1]);
                reductions.push(1.0 - times[1] / times[0]);
                eprintln!("KFOCK_GRAPH_PAIR n={n} shells={n} sample={sample} cycles={CYCLES} original_first={} original_ms={:.9} unified_ms={:.9} reduction={:.9}",
                    sample % 2 == 0, times[0], times[1], reductions[sample]);
            }
            original_times.sort_by(f64::total_cmp);
            unified_times.sort_by(f64::total_cmp);
            reductions.sort_by(f64::total_cmp);
            let median = |v: &[f64]| 0.5 * (v[PAIRS / 2 - 1] + v[PAIRS / 2]);
            eprintln!("KFOCK_GRAPH_SUMMARY n={n} shells={n} pairs={PAIRS} cycles={CYCLES} original_passes={} unified_passes={} original_median_ms={:.9} unified_median_ms={:.9} paired_reduction={:.9}",
                original.len(), unified.len(), median(&original_times), median(&unified_times), median(&reductions));

            // Prefixes restore each stage's inputs after the full graph's plane reuse.
            // Repeated stage passes never overwrite any of their own input buffers.
            let stages = [
                ("PS", vec![&original_ps], vec![&graph.passes[0]],
                    &graph._density_overlap, 0,
                    vec![&graph.density, &graph._overlap]),
                ("SPS", vec![&original_sps], vec![&graph.passes[1]],
                    &graph._overlap_density_overlap, 1,
                    vec![&graph._density_overlap, &graph._overlap]),
                ("SXD", original_source.iter().collect::<Vec<_>>(), vec![&graph.passes[4]],
                    &graph._source_accumulator, 4,
                    vec![&graph._overlap, &graph._product_source,
                        &graph._overlap_density_terms, &graph._onsite_vectors]),
                ("XS", vec![&original_xs], vec![&graph.passes[5]],
                    &graph._source_overlap, 5,
                    vec![&graph._source_accumulator, &graph._overlap]),
            ];
            for (stage, old_passes, new_passes, probe, prefix_len, inputs) in stages {
                for input in &inputs {
                    assert_ne!(probe, *input, "{stage} output aliases an input");
                }
                if stage == "SXD" && old_passes.len() == 2 {
                    for input in &inputs {
                        assert_ne!(&graph._overlap_product_source, *input,
                            "separate SXD product aliases an input");
                    }
                    assert_ne!(&graph._overlap_product_source, probe);
                }
                // Setup and oracle checks are outside every measured interval.
                check(&run(&original, 1));
                if prefix_len != 0 {
                    let _ = run(&unified[..prefix_len], 1);
                }
                let expected_stage = run_probe(&old_passes, 1, probe).0;
                same(stage, &run_probe(&new_passes, 1, probe).0, &expected_stage);
                for _ in 0..2 {
                    same(stage, &run_probe(&old_passes, CYCLES, probe).0, &expected_stage);
                    same(stage, &run_probe(&new_passes, CYCLES, probe).0, &expected_stage);
                }
                let mut original_times = Vec::with_capacity(PAIRS);
                let mut unified_times = Vec::with_capacity(PAIRS);
                let mut reductions = Vec::with_capacity(PAIRS);
                let mut deltas_us = Vec::with_capacity(PAIRS);
                for sample in 0..PAIRS {
                    let mut times = [0.0; 2];
                    for current in [sample % 2 != 0, sample % 2 == 0] {
                        let started = std::time::Instant::now();
                        let output = run_probe(
                            if current { &new_passes } else { &old_passes }, CYCLES, probe);
                        times[usize::from(current)] =
                            started.elapsed().as_secs_f64() * 1000.0 / CYCLES as f64;
                        same(stage, &output.0, &expected_stage);
                    }
                    original_times.push(times[0]);
                    unified_times.push(times[1]);
                    reductions.push(1.0 - times[1] / times[0]);
                    deltas_us.push((times[1] - times[0]) * 1000.0);
                    eprintln!("KFOCK_STAGE_PAIR n={n} stage={stage} sample={sample} cycles={CYCLES} original_first={} original_ms={:.9} unified_ms={:.9} delta_us={:.9} reduction={:.9}",
                        sample % 2 == 0, times[0], times[1], deltas_us[sample], reductions[sample]);
                }
                original_times.sort_by(f64::total_cmp);
                unified_times.sort_by(f64::total_cmp);
                reductions.sort_by(f64::total_cmp);
                deltas_us.sort_by(f64::total_cmp);
                eprintln!("KFOCK_STAGE_SUMMARY n={n} stage={stage} pairs={PAIRS} cycles={CYCLES} original_passes={} unified_passes={} original_median_ms={:.9} unified_median_ms={:.9} paired_delta_us={:.9} paired_reduction={:.9}",
                    old_passes.len(), new_passes.len(), median(&original_times),
                    median(&unified_times), median(&deltas_us), median(&reductions));
            }
        }
    }

    #[test]
    fn resident_kfock_spin_completion_preserves_summed_response_and_raw() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        for n in [5_usize, 17] {
            let square = n * n;
            let width = if n == 17 { 3 } else { 1 };
            let nsh = n.div_ceil(width);
            let atoms = nsh.div_ceil(3);
            let shells: Vec<u32> = (0..n).map(|ao| (ao / width) as u32).collect();
            let meta: Vec<_> = (0..nsh).map(|shell| GxtbKfockShellMetaF32 {
                owner_local: [(shell / 3) as u32, (shell % 3) as u32],
                ao_range: [(shell * width) as u32, width.min(n - shell * width) as u32],
                angular_pad: [0; 2], reserved: [0; 2],
            }).collect();
            let overlap: Vec<f32> = (0..square).map(|i| {
                let (row, col) = (i / n, i % n);
                if row == col { 1.0 }
                else { ((row.min(col) * 13 + row.max(col) * 7) % 17) as f32 / 512.0 }
            }).collect();
            // Distinct nonsymmetric channel densities exercise both raw orientations.
            let densities: Vec<Vec<f32>> = (0..2).map(|spin| {
                (0..square).map(|i| ((i * 19 + spin * 11) % 37) as f32 / 128.0 - 0.125)
                    .collect()
            }).collect();
            let bases: Vec<Vec<f32>> = (0..2).map(|spin| {
                (0..square).map(|i| {
                    if i / n > i % n { f32::NAN }
                    else { ((i + spin * 7) % 23) as f32 / 32.0 - 0.25 }
                }).collect()
            }).collect();
            let base_buffers: Vec<_> = bases.iter().map(|v| {
                context.create_storage("spin completion base", v).unwrap()
            }).collect();
            let density_buffers: Vec<_> = densities.iter().map(|v| {
                context.create_storage("spin completion density", v).unwrap()
            }).collect();
            let overlap_buffer = context.create_storage("spin completion overlap", &overlap).unwrap();
            let support = kfock_overlap_support(
                &context, n, &kfock_sparse_overlap_tiles(&overlap, n).unwrap(),
            ).unwrap();
            let graph = GxtbKfockResident::new_with_spin_buffers(
                &context, &base_buffers[0], Some(&base_buffers[1]),
                &density_buffers[0], Some(&density_buffers[1]), &overlap_buffer,
                &meta, &shells, atoms, 3, n, None, support,
            ).unwrap();
            assert_eq!(graph.passes.len(), 17);
            assert_eq!(graph.energy_pass, 7);
            assert_eq!(graph.beta_energy_pass, Some(15));
            assert_ne!(&graph.combined_fock, &base_buffers[0]);
            assert_ne!(graph.combined_fock_beta.as_ref().unwrap(), &base_buffers[1]);

            let invariant: Vec<f32> = (0..nsh * nsh).map(|i| ((i + 3) % 19) as f32 / 256.0).collect();
            let shell_scales: Vec<_> = (0..nsh * nsh)
                .map(|i| [(i % 7) as f32 / 128.0, (i % 13) as f32 / 512.0]).collect();
            let pairs = (0..square).map(|i| shells[i / n] as usize * nsh + shells[i % n] as usize);
            let ao_invariant: Vec<_> = pairs.clone().map(|i| invariant[i]).collect();
            let scales: Vec<_> = pairs.clone().map(|i| [shell_scales[i][0], 0.5 * shell_scales[i][1]]).collect();
            let onsite: Vec<_> = pairs.map(|i| shell_scales[i][1]).collect();
            let derivative: Vec<f32> = (0..9 * nsh)
                .map(|i| ((i * 7) % 23) as f32 / 256.0 - 0.03125).collect();
            let rotational: Vec<f32> = (0..3 * nsh).map(|i| (i % 11) as f32 / 512.0).collect();
            let reference: Vec<_> = densities.iter().map(|density| {
                context.gxtb_kfock_direct_f32(GxtbKfockDirectInputF32 {
                    density, overlap: &overlap, invariant_scale: &ao_invariant,
                    local_correction_scale_fields: &scales, onsite_lambda: &onsite,
                    shell_meta: &meta, charge_derivative: &derivative,
                    rotational_derivative: &rotational, atom_count: atoms,
                    max_local_shells: 3, nspin: 2, n,
                }).unwrap()
            }).collect();
            // Beta adds its response to the completed alpha response in this order.
            let scalar: Vec<f32> = reference[1].scalar_response.iter()
                .zip(&reference[0].scalar_response).map(|(&beta, &alpha)| beta + alpha).collect();
            let reference_scalar = context.create_storage("spin reference scalar", &scalar).unwrap();
            let reference_raw: Vec<_> = reference.iter().map(|r| {
                context.create_storage("spin reference raw", &r.fock).unwrap()
            }).collect();
            let reference_complete: Vec<_> = (0..2).map(|_| {
                context.create_output::<f32>("spin reference complete", square).unwrap()
            }).collect();
            for (buffer, values) in [
                (&graph.invariant_scale, invariant.as_slice()),
                (&graph.charge_derivative, derivative.as_slice()),
                (&graph.rotational_derivative, rotational.as_slice()),
            ] {
                context.write_buffer(buffer, 0, bytemuck::cast_slice(values));
            }
            context.write_buffer(&graph.shell_scales, 0, bytemuck::cast_slice(&shell_scales));
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            for repeat in 0..2 {
                // This also detects an alpha response that accidentally accumulates.
                for buffer in [
                    &graph._density_overlap, &graph._overlap_density_overlap,
                    &graph._product_source, &graph._overlap_density_terms,
                    &graph._sandwiched_density_terms, &graph._onsite_vectors,
                    graph._raw_fock_beta.as_ref().unwrap(),
                    graph.combined_fock_beta.as_ref().unwrap(), &graph.scalar_response,
                ] {
                    context.write_buffer(buffer, 0,
                        bytemuck::cast_slice(&vec![f32::NAN; buffer.size() as usize / 4]));
                }
                let mut encoder = context.device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor::default());
                for spin in 0..2 {
                    context.encode_dispatch(&mut encoder,
                        find_kernel("gxtb_scf_kfock_combine_main").unwrap(), &[
                            (0, &graph._params), (1, &base_buffers[spin]),
                            (2, &reference_raw[spin]), (3, &graph._overlap),
                            (4, &graph.ao_to_shell), (5, &reference_scalar),
                            (6, &reference_complete[spin]),
                        ], linear_workgroups_2d(div_ceil(square as u32, 64)));
                }
                graph.encode(&context, &mut encoder);
                let actual = context.begin_readback_many(encoder, &[
                    (&graph._raw_fock, square * 4),
                    (graph._raw_fock_beta.as_ref().unwrap(), square * 4),
                    (&graph.scalar_response, nsh * 4),
                    (&graph.combined_fock, square * 4),
                    (graph.combined_fock_beta.as_ref().unwrap(), square * 4),
                    (&reference_complete[0], square * 4), (&reference_complete[1], square * 4),
                ], "spin completion results").unwrap().wait_decode(|s| {
                    [square, square, nsh, square, square, square, square].iter().enumerate()
                        .map(|(i, &len)| pod_vec_from_bytes::<f32>(s[i], len, "spin completion"))
                        .collect::<Result<Vec<_>>>()
                }).unwrap();
                assert_eq!(bits(&actual[2]), bits(&scalar), "scalar n={n} repeat={repeat}");
                for spin in 0..2 {
                    assert_eq!(bits(&actual[spin]), bits(&reference[spin].fock),
                        "raw n={n} spin={spin} repeat={repeat}");
                    assert_eq!(bits(&actual[3 + spin]), bits(&actual[5 + spin]),
                        "complete n={n} spin={spin} repeat={repeat}");
                    assert!(actual[3 + spin].iter().all(|v| v.is_finite()));
                    for row in 0..n {
                        for col in 0..n {
                            assert_eq!(actual[3 + spin][row * n + col].to_bits(),
                                actual[3 + spin][col * n + row].to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn resident_kfock_aliases_preserve_repeated_outputs_and_energy() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        for n in [1_usize, 5, 6, 16, 17, 32, 35, 48, 49, 63, 64, 66, 128, 132, 257, 528, 529] {
            let square = n * n;
            let width = if n == 17 { 3 } else { 1 };
            let nsh = n.div_ceil(width);
            let atoms = nsh.div_ceil(3);
            let shells: Vec<u32> = (0..n).map(|i| (i / width) as u32).collect();
            let meta: Vec<_> = (0..nsh)
                .map(|i| GxtbKfockShellMetaF32 {
                    owner_local: [(i / 3) as u32, (i % 3) as u32],
                    ao_range: [(i * width) as u32, width.min(n - i * width) as u32],
                    angular_pad: [0; 2],
                    reserved: [0; 2],
                })
                .collect();
            let overlap: Vec<f32> = (0..square)
                .map(|i| {
                    if n == 529 && (i / n) / 64 != (i % n) / 64 {
                        0.0
                    } else if i / n == i % n {
                        1.0
                    } else {
                        (((i / n).min(i % n) * 13 + (i / n).max(i % n) * 7) % 17) as f32 / 512.0
                    }
                })
                .collect();
            let base: Vec<f32> = (0..square)
                .map(|i| {
                    if i / n > i % n {
                        f32::NAN
                    } else {
                        (i % 23) as f32 / 32.0 - 0.25
                    }
                })
                .collect();
            let base_buffer = context.create_storage("alias base", &base).unwrap();
            if width > 1 {
                let mut incomplete = meta.clone();
                incomplete[0].ao_range[1] -= 1;
                assert!(GxtbKfockResident::new(
                    &context, &base_buffer, &overlap, &incomplete, &shells, atoms, 3, n, None,
                ).is_err());
            }
            let graph = GxtbKfockResident::new(
                &context,
                &base_buffer,
                &overlap,
                &meta,
                &shells,
                atoms,
                3,
                n,
                None,
            )
            .unwrap();
            assert!(graph._overlap_tiles.size() >= (4 * n.div_ceil(16) * 4) as u64);
            let planes = [
                &graph._density_overlap,
                &graph._overlap_density_overlap,
                &graph._product_source,
                &graph._overlap_density_terms,
                &graph._sandwiched_density_terms,
                &graph._overlap_product_source,
                &graph._source_accumulator,
                &graph._source_overlap,
                &graph._raw_fock,
                &graph.combined_fock,
            ];
            let mut unique = Vec::new();
            for plane in planes {
                if !unique.contains(&plane) {
                    unique.push(plane);
                }
            }
            assert_eq!(
                unique.len(),
                5,
                "ten logical planes must use five physical planes"
            );
            // Source multiplication keeps its epilogue; scalar and onsite jobs
            // share one dispatch. The five physical scratch planes are unchanged.
            assert_eq!(graph.passes.len(), 8);
            assert_eq!(graph.energy_pass, graph.passes.len() - 1);
            for phase in 0..3 {
                // Every generation differs; poison scratch to expose incomplete writes.
                for plane in &unique {
                    context.write_buffer(plane, 0, bytemuck::cast_slice(&vec![f32::NAN; square]));
                }
                let density: Vec<f32> = (0..square)
                    .map(|i| ((i * 19 + phase * 11) % 37) as f32 / 128.0 - 0.125)
                    .collect();
                let invariant: Vec<f32> = (0..nsh*nsh).map(|i| ((i + 3) % 19) as f32 / 256.0).collect();
                let shell_scales: Vec<_> = (0..nsh*nsh)
                    .map(|i| [(i % 7) as f32 / 128.0, (i % 13) as f32 / 512.0]).collect();
                let pairs = (0..square).map(|i| shells[i / n] as usize * nsh + shells[i % n] as usize);
                let ao_invariant: Vec<_> = pairs.clone().map(|i| invariant[i]).collect();
                let scales: Vec<_> = pairs.clone().map(|i| [shell_scales[i][0], 0.5 * shell_scales[i][1]]).collect();
                let onsite: Vec<_> = pairs.map(|i| shell_scales[i][1]).collect();
                let derivative: Vec<f32> = (0..9 * nsh)
                    .map(|i| ((i * 7 + phase) % 23) as f32 / 256.0 - 0.03125)
                    .collect();
                let rotational: Vec<f32> = (0..3 * nsh).map(|i| (i % 11) as f32 / 512.0).collect();
                let reference = context
                    .gxtb_kfock_direct_f32(GxtbKfockDirectInputF32 {
                        density: &density,
                        overlap: &overlap,
                        invariant_scale: &ao_invariant,
                        local_correction_scale_fields: &scales,
                        onsite_lambda: &onsite,
                        shell_meta: &meta,
                        charge_derivative: &derivative,
                        rotational_derivative: &rotational,
                        atom_count: atoms,
                        max_local_shells: 3,
                        nspin: 1,
                        n,
                    })
                    .unwrap();
                for (buffer, values) in [
                    (&graph.density, density.as_slice()),
                    (&graph.invariant_scale, invariant.as_slice()),
                    (&graph.charge_derivative, derivative.as_slice()),
                    (&graph.rotational_derivative, rotational.as_slice()),
                ] {
                    context.write_buffer(buffer, 0, bytemuck::cast_slice(values));
                }
                context.write_buffer(
                    &graph.shell_scales,
                    0,
                    bytemuck::cast_slice(&shell_scales),
                );
                let ref_raw = context
                    .create_storage("unaliased raw", &reference.fock)
                    .unwrap();
                let ref_scalar = context
                    .create_storage("unaliased scalar", &reference.scalar_response)
                    .unwrap();
                let ref_complete = context
                    .create_output::<f32>("unaliased complete", square)
                    .unwrap();
                let mut encoder = context
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                context.encode_dispatch(
                    &mut encoder,
                    find_kernel("gxtb_scf_kfock_combine_main").unwrap(),
                    &[
                        (0, &graph._params),
                        (1, &base_buffer),
                        (2, &ref_raw),
                        (3, &graph._overlap),
                        (4, &graph.ao_to_shell),
                        (5, &ref_scalar),
                        (6, &ref_complete),
                    ],
                    linear_workgroups_2d(div_ceil(square as u32, 64)),
                );
                {
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    graph.encode_passes(&context, &mut pass);
                }
                let actual = context
                    .begin_readback_many(
                        encoder,
                        &[
                            (&graph._raw_fock, square * 4),
                            (&graph.scalar_response, nsh * 4),
                            (&graph.energy, 8),
                            (&graph.combined_fock, square * 4),
                            (&ref_complete, square * 4),
                        ],
                        "alias results",
                    )
                    .unwrap()
                    .wait_decode(|s| {
                        Ok((
                            pod_vec_from_bytes::<f32>(s[0], square, "raw")?,
                            pod_vec_from_bytes::<f32>(s[1], nsh, "scalar")?,
                            pod_vec_from_bytes::<f32>(s[2], 2, "energy")?,
                            pod_vec_from_bytes::<f32>(s[3], square, "complete")?,
                            pod_vec_from_bytes::<f32>(s[4], square, "unaliased complete")?,
                        ))
                    })
                    .unwrap();
                assert_eq!(
                    actual.3, actual.4,
                    "complete epilogue must remain bit-identical"
                );
                assert_eq!(actual.0, reference.fock, "raw n={n} phase={phase}");
                assert_eq!(
                    actual.1, reference.scalar_response,
                    "scalar n={n} phase={phase}"
                );
                let expected: f64 = density
                    .iter()
                    .zip(&reference.fock)
                    .map(|(&p, &k)| 0.5 * f64::from(p) * f64::from(k))
                    .sum();
                let magnitude: f64 = density
                    .iter()
                    .zip(&reference.fock)
                    .map(|(&p, &k)| (0.5 * f64::from(p) * f64::from(k)).abs())
                    .sum();
                assert!(
                    (f64::from(actual.2[0]) + f64::from(actual.2[1]) - expected).abs()
                        <= 2e-12 * magnitude.max(1.0)
                );
                for row in 0..n {
                    for col in 0..n {
                        let i = row.min(col) * n + row.max(col);
                        // CPU and Metal may contract the epilogue differently. The
                        // exact oracle above isolates aliasing; this f64 oracle bounds arithmetic.
                        let lowering = 0.5
                            * f64::from(overlap[i])
                            * (f64::from(reference.scalar_response[shells[row.min(col)] as usize])
                                + f64::from(reference.scalar_response[shells[row.max(col)] as usize]));
                        let expected = f64::from(base[i]) + f64::from(reference.fock[i]) - lowering;
                        let scale = f64::from(base[i]).abs()
                            + f64::from(reference.fock[i]).abs()
                            + lowering.abs();
                        assert!(
                            (f64::from(actual.3[row * n + col]) - expected).abs()
                                <= 4.0 * f64::from(f32::EPSILON) * scale.max(1.0)
                        );
                        assert_eq!(
                            actual.3[row * n + col].to_bits(),
                            actual.3[col * n + row].to_bits()
                        );
                    }
                }
                for plane in &unique {
                    context.write_buffer(plane, 0, bytemuck::cast_slice(&vec![f32::NAN; square]));
                }
                context.write_buffer(&graph.energy, 0, bytemuck::cast_slice(&[f32::NAN; 2]));
                let mut encoder = context
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                {
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    graph.encode_bootstrap_fock_passes(&context, &mut pass);
                }
                let (boot, energy) = context
                    .begin_readback_many(
                        encoder,
                        &[(&graph.combined_fock, square * 4), (&graph.energy, 8)],
                        "alias bootstrap",
                    )
                    .unwrap()
                    .wait_decode(|s| {
                        Ok((
                            pod_vec_from_bytes::<f32>(s[0], square, "bootstrap Fock")?,
                            pod_vec_from_bytes::<f32>(s[1], 2, "untouched energy")?,
                        ))
                    })
                    .unwrap();
                assert_eq!(
                    boot, actual.3,
                    "bootstrap must execute every Fock dependency"
                );
                assert!(
                    energy.iter().all(|e| e.is_nan()),
                    "bootstrap must skip only energy"
                );
            }
        }
    }

    #[test]
    fn energy_pair_preserves_low_part_and_matches_f64_contraction() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU adapter");
        for n in [1, 16, 66, 132, 264, 528] {
            let params = KfockParamsGpu {
                n: n as u32,
                ..KfockParamsGpu::zeroed()
            };
            let params = context.create_uniform("energy pair parameters", &params);
            let density: Vec<f32> = (0..n * n)
                .map(|i| ((i * 19 + 3) % 97) as f32 / 127.3 - 0.3)
                .collect();
            let fock: Vec<f32> = (0..n * n)
                .map(|i| ((i * 23 + 7) % 103) as f32 / 37.7 - 1.3)
                .collect();
            let expected: f64 = fock
                .iter()
                .zip(&density)
                .map(|(&k, &p)| 0.5 * f64::from(k) * f64::from(p))
                .sum();
            let magnitude: f64 = fock
                .iter()
                .zip(&density)
                .map(|(&k, &p)| (0.5 * f64::from(k) * f64::from(p)).abs())
                .sum();
            let density = context
                .create_storage("energy pair density", &density)
                .unwrap();
            let fock = context.create_storage("energy pair Fock", &fock).unwrap();
            let output = context
                .create_output::<f32>("energy pair output", 2)
                .unwrap();
            let mut encoder = context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            context.encode_dispatch(
                &mut encoder,
                find_kernel("gxtb_kfock_energy_pair_main").unwrap(),
                &[(0, &params), (1, &fock), (2, &density), (3, &output)],
                [1, 1, 1],
            );
            let pair = context
                .begin_readback_many(
                    encoder,
                    &[(&output, 2 * size_of::<f32>())],
                    "energy pair test",
                )
                .unwrap()
                .wait_decode(|slices| pod_vec_from_bytes::<f32>(slices[0], 2, "energy pair"))
                .unwrap();
            let error = (f64::from(pair[0]) + f64::from(pair[1]) - expected).abs();
            eprintln!(
                "ENERGY_PAIR n={n} error={error:e} high_error={:e} low={:e}",
                (f64::from(pair[0]) - expected).abs(),
                pair[1]
            );
            assert!(
                error <= 2.0e-12 * magnitude.max(1.0),
                "n={n}, error={error:e}"
            );
            assert_ne!(pair[1], 0.0, "n={n}: low component lost");
        }
    }

    #[test]
    fn local_scalar_response_matches_direct_with_interleaved_shell_owners() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU adapter");
        for (atom_count, shell_count, max_local_shells) in [(4, 8, 3), (65, 8, 3), (65, 65, 1)] {
            let owners: Vec<usize> = if shell_count == 8 {
                vec![3, 0, 3, 2, 0, 2, 3, 0]
            } else {
                (0..shell_count).map(|shell| (17 * shell) % atom_count).collect()
            };
            let mut locals = vec![0; atom_count];
            let mut meta = Vec::new();
            let mut ao_shells = Vec::new();
            for (shell, atom) in owners.into_iter().enumerate() {
                let count = 1 + 2 * (shell % 2);
                meta.push(GxtbKfockShellMetaF32 {
                    owner_local: [atom as u32, locals[atom]],
                    ao_range: [ao_shells.len() as u32, count as u32],
                    angular_pad: [0; 2],
                    reserved: [0; 2],
                });
                locals[atom] += 1;
                ao_shells.extend(std::iter::repeat_n(shell as u32, count));
            }
            let n = ao_shells.len();
            let overlap: Vec<f32> = (0..n * n)
                .map(|i| if i / n == i % n { 1.0 } else { 0.01 })
                .collect();
            let pair_prefactor: Vec<f32> = (0..shell_count * shell_count)
                .map(|i| if i % 5 == 1 { 0.0 } else { 1.0 })
                .collect();
            let shell_scales: Vec<[f32; 2]> = pair_prefactor.iter().enumerate()
                .map(|(i, &support)| [0.0, support * (((7 * i + 1) % 23) as f32 * 0.002 - 0.01)])
                .collect();
            let base = context.create_storage("local scalar test base", &overlap).unwrap();
            let resident = GxtbKfockResident::new(
                &context, &base, &overlap, &meta, &ao_shells, atom_count,
                max_local_shells, n, Some(&pair_prefactor),
            ).unwrap();
            context.write_buffer(&resident.shell_scales, 0, bytemuck::cast_slice(&shell_scales));
            let p: Vec<f32> = (0..n * n)
                .map(|i| ((i * 17 + 3) % 101) as f32 * 0.017 - 0.5).collect();
            let ps: Vec<f32> = (0..n * n)
                .map(|i| ((i * 13 + 7) % 97) as f32 * 0.011 - 0.4).collect();
            let sps: Vec<f32> = (0..n * n)
                .map(|i| ((i * 11 + 5) % 89) as f32 * 0.019 - 0.3).collect();
            let derivative: Vec<f32> = (0..max_local_shells * max_local_shells * meta.len())
                .map(|i| ((i * 5 + 2) % 31) as f32 * 0.003 - 0.02).collect();
            let rotational: Vec<f32> = (0..max_local_shells * meta.len())
                .map(|i| i as f32 * 0.001 - 0.01).collect();
            let p = context.create_storage("local scalar test P", &p).unwrap();
            let ps = context.create_storage("local scalar test PS", &ps).unwrap();
            let sps = context.create_storage("local scalar test SPS", &sps).unwrap();
            let derivative = context.create_storage("local scalar test derivative", &derivative).unwrap();
            let rotational = context.create_storage("local scalar test rotation", &rotational).unwrap();
            let reference = context.create_output::<f32>("direct scalar reference", meta.len()).unwrap();
            let actual = context.create_output::<f32>("fused scalar result", meta.len()).unwrap();
            let reference_onsite = context.create_output::<[f32; 4]>("separate onsite reference", n).unwrap();
            let actual_onsite = context.create_output::<[f32; 4]>("fused onsite result", n).unwrap();
            let accumulate_params = context.create_uniform("scalar accumulation test params",
                &KfockScalarParamsGpu {
                    n: n as u32, shell_count: shell_count as u32,
                    max_local_shells: max_local_shells as u32, nspin: 1,
                    spin_scale: 0.5, reserved0: 1.0, reserved1: 0.0, reserved2: 0.0,
                });
            let shell_groups = [div_ceil(shell_count as u32, 64), 1, 1];
            assert_eq!(resident.passes[3].workgroups, [2 * shell_groups[0], 1, 1]);
            assert_ne!(actual, actual_onsite);
            for phase in 0..2 {
                let scalar_params = if phase == 0 { &resident._scalar_params } else { &accumulate_params };
                let mut encoder = context.device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor::default());
                let mut bindings = vec![
                    (0, scalar_params), (1, &p), (2, &ps), (3, &sps),
                    (4, &derivative), (5, &rotational),
                    (6, &resident._shell_meta), (7, &reference),
                ];
                let reference_entry = if phase == 0 {
                    "gxtb_kfock_scalar_response_direct_main"
                } else {
                    bindings.push((8, &resident._atom_shells));
                    "gxtb_kfock_scalar_response_local_main"
                };
                context.encode_dispatch(&mut encoder, find_kernel(reference_entry).unwrap(),
                    &bindings, shell_groups);
                context.encode_dispatch(&mut encoder, find_kernel("gxtb_kfock_onsite_shell_main").unwrap(),
                    &[
                        (0, &resident._params), (3, &reference_onsite),
                        (4, &resident._shell_meta), (5, &resident.shell_scales),
                        (6, &resident._source_shells), (7, &p), (8, &ps), (9, &sps),
                    ], shell_groups);
                context.encode_dispatch(&mut encoder, find_kernel("gxtb_kfock_scalar_onsite_main").unwrap(),
                    &[
                        (0, scalar_params), (1, &p), (2, &ps), (3, &sps),
                        (4, &derivative), (5, &rotational), (6, &resident._shell_metadata),
                        (7, &actual), (8, &resident.shell_scales), (9, &actual_onsite),
                    ], [2 * shell_groups[0], 1, 1]);
                let bytes = meta.len() * size_of::<f32>();
                let (expected, result, expected_onsite, result_onsite) = context.begin_readback_many(
                    encoder, &[
                        (&reference, bytes), (&actual, bytes),
                        (&reference_onsite, 16 * n), (&actual_onsite, 16 * n),
                    ], "scalar and onsite fusion comparison",
                ).unwrap().wait_decode(|slices| Ok((
                    pod_vec_from_bytes::<f32>(slices[0], meta.len(), "scalar reference")?,
                    pod_vec_from_bytes::<f32>(slices[1], meta.len(), "scalar result")?,
                    pod_vec_from_bytes::<f32>(slices[2], 4 * n, "onsite reference")?,
                    pod_vec_from_bytes::<f32>(slices[3], 4 * n, "onsite result")?,
                ))).unwrap();
                assert!(expected.iter().any(|value| value.abs() > 1.0e-4));
                assert!(expected_onsite.iter().any(|value| value.abs() > 1.0e-4));
                for (label, expected, result) in [
                    ("scalar", expected.as_slice(), result.as_slice()),
                    ("onsite", expected_onsite.as_slice(), result_onsite.as_slice()),
                ] {
                    for (index, (&x, &y)) in expected.iter().zip(result).enumerate() {
                        assert_eq!(x.to_bits(), y.to_bits(),
                            "{label} atom_count={atom_count} shells={shell_count} phase={phase} index={index}");
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_transpose_product_preserves_depth_order_and_boundaries() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU adapter");
        for n in [1, 7, 16, 17, 31, 66, 132, 264, 528, 1024] {
            let left: Vec<f32> = (0..n * n)
                .map(|i| ((i * 37 + 11) % 257) as f32 / 127.3 - 1.0)
                .collect();
            let right: Vec<f32> = (0..n * n)
                .map(|i| ((i * 53 + 7) % 251) as f32 / 126.7 - 1.0)
                .collect();
            let reference = context
                .square_matmul_kernel_f32(&left, &right, n, "transpose_left_matmul_main", 8)
                .unwrap();
            let actual = context
                .square_matmul_kernel_f32(&left, &right, n, "transpose_left_matmul_tiled_main", 16)
                .unwrap();
            for (i, (&a, &b)) in actual.iter().zip(&reference).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "n={n}, element={i}");
            }
            for row in [0, n / 2, n - 1] {
                for col in [0, n / 2, n - 1] {
                    let mut expected = 0.0_f64;
                    let mut magnitude = 0.0_f64;
                    for k in 0..n {
                        let term = f64::from(left[k * n + row]) * f64::from(right[k * n + col]);
                        expected += term;
                        magnitude += term.abs();
                    }
                    let error = (f64::from(actual[row * n + col]) - expected).abs();
                    assert!(
                        error <= 4.0 * f64::from(f32::EPSILON) * magnitude.max(1.0),
                        "n={n}, ({row},{col}), error={error:e}"
                    );
                }
            }
            if std::env::var_os("TB_DEBUG_WEBGPU_MATMUL_BENCH").is_some() && n >= 66 {
                for (entry, tile) in [
                    ("transpose_left_matmul_main", 8),
                    ("transpose_left_matmul_tiled_main", 16),
                ] {
                    let time = context
                        .benchmark_square_matmul_resident_f32(&left, &right, n, entry, tile, 100)
                        .unwrap();
                    eprintln!(
                        "TRANSPOSE_BENCH n={n} kernel={entry} repetitions=100 mean_ms={:.6}",
                        time.as_secs_f64() * 10.0
                    );
                }
            }
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct KfockParamsGpu {
    n: u32,
    shell_count: u32,
    atom_count: u32,
    nspin: u32,
    spin_scale: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct KfockScalarParamsGpu {
    n: u32,
    shell_count: u32,
    max_local_shells: u32,
    nspin: u32,
    spin_scale: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub(crate) struct GxtbKfockShellMetaF32 {
    pub(crate) owner_local: [u32; 2],
    pub(crate) ao_range: [u32; 2],
    pub(crate) angular_pad: [u32; 2],
    pub(crate) reserved: [u32; 2],
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GxtbKfockDirectInputF32<'a> {
    pub(crate) density: &'a [f32],
    pub(crate) overlap: &'a [f32],
    pub(crate) invariant_scale: &'a [f32],
    pub(crate) local_correction_scale_fields: &'a [[f32; 2]],
    pub(crate) onsite_lambda: &'a [f32],
    pub(crate) shell_meta: &'a [GxtbKfockShellMetaF32],
    pub(crate) charge_derivative: &'a [f32],
    pub(crate) rotational_derivative: &'a [f32],
    pub(crate) atom_count: usize,
    pub(crate) max_local_shells: usize,
    pub(crate) nspin: usize,
    pub(crate) n: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbKfockDirectOutputF32 {
    pub(crate) fock: Vec<f32>,
    pub(crate) scalar_response: Vec<f32>,
    pub(crate) energy: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbKfockProductsF32 {
    pub(crate) density_overlap: Vec<f32>,
    pub(crate) overlap_density: Vec<f32>,
    pub(crate) half_overlap_density_overlap: Vec<f32>,
}

fn validate_square_inputs(left: &[f32], right: &[f32], n: usize) -> Result<usize> {
    let square = n.checked_mul(n).ok_or_else(|| {
        Error::InvalidInput("WebGPU square-matmul shape overflows usize".to_string())
    })?;
    if n == 0
        || left.len() != square
        || right.len() != square
        || !left.iter().chain(right).all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "WebGPU square matmul requires finite equally-sized square matrices".to_string(),
        ));
    }
    Ok(square)
}

#[inline]
fn square_matmul_entry_for_dimension(n: usize) -> &'static str {
    match n {
        0..=96 => "square_matmul_tiled_16x16_main",
        97..=256 => "square_matmul_tiled_16x8_main",
        _ => "square_matmul_tiled_main",
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn complete_fock_kernel_uses_upper_triangle_and_writes_exact_symmetry() {
    let context =
        WebGpuContext::request_blocking().expect("native GPU required for Fock boundary test");
    let n = 3;
    let base = [
        2.0_f32,
        0.5,
        -0.25,
        f32::NAN,
        3.0,
        0.125,
        f32::NAN,
        f32::NAN,
        4.0,
    ];
    let raw = [
        0.5_f32,
        0.25,
        0.125,
        f32::NAN,
        -0.5,
        0.5,
        f32::NAN,
        f32::NAN,
        0.25,
    ];
    let overlap = [
        1.0_f32,
        0.25,
        0.125,
        f32::NAN,
        1.0,
        0.5,
        f32::NAN,
        f32::NAN,
        1.0,
    ];
    let shells = [0_u32, 1, 1];
    let scalar = [0.25_f32, -0.125];
    let params = KfockParamsGpu {
        n: n as u32,
        shell_count: 2,
        atom_count: 2,
        nspin: 1,
        spin_scale: 0.5,
        reserved0: 0.0,
        reserved1: 0.0,
        reserved2: 0.0,
    };
    let parameters = context.create_uniform("test complete Fock parameters", &params);
    let base_buffer = context.create_storage("test base Fock", &base).unwrap();
    let raw_buffer = context.create_storage("test raw KFOCK", &raw).unwrap();
    let overlap_buffer = context.create_storage("test overlap", &overlap).unwrap();
    let shell_buffer = context.create_storage("test AO shells", &shells).unwrap();
    let scalar_buffer = context
        .create_storage("test scalar response", &scalar)
        .unwrap();
    let output = context
        .create_output::<f32>("test complete Fock", n * n)
        .unwrap();
    let mut encoder = context
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test upper-triangle complete Fock"),
        });
    context.encode_dispatch(
        &mut encoder,
        find_kernel("gxtb_scf_kfock_combine_main").unwrap(),
        &[
            (0, &parameters),
            (1, &base_buffer),
            (2, &raw_buffer),
            (3, &overlap_buffer),
            (4, &shell_buffer),
            (5, &scalar_buffer),
            (6, &output),
        ],
        [1, 1, 1],
    );
    let actual = context
        .begin_readback_many(
            encoder,
            &[(&output, n * n * size_of::<f32>())],
            "test complete Fock",
        )
        .unwrap()
        .wait_decode(|slices| pod_vec_from_bytes::<f32>(slices[0], n * n, "test complete Fock"))
        .unwrap();
    for row in 0..n {
        for col in 0..n {
            let i = row.min(col);
            let j = row.max(col);
            let index = i * n + j;
            let lowering =
                0.5 * overlap[index] * (scalar[shells[i] as usize] + scalar[shells[j] as usize]);
            assert_eq!(
                actual[row * n + col].to_bits(),
                (base[index] + raw[index] - lowering).to_bits()
            );
            assert_eq!(
                actual[row * n + col].to_bits(),
                actual[col * n + row].to_bits()
            );
        }
    }
}

#[cfg(test)]
#[test]
fn square_matmul_dimension_route_has_explicit_boundaries() {
    assert_eq!(
        square_matmul_entry_for_dimension(0),
        "square_matmul_tiled_16x16_main"
    );
    assert_eq!(
        square_matmul_entry_for_dimension(96),
        "square_matmul_tiled_16x16_main"
    );
    assert_eq!(
        square_matmul_entry_for_dimension(97),
        "square_matmul_tiled_16x8_main"
    );
    assert_eq!(
        square_matmul_entry_for_dimension(256),
        "square_matmul_tiled_16x8_main"
    );
    assert_eq!(
        square_matmul_entry_for_dimension(257),
        "square_matmul_tiled_main"
    );
}

fn square_params(n: usize) -> Result<MatrixParamsGpu> {
    Ok(MatrixParamsGpu {
        n: to_u32(n, "square-matmul dimension")?,
        m: to_u32(n, "square-matmul dimension")?,
        inner: 0,
        cols: 0,
        diagonal_floor: 0.0,
        reserved0: 0.0,
        reserved1: 0.0,
        reserved2: 0.0,
    })
}

fn validate_direct_kfock_input(input: GxtbKfockDirectInputF32<'_>) -> Result<(usize, usize)> {
    let square = input.n.checked_mul(input.n).ok_or_else(|| {
        Error::InvalidInput("direct KFOCK AO-square extent overflows usize".to_string())
    })?;
    let shell_count = input.shell_meta.len();
    let derivative_len = input
        .max_local_shells
        .checked_mul(input.max_local_shells)
        .and_then(|value| value.checked_mul(shell_count))
        .ok_or_else(|| {
            Error::InvalidInput("direct KFOCK charge-derivative extent overflows usize".to_string())
        })?;
    let rotational_len = input
        .max_local_shells
        .checked_mul(shell_count)
        .ok_or_else(|| {
            Error::InvalidInput(
                "direct KFOCK rotational-derivative extent overflows usize".to_string(),
            )
        })?;
    if input.n == 0
        || shell_count == 0
        || input.atom_count == 0
        || input.max_local_shells == 0
        || !(1..=2).contains(&input.nspin)
        || input.density.len() != square
        || input.overlap.len() != square
        || input.invariant_scale.len() != square
        || input.local_correction_scale_fields.len() != square
        || input.onsite_lambda.len() != square
        || input.charge_derivative.len() != derivative_len
        || input.rotational_derivative.len() != rotational_len
    {
        return Err(Error::InvalidInput(
            "direct WebGPU KFOCK inputs have inconsistent extents".to_string(),
        ));
    }
    if !input
        .density
        .iter()
        .chain(input.overlap)
        .chain(input.invariant_scale)
        .chain(input.local_correction_scale_fields.iter().flatten())
        .chain(input.onsite_lambda)
        .chain(input.charge_derivative)
        .chain(input.rotational_derivative)
        .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "direct WebGPU KFOCK inputs must be finite".to_string(),
        ));
    }
    for (shell, meta) in input.shell_meta.iter().enumerate() {
        let atom = meta.owner_local[0] as usize;
        let local = meta.owner_local[1] as usize;
        let start = meta.ao_range[0] as usize;
        let count = meta.ao_range[1] as usize;
        if atom >= input.atom_count
            || local >= input.max_local_shells
            || count == 0
            || start.checked_add(count).is_none_or(|end| end > input.n)
        {
            return Err(Error::InvalidInput(format!(
                "direct KFOCK shell metadata {shell} is out of range"
            )));
        }
    }
    Ok((square, shell_count))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GxtbKfockDynamicInputF32<'a> {
    /// The only AO-square host input that changes after the orbital update.
    /// Charge-dependent coefficient fields are regenerated on-device from the
    /// resident shell state, while overlap and derivative tables remain resident.
    pub(crate) density: &'a [f32],
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum KfockPairBase<'a> {
    Host(&'a [[f32;2]]),
    Device(&'a wgpu::Buffer),
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct GxtbKfockResidentCoefficientInputF32<'a> {
    pub(crate) pair_base_sp: KfockPairBase<'a>,
    pub(crate) pair_prefactor: &'a [f32],
    pub(crate) ao_shell: &'a [u32],
    pub(crate) ao_coefficients: &'a [[f32; 2]],
    pub(crate) charge_derivative: &'a [f32],
    pub(crate) rotational_derivative: &'a [f32],
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbKfockResidentCoefficientOutputF32 {
    pub(crate) invariant_scale: Vec<f32>,
    pub(crate) local_correction_scale_fields: Vec<[f32; 2]>,
    pub(crate) onsite_lambda: Vec<f32>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct KfockCoefficientParamsGpu {
    n: u32,
    shell_count: u32,
    reserved0: u32,
    reserved1: u32,
}

struct KfockResidentPass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    workgroups: [u32; 3],
}

pub(super) struct GxtbKfockCoefficientResident {
    _params: wgpu::Buffer,
    _pair_base_sp: wgpu::Buffer,
    _pair_prefactor: wgpu::Buffer,
    _shell_coefficients: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    workgroups: [u32; 3],
}

// Energy pass indices are recorded when the resident graph is built.
pub(super) struct GxtbKfockResident {
    pub(super) n: usize,
    pub(super) shell_count: usize,
    atom_count: usize,
    max_local_shells: usize,
    _params: wgpu::Buffer,
    _params_accumulate: Option<wgpu::Buffer>,
    _scalar_params: wgpu::Buffer,
    _scalar_params_accumulate: Option<wgpu::Buffer>,
    _matrix_params: wgpu::Buffer,
    density: wgpu::Buffer,
    _density_beta: Option<wgpu::Buffer>,
    _overlap: wgpu::Buffer,
    _overlap_tiles: wgpu::Buffer,
    _overlap_counts: wgpu::Buffer,
    invariant_scale: wgpu::Buffer,
    // Response kernels borrow the accepted coefficient generation directly.
    pub(super) shell_scales: wgpu::Buffer,
    _shell_metadata: wgpu::Buffer,
    #[cfg(test)]
    _shell_meta: wgpu::Buffer,
    #[cfg(test)]
    _atom_shells: wgpu::Buffer,
    #[cfg(test)]
    _source_shells: wgpu::Buffer,
    charge_derivative: wgpu::Buffer,
    rotational_derivative: wgpu::Buffer,
    pub(super) ao_to_shell: wgpu::Buffer,
    _density_overlap: wgpu::Buffer,
    _overlap_density_overlap: wgpu::Buffer,
    _product_source: wgpu::Buffer,
    _overlap_density_terms: wgpu::Buffer,
    _sandwiched_density_terms: wgpu::Buffer,
    _onsite_vectors: wgpu::Buffer,
    _overlap_product_source: wgpu::Buffer,
    _source_accumulator: wgpu::Buffer,
    _source_overlap: wgpu::Buffer,
    _raw_fock: wgpu::Buffer,
    _raw_fock_beta: Option<wgpu::Buffer>,
    pub(super) scalar_response: wgpu::Buffer,
    pub(super) energy: wgpu::Buffer,
    pub(super) combined_fock: wgpu::Buffer,
    pub(super) combined_fock_beta: Option<wgpu::Buffer>,
    passes: Vec<KfockResidentPass>,
    energy_pass: usize,
    beta_energy_pass: Option<usize>,
}

// The prepared geometry owns both parts; every spin and SCF graph reuses them.
#[derive(Clone)]
pub(super) struct KfockOverlapSupport {
    tiles: wgpu::Buffer,
    counts: wgpu::Buffer,
}

pub(super) fn kfock_overlap_support(
    context: &WebGpuContext,
    n: usize,
    packed: &[u32],
) -> Result<KfockOverlapSupport> {
    let counts = kfock_overlap_counts(packed, n)?;
    Ok(KfockOverlapSupport {
        tiles: context.create_storage("resident KFOCK overlap support", packed)?,
        counts: context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("resident KFOCK overlap counts"),
            contents: bytemuck::cast_slice(&counts),
            usage: wgpu::BufferUsages::UNIFORM,
        }),
    })
}

fn kfock_overlap_counts(packed: &[u32], n: usize) -> Result<Vec<u32>> {
    let square = n.checked_mul(n).ok_or_else(|| {
        Error::InvalidInput("resident KFOCK AO-square extent overflows usize".into())
    })?;
    // Existing AO indexing requires N² to fit u32: at most 4,096 tiles.
    // Each word packs column/row counts and tail flags in separate 16-bit fields.
    to_u32(square, "resident KFOCK AO-square")?;
    let tiles = n.div_ceil(16);
    let mut counts = vec![0u32; 4096];
    for orientation in 0..2 {
        for outer in 0..tiles {
            let offset = orientation * 2 * tiles + 2 * outer;
            let begin = packed[offset];
            let end = packed[offset + 1];
            let tail = n % 16 != 0 && begin < end
                && packed[end as usize - 1] >> 12 == tiles as u32;
            let total: u32 = packed[begin as usize..end as usize].iter()
                .map(|&run| (run >> 12) - (run & 0xfff)).sum();
            let complete = total - u32::from(tail);
            counts[outer] |= (complete | (u32::from(tail) << 13)) << (16 * orientation);
        }
    }
    Ok(counts)
}

// Every overlap product uses the same exact-support directory. Column and row
// descriptors are distinct, including for diagnostic nonsymmetric overlaps.
fn kfock_sparse_overlap_tiles(overlap: &[f32], n: usize) -> Result<Vec<u32>> {
    if n.checked_mul(n) != Some(overlap.len()) {
        return Err(Error::InvalidInput("KFOCK overlap shape mismatch".into()));
    }
    let tiles = n.div_ceil(16);
    let mut active = vec![false; tiles * tiles];
    for row in 0..tiles {
        for col in 0..tiles {
            active[row * tiles + col] = (row * 16..((row + 1) * 16).min(n)).any(|i| {
                overlap[i * n + col * 16..i * n + ((col + 1) * 16).min(n)]
                    .iter().any(|&value| value != 0.0)
            });
        }
    }
    kfock_pack_overlap_tiles(n, |row, col| active[row * tiles + col])
}

// The integral producer leaves every absent tile exactly zero. Consume its
// directory directly; no temporary mask, density scan, or selection is needed.
pub(super) fn kfock_sparse_integral_tiles(
    integral: &super::gxtb_prepared::integral_tiles::IntegralTiles,
) -> Result<Vec<u32>> {
    kfock_pack_overlap_tiles(integral.n,
        |row, col| integral.offsets[row * integral.tiles_per_row + col] != 0)
}

pub(super) fn kfock_full_overlap_tiles(n: usize) -> Result<Vec<u32>> {
    let tiles = n.div_ceil(16);
    if tiles == 0 { return Ok(Vec::new()); }
    if tiles > 4096 {
        return Err(Error::InvalidInput("KFOCK run extent exceeds AO indexing capacity".into()));
    }
    let start = to_u32(4 * tiles, "KFOCK full tile list start")?;
    let end = start + 1;
    let mut packed = Vec::with_capacity(4 * tiles + 1);
    for _ in 0..2 * tiles {
        packed.extend_from_slice(&[start, end]);
    }
    packed.push((tiles as u32) << 12);
    Ok(packed)
}

fn kfock_pack_overlap_tiles(n: usize, active: impl Fn(usize, usize) -> bool) -> Result<Vec<u32>> {
    let tiles = n.div_ceil(16);
    if tiles > 4096 {
        return Err(Error::InvalidInput("KFOCK run extent exceeds AO indexing capacity".into()));
    }
    // Each payload word packs a maximal run: first12 bits, exclusive end13 bits.
    // Adjacent equal supports reuse their list; dense support needs one run.
    let mut packed = Vec::with_capacity(6 * tiles);
    packed.resize(4 * tiles, 0u32);
    let mut previous: Option<(usize, usize)> = None;
    for orientation in 0..2 {
        for outer in 0..tiles {
            let start = packed.len();
            let mut run_start = None;
            for inner in 0..tiles {
                let (row, col) = if orientation == 0 { (inner, outer) } else { (outer, inner) };
                if active(row, col) {
                    if run_start.is_none() { run_start = Some(inner); }
                } else if let Some(first) = run_start.take() {
                    packed.push(first as u32 | ((inner as u32) << 12));
                }
            }
            if let Some(first) = run_start {
                packed.push(first as u32 | ((tiles as u32) << 12));
            }
            let end = packed.len();
            let span = if let Some((old_start, old_end)) = previous {
                if packed[old_start..old_end] == packed[start..end] {
                    packed.truncate(start);
                    (old_start, old_end)
                } else { (start, end) }
            } else { (start, end) };
            let offset = orientation * 2 * tiles + 2 * outer;
            packed[offset] = to_u32(span.0, "KFOCK tile list start")?;
            packed[offset + 1] = to_u32(span.1, "KFOCK tile list end")?;
            previous = Some(span);
        }
    }
    Ok(packed)
}

#[cfg(test)]
fn kfock_overlap_tile_count(packed: &[u32], n: usize) -> usize {
    (0..n.div_ceil(16)).map(|col| {
        packed[packed[2 * col] as usize..packed[2 * col + 1] as usize].iter()
            .map(|&run| ((run >> 12) - (run & 0xfff)) as usize).sum::<usize>()
    }).sum()
}

fn resident_bind_group(
    context: &WebGpuContext,
    label: &'static str,
    pipeline: &wgpu::ComputePipeline,
    bindings: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let layout = pipeline.get_bind_group_layout(0);
    let entries = bindings
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect::<Vec<_>>();
    context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &layout,
            entries: &entries,
        })
}

fn resident_kfock_pass(
    context: &WebGpuContext,
    entry_point: &'static str,
    bindings: &[(u32, &wgpu::Buffer)],
    workgroups: [u32; 3],
) -> Result<KfockResidentPass> {
    let pipeline = context.pipeline(find_kernel(entry_point)?);
    let bind_group = resident_bind_group(context, entry_point, &pipeline, bindings);
    Ok(KfockResidentPass {
        pipeline,
        bind_group,
        workgroups,
    })
}

impl GxtbKfockCoefficientResident {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        context: &WebGpuContext,
        shell_state: &wgpu::Buffer,
        invariant_scale: &wgpu::Buffer,
        shell_scales: &wgpu::Buffer,
        input: GxtbKfockResidentCoefficientInputF32<'_>,
        n: usize,
        shell_count: usize,
    ) -> Result<Self> {
        let shell_square = shell_count.checked_mul(shell_count).ok_or_else(|| {
            Error::InvalidInput("resident KFOCK coefficient shell-square overflows usize".into())
        })?;
        if n == 0
            || shell_count == 0
            || match input.pair_base_sp {
                KfockPairBase::Host(values)=>values.len()!=shell_square||values.iter().flatten().any(|v|!v.is_finite()),
                KfockPairBase::Device(buffer)=>buffer.size()!=8*shell_square as u64||!buffer.usage().contains(wgpu::BufferUsages::STORAGE),
            }
            || input.pair_prefactor.len() != shell_square
            || input.ao_shell.len() != n
            || input.ao_coefficients.len() != n
            || input
                .ao_shell
                .iter()
                .any(|&shell| shell as usize >= shell_count)
            || !input.pair_prefactor.iter()
                .chain(input.ao_coefficients.iter().flatten())
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "resident KFOCK coefficient inputs are inconsistent or non-finite".to_string(),
            ));
        }
        let params = KfockCoefficientParamsGpu {
            n: to_u32(n, "resident KFOCK coefficient AO dimension")?,
            shell_count: to_u32(shell_count, "resident KFOCK coefficient shell dimension")?,
            reserved0: 0,
            reserved1: 0,
        };
        let mut shell_coefficients = vec![[f32::NAN; 2]; shell_count];
        for (&shell, &values) in input.ao_shell.iter().zip(input.ao_coefficients) {
            let entry = &mut shell_coefficients[shell as usize];
            if entry[0].is_finite() && *entry != values {
                return Err(Error::InvalidInput("KFOCK coefficients differ within a shell".into()));
            }
            *entry = values;
        }
        if shell_coefficients.iter().any(|entry| !entry[0].is_finite()) {
            return Err(Error::InvalidInput("KFOCK coefficient shell has no AOs".into()));
        }
        let params_buffer = context.create_uniform("resident KFOCK coefficient params", &params);
        let pair_base_sp=match input.pair_base_sp {
            KfockPairBase::Host(values)=>context.create_storage("resident KFOCK coefficient pair base/SP",values)?,
            KfockPairBase::Device(buffer)=>buffer.clone(),
        };
        let pair_prefactor = context.create_geometry_static_storage_with(
            "resident KFOCK coefficient pair prefactor",
            bytemuck::cast_slice(input.pair_prefactor),
            input.pair_prefactor.len(),
            || Ok(input.pair_prefactor.to_vec()),
        )?;
        let shell_coefficients =
            context.create_storage("resident KFOCK shell coefficients", &shell_coefficients)?;
        let pipeline = context.pipeline(find_kernel("gxtb_kfock_coefficients_resident_main")?);
        let bind_group = resident_bind_group(
            context,
            "resident KFOCK coefficient regeneration",
            &pipeline,
            &[
                (0, &params_buffer),
                (1, shell_state),
                (2, &pair_base_sp),
                (3, &pair_prefactor),
                (4, &shell_coefficients),
                (5, invariant_scale),
                (6, shell_scales),
            ],
        );
        Ok(Self {
            _params: params_buffer,
            _pair_base_sp: pair_base_sp,
            _pair_prefactor: pair_prefactor,
            _shell_coefficients: shell_coefficients,
            pipeline,
            bind_group,
            workgroups: linear_workgroups_2d(div_ceil(
                to_u32(shell_square, "resident KFOCK coefficient shell-square")?,
                64,
            )),
        })
    }

    pub(super) fn append_dispatches(&self, target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.push(self.workgroups.into());
    }

    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        cursor.dispatch(pass, self.workgroups);
        context.telemetry.record_dispatch();
    }

    pub(super) fn encode_in_pass(&self, context: &WebGpuContext, pass: &mut wgpu::ComputePass<'_>) {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_in_pass_with_cursor(context, pass, &mut cursor);
    }

    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident KFOCK coefficient regeneration"),
            ..Default::default()
        });
        self.encode_in_pass_with_cursor(context, &mut pass, cursor);
    }

    pub(super) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_with_cursor(context, encoder, &mut cursor);
    }
}

impl GxtbKfockResident {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        context: &WebGpuContext,
        base_fock: &wgpu::Buffer,
        overlap_values: &[f32],
        shell_meta_values: &[GxtbKfockShellMetaF32],
        ao_to_shell_values: &[u32],
        atom_count: usize,
        max_local_shells: usize,
        n: usize,
        pair_prefactor: Option<&[f32]>,
    ) -> Result<Self> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("resident KFOCK AO-square extent overflows usize".to_string())
        })?;
        let density =
            context.create_storage_mutable("resident KFOCK density", &vec![0.0_f32; square])?;
        Self::new_with_density(
            context,
            base_fock,
            &density,
            overlap_values,
            shell_meta_values,
            ao_to_shell_values,
            atom_count,
            max_local_shells,
            n,
            pair_prefactor,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_density(
        context: &WebGpuContext,
        base_fock: &wgpu::Buffer,
        density: &wgpu::Buffer,
        overlap_values: &[f32],
        shell_meta_values: &[GxtbKfockShellMetaF32],
        ao_to_shell_values: &[u32],
        atom_count: usize,
        max_local_shells: usize,
        n: usize,
        pair_prefactor: Option<&[f32]>,
    ) -> Result<Self> {
        if n.checked_mul(n) != Some(overlap_values.len())
            || !overlap_values.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "resident KFOCK overlap is invalid".into(),
            ));
        }
        let overlap = context.create_storage("resident KFOCK overlap", overlap_values)?;
        let overlap_tiles = kfock_overlap_support(
            context, n, &kfock_sparse_overlap_tiles(overlap_values, n)?)?;
        Self::new_with_spin_buffers(
            context,
            base_fock,
            None,
            density,
            None,
            &overlap,
            shell_meta_values,
            ao_to_shell_values,
            atom_count,
            max_local_shells,
            n,
            pair_prefactor,
            overlap_tiles,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_buffers(
        context: &WebGpuContext,
        base_fock: &wgpu::Buffer,
        density: &wgpu::Buffer,
        overlap: &wgpu::Buffer,
        shell_meta_values: &[GxtbKfockShellMetaF32],
        ao_to_shell_values: &[u32],
        atom_count: usize,
        max_local_shells: usize,
        n: usize,
        pair_prefactor: Option<&[f32]>,
    ) -> Result<Self> {
        Self::new_with_spin_buffers(
            context,
            base_fock,
            None,
            density,
            None,
            overlap,
            shell_meta_values,
            ao_to_shell_values,
            atom_count,
            max_local_shells,
            n,
            pair_prefactor,
            kfock_overlap_support(context, n, &kfock_full_overlap_tiles(n)?)?,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_spin_buffers(
        context: &WebGpuContext,
        base_fock: &wgpu::Buffer,
        beta_base_fock: Option<&wgpu::Buffer>,
        density: &wgpu::Buffer,
        density_beta: Option<&wgpu::Buffer>,
        overlap: &wgpu::Buffer,
        shell_meta_values: &[GxtbKfockShellMetaF32],
        ao_to_shell_values: &[u32],
        atom_count: usize,
        max_local_shells: usize,
        n: usize,
        pair_prefactor: Option<&[f32]>,
        overlap_support: KfockOverlapSupport,
    ) -> Result<Self> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("resident KFOCK AO-square extent overflows usize".to_string())
        })?;
        let shell_count = shell_meta_values.len();
        let derivative_len = max_local_shells
            .checked_mul(max_local_shells)
            .and_then(|value| value.checked_mul(shell_count))
            .ok_or_else(|| {
                Error::InvalidInput("resident KFOCK derivative extent overflows usize".to_string())
            })?;
        let rotational_len = max_local_shells.checked_mul(shell_count).ok_or_else(|| {
            Error::InvalidInput(
                "resident KFOCK rotational derivative extent overflows usize".to_string(),
            )
        })?;
        let nspin = if density_beta.is_some() { 2 } else { 1 };
        if n == 0
            || atom_count == 0
            || shell_count == 0
            || max_local_shells == 0
            || overlap.size() != (square * size_of::<f32>()) as u64
            || density.size() != (square * size_of::<f32>()) as u64
            || base_fock.size() != (square * size_of::<f32>()) as u64
            || beta_base_fock.is_some() != density_beta.is_some()
            || beta_base_fock
                .is_some_and(|buf| buf.size() != (square * size_of::<f32>()) as u64)
            || density_beta
                .is_some_and(|buf| buf.size() != (square * size_of::<f32>()) as u64)
            || ao_to_shell_values.len() != n
            || ao_to_shell_values
                .iter()
                .any(|&shell| shell as usize >= shell_count)
        {
            return Err(Error::InvalidInput(
                "resident KFOCK static inputs are inconsistent".to_string(),
            ));
        }
        let mut covered = 0usize;
        for (shell, meta) in shell_meta_values.iter().enumerate() {
            let atom = meta.owner_local[0] as usize;
            let local = meta.owner_local[1] as usize;
            let start = meta.ao_range[0] as usize;
            let count = meta.ao_range[1] as usize;
            if atom >= atom_count
                || local >= max_local_shells
                || count == 0
                || start.checked_add(count).is_none_or(|end| end > n)
                || ao_to_shell_values[start..start + count].iter().any(|&owner| owner as usize != shell)
            {
                return Err(Error::InvalidInput(format!(
                    "resident KFOCK shell metadata {shell} is out of range"
                )));
            }
            covered += count;
        }
        if covered != n {
            return Err(Error::InvalidInput("resident KFOCK shell ranges must cover every AO".into()));
        }
        let KfockOverlapSupport { tiles: overlap_tiles, counts: overlap_counts } = overlap_support;
        let spin_scale = if nspin == 1 { 0.5_f32 } else { 1.0_f32 };
        let params = KfockParamsGpu {
            n: to_u32(n, "resident KFOCK AO dimension")?,
            shell_count: to_u32(shell_count, "resident KFOCK shell count")?,
            atom_count: to_u32(atom_count, "resident KFOCK atom count")?,
            nspin: nspin as u32,
            spin_scale,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let scalar_params = KfockScalarParamsGpu {
            n: params.n,
            shell_count: params.shell_count,
            max_local_shells: to_u32(max_local_shells, "resident KFOCK local-shell extent")?,
            nspin: nspin as u32,
            spin_scale,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let matrix_params = square_params(n)?;
        let params_buffer = context.create_uniform("resident KFOCK params", &params);
        let params_accumulate = (nspin == 2).then(|| {
            context.create_uniform(
                "resident KFOCK accumulate params",
                &KfockParamsGpu {
                    reserved1: 1.0,
                    ..params
                },
            )
        });
        let scalar_params_buffer =
            context.create_uniform("resident KFOCK scalar params", &scalar_params);
        let scalar_params_accumulate = (nspin == 2).then(|| {
            context.create_uniform(
                "resident KFOCK scalar accumulate params",
                &KfockScalarParamsGpu {
                    reserved0: 1.0,
                    ..scalar_params
                },
            )
        });
        let matrix_params_buffer =
            context.create_uniform("resident KFOCK matrix params", &matrix_params);
        let density = density.clone();
        let density_beta = density_beta.cloned();
        let overlap = overlap.clone();
        // The resident coefficient kernel covers every shell pair before
        // the first KFOCK consumer, so these outputs need no host zero fill.
        let shell_square = shell_count.checked_mul(shell_count)
            .ok_or_else(|| Error::InvalidInput("KFOCK shell-square overflow".into()))?;
        // A zero prefactor stays zero for every SCF charge. Store source shells
        // in AO order to retain the original FMA order within each contraction.
        if pair_prefactor.is_some_and(|p| p.len() != shell_square) {
            return Err(Error::InvalidInput("invalid KFOCK shell-pair support".into()));
        }
        let mut source_order: Vec<_> = (0..shell_count).collect();
        source_order.sort_unstable_by_key(|&s| shell_meta_values[s].ao_range[0]);
        let mut source_shells = vec![0u32; shell_count + 1];
        for row in 0..shell_count {
            source_shells[row] = to_u32(source_shells.len(), "KFOCK shell support")?;
            source_shells.extend(source_order.iter().copied()
                .filter(|&col| pair_prefactor.is_none_or(|p| p[row * shell_count + col] != 0.0))
                .map(|col| col as u32));
        }
        source_shells[shell_count] = to_u32(source_shells.len(), "KFOCK shell support")?;
        let invariant_scale =
            context.create_output::<f32>("resident KFOCK invariant scale", shell_square)?;
        let shell_scales = context.create_output::<[f32; 2]>("resident KFOCK SP scale and Lambda", shell_square)?;
        // Preserve global shell order within each atom, including interleaved owners.
        let mut atom_shells = vec![0_u32; atom_count + 1];
        for meta in shell_meta_values {
            atom_shells[meta.owner_local[0] as usize + 1] += 1;
        }
        atom_shells[0] = to_u32(atom_count + 1, "KFOCK atom-shell offsets")?;
        for atom in 1..=atom_count {
            atom_shells[atom] = atom_shells[atom]
                .checked_add(atom_shells[atom - 1])
                .ok_or_else(|| {
                    Error::InvalidInput("KFOCK atom-shell extent overflows u32".to_string())
                })?;
        }
        let mut shell_order: Vec<u32> = (0..params.shell_count).collect();
        shell_order.sort_unstable_by_key(|&shell| {
            (shell_meta_values[shell as usize].owner_local[0], shell)
        });
        atom_shells.extend_from_slice(&shell_order);
        // One immutable arena replaces three bindings without changing any
        // shell or CSR index order. The header stores offsets in u32 words.
        let mut shell_metadata = vec![3_u32, 0, 0];
        shell_metadata.extend_from_slice(bytemuck::cast_slice(shell_meta_values));
        shell_metadata[1] = to_u32(shell_metadata.len(), "KFOCK atom metadata offset")?;
        shell_metadata.extend_from_slice(&atom_shells);
        shell_metadata[2] = to_u32(shell_metadata.len(), "KFOCK source metadata offset")?;
        shell_metadata.extend_from_slice(&source_shells);
        to_u32(shell_metadata.len(), "KFOCK packed metadata extent")?;
        let shell_metadata =
            context.create_storage("resident KFOCK packed shell metadata", &shell_metadata)?;
        // Separate metadata is retained only for unchanged shader oracles.
        #[cfg(test)]
        let shell_meta =
            context.create_storage("reference KFOCK shell metadata", shell_meta_values)?;
        #[cfg(test)]
        let atom_shells =
            context.create_storage("reference KFOCK atom-shell indices", &atom_shells)?;
        #[cfg(test)]
        let source_shells =
            context.create_storage("reference KFOCK onsite source shells", &source_shells)?;
        let charge_derivative = context.create_storage_mutable(
            "resident KFOCK charge derivative",
            &vec![0.0_f32; derivative_len],
        )?;
        let rotational_derivative = context.create_storage_mutable(
            "resident KFOCK rotational derivative",
            &vec![0.0_f32; rotational_len],
        )?;
        let ao_to_shell =
            context.create_storage("resident KFOCK AO-to-shell", ao_to_shell_values)?;

        let density_overlap = context.create_output::<f32>("resident KFOCK P*S", square)?;
        let overlap_density_overlap =
            context.create_output::<f32>("resident KFOCK S*P*S", square)?;
        let product_source =
            context.create_output::<f32>("resident KFOCK invariant source", square)?;
        let overlap_density_terms =
            context.create_output::<f32>("resident KFOCK cluster 1", square)?;
        let sandwiched_density_terms =
            context.create_output::<f32>("resident KFOCK cluster 2", square)?;
        let onsite_vectors =
            context.create_output::<[f32; 4]>("resident KFOCK onsite vectors", n)?;
        // Five physical planes implement ten logical values. Scalar response
        // must consume P*S and S*P*S before the late exchange products begin.
        // Each reuse is between dispatches, never a GEMM input/output alias:
        // A: P*S -> S*source; B: S*P*S -> accumulator -> complete Fock;
        // C: product source -> source*S; D: cluster 1 -> raw Fock;
        // E: cluster 2 survives through finalization.
        let overlap_product_source = density_overlap.clone();
        let source_accumulator = overlap_density_overlap.clone();
        let source_overlap = product_source.clone();
        let raw_fock = overlap_density_terms.clone();
        let raw_fock_beta = if nspin == 2 {
            Some(context.create_output::<f32>("resident KFOCK beta raw Fock", square)?)
        } else {
            None
        };
        let scalar_response =
            context.create_output::<f32>("resident KFOCK scalar response", shell_count)?;
        let energy = context.create_output::<f32>("resident KFOCK energy", 2)?;
        let combined_fock = overlap_density_overlap.clone();
        let combined_fock_beta = if nspin == 2 {
            Some(context.create_output::<f32>("resident KFOCK beta complete Fock", square)?)
        } else {
            None
        };

        let matrix_groups = [div_ceil(params.n, 16), div_ceil(params.n, 16), 1];
        let square_matmul_entry = "gxtb_kfock_sparse_right_main";
        let transpose_entry = "gxtb_kfock_sparse_transpose_right_main";
        let transpose_groups = matrix_groups;
        let square_groups = linear_workgroups_2d(div_ceil(
            to_u32(square, "resident KFOCK AO-square")?,
            64,
        ));
        let scalar_onsite_groups = linear_workgroups_2d(2 * div_ceil(params.shell_count, 64));
        let mut passes = Vec::with_capacity(if nspin == 2 { 17 } else { 8 });
        let mut push_spin_channel_passes = |channel_density: &wgpu::Buffer,
                                            channel_cluster1_and_raw: &wgpu::Buffer,
                                            channel_scalar_params: &wgpu::Buffer,
                                            channel_energy_params: &wgpu::Buffer,
                                            completion: Option<(&wgpu::Buffer, &wgpu::Buffer)>|
         -> Result<usize> {
            passes.push(resident_kfock_pass(
                context,
                square_matmul_entry,
                &[
                    (0, &matrix_params_buffer),
                    (1, channel_density),
                    (2, &overlap),
                    (5, &overlap_counts),
                    (6, &overlap_tiles),
                    (7, &density_overlap),
                ],
                matrix_groups,
            )?);
            passes.push(resident_kfock_pass(
                context,
                transpose_entry,
                &[
                    (0, &matrix_params_buffer),
                    (1, &density_overlap),
                    (2, &overlap),
                    (5, &overlap_counts),
                    (6, &overlap_tiles),
                    (7, &overlap_density_overlap),
                ],
                transpose_groups,
            )?);
            passes.push(resident_kfock_pass(
                context,
                "gxtb_kfock_hadamard_shell_main",
                &[
                    (0, &params_buffer),
                    (1, channel_density),
                    (2, &density_overlap),
                    (3, &overlap_density_overlap),
                    (4, &invariant_scale),
                    (6, &product_source),
                    (7, channel_cluster1_and_raw),
                    (8, &sandwiched_density_terms),
                    (10, &ao_to_shell),
                    (11, &shell_scales),
                ],
                square_groups,
            )?);
            // Both job families read only the early products and write separate
            // outputs. Their shared dispatch releases both product planes.
            passes.push(resident_kfock_pass(
                context,
                "gxtb_kfock_scalar_onsite_main",
                &[
                    (0, channel_scalar_params),
                    (1, channel_density),
                    (2, &density_overlap),
                    (3, &overlap_density_overlap),
                    (4, &charge_derivative),
                    (5, &rotational_derivative),
                    (6, &shell_metadata),
                    (7, &scalar_response),
                    (8, &shell_scales),
                    (9, &onsite_vectors),
                ],
                scalar_onsite_groups,
            )?);
            // Every dimension consumes the overlap product in registers.
            // The opaque rounding boundary preserves the stored-product epilogue.
            passes.push(resident_kfock_pass(
                context,
                "gxtb_kfock_sparse_source_main",
                &[
                    (0, &matrix_params_buffer),
                    (1, &overlap),
                    (2, &product_source),
                    (3, channel_cluster1_and_raw),
                    (4, &onsite_vectors),
                    (5, &overlap_counts),
                    (6, &overlap_tiles),
                    (7, &source_accumulator),
                ],
                matrix_groups,
            )?);
            passes.push(resident_kfock_pass(
                context,
                square_matmul_entry,
                &[
                    (0, &matrix_params_buffer),
                    (1, &source_accumulator),
                    (2, &overlap),
                    (5, &overlap_counts),
                    (6, &overlap_tiles),
                    (7, &source_overlap),
                ],
                matrix_groups,
            )?);
            // Complete lowering is ready only after the last physical channel
            // has accumulated scalar response. Its product scratch is now dead.
            let finalize = if let Some((channel_base, channel_complete)) = completion {
                resident_kfock_pass(
                    context,
                    "gxtb_kfock_finalize_complete_main",
                    &[
                        // Finalization uses the baseline physical-channel coefficients.
                        (0, &params_buffer),
                        (1, &sandwiched_density_terms),
                        (2, &source_overlap),
                        (3, &overlap),
                        (4, &onsite_vectors),
                        (5, channel_cluster1_and_raw),
                        (6, channel_base),
                        (7, &ao_to_shell),
                        (8, &scalar_response),
                        (9, channel_complete),
                    ],
                    square_groups,
                )
            } else {
                resident_kfock_pass(
                    context,
                    "gxtb_kfock_finalize_main",
                    &[
                        (0, &params_buffer),
                        (1, &sandwiched_density_terms),
                        (2, &source_overlap),
                        (3, &overlap),
                        (4, &onsite_vectors),
                        (5, channel_cluster1_and_raw),
                    ],
                    square_groups,
                )
            }?;
            passes.push(finalize);
            let channel_energy_pass = passes.len();
            passes.push(resident_kfock_pass(
                context,
                "gxtb_kfock_energy_pair_main",
                &[
                    (0, channel_energy_params),
                    (1, channel_cluster1_and_raw),
                    (2, channel_density),
                    (3, &energy),
                ],
                [1, 1, 1],
            )?);
            Ok(channel_energy_pass)
        };

        let energy_pass = push_spin_channel_passes(
            &density,
            &raw_fock,
            &scalar_params_buffer,
            &params_buffer,
            (nspin == 1).then_some((base_fock, &combined_fock)),
        )?;
        let beta_energy_pass = if let (
            Some(density_beta),
            Some(raw_fock_beta),
            Some(scalar_params_accumulate),
            Some(params_accumulate),
            Some(beta_base_fock),
            Some(combined_fock_beta),
        ) = (
            density_beta.as_ref(),
            raw_fock_beta.as_ref(),
            scalar_params_accumulate.as_ref(),
            params_accumulate.as_ref(),
            beta_base_fock,
            combined_fock_beta.as_ref(),
        ) {
            Some(push_spin_channel_passes(
                density_beta,
                raw_fock_beta,
                scalar_params_accumulate,
                params_accumulate,
                Some((beta_base_fock, combined_fock_beta)),
            )?)
        } else {
            None
        };
        if nspin == 2 {
            // Alpha completion waits for beta response and beta's last use of
            // the shared S*P*S/source-accumulator/complete-alpha plane.
            passes.push(resident_kfock_pass(
                context,
                "gxtb_scf_kfock_combine_main",
                &[
                    (0, &params_buffer),
                    (1, base_fock),
                    (2, &raw_fock),
                    (3, &overlap),
                    (4, &ao_to_shell),
                    (5, &scalar_response),
                    (6, &combined_fock),
                ],
                square_groups,
            )?);
        }

        Ok(Self {
            n,
            shell_count,
            atom_count,
            max_local_shells,
            _params: params_buffer,
            _params_accumulate: params_accumulate,
            _scalar_params: scalar_params_buffer,
            _scalar_params_accumulate: scalar_params_accumulate,
            _matrix_params: matrix_params_buffer,
            density,
            _density_beta: density_beta,
            _overlap: overlap,
            _overlap_tiles: overlap_tiles,
            _overlap_counts: overlap_counts,
            invariant_scale,
            shell_scales,
            _shell_metadata: shell_metadata,
            #[cfg(test)]
            _shell_meta: shell_meta,
            #[cfg(test)]
            _atom_shells: atom_shells,
            #[cfg(test)]
            _source_shells: source_shells,
            charge_derivative,
            rotational_derivative,
            ao_to_shell,
            _density_overlap: density_overlap,
            _overlap_density_overlap: overlap_density_overlap,
            _product_source: product_source,
            _overlap_density_terms: overlap_density_terms,
            _sandwiched_density_terms: sandwiched_density_terms,
            _onsite_vectors: onsite_vectors,
            _overlap_product_source: overlap_product_source,
            _source_accumulator: source_accumulator,
            _source_overlap: source_overlap,
            _raw_fock: raw_fock,
            _raw_fock_beta: raw_fock_beta,
            scalar_response,
            energy,
            combined_fock,
            combined_fock_beta,
            passes,
            energy_pass,
            beta_energy_pass,
        })
    }

    pub(super) fn density(&self) -> &wgpu::Buffer {
        &self.density
    }

    pub(super) fn complete_fock(&self) -> &wgpu::Buffer {
        &self.combined_fock
    }

    pub(super) fn complete_fock_beta(&self) -> Option<&wgpu::Buffer> {
        self.combined_fock_beta.as_ref()
    }

    pub(super) fn scalar_response(&self) -> &wgpu::Buffer {
        &self.scalar_response
    }

    pub(super) fn energy(&self) -> &wgpu::Buffer {
        &self.energy
    }

    pub(super) fn append_dispatches(&self, target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.extend(
            self.passes
                .iter()
                .map(|pass| ResidentDispatchIndirectArgs::from(pass.workgroups)),
        );
    }

    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident g-xTB KFOCK graph"),
            ..Default::default()
        });
        self.encode_passes_with_cursor(context, &mut pass, cursor);
    }

    pub(super) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_with_cursor(context, encoder, &mut cursor);
    }

    pub(super) fn prepare_resident_coefficients(
        &self,
        context: &WebGpuContext,
        shell_state: &wgpu::Buffer,
        input: GxtbKfockResidentCoefficientInputF32<'_>,
    ) -> Result<GxtbKfockCoefficientResident> {
        let derivative_len = self.max_local_shells * self.max_local_shells * self.shell_count;
        let rotational_len = self.max_local_shells * self.shell_count;
        if input.charge_derivative.len() != derivative_len
            || input.rotational_derivative.len() != rotational_len
            || !input
                .charge_derivative
                .iter()
                .chain(input.rotational_derivative)
                .all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "resident KFOCK static derivative inputs are inconsistent or non-finite"
                    .to_string(),
            ));
        }
        context.write_buffer(
            &self.charge_derivative,
            0,
            bytemuck::cast_slice(input.charge_derivative),
        );
        context.write_buffer(
            &self.rotational_derivative,
            0,
            bytemuck::cast_slice(input.rotational_derivative),
        );
        GxtbKfockCoefficientResident::new(
            context,
            shell_state,
            &self.invariant_scale,
            &self.shell_scales,
            input,
            self.n,
            self.shell_count,
        )
    }

    pub(super) fn matches(
        &self,
        n: usize,
        shell_count: usize,
        atom_count: usize,
        max_local_shells: usize,
    ) -> bool {
        self.n == n
            && self.shell_count == shell_count
            && self.atom_count == atom_count
            && self.max_local_shells == max_local_shells
    }

    pub(super) fn encode_uploads(
        &self,
        context: &WebGpuContext,
        belt: &mut wgpu::util::StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
        input: GxtbKfockDynamicInputF32<'_>,
    ) -> Result<()> {
        let square = self.n * self.n;
        if input.density.len() != square || !input.density.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "resident KFOCK density input is inconsistent or non-finite".to_string(),
            ));
        }
        context.encode_upload(
            belt,
            encoder,
            &self.density,
            0,
            bytemuck::cast_slice(input.density),
        )?;
        Ok(())
    }

    pub(super) fn encode_passes_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        for resident_pass in &self.passes {
            pass.set_pipeline(&resident_pass.pipeline);
            pass.set_bind_group(0, &resident_pass.bind_group, &[]);
            cursor.dispatch(pass, resident_pass.workgroups);
            context.telemetry.record_dispatch();
        }
    }

    pub(super) fn encode_bootstrap_fock_passes(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
    ) {
        for (index, resident_pass) in self.passes.iter().enumerate() {
            if index == self.energy_pass || Some(index) == self.beta_energy_pass {
                continue;
            }
            pass.set_pipeline(&resident_pass.pipeline);
            pass.set_bind_group(0, &resident_pass.bind_group, &[]);
            pass.dispatch_workgroups(
                resident_pass.workgroups[0],
                resident_pass.workgroups[1],
                resident_pass.workgroups[2],
            );
            context.telemetry.record_dispatch();
        }
    }

    pub(super) fn encode_passes(&self, context: &WebGpuContext, pass: &mut wgpu::ComputePass<'_>) {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_passes_with_cursor(context, pass, &mut cursor);
    }

    pub(super) fn encode_spin_overlap_trace(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<&wgpu::Buffer> {
        let density_beta = self._density_beta.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "resident spin overlap trace requires an unrestricted beta density buffer".into(),
            )
        })?;
        let n = to_u32(self.n, "resident KFOCK spin overlap trace AO dimension")?;
        let matrix_groups = [div_ceil(n, 16), div_ceil(n, 16), 1];
        let square_matmul_entry = square_matmul_entry_for_dimension(self.n);
        let pass_pa_s = resident_kfock_pass(
            context,
            square_matmul_entry,
            &[
                (0, &self._matrix_params),
                (1, &self.density),
                (2, &self._overlap),
                (7, &self._density_overlap),
            ],
            matrix_groups,
        )?;
        let pass_s_pb = resident_kfock_pass(
            context,
            square_matmul_entry,
            &[
                (0, &self._matrix_params),
                (1, &self._overlap),
                (2, density_beta),
                (7, &self._overlap_density_overlap),
            ],
            matrix_groups,
        )?;
        let pass_trace = resident_kfock_pass(
            context,
            "gxtb_kfock_energy_pair_main",
            &[
                (0, &self._params),
                (1, &self._density_overlap),
                (2, &self._overlap_density_overlap),
                (3, &self.energy),
            ],
            [1, 1, 1],
        )?;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident g-xTB spin overlap trace"),
            ..Default::default()
        });
        for resident_pass in [&pass_pa_s, &pass_s_pb, &pass_trace] {
            pass.set_pipeline(&resident_pass.pipeline);
            pass.set_bind_group(0, &resident_pass.bind_group, &[]);
            pass.dispatch_workgroups(
                resident_pass.workgroups[0],
                resident_pass.workgroups[1],
                resident_pass.workgroups[2],
            );
            context.telemetry.record_dispatch();
        }
        Ok(&self.energy)
    }
}

impl WebGpuContext {
    pub(crate) fn gxtb_kfock_direct_f32(
        &self,
        input: GxtbKfockDirectInputF32<'_>,
    ) -> Result<GxtbKfockDirectOutputF32> {
        let (square, shell_count) = validate_direct_kfock_input(input)?;
        let spin_scale = if input.nspin == 1 { 0.5_f32 } else { 1.0_f32 };
        let params = KfockParamsGpu {
            n: to_u32(input.n, "direct KFOCK AO dimension")?,
            shell_count: to_u32(shell_count, "direct KFOCK shell count")?,
            atom_count: to_u32(input.atom_count, "direct KFOCK atom count")?,
            nspin: to_u32(input.nspin, "direct KFOCK spin count")?,
            spin_scale,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let scalar_params = KfockScalarParamsGpu {
            n: params.n,
            shell_count: params.shell_count,
            max_local_shells: to_u32(input.max_local_shells, "direct KFOCK local-shell extent")?,
            nspin: params.nspin,
            spin_scale,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let matrix_params = square_params(input.n)?;
        let params_buffer = self.create_uniform("direct KFOCK params", &params);
        let scalar_params_buffer =
            self.create_uniform("direct KFOCK scalar-response params", &scalar_params);
        let matrix_params_buffer =
            self.create_uniform("direct KFOCK matrix params", &matrix_params);
        let density = self.create_storage("direct KFOCK density", input.density)?;
        let overlap = self.create_storage("direct KFOCK overlap", input.overlap)?;
        let invariant_scale =
            self.create_storage("direct KFOCK invariant scale", input.invariant_scale)?;
    let sp_scales: Vec<f32> = input
        .local_correction_scale_fields
        .iter()
        .map(|s| s[0])
        .collect();
    let local_correction_scale_fields =
        self.create_storage("direct KFOCK cluster-1 scales", &sp_scales)?;
    let ps_scales: Vec<f32> = input
        .local_correction_scale_fields
        .iter()
        .map(|s| 2.0 * s[1])
        .collect();
    let hadamard_lambda =
        self.create_storage("direct KFOCK cluster-1 PS scales", &ps_scales)?;
    let onsite_lambda =
        self.create_storage("direct KFOCK onsite Lambda", input.onsite_lambda)?;
        let shell_meta = self.create_storage("direct KFOCK shell metadata", input.shell_meta)?;
        let charge_derivative =
            self.create_storage("direct KFOCK charge derivative", input.charge_derivative)?;
        let rotational_derivative = self.create_storage(
            "direct KFOCK rotational derivative",
            input.rotational_derivative,
        )?;

        let density_overlap = self.create_output::<f32>("direct KFOCK P*S", square)?;
        let overlap_density_overlap = self.create_output::<f32>("direct KFOCK S*P*S", square)?;
        let product_source =
            self.create_output::<f32>("direct KFOCK invariant product source", square)?;
        let overlap_density_terms = self.create_output::<f32>("direct KFOCK cluster 1", square)?;
        let sandwiched_density_terms =
            self.create_output::<f32>("direct KFOCK cluster 2", square)?;
        let source_vectors =
            self.create_output::<[f32; 4]>("direct KFOCK source vectors", input.n)?;
        let onsite_vectors =
            self.create_output::<[f32; 4]>("direct KFOCK onsite vectors", input.n)?;
        let overlap_product_source =
            self.create_output::<f32>("direct KFOCK S*product source", square)?;
        let source_accumulator =
            self.create_output::<f32>("direct KFOCK source accumulator", square)?;
        let source_overlap = self.create_output::<f32>("direct KFOCK source*overlap", square)?;
        let fock = self.create_output::<f32>("direct KFOCK final cache", square)?;
        let scalar_response =
            self.create_output::<f32>("direct KFOCK scalar response", shell_count)?;
        let energy = self.create_output::<f32>("direct KFOCK energy", 1)?;

        let matrix_groups = [div_ceil(params.n, 16), div_ceil(params.n, 16), 1];
        let square_matmul_entry = square_matmul_entry_for_dimension(params.n as usize);
        let transpose_groups = [div_ceil(params.n, 8), div_ceil(params.n, 8), 1];
        let square_groups = linear_workgroups_2d(div_ceil(
            to_u32(square, "direct KFOCK AO-square")?,
            64,
        ));
        let ao_groups = [div_ceil(params.n, 64), 1, 1];
        let shell_groups = [div_ceil(params.shell_count, 64), 1, 1];
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("complete direct g-xTB KFOCK graph"),
            });
        self.encode_dispatch(
            &mut encoder,
            find_kernel(square_matmul_entry)?,
            &[
                (0, &matrix_params_buffer),
                (1, &density),
                (2, &overlap),
                (7, &density_overlap),
            ],
            matrix_groups,
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("transpose_left_matmul_main")?,
            &[
                (0, &matrix_params_buffer),
                (1, &density_overlap),
                (2, &overlap),
                (7, &overlap_density_overlap),
            ],
            transpose_groups,
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_kfock_hadamard_direct_main")?,
            &[
                (0, &params_buffer),
                (1, &density),
                (2, &density_overlap),
                (3, &overlap_density_overlap),
                (4, &invariant_scale),
                (5, &local_correction_scale_fields),
                (6, &product_source),
                (7, &overlap_density_terms),
                (8, &sandwiched_density_terms),
                (9, &hadamard_lambda),
            ],
            square_groups,
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_kfock_source_vectors_direct_main")?,
            &[
                (0, &params_buffer),
                (1, &density),
                (2, &overlap),
                (3, &density_overlap),
                (4, &source_vectors),
            ],
            ao_groups,
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_kfock_onsite_vectors_direct_main")?,
            &[
                (0, &params_buffer),
                (1, &onsite_lambda),
                (2, &source_vectors),
                (3, &onsite_vectors),
            ],
            ao_groups,
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel(square_matmul_entry)?,
            &[
                (0, &matrix_params_buffer),
                (1, &overlap),
                (2, &product_source),
                (7, &overlap_product_source),
            ],
            matrix_groups,
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_kfock_source_combine_main")?,
            &[
                (0, &params_buffer),
                (1, &overlap_density_terms),
                (2, &overlap_product_source),
                (3, &overlap),
                (4, &onsite_vectors),
                (5, &source_accumulator),
            ],
            square_groups,
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel(square_matmul_entry)?,
            &[
                (0, &matrix_params_buffer),
                (1, &source_accumulator),
                (2, &overlap),
                (7, &source_overlap),
            ],
            matrix_groups,
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_kfock_finalize_main")?,
            &[
                (0, &params_buffer),
                (1, &sandwiched_density_terms),
                (2, &source_overlap),
                (3, &overlap),
                (4, &onsite_vectors),
                (5, &fock),
            ],
            square_groups,
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_kfock_scalar_response_direct_main")?,
            &[
                (0, &scalar_params_buffer),
                (1, &density),
                (2, &density_overlap),
                (3, &overlap_density_overlap),
                (4, &charge_derivative),
                (5, &rotational_derivative),
                (6, &shell_meta),
                (7, &scalar_response),
            ],
            shell_groups,
        );
        self.encode_dispatch(
            &mut encoder,
            find_kernel("gxtb_kfock_energy_reduce_main")?,
            &[(0, &params_buffer), (1, &fock), (2, &density), (3, &energy)],
            [1, 1, 1],
        );

        let fock_bytes = square * size_of::<f32>();
        let response_bytes = shell_count * size_of::<f32>();
        self.begin_readback_many(
            encoder,
            &[
                (&fock, fock_bytes),
                (&scalar_response, response_bytes),
                (&energy, size_of::<f32>()),
            ],
            "complete direct g-xTB KFOCK outputs",
        )?
        .wait_decode(|slices| {
            let fock =
                pod_vec_from_bytes::<f32>(slices[0], square, "complete direct KFOCK final cache")?;
            let scalar_response = pod_vec_from_bytes::<f32>(
                slices[1],
                shell_count,
                "complete direct KFOCK scalar response",
            )?;
            let energy =
                pod_vec_from_bytes::<f32>(slices[2], 1, "complete direct KFOCK energy")?[0];
            Ok(GxtbKfockDirectOutputF32 {
                fock,
                scalar_response,
                energy,
            })
        })
    }

    fn square_matmul_kernel_f32(
        &self,
        left: &[f32],
        right: &[f32],
        n: usize,
        entry_point: &'static str,
        tile: u32,
    ) -> Result<Vec<f32>> {
        let square = validate_square_inputs(left, right, n)?;
        let params = square_params(n)?;
        let params_buffer = self.create_uniform("square matmul params", &params);
        let left_buffer = self.create_storage("square matmul left", left)?;
        let right_buffer = self.create_storage("square matmul right", right)?;
        let output = self.create_output::<f32>("square matmul output", square)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(entry_point),
            });
        self.encode_dispatch(
            &mut encoder,
            find_kernel(entry_point)?,
            &[
                (0, &params_buffer),
                (1, &left_buffer),
                (2, &right_buffer),
                (7, &output),
            ],
            [div_ceil(params.n, tile), div_ceil(params.n, tile), 1],
        );
        self.begin_readback_many(
            encoder,
            &[(&output, square * size_of::<f32>())],
            "square matmul output",
        )?
        .wait_decode(|slices| pod_vec_from_bytes::<f32>(slices[0], square, "square matmul output"))
    }

    pub(crate) fn square_matmul_naive_f32(
        &self,
        left: &[f32],
        right: &[f32],
        n: usize,
    ) -> Result<Vec<f32>> {
        self.square_matmul_kernel_f32(left, right, n, "square_matmul_main", 8)
    }

    pub(crate) fn square_matmul_tiled_f32(
        &self,
        left: &[f32],
        right: &[f32],
        n: usize,
    ) -> Result<Vec<f32>> {
        self.square_matmul_kernel_f32(left, right, n, square_matmul_entry_for_dimension(n), 16)
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn square_matmul_variant_f32(
        &self,
        left: &[f32],
        right: &[f32],
        n: usize,
        entry_point: &'static str,
    ) -> Result<Vec<f32>> {
        self.square_matmul_kernel_f32(left, right, n, entry_point, 16)
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn benchmark_square_matmul_resident_f32(
        &self,
        left: &[f32],
        right: &[f32],
        n: usize,
        entry_point: &'static str,
        tile: u32,
        repeats: usize,
    ) -> Result<std::time::Duration> {
        if repeats == 0 {
            return Err(Error::InvalidInput(
                "resident square-matmul benchmark needs a positive repeat count".to_string(),
            ));
        }
        let square = validate_square_inputs(left, right, n)?;
        let params = square_params(n)?;
        let params_buffer = self.create_uniform("resident square matmul params", &params);
        let left_buffer = self.create_storage("resident square matmul left", left)?;
        let right_buffer = self.create_storage("resident square matmul right", right)?;
        let output = self.create_output::<f32>("resident square matmul output", square)?;
        if tile == 0 {
            return Err(Error::InvalidInput(
                "resident square-matmul benchmark needs a positive tile".to_string(),
            ));
        }
        let pipeline = self.pipeline(find_kernel(entry_point)?);
        let layout = pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry_point),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: left_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: right_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let groups = [div_ceil(params.n, tile), div_ceil(params.n, tile), 1];
        let dispatch = |context: &Self| {
            let mut encoder =
                context
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some(entry_point),
                    });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(entry_point),
                    ..Default::default()
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
                context.telemetry.record_dispatch();
            }
            context.submit(encoder.finish())
        };
        let warmup = dispatch(self);
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(warmup),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .map_err(|error| Error::External(format!("wait for square-matmul warmup: {error}")))?;
        let started = std::time::Instant::now();
        let mut last = None;
        for _ in 0..repeats {
            last = Some(dispatch(self));
        }
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: last,
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .map_err(|error| {
                Error::External(format!("wait for square-matmul benchmark: {error}"))
            })?;
        Ok(started.elapsed())
    }

    /// Form the three canonical dense products consumed by the released KFOCK path.
    ///
    /// The graph executes
    ///
    /// `PS = P*S`, `SP = S*P`, and `SPS = (S*P)*S`
    ///
    /// in one command buffer. The host scales the final mapped `SPS` values by
    /// one half while decoding, avoiding an additional dispatch.
    pub(crate) fn gxtb_kfock_products_f32(
        &self,
        density: &[f32],
        overlap: &[f32],
        n: usize,
    ) -> Result<GxtbKfockProductsF32> {
        let square = n.checked_mul(n).ok_or_else(|| {
            Error::InvalidInput("WebGPU KFOCK product shape overflows usize".to_string())
        })?;
        if n == 0
            || density.len() != square
            || overlap.len() != square
            || !density.iter().chain(overlap).all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(
                "WebGPU KFOCK products require finite square density and overlap matrices"
                    .to_string(),
            ));
        }
        let params = MatrixParamsGpu {
            n: to_u32(n, "KFOCK AO dimension")?,
            m: to_u32(n, "KFOCK AO dimension")?,
            inner: 0,
            cols: 0,
            diagonal_floor: 0.0,
            reserved0: 0.0,
            reserved1: 0.0,
            reserved2: 0.0,
        };
        let params_buffer = self.create_uniform("KFOCK product params", &params);
        let density_buffer = self.create_storage("KFOCK density", density)?;
        let overlap_buffer = self.create_storage("KFOCK overlap", overlap)?;
        let ps = self.create_output::<f32>("KFOCK P*S", square)?;
        let sp = self.create_output::<f32>("KFOCK S*P", square)?;
        let sps = self.create_output::<f32>("KFOCK S*P*S", square)?;
        let kernel = find_kernel(square_matmul_entry_for_dimension(n))?;
        let groups = [div_ceil(params.n, 16), div_ceil(params.n, 16), 1];
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("g-xTB KFOCK canonical products"),
            });
        self.encode_dispatch(
            &mut encoder,
            kernel,
            &[
                (0, &params_buffer),
                (1, &density_buffer),
                (2, &overlap_buffer),
                (7, &ps),
            ],
            groups,
        );
        self.encode_dispatch(
            &mut encoder,
            kernel,
            &[
                (0, &params_buffer),
                (1, &overlap_buffer),
                (2, &density_buffer),
                (7, &sp),
            ],
            groups,
        );
        self.encode_dispatch(
            &mut encoder,
            kernel,
            &[
                (0, &params_buffer),
                (1, &sp),
                (2, &overlap_buffer),
                (7, &sps),
            ],
            groups,
        );
        let bytes = square * size_of::<f32>();
        self.begin_readback_many(
            encoder,
            &[(&ps, bytes), (&sp, bytes), (&sps, bytes)],
            "g-xTB KFOCK canonical products",
        )?
        .wait_decode(|slices| {
            let density_overlap = pod_vec_from_bytes::<f32>(slices[0], square, "KFOCK P*S")?;
            let overlap_density = pod_vec_from_bytes::<f32>(slices[1], square, "KFOCK S*P")?;
            let mut half_overlap_density_overlap =
                pod_vec_from_bytes::<f32>(slices[2], square, "KFOCK S*P*S")?;
            for value in &mut half_overlap_density_overlap {
                *value *= 0.5;
            }
            Ok(GxtbKfockProductsF32 {
                density_overlap,
                overlap_density,
                half_overlap_density_overlap,
            })
        })
    }
}

impl WebGpuContext {
    pub(crate) fn gxtb_kfock_resident_coefficients_f32(
        &self,
        shell_state: &[[f32; 4]],
        input: GxtbKfockResidentCoefficientInputF32<'_>,
        n: usize,
    ) -> Result<GxtbKfockResidentCoefficientOutputF32> {
        let shell_count = shell_state.len();
        if shell_count == 0 || !shell_state.iter().flatten().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(
                "resident KFOCK coefficient test requires finite shell state".to_string(),
            ));
        }
        let square = shell_count.checked_mul(shell_count).ok_or_else(|| {
            Error::InvalidInput("resident KFOCK coefficient shell-square overflows usize".into())
        })?;
        let shell_buffer =
            self.create_storage("resident KFOCK coefficient test shell state", shell_state)?;
        let invariant =
            self.create_output::<f32>("resident KFOCK coefficient test invariant", square)?;
        let shell_scales = self.create_output::<[f32; 2]>("resident KFOCK coefficient test scales", square)?;
        let graph = GxtbKfockCoefficientResident::new(
            self,
            &shell_buffer,
            &invariant,
            &shell_scales,
            input,
            n,
            shell_count,
        )?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident KFOCK coefficient test"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident KFOCK coefficient test"),
                ..Default::default()
            });
            graph.encode_in_pass(self, &mut pass);
        }
        self.begin_readback_many(
            encoder,
            &[
                (&invariant, square * size_of::<f32>()),
                (&shell_scales, square * size_of::<[f32; 2]>()),
            ],
            "resident KFOCK coefficient test",
        )?
        .wait_decode(|slices| {
            // The audit interface exposes explicit AO coefficients.
            let invariant = pod_slice_from_bytes::<f32>(slices[0], square, "KFOCK invariant")?;
            let scales = pod_slice_from_bytes::<[f32; 2]>(slices[1], square, "KFOCK shell scales")?;
            let pairs = input.ao_shell.iter().flat_map(|&row| {
                input.ao_shell.iter().map(move |&col| row as usize * shell_count + col as usize)
            });
            Ok(GxtbKfockResidentCoefficientOutputF32 {
                invariant_scale: pairs.clone().map(|i| invariant[i]).collect(),
                local_correction_scale_fields: pairs.clone().map(|i| [scales[i][0], 0.5 * scales[i][1]]).collect(),
                onsite_lambda: pairs.map(|i| scales[i][1]).collect(),
            })
        })
    }
}

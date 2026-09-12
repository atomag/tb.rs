//! Occupation-preserving Rayleigh-Ritz materialization in the resident frame.
use super::*;

struct CanonicalBlock {
    params: wgpu::Buffer,
    size: usize,
    solver: BlockJacobiGraph,
}

pub(super) struct CanonicalizationGraph {
    blocks: Vec<CanonicalBlock>,
    levels: wgpu::Buffer,
}

impl CanonicalizationGraph {
    pub(super) fn new(context: &WebGpuContext, spectral: &ScfSpectralResident) -> Result<Self> {
        let n = spectral.n;
        let occupied = spectral.electron_counts[0] as usize;
        if spectral.nspin != 1
            || spectral.metric_repair.is_none()
            || occupied == 0
            || occupied >= n
            || spectral.electron_counts != [occupied as f32; 2]
        {
            return Err(Error::InvalidInput(
                "canonical blocks require a restricted integer-occupation metric frame".into(),
            ));
        }
        let channel = &spectral.channels[0];
        let levels = context.create_output::<f32>("canonical block levels", n)?;
        let mut blocks = Vec::with_capacity(2);
        for (offset, size) in [(0, occupied), (occupied, n - occupied)] {
            let params = context.create_uniform(
                "canonical occupation block",
                &[n as u32, size as u32, offset as u32, 0],
            );
            // Full-SCF scratch is dead during publication. Both blocks share
            // its matrix/vector planes. New storage is limited to block solver
            // schedules, norm partials, local rotations and O(n) eigenvalues.
            let solver = BlockJacobiGraph::new(
                context,
                &channel.projected,
                &channel.jacobi_vectors,
                &channel.sorted_vectors,
                &levels,
                size,
                16,
                1.0e-7,
            )?;
            blocks.push(CanonicalBlock {
                params,
                size,
                solver,
            });
        }
        Ok(Self { blocks, levels })
    }

    pub(super) fn encode(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        spectral: &ScfSpectralResident,
        fock: &wgpu::Buffer,
        control: &wgpu::Buffer,
    ) -> Result<()> {
        let channel = &spectral.channels[0];
        let repair = spectral
            .metric_repair
            .as_ref()
            .expect("canonical metric validated");
        let n = spectral.n as u32;
        for block in &self.blocks {
            let size = block.size as u32;
            let rectangle = [div_ceil(size, 16), div_ceil(n, 16), 1];
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let mut cursor = ResidentDispatchCursor::direct();
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("spectral_block_fc_main")?,
                &[
                    (0, &block.params),
                    (1, &channel.coefficients),
                    (2, fock),
                    (3, &repair.product),
                ],
                rectangle,
                &mut cursor,
            );
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("spectral_block_project_main")?,
                &[
                    (0, &block.params),
                    (1, &channel.coefficients),
                    (3, &repair.product),
                    (4, &channel.projected),
                ],
                [div_ceil(size, 16), div_ceil(size, 16), 1],
                &mut cursor,
            );
            block
                .solver
                .encode_in_pass_with_cursor(context, &mut pass, &mut cursor);
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("spectral_block_guard_main")?,
                &[
                    (0, &block.params),
                    (6, &self.levels),
                    (8, &block.solver.state),
                    (9, control),
                ],
                [1, 1, 1],
                &mut cursor,
            );
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("spectral_block_rotate_main")?,
                &[
                    (0, &block.params),
                    (1, &channel.coefficients),
                    (3, &repair.product),
                    (5, &channel.sorted_vectors),
                ],
                rectangle,
                &mut cursor,
            );
            context.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("spectral_block_copy_main")?,
                &[
                    (0, &block.params),
                    (1, &channel.coefficients),
                    (3, &repair.product),
                    (6, &self.levels),
                    (7, &channel.eigenvalues),
                    (9, control),
                ],
                [div_ceil(n * size, 256), 1, 1],
                &mut cursor,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2, ArrayView2};

    #[test]
    fn terminal_certificate_preserves_secant_history_and_refreshes_metric_product() {
        let context = WebGpuContext::request_blocking().expect("native GPU required");
        for n in [17_usize, 33] {
            let occupied = n / 3;
            let y = Array2::from_diag(&Array1::from_iter(
                (0..n).map(|i| (1.0 + i as f64 / n as f64).sqrt()),
            ));
            let mut q = Array2::<f64>::eye(n);
            q -= &Array2::from_elem((n, n), 2.0 / n as f64);
            let c = Array2::from_diag(&y.diag().mapv(|v| 1.0 / v))
                .dot(&q)
                .mapv(|v| v as f32);
            let s = y.dot(&y).mapv(|v| v as f32);
            let mut h = Array2::from_diag(&Array1::from_iter(
                (0..n).map(|i| -1.0 + i as f64 / n as f64),
            ));
            for i in 0..occupied {
                for j in occupied..n {
                    let v = (((3 * i + j) % 7) as f64 - 3.0) * 2e-6;
                    h[[i, j]] = v;
                    h[[j, i]] = v;
                }
            }
            let f = y.dot(&q).dot(&h).dot(&q.t()).dot(&y).mapv(|v| v as f32);
            let fb = context
                .create_storage("live certificate F", f.as_slice().unwrap())
                .unwrap();
            let sb = context
                .create_storage("live certificate S", s.as_slice().unwrap())
                .unwrap();
            let mut graph = ScfSpectralResident::new_with_fock_buffers(
                &context,
                &[&fb],
                c.as_slice().unwrap(),
                [occupied as f32; 2],
                1,
                n,
                12,
                1e-6,
            )
            .unwrap();
            graph.enable_metric_repair(&context, &sb).unwrap();
            let channel = &graph.channels[0];
            context.write_buffer(
                &channel.coefficients,
                0,
                bytemuck::cast_slice(c.as_slice().unwrap()),
            );
            let co = c
                .mapv(f64::from)
                .slice(ndarray::s![.., ..occupied])
                .to_owned();
            let density = (2.0 * co.dot(&co.t())).mapv(|v| v as f32);
            context.write_buffer(
                &channel.density,
                0,
                bytemuck::cast_slice(density.as_slice().unwrap()),
            );
            let history: Vec<f32> = (0..n * n).map(|i| (i as f32 + 1.0) * 0.0001).collect();
            let partials = context
                .create_output::<f32>("live certificate partials", 4 * n.div_ceil(16).pow(2))
                .unwrap();
            let cd = c.mapv(f64::from);
            let mut projected = cd.t().dot(&f.mapv(f64::from).dot(&cd));
            for i in 0..n {
                for j in 0..n {
                    if (i < occupied) == (j < occupied) {
                        projected[[i, j]] = 0.0;
                    } else if i >= occupied {
                        projected[[i, j]] = projected[[j, i]];
                    }
                }
            }
            let residual = s.mapv(f64::from).dot(&cd).dot(&projected);
            let mut expected = 0.0_f64;
            for row in residual.rows() {
                for range in [0..occupied, occupied..n] {
                    expected = expected.max(range.map(|j| row[j] * row[j]).sum::<f64>().sqrt());
                }
            }
            for compact in [true, false, true] {
                context.write_buffer(&channel.sorted_vectors, 0, bytemuck::cast_slice(&history));
                context.write_buffer(
                    &graph.metric_repair.as_ref().unwrap().product,
                    0,
                    bytemuck::cast_slice(&vec![[f32::NAN; 2]; n * n]),
                );
                let mut encoder = context
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                if compact {
                    graph
                        .encode_terminal_ov_stationarity(
                            &context,
                            &mut encoder,
                            &fb,
                            &partials,
                            &mut ResidentDispatchCursor::direct(),
                        )
                        .unwrap();
                } else {
                    graph
                        .encode_terminal_stationarity(
                            &context,
                            &mut encoder,
                            &fb,
                            &partials,
                            &mut ResidentDispatchCursor::direct(),
                        )
                        .unwrap();
                }
                let projected_before = context
                    .create_output::<f32>("projection before quality", n * n)
                    .unwrap();
                encoder.copy_buffer_to_buffer(
                    &channel.projected,
                    0,
                    &projected_before,
                    0,
                    (n * n * 4) as u64,
                );
                graph
                    .encode_terminal_quality_from_stationarity(
                        &context,
                        &mut encoder,
                        &partials,
                        &mut ResidentDispatchCursor::direct(),
                    )
                    .unwrap();
                let words = 4 * n.div_ceil(16).pow(2);
                let (quality, saved, before, after) = context
                    .begin_readback_many(
                        encoder,
                        &[
                            (&partials, words * 4),
                            (&channel.sorted_vectors, n * n * 4),
                            (&projected_before, n * n * 4),
                            (&channel.projected, n * n * 4),
                        ],
                        "live terminal history",
                    )
                    .unwrap()
                    .wait_decode(|s| {
                        Ok((
                            pod_vec_from_bytes::<f32>(s[0], words, "bound and quality")?,
                            pod_vec_from_bytes::<f32>(s[1], n * n, "history")?,
                            pod_vec_from_bytes::<f32>(s[2], n * n, "projection before")?,
                            pod_vec_from_bytes::<f32>(s[3], n * n, "projection after")?,
                        ))
                    })
                    .unwrap();
                assert!(
                    before
                        .iter()
                        .zip(&after)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "quality validation overwrote the live projected Fock"
                );
                if !compact {
                    let expected_h = cd.t().dot(&f.mapv(f64::from).dot(&cd));
                    assert!(
                        after
                            .iter()
                            .zip(expected_h.iter())
                            .all(|(&a, &b)| (f64::from(a) - b).abs() < 2e-7 * (1.0 + b.abs())),
                        "preserved projection disagrees with f64"
                    );
                }
                let bound = quality[0];
                let count = quality
                    .chunks_exact(4)
                    .map(|v| f64::from(v[2]) + f64::from(v[3]))
                    .sum::<f64>();
                assert!(
                    (count - 2.0 * occupied as f64).abs() < 5e-5,
                    "reused metric product corrupted population"
                );
                assert!(
                    quality
                        .chunks_exact(4)
                        .all(|v| v[1].is_finite() && v[1] < 2e-6),
                    "reused metric product corrupted orthogonality"
                );
                assert_eq!(
                    saved.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    history.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "certificate overwrote live secant history"
                );
                assert!(
                    bound.is_finite() && (f64::from(bound).sqrt() - expected).abs() < 3e-8,
                    "n={n} compact={compact} measured={} oracle={expected}",
                    bound.sqrt()
                );
            }
        }
    }

    #[test]
    fn canonical_publication_rejects_residual_metric_population_and_nonfinite_failures() {
        let context = WebGpuContext::request_blocking().expect("native GPU required");
        let params = context.create_uniform(
            "canonical certificate parameters",
            &[1_u32, 0, 0, 0, 0, 0, 3.0_f32.to_bits(), 0],
        );
        let control = context
            .create_mutable_readback_storage("canonical certificate control", &[[0_u32; 16]])
            .unwrap();
        let certificate = context
            .create_output::<u32>("canonical diagnostic", 12)
            .unwrap();
        let partial = context
            .create_mutable_storage("canonical partial", &[[0.0_f32; 4]])
            .unwrap();
        let levels = context
            .create_mutable_storage("canonical levels", &[0.0_f32, 1.0, 2.0, 3.0])
            .unwrap();
        for phase in 0..9 {
            let mut p = [1e-6_f32, 1e-7, 6.0, 0.0];
            match phase {
                1 => p[0] = 2.1e-5,
                2 => p[1] = 2.1e-6,
                3 => p[2] = 5.9,
                4 => p[0] = f32::NAN,
                _ => {}
            }
            context.write_buffer(&partial, 0, bytemuck::cast_slice(&p));
            let e = if phase == 5 {
                [0.0, 1.0, f32::INFINITY, 3.0]
            } else if phase == 6 {
                [0.0, 2.0, 1.0, 3.0]
            } else {
                [0.0, 1.0, 2.0, 3.0]
            };
            context.write_buffer(&levels, 0, bytemuck::cast_slice(&e));
            let mut flags = [0_u32; 16];
            flags[2] = 1;
            if phase == 7 {
                flags[3] = 3;
            }
            context.write_buffer(&control, 0, bytemuck::cast_slice(&flags));
            let mut encoder = context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            context.encode_dispatch(
                &mut encoder,
                find_kernel("spectral_canonical_check_main").unwrap(),
                &[
                    (0, &params),
                    (1, &control),
                    (2, &partial),
                    (3, &levels),
                    (4, &certificate),
                ],
                [1, 1, 1],
            );
            let state = context
                .begin_readback_many(encoder, &[(&control, 64)], "canonical rejection")
                .unwrap()
                .wait_decode(|s| pod_vec_from_bytes::<u32>(s[0], 16, "control"))
                .unwrap();
            let expected = match phase {
                0 | 8 => 0,
                7 => 3,
                _ => 6,
            };
            assert_eq!(state[3], expected, "phase {phase}");
            if (1..=6).contains(&phase) {
                assert_eq!(state[2], 0);
            }
        }
    }

    #[test]
    fn canonical_gpu_blocks_preserve_density_basis_and_match_cpu() {
        let context = WebGpuContext::request_blocking().expect("native GPU required");
        for n in [17_usize, 33, 66, 132] {
            let occupied = n / 2;
            let scale = Array1::from_iter((0..n).map(|i| 1.0 + 0.002 * i as f64));
            let y = Array2::from_diag(&scale);
            let c = Array2::from_diag(&scale.mapv(|v| 1.0 / v));
            let s = y.dot(&y).mapv(|v| v as f32);
            let mut h = Array2::from_diag(&Array1::from_iter(
                (0..n).map(|i| -2.0 + 0.1 * (i / 3) as f64),
            ));
            for i in 0..n {
                for j in i + 1..n {
                    if (i < occupied) == (j < occupied) {
                        let v = 0.005 * ((i + j) % 7) as f64;
                        h[[i, j]] = v;
                        h[[j, i]] = v;
                    }
                }
            }
            let f = y.dot(&h).dot(&y).mapv(|v| v as f32);
            let occ = Array1::from_iter((0..n).map(|i| if i < occupied { 2.0 } else { 0.0 }));
            let density = c
                .dot(&Array2::from_diag(&occ))
                .dot(&c.t())
                .mapv(|v| v as f32);
            let c32 = c.mapv(|v| v as f32);
            let fb = context
                .create_mutable_readback_storage("canonical F", f.as_slice().unwrap())
                .unwrap();
            let sb = context
                .create_storage("canonical S", s.as_slice().unwrap())
                .unwrap();
            let mut graph = ScfSpectralResident::new_with_fock_buffers(
                &context,
                &[&fb],
                c32.as_slice().unwrap(),
                [occupied as f32; 2],
                1,
                n,
                12,
                1e-6,
            )
            .unwrap();
            graph.enable_metric_repair(&context, &sb).unwrap();
            graph.prepare_canonicalization(&context).unwrap();
            let ctrl = context
                .create_mutable_readback_storage("canonical control", &[[0_u32; 16]])
                .unwrap();
            let (_, expected) = crate::scf::orbital_rotation::canonicalize_inactive_orbitals(
                &[f.mapv(f64::from)],
                &[c32.mapv(f64::from)],
                &[occ.clone()],
                1,
            )
            .unwrap();
            for _ in 0..2 {
                context.write_buffer(
                    &graph.channels[0].coefficients,
                    0,
                    bytemuck::cast_slice(c32.as_slice().unwrap()),
                );
                context.write_buffer(
                    &graph.channels[0].density,
                    0,
                    bytemuck::cast_slice(density.as_slice().unwrap()),
                );
                context.write_buffer(
                    &graph.channels[0].basis,
                    0,
                    bytemuck::cast_slice(c32.as_slice().unwrap()),
                );
                let mut encoder = context
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                graph
                    .encode_canonicalization(&context, &mut encoder, &fb, &ctrl)
                    .unwrap();
                let (out, levels, p, basis, status) = context
                    .begin_readback_many(
                        encoder,
                        &[
                            (&graph.channels[0].coefficients, n * n * 4),
                            (&graph.channels[0].eigenvalues, n * 4),
                            (&graph.channels[0].density, n * n * 4),
                            (&graph.channels[0].basis, n * n * 4),
                            (&ctrl, 64),
                        ],
                        "canonical outputs",
                    )
                    .unwrap()
                    .wait_decode(|v| {
                        Ok((
                            pod_vec_from_bytes::<f32>(v[0], n * n, "C")?,
                            pod_vec_from_bytes::<f32>(v[1], n, "e")?,
                            pod_vec_from_bytes::<f32>(v[2], n * n, "P")?,
                            pod_vec_from_bytes::<f32>(v[3], n * n, "basis")?,
                            pod_vec_from_bytes::<u32>(v[4], 16, "control")?,
                        ))
                    })
                    .unwrap();
                assert_eq!(status[3], 0, "block solver failure n={n}");
                assert_eq!(
                    p,
                    density.as_slice().unwrap(),
                    "published density must be bitwise unchanged"
                );
                assert_eq!(
                    basis,
                    c32.as_slice().unwrap(),
                    "restart frame must be bitwise unchanged"
                );
                let out = ArrayView2::from_shape((n, n), &out)
                    .unwrap()
                    .mapv(f64::from);
                let metric = out.t().dot(&s.mapv(f64::from)).dot(&out);
                assert!(
                    (&metric - Array2::<f64>::eye(n))
                        .iter()
                        .all(|v| v.abs() < 2e-6),
                    "canonical metric n={n}"
                );
                let pp = out.dot(&Array2::from_diag(&occ)).dot(&out.t());
                assert!(
                    (&pp - density.mapv(f64::from))
                        .iter()
                        .all(|v| v.abs() < 2e-6),
                    "canonical projector n={n}"
                );
                let residual = f.mapv(f64::from).dot(&out)
                    - s.mapv(f64::from)
                        .dot(&out)
                        .dot(&Array2::from_diag(&Array1::from_iter(
                            levels.iter().map(|&v| f64::from(v)),
                        )));
                assert!(
                    residual.iter().all(|v| v.abs() < 2e-5),
                    "canonical full residual n={n}"
                );
                assert!(levels
                    .iter()
                    .zip(expected[0].iter())
                    .all(|(&a, &b)| (f64::from(a) - b).abs() < 5e-6));
            }
        }
    }
}

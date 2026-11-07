//! Fixed-geometry VV10 graph. All density-dependent work stays on the GPU.
use super::*;
use crate::xtb::wgxtb::{Vv10Parameters, Vv10Plan};

pub(super) struct ResidentVv10 {
    parameters: wgpu::Buffer,
    geometry: wgpu::Buffer,
    topology: wgpu::Buffer,
    settings: wgpu::Buffer,
    points: wgpu::Buffer,
    tiles: wgpu::Buffer,
    pub(super) output: wgpu::Buffer,
    point_count: usize,
    tile_count: usize,
}

impl ResidentVv10 {
    pub(super) fn new(
        gpu: &WgxtbGpu,
        plan: &Vv10Plan,
        weights: &[f64],
        grid_indices: &[usize],
        grids: usize,
        params: Vv10Parameters,
        tolerance: f64,
    ) -> Result<Self> {
        if grids == 0 || grid_indices.iter().any(|&g| g >= grids) {
            return Err(invalid("resident VV10 grid index out of range"));
        }
        let (geometry, topology, tile_count) = plan.device_geometry(weights, grid_indices)?;
        let point_count = weights.len();
        let settings = params.device_settings(tolerance)?;
        let context = &gpu.context;
        for len in [
            geometry.len().max(1),
            topology.len().max(1),
            6 * point_count.max(1),
            12 * tile_count + 1,
            3 * grids,
        ] {
            WgxtbGpu::check_len(context, len, 1)?;
        }
        if tile_count > context.limits().max_compute_workgroups_per_dimension as usize
            || point_count.div_ceil(64)
                > context.limits().max_compute_workgroups_per_dimension as usize
        {
            return Err(invalid("resident VV10 dispatch exceeds device limit"));
        }
        let geometry = if geometry.is_empty() {
            vec![0.0]
        } else {
            geometry
        };
        let topology = if topology.is_empty() {
            vec![0]
        } else {
            topology
        };
        Ok(Self {
            parameters: context.create_uniform(
                "wgxtb resident VV10 shape",
                &[
                    to_u32(point_count, "VV10 points")?,
                    to_u32(tile_count, "VV10 tiles")?,
                    0,
                    0,
                ],
            ),
            geometry: context
                .create_storage("wgxtb resident VV10 geometry", &pack(&geometry)?)?,
            topology: context.create_storage("wgxtb resident VV10 topology", &topology)?,
            settings: context
                .create_storage("wgxtb resident VV10 settings", &pack(&settings)?)?,
            points: context
                .create_output::<Ds>("wgxtb resident VV10 points", 6 * point_count.max(1))?,
            tiles: context
                .create_output::<Ds>("wgxtb resident VV10 tiles", 12 * tile_count + 1)?,
            output: context.create_output::<Ds>("wgxtb resident VV10 potential", 3 * grids)?,
            point_count,
            tile_count,
        })
    }

    pub(super) fn encode(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        moments: &wgpu::Buffer,
    ) -> Result<()> {
        self.encode_with_tile_chunk(gpu, encoder, moments, 256)
    }

    fn encode_with_tile_chunk(
        &self,
        gpu: &WgxtbGpu,
        encoder: &mut impl CommandSink,
        moments: &wgpu::Buffer,
        tile_chunk: usize,
    ) -> Result<()> {
        if self.point_count == 0 {
            return Ok(());
        }
        let tile_chunk = tile_chunk.max(32).div_ceil(32) * 32;
        let c = &gpu.context;
        encoder.dispatch(
            c,
            find_kernel("wgxtb_vv10_prepare_main")?,
            &[
                (0, &self.parameters),
                (1, moments),
                (2, &self.geometry),
                (3, &self.topology),
                (4, &self.points),
                (7, &self.settings),
            ],
            [self.point_count.div_ceil(64) as u32, 1, 1],
        );
        encoder.dispatch(
            c,
            find_kernel("wgxtb_vv10_tiles_main")?,
            &[
                (0, &self.parameters),
                (3, &self.topology),
                (4, &self.points),
                (5, &self.tiles),
            ],
            [self.tile_count.div_ceil(64) as u32, 1, 1],
        );
        encoder.dispatch(
            c,
            find_kernel("wgxtb_vv10_count_main")?,
            &[(0, &self.parameters), (5, &self.tiles)],
            [1, 1, 1],
        );
        if self.tile_count <= tile_chunk {
            encoder.dispatch(
                c,
                find_kernel("wgxtb_vv10_res_main")?,
                &[
                    (0, &self.parameters),
                    (2, &self.geometry),
                    (3, &self.topology),
                    (4, &self.points),
                    (5, &self.tiles),
                    (6, &self.output),
                    (7, &self.settings),
                ],
                [self.tile_count as u32, 1, 1],
            );
        } else {
            for b0 in (0..self.tile_count).step_by(tile_chunk) {
                let blen = (self.tile_count - b0).min(tile_chunk);
                let chunk_params = c.create_uniform(
                    "wgxtb resident VV10 chunk shape",
                    &[
                        self.point_count as u32,
                        self.tile_count as u32,
                        (b0 as u32) | ((blen as u32) << 16),
                        0,
                    ],
                );
                encoder.dispatch(
                    c,
                    find_kernel("wgxtb_vv10_res_main")?,
                    &[
                        (0, &chunk_params),
                        (2, &self.geometry),
                        (3, &self.topology),
                        (4, &self.points),
                        (5, &self.tiles),
                        (6, &self.output),
                        (7, &self.settings),
                    ],
                    [self.tile_count as u32, 1, 1],
                );
            }
        }
        Ok(())
    }
}

impl Drop for ResidentVv10 {
    fn drop(&mut self) {
        self.geometry.destroy();
        self.topology.destroy();
        self.settings.destroy();
        self.points.destroy();
        self.tiles.destroy();
        self.output.destroy();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wgxtb_gpu_resident_vv10() {
        let gpu = WgxtbGpu::new(1, 1, &[1.0; 4], &[1.0]).expect("hardware WebGPU required");
        for n in [0, 1, 33, 129, 1500] {
            let coords: Vec<_> = (0..n)
                .map(|i| {
                    [
                        if i < 64 { 0.0 } else { 1e4 } + (i % 7) as f64 * 0.3,
                        (i % 11) as f64 * 0.17,
                        (i % 13) as f64 * 0.11,
                    ]
                })
                .collect();
            let plan = Vv10Plan::new(&coords).unwrap();
            let weights: Vec<_> = (0..n)
                .map(|i| {
                    if i % 13 == 0 { 0.0 }
                    else { (0.1 + i as f64 * 0.002) * if i % 11 == 0 { -1.0 } else { 1.0 } }
                })
                .collect();
            let rho: Vec<_> = (0..n)
                .map(|i| {
                    if i % 7 == 0 {
                        1e-9
                    } else {
                        0.02 + (i % 31) as f64 * 0.01
                    }
                })
                .collect();
            if n >= 33 {
                assert!(weights.iter().zip(&rho).any(|(&w, &r)| w == 0.0 && r >= 1e-8));
                assert!(weights.iter().zip(&rho).any(|(&w, &r)| w < 0.0 && r >= 1e-8));
            }
            let sigma: Vec<_> = (0..n).map(|i| (i % 17) as f64 * 0.001).collect();
            let mut moments = vec![0.0; 6 * n.max(1)];
            for i in 0..n {
                moments[6 * i] = rho[i];
                moments[6 * i + 4] = sigma[i] * 18446744073709551616.0;
            }
            let input = gpu
                .context
                .create_storage("VV10 resident test moments", &pack(&moments).unwrap())
                .unwrap();
            for tolerance in [0.0, 1e-10] {
                let params = Vv10Parameters::WB97M_V;
                let graph = ResidentVv10::new(
                    &gpu,
                    &plan,
                    &weights,
                    &(0..n).collect::<Vec<_>>(),
                    n.max(1),
                    params,
                    tolerance,
                )
                .unwrap();
                let mut encoder = gpu
                    .context
                    .device
                    .create_command_encoder(&Default::default());
                graph.encode_with_tile_chunk(&gpu, &mut encoder, &input, 32).unwrap();
                let (actual, tiles) = gpu
                    .context
                    .begin_readback_many(
                        encoder,
                        &[
                            (&graph.output, 3 * n.max(1) * 8),
                            (&graph.tiles, (12 * graph.tile_count + 1) * 8),
                        ],
                        "VV10 resident test results",
                    )
                    .unwrap()
                    .finish(|s| {
                        Ok((
                            unpack(s[0], 3 * n.max(1))?,
                            unpack(s[1], 12 * graph.tile_count + 1)?,
                        ))
                    })
                    .unwrap();
                let (cpu, stats) = plan
                    .evaluate(params, tolerance, &weights, &rho, &sigma)
                    .unwrap();
                for (d, reference) in [&cpu.exc, &cpu.vrho, &cpu.vsigma].iter().enumerate() {
                    for (i, &r) in reference.iter().enumerate() {
                        assert!(
                            (actual[3 * i + d] - r).abs() < 2e-10 * (1.0 + r.abs()),
                            "n={n} point={i} component={d} GPU={} CPU={r}",
                            actual[3 * i + d]
                        );
                    }
                }
                let active = tiles[12 * graph.tile_count] as usize;
                let omitted: u64 = (0..graph.tile_count)
                    .map(|t| tiles[12 * t + 11] as u64)
                    .sum();
                assert_eq!(active, stats.active_points);
                assert_eq!(omitted, stats.omitted_pairs);
                let energy: f64 = (0..n).map(|i| weights[i] * rho[i] * actual[3 * i]).sum();
                assert!((energy - cpu.energy).abs() < 1e-12 * (1.0 + cpu.energy.abs()));
                if n == 129 && tolerance > 0.0 {
                    assert!(omitted > 0);
                }
                eprintln!(
                    "resident VV10 n={n} tol={tolerance:e} |dE|={:.3e} omitted={omitted}",
                    (energy - cpu.energy).abs()
                );
            }
        }
    }
}

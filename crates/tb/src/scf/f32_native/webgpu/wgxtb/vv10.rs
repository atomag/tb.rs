//! Screened VV10 contraction using the shared wgxtb/gxtb double-single shader.
use super::*;

impl WgxtbGpu {
    pub(crate) fn vv10_sums(
        &self,
        points: &[[f64; 6]],
        tile_ranges: &[[u32; 2]],
        row_offsets: &[u32],
        neighbors: &[u32],
    ) -> Result<Vec<[f64; 3]>> {
        let nt = tile_ranges.len();
        if points.is_empty()
            || nt == 0
            || row_offsets.len() != nt + 1
            || row_offsets.first() != Some(&0)
            || row_offsets.last().copied().map(|v| v as usize) != Some(neighbors.len())
            || row_offsets.windows(2).any(|p| p[0] > p[1])
            || neighbors.iter().any(|&t| t as usize >= nt)
        {
            return Err(invalid("invalid VV10 tile adjacency"));
        }
        let mut end = 0;
        for &[first, last] in tile_ranges {
            if first != end || last <= first || last - first > 32 || last as usize > points.len() {
                return Err(invalid("invalid VV10 point tile"));
            }
            end = last;
        }
        if end as usize != points.len() {
            return Err(invalid("incomplete VV10 point partition"));
        }
        if points
            .iter()
            .any(|p| p[3] as f32 <= 0.0 || p[4] as f32 <= 0.0)
        {
            return Err(invalid(
                "VV10 omega and kappa must be positive in shader range",
            ));
        }
        let groups = to_u32(nt, "VV10 tile count")?;
        if groups > self.context.limits().max_compute_workgroups_per_dimension {
            return Err(invalid("VV10 tile count exceeds device dispatch limit"));
        }
        Self::check_len(&self.context, points.len(), 6)?;
        let len = Self::check_len(&self.context, points.len(), 3)?;
        let mut topology = Vec::with_capacity(3 * nt + 1 + neighbors.len());
        topology.extend_from_slice(bytemuck::cast_slice(tile_ranges));
        topology.extend_from_slice(row_offsets);
        topology.extend_from_slice(neighbors);
        // Conservative double-single size check also covers the u32 topology buffer.
        Self::check_len(&self.context, topology.len(), 1)?;
        let input = self
            .context
            .create_storage("wgxtb VV10 points", &pack(bytemuck::cast_slice(points))?)?;
        let topology = self
            .context
            .create_storage("wgxtb VV10 topology", &topology)?;
        let output = self.context.create_output::<Ds>("wgxtb VV10 sums", len)?;
        let shape = self
            .context
            .create_uniform("wgxtb VV10 shape", &[groups, 0, 0, 0]);
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgxtb VV10 contraction"),
                });
        self.context.encode_dispatch(
            &mut encoder,
            find_kernel("wgxtb_vv10_sum_main")?,
            &[
                (0, &self.arithmetic),
                (1, &input),
                (3, &output),
                (4, &shape),
                (5, &topology),
            ],
            [groups, 1, 1],
        );
        let flat = self
            .context
            .begin_readback_many(
                encoder,
                &[(&output, len * size_of::<Ds>())],
                "wgxtb VV10 readback",
            )?
            .finish(|slices| unpack(slices[0], len));
        input.destroy();
        topology.destroy();
        output.destroy();
        let flat = flat?;
        Ok(flat.chunks_exact(3).map(|r| [r[0], r[1], r[2]]).collect())
    }
}

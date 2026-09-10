use super::super::{
    gxtb_diatomic_dimension_f32, validate_gxtb_diatomic_overlap_blocks_f32,
    GxtbDiatomicOverlapBlockF32,
};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbDiatomicParamsGpu {
    block_count: u32,
    value_count: u32,
    reserved0: u32,
    reserved1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbDiatomicBlockGpu {
    offset_dimensions: [u32; 4],
    shell_counts: [u32; 4],
    scales_reserved: [f32; 4],
}

impl WebGpuContext {
    /// Transform cumulative g-xTB atom-pair overlap blocks on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_diatomic_scaled_overlap_blocks_f32(
        &self,
        blocks: &[GxtbDiatomicOverlapBlockF32],
    ) -> Result<Vec<GxtbDiatomicOverlapBlockF32>> {
        let total_values = validate_gxtb_diatomic_overlap_blocks_f32(blocks)?;
        if blocks.is_empty() {
            return Ok(Vec::new());
        }

        let mut packed_blocks = Vec::with_capacity(blocks.len());
        let mut packed_geometry = Vec::with_capacity(blocks.len());
        let mut packed_values = Vec::with_capacity(total_values);
        for (block_index, block) in blocks.iter().enumerate() {
            let rows = gxtb_diatomic_dimension_f32(block.row_shell_count)?;
            let cols = gxtb_diatomic_dimension_f32(block.col_shell_count)?;
            let maximum_shell_count = block.row_shell_count.max(block.col_shell_count);
            let maximum_dimension = gxtb_diatomic_dimension_f32(maximum_shell_count)?;
            let offset = to_u32(packed_values.len(), "g-xTB diatomic packed offset")?;
            packed_blocks.push(GxtbDiatomicBlockGpu {
                offset_dimensions: [
                    offset,
                    to_u32(rows, "g-xTB diatomic row dimension")?,
                    to_u32(cols, "g-xTB diatomic column dimension")?,
                    to_u32(maximum_dimension, "g-xTB diatomic maximum dimension")?,
                ],
                shell_counts: [block.row_shell_count, block.col_shell_count, 0, 0],
                scales_reserved: [block.scales[0], block.scales[1], block.scales[2], 0.0],
            });
            packed_geometry.push([
                block.displacement[0],
                block.displacement[1],
                block.displacement[2],
                0.0,
            ]);
            packed_values.extend_from_slice(&block.overlap);
            if packed_values.len() > total_values {
                return Err(Error::InvalidInput(format!(
                    "WebGPU g-xTB diatomic block {block_index} exceeded the validated packed extent"
                )));
            }
        }

        let params = GxtbDiatomicParamsGpu {
            block_count: to_u32(blocks.len(), "g-xTB diatomic block count")?,
            value_count: to_u32(total_values, "g-xTB diatomic value count")?,
            reserved0: 0,
            reserved1: 0,
        };
        let params_buffer = self.create_uniform("g-xTB diatomic params", &params);
        let blocks_buffer = self.create_storage("g-xTB diatomic blocks", &packed_blocks)?;
        let geometry_buffer =
            self.create_storage("g-xTB diatomic geometry", &packed_geometry)?;
        let values_buffer = self.create_storage("g-xTB diatomic overlap input", &packed_values)?;
        let output_buffer =
            self.create_output::<f32>("g-xTB diatomic overlap output", total_values)?;
        self.dispatch(
            find_kernel("gxtb_diatomic_scaled_overlap_main")?,
            &[
                (0, &params_buffer),
                (1, &blocks_buffer),
                (2, &geometry_buffer),
                (3, &values_buffer),
                (4, &output_buffer),
            ],
            linear_workgroups_2d(params.block_count),
        );
        let packed_output = self.readback::<f32>(
            &output_buffer,
            total_values,
            "g-xTB diatomic overlap output",
        )?;

        let mut cursor = 0usize;
        blocks
            .iter()
            .enumerate()
            .map(|(block_index, block)| {
                let len = block.overlap.len();
                let end = cursor.checked_add(len).ok_or_else(|| {
                    Error::InvalidInput(
                        "WebGPU g-xTB diatomic output range overflows usize".to_string(),
                    )
                })?;
                let overlap = packed_output
                    .get(cursor..end)
                    .ok_or_else(|| {
                        Error::External(format!(
                            "WebGPU g-xTB diatomic output is truncated at block {block_index}"
                        ))
                    })?
                    .to_vec();
                cursor = end;
                if !overlap.iter().all(|value| value.is_finite()) {
                    return Err(Error::Numerical(format!(
                        "WebGPU g-xTB diatomic block {block_index} produced a non-finite value"
                    )));
                }
                Ok(GxtbDiatomicOverlapBlockF32 {
                    overlap,
                    ..block.clone()
                })
            })
            .collect()
    }
}

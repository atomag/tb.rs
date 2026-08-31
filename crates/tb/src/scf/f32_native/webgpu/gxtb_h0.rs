use super::super::{
    gxtb_diatomic_dimension_f32, validate_gxtb_eht_ao_blocks_f32, GxtbEhtAoBlockF32,
};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbEhtAoParamsGpu {
    block_count: u32,
    value_count: u32,
    factor_count: u32,
    reserved0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbEhtAoBlockGpu {
    offsets_dimensions: [u32; 4],
    shell_counts: [u32; 4],
}

impl WebGpuContext {
    /// Assemble offsite g-xTB EHT/H0 AO blocks on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_eht_assemble_ao_blocks_f32(
        &self,
        blocks: &[GxtbEhtAoBlockF32],
    ) -> Result<Vec<Vec<f32>>> {
        let total_values = validate_gxtb_eht_ao_blocks_f32(blocks)?;
        if blocks.is_empty() {
            return Ok(Vec::new());
        }

        let total_factors = blocks.iter().try_fold(0usize, |total, block| {
            let count = (block.row_shell_count as usize)
                .checked_mul(block.col_shell_count as usize)
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "WebGPU g-xTB EHT shell-factor extent overflows usize".to_string(),
                    )
                })?;
            total.checked_add(count).ok_or_else(|| {
                Error::InvalidInput(
                    "WebGPU g-xTB EHT packed shell-factor extent overflows usize".to_string(),
                )
            })
        })?;

        let mut packed_blocks = Vec::with_capacity(blocks.len());
        let mut packed_overlap = Vec::with_capacity(total_values);
        let mut packed_factors = Vec::with_capacity(total_factors);
        for block in blocks {
            let rows = gxtb_diatomic_dimension_f32(block.row_shell_count)?;
            let cols = gxtb_diatomic_dimension_f32(block.col_shell_count)?;
            packed_blocks.push(GxtbEhtAoBlockGpu {
                offsets_dimensions: [
                    to_u32(packed_overlap.len(), "g-xTB EHT AO value offset")?,
                    to_u32(packed_factors.len(), "g-xTB EHT AO factor offset")?,
                    to_u32(rows, "g-xTB EHT AO row dimension")?,
                    to_u32(cols, "g-xTB EHT AO column dimension")?,
                ],
                shell_counts: [block.row_shell_count, block.col_shell_count, 0, 0],
            });
            packed_overlap.extend_from_slice(&block.scaled_overlap);
            packed_factors.extend_from_slice(&block.shell_factors);
        }

        let params = GxtbEhtAoParamsGpu {
            block_count: to_u32(blocks.len(), "g-xTB EHT AO block count")?,
            value_count: to_u32(total_values, "g-xTB EHT AO value count")?,
            factor_count: to_u32(total_factors, "g-xTB EHT AO factor count")?,
            reserved0: 0,
        };
        let params_buffer = self.create_uniform("g-xTB EHT AO params", &params);
        let blocks_buffer = self.create_storage("g-xTB EHT AO blocks", &packed_blocks)?;
        let overlap_buffer = self.create_storage("g-xTB EHT AO scaled overlap", &packed_overlap)?;
        let factors_buffer = self.create_storage("g-xTB EHT AO shell factors", &packed_factors)?;
        let output_buffer = self.create_output::<f32>("g-xTB EHT AO output", total_values)?;
        self.dispatch(
            find_kernel("gxtb_eht_ao_block_main")?,
            &[
                (0, &params_buffer),
                (1, &blocks_buffer),
                (2, &overlap_buffer),
                (3, &factors_buffer),
                (4, &output_buffer),
            ],
            linear_workgroups_2d(params.block_count),
        );
        let packed_output =
            self.readback::<f32>(&output_buffer, total_values, "g-xTB EHT AO output")?;

        let mut cursor = 0usize;
        blocks
            .iter()
            .enumerate()
            .map(|(block_index, block)| {
                let end = cursor
                    .checked_add(block.scaled_overlap.len())
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "WebGPU g-xTB EHT AO output range overflows usize".to_string(),
                        )
                    })?;
                let output = packed_output
                    .get(cursor..end)
                    .ok_or_else(|| {
                        Error::External(format!(
                            "WebGPU g-xTB EHT AO output is truncated at block {block_index}"
                        ))
                    })?
                    .to_vec();
                cursor = end;
                if !output.iter().all(|value| value.is_finite()) {
                    return Err(Error::Numerical(format!(
                        "WebGPU g-xTB EHT AO block {block_index} produced a non-finite value"
                    )));
                }
                Ok(output)
            })
            .collect()
    }
}

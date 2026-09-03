use super::gxtb_diatomic_dimension_f32;
use crate::error::{Error, Result};

/// One cumulative offsite g-xTB EHT/H0 atom-pair block.
///
/// `scaled_overlap` is the already transformed diatomic-frame overlap block.
/// `shell_factors` is row-major over local row/Bra and column/Ket shells and
/// contains the complete SI Eq. 64 shell-pair prefactor.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbEhtAoBlockF32 {
    pub row_shell_count: u32,
    pub col_shell_count: u32,
    pub scaled_overlap: Vec<f32>,
    pub shell_factors: Vec<f32>,
}

pub(crate) fn validate_gxtb_eht_ao_blocks_f32(blocks: &[GxtbEhtAoBlockF32]) -> Result<usize> {
    let mut total_values = 0usize;
    for (block_index, block) in blocks.iter().enumerate() {
        let rows = gxtb_diatomic_dimension_f32(block.row_shell_count)?;
        let cols = gxtb_diatomic_dimension_f32(block.col_shell_count)?;
        let value_count = rows.checked_mul(cols).ok_or_else(|| {
            Error::InvalidInput(format!(
                "native-f32 g-xTB EHT AO block {block_index} extent overflows usize"
            ))
        })?;
        let factor_count = (block.row_shell_count as usize)
            .checked_mul(block.col_shell_count as usize)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "native-f32 g-xTB EHT AO block {block_index} shell-factor extent overflows usize"
                ))
            })?;
        if block.scaled_overlap.len() != value_count {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB EHT AO block {block_index} needs {value_count} overlap values, got {}",
                block.scaled_overlap.len()
            )));
        }
        if block.shell_factors.len() != factor_count {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB EHT AO block {block_index} needs {factor_count} shell factors, got {}",
                block.shell_factors.len()
            )));
        }
        if !block.scaled_overlap.iter().all(|value| value.is_finite())
            || !block.shell_factors.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB EHT AO block {block_index} contains a non-finite value"
            )));
        }
        total_values = total_values.checked_add(value_count).ok_or_else(|| {
            Error::InvalidInput("native-f32 g-xTB EHT AO packed extent overflows usize".to_string())
        })?;
    }
    Ok(total_values)
}

#[inline]
fn cumulative_ao_shell_index(ao: usize) -> usize {
    if ao >= 9 {
        3
    } else if ao >= 4 {
        2
    } else if ao >= 1 {
        1
    } else {
        0
    }
}

/// Assemble offsite g-xTB EHT/H0 AO blocks from validated chemistry primitives.
///
/// This is SI Sec. 1.7.1 Eq. 64 after the shell-pair scalar and the
/// diatomic-frame scaled overlap have been evaluated independently.
pub(crate) fn gxtb_eht_assemble_ao_blocks_f32(
    blocks: &[GxtbEhtAoBlockF32],
) -> Result<Vec<Vec<f32>>> {
    validate_gxtb_eht_ao_blocks_f32(blocks)?;
    blocks
        .iter()
        .enumerate()
        .map(|(block_index, block)| {
            let rows = gxtb_diatomic_dimension_f32(block.row_shell_count)?;
            let cols = gxtb_diatomic_dimension_f32(block.col_shell_count)?;
            let mut output = vec![0.0_f32; rows * cols];
            for row in 0..rows {
                let row_shell = cumulative_ao_shell_index(row);
                for col in 0..cols {
                    let col_shell = cumulative_ao_shell_index(col);
                    let factor =
                        block.shell_factors[row_shell * block.col_shell_count as usize + col_shell];
                    output[row * cols + col] = block.scaled_overlap[row * cols + col] * factor;
                }
            }
            if !output.iter().all(|value| value.is_finite()) {
                return Err(Error::Numerical(format!(
                    "native-f32 g-xTB EHT AO block {block_index} produced a non-finite value"
                )));
            }
            Ok(output)
        })
        .collect()
}

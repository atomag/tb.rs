use crate::error::{Error, Result};

pub(crate) const GXTB_DIATOMIC_MAX_SHELL_COUNT: u32 = 4;
const GXTB_DIATOMIC_MAX_DIMENSION: usize = 16;
const GXTB_DIATOMIC_MAX_VALUES: usize = GXTB_DIATOMIC_MAX_DIMENSION * GXTB_DIATOMIC_MAX_DIMENSION;

/// One cumulative atom-pair overlap block in tblite AO order.
///
/// `row_shell_count` and `col_shell_count` count contiguous `s,p,d,f` shells,
/// so the corresponding AO dimensions are their squares. The production g-xTB
/// H0 traversal transforms the full atom-pair block before slicing shell pairs.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbDiatomicOverlapBlockF32 {
    pub row_shell_count: u32,
    pub col_shell_count: u32,
    /// Displacement used to orient the diatomic z-axis.
    pub displacement: [f32; 3],
    /// Sigma, pi, and delta scaling factors.
    pub scales: [f32; 3],
    /// Row-major cumulative atom-pair overlap block.
    pub overlap: Vec<f32>,
}

#[inline]
pub(crate) fn gxtb_diatomic_dimension_f32(shell_count: u32) -> Result<usize> {
    if shell_count == 0 || shell_count > GXTB_DIATOMIC_MAX_SHELL_COUNT {
        return Err(Error::InvalidInput(format!(
            "native-f32 g-xTB diatomic transform supports 1..={} contiguous shells, got {shell_count}",
            GXTB_DIATOMIC_MAX_SHELL_COUNT
        )));
    }
    let count = shell_count as usize;
    Ok(count * count)
}

pub(crate) fn validate_gxtb_diatomic_overlap_blocks_f32(
    blocks: &[GxtbDiatomicOverlapBlockF32],
) -> Result<usize> {
    let mut total_values = 0usize;
    for (block_index, block) in blocks.iter().enumerate() {
        let rows = gxtb_diatomic_dimension_f32(block.row_shell_count)?;
        let cols = gxtb_diatomic_dimension_f32(block.col_shell_count)?;
        let expected = rows.checked_mul(cols).ok_or_else(|| {
            Error::InvalidInput(format!(
                "native-f32 g-xTB diatomic block {block_index} extent overflows usize"
            ))
        })?;
        if block.overlap.len() != expected {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB diatomic block {block_index} needs {expected} values for ({rows},{cols}), got {}",
                block.overlap.len()
            )));
        }
        let distance_squared = block
            .displacement
            .iter()
            .map(|value| value * value)
            .sum::<f32>();
        if !block.displacement.iter().all(|value| value.is_finite())
            || !distance_squared.is_finite()
            || distance_squared <= f32::MIN_POSITIVE
            || !block.scales.iter().all(|value| value.is_finite())
            || !block.overlap.iter().all(|value| value.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "native-f32 g-xTB diatomic block {block_index} contains invalid geometry, scales, or overlap values"
            )));
        }
        total_values = total_values.checked_add(expected).ok_or_else(|| {
            Error::InvalidInput(
                "native-f32 g-xTB diatomic packed extent overflows usize".to_string(),
            )
        })?;
    }
    Ok(total_values)
}

#[inline]
fn transform_index(row: usize, col: usize) -> usize {
    row * GXTB_DIATOMIC_MAX_DIMENSION + col
}

/// Build the released g-xTB value-path harmonic matrix in tblite AO order.
///
/// The formulas are g-xTB SI Sec. 1.3, Eqs. 29-38. The d-column swap preserves
/// the separately named released g-xTB accumulation boundary pinned by
/// `component_boundary/mno2_diat_trafo_dd.json` in the production f64 path.
fn released_gxtb_transform_f32(
    shell_count: u32,
    displacement: [f32; 3],
) -> [f32; GXTB_DIATOMIC_MAX_VALUES] {
    let dimension = (shell_count as usize) * (shell_count as usize);
    let mut transform = [0.0_f32; GXTB_DIATOMIC_MAX_VALUES];
    transform[transform_index(0, 0)] = 1.0;
    if shell_count == 1 {
        return transform;
    }

    let length = displacement
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    let normalized = displacement.map(|value| value / length);
    // Match the exact polar-axis branch in the WGSL implementation; the
    // normalized cosine is rounded and is unsuitable for classifying x=y=0.
    // This is the existing tblite harmonic matrix's cos(phi)=1 polar gauge.
    let axial = displacement[0] == 0.0 && displacement[1] == 0.0;
    let cost = if axial {
        displacement[2].signum()
    } else {
        normalized[2]
    };
    let (sint, cosp, sinp) = if axial || cost.abs() == 1.0 {
        (0.0, 1.0, 0.0)
    } else if cost.abs() == 0.0 {
        (1.0, normalized[0], normalized[1])
    } else {
        let sint = normalized[0]
            .mul_add(normalized[0], normalized[1] * normalized[1])
            .sqrt();
        (sint, normalized[0] / sint, normalized[1] / sint)
    };

    transform[transform_index(3, 2)] = sint * cosp;
    transform[transform_index(1, 2)] = sint * sinp;
    transform[transform_index(2, 2)] = cost;
    transform[transform_index(3, 3)] = cost * cosp;
    transform[transform_index(1, 3)] = cost * sinp;
    transform[transform_index(2, 3)] = -sint;
    transform[transform_index(3, 1)] = -sinp;
    transform[transform_index(1, 1)] = cosp;

    if shell_count >= 3 {
        let cos2t = cost * cost - sint * sint;
        let sin2t = 2.0 * sint * cost;
        let cos2p = cosp * cosp - sinp * sinp;
        let sin2p = 2.0 * sinp * cosp;
        let sqrt3 = 3.0_f32.sqrt();
        let dxy = 4;
        let dyz = 5;
        let dz2 = 6;
        let dxz = 7;
        let dx2y2 = 8;

        transform[transform_index(dz2, dz2)] = 0.5 * (3.0 * cost * cost - 1.0);
        transform[transform_index(dxz, dz2)] = 0.5 * sqrt3 * sin2t * cosp;
        transform[transform_index(dyz, dz2)] = 0.5 * sqrt3 * sin2t * sinp;
        transform[transform_index(dx2y2, dz2)] = 0.5 * sqrt3 * sint * sint * cos2p;
        transform[transform_index(dxy, dz2)] = 0.5 * sqrt3 * sint * sint * sin2p;

        transform[transform_index(dz2, dxz)] = -0.5 * sqrt3 * sin2t;
        transform[transform_index(dxz, dxz)] = cos2t * cosp;
        transform[transform_index(dyz, dxz)] = cos2t * sinp;
        transform[transform_index(dx2y2, dxz)] = 0.5 * sin2t * cos2p;
        transform[transform_index(dxy, dxz)] = 0.5 * sin2t * sin2p;

        transform[transform_index(dxz, dyz)] = -cost * sinp;
        transform[transform_index(dyz, dyz)] = cost * cosp;
        transform[transform_index(dx2y2, dyz)] = -sint * sin2p;
        transform[transform_index(dxy, dyz)] = sint * cos2p;

        transform[transform_index(dz2, dx2y2)] = 0.5 * sqrt3 * sint * sint;
        transform[transform_index(dxz, dx2y2)] = -0.5 * sin2t * cosp;
        transform[transform_index(dyz, dx2y2)] = -0.5 * sin2t * sinp;
        transform[transform_index(dx2y2, dx2y2)] = 0.5 * (1.0 + cost * cost) * cos2p;
        transform[transform_index(dxy, dx2y2)] = 0.5 * (1.0 + cost * cost) * sin2p;

        transform[transform_index(dxz, dxy)] = sint * sinp;
        transform[transform_index(dyz, dxy)] = -sint * cosp;
        transform[transform_index(dx2y2, dxy)] = -cost * sin2p;
        transform[transform_index(dxy, dxy)] = cost * cos2p;
    }

    if shell_count >= 4 {
        for index in 9..16 {
            transform[transform_index(index, index)] = 1.0;
        }
    }

    if shell_count >= 3 {
        for row in 0..dimension {
            transform.swap(transform_index(row, 4), transform_index(row, 8));
        }
    }
    transform
}

#[inline]
fn diatomic_element_scale_f32(
    row: usize,
    col: usize,
    row_shell_count: u32,
    col_shell_count: u32,
    scales: [f32; 3],
) -> f32 {
    let sigma = (row == 0 && col == 0)
        || (row_shell_count > 1 && row == 2 && col == 0)
        || (col_shell_count > 1 && row == 0 && col == 2)
        || (row_shell_count > 1 && col_shell_count > 1 && row == 2 && col == 2)
        || (row_shell_count > 2 && col_shell_count > 1 && row == 6 && col == 2)
        || (row_shell_count > 1 && col_shell_count > 2 && row == 2 && col == 6)
        || (row_shell_count > 2 && row == 6 && col == 0)
        || (col_shell_count > 2 && row == 0 && col == 6)
        || (row_shell_count > 2 && col_shell_count > 2 && row == 6 && col == 6);
    if sigma {
        return scales[0];
    }

    let pi = (row_shell_count > 1
        && col_shell_count > 1
        && ((row == 3 && col == 3) || (row == 1 && col == 1)))
        || (row_shell_count > 2
            && col_shell_count > 1
            && ((row == 7 && col == 3) || (row == 5 && col == 1)))
        || (row_shell_count > 1
            && col_shell_count > 2
            && ((row == 3 && col == 7) || (row == 1 && col == 5)))
        || (row_shell_count > 2
            && col_shell_count > 2
            && ((row == 7 && col == 7) || (row == 5 && col == 5)));
    if pi {
        return scales[1];
    }

    let delta = row_shell_count > 2
        && col_shell_count > 2
        && ((row == 8 && col == 8) || (row == 4 && col == 4));
    if delta {
        scales[2]
    } else {
        1.0
    }
}

fn transform_block_f32(block: &GxtbDiatomicOverlapBlockF32) -> Vec<f32> {
    let rows = (block.row_shell_count as usize) * (block.row_shell_count as usize);
    let cols = (block.col_shell_count as usize) * (block.col_shell_count as usize);
    let max_shell_count = block.row_shell_count.max(block.col_shell_count);
    let transform = released_gxtb_transform_f32(max_shell_count, block.displacement);
    let mut stage0 = [0.0_f32; GXTB_DIATOMIC_MAX_VALUES];
    let mut stage1 = [0.0_f32; GXTB_DIATOMIC_MAX_VALUES];

    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0.0_f32;
            for depth in 0..rows {
                sum = transform[transform_index(depth, row)]
                    .mul_add(block.overlap[depth * cols + col], sum);
            }
            stage0[row * cols + col] = sum;
        }
    }

    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0.0_f32;
            for depth in 0..cols {
                sum =
                    stage0[row * cols + depth].mul_add(transform[transform_index(depth, col)], sum);
            }
            stage1[row * cols + col] = sum
                * diatomic_element_scale_f32(
                    row,
                    col,
                    block.row_shell_count,
                    block.col_shell_count,
                    block.scales,
                );
        }
    }

    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0.0_f32;
            for depth in 0..rows {
                sum =
                    transform[transform_index(row, depth)].mul_add(stage1[depth * cols + col], sum);
            }
            stage0[row * cols + col] = sum;
        }
    }

    let mut output = vec![0.0_f32; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0.0_f32;
            for depth in 0..cols {
                sum =
                    stage0[row * cols + depth].mul_add(transform[transform_index(col, depth)], sum);
            }
            output[row * cols + col] = sum;
        }
    }
    output
}

/// Transform and scale cumulative g-xTB H0 overlap blocks in native f32.
pub(crate) fn gxtb_diatomic_scaled_overlap_blocks_f32(
    blocks: &[GxtbDiatomicOverlapBlockF32],
) -> Result<Vec<GxtbDiatomicOverlapBlockF32>> {
    validate_gxtb_diatomic_overlap_blocks_f32(blocks)?;
    blocks
        .iter()
        .enumerate()
        .map(|(block_index, block)| {
            let overlap = transform_block_f32(block);
            if !overlap.iter().all(|value| value.is_finite()) {
                return Err(Error::Numerical(format!(
                    "native-f32 g-xTB diatomic block {block_index} produced a non-finite value"
                )));
            }
            Ok(GxtbDiatomicOverlapBlockF32 {
                overlap,
                ..block.clone()
            })
        })
        .collect()
}

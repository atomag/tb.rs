/// Build a decompiled `get_kfock` source field by elementwise matrix product.
///
/// The x64 source-setup slice records direct stores into `iStack_920` where
/// values loaded from `var_760h` are multiplied by a second same-shaped matrix
/// before the recovered Hadamard clusters consume `iStack_920`. This helper
/// ports only that proven source-field primitive; the caller still owns the
/// paper-level meaning of each input matrix.
pub fn gxtb_source_field_elementwise_product(
    lhs: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    if lhs.dim() != rhs.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field product needs same-shaped matrices, got {:?} and {:?}",
            lhs.dim(),
            rhs.dim()
        )));
    }

    let mut out = Array2::zeros(lhs.dim());
    for (((row, col), &lhs_value), &rhs_value) in lhs.indexed_iter().zip(rhs.iter()) {
        if !lhs_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field lhs({row},{col}) must be finite, got {lhs_value}"
            )));
        }
        if !rhs_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field rhs({row},{col}) must be finite, got {rhs_value}"
            )));
        }
        let value = lhs_value * rhs_value;
        if !value.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock source-field product({row},{col}) is invalid: {value}"
            )));
        }
        out[[row, col]] = value;
    }

    Ok(out)
}

/// Build the recovered `iStack_920` product source from `var_760`.
///
/// x64 `get_kfock` has two direct elementwise-product store blocks at lines
/// 2084 and 2254 where the current `var_760` row is multiplied by a companion
/// source row and stored into `iStack_920`. The companion descriptor differs
/// between optimized branches, so callers keep that source explicit; this
/// helper names the recovered destination and ports only the reviewed
/// `iStack_920[row,col] = var_760[row,col] * source[row,col]` semantics.
pub fn gxtb_get_kfock_density_overlap_product_source(
    density_overlap_source_matrix: ArrayView2<'_, Real>,
    source_factor: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    gxtb_source_field_elementwise_product(density_overlap_source_matrix, source_factor)
}

/// Descriptor for the x64 `get_kfock` RHS source-factor view used by the
/// `var_760h -> iStack_920` elementwise-product stores.
///
/// The reviewed line-2084/2254 stores multiply each `var_760` element by a
/// same-shaped source operand rooted in the `var_4a0h` descriptor chain. This
/// type lowers only the already recovered Fortran descriptor arithmetic into a
/// Rust slice view; it is not yet the paper-level onsite-RI/BO chemistry label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockSourceFactorDescriptorInput {
    pub base_offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub row_stride: isize,
    pub col_stride: isize,
}

/// Select the decompiled RHS source-factor view for the recovered
/// `iStack_920 = var_760 * source_factor` product.
///
/// This ports the descriptor-selection part of the x64 line-2084/2254 product
/// blocks while keeping the final BO/onsite-RI meaning explicit. The returned
/// view may be strided; callers that consume it through
/// [`gxtb_get_kfock_density_overlap_product_source`] get the finite-value checks at
/// the multiplication boundary.
pub fn gxtb_get_kfock_density_overlap_product_factor_view<'a>(
    data: &'a [Real],
    input: GxtbKfockSourceFactorDescriptorInput,
) -> Result<ArrayView2<'a, Real>> {
    gxtb_get_kfock_hadamard_current_source_view(
        data,
        "g-xTB get_kfock iStack_920 source-factor descriptor",
        input.base_offset,
        input.rows,
        input.cols,
        input.row_stride,
        input.col_stride,
    )
}

/// Build `iStack_920` from `var_760` and a descriptor-selected source factor.
///
/// This removes one more caller-side ambiguity from the decompile-to-Rust path:
/// the caller still provides the backing source data, but the x64 descriptor
/// offsets/strides now decide which AO block is multiplied into `iStack_920`.
pub fn gxtb_get_kfock_density_overlap_product_source_from_factor_descriptor(
    density_overlap_source_matrix: ArrayView2<'_, Real>,
    source_factor_data: &[Real],
    source_factor: GxtbKfockSourceFactorDescriptorInput,
) -> Result<Array2<Real>> {
    let source_factor =
        gxtb_get_kfock_density_overlap_product_factor_view(source_factor_data, source_factor)?;
    gxtb_get_kfock_density_overlap_product_source(density_overlap_source_matrix, source_factor)
}


/// Safe Rust source-field port of the closed g-xTB `wrap_daxpy` call.
///
/// The x64 finite `get_kfock` source setup calls
/// `tblite_blas_level1_mp_wrap_daxpy_` before the final source-field BLAS
/// products. This keeps the BLAS level-1 primitive explicit as
/// `Y := alpha * X + Y`, without relying on external BLAS.
pub fn gxtb_source_field_daxpy(
    xvec: ArrayView1<'_, Real>,
    yvec: ArrayView1<'_, Real>,
    alpha: Real,
) -> Result<Array1<Real>> {
    if xvec.len() != yvec.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field daxpy needs same-length vectors, got X={} Y={}",
            xvec.len(),
            yvec.len()
        )));
    }
    if !alpha.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field daxpy needs finite alpha, got {alpha}"
        )));
    }

    let mut out = Array1::zeros(xvec.len());
    for (index, (&x_value, &y_value)) in xvec.iter().zip(yvec.iter()).enumerate() {
        if !x_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field daxpy X({index}) must be finite, got {x_value}"
            )));
        }
        if !y_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field daxpy Y({index}) must be finite, got {y_value}"
            )));
        }
        let value = alpha * x_value + y_value;
        if !value.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock source-field daxpy result({index}) is invalid: {value}"
            )));
        }
        out[index] = value;
    }

    Ok(out)
}

/// Apply the recovered `get_kfock` column-scaled DAXPY source-field pattern.
///
/// The reviewed x64 setup around lines 3211 and 3283 loads one scalar per
/// column from a source vector (`iStack_520` or `iStack_580`), multiplies it by
/// a closed literal (`0.25` or `0.5`), then calls `wrap_daxpy` on the current
/// source/destination vector descriptor. This helper ports that matrix-level
/// pattern as `target[:,j] += prefactor * column_scales[j] * source[:,j]`.
pub fn gxtb_source_field_scaled_column_daxpy(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    column_scales: ArrayView1<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    if target.dim() != source.dim() || column_scales.len() != source.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock column-scaled daxpy needs matching source/target matrices and one scale per column, got target={:?} source={:?} scales={}",
            target.dim(),
            source.dim(),
            column_scales.len()
        )));
    }
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock column-scaled daxpy needs finite prefactor, got {prefactor}"
        )));
    }

    for column in 0..source.ncols() {
        let scale = column_scales[column];
        if !scale.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock column-scaled daxpy scale({column}) must be finite, got {scale}"
            )));
        }
        let alpha = prefactor * scale;
        if !alpha.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock column-scaled daxpy alpha({column}) is invalid: {alpha}"
            )));
        }
        let current = target.column(column).to_owned();
        let updated = gxtb_source_field_daxpy(source.column(column), current.view(), alpha)?;
        target.column_mut(column).assign(&updated);
    }

    Ok(())
}

fn gxtb_get_kfock_apply_post_cluster3_ao_cache_row_daxpy_update(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    row_scales: ArrayView1<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    if target.dim() != source.dim() || row_scales.len() != source.nrows() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock AO-cache row-scaled daxpy needs matching source/target matrices and one scale per row, got target={:?} source={:?} scales={}",
            target.dim(),
            source.dim(),
            row_scales.len()
        )));
    }
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock AO-cache row-scaled daxpy needs finite prefactor, got {prefactor}"
        )));
    }

    for row in 0..source.nrows() {
        let scale = row_scales[row];
        if !scale.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock AO-cache row-scaled daxpy scale({row}) must be finite, got {scale}"
            )));
        }
        let alpha = prefactor * scale;
        if !alpha.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock AO-cache row-scaled daxpy alpha({row}) is invalid: {alpha}"
            )));
        }
        let current = target.row(row).to_owned();
        let updated = gxtb_source_field_daxpy(source.row(row), current.view(), alpha)?;
        target.row_mut(row).assign(&updated);
    }

    Ok(())
}

/// Apply the two reviewed finite `get_kfock` DAXPY setup updates.
///
/// Line 3211 uses the `0.25` literal with scales loaded from `iStack_520`.
/// Line 3283 uses the `0.5` literal with scales loaded from `iStack_580`.
/// The descriptor-to-chemistry mapping is still explicit at the call site; this
/// helper only fixes the recovered source-field arithmetic.
pub fn gxtb_get_kfock_apply_recovered_daxpy_updates(
    target_025: &mut Array2<Real>,
    source_025: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    target_05: &mut Array2<Real>,
    source_05: ArrayView2<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    gxtb_source_field_scaled_column_daxpy(
        target_025,
        source_025,
        onsite_fx_density_column_scales,
        0.25,
    )?;
    gxtb_source_field_scaled_column_daxpy(
        target_05,
        source_05,
        onsite_fx_density_overlap_diagonal_scales,
        0.5,
    )?;

    Ok(())
}

/// Apply the recovered x64 line-3211 DAXPY update from `var_4a0h`.
///
/// The finite `get_kfock` decompile loads one scale per column from
/// `iStack_520`, multiplies it by the literal `0.25`, and calls `wrap_daxpy`
/// with a `var_4a0h` source descriptor and `var_760h` destination column. This
/// wrapper names that exact recovered source-field update while leaving the
/// final BO/onsite-RI chemistry label explicit.
pub fn gxtb_get_kfock_apply_symmetric_source_line3211_daxpy_update(
    density_overlap_source_matrix: &mut Array2<Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    gxtb_source_field_scaled_column_daxpy(
        density_overlap_source_matrix,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        0.25,
    )
}

/// Apply the recovered x64 line-3283 DAXPY update from `var_4a0h`.
///
/// After the late `var_4a0h` DSYMM/DGEMM segment, finite `get_kfock` builds an
/// `iStack_628` destination descriptor, loads one scale per column from
/// `iStack_580`, multiplies it by the literal `0.5`, and calls `wrap_daxpy`
/// with an `iStack_670` descriptor rooted at `var_4a0h`. The following
/// `iStack_5e0` scalar scatter remains a separate recovered operation.
pub fn gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_update(
    half_daxpy_workspace: &mut Array2<Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    gxtb_source_field_scaled_column_daxpy(
        half_daxpy_workspace,
        symmetric_source_matrix,
        onsite_fx_density_overlap_diagonal_scales,
        0.5,
    )
}

/// Apply the recovered line-3283 DAXPY and scalar scatter sequence.
///
/// The x64 branch first updates `iStack_628` from the `var_4a0h`-rooted
/// `iStack_670` descriptor with the `0.5 * iStack_580[j]` DAXPY scale, then
/// immediately performs the explicit-index `0.25 * iStack_5e0` scalar scatter
/// into the caller's target descriptor. Descriptor-index arithmetic remains
/// caller-owned until the surrounding `iStack_d0` layout is fully labeled.
pub fn gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_and_scatter(
    half_daxpy_workspace: &mut Array2<Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    scatter_target: ArrayViewMut1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    target_indices: &[usize],
) -> Result<()> {
    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_update(
        half_daxpy_workspace,
        symmetric_source_matrix,
        onsite_fx_density_overlap_diagonal_scales,
    )?;
    gxtb_get_kfock_apply_recovered_quarter_scatter_add(
        scatter_target,
        onsite_fx_product_row_sum,
        target_indices,
    )
}

/// Build the recovered `iStack_800` source vector from the current `var_4a8` column.
///
/// The finite x64 `get_kfock` branch stores `var_798h._4_4_` as a one-based
/// loop index, computes the descriptor base `(index - lower_bound) * stride`
/// at lines 1458 and 1470, copies that current `var_4a8` column into
/// `iStack_800` at lines 1487-1495 plus the scalar tail at lines 1510-1512,
/// and then passes `&iStack_800` to the line-1529 `onsite_fx_symv` call. This
/// helper ports only that clear producer. The later `iStack_860` and
/// `iStack_8c0` scratch producers remain explicit until their descriptor
/// lower-bound arithmetic is fully assigned.
pub fn gxtb_get_kfock_density_current_column_source(
    density_source_matrix: ArrayView2<'_, Real>,
    one_based_column: usize,
) -> Result<Array1<Real>> {
    if one_based_column == 0 || one_based_column > density_source_matrix.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock var_4a8 current column index must be in 1..={}, got {one_based_column}",
            density_source_matrix.ncols()
        )));
    }

    let column = one_based_column - 1;
    let mut source = Array1::zeros(density_source_matrix.nrows());
    for row in 0..density_source_matrix.nrows() {
        let value = density_source_matrix[[row, column]];
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock var_4a8 current-column source ({row},{column}) must be finite, got {value}"
            )));
        }
        source[row] = value;
    }

    Ok(source)
}

/// Build the recovered `iStack_860` source vector from the `var_760` diagonal.
///
/// After the line-1529 `onsite_fx_symv` call, x64 `get_kfock` copies
/// `var_760` into `iStack_860` at lines 1543-1550 and 1564-1566 before the
/// line-1582 `onsite_fx_symv` call. The descriptor state is explicit in the
/// same function: `var_708 = 1`, `var_720 = 1`, row stride is `8`, and column
/// stride is `var_710`. Substituting those bounds into the recovered address
/// formula selects `var_760[k,k]`. This helper ports only that diagonal
/// producer; it does not assign the later BO/onsite-RI chemistry labels.
pub fn gxtb_get_kfock_density_overlap_diagonal_source(
    density_overlap_source_matrix: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    if density_overlap_source_matrix.nrows() != density_overlap_source_matrix.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock var_760 diagonal source needs a square matrix, got {:?}",
            density_overlap_source_matrix.dim()
        )));
    }

    let mut source = Array1::zeros(density_overlap_source_matrix.nrows());
    for index in 0..density_overlap_source_matrix.nrows() {
        let value = density_overlap_source_matrix[[index, index]];
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock var_760 diagonal source ({index},{index}) must be finite, got {value}"
            )));
        }
        source[index] = value;
    }

    Ok(source)
}

/// Build the recovered `iStack_8c0` source vector from `iStack_920` row sums.
///
/// The x64 finite `get_kfock` branch zeroes the temporary `puVar29` scratch
/// vector at lines 2274-2297, accumulates row pairs plus an optional tail from
/// `iStack_920` into it at lines 2324-2460, copies that vector to `iStack_8c0`
/// at lines 2474-2490, and passes `&iStack_8c0` to the line-2505
/// `onsite_fx_symv` call. The vectorized pair loop is a column-wise row
/// reduction, so this safe Rust helper exposes the semantic source as
/// `source[col] = sum_row iStack_920[row,col]`. The upstream construction of
/// `iStack_920` and final BO/onsite-RI labels remain caller-owned.
pub fn gxtb_get_kfock_product_row_sum_source(
    density_overlap_product: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    let mut source: Array1<Real> = Array1::zeros(density_overlap_product.ncols());
    for row in 0..density_overlap_product.nrows() {
        for column in 0..density_overlap_product.ncols() {
            let value = density_overlap_product[[row, column]];
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB get_kfock iStack_920 row-sum source ({row},{column}) must be finite, got {value}"
                )));
            }
            let updated = source[column] + value;
            if !updated.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB get_kfock iStack_920 row-sum source column {column} overflowed to {updated}"
                )));
            }
            source[column] = updated;
        }
    }

    Ok(source)
}

/// Apply the recovered x64 `get_kfock` line-3283 scalar scatter update.
///
/// Immediately after the second recovered DAXPY loop, the decompile loads one
/// scalar from `iStack_5e0`, loads an existing target scalar through the
/// descriptor-index arithmetic around `iStack_d0`, and stores
/// `old + 0.25 * iStack_5e0[k]` using `vfmadd213sd`. The descriptor arithmetic
/// is still caller-owned; this helper ports only the safe explicit-index
/// scatter-add and keeps the recovered `0.25` literal named.
pub fn gxtb_get_kfock_apply_recovered_quarter_scatter_add(
    mut target: ArrayViewMut1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    target_indices: &[usize],
) -> Result<()> {
    if onsite_fx_product_row_sum.len() != target_indices.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock line-3283 scatter add needs one target index per iStack_5e0 scalar, got {} values and {} indices",
            onsite_fx_product_row_sum.len(),
            target_indices.len()
        )));
    }

    for (slot, (&source_value, &target_index)) in onsite_fx_product_row_sum
        .iter()
        .zip(target_indices.iter())
        .enumerate()
    {
        if target_index >= target.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3283 scatter target index {target_index} for slot {slot} is out of bounds for length {}",
                target.len()
            )));
        }
        if !source_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3283 iStack_5e0 scalar {slot} must be finite, got {source_value}"
            )));
        }
        let previous = target[target_index];
        if !previous.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3283 target scalar {target_index} must start finite, got {previous}"
            )));
        }
        let updated = source_value.mul_add(GXTB_KFOCK_LINE_3283_SCATTER_PREFACTOR, previous);
        if !updated.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock line-3283 scatter result for slot {slot} is invalid: {updated}"
            )));
        }
        target[target_index] = updated;
    }

    Ok(())
}

/// Descriptor fields for the recovered x64 `get_kfock` line-3297 scatter index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockLine3297ScatterIndexInput {
    /// Length of the flattened target buffer addressed by the recovered store.
    pub target_len: usize,
    /// Number of loop slots to translate into target indices.
    pub slot_count: usize,
    /// Outer descriptor index loaded as `var_798h._4_4_`.
    pub outer_index: isize,
    /// Outer descriptor lower bound loaded from `iStack_d0 + 0x420`.
    pub outer_lower_bound: isize,
    /// Element-normalized outer stride corresponding to `iStack_d0 + 0x418`.
    pub outer_stride: isize,
    /// Column descriptor lower bound loaded from `iStack_d0 + 0x408`.
    pub column_lower_bound: isize,
    /// Element-normalized column stride corresponding to `iStack_d0 + 0x400`.
    pub column_stride: isize,
    /// Diagonal descriptor lower bound loaded from `iStack_d0 + 0x3f0`.
    pub diagonal_lower_bound: isize,
}

/// Translate the recovered x64 line-3297 scatter descriptor arithmetic.
///
/// Lines 3286-3297 compute `iVar46` from the current loop slot, increment the
/// loop slot for the column descriptor, then read/write
/// `base + byte_outer_stride*(outer-lower) + byte_column_stride*(slot+1-lower)
/// + 8 + 8*(slot-diagonal_lower)`. This helper takes the two byte strides after
/// division by `sizeof(Real)` and returns element indices relative to the target
/// base so the caller can feed them to
/// [`gxtb_get_kfock_apply_recovered_quarter_scatter_add`].
pub fn gxtb_get_kfock_line_3297_scatter_indices(
    input: GxtbKfockLine3297ScatterIndexInput,
) -> Result<Vec<usize>> {
    let outer_delta = input
        .outer_index
        .checked_sub(input.outer_lower_bound)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 outer index overflow: {} - {}",
                input.outer_index, input.outer_lower_bound
            ))
        })?;
    let outer_offset = outer_delta.checked_mul(input.outer_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock line-3297 outer offset overflow: {outer_delta} * {}",
            input.outer_stride
        ))
    })?;

    let mut indices = Vec::with_capacity(input.slot_count);
    for slot in 0..input.slot_count {
        let slot_index = isize::try_from(slot).map_err(|_| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 slot {slot} exceeds isize range"
            ))
        })?;
        let incremented_slot = slot_index.checked_add(1).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 incremented slot overflows for slot {slot}"
            ))
        })?;
        let column_delta = incremented_slot
            .checked_sub(input.column_lower_bound)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_kfock line-3297 column index overflow: {incremented_slot} - {}",
                    input.column_lower_bound
                ))
            })?;
        let column_offset = column_delta
            .checked_mul(input.column_stride)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_kfock line-3297 column offset overflow: {column_delta} * {}",
                    input.column_stride
                ))
            })?;
        let diagonal_offset = slot_index
            .checked_sub(input.diagonal_lower_bound)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_kfock line-3297 diagonal index overflow: {slot_index} - {}",
                    input.diagonal_lower_bound
                ))
            })?;
        let descriptor_index = outer_offset
            .checked_add(column_offset)
            .and_then(|value| value.checked_add(1))
            .and_then(|value| value.checked_add(diagonal_offset))
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_kfock line-3297 target index overflow for slot {slot}"
                ))
            })?;
        if descriptor_index < 0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 target index {descriptor_index} for slot {slot} is negative"
            )));
        }
        let target_index = usize::try_from(descriptor_index).map_err(|_| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 target index {descriptor_index} for slot {slot} exceeds usize range"
            ))
        })?;
        if target_index >= input.target_len {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 target index {target_index} for slot {slot} is out of bounds for length {}",
                input.target_len
            )));
        }
        indices.push(target_index);
    }

    Ok(indices)
}

/// Apply the decompiled `onsite_fx_symv` source setup to every matrix column.
///
/// The x64 `get_kfock` source setup copies current AO slices into temporary
/// descriptors such as `iStack_800`, `iStack_860`, and `iStack_8c0`, calls the
/// recovered `onsite_fx_symv` worker, then stores the output vectors in sibling
/// descriptors (`iStack_520`, `iStack_580`, `iStack_5e0`). This helper is the
/// safe matrix-level adapter around the already-ported vector worker.
pub fn gxtb_source_field_onsite_fx_symv_columns(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<()> {
    if target.dim() != source.dim() || source.nrows() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock onsite-FX source setup needs source/target matrices with {} AO rows and matching shape, got target={:?} source={:?}",
            basis.nao,
            target.dim(),
            source.dim()
        )));
    }

    for column in 0..source.ncols() {
        let source_column = source.column(column).to_vec();
        let mut target_column = target.column(column).to_vec();
        gxtb_onsite_fx_tensor_symv(&mut target_column, &source_column, basis, tensor)?;
        for (row, value) in target_column.into_iter().enumerate() {
            target[[row, column]] = value;
        }
    }

    Ok(())
}


/// Matrix transpose selector matching `ref/tblite` `wrap_dgemm` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbSourceFieldTranspose {
    None,
    Transpose,
}

/// Symmetric-matrix side selector matching BLAS `dsymm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbSourceFieldSymmSide {
    Left,
    Right,
}

/// Symmetric-matrix storage selector matching BLAS `uplo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbSourceFieldTriangle {
    Upper,
    Lower,
}

/// Safe Rust source-field port of `ref/tblite` `wrap_dgemm`.
///
/// The open wrapper defaults to `transa='n'`, `transb='n'`, `alpha=1`, and
/// `beta=0`, then calls BLAS `dgemm` as `C = alpha * op(A) * op(B) + beta * C`.
/// The closed g-xTB `get_kfock` source setup calls the same wrapper before
/// later Hadamard helpers, so this routine keeps a source-field equivalent in
/// production Rust without using external LAPACK/BLAS.
pub fn gxtb_source_field_dgemm(
    amat: ArrayView2<'_, Real>,
    bmat: ArrayView2<'_, Real>,
    cmat: ArrayView2<'_, Real>,
    transa: GxtbSourceFieldTranspose,
    transb: GxtbSourceFieldTranspose,
    alpha: Real,
    beta: Real,
) -> Result<Array2<Real>> {
    if !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dgemm needs finite alpha/beta, got alpha={alpha} beta={beta}"
        )));
    }
    let (m, k_a) = source_field_op_shape(amat, transa);
    let (k_b, n) = source_field_op_shape(bmat, transb);
    if k_a != k_b || cmat.dim() != (m, n) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dgemm shape mismatch: op(A)=({m}, {k_a}), op(B)=({k_b}, {n}), C={:?}",
            cmat.dim()
        )));
    }

    let mut out = Array2::zeros((m, n));
    for row in 0..m {
        for col in 0..n {
            let c_value = cmat[[row, col]];
            if !c_value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB get_kfock source-field dgemm C({row},{col}) must be finite, got {c_value}"
                )));
            }
            let mut acc = 0.0;
            for inner in 0..k_a {
                let a_value = source_field_op_value(amat, transa, row, inner);
                let b_value = source_field_op_value(bmat, transb, inner, col);
                if !a_value.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB get_kfock source-field dgemm op(A)({row},{inner}) must be finite, got {a_value}"
                    )));
                }
                if !b_value.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB get_kfock source-field dgemm op(B)({inner},{col}) must be finite, got {b_value}"
                    )));
                }
                acc += a_value * b_value;
            }
            let value = alpha * acc + beta * c_value;
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB get_kfock source-field dgemm result({row},{col}) is invalid: {value}"
                )));
            }
            out[[row, col]] = value;
        }
    }

    Ok(out)
}

/// Safe Rust source-field port of the closed g-xTB `wrap_dsymm` call.
///
/// The x64 decompile of `tblite_blas_level3_mp_wrap_dsymm_.a` shows defaults
/// `side='l'`, `uplo='u'`, `alpha=1`, `beta=0`, followed by a BLAS `dsymm`
/// call. This keeps that source-field primitive available to the recovered
/// `get_kfock` pipeline as `C = alpha * A_sym * B + beta * C` for
/// [`GxtbSourceFieldSymmSide::Left`] or
/// `C = alpha * B * A_sym + beta * C` for
/// [`GxtbSourceFieldSymmSide::Right`].
pub fn gxtb_source_field_dsymm(
    symmat: ArrayView2<'_, Real>,
    bmat: ArrayView2<'_, Real>,
    cmat: ArrayView2<'_, Real>,
    side: GxtbSourceFieldSymmSide,
    triangle: GxtbSourceFieldTriangle,
    alpha: Real,
    beta: Real,
) -> Result<Array2<Real>> {
    if !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dsymm needs finite alpha/beta, got alpha={alpha} beta={beta}"
        )));
    }
    let (m, n) = bmat.dim();
    if cmat.dim() != (m, n) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dsymm needs B/C matrices with the same shape, got B={:?} C={:?}",
            bmat.dim(),
            cmat.dim()
        )));
    }
    let sym_extent = match side {
        GxtbSourceFieldSymmSide::Left => m,
        GxtbSourceFieldSymmSide::Right => n,
    };
    if symmat.dim() != (sym_extent, sym_extent) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dsymm shape mismatch: side={side:?} needs symmetric A=({sym_extent}, {sym_extent}), got A={:?}, B={:?}, C={:?}",
            symmat.dim(),
            bmat.dim(),
            cmat.dim()
        )));
    }

    let mut out = Array2::zeros((m, n));
    for row in 0..m {
        for col in 0..n {
            let c_value = cmat[[row, col]];
            if !c_value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB get_kfock source-field dsymm C({row},{col}) must be finite, got {c_value}"
                )));
            }

            let mut acc = 0.0;
            match side {
                GxtbSourceFieldSymmSide::Left => {
                    for inner in 0..m {
                        let (a_value, a_row, a_col) =
                            source_field_sym_value(symmat, triangle, row, inner);
                        if !a_value.is_finite() {
                            return Err(Error::InvalidInput(format!(
                                "g-xTB get_kfock source-field dsymm A({a_row},{a_col}) must be finite, got {a_value}"
                            )));
                        }
                        let b_value = bmat[[inner, col]];
                        if !b_value.is_finite() {
                            return Err(Error::InvalidInput(format!(
                                "g-xTB get_kfock source-field dsymm B({inner},{col}) must be finite, got {b_value}"
                            )));
                        }
                        acc += a_value * b_value;
                    }
                }
                GxtbSourceFieldSymmSide::Right => {
                    for inner in 0..n {
                        let b_value = bmat[[row, inner]];
                        if !b_value.is_finite() {
                            return Err(Error::InvalidInput(format!(
                                "g-xTB get_kfock source-field dsymm B({row},{inner}) must be finite, got {b_value}"
                            )));
                        }
                        let (a_value, a_row, a_col) =
                            source_field_sym_value(symmat, triangle, inner, col);
                        if !a_value.is_finite() {
                            return Err(Error::InvalidInput(format!(
                                "g-xTB get_kfock source-field dsymm A({a_row},{a_col}) must be finite, got {a_value}"
                            )));
                        }
                        acc += b_value * a_value;
                    }
                }
            }

            let value = alpha * acc + beta * c_value;
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB get_kfock source-field dsymm result({row},{col}) is invalid: {value}"
                )));
            }
            out[[row, col]] = value;
        }
    }

    Ok(out)
}

/// Apply the recovered line-1468 `var_4a0h` DSYMM source update.
///
/// The finite x64 `get_kfock` branch builds `var_c80h` from the current
/// `var_4a8h` descriptor, then calls
/// `wrap_dsymm(var_4a0h, var_c80h, var_760h, side=absent, uplo=absent,
/// alpha=absent, beta=absent)`. The Fortran wrapper defaults that to
/// left-side, upper-triangle, `alpha=1.0`, `beta=0.0`, so the scratch `var_760h`
/// is overwritten by the symmetric `var_4a0h * var_c80h` product.
pub fn gxtb_get_kfock_apply_density_overlap_dsymm_update(
    symmetric_source_matrix: ArrayView2<'_, Real>,
    right_source_matrix: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    gxtb_source_field_dsymm(
        symmetric_source_matrix,
        right_source_matrix,
        density_overlap_scratch,
        GxtbSourceFieldSymmSide::Left,
        GxtbSourceFieldTriangle::Upper,
        1.0,
        0.0,
    )
}

/// Apply the recovered line-2524 explicit-zero DGEMM source update.
///
/// The x64 finite `get_kfock` branch calls
/// `wrap_dgemm(var_760h, var_4a0h, iStack_c20, transa=absent,
/// transb=absent, alpha=0.0, beta=absent)`. Since `wrap_dgemm` defaults an
/// absent `beta` to `0.0`, this evaluates the full descriptor-shaped operation
/// as `0.0 * (var_760 * var_4a0) + 0.0 * iStack_c20`. Keeping that explicit
/// multiplication here follows the paper/SI implementation policy for
/// binary-inactive or zero-scaled terms: validate and preserve the equation
/// shape instead of replacing it with an unlabeled zero fill.
pub fn gxtb_get_kfock_apply_line2524_zero_dgemm_update(
    density_overlap_source_matrix: ArrayView2<'_, Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    zero_dgemm_workspace: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    gxtb_source_field_dgemm(
        density_overlap_source_matrix,
        symmetric_source_matrix,
        zero_dgemm_workspace,
        GxtbSourceFieldTranspose::None,
        GxtbSourceFieldTranspose::None,
        0.0,
        0.0,
    )
}


fn source_field_op_shape(
    matrix: ArrayView2<'_, Real>,
    transpose: GxtbSourceFieldTranspose,
) -> (usize, usize) {
    match transpose {
        GxtbSourceFieldTranspose::None => matrix.dim(),
        GxtbSourceFieldTranspose::Transpose => (matrix.ncols(), matrix.nrows()),
    }
}

fn source_field_op_value(
    matrix: ArrayView2<'_, Real>,
    transpose: GxtbSourceFieldTranspose,
    row: usize,
    col: usize,
) -> Real {
    match transpose {
        GxtbSourceFieldTranspose::None => matrix[[row, col]],
        GxtbSourceFieldTranspose::Transpose => matrix[[col, row]],
    }
}

fn source_field_sym_value(
    matrix: ArrayView2<'_, Real>,
    triangle: GxtbSourceFieldTriangle,
    row: usize,
    col: usize,
) -> (Real, usize, usize) {
    let (source_row, source_col) = match triangle {
        GxtbSourceFieldTriangle::Upper => {
            if row <= col {
                (row, col)
            } else {
                (col, row)
            }
        }
        GxtbSourceFieldTriangle::Lower => {
            if row >= col {
                (row, col)
            } else {
                (col, row)
            }
        }
    };
    (matrix[[source_row, source_col]], source_row, source_col)
}

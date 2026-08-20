use super::*;

/// Expand same-index `fcn.08016cf2` source views into scalar loop inputs.
///
/// This is the checked Rust boundary for the decompiled operand roles:
/// `primary_weight`, `diagonal_source`, and `secondary_source` are read from
/// element `source_index + 1` because the x64 body uses `0x8(...)` loads for
/// those operands. All other source arrays are read at `source_index`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_same_index_source_inputs_from_views(
    views: GxtbKfockOutlinedWorkerSameIndexSourceViews<'_>,
) -> Result<Vec<GxtbKfockOutlinedWorkerSameIndexSourceInput>> {
    for (label, value) in [
        ("left_column_scale", views.left_column_scale),
        ("right_column_scale", views.right_column_scale),
        ("quadratic_column_scale", views.quadratic_column_scale),
        ("curvature_scale", views.curvature_scale),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    let direct_len = views.source_count;
    let offset_len =
        gxtb_get_kfock_outlined_worker_offset_source_len(views.source_count, "same-index")?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "primary_source",
        views.primary_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "primary_weight",
        views.primary_weight.len(),
        offset_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "left_source",
        views.left_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "right_source",
        views.right_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "quadratic_source",
        views.quadratic_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "diagonal_source",
        views.diagonal_source.len(),
        offset_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "secondary_source",
        views.secondary_source.len(),
        offset_len,
    )?;

    let mut inputs = Vec::with_capacity(views.source_count);
    for source_index in 0..views.source_count {
        let offset_index = source_index + 1;
        inputs.push(GxtbKfockOutlinedWorkerSameIndexSourceInput {
            primary_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "primary_source",
                views.primary_source,
                source_index,
            )?,
            primary_weight: gxtb_get_kfock_outlined_worker_source_view_value(
                "primary_weight",
                views.primary_weight,
                offset_index,
            )?,
            left_column_scale: views.left_column_scale,
            left_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "left_source",
                views.left_source,
                source_index,
            )?,
            right_column_scale: views.right_column_scale,
            right_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "right_source",
                views.right_source,
                source_index,
            )?,
            quadratic_column_scale: views.quadratic_column_scale,
            quadratic_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "quadratic_source",
                views.quadratic_source,
                source_index,
            )?,
            diagonal_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "diagonal_source",
                views.diagonal_source,
                offset_index,
            )?,
            secondary_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "secondary_source",
                views.secondary_source,
                offset_index,
            )?,
            curvature_scale: views.curvature_scale,
        });
    }

    Ok(inputs)
}

/// Expand off-diagonal `fcn.08016cf2` source views into scalar loop inputs.
///
/// The recovered off-diagonal operands use element `source_index + 1` for
/// `mixed_source` and `diagonal_source` and element `source_index` for the
/// remaining source arrays.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_offdiagonal_source_inputs_from_views(
    views: GxtbKfockOutlinedWorkerOffdiagonalSourceViews<'_>,
) -> Result<Vec<GxtbKfockOutlinedWorkerOffdiagonalSourceInput>> {
    for (label, value) in [
        ("left_column_scale", views.left_column_scale),
        ("right_column_scale", views.right_column_scale),
        ("quadratic_column_scale", views.quadratic_column_scale),
        ("curvature_scale", views.curvature_scale),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    let direct_len = views.source_count;
    let offset_len =
        gxtb_get_kfock_outlined_worker_offset_source_len(views.source_count, "off-diagonal")?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "left_source",
        views.left_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "right_source",
        views.right_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "mixed_source",
        views.mixed_source.len(),
        offset_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "mixed_weight",
        views.mixed_weight.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "quadratic_source",
        views.quadratic_source.len(),
        direct_len,
    )?;
    gxtb_validate_kfock_outlined_worker_source_view_len(
        "diagonal_source",
        views.diagonal_source.len(),
        offset_len,
    )?;

    let mut inputs = Vec::with_capacity(views.source_count);
    for source_index in 0..views.source_count {
        let offset_index = source_index + 1;
        inputs.push(GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
            left_column_scale: views.left_column_scale,
            left_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "left_source",
                views.left_source,
                source_index,
            )?,
            right_column_scale: views.right_column_scale,
            right_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "right_source",
                views.right_source,
                source_index,
            )?,
            mixed_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "mixed_source",
                views.mixed_source,
                offset_index,
            )?,
            mixed_weight: gxtb_get_kfock_outlined_worker_source_view_value(
                "mixed_weight",
                views.mixed_weight,
                source_index,
            )?,
            quadratic_column_scale: views.quadratic_column_scale,
            quadratic_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "quadratic_source",
                views.quadratic_source,
                source_index,
            )?,
            diagonal_source: gxtb_get_kfock_outlined_worker_source_view_value(
                "diagonal_source",
                views.diagonal_source,
                offset_index,
            )?,
            curvature_scale: views.curvature_scale,
        });
    }

    Ok(inputs)
}

/// Reviewed x64 local-stack slots consumed by the `fcn.08016cf2` tail store.
///
/// This is the mechanical bridge between the hidden descriptor flow and
/// `gxtb_get_kfock_outlined_worker_store_pair`. The slots identify where the
/// primary output, primary weight, diagonal secondary weight, mirror weight,
/// and mirror output enter the recovered tail. They deliberately do not assign
/// final paper-level chemistry labels to `var_720`/`var_728`/`var_760`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_tail_slot_roles(
) -> &'static [GxtbKfockOutlinedWorkerTailSlotRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_TAIL_SLOT_ROLES
}

/// Reviewed seed expressions for the `fcn.08016cf2` tail slots.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_tail_slot_seed_roles(
) -> &'static [GxtbKfockOutlinedWorkerTailSlotSeedRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_TAIL_SLOT_SEED_ROLES
}

/// Select scalar tail weights from explicit views using recovered store offsets.
///
/// The tail store at `0x1bc64f3..0x1bc6540` reads primary weight from the
/// `%r9` cursor without an extra offset, reads diagonal secondary weight as
/// `0x8(%rsi,%rcx,8)`, and reads mirror weight as `0x8(%rsi,%r10)`.
/// This helper keeps `%r10` provenance caller-owned while making the two
/// recovered element `+1` offsets explicit and bounds-checked.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_tail_weights_from_views(
    views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    input: GxtbKfockOutlinedWorkerTailWeightIndexInput,
) -> Result<GxtbKfockOutlinedWorkerTailWeights> {
    Ok(GxtbKfockOutlinedWorkerTailWeights {
        primary_weight: gxtb_get_kfock_outlined_worker_tail_primary_weight_from_views(
            &views, input,
        )?,
        diagonal_secondary_weight: gxtb_kfock_worker_tail_diag_secondary_weight(&views, input)?,
        mirror_weight: gxtb_get_kfock_outlined_worker_tail_mirror_weight_from_views(&views, input)?,
    })
}

#[cfg(feature = "gxtb-audit")]
fn gxtb_get_kfock_outlined_worker_tail_primary_weight_from_views(
    views: &GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    input: GxtbKfockOutlinedWorkerTailWeightIndexInput,
) -> Result<Real> {
    gxtb_get_kfock_outlined_worker_source_view_value(
        "tail primary_weight",
        views.primary_weight.view(),
        input.primary_weight_cursor_index,
    )
}

#[cfg(feature = "gxtb-audit")]
fn gxtb_kfock_worker_tail_diag_secondary_weight(
    views: &GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    input: GxtbKfockOutlinedWorkerTailWeightIndexInput,
) -> Result<Real> {
    let diagonal_secondary_index =
        input.primary_register_index
            .checked_add(1)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB fcn.08016cf2 tail primary_register_index {} cannot apply recovered +1 diagonal-secondary offset",
                    input.primary_register_index
                ))
            })?;
    gxtb_get_kfock_outlined_worker_source_view_value(
        "tail diagonal_secondary_weight",
        views.diagonal_secondary_weight.view(),
        diagonal_secondary_index,
    )
}

#[cfg(feature = "gxtb-audit")]
fn gxtb_get_kfock_outlined_worker_tail_mirror_weight_from_views(
    views: &GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    input: GxtbKfockOutlinedWorkerTailWeightIndexInput,
) -> Result<Real> {
    let mirror_weight_index = input.mirror_weight_index.checked_add(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 tail mirror_weight_index {} cannot apply recovered +1 mirror-weight offset",
            input.mirror_weight_index
        ))
    })?;
    gxtb_get_kfock_outlined_worker_source_view_value(
        "tail mirror_weight",
        views.mirror_weight.view(),
        mirror_weight_index,
    )
}

/// Form the recovered same-index source terms before accumulator weighting.
///
/// This is the scalar reduction from the non-vectorized x64 same-index loop:
/// `0x1bc55f0..0x1bc563e`. In compact Rust form:
/// `primary_product = primary_source * primary_weight`,
/// `linear = primary_product + left_column_scale * left_source
///          + right_column_scale * right_source`,
/// `quadratic = quadratic_column_scale * quadratic_source
///             + diagonal_source^2`,
/// `main = curvature_scale * quadratic + linear`, and
/// `secondary = curvature_scale * diagonal_source * secondary_source
///              + primary_product`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_same_index_source_terms(
    input: GxtbKfockOutlinedWorkerSameIndexSourceInput,
) -> Result<GxtbKfockOutlinedWorkerSourceTerms> {
    for (label, value) in [
        ("primary_source", input.primary_source),
        ("primary_weight", input.primary_weight),
        ("left_column_scale", input.left_column_scale),
        ("left_source", input.left_source),
        ("right_column_scale", input.right_column_scale),
        ("right_source", input.right_source),
        ("quadratic_column_scale", input.quadratic_column_scale),
        ("quadratic_source", input.quadratic_source),
        ("diagonal_source", input.diagonal_source),
        ("secondary_source", input.secondary_source),
        ("curvature_scale", input.curvature_scale),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    let primary_product = input.primary_source * input.primary_weight;
    let linear = input
        .left_column_scale
        .mul_add(input.left_source, primary_product)
        + input.right_column_scale * input.right_source;
    let quadratic = input.diagonal_source.mul_add(
        input.diagonal_source,
        input.quadratic_column_scale * input.quadratic_source,
    );
    let main = input.curvature_scale.mul_add(quadratic, linear);
    let secondary = (input.diagonal_source * input.curvature_scale)
        .mul_add(input.secondary_source, primary_product);
    for (label, value) in [
        ("same_index_primary_product", primary_product),
        ("same_index_linear_source", linear),
        ("same_index_quadratic_source", quadratic),
        ("same_index_main_source_term", main),
        ("same_index_secondary_source_term", secondary),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    Ok(GxtbKfockOutlinedWorkerSourceTerms { main, secondary })
}

/// Form the recovered off-diagonal main source term before accumulator weighting.
///
/// This ports the scalar arithmetic at x64 `0x1bc5a10..0x1bc5a4b` up to the
/// value later consumed by `gxtb_get_kfock_outlined_worker_accumulate_main`.
/// The output is still a decompiled source term; final paper-level labels stay
/// outside this primitive until the descriptor index mapping is complete.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_offdiagonal_source_term(
    input: GxtbKfockOutlinedWorkerOffdiagonalSourceInput,
) -> Result<Real> {
    for (label, value) in [
        ("left_column_scale", input.left_column_scale),
        ("left_source", input.left_source),
        ("right_column_scale", input.right_column_scale),
        ("right_source", input.right_source),
        ("mixed_source", input.mixed_source),
        ("mixed_weight", input.mixed_weight),
        ("quadratic_column_scale", input.quadratic_column_scale),
        ("quadratic_source", input.quadratic_source),
        ("diagonal_source", input.diagonal_source),
        ("curvature_scale", input.curvature_scale),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    let linear = input.left_column_scale * input.left_source
        + input.mixed_source * input.mixed_weight
        + input.right_column_scale * input.right_source;
    let quadratic = input.diagonal_source.mul_add(
        input.diagonal_source,
        input.quadratic_column_scale * input.quadratic_source,
    );
    let main = input.curvature_scale.mul_add(quadratic, linear);
    for (label, value) in [
        ("offdiagonal_linear_source", linear),
        ("offdiagonal_quadratic_source", quadratic),
        ("offdiagonal_main_source_term", main),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    Ok(main)
}

/// Apply the recovered negative fused main-accumulator update.
///
/// The off-diagonal scalar branch at `0x1bc5a4b` uses
/// `vfnmadd231sd %xmm12, %xmm17, %xmm5`, i.e.
/// `main_accumulator = -(main_term * main_weight) + main_accumulator`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_accumulate_main(
    main_accumulator: Real,
    main_term: Real,
    main_weight: Real,
) -> Result<Real> {
    validate_kfock_outlined_worker_scalar("main_accumulator", main_accumulator)?;
    validate_kfock_outlined_worker_scalar("main_term", main_term)?;
    validate_kfock_outlined_worker_scalar("main_weight", main_weight)?;

    let main_out = (-main_term).mul_add(main_weight, main_accumulator);
    if !main_out.is_finite() {
        return Err(Error::Numerical(format!(
            "g-xTB fcn.08016cf2 main accumulator is invalid: {main_out}"
        )));
    }
    Ok(main_out)
}

/// Apply the recovered same-index paired accumulator update.
///
/// The same-index scalar branch at `0x1bc5638..0x1bc563e` updates the secondary
/// accumulator with a positive fused multiply-add, then updates the main
/// accumulator with the same negative fused order used by the off-diagonal
/// branch. This is still a decompile-level source primitive for SI
/// Eqs. 150-156; final chemistry labels are assigned only after the surrounding
/// `get_kfock` descriptor indices are fully mapped.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_accumulate_pair(
    main_accumulator: Real,
    secondary_accumulator: Real,
    main_term: Real,
    main_weight: Real,
    secondary_term: Real,
    secondary_weight: Real,
) -> Result<GxtbKfockOutlinedWorkerAccumulatorResult> {
    validate_kfock_outlined_worker_scalar("main_accumulator", main_accumulator)?;
    validate_kfock_outlined_worker_scalar("secondary_accumulator", secondary_accumulator)?;
    validate_kfock_outlined_worker_scalar("main_term", main_term)?;
    validate_kfock_outlined_worker_scalar("main_weight", main_weight)?;
    validate_kfock_outlined_worker_scalar("secondary_term", secondary_term)?;
    validate_kfock_outlined_worker_scalar("secondary_weight", secondary_weight)?;

    let secondary_out = secondary_term.mul_add(secondary_weight, secondary_accumulator);
    let main_out =
        gxtb_get_kfock_outlined_worker_accumulate_main(main_accumulator, main_term, main_weight)?;
    if !secondary_out.is_finite() {
        return Err(Error::Numerical(format!(
            "g-xTB fcn.08016cf2 secondary accumulator is invalid: {secondary_out}"
        )));
    }

    Ok(GxtbKfockOutlinedWorkerAccumulatorResult {
        main: main_out,
        secondary: secondary_out,
    })
}

/// Apply the recovered scalar store at the tail of `fcn.08016cf2`.
///
/// The x64 worker first forms `primary_weight * main_accumulator`
/// (`0x1bc64f3`). For diagonal slots it writes the single primary output as
/// `primary + primary_weight * main_accumulator
///  + diagonal_secondary_weight * secondary_accumulator`
/// with the secondary term fused by `vfmadd231sd` at `0x1bc650b`.
/// For off-diagonal slots it writes the primary slot and a paired mirror slot,
/// with the mirror update fused by `vfmadd213sd` at `0x1bc653b`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_store_pair(
    primary: Real,
    mirror: Option<Real>,
    primary_weight: Real,
    diagonal_secondary_weight: Real,
    mirror_weight: Real,
    main_accumulator: Real,
    secondary_accumulator: Real,
) -> Result<GxtbKfockOutlinedWorkerStoreResult> {
    for (label, value) in [
        ("primary", primary),
        ("primary_weight", primary_weight),
        ("diagonal_secondary_weight", diagonal_secondary_weight),
        ("mirror_weight", mirror_weight),
        ("main_accumulator", main_accumulator),
        ("secondary_accumulator", secondary_accumulator),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }
    if let Some(mirror_value) = mirror {
        validate_kfock_outlined_worker_scalar("mirror", mirror_value)?;
    }

    let primary_update = primary_weight * main_accumulator;
    if !primary_update.is_finite() {
        return Err(Error::Numerical(format!(
            "g-xTB fcn.08016cf2 primary store update is invalid: {primary_update}"
        )));
    }

    match mirror {
        Some(mirror_value) => {
            let primary_out = primary + primary_update;
            let mirror_out = main_accumulator.mul_add(mirror_weight, mirror_value);
            if !primary_out.is_finite() || !mirror_out.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB fcn.08016cf2 off-diagonal store is invalid: primary={primary_out}, mirror={mirror_out}"
                )));
            }
            Ok(GxtbKfockOutlinedWorkerStoreResult {
                primary: primary_out,
                mirror: Some(mirror_out),
            })
        }
        None => {
            let primary_out =
                secondary_accumulator.mul_add(diagonal_secondary_weight, primary + primary_update);
            if !primary_out.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB fcn.08016cf2 diagonal store is invalid: {primary_out}"
                )));
            }
            Ok(GxtbKfockOutlinedWorkerStoreResult {
                primary: primary_out,
                mirror: None,
            })
        }
    }
}

/// Apply the recovered `fcn.08016cf2` tail store to explicit output slices.
///
/// The x64 tail writes one primary output slot in both branches and, for
/// off-diagonal slots, one paired mirror output slot. The surrounding descriptor
/// and index mapping is still decompile-gated, so callers must pass explicit
/// output slices and indices. This function only ports the reviewed writeback
/// mechanics from `0x1bc64f3..0x1bc6540`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_store_tail(
    mut primary_output: ArrayViewMut1<'_, Real>,
    mirror_output: Option<ArrayViewMut1<'_, Real>>,
    primary_index: usize,
    mirror_index: usize,
    primary_weight: Real,
    diagonal_secondary_weight: Real,
    mirror_weight: Real,
    main_accumulator: Real,
    secondary_accumulator: Real,
) -> Result<()> {
    if primary_index >= primary_output.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 primary output index {primary_index} is out of bounds for length {}",
            primary_output.len()
        )));
    }

    let primary_value = primary_output[primary_index];
    match mirror_output {
        Some(mut mirror_output) => {
            if mirror_index >= mirror_output.len() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB fcn.08016cf2 mirror output index {mirror_index} is out of bounds for length {}",
                    mirror_output.len()
                )));
            }
            let result = gxtb_get_kfock_outlined_worker_store_pair(
                primary_value,
                Some(mirror_output[mirror_index]),
                primary_weight,
                diagonal_secondary_weight,
                mirror_weight,
                main_accumulator,
                secondary_accumulator,
            )?;
            primary_output[primary_index] = result.primary;
            if let Some(mirror_value) = result.mirror {
                mirror_output[mirror_index] = mirror_value;
            }
        }
        None => {
            let result = gxtb_get_kfock_outlined_worker_store_pair(
                primary_value,
                None,
                primary_weight,
                diagonal_secondary_weight,
                mirror_weight,
                main_accumulator,
                secondary_accumulator,
            )?;
            primary_output[primary_index] = result.primary;
        }
    }

    Ok(())
}

/// Translate recovered `fcn.08016cf2` tail registers to Rust slice indices.
///
/// The reviewed x64 tail compares raw `%rcx` with `%rdi` to choose the
/// same-index branch. Primary writes and diagonal secondary-weight loads use
/// `0x8(%r8,%rcx,8)` / `0x8(%rsi,%rcx,8)`, so the raw `%rcx` register value
/// maps to element index `rcx + 1` in the Rust primary-output view. The mirror
/// branch stores through `%r14` as `(%r14)` after the caller-owned cursor is
/// restored from `-0xa50`, so that cursor maps directly to the mirror view.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_tail_indices(
    input: GxtbKfockOutlinedWorkerTailIndexInput,
) -> Result<GxtbKfockOutlinedWorkerTailIndices> {
    let primary_output_index = input.primary_register_index.checked_add(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 primary register index {} cannot apply recovered +1 output offset",
            input.primary_register_index
        ))
    })?;
    let branch = if input.primary_register_index == input.diagonal_compare_index {
        GxtbKfockOutlinedWorkerTailBranch::SameIndex
    } else {
        GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
    };
    let mirror_output_index = match branch {
        GxtbKfockOutlinedWorkerTailBranch::SameIndex => None,
        GxtbKfockOutlinedWorkerTailBranch::OffDiagonal => Some(input.mirror_cursor_index),
    };

    Ok(GxtbKfockOutlinedWorkerTailIndices {
        branch,
        primary_output_index,
        mirror_output_index,
    })
}

/// Replay the recovered nested `%rcx`/`%rdi` tail-index loop.
///
/// The bounded worker prologue zeroes `%rcx` for the outer primary loop at
/// `0x1bc50e7` and `%rdi` for the inner compare loop at `0x1bc51fe`.
/// The tail then increments `%rdi` and the mirror cursor after every store
/// (`0x1bc6545..0x1bc6553`) before advancing `%rcx` at `0x1bc656f`. This
/// helper exposes that order as checked Rust indices; it does not execute any
/// chemistry-labeled source arithmetic.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_tail_index_sequence(
    input: GxtbKfockOutlinedWorkerTailLoopInput,
) -> Result<Vec<GxtbKfockOutlinedWorkerTailLoopSlot>> {
    let slot_total = input
        .slot_count
        .checked_mul(input.slot_count)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB fcn.08016cf2 tail loop slot count {} overflows usize when squared",
                input.slot_count
            ))
        })?;
    let mut slots = Vec::with_capacity(slot_total);
    let mut mirror_cursor = input.mirror_cursor_start;

    for primary_register_index in 0..input.slot_count {
        for diagonal_compare_index in 0..input.slot_count {
            let raw = GxtbKfockOutlinedWorkerTailIndexInput {
                primary_register_index,
                diagonal_compare_index,
                mirror_cursor_index: mirror_cursor,
            };
            let indices = gxtb_get_kfock_outlined_worker_tail_indices(raw)?;
            slots.push(GxtbKfockOutlinedWorkerTailLoopSlot { raw, indices });
            if slots.len() != slot_total {
                mirror_cursor = mirror_cursor.checked_add(1).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "g-xTB fcn.08016cf2 mirror cursor overflows after slot {}",
                        slots.len() - 1
                    ))
                })?;
            }
        }
    }

    Ok(slots)
}

/// Apply the recovered tail writeback after translating raw x64 tail indices.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_store_tail_from_recovered_indices(
    primary_output: ArrayViewMut1<'_, Real>,
    mirror_output: Option<ArrayViewMut1<'_, Real>>,
    indices: GxtbKfockOutlinedWorkerTailIndexInput,
    primary_weight: Real,
    diagonal_secondary_weight: Real,
    mirror_weight: Real,
    main_accumulator: Real,
    secondary_accumulator: Real,
) -> Result<GxtbKfockOutlinedWorkerTailIndices> {
    let tail_indices = gxtb_get_kfock_outlined_worker_tail_indices(indices)?;

    match tail_indices.branch {
        GxtbKfockOutlinedWorkerTailBranch::SameIndex => {
            gxtb_get_kfock_outlined_worker_store_tail(
                primary_output,
                None,
                tail_indices.primary_output_index,
                0,
                primary_weight,
                diagonal_secondary_weight,
                mirror_weight,
                main_accumulator,
                secondary_accumulator,
            )?;
        }
        GxtbKfockOutlinedWorkerTailBranch::OffDiagonal => {
            let mirror_output = mirror_output.ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB fcn.08016cf2 off-diagonal recovered tail indices need a mirror output view"
                        .into(),
                )
            })?;
            let mirror_index = tail_indices.mirror_output_index.ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB fcn.08016cf2 off-diagonal recovered tail indices lost mirror cursor"
                        .into(),
                )
            })?;
            gxtb_get_kfock_outlined_worker_store_tail(
                primary_output,
                Some(mirror_output),
                tail_indices.primary_output_index,
                mirror_index,
                primary_weight,
                diagonal_secondary_weight,
                mirror_weight,
                main_accumulator,
                secondary_accumulator,
            )?;
        }
    }

    Ok(tail_indices)
}

/// Apply one recovered same-index `fcn.08016cf2` slot update.
///
/// This composes the same-index accumulator FMA sequence
/// (`0x1bc5638..0x1bc563e`) with the diagonal tail writeback
/// (`0x1bc64f3..0x1bc6512`). The caller still supplies explicit source terms,
/// weights, and output index because the descriptor-to-chemistry mapping is not
/// complete enough for a production `get_kfock` worker loop.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_store_same_index_slot(
    primary_output: ArrayViewMut1<'_, Real>,
    primary_index: usize,
    primary_weight: Real,
    diagonal_secondary_weight: Real,
    main_accumulator: Real,
    secondary_accumulator: Real,
    main_term: Real,
    main_weight: Real,
    secondary_term: Real,
    secondary_weight: Real,
) -> Result<GxtbKfockOutlinedWorkerAccumulatorResult> {
    let accumulators = gxtb_get_kfock_outlined_worker_accumulate_pair(
        main_accumulator,
        secondary_accumulator,
        main_term,
        main_weight,
        secondary_term,
        secondary_weight,
    )?;
    gxtb_get_kfock_outlined_worker_store_tail(
        primary_output,
        None,
        primary_index,
        0,
        primary_weight,
        diagonal_secondary_weight,
        0.0,
        accumulators.main,
        accumulators.secondary,
    )?;
    Ok(accumulators)
}

/// Apply one recovered off-diagonal `fcn.08016cf2` slot update.
///
/// This composes the off-diagonal main-accumulator FMA at `0x1bc5a4b` with the
/// primary+mirror tail writeback at `0x1bc6526..0x1bc6540`. Source terms and
/// indices remain explicit until the surrounding descriptor flow is fully
/// assigned to BO/MFX chemistry labels.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_store_offdiagonal_slot(
    primary_output: ArrayViewMut1<'_, Real>,
    mirror_output: ArrayViewMut1<'_, Real>,
    primary_index: usize,
    mirror_index: usize,
    primary_weight: Real,
    mirror_weight: Real,
    main_accumulator: Real,
    main_term: Real,
    main_weight: Real,
) -> Result<Real> {
    let main =
        gxtb_get_kfock_outlined_worker_accumulate_main(main_accumulator, main_term, main_weight)?;
    gxtb_get_kfock_outlined_worker_store_tail(
        primary_output,
        Some(mirror_output),
        primary_index,
        mirror_index,
        primary_weight,
        0.0,
        mirror_weight,
        main,
        0.0,
    )?;
    Ok(main)
}

/// Apply one same-index slot update from recovered scalar source inputs.
///
/// This is the next composition boundary for `fcn.08016cf2`: source-term
/// reduction (`0x1bc55f0..0x1bc563e`), accumulator update, and diagonal tail
/// writeback are all ported, while descriptor iteration and chemistry labels
/// remain outside the helper.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_store_same_index_source_slot(
    primary_output: ArrayViewMut1<'_, Real>,
    primary_index: usize,
    primary_weight: Real,
    diagonal_secondary_weight: Real,
    main_accumulator: Real,
    secondary_accumulator: Real,
    source_input: GxtbKfockOutlinedWorkerSameIndexSourceInput,
    main_weight: Real,
    secondary_weight: Real,
) -> Result<GxtbKfockOutlinedWorkerAccumulatorResult> {
    let source_terms = gxtb_get_kfock_outlined_worker_same_index_source_terms(source_input)?;
    gxtb_get_kfock_outlined_worker_store_same_index_slot(
        primary_output,
        primary_index,
        primary_weight,
        diagonal_secondary_weight,
        main_accumulator,
        secondary_accumulator,
        source_terms.main,
        main_weight,
        source_terms.secondary,
        secondary_weight,
    )
}

/// Apply one off-diagonal slot update from recovered scalar source inputs.
///
/// This composes the off-diagonal source reduction at `0x1bc5a10..0x1bc5a4b`
/// with the already recovered negative accumulator and paired tail writeback.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slot(
    primary_output: ArrayViewMut1<'_, Real>,
    mirror_output: ArrayViewMut1<'_, Real>,
    primary_index: usize,
    mirror_index: usize,
    primary_weight: Real,
    mirror_weight: Real,
    main_accumulator: Real,
    source_input: GxtbKfockOutlinedWorkerOffdiagonalSourceInput,
    main_weight: Real,
) -> Result<Real> {
    let main_term = gxtb_get_kfock_outlined_worker_offdiagonal_source_term(source_input)?;
    gxtb_get_kfock_outlined_worker_store_offdiagonal_slot(
        primary_output,
        mirror_output,
        primary_index,
        mirror_index,
        primary_weight,
        mirror_weight,
        main_accumulator,
        main_term,
        main_weight,
    )
}

/// Accumulate the recovered same-index inner source loop for one tail slot.
///
/// The x64 `fcn.08016cf2` same-index path loops over source columns at
/// `0x1bc55f0..0x1bc564d`, updating the secondary accumulator first and the
/// negative main accumulator second, then performs a single diagonal tail
/// writeback. The caller supplies already-expanded scalar source inputs so this
/// helper stays below the unresolved descriptor-to-chemistry labeling layer.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_accumulate_same_index_source_slice(
    source_inputs: &[GxtbKfockOutlinedWorkerSameIndexSourceInput],
    main_accumulator: Real,
    secondary_accumulator: Real,
    main_weight: Real,
    secondary_weight: Real,
) -> Result<GxtbKfockOutlinedWorkerAccumulatorResult> {
    validate_kfock_outlined_worker_scalar("main_accumulator", main_accumulator)?;
    validate_kfock_outlined_worker_scalar("secondary_accumulator", secondary_accumulator)?;
    validate_kfock_outlined_worker_scalar("main_weight", main_weight)?;
    validate_kfock_outlined_worker_scalar("secondary_weight", secondary_weight)?;

    let mut accumulators = GxtbKfockOutlinedWorkerAccumulatorResult {
        main: main_accumulator,
        secondary: secondary_accumulator,
    };
    for &source_input in source_inputs {
        let source_terms = gxtb_get_kfock_outlined_worker_same_index_source_terms(source_input)?;
        accumulators = gxtb_get_kfock_outlined_worker_accumulate_pair(
            accumulators.main,
            accumulators.secondary,
            source_terms.main,
            main_weight,
            source_terms.secondary,
            secondary_weight,
        )?;
    }

    Ok(accumulators)
}

/// Accumulate the recovered off-diagonal inner source loop for one tail slot.
///
/// This ports the scalar loop at `0x1bc5a10..0x1bc5a54`: every source column
/// contributes one off-diagonal main term, and the tail later writes both the
/// primary and mirror outputs from the final main accumulator.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_accumulate_offdiagonal_source_slice(
    source_inputs: &[GxtbKfockOutlinedWorkerOffdiagonalSourceInput],
    main_accumulator: Real,
    main_weight: Real,
) -> Result<Real> {
    validate_kfock_outlined_worker_scalar("main_accumulator", main_accumulator)?;
    validate_kfock_outlined_worker_scalar("main_weight", main_weight)?;

    let mut main = main_accumulator;
    for &source_input in source_inputs {
        let source_term = gxtb_get_kfock_outlined_worker_offdiagonal_source_term(source_input)?;
        main = gxtb_get_kfock_outlined_worker_accumulate_main(main, source_term, main_weight)?;
    }

    Ok(main)
}

/// Apply one recovered same-index source slice and its translated tail store.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_worker_store_same_source_slice(
    primary_output: ArrayViewMut1<'_, Real>,
    indices: GxtbKfockOutlinedWorkerTailIndexInput,
    primary_weight: Real,
    diagonal_secondary_weight: Real,
    main_accumulator: Real,
    secondary_accumulator: Real,
    source_inputs: &[GxtbKfockOutlinedWorkerSameIndexSourceInput],
    main_weight: Real,
    secondary_weight: Real,
) -> Result<GxtbKfockOutlinedWorkerSameIndexSourceSliceResult> {
    let tail_indices = gxtb_get_kfock_outlined_worker_tail_indices(indices)?;
    if tail_indices.branch != GxtbKfockOutlinedWorkerTailBranch::SameIndex {
        return Err(Error::InvalidInput(
            "g-xTB fcn.08016cf2 same-index source slice requires a recovered same-index tail branch"
                .into(),
        ));
    }

    let accumulators = gxtb_get_kfock_outlined_worker_accumulate_same_index_source_slice(
        source_inputs,
        main_accumulator,
        secondary_accumulator,
        main_weight,
        secondary_weight,
    )?;
    gxtb_get_kfock_outlined_worker_store_tail(
        primary_output,
        None,
        tail_indices.primary_output_index,
        0,
        primary_weight,
        diagonal_secondary_weight,
        0.0,
        accumulators.main,
        accumulators.secondary,
    )?;

    Ok(GxtbKfockOutlinedWorkerSameIndexSourceSliceResult {
        tail_indices,
        accumulators,
    })
}

/// Apply one recovered off-diagonal source slice and its translated tail store.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_worker_store_offdiag_source_slice(
    primary_output: ArrayViewMut1<'_, Real>,
    mirror_output: ArrayViewMut1<'_, Real>,
    indices: GxtbKfockOutlinedWorkerTailIndexInput,
    primary_weight: Real,
    mirror_weight: Real,
    main_accumulator: Real,
    source_inputs: &[GxtbKfockOutlinedWorkerOffdiagonalSourceInput],
    main_weight: Real,
) -> Result<GxtbKfockOutlinedWorkerOffdiagonalSourceSliceResult> {
    let tail_indices = gxtb_get_kfock_outlined_worker_tail_indices(indices)?;
    if tail_indices.branch != GxtbKfockOutlinedWorkerTailBranch::OffDiagonal {
        return Err(Error::InvalidInput(
            "g-xTB fcn.08016cf2 off-diagonal source slice requires a recovered off-diagonal tail branch"
                .into(),
        ));
    }
    let mirror_index = tail_indices.mirror_output_index.ok_or_else(|| {
        Error::InvalidInput(
            "g-xTB fcn.08016cf2 off-diagonal source slice lost mirror cursor".into(),
        )
    })?;

    let main_accumulator = gxtb_get_kfock_outlined_worker_accumulate_offdiagonal_source_slice(
        source_inputs,
        main_accumulator,
        main_weight,
    )?;
    gxtb_get_kfock_outlined_worker_store_tail(
        primary_output,
        Some(mirror_output),
        tail_indices.primary_output_index,
        mirror_index,
        primary_weight,
        0.0,
        mirror_weight,
        main_accumulator,
        0.0,
    )?;

    Ok(GxtbKfockOutlinedWorkerOffdiagonalSourceSliceResult {
        tail_indices,
        main_accumulator,
    })
}

/// Apply caller-expanded source slots in the recovered `fcn.08016cf2` loop order.
///
/// This is the first full control-flow composition for the outlined worker:
/// it replays the recovered nested `%rcx`/`%rdi` tail order, validates that
/// caller-expanded source slices match the expected same-index/off-diagonal
/// branch at every slot, then delegates each slot to the reviewed source-slice
/// reducers and tail writebacks. The source slices are still caller-expanded,
/// so this helper does not assign final BO/onsite-RI/onsite-FX labels.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_apply_expanded_source_slots(
    mut primary_output: ArrayViewMut1<'_, Real>,
    mut mirror_output: ArrayViewMut1<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    expanded_slots: &[GxtbKfockOutlinedWorkerExpandedSlot<'_>],
) -> Result<Vec<GxtbKfockOutlinedWorkerExpandedSlotResult>> {
    let tail_sequence = gxtb_get_kfock_outlined_worker_tail_index_sequence(loop_input)?;
    if expanded_slots.len() != tail_sequence.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 expanded source slot count {} does not match recovered tail sequence length {}",
            expanded_slots.len(),
            tail_sequence.len()
        )));
    }

    for (slot_index, (expanded_slot, tail_slot)) in
        expanded_slots.iter().zip(tail_sequence.iter()).enumerate()
    {
        let expanded_branch = match expanded_slot {
            GxtbKfockOutlinedWorkerExpandedSlot::SameIndex(_) => {
                GxtbKfockOutlinedWorkerTailBranch::SameIndex
            }
            GxtbKfockOutlinedWorkerExpandedSlot::OffDiagonal(_) => {
                GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
            }
        };
        if expanded_branch != tail_slot.indices.branch {
            return Err(Error::InvalidInput(format!(
                "g-xTB fcn.08016cf2 expanded source slot {slot_index} has branch {:?}, expected {:?} from recovered tail sequence",
                expanded_branch,
                tail_slot.indices.branch
            )));
        }
    }

    let mut results = Vec::with_capacity(tail_sequence.len());
    for (expanded_slot, tail_slot) in expanded_slots.iter().zip(tail_sequence.iter()) {
        match *expanded_slot {
            GxtbKfockOutlinedWorkerExpandedSlot::SameIndex(slot) => {
                let result = gxtb_kfock_worker_store_same_source_slice(
                    primary_output.view_mut(),
                    tail_slot.raw,
                    slot.primary_weight,
                    slot.diagonal_secondary_weight,
                    slot.main_accumulator,
                    slot.secondary_accumulator,
                    slot.source_inputs,
                    slot.main_weight,
                    slot.secondary_weight,
                )?;
                results.push(GxtbKfockOutlinedWorkerExpandedSlotResult {
                    tail_indices: result.tail_indices,
                    main_accumulator: result.accumulators.main,
                    secondary_accumulator: Some(result.accumulators.secondary),
                });
            }
            GxtbKfockOutlinedWorkerExpandedSlot::OffDiagonal(slot) => {
                let result = gxtb_kfock_worker_store_offdiag_source_slice(
                    primary_output.view_mut(),
                    mirror_output.view_mut(),
                    tail_slot.raw,
                    slot.primary_weight,
                    slot.mirror_weight,
                    slot.main_accumulator,
                    slot.source_inputs,
                    slot.main_weight,
                )?;
                results.push(GxtbKfockOutlinedWorkerExpandedSlotResult {
                    tail_indices: result.tail_indices,
                    main_accumulator: result.main_accumulator,
                    secondary_accumulator: None,
                });
            }
        }
    }

    Ok(results)
}

/// Build source slots from recovered pre-worker fan-in and current matrices.
///
/// This is the value-producing bridge above
/// [`gxtb_kfock_worker_slots_from_caches`]:
/// fan-in windows are selected from the pre-worker stage, current windows are
/// selected from explicit current descriptor matrices, and the final branch
/// order is still validated by the cache-backed slot builder.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_worker_slots_from_matrices<'a>(
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
    current_density_source: ArrayView2<'a, Real>,
    current_exchange_source: ArrayView2<'a, Real>,
    current_density_overlap_source: ArrayView2<'a, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    slot_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput],
) -> Result<Vec<GxtbKfockOutlinedWorkerSourceViewSlot<'a>>> {
    let tail_sequence = gxtb_get_kfock_outlined_worker_tail_index_sequence(loop_input)?;
    if slot_inputs.len() != tail_sequence.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 matrix-backed source-view slot count {} does not match recovered tail sequence length {}",
            slot_inputs.len(),
            tail_sequence.len()
        )));
    }

    let mut cache_inputs = Vec::with_capacity(slot_inputs.len());
    for slot_input in slot_inputs {
        match *slot_input {
            GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
                row_offset_index,
                outer_source_index,
                source_count,
                curvature_scale,
                tail_weight_indices,
                main_accumulator,
                secondary_accumulator,
                main_weight,
                secondary_weight,
            } => {
                let fan_in = gxtb_kfock_worker_fanin_cache_from_pre_stage(
                    stage,
                    row_offset_index,
                    outer_source_index,
                    source_count,
                )?;
                let current = gxtb_kfock_worker_current_cache_from_matrices(
                    GxtbKfockOutlinedWorkerCurrentSourceMatrixInput {
                        current_density_source,
                        current_exchange_source,
                        current_density_overlap_source,
                        row_offset_index,
                        outer_source_index,
                        source_count,
                        curvature_scale,
                    },
                )?;
                cache_inputs.push(GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::SameIndex {
                    fan_in,
                    current,
                    tail_weight_indices,
                    main_accumulator,
                    secondary_accumulator,
                    main_weight,
                    secondary_weight,
                });
            }
            GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
                row_offset_index,
                outer_source_index,
                source_count,
                curvature_scale,
                tail_weight_indices,
                main_accumulator,
                main_weight,
            } => {
                let fan_in = gxtb_kfock_worker_fanin_cache_from_pre_stage(
                    stage,
                    row_offset_index,
                    outer_source_index,
                    source_count,
                )?;
                let current = gxtb_kfock_worker_current_cache_from_matrices(
                    GxtbKfockOutlinedWorkerCurrentSourceMatrixInput {
                        current_density_source,
                        current_exchange_source,
                        current_density_overlap_source,
                        row_offset_index,
                        outer_source_index,
                        source_count,
                        curvature_scale,
                    },
                )?;
                cache_inputs.push(
                    GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::OffDiagonal {
                        fan_in,
                        current,
                        tail_weight_indices,
                        main_accumulator,
                        main_weight,
                    },
                );
            }
        }
    }

    gxtb_kfock_worker_slots_from_caches(loop_input, &cache_inputs)
}

/// Build view-backed source slots from recovered fan-in/current source caches.
///
/// This is the descriptor-to-worker bridge for the line-2541 source loop. It
/// replays only the recovered branch order and source-window selection; actual
/// accumulator math and tail writeback stay in
/// [`gxtb_get_kfock_outlined_worker_apply_source_view_slots`].
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_kfock_worker_slots_from_caches<'a>(
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    cache_inputs: &[GxtbKfockOutlinedWorkerSourceViewSlotCacheInput<'a>],
) -> Result<Vec<GxtbKfockOutlinedWorkerSourceViewSlot<'a>>> {
    let tail_sequence = gxtb_get_kfock_outlined_worker_tail_index_sequence(loop_input)?;
    if cache_inputs.len() != tail_sequence.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 cache-backed source-view slot count {} does not match recovered tail sequence length {}",
            cache_inputs.len(),
            tail_sequence.len()
        )));
    }

    let mut slots = Vec::with_capacity(cache_inputs.len());
    for (slot_index, (cache_input, tail_slot)) in
        cache_inputs.iter().zip(tail_sequence.iter()).enumerate()
    {
        match cache_input {
            GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::SameIndex {
                fan_in,
                current,
                tail_weight_indices,
                main_accumulator,
                secondary_accumulator,
                main_weight,
                secondary_weight,
            } => {
                validate_kfock_outlined_worker_cache_slot_branch(
                    slot_index,
                    GxtbKfockOutlinedWorkerTailBranch::SameIndex,
                    tail_slot,
                    *tail_weight_indices,
                )?;
                let source_views = gxtb_kfock_worker_same_views_from_caches(fan_in, current)?;
                slots.push(GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(
                    GxtbKfockOutlinedWorkerSameIndexSourceViewSlot {
                        source_views,
                        tail_weight_indices: *tail_weight_indices,
                        main_accumulator: *main_accumulator,
                        secondary_accumulator: *secondary_accumulator,
                        main_weight: *main_weight,
                        secondary_weight: *secondary_weight,
                    },
                ));
            }
            GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::OffDiagonal {
                fan_in,
                current,
                tail_weight_indices,
                main_accumulator,
                main_weight,
            } => {
                validate_kfock_outlined_worker_cache_slot_branch(
                    slot_index,
                    GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
                    tail_slot,
                    *tail_weight_indices,
                )?;
                let source_views = gxtb_kfock_worker_offdiag_views_from_caches(fan_in, current)?;
                slots.push(GxtbKfockOutlinedWorkerSourceViewSlot::OffDiagonal(
                    GxtbKfockOutlinedWorkerOffdiagonalSourceViewSlot {
                        source_views,
                        tail_weight_indices: *tail_weight_indices,
                        main_accumulator: *main_accumulator,
                        main_weight: *main_weight,
                    },
                ));
            }
        }
    }

    Ok(slots)
}

#[cfg(feature = "gxtb-audit")]
fn validate_kfock_outlined_worker_cache_slot_branch(
    slot_index: usize,
    input_branch: GxtbKfockOutlinedWorkerTailBranch,
    tail_slot: &GxtbKfockOutlinedWorkerTailLoopSlot,
    tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput,
) -> Result<()> {
    if input_branch != tail_slot.indices.branch {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 cache-backed source-view slot {slot_index} has branch {:?}, expected {:?} from recovered tail sequence",
            input_branch, tail_slot.indices.branch
        )));
    }
    if tail_weight_indices.primary_register_index != tail_slot.raw.primary_register_index {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 cache-backed source-view slot {slot_index} primary_register_index {} does not match recovered tail rcx {}",
            tail_weight_indices.primary_register_index,
            tail_slot.raw.primary_register_index
        )));
    }
    Ok(())
}

/// Apply view-backed source slots in the recovered `fcn.08016cf2` loop order.
///
/// g-xTB SI Eqs. 150-156 define dense, density-dependent MFX/OFX Fock
/// contributions. This helper recovers only the binary worker layer underneath
/// that equation boundary: source-vector offset selection, branch-specific
/// tail-weight selection, accumulator updates, and writeback order. It must
/// stay below paper-level chemistry labeling until the surrounding source
/// producers identify which descriptor backs each source vector.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_apply_source_view_slots(
    mut primary_output: ArrayViewMut1<'_, Real>,
    mut mirror_output: ArrayViewMut1<'_, Real>,
    loop_input: GxtbKfockOutlinedWorkerTailLoopInput,
    tail_weight_views: GxtbKfockOutlinedWorkerTailWeightViews<'_>,
    source_view_slots: &[GxtbKfockOutlinedWorkerSourceViewSlot<'_>],
) -> Result<Vec<GxtbKfockOutlinedWorkerExpandedSlotResult>> {
    let tail_sequence = gxtb_get_kfock_outlined_worker_tail_index_sequence(loop_input)?;
    if source_view_slots.len() != tail_sequence.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 source-view slot count {} does not match recovered tail sequence length {}",
            source_view_slots.len(),
            tail_sequence.len()
        )));
    }

    for (slot_index, (source_view_slot, tail_slot)) in source_view_slots
        .iter()
        .zip(tail_sequence.iter())
        .enumerate()
    {
        let source_branch = match source_view_slot {
            GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(_) => {
                GxtbKfockOutlinedWorkerTailBranch::SameIndex
            }
            GxtbKfockOutlinedWorkerSourceViewSlot::OffDiagonal(_) => {
                GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
            }
        };
        if source_branch != tail_slot.indices.branch {
            return Err(Error::InvalidInput(format!(
                "g-xTB fcn.08016cf2 source-view slot {slot_index} has branch {:?}, expected {:?} from recovered tail sequence",
                source_branch,
                tail_slot.indices.branch
            )));
        }

        let tail_weight_indices = match source_view_slot {
            GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(slot) => slot.tail_weight_indices,
            GxtbKfockOutlinedWorkerSourceViewSlot::OffDiagonal(slot) => slot.tail_weight_indices,
        };
        if tail_weight_indices.primary_register_index != tail_slot.raw.primary_register_index {
            return Err(Error::InvalidInput(format!(
                "g-xTB fcn.08016cf2 source-view slot {slot_index} primary_register_index {} does not match recovered tail rcx {}",
                tail_weight_indices.primary_register_index,
                tail_slot.raw.primary_register_index
            )));
        }
    }

    let mut results = Vec::with_capacity(tail_sequence.len());
    for (source_view_slot, tail_slot) in source_view_slots.iter().zip(tail_sequence.iter()) {
        match source_view_slot {
            GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(slot) => {
                let primary_weight = gxtb_get_kfock_outlined_worker_tail_primary_weight_from_views(
                    &tail_weight_views,
                    slot.tail_weight_indices,
                )?;
                let diagonal_secondary_weight = gxtb_kfock_worker_tail_diag_secondary_weight(
                    &tail_weight_views,
                    slot.tail_weight_indices,
                )?;
                let source_inputs =
                    gxtb_get_kfock_outlined_worker_same_index_source_inputs_from_views(
                        slot.source_views.clone(),
                    )?;
                let result = gxtb_kfock_worker_store_same_source_slice(
                    primary_output.view_mut(),
                    tail_slot.raw,
                    primary_weight,
                    diagonal_secondary_weight,
                    slot.main_accumulator,
                    slot.secondary_accumulator,
                    &source_inputs,
                    slot.main_weight,
                    slot.secondary_weight,
                )?;
                results.push(GxtbKfockOutlinedWorkerExpandedSlotResult {
                    tail_indices: result.tail_indices,
                    main_accumulator: result.accumulators.main,
                    secondary_accumulator: Some(result.accumulators.secondary),
                });
            }
            GxtbKfockOutlinedWorkerSourceViewSlot::OffDiagonal(slot) => {
                let primary_weight = gxtb_get_kfock_outlined_worker_tail_primary_weight_from_views(
                    &tail_weight_views,
                    slot.tail_weight_indices,
                )?;
                let mirror_weight = gxtb_get_kfock_outlined_worker_tail_mirror_weight_from_views(
                    &tail_weight_views,
                    slot.tail_weight_indices,
                )?;
                let source_inputs =
                    gxtb_get_kfock_outlined_worker_offdiagonal_source_inputs_from_views(
                        slot.source_views.clone(),
                    )?;
                let result = gxtb_kfock_worker_store_offdiag_source_slice(
                    primary_output.view_mut(),
                    mirror_output.view_mut(),
                    tail_slot.raw,
                    primary_weight,
                    mirror_weight,
                    slot.main_accumulator,
                    &source_inputs,
                    slot.main_weight,
                )?;
                results.push(GxtbKfockOutlinedWorkerExpandedSlotResult {
                    tail_indices: result.tail_indices,
                    main_accumulator: result.main_accumulator,
                    secondary_accumulator: None,
                });
            }
        }
    }

    Ok(results)
}

#[cfg(feature = "gxtb-audit")]
fn gxtb_get_kfock_outlined_worker_offset_source_len(
    source_count: usize,
    branch: &str,
) -> Result<usize> {
    if source_count == 0 {
        return Ok(0);
    }
    source_count.checked_add(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {branch} source_count {source_count} cannot apply recovered +1 operand offset"
        ))
    })
}

#[cfg(feature = "gxtb-audit")]
fn gxtb_validate_kfock_outlined_worker_source_view_len(
    label: &str,
    actual: usize,
    required: usize,
) -> Result<()> {
    if actual < required {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 source view {label} needs at least {required} elements, got {actual}"
        )));
    }
    Ok(())
}

#[cfg(feature = "gxtb-audit")]
fn gxtb_get_kfock_outlined_worker_source_view_value(
    label: &str,
    view: ArrayView1<'_, Real>,
    index: usize,
) -> Result<Real> {
    let value = view.get(index).copied().ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 source view {label} index {index} is out of bounds for length {}",
            view.len()
        ))
    })?;
    validate_kfock_outlined_worker_scalar(label, value)?;
    Ok(value)
}

fn validate_kfock_worker_scalar(worker: &str, label: &str, value: Real) -> Result<()> {
    if !value.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB {worker} scalar {label} must be finite, got {value}"
        )));
    }
    Ok(())
}

#[cfg(feature = "gxtb-audit")]
pub(crate) fn validate_kfock_outlined_worker_scalar(label: &str, value: Real) -> Result<()> {
    validate_kfock_worker_scalar("fcn.08016cf2", label, value)
}

pub(crate) fn validate_kfock_post_cluster3_worker_scalar(label: &str, value: Real) -> Result<()> {
    validate_kfock_worker_scalar("fcn.0801667b", label, value)
}

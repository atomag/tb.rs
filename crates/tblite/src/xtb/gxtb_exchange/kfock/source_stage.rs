/// Recovered onsite-FX source descriptors before the finite `get_kfock` clusters.
///
/// The x64 setup calls `onsite_fx_symv` three times, with descriptor pairs
/// `iStack_800 -> iStack_520`, `iStack_860 -> iStack_580`, and
/// `iStack_8c0 -> iStack_5e0`. The Rust field names use the recovered
/// source roles; the raw stack labels stay here as binary provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockOnsiteFxSourceFields {
    pub onsite_fx_density_column: Array2<Real>,
    pub onsite_fx_density_overlap_diagonal: Array2<Real>,
    pub onsite_fx_product_row_sum: Array2<Real>,
}

/// Recovered single-column onsite-FX source vectors before the finite clusters.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockOnsiteFxSourceVectors {
    pub onsite_fx_density_column: Array1<Real>,
    pub onsite_fx_density_overlap_diagonal: Array1<Real>,
    pub onsite_fx_product_row_sum: Array1<Real>,
}

/// Recovered single-column inputs to the three onsite-FX source-vector calls.
///
/// These are also the first four fan-in descriptors named by the x64 line-2541
/// outlined worker metadata, after `var_760h`: `iStack_800`, `iStack_860`, and
/// `iStack_8c0`. Keeping them explicit avoids recomputing descriptor sources
/// when the worker body is wired.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockOnsiteFxInputVectors {
    pub density_column_source: Array1<Real>,
    pub density_overlap_diagonal_source: Array1<Real>,
    pub product_row_sum_source: Array1<Real>,
}

/// Recovered finite `get_kfock` source stage up to the onsite-FX vectors.
///
/// This is still a descriptor-level assembly product, not an enabled chemistry
/// contribution. It keeps the reviewed `var_760` line-1468 source, the
/// `iStack_920` product workspace, and the three onsite-FX source vectors
/// together so downstream source-field wiring can consume one ordered state.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockRecoveredSourceStage {
    pub source_column_count: usize,
    pub one_based_column: usize,
    pub density_overlap_after_line1468: Array2<Real>,
    pub density_overlap_product: Array2<Real>,
    pub onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors,
    pub onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors,
}

/// Recovered finite `get_kfock` source state immediately before the outlined worker.
///
/// This extends [`GxtbKfockRecoveredSourceStage`] with the line-2524
/// explicit-zero DGEMM workspace. The zero-valued `iStack_c20` field is kept
/// because it is a reviewed source-setup event in the binary control flow.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockRecoveredPreWorkerStage {
    pub source_stage: GxtbKfockRecoveredSourceStage,
    pub zero_dgemm_workspace_after_line2524: Array2<Real>,
}

/// Binary-observed source matrices passed as visible arg5 to the shell helper.
///
/// ARM64 callsite snapshots for the finite `get_kfock` shell helper show the
/// three visible source operands below. This struct intentionally covers only
/// the shell-helper `arg5` sources; the onsite-FX and onsite-RI late sources
/// remain separate producer targets until their callsites are captured.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockShellCallsiteSourceArg5Matrices {
    pub cluster1_density_overlap: Array2<Real>,
    pub cluster2_overlap_density_overlap: Array2<Real>,
    pub cluster3_density: Array2<Real>,
}

/// Binary-observed source matrices shared by shell, atom, onsite-FX, and onsite-RI helpers.
///
/// The field names use the source-family formulas. The raw shell-helper
/// descriptor labels that first exposed them stay in the callsite comments;
/// later ARM64 captures show the atom and onsite helpers read the same payload
/// families via visible `x7` source descriptors.
pub type GxtbKfockHadamardCallsiteSourceMatrices = GxtbKfockShellCallsiteSourceArg5Matrices;

/// Borrowed hidden-stack fan-in passed to the x64 line-2541 outlined worker.
///
/// This is the descriptor boundary immediately before `fcn.08016cf2`: the
/// reviewed binary passes `var_760h`, `iStack_800`, `iStack_860`, and
/// `iStack_8c0` as the first four hidden stack arguments. The full worker
/// contribution remains gated at the downstream exchange-term boundary until
/// the output descriptors and paper-level chemistry labels are complete.
#[derive(Debug, Clone, Copy)]
pub struct GxtbKfockOutlinedWorkerFanIn<'a> {
    pub density_overlap_source_matrix: ArrayView2<'a, Real>,
    pub density_column_source: ArrayView1<'a, Real>,
    pub density_overlap_diagonal_source: ArrayView1<'a, Real>,
    pub product_row_sum_source: ArrayView1<'a, Real>,
}

/// Scalar descriptors passed beside the line-2541 outlined-worker fan-in.
///
/// x64 `get_kfock` initializes `var_720h = 1` and `var_728h = 8` before the
/// source loop, and sets `var_878h` to `0.5` for one-column sources or `1.0`
/// otherwise. These are still recovered call descriptors, not final
/// paper-level names for the worker's output-side chemistry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockOutlinedWorkerCallScalars {
    pub one_based_column: usize,
    pub source_symmetry_scale: Real,
    pub unit_stride: usize,
    pub real_byte_stride: usize,
}

/// Borrowed line-2541 outlined-worker call boundary.
///
/// This combines the hidden input descriptors with the recovered scalar
/// descriptors visible at the call site. It deliberately stops before the
/// worker loop and output writeback; unresolved paper/SI contributions remain
/// represented downstream with named `0.0` gates until binary wiring is proven.
#[derive(Debug, Clone, Copy)]
pub struct GxtbKfockOutlinedWorkerCallState<'a> {
    pub fan_in: GxtbKfockOutlinedWorkerFanIn<'a>,
    pub scalars: GxtbKfockOutlinedWorkerCallScalars,
}

/// Fan-in-backed source views for the `fcn.08016cf2` scalar source loops.
///
/// This is the first value-producing layer below SI Eqs. 150-156. It only
/// lowers source fields whose descriptor ownership is already recovered from
/// the pre-worker stage: `-0x9c8`/`-0x968` from `iStack_8c0`,
/// `-0x9b0`/`-0x910` from `iStack_800`, and `-0x9d0`/`-0x908` from
/// `iStack_860`. The current `var_4a8`, current `iStack_d0`, and mixed
/// `var_760` views remain caller-owned until their source-window producers are
/// proved separately.
#[derive(Debug, Clone)]
pub struct GxtbKfockOutlinedWorkerFanInSourceViewCache<'a> {
    pub row_offset_index: usize,
    pub outer_source_index: usize,
    pub source_count: usize,
    pub left_product_row_sum_source: ArrayView1<'a, Real>,
    pub right_density_column_source: ArrayView1<'a, Real>,
    pub quadratic_density_overlap_diagonal_source: ArrayView1<'a, Real>,
    pub left_density_column_scale: Real,
    pub right_product_row_sum_scale: Real,
    pub quadratic_density_overlap_diagonal_scale: Real,
}

/// Current-descriptor source views for the `fcn.08016cf2` scalar source loops.
///
/// These are the non-fan-in bases recovered for the line-2541 worker:
/// `var_4a8`, `iStack_d0`, and the hidden `var_760`/`var_720` pair. The
/// caller still owns the source-window selection; this cache only names which
/// selected windows feed same-index and off-diagonal source fields.
#[derive(Debug, Clone)]
pub struct GxtbKfockOutlinedWorkerCurrentSourceViewCache<'a> {
    pub source_count: usize,
    pub primary_density_source: ArrayView1<'a, Real>,
    pub primary_exchange_weight: ArrayView1<'a, Real>,
    pub mixed_exchange_source: ArrayView1<'a, Real>,
    pub mixed_density_weight: ArrayView1<'a, Real>,
    pub diagonal_density_overlap_source: ArrayView1<'a, Real>,
    pub secondary_density_overlap_source: ArrayView1<'a, Real>,
    pub curvature_scale: Real,
}

/// Matrix-backed current descriptors for the `fcn.08016cf2` source loops.
///
/// This is the current-source counterpart to the fan-in cache: the caller
/// supplies the already-selected current descriptor matrices, while this input
/// records the recovered row and outer-source offsets used to build the
/// `-0x930`, `-0x920`, `-0x928`, and `-0x900` source windows.
#[derive(Debug, Clone)]
pub struct GxtbKfockOutlinedWorkerCurrentSourceMatrixInput<'a> {
    pub current_density_source: ArrayView2<'a, Real>,
    pub current_exchange_source: ArrayView2<'a, Real>,
    pub current_density_overlap_source: ArrayView2<'a, Real>,
    pub row_offset_index: usize,
    pub outer_source_index: usize,
    pub source_count: usize,
    pub curvature_scale: Real,
}

/// Build the three recovered onsite-FX source fields from x64 `get_kfock`.
pub fn gxtb_get_kfock_onsite_fx_source_fields(
    density_column_source: ArrayView2<'_, Real>,
    density_overlap_diagonal_source: ArrayView2<'_, Real>,
    product_row_sum_source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockOnsiteFxSourceFields> {
    let mut onsite_fx_density_column = Array2::zeros(density_column_source.dim());
    let mut onsite_fx_density_overlap_diagonal =
        Array2::zeros(density_overlap_diagonal_source.dim());
    let mut onsite_fx_product_row_sum = Array2::zeros(product_row_sum_source.dim());

    gxtb_source_field_onsite_fx_symv_columns(
        &mut onsite_fx_density_column,
        density_column_source,
        basis,
        tensor,
    )?;
    gxtb_source_field_onsite_fx_symv_columns(
        &mut onsite_fx_density_overlap_diagonal,
        density_overlap_diagonal_source,
        basis,
        tensor,
    )?;
    gxtb_source_field_onsite_fx_symv_columns(
        &mut onsite_fx_product_row_sum,
        product_row_sum_source,
        basis,
        tensor,
    )?;

    Ok(GxtbKfockOnsiteFxSourceFields {
        onsite_fx_density_column,
        onsite_fx_density_overlap_diagonal,
        onsite_fx_product_row_sum,
    })
}

/// Build the three recovered single-column inputs to the onsite-FX source calls.
///
/// This ports the source producers visible before x64 calls 1529, 1582, and
/// 2505 without applying the onsite-FX tensor. These vectors are the explicit
/// descriptor sources that later feed the outlined worker fan-in.
pub fn gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers(
    density_source_matrix: ArrayView2<'_, Real>,
    one_based_column: usize,
    density_overlap_source_matrix: ArrayView2<'_, Real>,
    density_overlap_product: ArrayView2<'_, Real>,
) -> Result<GxtbKfockOnsiteFxInputVectors> {
    Ok(GxtbKfockOnsiteFxInputVectors {
        density_column_source: gxtb_get_kfock_density_current_column_source(
            density_source_matrix,
            one_based_column,
        )?,
        density_overlap_diagonal_source: gxtb_get_kfock_density_overlap_diagonal_source(
            density_overlap_source_matrix,
        )?,
        product_row_sum_source: gxtb_get_kfock_product_row_sum_source(density_overlap_product)?,
    })
}

/// Build the three recovered single-column onsite-FX source vectors.
///
/// This composes the source producers recovered from the x64 finite
/// `get_kfock` setup:
/// - lines 1487-1495/1510-1512: `var_4a8 -> iStack_800`,
/// - lines 1543-1550/1564-1566: `var_760` diagonal -> `iStack_860`,
/// - lines 2274-2490: `iStack_920` row sum -> `iStack_8c0`,
/// then applies the three `onsite_fx_symv` calls at lines 1529, 1582, and
/// 2505. It is a source-stage wiring boundary only; the downstream
/// BO/onsite-RI Hadamard chemistry branch stays zero-gated until the remaining
/// source tensors and scalar selectors are assigned.
pub fn gxtb_get_kfock_onsite_fx_source_vectors_from_recovered_producers(
    density_source_matrix: ArrayView2<'_, Real>,
    one_based_column: usize,
    density_overlap_source_matrix: ArrayView2<'_, Real>,
    density_overlap_product: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockOnsiteFxSourceVectors> {
    let inputs = gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers(
        density_source_matrix,
        one_based_column,
        density_overlap_source_matrix,
        density_overlap_product,
    )?;

    let mut onsite_fx_density_column = Array1::zeros(basis.nao);
    let mut onsite_fx_density_overlap_diagonal = Array1::zeros(basis.nao);
    let mut onsite_fx_product_row_sum = Array1::zeros(basis.nao);
    gxtb_onsite_fx_tensor_symv(
        onsite_fx_density_column
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        inputs
            .density_column_source
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        tensor,
    )?;
    gxtb_onsite_fx_tensor_symv(
        onsite_fx_density_overlap_diagonal
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        inputs
            .density_overlap_diagonal_source
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        tensor,
    )?;
    gxtb_onsite_fx_tensor_symv(
        onsite_fx_product_row_sum
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        inputs
            .product_row_sum_source
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        tensor,
    )?;

    Ok(GxtbKfockOnsiteFxSourceVectors {
        onsite_fx_density_column,
        onsite_fx_density_overlap_diagonal,
        onsite_fx_product_row_sum,
    })
}

/// Build the recovered source-setup vectors with an atom-local one-center shell tensor.
///
/// The SI Sec. 1.16 onsite correction is parameterized by same-atom
/// one-center exchange scales. In the finite `get_kfock` source setup, the
/// binary applies that shell descriptor only for the atom that owns the current
/// one-based AO column.
pub fn gxtb_kfock_onsite_fx_vectors_onecenter(
    density_source_matrix: ArrayView2<'_, Real>,
    one_based_column: usize,
    density_overlap_source_matrix: ArrayView2<'_, Real>,
    density_overlap_product: ArrayView2<'_, Real>,
    basis: &BasisSet,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
) -> Result<GxtbKfockOnsiteFxSourceVectors> {
    let inputs = gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers(
        density_source_matrix,
        one_based_column,
        density_overlap_source_matrix,
        density_overlap_product,
    )?;
    let current_atom = gxtb_current_atom_from_one_based_ao_column(
        basis,
        one_based_column,
        "onsite-FX source setup",
    )?;

    gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter(
        &inputs,
        basis,
        onecenter_shell_tensor,
        current_atom,
    )
}

fn gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter(
    inputs: &GxtbKfockOnsiteFxInputVectors,
    basis: &BasisSet,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
    current_atom: usize,
) -> Result<GxtbKfockOnsiteFxSourceVectors> {
    let mut onsite_fx_density_column = Array1::zeros(basis.nao);
    let mut onsite_fx_density_overlap_diagonal = Array1::zeros(basis.nao);
    let mut onsite_fx_product_row_sum = Array1::zeros(basis.nao);
    gxtb_onsite_fx_onecenter_shell_tensor_symv_current_atom(
        onsite_fx_density_column
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        inputs
            .density_column_source
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        onecenter_shell_tensor,
        current_atom,
    )?;
    gxtb_onsite_fx_onecenter_shell_tensor_symv_current_atom(
        onsite_fx_density_overlap_diagonal
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        inputs
            .density_overlap_diagonal_source
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        onecenter_shell_tensor,
        current_atom,
    )?;
    gxtb_onsite_fx_onecenter_shell_tensor_symv_current_atom(
        onsite_fx_product_row_sum
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        inputs
            .product_row_sum_source
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        onecenter_shell_tensor,
        current_atom,
    )?;

    Ok(GxtbKfockOnsiteFxSourceVectors {
        onsite_fx_density_column,
        onsite_fx_density_overlap_diagonal,
        onsite_fx_product_row_sum,
    })
}

/// Compose the recovered finite `get_kfock` source stage from `var_4a0h`.
///
/// The reviewed x64 order is:
/// - line 1468: `var_760 = wrap_dsymm(var_4a0h, var_c80h, ...)`,
/// - lines 2084/2254: `iStack_920 = var_760 * source_factor`,
/// - lines 1529/1582/2505: the three onsite-FX source-vector calls.
///
/// The companion product descriptor is still not assigned a final BO/onsite-RI
/// chemistry label, so callers pass it explicitly as `i_stack_920_source_factor`.
/// This helper only fixes the recovered ordering and safe shape validation.
pub fn gxtb_kfock_stage_matrices(
    symmetric_source_matrix: ArrayView2<'_, Real>,
    right_source_matrix: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    density_source_matrix: ArrayView2<'_, Real>,
    one_based_column: usize,
    density_overlap_product_factor: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredSourceStage> {
    let density_overlap_after_line1468 = gxtb_get_kfock_apply_density_overlap_dsymm_update(
        symmetric_source_matrix,
        right_source_matrix,
        density_overlap_scratch,
    )?;
    let density_overlap_product = gxtb_get_kfock_density_overlap_product_source(
        density_overlap_after_line1468.view(),
        density_overlap_product_factor,
    )?;
    let onsite_fx_inputs = gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers(
        density_source_matrix,
        one_based_column,
        density_overlap_after_line1468.view(),
        density_overlap_product.view(),
    )?;

    let mut onsite_fx_density_column = Array1::zeros(basis.nao);
    let mut onsite_fx_density_overlap_diagonal = Array1::zeros(basis.nao);
    let mut onsite_fx_product_row_sum = Array1::zeros(basis.nao);
    gxtb_onsite_fx_tensor_symv(
        onsite_fx_density_column
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        onsite_fx_inputs
            .density_column_source
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        tensor,
    )?;
    gxtb_onsite_fx_tensor_symv(
        onsite_fx_density_overlap_diagonal
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        onsite_fx_inputs
            .density_overlap_diagonal_source
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        tensor,
    )?;
    gxtb_onsite_fx_tensor_symv(
        onsite_fx_product_row_sum
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        onsite_fx_inputs
            .product_row_sum_source
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        tensor,
    )?;
    let onsite_fx_vectors = GxtbKfockOnsiteFxSourceVectors {
        onsite_fx_density_column,
        onsite_fx_density_overlap_diagonal,
        onsite_fx_product_row_sum,
    };

    Ok(GxtbKfockRecoveredSourceStage {
        source_column_count: density_source_matrix.ncols(),
        one_based_column,
        density_overlap_after_line1468,
        density_overlap_product,
        onsite_fx_inputs,
        onsite_fx_vectors,
    })
}

/// Compose the recovered finite `get_kfock` source stage with one-center shell scales.
pub fn gxtb_kfock_stage_matrices_onecenter(
    symmetric_source_matrix: ArrayView2<'_, Real>,
    right_source_matrix: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    density_source_matrix: ArrayView2<'_, Real>,
    one_based_column: usize,
    density_overlap_product_factor: ArrayView2<'_, Real>,
    basis: &BasisSet,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
) -> Result<GxtbKfockRecoveredSourceStage> {
    let density_overlap_after_line1468 = gxtb_get_kfock_apply_density_overlap_dsymm_update(
        symmetric_source_matrix,
        right_source_matrix,
        density_overlap_scratch,
    )?;
    let density_overlap_product = gxtb_get_kfock_density_overlap_product_source(
        density_overlap_after_line1468.view(),
        density_overlap_product_factor,
    )?;
    let onsite_fx_inputs = gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers(
        density_source_matrix,
        one_based_column,
        density_overlap_after_line1468.view(),
        density_overlap_product.view(),
    )?;
    let current_atom = gxtb_current_atom_from_one_based_ao_column(
        basis,
        one_based_column,
        "one-center onsite-FX source stage",
    )?;
    let onsite_fx_vectors = gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter(
        &onsite_fx_inputs,
        basis,
        onecenter_shell_tensor,
        current_atom,
    )?;

    Ok(GxtbKfockRecoveredSourceStage {
        source_column_count: density_source_matrix.ncols(),
        one_based_column,
        density_overlap_after_line1468,
        density_overlap_product,
        onsite_fx_inputs,
        onsite_fx_vectors,
    })
}

/// Compose the recovered source stage with `var_4a0h` as the `iStack_920`
/// product RHS.
///
/// The x64 optimized product blocks seed the second product cursor from
/// `var_4a0h` data and strides before storing
/// `iStack_920 = var_760 * var_4a0`. This helper names that recovered backing
/// source while still leaving the final BO/onsite-RI chemistry label and branch
/// activation to the caller.
pub fn gxtb_kfock_stage_symmetric_factor(
    symmetric_source_matrix: ArrayView2<'_, Real>,
    right_source_matrix: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    density_source_matrix: ArrayView2<'_, Real>,
    one_based_column: usize,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredSourceStage> {
    gxtb_kfock_stage_matrices(
        symmetric_source_matrix,
        right_source_matrix,
        density_overlap_scratch,
        density_source_matrix,
        one_based_column,
        symmetric_source_matrix,
        basis,
        tensor,
    )
}

/// Compose recovered finite `get_kfock` setup through the line-2524 DGEMM.
///
/// The result is the ordered source state immediately before the line-2541
/// `fcn.08016cf2` outlined worker call. Line 2524 remains an explicit
/// zero-scaled source update: `0.0 * (var_760 * var_4a0) + 0.0 * iStack_c20`.
/// Keeping the workspace present avoids erasing a binary-observed setup event
/// while still preserving the default zero multiplier.
pub fn gxtb_kfock_pre_stage_matrices(
    symmetric_source_matrix: ArrayView2<'_, Real>,
    right_source_matrix: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    density_source_matrix: ArrayView2<'_, Real>,
    one_based_column: usize,
    density_overlap_product_factor: ArrayView2<'_, Real>,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredPreWorkerStage> {
    let source_stage = gxtb_kfock_stage_matrices(
        symmetric_source_matrix,
        right_source_matrix,
        density_overlap_scratch,
        density_source_matrix,
        one_based_column,
        density_overlap_product_factor,
        basis,
        tensor,
    )?;
    let zero_dgemm_workspace_after_line2524 = gxtb_get_kfock_apply_line2524_zero_dgemm_update(
        source_stage.density_overlap_after_line1468.view(),
        symmetric_source_matrix,
        zero_dgemm_workspace_scratch,
    )?;

    Ok(GxtbKfockRecoveredPreWorkerStage {
        source_stage,
        zero_dgemm_workspace_after_line2524,
    })
}

/// Compose the recovered pre-worker setup with `var_4a0h` as the `iStack_920`
/// product RHS.
///
/// This extends
/// [`gxtb_kfock_stage_symmetric_factor`] with the
/// reviewed line-2524 zero-DGEMM workspace, preserving binary setup order
/// without enabling the unresolved exchange contribution.
pub fn gxtb_kfock_pre_stage_symmetric_factor(
    symmetric_source_matrix: ArrayView2<'_, Real>,
    right_source_matrix: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    density_source_matrix: ArrayView2<'_, Real>,
    one_based_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredPreWorkerStage> {
    let source_stage = gxtb_kfock_stage_symmetric_factor(
        symmetric_source_matrix,
        right_source_matrix,
        density_overlap_scratch,
        density_source_matrix,
        one_based_column,
        basis,
        tensor,
    )?;
    let zero_dgemm_workspace_after_line2524 = gxtb_get_kfock_apply_line2524_zero_dgemm_update(
        source_stage.density_overlap_after_line1468.view(),
        symmetric_source_matrix,
        zero_dgemm_workspace_scratch,
    )?;

    Ok(GxtbKfockRecoveredPreWorkerStage {
        source_stage,
        zero_dgemm_workspace_after_line2524,
    })
}

/// Compose the recovered finite `get_kfock` source stage from density and overlap.
///
/// ARM64 `mfx-get-kfock` runtime dumps record the call registers as
/// `x3 = density` and `x4 = overlap`. The matching x64 decompile lowers those
/// arguments to `arg4 -> var_4a8h` and `arg5 -> var_4a0h`; line 1468 then
/// computes `var_760 = wrap_dsymm(var_4a0h, var_c80h, ...)`, where `var_c80h`
/// is selected from `var_4a8h`. In logical row-major fixture matrices, the
/// source setup and shell callsites expose this stage as the SI Eq. 153
/// `P * S` producer matrix, so this bridge preserves that public matrix
/// orientation while keeping the still-unassigned `iStack_920` source factor
/// explicit.
pub fn gxtb_kfock_stage_density_overlap(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    density_overlap_product_factor: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredSourceStage> {
    validate_gxtb_get_kfock_density_overlap_spin_slice(
        density_spin_slice,
        overlap,
        basis,
        "source stage",
    )?;

    gxtb_kfock_stage_matrices(
        density_spin_slice,
        overlap,
        density_overlap_scratch,
        density_spin_slice,
        one_based_density_column,
        density_overlap_product_factor,
        basis,
        tensor,
    )
}

/// Compose the recovered finite `get_kfock` source stage from density/overlap
/// and a descriptor-selected `iStack_920` source factor.
///
/// This is the same runtime/decompile role mapping as
/// [`gxtb_kfock_stage_density_overlap`],
/// but the second operand of the line-2084/2254 product is selected with the
/// recovered x64 descriptor arithmetic instead of being supplied as a
/// pre-shaped matrix.
pub fn gxtb_kfock_stage_density_overlap_factor(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    source_factor_data: &[Real],
    source_factor: GxtbKfockSourceFactorDescriptorInput,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredSourceStage> {
    let source_factor =
        gxtb_get_kfock_density_overlap_product_factor_view(source_factor_data, source_factor)?;
    gxtb_kfock_stage_density_overlap(
        density_spin_slice,
        overlap,
        density_overlap_scratch,
        one_based_density_column,
        source_factor,
        basis,
        tensor,
    )
}

/// Compose the recovered source stage from density/overlap with overlap as source factor.
///
/// This is the descriptor-free counterpart to
/// [`gxtb_kfock_stage_density_overlap_factor`]
/// for the binary-observed `overlap -> var_4a0` product-source path. It binds
/// `iStack_920 = var_760_after_line1468 * overlap` at the earliest
/// density/overlap source boundary while leaving final chemistry labels and SCF
/// activation unresolved.
pub fn gxtb_kfock_stage_density_overlap_s(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredSourceStage> {
    gxtb_kfock_stage_density_overlap(
        density_spin_slice,
        overlap,
        density_overlap_scratch,
        one_based_density_column,
        overlap,
        basis,
        tensor,
    )
}

/// Compose the density/overlap source stage with the one-center shell source setup.
pub fn gxtb_kfock_stage_density_overlap_s_onecenter(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    basis: &BasisSet,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
) -> Result<GxtbKfockRecoveredSourceStage> {
    validate_gxtb_get_kfock_density_overlap_spin_slice(
        density_spin_slice,
        overlap,
        basis,
        "one-center source stage",
    )?;

    gxtb_kfock_stage_matrices_onecenter(
        density_spin_slice,
        overlap,
        density_overlap_scratch,
        density_spin_slice,
        one_based_density_column,
        overlap,
        basis,
        onecenter_shell_tensor,
    )
}

/// Compose recovered finite `get_kfock` pre-worker setup from density and overlap.
///
/// This is the pre-worker counterpart of
/// [`gxtb_kfock_stage_density_overlap`]:
/// it preserves the binary register mapping `density -> var_4a8/var_c80` and
/// the logical `P * S` source orientation, then keeps the decompiled line-2524
/// zero-DGEMM workspace visible in the returned stage.
pub fn gxtb_kfock_pre_stage_density_overlap(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    density_overlap_product_factor: ArrayView2<'_, Real>,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredPreWorkerStage> {
    validate_gxtb_get_kfock_density_overlap_spin_slice(
        density_spin_slice,
        overlap,
        basis,
        "pre-worker stage",
    )?;

    gxtb_kfock_pre_stage_matrices(
        density_spin_slice,
        overlap,
        density_overlap_scratch,
        density_spin_slice,
        one_based_density_column,
        density_overlap_product_factor,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )
}

/// Compose recovered finite `get_kfock` pre-worker setup from density/overlap
/// and a descriptor-selected `iStack_920` source factor.
///
/// This keeps the binary `density -> var_4a8/var_c80` entry role while exposing
/// the logical SI Eq. 153 `P * S` source orientation, lowers the source-factor
/// descriptor through [`gxtb_get_kfock_density_overlap_product_factor_view`], and then
/// preserves the explicit line-2524 zero-DGEMM workspace.
pub fn gxtb_kfock_pre_stage_density_overlap_factor(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    source_factor_data: &[Real],
    source_factor: GxtbKfockSourceFactorDescriptorInput,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredPreWorkerStage> {
    let source_factor =
        gxtb_get_kfock_density_overlap_product_factor_view(source_factor_data, source_factor)?;
    gxtb_kfock_pre_stage_density_overlap(
        density_spin_slice,
        overlap,
        density_overlap_scratch,
        one_based_density_column,
        source_factor,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )
}

/// Compose recovered pre-worker setup from density/overlap with overlap as source factor.
///
/// This extends
/// [`gxtb_kfock_stage_density_overlap_s`]
/// through the reviewed line-2524 zero-DGEMM event. Line 1468 exposes the
/// logical `P * S` producer, while the `iStack_920` product RHS remains the
/// binary-observed overlap matrix. Callers no longer need to pass a hand-built
/// source-factor view before constructing line-2541 worker inputs.
pub fn gxtb_kfock_pre_stage_density_overlap_s(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    one_based_density_column: usize,
    zero_dgemm_workspace_scratch: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<GxtbKfockRecoveredPreWorkerStage> {
    gxtb_kfock_pre_stage_density_overlap(
        density_spin_slice,
        overlap,
        density_overlap_scratch,
        one_based_density_column,
        overlap,
        zero_dgemm_workspace_scratch,
        basis,
        tensor,
    )
}

/// Build the shell-helper visible arg5 source matrices from density and overlap.
///
/// The ARM64 water call-2 shell callsite snapshots identify the three source
/// matrices passed in visible register `x4`:
/// - cluster 1 (`var_760`): `density * overlap`;
/// - cluster 2 (`iStack_b00`): `0.5 * overlap * density * overlap`;
/// - cluster 3 (`iStack_aa0`): `density`.
///
/// This boundary names only those directly-observed shell sources. It does not
/// assign cluster-2/3 onsite-FX or onsite-RI source producers and does not
/// enable the recovered branch in default SCF exchange.
pub fn gxtb_kfock_shell_sources_from_density_overlap(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
) -> Result<GxtbKfockShellCallsiteSourceArg5Matrices> {
    validate_gxtb_get_kfock_shell_callsite_source_inputs(density_spin_slice, overlap)?;

    let cluster1_density_overlap = density_spin_slice.dot(&overlap);
    let overlap_density = overlap.dot(&density_spin_slice);
    let cluster2_overlap_density_overlap = overlap_density.dot(&overlap) * 0.5;
    let cluster3_density = density_spin_slice.to_owned();

    validate_gxtb_get_kfock_shell_callsite_source_output(
        "cluster1 var_760",
        cluster1_density_overlap.view(),
    )?;
    validate_gxtb_get_kfock_shell_callsite_source_output(
        "cluster2 iStack_b00",
        cluster2_overlap_density_overlap.view(),
    )?;
    validate_gxtb_get_kfock_shell_callsite_source_output(
        "cluster3 iStack_aa0",
        cluster3_density.view(),
    )?;

    Ok(GxtbKfockShellCallsiteSourceArg5Matrices {
        cluster1_density_overlap,
        cluster2_overlap_density_overlap,
        cluster3_density,
    })
}

/// Build the binary-observed Hadamard-helper source matrices from density and overlap.
///
/// This is the generalized source-family boundary for the finite `get_kfock`
/// helper clusters. Shell callsites expose these matrices as visible arg5, and
/// the atom/onsite callsites expose the same cluster families as visible `x7`.
pub fn gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
) -> Result<GxtbKfockHadamardCallsiteSourceMatrices> {
    gxtb_kfock_shell_sources_from_density_overlap(density_spin_slice, overlap)
}

/// Owned density/overlap source closure for recovered Hadamard alias groups.
///
/// The x64 finite branch aliases BO, onsite-FX, and onsite-RI helper sources
/// through the same three density/overlap source families used by the shell
/// helper callsites: cluster 1 consumes `P*S`, cluster 2 consumes
/// `0.5*S*P*S`, and cluster 3 consumes `P`. This wrapper owns those matrices
/// so callers can build `GxtbKfockHadamardAliasInputs` without borrowing
/// transient source-family temporaries.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockHadamardAliasClosure {
    pub source_matrices: GxtbKfockHadamardCallsiteSourceMatrices,
}

impl GxtbKfockHadamardAliasClosure {
    /// Borrow the owned source-family matrices as recovered alias inputs.
    pub fn as_alias_inputs(&self) -> GxtbKfockHadamardAliasInputs<'_> {
        GxtbKfockHadamardAliasInputs {
            density_overlap_source_matrix: Some(
                self.source_matrices.cluster1_density_overlap.view(),
            ),
            cluster2_current_exchange_source: Some(
                self.source_matrices
                    .cluster2_overlap_density_overlap
                    .view(),
            ),
            cluster3_current_density_source: Some(self.source_matrices.cluster3_density.view()),
        }
    }
}

/// Build recovered Hadamard alias inputs directly from density and overlap.
pub fn gxtb_get_kfock_hadamard_alias_closure_from_density_overlap(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
) -> Result<GxtbKfockHadamardAliasClosure> {
    let source_matrices = gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap(
        density_spin_slice,
        overlap,
    )?;
    Ok(GxtbKfockHadamardAliasClosure { source_matrices })
}

/// Apply the cluster-1 atom BO-correction Hadamard update from density/overlap.
///
/// This wires the paper/source-level pieces already recovered for finite
/// `get_kfock`: the cluster-1 atom source is `P * S`, and the atom-pair scale
/// is the finite BO-correction matrix from the decompiled `get_gbocorr_0d`
/// branch. Decompile provenance: the ARM64 helper call passes those payloads in
/// `x7` and `x6`; the x64 literal prefactor is `__NLITPACK_2.0.3.a = -4.0`.
pub fn gxtb_kfock_cluster1_bo_from_density_overlap(
    target: &mut Array2<Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    structure: &Structure,
    basis: &BasisSet,
) -> Result<()> {
    let sources = gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap(
        density_spin_slice,
        overlap,
    )?;
    let atom_bond_order_scale = gxtb_bocorr_damping_matrix_from_tables(structure)?;
    let prefactor = gxtb_get_kfock_hadamard_recovered_literal_prefactors()
        .cluster1
        .atom_prefactor
        .ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB get_kfock cluster-1 atom BO Hadamard prefactor is missing".to_string(),
            )
        })?;

    gxtb_atom_hadamard_add(
        target,
        sources.cluster1_density_overlap.view(),
        basis,
        atom_bond_order_scale.view(),
        prefactor,
    )
}

/// Apply the cluster-1 onsite-FX Hadamard update from density/overlap.
///
/// SI Sec. 1.16 defines the onsite correction for Mulliken-approximated Fock
/// exchange. This bridge composes the recovered finite `get_kfock` helper
/// boundary without collapsing it into the table-backed rank-4 tensor path: the
/// cluster-1 source is `P * S`, and the caller supplies the one-center scale
/// matrix observed at the helper boundary. Decompile provenance: ARM64 passes
/// the source in `x7`, the scale matrix in `x6`, and the helper uses the
/// recovered `0.5` onsite-FX literal.
pub fn gxtb_kfock_cluster1_onsite_fx_from_density_overlap(
    target: &mut Array2<Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    onecenter_scale_matrix: ArrayView2<'_, Real>,
    basis: &BasisSet,
    current_atom: usize,
) -> Result<()> {
    let sources = gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap(
        density_spin_slice,
        overlap,
    )?;
    gxtb_get_kfock_apply_onsite_fx_observed_sp_target_update(
        target,
        sources.cluster1_density_overlap.view(),
        onecenter_scale_matrix,
        basis,
        current_atom,
    )
}

/// Apply the cluster-1 onsite rotational-invariance Hadamard update.
///
/// SI Sec. 1.16 uses the rotational-invariance correction in the onsite Fock
/// exchange term. This bridge composes only the recovered finite `get_kfock`
/// helper boundary: the cluster-1 source is `P * S`, and the caller supplies the
/// one-center shell-scale matrix observed at the helper boundary. Decompile
/// provenance: ARM64 passes the source in `x7`, the small shell-scale matrix in
/// `x6`, and the helper uses the recovered `-2.0` onsite-RI literal.
pub fn gxtb_kfock_cluster1_onsite_ri_from_density_overlap(
    target: &mut Array2<Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    shell_scale_matrix: ArrayView2<'_, Real>,
    basis: &BasisSet,
    current_atom: usize,
) -> Result<()> {
    let sources = gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap(
        density_spin_slice,
        overlap,
    )?;
    gxtb_get_kfock_apply_onsite_ri_observed_p_diagonal_target_update(
        target,
        sources.cluster1_density_overlap.view(),
        shell_scale_matrix,
        basis,
        current_atom,
    )
}

/// Apply the cluster-1 onsite exchange-correction Hadamard update.
///
/// SI Sec. 1.16 combines the onsite Fock-exchange correction with the
/// rotational-invariance correction. The recovered finite `get_kfock` cluster-1
/// sequence applies the onsite-FX helper first and the onsite-RI helper second
/// to the same `P * S` source family. The two scale matrices remain explicit
/// because the observed helper operands are still separate from the
/// table-backed rank-4 tensor paths.
pub fn gxtb_kfock_cluster1_onsite_from_density_overlap(
    target: &mut Array2<Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    onecenter_scale_matrix: ArrayView2<'_, Real>,
    shell_scale_matrix: ArrayView2<'_, Real>,
    basis: &BasisSet,
    current_atom: usize,
) -> Result<()> {
    let sources = gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap(
        density_spin_slice,
        overlap,
    )?;
    gxtb_kfock_observed_onsite_target_update(
        target,
        sources.cluster1_density_overlap.view(),
        onecenter_scale_matrix,
        shell_scale_matrix,
        basis,
        current_atom,
    )
}

/// Apply the cluster-1 finite local BO and onsite exchange-correction sequence.
///
/// The recovered finite `get_kfock` cluster-1 local correction sequence first
/// applies the atom-pair bond-order correction and then the SI Sec. 1.16 onsite
/// exchange-correction helpers. This wrapper keeps that order explicit while
/// reusing the same density/overlap-derived `P * S` source family. The BO scale
/// comes from the table-backed finite `get_gbocorr_0d` wrapper; the onsite-FX
/// and onsite-RI scale matrices remain caller-supplied observed operands until
/// the broader source-producer branch is fully recovered.
pub fn gxtb_kfock_cluster1_bo_then_onsite_from_density_overlap(
    target: &mut Array2<Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    structure: &Structure,
    onecenter_scale_matrix: ArrayView2<'_, Real>,
    shell_scale_matrix: ArrayView2<'_, Real>,
    basis: &BasisSet,
    current_atom: usize,
) -> Result<()> {
    gxtb_kfock_cluster1_bo_from_density_overlap(
        target,
        density_spin_slice.clone(),
        overlap.clone(),
        structure,
        basis,
    )?;
    gxtb_kfock_cluster1_onsite_from_density_overlap(
        target,
        density_spin_slice,
        overlap,
        onecenter_scale_matrix,
        shell_scale_matrix,
        basis,
        current_atom,
    )
}

fn validate_gxtb_get_kfock_shell_callsite_source_inputs(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
) -> Result<()> {
    let shape = density_spin_slice.dim();
    if shape.0 == 0 || shape.0 != shape.1 || overlap.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock shell callsite source producers need square density/overlap matrices with the same nonzero shape, got density={shape:?}, overlap={:?}",
            overlap.dim()
        )));
    }
    for ((row, col), &value) in density_spin_slice.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock shell callsite density({row},{col}) must be finite, got {value}"
            )));
        }
    }
    for ((row, col), &value) in overlap.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock shell callsite overlap({row},{col}) must be finite, got {value}"
            )));
        }
    }

    Ok(())
}

fn validate_gxtb_get_kfock_shell_callsite_source_output(
    label: &str,
    source: ArrayView2<'_, Real>,
) -> Result<()> {
    for ((row, col), &value) in source.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock shell callsite source {label}({row},{col}) is invalid: {value}"
            )));
        }
    }

    Ok(())
}

fn validate_gxtb_get_kfock_density_overlap_spin_slice(
    density_spin_slice: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    basis: &BasisSet,
    stage: &str,
) -> Result<()> {
    let shape = density_spin_slice.dim();
    if shape.0 == 0 || shape.0 != shape.1 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock density/overlap {stage} needs a nonempty square density spin slice, got {:?}",
            density_spin_slice.dim()
        )));
    }
    if overlap.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock density/overlap {stage} needs overlap shape {:?}, got {:?}",
            shape,
            overlap.dim()
        )));
    }
    if shape.0 != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock density/overlap {stage} AO count {} does not match basis nao {}",
            shape.0, basis.nao
        )));
    }
    Ok(())
}

/// Expose the line-2541 `fcn.08016cf2` hidden fan-in from pre-worker state.
///
/// The returned views intentionally borrow the descriptor-level state rather
/// than allocating or recomputing it. This helper only maps the already
/// reviewed setup into the worker call order; it does not execute the worker
/// and does not enable the inactive recovered `get_kfock` Hadamard branch.
pub fn gxtb_get_kfock_outlined_worker_fan_in_from_pre_worker_stage<'a>(
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
) -> GxtbKfockOutlinedWorkerFanIn<'a> {
    GxtbKfockOutlinedWorkerFanIn {
        density_overlap_source_matrix: stage.source_stage.density_overlap_after_line1468.view(),
        density_column_source: stage
            .source_stage
            .onsite_fx_inputs
            .density_column_source
            .view(),
        density_overlap_diagonal_source: stage
            .source_stage
            .onsite_fx_inputs
            .density_overlap_diagonal_source
            .view(),
        product_row_sum_source: stage
            .source_stage
            .onsite_fx_inputs
            .product_row_sum_source
            .view(),
    }
}

/// Recover the scalar descriptor values passed to line-2541 `fcn.08016cf2`.
///
/// The scale branch is from x64 lines 1277-1283. The worker loop itself starts
/// at one (`var_798h._4_4_ = 1`) and runs over the source column count, so a
/// zero or out-of-range column has no corresponding binary worker call.
pub fn gxtb_get_kfock_outlined_worker_call_scalars(
    density_source_column_count: usize,
    one_based_column: usize,
) -> Result<GxtbKfockOutlinedWorkerCallScalars> {
    if density_source_column_count == 0 {
        return Err(Error::InvalidInput(
            "g-xTB get_kfock outlined worker needs at least one var_4a8 source column".into(),
        ));
    }
    if one_based_column == 0 || one_based_column > density_source_column_count {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock outlined worker one-based column {one_based_column} is outside 1..={density_source_column_count}"
        )));
    }

    Ok(GxtbKfockOutlinedWorkerCallScalars {
        one_based_column,
        source_symmetry_scale: if density_source_column_count < 2 {
            0.5
        } else {
            1.0
        },
        unit_stride: 1,
        real_byte_stride: 8,
    })
}

/// Build the borrowed line-2541 call boundary from recovered pre-worker state.
pub fn gxtb_get_kfock_outlined_worker_call_state_from_pre_worker_stage<'a>(
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
) -> Result<GxtbKfockOutlinedWorkerCallState<'a>> {
    Ok(GxtbKfockOutlinedWorkerCallState {
        fan_in: gxtb_get_kfock_outlined_worker_fan_in_from_pre_worker_stage(stage),
        scalars: gxtb_get_kfock_outlined_worker_call_scalars(
            stage.source_stage.source_column_count,
            stage.source_stage.one_based_column,
        )?,
    })
}

/// Select fan-in-backed source vectors from the recovered pre-worker stage.
///
/// The x64 seed block for `fcn.08016cf2` builds row-offset views
/// `-0x9c8`, `-0x9b0`, and `-0x9d0`, plus outer-source scalar reads
/// `-0x968`, `-0x910`, and `-0x908`. The `-0x968`/`-0x910` scalar reads are
/// multiplied by the recovered `var_878` scale, while `-0x908` is not. This is
/// value plumbing for the SI Eqs. 150-156 dense exchange worker, not final
/// BO/onsite-RI/onsite-FX/MFX labeling.
pub fn gxtb_kfock_worker_fanin_cache_from_pre_stage<'a>(
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
    row_offset_index: usize,
    outer_source_index: usize,
    source_count: usize,
) -> Result<GxtbKfockOutlinedWorkerFanInSourceViewCache<'a>> {
    let call_state = gxtb_get_kfock_outlined_worker_call_state_from_pre_worker_stage(stage)?;
    gxtb_kfock_worker_fanin_cache_from_call(
        call_state,
        row_offset_index,
        outer_source_index,
        source_count,
    )
}

fn gxtb_kfock_worker_fanin_cache_from_call<'a>(
    call_state: GxtbKfockOutlinedWorkerCallState<'a>,
    row_offset_index: usize,
    outer_source_index: usize,
    source_count: usize,
) -> Result<GxtbKfockOutlinedWorkerFanInSourceViewCache<'a>> {
    let left_product_row_sum_source = gxtb_get_kfock_outlined_worker_fan_in_window(
        "-0x9c8 iStack_8c0 row-offset source",
        call_state.fan_in.product_row_sum_source,
        row_offset_index,
        source_count,
    )?;
    let right_density_column_source = gxtb_get_kfock_outlined_worker_fan_in_window(
        "-0x9b0 iStack_800 row-offset source",
        call_state.fan_in.density_column_source,
        row_offset_index,
        source_count,
    )?;
    let quadratic_density_overlap_diagonal_source = gxtb_get_kfock_outlined_worker_fan_in_window(
        "-0x9d0 iStack_860 row-offset source",
        call_state.fan_in.density_overlap_diagonal_source,
        row_offset_index,
        source_count,
    )?;
    let left_density_column_scale = call_state.scalars.source_symmetry_scale
        * gxtb_get_kfock_outlined_worker_fan_in_scalar(
            "-0x910 iStack_800 outer-source scale",
            call_state.fan_in.density_column_source,
            outer_source_index,
        )?;
    let right_product_row_sum_scale = call_state.scalars.source_symmetry_scale
        * gxtb_get_kfock_outlined_worker_fan_in_scalar(
            "-0x968 iStack_8c0 outer-source scale",
            call_state.fan_in.product_row_sum_source,
            outer_source_index,
        )?;
    let quadratic_density_overlap_diagonal_scale = gxtb_get_kfock_outlined_worker_fan_in_scalar(
        "-0x908 iStack_860 outer-source scale",
        call_state.fan_in.density_overlap_diagonal_source,
        outer_source_index,
    )?;

    for (label, value) in [
        (
            "-0x910 iStack_800 outer-source scale * var_878",
            left_density_column_scale,
        ),
        (
            "-0x968 iStack_8c0 outer-source scale * var_878",
            right_product_row_sum_scale,
        ),
        (
            "-0x908 iStack_860 outer-source scale",
            quadratic_density_overlap_diagonal_scale,
        ),
    ] {
        validate_kfock_outlined_worker_scalar(label, value)?;
    }

    Ok(GxtbKfockOutlinedWorkerFanInSourceViewCache {
        row_offset_index,
        outer_source_index,
        source_count,
        left_product_row_sum_source,
        right_density_column_source,
        quadratic_density_overlap_diagonal_source,
        left_density_column_scale,
        right_product_row_sum_scale,
        quadratic_density_overlap_diagonal_scale,
    })
}

fn gxtb_get_kfock_outlined_worker_fan_in_window<'a>(
    label: &str,
    source: ArrayView1<'a, Real>,
    start: usize,
    count: usize,
) -> Result<ArrayView1<'a, Real>> {
    let end = start.checked_add(count).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} row-offset window overflows: {start} + {count}"
        ))
    })?;
    if end > source.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} row-offset window {start}..{end} exceeds length {}",
            source.len()
        )));
    }
    let view = source.slice_move(s![start..end]);
    for (offset, value) in view.iter().enumerate() {
        validate_kfock_outlined_worker_scalar(&format!("{label}[{}]", start + offset), *value)?;
    }
    Ok(view)
}

fn gxtb_get_kfock_outlined_worker_fan_in_scalar(
    label: &str,
    source: ArrayView1<'_, Real>,
    index: usize,
) -> Result<Real> {
    let value = source.get(index).copied().ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} outer-source index {index} exceeds length {}",
            source.len()
        ))
    })?;
    validate_kfock_outlined_worker_scalar(label, value)?;
    Ok(value)
}

/// Select current-source windows from recovered descriptor matrices.
///
/// The x64 seed block prepares `-0x930` from current `var_4a8`, `-0x920`
/// from current `iStack_d0`, and the hidden `-0x928`/`-0x900` pair from
/// `var_760` plus unit `var_720` stride. This helper lowers only that matrix
/// window selection; it does not assign BO, onsite-RI, onsite-FX, or final MFX
/// chemistry labels.
pub fn gxtb_kfock_worker_current_cache_from_matrices<'a>(
    input: GxtbKfockOutlinedWorkerCurrentSourceMatrixInput<'a>,
) -> Result<GxtbKfockOutlinedWorkerCurrentSourceViewCache<'a>> {
    if input.source_count == 0 {
        return Err(Error::InvalidInput(
            "g-xTB fcn.08016cf2 current source cache needs at least one source".into(),
        ));
    }
    validate_kfock_outlined_worker_scalar(
        "current source cache curvature_scale",
        input.curvature_scale,
    )?;
    let offset_source_count = input.source_count.checked_add(1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 current source cache source_count {} cannot apply recovered +1 operand headroom",
            input.source_count
        ))
    })?;

    let density_source_window = gxtb_get_kfock_outlined_worker_current_matrix_column_window(
        "-0x930 var_4a8 current source",
        input.current_density_source,
        input.outer_source_index,
        input.row_offset_index,
        input.source_count,
    )?;
    let exchange_source_window = gxtb_get_kfock_outlined_worker_current_matrix_column_window(
        "-0x920 iStack_d0 current source",
        input.current_exchange_source,
        input.outer_source_index,
        input.row_offset_index,
        offset_source_count,
    )?;
    let secondary_density_overlap_window =
        gxtb_get_kfock_outlined_worker_current_matrix_column_window(
            "-0x928 var_760 current secondary source",
            input.current_density_overlap_source,
            input.outer_source_index,
            input.row_offset_index,
            offset_source_count,
        )?;
    let diagonal_density_overlap_window = gxtb_get_kfock_outlined_worker_current_matrix_row_window(
        "-0x900 var_760 current diagonal source",
        input.current_density_overlap_source,
        input.outer_source_index,
        input.row_offset_index,
        offset_source_count,
    )?;

    Ok(GxtbKfockOutlinedWorkerCurrentSourceViewCache {
        source_count: input.source_count,
        primary_density_source: density_source_window.clone(),
        primary_exchange_weight: exchange_source_window.clone(),
        mixed_exchange_source: exchange_source_window,
        mixed_density_weight: density_source_window,
        diagonal_density_overlap_source: diagonal_density_overlap_window,
        secondary_density_overlap_source: secondary_density_overlap_window,
        curvature_scale: input.curvature_scale,
    })
}

fn gxtb_get_kfock_outlined_worker_current_matrix_column_window<'a>(
    label: &str,
    source: ArrayView2<'a, Real>,
    outer_source_index: usize,
    row_offset_index: usize,
    count: usize,
) -> Result<ArrayView1<'a, Real>> {
    if outer_source_index >= source.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} outer-source column {outer_source_index} exceeds matrix column count {}",
            source.ncols()
        )));
    }
    let row_end = row_offset_index.checked_add(count).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} row window overflows: {row_offset_index} + {count}"
        ))
    })?;
    if row_end > source.nrows() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} row window {row_offset_index}..{row_end} exceeds matrix row count {}",
            source.nrows()
        )));
    }
    let view = source.slice_move(s![row_offset_index..row_end, outer_source_index]);
    for (offset, value) in view.iter().enumerate() {
        validate_kfock_outlined_worker_scalar(
            &format!(
                "{label}[{},{}]",
                row_offset_index + offset,
                outer_source_index
            ),
            *value,
        )?;
    }
    Ok(view)
}

fn gxtb_get_kfock_outlined_worker_current_matrix_row_window<'a>(
    label: &str,
    source: ArrayView2<'a, Real>,
    outer_source_index: usize,
    row_offset_index: usize,
    count: usize,
) -> Result<ArrayView1<'a, Real>> {
    if outer_source_index >= source.nrows() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} outer-source row {outer_source_index} exceeds matrix row count {}",
            source.nrows()
        )));
    }
    let column_end = row_offset_index.checked_add(count).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} row window overflows: {row_offset_index} + {count}"
        ))
    })?;
    if column_end > source.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} row window {row_offset_index}..{column_end} exceeds matrix column count {}",
            source.ncols()
        )));
    }
    let view = source.slice_move(s![outer_source_index, row_offset_index..column_end]);
    for (offset, value) in view.iter().enumerate() {
        validate_kfock_outlined_worker_scalar(
            &format!(
                "{label}[{},{}]",
                outer_source_index,
                row_offset_index + offset
            ),
            *value,
        )?;
    }
    Ok(view)
}

/// Compose same-index source views from recovered fan-in and current descriptors.
///
/// This bridges the descriptor provenance recorded in
/// [`gxtb_get_kfock_outlined_worker_source_view_descriptor_roles`] to the
/// already-reviewed same-index source-view expander. It does not execute the
/// worker or enable an SCF contribution.
pub fn gxtb_kfock_worker_same_views_from_caches<'a>(
    fan_in: &GxtbKfockOutlinedWorkerFanInSourceViewCache<'a>,
    current: &GxtbKfockOutlinedWorkerCurrentSourceViewCache<'a>,
) -> Result<GxtbKfockOutlinedWorkerSameIndexSourceViews<'a>> {
    validate_kfock_outlined_worker_source_cache_pair("same-index", fan_in, current)?;
    let views = GxtbKfockOutlinedWorkerSameIndexSourceViews {
        source_count: current.source_count,
        primary_source: current.primary_density_source.clone(),
        primary_weight: current.primary_exchange_weight.clone(),
        left_column_scale: fan_in.left_density_column_scale,
        left_source: fan_in.left_product_row_sum_source.clone(),
        right_column_scale: fan_in.right_product_row_sum_scale,
        right_source: fan_in.right_density_column_source.clone(),
        quadratic_column_scale: fan_in.quadratic_density_overlap_diagonal_scale,
        quadratic_source: fan_in.quadratic_density_overlap_diagonal_source.clone(),
        diagonal_source: current.diagonal_density_overlap_source.clone(),
        secondary_source: current.secondary_density_overlap_source.clone(),
        curvature_scale: current.curvature_scale,
    };
    gxtb_get_kfock_outlined_worker_same_index_source_inputs_from_views(views.clone())?;
    Ok(views)
}

/// Compose off-diagonal source views from recovered fan-in and current descriptors.
///
/// This keeps the mixed `iStack_d0`/`var_4a8` source windows explicit while
/// tying them to the recovered off-diagonal operand roles before the worker is
/// allowed to consume them.
pub fn gxtb_kfock_worker_offdiag_views_from_caches<'a>(
    fan_in: &GxtbKfockOutlinedWorkerFanInSourceViewCache<'a>,
    current: &GxtbKfockOutlinedWorkerCurrentSourceViewCache<'a>,
) -> Result<GxtbKfockOutlinedWorkerOffdiagonalSourceViews<'a>> {
    validate_kfock_outlined_worker_source_cache_pair("off-diagonal", fan_in, current)?;
    let views = GxtbKfockOutlinedWorkerOffdiagonalSourceViews {
        source_count: current.source_count,
        left_column_scale: fan_in.left_density_column_scale,
        left_source: fan_in.left_product_row_sum_source.clone(),
        right_column_scale: fan_in.right_product_row_sum_scale,
        right_source: fan_in.right_density_column_source.clone(),
        mixed_source: current.mixed_exchange_source.clone(),
        mixed_weight: current.mixed_density_weight.clone(),
        quadratic_column_scale: fan_in.quadratic_density_overlap_diagonal_scale,
        quadratic_source: fan_in.quadratic_density_overlap_diagonal_source.clone(),
        diagonal_source: current.diagonal_density_overlap_source.clone(),
        curvature_scale: current.curvature_scale,
    };
    gxtb_get_kfock_outlined_worker_offdiagonal_source_inputs_from_views(views.clone())?;
    Ok(views)
}

fn validate_kfock_outlined_worker_source_cache_pair(
    label: &str,
    fan_in: &GxtbKfockOutlinedWorkerFanInSourceViewCache<'_>,
    current: &GxtbKfockOutlinedWorkerCurrentSourceViewCache<'_>,
) -> Result<()> {
    if fan_in.source_count != current.source_count {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.08016cf2 {label} source cache source_count mismatch: fan-in={} current={}",
            fan_in.source_count, current.source_count
        )));
    }
    validate_kfock_outlined_worker_scalar(
        "current source cache curvature_scale",
        current.curvature_scale,
    )
}

/// Build Hadamard alias inputs from the recovered pre-worker source stage.
///
/// Cluster 1 consumes `var_760` from the recovered line-1468 source state.
/// The later cluster-2 `iStack_d0` and cluster-3 `var_4a8` current matrix
/// slices are deliberately explicit caller inputs: their producer loop is still
/// decompile-gated and must not be guessed from the pre-worker stage.
pub fn gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage<'a>(
    stage: &'a GxtbKfockRecoveredPreWorkerStage,
    cluster2_current_exchange_source: ArrayView2<'a, Real>,
    cluster3_current_density_source: ArrayView2<'a, Real>,
) -> Result<GxtbKfockHadamardAliasInputs<'a>> {
    let expected_shape = stage.source_stage.density_overlap_after_line1468.raw_dim();
    if cluster2_current_exchange_source.raw_dim() != expected_shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-2 current iStack_d0 source shape {:?} does not match recovered var_760 shape {:?}",
            cluster2_current_exchange_source.raw_dim(),
            expected_shape
        )));
    }
    if cluster3_current_density_source.raw_dim() != expected_shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock cluster-3 current var_4a8 source shape {:?} does not match recovered var_760 shape {:?}",
            cluster3_current_density_source.raw_dim(),
            expected_shape
        )));
    }
    Ok(GxtbKfockHadamardAliasInputs {
        density_overlap_source_matrix: Some(
            stage.source_stage.density_overlap_after_line1468.view(),
        ),
        cluster2_current_exchange_source: Some(cluster2_current_exchange_source),
        cluster3_current_density_source: Some(cluster3_current_density_source),
    })
}

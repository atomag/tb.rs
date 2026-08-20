use super::hadamard::*;
use super::*;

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

/// Binary-observed source matrices passed as visible arg5 to the shell helper.
///
/// ARM64 callsite snapshots for the finite `get_kfock` shell helper show the
/// three visible source operands below. This struct intentionally covers only
/// the shell-helper `arg5` sources; the onsite-FX and onsite-RI late sources
/// remain separate producer targets until their callsites are captured.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockShellCallsiteSourceArg5Matrices {
    pub cluster1_overlap_density: Array2<Real>,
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

/// Build the three recovered single-column inputs to the onsite-FX source calls.
///
/// This ports the source producers visible before x64 calls 1529, 1582, and
/// 2505 without applying the onsite-FX tensor. These vectors are the explicit
/// descriptor sources that later feed the outlined worker fan-in.
pub fn gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers(
    density_source_matrix: ArrayView2<'_, Real>,
    _one_based_column: usize,
    density_overlap_source_matrix: ArrayView2<'_, Real>,
    density_overlap_product: ArrayView2<'_, Real>,
) -> Result<GxtbKfockOnsiteFxInputVectors> {
    Ok(GxtbKfockOnsiteFxInputVectors {
        // The x86 source-setup descriptor at the first onsite_fx_symv call is
        // rank-1 and contains diag(P), not the selected AO column. The loop
        // index still owns the current atom selected by the one-center tensor.
        density_column_source: gxtb_get_kfock_density_overlap_diagonal_source(
            density_source_matrix,
        )?,
        density_overlap_diagonal_source: gxtb_get_kfock_density_overlap_diagonal_source(
            density_overlap_source_matrix,
        )?,
        product_row_sum_source: gxtb_get_kfock_product_row_sum_source(density_overlap_product)?,
    })
}

pub(crate) fn gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter_all_atoms(
    inputs: &GxtbKfockOnsiteFxInputVectors,
    basis: &BasisSet,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
) -> Result<GxtbKfockOnsiteFxSourceVectors> {
    let mut onsite_fx_density_column = Array1::zeros(basis.nao);
    let mut onsite_fx_density_overlap_diagonal = Array1::zeros(basis.nao);
    let mut onsite_fx_product_row_sum = Array1::zeros(basis.nao);
    gxtb_onsite_fx_onecenter_shell_tensor_symv(
        onsite_fx_density_column
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        inputs
            .density_column_source
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        onecenter_shell_tensor,
    )?;
    gxtb_onsite_fx_onecenter_shell_tensor_symv(
        onsite_fx_density_overlap_diagonal
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        inputs
            .density_overlap_diagonal_source
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        onecenter_shell_tensor,
    )?;
    gxtb_onsite_fx_onecenter_shell_tensor_symv(
        onsite_fx_product_row_sum
            .as_slice_mut()
            .expect("owned ndarray vector is contiguous"),
        inputs
            .product_row_sum_source
            .as_slice()
            .expect("owned ndarray vector is contiguous"),
        basis,
        onecenter_shell_tensor,
    )?;
    Ok(GxtbKfockOnsiteFxSourceVectors {
        onsite_fx_density_column,
        onsite_fx_density_overlap_diagonal,
        onsite_fx_product_row_sum,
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
    let onsite_fx_vectors = gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter_all_atoms(
        &onsite_fx_inputs,
        basis,
        onecenter_shell_tensor,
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

/// Build the shell-helper visible arg5 source matrices from density and overlap.
///
/// The ARM64 water call-2 shell callsite snapshots identify the three source
/// matrices passed in visible register `x4`:
/// - cluster 1 (`var_760`): `overlap * density`;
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

    let cluster1_overlap_density = overlap.dot(&density_spin_slice);
    let overlap_density = overlap.dot(&density_spin_slice);
    let cluster2_overlap_density_overlap = overlap_density.dot(&overlap) * 0.5;
    let cluster3_density = density_spin_slice.to_owned();

    validate_gxtb_get_kfock_shell_callsite_source_output(
        "cluster1 var_760",
        cluster1_overlap_density.view(),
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
        cluster1_overlap_density,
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

pub(crate) fn validate_gxtb_get_kfock_density_overlap_spin_slice(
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

use super::source_stage::*;
use super::*;

/// Source fields produced by the recovered late `get_kfock` DSYMM/DGEMM segment.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockDsymmDgemmSourceFields {
    pub source_accumulator_after_line_3220: Array2<Real>,
    pub dense_exchange_product_after_line_3244: Array2<Real>,
}

/// Recover the released same-spin descriptor normalization.
///
/// A one-slice restricted descriptor stores the total closed-shell density and
/// is lowered by `1/2`.  A descriptor with two or more slices already stores
/// same-spin densities and is used with unit scale.
pub fn gxtb_get_kfock_spin_scale(nspin: usize) -> Result<Real> {
    match nspin {
        0 => Err(Error::InvalidInput(
            "g-xTB exchange requires at least one density spin slice".to_string(),
        )),
        1 => Ok(0.5),
        _ => Ok(1.0),
    }
}

/// Replay the released `get_kfock` shell-charge response worker analytically.
///
/// The rendered g-xTB SI pages 79--82 define the onsite-exchange energy and
/// Fock family in Eqs. 155--159. The released x86 worker at `0x1bd2412`
/// evaluates the charge derivative of that family from `cache+0x218` and the
/// rotational same-shell derivative from `cache+0x2f0`. Binary coefficient
/// captures prove the following contractions for one spin density:
///
/// * `A = S P`, `B = S P S`, and `H = B/2`;
/// * an ordered local-shell pair `(t,u)` multiplies `d Lambda[t,u]/d q_r` by
///   `-s/8 sum(A_tu^2)
///    -s/16 (tr(P_tt) tr(B_uu) + tr(B_tt) tr(P_uu))
///    -s/8 tr(A_tt) tr(A_uu)
///    -s/4 sum(P_tu H_tu)`;
/// * a local shell `t` multiplies the rotational derivative by
///   `s/2 sum(A[mu,nu] A[nu,mu]) + s sum(P_tt H_tt)`.
///
/// Here `s` is the descriptor-selected same-spin scale (`0.5` restricted,
/// `1.0` for explicit alpha/beta slices). This function is an isolated replay;
/// normal runtime ownership is selected only after the all-element O6.2 gate.
pub fn gxtb_get_kfock_scalar_response_replay(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    fields: &GxtbGetGonsReleasedCacheFields,
    spin_scale: Real,
) -> Result<Array1<Real>> {
    gxtb_get_kfock_scalar_response_replay_with_blocks(
        basis, density, overlap, fields, spin_scale, None,
    )
}

pub(crate) fn gxtb_get_kfock_scalar_response_replay_with_blocks(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    fields: &GxtbGetGonsReleasedCacheFields,
    spin_scale: Real,
    exact_blocks: Option<&GxtbExactAoBlocks>,
) -> Result<Array1<Real>> {
    let ao_shape = (basis.nao, basis.nao);
    if density.dim() != ao_shape || overlap.dim() != ao_shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB scalar KFOCK response needs density/overlap shape {ao_shape:?}, got {:?} and {:?}",
            density.dim(),
            overlap.dim()
        )));
    }
    if !spin_scale.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB scalar KFOCK response spin scale must be finite, got {spin_scale}"
        )));
    }
    if basis.ish_at.len() != basis.nsh_at.len()
        || basis.ish_at.len() != basis.atomic_numbers.len()
        || basis.nao_sh.len() != basis.nsh
        || basis.iao_sh.len() != basis.nsh
    {
        return Err(Error::InvalidInput(
            "g-xTB scalar KFOCK response needs complete atom/shell/AO maps".to_string(),
        ));
    }
    let derivative_shape = fields.cache_218_charge_derivative.dim();
    let rotational_shape = fields
        .cache_2f0_rotational_same_shell_charge_derivative
        .dim();
    if derivative_shape.0 != derivative_shape.1
        || derivative_shape.2 != basis.nsh
        || rotational_shape != (derivative_shape.0, basis.nsh)
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB scalar KFOCK response cache shapes {:?} and {:?} must be (nlocal,nlocal,{}) and (nlocal,{})",
            derivative_shape, rotational_shape, basis.nsh, basis.nsh
        )));
    }
    for (label, matrix) in [("density", density), ("overlap", overlap)] {
        for ((row, col), &value) in matrix.indexed_iter() {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB scalar KFOCK response {label} ({row},{col}) must be finite, got {value}"
                )));
            }
        }
    }

    let owned_blocks;
    let blocks = match exact_blocks {
        Some(blocks) => blocks,
        None => {
            owned_blocks = GxtbExactAoBlocks::from_joint_support(overlap, density)?;
            &owned_blocks
        }
    };
    let sp = blocks.product(overlap, density)?;
    let sps = blocks.product(sp.view(), overlap)?;
    let half_sps = &sps * 0.5;
    gxtb_get_kfock_scalar_response_from_prepared_products(
        basis,
        density,
        sp.view(),
        half_sps.view(),
        fields,
        spin_scale,
    )
}

/// Contract the released shell-charge response from the `S*P` and
/// `0.5*S*P*S` products already formed by the staged KFOCK AO-cache owner.
///
/// This is the scalar contraction tail of
/// [`gxtb_get_kfock_scalar_response_replay_with_blocks`]. Keeping the products
/// explicit lets the SCF energy evaluation hand both the AO cache and shell
/// response to the next macrocycle without replaying two dense products.
pub(crate) fn gxtb_get_kfock_scalar_response_from_prepared_products(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    sp: ArrayView2<'_, Real>,
    half_sps: ArrayView2<'_, Real>,
    fields: &GxtbGetGonsReleasedCacheFields,
    spin_scale: Real,
) -> Result<Array1<Real>> {
    let ao_shape = (basis.nao, basis.nao);
    if density.dim() != ao_shape || sp.dim() != ao_shape || half_sps.dim() != ao_shape {
        return Err(Error::InvalidInput(format!(
            "prepared scalar KFOCK response needs density/SP/half-SPS shape {ao_shape:?}, got {:?}, {:?}, {:?}",
            density.dim(),
            sp.dim(),
            half_sps.dim()
        )));
    }
    let derivative_shape = fields.cache_218_charge_derivative.dim();
    let rotational_shape = fields
        .cache_2f0_rotational_same_shell_charge_derivative
        .dim();
    if derivative_shape.0 != derivative_shape.1
        || derivative_shape.2 != basis.nsh
        || rotational_shape != (derivative_shape.0, basis.nsh)
    {
        return Err(Error::InvalidInput(format!(
            "prepared scalar KFOCK response cache shapes {:?} and {:?} must be (nlocal,nlocal,{}) and (nlocal,{})",
            derivative_shape, rotational_shape, basis.nsh, basis.nsh
        )));
    }
    let mut response = Array1::<Real>::zeros(basis.nsh);

    for atom in 0..basis.ish_at.len() {
        let shell_start = basis.ish_at[atom];
        let nlocal = basis.nsh_at[atom];
        if nlocal > derivative_shape.0 || shell_start + nlocal > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB scalar KFOCK response atom {atom} shell window {shell_start}..{} exceeds cache/basis extents",
                shell_start + nlocal
            )));
        }

        for local_target in 0..nlocal {
            let target_shell = shell_start + local_target;
            let target_ao_start = basis.iao_sh[target_shell];
            let target_ao_end = target_ao_start + basis.nao_sh[target_shell];
            if target_ao_end > basis.nao {
                return Err(Error::InvalidInput(format!(
                    "g-xTB scalar KFOCK response target shell {target_shell} AO window {target_ao_start}..{target_ao_end} exceeds {}",
                    basis.nao
                )));
            }

            for local_source in 0..nlocal {
                let source_shell = shell_start + local_source;
                let source_ao_start = basis.iao_sh[source_shell];
                let source_ao_end = source_ao_start + basis.nao_sh[source_shell];
                if source_ao_end > basis.nao {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB scalar KFOCK response source shell {source_shell} AO window {source_ao_start}..{source_ao_end} exceeds {}",
                        basis.nao
                    )));
                }

                let mut sp_block_square = 0.0;
                let mut density_half_sps = 0.0;
                for mu in target_ao_start..target_ao_end {
                    for nu in source_ao_start..source_ao_end {
                        sp_block_square += sp[[mu, nu]] * sp[[mu, nu]];
                        density_half_sps += density[[mu, nu]] * half_sps[[mu, nu]];
                    }
                }
                let trace_density_target = (target_ao_start..target_ao_end)
                    .map(|mu| density[[mu, mu]])
                    .sum::<Real>();
                let trace_density_source = (source_ao_start..source_ao_end)
                    .map(|nu| density[[nu, nu]])
                    .sum::<Real>();
                let trace_sp_target = (target_ao_start..target_ao_end)
                    .map(|mu| sp[[mu, mu]])
                    .sum::<Real>();
                let trace_sp_source = (source_ao_start..source_ao_end)
                    .map(|nu| sp[[nu, nu]])
                    .sum::<Real>();
                let trace_sps_target = (target_ao_start..target_ao_end)
                    .map(|mu| 2.0 * half_sps[[mu, mu]])
                    .sum::<Real>();
                let trace_sps_source = (source_ao_start..source_ao_end)
                    .map(|nu| 2.0 * half_sps[[nu, nu]])
                    .sum::<Real>();

                let coefficient = -spin_scale * 0.125 * sp_block_square
                    - spin_scale
                        * 0.0625
                        * (trace_density_target * trace_sps_source
                            + trace_sps_target * trace_density_source)
                    - spin_scale * 0.125 * trace_sp_target * trace_sp_source
                    - spin_scale * 0.25 * density_half_sps;
                for differentiated_shell in shell_start..shell_start + nlocal {
                    response[differentiated_shell] += coefficient
                        * fields.cache_218_charge_derivative
                            [[local_target, local_source, differentiated_shell]];
                }
            }

            let mut sp_same_shell_square = 0.0;
            let mut density_half_sps_same_shell = 0.0;
            for mu in target_ao_start..target_ao_end {
                for nu in target_ao_start..target_ao_end {
                    sp_same_shell_square += sp[[mu, nu]] * sp[[nu, mu]];
                    density_half_sps_same_shell += density[[mu, nu]] * half_sps[[mu, nu]];
                }
            }
            let rotational_coefficient =
                spin_scale * 0.5 * sp_same_shell_square + spin_scale * density_half_sps_same_shell;
            for differentiated_shell in shell_start..shell_start + nlocal {
                response[differentiated_shell] += rotational_coefficient
                    * fields.cache_2f0_rotational_same_shell_charge_derivative
                        [[local_target, differentiated_shell]];
            }
        }
    }

    Ok(response)
}

/// AO-cache states from the recovered post-cluster3 target mutation.
///
/// This is still a non-SCF artifact boundary. It replays the binary-observed
/// line-3283 DAXPY, line-3297 scatter, and final `fcn.0801667b`
/// symmetrization against an explicitly supplied AO target, but it does not
/// recover or activate the upstream late source owners.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockPostCluster3AoCacheMutation {
    pub before_final_symmetrization: Array2<Real>,
    pub final_cache: Array2<Real>,
}

/// Late scale vectors consumed by the post-cluster3 AO-cache update.
///
/// The source-setup callsites produce these as `iStack_580` and `iStack_5e0`
/// before the line-3283 DAXPY/scatter loop. Keeping them in a distinct type
/// prevents relabeling the still-unmapped table-backed onsite-FX vector path as
/// the binary late-scale owner.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockPostCluster3LateScaleVectors {
    pub onsite_fx_density_overlap_diagonal: Array1<Real>,
    pub onsite_fx_product_row_sum: Array1<Real>,
}

/// Build post-cluster3 late scales from reviewed source-setup output vectors.
///
/// The ARM64 callsite capture pins line 1582 as the producer of `iStack_580`
/// and line 2505 as the producer of `iStack_5e0`. This helper makes that binary
/// output bridge explicit without assigning these vectors to the older
/// table-backed onsite-FX source-vector path.
pub fn gxtb_kfock_post3_late_scales(
    onsite_fx_density_overlap_diagonal: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
) -> Result<GxtbKfockPostCluster3LateScaleVectors> {
    if onsite_fx_density_overlap_diagonal.len() != onsite_fx_product_row_sum.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock post-cluster3 late scales need matching AO lengths, got iStack_580={} and iStack_5e0={}",
            onsite_fx_density_overlap_diagonal.len(),
            onsite_fx_product_row_sum.len()
        )));
    }
    for (slot, &value) in onsite_fx_density_overlap_diagonal.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-setup iStack_580 output {slot} must be finite, got {value}"
            )));
        }
    }
    for (slot, &value) in onsite_fx_product_row_sum.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-setup iStack_5e0 output {slot} must be finite, got {value}"
            )));
        }
    }

    Ok(GxtbKfockPostCluster3LateScaleVectors {
        onsite_fx_density_overlap_diagonal: onsite_fx_density_overlap_diagonal.to_owned(),
        onsite_fx_product_row_sum: onsite_fx_product_row_sum.to_owned(),
    })
}

/// Apply x64 `get_kfock` source setup lines 3220 and 3244.
///
/// The reviewed decompile has:
/// - line 3220:
///   `wrap_dsymm(var_4a0h, iStack_920, var_760h, ..., alpha=1, beta=0)`
/// - line 3244:
///   `wrap_dgemm(var_760h, var_4a0h, iStack_980, ..., alpha=1, beta=0)`
///
/// This reducer keeps all descriptors explicit, because `var_4a0h`/`iStack_920`
/// still need final chemistry labels. It only fixes the recovered BLAS-like
/// source-field order in safe Rust, using the same pure Rust wrappers as the
/// smaller primitive tests.
pub fn gxtb_get_kfock_apply_recovered_dsymm_dgemm_segment(
    line_3220_symmetric: ArrayView2<'_, Real>,
    density_overlap_product: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    line_3244_rhs: ArrayView2<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
) -> Result<GxtbKfockDsymmDgemmSourceFields> {
    let source_accumulator_after_line_3220 = gxtb_source_field_dsymm(
        line_3220_symmetric,
        density_overlap_product,
        density_overlap_scratch,
        GxtbSourceFieldSymmSide::Left,
        GxtbSourceFieldTriangle::Upper,
        1.0,
        0.0,
    )?;
    let dense_exchange_product_after_line_3244 = gxtb_source_field_dgemm(
        source_accumulator_after_line_3220.view(),
        line_3244_rhs,
        dense_exchange_product_scratch,
        GxtbSourceFieldTranspose::None,
        GxtbSourceFieldTranspose::None,
        1.0,
        0.0,
    )?;

    Ok(GxtbKfockDsymmDgemmSourceFields {
        source_accumulator_after_line_3220,
        dense_exchange_product_after_line_3244,
    })
}

/// Apply the recovered line-3220/3244 segment with `var_4a0h` as both operands.
///
/// The x64 decompile passes `var_4a0h` to the line-3220 `wrap_dsymm` as the
/// symmetric descriptor and again to the line-3244 `wrap_dgemm` as the RHS
/// descriptor. This wrapper names that shared recovered source without
/// assigning the final BO/onsite-RI chemistry label.
pub fn gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
    symmetric_source_matrix: ArrayView2<'_, Real>,
    density_overlap_product: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
) -> Result<GxtbKfockDsymmDgemmSourceFields> {
    gxtb_get_kfock_apply_recovered_dsymm_dgemm_segment(
        symmetric_source_matrix,
        density_overlap_product,
        density_overlap_scratch,
        symmetric_source_matrix,
        dense_exchange_product_scratch,
    )
}

/// Build the dense-exchange AO-cache loop entry from an explicit product source.
///
/// This is the wired finite counterpart to
/// [`gxtb_get_kfock_recover_dense_exchange_product_source_from_loop_entry`].
/// The source stage still supplies the line-3211 source-add operands, while
/// `dense_exchange_product_source` is the recovered post-cluster3 product source
/// consumed by line 3220.
pub fn gxtb_kfock_dense_loop_entry_stage_product_sym(
    overlap: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    dense_exchange_product_source: ArrayView2<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    if dense_exchange_product_source.dim() != source_stage.density_overlap_product.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock dense-exchange loop-entry product source shape {:?} does not match source-stage product source shape {:?}",
            dense_exchange_product_source.dim(),
            source_stage.density_overlap_product.dim()
        )));
    }

    let mut dense_exchange_workspace_after_source_add =
        source_stage.density_overlap_after_line1468.clone();
    gxtb_get_kfock_apply_symmetric_source_line3211_daxpy_update(
        &mut dense_exchange_workspace_after_source_add,
        overlap,
        source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
    )?;

    let dsymm_dgemm = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap,
        dense_exchange_product_source,
        dense_exchange_workspace_after_source_add.view(),
        dense_exchange_product_scratch,
    )?;
    Ok(dsymm_dgemm.dense_exchange_product_after_line_3244)
}

/// Dense-exchange source-family matrices feeding the recovered general product producer.
///
/// The reviewed finite `get_kfock` source-producer uses three AO source families
/// before the line-3220/3244 `S_sym * X * S` handoff: the density-overlap
/// product `P*S`, the centered overlap-density-overlap product `0.5*S*P*S`,
/// and the density `P`. The binary then applies shell/atom/onsite Hadamard
/// coefficient blocks to these families before the dense handoff consumes the
/// resulting product source.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockGeneralSourceProducerSourceFamily {
    pub density_overlap_product: Array2<Real>,
    pub half_overlap_density_overlap_product: Array2<Real>,
    pub density: Array2<Real>,
}

/// Paper-shaped dense-exchange source-family matrices for `get_kfock`.
///
/// This type keeps the SI source terms visible at the producer boundary:
///
/// - Eq. 153 MFX uses `P*S`, `S*P`, `S*P*S`, and `P`.
/// - Eq. 156/159 OFX uses `Ptilde = 0.5*(P*S + S*P)`.
///
/// The recovered binary line-3220 product-source producer currently consumes
/// the narrower three-plane family `(P*S, 0.5*S*P*S, P)`. The extra `S*P` and
/// `Ptilde` planes are retained here as shape constraints, not as a retune of
/// Eq. 153 or Eq. 155.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockEq153Eq159SourceProducerSourceFamily {
    pub density_overlap_product: Array2<Real>,
    pub overlap_density_product: Array2<Real>,
    pub dual_density: Array2<Real>,
    pub half_overlap_density_overlap_product: Array2<Real>,
    pub density: Array2<Real>,
    pub general: GxtbKfockGeneralSourceProducerSourceFamily,
}

/// Shell-pair coefficients for the recovered dense-exchange source producer.
///
/// For an AO pair `(mu,nu)` whose row and column shells are `(a,b)`, the product
/// source is reconstructed as
///
/// `c_ps[a,b]*(P*S)[mu,nu] + c_sps[a,b]*0.5*(S*P*S)[mu,nu] + c_p[a,b]*P[mu,nu]`.
///
/// This is the source-family fan-in one level above the line-3220 handoff. It
/// is deliberately separated from the handoff inverse, so strict binary parity
/// can distinguish a wrong producer from a wrong `S_sym * X * S` consumer.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockGeneralSourceProducerShellPairCoefficients {
    pub density_overlap_product: Array2<Real>,
    pub half_overlap_density_overlap_product: Array2<Real>,
    pub density: Array2<Real>,
    pub max_abs_fit_residual: Real,
    pub max_abs_fit_residual_row: usize,
    pub max_abs_fit_residual_col: usize,
}

/// Parameter table for the post-cluster3 dense K-Fock product source.
///
/// This table is the finite shell-pair parameter object above the line-3220
/// `S_sym * X * S` handoff.  Its three planes multiply the recovered source
/// families `(P*S, 0.5*S*P*S, P)` before the dense product source is handed to
/// the DSYMM/DGEMM consumer.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbParameterTable {
    pub density_overlap_product: Array2<Real>,
    pub half_overlap_density_overlap_product: Array2<Real>,
    pub density: Array2<Real>,
    pub max_abs_fit_residual: Real,
    pub max_abs_fit_residual_row: usize,
    pub max_abs_fit_residual_col: usize,
}

impl GxtbParameterTable {
    /// Return the shape of the shell-pair parameter planes.
    pub fn dim(&self) -> (usize, usize) {
        self.density_overlap_product.dim()
    }

    /// Convert the table to the legacy coefficient object used by older tests.
    pub fn to_shell_pair_coefficients(
        &self,
    ) -> GxtbKfockGeneralSourceProducerShellPairCoefficients {
        GxtbKfockGeneralSourceProducerShellPairCoefficients {
            density_overlap_product: self.density_overlap_product.clone(),
            half_overlap_density_overlap_product: self.half_overlap_density_overlap_product.clone(),
            density: self.density.clone(),
            max_abs_fit_residual: self.max_abs_fit_residual,
            max_abs_fit_residual_row: self.max_abs_fit_residual_row,
            max_abs_fit_residual_col: self.max_abs_fit_residual_col,
        }
    }
}

impl From<GxtbKfockGeneralSourceProducerShellPairCoefficients> for GxtbParameterTable {
    fn from(coefficients: GxtbKfockGeneralSourceProducerShellPairCoefficients) -> Self {
        Self {
            density_overlap_product: coefficients.density_overlap_product,
            half_overlap_density_overlap_product: coefficients.half_overlap_density_overlap_product,
            density: coefficients.density,
            max_abs_fit_residual: coefficients.max_abs_fit_residual,
            max_abs_fit_residual_row: coefficients.max_abs_fit_residual_row,
            max_abs_fit_residual_col: coefficients.max_abs_fit_residual_col,
        }
    }
}

pub(crate) fn gxtb_kfock_validate_global_source_producer_inputs(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<()> {
    if structure.natoms != basis.nsh_at.len() || structure.elements.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB global upstream source-producer needs matching structure/basis atom counts, got natoms={} elements={} basis-atoms={}",
            structure.natoms,
            structure.elements.len(),
            basis.nsh_at.len()
        )));
    }
    for atom in 0..structure.natoms {
        let z = structure.elements[atom].atomic_number() as usize;
        if z == 0 || z > gxtb_xtb_param_data::MAX_ELEM {
            return Err(Error::InvalidInput(format!(
                "g-xTB source-producer atom {atom} has atomic number {z} outside the released table extent 1..={}",
                gxtb_xtb_param_data::MAX_ELEM
            )));
        }
        let expected_shells = gxtb_xtb_param_data::NSHELL[z - 1];
        if basis.nsh_at[atom] != expected_shells {
            return Err(Error::InvalidInput(format!(
                "g-xTB source-producer atom {atom} (Z={z}) needs {expected_shells} released q-vSZP shells, got {}",
                basis.nsh_at[atom]
            )));
        }
    }
    Ok(())
}

/// Materialize the default all-element upstream source-producer table.
///
/// SI Eq. 153 owns the dense product source as `gamma^MFX o P`. The released
/// element and shell tables build `gamma^MFX` for every supported atomic number
/// `Z=1..103`; lowering its shell-constant AO blocks selects the density plane
/// of the three-plane source table. Historical water-fitted element/shell rules
/// remain available only through the explicit-rule diagnostic API above.
pub fn gxtb_kfock_default_parameter_table(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<GxtbParameterTable> {
    gxtb_kfock_validate_global_source_producer_inputs(structure, basis)?;
    let reference_distances = gxtb_mfx_reference_distances_from_tables(structure)?;
    let gamma = gxtb_mfx_ao_gamma_from_tables(
        structure,
        basis,
        reference_distances.view(),
        GxtbMfxKernelParameters::gxtb_2025_defaults(),
    )?;
    gxtb_kfock_parameter_table_from_ao_gamma(basis, gamma.view())
}

/// Build the three AO source-family matrices used by the recovered producer.
pub fn gxtb_kfock_general_source_producer_source_family(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
) -> Result<GxtbKfockGeneralSourceProducerSourceFamily> {
    let paper_source_family =
        gxtb_kfock_eq153_eq159_source_producer_source_family(basis, density, overlap)?;
    Ok(paper_source_family.general)
}

/// Build the paper-shaped AO source-family matrices constraining `get_kfock`.
pub fn gxtb_kfock_eq153_eq159_source_producer_source_family(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
) -> Result<GxtbKfockEq153Eq159SourceProducerSourceFamily> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB get_kfock Eq. 153/159 source-producer source-family",
        density,
        overlap,
    )?;
    let density_overlap_product = density.dot(&overlap);
    let overlap_density_product = overlap.dot(&density);
    let dual_density = (&density_overlap_product + &overlap_density_product) * 0.5;
    let half_overlap_density_overlap_product = overlap_density_product.dot(&overlap) * 0.5;
    let density = density.to_owned();
    let general = GxtbKfockGeneralSourceProducerSourceFamily {
        density_overlap_product: density_overlap_product.clone(),
        half_overlap_density_overlap_product: half_overlap_density_overlap_product.clone(),
        density: density.clone(),
    };
    Ok(GxtbKfockEq153Eq159SourceProducerSourceFamily {
        density_overlap_product,
        overlap_density_product,
        dual_density,
        half_overlap_density_overlap_product,
        density,
        general,
    })
}

/// Build a source-producer table whose product source is `gamma ◦ P`.
///
/// This recovers the generic SI Eq. 153 lambda-kappa source-producer path in
/// the same three-plane table format as the binary line-3220 producer.  The
/// AO-expanded `gamma` matrix must be constant over every AO shell block; that
/// is the layout produced by `gxtb_mfx_ao_gamma_from_tables` and by the new PBC
/// image-summed gamma helper.
pub fn gxtb_kfock_parameter_table_from_ao_gamma(
    basis: &BasisSet,
    gamma: ArrayView2<'_, Real>,
) -> Result<GxtbParameterTable> {
    if gamma.dim() != (basis.nao, basis.nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB lambda-kappa source-producer gamma shape {:?} does not match AO shape ({}, {})",
            gamma.dim(),
            basis.nao,
            basis.nao
        )));
    }

    let density_overlap_product = Array2::<Real>::zeros((basis.nsh, basis.nsh));
    let half_overlap_density_overlap_product = Array2::<Real>::zeros((basis.nsh, basis.nsh));
    let mut density = Array2::<Real>::zeros((basis.nsh, basis.nsh));

    for row_shell in 0..basis.nsh {
        let row_start = basis.iao_sh[row_shell];
        let row_end = row_start + basis.nao_sh[row_shell];
        for col_shell in 0..basis.nsh {
            let col_start = basis.iao_sh[col_shell];
            let col_end = col_start + basis.nao_sh[col_shell];
            let shell_value = gamma[[row_start, col_start]];
            if !shell_value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB lambda-kappa source-producer gamma shell ({row_shell},{col_shell}) is not finite: {shell_value}"
                )));
            }
            for mu in row_start..row_end {
                for nu in col_start..col_end {
                    let value = gamma[[mu, nu]];
                    if !value.is_finite() {
                        return Err(Error::InvalidInput(format!(
                            "g-xTB lambda-kappa source-producer gamma AO ({mu},{nu}) is not finite: {value}"
                        )));
                    }
                    if (value - shell_value).abs() > 1.0e-12 {
                        return Err(Error::InvalidInput(format!(
                            "g-xTB lambda-kappa source-producer gamma AO block ({row_shell},{col_shell}) is not shell-constant: gamma({mu},{nu})={value:.16e}, shell value={shell_value:.16e}"
                        )));
                    }
                }
            }
            density[[row_shell, col_shell]] = shell_value;
        }
    }

    Ok(GxtbParameterTable {
        density_overlap_product,
        half_overlap_density_overlap_product,
        density,
        max_abs_fit_residual: 0.0,
        max_abs_fit_residual_row: 0,
        max_abs_fit_residual_col: 0,
    })
}

/// Apply a recovered source-producer parameter table to produce line-3220 `X`.
pub fn gxtb_kfock_product_source_from_parameter_table(
    basis: &BasisSet,
    source_family: &GxtbKfockGeneralSourceProducerSourceFamily,
    parameter_table: &GxtbParameterTable,
) -> Result<Array2<Real>> {
    let coefficients = parameter_table.to_shell_pair_coefficients();
    gxtb_kfock_general_source_producer_product_source(basis, source_family, &coefficients)
}

/// Apply recovered shell-pair source-family coefficients to produce line-3220 `X`.
pub fn gxtb_kfock_general_source_producer_product_source(
    basis: &BasisSet,
    source_family: &GxtbKfockGeneralSourceProducerSourceFamily,
    coefficients: &GxtbKfockGeneralSourceProducerShellPairCoefficients,
) -> Result<Array2<Real>> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB get_kfock general source-producer product source",
        source_family.density_overlap_product.view(),
        source_family.half_overlap_density_overlap_product.view(),
    )?;
    if source_family.density.dim() != source_family.density_overlap_product.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB general source-producer density shape {:?} must match PS shape {:?}",
            source_family.density.dim(),
            source_family.density_overlap_product.dim()
        )));
    }
    let expected = (basis.nsh, basis.nsh);
    if coefficients.density_overlap_product.dim() != expected
        || coefficients.half_overlap_density_overlap_product.dim() != expected
        || coefficients.density.dim() != expected
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB general source-producer coefficient shapes must be {:?}, got PS={:?}, half-SPS={:?}, P={:?}",
            expected,
            coefficients.density_overlap_product.dim(),
            coefficients.half_overlap_density_overlap_product.dim(),
            coefficients.density.dim()
        )));
    }

    let mut product_source = Array2::<Real>::zeros(source_family.density_overlap_product.dim());
    for col_shell in 0..basis.nsh {
        let col_start = basis.iao_sh[col_shell];
        let col_end = col_start + basis.nao_sh[col_shell];
        for row_shell in 0..basis.nsh {
            let row_start = basis.iao_sh[row_shell];
            let row_end = row_start + basis.nao_sh[row_shell];
            let c_ps = coefficients.density_overlap_product[[row_shell, col_shell]];
            let c_sps = coefficients.half_overlap_density_overlap_product[[row_shell, col_shell]];
            let c_p = coefficients.density[[row_shell, col_shell]];
            for coeff in [c_ps, c_sps, c_p] {
                if !coeff.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB general source-producer coefficient ({row_shell},{col_shell}) must be finite, got {coeff}"
                    )));
                }
            }
            for mu in row_start..row_end {
                for nu in col_start..col_end {
                    product_source[[mu, nu]] = c_ps
                        * source_family.density_overlap_product[[mu, nu]]
                        + c_sps * source_family.half_overlap_density_overlap_product[[mu, nu]]
                        + c_p * source_family.density[[mu, nu]];
                }
            }
        }
    }

    Ok(product_source)
}

/// Replay the recovered post-cluster3 AO-cache update and final symmetrization.
///
/// The ARM64 water call-2 snapshots show the line-3283 DAXPY target and the
/// line-3297 scalar scatter target are the final AO-cache descriptor family.
/// This helper names that mutation boundary directly: `ao_cache_entry` is
/// updated by the row-slice `0.5 * iStack_580[row] * var_4a0` DAXPY, then by the
/// explicit-index `0.25 * iStack_5e0` scatter, and finally by the recovered
/// symmetric `fcn.0801667b` worker. The caller must still provide the decoded
/// late scales and scatter indices.
pub fn gxtb_kfock_post3_cache_update_sym(
    ao_cache_entry: ArrayView2<'_, Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
    final_worker_scale: Real,
) -> Result<GxtbKfockPostCluster3AoCacheMutation> {
    let mut before_final_symmetrization = ao_cache_entry.to_owned();
    gxtb_get_kfock_apply_post_cluster3_ao_cache_row_daxpy_update(
        &mut before_final_symmetrization,
        symmetric_source_matrix,
        onsite_fx_density_overlap_diagonal_scales,
        0.5,
    )?;

    {
        let target_len = before_final_symmetrization.len();
        let target_slice = before_final_symmetrization
            .as_slice_memory_order_mut()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB post-cluster3 AO-cache target must be contiguous in memory order"
                        .to_string(),
                )
            })?;
        let scatter_target =
            ArrayViewMut1::from_shape((target_len,), target_slice).map_err(|err| {
                Error::InvalidInput(format!(
                    "g-xTB post-cluster3 AO-cache scatter target view failed: {err}"
                ))
            })?;
        gxtb_get_kfock_apply_recovered_quarter_scatter_add(
            scatter_target,
            onsite_fx_product_row_sum,
            scatter_target_indices,
        )?;
    }

    let mut final_cache = before_final_symmetrization.clone();
    apply_post_cluster_symmetric_update(final_cache.view_mut(), final_worker_scale)?;

    Ok(GxtbKfockPostCluster3AoCacheMutation {
        before_final_symmetrization,
        final_cache,
    })
}

/// Replay the post-cluster3 AO-cache update from recovered late scale vectors.
///
/// This is the same binary-observed mutation as
/// [`gxtb_kfock_post3_cache_update_sym`],
/// but the scale inputs are grouped under the source-setup names that the
/// ARM64 callsite capture pins to line 1582 (`iStack_580`) and line 2505
/// (`iStack_5e0`).
pub fn gxtb_kfock_post3_cache_update_from_late_scales_sym(
    ao_cache_entry: ArrayView2<'_, Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    late_scales: &GxtbKfockPostCluster3LateScaleVectors,
    scatter_target_indices: &[usize],
    final_worker_scale: Real,
) -> Result<GxtbKfockPostCluster3AoCacheMutation> {
    gxtb_kfock_post3_cache_update_sym(
        ao_cache_entry,
        symmetric_source_matrix,
        late_scales.onsite_fx_density_overlap_diagonal.view(),
        late_scales.onsite_fx_product_row_sum.view(),
        scatter_target_indices,
        final_worker_scale,
    )
}

/// Replay post-cluster3 AO-cache mutation from a recovered source stage.
///
/// This composes the SI Sec. 1.15/1.16 source setup boundary with the binary
/// post-cluster3 mutation without reintroducing raw stack labels at the call
/// site. The stage owns the late source-setup vectors; this helper lowers them
/// through the same typed late-scale bridge used by direct fixture captures.
pub fn gxtb_kfock_post3_cache_update_from_stage_sym(
    ao_cache_entry: ArrayView2<'_, Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    scatter_target_indices: &[usize],
    final_worker_scale: Real,
) -> Result<GxtbKfockPostCluster3AoCacheMutation> {
    let late_scales = gxtb_kfock_post3_late_scales(
        source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
    )?;
    gxtb_kfock_post3_cache_update_from_late_scales_sym(
        ao_cache_entry,
        symmetric_source_matrix,
        &late_scales,
        scatter_target_indices,
        final_worker_scale,
    )
}

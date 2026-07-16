/// Source fields produced by the recovered late `get_kfock` DSYMM/DGEMM segment.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockDsymmDgemmSourceFields {
    pub source_accumulator_after_line_3220: Array2<Real>,
    pub dense_exchange_product_after_line_3244: Array2<Real>,
}

/// Source fields produced by the observed x86-64 post-cluster3 DSYMM/DGEMM update.
///
/// The all-element binary fixture sweep showed that the `.V` helper path uses
/// an accumulated BLAS update, not the earlier diagnostic zero-overwrite
/// approximation:
///
/// `T_after = T_before + 0.5 * K * X`
///
/// followed by
///
/// `L_after = L_before + T_after * K`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockObservedPostCluster3DsymmDgemmUpdate {
    pub source_accumulator_after_dsymm: Array2<Real>,
    pub loop_entry_after_dgemm: Array2<Real>,
}

/// Apply the observed x86-64 post-cluster3 dense handoff update.
///
/// This covers the concrete `.V` callsites at `0x1bcaf00`, `0x1bcafaf`,
/// and `0x1bcafb7`.  It intentionally keeps the binary update-state operands
/// explicit: callers must provide both the DSYMM scratch state before the
/// update and the DGEMM destination state before the update.
pub fn gxtb_get_kfock_apply_observed_post_cluster3_dsymm_dgemm_update(
    exchange_kernel: ArrayView2<'_, Real>,
    product_source: ArrayView2<'_, Real>,
    source_accumulator_before_dsymm: ArrayView2<'_, Real>,
    loop_entry_before_dgemm: ArrayView2<'_, Real>,
) -> Result<GxtbKfockObservedPostCluster3DsymmDgemmUpdate> {
    let shape = exchange_kernel.dim();
    if product_source.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB observed post-cluster3 DSYMM/DGEMM update needs product-source shape {:?} to match exchange-kernel shape {:?}",
            product_source.dim(),
            shape
        )));
    }
    if source_accumulator_before_dsymm.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB observed post-cluster3 DSYMM/DGEMM update needs source-accumulator shape {:?} to match exchange-kernel shape {:?}",
            source_accumulator_before_dsymm.dim(),
            shape
        )));
    }
    if loop_entry_before_dgemm.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB observed post-cluster3 DSYMM/DGEMM update needs loop-entry shape {:?} to match exchange-kernel shape {:?}",
            loop_entry_before_dgemm.dim(),
            shape
        )));
    }
    if exchange_kernel.nrows() != exchange_kernel.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB observed post-cluster3 DSYMM/DGEMM update needs a square exchange kernel, got {:?}",
            exchange_kernel.dim()
        )));
    }

    let source_accumulator_after_dsymm = gxtb_source_field_dsymm(
        exchange_kernel,
        product_source,
        source_accumulator_before_dsymm,
        GxtbSourceFieldSymmSide::Left,
        GxtbSourceFieldTriangle::Upper,
        0.5,
        1.0,
    )?;
    let loop_entry_after_dgemm = gxtb_source_field_dgemm(
        source_accumulator_after_dsymm.view(),
        exchange_kernel,
        loop_entry_before_dgemm,
        GxtbSourceFieldTranspose::None,
        GxtbSourceFieldTranspose::None,
        1.0,
        1.0,
    )?;

    Ok(GxtbKfockObservedPostCluster3DsymmDgemmUpdate {
        source_accumulator_after_dsymm,
        loop_entry_after_dgemm,
    })
}

/// Complete released-binary handoff after the third onsite-RI helper.
///
/// The released active x86-64 path executes this exact matrix chain after the
/// third `onsite_ri_hadamard_add` call:
///
/// `C0 = Cbase + 1/4 * S * diag(u)`
///
/// `C1 = C0 + 1/2 * S * B`
///
/// `D1 = Dbase + C1 * S`
///
/// `D3 = D1 + 1/2 * S * diag(w) + 1/4 * diag(v)`
///
/// `F = -(s_spin/4) * (D3 + D3^T)`.
///
/// The released descriptor branch selects `s_spin = 1/2` for one stored
/// density slice and `s_spin = 1` for two or more same-spin slices.  The
/// scalar is not consumed by any upstream helper or BLAS stage: it is passed
/// only to the final AO and shell-response workers.
///
/// Here `B` is the complete cluster-3 Hadamard target *after* its onsite-RI
/// update.  This boundary does not relabel any shell or atom/BO contribution:
/// those earlier helper branches remain upstream state already present in `B`.
/// The explicit inputs therefore recover the post-third storage algorithm
/// without expanding OFX ownership.
#[derive(Debug, Clone, Copy)]
pub struct GxtbKfockPostThirdOnsiteRiSequenceInput<'a> {
    pub overlap: ArrayView2<'a, Real>,
    pub cluster3_target_after_onsite_ri: ArrayView2<'a, Real>,
    pub pre_dsymm_accumulator_base: ArrayView2<'a, Real>,
    pub ao_cache_entry_before_dgemm: ArrayView2<'a, Real>,
    pub source_setup_density_column: ArrayView1<'a, Real>,
    pub late_density_overlap_diagonal: ArrayView1<'a, Real>,
    pub late_product_row_sum: ArrayView1<'a, Real>,
    pub final_worker_scale: Real,
}

/// Term-local states of the recovered post-third-onsite-RI handoff.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockPostThirdOnsiteRiSequence {
    pub cluster3_target_after_onsite_ri: Array2<Real>,
    pub pre_dsymm_accumulator_after_daxpy: Array2<Real>,
    pub post_dsymm_accumulator: Array2<Real>,
    pub ao_cache_after_dgemm: Array2<Real>,
    pub ao_cache_after_late_daxpy: Array2<Real>,
    pub ao_cache_before_final_worker: Array2<Real>,
    pub ao_fock_after_final_worker: Array2<Real>,
}

/// Isolated propagation of the third onsite-RI helper through the recovered
/// DSYMM/DGEMM/final-worker path.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockThirdOnsiteRiPropagation {
    /// `Delta B_RI,3 = -2 * (T_RI o P)`.
    pub cluster3_target_delta: Array2<Real>,
    /// `-(s_spin/8) * [S DeltaB S + (S DeltaB S)^T]`.
    pub ao_fock_delta: Array2<Real>,
}

/// Scalar family derived from the released `get_kfock_.A` spin branch.
///
/// The descriptor extent is read at `0x1bcefa8`; the selected scalar is stored
/// at `[rbp-0x828]`.  Static x86-64 data-flow has exactly two consumers:
///
/// * the shell-response worker at `0x1bd2412`, which receives `s_spin` and
///   forms both `s_spin` and `s_spin/4` coefficients;
/// * the AO final worker at `0x1bd1db9`, which forms `s_spin/4`,
///   `-s_spin/2`, and `-s_spin/4`.
///
/// No shell/atom/BO, onsite-RI, onsite-FX, DSYMM, or DGEMM helper consumes the
/// scalar before those two finalizers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockSpinScalePlacement {
    pub nspin: usize,
    pub spin_scale: Real,
    pub shell_worker_direct_scale: Real,
    pub shell_worker_quarter_scale: Real,
    pub ao_worker_positive_quarter_scale: Real,
    pub ao_worker_negative_half_scale: Real,
    pub ao_worker_negative_quarter_scale: Real,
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

/// Return every coefficient derived from the released `get_kfock_.A`
/// descriptor-selected spin scalar.
pub fn gxtb_get_kfock_spin_scale_placement(nspin: usize) -> Result<GxtbKfockSpinScalePlacement> {
    let spin_scale = gxtb_get_kfock_spin_scale(nspin)?;
    Ok(GxtbKfockSpinScalePlacement {
        nspin,
        spin_scale,
        shell_worker_direct_scale: spin_scale,
        shell_worker_quarter_scale: 0.25 * spin_scale,
        ao_worker_positive_quarter_scale: 0.25 * spin_scale,
        ao_worker_negative_half_scale: -0.5 * spin_scale,
        ao_worker_negative_quarter_scale: -0.25 * spin_scale,
    })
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

fn gxtb_get_kfock_scalar_response_replay_with_blocks(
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
fn gxtb_get_kfock_scalar_response_from_prepared_products(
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

fn validate_post_third_onsite_ri_sequence_input(
    input: GxtbKfockPostThirdOnsiteRiSequenceInput<'_>,
) -> Result<usize> {
    let shape = input.overlap.dim();
    if input.overlap.nrows() != input.overlap.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB post-third-onsite-RI handoff needs square overlap, got {shape:?}"
        )));
    }
    for (label, matrix) in [
        (
            "cluster-3 target after onsite-RI",
            input.cluster3_target_after_onsite_ri,
        ),
        (
            "pre-DSYMM accumulator base",
            input.pre_dsymm_accumulator_base,
        ),
        (
            "AO-cache entry before DGEMM",
            input.ao_cache_entry_before_dgemm,
        ),
    ] {
        if matrix.dim() != shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB post-third-onsite-RI {label} shape {:?} must match overlap shape {shape:?}",
                matrix.dim()
            )));
        }
        for ((row, col), &value) in matrix.indexed_iter() {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB post-third-onsite-RI {label} ({row},{col}) must be finite, got {value}"
                )));
            }
        }
    }
    for ((row, col), &value) in input.overlap.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB post-third-onsite-RI overlap ({row},{col}) must be finite, got {value}"
            )));
        }
    }

    let nao = shape.0;
    for (label, vector) in [
        (
            "source-setup density-column vector iStack_520",
            input.source_setup_density_column,
        ),
        (
            "late density-overlap-diagonal vector iStack_580",
            input.late_density_overlap_diagonal,
        ),
        (
            "late product-row-sum vector iStack_5e0",
            input.late_product_row_sum,
        ),
    ] {
        if vector.len() != nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB post-third-onsite-RI {label} length {} must match AO extent {nao}",
                vector.len()
            )));
        }
        for (slot, &value) in vector.iter().enumerate() {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB post-third-onsite-RI {label} slot {slot} must be finite, got {value}"
                )));
            }
        }
    }
    if !input.final_worker_scale.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB post-third-onsite-RI final worker scale must be finite, got {}",
            input.final_worker_scale
        )));
    }
    Ok(nao)
}

/// Replay the complete released-x64 post-third-onsite-RI matrix sequence.
///
/// The implementation composes the already recovered DAXPY and accumulated
/// DSYMM/DGEMM primitives, then performs the descriptor-resolved diagonal
/// scatter and final symmetric worker.  The released finite branch supplies
/// `final_worker_scale = 0.5`, giving `-1/8 * (D3 + D3^T)`.
pub fn gxtb_get_kfock_replay_post_third_onsite_ri_sequence(
    input: GxtbKfockPostThirdOnsiteRiSequenceInput<'_>,
) -> Result<GxtbKfockPostThirdOnsiteRiSequence> {
    let nao = validate_post_third_onsite_ri_sequence_input(input)?;

    let mut pre_dsymm_accumulator_after_daxpy = input.pre_dsymm_accumulator_base.to_owned();
    gxtb_get_kfock_apply_symmetric_source_line3211_daxpy_update(
        &mut pre_dsymm_accumulator_after_daxpy,
        input.overlap,
        input.source_setup_density_column,
    )?;

    let dense_update = gxtb_get_kfock_apply_observed_post_cluster3_dsymm_dgemm_update(
        input.overlap,
        input.cluster3_target_after_onsite_ri,
        pre_dsymm_accumulator_after_daxpy.view(),
        input.ao_cache_entry_before_dgemm,
    )?;

    let mut ao_cache_after_late_daxpy = dense_update.loop_entry_after_dgemm.clone();
    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_update(
        &mut ao_cache_after_late_daxpy,
        input.overlap,
        input.late_density_overlap_diagonal,
    )?;

    let mut ao_cache_before_final_worker = ao_cache_after_late_daxpy.clone();
    for ao in 0..nao {
        ao_cache_before_final_worker[[ao, ao]] +=
            GXTB_KFOCK_LINE_3283_SCATTER_PREFACTOR * input.late_product_row_sum[ao];
    }

    let mut ao_fock_after_final_worker = Array2::<Real>::zeros((nao, nao));
    let pair_prefactor = -0.25 * input.final_worker_scale;
    for mu in 0..nao {
        for nu in 0..nao {
            ao_fock_after_final_worker[[mu, nu]] = pair_prefactor
                * (ao_cache_before_final_worker[[mu, nu]] + ao_cache_before_final_worker[[nu, mu]]);
        }
    }

    Ok(GxtbKfockPostThirdOnsiteRiSequence {
        cluster3_target_after_onsite_ri: input.cluster3_target_after_onsite_ri.to_owned(),
        pre_dsymm_accumulator_after_daxpy,
        post_dsymm_accumulator: dense_update.source_accumulator_after_dsymm,
        ao_cache_after_dgemm: dense_update.loop_entry_after_dgemm,
        ao_cache_after_late_daxpy,
        ao_cache_before_final_worker,
        ao_fock_after_final_worker,
    })
}

/// Propagate an already isolated cluster-3 helper delta through the recovered
/// DSYMM/DGEMM and final symmetric worker with an explicit released spin
/// scalar.
///
/// Terms independent of the cluster-3 target cancel.  The DSYMM/DGEMM handoff
/// gives `Delta D = (1/2) S DeltaB S`, while the final worker gives
/// `Delta F = -(s_spin/4) (Delta D + Delta D^T)`.  Consequently,
///
/// `Delta F = -(s_spin/8) * [S DeltaB S + (S DeltaB S)^T]`.
pub fn gxtb_get_kfock_propagate_cluster3_target_delta_with_spin_scale(
    overlap: ArrayView2<'_, Real>,
    cluster3_target_delta: ArrayView2<'_, Real>,
    spin_scale: Real,
) -> Result<Array2<Real>> {
    let shape = overlap.dim();
    if overlap.nrows() != overlap.ncols() || cluster3_target_delta.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB cluster-3 target-delta propagation needs matching square matrices, got overlap {shape:?} and delta {:?}",
            cluster3_target_delta.dim()
        )));
    }
    if !spin_scale.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB cluster-3 target-delta propagation needs a finite spin scale, got {spin_scale}"
        )));
    }

    let transformed = overlap.dot(&cluster3_target_delta).dot(&overlap);
    let pair_prefactor = -0.125 * spin_scale;
    let mut ao_fock_delta = Array2::<Real>::zeros(shape);
    for mu in 0..shape.0 {
        for nu in 0..shape.1 {
            ao_fock_delta[[mu, nu]] =
                pair_prefactor * (transformed[[mu, nu]] + transformed[[nu, mu]]);
        }
    }
    Ok(ao_fock_delta)
}

/// Restricted one-slice compatibility wrapper.
///
/// The released one-slice descriptor selects `s_spin = 1/2`, yielding
/// `Delta F = -1/16 * [S DeltaB S + (S DeltaB S)^T]`.
pub fn gxtb_get_kfock_propagate_cluster3_target_delta(
    overlap: ArrayView2<'_, Real>,
    cluster3_target_delta: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    gxtb_get_kfock_propagate_cluster3_target_delta_with_spin_scale(
        overlap,
        cluster3_target_delta,
        gxtb_get_kfock_spin_scale(1)?,
    )
}

/// Expand the released rank-2 `cache+0x290` response over same-shell AO blocks
/// and propagate that third onsite-RI delta through the recovered dense handoff
/// with an explicit final-worker spin scalar.
///
/// This API deliberately accepts no shell-Hadamard scale and no atom/BO scale.
/// Its ownership is limited to the third onsite-RI helper.
pub fn gxtb_get_kfock_third_onsite_ri_propagation_from_cache290_with_spin_scale(
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    cache_290: ArrayView2<'_, Real>,
    spin_scale: Real,
) -> Result<GxtbKfockThirdOnsiteRiPropagation> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB third onsite-RI cache+0x290 propagation",
        overlap,
        density,
    )?;

    let shell_scales = gxtb_get_gons_cache290_shell_scales(basis, cache_290)?;
    let shell_scale_slice = shell_scales.as_slice().ok_or_else(|| {
        Error::InvalidInput("g-xTB cache+0x290 global shell scale is not contiguous".to_string())
    })?;

    let mut cluster3_target_delta = Array2::<Real>::zeros((basis.nao, basis.nao));
    gxtb_onsite_ri_hadamard_add(
        &mut cluster3_target_delta,
        density,
        basis,
        shell_scale_slice,
        -2.0,
    )?;
    let ao_fock_delta = gxtb_get_kfock_propagate_cluster3_target_delta_with_spin_scale(
        overlap,
        cluster3_target_delta.view(),
        spin_scale,
    )?;

    Ok(GxtbKfockThirdOnsiteRiPropagation {
        cluster3_target_delta,
        ao_fock_delta,
    })
}

/// Descriptor-aware third onsite-RI propagation.
///
/// This is the binary-faithful diagnostic entry point: `nspin = 1` selects the
/// restricted `1/2` finalizer, while `nspin >= 2` selects the unit finalizer.
pub fn gxtb_get_kfock_third_onsite_ri_propagation_from_cache290_for_nspin(
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    cache_290: ArrayView2<'_, Real>,
    nspin: usize,
) -> Result<GxtbKfockThirdOnsiteRiPropagation> {
    gxtb_get_kfock_third_onsite_ri_propagation_from_cache290_with_spin_scale(
        basis,
        overlap,
        density,
        cache_290,
        gxtb_get_kfock_spin_scale(nspin)?,
    )
}

/// Restricted one-slice compatibility wrapper.
pub fn gxtb_get_kfock_third_onsite_ri_propagation_from_cache290(
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    cache_290: ArrayView2<'_, Real>,
) -> Result<GxtbKfockThirdOnsiteRiPropagation> {
    gxtb_get_kfock_third_onsite_ri_propagation_from_cache290_for_nspin(
        basis, overlap, density, cache_290, 1,
    )
}

/// Construct `cache+0x290` from the released `get_gons` producer and propagate
/// the resulting third onsite-RI contribution for a specific descriptor spin
/// extent.
///
/// The shell charges enter only through the exact symmetric target/source
/// charge scaling of `get_gons`; shell and atom/BO KFOCK branches remain
/// outside this function.
pub fn gxtb_get_kfock_third_onsite_ri_propagation_from_shell_charges_for_nspin(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    shell_charges: ArrayView1<'_, Real>,
    nspin: usize,
) -> Result<GxtbKfockThirdOnsiteRiPropagation> {
    let cache_fields =
        gxtb_get_gons_released_cache_fields_from_shell_charges(structure, basis, shell_charges)?;
    gxtb_get_kfock_third_onsite_ri_propagation_from_cache290_for_nspin(
        basis,
        overlap,
        density,
        cache_fields.cache_290_rotational_same_shell_scale.view(),
        nspin,
    )
}

/// Restricted one-slice compatibility wrapper.
pub fn gxtb_get_kfock_third_onsite_ri_propagation_from_shell_charges(
    structure: &Structure,
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<GxtbKfockThirdOnsiteRiPropagation> {
    gxtb_get_kfock_third_onsite_ri_propagation_from_shell_charges_for_nspin(
        structure,
        basis,
        overlap,
        density,
        shell_charges,
        1,
    )
}

/// Source fields produced by the recovered post-cluster3 `var_4a0h` sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockPostCluster3SymmetricSourceFields {
    pub source_accumulator_after_line_3211: Array2<Real>,
    pub source_accumulator_after_line_3220: Array2<Real>,
    pub dense_exchange_product_after_line_3244: Array2<Real>,
    pub half_daxpy_workspace_after_line_3283: Array2<Real>,
    pub scatter_target_after_line_3297: Array1<Real>,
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

/// Reviewed x64 target arithmetic for the post-cluster3 AO-cache update.
///
/// The dense MFX/OFX equations stop at the SI Eq. 153/159 Fock boundary.  The
/// following binary block mutates the AO-cache descriptor owned by `iStack_d0`
/// before the final `fcn.0801667b` symmetrization.  This contract records the
/// line-3283 DAXPY and line-3297 scatter descriptor arithmetic without claiming
/// that the upstream loop-entry AO cache producer is fully recovered.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockPostCluster3AoCacheUpdateContract {
    pub daxpy_line: usize,
    pub scatter_line: usize,
    pub target_owner_descriptor: GxtbKfockRecoveredDescriptor,
    pub daxpy_target_descriptor: GxtbKfockRecoveredDescriptor,
    pub daxpy_source_descriptor: GxtbKfockRecoveredDescriptor,
    pub source_matrix_descriptor: GxtbKfockRecoveredDescriptor,
    pub loop_extent_descriptor: GxtbKfockRecoveredDescriptor,
    pub daxpy_scale_descriptor: GxtbKfockRecoveredDescriptor,
    pub scatter_scale_descriptor: GxtbKfockRecoveredDescriptor,
    pub target_base_field_offset: usize,
    pub element_length_field_offset: usize,
    pub column_stride_field_offset: usize,
    pub column_lower_bound_field_offset: usize,
    pub fixed_stride_field_offset: usize,
    pub fixed_lower_bound_field_offset: usize,
    pub daxpy_literal_hex: &'static str,
    pub scatter_literal_hex: &'static str,
    pub daxpy_prefactor: Real,
    pub scatter_prefactor: Real,
    pub target_pointer_expression: &'static str,
    pub si_context: &'static str,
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

/// Output from replaying the recovered finite `get_kfock` three-cluster fold.
///
/// This remains a descriptor-level artifact boundary. It preserves the x64
/// order from the line-2541 outlined worker through the three Hadamard clusters
/// and the post-cluster3 `var_4a0h` source sequence, without promoting the
/// unresolved branch into an enabled SCF exchange correction.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockThreeClusterDescriptorFoldOutput {
    pub working_ao_fock_after_line2541_worker: Array2<Real>,
    pub dense_exchange_product_after_cluster1_hadamard: Array2<Real>,
    pub working_ao_fock_after_cluster1_copyback: Array2<Real>,
    pub exchange_source_after_cluster2_copy: Vec<Real>,
    pub dense_exchange_product_after_cluster2_zero: Array2<Real>,
    pub dense_exchange_product_after_cluster3_hadamard: Array2<Real>,
    pub cluster3_post: GxtbKfockPostCluster3SymmetricSourceFields,
}

/// Output from the recovered post-cluster3 `fcn.0801667b` worker fold.
///
/// The worker is launched after the three-cluster descriptor fold. It selects a
/// fixed-index square slice from the descriptor passed as `arg4`, applies the
/// recovered symmetric diagonal/off-diagonal rewrite, and writes the result
/// back into that same descriptor-owned storage.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockThreeClusterPostWorkerFoldOutput {
    pub descriptor_fold: GxtbKfockThreeClusterDescriptorFoldOutput,
    pub post_cluster3_worker_descriptor: GxtbKfockPostCluster3WorkerSliceDescriptorInput,
    pub post_cluster3_worker_data_after_update: Vec<Real>,
}

/// Output from routing callsite source families into the dense-exchange handoff.
///
/// The post-worker fold preserves the recovered selected-slice provenance,
/// while `ao_cache_handoff` is the reviewed line-3220/3244 dense-exchange
/// storage handoff plus final AO-cache mutation. Keeping both fields explicit
/// avoids treating the post-worker slice as a new SI Eq. 153/159 source term.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockCallsiteSourceFamilyDenseExchangeAoCacheHandoffOutput {
    pub post_worker_fold: GxtbKfockThreeClusterPostWorkerFoldOutput,
    pub ao_cache_handoff: GxtbKfockPostCluster3AoCacheMutation,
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

/// Apply the recovered post-cluster3 `var_4a0h` source-update sequence.
///
/// After the cluster-3 Hadamard helpers, x64 finite `get_kfock` executes:
/// - line 3211: `var_760 += 0.25 * iStack_520[col] * var_4a0`
/// - lines 3220/3244: `var_760 = var_4a0 * iStack_920`, then
///   `iStack_980 = var_760 * var_4a0`
/// - lines 3283/3297: `iStack_628 += 0.5 * iStack_580[col] * var_4a0`,
///   then scatter `0.25 * iStack_5e0` into the caller-selected target slots.
///
/// The line-3220 DSYMM has `beta=0`, so it overwrites the line-3211
/// `var_760` matrix. This wrapper returns both states to keep the recovered
/// order auditable while avoiding another caller-side orchestration layer.
pub fn gxtb_get_kfock_apply_cluster3_post_hadamard_symmetric_source_sequence(
    density_overlap_source_matrix: ArrayView2<'_, Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    density_overlap_product: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    half_daxpy_workspace_scratch: ArrayView2<'_, Real>,
    scatter_target: ArrayView1<'_, Real>,
    scatter_target_indices: &[usize],
) -> Result<GxtbKfockPostCluster3SymmetricSourceFields> {
    let mut source_accumulator_after_line_3211 = density_overlap_source_matrix.to_owned();
    gxtb_get_kfock_apply_symmetric_source_line3211_daxpy_update(
        &mut source_accumulator_after_line_3211,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
    )?;

    let dsymm_dgemm = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        symmetric_source_matrix,
        density_overlap_product,
        source_accumulator_after_line_3211.view(),
        dense_exchange_product_scratch,
    )?;

    let mut half_daxpy_workspace_after_line_3283 = half_daxpy_workspace_scratch.to_owned();
    let mut scatter_target_after_line_3297 = scatter_target.to_owned();
    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_and_scatter(
        &mut half_daxpy_workspace_after_line_3283,
        symmetric_source_matrix,
        onsite_fx_density_overlap_diagonal_scales,
        scatter_target_after_line_3297.view_mut(),
        onsite_fx_product_row_sum,
        scatter_target_indices,
    )?;

    Ok(GxtbKfockPostCluster3SymmetricSourceFields {
        source_accumulator_after_line_3211,
        source_accumulator_after_line_3220: dsymm_dgemm.source_accumulator_after_line_3220,
        dense_exchange_product_after_line_3244: dsymm_dgemm.dense_exchange_product_after_line_3244,
        half_daxpy_workspace_after_line_3283,
        scatter_target_after_line_3297,
    })
}

/// Replay the SI dense-exchange source sequence into the AO-cache target.
///
/// SI Eq. 153/159 provide the dense exchange matrices; this bridge covers only
/// the recovered binary storage handoff after those matrices exist. The x64
/// finite branch writes line-3244 `iStack_980` into the same `iStack_d0+0x3b0`
/// descriptor family that line 3283/3297 update, so the line-3244 result is
/// the AO-cache loop-entry consumed by the final target mutation. In the
/// reviewed binary mapping, `overlap` is `var_4a0h`, `density_overlap_source`
/// is `iStack_920`, and the three scale/source vectors are `iStack_520`,
/// `iStack_580`, and `iStack_5e0`.
pub fn gxtb_kfock_dense_handoff_sym(
    dense_exchange_workspace: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap_source: ArrayView2<'_, Real>,
    source_setup_column_scales: ArrayView1<'_, Real>,
    late_ao_cache_row_scales: ArrayView1<'_, Real>,
    late_ao_cache_scatter_source: ArrayView1<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    scatter_target_indices: &[usize],
    final_worker_scale: Real,
) -> Result<GxtbKfockPostCluster3AoCacheMutation> {
    let mut dense_exchange_workspace_after_source_add = dense_exchange_workspace.to_owned();
    gxtb_get_kfock_apply_symmetric_source_line3211_daxpy_update(
        &mut dense_exchange_workspace_after_source_add,
        overlap,
        source_setup_column_scales,
    )?;

    let dsymm_dgemm = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap,
        density_overlap_source,
        dense_exchange_workspace_after_source_add.view(),
        dense_exchange_product_scratch,
    )?;

    gxtb_kfock_post3_cache_update_sym(
        dsymm_dgemm.dense_exchange_product_after_line_3244.view(),
        overlap,
        late_ao_cache_row_scales,
        late_ao_cache_scatter_source,
        scatter_target_indices,
        final_worker_scale,
    )
}

/// Build the dense-exchange AO-cache loop-entry candidate from a recovered source stage.
///
/// SI Eq. 153/159 provide the dense exchange source matrices. The reviewed
/// finite `get_kfock` storage sequence then applies the line-3211 source add
/// and the line-3220/3244 DSYMM/DGEMM segment; line 3244 produces the
/// AO-cache loop-entry consumed by the later post-cluster3 target mutation.
pub fn gxtb_kfock_dense_loop_entry_stage(
    overlap: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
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
        source_stage.density_overlap_product.view(),
        dense_exchange_workspace_after_source_add.view(),
        dense_exchange_product_scratch,
    )?;
    Ok(dsymm_dgemm.dense_exchange_product_after_line_3244)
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

/// Build the dense-exchange AO-cache loop entry from the decoded source producer.
///
/// This wires the recovered source-family producer directly into the
/// post-cluster3 handoff: density/overlap supply the three finite source
/// families, the element/shell source producer builds the product source, and
/// line 3220/3244 consumes that source through the same symmetric BLAS segment
/// used by the binary.
pub fn gxtb_kfock_dense_loop_entry_global_source_producer_sym(
    structure: &Structure,
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    let source_family = gxtb_kfock_general_source_producer_source_family(basis, density, overlap)?;
    let product_source = gxtb_kfock_global_upstream_element_shell_source_producer_product_source(
        structure,
        basis,
        &source_family,
    )?;
    gxtb_kfock_dense_loop_entry_stage_product_sym(
        overlap,
        source_stage,
        product_source.view(),
        dense_exchange_product_scratch,
    )
}

/// Reviewed x64 consumption boundary for the SI dense-exchange product source.
///
/// SI Eq. 153/159 define the dense exchange source terms. These fields pin
/// where the finite x64 binary consumes the current product source and writes
/// the AO-cache owner, leaving the upstream producer recovery as a separate
/// paper-oriented task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockDenseExchangeProductSourceHandoffContract {
    pub fixture_name: &'static str,
    pub binary_family: &'static str,
    pub get_kfock_symbol: &'static str,
    pub x64_get_kfock_entry_address_hex: &'static str,
    pub dsymm_product_source_setup_address_hex: &'static str,
    pub dsymm_exchange_kernel_setup_address_hex: &'static str,
    pub dsymm_call_address_hex: &'static str,
    pub dgemm_exchange_kernel_setup_address_hex: &'static str,
    pub dgemm_workspace_setup_address_hex: &'static str,
    pub dgemm_target_base_setup_address_hex: &'static str,
    pub dgemm_target_descriptor_store_address_hex: &'static str,
    pub dgemm_call_address_hex: &'static str,
    pub product_source_descriptor_name: &'static str,
    pub product_source_frame_descriptor: &'static str,
    pub exchange_kernel_descriptor_name: &'static str,
    pub exchange_kernel_frame_descriptor: &'static str,
    pub workspace_descriptor_frame_slot: &'static str,
    pub line3244_target_descriptor_frame: &'static str,
    pub ao_cache_owner_descriptor_offset: usize,
    pub dsymm_alpha_literal: &'static str,
    pub dsymm_beta_literal: &'static str,
    pub dgemm_alpha_literal: &'static str,
    pub dgemm_beta_literal: &'static str,
    pub si_context: &'static str,
}

const GXTB_KFOCK_DENSE_EXCHANGE_PRODUCT_SOURCE_HANDOFF_CONTRACT:
    GxtbKfockDenseExchangeProductSourceHandoffContract =
    GxtbKfockDenseExchangeProductSourceHandoffContract {
        fixture_name: "water mfx get_kfock call 2",
        binary_family: "gxtb_x64",
        get_kfock_symbol: "tblite_exchange_fock_mp_get_kfock_.a",
        x64_get_kfock_entry_address_hex: "0x1bc0570",
        dsymm_product_source_setup_address_hex: "0x1bc4174",
        dsymm_exchange_kernel_setup_address_hex: "0x1bc417d",
        dsymm_call_address_hex: "0x1bc41a3",
        dgemm_exchange_kernel_setup_address_hex: "0x1bc4213",
        dgemm_workspace_setup_address_hex: "0x1bc4233",
        dgemm_target_base_setup_address_hex: "0x1bc4228",
        dgemm_target_descriptor_store_address_hex: "0x1bc4252",
        dgemm_call_address_hex: "0x1bc4255",
        product_source_descriptor_name: "iStack_920",
        product_source_frame_descriptor: "rbp-0x8d0",
        exchange_kernel_descriptor_name: "var_4a0",
        exchange_kernel_frame_descriptor: "rbp-0x710",
        workspace_descriptor_frame_slot: "rbp-0x450",
        line3244_target_descriptor_frame: "rbp-0x930",
        ao_cache_owner_descriptor_offset: 0x3b0,
        dsymm_alpha_literal: "__NLITPACK_1.0.3.a",
        dsymm_beta_literal: "__NLITPACK_0.0.3.a",
        dgemm_alpha_literal: "__NLITPACK_1.0.3.a",
        dgemm_beta_literal: "__NLITPACK_0.0.3.a",
        si_context:
            "SI Eq. 153/159 dense exchange source handoff; line-3220 product source is recovered as a shell-pair fan-in of P*S, 0.5*S*P*S, and P before the S_sym*X*S handoff",
    };

/// Reviewed x64 handoff for the SI dense-exchange product-source boundary.
///
/// SI Eq. 153/159 describe the dense MFX/OFX source matrices. The x64 Docker
/// inspection only pins where the finite binary consumes that paper-level
/// product source: line 3220 reads the `iStack_920` descriptor, and line 3244
/// writes the AO-cache owner family before the downstream line-3283 mutation.
pub fn gxtb_get_kfock_dense_exchange_product_source_handoff_contract(
) -> &'static GxtbKfockDenseExchangeProductSourceHandoffContract {
    &GXTB_KFOCK_DENSE_EXCHANGE_PRODUCT_SOURCE_HANDOFF_CONTRACT
}

/// Diagnostic summary for the current dense-exchange product-source boundary.
///
/// SI Eq. 153/159 define the dense exchange source terms, while the recovered
/// finite `get_kfock` sequence consumes a current product source at the
/// line-3220/3244 handoff. This contract keeps the binary-required source and a
/// paper-shaped candidate separate so producer recovery can target the missing
/// Hadamard source contribution directly.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockDenseExchangeProductSourceResidual {
    pub required_product_source: Array2<Real>,
    pub candidate_product_source: Array2<Real>,
    pub residual: Array2<Real>,
    pub max_abs_residual: Real,
    pub max_abs_residual_row: usize,
    pub max_abs_residual_col: usize,
    pub required_at_max: Real,
    pub candidate_at_max: Real,
}

/// Fixture-backed product source recovered from the binary line-3244 loop entry.
///
/// The recovered relation is `Y = S_sym * X * S`, where `Y` is the finite
/// binary AO-cache loop-entry, `S_sym` is the upper-triangle symmetric
/// interpretation consumed by line 3220, and `S` is the full overlap descriptor
/// passed to line 3244. This object is deliberately a handoff recovery, not a
/// general hidden-source producer.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockRecoveredLoopEntryProductSource {
    pub product_source: Array2<Real>,
    pub replayed_loop_entry: Array2<Real>,
    pub replay_residual: Array2<Real>,
    pub max_abs_replay_residual: Real,
    pub max_abs_replay_residual_row: usize,
    pub max_abs_replay_residual_col: usize,
}

/// Recover the dense-exchange product source required by a loop-entry cache.
///
/// This is a diagnostic inverse of the reviewed line-3220/3244 storage
/// relation, not a new exchange formula. The recovered finite sequence forms
/// `loop_entry = S_sym * X * S`, where `S_sym` is the upper-triangle symmetric
/// interpretation of the overlap passed to line 3220 and `S` is the full
/// overlap descriptor passed to line 3244. Solving for `X` exposes the current
/// product source that the binary loop-entry requires while keeping the SI
/// Eq. 153/159 source construction separate.
pub fn gxtb_get_kfock_recover_dense_exchange_product_source_from_loop_entry(
    overlap: ArrayView2<'_, Real>,
    dense_exchange_loop_entry: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    if overlap.nrows() != overlap.ncols() || dense_exchange_loop_entry.dim() != overlap.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock dense-exchange loop-entry recovery needs square matching matrices, got overlap={:?} loop_entry={:?}",
            overlap.dim(),
            dense_exchange_loop_entry.dim()
        )));
    }
    for ((row, col), &value) in overlap.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock dense-exchange overlap ({row},{col}) must be finite, got {value}"
            )));
        }
    }
    for ((row, col), &value) in dense_exchange_loop_entry.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock dense-exchange loop-entry ({row},{col}) must be finite, got {value}"
            )));
        }
    }

    let mut line_3220_symmetric_overlap = overlap.to_owned();
    for row in 0..overlap.nrows() {
        for col in 0..row {
            line_3220_symmetric_overlap[[row, col]] = overlap[[col, row]];
        }
    }
    let left_inverse = crate::lapack::invert(&line_3220_symmetric_overlap)?;
    let right_inverse = crate::lapack::invert(&overlap.to_owned())?;
    Ok(left_inverse
        .dot(&dense_exchange_loop_entry.to_owned())
        .dot(&right_inverse))
}

/// Recover and replay the dense-exchange product source required by a binary loop entry.
///
/// This promotes the inverse relation to a typed finite-handoff object. The
/// caller supplies the observed loop entry, and the routine returns the product
/// source `X` together with the line-3220/3244 replay residual. A non-zero
/// replay residual would mean the handoff contract, not the upstream exchange
/// model, was mapped incorrectly.
pub fn gxtb_get_kfock_recovered_loop_entry_product_source(
    overlap: ArrayView2<'_, Real>,
    dense_exchange_loop_entry: ArrayView2<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
) -> Result<GxtbKfockRecoveredLoopEntryProductSource> {
    if dense_exchange_product_scratch.dim() != dense_exchange_loop_entry.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock recovered loop-entry product source needs scratch shape {:?} to match loop-entry shape {:?}",
            dense_exchange_product_scratch.dim(),
            dense_exchange_loop_entry.dim()
        )));
    }

    let product_source = gxtb_get_kfock_recover_dense_exchange_product_source_from_loop_entry(
        overlap,
        dense_exchange_loop_entry,
    )?;
    let replayed = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap,
        product_source.view(),
        Array2::<Real>::zeros(dense_exchange_loop_entry.dim()).view(),
        dense_exchange_product_scratch,
    )?
    .dense_exchange_product_after_line_3244;
    let replay_residual = &replayed - &dense_exchange_loop_entry.to_owned();

    let mut max_abs_replay_residual = 0.0;
    let mut max_abs_replay_residual_row = 0usize;
    let mut max_abs_replay_residual_col = 0usize;
    for ((row, col), &value) in replay_residual.indexed_iter() {
        let abs_value = value.abs();
        if abs_value > max_abs_replay_residual {
            max_abs_replay_residual = abs_value;
            max_abs_replay_residual_row = row;
            max_abs_replay_residual_col = col;
        }
    }

    Ok(GxtbKfockRecoveredLoopEntryProductSource {
        product_source,
        replayed_loop_entry: replayed,
        replay_residual,
        max_abs_replay_residual,
        max_abs_replay_residual_row,
        max_abs_replay_residual_col,
    })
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

/// Comparison between live onsite-FX `x6` and the SI Eq. 155/159 Lambda table.
///
/// A non-match here means the callsite operand is a live descriptor payload to
/// recover, not permission to retune the Eq. 155 `Lambda0` table.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockOnsiteFxX6Eq155LambdaComparison {
    pub paper_term: &'static str,
    pub matches_eq155_lambda: bool,
    pub max_abs_delta_to_eq155_lambda: Real,
    pub max_abs_delta_row: usize,
    pub max_abs_delta_col: usize,
    pub live_x6_at_max_abs_delta: Real,
    pub eq155_lambda_at_max_abs_delta: Real,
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

/// Source-family plane for the decoded upstream element/shell product-source generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockGlobalSourceProducerPlane {
    /// The cluster-1 `P*S` source family.
    DensityOverlapProduct,
    /// The cluster-2 `0.5*S*P*S` source family.
    HalfOverlapDensityOverlapProduct,
    /// The cluster-3 `P` source family.
    Density,
}

/// x64 binary/source descriptor contract for the decoded upstream source producer.
///
/// The g-xTB x64 archive member has no normal DWARF line table for
/// `get_kfock`, but its `.trace` section records the original `fock.f90` path
/// and line spans. This contract pins the source-family producer recovered
/// above the line-3220 dense handoff to that trace metadata and to the
/// object-local optimized entry. The numerical H/O coefficients remain
/// water-fixture fits validated by loop-entry parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockGlobalSourceProducerDescriptorContract {
    pub binary_path: &'static str,
    pub binary_build_id: &'static str,
    pub archive_path: &'static str,
    pub archive_member: &'static str,
    pub source_path: &'static str,
    pub public_symbol: &'static str,
    pub public_entry_address_hex: &'static str,
    pub optimized_symbol: &'static str,
    pub optimized_entry_address_hex: &'static str,
    pub optimized_object_offset_hex: &'static str,
    pub trace_source_line_spans: &'static [(usize, usize)],
    pub source_producer_source_line_span: (usize, usize),
    pub producer_planes: &'static [GxtbKfockGlobalSourceProducerPlane],
    pub line_3220_handoff_role: &'static str,
    pub si_context: &'static str,
}

const GXTB_KFOCK_GLOBAL_SOURCE_PRODUCER_TRACE_SPANS: &[(usize, usize)] =
    &[(214, 214), (285, 327), (387, 399)];

const GXTB_KFOCK_GLOBAL_SOURCE_PRODUCER_PLANES: &[GxtbKfockGlobalSourceProducerPlane] = &[
    GxtbKfockGlobalSourceProducerPlane::DensityOverlapProduct,
    GxtbKfockGlobalSourceProducerPlane::HalfOverlapDensityOverlapProduct,
    GxtbKfockGlobalSourceProducerPlane::Density,
];

const GXTB_KFOCK_GLOBAL_SOURCE_PRODUCER_DESCRIPTOR_CONTRACT:
    GxtbKfockGlobalSourceProducerDescriptorContract =
    GxtbKfockGlobalSourceProducerDescriptorContract {
        binary_path: "ref/xtb-gxtb/gxtb_x64/bin/xtb",
        binary_build_id: "15e0fb5348c1333ef6ec3bcbf45c344861cacbec",
        archive_path: "ref/xtb-gxtb/gxtb_x64/lib/libxtb.a",
        archive_member: "src_tblite_exchange_fock.f90.o",
        source_path: "../subprojects/tblite/src/tblite/exchange/fock.f90",
        public_symbol: "tblite_exchange_fock_mp_get_kfock_",
        public_entry_address_hex: "0x1bc0510",
        optimized_symbol: "tblite_exchange_fock_mp_get_kfock_.a",
        optimized_entry_address_hex: "0x1bc0570",
        optimized_object_offset_hex: "0x9a30",
        trace_source_line_spans: GXTB_KFOCK_GLOBAL_SOURCE_PRODUCER_TRACE_SPANS,
        source_producer_source_line_span: (387, 399),
        producer_planes: GXTB_KFOCK_GLOBAL_SOURCE_PRODUCER_PLANES,
        line_3220_handoff_role:
            "dense product-source X feeding the line-3220/3244 S_sym * X * S handoff",
        si_context:
            "source-family producer for SI Eq. 153/159 dense exchange handoff; H/O coefficients are water-loop-entry fitted and x64-trace anchored",
    };

/// Atom relation discriminator for element/shell source-producer rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockGlobalSourceProducerAtomRelation {
    /// The rule applies irrespective of whether the two shells are on the same atom.
    Any,
    /// The rule applies only to two shells on the same atom.
    SameAtom,
    /// The rule applies only to two shells on different atoms.
    DifferentAtom,
}

/// One decoded upstream source-producer rule.
///
/// The rule is deliberately expressed in terms of atomic number and atom-local
/// shell index rather than fixture shell index.  This is the next decoded layer
/// above the finite table recovered from the water `get_kfock` call: equivalent
/// H shells on different atoms are generated from the same rule, and H-H
/// same-atom versus distinct-atom cases are separated explicitly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockGlobalSourceProducerElementShellRule {
    pub plane: GxtbKfockGlobalSourceProducerPlane,
    pub row_atomic_number: usize,
    pub row_local_shell: usize,
    pub col_atomic_number: usize,
    pub col_local_shell: usize,
    pub atom_relation: GxtbKfockGlobalSourceProducerAtomRelation,
    pub coefficient: Real,
    pub evidence: &'static str,
}

/// Recovery status for one descriptor producer in the exchange handoff tracklist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockDescriptorProducerRecoveryStatus {
    /// Binary parity is closed for the available released-binary fixture.
    BinaryParityClosed,
    /// The paper equation and forward/inverse algebra are implemented and tested.
    FormulaParityClosed,
    /// The implementation is shell-topology generic, but not yet proven by binary fixtures.
    SyntheticTopologyCoverage,
    /// The producer is recovered for the fixture/scope named in `evidence`, not universally.
    FixtureLimited,
    /// The producer is intentionally excluded from the current D4-off electronic parity target.
    ExcludedFromD4OffParity,
    /// The producer still requires binary recovery before production activation.
    RequiresRecovery,
}

/// Named descriptor-producer component tracked before the Hadamard gate can move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbKfockDescriptorProducerComponent {
    Eq153MfxSourceFamily,
    Eq156DensityOverlapProduct,
    Eq156DualDensityMatrix,
    Eq156OverlapWeightedColumnSum,
    Eq155Eq156OnsiteFxSymvSamples,
    Eq155Eq159LiveOnecenterTensor,
    Eq155Eq159MoleculeLevelLiveTensor,
    Eq155Eq159PaperShellTopologyPanel,
    Cluster23CurrentSourceWindows,
    ShellHadamardRealScaleDescriptor,
    PostCluster3DenseProductSource,
    PostCluster3DaxpyScatterScales,
    DefaultPaperShellClassBinaryFixturePanel,
    OpenShellSpinResolvedDescriptorPanel,
    RevD4DispersionDescriptorPanel,
    NuclearGradientDescriptorPanel,
    CoordinateGradientAssemblyPanel,
}

/// One row in the descriptor-producer recovery tracklist.
///
/// The tracklist is deliberately paper-led: every row names the SI equations,
/// the binary or formula evidence, and the remaining promotion condition.  It is
/// used by tests to ensure that a descriptor producer cannot silently disappear
/// from the recovery plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbKfockDescriptorProducerTrackItem {
    pub component: GxtbKfockDescriptorProducerComponent,
    pub paper_equations: &'static str,
    pub producer: &'static str,
    pub consumer: &'static str,
    pub status: GxtbKfockDescriptorProducerRecoveryStatus,
    pub evidence: &'static str,
    pub next_recovery: &'static str,
}

/// Paper-level SI Eq.155 one-center exchange shell classes used for released-binary coverage.
///
/// The g-xTB SI does not ask for a combinatorial element-pair sweep here.  The
/// onsite correction is a one-center term, so coverage is organized by the
/// orbital/shell classes listed for the one-center exchange constants:
/// `s-p`, `p-p'`, `s-d`, `p-d`, `d-d'`, `s-f`, `p-f`, `d-f`, and `f-f'`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum GxtbEq155OnsiteExchangeShellClass {
    SMinusP,
    PMinusPPrime,
    SMinusD,
    PMinusD,
    DMinusDPrime,
    SMinusF,
    PMinusF,
    DMinusF,
    FMinusFPrime,
}

impl GxtbEq155OnsiteExchangeShellClass {
    pub const fn paper_label(self) -> &'static str {
        match self {
            Self::SMinusP => "s-p",
            Self::PMinusPPrime => "p-p'",
            Self::SMinusD => "s-d",
            Self::PMinusD => "p-d",
            Self::DMinusDPrime => "d-d'",
            Self::SMinusF => "s-f",
            Self::PMinusF => "p-f",
            Self::DMinusF => "d-f",
            Self::FMinusFPrime => "f-f'",
        }
    }
}

/// One released-binary fixture row covering one SI Eq.155 shell class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbEq155ReleasedBinaryShellClassFixture {
    pub shell_class: GxtbEq155OnsiteExchangeShellClass,
    pub fixture_name: &'static str,
    pub central_atomic_number: usize,
    pub central_symbol: &'static str,
    pub required_angular_momenta: &'static [usize],
    pub paper_equations: &'static str,
    pub evidence: &'static str,
}

const GXTB_EQ155_RELEASED_BINARY_SHELL_CLASS_FIXTURE_PANEL:
    &[GxtbEq155ReleasedBinaryShellClassFixture] = &[
    GxtbEq155ReleasedBinaryShellClassFixture {
        shell_class: GxtbEq155OnsiteExchangeShellClass::SMinusP,
        fixture_name: "water",
        central_atomic_number: 8,
        central_symbol: "O",
        required_angular_momenta: &[0, 1],
        paper_equations: "SI Eq. 155-156, Eq. 159 and SI Sec. 2.2 one-center constants",
        evidence: "released-binary water fixture covers O(s,p) onsite correction classes",
    },
    GxtbEq155ReleasedBinaryShellClassFixture {
        shell_class: GxtbEq155OnsiteExchangeShellClass::PMinusPPrime,
        fixture_name: "water",
        central_atomic_number: 8,
        central_symbol: "O",
        required_angular_momenta: &[1],
        paper_equations: "SI Eq. 155-156, Eq. 159 and SI Sec. 2.2 one-center constants",
        evidence: "released-binary water fixture covers the degenerate O(p) shell used for p-p' one-center exchange constants",
    },
    GxtbEq155ReleasedBinaryShellClassFixture {
        shell_class: GxtbEq155OnsiteExchangeShellClass::SMinusD,
        fixture_name: "pcl3_shell_class_panel",
        central_atomic_number: 15,
        central_symbol: "P",
        required_angular_momenta: &[0, 2],
        paper_equations: "SI Eq. 155-156, Eq. 159 and SI Sec. 2.2 one-center constants",
        evidence: "released-binary PCl3 fixture exposes P(s,p,d) shell populations and d-shell topology",
    },
    GxtbEq155ReleasedBinaryShellClassFixture {
        shell_class: GxtbEq155OnsiteExchangeShellClass::PMinusD,
        fixture_name: "pcl3_shell_class_panel",
        central_atomic_number: 15,
        central_symbol: "P",
        required_angular_momenta: &[1, 2],
        paper_equations: "SI Eq. 155-156, Eq. 159 and SI Sec. 2.2 one-center constants",
        evidence: "released-binary PCl3 fixture exposes P(s,p,d) shell populations and d-shell topology",
    },
    GxtbEq155ReleasedBinaryShellClassFixture {
        shell_class: GxtbEq155OnsiteExchangeShellClass::DMinusDPrime,
        fixture_name: "pcl3_shell_class_panel",
        central_atomic_number: 15,
        central_symbol: "P",
        required_angular_momenta: &[2],
        paper_equations: "SI Eq. 155-156, Eq. 159 and SI Sec. 2.2 one-center constants",
        evidence: "released-binary PCl3 fixture exposes P(s,p,d) shell populations and d-shell topology",
    },
    GxtbEq155ReleasedBinaryShellClassFixture {
        shell_class: GxtbEq155OnsiteExchangeShellClass::SMinusF,
        fixture_name: "uo2cl2_shell_class_panel",
        central_atomic_number: 92,
        central_symbol: "U",
        required_angular_momenta: &[0, 3],
        paper_equations: "SI Eq. 155-156, Eq. 159 and SI Sec. 2.2 one-center constants",
        evidence: "released-binary UO2Cl2 fixture exposes U(s,p,d,f) actinide shell populations",
    },
    GxtbEq155ReleasedBinaryShellClassFixture {
        shell_class: GxtbEq155OnsiteExchangeShellClass::PMinusF,
        fixture_name: "uo2cl2_shell_class_panel",
        central_atomic_number: 92,
        central_symbol: "U",
        required_angular_momenta: &[1, 3],
        paper_equations: "SI Eq. 155-156, Eq. 159 and SI Sec. 2.2 one-center constants",
        evidence: "released-binary UO2Cl2 fixture exposes U(s,p,d,f) actinide shell populations",
    },
    GxtbEq155ReleasedBinaryShellClassFixture {
        shell_class: GxtbEq155OnsiteExchangeShellClass::DMinusF,
        fixture_name: "uo2cl2_shell_class_panel",
        central_atomic_number: 92,
        central_symbol: "U",
        required_angular_momenta: &[2, 3],
        paper_equations: "SI Eq. 155-156, Eq. 159 and SI Sec. 2.2 one-center constants",
        evidence: "released-binary UO2Cl2 fixture exposes U(s,p,d,f) actinide shell populations",
    },
    GxtbEq155ReleasedBinaryShellClassFixture {
        shell_class: GxtbEq155OnsiteExchangeShellClass::FMinusFPrime,
        fixture_name: "uo2cl2_shell_class_panel",
        central_atomic_number: 92,
        central_symbol: "U",
        required_angular_momenta: &[3],
        paper_equations: "SI Eq. 155-156, Eq. 159 and SI Sec. 2.2 one-center constants",
        evidence: "released-binary UO2Cl2 fixture exposes U(s,p,d,f) actinide shell populations",
    },
];

/// Released-binary shell-class coverage panel for SI Eq.155/156/159.
pub fn gxtb_eq155_released_binary_shell_class_fixture_panel(
) -> &'static [GxtbEq155ReleasedBinaryShellClassFixture] {
    GXTB_EQ155_RELEASED_BINARY_SHELL_CLASS_FIXTURE_PANEL
}

/// Released-binary unrestricted spin fixture used to pin the open-shell descriptor panel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbReleasedBinaryOpenShellSpinFixture {
    pub fixture_name: &'static str,
    pub central_atomic_number: usize,
    pub central_symbol: &'static str,
    pub unpaired_electrons: usize,
    pub expected_total_magnetization: Real,
    pub dominant_shell_label: &'static str,
    pub paper_equations: &'static str,
    pub evidence: &'static str,
}

const GXTB_RELEASED_BINARY_OPEN_SHELL_SPIN_FIXTURE_PANEL:
    &[GxtbReleasedBinaryOpenShellSpinFixture] = &[GxtbReleasedBinaryOpenShellSpinFixture {
    fixture_name: "fecl2_high_spin",
    central_atomic_number: 26,
    central_symbol: "Fe",
    unpaired_electrons: 4,
    expected_total_magnetization: 4.0,
    dominant_shell_label: "d",
    paper_equations: "SI Eq. 119-120 and SI Eq. 155-159 plus unrestricted SCF Eq. 16-22",
    evidence: "released-binary FeCl2 --uhf 4 fixture carries 3.905988 d-shell magnetization on Fe and total magnetization 4",
}];

/// Released-binary open-shell fixture panel for unrestricted alpha/beta exchange descriptors.
pub fn gxtb_released_binary_open_shell_spin_fixture_panel(
) -> &'static [GxtbReleasedBinaryOpenShellSpinFixture] {
    GXTB_RELEASED_BINARY_OPEN_SHELL_SPIN_FIXTURE_PANEL
}

const GXTB_KFOCK_DESCRIPTOR_PRODUCER_TRACKLIST:
    &[GxtbKfockDescriptorProducerTrackItem] = &[
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::Eq153MfxSourceFamily,
        paper_equations: "SI Eq. 151-153",
        producer: "P, S, gamma -> MFX source family",
        consumer: "dense Eq.153 Fock/source handoff",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "water D4-off Eq.153 source-family and dense get_kfock replay tests",
        next_recovery: "extend released-binary fixture panel beyond H/O",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::Eq156DensityOverlapProduct,
        paper_equations: "SI Eq. 156",
        producer: "D = P*S",
        consumer: "diag(P*S) source-setup line 1582",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "water source-setup fixture line 1582 producer_matrix/source_vector parity",
        next_recovery: "collect C/N/O/F and P/S/Cl source-setup fixtures",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::Eq156DualDensityMatrix,
        paper_equations: "SI Eq. 156",
        producer: "P_tilde = 0.5*(P*S + S*P)",
        consumer: "onsite correction Eq.155/159 source projection",
        status: GxtbKfockDescriptorProducerRecoveryStatus::FormulaParityClosed,
        evidence: "Sympy diagonal identity and Rust Eq.156 shell-pair projection tests",
        next_recovery: "prove the final projection over non-H/O binary descriptors",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::Eq156OverlapWeightedColumnSum,
        paper_equations: "SI Eq. 156",
        producer: "W = (P*S) o S; c_j = sum_i W_ij",
        consumer: "source-setup line 2505",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "water source-setup fixture line 2505 producer_matrix/source_vector parity",
        next_recovery: "collect p-shell and d-shell source-setup fixtures",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::Eq155Eq156OnsiteFxSymvSamples,
        paper_equations: "SI Eq. 155-156, Eq. 159",
        producer: "Eq.156 source vectors plus onsite_fx_symv target vectors",
        consumer: "late live x6 one-center descriptor solve",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "water, PCl3, UO2Cl2, and high-spin FeCl2 released-binary onsite_fx_symv source/target samples are captured and tested; UO2Cl2 central U is completed by the direct Eq.155 s-row descriptor in stack1",
        next_recovery: "extend the same capture contract to additional transition-metal and actinide fixtures",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::Eq155Eq159LiveOnecenterTensor,
        paper_equations: "SI Eq. 155, Eq. 159",
        producer: "X[t,s,A] solved from onsite_fx_symv samples",
        consumer: "get_gons -> get_kfock onsite-FX x6",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "water, PCl3, high-spin FeCl2, and UO2Cl2 direct-s-row constrained X[t,s,A] descriptors replay binary onsite_fx_symv targets and water get_kfock AO cache",
        next_recovery: "production gate review can now use the D4-off descriptor tracklist as closed",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::Eq155Eq159MoleculeLevelLiveTensor,
        paper_equations: "SI Eq. 155-156, Eq. 159",
        producer: "atom-local symv sample sets -> molecule-level X[t,s,A]",
        consumer: "D4-off K-Fock AO-cache replay",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "PCl3 and high-spin FeCl2 complete final-sample tensors replay released-binary onsite_fx_symv deltas; UO2Cl2 central U is completed by the binary stack1 direct Eq.155 s-row descriptor plus final samples",
        next_recovery: "extend fixture panel breadth rather than closing a hidden rank gap",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::Eq155Eq159PaperShellTopologyPanel,
        paper_equations: "SI Eq. 155-156, Eq. 159 and SI Sec. 2.2 one-center constants",
        producer: "paper shell-topology classes -> onsite one-center exchange descriptor coverage",
        consumer: "paper-class Eq.155/159 get_gons descriptor panel",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "released-binary water, PCl3, UO2Cl2, and FeCl2 fixtures include internal onsite_fx_symv capture for the s/p/d/f paper shell-class panel; U f-shell rank is closed by the direct s-row descriptor",
        next_recovery: "add more independent molecules, not missing paper shell classes",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::Cluster23CurrentSourceWindows,
        paper_equations: "SI Eq. 153, Eq. 155-159",
        producer: "cluster-2 0.5*S*P*S and cluster-3 P current-source descriptors",
        consumer: "get_kfock Hadamard cluster 2/3 helpers",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "six independent cluster-2/cluster-3 descriptor windows match water callsite prefixes",
        next_recovery: "confirm descriptor ownership on p/d/f fixture panels",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::ShellHadamardRealScaleDescriptor,
        paper_equations: "SI Eq. 153, Eq. 159",
        producer: "real*8 shell-scale arg4 descriptor",
        consumer: "shell_hadamard_add",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "water shell-scale arg4 descriptor view pins finite real payload 0.6278142641787432",
        next_recovery: "confirm shell-scale layout on heavier shell panels",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::PostCluster3DenseProductSource,
        paper_equations: "SI Eq. 153, Eq. 159",
        producer: "dense product source X",
        consumer: "post-cluster3 DSYMM/DGEMM line-3220/3244 handoff",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "water post-cluster3 dense handoff and AO cache replay parity",
        next_recovery: "confirm accumulated BLAS update on non-H/O fixtures",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::PostCluster3DaxpyScatterScales,
        paper_equations: "SI Eq. 153, Eq. 159",
        producer: "iStack_580 and iStack_5e0 late scale vectors",
        consumer: "line-3283 DAXPY/scatter and final symmetrization",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "water source-setup and post-cluster3 scatter snapshots replay final AO cache",
        next_recovery: "confirm target-index scatter on larger AO dimensions",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::DefaultPaperShellClassBinaryFixturePanel,
        paper_equations: "SI Eq. 151-153, Eq. 155-156, Eq. 159",
        producer: "default runtime descriptor fixture panel organized by paper shell classes",
        consumer: "D4-off production get_gons/get_kfock parity targets",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "released-binary water, PCl3, UO2Cl2, and high-spin FeCl2 fixtures cover the paper shell-class and open-shell panel at the internal descriptor-capture boundary, including direct s-row recovery for central U",
        next_recovery: "production activation can be reviewed with D4 still excluded",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::OpenShellSpinResolvedDescriptorPanel,
        paper_equations: "SI Eq. 119-120 and SI Eq. 155-159 plus unrestricted SCF Eq. 16-22",
        producer: "alpha/beta Eq.156 dual-density windows plus charge/magnetization descriptors",
        consumer: "spin-resolved MFX/OFX K-Fock path",
        status: GxtbKfockDescriptorProducerRecoveryStatus::BinaryParityClosed,
        evidence: "released-binary high-spin FeCl2 internal alpha/beta source descriptors reproduce total magnetization 4 and Fe d-shell magnetization",
        next_recovery: "extend alpha/beta internal parity to a second transition-metal spin-state fixture",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::RevD4DispersionDescriptorPanel,
        paper_equations: "SI Eq. 160-161",
        producer: "self-consistent revD4 charge/CN dispersion descriptors",
        consumer: "dispersion Fock/potential contribution",
        status: GxtbKfockDescriptorProducerRecoveryStatus::ExcludedFromD4OffParity,
        evidence: "D4/revD4 is intentionally disabled for electronic exchange parity",
        next_recovery: "recover after electronic MFX/OFX/K-Fock parity is stable",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::NuclearGradientDescriptorPanel,
        paper_equations: "SI Eq. 23-24, SI Eq. 153, and SI Eq. 155-159",
        producer: "coordinate descriptor differentials dS, dq-vSZP induced dS, dgamma/dR, and dLambda/dR",
        consumer: "gradient-side MFX/OFX Eq.23/24 descriptor parity tests",
        status: GxtbKfockDescriptorProducerRecoveryStatus::FormulaParityClosed,
        evidence: "finite-difference parity for Eq.153 MFX dS and dgamma derivatives, Eq.156/Eq.155 OFX dS and dLambda derivatives, q-vSZP chain rule, and combined coordinate-direction energy assembly",
        next_recovery: "add external binary total-gradient fixtures after the production gate policy decision",
    },
    GxtbKfockDescriptorProducerTrackItem {
        component: GxtbKfockDescriptorProducerComponent::CoordinateGradientAssemblyPanel,
        paper_equations: "SI Eq. 23-24",
        producer: "full coordinate-direction descriptors dS + dq-vSZP + dgamma + dLambda at fixed P",
        consumer: "MFX/OFX electronic Eq.23/24 gradient assembly",
        status: GxtbKfockDescriptorProducerRecoveryStatus::FormulaParityClosed,
        evidence: "central-difference tests assemble SI Eq.23/24 MFX and OFX directional energy derivatives from recovered dS, dq-vSZP, dgamma, and dLambda descriptors",
        next_recovery: "wire the descriptor assembly into the production nuclear-gradient driver after gate activation review",
    },
];

/// Descriptor-producer recovery tracklist for the D4-off g-xTB exchange path.
pub fn gxtb_kfock_descriptor_producer_tracklist() -> &'static [GxtbKfockDescriptorProducerTrackItem]
{
    GXTB_KFOCK_DESCRIPTOR_PRODUCER_TRACKLIST
}

/// Tracklist rows that still block production activation or broader fixture parity.
pub fn gxtb_kfock_descriptor_producer_unresolved_tracklist(
) -> Vec<GxtbKfockDescriptorProducerTrackItem> {
    GXTB_KFOCK_DESCRIPTOR_PRODUCER_TRACKLIST
        .iter()
        .copied()
        .filter(|item| {
            matches!(
                item.status,
                GxtbKfockDescriptorProducerRecoveryStatus::RequiresRecovery
                    | GxtbKfockDescriptorProducerRecoveryStatus::SyntheticTopologyCoverage
                    | GxtbKfockDescriptorProducerRecoveryStatus::FixtureLimited
            )
        })
        .collect()
}

const GXTB_KFOCK_GLOBAL_UPSTREAM_HO_SOURCE_PRODUCER_RULES:
    &[GxtbKfockGlobalSourceProducerElementShellRule] = &[
    // C_PS plane: cluster-1 density-overlap source family.
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::DensityOverlapProduct,
        row_atomic_number: 8,
        row_local_shell: 0,
        col_atomic_number: 8,
        col_local_shell: 0,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::SameAtom,
        coefficient: 3.251_613_293_373_191_4,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_PS O(s)-O(s)",
    },
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::DensityOverlapProduct,
        row_atomic_number: 8,
        row_local_shell: 0,
        col_atomic_number: 1,
        col_local_shell: 0,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::DifferentAtom,
        coefficient: -2.688_864_268_715_011_3,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_PS O(s)-H(s)",
    },
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::DensityOverlapProduct,
        row_atomic_number: 8,
        row_local_shell: 1,
        col_atomic_number: 8,
        col_local_shell: 1,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::SameAtom,
        coefficient: -18.600_573_809_737_927,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_PS O(p)-O(p)",
    },
    // C_SPS plane: cluster-2 centered overlap-density-overlap source family.
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::HalfOverlapDensityOverlapProduct,
        row_atomic_number: 8,
        row_local_shell: 1,
        col_atomic_number: 8,
        col_local_shell: 1,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::SameAtom,
        coefficient: 17.323_721_442_705_89,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_SPS O(p)-O(p)",
    },
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::HalfOverlapDensityOverlapProduct,
        row_atomic_number: 8,
        row_local_shell: 1,
        col_atomic_number: 1,
        col_local_shell: 0,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::DifferentAtom,
        coefficient: -3.265_145_545_910_993,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_SPS O(p)-H(s)",
    },
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::HalfOverlapDensityOverlapProduct,
        row_atomic_number: 1,
        row_local_shell: 0,
        col_atomic_number: 8,
        col_local_shell: 0,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::DifferentAtom,
        coefficient: -2.523_769_507_256_632,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_SPS H(s)-O(s)",
    },
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::HalfOverlapDensityOverlapProduct,
        row_atomic_number: 1,
        row_local_shell: 0,
        col_atomic_number: 8,
        col_local_shell: 1,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::DifferentAtom,
        coefficient: -3.145_889_287_559_253_2,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_SPS H(s)-O(p)",
    },
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::HalfOverlapDensityOverlapProduct,
        row_atomic_number: 1,
        row_local_shell: 0,
        col_atomic_number: 1,
        col_local_shell: 0,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::SameAtom,
        coefficient: 2.282_424_734_922_697_6,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_SPS H(s)-H(s) same atom",
    },
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::HalfOverlapDensityOverlapProduct,
        row_atomic_number: 1,
        row_local_shell: 0,
        col_atomic_number: 1,
        col_local_shell: 0,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::DifferentAtom,
        coefficient: 1.627_148_661_391_669_5,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_SPS H(s)-H(s) different atoms",
    },
    // C_P plane: cluster-3 density source family.
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::Density,
        row_atomic_number: 8,
        row_local_shell: 0,
        col_atomic_number: 8,
        col_local_shell: 1,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::SameAtom,
        coefficient: -1.892_752_648_211_706_3,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_P O(s)-O(p)",
    },
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::Density,
        row_atomic_number: 8,
        row_local_shell: 1,
        col_atomic_number: 8,
        col_local_shell: 0,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::SameAtom,
        coefficient: -1.372_479_032_812_231_6,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_P O(p)-O(s)",
    },
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::Density,
        row_atomic_number: 8,
        row_local_shell: 1,
        col_atomic_number: 8,
        col_local_shell: 1,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::SameAtom,
        coefficient: 10.378_421_654_139_332,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_P O(p)-O(p)",
    },
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::Density,
        row_atomic_number: 8,
        row_local_shell: 1,
        col_atomic_number: 1,
        col_local_shell: 0,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::DifferentAtom,
        coefficient: 2.762_477_762_871_064_6,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_P O(p)-H(s)",
    },
    GxtbKfockGlobalSourceProducerElementShellRule {
        plane: GxtbKfockGlobalSourceProducerPlane::Density,
        row_atomic_number: 1,
        row_local_shell: 0,
        col_atomic_number: 8,
        col_local_shell: 1,
        atom_relation: GxtbKfockGlobalSourceProducerAtomRelation::DifferentAtom,
        coefficient: 2.510_953_925_904_663_4,
        evidence: "x64 trace src_tblite_exchange_fock.f90.o get_kfock_.a@0x9a30 fock.f90:387-399; water call2 decoded C_P H(s)-O(p)",
    },
];

/// Return the x64 descriptor/source contract for the H/O source producer.
pub fn gxtb_kfock_global_upstream_source_producer_descriptor_contract(
) -> &'static GxtbKfockGlobalSourceProducerDescriptorContract {
    &GXTB_KFOCK_GLOBAL_SOURCE_PRODUCER_DESCRIPTOR_CONTRACT
}

/// Return the decoded upstream element/shell source-producer rules.
///
/// These rules preserve the historical water binary oracle only. They are
/// keyed by atomic number, atom-local shell index, source-family plane, and
/// same-/different-atom relation. The production/default source table is the
/// all-element released-indexed AO-gamma table built by
/// [`gxtb_kfock_default_parameter_table`]; unmatched rules here are explicit
/// zeroes and are never an element-domain fallback.
pub fn gxtb_kfock_global_upstream_element_shell_source_producer_rules(
) -> &'static [GxtbKfockGlobalSourceProducerElementShellRule] {
    GXTB_KFOCK_GLOBAL_UPSTREAM_HO_SOURCE_PRODUCER_RULES
}

fn gxtb_kfock_source_producer_rule_matches(
    rule: GxtbKfockGlobalSourceProducerElementShellRule,
    row_z: usize,
    row_local_shell: usize,
    col_z: usize,
    col_local_shell: usize,
    same_atom: bool,
) -> bool {
    rule.row_atomic_number == row_z
        && rule.row_local_shell == row_local_shell
        && rule.col_atomic_number == col_z
        && rule.col_local_shell == col_local_shell
        && match rule.atom_relation {
            GxtbKfockGlobalSourceProducerAtomRelation::Any => true,
            GxtbKfockGlobalSourceProducerAtomRelation::SameAtom => same_atom,
            GxtbKfockGlobalSourceProducerAtomRelation::DifferentAtom => !same_atom,
        }
}

fn gxtb_kfock_validate_global_source_producer_inputs(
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

/// Materialize a shell-pair producer table from decoded element/shell rules.
///
/// The returned table has the same three planes as the finite least-squares
/// recovery, but its indexing is generated from `(Z, local_shell, relation)`
/// rather than from hard-coded shell numbers. Rule omissions are intentional
/// zeros; this explicit-rule API is retained for binary-oracle diagnostics and
/// is not the default production table.
pub fn gxtb_kfock_parameter_table_from_element_shell_rules(
    structure: &Structure,
    basis: &BasisSet,
    rules: &[GxtbKfockGlobalSourceProducerElementShellRule],
) -> Result<GxtbParameterTable> {
    gxtb_kfock_validate_global_source_producer_inputs(structure, basis)?;
    let mut density_overlap_product = Array2::zeros((basis.nsh, basis.nsh));
    let mut half_overlap_density_overlap_product = Array2::zeros((basis.nsh, basis.nsh));
    let mut density = Array2::zeros((basis.nsh, basis.nsh));

    for row_shell in 0..basis.nsh {
        let row_atom = basis.sh2at[row_shell];
        let row_z = structure.elements[row_atom].atomic_number() as usize;
        let row_local_shell = row_shell.checked_sub(basis.ish_at[row_atom]).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB source-producer row shell {row_shell} precedes atom {row_atom} shell base {}",
                basis.ish_at[row_atom]
            ))
        })?;
        for col_shell in 0..basis.nsh {
            let col_atom = basis.sh2at[col_shell];
            let col_z = structure.elements[col_atom].atomic_number() as usize;
            let col_local_shell = col_shell.checked_sub(basis.ish_at[col_atom]).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB source-producer column shell {col_shell} precedes atom {col_atom} shell base {}",
                    basis.ish_at[col_atom]
                ))
            })?;
            let same_atom = row_atom == col_atom;
            for &rule in rules {
                if !gxtb_kfock_source_producer_rule_matches(
                    rule,
                    row_z,
                    row_local_shell,
                    col_z,
                    col_local_shell,
                    same_atom,
                ) {
                    continue;
                }
                match rule.plane {
                    GxtbKfockGlobalSourceProducerPlane::DensityOverlapProduct => {
                        density_overlap_product[[row_shell, col_shell]] += rule.coefficient;
                    }
                    GxtbKfockGlobalSourceProducerPlane::HalfOverlapDensityOverlapProduct => {
                        half_overlap_density_overlap_product[[row_shell, col_shell]] +=
                            rule.coefficient;
                    }
                    GxtbKfockGlobalSourceProducerPlane::Density => {
                        density[[row_shell, col_shell]] += rule.coefficient;
                    }
                }
            }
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

/// Build the historical water-oracle line-3220 product source from decoded rules.
///
/// This explicit diagnostic path deliberately does not participate in default
/// runtime source selection. Production uses
/// [`gxtb_kfock_default_parameter_table`]'s all-element AO-gamma owner.
pub fn gxtb_kfock_global_upstream_element_shell_source_producer_product_source(
    structure: &Structure,
    basis: &BasisSet,
    source_family: &GxtbKfockGeneralSourceProducerSourceFamily,
) -> Result<Array2<Real>> {
    let parameter_table = gxtb_kfock_parameter_table_from_element_shell_rules(
        structure,
        basis,
        gxtb_kfock_global_upstream_element_shell_source_producer_rules(),
    )?;
    gxtb_kfock_product_source_from_parameter_table(basis, source_family, &parameter_table)
}

/// Recovered dense-exchange source-producer state for one loop-entry observation.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockGeneralSourceProducerRecovery {
    pub source_family: GxtbKfockGeneralSourceProducerSourceFamily,
    pub coefficients: GxtbKfockGeneralSourceProducerShellPairCoefficients,
    pub required_product_source: Array2<Real>,
    pub produced_product_source: Array2<Real>,
    pub product_source_residual: Array2<Real>,
    pub max_abs_product_source_residual: Real,
    pub max_abs_product_source_residual_row: usize,
    pub max_abs_product_source_residual_col: usize,
    pub replayed_loop_entry: Array2<Real>,
    pub loop_entry_replay_residual: Array2<Real>,
    pub max_abs_loop_entry_replay_residual: Real,
    pub max_abs_loop_entry_replay_residual_row: usize,
    pub max_abs_loop_entry_replay_residual_col: usize,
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

/// Compare the live onsite-FX `x6` payload against the Eq. 155/159 Lambda table.
pub fn gxtb_kfock_compare_onsite_fx_x6_to_eq155_lambda(
    basis: &BasisSet,
    live_onsite_fx_x6: ArrayView2<'_, Real>,
    eq155_lambda: ArrayView2<'_, Real>,
    tolerance: Real,
) -> Result<GxtbKfockOnsiteFxX6Eq155LambdaComparison> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB onsite-FX x6 versus SI Eq. 155/159 Lambda",
        live_onsite_fx_x6,
        eq155_lambda,
    )?;
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX x6 Eq. 155 comparison tolerance must be finite and non-negative, got {tolerance}"
        )));
    }

    let mut max_abs_delta_to_eq155_lambda = 0.0;
    let mut max_abs_delta_row = 0usize;
    let mut max_abs_delta_col = 0usize;
    let mut live_x6_at_max_abs_delta = 0.0;
    let mut eq155_lambda_at_max_abs_delta = 0.0;
    for ((row, col), &live_value) in live_onsite_fx_x6.indexed_iter() {
        let lambda_value = eq155_lambda[[row, col]];
        let abs_delta = (live_value - lambda_value).abs();
        if abs_delta > max_abs_delta_to_eq155_lambda {
            max_abs_delta_to_eq155_lambda = abs_delta;
            max_abs_delta_row = row;
            max_abs_delta_col = col;
            live_x6_at_max_abs_delta = live_value;
            eq155_lambda_at_max_abs_delta = lambda_value;
        }
    }

    Ok(GxtbKfockOnsiteFxX6Eq155LambdaComparison {
        paper_term: "SI Eq. 155/159 onsite-FX Lambda_A,kappa,lambda",
        matches_eq155_lambda: max_abs_delta_to_eq155_lambda <= tolerance,
        max_abs_delta_to_eq155_lambda,
        max_abs_delta_row,
        max_abs_delta_col,
        live_x6_at_max_abs_delta,
        eq155_lambda_at_max_abs_delta,
    })
}

fn gxtb_kfock_solve_source_family_3x3(normal: [[Real; 3]; 3], rhs: [Real; 3]) -> Result<[Real; 3]> {
    let mut scale: Real = 0.0;
    for i in 0..3 {
        scale = scale.max(normal[i][i].abs());
    }
    if scale == 0.0 {
        let rhs_max = rhs
            .iter()
            .fold(0.0, |acc: Real, value| acc.max(value.abs()));
        if rhs_max < 1.0e-14 {
            return Ok([0.0; 3]);
        }
        return Err(Error::Numerical(format!(
            "g-xTB general source-producer has zero source-family Gram matrix but non-zero RHS {rhs:?}"
        )));
    }

    let det3 = normal[0][0] * (normal[1][1] * normal[2][2] - normal[1][2] * normal[2][1])
        - normal[0][1] * (normal[1][0] * normal[2][2] - normal[1][2] * normal[2][0])
        + normal[0][2] * (normal[1][0] * normal[2][1] - normal[1][1] * normal[2][0]);
    let full_rank_tol = 1.0e-13 * scale * scale * scale;
    if det3.abs() > full_rank_tol {
        let mut work = normal;
        let mut rhs_work = rhs;
        for pivot in 0..3 {
            let mut best = pivot;
            let mut best_abs = work[pivot][pivot].abs();
            for row in (pivot + 1)..3 {
                let candidate = work[row][pivot].abs();
                if candidate > best_abs {
                    best = row;
                    best_abs = candidate;
                }
            }
            if best_abs < 1.0e-300 {
                return Err(Error::Numerical(format!(
                    "g-xTB general source-producer full-rank pivot {pivot} is singular"
                )));
            }
            if best != pivot {
                work.swap(pivot, best);
                rhs_work.swap(pivot, best);
            }

            let pivot_value = work[pivot][pivot];
            for row in (pivot + 1)..3 {
                let factor = work[row][pivot] / pivot_value;
                work[row][pivot] = 0.0;
                for col in (pivot + 1)..3 {
                    work[row][col] -= factor * work[pivot][col];
                }
                rhs_work[row] -= factor * rhs_work[pivot];
            }
        }

        let mut solution = [0.0; 3];
        for row in (0..3).rev() {
            let mut value = rhs_work[row];
            for col in (row + 1)..3 {
                value -= work[row][col] * solution[col];
            }
            solution[row] = value / work[row][row];
        }
        return Ok(solution);
    }

    let mut best_pair = (0usize, 1usize);
    let mut best_pair_det = -1.0;
    for &(i, j) in &[(0usize, 1usize), (0usize, 2usize), (1usize, 2usize)] {
        let det = normal[i][i] * normal[j][j] - normal[i][j] * normal[j][i];
        let abs_det = det.abs();
        if abs_det > best_pair_det {
            best_pair = (i, j);
            best_pair_det = abs_det;
        }
    }
    let pair_rank_tol = 1.0e-13 * scale * scale;
    if best_pair_det > pair_rank_tol {
        let (i, j) = best_pair;
        let det = normal[i][i] * normal[j][j] - normal[i][j] * normal[j][i];
        let mut solution = [0.0; 3];
        solution[i] = (rhs[i] * normal[j][j] - normal[i][j] * rhs[j]) / det;
        solution[j] = (normal[i][i] * rhs[j] - rhs[i] * normal[j][i]) / det;
        return Ok(solution);
    }

    let mut best_single = 0usize;
    let mut best_single_value = normal[0][0].abs();
    for i in 1..3 {
        let candidate = normal[i][i].abs();
        if candidate > best_single_value {
            best_single = i;
            best_single_value = candidate;
        }
    }
    let single_rank_tol = 1.0e-13 * scale;
    if best_single_value > single_rank_tol {
        let mut solution = [0.0; 3];
        solution[best_single] = rhs[best_single] / normal[best_single][best_single];
        return Ok(solution);
    }

    Ok([0.0; 3])
}

/// Recover shell-pair source-family coefficients for a required dense product source.
///
/// This solves the least-squares shell-pair system induced by the three recovered
/// source families `(P*S, 0.5*S*P*S, P)`. Rank-deficient one-AO shell blocks are
/// stabilized with a tiny ridge term, which selects a deterministic finite
/// coefficient vector without changing the fitted AO product source at the
/// tolerances used by the binary parity tests.
pub fn gxtb_kfock_recover_general_source_producer_shell_pair_coefficients(
    basis: &BasisSet,
    source_family: &GxtbKfockGeneralSourceProducerSourceFamily,
    required_product_source: ArrayView2<'_, Real>,
) -> Result<GxtbKfockGeneralSourceProducerShellPairCoefficients> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB get_kfock general source-producer required product source",
        source_family.density_overlap_product.view(),
        required_product_source,
    )?;
    if source_family.half_overlap_density_overlap_product.dim() != required_product_source.dim()
        || source_family.density.dim() != required_product_source.dim()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB general source-producer source-family shapes must all match required product source {:?}, got PS={:?}, half-SPS={:?}, P={:?}",
            required_product_source.dim(),
            source_family.density_overlap_product.dim(),
            source_family.half_overlap_density_overlap_product.dim(),
            source_family.density.dim()
        )));
    }

    let mut density_overlap_product = Array2::<Real>::zeros((basis.nsh, basis.nsh));
    let mut half_overlap_density_overlap_product = Array2::<Real>::zeros((basis.nsh, basis.nsh));
    let mut density = Array2::<Real>::zeros((basis.nsh, basis.nsh));

    for col_shell in 0..basis.nsh {
        let col_start = basis.iao_sh[col_shell];
        let col_end = col_start + basis.nao_sh[col_shell];
        for row_shell in 0..basis.nsh {
            let row_start = basis.iao_sh[row_shell];
            let row_end = row_start + basis.nao_sh[row_shell];

            let mut normal = [[0.0; 3]; 3];
            let mut rhs = [0.0; 3];

            for mu in row_start..row_end {
                for nu in col_start..col_end {
                    let features = [
                        source_family.density_overlap_product[[mu, nu]],
                        source_family.half_overlap_density_overlap_product[[mu, nu]],
                        source_family.density[[mu, nu]],
                    ];
                    let target = required_product_source[[mu, nu]];
                    if !target.is_finite() {
                        return Err(Error::InvalidInput(format!(
                            "g-xTB general source-producer required product source ({mu},{nu}) must be finite, got {target}"
                        )));
                    }
                    for &feature in &features {
                        if !feature.is_finite() {
                            return Err(Error::InvalidInput(format!(
                                "g-xTB general source-producer feature ({mu},{nu}) must be finite, got {feature}"
                            )));
                        }
                    }
                    for i in 0..3 {
                        rhs[i] += features[i] * target;
                        for j in 0..3 {
                            normal[i][j] += features[i] * features[j];
                        }
                    }
                }
            }

            let coeff = gxtb_kfock_solve_source_family_3x3(normal, rhs)?;
            density_overlap_product[[row_shell, col_shell]] = coeff[0];
            half_overlap_density_overlap_product[[row_shell, col_shell]] = coeff[1];
            density[[row_shell, col_shell]] = coeff[2];
        }
    }

    let coefficients = GxtbKfockGeneralSourceProducerShellPairCoefficients {
        density_overlap_product,
        half_overlap_density_overlap_product,
        density,
        max_abs_fit_residual: 0.0,
        max_abs_fit_residual_row: 0,
        max_abs_fit_residual_col: 0,
    };
    let produced =
        gxtb_kfock_general_source_producer_product_source(basis, source_family, &coefficients)?;
    let residual = &required_product_source.to_owned() - &produced;
    let (max_abs_fit_residual, max_abs_fit_residual_row, max_abs_fit_residual_col) =
        gxtb_kfock_max_abs_matrix_entry(residual.view());

    Ok(GxtbKfockGeneralSourceProducerShellPairCoefficients {
        max_abs_fit_residual,
        max_abs_fit_residual_row,
        max_abs_fit_residual_col,
        ..coefficients
    })
}

/// Recover the first-class source-producer parameter table for a required dense product source.
pub fn gxtb_kfock_recover_parameter_table(
    basis: &BasisSet,
    source_family: &GxtbKfockGeneralSourceProducerSourceFamily,
    required_product_source: ArrayView2<'_, Real>,
) -> Result<GxtbParameterTable> {
    let coefficients = gxtb_kfock_recover_general_source_producer_shell_pair_coefficients(
        basis,
        source_family,
        required_product_source,
    )?;
    Ok(coefficients.into())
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

/// Build the Eq. 153 `gamma o P` product source with Eq. 156/159 shape checks.
///
/// The source-family builder materializes `P*S`, `S*P`, `Ptilde`, `0.5*S*P*S`,
/// and `P`; the AO-expanded gamma table then selects only the density plane to
/// form the MFX `gamma o P` source. This keeps the MFX source producer separate
/// from the Eq. 155 onsite-FX `Lambda0` table.
pub fn gxtb_kfock_eq153_gamma_density_product_source_from_ao_gamma(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    let source_family =
        gxtb_kfock_eq153_eq159_source_producer_source_family(basis, density, overlap)?;
    let parameter_table = gxtb_kfock_parameter_table_from_ao_gamma(basis, gamma)?;
    gxtb_kfock_product_source_from_parameter_table(basis, &source_family.general, &parameter_table)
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

fn gxtb_kfock_max_abs_matrix_entry(matrix: ArrayView2<'_, Real>) -> (Real, usize, usize) {
    let mut max_abs = 0.0;
    let mut max_row = 0usize;
    let mut max_col = 0usize;
    for ((row, col), &value) in matrix.indexed_iter() {
        let abs_value = value.abs();
        if abs_value > max_abs {
            max_abs = abs_value;
            max_row = row;
            max_col = col;
        }
    }
    (max_abs, max_row, max_col)
}

/// Recover the general source-family producer from a binary loop-entry observation.
///
/// This is the first producer-level recovery above the storage handoff. The
/// loop-entry inverse supplies the required product source `X`; the producer
/// recovery then factors `X` through the descriptor-family sources
/// `(P*S, 0.5*S*P*S, P)` using shell-pair coefficients. Replaying the produced
/// `X` through line 3220/3244 must reproduce the original loop-entry.
pub fn gxtb_kfock_recover_general_source_producer_from_loop_entry(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    dense_exchange_loop_entry: ArrayView2<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
) -> Result<GxtbKfockGeneralSourceProducerRecovery> {
    if dense_exchange_product_scratch.dim() != dense_exchange_loop_entry.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB general source-producer recovery needs scratch shape {:?} to match loop-entry shape {:?}",
            dense_exchange_product_scratch.dim(),
            dense_exchange_loop_entry.dim()
        )));
    }

    let source_family = gxtb_kfock_general_source_producer_source_family(basis, density, overlap)?;
    let required_product_source =
        gxtb_get_kfock_recover_dense_exchange_product_source_from_loop_entry(
            overlap,
            dense_exchange_loop_entry,
        )?;
    let parameter_table =
        gxtb_kfock_recover_parameter_table(basis, &source_family, required_product_source.view())?;
    let coefficients = parameter_table.to_shell_pair_coefficients();
    let produced_product_source =
        gxtb_kfock_product_source_from_parameter_table(basis, &source_family, &parameter_table)?;
    let product_source_residual = &required_product_source - &produced_product_source;
    let (
        max_abs_product_source_residual,
        max_abs_product_source_residual_row,
        max_abs_product_source_residual_col,
    ) = gxtb_kfock_max_abs_matrix_entry(product_source_residual.view());

    let replayed_loop_entry = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap,
        produced_product_source.view(),
        Array2::<Real>::zeros(dense_exchange_loop_entry.dim()).view(),
        dense_exchange_product_scratch,
    )?
    .dense_exchange_product_after_line_3244;
    let loop_entry_replay_residual = &dense_exchange_loop_entry.to_owned() - &replayed_loop_entry;
    let (
        max_abs_loop_entry_replay_residual,
        max_abs_loop_entry_replay_residual_row,
        max_abs_loop_entry_replay_residual_col,
    ) = gxtb_kfock_max_abs_matrix_entry(loop_entry_replay_residual.view());

    Ok(GxtbKfockGeneralSourceProducerRecovery {
        source_family,
        coefficients,
        required_product_source,
        produced_product_source,
        product_source_residual,
        max_abs_product_source_residual,
        max_abs_product_source_residual_row,
        max_abs_product_source_residual_col,
        replayed_loop_entry,
        loop_entry_replay_residual,
        max_abs_loop_entry_replay_residual,
        max_abs_loop_entry_replay_residual_row,
        max_abs_loop_entry_replay_residual_col,
    })
}

/// Compare a candidate dense-exchange product source with the loop-entry owner.
///
/// The returned residual is `required_product_source - candidate_product_source`.
/// This keeps the next recovery step anchored on the missing producer feeding
/// line 3220, instead of retuning the SI Eq. 153/159 source construction.
pub fn gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry(
    overlap: ArrayView2<'_, Real>,
    dense_exchange_loop_entry: ArrayView2<'_, Real>,
    candidate_product_source: ArrayView2<'_, Real>,
) -> Result<GxtbKfockDenseExchangeProductSourceResidual> {
    if candidate_product_source.dim() != dense_exchange_loop_entry.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock dense-exchange product-source residual needs matching candidate and loop-entry shapes, got candidate={:?} loop_entry={:?}",
            candidate_product_source.dim(),
            dense_exchange_loop_entry.dim()
        )));
    }
    for ((row, col), &value) in candidate_product_source.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock dense-exchange product-source candidate ({row},{col}) must be finite, got {value}"
            )));
        }
    }

    let required_product_source =
        gxtb_get_kfock_recover_dense_exchange_product_source_from_loop_entry(
            overlap,
            dense_exchange_loop_entry,
        )?;
    let candidate_product_source = candidate_product_source.to_owned();
    let residual = &required_product_source - &candidate_product_source;

    let mut max_abs_residual = 0.0;
    let mut max_abs_residual_row = 0usize;
    let mut max_abs_residual_col = 0usize;
    for ((row, col), &value) in residual.indexed_iter() {
        let abs_value = value.abs();
        if abs_value > max_abs_residual {
            max_abs_residual = abs_value;
            max_abs_residual_row = row;
            max_abs_residual_col = col;
        }
    }

    Ok(GxtbKfockDenseExchangeProductSourceResidual {
        required_at_max: required_product_source[[max_abs_residual_row, max_abs_residual_col]],
        candidate_at_max: candidate_product_source[[max_abs_residual_row, max_abs_residual_col]],
        required_product_source,
        candidate_product_source,
        residual,
        max_abs_residual,
        max_abs_residual_row,
        max_abs_residual_col,
    })
}

/// Borrow the source-stage dense-exchange product-source candidate.
///
/// This is the baseline product source produced before the recovered
/// BO/onsite-FX/onsite-RI three-cluster chain. Naming it separately keeps the
/// line-3220 product-source residual diagnostics consistent across the source
/// stage, three-cluster fold, post-worker fold, and final handoff output.
pub fn gxtb_kfock_product_candidate_from_stage(
    source_stage: &GxtbKfockRecoveredSourceStage,
) -> ArrayView2<'_, Real> {
    source_stage.density_overlap_product.view()
}

/// Compare a recovered source-stage product source with the loop-entry owner.
///
/// The returned residual is still `binary-required - source-stage candidate`.
/// It names the source-stage baseline below SI Eq. 153/159 before the
/// BO/onsite-FX/onsite-RI producer chain mutates the dense-exchange product
/// source for the reviewed line-3220/3244 handoff.
pub fn gxtb_kfock_product_residual_from_stage(
    overlap: ArrayView2<'_, Real>,
    dense_exchange_loop_entry: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
) -> Result<GxtbKfockDenseExchangeProductSourceResidual> {
    gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry(
        overlap,
        dense_exchange_loop_entry,
        gxtb_kfock_product_candidate_from_stage(source_stage),
    )
}

/// Source-stage baseline versus current dense-exchange product-source residuals.
///
/// The delta is `current.max_abs_residual - source_stage.max_abs_residual`, so
/// negative values mean the current candidate moved closer to the line-3220
/// loop-entry owner than the source-stage baseline did.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockDenseExchangeProductSourceResidualComparison {
    pub source_stage: GxtbKfockDenseExchangeProductSourceResidual,
    pub current: GxtbKfockDenseExchangeProductSourceResidual,
    pub max_abs_residual_delta: Real,
}

/// Compare source-stage and current dense-exchange product-source candidates.
///
/// Both residuals use the same diagnostic inverse of the reviewed line-3220/3244
/// storage relation. This keeps product-source producer recovery measurable
/// without retuning the SI Eq. 153/159 dense MFX/OFX source equations.
pub fn gxtb_kfock_product_residual_vs_candidate(
    overlap: ArrayView2<'_, Real>,
    dense_exchange_loop_entry: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    current_product_source_candidate: ArrayView2<'_, Real>,
) -> Result<GxtbKfockDenseExchangeProductSourceResidualComparison> {
    let source_stage =
        gxtb_kfock_product_residual_from_stage(overlap, dense_exchange_loop_entry, source_stage)?;
    let current = gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry(
        overlap,
        dense_exchange_loop_entry,
        current_product_source_candidate,
    )?;
    let max_abs_residual_delta = current.max_abs_residual - source_stage.max_abs_residual;

    Ok(GxtbKfockDenseExchangeProductSourceResidualComparison {
        source_stage,
        current,
        max_abs_residual_delta,
    })
}

/// Compare a source-stage product source with an observed local-correction target.
///
/// SI Sec. 1.16 local BO/onsite correction targets are useful recovery evidence,
/// but they are not automatically the dense-exchange product source consumed at
/// line 3220. This diagnostic intentionally reuses the line-3220/3244 inverse
/// so fixture-backed recovery can reject or accept such targets by residual.
pub fn gxtb_kfock_product_residual_vs_local_target(
    overlap: ArrayView2<'_, Real>,
    dense_exchange_loop_entry: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    observed_local_correction_target: ArrayView2<'_, Real>,
) -> Result<GxtbKfockDenseExchangeProductSourceResidualComparison> {
    gxtb_kfock_product_residual_vs_candidate(
        overlap,
        dense_exchange_loop_entry,
        source_stage,
        observed_local_correction_target,
    )
}

/// Compare the density/overlap BO/onsite local-correction target as a product-source candidate.
///
/// This applies the observed finite-call BO plus SI Sec. 1.16 onsite-FX/onsite-RI
/// local-correction sequence from the recovered density/overlap source family,
/// then checks that resulting target against the reviewed line-3220/3244 dense
/// product-source owner. The helper is diagnostic: it names the paper-level
/// correction sequence while keeping the stack-slot line-3220 role separate.
#[allow(clippy::too_many_arguments)]
pub fn gxtb_kfock_product_residual_vs_bo_onsite_target(
    dense_exchange_overlap: ArrayView2<'_, Real>,
    dense_exchange_loop_entry: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    observed_local_correction_target_before: ArrayView2<'_, Real>,
    density_spin_slice: ArrayView2<'_, Real>,
    source_family_overlap: ArrayView2<'_, Real>,
    source_family: GxtbKfockHadamardClusterKind,
    structure: &Structure,
    onsite_fx_secondary: ArrayView2<'_, Real>,
    onsite_ri_secondary: ArrayView2<'_, Real>,
    basis: &BasisSet,
    atom: usize,
) -> Result<GxtbKfockDenseExchangeProductSourceResidualComparison> {
    let mut observed_local_correction_target = observed_local_correction_target_before.to_owned();
    gxtb_kfock_observed_bo_onsite_from_sources(
        &mut observed_local_correction_target,
        density_spin_slice,
        source_family_overlap,
        source_family,
        structure,
        onsite_fx_secondary,
        onsite_ri_secondary,
        basis,
        atom,
    )?;

    gxtb_kfock_product_residual_vs_local_target(
        dense_exchange_overlap,
        dense_exchange_loop_entry,
        source_stage,
        observed_local_correction_target.view(),
    )
}

/// Borrow the current dense-exchange product-source candidate from a three-cluster fold.
///
/// The candidate is the product source consumed by the recovered line-3220/3244
/// dense-exchange storage handoff. This names the paper-facing diagnostic role
/// while keeping the recovered stack-field provenance inside the fold output.
pub fn gxtb_kfock_product_candidate_from_fold3(
    three_cluster_fold: &GxtbKfockThreeClusterDescriptorFoldOutput,
) -> ArrayView2<'_, Real> {
    three_cluster_fold
        .dense_exchange_product_after_cluster3_hadamard
        .view()
}

/// Compare the three-cluster Hadamard product source with the loop-entry owner.
///
/// This is the fold-backed counterpart to
/// [`gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry`].
/// The post-cluster product source is still a recovered storage boundary below
/// SI Eq. 153/159: the raw stack slot provenance remains inside the fold output,
/// while this helper names only its paper-facing role as the current dense
/// exchange product-source candidate.
pub fn gxtb_kfock_product_residual_from_fold3(
    overlap: ArrayView2<'_, Real>,
    dense_exchange_loop_entry: ArrayView2<'_, Real>,
    three_cluster_fold: &GxtbKfockThreeClusterDescriptorFoldOutput,
) -> Result<GxtbKfockDenseExchangeProductSourceResidual> {
    gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry(
        overlap,
        dense_exchange_loop_entry,
        gxtb_kfock_product_candidate_from_fold3(three_cluster_fold),
    )
}

/// Borrow the current dense-exchange product-source candidate from a post-worker fold.
///
/// The post-cluster3 worker mutates a later selected descriptor slice. The
/// dense-exchange product-source candidate remains the embedded three-cluster
/// fold output that feeds the line-3220/3244 handoff.
pub fn gxtb_kfock_product_candidate_from_fold3_post(
    post_worker_fold: &GxtbKfockThreeClusterPostWorkerFoldOutput,
) -> ArrayView2<'_, Real> {
    gxtb_kfock_product_candidate_from_fold3(&post_worker_fold.descriptor_fold)
}

/// Compare a post-worker three-cluster product source with the loop-entry owner.
///
/// The post-cluster3 `fcn.0801667b` worker mutates a selected descriptor slice
/// after the Hadamard product source has been formed. This bridge keeps callers
/// on the recovered post-worker output while delegating the line-3220 product
/// source candidate to the descriptor fold embedded in that output.
pub fn gxtb_kfock_product_residual_from_fold3_post(
    overlap: ArrayView2<'_, Real>,
    dense_exchange_loop_entry: ArrayView2<'_, Real>,
    post_worker_fold: &GxtbKfockThreeClusterPostWorkerFoldOutput,
) -> Result<GxtbKfockDenseExchangeProductSourceResidual> {
    gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry(
        overlap,
        dense_exchange_loop_entry,
        gxtb_kfock_product_candidate_from_fold3_post(post_worker_fold),
    )
}

/// Borrow the current dense-exchange product-source candidate from a handoff output.
///
/// The callsite-source-family wrapper preserves the post-worker fold and the
/// AO-cache mutation together. Diagnostics that need the line-3220 product
/// source should use this paper-facing accessor instead of reaching through the
/// recovered stack-field name stored inside the embedded descriptor fold.
pub fn gxtb_kfock_product_candidate_from_callsite_handoff(
    handoff_output: &GxtbKfockCallsiteSourceFamilyDenseExchangeAoCacheHandoffOutput,
) -> ArrayView2<'_, Real> {
    gxtb_kfock_product_candidate_from_fold3_post(&handoff_output.post_worker_fold)
}

/// Compare a callsite-source-family handoff product source with the loop-entry owner.
///
/// The callsite-source-family handoff output keeps the recovered post-worker
/// fold next to the final AO-cache handoff result. The product-source residual
/// still belongs to the embedded fold feeding line 3220, so this helper borrows
/// that paper/source-facing owner and reuses the loop-entry residual diagnostic.
pub fn gxtb_kfock_product_residual_from_callsite_handoff(
    overlap: ArrayView2<'_, Real>,
    dense_exchange_loop_entry: ArrayView2<'_, Real>,
    handoff_output: &GxtbKfockCallsiteSourceFamilyDenseExchangeAoCacheHandoffOutput,
) -> Result<GxtbKfockDenseExchangeProductSourceResidual> {
    gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry(
        overlap,
        dense_exchange_loop_entry,
        gxtb_kfock_product_candidate_from_callsite_handoff(handoff_output),
    )
}

/// Compare source-stage and callsite-source-family product-source residuals.
///
/// The current candidate is the named line-3220 product source embedded in the
/// callsite-source-family handoff output. The comparison remains a diagnostic
/// for the BO/onsite-FX/onsite-RI producer gap below SI Eq. 153/159.
pub fn gxtb_kfock_product_residual_vs_callsite_handoff(
    overlap: ArrayView2<'_, Real>,
    dense_exchange_loop_entry: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    handoff_output: &GxtbKfockCallsiteSourceFamilyDenseExchangeAoCacheHandoffOutput,
) -> Result<GxtbKfockDenseExchangeProductSourceResidualComparison> {
    gxtb_kfock_product_residual_vs_candidate(
        overlap,
        dense_exchange_loop_entry,
        source_stage,
        gxtb_kfock_product_candidate_from_callsite_handoff(handoff_output),
    )
}

/// Replay the dense-exchange AO-cache handoff from a recovered source stage.
///
/// This is the source-stage counterpart to
/// [`gxtb_kfock_dense_handoff_sym`].
/// SI Eq. 153/159 define the dense exchange sources; this bridge only threads
/// the reviewed source-stage fields into the binary storage handoff:
/// `var_760_after_line1468` as the current dense-exchange workspace,
/// `i_stack_920` as the density-overlap source, and the three onsite-FX source
/// vectors as the line-3211/3283/3297 scale carriers.
pub fn gxtb_kfock_dense_handoff_stage_sym(
    overlap: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    scatter_target_indices: &[usize],
    final_worker_scale: Real,
) -> Result<GxtbKfockPostCluster3AoCacheMutation> {
    let loop_entry =
        gxtb_kfock_dense_loop_entry_stage(overlap, source_stage, dense_exchange_product_scratch)?;
    gxtb_kfock_post3_cache_update_from_stage_sym(
        loop_entry.view(),
        overlap,
        source_stage,
        scatter_target_indices,
        final_worker_scale,
    )
}

/// Replay the dense-exchange AO-cache handoff with an explicit product source.
///
/// This is the insertion point for the producer upstream of the reviewed
/// line-3220/3244 handoff. The source stage still owns the SI Eq. 153/159
/// workspace and the late line-3211/3283/3297 source vectors, while the caller
/// supplies the product source consumed by the dense-exchange handoff.
pub fn gxtb_kfock_dense_handoff_stage_product_sym(
    overlap: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    dense_exchange_product_source: ArrayView2<'_, Real>,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    scatter_target_indices: &[usize],
    final_worker_scale: Real,
) -> Result<GxtbKfockPostCluster3AoCacheMutation> {
    if dense_exchange_product_source.dim() != source_stage.density_overlap_product.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock dense-exchange recovered product source shape {:?} does not match source-stage product source shape {:?}",
            dense_exchange_product_source.dim(),
            source_stage.density_overlap_product.dim()
        )));
    }
    gxtb_kfock_dense_handoff_sym(
        source_stage.density_overlap_after_line1468.view(),
        overlap,
        dense_exchange_product_source,
        source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch,
        scatter_target_indices,
        final_worker_scale,
    )
}

/// Full finite AO-cache handoff driven by a loop-entry-recovered product source.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockRecoveredLoopEntryDenseHandoff {
    pub recovered_product_source: GxtbKfockRecoveredLoopEntryProductSource,
    pub ao_cache_handoff: GxtbKfockPostCluster3AoCacheMutation,
}

/// Recover the line-3220 product source from a binary loop entry and replay the handoff.
///
/// This is the strict finite fixture bridge: the binary loop entry determines the
/// post-cluster3 product source, and the recovered source is then consumed by the
/// normal typed AO-cache handoff. This remains a fixture bridge; active SCC
/// exchange wiring is owned by the combined runtime with live shell charges.
pub fn gxtb_kfock_dense_handoff_stage_recovered_loop_entry_source_sym(
    overlap: ArrayView2<'_, Real>,
    binary_dense_exchange_loop_entry: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    scatter_target_indices: &[usize],
    final_worker_scale: Real,
) -> Result<GxtbKfockRecoveredLoopEntryDenseHandoff> {
    let recovered_product_source = gxtb_get_kfock_recovered_loop_entry_product_source(
        overlap,
        binary_dense_exchange_loop_entry,
        dense_exchange_product_scratch,
    )?;
    let ao_cache_handoff = gxtb_kfock_dense_handoff_stage_product_sym(
        overlap,
        source_stage,
        recovered_product_source.product_source.view(),
        dense_exchange_product_scratch,
        scatter_target_indices,
        final_worker_scale,
    )?;

    Ok(GxtbKfockRecoveredLoopEntryDenseHandoff {
        recovered_product_source,
        ao_cache_handoff,
    })
}

/// Replay the dense-exchange AO-cache handoff from the three-cluster product source.
///
/// SI Eq. 153/159 provide the dense exchange equations; the recovered x64 path
/// mutates the product source through the three Hadamard clusters before the
/// line-3220/3244 storage handoff consumes it. The recovered stack field kept
/// inside `three_cluster_fold` is provenance for that post-cluster source, not
/// a separate paper-level exchange term.
pub fn gxtb_kfock_dense_handoff_fold3_product_sym(
    overlap: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    three_cluster_fold: &GxtbKfockThreeClusterDescriptorFoldOutput,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    scatter_target_indices: &[usize],
    final_worker_scale: Real,
) -> Result<GxtbKfockPostCluster3AoCacheMutation> {
    gxtb_kfock_dense_handoff_stage_product_sym(
        overlap,
        source_stage,
        three_cluster_fold
            .dense_exchange_product_after_cluster3_hadamard
            .view(),
        dense_exchange_product_scratch,
        scatter_target_indices,
        final_worker_scale,
    )
}

/// Replay the dense-exchange AO-cache handoff from a post-worker fold.
///
/// The post-cluster3 `fcn.0801667b` worker records the selected-slice mutation
/// separately from the dense-exchange product source consumed by line 3220.
/// This bridge keeps callers on the recovered post-worker output while using
/// the embedded three-cluster descriptor fold as the current product-source
/// owner for the SI Eq. 153/159 AO-cache handoff.
pub fn gxtb_kfock_dense_handoff_fold3_post_sym(
    overlap: ArrayView2<'_, Real>,
    source_stage: &GxtbKfockRecoveredSourceStage,
    post_worker_fold: &GxtbKfockThreeClusterPostWorkerFoldOutput,
    dense_exchange_product_scratch: ArrayView2<'_, Real>,
    scatter_target_indices: &[usize],
    final_worker_scale: Real,
) -> Result<GxtbKfockPostCluster3AoCacheMutation> {
    gxtb_kfock_dense_handoff_fold3_product_sym(
        overlap,
        source_stage,
        &post_worker_fold.descriptor_fold,
        dense_exchange_product_scratch,
        scatter_target_indices,
        final_worker_scale,
    )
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
    gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
        final_cache.view_mut(),
        final_worker_scale,
    )?;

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

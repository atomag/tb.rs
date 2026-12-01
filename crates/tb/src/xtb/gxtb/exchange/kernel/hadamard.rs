use super::*;

/// Scale tensors and prefactors used when assembling recovered Hadamard clusters.
///
/// The x64 call contract fixes which helper is called and which descriptor is
/// its source. This struct keeps the numerical scale arrays and prefactors
/// explicit because some literal selectors still need final chemistry assignment
/// before full `get_kfock` parity can be claimed.
#[derive(Debug, Clone)]
pub struct GxtbKfockHadamardScaleInputs<'a> {
    pub shell_scale: ArrayView2<'a, Real>,
    pub atom_scale: ArrayView2<'a, Real>,
    pub onsite_fx_tensor: ArrayView4<'a, Real>,
    pub onsite_ri_tensor: ArrayView4<'a, Real>,
    pub shell_prefactor: Real,
    pub atom_prefactor: Real,
    pub onsite_fx_prefactor: Real,
    pub onsite_ri_prefactor: Real,
}

/// Scale and tensor views before recovered x64 literal prefactors are applied.
#[derive(Debug, Clone)]
pub struct GxtbKfockHadamardScaleViews<'a> {
    pub shell_scale: ArrayView2<'a, Real>,
    pub atom_scale: ArrayView2<'a, Real>,
    pub onsite_fx_tensor: ArrayView4<'a, Real>,
    pub onsite_ri_tensor: ArrayView4<'a, Real>,
}

/// Table-backed cluster-1 scale fields with unresolved shell-pair scale input.
///
/// The reviewed `get_kfock` cluster-1 calls read BO, onsite-FX, and onsite-RI
/// scales from the primary exchange object as `iVar43 + 0x350`,
/// `iVar43 + 0x1a0`, and `iVar43 + 0x290`. The onsite slots have table-backed
/// Rust builders. The molecular BO matrix uses the finite `get_gbocorr_0d`
/// table wrapper; bulk Gamma uses the captured zero `get_gbocorr_3d` branch.
/// For the BO correction scale descriptor, x64 stores that descriptor
/// at `+0x350`, while ARM64 stores the same source-level role at `+0x310`.
/// The shell-pair scale is passed as visible arg4 `iStack_d0 + 0x140` and
/// remains explicit because that descriptor is current workspace state, while
/// visible arg1 `iVar47 + 0x4c` is only the shell extent descriptor for
/// `fcn.08031839`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbKfockLocalCorrectionScales {
    pub atom_bond_order_damping_matrix: Array2<Real>,
    pub onsite_fock_exchange_tensor: Array4<Real>,
    pub onsite_rotational_invariance_tensor: Array4<Real>,
}

impl GxtbKfockLocalCorrectionScales {
    /// Build known cluster-1 scale slots from recovered g-xTB tables.
    pub fn from_gxtb_tables(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let fields = Self {
            atom_bond_order_damping_matrix: if structure.periodic == PeriodicBoundary::Bulk {
                crate::xtb::gxtb::exchange::periodic::bocorr(structure, None)?.0
            } else {
                gxtb_bocorr_damping_matrix_from_tables(structure)?
            },
            onsite_fock_exchange_tensor: gxtb_fock_onsite_fx_scaling_tensor_from_tables(
                structure, basis,
            )?,
            onsite_rotational_invariance_tensor: gxtb_fock_onsite_ri_scaling_tensor_from_tables(
                basis,
            )?,
        };
        fields.validate_against_basis(basis)?;
        Ok(fields)
    }

    /// Return cluster-1 scale views, keeping shell-pair scale arg4 `0x140` explicit.
    pub fn scale_views<'a>(
        &'a self,
        basis: &BasisSet,
        shell_pair_scale: ArrayView2<'a, Real>,
    ) -> Result<GxtbKfockHadamardScaleViews<'a>> {
        self.validate_against_basis(basis)?;
        if shell_pair_scale.dim() != (basis.nsh, basis.nsh) {
            return Err(Error::InvalidInput(format!(
                "g-xTB cluster-1 shell scale arg4 slot 0x140 must have shape ({}, {}), got {:?}",
                basis.nsh,
                basis.nsh,
                shell_pair_scale.dim()
            )));
        }
        Ok(GxtbKfockHadamardScaleViews {
            shell_scale: shell_pair_scale,
            atom_scale: self.atom_bond_order_damping_matrix.view(),
            onsite_fx_tensor: self.onsite_fock_exchange_tensor.view(),
            onsite_ri_tensor: self.onsite_rotational_invariance_tensor.view(),
        })
    }

    /// Attach recovered cluster-1 x64 literal prefactors to the known scale slots.
    pub fn scale_inputs_with_prefactors<'a>(
        &'a self,
        basis: &BasisSet,
        shell_pair_scale: ArrayView2<'a, Real>,
    ) -> Result<GxtbKfockHadamardScaleInputs<'a>> {
        let views = self.scale_views(basis, shell_pair_scale)?;
        Ok(gxtb_kfock_hadamard_prefactors()
            .overlap_density_terms
            .with_scale_views(views))
    }

    fn validate_against_basis(&self, basis: &BasisSet) -> Result<()> {
        let (max_shells, nat) =
            validate_gxtb_fock_atom_shell_basis(basis, "cluster-1 scale fields")?;
        if self.atom_bond_order_damping_matrix.dim() != (nat, nat) {
            return Err(Error::InvalidInput(format!(
                "g-xTB cluster-1 BO scale slot 0x350 must have shape ({nat}, {nat}), got {:?}",
                self.atom_bond_order_damping_matrix.dim()
            )));
        }
        let expected_tensor_shape = (max_shells, max_shells, nat, nat);
        if self.onsite_fock_exchange_tensor.dim() != expected_tensor_shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB cluster-1 onsite-FX tensor slot 0x1a0 must have shape {:?}, got {:?}",
                expected_tensor_shape,
                self.onsite_fock_exchange_tensor.dim()
            )));
        }
        if self.onsite_rotational_invariance_tensor.dim() != expected_tensor_shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB cluster-1 onsite-RI tensor slot 0x290 must have shape {:?}, got {:?}",
                expected_tensor_shape,
                self.onsite_rotational_invariance_tensor.dim()
            )));
        }
        Ok(())
    }
}

/// Recovered literal prefactors for one `get_kfock` Hadamard cluster.
///
/// These values come from the x64 `src_tblite_exchange_fock.f90.o` rodata
/// entries referenced by the helper calls:
/// `__NLITPACK_1.0.3.a = 1.0`, `__NLITPACK_2.0.3.a = -4.0`,
/// `__NLITPACK_0.0.3.a = 0.5`, and `__NLITPACK_4.0.3.a = -2.0`.
/// Cluster-1 onsite-FX also passes `__NLITPACK_3.0.3.a = -1` as a recovered
/// integer selector; it is tracked here as selector metadata, not as a `Real`
/// multiplier for the safe AO helper.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockHadamardPrefactors {
    pub shell_prefactor: Real,
    pub atom_prefactor: Option<Real>,
    pub onsite_fx_prefactor: Real,
    pub onsite_ri_prefactor: Real,
    pub onsite_fx_aux_selector: Option<i32>,
}

impl GxtbKfockHadamardPrefactors {
    pub(crate) fn with_scale_views<'a>(
        self,
        views: GxtbKfockHadamardScaleViews<'a>,
    ) -> GxtbKfockHadamardScaleInputs<'a> {
        GxtbKfockHadamardScaleInputs {
            shell_scale: views.shell_scale,
            atom_scale: views.atom_scale,
            onsite_fx_tensor: views.onsite_fx_tensor,
            onsite_ri_tensor: views.onsite_ri_tensor,
            shell_prefactor: self.shell_prefactor,
            atom_prefactor: self.atom_prefactor.unwrap_or(0.0),
            onsite_fx_prefactor: self.onsite_fx_prefactor,
            onsite_ri_prefactor: self.onsite_ri_prefactor,
        }
    }
}

/// Recovered literal-prefactor set for the three finite `get_kfock` clusters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbKfockTermPrefactors {
    pub overlap_density_terms: GxtbKfockHadamardPrefactors,
    pub sandwiched_density_terms: GxtbKfockHadamardPrefactors,
    pub density_terms: GxtbKfockHadamardPrefactors,
}

/// Return x64 literal Hadamard prefactors recovered from `get_kfock`.
///
/// Evidence anchors:
/// - cluster 1: `0x0801539b`, `0x08015418`, `0x08015445`,
///   `0x08015453`, and `0x080154a0`.
/// - cluster 2: `0x08015998`, `0x080159d9`, and `0x08015b28`.
/// - cluster 3: `0x08015fea`, `0x0801607c`, and `0x080160dd`.
pub fn gxtb_kfock_hadamard_prefactors() -> GxtbKfockTermPrefactors {
    GxtbKfockTermPrefactors {
        overlap_density_terms: GxtbKfockHadamardPrefactors {
            shell_prefactor: 1.0,
            atom_prefactor: Some(-4.0),
            onsite_fx_prefactor: 0.5,
            onsite_ri_prefactor: -2.0,
            onsite_fx_aux_selector: Some(-1),
        },
        sandwiched_density_terms: GxtbKfockHadamardPrefactors {
            shell_prefactor: 1.0,
            atom_prefactor: None,
            onsite_fx_prefactor: 0.5,
            onsite_ri_prefactor: -2.0,
            onsite_fx_aux_selector: None,
        },
        density_terms: GxtbKfockHadamardPrefactors {
            shell_prefactor: 1.0,
            atom_prefactor: None,
            onsite_fx_prefactor: 0.5,
            onsite_ri_prefactor: -2.0,
            onsite_fx_aux_selector: None,
        },
    }
}

/// Add the decompiled shell-pair Hadamard AO-block contribution.
///
/// The x64 `shell_hadamard_add` worker uses the same core FMA shape as the
/// onsite-RI helper family: skip tiny scalars and add a scaled source AO block
/// into the target. The caller owns the chemistry-specific scalar source; this
/// helper only ports the directed shell-pair AO block operation.
pub fn gxtb_shell_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    shell_pair_scale: ArrayView2<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB shell Hadamard prefactor must be finite, got {prefactor}"
        )));
    }
    validate_ofx_matrix_inputs(basis, "g-xTB shell Hadamard add", target.view(), source)?;
    if shell_pair_scale.dim() != (basis.nsh, basis.nsh) {
        return Err(Error::InvalidInput(format!(
            "g-xTB shell Hadamard scale must have shape ({}, {}), got {:?}",
            basis.nsh,
            basis.nsh,
            shell_pair_scale.dim()
        )));
    }

    for col_shell in 0..basis.nsh {
        let col_start = basis.iao_sh[col_shell];
        let col_end = col_start + basis.nao_sh[col_shell];
        for row_shell in 0..basis.nsh {
            let scale = shell_pair_scale[[row_shell, col_shell]];
            if !scale.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB shell Hadamard scale ({row_shell},{col_shell}) must be finite, got {scale}"
                )));
            }
            let effective_scale = prefactor * scale;
            if !effective_scale.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB shell Hadamard effective scale ({row_shell},{col_shell}) is invalid: {effective_scale}"
                )));
            }
            if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                continue;
            }

            let row_start = basis.iao_sh[row_shell];
            let row_end = row_start + basis.nao_sh[row_shell];
            for mu in row_start..row_end {
                for nu in col_start..col_end {
                    target[[mu, nu]] += effective_scale * source[[mu, nu]];
                }
            }
        }
    }

    Ok(())
}

/// Add the decompiled atom-pair Hadamard AO-block contribution.
///
/// This is the atom-granular counterpart to `gxtb_shell_hadamard_add`. The
/// recovered `atom_hadamard_add` worker consumes one scalar per directed atom
/// pair and applies it to every AO block whose row shell belongs to the row
/// atom and whose column shell belongs to the column atom.
pub fn gxtb_atom_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    atom_pair_scale: ArrayView2<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB atom Hadamard prefactor must be finite, got {prefactor}"
        )));
    }
    validate_ofx_matrix_inputs(basis, "g-xTB atom Hadamard add", target.view(), source)?;
    let nat = basis.nsh_at.len();
    if atom_pair_scale.dim() != (nat, nat) {
        return Err(Error::InvalidInput(format!(
            "g-xTB atom Hadamard scale must have shape ({nat}, {nat}), got {:?}",
            atom_pair_scale.dim()
        )));
    }

    for col_atom in 0..nat {
        for row_atom in 0..nat {
            let scale = atom_pair_scale[[row_atom, col_atom]];
            if !scale.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB atom Hadamard scale ({row_atom},{col_atom}) must be finite, got {scale}"
                )));
            }
            let effective_scale = prefactor * scale;
            if !effective_scale.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB atom Hadamard effective scale ({row_atom},{col_atom}) is invalid: {effective_scale}"
                )));
            }
            if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                continue;
            }

            for local_col in 0..basis.nsh_at[col_atom] {
                let col_shell = basis.ish_at[col_atom] + local_col;
                let col_start = basis.iao_sh[col_shell];
                let col_end = col_start + basis.nao_sh[col_shell];
                for local_row in 0..basis.nsh_at[row_atom] {
                    let row_shell = basis.ish_at[row_atom] + local_row;
                    let row_start = basis.iao_sh[row_shell];
                    let row_end = row_start + basis.nao_sh[row_shell];
                    for mu in row_start..row_end {
                        for nu in col_start..col_end {
                            target[[mu, nu]] += effective_scale * source[[mu, nu]];
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Add the decompiled onsite-RI Hadamard AO block contribution.
///
/// The x64 `onsite_ri_hadamard_add` wrapper dispatches to `fcn.08028410`, whose
/// inner loop loads a scalar, skips it when `abs(scalar) < epsilon(1.0)`, and
/// performs `target_block += scalar * source_block` over each same-shell AO
/// block. This helper keeps the chemistry-specific scalar source explicit for
/// now: `shell_scale[ish] * prefactor` is the scalar consumed by that loop.
pub fn gxtb_onsite_ri_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    shell_scale: &[Real],
    prefactor: Real,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-RI Hadamard prefactor must be finite, got {prefactor}"
        )));
    }
    if shell_scale.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-RI Hadamard needs {} shell scales, got {}",
            basis.nsh,
            shell_scale.len()
        )));
    }
    validate_ofx_matrix_inputs(basis, "g-xTB onsite-RI Hadamard add", target.view(), source)?;

    for (ish, &scale) in shell_scale.iter().enumerate() {
        if !scale.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-RI Hadamard shell scale {ish} must be finite, got {scale}"
            )));
        }
        let effective_scale = prefactor * scale;
        if !effective_scale.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB onsite-RI Hadamard effective shell scale {ish} is invalid: {effective_scale}"
            )));
        }
        if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
            continue;
        }

        let ao_start = basis.iao_sh[ish];
        let ao_end = ao_start + basis.nao_sh[ish];
        for mu in ao_start..ao_end {
            for nu in ao_start..ao_end {
                target[[mu, nu]] += effective_scale * source[[mu, nu]];
            }
        }
    }

    Ok(())
}

/// Add the released cluster-3 onsite-FX rank-3 `cache+0x1a0` contribution.
///
/// Unlike the constructor-owned rank-4 atom-pair tensor, `get_gons` emits one
/// atom-local `(target shell, source shell)` matrix per atom. The third
/// `onsite_fx_hadamard_add` call applies those scales only to AO blocks on the
/// same atom. Its recovered literal prefactor is supplied explicitly by the
/// caller (`0.5` in the finite `get_kfock` path).
pub fn gxtb_onsite_fx_onecenter_tensor_hadamard_add(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    onecenter_tensor: ArrayView3<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX one-center Hadamard prefactor must be finite, got {prefactor}"
        )));
    }
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB onsite-FX one-center Hadamard add cache+0x1a0",
        target.view(),
        source,
    )?;
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    let natoms = basis.nsh_at.len();
    let expected = (max_local_shells, max_local_shells, natoms);
    if onecenter_tensor.dim() != expected {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX one-center tensor must have shape {expected:?}, got {:?}",
            onecenter_tensor.dim()
        )));
    }

    for atom in 0..natoms {
        let shell_start = basis.ish_at[atom];
        for local_source in 0..basis.nsh_at[atom] {
            let source_shell = shell_start + local_source;
            let col_start = basis.iao_sh[source_shell];
            let col_end = col_start + basis.nao_sh[source_shell];
            for local_target in 0..basis.nsh_at[atom] {
                let scale = onecenter_tensor[[local_target, local_source, atom]];
                if !scale.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB onsite-FX one-center scale ({local_target},{local_source},{atom}) must be finite, got {scale}"
                    )));
                }
                let effective_scale = prefactor * scale;
                if effective_scale.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                    continue;
                }
                let target_shell = shell_start + local_target;
                let row_start = basis.iao_sh[target_shell];
                let row_end = row_start + basis.nao_sh[target_shell];
                for mu in row_start..row_end {
                    for nu in col_start..col_end {
                        target[[mu, nu]] += effective_scale * source[[mu, nu]];
                    }
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn gxtb_onsite_fx_onecenter_shell_tensor_symv_apply_atom(
    target: &mut [Real],
    source: &[Real],
    basis: &BasisSet,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
    current_atom: usize,
) -> Result<()> {
    for local_source in 0..basis.nsh_at[current_atom] {
        let source_shell = basis.ish_at[current_atom] + local_source;
        let source_start = basis.iao_sh[source_shell];
        let source_end = source_start + basis.nao_sh[source_shell];
        let shell_sum = source[source_start..source_end].iter().sum::<Real>();
        if !shell_sum.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB onsite-FX one-center symv source shell {source_shell} sum is invalid: {shell_sum}"
            )));
        }
        if shell_sum.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
            continue;
        }

        for local_target in 0..basis.nsh_at[current_atom] {
            let scale = onecenter_shell_tensor[[local_target, local_source, current_atom]];
            if !scale.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB onsite-FX one-center symv tensor scale ({local_target}, {local_source}, {current_atom}) must be finite, got {scale}"
                )));
            }
            let contribution = scale * shell_sum;
            if !contribution.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB onsite-FX one-center symv contribution ({local_target}, {local_source}, {current_atom}) is invalid: {contribution}"
                )));
            }
            let target_shell = basis.ish_at[current_atom] + local_target;
            let target_start = basis.iao_sh[target_shell];
            let target_end = target_start + basis.nao_sh[target_shell];
            for value in &mut target[target_start..target_end] {
                *value += contribution;
            }
        }
    }

    Ok(())
}

/// Apply the same one-center tensor to three sources in shell space.
pub(super) fn onsite_shell_vectors(
    basis: &BasisSet,
    lambda: ArrayView3<'_, Real>,
    sources: [ArrayView1<'_, Real>; 3],
) -> Result<[Array1<Real>; 3]> {
    let (width, nat) = validate_gxtb_fock_atom_shell_basis(basis, "onsite-FX vectors")?;
    if lambda.dim() != (width, width, nat) || sources.iter().any(|v| v.len() != basis.nao) {
        return Err(Error::InvalidInput("invalid onsite-FX source dimensions".into()));
    }
    let mut result = std::array::from_fn(|_| Array1::zeros(basis.nao));
    let mut sums = vec![[0.0; 3]; width];
    for atom in 0..nat {
        let first = basis.ish_at[atom];
        let count = basis.nsh_at[atom];
        for (source, sum) in sums[..count].iter_mut().enumerate() {
            let shell = first + source;
            let start = basis.iao_sh[shell];
            let end = start + basis.nao_sh[shell];
            for channel in 0..3 {
                sum[channel] = sources[channel].slice(ndarray::s![start..end]).iter().copied().sum();
                if !sum[channel].is_finite() {
                    return Err(Error::Numerical("nonfinite onsite-FX shell sum".into()));
                }
            }
        }
        for target in 0..count {
            let mut values = [0.0; 3];
            for (source, sum) in sums[..count].iter().enumerate() {
                let scale = lambda[[target, source, atom]];
                for channel in 0..3 {
                    if sum[channel].abs() >= GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
                        values[channel] += scale * sum[channel];
                    }
                }
            }
            let shell = first + target;
            let start = basis.iao_sh[shell];
            let end = start + basis.nao_sh[shell];
            for channel in 0..3 {
                if !values[channel].is_finite() {
                    return Err(Error::Numerical("nonfinite onsite-FX shell contraction".into()));
                }
                result[channel].slice_mut(ndarray::s![start..end]).fill(values[channel]);
            }
        }
    }
    Ok(result)
}

/// Apply the live one-center shell tensor over every atom-local block.
///
/// The source-setup `onsite_fx_symv` worker traverses the full molecule. The
/// current-atom primitive remains available for callsite diagnostics, while
/// normal dense KFOCK source setup must include every atom (not only atom 0).
pub fn gxtb_onsite_fx_onecenter_shell_tensor_symv(
    target: &mut [Real],
    source: &[Real],
    basis: &BasisSet,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
) -> Result<()> {
    if target.len() != basis.nao || source.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX one-center symv needs source/target vectors with {} AOs, got target={} source={}",
            basis.nao,
            target.len(),
            source.len()
        )));
    }
    let (max_shells, nat) =
        validate_gxtb_fock_atom_shell_basis(basis, "onsite-FX one-center symv")?;
    if onecenter_shell_tensor.dim() != (max_shells, max_shells, nat) {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX one-center symv tensor must have shape ({max_shells}, {max_shells}, {nat}), got {:?}",
            onecenter_shell_tensor.dim()
        )));
    }
    for (ao, &value) in source.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-FX one-center symv source AO {ao} must be finite, got {value}"
            )));
        }
    }
    for (ao, &value) in target.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB onsite-FX one-center symv target AO {ao} must start finite, got {value}"
            )));
        }
    }
    for atom in 0..nat {
        gxtb_onsite_fx_onecenter_shell_tensor_symv_apply_atom(
            target,
            source,
            basis,
            onecenter_shell_tensor,
            atom,
        )?;
    }
    Ok(())
}

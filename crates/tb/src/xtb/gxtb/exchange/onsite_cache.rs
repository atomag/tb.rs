use super::*;

/// Scaled products used to construct one-center exchange source fields.
///
/// The x64 worker `fcn.0804d862` loads one scalar from the second wrapper
/// argument, forms `+0.5 * scale` and `-0.5 * scale`, then the reviewed
/// arithmetic fragments multiply the `var_100h` source by the positive
/// half-scale and by a same-shaped `var_f8h` source. The decompile truncates
/// before the destination stores, so this type deliberately exposes only those
/// verified local products; the caller must still attach the paper-level
/// onsite-RI/BO meaning before contributing anything to the Fock matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOnsiteExchangeSourceProducts {
    pub positive_half_scale: Real,
    pub negative_half_scale: Real,
    pub lhs_times_positive_half: Array2<Real>,
    pub lhs_times_rhs: Array2<Real>,
}

/// Scalar source fields with angular-momentum normalization.
///
/// These arrays correspond to the first scalar store sequence after the local
/// `lhs_times_positive_half` and `lhs_times_rhs` products. The normalized
/// arrays are present only for `l>0`, matching the x64 branch that skips the
/// post-normalization stores for `s` functions.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOnsiteExchangeNormalizedFields {
    pub source_products: GxtbOnsiteExchangeSourceProducts,
    pub scaled_auxiliary_complement: Array2<Real>,
    pub negative_scaled_lhs_auxiliary: Array2<Real>,
    pub normalized_scaled_auxiliary_complement: Option<Array2<Real>>,
    pub normalized_negative_scaled_lhs_auxiliary: Option<Array2<Real>>,
}

/// Column-wise charge-scaled exchange coefficients and their derivatives.
///
/// The released producer is symmetric in the target and source shell charge
/// responses. This lower-level type is retained for tests of the finite scalar
/// store primitive, but it is not the exact rank-3/rank-2 cache contract. Use
/// [`gxtb_onsite_exchange_cache_from_shell_charges`] for production
/// replay of `cache+0x1a0`, `cache+0x290`, `cache+0x218`, and `cache+0x2f0`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOnsiteExchangeColumnFields {
    pub source_products: GxtbOnsiteExchangeSourceProducts,
    pub source_charge_scaled_lambda: Array2<Real>,
    pub negative_lambda_charge_derivative: Array2<Real>,
    pub normalized_charge_scaled_lambda: Option<Array2<Real>>,
    pub normalized_negative_lambda_charge_derivative: Option<Array2<Real>>,
}

/// Legacy rank-3 source-window lowering retained for recovery diagnostics.
///
/// The released cache uses rank-3 full fields and rank-2 diagonal rotational
/// reductions. Consequently, the two `normalized_*` rank-3 tensors below are
/// not aliases of `cache+0x290` or `cache+0x2f0`. New code should use
/// [`GxtbOnsiteExchangeCache`] instead.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOnsiteExchangeSourceTensors {
    pub source_charge_scaled_lambda: Array3<Real>,
    pub negative_lambda_charge_derivative: Array3<Real>,
    pub normalized_charge_scaled_lambda: Array3<Real>,
    pub normalized_negative_lambda_charge_derivative: Array3<Real>,
}

/// One-center exchange coefficients and shell-charge derivatives.
///
/// The cache stores the following logical layouts:
///
/// * `charge_scaled_lambda[t,s,A]` has shape
///   `(max_local_shells, max_local_shells, natoms)`;
/// * `rotational_same_shell_scale[l,A]` has shape
///   `(max_local_shells, natoms)`;
/// * `lambda_charge_derivative[t,s,r]` has shape
///   `(max_local_shells, max_local_shells, nshells)`, where `r` is the
///   differentiated global shell;
/// * `rotational_same_shell_charge_derivative[l,r]` has shape
///   `(max_local_shells, nshells)`.
///
/// The two rank-2 outputs are diagonal `l=l'` reductions and vanish for `s` shells.
///
/// Provenance: the four fields correspond respectively to the captured
/// `get_gons` cache offsets 0x1a0, 0x290, 0x218, and 0x2f0.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOnsiteExchangeCache {
    pub charge_scaled_lambda: Array3<Real>,
    pub rotational_same_shell_scale: Array2<Real>,
    pub lambda_charge_derivative: Array3<Real>,
    pub rotational_same_shell_charge_derivative: Array2<Real>,
}

/// First differential of the SI Eq.155/159 one-center tensor with respect to its source window.
///
/// The fixed table `Lambda0` and `pg_fock_kq` are held constant.  Only the
/// recovered Eq.156 source descriptor varies, giving
///
/// `d Lambda_live[t,s,A] = -alpha * Lambda0[t,s,A] * kq[s,A] * d q[t,s,A]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOnsiteExchangeSourceTensorDerivative {
    pub source_charge_scaled_lambda_derivative: Array3<Real>,
    pub negative_lambda_charge_derivative_differential: Array3<Real>,
    pub normalized_charge_scaled_lambda_derivative: Array3<Real>,
    pub normalized_negative_lambda_charge_derivative_differential: Array3<Real>,
}

/// Angular normalization for non-spherical one-center exchange channels.
///
/// The assembly branch after the first source-product stores tests the local
/// angular momentum and jumps over this division for `l=0`. For `l>0`, it
/// evaluates `1/(4*l + 2)` before writing the additional normalized source
/// descriptors. The destination meaning is still decompile-gated, so this
/// helper exposes only the verified scalar factor.
pub fn gxtb_onsite_exchange_angular_normalization(angular_momentum: usize) -> Option<Real> {
    (angular_momentum > 0).then_some(1.0 / (4.0 * angular_momentum as Real + 2.0))
}

pub fn gxtb_onsite_exchange_source_products(
    lhs: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
    scale: Real,
) -> Result<GxtbOnsiteExchangeSourceProducts> {
    if lhs.dim() != rhs.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons source products need same-shaped matrices, got {:?} and {:?}",
            lhs.dim(),
            rhs.dim()
        )));
    }
    if !scale.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons source scale must be finite, got {scale}"
        )));
    }

    let positive_half_scale = 0.5 * scale;
    let negative_half_scale = -0.5 * scale;
    if !positive_half_scale.is_finite() || !negative_half_scale.is_finite() {
        return Err(Error::Numerical(format!(
            "g-xTB get_gons half-scales are invalid: +{} -{}",
            positive_half_scale, negative_half_scale
        )));
    }

    let mut lhs_times_positive_half = Array2::zeros(lhs.dim());
    let mut lhs_times_rhs = Array2::zeros(lhs.dim());
    for (((row, col), &lhs_value), &rhs_value) in lhs.indexed_iter().zip(rhs.iter()) {
        if !lhs_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_gons lhs({row},{col}) must be finite, got {lhs_value}"
            )));
        }
        if !rhs_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_gons rhs({row},{col}) must be finite, got {rhs_value}"
            )));
        }
        let scaled_lhs = lhs_value * positive_half_scale;
        let product = lhs_value * rhs_value;
        if !scaled_lhs.is_finite() || !product.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_gons source product({row},{col}) is invalid: scaled={scaled_lhs} product={product}"
            )));
        }
        lhs_times_positive_half[[row, col]] = scaled_lhs;
        lhs_times_rhs[[row, col]] = product;
    }

    Ok(GxtbOnsiteExchangeSourceProducts {
        positive_half_scale,
        negative_half_scale,
        lhs_times_positive_half,
        lhs_times_rhs,
    })
}

pub fn gxtb_onsite_exchange_normalized_fields(
    lhs: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
    auxiliary: ArrayView2<'_, Real>,
    angular_momentum: usize,
    scale: Real,
) -> Result<GxtbOnsiteExchangeNormalizedFields> {
    if lhs.dim() != auxiliary.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons completed fields need same-shaped lhs/auxiliary matrices, got {:?} and {:?}",
            lhs.dim(),
            auxiliary.dim()
        )));
    }

    let source_products = gxtb_onsite_exchange_source_products(lhs, rhs, scale)?;
    let mut scaled_auxiliary_complement = Array2::zeros(lhs.dim());
    let mut negative_scaled_lhs_auxiliary = Array2::zeros(lhs.dim());

    for ((row, col), &auxiliary_value) in auxiliary.indexed_iter() {
        if !auxiliary_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_gons auxiliary({row},{col}) must be finite, got {auxiliary_value}"
            )));
        }

        let scaled_auxiliary = scale * auxiliary_value;
        // vfnmadd213sd xmm19,xmm14,xmm14:
        // destination = -(scaled_auxiliary * lhs_times_rhs) + scaled_auxiliary.
        let complement = (-scaled_auxiliary)
            .mul_add(source_products.lhs_times_rhs[[row, col]], scaled_auxiliary);
        let negative =
            -2.0 * (source_products.lhs_times_positive_half[[row, col]] * auxiliary_value);
        if !scaled_auxiliary.is_finite() || !complement.is_finite() || !negative.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_gons completed field({row},{col}) is invalid: scaled_auxiliary={scaled_auxiliary} complement={complement} negative={negative}"
            )));
        }

        scaled_auxiliary_complement[[row, col]] = complement;
        negative_scaled_lhs_auxiliary[[row, col]] = negative;
    }

    let angular_normalization = gxtb_onsite_exchange_angular_normalization(angular_momentum);
    let (normalized_scaled_auxiliary_complement, normalized_negative_scaled_lhs_auxiliary) =
        if let Some(normalization) = angular_normalization {
            let mut normalized_complement = Array2::zeros(lhs.dim());
            let mut normalized_negative = Array2::zeros(lhs.dim());
            for ((row, col), &complement) in scaled_auxiliary_complement.indexed_iter() {
                let normalized_complement_value = complement * normalization;
                let normalized_negative_value =
                    negative_scaled_lhs_auxiliary[[row, col]] * normalization;
                if !normalized_complement_value.is_finite()
                    || !normalized_negative_value.is_finite()
                {
                    return Err(Error::Numerical(format!(
                        "g-xTB get_gons normalized field({row},{col}) is invalid: \
                         complement={normalized_complement_value} negative={normalized_negative_value}"
                    )));
                }
                normalized_complement[[row, col]] = normalized_complement_value;
                normalized_negative[[row, col]] = normalized_negative_value;
            }
            (Some(normalized_complement), Some(normalized_negative))
        } else {
            (None, None)
        };

    Ok(GxtbOnsiteExchangeNormalizedFields {
        source_products,
        scaled_auxiliary_complement,
        negative_scaled_lhs_auxiliary,
        normalized_scaled_auxiliary_complement,
        normalized_negative_scaled_lhs_auxiliary,
    })
}

/// Build the charge-scaled onsite-FX Lambda fields used by SI Eq. 159.
///
/// This is the paper-named form of the x86 `get_onsite_kmatrix_ -> get_gons_`
/// producer. `charge_exchange_scale` is the recovered `pg_fock_kq` input,
/// `onsite_shell_charge_source` is the runtime shell-charge descriptor, and
/// `lambda0` is the fixed SI Eq. 155 onecenter table. The live Lambda field is
/// therefore
///
/// `alpha * lambda0 * (1 - charge_exchange_scale * onsite_shell_charge_source)`.
pub fn gxtb_onsite_exchange_column_fields(
    charge_exchange_scale: ArrayView2<'_, Real>,
    onsite_shell_charge_source: ArrayView2<'_, Real>,
    lambda0: ArrayView2<'_, Real>,
    angular_momentum: usize,
    exchange_fraction: Real,
) -> Result<GxtbOnsiteExchangeColumnFields> {
    let fields = gxtb_onsite_exchange_normalized_fields(
        charge_exchange_scale,
        onsite_shell_charge_source,
        lambda0,
        angular_momentum,
        exchange_fraction,
    )?;

    Ok(GxtbOnsiteExchangeColumnFields {
        source_products: fields.source_products,
        source_charge_scaled_lambda: fields.scaled_auxiliary_complement,
        negative_lambda_charge_derivative: fields.negative_scaled_lhs_auxiliary,
        normalized_charge_scaled_lambda: fields.normalized_scaled_auxiliary_complement,
        normalized_negative_lambda_charge_derivative: fields
            .normalized_negative_scaled_lhs_auxiliary,
    })
}

/// Build one-center SI Eq.155/159 tensors through the recovered `get_gons` store block.
///
/// This is the tensor-level producer used by the K-Fock replay path. It keeps the
/// printed Eq.155 `Lambda0` table fixed and applies the live charge-channel
/// shell source through [`gxtb_onsite_exchange_column_fields`], preserving
/// the recovered `get_gons` normalized-output branch for `l > 0`.
/// Build one-center SI Eq.155/159 tensors from a target/source shell-pair source window.
///
/// This is the non-lossy `get_gons` handoff recovered for the onsite-FX
/// producer.  The source window is indexed as
/// `(local_target_shell, local_source_shell, atom)`, matching the same
/// orientation as the one-center `Lambda0` table.  Unlike the compatibility
/// shell-charge lowering below, this function preserves target-shell
/// resolution and therefore covers all atom-local shell topologies.
pub fn gxtb_onsite_source_tensors_from_charge_window(
    structure: &Structure,
    basis: &BasisSet,
    charge_source_window: ArrayView3<'_, Real>,
) -> Result<GxtbOnsiteExchangeSourceTensors> {
    let lambda0 = gxtb_fock_onecenter_exchange_tensor_from_tables(structure, basis)?;
    let expected_shape = lambda0.dim();
    if charge_source_window.dim() != expected_shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB SI Eq.155/159 get_gons charge-source window shape {:?} does not match one-center Lambda0 shape {:?}",
            charge_source_window.dim(),
            expected_shape
        )));
    }

    let charge_exchange_scale = gxtb_fock_charge_exchange_scaling_by_atom_shell(basis)?;
    let mut source_charge_scaled_lambda = Array3::<Real>::zeros(expected_shape);
    let mut negative_lambda_charge_derivative = Array3::<Real>::zeros(expected_shape);
    let mut normalized_charge_scaled_lambda = Array3::<Real>::zeros(expected_shape);
    let mut normalized_negative_lambda_charge_derivative = Array3::<Real>::zeros(expected_shape);

    for atom in 0..structure.natoms {
        let shell_start = basis.ish_at[atom];
        let nlocal = basis.nsh_at[atom];
        for local_source in 0..nlocal {
            let source_shell = shell_start + local_source;
            let angular = gxtb_get_gons_shell_angular_momentum(basis, source_shell)?;
            let kq = charge_exchange_scale[[local_source, atom]];
            if !kq.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB SI Eq.155/159 get_gons pg_fock_kq({local_source},{atom}) must be finite, got {kq}"
                )));
            }

            let mut charge_exchange_column = Array2::<Real>::zeros((nlocal, 1));
            let mut charge_source_column = Array2::<Real>::zeros((nlocal, 1));
            let mut lambda0_column = Array2::<Real>::zeros((nlocal, 1));
            for local_target in 0..nlocal {
                let fixed_lambda0 = lambda0[[local_target, local_source, atom]];
                if !fixed_lambda0.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB SI Eq.155 Lambda0({local_target},{local_source},{atom}) must be finite, got {fixed_lambda0}"
                    )));
                }
                let q_source = charge_source_window[[local_target, local_source, atom]];
                if !q_source.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB SI Eq.156->Eq.155 get_gons charge source ({local_target},{local_source},{atom}) must be finite, got {q_source}"
                    )));
                }
                charge_exchange_column[[local_target, 0]] = kq;
                charge_source_column[[local_target, 0]] = q_source;
                lambda0_column[[local_target, 0]] = fixed_lambda0;
            }

            let fields = gxtb_onsite_exchange_column_fields(
                charge_exchange_column.view(),
                charge_source_column.view(),
                lambda0_column.view(),
                angular,
                GXTB_MFX_FOCK_EXCHANGE_FRACTION,
            )?;
            for local_target in 0..nlocal {
                source_charge_scaled_lambda[[local_target, local_source, atom]] =
                    fields.source_charge_scaled_lambda[[local_target, 0]];
                negative_lambda_charge_derivative[[local_target, local_source, atom]] =
                    fields.negative_lambda_charge_derivative[[local_target, 0]];
                if let Some(normalized) = fields.normalized_charge_scaled_lambda.as_ref() {
                    normalized_charge_scaled_lambda[[local_target, local_source, atom]] =
                        normalized[[local_target, 0]];
                }
                if let Some(normalized) =
                    fields.normalized_negative_lambda_charge_derivative.as_ref()
                {
                    normalized_negative_lambda_charge_derivative
                        [[local_target, local_source, atom]] = normalized[[local_target, 0]];
                }
            }
        }
    }

    Ok(GxtbOnsiteExchangeSourceTensors {
        source_charge_scaled_lambda,
        negative_lambda_charge_derivative,
        normalized_charge_scaled_lambda,
        normalized_negative_lambda_charge_derivative,
    })
}

/// Build one-center SI Eq.155/159 tensors through the recovered `get_gons` store block.

/// Differentiate the SI Eq.155/159 `get_gons` one-center tensor source.
///
/// This is the gradient-side consumer of the Eq.156 overlap derivative.  The
/// derivative of the Eq.159 charge derivative field is zero here because
/// `-alpha * kq * Lambda0` is independent of the live Eq.156 source descriptor.
pub fn gxtb_onsite_source_tensor_derivative_from_charge_window_derivative(
    structure: &Structure,
    basis: &BasisSet,
    charge_source_window_derivative: ArrayView3<'_, Real>,
) -> Result<GxtbOnsiteExchangeSourceTensorDerivative> {
    let lambda0 = gxtb_fock_onecenter_exchange_tensor_from_tables(structure, basis)?;
    let expected_shape = lambda0.dim();
    if charge_source_window_derivative.dim() != expected_shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB SI Eq.155/159 get_gons charge-source derivative shape {:?} does not match Lambda0 shape {:?}",
            charge_source_window_derivative.dim(),
            expected_shape
        )));
    }

    let charge_exchange_scale = gxtb_fock_charge_exchange_scaling_by_atom_shell(basis)?;
    let mut source_charge_scaled_lambda_derivative = Array3::<Real>::zeros(expected_shape);
    let negative_lambda_charge_derivative_differential = Array3::<Real>::zeros(expected_shape);
    let mut normalized_charge_scaled_lambda_derivative = Array3::<Real>::zeros(expected_shape);
    let normalized_negative_lambda_charge_derivative_differential =
        Array3::<Real>::zeros(expected_shape);

    for atom in 0..structure.natoms {
        let shell_start = basis.ish_at[atom];
        let nlocal = basis.nsh_at[atom];
        for local_source in 0..nlocal {
            let source_shell = shell_start + local_source;
            let angular = gxtb_get_gons_shell_angular_momentum(basis, source_shell)?;
            // The released worker skips both normalized stores for s shells.
            // Preserve that branch in the differential: the zero-initialized
            // normalized tensors remain zero when `normalization` is `None`.
            let normalization = gxtb_onsite_exchange_angular_normalization(angular);
            let kq = charge_exchange_scale[[local_source, atom]];
            if !kq.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB SI Eq.155/159 derivative pg_fock_kq({local_source},{atom}) must be finite, got {kq}"
                )));
            }
            for local_target in 0..nlocal {
                let fixed_lambda0 = lambda0[[local_target, local_source, atom]];
                let dq = charge_source_window_derivative[[local_target, local_source, atom]];
                if !fixed_lambda0.is_finite() || !dq.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB SI Eq.155/159 derivative invalid slot ({local_target},{local_source},{atom}): Lambda0={fixed_lambda0}, dq={dq}"
                    )));
                }
                let value = -GXTB_MFX_FOCK_EXCHANGE_FRACTION * fixed_lambda0 * kq * dq;
                if !value.is_finite() {
                    return Err(Error::Numerical(format!(
                        "g-xTB SI Eq.155/159 derivative Lambda({local_target},{local_source},{atom}) is invalid: {value}"
                    )));
                }
                source_charge_scaled_lambda_derivative[[local_target, local_source, atom]] = value;
                if let Some(normalization) = normalization {
                    normalized_charge_scaled_lambda_derivative
                        [[local_target, local_source, atom]] = value * normalization;
                }
            }
        }
    }

    Ok(GxtbOnsiteExchangeSourceTensorDerivative {
        source_charge_scaled_lambda_derivative,
        negative_lambda_charge_derivative_differential,
        normalized_charge_scaled_lambda_derivative,
        normalized_negative_lambda_charge_derivative_differential,
    })
}

/// Construct the exact four released-cache outputs of `get_gons`.
///
/// For local target shell `t`, source shell `s`, and atom `A`, the active
/// binary evaluates
///
/// `Lambda_q[t,s,A] = alpha * Lambda0[t,s,A]
///     * (1 - 1/2 * (kq[t,A] * q[t,A] + kq[s,A] * q[s,A]))`.
///
/// The full shell-charge derivative is
///
/// `d Lambda_q[t,s,A] / d q[r] = -alpha * Lambda0[t,s,A] / 2
///     * (kq[t,A] delta[r,tA] + kq[s,A] delta[r,sA])`.
///
/// For `l>0`, the worker additionally emits the diagonal rotational reduction
///
/// `G[l,A] = Lambda_q[l,l,A] / (4*l + 2)`
///
/// and its shell-charge derivative. The wrapper leaves both rank-2 outputs
/// zero for `s` shells.
pub fn gxtb_onsite_exchange_cache_from_shell_charges_with_exchange_fraction(
    structure: &Structure,
    basis: &BasisSet,
    shell_charges: ArrayView1<'_, Real>,
    exchange_fraction: Real,
) -> Result<GxtbOnsiteExchangeCache> {
    let lambda0 = gxtb_fock_onecenter_exchange_tensor_from_tables(structure, basis)?;
    let charge_exchange_scale = gxtb_fock_charge_exchange_scaling_by_atom_shell(basis)?;
    onsite_cache_from_parameters(basis, shell_charges, exchange_fraction, &lambda0, &charge_exchange_scale)
}

pub(crate) fn onsite_cache_from_parameters(
    basis: &BasisSet,
    shell_charges: ArrayView1<'_, Real>,
    exchange_fraction: Real,
    lambda0: &Array3<Real>,
    charge_exchange_scale: &Array2<Real>,
) -> Result<GxtbOnsiteExchangeCache> {
    if shell_charges.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB released get_gons cache producer needs {} shell charges, got {}",
            basis.nsh,
            shell_charges.len()
        )));
    }
    if !exchange_fraction.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB released get_gons exchange fraction must be finite, got {exchange_fraction}"
        )));
    }
    for (shell, &charge) in shell_charges.iter().enumerate() {
        if !charge.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB released get_gons shell charge {shell} must be finite, got {charge}"
            )));
        }
    }

    let (max_local_shells, _, natoms) = lambda0.dim();
    let expected_scale_shape = (max_local_shells, natoms);
    if charge_exchange_scale.dim() != expected_scale_shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB released get_gons pg_fock_kq shape {:?} must match {:?}",
            charge_exchange_scale.dim(),
            expected_scale_shape
        )));
    }

    let mut charge_scaled_lambda =
        Array3::<Real>::zeros((max_local_shells, max_local_shells, natoms));
    let mut rotational_same_shell_scale = Array2::<Real>::zeros((max_local_shells, natoms));
    let mut lambda_charge_derivative =
        Array3::<Real>::zeros((max_local_shells, max_local_shells, basis.nsh));
    let mut rotational_same_shell_charge_derivative =
        Array2::<Real>::zeros((max_local_shells, basis.nsh));

    for atom in 0..natoms {
        let shell_start = basis.ish_at[atom];
        let nlocal = basis.nsh_at[atom];

        for local_target in 0..nlocal {
            let target_shell = shell_start + local_target;
            let target_charge = shell_charges[target_shell];
            let target_scale = charge_exchange_scale[[local_target, atom]];
            if !target_scale.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB released get_gons pg_fock_kq({local_target},{atom}) must be finite, got {target_scale}"
                )));
            }

            for local_source in 0..nlocal {
                let source_shell = shell_start + local_source;
                let source_charge = shell_charges[source_shell];
                let source_scale = charge_exchange_scale[[local_source, atom]];
                let fixed_lambda0 = lambda0[[local_target, local_source, atom]];
                if !source_scale.is_finite() || !fixed_lambda0.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB released get_gons non-finite source at atom {atom}, target {local_target}, source {local_source}: kq={source_scale}, Lambda0={fixed_lambda0}"
                    )));
                }

                let charge_factor =
                    1.0 - 0.5 * (target_scale * target_charge + source_scale * source_charge);
                let prefactor = exchange_fraction * fixed_lambda0;
                charge_scaled_lambda[[local_target, local_source, atom]] =
                    prefactor * charge_factor;

                let derivative_prefactor = -0.5 * prefactor;
                lambda_charge_derivative[[local_target, local_source, target_shell]] +=
                    derivative_prefactor * target_scale;
                lambda_charge_derivative[[local_target, local_source, source_shell]] +=
                    derivative_prefactor * source_scale;
            }
        }

        for local_shell in 0..nlocal {
            let shell = shell_start + local_shell;
            let angular = gxtb_get_gons_shell_angular_momentum(basis, shell)?;
            if angular == 0 {
                continue;
            }

            let denominator = (4 * angular + 2) as Real;
            let diagonal_lambda0 = lambda0[[local_shell, local_shell, atom]];
            let scale = charge_exchange_scale[[local_shell, atom]];
            let charge = shell_charges[shell];
            let diagonal_charge_scaled =
                exchange_fraction * diagonal_lambda0 * (1.0 - scale * charge);

            rotational_same_shell_scale[[local_shell, atom]] = diagonal_charge_scaled / denominator;
            rotational_same_shell_charge_derivative[[local_shell, shell]] =
                -exchange_fraction * scale * diagonal_lambda0 / denominator;
        }
    }

    Ok(GxtbOnsiteExchangeCache {
        charge_scaled_lambda,
        rotational_same_shell_scale,
        lambda_charge_derivative,
        rotational_same_shell_charge_derivative,
    })
}

/// Construct the exact released `get_gons` cache fields using the model's base
/// Fock-exchange fraction `alpha`.
pub fn gxtb_onsite_exchange_cache_from_shell_charges(
    structure: &Structure,
    basis: &BasisSet,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<GxtbOnsiteExchangeCache> {
    gxtb_onsite_exchange_cache_from_shell_charges_with_exchange_fraction(
        structure,
        basis,
        shell_charges,
        GXTB_MFX_FOCK_EXCHANGE_FRACTION,
    )
}

/// Flatten the released rank-2 `cache+0x290` descriptor into global shell order.
///
/// The returned vector is the exact scalar field consumed by the third
/// `onsite_ri_hadamard_add` call. It contains no shell-Hadamard or atom/BO
/// scaling branch.
pub fn gxtb_onsite_rotational_shell_scales(
    basis: &BasisSet,
    rotational_cache: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    let expected_shape = (max_local_shells, basis.nsh_at.len());
    if rotational_cache.dim() != expected_shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB cache+0x290 shell-scale descriptor needs shape {:?}, got {:?}",
            expected_shape,
            rotational_cache.dim()
        )));
    }

    let mut shell_scales = Array1::<Real>::zeros(basis.nsh);
    for atom in 0..basis.nsh_at.len() {
        let shell_start = basis.ish_at[atom];
        for local_shell in 0..basis.nsh_at[atom] {
            let value = rotational_cache[[local_shell, atom]];
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB cache+0x290 value ({local_shell},{atom}) must be finite, got {value}"
                )));
            }
            shell_scales[shell_start + local_shell] = value;
        }
    }
    Ok(shell_scales)
}

pub(crate) fn gxtb_get_gons_shell_angular_momentum(
    basis: &BasisSet,
    shell: usize,
) -> Result<usize> {
    let nao = basis.nao_sh.get(shell).copied().ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB get_gons shell angular momentum requested invalid shell {shell}"
        ))
    })?;
    if nao == 0 || nao % 2 == 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons shell {shell} has invalid AO count {nao} for angular momentum recovery"
        )));
    }
    Ok((nao - 1) / 2)
}

use super::*;

/// Spin-resolved SI Eq.155/159 one-center tensors for unrestricted α/β densities.
///
/// Pure Fock exchange is same-spin, so the recovered onsite correction keeps the
/// α and β descriptors separate.  The `charge` and `magnetization` fields expose
/// the paper's charge/magnetization representation from SI Eq.119 without
/// collapsing the channel-specific `get_kfock` consumers.
#[derive(Debug, Clone, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbOfxEq155SpinResolvedGetGonsOnecenterTensors {
    pub alpha: GxtbOnsiteExchangeSourceTensors,
    pub beta: GxtbOnsiteExchangeSourceTensors,
    pub charge_eq155_lambda: Array3<Real>,
    pub magnetization_eq155_lambda: Array3<Real>,
}

/// Explicit output views for the recovered finite `get_gons` store block.
///
/// These are intentionally named after the reviewed source-field stores, not
/// final BO/onsite-RI descriptors. The final descriptor aliases are still
/// resolved by the surrounding `get_kfock` wiring.
#[cfg(feature = "gxtb-audit")]
pub struct GxtbGetGonsOutputViewsMut<'a> {
    pub scaled_auxiliary_complement: ArrayViewMut2<'a, Real>,
    pub negative_scaled_lhs_auxiliary: ArrayViewMut2<'a, Real>,
    pub normalized_scaled_auxiliary_complement: Option<ArrayViewMut2<'a, Real>>,
    pub normalized_negative_scaled_lhs_auxiliary: Option<ArrayViewMut2<'a, Real>>,
}


/// Descriptor pointer binding recovered from the x64 `get_gons` worker call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbGetGonsWorkerPointerBinding {
    pub descriptor: &'static str,
    pub local: &'static str,
    pub pointer_type: &'static str,
}

/// Scalar literal recovered from the x64 `get_gons` worker body.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbGetGonsScalarConstant {
    pub hex: &'static str,
    pub value: Real,
    pub label: &'static str,
}

/// Wrapper-level contract for the decompiled finite `get_gons` helper.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbGetGonsWrapperContract {
    pub worker: &'static str,
    pub output_descriptors: &'static [&'static str],
    pub zeroed_descriptors: &'static [&'static str],
    pub worker_pointer_bindings: &'static [GxtbGetGonsWorkerPointerBinding],
    pub scalar_constants: &'static [GxtbGetGonsScalarConstant],
}





/// Source memory load recovered from the x64 `get_gons` worker ASM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbGetGonsSourceLoad {
    pub name: &'static str,
    pub value_register: &'static str,
    pub base_register: &'static str,
    pub index_register: &'static str,
    /// Immediate stack/local origin of the source base register before the load.
    ///
    /// As with store destinations, this is decompiler evidence for later
    /// descriptor aliasing, not a final onsite-RI/BO chemistry label.
    pub base_origin: &'static str,
    /// Immediate arithmetic origin of the source index register before the load.
    pub index_origin: &'static str,
    pub evidence_lines: &'static [usize],
}

/// Store destination recovered from the x64 `get_gons` worker ASM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbGetGonsStoreDestination {
    pub name: &'static str,
    pub value_register: &'static str,
    pub base_register: &'static str,
    pub index_register: &'static str,
    /// Immediate stack/local origin of the base register before the store.
    ///
    /// This is a decompiler audit aid for assigning SI Eq. 154-156 source
    /// fields to the final onsite-RI/BO descriptors. It deliberately remains a
    /// register-level origin, not a chemical descriptor label.
    pub base_origin: &'static str,
    /// Immediate arithmetic origin of the index register before the store.
    pub index_origin: &'static str,
    pub evidence_lines: &'static [usize],
}

#[cfg(feature = "gxtb-audit")]
const GXTB_GET_GONS_OUTPUT_DESCRIPTORS: [&str; 4] = ["arg_10h", "arg_18h", "arg_20h", "arg_28h"];

#[cfg(feature = "gxtb-audit")]
const GXTB_GET_GONS_WORKER_POINTER_BINDINGS: [GxtbGetGonsWorkerPointerBinding; 4] = [
    GxtbGetGonsWorkerPointerBinding {
        descriptor: "arg_10h",
        local: "piVar4",
        pointer_type: "int32_t **",
    },
    GxtbGetGonsWorkerPointerBinding {
        descriptor: "arg_18h",
        local: "puVar51",
        pointer_type: "uint64_t **",
    },
    GxtbGetGonsWorkerPointerBinding {
        descriptor: "arg_20h",
        local: "piVar11",
        pointer_type: "int64_t **",
    },
    GxtbGetGonsWorkerPointerBinding {
        descriptor: "arg_28h",
        local: "piVar52",
        pointer_type: "int64_t **",
    },
];

#[cfg(feature = "gxtb-audit")]
const GXTB_GET_GONS_SCALAR_CONSTANTS: [GxtbGetGonsScalarConstant; 2] = [
    GxtbGetGonsScalarConstant {
        hex: "0x3fe0000000000000",
        value: 0.5,
        label: "positive half",
    },
    GxtbGetGonsScalarConstant {
        hex: "0xbfe0000000000000",
        value: -0.5,
        label: "negative half",
    },
];

#[cfg(feature = "gxtb-audit")]
const GXTB_GET_GONS_WRAPPER_CONTRACT: GxtbGetGonsWrapperContract = GxtbGetGonsWrapperContract {
    worker: "fcn.0804d862",
    output_descriptors: &GXTB_GET_GONS_OUTPUT_DESCRIPTORS,
    zeroed_descriptors: &GXTB_GET_GONS_OUTPUT_DESCRIPTORS,
    worker_pointer_bindings: &GXTB_GET_GONS_WORKER_POINTER_BINDINGS,
    scalar_constants: &GXTB_GET_GONS_SCALAR_CONSTANTS,
};










/// Reviewed x64 wrapper contract for `get_gons`.
///
/// This mirrors
/// `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.json`
/// `get_gons`: the wrapper zeroes `arg_10h`, `arg_18h`, `arg_20h`, and
/// `arg_28h`, then calls `fcn.0804d862` with those four descriptors bound to
/// the recovered local pointer variables. The descriptor-to-chemistry mapping
/// remains intentionally unresolved; this API records only the reviewed
/// decompile contract that future safe Rust source-field wiring must preserve.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_gons_wrapper_contract() -> &'static GxtbGetGonsWrapperContract {
    &GXTB_GET_GONS_WRAPPER_CONTRACT
}




/// Differentiate SI Eq.155/159 with both Eq.156 charge-source and Lambda0 coordinate terms.
///
/// The live tensor is
///
/// `Lambda_live[t,s,A] = alpha * Lambda0[t,s,A] * (1 - kq[s,A] * q[t,s,A])`.
///
/// The full descriptor differential used by the coordinate-gradient assembly is
///
/// `d Lambda_live = alpha*dLambda0*(1-kq*q) - alpha*Lambda0*kq*dq`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_ofx_eq155_get_gons_onecenter_tensor_derivative_from_charge_source_and_lambda0_derivatives(
    structure: &Structure,
    basis: &BasisSet,
    charge_source_window: ArrayView3<'_, Real>,
    charge_source_window_derivative: ArrayView3<'_, Real>,
    lambda0_derivative: ArrayView3<'_, Real>,
) -> Result<GxtbOnsiteExchangeSourceTensorDerivative> {
    let lambda0 = gxtb_fock_onecenter_exchange_tensor_from_tables(structure, basis)?;
    let expected_shape = lambda0.dim();
    if charge_source_window.dim() != expected_shape
        || charge_source_window_derivative.dim() != expected_shape
        || lambda0_derivative.dim() != expected_shape
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB SI Eq.155/159 full derivative shapes must all match Lambda0 {:?}, got q={:?} dq={:?} dLambda0={:?}",
            expected_shape,
            charge_source_window.dim(),
            charge_source_window_derivative.dim(),
            lambda0_derivative.dim()
        )));
    }

    let charge_exchange_scale = gxtb_fock_charge_exchange_scaling_by_atom_shell(basis)?;
    let mut source_charge_scaled_lambda_derivative = Array3::<Real>::zeros(expected_shape);
    let mut negative_lambda_charge_derivative_differential = Array3::<Real>::zeros(expected_shape);
    let mut normalized_charge_scaled_lambda_derivative = Array3::<Real>::zeros(expected_shape);
    let mut normalized_negative_lambda_charge_derivative_differential =
        Array3::<Real>::zeros(expected_shape);

    for atom in 0..structure.natoms {
        let shell_start = basis.ish_at[atom];
        let nlocal = basis.nsh_at[atom];
        for local_source in 0..nlocal {
            let source_shell = shell_start + local_source;
            let angular = gxtb_get_gons_shell_angular_momentum(basis, source_shell)?;
            // The x64 worker jumps over normalized stores for l=0. The full
            // derivative keeps those zero-initialized destinations zero.
            let normalization = gxtb_onsite_exchange_angular_normalization(angular);
            let kq = charge_exchange_scale[[local_source, atom]];
            if !kq.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB SI Eq.155/159 full derivative pg_fock_kq({local_source},{atom}) must be finite, got {kq}"
                )));
            }
            for local_target in 0..nlocal {
                let fixed_lambda0 = lambda0[[local_target, local_source, atom]];
                let q = charge_source_window[[local_target, local_source, atom]];
                let dq = charge_source_window_derivative[[local_target, local_source, atom]];
                let dlambda0 = lambda0_derivative[[local_target, local_source, atom]];
                if !fixed_lambda0.is_finite()
                    || !q.is_finite()
                    || !dq.is_finite()
                    || !dlambda0.is_finite()
                {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB SI Eq.155/159 full derivative invalid slot ({local_target},{local_source},{atom}): Lambda0={fixed_lambda0}, q={q}, dq={dq}, dLambda0={dlambda0}"
                    )));
                }

                let source_factor = 1.0 - kq * q;
                let value = GXTB_MFX_FOCK_EXCHANGE_FRACTION * dlambda0 * source_factor
                    - GXTB_MFX_FOCK_EXCHANGE_FRACTION * fixed_lambda0 * kq * dq;
                let negative_value = -GXTB_MFX_FOCK_EXCHANGE_FRACTION * kq * dlambda0;
                if !value.is_finite() || !negative_value.is_finite() {
                    return Err(Error::Numerical(format!(
                        "g-xTB SI Eq.155/159 full derivative result invalid at ({local_target},{local_source},{atom}): dLambda={value}, dNegative={negative_value}"
                    )));
                }
                source_charge_scaled_lambda_derivative[[local_target, local_source, atom]] = value;
                negative_lambda_charge_derivative_differential
                    [[local_target, local_source, atom]] = negative_value;
                if let Some(normalization) = normalization {
                    normalized_charge_scaled_lambda_derivative
                        [[local_target, local_source, atom]] = value * normalization;
                    normalized_negative_lambda_charge_derivative_differential
                        [[local_target, local_source, atom]] = negative_value * normalization;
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

/// Build unrestricted α/β SI Eq.155/159 one-center tensors from source windows.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_ofx_eq155_get_gons_spin_resolved_onecenter_tensors_from_charge_source_windows(
    structure: &Structure,
    basis: &BasisSet,
    alpha_charge_source_window: ArrayView3<'_, Real>,
    beta_charge_source_window: ArrayView3<'_, Real>,
) -> Result<GxtbOfxEq155SpinResolvedGetGonsOnecenterTensors> {
    if alpha_charge_source_window.dim() != beta_charge_source_window.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB SI Eq.155/159 spin-resolved charge-source windows differ: {:?} vs {:?}",
            alpha_charge_source_window.dim(),
            beta_charge_source_window.dim()
        )));
    }

    let alpha = gxtb_onsite_source_tensors_from_charge_window(
        structure,
        basis,
        alpha_charge_source_window,
    )?;
    let beta =
        gxtb_onsite_source_tensors_from_charge_window(structure, basis, beta_charge_source_window)?;
    let charge_eq155_lambda =
        &alpha.source_charge_scaled_lambda + &beta.source_charge_scaled_lambda;
    let magnetization_eq155_lambda =
        &alpha.source_charge_scaled_lambda - &beta.source_charge_scaled_lambda;

    Ok(GxtbOfxEq155SpinResolvedGetGonsOnecenterTensors {
        alpha,
        beta,
        charge_eq155_lambda,
        magnetization_eq155_lambda,
    })
}

/// Build one-center SI Eq.155/159 tensors through the recovered `get_gons` store block.
///
/// This is the tensor-level producer used by the K-Fock replay path. It keeps the
/// printed Eq.155 `Lambda0` table fixed and applies the live charge-channel
/// shell source through [`gxtb_onsite_exchange_column_fields`], preserving
/// the recovered `get_gons` normalized-output branch for `l > 0`.
///
/// This function is intentionally a compatibility lowering:
///
/// `q_source[target_shell, source_shell, atom] := q_shell[source_shell]`.
///
/// The paper-led Eq.156 producer should call
/// [`gxtb_onsite_source_tensors_from_charge_window`]
/// directly so target-shell resolution is not lost.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges(
    structure: &Structure,
    basis: &BasisSet,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<GxtbOnsiteExchangeSourceTensors> {
    if shell_charges.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB SI Eq.155/159 get_gons one-center tensors need {} shell charges, got {}",
            basis.nsh,
            shell_charges.len()
        )));
    }
    for (shell, &charge) in shell_charges.iter().enumerate() {
        if !charge.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB SI Eq.155/159 get_gons shell charge {shell} must be finite, got {charge}"
            )));
        }
    }

    let lambda0 = gxtb_fock_onecenter_exchange_tensor_from_tables(structure, basis)?;
    let shape = lambda0.dim();
    let mut charge_source_window = Array3::<Real>::zeros(shape);
    for atom in 0..structure.natoms {
        let shell_start = basis.ish_at[atom];
        let nlocal = basis.nsh_at[atom];
        for local_source in 0..nlocal {
            let source_shell = shell_start + local_source;
            let q_shell = shell_charges[source_shell];
            for local_target in 0..nlocal {
                charge_source_window[[local_target, local_source, atom]] = q_shell;
            }
        }
    }

    gxtb_onsite_source_tensors_from_charge_window(structure, basis, charge_source_window.view())
}

/// Write the recovered finite `get_gons` source fields into explicit outputs.
///
/// The x64 worker stores the two unnormalized fields for all angular momenta
/// and stores the two normalized fields only on the `l > 0` branch. This helper
/// ports only that safe write boundary. Callers still own descriptor aliasing
/// to final BO/onsite-RI chemistry and must zero any wrapper outputs before
/// calling, matching the recovered `get_gons` wrapper contract.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_gons_write_completed_source_fields(
    fields: &GxtbOnsiteExchangeNormalizedFields,
    mut outputs: GxtbGetGonsOutputViewsMut<'_>,
) -> Result<()> {
    let shape = validate_gons_completed_field_shapes(fields)?;

    validate_gons_output_shape(
        "scaled_auxiliary_complement",
        outputs.scaled_auxiliary_complement.dim(),
        shape,
    )?;
    validate_gons_output_shape(
        "negative_scaled_lhs_auxiliary",
        outputs.negative_scaled_lhs_auxiliary.dim(),
        shape,
    )?;

    outputs
        .scaled_auxiliary_complement
        .assign(&fields.scaled_auxiliary_complement);
    outputs
        .negative_scaled_lhs_auxiliary
        .assign(&fields.negative_scaled_lhs_auxiliary);

    match (
        fields.normalized_scaled_auxiliary_complement.as_ref(),
        outputs.normalized_scaled_auxiliary_complement.as_mut(),
    ) {
        (Some(source), Some(target)) => {
            validate_gons_output_shape(
                "normalized_scaled_auxiliary_complement",
                target.dim(),
                shape,
            )?;
            target.assign(source);
        }
        (Some(_), None) => {
            return Err(Error::InvalidInput(
                "g-xTB get_gons l>0 normalized_scaled_auxiliary_complement output is missing"
                    .to_string(),
            ));
        }
        (None, _) => {}
    }

    match (
        fields.normalized_negative_scaled_lhs_auxiliary.as_ref(),
        outputs.normalized_negative_scaled_lhs_auxiliary.as_mut(),
    ) {
        (Some(source), Some(target)) => {
            validate_gons_output_shape(
                "normalized_negative_scaled_lhs_auxiliary",
                target.dim(),
                shape,
            )?;
            target.assign(source);
        }
        (Some(_), None) => {
            return Err(Error::InvalidInput(
                "g-xTB get_gons l>0 normalized_negative_scaled_lhs_auxiliary output is missing"
                    .to_string(),
            ));
        }
        (None, _) => {}
    }

    Ok(())
}

/// Zero the recovered `get_gons` outputs and apply the reviewed store block.
///
/// The decompiled wrapper zeroes all four output descriptors before calling the
/// worker. This helper combines that wrapper behavior with
/// [`gxtb_get_gons_write_completed_source_fields`], so the `l=0` normalized
/// outputs remain zero when the worker skips their stores.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_gons_zero_and_write_completed_source_fields(
    fields: &GxtbOnsiteExchangeNormalizedFields,
    mut outputs: GxtbGetGonsOutputViewsMut<'_>,
) -> Result<()> {
    let shape = validate_gons_completed_field_shapes(fields)?;
    validate_gons_output_shape(
        "scaled_auxiliary_complement",
        outputs.scaled_auxiliary_complement.dim(),
        shape,
    )?;
    validate_gons_output_shape(
        "negative_scaled_lhs_auxiliary",
        outputs.negative_scaled_lhs_auxiliary.dim(),
        shape,
    )?;
    if let Some(target) = outputs.normalized_scaled_auxiliary_complement.as_ref() {
        validate_gons_output_shape(
            "normalized_scaled_auxiliary_complement",
            target.dim(),
            shape,
        )?;
    }
    if let Some(target) = outputs.normalized_negative_scaled_lhs_auxiliary.as_ref() {
        validate_gons_output_shape(
            "normalized_negative_scaled_lhs_auxiliary",
            target.dim(),
            shape,
        )?;
    }
    if fields.normalized_scaled_auxiliary_complement.is_some()
        && outputs.normalized_scaled_auxiliary_complement.is_none()
    {
        return Err(Error::InvalidInput(
            "g-xTB get_gons l>0 normalized_scaled_auxiliary_complement output is missing"
                .to_string(),
        ));
    }
    if fields.normalized_negative_scaled_lhs_auxiliary.is_some()
        && outputs.normalized_negative_scaled_lhs_auxiliary.is_none()
    {
        return Err(Error::InvalidInput(
            "g-xTB get_gons l>0 normalized_negative_scaled_lhs_auxiliary output is missing"
                .to_string(),
        ));
    }

    outputs.scaled_auxiliary_complement.fill(0.0);
    outputs.negative_scaled_lhs_auxiliary.fill(0.0);
    if let Some(target) = outputs.normalized_scaled_auxiliary_complement.as_mut() {
        target.fill(0.0);
    }
    if let Some(target) = outputs.normalized_negative_scaled_lhs_auxiliary.as_mut() {
        target.fill(0.0);
    }

    gxtb_get_gons_write_completed_source_fields(fields, outputs)
}

#[cfg(feature = "gxtb-audit")]
fn validate_gons_completed_field_shapes(
    fields: &GxtbOnsiteExchangeNormalizedFields,
) -> Result<(usize, usize)> {
    let shape = fields.scaled_auxiliary_complement.dim();
    if fields.negative_scaled_lhs_auxiliary.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons completed fields need matching source shapes, got {:?} and {:?}",
            shape,
            fields.negative_scaled_lhs_auxiliary.dim()
        )));
    }
    if let Some(source) = fields.normalized_scaled_auxiliary_complement.as_ref() {
        if source.dim() != shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_gons normalized_scaled_auxiliary_complement source needs shape {:?}, got {:?}",
                shape,
                source.dim()
            )));
        }
    }
    if let Some(source) = fields.normalized_negative_scaled_lhs_auxiliary.as_ref() {
        if source.dim() != shape {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_gons normalized_negative_scaled_lhs_auxiliary source needs shape {:?}, got {:?}",
                shape,
                source.dim()
            )));
        }
    }
    Ok(shape)
}

#[cfg(feature = "gxtb-audit")]
fn validate_gons_output_shape(
    label: &str,
    actual: (usize, usize),
    expected: (usize, usize),
) -> Result<()> {
    if actual != expected {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons {label} output needs shape {:?}, got {:?}",
            expected, actual
        )));
    }
    Ok(())
}

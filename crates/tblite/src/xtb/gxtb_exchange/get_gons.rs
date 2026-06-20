/// Recovered source products from the closed finite `get_gons` worker.
///
/// The x64 worker `fcn.0804d862` loads one scalar from the second wrapper
/// argument, forms `+0.5 * scale` and `-0.5 * scale`, then the reviewed
/// arithmetic fragments multiply the `var_100h` source by the positive
/// half-scale and by a same-shaped `var_f8h` source. The decompile truncates
/// before the destination stores, so this type deliberately exposes only those
/// verified local products; the caller must still attach the paper-level
/// onsite-RI/BO meaning before contributing anything to the Fock matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbGetGonsSourceProducts {
    pub positive_half_scale: Real,
    pub negative_half_scale: Real,
    pub lhs_times_positive_half: Array2<Real>,
    pub lhs_times_rhs: Array2<Real>,
}

/// Completed scalar source fields recovered from the closed `get_gons` worker.
///
/// These arrays correspond to the first scalar store sequence after the local
/// `lhs_times_positive_half` and `lhs_times_rhs` products. The normalized
/// arrays are present only for `l>0`, matching the x64 branch that skips the
/// post-normalization stores for `s` functions.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbGetGonsCompletedSourceFields {
    pub source_products: GxtbGetGonsSourceProducts,
    pub scaled_auxiliary_complement: Array2<Real>,
    pub negative_scaled_lhs_auxiliary: Array2<Real>,
    pub normalized_scaled_auxiliary_complement: Option<Array2<Real>>,
    pub normalized_negative_scaled_lhs_auxiliary: Option<Array2<Real>>,
}

/// Explicit output views for the recovered finite `get_gons` store block.
///
/// These are intentionally named after the reviewed source-field stores, not
/// final BO/onsite-RI descriptors. The final descriptor aliases are still
/// resolved by the surrounding `get_kfock` wiring.
pub struct GxtbGetGonsOutputViewsMut<'a> {
    pub scaled_auxiliary_complement: ArrayViewMut2<'a, Real>,
    pub negative_scaled_lhs_auxiliary: ArrayViewMut2<'a, Real>,
    pub normalized_scaled_auxiliary_complement: Option<ArrayViewMut2<'a, Real>>,
    pub normalized_negative_scaled_lhs_auxiliary: Option<ArrayViewMut2<'a, Real>>,
}

/// Rust-like semantic operation emitted by the x64 `get_gons` slicer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbGetGonsSemanticOperation {
    pub name: &'static str,
    pub rust_expression: &'static str,
    pub evidence_lines: &'static [usize],
}

/// Descriptor pointer binding recovered from the x64 `get_gons` worker call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbGetGonsWorkerPointerBinding {
    pub descriptor: &'static str,
    pub local: &'static str,
    pub pointer_type: &'static str,
}

/// Scalar literal recovered from the x64 `get_gons` worker body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbGetGonsScalarConstant {
    pub hex: &'static str,
    pub value: Real,
    pub label: &'static str,
}

/// Wrapper-level contract for the decompiled finite `get_gons` helper.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbGetGonsWrapperContract {
    pub worker: &'static str,
    pub output_descriptors: &'static [&'static str],
    pub zeroed_descriptors: &'static [&'static str],
    pub worker_pointer_bindings: &'static [GxtbGetGonsWorkerPointerBinding],
    pub scalar_constants: &'static [GxtbGetGonsScalarConstant],
}

/// Source memory load recovered from the x64 `get_gons` worker ASM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

const GXTB_GET_GONS_OUTPUT_DESCRIPTORS: [&str; 4] = ["arg_10h", "arg_18h", "arg_20h", "arg_28h"];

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

const GXTB_GET_GONS_WRAPPER_CONTRACT: GxtbGetGonsWrapperContract = GxtbGetGonsWrapperContract {
    worker: "fcn.0804d862",
    output_descriptors: &GXTB_GET_GONS_OUTPUT_DESCRIPTORS,
    zeroed_descriptors: &GXTB_GET_GONS_OUTPUT_DESCRIPTORS,
    worker_pointer_bindings: &GXTB_GET_GONS_WORKER_POINTER_BINDINGS,
    scalar_constants: &GXTB_GET_GONS_SCALAR_CONSTANTS,
};

const GXTB_GET_GONS_SOURCE_LOADS: [GxtbGetGonsSourceLoad; 3] = [
    GxtbGetGonsSourceLoad {
        name: "lhs_source",
        value_register: "xmm13",
        base_register: "rdx",
        index_register: "rsi",
        base_origin: "var_38h",
        index_origin: "var_90h * rax",
        evidence_lines: &[562],
    },
    GxtbGetGonsSourceLoad {
        name: "rhs_source",
        value_register: "xmm19",
        base_register: "rdi",
        index_register: "r8",
        base_origin: "var_c0h",
        index_origin: "var_98h * rax",
        evidence_lines: &[563],
    },
    GxtbGetGonsSourceLoad {
        name: "auxiliary_source",
        value_register: "xmm16",
        base_register: "r11",
        index_register: "r12",
        base_origin: "var_b8h",
        index_origin: "(r9 + r10) * rax",
        evidence_lines: &[573],
    },
];

const GXTB_GET_GONS_STORE_DESTINATIONS: [GxtbGetGonsStoreDestination; 4] = [
    GxtbGetGonsStoreDestination {
        name: "scaled_auxiliary_complement",
        value_register: "xmm19",
        base_register: "r15",
        index_register: "rdx",
        base_origin: "var_a8h",
        index_origin: "(r13 + r14) * rax",
        evidence_lines: &[582],
    },
    GxtbGetGonsStoreDestination {
        name: "negative_scaled_lhs_auxiliary",
        value_register: "xmm15",
        base_register: "r8",
        index_register: "r9",
        base_origin: "var_f8h",
        index_origin: "((rsi + rdi) + var_70h) * rax",
        evidence_lines: &[583],
    },
    GxtbGetGonsStoreDestination {
        name: "normalized_scaled_auxiliary_complement",
        value_register: "xmm16",
        base_register: "rsi",
        index_register: "rdi",
        base_origin: "var_a0h",
        index_origin: "rax * var_108h",
        evidence_lines: &[597],
    },
    GxtbGetGonsStoreDestination {
        name: "normalized_negative_scaled_lhs_auxiliary",
        value_register: "xmm15",
        base_register: "rax",
        index_register: "r10",
        base_origin: "var_118h",
        index_origin: "(r8 + r9) * rax",
        evidence_lines: &[601],
    },
];

const GXTB_GET_GONS_SEMANTIC_OPERATIONS: [GxtbGetGonsSemanticOperation; 9] = [
    GxtbGetGonsSemanticOperation {
        name: "positive_half_scale",
        rust_expression: "let positive_half_scale = 0.5 * scale;",
        evidence_lines: &[201],
    },
    GxtbGetGonsSemanticOperation {
        name: "negative_half_scale",
        rust_expression: "let negative_half_scale = -0.5 * scale;",
        evidence_lines: &[203],
    },
    GxtbGetGonsSemanticOperation {
        name: "lhs_times_positive_half",
        rust_expression:
            "lhs_times_positive_half[(row, col)] = lhs[(row, col)] * positive_half_scale;",
        evidence_lines: &[316, 348],
    },
    GxtbGetGonsSemanticOperation {
        name: "lhs_times_rhs",
        rust_expression: "lhs_times_rhs[(row, col)] = lhs[(row, col)] * rhs[(row, col)];",
        evidence_lines: &[319, 345],
    },
    GxtbGetGonsSemanticOperation {
        name: "scaled_auxiliary_complement",
        rust_expression: "scaled_auxiliary_complement[(row, col)] = (-scaled_auxiliary).mul_add(lhs_times_rhs[(row, col)], scaled_auxiliary);",
        evidence_lines: &[563, 573, 577, 579, 582],
    },
    GxtbGetGonsSemanticOperation {
        name: "negative_scaled_lhs_auxiliary",
        rust_expression: "negative_scaled_lhs_auxiliary[(row, col)] = -2.0 * (lhs_times_positive_half[(row, col)] * auxiliary[(row, col)]);",
        evidence_lines: &[564, 573, 576, 578, 580, 583],
    },
    GxtbGetGonsSemanticOperation {
        name: "angular_normalization",
        rust_expression:
            "let angular_normalization = 1.0 / (4.0 * angular_momentum as Real + 2.0);",
        evidence_lines: &[587, 588, 589],
    },
    GxtbGetGonsSemanticOperation {
        name: "normalized_scaled_auxiliary_complement",
        rust_expression: "normalized_scaled_auxiliary_complement[(row, col)] = scaled_auxiliary_complement[(row, col)] * angular_normalization;",
        evidence_lines: &[595, 597],
    },
    GxtbGetGonsSemanticOperation {
        name: "normalized_negative_scaled_lhs_auxiliary",
        rust_expression: "normalized_negative_scaled_lhs_auxiliary[(row, col)] = negative_scaled_lhs_auxiliary[(row, col)] * angular_normalization;",
        evidence_lines: &[596, 601],
    },
];

/// Reviewed x64 `get_gons` semantic operations from the generated slice report.
///
/// This mirrors
/// `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.json`
/// `get_gons.worker_semantic_operations`. Keeping the expressions and evidence
/// lines in production tests ties the safe Rust source-product helper to the
/// decompile -> semantic slice -> production-port pipeline without carrying raw
/// generated C into the crate.
pub fn gxtb_get_gons_semantic_operations() -> &'static [GxtbGetGonsSemanticOperation] {
    &GXTB_GET_GONS_SEMANTIC_OPERATIONS
}

/// Reviewed x64 wrapper contract for `get_gons`.
///
/// This mirrors
/// `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.json`
/// `get_gons`: the wrapper zeroes `arg_10h`, `arg_18h`, `arg_20h`, and
/// `arg_28h`, then calls `fcn.0804d862` with those four descriptors bound to
/// the recovered local pointer variables. The descriptor-to-chemistry mapping
/// remains intentionally unresolved; this API records only the reviewed
/// decompile contract that future safe Rust source-field wiring must preserve.
pub fn gxtb_get_gons_wrapper_contract() -> &'static GxtbGetGonsWrapperContract {
    &GXTB_GET_GONS_WRAPPER_CONTRACT
}

/// Reviewed x64 source loads for the first recovered `get_gons` ASM block.
///
/// These are the three memory operands feeding the scalar sequence that later
/// stores `scaled_auxiliary_complement` and
/// `negative_scaled_lhs_auxiliary`. The names match the safe Rust source-field
/// helper inputs and remain register-origin metadata until the wrapper output
/// descriptors are assigned to final BO/onsite-RI chemistry.
pub fn gxtb_get_gons_source_loads() -> &'static [GxtbGetGonsSourceLoad] {
    &GXTB_GET_GONS_SOURCE_LOADS
}

/// Reviewed x64 store destinations for the first recovered `get_gons` ASM block.
///
/// These records are intentionally register-level. They connect the safe Rust
/// source arrays in [`gxtb_get_gons_completed_source_fields`] to the ASM store
/// instructions, but they do not assign the four stores to BO/onsite-RI
/// chemistry descriptors yet. That final mapping depends on unresolved Fortran
/// descriptor aliases around the wrapper output arguments.
pub fn gxtb_get_gons_store_destinations() -> &'static [GxtbGetGonsStoreDestination] {
    &GXTB_GET_GONS_STORE_DESTINATIONS
}

/// Angular post-normalization recovered from the closed x64 `get_gons` worker.
///
/// The assembly branch after the first source-product stores tests the local
/// angular momentum and jumps over this division for `l=0`. For `l>0`, it
/// evaluates `1/(4*l + 2)` before writing the additional normalized source
/// descriptors. The destination meaning is still decompile-gated, so this
/// helper exposes only the verified scalar factor.
pub fn gxtb_get_gons_angular_normalization(angular_momentum: usize) -> Option<Real> {
    (angular_momentum > 0).then_some(1.0 / (4.0 * angular_momentum as Real + 2.0))
}

pub fn gxtb_get_gons_source_products(
    lhs: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
    scale: Real,
) -> Result<GxtbGetGonsSourceProducts> {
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

    Ok(GxtbGetGonsSourceProducts {
        positive_half_scale,
        negative_half_scale,
        lhs_times_positive_half,
        lhs_times_rhs,
    })
}

pub fn gxtb_get_gons_completed_source_fields(
    lhs: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
    auxiliary: ArrayView2<'_, Real>,
    angular_momentum: usize,
    scale: Real,
) -> Result<GxtbGetGonsCompletedSourceFields> {
    if lhs.dim() != auxiliary.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons completed fields need same-shaped lhs/auxiliary matrices, got {:?} and {:?}",
            lhs.dim(),
            auxiliary.dim()
        )));
    }

    let source_products = gxtb_get_gons_source_products(lhs, rhs, scale)?;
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

    let angular_normalization = gxtb_get_gons_angular_normalization(angular_momentum);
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

    Ok(GxtbGetGonsCompletedSourceFields {
        source_products,
        scaled_auxiliary_complement,
        negative_scaled_lhs_auxiliary,
        normalized_scaled_auxiliary_complement,
        normalized_negative_scaled_lhs_auxiliary,
    })
}

/// Write the recovered finite `get_gons` source fields into explicit outputs.
///
/// The x64 worker stores the two unnormalized fields for all angular momenta
/// and stores the two normalized fields only on the `l > 0` branch. This helper
/// ports only that safe write boundary. Callers still own descriptor aliasing
/// to final BO/onsite-RI chemistry and must zero any wrapper outputs before
/// calling, matching the recovered `get_gons` wrapper contract.
pub fn gxtb_get_gons_write_completed_source_fields(
    fields: &GxtbGetGonsCompletedSourceFields,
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
pub fn gxtb_get_gons_zero_and_write_completed_source_fields(
    fields: &GxtbGetGonsCompletedSourceFields,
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

fn validate_gons_completed_field_shapes(
    fields: &GxtbGetGonsCompletedSourceFields,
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

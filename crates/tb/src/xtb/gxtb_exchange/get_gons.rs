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

/// Compatibility scalar fields for one source column of the recovered `get_gons` path.
///
/// The released producer is symmetric in the target and source shell charge
/// responses. This lower-level type is retained for tests of the finite scalar
/// store primitive, but it is not the exact rank-3/rank-2 cache contract. Use
/// [`gxtb_get_gons_released_cache_fields_from_shell_charges`] for production
/// replay of `cache+0x1a0`, `cache+0x290`, `cache+0x218`, and `cache+0x2f0`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOfxEq155ChargeScaledLambdaFields {
    pub source_products: GxtbGetGonsSourceProducts,
    pub eq155_charge_scaled_lambda: Array2<Real>,
    pub eq159_negative_charge_derivative_lambda: Array2<Real>,
    pub eq159_normalized_charge_scaled_lambda: Option<Array2<Real>>,
    pub eq159_normalized_negative_charge_derivative_lambda: Option<Array2<Real>>,
}

/// Legacy rank-3 source-window lowering retained for recovery diagnostics.
///
/// The released cache uses rank-3 full fields and rank-2 diagonal rotational
/// reductions. Consequently, the two `normalized_*` rank-3 tensors below are
/// not aliases of `cache+0x290` or `cache+0x2f0`. New code should use
/// [`GxtbGetGonsReleasedCacheFields`] instead.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOfxEq155GetGonsOnecenterTensors {
    pub eq155_charge_scaled_lambda: Array3<Real>,
    pub eq159_negative_charge_derivative_lambda: Array3<Real>,
    pub eq159_normalized_charge_scaled_lambda: Array3<Real>,
    pub eq159_normalized_negative_charge_derivative_lambda: Array3<Real>,
}

/// Exact four-output cache contract of the released `get_gons` worker.
///
/// The logical layouts are recovered from the active x86-64 worker:
///
/// * `cache_1a0_charge_scaled_lambda[t,s,A]` has shape
///   `(max_local_shells, max_local_shells, natoms)`;
/// * `cache_290_rotational_same_shell_scale[l,A]` has shape
///   `(max_local_shells, natoms)`;
/// * `cache_218_charge_derivative[t,s,r]` has shape
///   `(max_local_shells, max_local_shells, nshells)`, where `r` is the
///   differentiated global shell;
/// * `cache_2f0_rotational_same_shell_charge_derivative[l,r]` has shape
///   `(max_local_shells, nshells)`.
///
/// The two rank-2 outputs are diagonal `l=l'` reductions and are wrapper-zeroed
/// for `s` shells.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbGetGonsReleasedCacheFields {
    pub cache_1a0_charge_scaled_lambda: Array3<Real>,
    pub cache_290_rotational_same_shell_scale: Array2<Real>,
    pub cache_218_charge_derivative: Array3<Real>,
    pub cache_2f0_rotational_same_shell_charge_derivative: Array2<Real>,
}

/// First differential of the SI Eq.155/159 one-center tensor with respect to its source window.
///
/// The fixed table `Lambda0` and `pg_fock_kq` are held constant.  Only the
/// recovered Eq.156 source descriptor varies, giving
///
/// `d Lambda_live[t,s,A] = -alpha * Lambda0[t,s,A] * kq[s,A] * d q[t,s,A]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOfxEq155GetGonsOnecenterTensorDerivative {
    pub eq155_charge_scaled_lambda_derivative: Array3<Real>,
    pub eq159_negative_charge_derivative_lambda_derivative: Array3<Real>,
    pub eq159_normalized_charge_scaled_lambda_derivative: Array3<Real>,
    pub eq159_normalized_negative_charge_derivative_lambda_derivative: Array3<Real>,
}

/// Spin-resolved SI Eq.155/159 one-center tensors for unrestricted α/β densities.
///
/// Pure Fock exchange is same-spin, so the recovered onsite correction keeps the
/// α and β descriptors separate.  The `charge` and `magnetization` fields expose
/// the paper's charge/magnetization representation from SI Eq.119 without
/// collapsing the channel-specific `get_kfock` consumers.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOfxEq155SpinResolvedGetGonsOnecenterTensors {
    pub alpha: GxtbOfxEq155GetGonsOnecenterTensors,
    pub beta: GxtbOfxEq155GetGonsOnecenterTensors,
    pub charge_eq155_lambda: Array3<Real>,
    pub magnetization_eq155_lambda: Array3<Real>,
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

/// Register argument passed by x64 `get_onsite_kmatrix_` into `get_gons_`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbGetOnsiteKmatrixGetGonsRegisterArg {
    pub get_gons_arg: &'static str,
    pub x86_64_location: &'static str,
    pub source_expression: &'static str,
    pub producer_role: &'static str,
}

/// Stack argument passed by x64 `get_onsite_kmatrix_` into `get_gons_`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbGetOnsiteKmatrixGetGonsStackArg {
    pub get_gons_arg: &'static str,
    pub stack_offset: &'static str,
    pub source_expression: &'static str,
    pub producer_role: &'static str,
}

/// Rebased runtime descriptor built by x64 `get_onsite_kmatrix_`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbGetOnsiteKmatrixRuntimeDescriptorContract {
    pub data_offset: &'static str,
    pub stride_offset: &'static str,
    pub lower_bound_offset: &'static str,
    pub upper_bound_offset: &'static str,
    pub rebased_pointer_expression: &'static str,
    pub descriptor_stack_local: &'static str,
    pub paper_role: &'static str,
    pub construction: &'static str,
    pub producer_equations: &'static [&'static str],
}

/// x64 producer boundary for the live onsite-FX `x6` descriptor.
///
/// The reviewed public wrapper does not fill `cache+0x1a0` in `get_kfock`
/// itself. It constructs the first `get_gons_` output from fixed exchange
/// object slots and a runtime descriptor built from its third argument, then
/// `get_kfock` consumes that first output as the onsite-FX `x6` operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbGetOnsiteKmatrixGetGonsCallContract {
    pub wrapper_symbol: &'static str,
    pub wrapper_x64_address: &'static str,
    pub callee_symbol: &'static str,
    pub exchange_object_source: &'static str,
    pub register_args: &'static [GxtbGetOnsiteKmatrixGetGonsRegisterArg],
    pub stack_args: &'static [GxtbGetOnsiteKmatrixGetGonsStackArg],
    pub runtime_descriptor: GxtbGetOnsiteKmatrixRuntimeDescriptorContract,
    pub onsite_fx_x6_output: &'static str,
    pub fixed_lambda0_slot: &'static str,
    pub charge_exchange_scale_slot: &'static str,
    pub paper_shape_constraints: &'static [&'static str],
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

const GXTB_GET_ONSITE_KMATRIX_REGISTER_ARGS: [GxtbGetOnsiteKmatrixGetGonsRegisterArg; 6] = [
    GxtbGetOnsiteKmatrixGetGonsRegisterArg {
        get_gons_arg: "arg1",
        x86_64_location: "rdi",
        source_expression: "get_onsite_kmatrix_ arg2",
        producer_role: "basis/shell index descriptor",
    },
    GxtbGetOnsiteKmatrixGetGonsRegisterArg {
        get_gons_arg: "arg2",
        x86_64_location: "rsi",
        source_expression: "exchange_fock + 0x58",
        producer_role: "object shell metadata descriptor",
    },
    GxtbGetOnsiteKmatrixGetGonsRegisterArg {
        get_gons_arg: "arg3",
        x86_64_location: "rdx",
        source_expression: "exchange_fock + 0xe8",
        producer_role: "object auxiliary source descriptor",
    },
    GxtbGetOnsiteKmatrixGetGonsRegisterArg {
        get_gons_arg: "arg4",
        x86_64_location: "rcx",
        source_expression: "exchange_fock + 0x208",
        producer_role: "fixed Eq.155 Lambda0 onecenter table",
    },
    GxtbGetOnsiteKmatrixGetGonsRegisterArg {
        get_gons_arg: "arg5",
        x86_64_location: "r8",
        source_expression: "exchange_fock + 0x30",
        producer_role: "MFX/OFX alpha scalar",
    },
    GxtbGetOnsiteKmatrixGetGonsRegisterArg {
        get_gons_arg: "arg6",
        x86_64_location: "r9",
        source_expression: "exchange_fock + 0x390",
        producer_role: "charge-exchange scaling descriptor pg_fock_kq",
    },
];

const GXTB_GET_ONSITE_KMATRIX_STACK_ARGS: [GxtbGetOnsiteKmatrixGetGonsStackArg; 5] = [
    GxtbGetOnsiteKmatrixGetGonsStackArg {
        get_gons_arg: "arg_8h",
        stack_offset: "rsp + 0x00",
        source_expression: "rebased descriptor from get_onsite_kmatrix_ arg3 + 0x308/0x338/0x358/0x360",
        producer_role: "charge-channel shell-charge scaling source for SI Eq.155/159 onsite-FX Lambda",
    },
    GxtbGetOnsiteKmatrixGetGonsStackArg {
        get_gons_arg: "arg_10h",
        stack_offset: "rsp + 0x08",
        source_expression: "cache + 0x1a0",
        producer_role: "rank-3 charge-scaled Lambda^q[t,s,A]",
    },
    GxtbGetOnsiteKmatrixGetGonsStackArg {
        get_gons_arg: "arg_18h",
        stack_offset: "rsp + 0x10",
        source_expression: "cache + 0x290",
        producer_role: "rank-2 l>0 diagonal rotational scale Lambda^q[l,l,A]/(4l+2); third onsite-RI source",
    },
    GxtbGetOnsiteKmatrixGetGonsStackArg {
        get_gons_arg: "arg_20h",
        stack_offset: "rsp + 0x18",
        source_expression: "cache + 0x218",
        producer_role: "rank-3 shell-charge derivative d Lambda^q[t,s,A] / d q_r",
    },
    GxtbGetOnsiteKmatrixGetGonsStackArg {
        get_gons_arg: "arg_28h",
        stack_offset: "rsp + 0x20",
        source_expression: "cache + 0x2f0",
        producer_role: "rank-2 l>0 derivative of the cache+0x290 rotational scale",
    },
];

const GXTB_GET_ONSITE_KMATRIX_PAPER_SHAPES: [&str; 3] = [
    "SI Eq.155 fixes Lambda_A,kappa,lambda = alpha * Lambda0_A,kappa,lambda",
    "SI Eq.156 defines the onsite-FX Ptilde source shape",
    "SI Eq.159 consumes Lambda-family onsite-FX source fields in the Fock builder",
];

const GXTB_GET_ONSITE_KMATRIX_RUNTIME_DESCRIPTOR_EQUATIONS: [&str; 3] = [
    "SI Eq.155 Lambda0 onecenter table remains fixed",
    "SI Eq.156/159 provide the onsite-FX shape consumed by the Fock builder",
    "x86 get_gons combines pg_fock_kq, q_shell, alpha, and Lambda0 into the live Lambda field",
];

const GXTB_GET_ONSITE_KMATRIX_GET_GONS_CALL_CONTRACT:
    GxtbGetOnsiteKmatrixGetGonsCallContract = GxtbGetOnsiteKmatrixGetGonsCallContract {
    wrapper_symbol: "tblite_exchange_fock_mp_get_onsite_kmatrix_",
    wrapper_x64_address: "0x1bfabf0",
    callee_symbol: "tblite_exchange_fock_mp_get_gons_",
    exchange_object_source: "*(get_onsite_kmatrix_ arg1)",
    register_args: &GXTB_GET_ONSITE_KMATRIX_REGISTER_ARGS,
    stack_args: &GXTB_GET_ONSITE_KMATRIX_STACK_ARGS,
    runtime_descriptor: GxtbGetOnsiteKmatrixRuntimeDescriptorContract {
        data_offset: "arg3 + 0x308",
        stride_offset: "arg3 + 0x338",
        lower_bound_offset: "arg3 + 0x358",
        upper_bound_offset: "arg3 + 0x360",
        rebased_pointer_expression: "(arg3 + 0x308) + (1 - *(arg3 + 0x360)) * *(arg3 + 0x358)",
        descriptor_stack_local: "rbp - 0x50",
        paper_role: "charge-channel shell-charge scaling source for SI Eq.155/159 onsite-FX Lambda",
        construction: "rebased charge-channel shell-charge descriptor passed to get_onsite_kmatrix_; \
         get_gons forms alpha*Lambda0*(1 - pg_fock_kq*q_shell)",
        producer_equations: &GXTB_GET_ONSITE_KMATRIX_RUNTIME_DESCRIPTOR_EQUATIONS,
    },
    onsite_fx_x6_output: "cache + 0x1a0",
    fixed_lambda0_slot: "exchange_fock + 0x208",
    charge_exchange_scale_slot: "exchange_fock + 0x390",
    paper_shape_constraints: &GXTB_GET_ONSITE_KMATRIX_PAPER_SHAPES,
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

/// Reviewed x64 `get_onsite_kmatrix_` producer call into `get_gons_`.
///
/// This is the binary boundary that produces the live onsite-FX `x6` descriptor
/// later consumed by `get_kfock` from `cache+0x1a0`. It keeps `Lambda0` fixed at
/// the Eq.155 table slot and records the separate runtime descriptor rebasing
/// that must be decoded before the Hadamard gate can be promoted.
pub fn gxtb_get_onsite_kmatrix_get_gons_call_contract(
) -> &'static GxtbGetOnsiteKmatrixGetGonsCallContract {
    &GXTB_GET_ONSITE_KMATRIX_GET_GONS_CALL_CONTRACT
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

/// Build the charge-scaled onsite-FX Lambda fields used by SI Eq. 159.
///
/// This is the paper-named form of the x86 `get_onsite_kmatrix_ -> get_gons_`
/// producer. `charge_exchange_scale` is the recovered `pg_fock_kq` input,
/// `onsite_shell_charge_source` is the runtime shell-charge descriptor, and
/// `lambda0` is the fixed SI Eq. 155 onecenter table. The live Lambda field is
/// therefore
///
/// `alpha * lambda0 * (1 - charge_exchange_scale * onsite_shell_charge_source)`.
pub fn gxtb_ofx_eq155_charge_scaled_lambda_fields(
    charge_exchange_scale: ArrayView2<'_, Real>,
    onsite_shell_charge_source: ArrayView2<'_, Real>,
    lambda0: ArrayView2<'_, Real>,
    angular_momentum: usize,
    exchange_fraction: Real,
) -> Result<GxtbOfxEq155ChargeScaledLambdaFields> {
    let fields = gxtb_get_gons_completed_source_fields(
        charge_exchange_scale,
        onsite_shell_charge_source,
        lambda0,
        angular_momentum,
        exchange_fraction,
    )?;

    Ok(GxtbOfxEq155ChargeScaledLambdaFields {
        source_products: fields.source_products,
        eq155_charge_scaled_lambda: fields.scaled_auxiliary_complement,
        eq159_negative_charge_derivative_lambda: fields.negative_scaled_lhs_auxiliary,
        eq159_normalized_charge_scaled_lambda: fields.normalized_scaled_auxiliary_complement,
        eq159_normalized_negative_charge_derivative_lambda: fields
            .normalized_negative_scaled_lhs_auxiliary,
    })
}

/// Build one-center SI Eq.155/159 tensors through the recovered `get_gons` store block.
///
/// This is the tensor-level producer used by the K-Fock replay path. It keeps the
/// printed Eq.155 `Lambda0` table fixed and applies the live charge-channel
/// shell source through [`gxtb_ofx_eq155_charge_scaled_lambda_fields`], preserving
/// the recovered `get_gons` normalized-output branch for `l > 0`.
/// Build one-center SI Eq.155/159 tensors from a target/source shell-pair source window.
///
/// This is the non-lossy `get_gons` handoff recovered for the onsite-FX
/// producer.  The source window is indexed as
/// `(local_target_shell, local_source_shell, atom)`, matching the same
/// orientation as the one-center `Lambda0` table.  Unlike the compatibility
/// shell-charge lowering below, this function preserves target-shell
/// resolution and therefore covers all atom-local shell topologies.
pub fn gxtb_ofx_eq155_get_gons_onecenter_tensors_from_charge_source_window(
    structure: &Structure,
    basis: &BasisSet,
    charge_source_window: ArrayView3<'_, Real>,
) -> Result<GxtbOfxEq155GetGonsOnecenterTensors> {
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
    let mut eq155_charge_scaled_lambda = Array3::<Real>::zeros(expected_shape);
    let mut eq159_negative_charge_derivative_lambda = Array3::<Real>::zeros(expected_shape);
    let mut eq159_normalized_charge_scaled_lambda = Array3::<Real>::zeros(expected_shape);
    let mut eq159_normalized_negative_charge_derivative_lambda =
        Array3::<Real>::zeros(expected_shape);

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

            let fields = gxtb_ofx_eq155_charge_scaled_lambda_fields(
                charge_exchange_column.view(),
                charge_source_column.view(),
                lambda0_column.view(),
                angular,
                GXTB_MFX_FOCK_EXCHANGE_FRACTION,
            )?;
            for local_target in 0..nlocal {
                eq155_charge_scaled_lambda[[local_target, local_source, atom]] =
                    fields.eq155_charge_scaled_lambda[[local_target, 0]];
                eq159_negative_charge_derivative_lambda[[local_target, local_source, atom]] =
                    fields.eq159_negative_charge_derivative_lambda[[local_target, 0]];
                if let Some(normalized) = fields.eq159_normalized_charge_scaled_lambda.as_ref() {
                    eq159_normalized_charge_scaled_lambda[[local_target, local_source, atom]] =
                        normalized[[local_target, 0]];
                }
                if let Some(normalized) = fields
                    .eq159_normalized_negative_charge_derivative_lambda
                    .as_ref()
                {
                    eq159_normalized_negative_charge_derivative_lambda
                        [[local_target, local_source, atom]] = normalized[[local_target, 0]];
                }
            }
        }
    }

    Ok(GxtbOfxEq155GetGonsOnecenterTensors {
        eq155_charge_scaled_lambda,
        eq159_negative_charge_derivative_lambda,
        eq159_normalized_charge_scaled_lambda,
        eq159_normalized_negative_charge_derivative_lambda,
    })
}

/// Build one-center SI Eq.155/159 tensors through the recovered `get_gons` store block.

/// Differentiate the SI Eq.155/159 `get_gons` one-center tensor source.
///
/// This is the gradient-side consumer of the Eq.156 overlap derivative.  The
/// derivative of the Eq.159 charge derivative field is zero here because
/// `-alpha * kq * Lambda0` is independent of the live Eq.156 source descriptor.
pub fn gxtb_ofx_eq155_get_gons_onecenter_tensor_derivative_from_charge_source_window_derivative(
    structure: &Structure,
    basis: &BasisSet,
    charge_source_window_derivative: ArrayView3<'_, Real>,
) -> Result<GxtbOfxEq155GetGonsOnecenterTensorDerivative> {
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
    let mut eq155_charge_scaled_lambda_derivative = Array3::<Real>::zeros(expected_shape);
    let eq159_negative_charge_derivative_lambda_derivative = Array3::<Real>::zeros(expected_shape);
    let mut eq159_normalized_charge_scaled_lambda_derivative =
        Array3::<Real>::zeros(expected_shape);
    let eq159_normalized_negative_charge_derivative_lambda_derivative =
        Array3::<Real>::zeros(expected_shape);

    for atom in 0..structure.natoms {
        let shell_start = basis.ish_at[atom];
        let nlocal = basis.nsh_at[atom];
        for local_source in 0..nlocal {
            let source_shell = shell_start + local_source;
            let angular = gxtb_get_gons_shell_angular_momentum(basis, source_shell)?;
            let normalization = gxtb_get_gons_angular_normalization(angular).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_gons has no normalization for angular momentum {angular}"
                ))
            })?;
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
                eq155_charge_scaled_lambda_derivative
                    [[local_target, local_source, atom]] = value;
                if normalization != 0.0 {
                    eq159_normalized_charge_scaled_lambda_derivative
                        [[local_target, local_source, atom]] = value * normalization;
                }
            }
        }
    }

    Ok(GxtbOfxEq155GetGonsOnecenterTensorDerivative {
        eq155_charge_scaled_lambda_derivative,
        eq159_negative_charge_derivative_lambda_derivative,
        eq159_normalized_charge_scaled_lambda_derivative,
        eq159_normalized_negative_charge_derivative_lambda_derivative,
    })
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
pub fn gxtb_ofx_eq155_get_gons_onecenter_tensor_derivative_from_charge_source_and_lambda0_derivatives(
    structure: &Structure,
    basis: &BasisSet,
    charge_source_window: ArrayView3<'_, Real>,
    charge_source_window_derivative: ArrayView3<'_, Real>,
    lambda0_derivative: ArrayView3<'_, Real>,
) -> Result<GxtbOfxEq155GetGonsOnecenterTensorDerivative> {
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
    let mut eq155_charge_scaled_lambda_derivative = Array3::<Real>::zeros(expected_shape);
    let mut eq159_negative_charge_derivative_lambda_derivative =
        Array3::<Real>::zeros(expected_shape);
    let mut eq159_normalized_charge_scaled_lambda_derivative =
        Array3::<Real>::zeros(expected_shape);
    let mut eq159_normalized_negative_charge_derivative_lambda_derivative =
        Array3::<Real>::zeros(expected_shape);

    for atom in 0..structure.natoms {
        let shell_start = basis.ish_at[atom];
        let nlocal = basis.nsh_at[atom];
        for local_source in 0..nlocal {
            let source_shell = shell_start + local_source;
            let angular = gxtb_get_gons_shell_angular_momentum(basis, source_shell)?;
            let normalization = gxtb_get_gons_angular_normalization(angular).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_gons has no normalization for angular momentum {angular}"
                ))
            })?;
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
                eq155_charge_scaled_lambda_derivative
                    [[local_target, local_source, atom]] = value;
                eq159_negative_charge_derivative_lambda_derivative
                    [[local_target, local_source, atom]] = negative_value;
                if normalization != 0.0 {
                    eq159_normalized_charge_scaled_lambda_derivative
                        [[local_target, local_source, atom]] = value * normalization;
                    eq159_normalized_negative_charge_derivative_lambda_derivative
                        [[local_target, local_source, atom]] = negative_value * normalization;
                }
            }
        }
    }

    Ok(GxtbOfxEq155GetGonsOnecenterTensorDerivative {
        eq155_charge_scaled_lambda_derivative,
        eq159_negative_charge_derivative_lambda_derivative,
        eq159_normalized_charge_scaled_lambda_derivative,
        eq159_normalized_negative_charge_derivative_lambda_derivative,
    })
}

/// Build unrestricted α/β SI Eq.155/159 one-center tensors from source windows.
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

    let alpha = gxtb_ofx_eq155_get_gons_onecenter_tensors_from_charge_source_window(
        structure,
        basis,
        alpha_charge_source_window,
    )?;
    let beta = gxtb_ofx_eq155_get_gons_onecenter_tensors_from_charge_source_window(
        structure,
        basis,
        beta_charge_source_window,
    )?;
    let charge_eq155_lambda =
        &alpha.eq155_charge_scaled_lambda + &beta.eq155_charge_scaled_lambda;
    let magnetization_eq155_lambda =
        &alpha.eq155_charge_scaled_lambda - &beta.eq155_charge_scaled_lambda;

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
/// shell source through [`gxtb_ofx_eq155_charge_scaled_lambda_fields`], preserving
/// the recovered `get_gons` normalized-output branch for `l > 0`.
///
/// This function is intentionally a compatibility lowering:
///
/// `q_source[target_shell, source_shell, atom] := q_shell[source_shell]`.
///
/// The paper-led Eq.156 producer should call
/// [`gxtb_ofx_eq155_get_gons_onecenter_tensors_from_charge_source_window`]
/// directly so target-shell resolution is not lost.
pub fn gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges(
    structure: &Structure,
    basis: &BasisSet,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<GxtbOfxEq155GetGonsOnecenterTensors> {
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

    gxtb_ofx_eq155_get_gons_onecenter_tensors_from_charge_source_window(
        structure,
        basis,
        charge_source_window.view(),
    )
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
pub fn gxtb_get_gons_released_cache_fields_from_shell_charges_with_exchange_fraction(
    structure: &Structure,
    basis: &BasisSet,
    shell_charges: ArrayView1<'_, Real>,
    exchange_fraction: Real,
) -> Result<GxtbGetGonsReleasedCacheFields> {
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

    let lambda0 = gxtb_fock_onecenter_exchange_tensor_from_tables(structure, basis)?;
    let charge_exchange_scale = gxtb_fock_charge_exchange_scaling_by_atom_shell(basis)?;
    let (max_local_shells, _, natoms) = lambda0.dim();
    let expected_scale_shape = (max_local_shells, natoms);
    if charge_exchange_scale.dim() != expected_scale_shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB released get_gons pg_fock_kq shape {:?} must match {:?}",
            charge_exchange_scale.dim(),
            expected_scale_shape
        )));
    }

    let mut cache_1a0_charge_scaled_lambda =
        Array3::<Real>::zeros((max_local_shells, max_local_shells, natoms));
    let mut cache_290_rotational_same_shell_scale =
        Array2::<Real>::zeros((max_local_shells, natoms));
    let mut cache_218_charge_derivative =
        Array3::<Real>::zeros((max_local_shells, max_local_shells, basis.nsh));
    let mut cache_2f0_rotational_same_shell_charge_derivative =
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

                let charge_factor = 1.0
                    - 0.5
                        * (target_scale * target_charge + source_scale * source_charge);
                let prefactor = exchange_fraction * fixed_lambda0;
                cache_1a0_charge_scaled_lambda[[local_target, local_source, atom]] =
                    prefactor * charge_factor;

                let derivative_prefactor = -0.5 * prefactor;
                cache_218_charge_derivative
                    [[local_target, local_source, target_shell]] +=
                    derivative_prefactor * target_scale;
                cache_218_charge_derivative
                    [[local_target, local_source, source_shell]] +=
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
            let diagonal_charge_scaled = exchange_fraction
                * diagonal_lambda0
                * (1.0 - scale * charge);

            cache_290_rotational_same_shell_scale[[local_shell, atom]] =
                diagonal_charge_scaled / denominator;
            cache_2f0_rotational_same_shell_charge_derivative[[local_shell, shell]] =
                -exchange_fraction * scale * diagonal_lambda0 / denominator;
        }
    }

    Ok(GxtbGetGonsReleasedCacheFields {
        cache_1a0_charge_scaled_lambda,
        cache_290_rotational_same_shell_scale,
        cache_218_charge_derivative,
        cache_2f0_rotational_same_shell_charge_derivative,
    })
}

/// Construct the exact released `get_gons` cache fields using the model's base
/// Fock-exchange fraction `alpha`.
pub fn gxtb_get_gons_released_cache_fields_from_shell_charges(
    structure: &Structure,
    basis: &BasisSet,
    shell_charges: ArrayView1<'_, Real>,
) -> Result<GxtbGetGonsReleasedCacheFields> {
    gxtb_get_gons_released_cache_fields_from_shell_charges_with_exchange_fraction(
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
pub fn gxtb_get_gons_cache290_shell_scales(
    basis: &BasisSet,
    cache_290: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    let expected_shape = (max_local_shells, basis.nsh_at.len());
    if cache_290.dim() != expected_shape {
        return Err(Error::InvalidInput(format!(
            "g-xTB cache+0x290 shell-scale descriptor needs shape {:?}, got {:?}",
            expected_shape,
            cache_290.dim()
        )));
    }

    let mut shell_scales = Array1::<Real>::zeros(basis.nsh);
    for atom in 0..basis.nsh_at.len() {
        let shell_start = basis.ish_at[atom];
        for local_shell in 0..basis.nsh_at[atom] {
            let value = cache_290[[local_shell, atom]];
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

fn gxtb_get_gons_shell_angular_momentum(basis: &BasisSet, shell: usize) -> Result<usize> {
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

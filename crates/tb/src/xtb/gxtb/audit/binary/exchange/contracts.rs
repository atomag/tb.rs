use super::*;

/// Decompiled `get_kfock` Hadamard helper kind.
///
/// These labels come from
/// `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.md`
/// and describe only the finite-branch helper choreography. The source
/// matrices and scale descriptors are still explicit caller inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbKfockHadamardOp {
    Shell,
    Atom,
    OnsiteFx,
    OnsiteRi,
}

/// Recovered x64 matrix descriptor labels feeding the finite `get_kfock` clusters.
///
/// These are intentionally not chemistry names yet. They identify reviewed
/// Rizin stack descriptors from
/// `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.md`
/// so the next source-field port can stay tied to decompiled evidence while
/// the numerical source formulas are recovered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbKfockRecoveredDescriptor {
    Var760,
    VarC80,
    Var4A0,
    Var4A8,
    Var4B0,
    Var4B8,
    Var720,
    Var728,
    Var798,
    Var878,
    IStack920,
    IStack520,
    IStack800,
    IStack580,
    IStack860,
    IStack5e0,
    IStack628,
    IStack670,
    IStack6b8,
    IStack700,
    IStack8c0,
    IStackC20,
    IStackD0,
    IStack980,
    IStackBc0,
    IStackB60,
    IStackB00,
    IStackAa0,
    IStackA40,
    IStack9e0,
    Var6D0,
    Var6E0,
    Var6E8,
    Var6F0,
    Var6F8,
    Var708,
    Var710,
}

/// Recovered x64 exchange-object slots consumed by Hadamard helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbKfockRecoveredObjectSlot {
    /// Shell-helper extent descriptor, passed as visible arg1 `object + 0x4c`.
    ShellExtentDescriptor,
    /// Shell-pair scale descriptor, passed as visible arg4 `object + 0x140`.
    ShellPairScaleDescriptor,
    /// Table-backed finite `get_gbocorr_0d` matrix used by Rust helper tests.
    ///
    /// The binary object field that receives this source-level role is tracked
    /// separately as `AtomBondOrderCorrectionScaleDescriptor`, because x64 and
    /// ARM64 use different optimized object offsets for the same descriptor.
    AtomBondOrderDampingMatrix,
    /// BO correction scale descriptor consumed by atom-helper Hadamard updates.
    ///
    /// x64 `get_kfock` materializes this field as `object + 0x350`; the ARM64
    /// parity-test build materializes it as `object + 0x310`. The ARM64
    /// `get_bocorr_kmatrix` output descriptor also uses `arg3 + 0x310`, tying
    /// the live atom-helper field back to the BO correction scale writer.
    AtomBondOrderCorrectionScaleDescriptor,
    /// Onsite Fock-exchange rank-4 tensor, passed as `object + 0x1a0`.
    OnsiteFockExchangeTensor,
    /// Onsite rotational-invariance rank-4 tensor, passed as `object + 0x290`.
    OnsiteRotationalInvarianceTensor,
}

/// Recovered source-setup operation kind before the Hadamard clusters run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbKfockSourceSetupKind {
    BlasDsymm,
    BlasDaxpy,
    OnsiteFxSymv,
    ElementwiseProduct,
    BlasDgemm,
    OutlinedWorker,
}

/// Hidden stack argument captured from a reviewed x64 source-setup call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockRecoveredStackArg {
    pub offset: &'static str,
    pub value: &'static str,
}

/// Reviewed source-setup event from the finite x64 `get_kfock` branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockSourceSetupEvent {
    pub line: usize,
    pub kind: GxtbKfockSourceSetupKind,
    pub descriptors: &'static [GxtbKfockRecoveredDescriptor],
    /// SI Eq. 153 dense-exchange product factor for direct product-source
    /// stores. Decompile provenance: extractor `source_factor_descriptor`.
    pub dense_exchange_product_source_factor: Option<GxtbKfockRecoveredDescriptor>,
    pub hidden_stack_args: &'static [GxtbKfockRecoveredStackArg],
    pub literal_selectors: &'static [&'static str],
}

/// Typed source/target contract for source-setup `onsite_fx_symv` calls.
///
/// SI Eq. 153 defines the dense MFX producer matrices and SI Sec. 1.16 defines
/// the onsite-FX correction. These records only pin the binary boundary between
/// those stages: x64 `get_kfock` passes the onsite-FX tensor from
/// a recovered tensor descriptor plus one source vector descriptor and one
/// output descriptor. The first two callsites use the decompiler alias `iVar47`,
/// so both the raw hidden-stack write and the normalized object-slot candidate
/// are retained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbKfockOnsiteFxSymvTensorDescriptorKind {
    /// The raw x64 hidden stack argument is a caller alias such as `iVar47`.
    CallerAlias,
    /// The raw x64 hidden stack argument is already the normalized object slot.
    NormalizedObjectSlot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOnsiteFxSymvSourceSetupContract {
    pub line: usize,
    pub tensor_slot: GxtbKfockRecoveredObjectSlot,
    pub normalized_tensor_expression: &'static str,
    pub hidden_tensor_stack_value: &'static str,
    pub hidden_tensor_descriptor_kind: GxtbKfockOnsiteFxSymvTensorDescriptorKind,
    pub source_descriptor: GxtbKfockRecoveredDescriptor,
    pub target_descriptor: GxtbKfockRecoveredDescriptor,
    pub hidden_source_stack_value: &'static str,
    pub hidden_target_stack_value: &'static str,
    pub decompile_return_address: &'static str,
}

/// Live producer boundary for the cluster-1 atom BO scale descriptor.
///
/// This contract pins the argument ownership observed in ARM64 `get_kfock`: the
/// atom-helper scale descriptor is materialized from `x28 + 0x310`, stored on
/// the frame, and later reloaded into helper argument `x6`. The x64 optimized
/// body uses `object + 0x350` for the same source-level BO correction scale
/// descriptor. The contract deliberately does not infer a new paper equation;
/// the finite `get_gbocorr_0d` damping formula remains the table-backed helper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockAtomBondOrderScaleDescriptorContract {
    pub cluster: GxtbKfockHadamardClusterKind,
    pub op: GxtbKfockHadamardOp,
    pub label: &'static str,
    pub live_object_slot: GxtbKfockRecoveredObjectSlot,
    pub x64_object_slot: GxtbKfockRecoveredObjectSlot,
    pub object_base_register: &'static str,
    pub descriptor_register: &'static str,
    pub descriptor_offset: usize,
    pub descriptor_expression: &'static str,
    pub x64_descriptor_offset: usize,
    pub x64_descriptor_expression: &'static str,
    pub x64_get_kfock_materialize_address_hex: &'static str,
    pub x64_get_bocorr_result_descriptor_expression: &'static str,
    pub materialize_address_hex: &'static str,
    pub frame_store_address_hex: &'static str,
    pub frame_store_slot: &'static str,
    pub post_store_address_hex: &'static str,
    pub callsite_scale_load_address_hex: &'static str,
    pub callsite_address_hex: &'static str,
    pub callsite_scale_register: &'static str,
    pub callsite_source_register: &'static str,
    pub callsite_source_expression: &'static str,
}

/// BO-correction atom-pair descriptor filled by x64 `new_exchange_fock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbNewExchangeFockAtomPairFieldRole {
    /// Arithmetic average of atom `pa_fock_cscale` values, stored at object `+0x3f0`.
    BocorrStrengthCscale,
    /// Geometric average of atom `pa_fock_crad` values, stored at object `+0x458`.
    BocorrRadiusCrad,
}

/// Reviewed x64 constructor fill boundary for BO-correction atom-pair fields.
///
/// SI Eq. 153 and Eq. 159 describe the dense MFX/OFX Fock matrix terms. These
/// constructor records sit below those equations: `new_exchange_fock` populates
/// two atom-pair descriptors later consumed by the BO correction path. They are
/// distinct from the result scale descriptor itself: x64 consumes the result at
/// `+0x350`, while the ARM64 parity-test build consumes the same source-level
/// role at `+0x310`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbNewExchangeFockAtomPairFieldFillContract {
    pub role: GxtbNewExchangeFockAtomPairFieldRole,
    pub descriptor_offset: usize,
    pub descriptor_expression: &'static str,
    pub payload_base_expression: &'static str,
    pub callback_pointer_expression: &'static str,
    pub callback_raw_alias: &'static str,
    pub callback_args: &'static [&'static str],
    pub row_index_expression: &'static str,
    pub row_lower_bound_field_offset: usize,
    pub row_stride_bytes: usize,
    pub column_index_expression: &'static str,
    pub column_lower_bound_field_offset: usize,
    pub column_stride_field_offset: usize,
    pub linked_write_address_hex: &'static str,
    pub decompile_line_range: &'static str,
    pub store_formula: &'static str,
    pub si_context: &'static str,
}

/// Source routine names for the x64 `tblite/exchange/fock.f90` recovery map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbExchangeFockSourceRoutine {
    GetKfock,
    GetGons,
    GetGbocorr0d,
    ShellHadamardAdd,
    AtomHadamardAdd,
    OnsiteFockExchangeHadamardAdd,
    OnsiteRotationalInvarianceHadamardAdd,
    OnsiteFockExchangeSymv,
}

/// Source-line span recovered from x64 binary metadata for one `fock.f90` routine.
///
/// The embedded x64 strings provide the source path and line spans without the
/// source text itself. The addresses and spans are provenance for orienting
/// future binary dumps; paper/SI equation names remain the semantic source for
/// algorithm names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbExchangeFockSourceSpanContract {
    pub routine: GxtbExchangeFockSourceRoutine,
    pub symbol: &'static str,
    pub optimized_entry_address_hex: &'static str,
    pub source_path: &'static str,
    pub source_line_spans: &'static [(usize, usize)],
    pub si_context: &'static str,
}

/// Reviewed x64 `get_bocorr_kmatrix` periodic dispatch boundary.
///
/// The x64 dispatcher passes the usual finite BO inputs into
/// `get_gbocorr_3d_` when the periodic flag bit is present, but the current
/// optimized 3D callee only zeroes the output descriptor. This keeps the binary
/// parity boundary separate from the explicit-image Rust helper, which remains
/// a candidate pair-kernel building block rather than the current x64 behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxtbBocorrKmatrixPeriodicDispatchContract {
    pub dispatcher_symbol: &'static str,
    pub dispatcher_address_hex: &'static str,
    pub periodic_flag_extent_field_offset: usize,
    pub periodic_flag_base_field_offset: usize,
    pub periodic_flag_bit_mask: u32,
    pub branch_test_address_hex: &'static str,
    pub periodic_branch_address_hex: &'static str,
    pub periodic_call_address_hex: &'static str,
    pub finite_branch_jump_address_hex: &'static str,
    pub finite_callee_symbol: &'static str,
    pub periodic_callee_symbol: &'static str,
    pub periodic_public_entry_address_hex: &'static str,
    pub periodic_optimized_entry_address_hex: &'static str,
    pub register_arg_expressions: &'static [&'static str],
    pub hidden_stack_arg_expressions: &'static [&'static str],
    pub zeroed_descriptor_expression: &'static str,
    pub zeroed_descriptor_callee_stack_slot: &'static str,
    pub zeroed_descriptor_base_field_offset: usize,
    pub zeroed_descriptor_inner_extent_field_offset: usize,
    pub zeroed_descriptor_inner_stride_field_offset: usize,
    pub zeroed_descriptor_outer_extent_field_offset: usize,
    pub zeroed_descriptor_outer_stride_field_offset: usize,
    pub fast_contiguous_stride_bytes: usize,
    pub zero_body_address_range_hex: &'static str,
    pub periodic_callee_body_call_count: usize,
    pub si_context: &'static str,
}

/// Reviewed x64 `get_bocorr_kmatrix` finite dispatch boundary.
///
/// The finite branch passes the constructor-populated BO atom-pair descriptors
/// into `get_gbocorr_0d_` and writes the BO correction scale descriptor at
/// `arg3 + 0x350`. The ARM64 parity-test build uses `arg3 + 0x310` for the same
/// source-level result descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbBocorrKmatrixFiniteDispatchContract {
    pub dispatcher_symbol: &'static str,
    pub dispatcher_address_hex: &'static str,
    pub exchange_object_pointer_arg: &'static str,
    pub exchange_object_load_address_hex: &'static str,
    pub exchange_object_expression: &'static str,
    pub periodic_flag_bit_mask: u32,
    pub finite_branch_address_hex: &'static str,
    pub finite_jump_address_hex: &'static str,
    pub finite_callee_symbol: &'static str,
    pub finite_public_entry_address_hex: &'static str,
    pub finite_optimized_entry_address_hex: &'static str,
    pub result_object_slot: GxtbKfockRecoveredObjectSlot,
    pub result_descriptor_expression: &'static str,
    pub register_arg_expressions: &'static [&'static str],
    pub hidden_stack_arg_expressions: &'static [&'static str],
    pub strength_descriptor_expression: &'static str,
    pub steepness_scalar_expression: &'static str,
    pub width_descriptor_expression: &'static str,
    pub reference_distance_descriptor_expression: &'static str,
    pub si_context: &'static str,
}

/// Architecture-specific object offsets for the same BO correction scale descriptor.
///
/// x64 keeps richer source metadata and uses `+0x350`; the ARM64 parity-test
/// build uses `+0x310`. Both are the `get_bocorr_kmatrix` result descriptor and
/// the cluster-1 atom-helper scale descriptor for their respective binaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbBocorrKmatrixArchitectureScaleDescriptorContract {
    pub semantic_object_slot: GxtbKfockRecoveredObjectSlot,
    pub x64_result_descriptor_offset: usize,
    pub x64_result_descriptor_expression: &'static str,
    pub x64_get_kfock_descriptor_expression: &'static str,
    pub x64_get_kfock_materialize_address_hex: &'static str,
    pub x64_get_bocorr_dispatcher_address_hex: &'static str,
    pub x64_get_bocorr_finite_jump_address_hex: &'static str,
    pub arm64_result_descriptor_offset: usize,
    pub arm64_result_descriptor_expression: &'static str,
    pub arm64_get_kfock_descriptor_expression: &'static str,
    pub arm64_get_kfock_materialize_address_hex: &'static str,
    pub arm64_get_bocorr_dispatcher_address_hex: &'static str,
    pub arm64_get_bocorr_finite_branch_address_hex: &'static str,
    pub si_context: &'static str,
}

/// Role class for one hidden serial argument passed to `fcn.08016cf2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbKfockOutlinedWorkerHiddenStackRoleKind {
    /// Source descriptors consumed by the worker body.
    FanIn,
    /// The `var_798h._4_4_` loop-index slot.
    LoopIndex,
    /// The `var_878h` scalar selector/scale slot.
    Scale,
    /// Destination or destination-adjacent descriptor passed back to the worker.
    Output,
}

/// Typed view of the hidden serial stack contract at x64 `get_kfock` line 2541.
///
/// This is a lossless descriptor-level wrapper over `GxtbKfockSourceSetupEvent`
/// hidden args. It deliberately stops before naming `Var720`/`Var760`/`Var728`
/// as BO, onsite-RI, or onsite-FX terms; that mapping requires the worker-body
/// source slices and molecule-level parity fixtures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerHiddenStackRole {
    pub label: &'static str,
    pub kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind,
    pub descriptor: GxtbKfockRecoveredDescriptor,
    pub stack_arg: GxtbKfockRecoveredStackArg,
}

/// Entry-prologue load recovered from the x64 `fcn.08016cf2` body.
///
/// These records map the caller descriptors to the first callee-visible
/// register/local-stack loads. They are still mechanical decompile metadata:
/// `Var728` is present in the caller hidden stack contract, but no reviewed
/// entry-prologue load has been recovered for it yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerEntryLoadRole {
    pub label: &'static str,
    pub descriptor: Option<GxtbKfockRecoveredDescriptor>,
    pub source_expression: &'static str,
    pub loaded_value: &'static str,
    pub local_stack_slot: &'static str,
    pub evidence_addresses: &'static [&'static str],
}

/// Typed hidden descriptor fan-in/fan-out for the `fcn.08016cf2` source worker.
///
/// The offsets are recovered from x64 `get_kfock` line 2541. This contract is
/// intentionally descriptor-level only; the numerical worker body still needs a
/// dedicated slice before these outputs can be assigned chemistry labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerFlow {
    pub line: usize,
    pub inputs: &'static [GxtbKfockRecoveredDescriptor],
    pub loop_index: GxtbKfockRecoveredDescriptor,
    pub scale: GxtbKfockRecoveredDescriptor,
    pub outputs: &'static [GxtbKfockRecoveredDescriptor],
}

/// Reviewed call boundary for the second x64 `get_kfock` outlined worker.
///
/// `fcn.0801667b` is reached after the cluster-3 Hadamard block and the
/// line-3297 scatter index update. Only the caller contract is recovered here:
/// the scalar vector-state arguments remain raw decompiler labels until the
/// worker body is sliced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockPostCluster3WorkerCallContract {
    pub worker: &'static str,
    pub serial_line: usize,
    pub fork_line: usize,
    pub fork_arg_count: usize,
    pub serial_descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub fork_descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub serial_scalar_args: &'static [&'static str],
    pub loop_index_slot: &'static str,
    pub post_call_loop_increment: &'static str,
    pub fork_hidden_stack_args: &'static [GxtbKfockRecoveredStackArg],
}

/// Compatibility name for the post-cluster scale tuple recovered from x64
/// `fcn.0801667b` body lines `0x1bc4632..0x1bc4646`.
#[cfg(feature = "gxtb-audit")]
pub type GxtbKfockPostCluster3WorkerScales = crate::xtb::gxtb::exchange::PostClusterScales;

/// Rust-like semantic operation recovered from the x64 `fcn.08016cf2` worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerSemanticOperation {
    pub name: &'static str,
    pub rust_expression: &'static str,
    pub evidence_addresses: &'static [&'static str],
}

/// Recovered operand role for one scalar source-input field in `fcn.08016cf2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerSourceOperandRole {
    pub branch: GxtbKfockOutlinedWorkerTailBranch,
    pub field: &'static str,
    pub operand_expression: &'static str,
    pub evidence_addresses: &'static [&'static str],
}

/// Recovered source-base role for one `fcn.08016cf2` scalar operand.
///
/// This is the next layer below the operand expressions: it records which
/// pre-loop local stack slot/expression feeds the register used by the scalar
/// source loop. These base roles are still worker plumbing for the SI
/// Eqs. 150-156 dense MFX/OFX full-Fock boundary, not BO/onsite-RI/onsite-FX
/// chemistry labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerSourceBaseRole {
    pub branch: GxtbKfockOutlinedWorkerTailBranch,
    pub field: &'static str,
    pub base_register: &'static str,
    pub base_expression: &'static str,
    pub evidence_addresses: &'static [&'static str],
}

/// Recovered seed expression for one source-base local slot in `fcn.08016cf2`.
///
/// This connects the source-base slots below to the hidden fan-in descriptors
/// proven by the x64 entry/seed block. It is still only source-vector plumbing
/// underneath the SI Eqs. 150-156 dense exchange Fock equations; BO/onsite-RI/
/// onsite-FX chemistry labels stay unresolved until their own slice proves
/// descriptor ancestry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerSourceBaseSeedRole {
    pub local_stack_slot: &'static str,
    pub seed_expression: &'static str,
    pub source_descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub evidence_addresses: &'static [&'static str],
}

/// Descriptor ancestry for one recovered `fcn.08016cf2` source-view field.
///
/// This is the source-view planning layer underneath the dense MFX/OFX Fock
/// equations in SI Eqs. 150-156. It merges the recovered operand offset rule,
/// source-base stack slot, and seed descriptor ancestry so value producers can
/// be wired without guessing final BO, onsite-RI, onsite-FX, or MFX labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
    pub branch: GxtbKfockOutlinedWorkerTailBranch,
    pub field: &'static str,
    pub local_stack_slot: &'static str,
    pub base_expression: &'static str,
    pub source_descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub value_offset_rule: &'static str,
    pub evidence_addresses: &'static [&'static str],
}

/// Recovered local-stack slot role feeding the `fcn.08016cf2` tail store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerTailSlotRole {
    pub role: &'static str,
    pub local_stack_slot: &'static str,
    pub register: &'static str,
    pub evidence_addresses: &'static [&'static str],
}

/// Recovered seed expression for one `fcn.08016cf2` tail slot.
///
/// These records stop at descriptor ancestry proved by the x64 seed block. The
/// weight-base slots remain intentionally descriptor-free until the mixed
/// pointer arithmetic is reduced; `Var728` is not a proven tail seed source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerTailSlotSeedRole {
    pub role: &'static str,
    pub local_stack_slot: &'static str,
    pub source_expression: &'static str,
    pub source_descriptors: &'static [GxtbKfockRecoveredDescriptor],
    pub evidence_addresses: &'static [&'static str],
}

/// Recovered branch selected by `fcn.08016cf2` tail index comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbKfockOutlinedWorkerTailBranch {
    SameIndex,
    OffDiagonal,
}

/// Raw recovered tail indices before x64 addressing offsets are applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerTailIndexInput {
    pub primary_register_index: usize,
    pub diagonal_compare_index: usize,
    pub mirror_cursor_index: usize,
}

/// Bounds for replaying the recovered nested tail-index loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerTailLoopInput {
    pub slot_count: usize,
    pub mirror_cursor_start: usize,
}

/// Rust slice indices selected by the recovered `fcn.08016cf2` tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerTailIndices {
    pub branch: GxtbKfockOutlinedWorkerTailBranch,
    pub primary_output_index: usize,
    pub mirror_output_index: Option<usize>,
}

/// One raw/transformed slot from the recovered tail-index loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerTailLoopSlot {
    pub raw: GxtbKfockOutlinedWorkerTailIndexInput,
    pub indices: GxtbKfockOutlinedWorkerTailIndices,
}

/// Explicit indices for the recovered `fcn.08016cf2` tail weight operands.
///
/// `primary_weight_cursor_index` is the element-normalized `%r9` cursor loaded
/// with `(%r9)`. `primary_register_index` is the raw `%rcx` value used by the
/// diagonal branch `0x8(%rsi,%rcx,8)`. `mirror_weight_index` is the
/// element-normalized `%r10` component used by the off-diagonal branch
/// `0x8(%rsi,%r10)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerTailWeightIndexInput {
    pub primary_weight_cursor_index: usize,
    pub primary_register_index: usize,
    pub mirror_weight_index: usize,
}

/// Explicit tail weight views for the recovered `fcn.08016cf2` store block.
#[derive(Debug, Clone)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerTailWeightViews<'a> {
    pub primary_weight: ArrayView1<'a, Real>,
    pub diagonal_secondary_weight: ArrayView1<'a, Real>,
    pub mirror_weight: ArrayView1<'a, Real>,
}

/// Scalar weights selected for one recovered `fcn.08016cf2` tail slot.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerTailWeights {
    pub primary_weight: Real,
    pub diagonal_secondary_weight: Real,
    pub mirror_weight: Real,
}

/// Scalar store result from the recovered `fcn.08016cf2` tail.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerStoreResult {
    pub primary: Real,
    pub mirror: Option<Real>,
}

/// Scalar accumulator state from the recovered `fcn.08016cf2` inner loops.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerAccumulatorResult {
    pub main: Real,
    pub secondary: Real,
}

/// Recovered scalar sources feeding one same-index `fcn.08016cf2` slot.
///
/// These fields name the arithmetic at x64 `0x1bc55f0..0x1bc563e` without
/// assigning final chemistry labels to the source descriptors. The companion
/// reducer returns the main term consumed by the negative accumulator and the
/// secondary term consumed only by the diagonal/same-index path.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerSameIndexSourceInput {
    pub primary_source: Real,
    pub primary_weight: Real,
    pub left_column_scale: Real,
    pub left_source: Real,
    pub right_column_scale: Real,
    pub right_source: Real,
    pub quadratic_column_scale: Real,
    pub quadratic_source: Real,
    pub diagonal_source: Real,
    pub secondary_source: Real,
    pub curvature_scale: Real,
}

/// Recovered scalar sources feeding one off-diagonal `fcn.08016cf2` slot.
///
/// The x64 loop at `0x1bc5a10..0x1bc5a4b` forms a linear source sum, adds the
/// scaled quadratic/diagonal source, then feeds the result to the negative main
/// accumulator. Descriptor ownership stays explicit at the caller.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
    pub left_column_scale: Real,
    pub left_source: Real,
    pub right_column_scale: Real,
    pub right_source: Real,
    pub mixed_source: Real,
    pub mixed_weight: Real,
    pub quadratic_column_scale: Real,
    pub quadratic_source: Real,
    pub diagonal_source: Real,
    pub curvature_scale: Real,
}

/// Source views feeding the same-index `fcn.08016cf2` scalar loop.
///
/// The x64 operands at `0x1bc55f0..0x1bc562a` use zero-offset loads for
/// `primary_source`, `left_source`, `right_source`, and `quadratic_source`, but
/// use `0x8(...)` loads for `primary_weight`, `diagonal_source`, and
/// `secondary_source`. This view boundary encodes those fixed element `+1`
/// offsets without assigning final BO/onsite-RI/onsite-FX chemistry labels.
#[derive(Debug, Clone)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerSameIndexSourceViews<'a> {
    pub source_count: usize,
    pub primary_source: ArrayView1<'a, Real>,
    pub primary_weight: ArrayView1<'a, Real>,
    pub left_column_scale: Real,
    pub left_source: ArrayView1<'a, Real>,
    pub right_column_scale: Real,
    pub right_source: ArrayView1<'a, Real>,
    pub quadratic_column_scale: Real,
    pub quadratic_source: ArrayView1<'a, Real>,
    pub diagonal_source: ArrayView1<'a, Real>,
    pub secondary_source: ArrayView1<'a, Real>,
    pub curvature_scale: Real,
}

/// Source views feeding the off-diagonal `fcn.08016cf2` scalar loop.
///
/// The x64 operands at `0x1bc5a10..0x1bc5a3f` use zero-offset loads for
/// `left_source`, `right_source`, `mixed_weight`, and `quadratic_source`, but
/// use `0x8(...)` loads for `mixed_source` and `diagonal_source`.
#[derive(Debug, Clone)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerOffdiagonalSourceViews<'a> {
    pub source_count: usize,
    pub left_column_scale: Real,
    pub left_source: ArrayView1<'a, Real>,
    pub right_column_scale: Real,
    pub right_source: ArrayView1<'a, Real>,
    pub mixed_source: ArrayView1<'a, Real>,
    pub mixed_weight: ArrayView1<'a, Real>,
    pub quadratic_column_scale: Real,
    pub quadratic_source: ArrayView1<'a, Real>,
    pub diagonal_source: ArrayView1<'a, Real>,
    pub curvature_scale: Real,
}

/// Recovered main/secondary source terms before accumulator weights are applied.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerSourceTerms {
    pub main: Real,
    pub secondary: Real,
}

/// Result from applying one same-index `fcn.08016cf2` source slice.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerSameIndexSourceSliceResult {
    pub tail_indices: GxtbKfockOutlinedWorkerTailIndices,
    pub accumulators: GxtbKfockOutlinedWorkerAccumulatorResult,
}

/// Result from applying one off-diagonal `fcn.08016cf2` source slice.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerOffdiagonalSourceSliceResult {
    pub tail_indices: GxtbKfockOutlinedWorkerTailIndices,
    pub main_accumulator: Real,
}

/// Caller-expanded data for one same-index `fcn.08016cf2` source slot.
#[derive(Debug, Clone, Copy)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerSameIndexExpandedSlot<'a> {
    pub source_inputs: &'a [GxtbKfockOutlinedWorkerSameIndexSourceInput],
    pub primary_weight: Real,
    pub diagonal_secondary_weight: Real,
    pub main_accumulator: Real,
    pub secondary_accumulator: Real,
    pub main_weight: Real,
    pub secondary_weight: Real,
}

/// Caller-expanded data for one off-diagonal `fcn.08016cf2` source slot.
#[derive(Debug, Clone, Copy)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerOffdiagonalExpandedSlot<'a> {
    pub source_inputs: &'a [GxtbKfockOutlinedWorkerOffdiagonalSourceInput],
    pub primary_weight: Real,
    pub mirror_weight: Real,
    pub main_accumulator: Real,
    pub main_weight: Real,
}

/// Branch-specific caller-expanded source slot in recovered tail-loop order.
#[derive(Debug, Clone, Copy)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbKfockOutlinedWorkerExpandedSlot<'a> {
    SameIndex(GxtbKfockOutlinedWorkerSameIndexExpandedSlot<'a>),
    OffDiagonal(GxtbKfockOutlinedWorkerOffdiagonalExpandedSlot<'a>),
}

/// View-backed data for one same-index `fcn.08016cf2` source slot.
///
/// This is decompiled worker plumbing below the dense MFX/OFX full-Fock
/// boundary in SI Eqs. 150-156. It recovers how the binary reads source vectors
/// and tail weights before a diagonal writeback; it is not a standalone paper
/// equation and does not assign BO, onsite-RI, onsite-FX, or final MFX labels.
#[derive(Debug, Clone)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerSameIndexSourceViewSlot<'a> {
    pub source_views: GxtbKfockOutlinedWorkerSameIndexSourceViews<'a>,
    pub tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput,
    pub main_accumulator: Real,
    pub secondary_accumulator: Real,
    pub main_weight: Real,
    pub secondary_weight: Real,
}

/// View-backed data for one off-diagonal `fcn.08016cf2` source slot.
///
/// This mirrors the off-diagonal branch of the same SI Eqs. 150-156 dense-Fock
/// worker plumbing: source vectors and the mirror-tail weight are recovered
/// from x64 addressing, while descriptor backing and chemistry ownership remain
/// caller-owned until the surrounding `get_kfock` source producers are mapped.
#[derive(Debug, Clone)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerOffdiagonalSourceViewSlot<'a> {
    pub source_views: GxtbKfockOutlinedWorkerOffdiagonalSourceViews<'a>,
    pub tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput,
    pub main_accumulator: Real,
    pub main_weight: Real,
}

/// Branch-specific view-backed source slot in recovered tail-loop order.
#[derive(Debug, Clone)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbKfockOutlinedWorkerSourceViewSlot<'a> {
    SameIndex(GxtbKfockOutlinedWorkerSameIndexSourceViewSlot<'a>),
    OffDiagonal(GxtbKfockOutlinedWorkerOffdiagonalSourceViewSlot<'a>),
}

/// Cache-backed data for one `fcn.08016cf2` source-view slot.
///
/// The variant must match the recovered `%rcx/%rdi` branch for the same slot in
/// [`gxtb_get_kfock_outlined_worker_tail_index_sequence`]. The scalar weights
/// remain explicit because their final chemistry/output cursor ownership is
/// still below the active exchange boundary.
#[derive(Debug, Clone)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbKfockOutlinedWorkerSourceViewSlotCacheInput<'a> {
    SameIndex {
        fan_in: GxtbKfockOutlinedWorkerFanInSourceViewCache<'a>,
        current: GxtbKfockOutlinedWorkerCurrentSourceViewCache<'a>,
        tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput,
        main_accumulator: Real,
        secondary_accumulator: Real,
        main_weight: Real,
        secondary_weight: Real,
    },
    OffDiagonal {
        fan_in: GxtbKfockOutlinedWorkerFanInSourceViewCache<'a>,
        current: GxtbKfockOutlinedWorkerCurrentSourceViewCache<'a>,
        tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput,
        main_accumulator: Real,
        main_weight: Real,
    },
}

/// Matrix-backed data for one `fcn.08016cf2` source-view slot.
///
/// The matrices and pre-worker fan-in are common inputs to
/// [`gxtb_kfock_worker_slots_from_matrices`];
/// each slot records only the recovered row/outer-source cursor selection and
/// the branch-specific accumulator/tail-weight scalars.
#[derive(Debug, Clone, Copy)]
#[cfg(feature = "gxtb-audit")]
pub enum GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput {
    SameIndex {
        row_offset_index: usize,
        outer_source_index: usize,
        source_count: usize,
        curvature_scale: Real,
        tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput,
        main_accumulator: Real,
        secondary_accumulator: Real,
        main_weight: Real,
        secondary_weight: Real,
    },
    OffDiagonal {
        row_offset_index: usize,
        outer_source_index: usize,
        source_count: usize,
        curvature_scale: Real,
        tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput,
        main_accumulator: Real,
        main_weight: Real,
    },
}

/// Result from one expanded source slot in recovered tail-loop order.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockOutlinedWorkerExpandedSlotResult {
    pub tail_indices: GxtbKfockOutlinedWorkerTailIndices,
    pub main_accumulator: Real,
    pub secondary_accumulator: Option<Real>,
}

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_OUTLINED_WORKER_FLOW: GxtbKfockOutlinedWorkerFlow = GxtbKfockOutlinedWorkerFlow {
    line: 2541,
    inputs: &[
        GxtbKfockRecoveredDescriptor::Var760,
        GxtbKfockRecoveredDescriptor::IStack800,
        GxtbKfockRecoveredDescriptor::IStack860,
        GxtbKfockRecoveredDescriptor::IStack8c0,
    ],
    loop_index: GxtbKfockRecoveredDescriptor::Var798,
    scale: GxtbKfockRecoveredDescriptor::Var878,
    outputs: &[
        GxtbKfockRecoveredDescriptor::Var720,
        GxtbKfockRecoveredDescriptor::Var760,
        GxtbKfockRecoveredDescriptor::Var728,
    ],
};

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_OUTLINED_WORKER_SERIAL_HIDDEN_STACK_ROLES:
    [GxtbKfockOutlinedWorkerHiddenStackRole; 9] = [
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "fan_in_var_760",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::FanIn,
        descriptor: GxtbKfockRecoveredDescriptor::Var760,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x50",
            value: "&var_760h",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "fan_in_i_stack_800",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::FanIn,
        descriptor: GxtbKfockRecoveredDescriptor::IStack800,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x48",
            value: "&iStack_800",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "fan_in_i_stack_860",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::FanIn,
        descriptor: GxtbKfockRecoveredDescriptor::IStack860,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x40",
            value: "&iStack_860",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "fan_in_i_stack_8c0",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::FanIn,
        descriptor: GxtbKfockRecoveredDescriptor::IStack8c0,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x38",
            value: "&iStack_8c0",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "loop_index_var_798",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::LoopIndex,
        descriptor: GxtbKfockRecoveredDescriptor::Var798,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x30",
            value: "(int64_t)&var_798h + 4",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "scale_var_878",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::Scale,
        descriptor: GxtbKfockRecoveredDescriptor::Var878,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x28",
            value: "&var_878h",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "output_var_720",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::Output,
        descriptor: GxtbKfockRecoveredDescriptor::Var720,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x20",
            value: "&var_720h",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "output_var_760",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::Output,
        descriptor: GxtbKfockRecoveredDescriptor::Var760,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x18",
            value: "&var_760h",
        },
    },
    GxtbKfockOutlinedWorkerHiddenStackRole {
        label: "output_var_728",
        kind: GxtbKfockOutlinedWorkerHiddenStackRoleKind::Output,
        descriptor: GxtbKfockRecoveredDescriptor::Var728,
        stack_arg: GxtbKfockRecoveredStackArg {
            offset: "-0x10",
            value: "&var_728h",
        },
    },
];

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_OUTLINED_WORKER_ENTRY_LOAD_ROLES: [GxtbKfockOutlinedWorkerEntryLoadRole; 13] = [
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "explicit_loop_var_798",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var798),
        source_expression: "%rdi",
        loaded_value: "i32 *(%rdi)",
        local_stack_slot: "none",
        evidence_addresses: &["0x1bc4c9d"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "explicit_var_4b0",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var4B0),
        source_expression: "%rdx",
        loaded_value: "%r13 = *(%rdx)",
        local_stack_slot: "none",
        evidence_addresses: &["0x1bc4c34"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "explicit_var_4b8",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var4B8),
        source_expression: "%rcx",
        loaded_value: "%r12 = *(%rcx)",
        local_stack_slot: "none",
        evidence_addresses: &["0x1bc4ca3"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "explicit_i_stack_d0",
        descriptor: Some(GxtbKfockRecoveredDescriptor::IStackD0),
        source_expression: "%r8",
        loaded_value: "%r8 = *(%r8)",
        local_stack_slot: "none",
        evidence_addresses: &["0x1bc4c3b"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "explicit_var_4a8",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var4A8),
        source_expression: "%r9",
        loaded_value: "%r14 = *(%r9)",
        local_stack_slot: "none",
        evidence_addresses: &["0x1bc4ca0"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_fan_in_var_760",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var760),
        source_expression: "0x10(%rbx)",
        loaded_value: "%rax",
        local_stack_slot: "-0xb58",
        evidence_addresses: &["0x1bc4c37", "0x1bc4c53"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_fan_in_i_stack_800",
        descriptor: Some(GxtbKfockRecoveredDescriptor::IStack800),
        source_expression: "0x18(%rbx)",
        loaded_value: "%r10",
        local_stack_slot: "-0xb48",
        evidence_addresses: &["0x1bc4c13", "0x1bc4c1e"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_fan_in_i_stack_860",
        descriptor: Some(GxtbKfockRecoveredDescriptor::IStack860),
        source_expression: "0x20(%rbx)",
        loaded_value: "%r11",
        local_stack_slot: "-0xb50",
        evidence_addresses: &["0x1bc4c0f", "0x1bc4c17"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_fan_in_i_stack_8c0",
        descriptor: Some(GxtbKfockRecoveredDescriptor::IStack8c0),
        source_expression: "0x28(%rbx)",
        loaded_value: "%r15",
        local_stack_slot: "-0xb40",
        evidence_addresses: &["0x1bc4c5a", "0x1bc4c79"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_loop_index_var_798",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var798),
        source_expression: "0x30(%rbx)",
        loaded_value: "i64 *(%r11)",
        local_stack_slot: "-0xb78",
        evidence_addresses: &["0x1bc4c25", "0x1bc4c62", "0x1bc4c87"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_scale_var_878",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var878),
        source_expression: "0x38(%rbx)",
        loaded_value: "f64 *(%r10)",
        local_stack_slot: "-0xb80",
        evidence_addresses: &["0x1bc4c29", "0x1bc4c69", "0x1bc4c95"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_output_var_720",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var720),
        source_expression: "0x40(%rbx)",
        loaded_value: "%r14",
        local_stack_slot: "-0xb68",
        evidence_addresses: &["0x1bc4c5e", "0x1bc4c80"],
    },
    GxtbKfockOutlinedWorkerEntryLoadRole {
        label: "hidden_output_var_760",
        descriptor: Some(GxtbKfockRecoveredDescriptor::Var760),
        source_expression: "0x48(%rbx)",
        loaded_value: "%rax",
        local_stack_slot: "-0xb70",
        evidence_addresses: &["0x1bc4c65", "0x1bc4c8e"],
    },
];

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_POST_CLUSTER3_WORKER_CALL: GxtbKfockPostCluster3WorkerCallContract =
    GxtbKfockPostCluster3WorkerCallContract {
        worker: "fcn.0801667b",
        serial_line: 3309,
        fork_line: 3317,
        fork_arg_count: 4,
        serial_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var798,
            GxtbKfockRecoveredDescriptor::Var4B8,
            GxtbKfockRecoveredDescriptor::IStackD0,
            GxtbKfockRecoveredDescriptor::Var798,
        ],
        fork_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var4B8,
            GxtbKfockRecoveredDescriptor::IStackD0,
            GxtbKfockRecoveredDescriptor::Var878,
        ],
        serial_scalar_args: &["auVar69._0_8_", "auVar70._0_8_"],
        loop_index_slot: "(int64_t)&var_798h + 4",
        post_call_loop_increment: "var_798h._4_4_ = var_798h._4_4_ + 1",
        fork_hidden_stack_args: &[GxtbKfockRecoveredStackArg {
            offset: "-0x10",
            value: "(int64_t)&var_798h + 4",
        }],
    };

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_POST_CLUSTER3_AO_CACHE_UPDATE_CONTRACT:
    GxtbKfockPostCluster3AoCacheUpdateContract = GxtbKfockPostCluster3AoCacheUpdateContract {
    daxpy_line: 3283,
    scatter_line: 3297,
    target_owner_descriptor: GxtbKfockRecoveredDescriptor::IStackD0,
    daxpy_target_descriptor: GxtbKfockRecoveredDescriptor::IStack628,
    daxpy_source_descriptor: GxtbKfockRecoveredDescriptor::IStack670,
    source_matrix_descriptor: GxtbKfockRecoveredDescriptor::Var4A0,
    loop_extent_descriptor: GxtbKfockRecoveredDescriptor::Var4B8,
    daxpy_scale_descriptor: GxtbKfockRecoveredDescriptor::IStack580,
    scatter_scale_descriptor: GxtbKfockRecoveredDescriptor::IStack5e0,
    target_base_field_offset: 0x3b0,
    element_length_field_offset: 0x3e0,
    column_stride_field_offset: 0x400,
    column_lower_bound_field_offset: 0x408,
    fixed_stride_field_offset: 0x418,
    fixed_lower_bound_field_offset: 0x420,
    daxpy_literal_hex: "0x3fe0000000000000",
    scatter_literal_hex: "0x3fd0000000000000",
    daxpy_prefactor: 0.5,
    scatter_prefactor: 0.25,
    target_pointer_expression:
        "iVar43 * ((uVar44 + 1) - iVar53) + *(int64_t *)(iStack_d0 + 0x3b0) + iVar23 * (iVar47 - iVar49)",
    si_context:
        "post-cluster3 AO-cache mutation is x64 binary descriptor arithmetic below SI Eq. 153/159; the loop-entry AO-cache producer remains separate",
};

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_OUTLINED_WORKER_SEMANTIC_OPERATIONS:
    [GxtbKfockOutlinedWorkerSemanticOperation; 4] =
    [
        GxtbKfockOutlinedWorkerSemanticOperation {
            name: "outlined_worker_same_index_accumulators",
            rust_expression: "secondary_accumulator = secondary_term.mul_add(secondary_weight, secondary_accumulator); main_accumulator = (-main_term).mul_add(main_weight, main_accumulator);",
            evidence_addresses: &["0x1bc5638", "0x1bc563e"],
        },
        GxtbKfockOutlinedWorkerSemanticOperation {
            name: "outlined_worker_offdiagonal_main_accumulator",
            rust_expression: "main_accumulator = (-main_term).mul_add(main_weight, main_accumulator);",
            evidence_addresses: &["0x1bc5a10", "0x1bc5a17", "0x1bc5a3f", "0x1bc5a4b"],
        },
        GxtbKfockOutlinedWorkerSemanticOperation {
            name: "outlined_worker_diagonal_store",
            rust_expression: "primary = secondary_accumulator.mul_add(diagonal_secondary_weight, primary + primary_weight * main_accumulator);",
            evidence_addresses: &["0x1bc64f3", "0x1bc6504", "0x1bc650b", "0x1bc6512"],
        },
        GxtbKfockOutlinedWorkerSemanticOperation {
            name: "outlined_worker_offdiagonal_store",
            rust_expression: "primary = primary + primary_weight * main_accumulator; mirror = main_accumulator.mul_add(mirror_weight, mirror);",
            evidence_addresses: &[
                "0x1bc64f3",
                "0x1bc6526",
                "0x1bc652d",
                "0x1bc6534",
                "0x1bc653b",
                "0x1bc6540",
            ],
        },
    ];

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_OUTLINED_WORKER_SOURCE_OPERAND_ROLES: [GxtbKfockOutlinedWorkerSourceOperandRole;
    21] = [
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_source",
        operand_expression: "(%r9,%rsi,8)",
        evidence_addresses: &["0x1bc55f0", "0x1bc55f6"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_weight",
        operand_expression: "0x8(%rdi,%rsi,8)",
        evidence_addresses: &["0x1bc55f6"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_column_scale",
        operand_expression: "%xmm3",
        evidence_addresses: &["0x1bc558d", "0x1bc560b"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_source",
        operand_expression: "(%r11,%rsi,8)",
        evidence_addresses: &["0x1bc5605", "0x1bc560b"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_column_scale",
        operand_expression: "%xmm15",
        evidence_addresses: &["0x1bc5583", "0x1bc5624"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_source",
        operand_expression: "(%r10,%rsi,8)",
        evidence_addresses: &["0x1bc5624"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_column_scale",
        operand_expression: "%xmm2",
        evidence_addresses: &["0x1bc5558", "0x1bc55fe"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_source",
        operand_expression: "(%r12,%rsi,8)",
        evidence_addresses: &["0x1bc55fe"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "diagonal_source",
        operand_expression: "0x8(%rdx)",
        evidence_addresses: &["0x1bc5611", "0x1bc5618", "0x1bc561e"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "secondary_source",
        operand_expression: "0x8(%r15,%rsi,8)",
        evidence_addresses: &["0x1bc562a"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "curvature_scale",
        operand_expression: "%xmm8",
        evidence_addresses: &["0x1bc561e", "0x1bc5632"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_column_scale",
        operand_expression: "%xmm1",
        evidence_addresses: &["0x1bc59a4", "0x1bc5a10"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_source",
        operand_expression: "(%r11,%rsi,8)",
        evidence_addresses: &["0x1bc5a10"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_column_scale",
        operand_expression: "%xmm2",
        evidence_addresses: &["0x1bc59ae", "0x1bc5a38"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_source",
        operand_expression: "(%r10,%rsi,8)",
        evidence_addresses: &["0x1bc5a38"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_source",
        operand_expression: "0x8(%r9,%rsi,8)",
        evidence_addresses: &["0x1bc5a1e", "0x1bc5a25"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_weight",
        operand_expression: "(%rdi,%rsi,8)",
        evidence_addresses: &["0x1bc5a25"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_column_scale",
        operand_expression: "%xmm0",
        evidence_addresses: &["0x1bc5979", "0x1bc5a17"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_source",
        operand_expression: "(%r12,%rsi,8)",
        evidence_addresses: &["0x1bc5a17"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "diagonal_source",
        operand_expression: "0x8(%r15)",
        evidence_addresses: &["0x1bc5a2c", "0x1bc5a32"],
    },
    GxtbKfockOutlinedWorkerSourceOperandRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "curvature_scale",
        operand_expression: "%xmm8",
        evidence_addresses: &["0x1bc5a3f"],
    },
];

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_OUTLINED_WORKER_SOURCE_BASE_ROLES: [GxtbKfockOutlinedWorkerSourceBaseRole; 19] = [
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_source",
        base_register: "%r9",
        base_expression: "-0x930 + row offset",
        evidence_addresses: &["0x1bc559d", "0x1bc55a4", "0x1bc55f0"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_weight",
        base_register: "%rdi",
        base_expression: "-0x920 + column offset",
        evidence_addresses: &["0x1bc5564", "0x1bc5595", "0x1bc55f6"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_source",
        base_register: "%r11",
        base_expression: "-0x9c8",
        evidence_addresses: &["0x1bc55d6", "0x1bc5605"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_source",
        base_register: "%r10",
        base_expression: "-0x9b0",
        evidence_addresses: &["0x1bc55cf", "0x1bc5624"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_source",
        base_register: "%r12",
        base_expression: "-0x9d0",
        evidence_addresses: &["0x1bc55dd", "0x1bc55fe"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "diagonal_source",
        base_register: "%rdx",
        base_expression: "-0x900 + outer-source offset",
        evidence_addresses: &["0x1bc5551", "0x1bc5589", "0x1bc55cc", "0x1bc5611"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "secondary_source",
        base_register: "%r15",
        base_expression: "-0x928 + row offset",
        evidence_addresses: &["0x1bc556f", "0x1bc5599", "0x1bc562a"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_column_scale",
        base_register: "%xmm3",
        base_expression: "-0x910 outer-source scale * var_878",
        evidence_addresses: &["0x1bc5579", "0x1bc558d"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_column_scale",
        base_register: "%xmm15",
        base_expression: "-0x968 outer-source scale * var_878",
        evidence_addresses: &["0x1bc54b9", "0x1bc5583"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_column_scale",
        base_register: "%xmm2",
        base_expression: "-0x908 outer-source scale",
        evidence_addresses: &["0x1bc5543", "0x1bc5558"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_source",
        base_register: "%r11",
        base_expression: "-0x9c8",
        evidence_addresses: &["0x1bc59ed", "0x1bc5a10"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_source",
        base_register: "%r10",
        base_expression: "-0x9b0",
        evidence_addresses: &["0x1bc59e6", "0x1bc5a38"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_column_scale",
        base_register: "%xmm1",
        base_expression: "-0x910 outer-source scale * var_878",
        evidence_addresses: &["0x1bc5972", "0x1bc59a4"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_column_scale",
        base_register: "%xmm2",
        base_expression: "-0x968 outer-source scale * var_878",
        evidence_addresses: &["0x1bc54b9", "0x1bc59ae"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_source",
        base_register: "%r9",
        base_expression: "-0x920 + row offset",
        evidence_addresses: &["0x1bc5990", "0x1bc59b6", "0x1bc5a1e"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_weight",
        base_register: "%rdi",
        base_expression: "-0x930 + column offset",
        evidence_addresses: &["0x1bc599a", "0x1bc59ba", "0x1bc5a25"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_source",
        base_register: "%r12",
        base_expression: "-0x9d0",
        evidence_addresses: &["0x1bc59f4", "0x1bc5a17"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "diagonal_source",
        base_register: "%r15",
        base_expression: "-0x900 + outer-source offset",
        evidence_addresses: &["0x1bc5985", "0x1bc59aa", "0x1bc59ce", "0x1bc5a2c"],
    },
    GxtbKfockOutlinedWorkerSourceBaseRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_column_scale",
        base_register: "%xmm0",
        base_expression: "-0x908 outer-source scale",
        evidence_addresses: &["0x1bc5964", "0x1bc5979"],
    },
];

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_OUTLINED_WORKER_SOURCE_BASE_SEED_ROLES:
    [GxtbKfockOutlinedWorkerSourceBaseSeedRole; 6] = [
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x9c8",
        seed_expression: "iStack_8c0 data base (-0xba0) + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack8c0],
        evidence_addresses: &[
            "0x1bc4ecf",
            "0x1bc4ee7",
            "0x1bc4f5b",
            "0x1bc52c3",
            "0x1bc52e1",
            "0x1bc52e5",
        ],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x9b0",
        seed_expression: "iStack_800 data base (-0xb98) + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack800],
        evidence_addresses: &[
            "0x1bc4ee0",
            "0x1bc4f35",
            "0x1bc4f7e",
            "0x1bc52a4",
            "0x1bc52d1",
            "0x1bc52ef",
        ],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x9d0",
        seed_expression: "iStack_860 data base (-0xb90) + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack860],
        evidence_addresses: &[
            "0x1bc4ed9",
            "0x1bc4f20",
            "0x1bc4f38",
            "0x1bc5337",
            "0x1bc534f",
            "0x1bc5353",
        ],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x908",
        seed_expression: "iStack_860 data base (-0xb90) + outer-source offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack860],
        evidence_addresses: &["0x1bc5337", "0x1bc535a", "0x1bc535e"],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x968",
        seed_expression: "iStack_8c0 data base (-0xba0) + outer-source offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack8c0],
        evidence_addresses: &["0x1bc52c3", "0x1bc5365", "0x1bc537b"],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x910",
        seed_expression: "iStack_800 data base (-0xb98) + outer-source offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack800],
        evidence_addresses: &["0x1bc52a4", "0x1bc5382", "0x1bc538d"],
    },
];

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_OUTLINED_WORKER_MIXED_SOURCE_BASE_SEED_ROLES:
    [GxtbKfockOutlinedWorkerSourceBaseSeedRole; 4] = [
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x930",
        seed_expression:
            "var_4a8 current base (-0xc30) + var_4a8 outer-source stride (-0x8e8) + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::Var4A8],
        evidence_addresses: &[
            "0x1bc4ca0",
            "0x1bc4d92",
            "0x1bc4dae",
            "0x1bc53be",
            "0x1bc53ff",
            "0x1bc5406",
            "0x1bc5440",
        ],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x920",
        seed_expression:
            "iStack_d0 mixed source base (-0xc18) + iStack_d0 outer-source stride (-0x8f0) + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        evidence_addresses: &[
            "0x1bc4c3b",
            "0x1bc4e1a",
            "0x1bc4f19",
            "0x1bc4f2a",
            "0x1bc5098",
            "0x1bc541c",
            "0x1bc5452",
            "0x1bc546b",
            "0x1bc5470",
        ],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x928",
        seed_expression:
            "var_720/var_760 mixed base (-0xbb8) + var_760 outer-source stride (-0x8e0) + row offset",
        source_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
        evidence_addresses: &[
            "0x1bc4c80",
            "0x1bc4c8e",
            "0x1bc4e21",
            "0x1bc4e5d",
            "0x1bc4e98",
            "0x1bc4e9b",
            "0x1bc4e9f",
            "0x1bc50a6",
            "0x1bc50c2",
            "0x1bc5369",
            "0x1bc5377",
            "0x1bc5394",
            "0x1bc5477",
            "0x1bc547b",
        ],
    },
    GxtbKfockOutlinedWorkerSourceBaseSeedRole {
        local_stack_slot: "-0x900",
        seed_expression:
            "var_720/var_760 mixed base (-0xbb8) + var_760 row stride (-0x8e0) + outer-source offset",
        source_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
        evidence_addresses: &[
            "0x1bc4c80",
            "0x1bc4c8e",
            "0x1bc4e21",
            "0x1bc4e5d",
            "0x1bc4e98",
            "0x1bc4e9b",
            "0x1bc4e9f",
            "0x1bc50a6",
            "0x1bc50c2",
            "0x1bc5369",
            "0x1bc5373",
            "0x1bc5394",
            "0x1bc53b0",
            "0x1bc53b4",
            "0x1bc53b7",
        ],
    },
];

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_OUTLINED_WORKER_SOURCE_VIEW_DESCRIPTOR_ROLES:
    [GxtbKfockOutlinedWorkerSourceViewDescriptorRole; 19] = [
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_source",
        local_stack_slot: "-0x930",
        base_expression: "-0x930 + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::Var4A8],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc559d", "0x1bc55a4", "0x1bc55f0"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_weight",
        local_stack_slot: "-0x920",
        base_expression: "-0x920 + column offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc5564", "0x1bc5595", "0x1bc55f6"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_source",
        local_stack_slot: "-0x9c8",
        base_expression: "-0x9c8",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack8c0],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc55d6", "0x1bc5605"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_source",
        local_stack_slot: "-0x9b0",
        base_expression: "-0x9b0",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack800],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc55cf", "0x1bc5624"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_source",
        local_stack_slot: "-0x9d0",
        base_expression: "-0x9d0",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack860],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc55dd", "0x1bc55fe"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "diagonal_source",
        local_stack_slot: "-0x900",
        base_expression: "-0x900 + outer-source offset",
        source_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc5551", "0x1bc5589", "0x1bc55cc", "0x1bc5611"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "secondary_source",
        local_stack_slot: "-0x928",
        base_expression: "-0x928 + row offset",
        source_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc556f", "0x1bc5599", "0x1bc562a"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_column_scale",
        local_stack_slot: "-0x910",
        base_expression: "-0x910 outer-source scale * var_878",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack800],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc5579", "0x1bc558d"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_column_scale",
        local_stack_slot: "-0x968",
        base_expression: "-0x968 outer-source scale * var_878",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack8c0],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc54b9", "0x1bc5583"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_column_scale",
        local_stack_slot: "-0x908",
        base_expression: "-0x908 outer-source scale",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack860],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc5543", "0x1bc5558"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_source",
        local_stack_slot: "-0x9c8",
        base_expression: "-0x9c8",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack8c0],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc59ed", "0x1bc5a10"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_source",
        local_stack_slot: "-0x9b0",
        base_expression: "-0x9b0",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack800],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc59e6", "0x1bc5a38"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_column_scale",
        local_stack_slot: "-0x910",
        base_expression: "-0x910 outer-source scale * var_878",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack800],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc5972", "0x1bc59a4"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_column_scale",
        local_stack_slot: "-0x968",
        base_expression: "-0x968 outer-source scale * var_878",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack8c0],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc54b9", "0x1bc59ae"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_source",
        local_stack_slot: "-0x920",
        base_expression: "-0x920 + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc5990", "0x1bc59b6", "0x1bc5a1e"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_weight",
        local_stack_slot: "-0x930",
        base_expression: "-0x930 + column offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::Var4A8],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc599a", "0x1bc59ba", "0x1bc5a25"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_source",
        local_stack_slot: "-0x9d0",
        base_expression: "-0x9d0",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack860],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc59f4", "0x1bc5a17"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "diagonal_source",
        local_stack_slot: "-0x900",
        base_expression: "-0x900 + outer-source offset",
        source_descriptors: &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc5985", "0x1bc59aa", "0x1bc59ce", "0x1bc5a2c"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_column_scale",
        local_stack_slot: "-0x908",
        base_expression: "-0x908 outer-source scale",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStack860],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc5964", "0x1bc5979"],
    },
];

#[cfg(feature = "gxtb-audit")]
pub(crate) const GXTB_KFOCK_OUTLINED_WORKER_TAIL_SLOT_ROLES: [GxtbKfockOutlinedWorkerTailSlotRole;
    7] = [
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "mirror_output_cursor",
        local_stack_slot: "-0xa50",
        register: "%r14",
        evidence_addresses: &["0x1bc64c2", "0x1bc653b", "0x1bc6540"],
    },
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "primary_weight_cursor",
        local_stack_slot: "-0xa38",
        register: "%r9",
        evidence_addresses: &["0x1bc64d7", "0x1bc64f3"],
    },
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "diagonal_compare_index",
        local_stack_slot: "-0xa08",
        register: "%rdi",
        evidence_addresses: &["0x1bc64de", "0x1bc64f8"],
    },
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "primary_output_base",
        local_stack_slot: "-0xa30",
        register: "%r8",
        evidence_addresses: &[
            "0x1bc64e5",
            "0x1bc6504",
            "0x1bc6512",
            "0x1bc6526",
            "0x1bc652d",
        ],
    },
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "primary_index",
        local_stack_slot: "-0xa00",
        register: "%rcx",
        evidence_addresses: &["0x1bc64ec", "0x1bc64f8", "0x1bc6504"],
    },
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "diagonal_secondary_weight_base",
        local_stack_slot: "-0xa60",
        register: "%rsi",
        evidence_addresses: &["0x1bc64fd", "0x1bc650b"],
    },
    GxtbKfockOutlinedWorkerTailSlotRole {
        role: "mirror_weight_base",
        local_stack_slot: "-0xa58",
        register: "%rsi",
        evidence_addresses: &["0x1bc651b", "0x1bc6534"],
    },
];

#[cfg(feature = "gxtb-audit")]
pub(crate) const GXTB_KFOCK_OUTLINED_WORKER_TAIL_SLOT_SEED_ROLES:
    [GxtbKfockOutlinedWorkerTailSlotSeedRole; 7] = [
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "primary_output_base",
        local_stack_slot: "-0xa30",
        source_expression: "iStack_d0 current base (-0xb20) + shell index * 8",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        evidence_addresses: &["0x1bc5103", "0x1bc5121", "0x1bc513e"],
    },
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "mirror_output_cursor",
        local_stack_slot: "-0xa50",
        source_expression: "primary_output_base + 8",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        evidence_addresses: &["0x1bc5179", "0x1bc5207", "0x1bc521f"],
    },
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "diagonal_secondary_weight_base",
        local_stack_slot: "-0xa60",
        source_expression: "iStack_d0 secondary base (-0xb18) + shell index stride",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        evidence_addresses: &["0x1bc5017", "0x1bc5172", "0x1bc5228"],
    },
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "primary_weight_cursor",
        local_stack_slot: "-0xa38",
        source_expression: "iStack_d0 mixed weight base 0x8 + -0xab8 + row/column offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        evidence_addresses: &[
            "0x1bc4e1a",
            "0x1bc4f51",
            "0x1bc5164",
            "0x1bc521a",
            "0x1bc53d7",
        ],
    },
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "diagonal_compare_index",
        local_stack_slot: "-0xa08",
        source_expression: "current inner primary loop index",
        source_descriptors: &[],
        evidence_addresses: &["0x1bc51fe", "0x1bc53de"],
    },
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "primary_index",
        local_stack_slot: "-0xa00",
        source_expression: "current outer primary loop index",
        source_descriptors: &[],
        evidence_addresses: &["0x1bc53e9"],
    },
    GxtbKfockOutlinedWorkerTailSlotSeedRole {
        role: "mirror_weight_base",
        local_stack_slot: "-0xa58",
        source_expression: "iStack_d0 mirror weight base (-0xab0) + row offset",
        source_descriptors: &[GxtbKfockRecoveredDescriptor::IStackD0],
        evidence_addresses: &[
            "0x1bc4e1a",
            "0x1bc510a",
            "0x1bc5145",
            "0x1bc51f5",
            "0x1bc5231",
        ],
    },
];

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_SOURCE_SETUP_EVENTS: [GxtbKfockSourceSetupEvent; 12] = [
    GxtbKfockSourceSetupEvent {
        line: 1468,
        kind: GxtbKfockSourceSetupKind::BlasDsymm,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::Var4A0,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::VarC80,
        ],
        dense_exchange_product_source_factor: None,
        hidden_stack_args: &[GxtbKfockRecoveredStackArg {
            offset: "-0x10",
            value: "0",
        }],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 1529,
        kind: GxtbKfockSourceSetupKind::OnsiteFxSymv,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack520,
            GxtbKfockRecoveredDescriptor::IStack800,
        ],
        dense_exchange_product_source_factor: None,
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x20",
                value: "iVar47",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "&iStack_800",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "&iStack_520",
            },
        ],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 1582,
        kind: GxtbKfockSourceSetupKind::OnsiteFxSymv,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack580,
            GxtbKfockRecoveredDescriptor::IStack860,
        ],
        dense_exchange_product_source_factor: None,
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x20",
                value: "iVar47",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "&iStack_860",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "&iStack_580",
            },
        ],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 2084,
        kind: GxtbKfockSourceSetupKind::ElementwiseProduct,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack920,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        dense_exchange_product_source_factor: Some(GxtbKfockRecoveredDescriptor::Var4A0),
        hidden_stack_args: &[],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 2254,
        kind: GxtbKfockSourceSetupKind::ElementwiseProduct,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack920,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        dense_exchange_product_source_factor: Some(GxtbKfockRecoveredDescriptor::Var4A0),
        hidden_stack_args: &[],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 2505,
        kind: GxtbKfockSourceSetupKind::OnsiteFxSymv,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack5e0,
            GxtbKfockRecoveredDescriptor::IStack8c0,
        ],
        dense_exchange_product_source_factor: None,
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x20",
                value: "iStack_d0 + 0x1a0",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "&iStack_8c0",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "&iStack_5e0",
            },
        ],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 2524,
        kind: GxtbKfockSourceSetupKind::BlasDgemm,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStackC20,
            GxtbKfockRecoveredDescriptor::Var760,
        ],
        dense_exchange_product_source_factor: None,
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "0",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "0",
            },
        ],
        literal_selectors: &["obj.__NLITPACK_0.0.3.a"],
    },
    GxtbKfockSourceSetupEvent {
        line: 2541,
        kind: GxtbKfockSourceSetupKind::OutlinedWorker,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack800,
            GxtbKfockRecoveredDescriptor::IStack860,
            GxtbKfockRecoveredDescriptor::IStack8c0,
            GxtbKfockRecoveredDescriptor::IStackD0,
            GxtbKfockRecoveredDescriptor::Var4A8,
            GxtbKfockRecoveredDescriptor::Var4B0,
            GxtbKfockRecoveredDescriptor::Var4B8,
            GxtbKfockRecoveredDescriptor::Var720,
            GxtbKfockRecoveredDescriptor::Var728,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var798,
            GxtbKfockRecoveredDescriptor::Var878,
        ],
        dense_exchange_product_source_factor: None,
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x50",
                value: "&var_760h",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x48",
                value: "&iStack_800",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x40",
                value: "&iStack_860",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x38",
                value: "&iStack_8c0",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x30",
                value: "(int64_t)&var_798h + 4",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x28",
                value: "&var_878h",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x20",
                value: "&var_720h",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "&var_760h",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "&var_728h",
            },
        ],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 3211,
        kind: GxtbKfockSourceSetupKind::BlasDaxpy,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack520,
            GxtbKfockRecoveredDescriptor::IStack6b8,
            GxtbKfockRecoveredDescriptor::IStack700,
            GxtbKfockRecoveredDescriptor::Var6D0,
            GxtbKfockRecoveredDescriptor::Var6E0,
            GxtbKfockRecoveredDescriptor::Var6E8,
            GxtbKfockRecoveredDescriptor::Var6F0,
            GxtbKfockRecoveredDescriptor::Var6F8,
            GxtbKfockRecoveredDescriptor::Var708,
            GxtbKfockRecoveredDescriptor::Var710,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        dense_exchange_product_source_factor: None,
        hidden_stack_args: &[],
        literal_selectors: &["0x3fd0000000000000"],
    },
    GxtbKfockSourceSetupEvent {
        line: 3220,
        kind: GxtbKfockSourceSetupKind::BlasDsymm,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack920,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        dense_exchange_product_source_factor: None,
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x20",
                value: "obj.__NLITPACK_1.0.3.a",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "0",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "0",
            },
        ],
        literal_selectors: &["obj.__NLITPACK_0.0.3.a"],
    },
    GxtbKfockSourceSetupEvent {
        line: 3244,
        kind: GxtbKfockSourceSetupKind::BlasDgemm,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack980,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        dense_exchange_product_source_factor: None,
        hidden_stack_args: &[
            GxtbKfockRecoveredStackArg {
                offset: "-0x20",
                value: "obj.__NLITPACK_1.0.3.a",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x18",
                value: "0",
            },
            GxtbKfockRecoveredStackArg {
                offset: "-0x10",
                value: "0",
            },
        ],
        literal_selectors: &[],
    },
    GxtbKfockSourceSetupEvent {
        line: 3283,
        kind: GxtbKfockSourceSetupKind::BlasDaxpy,
        descriptors: &[
            GxtbKfockRecoveredDescriptor::IStack580,
            GxtbKfockRecoveredDescriptor::IStack628,
            GxtbKfockRecoveredDescriptor::IStack670,
            GxtbKfockRecoveredDescriptor::IStackD0,
            GxtbKfockRecoveredDescriptor::Var4A0,
            GxtbKfockRecoveredDescriptor::Var4B8,
        ],
        dense_exchange_product_source_factor: None,
        hidden_stack_args: &[],
        literal_selectors: &["0x3fe0000000000000"],
    },
];

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_ONSITE_FX_SYMV_SOURCE_SETUP_CONTRACTS: [GxtbKfockOnsiteFxSymvSourceSetupContract;
    3] = [
    GxtbKfockOnsiteFxSymvSourceSetupContract {
        line: 1529,
        tensor_slot: GxtbKfockRecoveredObjectSlot::OnsiteFockExchangeTensor,
        normalized_tensor_expression: "iStack_d0 + 0x1a0",
        hidden_tensor_stack_value: "iVar47",
        hidden_tensor_descriptor_kind: GxtbKfockOnsiteFxSymvTensorDescriptorKind::CallerAlias,
        source_descriptor: GxtbKfockRecoveredDescriptor::IStack800,
        target_descriptor: GxtbKfockRecoveredDescriptor::IStack520,
        hidden_source_stack_value: "&iStack_800",
        hidden_target_stack_value: "&iStack_520",
        decompile_return_address: "0x8013a66",
    },
    GxtbKfockOnsiteFxSymvSourceSetupContract {
        line: 1582,
        tensor_slot: GxtbKfockRecoveredObjectSlot::OnsiteFockExchangeTensor,
        normalized_tensor_expression: "iStack_d0 + 0x1a0",
        hidden_tensor_stack_value: "iVar47",
        hidden_tensor_descriptor_kind: GxtbKfockOnsiteFxSymvTensorDescriptorKind::CallerAlias,
        source_descriptor: GxtbKfockRecoveredDescriptor::IStack860,
        target_descriptor: GxtbKfockRecoveredDescriptor::IStack580,
        hidden_source_stack_value: "&iStack_860",
        hidden_target_stack_value: "&iStack_580",
        decompile_return_address: "0x8013bb4",
    },
    GxtbKfockOnsiteFxSymvSourceSetupContract {
        line: 2505,
        tensor_slot: GxtbKfockRecoveredObjectSlot::OnsiteFockExchangeTensor,
        normalized_tensor_expression: "iStack_d0 + 0x1a0",
        hidden_tensor_stack_value: "iStack_d0 + 0x1a0",
        hidden_tensor_descriptor_kind:
            GxtbKfockOnsiteFxSymvTensorDescriptorKind::NormalizedObjectSlot,
        source_descriptor: GxtbKfockRecoveredDescriptor::IStack8c0,
        target_descriptor: GxtbKfockRecoveredDescriptor::IStack5e0,
        hidden_source_stack_value: "&iStack_8c0",
        hidden_target_stack_value: "&iStack_5e0",
        decompile_return_address: "0x801501a",
    },
];

#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_ATOM_BOND_ORDER_SCALE_DESCRIPTOR_CONTRACT:
    GxtbKfockAtomBondOrderScaleDescriptorContract = GxtbKfockAtomBondOrderScaleDescriptorContract {
    cluster: GxtbKfockHadamardClusterKind::Cluster1,
    op: GxtbKfockHadamardOp::Atom,
    label: "atom_x6",
    live_object_slot: GxtbKfockRecoveredObjectSlot::AtomBondOrderCorrectionScaleDescriptor,
    x64_object_slot: GxtbKfockRecoveredObjectSlot::AtomBondOrderCorrectionScaleDescriptor,
    object_base_register: "x28",
    descriptor_register: "x0",
    descriptor_offset: 0x310,
    descriptor_expression: "x28 + 0x310",
    x64_descriptor_offset: 0x350,
    x64_descriptor_expression: "object + 0x350",
    x64_get_kfock_materialize_address_hex: "0x1bc32e6",
    x64_get_bocorr_result_descriptor_expression: "arg3 + 0x350",
    materialize_address_hex: "0x1000cb2d0",
    frame_store_address_hex: "0x1000cb2dc",
    frame_store_slot: "x29 + 0xd8",
    post_store_address_hex: "0x1000cb2e0",
    callsite_scale_load_address_hex: "0x1000cb8b8",
    callsite_address_hex: "0x1000cb8d8",
    callsite_scale_register: "x6",
    callsite_source_register: "x7",
    callsite_source_expression: "x28",
};

#[cfg(feature = "gxtb-audit")]
const GXTB_BOCORR_KMATRIX_ARCHITECTURE_SCALE_DESCRIPTOR_CONTRACT:
    GxtbBocorrKmatrixArchitectureScaleDescriptorContract =
    GxtbBocorrKmatrixArchitectureScaleDescriptorContract {
        semantic_object_slot: GxtbKfockRecoveredObjectSlot::AtomBondOrderCorrectionScaleDescriptor,
        x64_result_descriptor_offset: 0x350,
        x64_result_descriptor_expression: "arg3 + 0x350",
        x64_get_kfock_descriptor_expression: "object + 0x350",
        x64_get_kfock_materialize_address_hex: "0x1bc32e6",
        x64_get_bocorr_dispatcher_address_hex: "0x1c02140",
        x64_get_bocorr_finite_jump_address_hex: "0x1c0228f",
        arm64_result_descriptor_offset: 0x310,
        arm64_result_descriptor_expression: "arg3 + 0x310",
        arm64_get_kfock_descriptor_expression: "object + 0x310",
        arm64_get_kfock_materialize_address_hex: "0x1000cb2d0",
        arm64_get_bocorr_dispatcher_address_hex: "0x1000cd520",
        arm64_get_bocorr_finite_branch_address_hex: "0x1000cd5d0",
        si_context:
            "BO correction scale descriptor below SI Eq. 153/159; x64 +0x350 and ARM64 +0x310 are architecture-specific offsets for the same source-level role",
    };

#[cfg(feature = "gxtb-audit")]
const GXTB_NEW_EXCHANGE_FOCK_ATOM_PAIR_FIELD_FILL_CONTRACTS:
    [GxtbNewExchangeFockAtomPairFieldFillContract; 2] = [
    GxtbNewExchangeFockAtomPairFieldFillContract {
        role: GxtbNewExchangeFockAtomPairFieldRole::BocorrStrengthCscale,
        descriptor_offset: 0x3f0,
        descriptor_expression: "arg1 + 0x3f0",
        payload_base_expression: "*(arg1 + 0x3f0)",
        callback_pointer_expression: "*(code *)arg_58h",
        callback_raw_alias: "iVar27",
        callback_args: &["var_b8h", "iVar35", "0"],
        row_index_expression: "var_a8h",
        row_lower_bound_field_offset: 0x430,
        row_stride_bytes: 8,
        column_index_expression: "iVar32",
        column_lower_bound_field_offset: 0x448,
        column_stride_field_offset: 0x440,
        linked_write_address_hex: "0x1bb97bb",
        decompile_line_range: "1737-1740",
        store_formula: "*(arg1 + 0x3f0) - 8 * *(arg1 + 0x430) + 8 * var_a8h + (iVar32 - *(arg1 + 0x448)) * *(arg1 + 0x440)",
        si_context: "BO correction constructor input below SI Eq. 153/159 dense exchange formulas",
    },
    GxtbNewExchangeFockAtomPairFieldFillContract {
        role: GxtbNewExchangeFockAtomPairFieldRole::BocorrRadiusCrad,
        descriptor_offset: 0x458,
        descriptor_expression: "arg1 + 0x458",
        payload_base_expression: "*(arg1 + 0x458)",
        callback_pointer_expression: "*(code *)arg_70h",
        callback_raw_alias: "var_a0h",
        callback_args: &["var_c8h", "iVar31", "0"],
        row_index_expression: "var_a8h",
        row_lower_bound_field_offset: 0x498,
        row_stride_bytes: 8,
        column_index_expression: "iVar32",
        column_lower_bound_field_offset: 0x4b0,
        column_stride_field_offset: 0x4a8,
        linked_write_address_hex: "0x1bb9813",
        decompile_line_range: "1741-1748",
        store_formula: "*(arg1 + 0x458) - 8 * *(arg1 + 0x498) + 8 * var_a8h + (iVar32 - *(arg1 + 0x4b0)) * *(arg1 + 0x4a8)",
        si_context: "BO correction constructor input below SI Eq. 153/159 dense exchange formulas",
    },
];

#[cfg(feature = "gxtb-audit")]
const GXTB_EXCHANGE_FOCK_SOURCE_SPANS: [GxtbExchangeFockSourceSpanContract; 8] = [
    GxtbExchangeFockSourceSpanContract {
        routine: GxtbExchangeFockSourceRoutine::GetKfock,
        symbol: "tblite_exchange_fock_mp_get_kfock_.a",
        optimized_entry_address_hex: "0x1bc0570",
        source_path: "../subprojects/tblite/src/tblite/exchange/fock.f90",
        source_line_spans: &[(214, 214), (285, 327), (387, 399)],
        si_context: "SI Eq. 153/159 dense exchange Fock assembly boundary",
    },
    GxtbExchangeFockSourceSpanContract {
        routine: GxtbExchangeFockSourceRoutine::GetGons,
        symbol: "tblite_exchange_fock_mp_get_gons_.a",
        optimized_entry_address_hex: "0x1bfad30",
        source_path: "../subprojects/tblite/src/tblite/exchange/fock.f90",
        source_line_spans: &[(942, 942), (942, 975)],
        si_context: "SI Eq. 155/159 onsite Fock-exchange correction input",
    },
    GxtbExchangeFockSourceSpanContract {
        routine: GxtbExchangeFockSourceRoutine::GetGbocorr0d,
        symbol: "tblite_exchange_fock_mp_get_gbocorr_0d_.a",
        optimized_entry_address_hex: "0x1c02c40",
        source_path: "../subprojects/tblite/src/tblite/exchange/fock.f90",
        source_line_spans: &[(1021, 1021), (1021, 1037)],
        si_context: "bond-order correction damping below SI Eq. 153/159 dense exchange formulas",
    },
    GxtbExchangeFockSourceSpanContract {
        routine: GxtbExchangeFockSourceRoutine::ShellHadamardAdd,
        symbol: "tblite_exchange_fock_mp_shell_hadamard_add_.a",
        optimized_entry_address_hex: "0x1bdf5e0",
        source_path: "../subprojects/tblite/src/tblite/exchange/fock.f90",
        source_line_spans: &[(1241, 1241), (1241, 1267)],
        si_context: "shell-resolved Hadamard update used by SI Eq. 153/159 Fock assembly",
    },
    GxtbExchangeFockSourceSpanContract {
        routine: GxtbExchangeFockSourceRoutine::AtomHadamardAdd,
        symbol: "tblite_exchange_fock_mp_atom_hadamard_add_.a",
        optimized_entry_address_hex: "0x1bdb990",
        source_path: "../subprojects/tblite/src/tblite/exchange/fock.f90",
        source_line_spans: &[(1304, 1304), (1304, 1340)],
        si_context: "atom-pair Hadamard update below SI Eq. 153/159 where the live BO scale descriptor is consumed",
    },
    GxtbExchangeFockSourceSpanContract {
        routine: GxtbExchangeFockSourceRoutine::OnsiteFockExchangeHadamardAdd,
        symbol: "tblite_exchange_fock_mp_onsite_fx_hadamard_add_.a",
        optimized_entry_address_hex: "0x1bd8170",
        source_path: "../subprojects/tblite/src/tblite/exchange/fock.f90",
        source_line_spans: &[(1377, 1377), (1377, 1408)],
        si_context: "SI Eq. 155/159 onsite Fock-exchange Hadamard update",
    },
    GxtbExchangeFockSourceSpanContract {
        routine: GxtbExchangeFockSourceRoutine::OnsiteRotationalInvarianceHadamardAdd,
        symbol: "tblite_exchange_fock_mp_onsite_ri_hadamard_add_.a",
        optimized_entry_address_hex: "0x1bd61b0",
        source_path: "../subprojects/tblite/src/tblite/exchange/fock.f90",
        source_line_spans: &[(1491, 1491), (1491, 1508)],
        si_context: "onsite rotational-invariance Hadamard update adjacent to SI Eq. 155/159",
    },
    GxtbExchangeFockSourceSpanContract {
        routine: GxtbExchangeFockSourceRoutine::OnsiteFockExchangeSymv,
        symbol: "tblite_exchange_fock_mp_onsite_fx_symv_.a",
        optimized_entry_address_hex: "0x1bd4270",
        source_path: "../subprojects/tblite/src/tblite/exchange/fock.f90",
        source_line_spans: &[(1439, 1439), (1439, 1460)],
        si_context: "SI Eq. 155/159 onsite Fock-exchange tensor-vector source setup",
    },
];

const GXTB_BOCORR_KMATRIX_PERIODIC_DISPATCH_CONTRACT:
    GxtbBocorrKmatrixPeriodicDispatchContract = GxtbBocorrKmatrixPeriodicDispatchContract {
    dispatcher_symbol: "tblite_exchange_fock_mp_get_bocorr_kmatrix_.a",
    dispatcher_address_hex: "0x1c02140",
    periodic_flag_extent_field_offset: 0x1e8,
    periodic_flag_base_field_offset: 0x1b8,
    periodic_flag_bit_mask: 0x1,
    branch_test_address_hex: "0x1c02242",
    periodic_branch_address_hex: "0x1c0224a",
    periodic_call_address_hex: "0x1c02275",
    finite_branch_jump_address_hex: "0x1c0228f",
    finite_callee_symbol: "tblite_exchange_fock_mp_get_gbocorr_0d_",
    periodic_callee_symbol: "tblite_exchange_fock_mp_get_gbocorr_3d_",
    periodic_public_entry_address_hex: "0x1c02550",
    periodic_optimized_entry_address_hex: "0x1c025c0",
    register_arg_expressions: &[
        "arg2",
        "object + 0x3f0",
        "object + 0x450",
        "object + 0x458",
        "object + 0x330",
        "object + 0x4b8",
    ],
    hidden_stack_arg_expressions: &["arg3 + 0x8", "arg3", "arg3 + 0x350"],
    zeroed_descriptor_expression: "arg3 + 0x350",
    zeroed_descriptor_callee_stack_slot: "rbp + 0x20",
    zeroed_descriptor_base_field_offset: 0x0,
    zeroed_descriptor_inner_extent_field_offset: 0x30,
    zeroed_descriptor_inner_stride_field_offset: 0x38,
    zeroed_descriptor_outer_extent_field_offset: 0x48,
    zeroed_descriptor_outer_stride_field_offset: 0x50,
    fast_contiguous_stride_bytes: 8,
    zero_body_address_range_hex: "0x1c025c8..0x1c0279f",
    periodic_callee_body_call_count: 0,
    si_context:
        "periodic BO correction is binary control flow below SI Eq. 153/159; no paper equation overrides the x64 zero stub",
};

#[cfg(feature = "gxtb-audit")]
const GXTB_BOCORR_KMATRIX_FINITE_DISPATCH_CONTRACT: GxtbBocorrKmatrixFiniteDispatchContract =
    GxtbBocorrKmatrixFiniteDispatchContract {
        dispatcher_symbol: "tblite_exchange_fock_mp_get_bocorr_kmatrix_.a",
        dispatcher_address_hex: "0x1c02140",
        exchange_object_pointer_arg: "arg1",
        exchange_object_load_address_hex: "0x1c0221c",
        exchange_object_expression: "*(arg1)",
        periodic_flag_bit_mask: 0x1,
        finite_branch_address_hex: "0x1c0227f",
        finite_jump_address_hex: "0x1c0228f",
        finite_callee_symbol: "tblite_exchange_fock_mp_get_gbocorr_0d_",
        finite_public_entry_address_hex: "0x1c02bd0",
        finite_optimized_entry_address_hex: "0x1c02c40",
        result_object_slot: GxtbKfockRecoveredObjectSlot::AtomBondOrderCorrectionScaleDescriptor,
        result_descriptor_expression: "arg3 + 0x350",
        register_arg_expressions: &[
            "arg2",
            "object + 0x3f0",
            "object + 0x450",
            "object + 0x458",
            "object + 0x330",
            "arg3 + 0x350",
        ],
        hidden_stack_arg_expressions: &[],
        strength_descriptor_expression: "object + 0x3f0",
        steepness_scalar_expression: "object + 0x450",
        width_descriptor_expression: "object + 0x458",
        reference_distance_descriptor_expression: "object + 0x330",
        si_context:
            "finite BO correction is binary control flow below SI Eq. 153/159 and writes the BO correction scale descriptor",
    };

/// Reviewed finite-branch source-setup events from x64 `get_kfock`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_source_setup_events() -> &'static [GxtbKfockSourceSetupEvent] {
    &GXTB_KFOCK_SOURCE_SETUP_EVENTS
}

/// Reviewed source/target/tensor boundary for source-setup `onsite_fx_symv`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_onsite_fx_symv_source_setup_contracts(
) -> &'static [GxtbKfockOnsiteFxSymvSourceSetupContract] {
    &GXTB_KFOCK_ONSITE_FX_SYMV_SOURCE_SETUP_CONTRACTS
}

/// Reviewed ARM64 producer boundary for the live cluster-1 atom BO scale.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_atom_bond_order_scale_descriptor_contract(
) -> &'static GxtbKfockAtomBondOrderScaleDescriptorContract {
    &GXTB_KFOCK_ATOM_BOND_ORDER_SCALE_DESCRIPTOR_CONTRACT
}

/// Reviewed x64 `new_exchange_fock` BO atom-pair descriptor fill contracts.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_new_exchange_fock_atom_pair_field_fill_contracts(
) -> &'static [GxtbNewExchangeFockAtomPairFieldFillContract] {
    &GXTB_NEW_EXCHANGE_FOCK_ATOM_PAIR_FIELD_FILL_CONTRACTS
}

/// Source-level `fock.f90` spans recovered from x64 binary metadata.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_exchange_fock_source_spans() -> &'static [GxtbExchangeFockSourceSpanContract] {
    &GXTB_EXCHANGE_FOCK_SOURCE_SPANS
}

/// Reviewed x64 periodic BO dispatcher and `get_gbocorr_3d` zero-stub contract.
pub fn gxtb_get_bocorr_kmatrix_periodic_dispatch_contract(
) -> &'static GxtbBocorrKmatrixPeriodicDispatchContract {
    &GXTB_BOCORR_KMATRIX_PERIODIC_DISPATCH_CONTRACT
}

/// Reviewed x64 finite BO dispatcher and `get_gbocorr_0d` call contract.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_bocorr_kmatrix_finite_dispatch_contract(
) -> &'static GxtbBocorrKmatrixFiniteDispatchContract {
    &GXTB_BOCORR_KMATRIX_FINITE_DISPATCH_CONTRACT
}

/// Reviewed x64/ARM64 offsets for the same BO correction scale descriptor.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_bocorr_kmatrix_architecture_scale_descriptor_contract(
) -> &'static GxtbBocorrKmatrixArchitectureScaleDescriptorContract {
    &GXTB_BOCORR_KMATRIX_ARCHITECTURE_SCALE_DESCRIPTOR_CONTRACT
}

#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_flow() -> &'static GxtbKfockOutlinedWorkerFlow {
    &GXTB_KFOCK_OUTLINED_WORKER_FLOW
}

/// Hidden serial-stack roles for the line-2541 `fcn.08016cf2` call.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_serial_hidden_stack_roles(
) -> &'static [GxtbKfockOutlinedWorkerHiddenStackRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_SERIAL_HIDDEN_STACK_ROLES
}

/// Entry-prologue descriptor loads from the x64 `fcn.08016cf2` body.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_entry_load_roles(
) -> &'static [GxtbKfockOutlinedWorkerEntryLoadRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_ENTRY_LOAD_ROLES
}

/// Caller contract for x64 `get_kfock` line 3309/3317 `fcn.0801667b`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_post_cluster3_worker_call_contract(
) -> &'static GxtbKfockPostCluster3WorkerCallContract {
    &GXTB_KFOCK_POST_CLUSTER3_WORKER_CALL
}

/// Caller contract for x64 `get_kfock` line 3283/3297 AO-cache mutation.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_post_cluster3_ao_cache_update_contract(
) -> &'static GxtbKfockPostCluster3AoCacheUpdateContract {
    &GXTB_KFOCK_POST_CLUSTER3_AO_CACHE_UPDATE_CONTRACT
}

/// Recover x64 `fcn.0801667b` scale setup from `0x1bc4632..0x1bc4646`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_post_cluster3_worker_scales(
    worker_scale: Real,
) -> Result<GxtbKfockPostCluster3WorkerScales> {
    crate::xtb::gxtb::exchange::post_cluster_scales(worker_scale)
}

/// Apply the recovered scalar diagonal update at x64 `0x1bc4860..0x1bc4866`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_post_cluster3_worker_apply_diagonal_scale(
    diagonal: Real,
    scales: GxtbKfockPostCluster3WorkerScales,
) -> Result<Real> {
    validate_kfock_post_cluster3_worker_scalar("diagonal", diagonal)?;
    validate_kfock_post_cluster3_worker_scalar("diagonal_scale", scales.diagonal)?;
    let updated = diagonal * scales.diagonal;
    validate_kfock_post_cluster3_worker_scalar("diagonal_update", updated)?;
    Ok(updated)
}

/// Apply the recovered symmetric pair update used by scalar and vector paths.
///
/// The scalar path at `0x1bc4910..0x1bc492a` multiplies `(left + right)` by
/// `-0.25 * worker_scale`; the vector path at `0x1bc49ba..0x1bc49da`
/// multiplies by `+0.25 * worker_scale` and flips the sign with `vxorpd`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_post_cluster3_worker_symmetric_pair_value(
    left: Real,
    right: Real,
    scales: GxtbKfockPostCluster3WorkerScales,
) -> Result<Real> {
    validate_kfock_post_cluster3_worker_scalar("left", left)?;
    validate_kfock_post_cluster3_worker_scalar("right", right)?;
    validate_kfock_post_cluster3_worker_scalar("symmetric_pair_scale", scales.symmetric_pair)?;
    validate_kfock_post_cluster3_worker_scalar(
        "vector_pair_pre_sign_scale",
        scales.vector_pair_pre_sign,
    )?;
    let sum = left + right;
    validate_kfock_post_cluster3_worker_scalar("symmetric_pair_sum", sum)?;
    let updated = scales.symmetric_pair * sum;
    validate_kfock_post_cluster3_worker_scalar("symmetric_pair_update", updated)?;
    Ok(updated)
}

/// Apply the recovered `fcn.0801667b` in-place symmetric update to one selected slice.
///
/// The caller is responsible for selecting the descriptor-owned slice addressed
/// by `arg4` and the fixed loop-index slot `arg6`. This helper ports the local
/// update semantics recovered from the body:
/// diagonal slots use `-0.5 * worker_scale`, and every off-diagonal pair is
/// replaced on both sides by `-0.25 * worker_scale * (left + right)`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
    current_slice: ArrayViewMut2<'_, Real>,
    worker_scale: Real,
) -> Result<()> {
    crate::xtb::gxtb::exchange::apply_post_cluster_symmetric_update(current_slice, worker_scale)
}

/// Reviewed x64 `fcn.08016cf2` semantic operations.
///
/// These operations come from the bounded worker body inside
/// `tblite_exchange_fock_mp_get_kfock_.a` at actual x64 addresses
/// `0x1bc4bf2..0x1bc65c3`. They are source-accumulator and output-store
/// assembly for the dense MFX/OFX boundary in SI Eqs. 150-156, not standalone
/// paper terms. If a paper-only exchange equation is added before the released
/// binary proves it is wired, the runtime contribution must be multiplied by a
/// named `0.0` prefactor at that equation boundary.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_semantic_operations(
) -> &'static [GxtbKfockOutlinedWorkerSemanticOperation] {
    &GXTB_KFOCK_OUTLINED_WORKER_SEMANTIC_OPERATIONS
}

/// Reviewed scalar source operands consumed by `fcn.08016cf2`.
///
/// These records pin the assembly-level operands behind the same-index and
/// off-diagonal source-input structs. They deliberately stop before top-level
/// descriptor aliases or BO/onsite-RI/onsite-FX chemistry labels are assigned.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_source_operand_roles(
) -> &'static [GxtbKfockOutlinedWorkerSourceOperandRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_SOURCE_OPERAND_ROLES
}

/// Reviewed source-base setup for `fcn.08016cf2` scalar source operands.
///
/// The source operand roles say what each inner-loop load reads; these records
/// add where the corresponding register base was prepared just before the
/// scalar loops. This is still a pre-descriptor bridge for the dense MFX/OFX
/// full-Fock worker under SI Eqs. 150-156, so no BO/onsite-RI/onsite-FX label
/// may be inferred from this table alone.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_source_base_roles(
) -> &'static [GxtbKfockOutlinedWorkerSourceBaseRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_SOURCE_BASE_ROLES
}

/// Reviewed source-base seed ancestry for `fcn.08016cf2`.
///
/// These records chase the six fan-in-derived source bases back to
/// `iStack_800`, `iStack_860`, and `iStack_8c0`. They intentionally exclude
/// the mixed cursor bases so the fan-in ancestry cannot be confused with the
/// descriptor arithmetic recovered for the SI Eqs. 150-156 dense MFX/OFX
/// source-vector plumbing.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_source_base_seed_roles(
) -> &'static [GxtbKfockOutlinedWorkerSourceBaseSeedRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_SOURCE_BASE_SEED_ROLES
}

/// Reviewed mixed source-base seed ancestry for `fcn.08016cf2`.
///
/// These records recover only the four non-fan-in cursor bases used by the
/// outlined dense MFX/OFX worker under SI Eqs. 150-156: `-0x930`, `-0x920`,
/// `-0x928`, and `-0x900`. The decompile proves descriptor ancestry
/// (`Var4A8`, `IStackD0`, and the hidden `Var760`/`Var720` pair), but it still
/// does not assign BO, onsite-RI, onsite-FX, or final MFX chemistry labels.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_mixed_source_base_seed_roles(
) -> &'static [GxtbKfockOutlinedWorkerSourceBaseSeedRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_MIXED_SOURCE_BASE_SEED_ROLES
}

/// Reviewed source-view descriptor plan for `fcn.08016cf2`.
///
/// This merges operand offsets, source-base slots, and seed ancestry for the
/// SI Eqs. 150-156 dense MFX/OFX worker. It is the handoff point for future
/// safe value producers, not a claim that BO, onsite-RI, onsite-FX, or final
/// MFX chemistry ownership has been recovered.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_source_view_descriptor_roles(
) -> &'static [GxtbKfockOutlinedWorkerSourceViewDescriptorRole] {
    &GXTB_KFOCK_OUTLINED_WORKER_SOURCE_VIEW_DESCRIPTOR_ROLES
}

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
pub enum GxtbKfockDescriptor {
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
pub enum GxtbKfockObjectSlot {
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
    pub live_object_slot: GxtbKfockObjectSlot,
    pub x64_object_slot: GxtbKfockObjectSlot,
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
    pub result_object_slot: GxtbKfockObjectSlot,
    pub result_descriptor_expression: &'static str,
    pub register_arg_expressions: &'static [&'static str],
    pub hidden_stack_arg_expressions: &'static [&'static str],
    pub strength_descriptor_expression: &'static str,
    pub steepness_scalar_expression: &'static str,
    pub width_descriptor_expression: &'static str,
    pub reference_distance_descriptor_expression: &'static str,
    pub si_context: &'static str,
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
    pub inputs: &'static [GxtbKfockDescriptor],
    pub loop_index: GxtbKfockDescriptor,
    pub scale: GxtbKfockDescriptor,
    pub outputs: &'static [GxtbKfockDescriptor],
}


/// Post-cluster scale tuple used by the released exchange worker.
#[cfg(feature = "gxtb-audit")]
pub use crate::xtb::gxtb::exchange::source_field::PostClusterScales;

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
    pub source_descriptors: &'static [GxtbKfockDescriptor],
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
    pub source_descriptors: &'static [GxtbKfockDescriptor],
    pub value_offset_rule: &'static str,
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
        GxtbKfockDescriptor::Var760,
        GxtbKfockDescriptor::IStack800,
        GxtbKfockDescriptor::IStack860,
        GxtbKfockDescriptor::IStack8c0,
    ],
    loop_index: GxtbKfockDescriptor::Var798,
    scale: GxtbKfockDescriptor::Var878,
    outputs: &[
        GxtbKfockDescriptor::Var720,
        GxtbKfockDescriptor::Var760,
        GxtbKfockDescriptor::Var728,
    ],
};




#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_POST_CLUSTER3_AO_CACHE_UPDATE_CONTRACT:
    GxtbKfockPostCluster3AoCacheUpdateContract = GxtbKfockPostCluster3AoCacheUpdateContract {
    daxpy_line: 3283,
    scatter_line: 3297,
    target_owner_descriptor: GxtbKfockDescriptor::IStackD0,
    daxpy_target_descriptor: GxtbKfockDescriptor::IStack628,
    daxpy_source_descriptor: GxtbKfockDescriptor::IStack670,
    source_matrix_descriptor: GxtbKfockDescriptor::Var4A0,
    loop_extent_descriptor: GxtbKfockDescriptor::Var4B8,
    daxpy_scale_descriptor: GxtbKfockDescriptor::IStack580,
    scatter_scale_descriptor: GxtbKfockDescriptor::IStack5e0,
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
const GXTB_KFOCK_OUTLINED_WORKER_SOURCE_VIEW_DESCRIPTOR_ROLES:
    [GxtbKfockOutlinedWorkerSourceViewDescriptorRole; 19] = [
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_source",
        local_stack_slot: "-0x930",
        base_expression: "-0x930 + row offset",
        source_descriptors: &[GxtbKfockDescriptor::Var4A8],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc559d", "0x1bc55a4", "0x1bc55f0"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "primary_weight",
        local_stack_slot: "-0x920",
        base_expression: "-0x920 + column offset",
        source_descriptors: &[GxtbKfockDescriptor::IStackD0],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc5564", "0x1bc5595", "0x1bc55f6"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_source",
        local_stack_slot: "-0x9c8",
        base_expression: "-0x9c8",
        source_descriptors: &[GxtbKfockDescriptor::IStack8c0],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc55d6", "0x1bc5605"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_source",
        local_stack_slot: "-0x9b0",
        base_expression: "-0x9b0",
        source_descriptors: &[GxtbKfockDescriptor::IStack800],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc55cf", "0x1bc5624"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_source",
        local_stack_slot: "-0x9d0",
        base_expression: "-0x9d0",
        source_descriptors: &[GxtbKfockDescriptor::IStack860],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc55dd", "0x1bc55fe"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "diagonal_source",
        local_stack_slot: "-0x900",
        base_expression: "-0x900 + outer-source offset",
        source_descriptors: &[
            GxtbKfockDescriptor::Var760,
            GxtbKfockDescriptor::Var720,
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
            GxtbKfockDescriptor::Var760,
            GxtbKfockDescriptor::Var720,
        ],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc556f", "0x1bc5599", "0x1bc562a"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "left_column_scale",
        local_stack_slot: "-0x910",
        base_expression: "-0x910 outer-source scale * var_878",
        source_descriptors: &[GxtbKfockDescriptor::IStack800],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc5579", "0x1bc558d"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "right_column_scale",
        local_stack_slot: "-0x968",
        base_expression: "-0x968 outer-source scale * var_878",
        source_descriptors: &[GxtbKfockDescriptor::IStack8c0],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc54b9", "0x1bc5583"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        field: "quadratic_column_scale",
        local_stack_slot: "-0x908",
        base_expression: "-0x908 outer-source scale",
        source_descriptors: &[GxtbKfockDescriptor::IStack860],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc5543", "0x1bc5558"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_source",
        local_stack_slot: "-0x9c8",
        base_expression: "-0x9c8",
        source_descriptors: &[GxtbKfockDescriptor::IStack8c0],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc59ed", "0x1bc5a10"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_source",
        local_stack_slot: "-0x9b0",
        base_expression: "-0x9b0",
        source_descriptors: &[GxtbKfockDescriptor::IStack800],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc59e6", "0x1bc5a38"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "left_column_scale",
        local_stack_slot: "-0x910",
        base_expression: "-0x910 outer-source scale * var_878",
        source_descriptors: &[GxtbKfockDescriptor::IStack800],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc5972", "0x1bc59a4"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "right_column_scale",
        local_stack_slot: "-0x968",
        base_expression: "-0x968 outer-source scale * var_878",
        source_descriptors: &[GxtbKfockDescriptor::IStack8c0],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc54b9", "0x1bc59ae"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_source",
        local_stack_slot: "-0x920",
        base_expression: "-0x920 + row offset",
        source_descriptors: &[GxtbKfockDescriptor::IStackD0],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc5990", "0x1bc59b6", "0x1bc5a1e"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "mixed_weight",
        local_stack_slot: "-0x930",
        base_expression: "-0x930 + column offset",
        source_descriptors: &[GxtbKfockDescriptor::Var4A8],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc599a", "0x1bc59ba", "0x1bc5a25"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_source",
        local_stack_slot: "-0x9d0",
        base_expression: "-0x9d0",
        source_descriptors: &[GxtbKfockDescriptor::IStack860],
        value_offset_rule: "source_index",
        evidence_addresses: &["0x1bc59f4", "0x1bc5a17"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "diagonal_source",
        local_stack_slot: "-0x900",
        base_expression: "-0x900 + outer-source offset",
        source_descriptors: &[
            GxtbKfockDescriptor::Var760,
            GxtbKfockDescriptor::Var720,
        ],
        value_offset_rule: "source_index + 1",
        evidence_addresses: &["0x1bc5985", "0x1bc59aa", "0x1bc59ce", "0x1bc5a2c"],
    },
    GxtbKfockOutlinedWorkerSourceViewDescriptorRole {
        branch: GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        field: "quadratic_column_scale",
        local_stack_slot: "-0x908",
        base_expression: "-0x908 outer-source scale",
        source_descriptors: &[GxtbKfockDescriptor::IStack860],
        value_offset_rule: "outer_source_index",
        evidence_addresses: &["0x1bc5964", "0x1bc5979"],
    },
];





#[cfg(feature = "gxtb-audit")]
const GXTB_KFOCK_ATOM_BOND_ORDER_SCALE_DESCRIPTOR_CONTRACT:
    GxtbKfockAtomBondOrderScaleDescriptorContract = GxtbKfockAtomBondOrderScaleDescriptorContract {
    cluster: GxtbKfockHadamardClusterKind::Cluster1,
    op: GxtbKfockHadamardOp::Atom,
    label: "atom_x6",
    live_object_slot: GxtbKfockObjectSlot::AtomBondOrderCorrectionScaleDescriptor,
    x64_object_slot: GxtbKfockObjectSlot::AtomBondOrderCorrectionScaleDescriptor,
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




/// Reviewed ARM64 producer boundary for the live cluster-1 atom BO scale.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_atom_bond_order_scale_descriptor_contract(
) -> &'static GxtbKfockAtomBondOrderScaleDescriptorContract {
    &GXTB_KFOCK_ATOM_BOND_ORDER_SCALE_DESCRIPTOR_CONTRACT
}



/// Reviewed x64 periodic BO dispatcher and `get_gbocorr_3d` zero-stub contract.
pub fn gxtb_get_bocorr_kmatrix_periodic_dispatch_contract(
) -> &'static GxtbBocorrKmatrixPeriodicDispatchContract {
    &GXTB_BOCORR_KMATRIX_PERIODIC_DISPATCH_CONTRACT
}



#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_outlined_worker_flow() -> &'static GxtbKfockOutlinedWorkerFlow {
    &GXTB_KFOCK_OUTLINED_WORKER_FLOW
}




/// Caller contract for x64 `get_kfock` line 3283/3297 AO-cache mutation.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_post_cluster3_ao_cache_update_contract(
) -> &'static GxtbKfockPostCluster3AoCacheUpdateContract {
    &GXTB_KFOCK_POST_CLUSTER3_AO_CACHE_UPDATE_CONTRACT
}

/// Recover x64 `fcn.0801667b` scale setup from `0x1bc4632..0x1bc4646`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_post_cluster3_worker_scales(worker_scale: Real) -> Result<PostClusterScales> {
    crate::xtb::gxtb::exchange::post_cluster_scales(worker_scale)
}

/// Apply the recovered scalar diagonal update at x64 `0x1bc4860..0x1bc4866`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_post_cluster3_worker_apply_diagonal_scale(
    diagonal: Real,
    scales: PostClusterScales,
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
    scales: PostClusterScales,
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

# g-xTB Exchange Decision Log

Purpose: keep recovered `get_kfock` exchange decisions stable across
implementation passes. This file is intentionally narrower than
`docs/gxtb-implementation-tracker.md`: it records decisions that should not be
changed back and forth without new paper, decompile, dump, or parity evidence.

Rules:

- Treat each anchored decision as append-only. If new evidence changes it, add a
  superseding entry with the evidence source and update the test that checks the
  affected anchor.
- Do not rewrite these object expressions from slot names alone. The full x64
  object expression matters because different clusters can use the same slot
  offset from different object bases.
- Keep paper equations visible in production even when binary-inactive terms are
  multiplied by an explicit `0.0` scale for parity.
- Keep raw generated C and temporary decompiler output outside production Rust;
  production code should consume reviewed semantic contracts.

## Exchange Hadamard Anchors

These rows are verified by
`get_kfock_exchange_decision_log_matches_recovered_hadamard_contracts`.

| cluster | helper order | evidence lines | object expressions |
| --- | --- | --- | --- |
| cluster1 | Shell -> Atom -> OnsiteFx -> OnsiteRi | 2648, 2662, 2672, 2682 | iVar47 + 0x4c; iVar43 + 0x350; iVar43 + 0x1a0; iVar43 + 0x290 |
| cluster2 | OnsiteFx -> OnsiteRi -> Shell | 2882, 2911, 2932 | iStack_d0 + 0x1a0; iVar55 + 0x290; iVar23 + 0x4c |
| cluster3 | Shell -> OnsiteFx -> OnsiteRi | 3120, 3148, 3175 | iVar53 + 0x4c; iStack_3c0 + 0x1a0; iVar28 |

Current source-label guard:

- `GxtbKfockHadamardScaleSourceLabels` must preserve these expressions before
  recovered Hadamard AO writeback.
- cluster3 onsite_ri_tensor source remains `iVar28`. This is a recovered bare
  object expression, not `iStack_3c0 + 0x290`.
- `gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage` may derive only
  cluster-1 `var_760` from `GxtbKfockRecoveredPreWorkerStage`. Cluster-2
  current `iStack_d0` and cluster-3 current `var_4a8` remain explicit inputs
  until their producer loop is recovered; do not synthesize them from the
  pre-worker stage.
- `gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage_and_current_source_descriptors`
  may select cluster-2 and cluster-3 current source views from caller-owned flat
  data using the recovered pointer arithmetic, but the flat data itself remains
  an explicit producer input until the surrounding source loop is recovered.
- `GxtbKfockCluster1ScaleFields` owns cluster-1 slots `0x350`, `0x1a0`, and `0x290`, while shell-scale arg4 slot `0x140` remains explicit. The owned fields are the table-backed BO scale matrix, onsite-FX tensor, and onsite-RI tensor. `iVar47 + 0x4c` is the visible arg1 shell-extent descriptor for `fcn.08031839`, not the real-valued shell-pair scale matrix.
- `gxtb_get_kfock_shell_scale_arg4_view` selects `fcn.08031839` scale values with outer stride from visible arg4 field 10 and inner stride from field 7. The helper owns only safe ndarray view selection from already lowered descriptor fields; it does not claim ownership of the current `iStack_d0 + 0x140` backing data.
- `gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero` ports only the
  recovered post-cluster2 data movement: copy `iStack_920` into the current
  `iStack_d0` source descriptor, then zero `iStack_920`. It must validate the
  source before zeroing so a rejected copy cannot destroy the scratch source.
- `gxtb_get_kfock_apply_cluster3_post_hadamard_var4a0_sequence` preserves the
  recovered post-cluster3 order: line-3211 DAXPY, line-3220/3244 DSYMM/DGEMM,
  then line-3283 DAXPY plus line-3297 scatter. Line 3220 has `beta=0`, so it
  overwrites the line-3211 `var_760` state; keep both states visible for debug.
- `gxtb_get_kfock_post_cluster3_worker_call_contract` is a caller-boundary
  anchor for `fcn.0801667b` only. It pins serial line 3309, fork line 3317, the
  duplicate `var_798` loop/control descriptors, explicit `var_4b8`/`iStack_d0`
  payloads, fork `var_878`, and hidden loop-index slot
  `(int64_t)&var_798h + 4`. The raw scalar states `auVar69._0_8_` and
  `auVar70._0_8_` must stay unlabeled until the `fcn.0801667b` body is sliced.
- The first `fcn.0801667b` body slice has only local matrix-symmetrization
  semantics: `gxtb_get_kfock_post_cluster3_worker_scales` recovers
  `diagonal_scale = -0.5 * worker_scale`, `symmetric_pair_scale =
  -0.25 * worker_scale`, and the vector pre-sign `+0.25 * worker_scale`;
  `gxtb_get_kfock_post_cluster3_worker_symmetric_pair_value` stores the same
  `symmetric_pair_scale * (left + right)` value to both sides. Keep these as
  source/update helpers until descriptor ownership is fully wired.
- `gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update` may apply
  that local `fcn.0801667b` math to an already-selected square ndarray view,
  but it is not allowed to synthesize the `arg4` descriptor view or the fixed
  `arg6` slice index. Descriptor selection remains the next unrecovered boundary.
- `gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut` may select the
  mutable square view only from explicit descriptor fields using
  `(fixed_index - fixed_lower_bound) * fixed_stride` relative to the caller data
  slice; it must not claim that raw Fortran descriptor field extraction is
  complete.
- `gxtb_get_kfock_post_cluster3_worker_current_slice_descriptor_from_x64_fields`
  owns only the reviewed x64 field adapter for `fcn.0801667b`: extent from the
  caller context, byte stride `arg4+0x400`, byte stride `arg4+0x418`, lower
  bound `arg4+0x420`, and caller-slice base for `arg4+0x3b0`. It is not a
  generic raw-memory Fortran descriptor parser and does not recover the full
  row-loop cursor lattice.
- `gxtb_get_kfock_outlined_worker_serial_hidden_stack_roles` is the only
  production mapping from line-2541 hidden stack offsets to `fcn.08016cf2`
  fan-in/loop/scale/output descriptor roles. It must remain a lossless view of
  `gxtb_get_kfock_source_setup_events`; do not promote `Var720`/`Var760`/
  `Var728` to final BO, onsite-RI, or onsite-FX labels until the worker body
  source slices and molecule parity fixtures prove the mapping.
- `gxtb_get_kfock_outlined_worker_entry_load_roles` is the reviewed callee
  entry-prologue bridge for `fcn.08016cf2`. It records explicit descriptor
  loads and hidden stack loads through `0x48(%rbx)` only; `Var728` remains
  caller-hidden but not callee-entry-recovered. Future output-cursor work must
  explain this gap instead of assuming `Var728` ownership from the caller setup
  alone.
- `gxtb_get_kfock_outlined_worker_tail_slot_seed_roles` is the reviewed bridge
  from body-local seed assignments into the tail slots. It proves `IStackD0`
  ancestry for `primary_output_base`, `mirror_output_cursor`,
  `diagonal_secondary_weight_base`, `primary_weight_cursor`, and
  `mirror_weight_base`; the primary/mirror weight bases remain mixed pointer
  arithmetic and must not be labeled BO, onsite-RI, onsite-FX, or `Var728`
  without a later slice.
- `gxtb_get_kfock_outlined_worker_same_index_source_inputs_from_views` and `gxtb_get_kfock_outlined_worker_offdiagonal_source_inputs_from_views` own only the recovered `fcn.08016cf2` source-vector element offsets. Same-index
  `primary_weight`, `diagonal_source`, and `secondary_source` use the x64
  `0x8(...)` element `+1` offset; off-diagonal `mixed_source` and
  `diagonal_source` use the same offset. These helpers do not own descriptor
  selection, source-vector backing storage, or BO/onsite-RI/onsite-FX labels.
- `gxtb_get_kfock_outlined_worker_source_base_roles` owns only the recovered `fcn.08016cf2` pre-loop source-base register/local-stack mapping. It records
  facts such as same-index `primary_source` using `%r9` from `-0x930 + row
  offset` and off-diagonal `mixed_source` using `%r9` from `-0x920 + row
  offset`. This bridges operand loads to the next descriptor-mapping slice, but
  it still must not be read as a BO, onsite-RI, onsite-FX, or final MFX label.
- `gxtb_get_kfock_outlined_worker_source_base_seed_roles` owns only the fan-in-derived source-base descriptor ancestry proved by the `fcn.08016cf2` seed block.
  It maps `-0x9c8`/`-0x968` to `iStack_8c0`, `-0x9b0`/`-0x910` to
  `iStack_800`, and `-0x9d0`/`-0x908` to `iStack_860`. The mixed cursor bases
  remain outside this fan-in-only contract so source-vector descriptor
  arithmetic cannot be confused with direct fan-in ownership.
- `gxtb_get_kfock_outlined_worker_mixed_source_base_seed_roles` owns only the recovered mixed cursor descriptor ancestry for `-0x930`, `-0x920`, `-0x928`, and `-0x900`.
  It maps `-0x930` to explicit `var_4a8h` descriptor arithmetic, `-0x920` to
  explicit `iStack_d0` descriptor arithmetic, and `-0x928`/`-0x900` to the
  hidden `var_760h`/`var_720h` pair. `var_728h` remains caller-hidden only, and
  these records still do not assign BO, onsite-RI, onsite-FX, or final MFX
  labels for the SI Eqs. 150-156 dense exchange worker.
- `gxtb_get_kfock_outlined_worker_source_view_descriptor_roles` owns only the merged source-view descriptor plan for SI Eqs. 150-156.
  It joins source operand offset rules, source-base stack slots, and seed
  descriptor ancestry for all 19 recovered `fcn.08016cf2` source fields. This
  is the handoff to future safe value producers; it still does not execute the
  dense exchange contribution or promote any slot to BO, onsite-RI, onsite-FX,
  or final MFX ownership.
- `gxtb_get_kfock_outlined_worker_fan_in_source_view_cache_from_pre_worker_stage` owns only fan-in-backed source vectors and outer-source scales.
  It lowers `-0x9c8`/`-0x968` from `iStack_8c0`,
  `-0x9b0`/`-0x910` from `iStack_800`, and `-0x9d0`/`-0x908` from
  `iStack_860`, applying recovered `var_878` only to the `-0x910` and
  `-0x968` scalar reads. Current `var_4a8`, current `iStack_d0`, and mixed
  `var_760` source-window producers remain explicit future work.
- `gxtb_get_kfock_outlined_worker_tail_weights_from_views` owns only the recovered `fcn.08016cf2` tail-store weight offsets. The primary weight uses the
  raw `%r9` cursor, diagonal secondary weight uses
  `primary_register_index + 1` from `0x8(%rsi,%rcx,8)`, and mirror weight uses
  `mirror_weight_index + 1` from `0x8(%rsi,%r10)`. The `%r10` provenance and
  backing descriptor selection remain caller-owned.
- `gxtb_get_kfock_outlined_worker_apply_source_view_slots` composes recovered `fcn.08016cf2` source-vector and tail-weight views for the SI Eqs. 150-156 dense MFX/OFX full-Fock boundary. It validates recovered branch order and binds
  each slot's tail-weight `primary_register_index` to the raw `%rcx` tail
  index before lowering through the reviewed source-slice reducers. This is a
  source/weight plumbing bridge only; descriptor backing and BO/onsite-RI/
  onsite-FX labels remain outside this layer.
- The recovered Hadamard branch remains binary-inactive through
  `GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE = 0.0` until the
  BO/onsite-RI source-producer chain is wired and parity-tested.

Current literal guard:

- `gxtb_get_kfock_hadamard_recovered_literal_prefactors` owns the reviewed
  x64 `__NLITPACK` literal table for the recovered Hadamard helper clusters.
  These literals come from `src_tblite_exchange_fock.f90.o` rodata and the
  call-site anchors around `0x0801539b..0x080160dd`. Do not replace them with
  caller-supplied tuning constants.

| symbol | type | value | use |
| --- | --- | --- | --- |
| `__NLITPACK_1.0.3.a` | `Real` | `1.0` | shell Hadamard prefactor for clusters 1, 2, and 3 |
| `__NLITPACK_2.0.3.a` | `Real` | `-4.0` | cluster-1 atom BO-correction prefactor |
| `__NLITPACK_0.0.3.a` | `Real` | `0.5` | onsite-FX prefactor for clusters 1, 2, and 3 |
| `__NLITPACK_4.0.3.a` | `Real` | `-2.0` | onsite-RI prefactor for clusters 1, 2, and 3 |
| `__NLITPACK_3.0.3.a` | `i32` | `-1` | cluster-1 onsite-FX auxiliary selector, not a `Real` prefactor |

## Recent Decision Entries

- current slice: recovered Hadamard cluster scale views now acquire x64
  literal prefactors through
  `GxtbKfockHadamardClusterScaleSet::from_recovered_literal_prefactors`, keeping
  the cluster-1 onsite-FX `-1` auxiliary selector as metadata rather than a
  real-valued multiplier.
- current slice: `GxtbKfockShellHadamardWorkerArgumentContract` now separates
  shell-helper visible arg1 extent descriptors (`+0x4c`) from the actual
  visible arg4 real scale descriptors (`+0x140` in the recovered callers).
- current slice: `GxtbKfockCluster1ScaleFields` now collects the known
  table-backed cluster-1 scale slots `0x350`, `0x1a0`, and `0x290` and attaches
  recovered cluster-1 literal prefactors only when the still-unresolved shell
  scale arg4 slot `0x140` is supplied explicitly and shape-checked.
- current slice: `GxtbKfockShellScaleArg4DescriptorInput` and
  `gxtb_get_kfock_shell_scale_arg4_view` lower the `fcn.08031839` arg4
  descriptor arithmetic into a checked strided `nsh x nsh` ndarray view.
- current slice: the x64 slicer and Rust exchange module now expose the
  post-cluster3 `fcn.0801667b` caller contract after the line-3297 scatter;
  this is the next worker-body recovery target, not an enabled chemistry term.
- current slice: the x64 `fcn.0801667b` body reducer now emits scale setup,
  diagonal scale, and symmetric pair-update operations; safe Rust ports those
  local operations without enabling a new exchange contribution.
- current slice: the first safe `fcn.0801667b` ndarray view helper applies the
  recovered symmetric matrix update after caller-side descriptor selection.
- current slice: `fcn.0801667b` now has an explicit-field current-slice
  selector for the fixed `arg6` index, with the descriptor base represented by
  the caller data slice; raw descriptor extraction remains open.
- current slice: `fcn.0801667b` now has a decompile-backed x64 descriptor-field
  adapter and composed update helper for the current slice; arbitrary raw memory
  descriptor parsing and the deeper optimized cursor lattice remain open.
- current slice: the line-2541 `fcn.08016cf2` serial hidden-stack roles are now
  typed and regression-tested against the source-setup event, keeping descriptor
  ordering explicit before BO/onsite-RI chemistry labels are assigned.
- current slice: the slicer and Rust metadata now expose 13 `fcn.08016cf2`
  entry-prologue loads, making the missing `Var728` callee load an explicit
  tracked gap.
- current slice: tail-slot seed roles now extend proven `IStackD0` ancestry to
  the primary/mirror weight bases while keeping their chemistry labels
  unresolved and keeping `Var728` out of the proven worker-body seed sources.
- current slice: same-index and off-diagonal `fcn.08016cf2` source-view
  expanders now apply the recovered `0x8(...)` element offsets to only the
  affected scalar operands, leaving descriptor selection and final chemistry
  labels explicit.
- current slice: `gxtb_get_kfock_outlined_worker_tail_weights_from_views`
  lowers the tail-store weight operand offsets from `0x1bc64f3..0x1bc6540`
  into checked view reads while keeping the off-diagonal mirror-weight index
  provenance unresolved.
- current slice: the post-cluster3 `var_4a0h` late-BLAS/scatter sequence is now
  one safe Rust boundary that returns the line-3211 intermediate, the line-3220
  overwritten `var_760`, the line-3244 `iStack_980`, and the line-3283/3297
  outputs.
- current slice: the post-cluster2 `iStack_920 -> current iStack_d0` copy and
  following `iStack_920` zero loop are now emitted by the slicer report and
  ported as a checked safe Rust boundary.
- current slice: cluster-2 `iStack_d0` and cluster-3 `var_4a8` current source
  descriptors now use checked x64 pointer arithmetic to build safe ndarray
  views before entering the pre-worker Hadamard alias bridge.
- current slice: pre-worker-to-Hadamard alias inputs now derive cluster-1
  `var_760` from the recovered source stage and validate explicit late
  cluster-2/cluster-3 source shapes.
- `2ba7e092 Validate gxtb kfock scale labels`: scale/tensor source labels are
  validated before the recovered Hadamard alias executor can write the AO
  target.
- `9f851ed4 Pin gxtb kfock object sources`: object expressions are part of the
  recovered call contract and are emitted by the x64 slicer report.
- `57c93a2f Split gxtb kfock cluster scales`: per-cluster scale sets are
  required because the x64 clusters read different object bases.
- `b15f5fc0 Emit gxtb kfock hadamard aliases`,
  `579b38a7 Prevalidate gxtb kfock hadamard aliases`, and
  `15beb362 Compose gxtb kfock hadamard aliases`: descriptor aliases are
  reviewed and prevalidated before AO target mutation.

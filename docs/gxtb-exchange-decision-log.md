# g-xTB Exchange Decision Log

Purpose: keep recovered `get_kfock` exchange decisions stable across
implementation passes. This file is intentionally narrower than
`docs/gxtb-implementation-tracker.md`: it records decisions that should not be
changed back and forth without new paper, decompile, dump, or parity evidence.

Chronology note: older entries below preserve the recovery trail. When they say
a source producer, BO alias, AO-cache handoff, or gate change is still the next
target, read that relative to the date of the entry. The current whole-SCF
production gate decision is the 2026-07-12 entry below; it supersedes the
2026-07-06 zero-gate decision for default SCF wiring.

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

## 2026-07-13 Dual Exchange Fixed-Density Ledger (serial promotion pass)

- Fixed-density probe now rebuilds H0/S/one-electron from accepted Mulliken atom
  charges when AO dimensions match (`AcceptedDensityMullikenAtomCharges`), for
  G1/parity audit only. Production SCF pre-SCF EEQBC qeff ownership is unchanged.
- Dual owner energy residuals at frozen restart (Rust known − binary electronic):
  water KFOCK `+0.189` / MFX `−0.291`; methane KFOCK `−0.170` / MFX `−0.494`;
  SO₂ KFOCK `−1.378` / MFX `−2.568`; SF₆ KFOCK `+2.763` / MFX `−1.539` Eh.
- SO₂ zero-exchange electronic residual remains ~`−7e-3` Eh; neither owner is a
  free promotion. Exclusive ownership and no universal scales remain mandatory.
- Tests: `gxtb_dual_exchange_ledger`, `gxtb_component_boundary` G1 measurements.

## 2026-07-13 Stage-0 TB1/TB3 + 6-mol Fixed-Density Ledger

- Finite binary default TB1 atom-descriptor scale is `0.5`
  (`GXTB_TB1_ATOM_DERIVATIVE_SCALE_DEFAULT`); shell-local Eq. 89 is unscaled.
  Full paper atom derivative remains available via
  `TB_GXTB_TB1_ATOM_DERIVATIVE_SCALE=1`.
- Finite binary default TB3 is the released shell-only cubic
  (`GxtbThirdOrderRuntimeMode::ReleasedShellOnly`):
  `E = 1/3 Σ_ij Γ_i τ_ij q_i² q_j`,
  `V_i = (2/3) q_i Γ_i Σ_j τ_ij q_j + (1/3) Σ_j τ_ji Γ_j q_j²`,
  SI Eq. 138 atom writeback suppressed (`V_A = 0`). Paper SI atom+shell remains
  under `TB_GXTB_TB3_MODE=paper` / `energy_paper_si` /
  `accumulate_potential_paper_si_into`.
- Fixed-density probe emits per-component `F_c` and residual
  `R_c = F_c P S − S P F_c` plus cumulative assembly order.
- SO₂/SF₆ frozen `xtbrestart` fixtures landed under
  `tests/fixtures/gxtb/{so2,sf6}/reference/`.
- Six-molecule electronic residual (Rust known − binary electronic) under
  exclusive KFOCK: water `+0.192`, methane `−0.164`, water+ `+0.069`,
  OH `+0.428`, SO₂ `−1.377`, SF₆ `+2.761` Eh. Core Δ ≈ 0.
- **SO₂ decisive:** without recovered KFOCK the electronic residual is
  `~−7e-3 Eh`; exclusive KFOCK worsens it to `~−1.4 Eh`. Keep dual exchange
  diagnostics; do **not** fit universal scales; do **not** flip default
  ownership to paper MFX without a recovered `get_kfock` source that is clean
  on SO₂ **and** water-class systems.
- G1 |S|: production H0 q-vSZP vs binary H0 export fixture relative Frobenius
  remains residual-scale (`~0.28` for water); Molden-basis fixture path still
  passes. Live SCF-path binary S under frozen restart is the next G1 capture
  before claiming `|ΔF|_F < 1e-10`.
- Public SCF acceptance remains off.

## 2026-07-12 Released KFOCK Exclusive-Owner Promotion

- `GXTB_KFOCK_HADAMARD_GATE` is active at `1.0` for default whole-SCF g-xTB
  wiring. The released `get_kfock` AO cache is the exclusive production owner
  of the combined exchange surface; paper SI Eq. 153 MFX plus Eq. 159 OFX stays
  available through the explicit `mfx_ofx_only` diagnostic owner. Mixed nonzero
  paper and released-owner weights are rejected to prevent double counting.
- The promotion is backed by the released-x64 source fixture and regression
  panels for restricted/open-shell spin normalization, Eq. 156 dynamic
  one-center overlap derivatives, the cluster-1 `S*P` orientation, and the
  recovered scalar MFX producer across s/p/d/f shell classes.
- The scalar MFX constructor now applies the binary-proven angular hardness and
  central same-shell transformations before evaluating its generalized radial
  denominator. Its analytical radial and coordinate derivatives use that same
  effective hardness rather than the earlier paper-average compatibility path.
- The one-center active-owner decision record is updated rather than hidden:
  current Rust-minus-released scalar residuals are H doublet `-0.022878983179`,
  H+ singlet `-0.003757785422`, H- singlet `+0.070062985982`, O triplet
  `-0.197637062341`, Na+ singlet `-0.003842782697`, and Cl- singlet
  `+0.184919050935` Eh. These are recovery diagnostics, not runtime correction
  terms or a claim of final one-center parity.
- Descriptor tracing also promotes the SI Eq. 89 first-order onsite atom
  derivative. The legacy one-center residual subtracts this newly owned atom
  potential so enabling the exact writer does not duplicate its contribution.
- This supersedes the 2026-07-06 zero-gate ownership decision. Older entries
  remain below as recovery history; their statements that released KFOCK is a
  diagnostic-only branch are no longer the production policy.

## 2026-07-06 Whole-SCF Promotion Update

- `GXTB_KFOCK_HADAMARD_GATE` is deliberately `0.0` for default whole-SCF g-xTB
  wiring. The released whole-SCF exchange surface is the SI MFX plus OFX Fock;
  enabling the recovered `get_kfock` Hadamard replay in addition to OFX changes
  the closed-binary SCF trajectory and duplicates onsite-exchange content.
- Table-backed constructors still carry the recovered `get_kfock` replay state
  for diagnostics. Explicit term weights may enable it for fixture validation,
  but default source generators expose that branch as inactive metadata.
- The recovered full-Fock DIIS policy and mixed source-state handoff now track
  the closed-binary water convergence cycle count closely. This is not an
  end-to-end total-energy parity claim: dense-Fock/source residual
  reconciliation and unresolved fixture-source families remain open.

## 2026-07-02 Production Gate Decision

Superseded for default whole-SCF wiring by the 2026-07-06 entry above.
- `GXTB_KFOCK_HADAMARD_GATE` is deliberately active at `1.0` for the D4-off
  electronic g-xTB exchange path. The active route is the table-backed combined
  exchange constructor carrying `GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges`.
- The SCC dense-Fock hook passes `wfn.qsh[0]` into `DenseFockInput`; the recovered
  K-Fock runtime refreshes the Eq.155/159 one-center tensor from those live shell
  charges before Fock and energy evaluation.
- The source-generator diagnostic surface now has an explicit shell-charge-aware
  method for the active branch. The table-only source helper remains MFX/OFX-only
  and reports a zero recovered K-Fock source because it has no live shell-charge
  input.
- Scope: this is a D4-off electronic exchange decision. The revD4 descriptor row
  remains visible and excluded from this gate. The fixed table-derived
  `from_gxtb_tables` one-center tensor remains a residual diagnostic and is not
  the active production source.
- ARM64 `xtb` validation was run against `ref/xtb-gxtb/gxtb_arm64_parity_test`
  with Rust `--dispersion none` compared to `xtb_total - xtb_dispersion`.
  Residuals in Eh are: water `+0.254606`, methane `-1.283250`,
  water cation `+0.064695`, hydroxyl radical `+0.290175`, PCl3 `-1.978384`,
  UO2Cl2 `-2.209628`, and high-spin FeCl2 `+1.107644`. This is an explicit
  production gate decision, not a claim that full molecular energy parity is
  closed.
- The gate removes the non-H/O runtime blocker in the table-backed constructor:
  PCl3, UO2Cl2, and high-spin FeCl2 all construct and run through the
  shell-charge-aware source path. FeCl2 now converges in this D4-off probe.
- Release timing probes show no small-system performance blocker from the active
  branch: water runs 65 SCF iterations with `total_loop_ms=1.705`, and methane
  runs 15 iterations with `total_loop_ms=0.626`. In both probes the
  `fock_assembly_other` bucket, which includes the active recovered exchange
  work, stays below one millisecond total.
- One-center regression tests keep the released-binary scalar references and now
  record the accepted active-gate residuals explicitly. Those residuals are
  deliberate gate evidence, not hidden retuned references.

## Paper Equation Boundary

- SI Sec. 1.15 Eq. 153 is the active dense MFX Fock matrix boundary:
  `mfx_fock_matrix_compact` owns the four matrix/Hadamard terms and the `-1/8`
  coefficient.
- SI Sec. 1.16 Eq. 159 is the active dense OFX onsite-correction boundary:
  `ofx_fock_from_dual_density` owns the paper-level Fock contribution using
  `P_tilde` from Eq. 156 and `Lambda` from Eq. 155.
- The recovered `get_kfock` Hadamard clusters, BO damping, onsite-FX producer
  calls, and onsite-RI helper calls sit below that paper boundary as binary
  source/owner recovery. Do not retune Eq. 153 or Eq. 159 to explain those
  branches; use the older `ref/g-xtb` `df43e00` `setfock_*` routines only as
  secondary evidence when the SI equations and current x64/ARM64 traces leave a
  concrete ownership question open.
- 2026-06-30 charge/Fock recovery rule: implement and test the paper equation
  first, then compare with the released binary. A recovered cache/writeback
  residual is not enough to promote a dense-Fock branch into runtime wiring
  unless the paper-level source term remains visible and any binary-specific
  adapter is named, gated, and fixture-backed.
- 2026-06-30 fixture-use rule: fixtures may pin binary descriptors and parity
  targets, but cached expected output must not be added into a Rust runtime
  result. Runtime exchange changes need paper equations or recovered binary
  producers, not output deltas.
- 2026-06-30 dense `get_kfock` status: the product-source producer,
  onsite-RI/BO aliasing, Hadamard clusters, and AO-cache mutation are already
  recovered at component and explicit-runtime level. The zero gate remains
  because default table-derived replay is not binary-clean; the current water
  table-derived path misses AO `F(0,0)` by `-6.143850659936501e-4 Eh`
  (`expected - actual`). Do not remove `GXTB_KFOCK_HADAMARD_GATE` until default
  SCF parity closes from paper/binary algorithm evidence. A binary residual is
  comparison evidence only and must not be added back into Rust output.
- 2026-06-30 source-producer guard: `get_kfock` producer recovery must keep the
  SI terms visible. Wired: Eq. 153 source-family matrices `P*S`, `S*P`,
  `0.5*S*P*S`, and `P`; Eq. 156/159 `Ptilde`; and the Eq. 153 `gamma o P`
  product source through AO gamma. Water call-2 proves
  `x6 != alpha*Lambda0`, so Eq. 155 `Lambda0` stays fixed and the Hadamard
  gate stays `0.0` until the paper-shaped producer is default-wired.
- 2026-07-01 x86 onsite-FX producer guard: the live `x6` producer boundary is
  `tblite_exchange_fock_mp_get_onsite_kmatrix_` at `0x1bfabf0` calling
  `tblite_exchange_fock_mp_get_gons_`. The wrapper passes fixed Eq.155
  `Lambda0` from `exchange_fock+0x208`, alpha from `+0x30`, `pg_fock_kq` from
  `+0x390`, a runtime descriptor rebased from `arg3+0x308/0x338/0x358/0x360`,
  and output 1 at `cache+0x1a0`. The adjacent water descriptor matches
  `-alpha*Lambda0*pg_fock_kq`, so the live `x6` belongs to the Eq.155/159
  producer family without retuning `Lambda0`.
- 2026-07-13 x86 scalar-exchange call-chain recovery: the static, symbol-rich
  `ref/xtb-gxtb/gxtb_x64/bin/xtb` binary places
  `tblite_exchange_type_mp_get_potential_w_overlap_` at `0x1c0c900`. At entry,
  `%rdi` is the wrapper, `*(%rdi)` is the exchange object, and
  `*(%rdi+0x38)` is its vtable. Vtable slot `+0x60` resolves to
  `tblite_exchange_fock_mp_get_onsite_kmatrix_` at `0x1bfabf0`; slot `+0x80`
  resolves to `tblite_exchange_fock_mp_get_kfock_` at `0x1bc0510`. The wrapper
  calls onsite K-matrix first and dense KFOCK second, then copies cache fields
  into the potential. The onsite wrapper calls `get_gons_`; this proves call
  order and upstream participation, but does not by itself assign the final
  scalar shell writer.
  Recovery ran under QEMU remote debugging because native ARM gdb cannot
  ptrace the translated x86 process. The required container boundary was
  `docker run --rm --platform linux/amd64 --privileged --cap-add=SYS_PTRACE
  --security-opt seccomp=unconfined --security-opt apparmor=unconfined
  --security-opt label=disable ...`; inside it the target was launched as
  `qemu-x86_64 -g 1234 .../xtb ...` and inspected with
  `gdb-multiarch`/`target remote :1234`. The next unresolved fact is the exact
  descriptor written between the return from onsite K-matrix (`0x1c0cccc`)
  and the return from dense KFOCK (`0x1c0ccf5`).
- 2026-07-13 x86 scalar-cache ownership correction: a live QEMU/gdb capture at
  the two return boundaries proves `cache+0x428` is the rank-2 `[nsh,nspin]`
  descriptor copied into potential `vsh` at `potential+0x68`. For accepted
  water it contains `[0, 8.1628843680967494e-5,
  8.1628843680967494e-5, 0]` after `get_onsite_kmatrix`, which misses the
  released writer by `3.0311265454653347e-2`. After `get_kfock` the same base
  and descriptor header contain `[0.030311265454653312,
  0.026149043538207132, 0, 0]`, matching the frozen ARM64 writer delta to
  `3.47e-17`. `cache+0x3b0` is instead rank-3 `[nao,nao,nspin]` and is copied
  into the dense AO potential at `potential+0x218`. Therefore the final scalar
  source is a `get_kfock` return product, not the direct onsite return and not
  the AO cache. The durable evidence is
  `water/exchange_scalar_cache.json` plus
  `var/gxtb_recovery/o6_exchange_scalar_cache/water_raw.gdb.txt`.
- 2026-07-13 x86 scalar-worker store/descriptor closure: the `.A` worker at
  `0x1bd2412` has exactly three scalar-cache stores: `0x1bd3637` for the
  same-shell/terminal accumulation, `0x1bd366c` for the first off-diagonal
  destination, and `0x1bd3678` for its reciprocal. At worker entry,
  `cache+0x218` is rank-3 `[2,2,4]` `d Lambda_q[t,s]/d q_r`, `cache+0x2f0` is
  rank-2 `[2,4]` rotational same-shell response, and `cache+0x3b0` is rank-3
  `[6,6,1]` half-`S*P*S`. The words at `cache+0x3f0`, `+0x400`, `+0x408`,
  `+0x418`, and `+0x420` are bounds/strides of the `+0x3b0` descriptor, not
  separate descriptors. The OpenMP closure supplies `S*P`, `diag(P)`,
  `diag(S*P)`, `diag(S*P*S)`, and restricted spin scale `0.5`.
- 2026-07-13 x86 scalar-worker causal closure: at the final water invocation,
  the baseline vector is `[0.030311265454653936,0.026149043538208089,0,0]`.
  Zeroing `cache+0x218` gives `[0,-0.0022513042883609362,0,0]`; zeroing
  `cache+0x2f0` gives
  `[0.030311265454653936,0.028400347826569024,0,0]`; zeroing both gives zero.
  The isolated contributions recompose with exactly zero residual.
- 2026-07-13 rendered-SI scalar replay closure: equations were read visually
  from rendered SI page images 79--82 only. With `A=S*P`, `B=S*P*S`, `H=B/2`,
  and spin scale `s`, the ordered local-shell-pair coefficient is
  `-s/8 sum(A_tu^2) - s/16[tr(P_tt)tr(B_uu)+tr(B_tt)tr(P_uu)]
  - s/8 tr(A_tt)tr(A_uu) - s/4 sum(P_tu H_tu)`; the same-shell rotational
  coefficient is `s/2 sum(A[mu,nu]A[nu,mu]) + s sum(P_tt H_tt)`. The
  transpose-aware rotational product is required for d-shell/general
  nonsymmetric `S*P` blocks; water alone cannot distinguish it from a square.
  Contracting these with `cache+0x218` and `cache+0x2f0` matches the released water scalar vector at
  `9.47e-16`. The diagnostic Rust helper is intentionally not production-wired
  until the O6.2 all-element source gate passes.
- 2026-07-13 O6.2 all-element source closure: the default product-source table
  now lowers released Eq.153 AO gamma for every `Z=1..103`; the former H/O-only
  default and its `unsupported Z` rejection are removed. The fitted H/O rule
  set is retained only as an explicitly requested historical water oracle.
  Live x86 final-worker captures prove species maps C/H, S/O, S/F, and Na/Cl;
  `cache+0x218` shapes are `[2,2,6]`, `[3,3,7]`, `[3,3,15]`, and `[3,3,5]`.
  The corresponding transcripts and SHA-256 values are frozen in
  `crates/tb/tests/fixtures/gxtb/exchange_element_domain.json`.
- 2026-07-13 O6.3 scalar production closure: SO2/SF6 worker captures prove the
  closure matrices are built from the sum of the two spin densities while the
  descriptor scalar remains `0.5`; the scalar result is written only to charge
  channel zero. `cache+0x218` and `cache+0x2f0` reuse local-shell indices across
  atoms, so the coefficient contraction must be restricted to the current
  atom's global shell window. The rotational contraction is
  `sum A[mu,nu]A[nu,mu]`, not `sum A[mu,nu]^2`; d-shell SO2 distinguishes the
  two. With those ownership rules, the four-case source/AO maximum error is
  `7.63e-17` and source/AO duality error is `6.78e-21`.
- 2026-07-13 O6.4 density-matched product-source boundary: captures must run
  with the exact owner `reference/xtbrestart` copied into a clean x86 run
  directory. Without it, public call 1 is an initial-guess state and is not an
  O0/O1 oracle. With the restart, public `get_kfock` call 1 reaches the active
  `.A` line-3220 setup at `0x1bd19b5`; `rbp-0x8d0` is rank-2 `[nao,nao]`, once
  per spin. The ten matrices are frozen by transcript SHA in
  `dense_product_source_handoff.json`. Eq.156 and live-shell route selectors
  currently share the same AO-gamma product-source table, which misses the
  released matrices by `6.31e-4..8.12e-3`. Per-state three-plane inversion
  recomposes at worst `4.13e-13`, localizing the defect to upstream coefficient
  ownership; per-state fitted tables are explicitly not production candidates.
- 2026-07-13 O6.4d--f invariant product-source closure: rendered SI page 77 was
  read visually. Across all ten O0-bound matrices, `gamma∘P` is the best of
  eight unfitted Eq.153 handoff candidates but misses by `6.31e-4..8.12e-3`;
  the full four-term Eq.153 handoff preimage is rejected at `2.86..9.42`.
  The inverse-based diagnostic reports the forward residual
  `||S X S - Eq153Bracket||` and is excluded from release gates. Water ptrace
  stage captures at `0x1bd1726/0x1bd172b`, `0x1bd1803/0x1bd1808`,
  `0x1bd18b5/0x1bd18ba`, and `0x1bd19a7` prove rank-2 `iStack_920` starts at
  zero, receives shell-Hadamard, onsite-FX, and onsite-RI writes in that order,
  and is unchanged by the late DAXPY. The source descriptor is the current
  density for all three helpers. Their scale owners are the all-element shell
  gamma table, released rank-3 `cache+0x1a0`, and released rank-2
  `cache+0x290`, with literals `1`, `0.5`, and `-2`. Rust therefore owns the
  invariant constructor `gamma∘P + 0.5*cache1a0∘P - 2*cache290_same_shell∘P`,
  which matches all ten line-3220 matrices at worst `2.22e-16`. The ten-matrix
  claim is exact Rust writer-sequence replay against frozen binary handoffs;
  only water currently owns durable binary stage-mutation capture.
- 2026-07-13 O6.5a explicit-runtime closure: normal combined exchange constructs the
  live-shell `get_gons` KFOCK source unconditionally. Environment controls for
  source route, exchange weights, and same-center exchange scales are deleted;
  fixed-tensor and Eq.156 constructors remain direct diagnostics only. Any
  remaining alternate normal-route cleanup is deferred to O6.5b after O6.7;
  deleted environment selectors must not be restored.
- 2026-07-13 O6.6 historical RED localization: despite exact line-3220 input,
  the then-current isolated dense KFOCK missed all ten matrices (relative
  `0.438..0.514`, maximum absolute `0.122..0.420`, exact symmetry). This RED
  result is retained only as localization evidence; the closure below
  supersedes it.
- 2026-07-13 O6.6 GREEN closure: corrected restart-bound x86 capture proves
  cluster-1 shell, atom-BO, and onsite-RI consume `S*P`, while onsite-FX
  consumes `P*S`; the onsite-FX source constructor spans all atoms. Rizin
  confirms the call sequence around `0x1bd08f0`, and a targeted Ghidra 12.1.2
  headless decompile records the surrounding named functions. The single
  native-amd64 `gxtb-o6-x86` container owns Ghidra, Rizin 0.9.1, GDB, JDK 21,
  the `/work` bind, privileged mode, `CAP_SYS_PTRACE`, `seccomp=unconfined`, and
  `apparmor=unconfined`; Docker is used only for x86 execution/tooling. The
  exact ten-matrix gate passes at worst relative
  `1.1872695394649688e-15` and maximum absolute
  `1.2212453270876722e-15`.
- 2026-07-13 O6.7/O6.5b closure: binary pre-exchange plus Rust KFOCK matches
  binary final at worst `1.3322676295501878e-15`; production recomposition and
  final-minus-pre dense delta pass at worst `8.8817841970012523e-16`. Stale
  normal-runtime aliases are deleted and the selector scan is empty. Direct
  full production-vs-released pre-exchange comparison remains an ignored
  dependency diagnostic because current-charge repulsion/D4 and unrestricted
  spin belong to O10/O7, not exchange ownership.
- 2026-07-13 O11 derivative obligation: O6 proves density/Fock behavior only.
  Coordinate derivatives of the invariant KFOCK product source must include
  `gamma`, live `cache+0x1a0`, and same-shell `cache+0x290`. The historical
  product-table overlap derivative does not close that future gate.
- 2026-07-01 runtime descriptor recovery: the runtime source is the
  charge-channel shell-charge scaling source for the SI Eq. 155/159 onsite-FX
  Lambda field. The paper-named Rust helper is
  `gxtb_ofx_eq155_charge_scaled_lambda_fields`, which evaluates
  `alpha*Lambda0*(1 - pg_fock_kq*q_shell)` plus the matching
  `-alpha*Lambda0*pg_fock_kq` Eq. 159 derivative field. The raw address stays
  in the evidence contract only; public names must use the paper role.
- 2026-07-01 tensor-level `get_gons` recovery:
  `gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges` now lifts the
  recovered Eq. 155/159 `get_gons` store block into one-center tensors for the
  live Lambda output, the negative charge-derivative Lambda output, and the
  normalized `l > 0` outputs. `gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges`
  consumes the recovered live Lambda output instead of duplicating the formula.
- 2026-07-01 replay wiring guard: the explicit dense `get_kfock` replay path
  now builds the one-center source tensor from fixed Eq.155 `Lambda0`,
  `pg_fock_kq`, and source-shell charges through
  `gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges`, with
  `GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges` consuming it. This
  wires the recovered Eq.155/159 source into replay.
- 2026-07-01 live SCC handoff guard: `DenseFockInput` now carries optional
  charge-channel shell charges, and the SCF driver passes `wfn.qsh[0]` to dense
  Fock calls. The default combined dense-exchange runtime carries a zero-scaled
  live K-Fock replay object and refreshes its Eq.155/159 tensor from those shell
  charges, but this still does not move `GXTB_KFOCK_HADAMARD_GATE`.
- 2026-07-01 onsite-RI/BO and post-cluster3 replay guard:
  `GxtbKfockOnsiteRiBoReplaySources` owns the recovered local-correction source
  families `P*S`, `0.5*S*P*S`, and `P` plus the table-backed finite BO damping,
  onsite-FX tensor, and onsite-RI tensor. `GxtbKfockDenseFock::replay_for_density`
  threads that bundle through the pre-line-3220 source stage, line-3220/3244
  dense loop entry, and post-cluster3 AO-cache handoff. This makes the replay
  state inspectable without activating the zero-gated Hadamard contribution.
- 2026-07-01 source-producer AO-cache replay guard:
  `GxtbKfockDenseFock::replay_for_density` now stores the Eq. 153/159
  source-family planes and the recovered pre-line-3220 product source before the
  dense handoff. The water call-2 fixture proves this product source equals the
  binary AO-cache owner recovered from line 3220/3244. The next recovery target
  is released-binary molecular Fock parity, not a cached-output repair or
  `Lambda0` retune.
- 2026-07-01 no-D4S-rev parity guard: comparing
  `parity_properties --method gxtb --dispersion none --no-gradient` against
  released-binary `total - ErevD4` keeps large molecular residuals
  (`-9.952565e-1 Eh` water, `-8.084366e-1 Eh` methane,
  `+2.755847e-1 Eh` water cation). Fixed-density `xtbrestart` component
  comparison shows exact core increment and negligible D4 deltas, while the
  electronic residuals remain `-1.587671e-1 Eh`, `-6.544743e-1 Eh`,
  `+1.967631e-1 Eh`, and `+6.008625e-1 Eh` for water, methane, water cation,
  and hydroxyl. Therefore `GXTB_KFOCK_HADAMARD_GATE` must still wait for
  broader fixed-density electronic/Fock parity; D4S-rev is not the current
  exchange-recovery surface.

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
- `GxtbKfockCluster1ScaleFields` owns table-backed cluster-1 scale slots
  `0x350`, `0x1a0`, and `0x290`, while shell-scale arg4 slot `0x140` remains
  explicit. The BO scale descriptor is named
  `AtomBondOrderCorrectionScaleDescriptor`: x64 `get_kfock` materializes it as
  `object + 0x350`, and the ARM64 parity-test build materializes the same
  source-level role as `x28 + 0x310`. `iVar47 + 0x4c` is the visible arg1
  shell-extent descriptor for `fcn.08031839`, not the real-valued shell-pair
  scale matrix.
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
- ARM64 water call-2 internal probes now pin the final AO-cache write boundary
  to the `GOMP_parallel` worker at caller address `0x1000cc130`. Snapshots at
  `0x1000cbfa8` and `0x1000cc108` still have large positive final-cache
  aliases, while the snapshot at `0x1000cc134` exactly matches the return
  cache for `cache_plus_0x318`/`0x328`/`0x340`/`0x368`. The worker target is
  `__tblite_exchange_fock_MOD_get_kfock._omp_fn.1` at `0x1000c86a0`, whose
  body performs the same local symmetrization as the safe Rust
  post-worker primitive: diagonal `-0.5 * worker_scale`, off-diagonal
  `-0.25 * worker_scale * (left + right)`.
- The checked water call-2 fixture carries the `0x1000cc108` pre-worker and
  `0x1000cc134` post-worker AO-cache snapshots. The Rust test may use the
  existing safe worker helper with worker scale `0.5` to prove that local
  transformation, but this does not resolve descriptor selection for the
  production dense Fock path.
- `gxtb_get_kfock_apply_post_cluster3_ao_cache_update_and_final_symmetrization`
  now replays the captured downstream AO-cache mutation as one artifact
  boundary: line-3283 row-slice DAXPY into the final cache descriptor,
  line-3297 diagonal scatter, then the final `fcn.0801667b` symmetric worker.
  The row-slice target orientation is deliberate and differs from the earlier
  column-scaled source-field DAXPY helpers. This closes the final AO target
  mutation mechanics, but the decoded late scale vectors remain explicit until
  BO/onsite-RI/onsite-FX source ownership is recovered.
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
- `gxtb_get_kfock_post_cluster3_worker_current_slice_descriptor_from_x64_full_fields`
  additionally owns the recovered `arg4+0x408` second-dimension lower bound and
  `arg4+0x3f0` diagonal lower bound for `fcn.0801667b`. These fields shift the
  selected `arg4+0x3b0` storage base before the symmetric update; invalid
  negative effective bases must be rejected before view construction.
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
- `gxtb_kfock_worker_fanin_cache_from_pre_stage` owns only fan-in-backed source vectors and outer-source scales.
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
- current slice: `GxtbKfockCluster1ScaleFields` now collects the table-backed
  cluster-1 candidate slots `0x350`, `0x1a0`, and `0x290` and attaches recovered
  cluster-1 literal prefactors only when the still-unresolved shell scale arg4
  slot `0x140` is supplied explicitly and shape-checked. Later ARM64 producer
  evidence keeps the live atom-helper `x6` payload separate from the `0x350`
  table wrapper.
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
- current slice: the ARM64 `mfx-get-kfock` fixture-curation boundary is pinned
  to register `x3` as density, register `x4` as overlap, and return-state
  `cache_plus_0x368` as the AO Fock cache copied later by
  `get_potential_w_overlap`. `mfx_get_kfock_fixture_from_lldb_capture()` owns
  only that raw-capture-to-fixture translation; it does not assign final
  BO/onsite-RI/onsite-FX source labels or enable the recovered branch in
  default SCF exchange.
- current slice: the same raw cache scan proves `cache_plus_0x318`,
  `cache_plus_0x328`, `cache_plus_0x340`, and `cache_plus_0x368` are exact
  aliases of the final water call-2 AO cache. The nonzero return-delta
  descriptors at `cache_plus_0x388`, `0x398`, `0x3b0`, and `0x3d8` are tracked
  separately; they are evidence for the next AO-cache ownership/source
  producer slice, not an alternate expected-cache selector.
- current slice: `ao_fock_cache_entry` and `ao_fock_cache_delta` now preserve
  the raw `cache_plus_0x368` entry matrix and return-minus-entry matrix. Water
  call 2 starts the final AO-cache aliases from zero, so the Rust fixture gate
  requires `entry + delta == ao_fock_cache`.
- current slice: those smaller nonzero descriptors are now classified as
  `working_ao_fock_delta_aliases` by matching the direct
  `cache_ao_fock_0x3b0` return descriptor. This preserves the distinction
  between the changed working AO-Fock descriptor family and the final
  `cache_plus_0x318`/`0x328`/`0x340`/`0x368` AO-cache aliases.
- current slice: the curated water call-2 fixture also stores the direct
  `cache_ao_fock_0x3b0` return matrix as `working_ao_fock_delta`. This is a
  checked intermediate payload for post-worker/source-producer comparisons; it
  is not the final AO-cache matrix and must not be used to close the strict
  dense-Fock gate by fixture substitution.
- current slice: the same fixture now records
  `working_ao_fock_delta_source_descriptor = cache_ao_fock_0x3b0`, so the
  intermediate matrix and its cache-scan aliases remain tied to the exact
  return descriptor that produced them.
- current slice: the cache-scan fixture now records unique backing-base groups
  for the final AO-cache aliases (`0x101f18950`) and the working AO-Fock delta
  aliases (`0x8c4c00d80`). This proves the two changed descriptor families are
  distinct return-state allocations, not alternate views of the same AO target.
- current slice: the fixture now records exact matrix-match provenance across
  return descriptors and return-minus-entry deltas. In the current water call-2
  raw dump, the final AO cache appears exactly only in the four
  `cache_scan_descriptors_return` aliases (`cache_plus_0x318`, `0x328`,
  `0x340`, `0x368`) and their cache-scan deltas. The working AO-Fock delta
  appears at direct descriptor `cache_ao_fock_0x3b0`, cache-scan aliases
  `0x388`/`0x398`/`0x3b0`/`0x3d8`, and stack owner `sp_plus_0x68` at offset
  four. Therefore the current entry/return capture does not contain a separate
  upstream final-cache source window; the remaining ownership proof needs an
  internal `get_kfock` probe.
- current slice: the raw stack descriptors now tie the working AO-Fock delta to
  `sp_plus_0x68`: its stack base is `0x8c4c00d60`, and the cache
  `cache_ao_fock_0x3b0` base `0x8c4c00d80` begins four doubles into that stack
  descriptor. This narrows the post-worker ownership path without treating the
  working delta as the final AO cache.
- current slice: the same `sp_plus_0x68` stack owner now preserves raw
  `header_words` and `extent_candidates` in the water call-2 fixture. The
  header belongs to the intermediate working AO-Fock allocation and confirms
  the four-double offset; it does not by itself identify the dense AO-cache
  correction still missing from MFX+OFX.
- current slice: the fixture also stores the `sp_plus_0x68` return-minus-entry
  window at that four-double offset as
  `working_ao_fock_delta_stack_window_delta`; the Rust fixture gate requires it
  to equal `working_ao_fock_delta`.
- current slice: `gxtb_get_kfock_working_ao_fock_delta_contract` now exposes
  this intermediate owner as a typed Rust contract. It records the x64
  `get_kfock_.a` entry at `0x1bc0570`, the `cache_ao_fock_0x3b0` source
  descriptor, the working aliases `cache_plus_0x388/0x398/0x3b0/0x3d8`, the
  final-cache aliases `cache_plus_0x318/0x328/0x340/0x368`, the `sp_plus_0x68`
  four-double stack window, and the two observed water call-2 nonzero delta
  entries. This is still below SI Eq. 153/159 and must not be used as a final
  AO-cache correction.
- current slice: the unchanged nonzero cache-scan source-family candidate at
  `cache_plus_0x130`/`0x140`/`0x158`/`0x180` is now preserved separately. The
  aliases share base `0x101f15960`, are zero-delta across get_kfock entry/return,
  and expose a checked `current_source_candidate_base_prefix` whose first row
  starts `[0.0, 0.025076102184833006, 0.025076102184833006,
  0.008741410456629127, 0.0, 0.0]`. This is raw base-prefix evidence only; the
  descriptor headers still need semantic lowering before treating it as a
  logical AO or shell-scale view.
- current slice: the fixture now also records every sane unchanged nonzero
  cache-scan backing group in `unchanged_nonzero_base_groups`. Water call 2 has
  six such groups at `0x101f15960`, `0x101f159c0`, `0x101f15a40`,
  `0x101f15a80`, `0x101f15de0`, and `0x101f15ee0`; the obvious finite-looking
  garbage group at `0x100000001` is excluded by the converter's sanity bound.
  This keeps stable source-family evidence available without confusing it with
  the changed final AO-cache and working AO-Fock delta groups.
- current slice: each unchanged source-family group now records
  `descriptor_start_alias` when the sliding cache scan includes the window whose
  raw `base_word_index` is zero. For water call 2 these starts are
  `cache_plus_0x180`, `0x1f0`, `0x2b8`, `0x310`, and `0x8c0`; the final
  `0x101f15ee0` group stays null because the 0x900-byte scan truncates before
  its descriptor-start window. This prevents later source lowering from
  mistaking an overlapping alias for the actual Fortran descriptor start.
- current slice: those descriptor-start aliases now also preserve the raw
  `header_words` and `extent_candidates` from the LLDB descriptor window. These
  are retained as shape clues only; they do not yet lower the stable source
  groups into resolved logical Fortran descriptors.
- current slice: `fcn.0801667b` now has an explicit-field current-slice
  selector for the fixed `arg6` index, with the descriptor base represented by
  the caller data slice; raw descriptor extraction remains open.
- current slice: `fcn.0801667b` now has a decompile-backed x64 descriptor-field
  adapter and composed update helper for the current slice; arbitrary raw memory
  descriptor parsing and the deeper optimized cursor lattice remain open.
- patch.tmp review: the post-cluster3 `fcn.0801667b` evidence is merged into
  the current free-function fold design rather than the stale
  `GxtbKfockFiniteProducer` wrapper shown in the patch. The binary launches
  this worker after the cluster-3 `var_4a0h`/scatter segment (`0xd8c7..0xd940`,
  serialized call at `0xda3b`). Its `arg4` descriptor reads include
  second-dimension stride `arg4+0x400`, fixed-dimension stride/lower bound
  `arg4+0x418`/`0x420`, base pointer `arg4+0x3b0`, and square extent
  `arg4+0x3f0`. The lowered Rust boundary keeps that storage caller-owned and
  applies only the local rewrite: diagonal `-0.5*w*D_ii` and off-diagonal
  `-0.25*w*(D_ij+D_ji)` written symmetrically.
- current slice: the three-cluster descriptor fold now replays the recovered
  line-2541 worker boundary, cluster-1/2/3 Hadamard helper order, post-cluster2
  `iStack_920 -> iStack_d0` copy/zero, post-cluster3 `var_4a0h` source
  sequence, and the following `fcn.0801667b` selected-slice rewrite as one
  non-SCF artifact boundary. The post-worker `arg4` storage remains
  caller-owned; the mapping from that descriptor slice to the AO-cache
  correction is still open.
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
- current slice: `fcn.08016cf2` source-view builders now join the recovered
  fan-in cache (`iStack_8c0`, `iStack_800`, `iStack_860`) with caller-selected
  current windows (`var_4a8`, `iStack_d0`, and `var_760`/`var_720`) for
  same-index and off-diagonal worker views. This remains descriptor plumbing;
  the cache/output writeback is not SCF-active.
- current slice: current-source cache windows can now be selected directly from
  recovered descriptor matrices. The helper maps `-0x930` to the current
  `var_4a8` outer-source column window, `-0x920` to the current `iStack_d0`
  outer-source column window, `-0x928` to the current `var_760` outer-source
  column window, and `-0x900` to the current `var_760` outer-source row window.
  Chemistry labels and SCF activation remain unresolved.
- current slice: source-view slots can now be composed from a recovered
  pre-worker stage plus current `var_4a8`/`iStack_d0`/`var_760` matrices. This
  reuses the fan-in cache builder, the current-matrix cache builder, and the
  branch-checked cache-slot assembly so the caller no longer hand-builds
  per-slot source caches.
- current slice: the line-2541 `var_710` rewrite can now consume the same
  pre-worker stage plus current descriptor matrices directly. The wrapper
  composes matrix-backed source-slot construction with the reviewed
  primary/mirror output merge and keeps the recovered branch outside default
  SCF exchange.
- current slice: the line-2541 `var_710` rewrite also has a density/overlap
  source-producer entry point. It uses the binary-observed
  `density -> var_4a8/var_c80` and `overlap -> var_4a0` mapping plus a
  descriptor-selected `iStack_920` source factor, while keeping current
  `iStack_d0` and final BO/onsite-RI chemistry labels explicit.
- current slice: the density/overlap source and pre-worker stage can now use
  `overlap` itself as the `iStack_920` product source factor. This moves the
  overlap-backed `var_4a0` product rule to the earliest source-producer
  boundary and leaves later line-2541/fold wrappers as consumers of the same
  recovered stage rather than owners of a hand-built source-factor descriptor.
- current slice: descriptor-complete Hadamard source construction now has a
  checked boundary above the AO cluster writer. It combines recovered pre-worker
  `var_760` with independent `iStack_bc0`/`iStack_b60`/`iStack_b00` and
  `iStack_aa0`/`iStack_a40`/`iStack_9e0` sources, so future BO/onsite-RI/
  onsite-FX producers no longer have to enter through the lossy alias wrapper.
- current slice: the three-cluster descriptor fold now has a late-source
  complete variant. Cluster 1 still uses the line-2541 `var_760` source, but
  clusters 2 and 3 consume independent `iStack_bc0`/`iStack_b60`/`iStack_b00`
  and `iStack_aa0`/`iStack_a40`/`iStack_9e0` descriptor sources before the
  same copy/zero and post-cluster3 `var_4a0h` sequence. This removes another
  lossy alias shortcut without enabling the recovered branch in default SCF.
- current slice: that complete-late fold now has a recovered-matrix wrapper.
  The wrapper builds line-2541 source slots from the recovered pre-worker stage
  plus current `var_4a8`/`iStack_d0`/`var_760` matrices, then delegates into
  the descriptor-complete late-source Hadamard path. It removes a hand-built
  source-slot boundary but still leaves final BO/onsite-RI/onsite-FX producer
  labels and SCF activation open.
- current slice: the complete-late fold now also has the overlap-backed
  density/overlap source-producer wrapper. It lowers the binary-observed
  `density -> var_4a8/var_c80` and `overlap -> var_4a0` roles, uses `overlap`
  as the recovered `iStack_920` product source, and then enters the independent
  late-source Hadamard path. Late BO/onsite-RI/onsite-FX producer labels remain
  explicit and the recovered branch is still inactive in default SCF.
- current slice: the complete-late fold now reaches the following
  post-cluster3 `fcn.0801667b` rewrite from both recovered-matrix and
  overlap-backed density/overlap entry points. The bridge keeps the independent
  late `iStack_bc0`/`iStack_b60`/`iStack_b00` and
  `iStack_aa0`/`iStack_a40`/`iStack_9e0` sources intact through the selected
  post-worker slice update; final late-source producer labels and default SCF
  activation remain open.
- current slice: the complete-late post-worker bridge also has the full x64
  descriptor-field variants. These preserve the recovered `arg4+0x408` and
  `arg4+0x3f0` lower-bound adjustment while keeping the matrix and
  overlap-backed density/overlap entry points on the independent late-source
  Hadamard path.
- current slice: recovered current-matrix alias inputs can now be expanded into
  complete-late Hadamard source inputs by
  `gxtb_get_kfock_hadamard_complete_sources_from_recovered_aliases`. The bridge
  preserves the reviewed x64 alias collapse (`iStack_d0` for cluster 2 and
  `var_4a8` for cluster 3), validates shape/finite entries against recovered
  `var_760`, and keeps final BO/onsite-RI/onsite-FX producer labels plus SCF
  activation open.
- current slice: the three-cluster descriptor fold can now consume recovered
  pre-worker state plus current descriptor matrices directly. The wrapper
  shares the same matrix-backed source-slot construction as the line-2541
  rewrite, then replays the reviewed cluster-1/2/3 Hadamard order and
  post-cluster3 `var_4a0h` source sequence without promoting the branch into
  default SCF exchange.
- current slice: the following post-cluster3 `fcn.0801667b` fold has the same
  matrix-backed entry point. It still keeps the selected `arg4` storage
  caller-owned, but line-2541 source slots no longer need to be hand-built
  before exercising the worker and selected-slice rewrite.
- current slice: the density/overlap source-producer bridge now also exposes
  the intermediate three-cluster descriptor fold before `fcn.0801667b`. It
  builds recovered pre-worker state from `density -> var_4a8/var_c80` and
  `overlap -> var_4a0`, then reuses the matrix-backed fold while keeping late
  current `iStack_d0`, cluster-2 storage, and scales caller-owned.
- current slice: the line-2541 density/overlap bridge can now bind
  `iStack_920` to the overlap-backed product source directly. That removes the
  hand-built source-factor descriptor before the `var_710` rewrite while
  preserving explicit current `iStack_d0` and source-slot descriptors.
- current slice: the density/overlap intermediate fold can now bind the
  `iStack_920` product factor to `overlap`/`var_4a0` directly. That removes the
  hand-built source-factor descriptor from this non-SCF fold boundary while
  preserving explicit current `iStack_d0`, cluster-2 storage, and scale inputs.
- current slice: the same overlap-backed source-factor mapping now reaches the
  post-cluster3 `fcn.0801667b` wrapper. The selected-slice descriptor data is
  still explicit caller storage, but this path no longer needs a hand-built
  source-factor descriptor before exercising the post-worker rewrite.
- current slice: the overlap-backed post-worker wrapper now also has the
  full-field x64 path, carrying the recovered `arg4+0x408` and `arg4+0x3f0`
  lower-bound adjustment through the selected-slice rewrite without restoring a
  hand-built source-factor descriptor or enabling default SCF exchange.
- current slice: the density/overlap source-producer bridge now reaches that
  post-cluster3 fold. It derives the recovered pre-worker state from the
  binary-observed `density -> var_4a8/var_c80` and `overlap -> var_4a0`
  mapping, then delegates through the matrix-backed fold while keeping late
  current `iStack_d0`, cluster-2 backing storage, cluster scales, and
  post-worker descriptor storage explicit.
- current slice: the post-cluster3 worker descriptor adapter now has a
  lower-bound-aware x64 path. It keeps `arg4+0x408` and `arg4+0x3f0` in the
  reviewed field set and applies their base adjustment before selecting the
  mutable square slice.
- current slice: the explicit post-cluster3 fold wrapper now has a full-field
  x64 path that threads the same `arg4+0x408` and `arg4+0x3f0` lower-bound
  adjustment through the reviewed three-cluster producer before applying
  `fcn.0801667b`. This still leaves descriptor backing storage caller-owned and
  does not enable the recovered branch in default SCF exchange.
- current slice: the matrix-backed and density/overlap-backed post-cluster3
  fold wrappers now have matching full-field x64 paths. These wrappers preserve
  the lower-bound-aware `fcn.0801667b` descriptor while replacing hand-built
  line-2541 slots with recovered matrix cursors and, for the density wrapper,
  the binary-observed `density -> var_4a8/var_c80` plus `overlap -> var_4a0`
  producer mapping.
- current slice: the cache-backed post-cluster3 fold wrapper now also has a
  full-field x64 path. It keeps the recovered `%rcx/%rdi` slot-order checks in
  front of the fold and forwards `arg4+0x408`/`arg4+0x3f0` into the selected
  `fcn.0801667b` slice update without assigning final BO/onsite-RI/onsite-FX
  source labels.
- current slice: cache-backed `fcn.08016cf2` source-view slot assembly now
  replays the recovered `%rcx/%rdi` branch order before worker execution. The
  slot builder validates branch order and `primary_register_index`, while
  accumulator and tail-weight scalars remain explicit descriptor evidence.
- current slice: the cache-backed line-2541 `var_710` rewrite wrapper now binds
  those recovered source-view slots and delegates to the reviewed worker merge,
  including off-diagonal mirror writeback into the descriptor-shaped matrix. It
  remains a non-SCF descriptor boundary until the AO-cache ownership mapping is
  closed.
- current slice: the cache-backed three-cluster descriptor fold wrapper now
  reuses those recovered source-view slots before the Hadamard cluster sequence.
  This makes the intermediate pre-`fcn.0801667b` fold state inspectable without
  hand-built source slots, but still leaves post-worker storage and final
  chemistry labels outside default SCF exchange.
- current slice: the cache-backed post-cluster3 fold wrapper now reuses those
  recovered source-view slots through the three-cluster Hadamard fold and
  following `fcn.0801667b` selected-slice rewrite. It does not assign final
  BO/onsite-RI/onsite-FX labels, synthesize post-worker descriptor storage, or
  enable the recovered branch in default SCF exchange.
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
- current slice: the LLDB get_kfock cache-scan fixture now preserves a
  conservative decoded descriptor-header layout next to the raw header words
  for descriptor-start source groups and the working AO-Fock stack owner. This
  records base pointer, signed offset, element length, rank/type bytes,
  dimension triplets, and trailing words, but it does not yet lower those
  headers into semantic Fortran views or close the remaining AO-cache residual.
- current slice: decoded real*8 descriptor-start layouts can now be lowered to
  checked contiguous square-prefix views by
  `gxtb_get_kfock_descriptor_square_prefix_view`. This is deliberately narrower
  than semantic Fortran descriptor parsing: it accepts the preserved water
  call-2 `4x4`/`2x2` source prefixes and rejects record-valued descriptor groups
  such as `element_length=40`.
- current slice: the same cache-scan fixture now also preserves stable
  non-AO square-prefix source groups that were previously dropped by the
  AO-shaped `6x6` filter. For water call 2 this records the unchanged
  `0x101f13af0` `4x4` source family (`cache_plus_0xd8/e8/100/128`) and the
  `0x101f13b70` `2x2` source family (`cache_plus_0x210/220/238/260`) with
  descriptor-start headers and decoded layout metadata. The `2x2` base begins
  immediately after the preserved `4x4` payload, so both groups remain raw
  contiguous source storage rather than AO-cache corrections; local diagnostics
  also ruled out equality with the current MFX gamma, OFX Lambda, and recovered
  source-stage matrices. Malformed rank/type `255/255` windows remain excluded.
- current slice: decoded real*8 square-prefix layouts can now lower to the
  shell-helper arg4 selector through
  `gxtb_get_kfock_shell_scale_arg4_descriptor_from_square_prefix_layout`. The
  water call-2 stable `0x101f13af0` `4x4` source family feeds
  `gxtb_get_kfock_shell_scale_arg4_view` with contiguous `nsh x nsh` strides,
  while the `0x101f15960` `2x2` current-source candidate is rejected for
  water's `nsh=4`. This only preserves descriptor ownership for the next
  source-producer slice; it does not assign the source family to cluster
  shell-scale chemistry or enable the recovered branch in SCF.
- current slice: the slicer and Rust now expose the three shell-helper arg4
  roles explicitly as `ShellPairScaleDescriptor`: cluster 1 reads `iStack_d0 + 0x140`
  while multiplying `var_760`, cluster 2 reads `iVar55 + 0x140` while
  multiplying `iStack_b00`, and cluster 3 reads `iStack_d0 + 0x140` while
  multiplying `iStack_aa0`. This is a call-contract target for the next LLDB
  call-site snapshot; it deliberately does not equate return-state
  `cache_plus_0x140` with a shell-scale matrix.
- current slice: the ARM64 LLDB `mfx-get-kfock` probe can now attach named
  shell-scale call-site breakpoints. In the current local binary,
  `get_kfock` is at `0x1000caac0`, and the three serial shell-helper calls are
  `cluster1=0x1000cb8b0`, `cluster2=0x1000cbbcc`, and
  `cluster3=0x1000cbcc0`. A live water run captured in
  `tmp/gxtb_h0_dump/lldb/water_mfx_get_kfock_shell_scale_callsites.json`
  shows all three calls pass visible arg4 register `x3` to the same real*8
  `4x4` shell-scale descriptor. Its leading values are
  `[0.6278142641787432, 0.09379017430499079, 0.03128930618958333,
  0.03128930618958333, ...]`, matching the stable square-prefix family already
  decoded from the water call-2 cache scan. This upgrades the `0x101f13af0`
  family from return-state cache evidence to actual shell-helper arg4 evidence,
  while still leaving the late BO/onsite-RI/onsite-FX source-producer labels and
  default SCF activation open.
- current slice: the same ARM64 shell callsite snapshots now pin visible arg5
  `x4` source operands for water call 2. Cluster 1 receives `D*S`, cluster 2
  receives `0.5*S*D*S`, and cluster 3 receives `D`, where `D` is the binary
  density register and `S` is the binary overlap register. Rust exposes this as
  `gxtb_get_kfock_shell_callsite_source_arg5_matrices_from_density_overlap()`
  and verifies the produced matrices against the curated raw callsite
  descriptors. This wires the shell-helper source operands and the
  density/overlap source families reused by the later onsite callsite evidence;
  scale/tensor semantics and final AO target activation remain unresolved.
- current slice: ARM64 onsite Hadamard callsite snapshots now pin visible `x7`
  source operands for all six onsite-FX/onsite-RI helper calls in water call 2:
  cluster 1 receives `D*S`, cluster 2 receives `0.5*S*D*S`, and cluster 3
  receives `D`. The same snapshots show helper-specific `x6` scale descriptors
  shared across the three onsite-FX calls and separately across the three
  onsite-RI calls. `scripts/gxtb_h0_lldb_dump.py` accepts repeated
  `--mfx-get-kfock-onsite-hadamard-callsite clusterN:onsite_fx|onsite_ri=0xADDR`
  breakpoints and preserves `onsite_hadamard_callsite_snapshots`; the curated
  water fixture verifies the six `x7` matrices against
  `gxtb_get_kfock_shell_callsite_source_arg5_matrices_from_density_overlap()`.
  This still does not activate the recovered branch in default SCF because the
  onsite scale/tensor chemistry labels and final AO target mutation remain
  parity-gated.
- current slice: the onsite callsite capture now records `x6` as a neutral
  `secondary_descriptor` in addition to the earlier legacy `scale_descriptor`
  field. Direct comparison against the water call-2 fixture proves onsite-FX
  `x6` has the same AO-shaped values as `current_source_candidate_base_prefix`
  while the raw base address is run-local; onsite-RI `x6` matches the stable
  small `2x2` unchanged square-prefix family whose leading values are
  `[[0.0, 0.001456901742771521], [0.0, 0.0]]`. This falsifies the simple
  hypothesis that onsite-FX `x6` is the table-backed rank-4 slot `0x1a0` and
  keeps onsite-RI `x6` tied to the square-prefix candidate rather than
  unrelated trailing memory. Keep both `x6` descriptors as callsite evidence
  until the helper argument roles are pinned from the body/caller contract.
- current slice: the same six onsite callsite snapshots now deserialize the
  `sp_plus_0x0` target stack descriptor. Pairing each onsite-FX breakpoint with
  the following onsite-RI breakpoint isolates the visible onsite-FX target
  mutation before onsite-RI runs: each cluster changes only AO entries
  `(0,2)`, `(1,1)`, `(2,0)`, `(2,2)`, and `(3,3)` in the water call-2 fixture.
  This pins the target chronology and sparsity of the helper effect while still
  leaving the helper-body formula and final SCF activation parity-gated.
- current slice: `gxtb_get_kfock_apply_onsite_fx_observed_sp_target_update`
  replays that observed onsite-FX `sp_plus_0x0` target mutation from the live
  `x7` source and AO-shaped `x6` secondary descriptor for the O-local s/p block.
  The captured relationship is half-scaled: s/p entries use the transposed
  source with `0.5 * x6[s,p]`, while p-shell diagonals use
  `0.5 * x6[s,last_p]`. This is intentionally a callsite-replay bridge, not a
  replacement for the already-ported table-backed onsite-FX tensor helper.
- current slice:
  `gxtb_get_kfock_apply_cluster1_onsite_fock_exchange_hadamard_from_density_overlap_and_onecenter_scale_matrix`
  now composes the cluster-1 onsite-FX helper from paper/source-level inputs:
  the `P*S` source from density/overlap and an explicit current-center
  one-center scale matrix. The water call-2 fixture verifies the full
  cluster-1 onsite-FX target delta between the `0x1000cb908` onsite-FX call and
  the following `0x1000cb930` onsite-RI call. Raw `x7`, `x6`, and the recovered
  `0.5` literal stay provenance; this still does not relabel the observed
  scale matrix as the table-backed rank-4 onsite-FX tensor.
- current slice: the LLDB onsite Hadamard callsite option now accepts an
  optional after-helper breakpoint, e.g.
  `cluster1:onsite_ri=0x1000cb930,after=0x1000cb934`. The generated probe
  records a second `onsite_hadamard_callsite_snapshots` entry with
  `phase = "after"`, the original `callsite_address`, and the same
  `sp_plus_0x0` target stack descriptor shape. The after-call general-purpose
  registers may already be clobbered by the callee, so use the after snapshots
  for target deltas, not for `x6`/`x7` operand labels. Use this to isolate
  onsite-RI and later BO target mutations directly instead of inferring them
  from broad get_kfock return-state deltas.
- live water call-2 after-callsite capture in
  `tmp/gxtb_h0_dump/lldb/water_mfx_get_kfock_onsite_hadamard_after_callsites.json`
  shows the onsite-RI helper target delta is sparse at AO-view entries
  `(0,7)`, `(1,6)`, and `(2,5)`. Cluster deltas are
  `[-5.8276069709408684e-3, -5.2650586747154948e-3,
  -3.9375765294806242e-3]`, `[-2.9138034854704299e-3,
  -2.8455620706389550e-3, -2.6454700729737612e-3]`, and
  `[-5.8276069709408684e-3, -4.9991126997481206e-3,
  -2.9303882670817794e-3]` for clusters 1, 2, and 3 respectively. This is
  target evidence only; the source/formula proof still has to be added before
  any SCF-active correction.
- current slice: `gxtb_get_kfock_apply_onsite_ri_observed_p_diagonal_target_update`
  replays that onsite-RI target mutation from the before-call `x7` source and
  the stable 2x2 `x6` square-prefix descriptor. The observed water call-2
  relationship is `target[p,p] += (-2.0 * x6[0,1]) * source[p,p]` for the
  target atom's p shell. It delegates through the existing same-shell
  `gxtb_onsite_ri_hadamard_add` primitive and remains outside default dense
  Fock activation until the broader BO/onsite ownership chain is complete.
- current slice:
  `gxtb_get_kfock_apply_cluster1_onsite_rotational_invariance_hadamard_from_density_overlap_and_shell_scale_matrix`
  now composes the cluster-1 onsite-RI helper from paper/source-level inputs:
  the `P*S` source from density/overlap and the explicit one-center shell-scale
  matrix. The water call-2 fixture verifies the full target delta across the
  `0x1000cb930` onsite-RI call. Raw `x7`, `x6`, and the recovered `-2.0`
  literal stay provenance; this still does not claim the full rank-4
  onsite-RI tensor path is the live helper operand.
- current slice:
  `gxtb_get_kfock_apply_observed_onsite_exchange_correction_target_update`
  composes the observed SI Sec. 1.16 onsite correction order for one helper
  cluster: onsite-FX first, then onsite-RI. The water call-2 fixture starts from
  the before-onsite-FX target and reproduces the after-onsite-RI target for all
  three clusters using the shared paper-level source family plus explicit
  onsite-FX and onsite-RI secondary scale matrices. Raw callsite addresses and
  registers remain provenance only; the helper does not relabel the observed
  small scale matrices as table-backed rank-4 tensors or enable default SCF
  exchange.
- current slice:
  `gxtb_get_kfock_apply_cluster1_onsite_exchange_correction_from_density_overlap_and_scale_matrices`
  is the cluster-1 paper/source-facing wrapper around that same SI Sec. 1.16
  order. It derives the `P * S` source from density and overlap, then applies
  the explicit onsite-FX one-center scale matrix followed by the onsite-RI
  shell-scale matrix. The water call-2 fixture verifies the full transition from
  the before-onsite-FX target to the after-onsite-RI target. Raw `x7`/`x6`
  descriptors remain provenance, and the observed scale matrices are not
  relabeled as table-backed rank-4 onsite tensors or activated in default SCF.
- current slice:
  `gxtb_get_kfock_apply_observed_onsite_exchange_correction_from_density_overlap_source_family`
  generalizes the onsite source-family replay across the three recovered
  helper clusters. It selects the density/overlap-derived source family for the
  requested cluster and applies the observed SI Sec. 1.16 order, onsite-FX then
  onsite-RI. The water call-2 fixture verifies each before-onsite-FX to
  after-onsite-RI target transition without reading raw `x7` payloads in the
  test body. The cluster selector is binary provenance; scale matrices remain
  explicit observed operands and default SCF exchange stays gated.
- current slice:
  `gxtb_get_kfock_apply_observed_bond_order_and_onsite_exchange_correction_from_density_overlap_source_family`
  names the recovered cluster-local correction order for producer recovery:
  cluster 1 applies finite atom-pair BO before the SI Sec. 1.16 onsite-FX/RI
  pair, while clusters 2 and 3 apply the onsite-FX/RI pair directly. The water
  fixture now checks those transitions through one density/overlap source-family
  wrapper without promoting the observed scale operands into default SCF.
- current slice:
  `gxtb_get_kfock_apply_cluster1_bond_order_then_onsite_exchange_correction_from_density_overlap_and_scale_matrices`
  composes the cluster-1 local helper order visible in the fixture: atom-pair
  BO correction first, then the SI Sec. 1.16 onsite-FX/onsite-RI correction.
  The water call-2 fixture proves the atom after-target is the onsite-FX
  before-target and verifies the full before-atom-BO to after-onsite-RI target
  transition. The BO scale is still the finite table-backed `get_gbocorr_0d`
  damping matrix; the onsite scale matrices remain explicit observed operands
  and the composed wrapper is not default SCF activation.
- current slice: the LLDB `mfx-get-kfock` probe can now attach the cluster-1
  atom Hadamard helper with
  `--mfx-get-kfock-atom-hadamard-callsite cluster1=0x1000cb8d8,after=0x1000cb8dc`.
  The live water call-2 capture in
  `tmp/gxtb_h0_dump/lldb/water_mfx_get_kfock_atom_hadamard_callsites.json`
  records before/after `sp_plus_0x0` target snapshots and the fixture now
  preserves them as `atom_hadamard_callsite_snapshots`. The atom helper updates
  O-H and H-H target entries, for example `(0,4)` and `(0,5)` by
  `+4.07728085510665e-2`, while leaving `(0,0)` unchanged. This proves the
  next strict AO-cache miss is not solved by simply replaying local atom or
  onsite helper deltas; the remaining owner is still a later BO/source-producer
  path.
- current slice: the cluster-1 atom helper `x7` source is now pinned to the
  same binary-observed Hadamard source family as the cluster-1 shell/onsite
  helper inputs: logical `D*S` in the row-major fixture view. Rust exposes the
  generalized
  `gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap()`
  wrapper while preserving the older shell-specific name for compatibility.
  The water fixture shows the atom source uses distinct runtime backing storage
  from the onsite source, so treat this as equal payload, not an alias.
- current slice: the cluster-1 atom helper `x6` scale is BO-shaped and now
  matches the corrected table-backed finite `get_gbocorr_0d` wrapper for slot
  `0x350`/`0x310`. The earlier table wrapper reversed the BO `pa_fock_crad`
  radius and SI Eq. 149 `R0_AB` damping-divisor roles, giving
  `-1.1891913722971874e-2` for O-H. The optimized worker load order uses
  `crad_AB - R_AB` over `R0_AB`, producing the observed O-H scale
  `-1.3813945681874948e-2`; the raw arithmetic `pa_fock_cscale` pair strength
  is `-1.38407045e-2`. The H-H entry reaches the raw pair strength exactly
  within fixture precision. The same fixture now preserves the decoded x6
  descriptor layout: rank-2 Real, base `0x101f2da80`, signed offset `-4`,
  dimension triplets `[8,1,1]` and `[3,3,1]`, trailing words
  `[3, 0x101f30950]`. The same-run atom breakpoint capture shows
  `0x101f30950` aliases the AO-cache descriptor family
  `cache_plus_0x318/0x328/0x340/0x368`; `cache_plus_0x368` is zero on entry
  and its return prefix is the final AO Fock cache. Treat this as descriptor
  spillover/adjacent cache-descriptor evidence, not as the BO scale producer
  pointer. The next BO breakpoint target remains the x6 payload construction
  path.
- current slice: the LLDB `mfx-get-kfock` probe now has a dedicated
  `--mfx-get-kfock-bo-scale-producer-snapshot cluster1:atom_x6=0xADDR` hook.
  It records the active register descriptors, stack descriptors, cache scan, and
  descriptor deltas under `bo_scale_producer_snapshots` while a `get_kfock`
  entry/return context is active, and labels the producer path as
  `AtomBondOrderCorrectionScaleDescriptor`. This is capture plumbing for the
  x6 payload construction path identified above; the raw ARM64 descriptor
  expression remains `x28 + 0x310`, and this does not change the paper-level SI
  Eq. 153/159 exchange formulas or promote the BO scale into default SCF.
- current slice: the live ARM64 BO producer capture pins the cluster-1 atom
  helper scale path. In `get_kfock`, `0x1000cb2d0` materializes
  `x0 = x28 + 0x310`, `0x1000cb2dc` stores that descriptor pointer to frame
  slot `x29 + 0xd8`, and `0x1000cb8b8` reloads the same pointer as atom-helper
  `x6` before the call at `0x1000cb8d8`. The refreshed water call-2 producer
  dump
  `tmp/gxtb_h0_dump/lldb/water_mfx_get_kfock_bo_scale_producer_x28.json`
  captures store and post-store snapshots at `0x1000cb2dc`/`0x1000cb2e0`; in
  that run, producer `x0` and atom callsite `x6` both equal `0x101fed770`, while
  producer `x28` is `0x101fed460`, proving the captured descriptor pointer is
  exactly `x28 + 0x310`. The descriptor has rank-2 Real `3x3` layout, base
  `0x101feda80`, signed offset `-4`, trailing words `[3, 0x101ff0950]`, and
  first-row/column prefix
  `[0.0, -1.3813945681874948e-2, -1.3813945681874948e-2]`. The curated
  fixture now preserves this same-run producer/callsite link as
  `bo_scale_producer_snapshots`. This confirms the atom BO scale is an object
  field at runtime, not the later AO-cache trailer alias; the remaining question
  is the formula used to populate that `+0x310` field.
- current slice: `gxtb_get_kfock_atom_bond_order_scale_descriptor_contract`
  now exposes atom BO scale ownership as a typed Rust contract. The contract
  records the ARM64 `x28 + 0x310` materialization, frame store at
  `0x1000cb2dc`/`x29 + 0xd8`, and later atom-helper `x6` reload before
  `0x1000cb8d8`; it also records the x64 counterpart `object + 0x350` at
  `0x1bc32e6`. This is still not a new paper/SI equation; the finite
  `get_gbocorr_0d` damping wrapper remains the table-backed formula.
- current slice:
  `gxtb_get_kfock_apply_cluster1_atom_bond_order_hadamard_from_density_overlap`
  now composes the reviewed cluster-1 atom BO helper from paper/source-level
  inputs: `P*S` from density/overlap and the finite BO-correction scale from
  `get_gbocorr_0d`. The water call-2 before/after atom-helper snapshot at
  `0x1000cb8d8` verifies the full target matrix delta, with the raw `x7` source,
  `x6` scale, and `__NLITPACK_2.0.3.a = -4.0` literal retained as provenance.
  This closes the cluster-1 atom BO helper mechanics while leaving the remaining
  onsite helper secondary roles, late source producers, and default SCF
  activation gated.
- current slice: the x86_64 Linux g-xTB binary remains the preferred recovery
  target for static inspection because it is a non-PIE, statically linked
  executable with DWARF and rich symbols. Running it through Docker with
  `ctb-revng:latest` works for water `--gxtb --singlepoint`, but GDB breakpoints
  under Docker Desktop amd64 emulation on this arm64 host fail at ptrace register
  access, so live breakpoints still need native x86 or the ARM64 LLDB path. The
  reviewed x64 `new_exchange_fock` constructor fill loop now has a typed Rust
  contract: `+0x3f0` is the BO strength/cscale atom-pair descriptor written at
  linked address `0x1bb97bb` from callback `arg_58h`, and `+0x458` is the BO
  radius/crad atom-pair descriptor written at `0x1bb9813` from callback
  `arg_70h`. Decompile lines 1737-1748 show the lower-bound-aware stores using
  fields `0x430`/`0x448`/`0x440` and `0x498`/`0x4b0`/`0x4a8`. These constructor
  inputs sit below the SI Eq. 153/159 dense exchange formulas and remain
  distinct from the final BO correction scale descriptor (`+0x350` on x64,
  `+0x310` on the ARM64 parity-test build).
- current slice: the x64 binary metadata also pins the source-level recovery
  map to `../subprojects/tblite/src/tblite/exchange/fock.f90`. The typed Rust
  `gxtb_exchange_fock_source_spans` contract records source routine names and
  line spans for `get_kfock` (`214`, `285-327`, `387-399`),
  `atom_hadamard_add` (`1304-1340`), and `get_gbocorr_0d` (`1021-1037`), plus
  the adjacent shell/onsite helpers. This keeps source and SI naming separate
  from raw decompile line ranges and object offsets while the BO payload writer
  remains unrecovered.
- current slice: the x64 periodic BO branch is now pinned as a zero-output
  stub. `get_bocorr_kmatrix_.a` at `0x1c02140` OR-reduces the periodic flags
  from `arg2+0x1b8` over extent `arg2+0x1e8`; when bit `0x1` is set, the branch
  at `0x1c0224a` calls `get_gbocorr_3d_` at `0x1c02275` with register inputs
  `arg2`, `object+0x3f0`, `object+0x450`, `object+0x458`, `object+0x330`,
  `object+0x4b8` and hidden stack inputs `arg3+0x8`, `arg3`, `arg3+0x350`.
  The selected optimized callee `get_gbocorr_3d_.a` at `0x1c025c0` reads only
  the third hidden stack argument (`rbp+0x20`, i.e. `arg3+0x350`) and zeroes
  that descriptor over `0x1c025c8..0x1c0279f`; there are no calls to `erf`,
  `exp`, or the finite damping body. The existing explicit-image Rust helper is
  therefore a candidate pair-kernel building block, not the current x64 PBC BO
  parity path.
- current slice: `gxtb_fock_bond_order_correction_periodic_kmatrix_from_binary_contract`
  now makes that PBC BO parity boundary executable in Rust by returning the
  zero `nat x nat` BO-correction matrix only after checking the reviewed
  zero-stub contract. The focused test compares it against the explicit-image
  helper to keep the nonzero candidate kernel separate from current x64
  periodic behavior.
- current slice: the matching x64 finite BO branch is now pinned as a typed
  dispatcher contract. When the periodic bit is clear, `get_bocorr_kmatrix_.a`
  branches at `0x1c0227f`, sets visible arguments `arg2`, `object+0x3f0`,
  `object+0x450`, `object+0x458`, `object+0x330`, and `arg3+0x350`, then jumps
  at `0x1c0228f` to the public `get_gbocorr_0d_` entry at `0x1c02bd0`
  (optimized body `0x1c02c40`). This writes the BO correction scale descriptor
  at the x64 offset `arg3+0x350`. The matching ARM64 dispatcher at
  `0x1000cd520` uses `arg3+0x310` for the same source-level descriptor and
  reaches its finite branch at `0x1000cd5d0`.
- current slice: `scripts/gxtb_h0_lldb_dump.py --probe
  mfx-get-bocorr-kmatrix` now captures the finite BO K-matrix producer inputs
  directly at the source routine boundary. The LLDB record preserves
  `positions_arg2`, paper/SI-named atom-pair object descriptors for BO inputs,
  plus the ARM64 result descriptor at `arg3+0x310` and its entry/return delta.
  The ARM64 object offsets are architecture-shifted from the x64 source-role
  contract: reference distance `+0x2d8`, strength `+0x388`, steepness `+0x3e0`,
  and radius/crad `+0x3e8`. This gives the next table-backed damping audit a live
  descriptor payload without attaching it to the later `get_kfock` Hadamard
  frame.
- current slice: the live ARM64 water source-boundary capture is curated in
  `crates/tb/tests/fixtures/gxtb/water/mfx_get_bocorr_kmatrix.json`.
  The object scan pins `+0x388` as BO strength, `+0x3e8` as BO radius/crad, and
  `+0x3e0` as the steepness scalar; these match the recovered
  `pa_fock_cscale`, `pa_fock_crad`, and `1.8897261246204404` table inputs.
  The scan also corrects the earlier ARM64 offset hypothesis: `+0x2d8` is the
  BO damping divisor descriptor as well as the MFX `R0_AB` descriptor, while
  `+0x330` is the adjacent charge-exchange scale descriptor and is kept only as
  provenance. The optimized worker uses `pa_fock_crad` as the BO reference
  radius and `R0_AB` as the damping divisor, giving live O-H
  `-1.3813945681874948e-2` and H-H `-9.863249199999584e-3`; the table-backed
  `gxtb_bocorr_damping_matrix_from_tables` wrapper now matches that
  source-boundary result. Do not retune the paper-level SI Eq. 153/159 exchange
  formulas to absorb BO helper details.
  The x64 Linux binary remains the preferred recovery target; in this workspace
  it runs in the amd64 Docker image, but GDB register inspection failed under
  the current amd64-on-arm64 emulation path, so no live x64 dump is cited here.
- current slice: the water call-2 fixture now preserves compact post-cluster3
  loop snapshots from
  `tmp/gxtb_h0_dump/lldb/water_mfx_get_kfock_post_cluster3_loop_snapshots.json`
  as `post_cluster3_loop_snapshots`. The first line-3283 DAXPY changes
  `cache_plus_0x368(0,0)` by `+6.4674898378790200e-2`, the following
  line-3297 scalar scatter adds `+3.6165877027622270e-2`, and the loop exit
  at `0x1000cc108` equals `ao_fock_cache_before_final_symmetrization`
  exactly. This pins the remaining strict dense-Fock miss to the late
  post-cluster3 DAXPY/scatter producer path, not to final symmetrization or
  local atom/onsite helper replay.
- current slice: the same raw post-cluster3 loop capture is now curated into
  operand-level records:
  `post_cluster3_daxpy_callsite_snapshots` preserves six vector DAXPY calls
  with `x0` source, `x1` target, and the `x2` scale descriptor; the first scale
  is `6.4674898378790105e-2`, followed by three
  `3.8879776057075065e-2` calls and two zero-scale calls.
  `post_cluster3_scatter_snapshots` preserves six diagonal line-3297 stores:
  target offsets are `0, 7, 14, 21, 28, 35`, while the source scalar is read
  from the raw `x0` vector at offsets `1..6`. The replay gate proves
  `target_delta = scale * source_vector` for line 3283 and
  `target_delta = 0.25 * source_value` for line 3297.
- current slice: the post-cluster3 operand source-role gate proves the
  line-3283 DAXPY `x0` vectors are exactly the overlap rows
  `overlap[slot, :]` for all six AO slots. The decoded binary `iStack_580`
  producer values are therefore `2 * scale =
  [1.2934979675758020e-1, 7.7759552114150130e-2,
  7.7759552114150130e-2, 7.7759552114150130e-2, 0, 0]`, and the
  line-3297 `iStack_5e0` values are
  `[1.4466350811048945e-1, 9.6366978561706756e-2,
  9.6366978561706756e-2, 9.6366978561706756e-2, 0, 0]`. These late scale
  vectors do not match the current overlap-source recovered onsite-FX stage
  vectors, so keep them explicit until their producer descriptors are mapped.
- current slice: `tmp/gxtb_h0_dump/lldb/water_mfx_get_kfock_source_setup_wide_words.json`
  captures the two source-setup `onsite_fx_symv` producer calls at
  `0x1000cb4dc/0x1000cb4e0` and `0x1000cb728/0x1000cb72c` with enough frame
  memory to decode the raw source matrices. The curated
  `source_setup_callsite_snapshots` prove line 1582 reads the diagonal of the
  `fp+0x360` source matrix into `iStack_860`, line 2505 reads the column sums
  of the `fp+0xc0` source matrix into `iStack_8c0`, then line 1582 writes
  `iStack_580 = 2 *` the later line-3283 DAXPY scale vector and line 2505
  writes `iStack_5e0` as the later line-3297 scatter source vector. The
  producer matrices map to the SI Eq. 153 dense exchange source as logical
  `P*S` and `(P*S).*S` in the row-major fixture view. The remaining parity work
  is downstream of this source setup: recover the late worker, BO,
  onsite-RI/onsite-FX source fields, and the final AO target mutation without
  retuning the MFX/OFX equation.
- current slice: `gxtb_get_kfock_onsite_fx_symv_source_setup_contracts` now
  pins the three source-setup `onsite_fx_symv` boundaries separately from the
  equation-level source matrices. Lines 1529 and 1582 preserve the raw hidden
  stack value `iVar47` as `CallerAlias` provenance alongside the normalized
  `iStack_d0 + 0x1a0` object-slot candidate; line 2505 writes
  `iStack_d0 + 0x1a0` directly and is marked `NormalizedObjectSlot`. This keeps
  the onsite-FX tensor descriptor evidence bounded without relabeling the
  `iStack_800/860/8c0 -> iStack_520/580/5e0` source/target vectors as a
  chemical term prematurely.
- current slice: `GxtbKfockPostCluster3LateScaleVectors` now names the binary
  source-setup outputs `iStack_580` and `iStack_5e0` separately from the
  still-unmapped table-backed onsite-FX source-vector path. The
  `gxtb_get_kfock_post_cluster3_late_scale_vectors_from_source_setup_outputs`
  bridge now checks that the two source-setup output vectors have matching AO
  length and finite values before they can feed the downstream replay. The
  `gxtb_get_kfock_apply_post_cluster3_ao_cache_update_from_late_scale_vectors_and_final_symmetrization`
  wrapper consumes those late vectors and reproduces the water call-2
  pre-final and final AO-cache snapshots through the existing row-DAXPY,
  scatter, and `fcn.0801667b` symmetrization boundary. This is a typed
  binary-output bridge only; it does not enable the recovered branch in default
  SCF.
- current slice: `gxtb_get_kfock_post_cluster3_ao_cache_update_contract` now
  pins the x64 line-3283/3297 target arithmetic as a typed contract. It records
  the `iStack_d0 + 0x3b0` AO-cache owner, descriptor stride/lower-bound fields
  `0x400/0x408/0x418/0x420`, the `0.5 * iStack_580` DAXPY scale, and the
  `0.25 * iStack_5e0` scatter source. This is still below the SI Eq. 153/159
  dense MFX/OFX boundary and does not recover the loop-entry AO-cache producer.
- current slice: `gxtb_get_kfock_apply_dense_exchange_ao_cache_handoff_and_final_symmetrization`
  now gives the loop-entry producer a SI-oriented boundary name. The x64
  evidence remains in comments: line 3244 writes `iStack_980` into the same
  `iStack_d0 + 0x3b0` AO-cache descriptor family later mutated by lines
  3283/3297 and the final symmetrization. This composes already recovered
  source operators; it does not relabel the unresolved BO/onsite-RI/onsite-FX
  producer ownership or enable the branch in default SCF.
- current slice:
  `gxtb_get_kfock_dense_exchange_product_source_handoff_contract` pins the
  Docker/x64 line-3220/3244 ownership for that SI Eq. 153/159 boundary. The
  bounded `objdump` slice shows line 3220 DSYMM consuming `iStack_920`
  (`rbp-0x8d0`) with `var_4a0` (`rbp-0x710`) and workspace slot `rbp-0x450`,
  then line 3244 DGEMM writing the AO-cache owner family through `rbp-0x930`
  and object offset `0x3b0`. The next live dump should therefore target the
  pre-line-3220 `iStack_920` producer; the dense MFX/OFX equation forms remain
  the paper/SI reference rather than a tuning surface.
- current slice: `scripts/extract_gxtb_get_kfock_slices.py` now preserves the
  source-factor ancestry for the x64 elementwise product stores feeding that
  producer. The regenerated static report marks both line-2084 and line-2254
  stores as `iStack_920 = var_760h .* var_4a0h`, with
  `source_factor_descriptor = var_4a0h`. Rust mirrors that source ownership in
  `GxtbKfockSourceSetupEvent::dense_exchange_product_source_factor`, set only to
  `Var4A0` for the two direct `iStack_920` product stores. The x64 binary
  itself runs in the Docker container, but GDB still fails at register
  inspection with `PTRACE_GETREGS`, so this entry is static decompile evidence
  rather than a live dump of the pre-line-3220 payload.
- current slice:
  `gxtb_kfock_global_upstream_source_producer_descriptor_contract` now pins the
  decoded H/O source-family producer to the x64 g-xTB binary itself:
  `ref/xtb-gxtb/gxtb_x64/bin/xtb` has BuildID
  `15e0fb5348c1333ef6ec3bcbf45c344861cacbec`, and the matching archive member
  `src_tblite_exchange_fock.f90.o` carries `.trace` metadata for
  `../subprojects/tblite/src/tblite/exchange/fock.f90`. The contract records
  `get_kfock_.a` at linked address `0x1bc0570` / object offset `0x9a30`, trace
  spans `214`, `285-327`, `387-399`, and the producer planes `P*S`,
  `0.5*S*P*S`, and `P`. The decoded H/O coefficients still come from the water
  loop-entry parity fit, but each rule now cites this x64 descriptor/source
  anchor instead of only saying "water call2 decoded".
- current slice:
  `gxtb_get_kfock_apply_dense_exchange_ao_cache_handoff_from_recovered_source_stage_with_product_source_and_final_symmetrization`
  is the insertion boundary for the still-unrecovered product-source producer
  upstream of line 3220. It reuses the source-stage workspace plus late
  line-3211/3283/3297 vectors, but lets a caller-supplied dense-exchange product
  source replace the source-stage candidate. A water call-2 fixture gate proves
  that the binary-required product source recovered from the loop-entry inverse
  replays both the pre-final and final AO cache. This is a producer-recovery
  boundary only; it does not enable recovered `get_kfock` Hadamard exchange in
  default SCF.
- current slice:
  `gxtb_get_kfock_apply_dense_exchange_ao_cache_handoff_from_three_cluster_hadamard_product_source_and_final_symmetrization`
  names the post-cluster-3 Hadamard product source as the caller-owned input to
  the same line-3220/3244 dense-exchange handoff. This keeps the paper-level SI
  Eq. 153/159 dense exchange equations unchanged while making the remaining gap
  concrete: the three-cluster BO/onsite-FX/onsite-RI producer must supply the
  binary-required product source, rather than the handoff reinterpreting it.
- current slice:
  `gxtb_get_kfock_dense_exchange_product_source_candidate_from_recovered_source_stage`
  and
  `gxtb_get_kfock_dense_exchange_product_source_residual_from_recovered_source_stage`
  name the source-stage `iStack_920` product source as the baseline candidate
  before the three-cluster BO/onsite-FX/onsite-RI producer mutates it. The
  residual uses the same line-3220/3244 loop-entry inverse as the later
  three-cluster, post-worker, and handoff diagnostics. This keeps source-stage
  provenance visible without retuning the SI Eq. 153/159 dense-exchange
  equations.
- current slice:
  `gxtb_get_kfock_dense_exchange_product_source_residual_comparison_from_source_stage_and_candidate`
  compares that source-stage baseline against a current product-source
  candidate with the same line-3220/3244 loop-entry inverse. The signed
  max-residual delta is now the paper-oriented progress meter for whether a
  recovered BO/onsite-FX/onsite-RI producer candidate improves the dense
  exchange product source, without changing SI Eq. 153/159.
- current slice:
  `gxtb_get_kfock_dense_exchange_product_source_residual_comparison_from_source_stage_and_observed_local_correction_target`
  makes SI Sec. 1.16 local-correction targets measurable but keeps them out of
  the dense product-source owner role unless the residual proves it. The water
  call-2 cluster-3 after-onsite-RI target increases the source-stage
  product-source residual by `0.6911661823330939`, so this target is rejected as
  the line-3220 owner and the producer search stays upstream.
- current slice:
  `gxtb_get_kfock_dense_exchange_product_source_residual_comparison_from_source_stage_and_observed_bond_order_onsite_correction_from_density_overlap_source_family`
  runs the paper-named finite-call BO plus SI Sec. 1.16 onsite-FX/onsite-RI
  correction from the recovered density/overlap source family before applying
  the same product-source residual comparison. This confirms the water call-2
  cluster-3 density/overlap replay reaches the observed after-onsite-RI local
  target, but that target still increases the source-stage residual by
  `0.6911661823330939`; it is rejected as the line-3220 product-source owner.
- current slice:
  `gxtb_get_kfock_dense_exchange_product_source_residual_comparison_from_source_stage_and_callsite_source_family_handoff_output`
  lifts that same comparison to the one-call callsite-source-family handoff
  output. The current candidate is still the embedded line-3220 product source,
  not the later AO-cache mutation, so fixture-backed recovery can report
  producer progress at the handoff boundary without retuning SI Eq. 153/159.
- current slice:
  `gxtb_get_kfock_dense_exchange_product_source_residual_from_three_cluster_hadamard_fold`
  compares the post-cluster-3 Hadamard fold product source directly against the
  binary-required product source recovered from the line-3220/3244 loop-entry
  inverse. This is a diagnostic for the producer gap: it does not change SI
  Eq. 153/159, and it lets future fixture-backed BO/onsite-FX/onsite-RI source
  recovery report the remaining product-source residual without reading the
  candidate from raw stack names at the callsite.
- current slice:
  `gxtb_get_kfock_dense_exchange_product_source_residual_from_three_cluster_post_worker_fold`
  lets the recovered post-cluster3 worker output feed the same line-3220
  product-source residual diagnostic. The selected-slice worker mutates a later
  descriptor-owned storage window, so the dense-exchange product-source
  candidate remains the embedded three-cluster descriptor fold; this keeps the
  diagnostic aligned with the reviewed binary order without inventing a new SI
  Eq. 153/159 source term.
- current slice:
  `gxtb_get_kfock_dense_exchange_product_source_candidate_from_three_cluster_hadamard_fold`
  and
  `gxtb_get_kfock_dense_exchange_product_source_candidate_from_three_cluster_post_worker_fold`
  name the current dense-exchange product-source candidate at the fold and
  post-worker boundaries. They only borrow the product source that feeds the
  reviewed line-3220/3244 handoff; the raw recovered stack-field provenance
  stays inside the fold structs, and SI Eq. 153/159 remains the paper-level
  exchange source.
- current slice:
  `gxtb_get_kfock_dense_exchange_product_source_residual_from_callsite_source_family_handoff_output`
  extends that residual diagnostic to the one-call callsite-source-family
  handoff output. The residual now borrows the named line-3220 product-source
  candidate from the embedded post-worker fold and ignores the later AO-cache
  mutation, so this remains producer-gap reporting below SI Eq. 153/159 rather
  than a new dense-exchange equation.
- current slice:
  `gxtb_get_kfock_dense_exchange_product_source_candidate_from_callsite_source_family_handoff_output`
  exposes the same line-3220 dense-exchange product-source candidate from the
  callsite-source-family handoff output without requiring callers to reach
  through recovered stack-slot fields. The accessor is only a diagnostic
  boundary below SI Eq. 153/159; it names the candidate source for fixture-backed
  producer recovery and leaves the dense MFX/OFX equations unchanged.
- current slice:
  `gxtb_get_kfock_apply_dense_exchange_ao_cache_handoff_from_three_cluster_post_worker_fold_and_final_symmetrization`
  lets the recovered post-cluster3 worker output feed the reviewed line-3220/3244
  AO-cache handoff without callers unpacking its embedded descriptor fold. The
  selected-slice worker remains separate from the dense-exchange product-source
  owner, so this preserves the SI Eq. 153/159 source equations and only names
  the binary storage bridge needed by the callsite-source-family path.
- current slice:
  `gxtb_get_kfock_apply_dense_exchange_ao_cache_handoff_from_density_overlap_with_overlap_source_factor_and_callsite_source_families_full_x64_fields_and_final_symmetrization`
  composes the `P`/`S` callsite-source-family producer, the full-x64
  post-cluster3 selected-slice worker, and the reviewed line-3220/3244 AO-cache
  handoff under one source-stage wrapper. The output keeps the post-worker fold
  alongside the final handoff, so selected-slice provenance remains visible and
  the SI Eq. 153/159 dense MFX/OFX equations remain unchanged.
- current slice:
  `gxtb_get_kfock_hadamard_complete_sources_from_callsite_source_matrices`
  converts the binary-observed Hadamard callsite source families into the
  descriptor-complete late-source inputs used by the three-cluster fold. The
  mapping keeps the paper-level SI Eq. 153/159 equations unchanged: cluster 2
  supplies the `0.5 * S * P * S` source family to its recovered descriptor
  slots, and cluster 3 supplies the `P` source family to its recovered
  descriptor slots. This removes a synthetic complete-source construction step
  for the next fixture-backed producer recovery without enabling recovered
  `get_kfock` Hadamard exchange in default SCF.
- current slice:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_from_density_overlap_with_overlap_source_factor_and_callsite_source_families`
  wires those source families into the overlap-backed density/overlap
  three-cluster fold. The wrapper derives the cluster-2/3 complete late sources
  from `P` and `S`, then delegates to the reviewed descriptor-complete fold.
  The supporting Rust lifetime split is only an ownership fix: source-family
  matrices and scale/tensor tables no longer need to borrow from the same owner,
  but the SI Eq. 153/159 operation order and default SCF gating are unchanged.
- current slice:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_density_overlap_with_overlap_source_factor_and_callsite_source_families`
  extends the same callsite-derived source-family path through the following
  `fcn.0801667b` selected-slice post-worker update. This keeps the pre-line-3220
  producer recovery closer to the reviewed binary order while still delegating
  to the descriptor-complete post-worker path and leaving the SI Eq. 153/159
  dense-exchange handoff unchanged.
- current slice:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_density_overlap_with_overlap_source_factor_and_callsite_source_families_full_x64_fields`
  carries that source-family path through the full x64 post-worker descriptor
  fields, including second-dimension and diagonal lower-bound adjustments. This
  preserves the reviewed `arg4+0x408`/`arg4+0x3f0` arithmetic while still
  deriving the late cluster sources from the paper-level `P`/`S` source
  families and keeping the dense-exchange handoff unchanged.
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


## 2026-07-13 — G1 SCF |S| closed; EEQBC production table ownership

### Decision

Production g-xTB binary parity for pre-SCF EEQBC / q-vSZP `get_qeff` / SCF
overlap uses the **in-repo closed binary table**
`Eeqbc2025Parameters::gxtb_2025()` (`crates/tb/src/multicharge/eeqbc2025_gxtb_param.rs`),
not the older standalone `ref/g-xtb/parameters/.eeq` file and not open
`multicharge_2025()`.

SCF AO basis / overlap ownership is the **normal q-vSZP descriptor** basis
(`prepared.acp_basis` / `XtbCalculator::gxtb` basis). The H0-scaled q-vSZP
CGTO remains the EHT/H0 producer only.

### Why

1. **False G1 residual (Angstrom-as-Bohr).** Early G1 tests passed fixture XYZ
   Angstrom numbers into `Structure::new` (Bohr). After correcting water to
   Bohr, residuals became interpretable.
2. **H0 vs multipole/SCF descriptor split.** Binary Molden / `get_kfock` S
   matches `gxtb_descriptor_basis_set` at ~`2e-16` relative Frobenius once the
   binary normal qeff is supplied. Production previously attached H0-scaled
   CGTO as the SCF basis → ~`3.9e-2` relative |ΔS|.
3. **Older `.eeq` / multicharge is not the xtb binary owner.** The external
   `.eeq` file is from an older standalone gxtb release. With multicharge-2025
   charges, water descriptor S residual remains ~`4e-3`. Closed binary
   `gxtb_2025` EEQBC charges O/H ≈ `−0.3334` / `+0.1667` reproduce ARM64 LLDB
   `get_qeff` and freeze the Molden/`mfx_get_kfock` S fixtures at machine
   precision.

### Measured water |S| relative Frobenius (vs `mfx_get_kfock_call2` S)

| Path | relative \|ΔS\|_F |
|------|-------------------|
| Production descriptor + `gxtb_2025` (promoted) | `2.37e-16` |
| Oracle binary qeff + descriptor | `2.36e-16` |
| Older multicharge `.eeq` + descriptor | `4.06e-3` |
| Production H0-scaled producer S | `3.91e-2` |

### Code ownership

- Default model: `GxtbModel::from_gxtb_tables` → `gxtb_2025()`.
- Multicharge / older `.eeq` retained only via
  `from_gxtb_tables_with_eeqbc_parameters(..., multicharge_2025())` for
  open multicharge reference tests.
- Calculator / SCF runtime attach `acp_basis` (descriptor), not `h0_basis`.
- Durable gates: `tests/gxtb_g1_s_parity.rs`, G1 cases in
  `tests/gxtb_component_boundary.rs`.

### Explicit non-promotions

- No universal Fock scale fitting.
- H0 fixture addition / molden diagonal paths remain gated separately and stay
  green.
- Full dense Fock `1e-10`, public SCF energy parity, and AES/exchange owner
  ledger are **post-G1** work (re-ledger earliest cumulative F divergence next).

### Parameter table policy

Maintain our own production EEQBC table under
`eeqbc2025_gxtb_param.rs` (regenerate from binary helpers with
`scripts/extract_gxtb_eeqbc_params.py`). Do not treat
`ref/g-xtb/parameters/.eeq` as binary truth; document it as older-release
reference only. If that file is updated in-tree later, keep it explicit and
never silently override `gxtb_2025` production defaults.


## 2026-07-13 — Post-G1 earliest F owner ledger (6-mol)

### Decision
G1 |S| is closed. Do **not** promote exclusive KFOCK or AES as the first residual-scale owner from energy alone.

### Evidence
- SO2 electronic through EAES (no exchange): ΔE ≈ −0.016 Eh vs binary (near closed).
- SO2 + exclusive KFOCK: ΔE ≈ −1.41 Eh (worsens) → dual diagnostic only.
- SF6 through EAES: ΔE ≈ +7.35 Eh (residual-scale **pre-exchange**).
- Water through EAES: ΔE ≈ +0.80 Eh; KFOCK recovers to ≈ +0.18 Eh.

### First residual-scale owner (named)
Pre-exchange electronic residual under frozen density + descriptor SCF S
(H0+ACP / shell-TB E1–E3 / multipole bookkeeping), strongest on SF6;
exchange remains dual-diagnostic (MFX vs KFOCK) without universal scale.

## 2026-07-13 — Released finite TB3 constructor closed

### Decision

The production finite TB3 matrix follows the released executable, not the
printed SI Eq. 133 parameter assignment.  Keep the SI equation as theory
documentation, but use the binary constructor contract in the runtime.

### Exact released kernel

For shell hardnesses `U_i`, `U_j`, define
`h = 0.5 * (1/U_i + 1/U_j)`.  The finite matrix is

- offsite: `tau = 2.3 R h (1 - 0.5 * 1.3 R h) exp(-1.3 R h)`;
- onsite: `tau = -0.2093327496 / h^2`.

ARM64 `get_tau_matrix -> get_taumat_0d` proves the three object scalars are
loaded from `+0x1a0`, `+0x1a8`, and `+0x1b0`; the worker proves their roles as
offsite exponent, onsite coefficient, and offsite prefactor respectively.
The accepted-density water matrix and shell potential reproduce to floating
point noise, and the analytic-gradient central-difference gate remains green.

### Post-fix six-molecule ledger

Frozen-density logs are under `var/gxtb_recovery/post_tb3_ledger/`.  TB3 is a
small, now-closed contribution (water `+2.2490e-3 Eh`, methane `+7.7681e-5`,
water cation `+6.2024e-3`, hydroxyl `-4.5370e-5`, SO2 `+3.2312e-3`, SF6
`+2.6077e-2`).  The residual-scale owner remains pre-exchange; this correction
does not justify an exchange scale or cached-output repair.

## 2026-07-13 — O6.0e x86 scalar-cache store topology

### Proven stores

The symbol-rich x86 `.A` shell-response worker at `0x1bd2412` has exactly
three scalar-cache store sites:

| PC | Destination expression | Observed role |
|---|---|---|
| `0x1bd3637` | `[rsi + 8*rdi + 8]` | same-shell/terminal accumulation |
| `0x1bd366c` | `[rax + 8*rsi + 8]` | first destination of an off-diagonal shell pair |
| `0x1bd3678` | `[r12]` | reciprocal destination of that shell pair |

All three addresses land inside the rank-2 `cache+0x428` data allocation. On
water, destination offsets `0`, `8`, `16`, and `24` are shells 0–3 in the only
spin channel. The final worker pass writes
`[0.030311265454653936, 0.026149043538208089, 0, 0]`; its maximum difference
from the frozen accepted-cycle cache is `9.58e-16`.

The capture was run with `OMP_NUM_THREADS=1` under qemu/gdb in container
`gxtb-o6-x86`. Docker inspection reports privileged mode, `CAP_SYS_PTRACE`,
`seccomp=unconfined`, and `apparmor=unconfined`. The raw transcript is
`var/gxtb_recovery/o6_exchange_scalar_cache/o6_0e_store_map.gdb.txt`, SHA-256
`ecd81af024bb2340b922f66103afec8ac754619a7e87ea5642b2560b324e0f47`.

### Still open before formula translation

Static worker setup references cache descriptor fields at `+0x218`, `+0x2f0`,
`+0x3b0`, `+0x3f0`, `+0x400`, `+0x408`, `+0x418`, `+0x420`, and `+0x428`
(plus their descriptor dimension/stride words). `+0x218` and `+0x2f0` are the
known charge and rotational-charge derivative tensors; `+0x3b0` is the dense
AO output and `+0x428` the scalar output. The remaining read descriptors must
be assigned semantic owners and shapes before O6.0e closes. No formula or
coefficient is inferred from the store values alone.

## 2026-07-13 — O7 unrestricted-spin ownership closed

### Decision

The released unrestricted-spin owner is fully pinned at the exact O0
water-cation and hydroxyl accepted densities. Advance the authoritative queue
to O8.1. Do not perform more upstream spin coefficient recovery unless a later
O8/O9 gate identifies a concrete handoff mismatch.

### Binary evidence

- `tblite_spin_mp_get_potential_.A` is at `0x1414db0`; the paired energy owner
  `tblite_spin_mp_get_energy_.A` is at `0x1413ae0`.
- The released qsh magnetization channel has the opposite sign from the
  positive stdout magnetization and integrates to `-1` for both one-unpaired-
  electron fixtures.
- Static x86 table reads pin the complete H/O W0 rows, LIDX mapping, and shell
  scaling values used by both fixtures.
- Resetting only the spin writer delta before `get_density` causally isolates
  the alpha/beta AO response; the worst error is
  `2.7755575615628914e-16`.
- Rizin and GDB show `add_pot_to_h1_.A` calls `updown_to_magnet_3` at
  `0x122fd20`. The released dual potential map is therefore
  `F_alpha = F_charge + F_magnet` and
  `F_beta = F_charge - F_magnet`. The separately compensated Rust
  half-channel/eigenvalue staging is reserved for the O9 live-cycle audit.

### Numerical gates

- W0 lookup: exact (`0` maximum error).
- shell magnetization potential: `2.1684043449710089e-19` maximum error;
- rebound spin energy: `7.2858385991025898e-16 Eh` maximum error;
- independent symmetric-density energy/Fock duality:
  `9.5765062546604440e-12` maximum error;
- released alpha/beta causal AO response:
  `2.7755575615628914e-16` maximum error.

The durable scripts and transcripts live under `var/gxtb_recovery/o7_spin/`;
the checked fixture generator is `scripts/generate_gxtb_spin_boundary.py` and
the release-facing exact gate is
`o7_owner_panel_unrestricted_spin_is_exact_and_dual`.

## 2026-07-13 — O8.1 fixed-density runtime inventory closed

The normal fixed-density ledger now validates and exposes eight exactly-one
owner rows: combined H0/ACP, TB1, TB2, TB3, TB4, AES, released exchange, and
spin. The combined H0/ACP row follows the actual normal-runtime H0 trace and
matrix insertion rather than pretending ACP has a second scalar accounting
route.

Released scalar exchange and dense KFOCK are recorded as two writeback channels
of the same `GxtbMfxOfxDenseFock` released owner. They must not be promoted to
two energy producers: `GxtbKfockDenseFock::energy` evaluates the same joint
Fock surface inserted by `add_fock`. Paper MFX+OFX remains a directly callable
diagnostic owner with no fallback from the normal route.

The exact O8.1 gate runs one test and mutates the inventory to prove rejection
of missing rows, duplicate rows/producers, unnamed producers, zero runtime
weights, and diagnostic fallbacks. O8.2 begins with combined H0/ACP density
duality; no x86 capture is justified until a specific inventory row fails.

The full component suite also exposed a provenance overwrite rather than a
numerical implementation defect: SO2 `reference/xtbrestart` no longer matched
the `4335e189…` hash declared by every SO2 boundary capture. Restoring the
byte-identical recovery copy with full SHA-256
`4335e189a22714213be033823d4924d45dfeab0cced45b89e085367c6e9c2bfd`
returned the strict density gate to zero-tolerance parity; no threshold or
captured matrix was changed.

## 2026-07-13 — O8.2 all fixed-density owner dualities closed

The inventory-order duality audit is complete. Combined H0/ACP and TB1–TB4
now expose isolated owner surfaces, and the full component builder delegates to
those surfaces instead of duplicating their accounting implementations. The
six-owner gates perturb all 1,557 independent spin-resolved symmetric AO
density elements. Worst errors are H0/ACP `5.27e-12`, TB1 `1.71e-11`, TB2
`6.78e-12`, TB3 `1.53e-11`, and TB4 `7.33e-12`. Existing AES and spin gates
remain below `1.05e-13` and `9.58e-12`.

### Joint released-exchange correction

The first joint scalar+dense exchange gate failed by `4.043606875e-2` on SF6,
exactly the missing scalar exchange response. The named component and normal
`DenseFockContribution` route retained the dense KFOCK cache but discarded
`vsh_exchange`. Applying the already-proven scalar-source AO lowering removed
that defect.

Open-shell water-cation/OH then retained density-independent errors of
`7.24e-4`/`6.43e-4`. The cause was the scalar-response source generator:
it evaluated restricted `0.5*(P_alpha+P_beta)^2`. The recovered worker contract
requires one scale-1 contraction per explicit spin slice, so normal runtime now
uses `response(P_alpha,1) + response(P_beta,1)`. Restricted and equal-spin
fixtures are unchanged; water+, OH, and the complete owner panel close without
new coefficients. The final joint exchange duality is `9.21e-11`.

The normal exchange route now applies charge/magnetization scalar sources by
full alpha/beta sum/difference and adds the already spin-resolved dense cache in
the same source-application call. Binary dense-only O6 assembly remains
`1.33e-15`; normal joint-exchange recomposition is `8.88e-16` and runtime delta
`9.99e-16`. Upstream x86 recovery remains stopped. O8.3 is the next gate.

The corrected joint owner changes the live water SCF trajectory from the old
dense-only heuristic (23 Rust iterations versus 9 released). This is recorded
as an O9 transition obligation. The former bounded-cycle heuristic is ignored,
not loosened, until per-cycle O9 fixtures identify the first state-transition
divergence; fixed-density O8 ownership must not be reverted to recover the old
iteration count.

## 2026-07-13 — O8.3/O8.4 fixed-density electronic accounting closed

Rizin reconstruction of symbol-rich x86 `next_scf.A` and fixed-density GDB
replay prove that the released writer order interleaves D4 and repulsion with
electronic writers. There is no honest contiguous “all electronic, no
classical” scalar capture. The durable oracle is therefore the sum of exact
writer deltas for H0/ACP, TB1, TB2, AES, TB3, TB4, exchange, and spin, excluding
entropy, D4, repulsion, and interactions. Post-spin `0x1224c97` followed by the
interactions call at `0x1224d21` is retained as adjacency evidence only.

The replay restores the exact O0 density immediately after the binary's own
`next_density` mutation, verifies the energy-boundary density hash, and records
a nonzero restoration for every owner. All six complete writer chains
recompose exactly. The Rust gate executes 48 named component comparisons with
worst error `2.8421709430404006e-14 Eh`; the six electronic subtotals close at
worst `2.1316282072803006e-14 Eh`.

Row-level comparison identified the final accounting defect: released TB1 is
first-order onsite only, while released TB2 is first-order fixed-reference
offsite plus second-order quadratic response. Rust had the correct combined
energy/Fock but assigned the offsite term to TB1. The isolated and production
surfaces now implement the released split; the refreshed all-owner duality
errors are TB1 `1.7627774240303040e-11` and TB2
`6.4399041654894518e-12`.

The normal electronic-only and full fixed-density ledgers are now separate
explicit APIs. The environment selector
`TB_GXTB_FIXED_DENSITY_INCLUDE_CLASSICAL_DYNAMIC` is deleted and the exact
route gate rejects any implicit fallback. O8 is closed; O9.1 cycle-record
freezing is the next authoritative ticket.

## 2026-07-13 — O9.1 x86 cycle boundary mapped; raw six-case capture complete

The O9.1 schema gate was added first and observed RED with exactly one executed
test. It requires cycles 1–3 and final, symmetric input Fock/overlap/output
density, orbitals, occupations, `qat`, `qsh`, mixer input/output/residual,
numeric residuals, exact convergence booleans, provenance hashes, and a
nonempty classical Fock explicitly sourced as
`released_input_fock_minus_o8_electronic_fock`.

Rizin/objdump mapping and x86 GDB/QEMU capture establish the released data
owners. `tblite_scf_diag_mp_get_density_.A` at `0x1218230` receives the solve
Fock in `rsi` and overlap in `rdx`. The enclosing `next_scf.A` refreshes shell
charges and atom charges before `0x1224777`; its iterator object owns density
at `+0xf8`, orbital energies at `+0x1e8`, occupations at `+0x248`, `qat` at
`+0x2a8`, and `qsh` at `+0x308`. At `check_convergence_ + 0xd1`
(`0x1227de1`), both numeric residuals and all three Fortran logical outputs are
fully written and can be captured without inferring predicates from stdout.

Raw provenance traces now cover the exact final-panel geometries from
`gxtb_molecule_charge_parity.rs`: water, CO2, NaCl, H2S, SO2, and SF6 terminate
at cycles 9, 8, 9, 7, 8, and 8. Each JSONL has four records per cycle. Older
O0/O8 water/SO2/SF6 geometries were not reused because their coordinates differ
from this final panel. The remaining O9.1 owner is the per-cycle frozen
classical residual `F_released - F_O8-electronic`; using the aggregate solve
Fock as a mislabeled classical input is forbidden.

## 2026-07-13 — O9.1–O9.5 live electronic solver semantics closed

The durable x86 capture now records eight exact boundaries per cycle across
water, CO2, NaCl, H2S, SO2, and SF6. Rizin live dispatch proves cycle 1 is
identity, cycles 2--3 call the simple mixer, and cycle 4 onward calls DIIS.
Ghidra recovers simple and DIIS constructors/collect/next ownership; the live
simple factor is `0.2`, DIIS memory is seven, and its constrained Gram system
uses errors `F_raw(c)-F_mixed(c-1)` with raw Focks as extrapolation vectors.
DIIS history begins at cycle 3. No Broyden owner remains in this route.

Schema v3 corrects the classical ownership boundary. The frozen field is now
`released_raw_pre_mixer_fock - O8_electronic_fock`; subtracting O8 from the
mixed solve Fock is explicitly rejected because that folds a downstream mixer
delta into “classical.” The production staged mixer reproduces every released
mixed Fock at worst `6.398e-15`. All-cycle eigensolve, fractional occupation,
density, qsh, and qat replay reaches worst errors `2.442e-15`, `2.220e-16`,
`9.462e-11`, `8.449e-11`, and `8.448e-11`, respectively, with exact terminal
cycles `9/8/9/7/8/8` and convergence flags. O9 is complete. A separate public
water diagnostic remains 30 cycles versus 9 released and is assigned to O10
classical production ownership.

## 2026-07-13 — O10 live causal ownership closed without a DIIS fallback

The apparent first live mismatch at cycle 4 was not a different constrained
Gram matrix, pivot rule, history order, singular-history guard, coefficient
cap, or reset condition. The frozen trace helper canonicalized the redundant
AO Fock triangle, while production DIIS consumed the noncanonical storage.
Canonicalizing once at the raw-Fock boundary before both tracing and mixing
restores the released DIIS trajectory. No regularization, coefficient cap,
fallback route, or portability safeguard was introduced.

A later cycle-6 density failure was independently localized to the range-I
eigensolver dropping an occupied AO. The released g-xTB contract uses the full
generalized eigensolve, so normal g-xTB now bypasses range-I. The generic SCC
state-mixer calls are also bypassed: the recovered identity/simple-damping/DIIS
full-Fock route is the only mixer, and each solved density is the direct source
for the next raw Fock.

The executable live gate covers water, CO2, NaCl, H2S, SO2, and SF6 at every
released cycle. It independently checks raw Fock, DIIS solve Fock, eigensolve
density, and adjacent-cycle handoff, with maxima `1.165e-11`, `1.165e-11`, and
`9.355e-11`; the handoff threshold is `1e-14`. O10 is therefore closed at
`FINITE-SCF-PARITY`. O11.1 derivative ownership is the first open gate.

## 2026-07-20 — paper TDA Eq. 152/Eq. 155 response corrected, gates rejected

Rendered SI Eq. 152 replaces the invalid half-strength Eq. 153-oriented MFX A
construction. Independent dense AO tests pin MFX A on `C_j C_b^T`, MFX B on
its transpose, and their twice-Eq.153 symmetric reconstruction. The literal
same-index quadratic product in Eq. 155 now pins OFX A/B; a nonsymmetric
bilinear oracle rejects the transposed-factor alternative and the independent
A+B sum matches both Eq. 159 and the Eq. 155 energy Hessian.

No parameter changed. The corrected frozen C01/C03/H01 lowest-bright MAE is
`1.707 eV`, versus `0.212 eV` for legacy sTDA/g-xTB, and optimized response
cost is `11.0x` to `18.2x` legacy. The paper route therefore remains research
only and parameter fitting remains unauthorized. The accepted production route
was rerun unchanged: 20/20 listed bands and 8/8 spectra passed with numerical
results identical to the checked-in baseline apart from elapsed-time fields.

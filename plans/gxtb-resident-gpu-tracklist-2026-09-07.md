# Resident g-xTB GPU: executable tracklist — 2026-09-07

## Current result — native performance closure complete

Final release-LTO candidate
`f93b4161c1799a14bbe57c12388422115fb3afa21254772b9249d21620723b52`
is pinned by the 2026-09-08 final-v2 closure. Its verified 857-file source archive is
`2c8e193beafbdc578dca295b4e68382a5af33b96b6d83923594c685383d54394`.
Earlier candidates and the original baseline remain historical anchors.

At the requested 792-AO endpoint, prepared fresh, geometry update, frozen restart,
evolving device restart and fresh-session setup all pass physical, speed and memory
gates in both process orders. Prepared-fresh GPU time is 0.572–0.577x CPU and RSS is
0.900–0.907x CPU. All eleven same-density gates pass on the exact final binary.

Runtime-fresh characterization is numerically valid at 66/264/330/396/528/792 AOs.
The longer seven-observation 528-AO reversed pair passes both orders after a shorter
pair exposed timing noise, so the measured execution crossover lies between 396 and
528 AOs. The 66-AO fixed-overhead case remains explicitly non-accelerated.

Final maintained regression is bounded rather than multi-minute: all 1,271 listed tb
library tests are covered by `benchmarks/gxtb-fast-regression.py`; 1,266 pass and five
are ignored. Resource-sensitive tests take 50.610 s serialized with an 8 s/test limit;
the complementary CPU partition takes 7.794 s. `stda --all-features` passes 123 tests
with three ignored, all-target/all-feature consumers compile, and five tb doctests pass.

Report: `benchmarks/gxtb-native-performance-20260908-report.md`.
Historical failures and intermediate timings below remain evidence for their own
revisions only and are superseded for current status by this closure.

## Scope and acceptance rules

The accepted domain is finite, restricted, integer-occupation native WebGPU.
Unsupported physical features remain explicit errors. Preserve the physical model,
SCF policy, pre-existing working-tree changes and HEAD `d775cf491c55fb758788b862f4e71fad028be36c`.
CPU energy limits remain 2e-5 Eh through 528 AO and 5e-5 Eh at 792 AO.
Same-density full-state gates remain 2e-5. Numerical repairs require independent CPU
accuracy; performance-only changes retain exact-output gates. API transfer counts are
payloads, RSS is process peak, and host wait includes device execution.

## Tracklist

| ID | Area | Current verified result | Acceptance |
|---|---|---|---|
| T0 | Source/binary provenance | Final-v2 release binary and 857-file archive pinned/rehashed; build source-stable. | Complete |
| T1 | Generalized eigensolver | Compensated normalization and size-dependent local Jacobi work pass spectrum/every-column residual/metric/projector gates; 792 remains a release full-state gate rather than a cubic default test. | Complete |
| T2 | Calculation lifecycle | All five 792-AO lifecycle modes pass both orders. Compatible geometry algebra is reused; final updates still allocate 212–213 buffers and are not allocation-free. | Complete with explicit residual cost |
| T3 | Device DIIS/convergence | Cooperative compensated Gram reductions, symmetric reuse and bounded command scheduling pass maintained/reference gates. | Complete |
| T4 | Density/weighted density | Occupied-only compensated symmetric density passes f64 contraction, electron/projector and public-state gates. | Complete |
| T5 | Feedback/energy | Exact final 792-AO binary passes all eleven same-density gates and runtime CPU-energy acceptance. | Complete |
| T6 | Terminal state/restart | Range-I CPU terminal state now materializes every canonical orbital; state/restart consumers and downstream sTDA pass. 792 restart modes beat CPU. | Complete |
| T7 | One-electron handoff | Direct preparation/materialization/invalidation gates pass; benchmark-scale duplicate fixtures were removed from maintained tests. | Complete |
| T8 | Size/lifecycle matrix | 792 five-mode/two-order target passes; 66–792 characterization locates the measured crossover between 396 and 528 AOs. | Performance closure complete |

## Performance closure

The requested 792-AO endpoint is closed. GPU/CPU time ratios are 0.572–0.577 prepared
fresh, 0.407–0.425 geometry, 0.306–0.312 frozen restart, 0.454–0.480 evolving device
restart and 0.610 including fresh-session preparation. All corresponding RSS ratios
are below one. The maintained regression now has explicit build/partition/per-test hard
caps; timeout is a defect to localize, while exhaustive finite-difference/stress audits
remain opt-in. 1024 AOs are outside this performance closure.

## Historical pre-closure review queue

- AGENTS.md updated and read back: explicit MCP schema/actions, bounded tasks,
  fresh revision guards, receipt-based recovery and separate acceptance gates.
- Frozen baseline `24f464c4` remains the comparison anchor. The current review candidate
  `4c8c293176e1a0441409b4634e9cc23d4e121de0d98f8db7c0e259f8934bb7b3`
  contains the eight-cycle/four-buffer command batching change; final source pinning
  will be regenerated after acceptance edits.
- T8 runner now requires an explicit finite positive `--cpu-energy-atol` with `--cpu`;
  exceeded CPU error returns failure even when GPU A/B energy and cycles are identical.
  Strict types, finite values, RSS/telemetry, geometry sample counts and timeout handling
  pass seven fault-injection tests (`gxtb-acceptance-20260907-runner-tests.json`).
  The 66-AO AB geometry pair is bit-identical; candidate updates still allocate
  155 GPU buffers and require two readbacks, so geometry capacity reuse remains open.
- Reopen T1/T5 cross-backend convergence claims and T2 changed-geometry capacity
  claims. Same-backend bitwise parity cannot establish these separate properties.
- Full native-WebGPU library run `task_c3eb36fac9114942`: 1258 passed, two failed,
  five pre-existing ignored. Both failures were stale test contracts: raw versus
  traceless quadrupoles/component ordering, and an obsolete left-pass dispatch count.
  Corrected tests pass in `task_eefd29dee1af8297` and `task_b05bd2a73890d042` without
  tolerance changes. Current full-suite rerun `task_17beea021785ba15` passes:
  **1260 passed, 0 failed, 5 ignored**, with 846 source hashes unchanged.
  Evidence: `benchmarks/gxtb-acceptance-20260907-library.json`.
- `task_b6d4c87d5c85b33e`: three expanded spectral gates pass, checking every column
  and every orthogonality pair through 1024 AO. Generalized 1024-AO residual is
  1.148257e-5 and metric error 6.420204e-6 against unchanged 2e-5 gates.
- `task_41115b00820f87a8`: all-feature/all-target TB, STDA and CLI compilation passes.
- Eight-cycle command buffers with four buffers/submission preserve the 32-cycle
  submission bound. The expanded public lifecycle test passes 32/64-cycle boundaries.
  Fresh public gate `task_24942759c133a96f` passes on the live boundary-test revision
  (`benchmarks/gxtb-acceptance-20260907-public.json`). Reversed 264-AO pairs are 1288.554/1286.258 ms (AB) and 1289.669/1285.951 ms
  (BA) baseline/candidate with identical energy/cycles, so the old regression is closed.
- Timestamp probes are rejected and reverted: empty markers and actual work passes
  returned zeros on this host. Raw failures are preserved in pass-timestamps.json
  and stage-timestamps-v2.json (gxtb-review-20260907 prefix). Upstream wgpu issue
  https://github.com/gfx-rs/wgpu/issues/9414 describes the same Metal-counter symptom.
  No stage timing or synchronization-overhead claim is derived from these zeros.

## New acceptance findings — 12:03 UTC

- Maintained-feature doctests pass 5/5. `--all-features` additionally enables the
  optional OpenBLAS backend and fails to link without that external library;
  preserve that failure separately (`gxtb-acceptance-20260907-doctests*.json`).
- Production diagnostics now check all eigenvector columns, all metric entries,
  finite contractions and the density projector. At 1024 AO the metric, projector,
  Fock and mixed-eigensystem gates pass; same-density total energy initially missed
  the unchanged 2e-5 Hartree gate (2.0976e-5). This gate remains under investigation.
- Corrected the diagnostic total-energy partition: SCF already includes repulsion;
  the added classical part comprises atomic increments and D4 ATM. The former
  diagnostic double counted repulsion. Corrected 396-AO classical error is 1.55e-9.
- Component readback localizes the 1024-AO error to shell/AES energy; Tr(P H0)
  agrees to approximately 5e-12. The potential reduction lost compensation under
  backend reassociation: an isolated cancellation test returned 0 instead of 1.
  The existing total-energy kernel's protected TwoSum now passes that test exactly.
  Evidence: `gxtb-acceptance-20260907-potential-cancellation-{before,after}.json`.
- Fixed another reproduced defect: the standalone resident spectral API retained
  an old orthogonalizer at unchanged dimensions (eigenvalue -1 versus expected -0.25).
  It now refreshes both host inputs; two metric/reuse tests pass. Production
  device-owned recurrence is a separate API and keeps its direct device handoff.
- Terminal readback descriptors now cover 22 ranges including diagnostic energy
  components; alignment/order/overflow-rejection test passes.
- One wrapper for `cargo test ... scf::driver::resident_gpu::tests::` was explicitly
  blocked by the platform without an MCPX receipt. Current OpenAI MCP documentation
  was consulted. A smaller single-test invocation reached MCPX with policy allow
  (`task_5e6d7e830104236e`); no particular unsafe payload element was disclosed.

## Resumption after false halt — current work

- Incident and prevention recorded in `mcp-false-halt-incident-2026-09-07.md`;
  current session-scoped reads and Python tasks have verified delivery. The earlier
  public submission-boundary test actually passed; its existing evidence was recovered.
- Same-charge f64 evaluation falsifies the earlier dominant-static-parameter diagnosis.
  At 792 AO TB1 is -1.606233604646 Eh on device charges versus -1.606248952278 Eh
  after f64 Mulliken refresh. TB1 GPU on the identical charges is -1.606233643150 Eh.
  Total shell-TB charge-refresh shift is 1.8935062e-5 Eh. Evidence:
  `benchmarks/gxtb-precision-20260907-identical-charge-792.json`.
- An exact small-population test returned zero instead of -4.7683716e-7 before
  repair. Compensated product/sum low parts now survive reference subtraction;
  restricted/unrestricted charge tests and directed/traceless reference tests pass.
  Evidence: `gxtb-precision-20260907-mulliken-{before,after}.json` (benchmarks).
- Existing numerical gates remain fixed. A numerical repair can change energy/cycles
  relative to the defective baseline; report that change and require independent CPU
  accuracy. Bitwise A/B equality remains mandatory for performance-only comparisons.

## Final acceptance audit — resumed at 14:00 UTC

This subsection preserves an intermediate checkpoint; the current result at the top supersedes its timings and statuses.

- [x] Recover source/evidence and incident record. MCP reads and Python execution
  work on the existing session; AGENTS.md SHA is `5d1b0c96...`.
- [x] Corrected charge/repulsion arithmetic passes the 792-AO CPU energy gate:
  3.2437516e-5 Eh < 5e-5 Eh, 17 GPU/17 CPU cycles. The polynomial candidate
  `1c04a61b...` also passes all 1024-AO same-density matrix/charge/energy gates.
- [x] Reproduce repeated-geometry failure: five Jacobi sweeps exhausted with
  flags [2,0,5,0], off-diagonal norm 1.1983978e-5. Increasing the 33–96 AO
  budget to six preserves the 1e-6 stopping tolerance and passes three
  consecutive displacement steps, each in two SCF cycles. Eight-to-six scheduling
  pairs preserve bitwise outputs and reduce geometry-update time 103 to 89 ms.
  Evidence: `gxtb-final-20260907-scheduling-66-{ab,ba}.json`.
- [x] Public lifecycle gate passes (`gxtb-finish-20260907-public.json`): lazy state,
  device restart, 32/64-cycle submission boundaries and three geometry replacements.
  The old four-cycle restart prediction was empirical: measured device restarts
  take 2/5/3 cycles with energy changes inside 2e-5 Eh. Acceptance now requires
  convergence, physical accuracy, fewer cycles than fresh, and reuse/transfer gates.
  This contract revision is separate from the unchanged convergence policy.
- [x] Native-WebGPU library: 1265 passed, zero failed, five manual tests ignored
  (`task_f43ecdd6e7fc5ff5`), source unchanged. After eight-to-six budget tuning,
  the affected public lifecycle and all three block-Jacobi gates passed again.
- [x] Final pin `8ee69b0f...`, 856-file source archive `a7a3c8e1...`, manifest
  `benchmarks/gxtb-final-20260907-manifest.json`. Archive entries and binary verified.
- [x] Geometry reuse is measured in both orders: original baseline 167 allocations
  versus candidate 132 in the initial reuse comparison; roughly 39% fewer allocated
  bytes. Final small-geometry timings are 100.28/88.75 ms AB and 99.58/88.60 ms BA,
  with peak RSS about 109.7/97.0 MB. Geometry still allocates and uses two readbacks.
- [x] Complete AB/BA fresh/restart/geometry/cold matrix at 66/264/330/396/528/792/1024 AO.
  Closed by the current `gxtb-closure-*` pin: 56/56 cases pass. Historical status:
  16/56 cases complete at this checkpoint (66/264 AO, every mode/order), all CPU
  accuracy gates passed. Fresh 264 AO improves about 13%; fresh 66 AO regresses
  about 24% from 18 versus 14 SCF cycles. Fixed-state/geometry restart timing
  regressions at 264 AO are retained separately from numerical acceptance.
  CPU energy limits: 2e-5 Eh through 528 AO and 5e-5 Eh at 792/1024 AO.
  Same-density full-matrix diagnostics retain 2e-5 gates. Report all timing/RSS
  regressions separately from numerical acceptance; preserve prior failures.
- [x] Maintained doctests, all-target consumers and explicit device-restart telemetry
  verified on the closure pin. The report and final audit record results and limits.

## Matrix-discovered correction — 14:44 UTC

- The prior `gxtb-final-*` matrix passed 20 cases, then both original baseline and
  candidate failed the third 330-AO geometry update with orthogonalization error 5.
  Those records remain immutable historical evidence.
- The failed overlap decomposition stalled at off-diagonal 4.1279566e-7 versus
  the unchanged bound 4.1237066e-7 after 32 sweeps. Its antisymmetry was 8.239281e-7,
  proving a skew-roundoff floor. Evidence: `gxtb-final-20260907-lowdin-skew-330.json`.
- The existing norm pass now projects each pair onto its symmetric average using
  one upper-triangle owner; opposite invocations never access that pair. No extra
  dispatch, convergence-tolerance change or SCF-policy change is introduced.
- The strengthened spectrum test first reproduced unequal mirrored entries at n=7.
  All three corrected spectral gates now pass through 1024 AO, including exact
  transform symmetry, spectrum, full residual and metric/projector checks.
  Public lifecycle passes again: 17 fresh cycles, two device-restart cycles.
- A new `gxtb-closure-20260907-manifest.json` pins the correction. Its full matrix
  must be executed anew; earlier candidate results are not reused as acceptance.
- In numerical-fix mode, a broken historical baseline remains explicitly invalid
  and cannot support a timing/RSS ratio. Corrected candidate and independent CPU
  validation remain mandatory. Eleven runner fault-injection tests pass, including
  cases proving baseline failure cannot hide candidate or CPU failures.

## Pinned closure progress — 15:10 UTC

- Candidate `a19531ebce92da642ae7b86948739546ba39000c2aeff1f0692a4c7b4fb2cddf`
  and source archive `9486b09e7d66401fd67d4a1f5c536f91c0a8f720c9d1e849546d761a90fe4453`
  are pinned in `benchmarks/gxtb-closure-20260907-manifest.json`.
- 26/56 current-candidate matrix cases passed at this checkpoint: all 14 geometry
  cases plus every remaining lifecycle mode/order at 66 and 264 AOs. CPU energy
  limits remain 2e-5 Eh through 528 AO and 5e-5 Eh for 792/1024 AO.
- Original-baseline geometry runs fail at 330 and 1024 AO; corrected runs complete
  every displacement in both orders. These are numerical repairs, with no valid
  full-sequence baseline speed/RSS ratio at those two sizes.
- Current full-state diagnostics at 792 and 1024 AO each pass eleven unchanged
  gates: all columns, finite state, full raw/mixed residuals, metric, projector,
  electron count, same-density Fock/charge and total energy. Same-density total
  errors are 8.404e-6/6.140e-6 Eh; max Fock errors 3.368e-7/2.852e-7 Eh.
- Current small-geometry AB/BA medians are 98.917/82.960 and 99.652/83.796 ms
  (original/candidate). Fresh 264-AO medians improve approximately 13%.
  Fresh small-system and selected restart regressions remain explicitly recorded;
  numerical acceptance does not imply a speedup. The 792-AO baseline geometry
  timing spread prevents a firm speedup claim there.
- Current-pin regression evidence is recovered and verified: 1265 library tests
  passed, zero failed, five manual tests ignored; all-target/all-feature TB/STDA/CLI
  compilation and five maintained doctests passed. All 856 source hashes still
  match the pinned manifest. Evidence: `gxtb-closure-20260907-{library,consumers,doctests}.json`.
- Matrix checkpoint: 48/56 cases pass, including every mode/order through 528 AO,
  and all seven geometry/fixed-restart sizes in both orders. Remaining: fresh and
  cold sessions at 792/1024 AO in AB/BA order, then explicit device-only telemetry
  and final evidence audit. Binary and all 856 source-archive entries verified.
- Fixed-state restart improves at 330/792/1024 AO and regresses at 264/528 AO.
  At 528 AO it takes ten cycles versus three; both reversed cases retain the
  independent 2e-5 Eh gate. Fresh 66/396 AO costs increase with cycle count, while
  measured wall-time/cycle is unchanged or lower. Numerical acceptance is separate
  from performance acceptance; these regressions remain part of the final report.

## Execution order

1. T0: establish a current baseline and read affected owners/tests before editing.
2. Audit T1–T7 against actual code; reuse already-complete mechanisms and expose
   remaining gaps in this table. Prioritize a correctness failure before speed.
3. Implement local lifecycle/output/control/solver fixes in dependency order,
   test each change, and pair each performance change with the frozen baseline.
4. T8: complete the size/lifecycle matrix, rerun relevant integration gates,
   and report completed, failed, and remaining gates explicitly.

## Evidence recovered before new implementation

- `benchmarks/gxtb-four-interfaces-20260907-final.json` closes DIIS/spectral
  feedback, autonomous control, direct one-electron handoff and terminal
  authority for the supported resident domain. It is an earlier checkpoint.
- `benchmarks/gxtb-resident-20260907-jacobi-pairs-benchmark.json` records a later
  pair-rotation improvement: caffeine warm medians approximately 241 to 190 ms;
  caffeine6 approximately 2935 to 2453 ms; energies and iteration counts unchanged.
  Its caffeine12 run fails at the old 256-coupled-atom D4 limit. The current
  source already supports 1024 coupled atoms; the newly pinned 792-AO baseline
  completes with 17 cycles.
- `benchmarks/gxtb-resident-20260907-gram-cache.json` is a later checkpoint:
  caffeine6 warm medians about 2.31–2.32 s with 16 iterations and one host join.
- `benchmarks/gxtb-four-interfaces-20260907-lifecycle-ownership.json` contains
  successful caffeine geometry-update and fixed-restart executions; these alone
  do not establish allocation-free geometry updates.

## Work log

- Current maintained all-target/all-feature compilation passed in
  `task_dbab1f25c4498be9`; the source-level state API migration includes CLI,
  STDA adapters, tests and examples. Direct GFN2 access stays infallible.
- `task_39b5fb6380687143`: 20 lifecycle/ownership/geometry/session tests pass.
- `task_c04cab261c256285`: 20 resident numerical tests pass, covering three
  eigensolver gates through 1024 AO, two DIIS tests, ten recurrence tests,
  eligibility, 396-AO first-cycle parity and public terminal/geometry ownership.
- The release-LTO candidate `84a34662f57ebf05c9dc731d502a637739e16343c9c1b367ba18b1ea0a78ccd6`
  is pinned with source hashes in `gxtb-tracklist-20260907-candidate-manifest.json`.
  The benchmark runner executes isolated serial AB and BA processes, preserves
  raw records, checks binary/input hashes and rejects numerical parity failures.
- Initial current 66-AO AB pair: baseline/candidate 162.699/161.725 ms warm,
  106233856/108494848 bytes peak RSS; identical energies and 14 cycles.
  Energy-only readback falls from 42032 to 7184 bytes. Timing/RSS conclusions
  await the reversed pairs and larger cases.

- T0: `benchmarks/gxtb-tracklist-20260907-baseline-build.json` pins the source
  and release-LTO binary SHA-256
  `24f464c4b33c8fa65b549aa9629a9773e770ffd2d9ce12bcf32d3c0a7b08bd9f`.
  Source hashes were unchanged during the build. The baseline copy is
  `target/release-lto/gxtb-gpu-lifecycle-bench-tracklist-baseline`.
- The current 792-AO/288-atom baseline passes: warm median 6045.758 ms,
  17 cycles, energy -8141.820009822899 Eh, peak RSS 1156710400 bytes,
  zero warm GPU allocations, eight bounded submissions, one terminal wait and
  one readback. Conditions and full records are in
  `benchmarks/gxtb-tracklist-20260907-baseline-792.json`.
- T6: removed 12 duplicate terminal buffers, including four AO-square matrices,
  and their GPU copies. Accepted terminal getters borrow the frozen recurrence
  owners. Command submission now drains its Vec, retaining capacity.
- Validation initially exposed a pre-existing included-module `tests` name
  collision in `scf/driver/iteration_policy.rs`; the module is now named
  `iteration_policy_tests`. The initial error record is preserved in
  `benchmarks/gxtb-tracklist-20260907-terminal-validation.json`.
- Task `task_a6fe3eeff58559c7` passes all 10 resident recurrence tests, including
  terminal owner identity, compensated energy, distinct convergence latches,
  error propagation, inactive-cycle freezing, reset and terminal-only W reuse.
- T3: one indirect-dispatch schedule replaces the max-cycle replicated allocation
  and reset copies. Device convergence zeros this shared schedule. All 10
  recurrence tests pass in task `task_d1a18e318575fe2b`.
- T6: g-xTB and dispatched calculation `state()`/`state_mut()` now return
  `Result<Option<&...>>`, propagating GPU readback failures. Successful host state
  is cached once; private pending metadata owns no externally accessible stale
  matrix. Energy-only calls retain P/C on device. Geometry replacement materializes
  state before invalidating the old device graph. A failed device restart drops
  its pending state because the device generation may have been overwritten.
- Task `task_72612a20fbce9ddc` passes the expanded public caffeine test: energy and
  iteration parity, O(n) terminal transfers, exactly two AO-square planes on the
  first explicit state query, zero repeat readbacks, device restart without a P
  upload, and retained-density restart across a changed iteration budget.
- First small A/B measurement (`gxtb-tracklist-20260907-terminal-schedule-paired.json`):
  baseline/candidate warm medians 150.903208/149.058750 ms; explicit GPU allocations
  158/146; allocated bytes 1429336/1086408; process peak RSS 106250240/109346816 bytes.
  Energy and all 14-cycle results are identical. This intermediate pair precedes
  lazy state; the small timing difference and increased RSS require broader/reversed
  measurements. No process-memory improvement is claimed from this pair.

# Six-phase architecture and dataflow review

## Scope and acceptance

Review g-xTB, GFN2-xTB, D3, D4, revD4, STDA, and their CPU/WebGPU execution boundaries in the existing checkout. Preserve scientific equations, reference data, operation order, and parity tolerances. All completed phases are committed into local `main`; no new branch or worktree is created. Existing uncommitted migration work and the ten newer main commits must both be retained.

A contiguous design means each dense numerical buffer has an explicit shape, order, owner and lifetime. It does not require one allocation for all unrelated arrays. Borrow inputs, reuse scratch, move outputs, and account for format conversion and device transfers explicitly. A benchmark result is evidence only for its stated workload, backend, precision and measurement boundary.

## Phase 1: review, integration and baseline

Reconcile the existing concrete-session migration with main without losing the newer resident GPU, crossover and eigensolver work. Inventory public entry points, dependency directions, orphan sources, aliases, long production names, documentation coverage and matrix-copy sites. Record known failing tests separately from new regressions. Establish repeatable release CPU/GPU timing, RSS and correctness baselines.

Gate: maintained feature/target compilation and focused ownership/numerical tests; reproducible baseline failures and benchmark records. This phase does not certify that previously failing numerical tests have been repaired.

## Phase 2: public API and documentation

Document method/session lifecycle, units, shapes, memory order, state mutation, failure behavior and backend selection. Shorten redundant production names using syntax-aware rewrites; keep equation/source provenance in comments and diagnostics. Remove retired public paths and orphan implementations through the guarded removal protocol. Add executable consumer examples and enforce missing documentation for the maintained surface.

Gate: public API tests, doctests, rustdoc with warnings denied and repository source-ownership checks.

## Phase 3: data ownership and contiguous storage

Review prepared geometry, accepted electronic state, SCF scratch and response work. Eliminate redundant matrix ownership/copy paths and repeated packing where validated borrowed views or retained buffers suffice. Validate shapes and layout at the external boundary. Keep numerical loops and reduction order unchanged.

Gate: pointer/shape/reuse tests, malformed-input tests, geometry transaction tests, representative energy/charge/gradient parity, and before/after lifecycle measurements.

## Phase 4: dispersion boundaries

Give D3 numerical kernels, generic D4 algorithms and revD4 reference/scaling data separate owners. Keep xTB lifecycle and self-consistent charge adapters in `tb`. Document independent invocation, units, cache lifecycle and charge derivative semantics. Avoid embedding g-xTB model selection inside generic D4 code.

Gate: independent package tests, D3/D4/revD4 reference tests, derivatives, and both maintained xTB integration paths.

## Phase 5: STDA boundary

Separate the excitation/response algorithm's ground-state input from concrete calculation sessions. Keep method-specific ground-state construction in explicit adapters, and expose an independently callable, validated input contract. Record which convenience routes generate a ground state themselves and which borrow an existing one.

Gate: independent-core compilation, borrowed-input/session spectral equivalence, no input allocation changes, and molecular/open-shell response regressions. Preserve established failures as explicit evidence until repaired from a justified cause.

## Phase 6: GPU overhead and final regression

Profile small and medium cases, distinguish initialization, preparation, warm cycles and geometry replacement. Reduce unnecessary device/pipeline/buffer initialization, packing and transfers. Preserve explicit required-backend semantics. Report actual selected backends and measured counters; avoid equating process RSS with total GPU memory.

Gate: identical-fixture before/after timing and process RSS, applicable transfer/allocation telemetry, CPU/GPU numerical checks, all phase gates, final dependency/source audit, and six phase commits on main.

## Initial review findings

The starting checkout is `refactor/d4-independent-ablation` at `a88adc997901922db00e8b51395b9248d4f3b576`. Existing main is `8fe4621e9d2f9f9e5a23d0e31ced981cfa3d89b5`, ten commits ahead, in an existing clean nested checkout. The migration worktree contains the concrete sessions, electronic-state ownership moves, D4/revD4 split and D3 owner integration. A source checkpoint is necessary before merging these two histories.

Initial confirmed issues include undocumented public session operations, redundant long method names, prepared matrix storage wrappers, retired source files still on disk, STDA public dependence on a concrete g-xTB session, and unavailable telemetry through the public calculation boundary. An obsolete repository assertion still expected erased method dispatch and has been aligned with the already-implemented generic method parameter.

Previously observed baseline failures: the strict orphan-source test; STDA CO2 linear response at `1.117e-5` absolute error against the unchanged `1e-5` gate; periodic Chain g-xTB water reaching 250 iterations. Direct/session equivalence preserves that Chain failure, while molecular, Slab and Bulk controls agree. These observations must be rechecked after integration with newer main.

## Phase evidence

### Phase 1 — integrated baseline

The original dirty migration was preserved in checkpoint `f8e06029`, then merged into the existing main history. The root checkout now uses main. The already-existing clean nested main checkout was detached in place; no new branch, worktree or source directory was created. Main's ten newer commits, including AO crossover resolution, resident KFOCK work, GPU timestamps and SYGVD panel improvements, were retained.

Validation after conflict resolution: all features/all targets for tb, tb-cli and stda compile; all 32 selected numerical/ownership/solvation integration tests pass. Repository policy is 28 passed and one existing failure for eleven retired source roots still on disk. The CO2 STDA error remains exactly `1.117e-5`, and Chain water still reaches 250 iterations with energy `-72.673283946221346` Hartree. These three failures were individually reproduced without changing tolerances or suppressing tests.

The AST inventory covers 4,235 function definitions in 198 function-bearing files across g-xTB, GFN2, dispersion, SCF, electronic state, dftd4, revd4 and stda. Counts include embedded tests and audit code; textual public visibility is distinct from public reachability. In g-xTB alone, 183 function names exceed 60 characters and 24 functions exceed 200 lines. The longest observed public name has 94 characters. This inventory guides the boundary review; it does not imply a line-by-line numerical proof.

Important review findings: ordinary method/session operations lack item-level documentation; state_mut permits unchecked changes to channel shape; optional property execution bypasses the session's backend policy overlay; GPU one-electron preparation deep-clones the entire PreparedSystem to replace one matrix; the global last-telemetry slot is unused and unsuitable for concurrent session attribution; scientifically useful tests remain stranded in retired source files. The subsequent phases address these independently, with numerical gates between changes.

Release baseline: three independent processes per row, a requested repetition count of 21, TB_THREADS=1, original fixed geometries and default convergence settings. Warm statistics exclude repetition zero. Fresh-session timing includes preparation; geometry-update timing includes geometry replacement; restart restoration is outside the warm timer. RSS is the maximum process RSS across the three processes, measured by macOS `/usr/bin/time -l`; it is not device-memory usage. The explicit pipeline includes GPU one-electron preparation and the generation SCF policy, whose individual kernels may have internal size eligibility gates.

| Fixture | Operation | CPU median ms | Pipeline median ms | CPU peak RSS bytes | Pipeline peak RSS bytes |
|---|---|---:|---:|---:|---:|
| CO2 | fresh session | 0.734646 | 4.498437 | 12173312 | 39469056 |
| CO2 | warm restart | 0.087042 | 0.613709 | 11927552 | 35979264 |
| CO2 | geometry replacement | 0.472000 | 2.835792 | 12156928 | 39960576 |
| 07-mb33 | fresh session | 11.755167 | 17.350563 | 16023552 | 46333952 |
| 07-mb33 | warm restart | 1.747792 | 2.399334 | 16285696 | 41074688 |
| 07-mb33 | geometry replacement | 6.375041 | 9.715125 | 16482304 | 46940160 |

All 768 observed calculations converged. The geometry-update mode additionally emits its initial warmup, giving 22 observations per process; the other two modes emit 21. CPU and GPU use different preparation precision, so energy equality between policies is not presumed; unchanged-backend before/after energy and iteration comparisons are mandatory. Warm CO2 energy is -188.63412679295647 Hartree on CPU and -188.63412636912216 on the pipeline. Warm 07-mb33 energy is -1340.2470585276528 and -1340.2470591552922, respectively. Raw observations, binary digest, inventory and baseline failure logs are retained in benchmarks/architecture-baseline-20260905*.json.

Phase 2 file removal is guarded by an explicit frozen-manifest confirmation. The orphan-source gate remains active while that confirmation is pending.

### Phase 2 — external contracts and names

Added enforced item documentation to the concrete method/session owners, runtime dispatch, SCF options, optimization controls and interaction extension contract. Documentation states Hartree/Bohr units, row/column shapes, raw unnormalized stress semantics, borrowing/moving behavior, restart mutation, preparation failure guarantees and the distinction between completion and SCF convergence. Existing root result ownership remains unchanged.

Removed the duplicated method-level iteration and damping settings: the operation's ScfOptions is the numerical owner. Renamed the session's temperature resolver to `temperature` and five one-electron builder functions to `hamiltonian`, `hamiltonian_with_basis`, `hamiltonian_with_images`, `hamiltonian_with_acp` and private `assemble_hamiltonian`. The five builder changes cover 27 syntax-matched definitions/calls without modifying their numerical bodies or adding old-name forwarding aliases.

The session now validates in-place state edits before numerical execution. g-xTB property and optimization work consistently receive the method's backend policy. Adding an interaction explicitly invalidates its cache and classical energy. Review of the lower layer established that preparation currently clears those caches on every call, so the explicit invalidator is a required ownership contract for subsequent retention, rather than evidence of a previously reproduced stale-energy failure.

Restored atom-energy, D4 polarizability, finite-field H2 and BF3 symmetry contracts from retired tests using the actual public sessions. Existing references and tolerances remain unchanged. Added shape-edit rejection, operation budget, temperature units, property backend selection, state preservation and interaction-cache tests. Other retired long periodic tests still require a dedicated recovery inventory; the frozen removal has not been executed.

Validation: 46 AST rule suites; maintained all-feature/all-target compilation; 22 public/session/geometry tests; 13 one-electron reference tests; all five tb doctests; all-feature strict Rustdoc for tb, stda, dftd4 and revd4. All these gates passed. Unrelated dead-code warnings remain visible. The physical retired-file cleanup remains blocked on the already-requested manifest confirmation and is not counted as completed by this commit.

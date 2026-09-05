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

Results, commands, measured values and commit identifiers are recorded here as each phase completes.

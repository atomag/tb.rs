# tb architecture migration

This document is the execution checklist for the staged `tb` architecture migration. Each phase is committed independently and must leave the selected scientific fixtures green. Numerical formulas, accumulation order, cutoffs, parameter values, and published/recovered method semantics are preserved unless a later change explicitly documents and validates a scientific change.

## Architectural invariants

- The public calculation contract has one request type and one result type.
- First-party consumers (`app`, `stda`) use the supported facade rather than implementation paths.
- Generic SCF owns iteration, convergence, mixing, diagonalization, occupations, and solver control; it must not own concrete GFN2/g-xTB theory.
- GFN2 and g-xTB share method-independent SCF/runtime machinery, while theory-specific energy/Fock components remain explicit and auditable.
- Similar concepts use the same vocabulary: `CalculationRequest`, `CalculationResult`, `ElectronicState`, `PreparedMethod`, `ScfModel`.
- Compatibility aliases are transitional and removed after first-party migration.
- Recovery/audit tooling does not own production algorithms.
- Duplicate numerical implementations are removed or assigned one canonical owner.
- Structural refactors must not introduce a measurable small-fixture regression without a documented reason.

## Validation ladder

Each phase uses the smallest tests that exercise the changed boundary, followed by broader validation at major dependency inversions.

- Compile gate: `cargo check --workspace --all-targets --locked --offline`.
- API gate: `cargo test -p tb --test gxtb_public_api --locked --offline`.
- Repository policy gate: `cargo test -p tb --test gxtb_repo_policy --locked --offline`.
- GFN2 molecular smoke: selected GFN2 calculator/single-point tests.
- g-xTB molecular smoke: selected water/small-molecule runtime tests.
- Periodic smoke when periodic ownership changes.
- Full default workspace suite after Phases 2 and 5, and whenever a smaller gate exposes uncertainty.
- Record wall time for representative small fixtures before/after structural hot-path changes.

## Phase 0 — restore repository control

- [x] Repair stale paths in offline archive validation.
- [x] Add hosted fast CI for formatting, workspace check, public API, repository policy, and small scientific smoke tests.
- [x] Check in this migration contract and per-phase acceptance criteria.
- [x] Verify the offline archive can be created and validated.
- [x] Commit Phase 0 independently.

Acceptance: archive creation succeeds; workspace check, public API, and repository policy tests pass.

## Phase 1 — establish one public calculation contract

- [x] Introduce a single canonical `CalculationRequest` and `CalculationResult` in `tb::calculation`.
- [x] Make electronic-state retention explicit in the canonical result contract.
- [x] Migrate xTB and CEH calculator implementations to the canonical result.
- [x] Remove manual field-by-field result conversion from the CLI.
- [x] Migrate `app` and `stda` to facade imports where the facade already owns the concept.
- [x] Add boundary tests that prevent new first-party imports of deprecated calculation-result paths.
- [x] Commit Phase 1 independently.

Acceptance: public API/repository-policy tests plus one CEH, one GFN2, and one g-xTB single-point smoke test pass; result conversion code is gone.

## Phase 2 — invert SCF ownership

- [x] Define a model-facing SCF contract with method-neutral input/output/state types.
- [x] Move method selection out of the generic SCF loop.
- [x] Implement the contract for GFN2 and g-xTB while preserving static dispatch in hot paths.
- [x] Remove concrete g-xTB model/cache types from generic SCF interfaces.
- [x] Drive `crate::scf -> crate::xtb` references toward zero and enforce the remaining intentional exceptions.
- [x] Merge genuinely common GFN2/g-xTB SCF behavior behind shared helpers instead of method-name branches.
- [x] Commit Phase 2 independently.

Acceptance: targeted GFN2/g-xTB SCF fixtures, periodic smoke, workspace check, and the full default workspace test suite pass. Compare small-fixture timings to the pre-migration baseline.

Validation record: the workspace compile gate passed without warnings. GFN2 molecular convergence completed in 0.02 s, shared GFN2/g-xTB final-state execution in 0.03 s, direct g-xTB potential/energy ownership in 0.01 s, periodic prepared-runtime ownership in 0.03 s, and the periodic MgO SCF regression in 6.03 s. The 0.01–0.03 s molecular microfixtures match the Phase 1 baseline. The full default workspace suite passed in 82.52 s, including 1,158 `tb` unit tests. Remaining `scf -> xtb` dependencies are constrained to the prepared-runtime/H0 adaptation boundary and source parameter ownership; the generic SCF hot loop, energy interface, and SCC-potential interface are mechanically checked to remain method-neutral.

## Phase 3 — decompose orchestration and normalize vocabulary

- [x] Split `xtb/singlepoint.rs` by request/options, runtime, pipeline, classical stage, SCF stage, and derivative owners.
- [x] Split `scf/driver.rs` by state machine, Fock provider, occupations, convergence, and optional orbital controllers.
- [x] Split `xtb/h0.rs` by parameters, integral/assembly ownership, anisotropy, diatomic terms, and derivatives.
- [x] Replace ambiguous names (`runtime`, `model`, `state`, `result`, `potential`) with ownership-specific names where scope alone is insufficient.
- [x] Move theory-common helpers to neutral modules only when GFN2 and g-xTB semantics are actually identical.
- [x] Preserve explicit theory-specific component names where the equations differ.
- [x] Commit Phase 3 independently.

Acceptance: module-level tests for moved owners plus GFN2/g-xTB molecular fixtures pass; no numerical source-order changes are introduced by file movement.

Validation record: the SCF driver root decreased from 9,434 to 268 lines and the H0 root from 9,509 to 350 lines. The single-point root decreased from 11,773 to 9,379 lines; its remaining bulk is specialized derivative/audit material assigned to Phase 4. `SinglepointRuntime`, `FinalDerivativeResult`, and `ClassicalPrescfResult` were replaced by ownership-specific names, while the generic `scf::ScfResult` remains the sole `ScfResult` owner. Repository policy verifies extracted owners, root-size limits, public facade compatibility, and exactly-once representative H0, SCF, and derivative kernels. GFN2 convergence completed in 0.03 s, g-xTB driver ownership and runtime preparation in 0.01 s, shared GFN2/g-xTB execution in 0.03 s, and periodic MgO SCF in 6.07 s. The full default workspace suite passed in 85.39 s, including all 1,158 `tb` unit tests.


## Phase 4 — isolate audit/recovery code and eliminate duplicate owners

- [x] Move g-xTB binary/recovery analysis behind a dedicated tool or audit crate boundary.
- [x] Replace production-facing recovery internals with narrow observation/replay interfaces.
- [x] Consolidate the duplicate Lebedev implementation under one canonical owner.
- [x] Remove orphan/stale Rust source files.
- [x] Narrow BLAS/LAPACK, D4, and persistence adapters so one layer owns each generic facility.
- [x] Add an orphan-source repository check.
- [x] Commit Phase 4 independently.

Acceptance: repository policy/orphan checks and affected scientific tests pass; production default build contains no recovery algorithm selectors.

Validation record: `gxtb-audit` is now an explicit feature-gated binary backed by the crate-root `tb::audit` observation/replay facade; exchange recovery APIs no longer reside in the production exchange namespace. The unreachable `mesh/lebedev.rs` owner and fourteen additional stale or implicit Rust targets were removed, leaving `solvation/lebedev.rs` as the single Lebedev owner. BLAS, LAPACK, threading, D4, and production HDF5 access are mechanically constrained to their canonical adapters. All fourteen repository-policy tests pass, including parent-aware module/include reachability. The offline archive rebuilt successfully. Focused validation passed 5 orthogonalization, 29 D4, 5 multipole, 6 periodic-block, 28 Lebedev, 22 CPCM, 32 audit component-boundary, 8 paper-exchange, 37 persistence, and 298 recovery tests. Three recovery derivative probes remain failing with identical messages and values at the committed Phase 3 baseline; they were measured in a detached baseline worktree and were not changed or hidden. GFN2 convergence completed in 0.02 s, shared GFN2/g-xTB execution in 0.03 s, and periodic MgO SCF in 6.19 s. Default, audit-enabled, and dedicated-audit compile graphs are warning-free. The full default workspace suite passed in 84.26 s, including all 1,158 `tb` unit tests.


## Phase 5 — finalize package boundaries and governance

- [ ] Recompute the internal dependency graph and split Cargo crates only where module dependencies are already one-directional.
- [ ] Reduce the supported public root surface and mark transitional aliases deprecated or remove them when first-party use reaches zero.
- [ ] Document the final crate/module ownership graph and testing tiers.
- [ ] Establish per-crate lint policy with narrow allowances for source-translated numerical code.
- [ ] Run the full default suite and selected parity/periodic/finite-difference suites.
- [ ] Compare representative small-fixture timing/RSS against the Phase 0 baseline.
- [ ] Commit Phase 5 independently.

Acceptance: dependency rules are mechanically enforced; full default tests pass; selected scientific parity suites pass; no unexplained performance regression is recorded.

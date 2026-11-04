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
- Workspace graph gate: `python3 scripts/check_theory_workspace.py`; the compiler and public API tests enforce type and visibility contracts.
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

Validation record: `gxtb-audit` is now an explicit feature-gated binary backed by the crate-root `tb::audit` observation/replay facade; exchange recovery APIs no longer reside in the production exchange namespace. The unreachable `mesh/lebedev.rs` owner and fourteen additional stale or implicit Rust targets were removed, leaving `solvation/lebedev.rs` as the single Lebedev owner. BLAS, LAPACK, threading, D4, and production HDF5 access are mechanically constrained to their canonical adapters. All fourteen repository-policy tests pass, including parent-aware module/include reachability. The offline archive rebuilt successfully. Focused validation passed 5 orthogonalization, 29 D4, 5 multipole, 6 periodic-block, 28 Lebedev, 22 CPCM, 32 audit component-boundary, 8 paper-exchange, 37 persistence, and 298 recovery tests. At the Phase 4 commit, three recovery derivative probes still failed identically at the committed Phase 3 baseline; they were measured in a detached baseline worktree and recorded without suppressing or weakening them. GFN2 convergence completed in 0.02 s, shared GFN2/g-xTB execution in 0.03 s, and periodic MgO SCF in 6.19 s. Default, audit-enabled, and dedicated-audit compile graphs are warning-free. The full default workspace suite passed in 84.26 s, including all 1,158 `tb` unit tests.


## Phase 5 — finalize package boundaries and governance

- [x] Recompute the internal dependency graph and split Cargo crates only where module dependencies are already one-directional.
- [x] Reduce the supported public root surface and mark transitional aliases deprecated or remove them when first-party use reaches zero.
- [x] Document the final crate/module ownership graph and testing tiers.
- [x] Establish per-crate lint policy with narrow allowances for source-translated numerical code.
- [x] Run the full default suite and selected parity/periodic/finite-difference suites.
- [x] Compare representative small-fixture timing/RSS against the Phase 0 baseline.
- [x] Commit Phase 5 independently.

Acceptance: dependency rules are mechanically enforced; full default tests pass; selected scientific parity suites pass; no unexplained performance regression is recorded.

Validation record: Cargo metadata and executable repository policy pin the exact acyclic production graph: `algebra`, `mctc`, and `hdf5-lite` are leaves; `dftd4 -> {algebra, mctc}`; `tb -> {algebra, dftd4, hdf5-lite, mctc}`; `stda -> {algebra, mctc, tb}`; and `tb-cli -> {mctc, stda, tb}`. No additional crate split was introduced because the remaining module dependencies do not define an independent one-directional package boundary. Calculator implementation modules are private, first-party consumers use `tb::calculation` and `tb::method`, and zero-use `SinglePointResult`, `Calculation`, and broad audit replay aliases were removed. The crate/module ownership graph, supported facade, lint policy, vendor integrity rule, and four testing tiers are documented in `docs/architecture.md`.

The double review found and repaired a repository-vendor defect: the global `**/target/` ignore rule had omitted four checksum-recorded files under `vendor/cc-1.3.0/src/target`. Exact registry copies were restored after SHA-256 verification, `.gitignore` now re-includes nested vendored source `target` directories, and repository policy verifies all 3,361 files named by 73 vendored checksum manifests. It also found stale `hdf5_pure` documentation imports and a default-writer API defect: the canonical `AttrValue` type was always built and required by `FileBuilder`, yet the crate root exported it only with `read`. Documentation now uses `hdf5_lite`, feature-specific examples are guarded, and `AttrValue` is exported from its canonical owner. Default hdf5-lite doctests pass 8 tests with one ignored; all-feature doctests pass 16 with two ignored; and the forced workspace documentation suite passes. Eighteen repository-policy tests, both public API tests, the default all-target graph, the supported all-feature production graph, and default/all-feature actionable Clippy gates pass without warnings. The all-feature production gate intentionally covers libraries, binaries, and examples; localized upstream-only `hdf5-lite` unit cross-checks remain excluded by that package's `test = false` contract and omitted system-HDF5 development dependencies.

Selected scientific validation passed 4 molecular-parity, 2 one-center-parity, 7 periodic-D4, 1 periodic g-xTB workflow, 6 finite-difference AES, and 37 persistence tests. GFN2 convergence and shared GFN2/g-xTB final-state tests each completed in 0.02 s; periodic MgO completed in 6.08 s. The complete default workspace suite passed in 88.33 s, including all 1,158 `tb` unit tests. The offline archive rebuilt to 10,597,970 bytes, and the release `tb` binary built successfully.

Release performance used identical Phase 0 and Phase 5 binaries, the identical 70-atom C10 fixture (SHA-256 `52007262d46e3e3fa3f43f23efd96103837ab00b9efdcf5681ae563300dfd023`), fixed single-thread environment variables, warmups, seven interleaved timing batches of ten invocations, and seven peak-RSS samples. GFN2 median wall time changed from 0.0534205 s to 0.0536307 s (+0.39%) and median RSS from 19.6719 MiB to 19.7344 MiB (+0.32%). g-xTB median wall time changed from 0.1424162 s to 0.1421737 s (-0.17%) and median RSS from 33.8750 MiB to 33.9531 MiB (+0.23%). These sub-percent changes show no unexplained structural performance regression.

## Post-migration double review

The post-migration audit restored repository truth before further work: an incomplete uncommitted SCF boundary experiment was preserved at `refs/rescue/pre-review-incomplete-scf` and `/tmp/ctb-pre-review-scf.patch`, then the committed Phase 4 baseline was restored and revalidated. Phase 5 was subsequently completed in commit `5c862031`.

The same review resolved all three recovery derivative probes left open at Phase 4. The Eq. 155 derivative builders now preserve the released `get_gons` branch for angular momentum zero: s-shell normalized destinations are absent, so their zero-initialized derivatives remain zero. SymPy independently verified the differentiated scalar formula

\[
\frac{d}{dt}\left[\alpha(\Lambda_0+t\,d\Lambda_0)\left(1-k_q(q+t\,dq)\right)\right]_{t=0}
=\alpha\,d\Lambda_0(1-k_q q)-\alpha\Lambda_0k_q\,dq.
\]

The remaining Hadamard-gradient residual came from comparing two different contracts. The released derivative split freezes accepted shell charges and returns explicit plus overlap-handoff destinations. The complete diagnostic additionally differentiates the live Mulliken shell charges through `vsh_exchange * dqsh/dS`. Separate central differences now gate both paths at the original tolerance. The complete `gxtb_exchange_audit` suite passes all 301 tests with zero failures.

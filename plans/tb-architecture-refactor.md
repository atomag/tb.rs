# tb architecture refactor tracklist

Persistent runtime plan: `pl_7d3e00c4dd0557d62578656d`

This refactor preserves the current numerical baseline. Each phase is completed only after focused validation and a regression gate. Existing uncommitted work is retained throughout.

## Phase 0 — correctness and hygiene

Status: completed

- [x] Route compatibility-API electronic temperature into the consumed single-point settings.
- [x] Persist compatibility post-processing scalars and text in the returned result.
- [x] Prevent scalar metadata from overwriting per-atom energies.
- [x] Remove obsolete maintained-method claims for GFN1-xTB and IPEA1-xTB.
- [x] Name retained GFN1 solvation data as a reference family rather than a maintained Hamiltonian.
- [x] Resolve the orphan `crates/tb/src/post_process.rs` source file.
- [x] Remove ordinary `tb` production-library warnings without broad new warning suppressions; test/audit warnings remain assigned to Phase 5.
- [x] Run focused API tests: 4 passed.
- [x] Run `cargo check -p tb --all-targets`.
- [x] Run `cargo check -p tb --all-targets --features api,param-io,post-processing`.
- [x] Run `cargo test -p tb --lib -- --test-threads=8`: 1,156 passed.

## Phase 1 — canonical calculation types and lifecycle boundaries

Status: completed

- [x] Introduce one canonical calculation-options representation (`CalculationOptions`, with `AccuracySettings` retained as a compatibility alias).
- [x] Introduce one canonical calculation-result representation (`CalculationResult`, with `SinglepointResult` retained as a compatibility alias).
- [x] Convert compatibility wrappers at the boundary instead of retaining parallel mutable settings/results.
- [x] Separate user configuration from geometry-prepared state and mutable run-time scratch through `PreparedCalculation`.
- [x] Add conversion and lifecycle tests: prepared reuse, 4 compatibility API tests, and 4 API-solvation parity tests passed.
- [x] Run both all-target compile gates.
- [x] Run the full `tb` library test suite: 1,157 passed.
- [x] Run `cargo fmt --all -- --check`.

## Phase 2 — model contract and method-independent SCF driver

Status: completed

- [x] Introduce a statically dispatched SCF model contract.
- [x] Move method initialization, Fock storage policy, convergence policy, mixer/level-shift policy, and method-specific iteration behavior behind the contract.
- [x] Preserve monomorphized hot loops; one `CoreMethod` dispatch selects zero-sized model markers.
- [x] Direct `is_gxtb` / `is_gfn2` checks in `scf/driver.rs`: zero.
- [x] Five focused GFN2/g-xTB SCF, convergence, TRAH, and shared-execution parity tests passed.
- [x] Default and `api,param-io,post-processing` compile gates passed.
- [x] Full `tb` library tests passed.

## Phase 3 — typed method runtimes

Status: completed

- [x] Replace the mixed `PreparedSinglepointScfState` optional bag with concrete GFN2/g-xTB runtime ownership.
- [x] Remove positional `borrow_parts()` runtime plumbing; zero consumers remain.
- [x] Make active cross-method runtime combinations unrepresentable with `PreparedMethodScfRuntime`.
- [x] Preserve GFN2 shell-cache reuse, g-xTB prepared components, D4 override, dense-Fock override, and restart semantics.
- [x] Six focused runtime/cache/SCF/shared-execution tests passed.
- [x] Default and `api,param-io,post-processing` compile gates passed.
- [x] Full `tb` library tests passed.

## Phase 4 — split workflow and derivative modules

Status: completed

- [x] Split the staged single-point pipeline, SCF execution, runtime preparation, and classical/atomwise energy assembly into ownership-aligned modules.
- [x] Separate method-owned GFN2 shell/multipole and g-xTB TB/AES derivative writers under `singlepoint/derivatives`.
- [x] Move the 5,764-line H0 audit/test module to `xtb/h0/tests.rs`, leaving production H0 kernels in `h0.rs`.
- [x] Keep the top-level single-point entry points and request/result types in the parent module while orchestration executes through a short staged child pipeline.
- [x] Default and `api,param-io,post-processing` compile gates passed.
- [x] Four focused H0/single-point/derivative regressions passed.
- [x] Full `tb` library tests: 1,157 passed, 0 failed.
- [x] `gxtb_properties`: 3 passed; `gxtb_periodic_workflows`: 1 passed.

## Phase 5 — isolate diagnostics, audit, and slow tests

Status: completed

- [x] Keep g-xTB binary recovery/audit implementation behind explicit `gxtb-audit`, recovery, or binary-audit test boundaries.
- [x] Move H0 binary fixture readers/recovery helpers into `#[cfg(test)]` support and keep DIIS/solver recovery helpers test-only.
- [x] Introduce per-calculation `TraceSink` plumbing with a compile-time-erased no-diagnostics path.
- [x] Centralize legacy diagnostic environment access in `diagnostics.rs`; production numerical kernels contain no direct diagnostic `std::env` reads.
- [x] Tier fast/default, parity, periodic, finite-difference, slow, recovery, and binary-audit integration tests and document commands.
- [x] Warning-free `cargo check -p tb --all-targets` and `cargo check -p tb --lib --no-default-features`.
- [x] Full diagnostic-enabled library tests: 1,158 passed, 0 failed.
- [x] Full no-default-features library tests: 1,158 passed, 0 failed.
- [x] Representative parity (3), periodic (1), and finite-difference (6) integration tests passed.

## Phase 6 — public API and CLI boundaries

Status: completed

- [x] Curate the root public API around canonical `calculation`, `method`, property, trace, and error/result types.
- [x] Preserve existing implementation module paths explicitly as compatibility namespaces.
- [x] Split `app/src/main.rs` into `cli`, `commands`, `config`, `input`, and `output` modules; non-test main logic is reduced to the entry point.
- [x] Keep legacy execution-environment interpretation in `app/src/config.rs`.
- [x] `cargo check --workspace --all-targets` passed.
- [x] CLI tests: 39 unit tests + 1 integration test passed; `tb --help` smoke path passed.
- [x] Canonical/legacy public API integration tests: 2 passed.
- [x] Workspace library suites passed: 2,268 passed, 3 ignored, 0 failed across all library crates.

## Final verification

Status: completed

- [x] `cargo fmt --all -- --check`
- [x] `cargo check -p tb --all-targets` — zero warnings.
- [x] `cargo check -p tb --all-targets --features api,param-io,post-processing` — zero warnings.
- [x] `cargo check -p tb --lib --no-default-features` — zero warnings.
- [x] `cargo test -p tb --lib -- --test-threads=8` — 1,158 passed, 0 failed.
- [x] parity/property tier — 3 passed, 0 failed.
- [x] periodic workflow tier — 1 passed, 0 failed.
- [x] `cargo check --workspace --all-targets` — zero warnings.
- [x] `cargo test -p tb-cli -- --test-threads=8` — 39 unit + 1 integration test passed.
- [x] `git diff --check` — clean.

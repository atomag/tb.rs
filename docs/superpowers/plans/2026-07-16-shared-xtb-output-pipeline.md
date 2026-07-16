# Shared GFN2/g-xTB Output Pipeline Implementation Plan

> **For agentic workers:** REQUIRED: Execute directly in the current recovery worktree. Project policy keeps implementation with the root agent; do not delegate implementation.

**Goal:** Build one maintained GFN2/g-xTB execution and artifact pipeline with effective explicit temperature control, annealing, restart/WFN, density, Molden, and total/spin/orbital cube output.

**Architecture:** Resolve method-default versus explicit electronic temperature at the shared xTB execution boundary, return the accepted final wavefunction with the normal single-point result, and pass that state to declarative artifact writers. Keep format-specific serialization in `io`, artifact orchestration in `xtb`, and CLI parsing in `app`.

**Tech Stack:** Rust, ndarray, clap, existing pure-Rust NPZ/restart and cube infrastructure.

---

### Task 1: Electronic-temperature policy

**Files:**
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Modify: `crates/tb/src/xtb/fixture.rs`
- Modify: `app/src/main.rs`

- [x] Add failing unit tests for GFN2/g-xTB method defaults and explicit g-xTB temperature.
- [x] Run the focused tests and confirm explicit g-xTB temperature still resolves to zero.
- [x] Represent method-default versus explicit temperature in `AccuracySettings` and resolve it through `XtbCalculator`.
- [x] Add a failing annealing trace test proving g-xTB bootstrap stages receive elevated temperatures.
- [x] Route stage temperatures as explicit values and verify the final wavefunction returns to the requested target.
- [x] Run focused single-point and CLI temperature tests.

### Task 2: Shared execution and artifact request types

**Files:**
- Create: `crates/tb/src/xtb/execution.rs`
- Create: `crates/tb/src/xtb/artifacts.rs`
- Modify: `crates/tb/src/xtb/mod.rs`
- Modify: `crates/tb/src/lib.rs`

- [x] Add failing tests for supported GFN2/g-xTB execution and rejected GFN1/IPEA1 advanced output.
- [x] Implement `XtbRunOutput` and a shared execution function returning the accepted final wavefunction.
- [x] Add failing artifact-request validation tests for collisions and invalid spin/orbital selections.
- [x] Implement declarative artifact requests and validate all requests before file creation.
- [x] Run the focused execution/artifact tests.

### Task 3: Shared density archive

**Files:**
- Create: `crates/tb/src/io/density.rs`
- Modify: `crates/tb/src/io/mod.rs`
- Modify: `app/src/main.rs`

- [x] Move the desired density archive behavior into a failing library-level test.
- [x] Implement the stream/path density archive writer using the existing NPZ helpers.
- [x] Remove the duplicate CLI-owned scientific serialization while retaining CLI error context.
- [x] Verify full and metadata-only archives round-trip their expected keys and shapes.

### Task 4: Molden writer

**Files:**
- Create: `crates/tb/src/io/molden.rs`
- Modify: `crates/tb/src/io/mod.rs`
- Modify: `crates/tb/src/xtb/artifacts.rs`

- [x] Add a failing restricted-water Molden test against checked-in released format/order evidence.
- [x] Implement atoms, GTO shells, spherical markers, and restricted MO output.
- [x] Add a failing unrestricted open-shell test for alpha/beta spin and occupations.
- [x] Implement unrestricted MO output and explicit internal-to-Molden AO mapping.
- [x] Parse the generated Molden files in tests and verify dimensions, energies, occupations, and coefficients.

### Task 5: Complete cube output

**Files:**
- Modify: `crates/tb/src/io/cube.rs`
- Modify: `crates/tb/src/xtb/artifacts.rs`

- [x] Add failing tests for spin-density and selected-orbital cube evaluation.
- [x] Implement shared weighted-density and orbital evaluators.
- [x] Add a failing periodic-grid test requiring cell-aligned axes.
- [x] Implement finite padded and periodic unit-cell grid constructors in the library.
- [x] Verify total-density integration sanity, spin sign, orbital values, headers, and grid sizes.

### Task 6: CLI migration

**Files:**
- Modify: `app/src/main.rs`

- [x] Add failing clap tests for `--molden`, `--spin-density-cube`, and repeatable `--orbital-cube`.
- [x] Implement alpha/beta plus integer/frontier orbital selector parsing.
- [x] Replace CLI-local output branches with one `XtbArtifactRequest` and shared writer call.
- [x] Add failing unsupported-method and path-collision CLI tests, then implement their errors.
- [x] Run all `tb` CLI unit tests.

### Task 7: Integration and parity verification

**Files:**
- Test: `crates/tb/tests/gxtb_properties.rs`
- Test: `crates/tb/tests/gxtb_heavy_final_products.rs`
- Test: new or existing GFN2 single-point integration tests

- [x] Build the release CLI.
- [x] Run GFN2 and g-xTB end-to-end commands producing every artifact type.
- [x] Parse each artifact and verify final wavefunction dimensions and finite values.
- [x] Verify explicit g-xTB temperature and annealing behavior through fresh integration output.
- [x] Run MnO2, UO2Cl2, Fe3O4, and all-29-f-element final-product tests.
- [x] Run `cargo fmt --all -- --check`, `git diff --check`, and relevant crate/CLI tests.

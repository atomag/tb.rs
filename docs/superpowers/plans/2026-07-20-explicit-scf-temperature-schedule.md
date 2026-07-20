# Explicit SCF Temperature Schedule Implementation Plan

> **For agentic workers:** REQUIRED: Execute this plan directly in the root agent because the repository AGENTS policy forbids implementation delegation. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reuse tb.rs temperature annealing for exact temperature lists and transport a terminal-zero Kelvin schedule through ase.rs and Tako.

**Architecture:** `ScfTemperatureAnneal` remains the single backend schedule object and gains an owned explicit sequence. ASE converts its existing Kelvin schedule setting into that backend object instead of running a second SCF loop. Tako preserves its existing setting shape and transports a valid terminal zero through TypeScript normalization and the WASM adapter.

**Tech Stack:** Rust, Cargo, clap, TypeScript, SolidJS, Bun, serde JSON

---

### Task 1: Add explicit schedules to tb.rs

**Files:**
- Modify: `crates/tb/src/xtb/singlepoint.rs:1623-1870`
- Modify: `crates/tb/src/xtb/singlepoint.rs:11718-11760`
- Modify: `app/src/main.rs:472-478`

- [ ] **Step 1: Write failing schedule tests**

Add tests that construct an explicit `[0.009500434689, 0.000950043469, 0.0]`
schedule, require exact preservation, and reject non-decreasing, negative,
non-final-zero, too-short, and final-target-mismatch schedules.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```bash
cargo +nightly test -p tb --lib explicit_temperature_schedule --locked --offline
```

Expected: compilation failure because the explicit constructor does not exist.

- [ ] **Step 3: Implement the minimal explicit representation**

Add an optional owned explicit sequence to `ScfTemperatureAnneal`, remove its
`Copy` derive, add explicit constructors, validate the complete sequence, and
make `schedule()` return either the exact list or the legacy geometric list.
Update move sites to borrow or clone the non-`Copy` value.

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run the focused test command and confirm all new tests pass.

- [ ] **Step 5: Write failing parser tests**

Add parser coverage for `0.009500434689,0.000950043469,0` and target mismatch.

- [ ] **Step 6: Run parser tests and verify RED**

Run:

```bash
cargo +nightly test -p tb --lib temperature_anneal_parser --locked --offline
```

Expected: the comma-separated form is rejected by the existing parser.

- [ ] **Step 7: Implement comma-list parsing**

Detect comma-separated schedule bodies after the optional fallback prefix,
parse Hartree values, use the default stage-iteration budget, update the help
grammar, and preserve all existing colon syntax.

- [ ] **Step 8: Run all tb.rs annealing tests**

Run:

```bash
cargo +nightly test -p tb --lib temperature_anneal --locked --offline
cargo +nightly test -p tb-cli --locked --offline temperature_anneal
```

- [ ] **Step 9: Format and commit tb.rs**

Run `cargo +nightly fmt --all -- --check`, stage only the implementation files,
and commit to main with `feat: support explicit SCF temperature schedules`.

### Task 2: Delegate ASE schedules to the backend engine

**Files:**
- Modify: `../ase.rs/src/calculator.rs:38-52`
- Modify: `../ase.rs/src/calculator.rs:919-973`
- Modify: `../ase.rs/src/calculator.rs:1372-1400`
- Modify: `../ase.rs/src/calculator.rs:1508-1540`
- Test: `../ase.rs/src/calculator.rs:2255-2299`

- [ ] **Step 1: Write failing ASE tests**

Change the schedule recipe test to use `[3000.0, 300.0, 0.0]`, assert the
Kelvin getter preserves it, and assert `AccuracySettings.temperature_anneal`
contains the equivalent explicit Hartree sequence. Add a single-entry
compatibility test.

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```bash
cargo test --lib temperature_schedule --offline
```

Expected: terminal zero is rejected and no backend anneal is installed.

- [ ] **Step 3: Replace the manual loop with backend configuration**

Allow a terminal zero in multi-stage schedules, convert the list to Hartree,
install `ScfTemperatureAnneal::explicit`, preserve single-entry fixed
temperature behavior, call the ordinary backend singlepoint path, and remove
the duplicate `run_scheduled_singlepoint` implementation.

- [ ] **Step 4: Update non-Copy anneal call sites**

Borrow or clone `ScfTemperatureAnneal` where ASE previously copied it.

- [ ] **Step 5: Run focused and calculator tests**

Run:

```bash
cargo test --lib temperature_schedule --offline
cargo test --lib backend_temperature_anneal --offline
cargo test --lib calculator::tests --offline
```

- [ ] **Step 6: Format and commit ASE**

Run `cargo fmt --all -- --check`, stage only the new calculator hunks, preserve
all pre-existing dirty files, and commit to main with
`feat: route SCF temperature lists through tb`.

### Task 3: Preserve terminal-zero schedules through Tako

**Files:**
- Modify: `../tako/src/calculation/settingsDefaults.ts:619-627`
- Modify: `../tako/src/components/CalculationSetupDialog.tsx:81-86`
- Modify: `../tako/src/components/CalculationSetupDialog.tsx:961-987`
- Modify: `../tako/tests/calculation.input.test.ts:761-828`
- Modify: `../tako/crates/tako_calculation_wasm/src/lib.rs:4773-4804`
- Modify: `../tako/crates/tako_calculation_wasm/tests/api.rs:1622-1682`

- [ ] **Step 1: Write failing TypeScript transport test**

Use `[3000, 300, 0]` in the advanced-settings test and require the final zero
in the normalized WASM payload.

- [ ] **Step 2: Run the named test and verify RED**

Run:

```bash
bun test tests/calculation.input.test.ts --test-name-pattern "serializes advanced calculation controls"
```

Expected: normalization removes the terminal zero.

- [ ] **Step 3: Preserve a valid terminal zero**

Update normalization and dialog parsing to retain zero only as the final entry.
Update the dialog example to `3000, 300, 0` without changing the stored setting
shape.

- [ ] **Step 4: Run the named TypeScript test and verify GREEN**

Run the named test command and confirm it passes.

- [ ] **Step 5: Write failing WASM adapter test**

Change the optimization transport test to `[3000.0, 300.0, 0.0]` and require
the complete sequence in the reported settings.

- [ ] **Step 6: Run the adapter test and verify RED**

Run:

```bash
cargo test --test api optimization_json_reports_optimizer_and_cell_relaxation_settings --offline
```

Expected: the adapter drops zero and reports only positive stages.

- [ ] **Step 7: Preserve zero in the adapter**

Accept finite non-negative values when collecting the schedule. Rely on ASE and
tb.rs for strict order and final-target validation.

- [ ] **Step 8: Run targeted Tako verification**

Run:

```bash
bun test tests/calculation.input.test.ts --test-name-pattern "serializes advanced calculation controls"
cargo test --test api optimization_json_reports_optimizer_and_cell_relaxation_settings --offline
```

- [ ] **Step 9: Format and commit Tako**

Run focused formatting and type checks that do not rewrite unrelated files.
Stage only the new hunks in the already-dirty files and commit to main with
`feat: transport explicit SCF temperature schedules`.

### Task 4: Cross-repository verification

**Files:**
- Verify only

- [ ] **Step 1: Run tb.rs library and CLI checks**

Run all annealing tests, `cargo +nightly fmt --all -- --check`, and a locked
offline release build of `tb-cli`.

- [ ] **Step 2: Run ASE checks**

Run the full default ASE library test suite and `cargo fmt --all -- --check`.

- [ ] **Step 3: Run Tako scoped checks**

Run the targeted TypeScript and WASM tests plus TypeScript type checking. Record
the two known unrelated baseline failures if the full calculation-input file is
also run.

- [ ] **Step 4: Audit commits and dirty state**

Confirm each repository remains on `main`, list the new commit hashes, verify
ctb.rs is clean, and prove that only pre-existing unrelated changes remain in
ase.rs and Tako.

- [ ] **Step 5: Recheck policy constraints**

Confirm the change adds no g-xTB correction term, coefficient fitting, mixer
fallback, TRAH wiring, external LAPACK dependency, or unrelated UI redesign.

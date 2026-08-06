# g-xTB Duplicate Work Removal Implementation Plan

> **For agentic workers:** REQUIRED: Execute directly in the root agent because
> this repository's `AGENTS.md` forbids delegating implementation. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove confirmed duplicate g-xTB runtime work and retained state while
preserving exact molecular and periodic numerical behavior.

**Architecture:** Make phase ownership explicit. Forward preparation retains
only data consumed by SCF or final derivatives, final derivatives stream
density-dependent contractions, and immutable geometry/model data has one
shared owner.

**Tech Stack:** Rust, ndarray, existing pure-Rust algebra kernels, Cargo tests,
macOS `/usr/bin/time -l`, `release-lto`.

---

### Task 1: Remove the ACP derivative tape

**Files:**
- Modify: `crates/tb/src/xtb/acp.rs`
- Modify: `crates/tb/src/xtb/gxtb.rs`
- Test: `crates/tb/src/xtb/acp.rs`
- Test: `crates/tb/src/xtb/gxtb.rs`

- [ ] Change the derivative-capability ownership test to require no prepared ACP
  derivative tape for either capability.
- [ ] Run the focused test and verify that it fails because derivative-ready
  preparation still retains the tape.
- [ ] Route finite production preparation through the forward-only projector
  source and remove the tape structs/builder branch.
- [ ] Run ACP fused derivative equivalence and g-xTB capability tests.
- [ ] Run `cargo test -p tb --lib`.

### Task 2: Reuse one D4 cache through all phases

**Files:**
- Modify: `crates/tb/src/scf/runtime.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Test: `crates/tb/src/xtb/singlepoint.rs`

- [ ] Add a runtime test asserting that g-xTB SCF borrows the single-point D4
  cache rather than installing an independently allocated cache.
- [ ] Run the focused test and verify the duplicate-owner assertion fails.
- [ ] Move the prepared cache into SCF for the call and return it afterward.
- [ ] Remove the independent g-xTB cache construction from SCF runtime setup.
- [ ] Run D4 cache, SCF runtime, and full library tests.

### Task 3: Compact production pre-SCF state

**Files:**
- Modify: `crates/tb/src/xtb/gxtb.rs`
- Modify: `crates/tb/src/scf/runtime.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Test: `crates/tb/src/xtb/gxtb.rs`
- Test: `crates/tb/src/scf/runtime.rs`

- [ ] Add tests for a compact production state containing one combined
  one-electron matrix and no retained H0 integral ledger/component planes.
- [ ] Verify those tests fail on the current component graph.
- [ ] Introduce a compact runtime owner while preserving public diagnostic
  generator/replay outputs.
- [ ] Update SCF and derivative consumers to use the compact fields.
- [ ] Run focused component reconstruction tests and the full library suite.

### Task 4: Remove KFOCK identity copies and final cache lifetime

**Files:**
- Modify: `crates/tb/src/xtb/gxtb_exchange/dense_fock.rs`
- Modify: `crates/tb/src/scf/dense_fock.rs`
- Modify: `crates/tb/src/scf/driver.rs`
- Test: `crates/tb/src/xtb/gxtb_exchange/tests.rs`

- [ ] Add a test that the energy-to-Fock handoff cache carries no full overlap
  or density identity matrices.
- [ ] Verify it fails on the current cache struct.
- [ ] Add a driver-owned generation identity and retain only computed exchange
  outputs plus compact sources.
- [ ] Add a test that convergence clears the unused next-Fock cache.
- [ ] Run exchange, SCF-driver, and full library tests.

### Task 5: Remove derivative matrix materialization

**Files:**
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Modify: `crates/tb/src/xtb/h0.rs` if a composite matrix input is required
- Test: `crates/tb/src/xtb/singlepoint.rs`

- [ ] Add tests that the runtime-fused q-vSZP path accepts lazy restricted
  density and adjusted-X inputs without diagnostic matrix construction.
- [ ] Verify the tests fail on current materialization counters/owners.
- [ ] Move diagnostic materialization into diagnostic-only branches.
- [ ] Introduce a borrowed/composite matrix input for adjusted X if required.
- [ ] Run q-vSZP, H0 derivative, periodic stress, and full library tests.

### Task 6: Share shell-TB model and make Fock-DIIS accumulation in place

**Files:**
- Modify: `crates/tb/src/xtb/gxtb_shell_tb.rs`
- Modify: `crates/tb/src/scf/fock_diis.rs`
- Test: `crates/tb/src/xtb/gxtb_shell_tb.rs`
- Test: `crates/tb/src/scf/fock_diis.rs`

- [ ] Add a test proving shell-TB energy and gradient owners share one immutable
  second-order model.
- [ ] Add a DIIS test that exercises multiple history vectors and pins exact
  mixed-Fock values.
- [ ] Verify the ownership test fails on the cloned model.
- [ ] Replace the model clone with shared immutable ownership and separate
  mutable cache state.
- [ ] Replace allocating DIIS expressions with in-place scaled accumulation.
- [ ] Run focused and full library tests.

### Task 7: Numerical and performance verification

**Files:**
- Create: `.oracle/measurements/gxtb-duplicate-removal-2026-08-06/results.json`

- [ ] Run formatting and `git diff --check`.
- [ ] Run complete `tb` library tests.
- [ ] Build `cargo build --profile release-lto -p tb --bin tb`.
- [ ] Run four-thread molecular energy/gradient parity on eugenol and caffeine.
- [ ] Run RhO2 PBC energy/force/stress before/after parity.
- [ ] Record median end-to-end wall time and maximum RSS.
- [ ] Review the complete diff for equation, parameter, fallback, and ownership
  policy compliance.

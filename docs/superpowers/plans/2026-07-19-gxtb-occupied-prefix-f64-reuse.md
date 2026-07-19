# g-xTB Occupied-Prefix and f64 Product-Reuse Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce and push a clean branch containing occupied-prefix eigenvectors, split-block reconstruction, exact iteration gates, and full-`f64` symmetric reverse-product reuse, with no mixed-precision runtime path.

**Architecture:** Cherry-pick only the occupied-prefix algebra and SCF commits onto `main`. Add transpose reuse directly to the existing full-`f64` KFOCK block-product flow, guarded by roundoff-aware symmetry checks, then validate observables, iterations, and native/WASM performance.

**Tech Stack:** Rust nightly, ndarray, pure-Rust LAPACK translations, `wasm32-wasip1`, Wasmtime, Hyperfine, Cargo tests, and git/GitHub CLI.

---

### Task 1: Carry the occupied-prefix work

**Files:**
- Modify by cherry-pick: `crates/tb/src/scf/driver.rs`
- Modify by cherry-pick: `crates/algebra/src/lapack/dstemr.rs`
- Modify by cherry-pick: `crates/algebra/src/lapack/dsyevd.rs`
- Modify by cherry-pick: `crates/algebra/src/lapack/sygvd.rs`
- Modify by cherry-pick: `crates/tb/tests/gxtb_molecule_charge_parity.rs`

- [ ] Cherry-pick `ac8a30f9`, `63359ace`, and `4754cbc0` in order.
- [ ] Resolve only dependencies caused by removal of the mixed experiment.
- [ ] Run focused DSYEVD/SYGVD and six-case occupied-prefix iteration tests.
- [ ] Commit any necessary cleanup separately.

### Task 2: Add exact full-f64 transpose reuse

**Files:**
- Modify: `crates/tb/src/xtb/gxtb_exchange/source_field.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs`
- Test: `crates/tb/src/xtb/gxtb_exchange/tests.rs`

- [ ] Add a failing test that requires one product for symmetric `P` and `S`, an exact transposed reverse view, and two products for asymmetric inputs.
- [ ] Add a roundoff-aware symmetry predicate and f64 reverse-product helper.
- [ ] Wire the production KFOCK path to reuse the transpose without allocating `S*P`.
- [ ] Run focused exchange tests and six-case iteration gates.
- [ ] Commit the f64-only optimization.

### Task 3: Verify observables and performance

**Files:**
- Write ignored results under: `target/build-bench/occupied-prefix-f64/`

- [ ] Run the full algebra and focused exchange suites.
- [ ] Run six-case energy/charge and exact iteration gates.
- [ ] Run water force/stress and occupied-prefix periodic NaCl stress gates.
- [ ] Build stripped native and WASM binaries from identical source.
- [ ] Benchmark full f64 versus occupied-prefix f64 and measure five-run RSS.
- [ ] Confirm caffeine6 remains at 16 SCF iterations.
- [ ] Run formatting, diff, and worktree checks.

### Task 4: Publish

- [ ] Verify `gh` is installed and authenticated.
- [ ] Confirm the branch diff contains no mixed-precision runtime APIs.
- [ ] Push `agent/gxtb-occupied-prefix-f64-reuse` with upstream tracking.
- [ ] Report the remote branch, commit, tests, and measured result.

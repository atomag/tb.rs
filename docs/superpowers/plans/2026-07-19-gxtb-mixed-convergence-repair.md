# g-xTB Mixed-Convergence Repair Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Preserve baseline g-xTB SCF iteration counts while retaining the fastest accurate WASM mixed-precision and occupied-prefix optimizations, and remove avoidable native KFOCK work without reducing precision.

**Architecture:** Repair selected SYGVD eigenvectors at their algebraic source by making the compact tridiagonal-vector path respect deflated blocks. Keep KFOCK state in `f64`, sweep bounded-depth `f32` partial sums widened into `f64`, and reuse the exact transpose identity for symmetric `f64` products. Gate retained changes on iteration parity, final energy/charge/force/stress parity, and measured native/WASM performance.

**Tech Stack:** Rust nightly portable SIMD, ndarray, pure-Rust LAPACK translations, `wasm32-wasip1`, Wasmtime, Hyperfine, and existing g-xTB integration fixtures.

---

### Task 1: Split-aware selected eigenvectors

**Files:**
- Modify: `crates/algebra/src/lapack/dstemr.rs`
- Test: `crates/algebra/src/lapack/dsyevd.rs`
- Test: `crates/algebra/src/lapack/sygvd.rs`

- [ ] Add a regression matrix whose tridiagonal reduction deflates and whose occupied prefix includes a vector from a later split block.
- [ ] Run the focused test and verify the current selected-vector projector/residual fails.
- [ ] Reconstruct selected vectors within their owning split blocks while preserving global eigenvalue order and compact `n x m` storage.
- [ ] Run focused DSYEVD/SYGVD residual, orthogonality, and projector tests.
- [ ] Run the water occupied-prefix case and require its baseline iteration count and final state.
- [ ] Commit the isolated algebra repair.

### Task 2: SCF iteration-parity regression gate

**Files:**
- Modify: `crates/tb/tests/gxtb_molecule_charge_parity.rs`

- [ ] Add an isolated environment-controlled comparison that records baseline and occupied-prefix iteration counts for all six molecular cases.
- [ ] Run it against the repaired algebra route and require exact iteration parity plus existing final energy/charge gates.
- [ ] Add the corresponding mixed-KFOCK and combined-mode iteration assertions.
- [ ] Run the focused six-case integration tests.
- [ ] Commit the convergence gate.

### Task 3: Mixed accumulation-depth sweep

**Files:**
- Modify experimentally: `crates/algebra/src/blas_backend.rs`
- Test: `crates/algebra/src/blas.rs`
- Write results: `target/build-bench/mixed-convergence/chunk-sweep/`

- [ ] Parameterize the private accumulation depth for controlled 32/64/128 builds while retaining `f32` products and `f64` accumulation between chunks.
- [ ] Add or strengthen a cancellation-sensitive GEMM test against the `f64` reference.
- [ ] Build and test each depth independently.
- [ ] Measure six-case iteration counts and final energy/charge errors for each depth.
- [ ] Benchmark KFOCK and end-to-end native/WASM time for every iteration-stable depth.
- [ ] Retain only the fastest depth that preserves baseline iterations and final `1e-3` gates; restore rejected variants.
- [ ] Commit the retained accumulation policy.

### Task 4: Exact symmetric reverse-product reuse in `f64`

**Files:**
- Modify: `crates/tb/src/xtb/gxtb_exchange/source_field.rs`
- Test: `crates/tb/src/xtb/gxtb_exchange/tests.rs`

- [ ] Add a failing test requiring symmetric full-`f64` operands to compute one product and reuse its transpose, while asymmetric operands still compute both.
- [ ] Remove the precision restriction from the existing roundoff-checked symmetry identity.
- [ ] Run exchange unit tests and six-case iteration/final-result gates.
- [ ] Benchmark native and WASM KFOCK/product counts.
- [ ] Commit the exact work reduction.

### Task 5: Full validation and performance report

**Files:**
- Update: `docs/superpowers/plans/2026-07-18-gxtb-mixed-precision-expansion.md`
- Write results: `target/build-bench/mixed-convergence/final/`

- [ ] Build stripped native and WASM artifacts from the same final source.
- [ ] Run six-case energy/charge and exact iteration-parity gates for baseline, occupied-prefix, mixed KFOCK, and combined modes.
- [ ] Run molecular force and periodic stress gates with final relative error `<=1e-3`.
- [ ] Measure warm native/WASM time and peak RSS with repeated runs.
- [ ] Run focused algebra, SCF, and exchange suites, then formatting and diff checks.
- [ ] Record retained/rejected variants and measured results in the experiment ledger.
- [ ] Commit documentation and deliver the evidence-backed result.

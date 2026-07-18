# g-xTB Mixed-Precision Expansion Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure and implement the widest accuracy-safe mixed-precision path for g-xTB energy, charges, forces, and stress while reducing end-to-end WASM runtime.

**Architecture:** First add measurement and reusable packed-kernel primitives, then test isolated candidate families behind private experiment controls. Keep final state and observables in `f64`, select winners using only final `1e-3` relative gates, and retain only candidates that improve warm WASM runtime without silent fallback.

**Tech Stack:** Rust nightly portable SIMD, ndarray, pure-Rust algebra/LAPACK, `wasm32-wasip1`, Wasmtime guest profiling, Hyperfine, and existing g-xTB parity/derivative fixtures.

---

### Task 1: Baseline and candidate inventory

**Files:**
- Read: `crates/algebra/src/blas_backend.rs`
- Read: `crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs`
- Read: `crates/tb/src/scf/driver.rs`
- Write results: `target/build-bench/mixed-expansion/`

- [ ] Capture full and current mixed SCF, energy, KFOCK, force, and stress timing buckets.
- [ ] Build a symbolful WASM twin and collect guest profiles for both modes.
- [ ] Rank remaining cubic products and non-product matrix passes by inclusive time.
- [ ] Record exact baseline final observables for the validation corpus.

### Task 2: Mixed GEMM phase instrumentation

**Files:**
- Modify: `crates/algebra/src/blas.rs`
- Modify: `crates/algebra/src/blas_backend.rs`
- Test: `crates/algebra/src/blas.rs`

- [ ] Write a failing test for phase counters and caller-provided output reuse.
- [ ] Run `cargo test -p algebra mixed_gemm --lib` and confirm the new test fails.
- [ ] Add opt-in packing/kernel/widening timing and reusable-output APIs.
- [ ] Rerun focused and full algebra tests.
- [ ] Commit the measurement primitive separately.

### Task 3: Remove packing and buffer overhead

**Files:**
- Modify: `crates/algebra/src/blas.rs`
- Modify: `crates/algebra/src/blas_backend.rs`
- Test: `crates/algebra/src/blas.rs`

- [ ] Add failing tests covering padded tails after selective zeroing.
- [ ] Replace redundant full fills with tail-only initialization.
- [ ] Add contiguous-slice fast packing and output writes with the checked view path retained for non-contiguous input.
- [ ] Benchmark and keep each change only if it improves WASM kernel time.
- [ ] Test and commit the winning overhead reductions.

### Task 4: Tile and accumulation sweep

**Files:**
- Modify experimentally: `crates/algebra/src/blas_backend.rs`
- Test: `crates/algebra/src/blas.rs`
- Write results: `target/build-bench/mixed-expansion/kernel-sweep/`

- [ ] Benchmark `8x4`, `8x8`, `12x4`, and `16x4` tiles one variable at a time.
- [ ] Benchmark 32-depth chunking versus full-depth `f32` accumulation.
- [ ] Inspect emitted SIMD instructions and register-spill behavior.
- [ ] Restore rejected variants and commit only the fastest passing kernel.

### Task 5: Reuse packed operands and outputs in KFOCK

**Files:**
- Modify: `crates/algebra/src/blas.rs`
- Modify: `crates/algebra/src/blas_backend.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/source_field.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs`
- Test: `crates/tb/src/xtb/gxtb_exchange/tests.rs`

- [ ] Write failing tests for prepacked operand equivalence and chained mixed output.
- [ ] Add checked packed-f32 operand and reusable-f64 output abstractions.
- [ ] Pack overlap once and density once per finite KFOCK call.
- [ ] Avoid renarrowing a mixed output used by the next product.
- [ ] Measure conversion count, allocations, KFOCK time, and final accuracy.
- [ ] Commit only if the end-to-end result improves.

### Task 6: Conditional KFOCK symmetry and fused writes

**Files:**
- Modify: `crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs`
- Test: `crates/tb/src/xtb/gxtb_exchange/tests.rs`

- [ ] Write a failing test proving symmetric inputs reuse the transposed product while non-symmetric inputs compute independently.
- [ ] Add exact symmetry detection and a timing counter for eliminated products.
- [ ] Add optional product scaling/destination accumulation to remove temporary passes.
- [ ] Run component, molecular, force, and stress gates.
- [ ] Benchmark and commit only passing, faster changes.

### Task 7: Density and charge candidate

**Files:**
- Modify: `crates/tb/src/scf/driver.rs`
- Modify as needed: `crates/tb/src/scf/solver.rs`
- Modify as needed: `crates/tb/src/scf/debug.rs`
- Test: existing SCF density, charge, and g-xTB parity suites

- [ ] Add a private precision control and failing mixed density/charge tests.
- [ ] Route only density reconstruction products through the checked mixed kernel.
- [ ] Route charge products separately so density and charge effects can be isolated.
- [ ] Measure convergence, final gates, and end-to-end time independently and together.
- [ ] Retain and commit only passing, faster candidates.

### Task 8: Force and stress contraction candidate

**Files:**
- Locate from profile, then modify only the dominant dense derivative call sites under `crates/tb/src/xtb/`
- Test: existing g-xTB molecular-gradient and periodic-stress suites

- [ ] Pin baseline force and stress vectors from existing authoritative paths.
- [ ] Add failing unit tests for each selected mixed contraction.
- [ ] Route contractions independently behind private controls with no fallback.
- [ ] Enforce final force/stress relative gates and benchmark derivative runtime.
- [ ] Commit only candidates that pass and reduce end-to-end derivative time.

### Task 9: ACP and one-time pre-SCF candidate

**Files:**
- Modify: `crates/tb/src/xtb/acp.rs`
- Test: existing ACP and g-xTB end-to-end suites

- [ ] Profile ACP products and select only cubic call sites.
- [ ] Write failing mixed-versus-f64 final-observable tests.
- [ ] Route selected products behind a separate control.
- [ ] Measure one-time runtime savings and all final gates.
- [ ] Restore rejected changes; commit winners only.

### Task 10: Eigensolver transform experiment

**Files:**
- Modify only selected routines under `crates/algebra/src/lapack/`
- Modify as needed: `crates/tb/src/scf/solver.rs`
- Test: algebra eigensolver residual/orthogonality suites and g-xTB corpus

- [ ] Profile reduction, solve, and backtransform separately.
- [ ] Select one cubic transform that can retain f64 factorization/eigenvalues.
- [ ] Write a failing test requiring f64 residual and orthogonality gates.
- [ ] Implement mixed transform plus explicit f64 refinement and hard rejection.
- [ ] Benchmark and retain only if it passes every final gate with meaningful runtime gain.

### Task 11: Cumulative winner and verification

**Files:**
- Modify only winning production experiment paths
- Write results: `target/build-bench/mixed-expansion/final/`

- [ ] Combine passing candidates greedily in descending measured benefit.
- [ ] Run the entire energy/charge/force/stress corpus from one native and one stripped WASM artifact.
- [ ] Run at least seven warm Hyperfine repetitions and five RSS repetitions.
- [ ] Run full algebra, exchange, molecular parity, force, and periodic stress tests.
- [ ] Run `cargo fmt --check`, `git diff --check`, and inspect source scope.
- [ ] Report retained/rejected candidates, final accuracy, convergence, time, RSS, size, and default recommendation.


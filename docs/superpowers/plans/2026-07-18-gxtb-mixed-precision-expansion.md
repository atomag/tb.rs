# g-xTB Mixed-Precision Expansion Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure and implement the widest accuracy-safe mixed-precision path for g-xTB energy, charges, forces, and stress while reducing end-to-end WASM runtime.

**Architecture:** First add measurement and reusable packed-kernel primitives, then test isolated candidate families behind private experiment controls. Keep final state and observables in `f64`, select winners using only final `1e-3` relative gates, and retain only candidates that improve warm WASM runtime without silent fallback.

**Tech Stack:** Rust nightly portable SIMD, ndarray, pure-Rust algebra/LAPACK, `wasm32-wasip1`, Wasmtime guest profiling, Hyperfine, and existing g-xTB parity/derivative fixtures.

## Experiment result ledger

Status: implemented and verified on 2026-07-18. The default remains the full
`f64` path. The retained experiments are selected independently with
`TB_GXTB_KFOCK_MIXED_PRECISION=1` and `TB_GXTB_RANGE_I=1`.

### 2026-07-19 convergence-preserving follow-up

The selected-eigenvector prefix now reconstructs vectors inside their owning
deflated tridiagonal blocks. The previously incorrect water cycle-4 occupied
projector is covered by a direct regression. With that repair, the occupied
prefix preserves the six molecular baseline SCF counts exactly: 9, 8, 9, 7,
8, and 8 cycles for water, CO2, NaCl, H2S, SO2, and SF6.

The requested mixed partial-sum sweep gave:

| f32 accumulation depth | Cancellation test | Six-case iteration parity | Decision |
| --- | --- | --- | --- |
| 128 | Fail | SF6 10 versus 8 | Reject |
| 64 | Fail | SF6 10 versus 8 | Reject |
| 32 | Pass | SF6 10 versus 8 | Reject |
| 16 | Pass | Exact 9/8/9/7/8/8 | Retain as the experimental mixed policy |

The exact identity `(P*S)^T = S*P` is now reused for symmetric operands in the
full-`f64` path as well as the mixed path. On the 396-AO caffeine6 case this
reduces native full-`f64` product time to 4.56 ms per KFOCK call. The retained
depth-16 mixed products take 8.14 ms per call on native, so the mixed route is
still a native regression. In WASM, the same product bucket improves from
16.53 to 15.29 ms per call, but the gain is smaller than the occupied-prefix
eigensolver saving.

Stripped caffeine6 timing from the same final source, with 16 SCF iterations in
every mode:

| Runtime/mode | Mean wall time | Peak RSS mean (5 runs) |
| --- | ---: | ---: |
| Native full f64 | 0.932 +/- 0.008 s | 243.47 MiB |
| Native occupied prefix | 0.908 +/- 0.017 s | 212.72 MiB |
| Native mixed depth 16 | 1.065 +/- 0.004 s | not selected |
| Native combined | 1.031 +/- 0.008 s | 218.13 MiB |
| WASM full f64 | 2.248 +/- 0.010 s | 217.49 MiB |
| WASM occupied prefix | 2.070 +/- 0.007 s | 215.05 MiB |
| WASM mixed depth 16 | 2.195 +/- 0.008 s | not selected |
| WASM combined | 2.108 +/- 0.091 s | 214.86 MiB |

A second ten-run WASM comparison confirmed occupied-prefix-only at
2.136 +/- 0.041 s versus combined at 2.199 +/- 0.065 s. Therefore the mixed
route remains explicit and is not a default candidate. The fastest accurate
configuration in this experiment is occupied-prefix full `f64`. The stripped
artifacts are 4,568,864 bytes native and 4,806,542 bytes WASM.

Final combined finite-observable errors versus the full path are below the
`1e-3` gate: maximum six-case energy relative error 3.87e-10, maximum charge
relative L2 error 5.02e-7, water force relative L2 error 1.36e-6, and water raw
stress relative L2 error 8.18e-7. Water force/stress stays at 9 SCF cycles.
The occupied-prefix periodic NaCl gate also passes with final raw-sigma maximum
absolute error 7.99e-9 and public lattice-gradient maximum absolute error
7.49e-10. Mixed KFOCK remains finite-topology-only and rejects periodic use
without fallback.

| Candidate | Result | Decision |
| --- | --- | --- |
| Mixed GEMM 12x4 tile with full-depth `f32` accumulation | Reduced the five-product KFOCK kernel from about 37.7 to 32.2 ms/cycle | Retain |
| Symmetric `P*S` / `S*P` transpose reuse | Removed one of five mixed products and reduced KFOCK to about 27 ms/cycle | Retain |
| Zero-temperature occupied eigenvector prefix | Reduced caffeine6 eigensolve from about 775 to 591 ms while retaining all `f64` eigenvalues | Retain as a separate opt-in |
| Density reconstruction in mixed precision | Density bucket improved by 22.8%, but the combined run added two SCF iterations | Remove |
| ACP weighted overlap contraction | ACP setup improved by about 11%, but total runtime did not improve beyond noise | Remove |
| Caller-owned mixed output and alternate packing | Regressed KFOCK from about 37.7 to 44.8 ms/cycle | Remove |
| 16x4 mixed tile | Regressed KFOCK to about 47.8 ms/cycle from register pressure | Remove |
| `sygvr` occupied solve | Regressed eigensolve from about 779 to 1,353 ms | Remove |
| DSYGST block size 64 | About 779 ms eigensolve versus about 775 ms at block size 32 | Remove |

Final stripped WASM caffeine6 benchmark, 3 warmups and 10 measured runs:

- Full `f64`: 2.443 s +/- 0.060 s.
- Combined retained path: 1.978 s +/- 0.052 s, 1.24x faster.
- Peak RSS mean over five runs: 218.319 MiB to 214.787 MiB.
- Stripped WASM size: 4,797,541 bytes.

Native caffeine6, 3 warmups and 10 measured runs:

- Full `f64`: 956.8 ms +/- 4.1 ms.
- Occupied prefix only: 899.9 ms +/- 5.2 ms, 1.06x faster.
- Mixed KFOCK only: 1.032 s +/- 0.013 s, slower than full `f64`.
- Combined path: 962.1 ms +/- 3.5 ms, effectively neutral/slightly slower.

Final observable gates:

- Maximum six-molecule energy relative error: 3.98e-10.
- Maximum six-molecule charge relative L2 error: 2.91e-5.
- Water force relative L2 error: 3.55e-4.
- Water virial relative L2 error: 1.67e-4.
- Caffeine6 force and virial relative L2 errors: 5.78e-8 and 6.16e-8.
- Periodic NaCl authoritative boundary: gradient max absolute error 2.04e-15 and raw sigma max absolute error 7.99e-9.
- Caffeine6 kept 16 SCF iterations. Water changed from 9 to 13 and SF6 from 8 to 10, although all requested final results passed the 1e-3 relative gate.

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

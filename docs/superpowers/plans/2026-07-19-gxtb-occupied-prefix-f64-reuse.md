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

- [x] Cherry-pick `ac8a30f9`, `63359ace`, and `4754cbc0` in order.
- [x] Resolve only dependencies caused by removal of the mixed experiment.
- [x] Run focused DSYEVD/SYGVD and six-case occupied-prefix iteration tests.
- [x] Commit any necessary cleanup separately.

### Task 2: Add exact full-f64 transpose reuse

**Files:**
- Modify: `crates/tb/src/xtb/gxtb_exchange/source_field.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs`
- Test: `crates/tb/src/xtb/gxtb_exchange/tests.rs`

- [x] Add a failing test that requires one product for symmetric `P` and `S`, an exact transposed reverse view, and two products for asymmetric inputs.
- [x] Add a roundoff-aware symmetry predicate and f64 reverse-product helper.
- [x] Wire the production KFOCK path to reuse the transpose without allocating `S*P`.
- [x] Run focused exchange tests and six-case iteration gates.
- [x] Commit the f64-only optimization.

### Task 3: Verify observables and performance

**Files:**
- Write ignored results under: `target/build-bench/occupied-prefix-f64/`

- [x] Run the full algebra and focused exchange suites.
- [x] Run six-case energy/charge and exact iteration gates.
- [x] Run water force/stress and occupied-prefix periodic NaCl stress gates.
- [x] Build stripped native and WASM binaries from identical source.
- [x] Benchmark full f64 versus occupied-prefix f64 and measure five-run RSS.
- [x] Confirm caffeine6 remains at 16 SCF iterations.
- [x] Run formatting, diff, and worktree checks.

### Task 4: Publish

- [x] Verify `gh` is installed and authenticated.
- [x] Confirm the branch diff contains no mixed-precision runtime APIs.
- [ ] Push `agent/gxtb-occupied-prefix-f64-reuse` with upstream tracking.
- [ ] Report the remote branch, commit, tests, and measured result.

## Results

All figures below use the same stripped `-O3`, fat-LTO, one-codegen-unit source
build. Native is arm64; WASM is `wasm32-wasip1` with SIMD128 and Wasmtime.

| caffeine6 mode | Mean wall time | Peak RSS, five-run mean | SCF iterations |
| --- | ---: | ---: | ---: |
| Native full f64 | 922.8 +/- 2.0 ms | 223.594 MiB | 16 |
| Native occupied prefix | 880.0 +/- 2.7 ms | 216.991 MiB | 16 |
| WASM full f64 | 2.291 +/- 0.066 s | 217.394 MiB | 16 |
| WASM occupied prefix | 2.272 +/- 0.048 s | 214.956 MiB | 16 |

The native occupied-prefix route is 4.6% faster. The WASM result is 0.8%
faster and overlaps run variance. Every instrumented KFOCK call eliminated one
full-f64 product. Fresh builds took 50.00 s native and 50.17 s WASM, with peak
compiler RSS of 1299.3 MiB and 1283.1 MiB respectively. The stripped artifacts
are 4,552,336 bytes native and 4,795,293 bytes WASM.

The six molecular cases preserve exact baseline iteration counts
`9/8/9/7/8/8`. Maximum final relative errors are `1.859147e-16` for energy and
`8.942284e-12` for charges. Water force and stress relative L2 errors are
`1.021389e-12` and `6.902626e-13`, with 9 iterations in both modes.

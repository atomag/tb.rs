# g-xTB KFOCK Mixed-Precision Experiment Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in packed-`f32` SIMD, chunked-`f64`-accumulation backend for the five finite released g-xTB KFOCK AO products and measure its accuracy and real WASM performance.

**Architecture:** Keep all persistent g-xTB and SCF data in `f64`. Add one algebra kernel that converts logical matrix views into reusable contiguous `f32` scratch buffers, performs four-column portable-SIMD products with 32-depth `f32` partial sums, widens partials into `f64`, and returns an `Array2<f64>`. Route only the compact finite KFOCK products through it when an explicit construction-time precision policy selects the experiment; default and diagnostic paths remain full `f64`, and unsupported periodic/missing-live-cache cases return errors instead of falling back.

**Tech Stack:** Rust nightly portable SIMD, ndarray, existing pure-Rust algebra/KFOCK layers, Cargo tests, `wasm32-wasip1`, Wasmtime, Hyperfine, wasm-tools/Binaryen inspection.

---

### Task 1: Mixed algebra product kernel

**Files:**
- Modify: `crates/algebra/src/blas.rs:286-313,393-end`
- Modify: `crates/algebra/src/blas_backend.rs:1-45`

- [ ] **Step 1: Write failing algebra tests**

Add tests that call a not-yet-implemented `mixed_gemm_f32_chunked` through the public BLAS module. Cover 3x5x7, 33-depth, transposed/non-contiguous input views through a view-level API, and dimension mismatch. Compute the `f64` reference with `ndarray::linalg::general_mat_mul`; assert finite output and relative Frobenius error `<= 1e-3`.

- [ ] **Step 2: Run the focused test and confirm RED**

Run:

```bash
cargo test -p algebra mixed_gemm_f32_chunked --lib
```

Expected: compilation fails because the mixed kernel and scratch type do not exist.

- [ ] **Step 3: Implement the public wrapper and reusable scratch**

Add `MixedGemmF32Scratch` and:

```rust
pub fn mixed_gemm_f32_chunked(
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    scratch: &mut MixedGemmF32Scratch,
) -> Result<Array2<Real>>
```

The wrapper delegates to `blas_backend`. The scratch stores reusable `Vec<f32>` buffers for row-major `A` and column-padded row-major `B`.

- [ ] **Step 4: Implement the portable-SIMD backend**

Use `Simd<f32, 4>`, a named depth chunk of 32, and a padded output-column count. For each output row and four-column group, accumulate at most 32 products per `f32` lane, widen each partial lane to scalar `f64`, and add it to the final accumulator. Reject shape mismatch and casts/results that become non-finite. Do not call `sgemm` or the `f64` DGEMM path.

- [ ] **Step 5: Run algebra tests and lint the patch**

Run:

```bash
cargo test -p algebra mixed_gemm_f32_chunked --lib
cargo test -p algebra --lib
cargo fmt --check
git diff --check
```

Expected: all tests pass.

### Task 2: KFOCK precision policy and exact-block integration

**Files:**
- Modify: `crates/tb/src/xtb/gxtb_exchange/source_field.rs:53-190`
- Modify: `crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs:1-30,565-680,1091-1265`
- Test: `crates/tb/src/xtb/gxtb_exchange/tests.rs:105-155,680-770,1410-1590`

- [ ] **Step 1: Write failing KFOCK tests**

Add tests for:

- exact AO-block mixed products versus full `f64`, including disconnected blocks;
- final curated-water production cache and exchange energy relative error `<= 1e-3`;
- exact-zero off-block entries;
- explicit mixed selection rejecting periodic input rather than running another backend.

Use explicit test-only precision selection, not process environment mutation.

- [ ] **Step 2: Run focused tests and confirm RED**

Run:

```bash
cargo test -p tb mixed_precision --lib
```

Expected: compilation fails because the KFOCK policy and mixed product route do not exist.

- [ ] **Step 3: Add the construction-time policy**

Add private enum variants `FullF64` and `MixedF32Chunked`, an environment parser accepting absent/`0` as full precision and `1` as mixed precision, and a policy field on `GxtbKfockDenseFock`. Initialize it through the existing fallible constructors. Invalid values return `Error::InvalidInput`. Add a test-only explicit setter/constructor.

- [ ] **Step 4: Add exact-block mixed product routing**

Keep `GxtbExactAoBlocks::product` unchanged. Add `product_with_precision` that calls the unchanged method for full precision and the new algebra kernel for mixed precision. Preserve the existing contiguous and gathered block/scatter behavior and reuse one scratch workspace through all five products.

- [ ] **Step 5: Route the compact finite products**

In `production_cache_and_scalar_response_with_nspin_and_exact_blocks`, reject mixed mode unless the released finite live-cache topology is present. Route `P*S`, `S*P`, `(S*P)*S`, `S*product_source`, and `source_accumulator*S` through the selected backend. Leave every subsequent operation in `f64`.

Extend `DBG_GXTB_KFOCK_CACHE` with `precision=full_f64|mixed_f32_chunked` and `mixed_products=0|5` so runtime evidence identifies the selected work.

- [ ] **Step 6: Run focused and full exchange tests**

Run:

```bash
cargo test -p tb mixed_precision --lib
cargo test -p tb xtb::gxtb_exchange::tests --lib
```

Expected: mixed tests pass; the existing 32 active exchange tests pass unchanged and the one diagnostic test remains ignored.

### Task 3: End-to-end accuracy experiment

**Files:**
- No production files beyond Tasks 1-2
- Write results only under ignored `target/build-bench/logs/`

- [ ] **Step 1: Build one native experimental artifact**

Build `tb-cli` with release `-O3`, fat LTO, one codegen unit, abort panic, and symbols stripped into `target/build-bench/native-mixed`.

- [ ] **Step 2: Run full and mixed finite g-xTB cases from the same binary**

Run the six molecular charge cases, available charged/open-shell/heavy finite fixtures, and caffeine6 with the environment absent and with `TB_GXTB_KFOCK_MIXED_PRECISION=1`. Record convergence, iterations, total energy, SCF energy, charges, and relative errors.

- [ ] **Step 3: Enforce the parity gate**

Require finite converged results and relative errors `<= 1e-3` for total energy, SCF energy, charge vectors, and component matrices. Report iteration changes exactly. Do not loosen existing full-precision tests.

### Task 4: WASM build, instruction proof, and performance

**Files:**
- No production files beyond Tasks 1-2
- Write artifacts/results under ignored `target/build-bench/`

- [ ] **Step 1: Build the stripped WASI artifact**

Use:

```bash
env CARGO_TARGET_DIR=target/build-bench/wasi-mixed \
  CARGO_PROFILE_RELEASE_OPT_LEVEL=3 \
  CARGO_PROFILE_RELEASE_LTO=fat \
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
  CARGO_PROFILE_RELEASE_PANIC=abort \
  CARGO_PROFILE_RELEASE_STRIP=symbols \
  RUSTFLAGS='-C target-feature=+simd128' \
  cargo build --locked --release -p tb-cli --bin tb --target wasm32-wasip1
```

- [ ] **Step 2: Verify identical selection except for the experimental flag**

Run caffeine6 with full and mixed modes from the same `.wasm`. Confirm timing logs report five mixed products only in mixed mode and preserve output within the parity gate.

- [ ] **Step 3: Prove packed work exists**

Build a symbolful twin if needed. Inspect disassembly/profile data for `f32x4` multiply/add instructions in the mixed kernel. Confirm mixed runtime counters report no KFOCK full-`f64` product calls.

- [ ] **Step 4: Benchmark wall time and RSS**

Use two warmups and at least seven Hyperfine runs for full versus mixed mode. Measure five-run peak RSS distributions with `/usr/bin/time -lp`. Record mean, standard deviation, ranges, speed ratio, KFOCK sub-buckets, and artifact size.

### Task 5: Verification and result handoff

**Files:**
- Modify only if tests reveal defects in the experimental implementation

- [ ] **Step 1: Run fresh verification**

Run:

```bash
cargo test -p algebra --lib
cargo test -p tb xtb::gxtb_exchange::tests --lib
cargo test -p tb --test gxtb_molecule_charge_parity
cargo fmt --check
git diff --check
git status --short
```

- [ ] **Step 2: Audit source scope**

Confirm only the algebra kernel, KFOCK policy/integration, mixed tests, and experiment documentation changed. Preserve the pre-existing SCF/magnetic-moment worktree changes.

- [ ] **Step 3: Report the result**

Report whether the experiment passed accuracy, whether it reduced actual packed work, end-to-end/KFOCK speed changes, RSS and size changes, convergence/iteration effects, unsupported cases, and the recommendation on whether to pursue default enablement. Do not make it default in this task.

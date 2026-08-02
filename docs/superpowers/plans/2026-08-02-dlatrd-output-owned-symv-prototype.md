# DLATRD Output-Owned SYMV Prototype Implementation Plan

> **For agentic workers:** Implement this plan in the primary/root agent. The
> repository policy forbids delegating implementation. Use
> `superpowers:test-driven-development` and preserve the current dirty tree.

**Goal:** Falsify or validate Oracle's panel-parallelism premise on Apple arm64
with the smallest exact production implementation: output-owned parallel
`DSYMV` inside the existing 32-reflector `DLATRD` panel.

**Architecture:** Keep the current one-stage Householder algorithm, block size,
reflector order, scalar corrections, and trailing update. For a symmetric
matrix-vector operation, each worker owns a contiguous interval of output
entries. Every worker walks source rows in the current order, updates only its
owned outputs, and uses the existing `dot_slice` reduction for the diagonal
output it owns. The worker count is selected once per `DLATRD` panel from
`TB_THREADS`; the existing persistent cohort executes each symmetric
matrix-vector phase.

**Tech Stack:** Rust nightly 1.98, `ndarray`, existing algebra cohort,
pure-Rust LAPACK translations, Cargo offline/locked builds.

---

## File structure

- Modify `crates/algebra/src/lapack/dlatrd.rs`
  - Add the output-owned symmetric matrix-vector kernel.
  - Add a forced-worker helper used by one focused bitwise test.
  - Route upper and lower `DLATRD` symmetric matrix-vector phases through the
    helper.
- Retain `.oracle/recent-math-performance-research.md`
  - Oracle's sourced algorithm review and rejection analysis.
- Create `.oracle/dlatrd-output-owned-symv-apple-2026-08-02.md`
  - Record exact binary hashes, component timing, end-to-end timing, RSS, and
    the retain/revert decision.

### Task 1: Establish bitwise output ownership

**Files:**
- Modify: `crates/algebra/src/lapack/dlatrd.rs`

- [x] **Step 1: Write the failing test**

Add one parameterized test,
`output_owned_symv_matches_serial_bitwise`, covering upper and lower storage,
a nonzero submatrix offset, nontrivial `alpha` and `beta`, and four forced
workers. The serial expectation must call the existing
`dsymv_upper_submatrix_view` or `dsymv_lower_submatrix_view`. Compare every
output with `Real::to_bits`.

- [x] **Step 2: Verify RED**

Run:

```sh
CARGO_NET_OFFLINE=true cargo test --locked --offline -p algebra --lib \
  output_owned_symv_matches_serial_bitwise
```

Expected: compilation fails because
`dsymv_submatrix_output_parallel_with_threads` does not exist.

- [x] **Step 3: Implement the minimal forced-worker helper**

Add:

```rust
fn dsymv_submatrix_output_parallel_with_threads(
    upper: bool,
    n: usize,
    alpha: Real,
    a: &Array2<Real>,
    offset: usize,
    x: &[Real],
    beta: Real,
    y: &mut [Real],
    workers: usize,
) -> Result<()>
```

For one worker, call the existing serial helper. For multiple workers, divide
`0..n` into deterministic contiguous output intervals. Use one documented
shared raw output pointer; intervals must be disjoint. Each worker:

1. applies `beta` only to its interval;
2. walks source rows from `0` to `n` in baseline order;
3. applies off-diagonal contributions only to its interval;
4. computes its owned diagonal result with the unchanged `dot_slice`.

Do not split any dot product or combine partial sums.

- [x] **Step 4: Verify GREEN**

Run the focused command from Step 2. Expected: one test passes.

### Task 2: Wire the smallest production experiment

**Files:**
- Modify: `crates/algebra/src/lapack/dlatrd.rs`

- [x] **Step 1: Compute workers once per panel**

At `dlatrd_with_scratch` entry, use the existing `thread_count` policy and
`TB_THREADS`. Choose a work floor that keeps `n=396` serial, permits two workers
near `n=528`, and permits approximately five workers near `n=792`. Do not add a
thread flag, pool, fallback, or runtime selector.

- [x] **Step 2: Route only dominant symmetric operations**

Replace the upper and lower `dsymv_*_submatrix_view` calls with the
output-owned helper. Leave all correction `DGEMV`, dot, AXPY, reflector, and
trailing-update code unchanged.

- [x] **Step 3: Verify focused and algebra correctness**

Run:

```sh
CARGO_NET_OFFLINE=true cargo test --locked --offline -p algebra --lib \
  output_owned_symv_matches_serial_bitwise
CARGO_NET_OFFLINE=true cargo test --locked --offline -p algebra --lib \
  dsytrd_blocked
```

Then run the full algebra library suite if the focused tests pass.

### Task 3: Measure the real implementation

**Files:**
- Create: `.oracle/dlatrd-output-owned-symv-apple-2026-08-02.md`

- [x] **Step 1: Preserve comparable binaries**

Use the previously preserved B3-only binaries as baseline. Build a normal
release candidate and a `tb/runtime-diagnostics` candidate with
`--locked --offline`. Record SHA-256 hashes.

- [x] **Step 2: Measure complete DSYTRD**

Run alternating B3 baseline/candidate caffeine12 diagnostics at
`TB_THREADS=11` with `TB_DEBUG_DSYEVD_TIMING=1`. Compare the median `dsytrd_ms`
over 17 solves and multiple runs.

Reject the DSYMV-first implementation if complete `DSYTRD` improves by less
than 1.10x or if scheduling outliers dominate most pairs. A result below this
gate is insufficient evidence to build the larger panel-persistent barrier
executor.

- [x] **Step 3: Measure end to end**

Run alternating release A/B pairs for caffeine6, caffeine8, and caffeine12 at
`TB_THREADS=1` and `TB_THREADS=11`, capturing `/usr/bin/time -lp`, energy,
iterations, and peak RSS.

Require exact printed energy and iteration parity. Require no serial
regression, no reproducible caffeine6 regression above 0.5%, and a positive
caffeine12 paired median.

### Task 4: Decide cleanly

- [x] **Step 1: Retain only if the component gate passes**

If complete `DSYTRD` reaches at least 1.10x and end-to-end caffeine12 improves,
retain the prototype for the next persistent-panel iteration.

- [x] **Step 2: Revert on failure (not triggered: retention gate passed)**

If the component gate fails, remove only this prototype and its focused test
with `apply_patch`. Preserve B3, Oracle reports, benchmark evidence, and all
pre-existing dirty changes.

- [x] **Step 3: Verify retained code**

For retained code, run:

```sh
CARGO_NET_OFFLINE=true cargo test --locked --offline -p algebra --lib
CARGO_NET_OFFLINE=true cargo test --locked --offline -p dftd4 --lib
CARGO_NET_OFFLINE=true cargo test --locked --offline -p tb --lib
CARGO_NET_OFFLINE=true cargo build --locked --offline --release \
  -p tb-cli --bin tb
git diff --check
```

Do not commit or push unless the user requests it after reviewing the measured
decision.

# Shared SYGVD Execution Workspace Implementation Plan

> **Execution note:** The repository policy requires the primary agent to
> implement directly. Steps use checkbox syntax for tracking.

**Goal:** Remove setup-only generalized-eigensolver storage and share mutable solve scratch across sequential PF-SCF local problems and periodic Reynolds sectors.

**Architecture:** Separate immutable prepared SYGVD congruence data from a mutable execution workspace while retaining the existing owned-workspace API. Explicitly freeze local prepared solvers after overlap preparation, then route their solves through setup-allocated worker workspaces.

**Tech Stack:** Rust, ndarray, the repository's pure-Rust SYGVD/DSYEVD translations, existing BLAS kernels, scoped worker threads.

---

### Task 1: Pin prepared-solver behavior

**Files:**
- Modify: `crates/algebra/src/lapack/sygvd.rs`

- [x] Add a focused test that prepares an overlap, releases setup storage, solves
  through a reusable external workspace, and compares eigenvalues/eigenvectors
  with the ordinary prepared solve.
- [x] Run the exact focused test and confirm it fails because the external
  workspace and release APIs do not yet exist.

### Task 2: Separate SYGVD execution storage

**Files:**
- Modify: `crates/algebra/src/lapack/sygvd.rs`
- Modify: `crates/algebra/src/lapack.rs`

- [x] Move the congruence product matrix, DSYEVD scratch, and eigenvalue scratch
  into `SygvdExecutionWorkspace`.
- [x] Keep an owned workspace inside `SygvdSolver` for existing call sites.
- [x] Add an external-workspace prepared selected-vector solve.
- [x] Add explicit release of the prepared Cholesky factor, diagonal inverse,
  triangular packing scratch, and unused owned execution workspace.
- [x] Run the focused test and all `algebra` SYGVD tests.

### Task 3: Expose the workspace through the tb wrapper

**Files:**
- Modify: `crates/tb/src/lapack/mod.rs`

- [x] Add a small mapped-error wrapper for workspace construction, prepared
  storage release, and external-workspace selected-vector solve.
- [x] Compile the focused `tb` targets.

### Task 4: Share scratch in molecular PF-SCF

**Files:**
- Modify: `crates/tb/src/scf/spatial_projector.rs`

- [x] Extend each worker's monomer/dimer buffers with matching generalized
  eigensolver execution workspaces.
- [x] Release every local solver's setup-only storage after overlap preparation.
- [x] Route local solves through the worker workspace without changing
  partitioning, density construction, or assembly order.
- [x] Run the three spatial projector tests.

### Task 5: Share scratch in periodic Reynolds sectors

**Files:**
- Modify: `crates/tb/src/scf/periodic_translation_blocks.rs`

- [x] Add one execution workspace at sector block size.
- [x] Release each sector solver's setup-only storage after preparation.
- [x] Route sequential sector solves through the shared workspace.
- [x] Run periodic translation block tests.

### Task 6: Validate memory, numerical behavior, and runtime

**Files:**
- No source changes expected.

- [x] Run `cargo fmt --all -- --check`.
- [x] Run `cargo test -p algebra`.
- [x] Run `cargo test -p tb --lib`.
- [x] Build `tb` with `release-lto`, which uses O3, fat LTO, one codegen unit,
  and panic abort.
- [x] Compare caffeine6/8/12 energy and derivative outputs against the retained
  pre-change binary at one and four threads.
- [x] Compare RhO2 PBC energy and derivative outputs against the retained
  pre-change binary.
- [x] Capture live caffeine12 heap allocation counts.
- [x] Run interleaved timing/RSS measurements. Reject or revise if the optimized
  path has a repeatable runtime regression above one percent.
- [x] Run `git diff --check`, inspect the scoped diff, and commit only the
  implementation and its documentation.

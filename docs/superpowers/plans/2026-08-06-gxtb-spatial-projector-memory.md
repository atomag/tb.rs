# g-xTB Spatial Projector Memory Implementation Plan

> **For agentic workers:** REQUIRED: Execute directly in the root agent because
> this repository's `AGENTS.md` forbids delegating implementation. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the proven PF-SCF matrix duplications while preserving its
exact control-variate update and canonical validation.

**Architecture:** Store only the Fock-dependent virtual-complement term per
local problem and borrow the driver's global overlap for diagnostics. Consider
worker-owned scratch only after the exact first tranche is measured.

**Tech Stack:** Rust, ndarray, pure-Rust SYGVD, Cargo tests, macOS
`/usr/bin/time -l`, `release-lto`.

---

### Task 1: Remove the overlap-constant local matrix

**Files:**
- Modify: `crates/tb/src/scf/spatial_projector.rs`
- Test: `crates/tb/src/scf/spatial_projector.rs`

- [x] Write a focused test requiring local state to equal `-2 C_v C_v^T`.
- [x] Run the test and verify it fails on the retained occupied projector.
- [x] Remove `inverse_overlap` and construct only the variable complement.
- [x] Verify the focused test and existing projector tests pass.

### Task 2: Remove the global overlap clone

**Files:**
- Modify: `crates/tb/src/scf/spatial_projector.rs`
- Modify: `crates/tb/src/scf/driver.rs`

- [x] Remove the projector-owned overlap matrix.
- [x] Pass the existing immutable overlap into `advance_density`.
- [x] Run focused SCF and projector tests.

### Task 3: Evaluate worker-owned execution buffers

**Files:**
- Modify if justified: `crates/tb/src/scf/spatial_projector.rs`

- [x] Check whether solve, deterministic assembly, and commit can be fused
      without a density race or full global worker accumulators.
- [x] Implement only independently reusable scratch with no altered summation
      order; otherwise record the constraint and stop this tranche.

Fock and eigenvalue buffers are worker-owned. `current_density` remains
problem-owned because sharing it would require nondeterministic locked assembly,
a full global accumulator per worker, or a more invasive ordered pipeline.

### Task 4: Validate accuracy, time, and RSS

**Files:**
- Record: `/tmp/gxtb-molecular-caffeine-memory-validation-2026-08-06.json`

- [x] Run formatting and `git diff --check`.
- [x] Run the complete `tb` library suite.
- [x] Build `release-lto`.
- [x] Run caffeine6/8/12 at one and four threads against canonical SCF.
- [x] Check energy, gradient, and virial relative errors below `1e-3`.
- [x] Report paired median wall time and peak RSS.
- [x] Re-run a live heap capture to verify the inverse and per-problem Fock
      allocations are gone; verify the global overlap clone in the source
      ownership graph.

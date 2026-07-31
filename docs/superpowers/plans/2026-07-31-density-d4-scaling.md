# Density and D4 Scaling Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking. Repository policy overrides delegation here: the root agent implements directly, with subagents reserved for post-milestone review.

**Goal:** Route dense wavefunction projector products through the existing parallel GEMM backend and eliminate repeated D4S-rev work for equal partner species.

**Architecture:** The wavefunction path changes only its GEMM entry point, preserving the existing product and relying on the algebra backend for serial/parallel selection. D4S-rev computes a compact center-atom by partner-species weight table, then expands it into the existing atom-pair output arrays.

**Tech Stack:** Rust, ndarray, the project-owned algebra GEMM backend, Cargo tests, release CLI benchmarks.

---

### Task 1: Pin the two production routes

**Files:**
- Modify: `crates/tb/src/wavefunction/type.rs`
- Test: `crates/tb/src/wavefunction/tests/mod.rs`
- Modify/Test: `crates/dftd4/src/model/d4srev.rs`

- [ ] Add a test-only counter beside dense projector assembly and a test that
  expects both density and energy-weighted density to use the algebra route.
- [ ] Add a test-only D4 species-evaluation counter and tests that expect one
  evaluation per center/species (or one per single-reference center).
- [ ] Add exact equal-species output checks for weights and both derivatives.
- [ ] Run the focused tests and confirm they fail because the production paths
  have not yet been changed.

### Task 2: Route density/X products through algebra

**Files:**
- Modify: `crates/tb/src/wavefunction/type.rs:546`

- [ ] Replace the direct `general_mat_mul` call with
  `algebra::blas::gemm_into(scratch.view(), coeff_prefix.t(), target.view_mut())`.
- [ ] Treat a dimension error as an internal invariant violation, not as a
  fallback.
- [ ] Run focused wavefunction tests and the algebra GEMM tests.

### Task 3: Deduplicate D4 partner-species weights

**Files:**
- Modify: `crates/dftd4/src/model/d4srev.rs:243`

- [ ] Allocate reusable `nid * mref` scratch arrays outside the center-atom
  loop.
- [ ] Hoist charge scaling per center/reference.
- [ ] Evaluate multi-reference CN weights once per partner species; evaluate a
  single-reference center once.
- [ ] Copy each partner atom's species slice into the existing output layout.
- [ ] Run D4S-rev unit and integration tests, including released-binary
  reference fixtures.

### Task 4: Verify and measure

**Files:**
- No production files beyond Tasks 2-3.

- [ ] Run formatting checks and focused package tests.
- [ ] Run broader workspace checks in proportion to the touched crates.
- [ ] Build a separate optimized release binary.
- [ ] Benchmark caffeine6 and caffeine12 with one warmup plus five measured
  runs at `TB_THREADS=1` and `TB_THREADS=11`.
- [ ] Compare median wall time and median/maximum peak RSS to the exact
  pre-change binary, then inspect the diff to confirm both real production
  routes are active.

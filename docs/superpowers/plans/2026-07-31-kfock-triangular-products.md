# KFOCK Triangular Products Implementation Plan

> **For agentic workers:** REQUIRED: The primary agent implements this plan directly under the repository AGENTS.md ownership policy. Review agents may inspect only after the implementation milestone.

**Goal:** Compute the symmetric KFOCK congruence intermediate with a packed lower-triangle product and retain only end-to-end performance wins.

**Architecture:** Add one algebra lower-product entry point backed by row bands and the existing persistent cohort. Add one KFOCK exact-block wrapper that reconstructs the symmetric matrix. Wire it into the normal finite production cache and prove the invocation with a test-only counter.

**Tech Stack:** Rust, ndarray, matrixmultiply through `general_mat_mul`, existing algebra cohort, Cargo tests, runtime timing diagnostics.

---

### Task 1: Lower-triangle packed GEMM

**Files:**
- Modify: `crates/algebra/src/blas.rs`
- Modify: `crates/algebra/src/blas_backend.rs`
- Create: `crates/algebra/src/blas_backend/gemm_lower_parallel.rs`

- [x] Write a failing lower-product parity test.
- [x] Run it and verify the missing API failure.
- [x] Implement row-band planning and cohort execution.
- [x] Run focused serial and threaded parity tests.

### Task 2: Exact AO-block symmetric product

**Files:**
- Modify: `crates/tb/src/xtb/gxtb_exchange/source_field.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/tests.rs`

- [x] Write failing contiguous and scattered symmetric-product tests.
- [x] Run them and verify the missing method failure.
- [x] Implement block packing, triangular multiplication, mirroring, and scatter.
- [x] Run focused parity tests.

### Task 3: Real production wiring

**Files:**
- Modify: `crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/tests.rs`

- [x] Write a failing test-only production call-count assertion.
- [x] Run it and verify no triangular production invocation exists.
- [x] Route the SCF-symmetric finite `S * P * S` stage through the new path.
- [x] Run production-versus-diagnostic replay parity.

### Task 4: Measurement and retention decision

**Files:**
- Modify only if measured: the same production files above.

- [x] Build a diagnostic release binary in an isolated target directory.
- [x] Measure serial and `TB_THREADS=11` caffeine12_dense timing.
- [x] Compare KFOCK, SCF, process time, energy, and convergence to `b5c891b4`.
- [x] Retain the triangular stage only if it improves the intended metric.
- [x] Evaluate final symmetric rank-2k fusion and reject it because it removes
      no cubic work with the available packed kernel.
- [x] Run full algebra and TB suites.
- [x] Perform independent review after the substantial implementation milestone.

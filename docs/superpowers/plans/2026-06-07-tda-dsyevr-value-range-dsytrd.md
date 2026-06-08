# TDA DSYEVR Value Range and DSYTRD Kernel Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce dense TDA excitation overhead by matching the Fortran value-range eigensolve path and then improving the pure Rust DSYTRD reduction kernels.

**Architecture:** Add a production upper-symmetric value-range eigenpair API in `crates/algebra`, switch dense TDA root selection to `vl=0, vu=20 eV` instead of retrying index windows, then optimize the `DLATRD`/`SYR2K` work inside the translated Rust `DSYTRD`. Keep changes pure Rust and benchmark every kernel change against current correctness tests and caffeine TDA timing.

**Tech Stack:** Rust, ndarray storage already used by the LAPACK translations, translated LAPACK routines under `crates/algebra/src/lapack`, tblite sTDA under `crates/tblite/src/stda/tda.rs`.

---

### Task 1: Production Value-Range Eigenpairs

**Files:**
- Modify: `crates/algebra/src/lapack/dstemr.rs`
- Modify: `crates/algebra/src/lapack/dsyevr.rs`
- Modify: `crates/algebra/src/lapack/partial_eigen.rs`
- Modify: `crates/algebra/src/lapack.rs`
- Modify: `crates/tblite/src/stda/tda.rs`

- [ ] Add a failing production-facing test that selects eigenpairs by value range.
- [ ] Remove test-only gates from `EigenRange::Value` and value filtering.
- [ ] Add `symmetric_eigenpairs_upper_in_value_range`.
- [ ] Switch TDA dense roots to `vl=0`, `vu=SPECTRAL_RANGE_EV / STD2_EV_PER_HARTREE`.
- [ ] Run focused algebra and TDA tests.

### Task 2: DSYTRD Kernel Work

**Files:**
- Modify: `crates/algebra/src/lapack/dsytrd.rs`
- Modify: `crates/algebra/src/lapack/dlatrd.rs`
- Modify: `crates/algebra/src/lapack/ilaenv.rs`

- [ ] Add equivalence tests around panel update helpers before changing kernels.
- [ ] Replace scalar `syr2k_update_from_panel` inner update with contiguous tiled loops.
- [ ] Replace hottest `DLATRD` slice/indexed loops with direct counted slice loops where parity allows.
- [ ] Tune `DSYTRD` block size only after kernel timing shows a win.

### Task 3: Verification

**Files:**
- Read: `target/tda_current_bench_*/summary.json`
- Write benchmark artifacts under `target/`

- [ ] Run focused unit tests for algebra LAPACK and sTDA.
- [ ] Run caffeine dense TDA benchmark before/after.
- [ ] Compare against Fortran `std2` timing and parity gates.

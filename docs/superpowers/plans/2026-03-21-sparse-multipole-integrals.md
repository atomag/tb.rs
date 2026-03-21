# Sparse Multipole Integrals Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace dense dipole/quadrupole integral storage in the prepared SCF geometry cache with a sparse shell-block layout, keep overlap and H0 dense, and report parity, speed, RSS, and stability against the saved CLI baseline.

**Architecture:** Add a shell-block sparse representation to `HamiltonianIntegrals` and populate it directly from the fused H0 traversal. Keep dense overlap for the eigensolver and use a lightweight overlap block index plus sparse multipole blocks in SCF Fock assembly, Mulliken refresh, and wavefunction dipole reporting. Preserve deterministic accumulation order by traversing shell blocks in increasing AO row order for each AO-column shell.

**Tech Stack:** Rust, ndarray, existing tblite SCF/H0 code paths, cargo tests, existing parity/perf Python harness.

---

### Task 1: Add failing parity tests for sparse integral consumption

**Files:**
- Modify: `crates/tblite/src/scf/iterator.rs`
- Modify: `crates/tblite/src/xtb/h0.rs`

- [ ] **Step 1: Write the failing tests**
- [ ] **Step 2: Run targeted cargo tests to verify they fail**
Run: `cargo test -p tblite test_sparse -- --nocapture`
Expected: FAIL due to missing sparse integral APIs or behavior mismatches.
- [ ] **Step 3: Implement the minimal sparse API needed by the tests**
- [ ] **Step 4: Re-run targeted cargo tests to verify they pass**
Run: `cargo test -p tblite test_sparse -- --nocapture`
Expected: PASS

### Task 2: Add sparse shell-block storage and fused-builder population

**Files:**
- Modify: `crates/tblite/src/xtb/h0.rs`
- Modify: `crates/tblite/src/scf/iterator.rs`

- [ ] **Step 1: Extend `HamiltonianIntegrals` with sparse block/index types**
- [ ] **Step 2: Populate sparse overlap index and sparse multipole blocks in the fused H0 builder**
- [ ] **Step 3: Build equivalent sparse metadata for the legacy dense builder path**
- [ ] **Step 4: Run focused H0 parity tests**
Run: `cargo test -p tblite test_fused_geometry_builder_matches_legacy -- --nocapture`
Expected: PASS

### Task 3: Switch prepared SCF consumers to the sparse layout

**Files:**
- Modify: `crates/tblite/src/scf/iterator.rs`
- Modify: `crates/tblite/src/wavefunction/type.rs`
- Modify: `crates/tblite/src/wavefunction/moment.rs`

- [ ] **Step 1: Add sparse Fock-application helpers and route prepared SCF Fock assembly through them**
- [ ] **Step 2: Add sparse Mulliken refresh and wavefunction dipole helpers**
- [ ] **Step 3: Update prepared SCF call sites to use the sparse bundle**
- [ ] **Step 4: Run focused SCF parity tests**
Run: `cargo test -p tblite test_refresh_mulliken_channels test_apply_prepared_density_dependent_potential_kernel_matches_legacy_three_pass test_tio2_first_step_prepared_fock_matches_legacy_builder -- --nocapture`
Expected: PASS

### Task 4: Benchmark and report parity, speed, RSS, and stability

**Files:**
- Modify: `reports/cli_parity_perf_matrix.md`

- [ ] **Step 1: Save the current report as the baseline reference**
- [ ] **Step 2: Run the full CLI parity/perf matrix on all fixtures**
Run: `python3 scripts/run_cli_parity_perf_matrix.py`
Expected: completes successfully and rewrites `reports/cli_parity_perf_matrix.md`
- [ ] **Step 3: Compare updated results against the saved baseline and summarize parity, speed, RSS, and stability**
- [ ] **Step 4: Run the broader verification command before reporting completion**
Run: `cargo test -p tblite && python3 scripts/run_cli_parity_perf_matrix.py`
Expected: both commands succeed

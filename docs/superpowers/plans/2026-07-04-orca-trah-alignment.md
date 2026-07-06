# ORCA TRAH Alignment Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align the current TRAH/KDIIS SCF implementation with the ORCA 6.1 SCF/TRAH behavior for finite-temperature sigma response, AutoTRAH switching, active SCF terms in AO sigma, and convergence guards.

**Architecture:** Keep the existing SCF driver structure, but move AutoTRAH switching ahead of standard Fock accelerators and make `ScfAoSigmaResponse` model the same density-dependent Fock terms as the accepted/rejected SCF trial path. Occupation response is handled inside the AO sigma response loop, where projected response Focks are available.

**Tech Stack:** Rust, ndarray, existing pure-Rust LAPACK translations, cargo tests.

---

### Task 1: Fractional Occupation AO Sigma

**Files:**
- Modify: `crates/tblite/src/scf/orbital_rotation.rs`
- Modify: `crates/tblite/src/scf/driver.rs`
- Test: `crates/tblite/src/scf/orbital_rotation.rs`

- [x] Add a failing regression test proving finite-temperature density response uses `diag(C^T deltaF C)`, not only `diag(F kappa - kappa F)`.
- [x] Implement a projected-response-Fock occupation response helper.
- [x] Iterate density response and response Fock in `ScfAoSigmaResponse::response_focks` for smeared occupations.
- [x] Run the targeted orbital-rotation and sigma tests.

### Task 2: AutoTRAH Same-Macrocycle Switch

**Files:**
- Modify: `crates/tblite/src/scf/driver.rs`
- Test: `crates/tblite/src/scf/driver.rs`

- [x] Add a failing regression test that AutoTRAH suppresses level shift on the triggering macrocycle.
- [x] Build the AutoTRAH monitor problem from the raw current Fock before Fock DIIS and level shift.
- [x] Activate TRAH, reset KDIIS/mixer/Fock-DIIS, and suppress level shift before continuing the macrocycle.
- [x] Run the targeted driver tests.

### Task 3: Active SCF Terms In AO Sigma

**Files:**
- Modify: `crates/tblite/src/scf/driver.rs`
- Test: `crates/tblite/src/scf/driver.rs`

- [x] Add a failing regression test that `ScfAoSigmaResponse` includes dense Fock response terms.
- [x] Thread interactions, stabilizers, dispersion, external field, local caches, and dense Fock into the response builder.
- [x] Keep analytic GFN2 response only when no uncovered active terms are present; otherwise use finite difference for correctness.
- [x] Run the targeted sigma tests.

### Task 4: TRAH Convergence Guard

**Files:**
- Modify: `crates/tblite/src/scf/driver.rs`
- Test: `crates/tblite/src/scf/driver.rs`

- [x] Replace plateau/10x-density tolerance acceptance with strict density-converged requirement.
- [x] Update tests to prove unconverged SCC density cannot pass TRAH convergence.
- [x] Run the targeted convergence tests.

### Task 5: Verification And Review

**Files:**
- Review: `crates/tblite/src/scf/orbital_rotation.rs`
- Review: `crates/tblite/src/scf/driver.rs`
- Review: `crates/tblite/src/scf/types.rs`

- [x] Re-read ORCA SCF/TRAH manual anchors.
- [x] Run all relevant targeted tests.
- [x] Report alignment status and any intentional remaining divergence.

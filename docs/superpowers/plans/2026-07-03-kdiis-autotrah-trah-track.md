# KDIIS AutoTRAH TRAH Implementation Track

> **For agentic workers:** REQUIRED: Use superpowers:test-driven-development while implementing this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an ORCA-like KDIIS and AutoTRAH/TRAH SCF path for pure Rust tblite without external LAPACK dependencies.

**Architecture:** Reuse the existing SCF driver, Fock builders, wavefunction storage, and pure Rust linear algebra. Add orbital-space abstractions for occupied-virtual rotations, share DIIS coefficient solving across all DIIS users, implement KDIIS as diagonalization-free orbital updates, and implement AutoTRAH as a switch into a trust-region augmented-Hessian micro-solver.

**Tech Stack:** Rust, ndarray, existing pure Rust LAPACK translations, existing SCF/Fock/mixer/subspace modules.

---

## Checklist

- [x] Inventory current SCF solver boundaries, existing hard-case fixtures, and reusable subspace/Davidson code.
- [x] Extract a shared DIIS coefficient solver and migrate `PulayMixer`, `FockDiisMixer`, and `KdiisHistory` to it.
- [x] Add occupied-virtual orbital-pair layout for RHF-like and UHF-like spin channels.
- [x] Add MO-basis occupied-virtual orbital-gradient vector from current Fock, coefficients, occupations, and overlap.
- [x] Add diagonal perturbative orbital-rotation preconditioner from orbital-energy gaps with small-gap guards.
- [x] Add orbital rotation application with Taylor and Cayley update modes.
- [x] Add density refresh from rotated coefficients without a full Fock diagonalization.
- [x] Add `ScfSettings` fields for KDIIS, AutoTRAH, and TRAH controls with conservative defaults.
- [x] Wire driver monitor calls so AutoTRAH observes the real orbital-gradient norm each macrocycle.
- [x] Add KDIIS switch/action path that can replace a full diagonalization with a validated orbital update.
- [x] Add Hessian-vector/sigma abstraction for TRAH with AO-basis density-response Fock sigma vectors and diagonal orbital-gap preconditioning.
- [x] Add trust-radius augmented-Hessian Davidson micro-solver with `MaxRed`, `NStart`, `TolFacMicro`, `MinTolMicro`, `tradius`, `AlphaMin`, and `AlphaMax`.
- [x] Add TRAH orbital update and convergence handling with explicit action/no-action decisions in the SCF driver.
- [x] Integrate with existing Fock-DIIS and charge-mixer state without changing default production behavior unless explicitly enabled.
- [x] Validate unit tests, `cargo test -p tblite --lib`, and hard-case Fe3O4 / Na-Co-O PBC runs.
- [x] Review implementation against ORCA manual in at least two passes and document remaining differences.

## ORCA Manual Anchors

- KDIIS should target the orbital gradient and use first-order perturbation theory for diagonalization-free updates.
- AutoTRAH should monitor a log-linear fit of `log10(||g||)` after `AutoTRAHIter` iterations over `AutoTRAHNInter` samples.
- TRAH should use a trust-region augmented-Hessian model solved by Davidson-style microiterations, with gradient scaling adjusted to satisfy the trust-region radius.

## Remaining ORCA Differences

- TRAH sigma now uses AO-basis density-response Fock vectors for active Davidson microiterations. The response provider central-finite-differences the density-dependent AO Fock around the live SCF density, so charge-independent g-xTB potential terms cancel and nonlinear SCC/g-xTB potential terms are locally linearized. The diagonal orbital-gap model remains available as a fallback/operator path and as the default preconditioner.
- AutoTRAH defaults are present numerically but remain opt-in in `ScfSettings` so existing tblite production behavior stays unchanged.
- Dense direct-Fock response terms are not yet part of the AO sigma provider; adding the MFX/OFX dense response needs a borrow-safe response adapter for `DenseFockContribution`.
- Cayley orbital updates, random Davidson starts, `InactiveMOs Canonical`, and `Precond = None/Diag/Full` are implemented. The `Full` preconditioner builds exact selected Hessian blocks from sigma vectors and is covered by a focused coupling test; hard NaCoO2 PBC attempts showed the current AO-sigma cost is too high for a regular convergence regression.
- Fractional occupations are handled through occupation-difference occupied-virtual pairs; ROHF/ROKS-specific parameterization is not implemented.

## Non-Goals For This Track

- No external LAPACK, MKL, OpenBLAS, netlib, or LAPACK FFI.
- No replacement of existing parity-oriented default SCF behavior until hard-case validation proves the new path is stable.
- No ROHF/ROKS support in the first implementation slice.

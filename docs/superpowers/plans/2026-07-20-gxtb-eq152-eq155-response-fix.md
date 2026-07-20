# g-xTB Eq. 152 and Eq. 155 Response Fix Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Correct the source-derived paper g-xTB TDA exchange response, invalidate the superseded benchmark, and rerun the frozen theory, accuracy, and runtime gates without changing parameters.

**Architecture:** Keep the converged released g-xTB wavefunction and the existing research-only paper-response boundary. Derive MFX TDA `A` from unsymmetrized SI Eq. 152, derive OFX oriented `A` and `B` from the literal quadratic SI Eq. 155 energy, and validate `A+B` against the Eq. 155 energy Hessian and Eq. 159 on a symmetric physical direction. Production remains unchanged unless the corrected research route passes the existing accuracy and 2x runtime gates.

**Tech Stack:** Rust, ndarray, the existing pure-Rust symmetric eigensolver, checked-in g-xTB paper/SI, frozen `validation/stda_gxtb_color` data.

---

### Task 1: Pin the MFX Eq. 152 permutation

**Files:**
- Modify: `crates/stda/src/gxtb_kernel.rs`

- [x] Replace the invalid Eq. 153-oriented regression with a dense, unsymmetrized Eq. 152 AO projection test.
- [x] Run the focused test and confirm the current `-1/8` factor fails against Eq. 152.
- [x] Change the factorized MFX `A` contraction to the source-derived `-1/4` factor.
- [x] Add the independently permuted MFX `B` contraction and prove that `A+B` equals twice the restricted symmetric Eq. 153 response.
- [x] Run the focused tests and commit the source-isolated MFX fix.

### Task 2: Derive OFX A/B from Eq. 155

**Files:**
- Modify: `crates/tb/src/xtb/gxtb_exchange/ofx.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/mod.rs`
- Modify: `crates/stda/src/gxtb_kernel.rs`

- [x] Add a non-symmetric Eq. 155 bilinear oracle that distinguishes the literal same-index product from the rejected transposed product.
- [x] Verify that the existing Eq. 159 assembly is already the algebraic derivative of the literal Eq. 155 product before imposing density symmetry; do not introduce a duplicate formula.
- [x] Add a narrowly named source-derived oriented OFX Fock helper over the shared assembly.
- [x] Build OFX `A` from the occupied-to-virtual oriented density and `B` from its transpose, including the restricted closed-shell response factor.
- [x] Prove `A+B` equals the mixed second derivative of Eq. 155 for symmetric orbital-rotation directions and the restricted Eq. 159 response.
- [x] Run focused `tb` and `stda` tests.

### Task 3: Replace superseded evidence

**Files:**
- Modify: `docs/gxtb-tda-theory-audit-2026-07-19.md`
- Modify: `docs/gxtb-exchange-decision-log.md` only where the invalid response result is cited
- Modify: `crates/stda/src/gxtb_kernel.rs` report-only diagnostics

- [x] Mark the old 3.618 eV paper-TDA result invalid because its oriented MFX block used the half-strength symmetric Eq. 153 construction and its OFX block omitted the restricted response factor.
- [x] Remove or rename tests and comments that present the old matrix as a correctness oracle.
- [x] Run the corrected three-case diagnostic benchmark and record the decomposed roots, first-bright errors, and timings.
- [x] Stop the dense paper route after it fails the three-case accuracy and 2x runtime gates; rerun the frozen 20-case/8-spectrum production route as the no-regression guard.
- [x] Record the corrected paper response (`1.707 eV` three-case MAE, `11.0x`-`18.2x` runtime) and the numerically unchanged production color metrics.

### Task 4: Verify, review, merge, and clean up

**Files:**
- Verify all modified files

- [x] Run `cargo fmt --all -- --check`.
- [x] Run focused tests and `cargo test -p stda`.
- [x] Run relevant `tb` exchange tests.
- [x] Run strict and `--no-deps` clippy audits. `-D warnings` remains blocked by pre-existing generated-data, LAPACK, and stda warnings; default clippy reports no new diagnostic in the changed Eq. 152/Eq. 155 code.
- [x] Inspect the complete diff for duplicate response formulas, stale benchmark claims, parameter changes, or production wiring.
- [ ] Commit the verified result, merge it into `main`, and remove the feature worktree and branch.
- [x] Confirm no UI files changed; all anti-slop UI rules are therefore not applicable to this numerical kernel change.

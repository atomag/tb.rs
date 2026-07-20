# g-xTB Eq. 152 and Eq. 155 Response Fix Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Correct the source-derived paper g-xTB TDA exchange response, invalidate the superseded benchmark, and rerun the frozen theory, accuracy, and runtime gates without changing parameters.

**Architecture:** Keep the converged released g-xTB wavefunction and the existing research-only paper-response boundary. Derive MFX TDA `A` from unsymmetrized SI Eq. 152, derive OFX oriented `A` and `B` from the quadratic SI Eq. 155 energy while retaining Eq. 159 only for symmetric physical densities, and validate `A+B` against the Eq. 155 energy Hessian. Production remains unchanged unless the corrected research route passes the existing accuracy and 2x runtime gates.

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

- [ ] Add a failing test showing that applying symmetric Eq. 159 to an oriented density does not match the Eq. 155 exchange-oriented bilinear form.
- [ ] Factor the shared Eq. 159 assembly so symmetric and exchange-oriented dual-density index orderings reuse the same rotational terms.
- [ ] Add a narrowly named source-derived oriented OFX Fock helper.
- [ ] Build OFX `A` from the occupied-to-virtual oriented density and `B` from its transpose, including the restricted closed-shell response factor.
- [ ] Prove `A+B` equals the mixed second derivative of Eq. 155 for symmetric orbital-rotation directions and the restricted Eq. 159 response.
- [ ] Run focused `tb` and `stda` tests and commit the OFX derivation.

### Task 3: Replace superseded evidence

**Files:**
- Modify: `docs/gxtb-tda-theory-audit-2026-07-19.md`
- Modify: `docs/gxtb-exchange-decision-log.md` only where the invalid response result is cited
- Modify: `crates/stda/src/gxtb_kernel.rs` report-only diagnostics

- [ ] Mark the old 3.618 eV paper-TDA result invalid because it used Eq. 153/159 outside their symmetric-density domain and omitted the restricted response factor.
- [ ] Remove or rename tests and comments that present the old matrix as a correctness oracle.
- [ ] Run the corrected three-case diagnostic benchmark and record the decomposed roots, first-bright errors, and timings.
- [ ] If the three-case theory checks remain physical, run the frozen 20-case/8-spectrum gate without parameter changes.
- [ ] Record whether corrected paper response beats 0.380 eV assigned-band MAE, approaches 0.221 eV, preserves color metrics, and stays within 2x current sTDA response time.

### Task 4: Verify, review, merge, and clean up

**Files:**
- Verify all modified files

- [ ] Run `cargo fmt --all -- --check`.
- [ ] Run focused tests and `cargo test -p stda`.
- [ ] Run relevant `tb` exchange tests.
- [ ] Run `cargo clippy -p stda --all-targets -- -D warnings` and the corresponding focused `tb` check if the shared OFX API changed.
- [ ] Inspect the complete diff for duplicate response formulas, stale benchmark claims, parameter changes, or production wiring.
- [ ] Commit the verified result, merge it into `main`, and remove the feature worktree and branch.
- [ ] Confirm no UI files changed; all anti-slop UI rules are therefore not applicable to this numerical kernel change.

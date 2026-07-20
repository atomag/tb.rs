# sTDA Production Integration Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the inaccurate XsTDA/g-xTB experiment and expose the two evidence-supported sTDA paths correctly through ctb.rs, ase.rs, and Tako.

**Architecture:** ctb.rs owns the response implementations and a borrowed accepted-wavefunction adapter. ase.rs selects `StdaXtb` or `StdaGxtb` from the concrete `TbCalculator` method and returns method provenance. Tako keeps one `stda` operation, exposes both tight-binding choices, defaults new sTDA work to GFN2, and transports the selected method without silent normalization.

**Tech Stack:** Rust, tb.rs/stda, ase.rs, Solid/TypeScript, Bun, Rust/WASM, Playwright

---

### Task 1: Remove the rejected XsTDA production experiment

**Files:**
- Modify/delete the files introduced by merge `11079308` relative to its first parent
- Test: `crates/stda/src/lib.rs`, `crates/stda/tests/stda_excitations.rs`, `crates/tb/src/properties.rs`

- [ ] Mechanically reverse only the XsTDA merge payload, preserving the first-parent SCF schedule work.
- [ ] Run `rg -n "XsTda|xstda|wB97MV" crates app docs --glob '!ref/**'` and classify every survivor.
- [ ] Run `cargo test -p stda --lib` and the focused molecular integration tests; confirm no public XsTDA route remains.
- [ ] Commit the cleanup separately.

### Task 2: Add a borrowed accepted-wavefunction adapter

**Files:**
- Modify: `crates/stda/src/gxtb.rs`
- Modify: `crates/stda/src/lib.rs`
- Test: `crates/stda/tests/stda_excitations.rs`

- [ ] Write a failing test that computes the same g-xTB spectrum through `SinglePointResult` and borrowed-wavefunction adapters, asserts spectrum equality, and asserts the source wavefunction is unchanged.
- [ ] Run the exact test and record the missing-API failure.
- [ ] Refactor the private importer to borrow `Wavefunction`; keep convergence validation at each public boundary.
- [ ] Implement `compute_gxtb_spectrum_from_converged_wavefunction` without cloning or rerunning SCF.
- [ ] Run the focused test, `cargo fmt --check`, and affected stda tests.
- [ ] Commit the adapter.

### Task 3: Make ase.rs method-aware

**Files:**
- Modify: `/Users/boyu/code/ase.rs/src/calculator.rs`
- Modify: `/Users/boyu/code/ase.rs/src/api.rs`
- Modify: `/Users/boyu/code/ase.rs/src/vibrations.rs`
- Modify: `/Users/boyu/code/ase.rs/tests/gxtb_calculator.rs`
- Test: add focused API coverage in the existing test modules

- [ ] Change the existing GFN2-only capability test to require sTDA for both GFN2 and g-xTB.
- [ ] Add a failing g-xTB API test asserting `stdaGxtb`, finite sorted roots, one ground-state evaluation, and unchanged accepted wavefunction data.
- [ ] Make `TbCalculator::get_stda_excitations` select and validate the method from `self.method`.
- [ ] Derive the script-facing method label from `ExcitationSpectrum.method`.
- [ ] Remove only the now-deleted XsTDA serialization arm from the user's existing `vibrations.rs` edits.
- [ ] Run `cargo fmt --check` and focused tests before a full default-feature test pass.
- [ ] Commit only scoped hunks, leaving unrelated dirty work untouched.

### Task 4: Refresh Tako's script and WASM contract

**Files:**
- Modify: `/Users/boyu/code/tako/crates/tako_calculation_wasm/src/lib.rs`
- Modify: `/Users/boyu/code/tako/crates/tako_calculation_wasm/tests/api.rs`
- Modify: `/Users/boyu/code/tako/src/calculation/aseScriptApi.ts`
- Modify: `/Users/boyu/code/tako/src/store.ts`
- Modify: `/Users/boyu/code/tako/src/script/apiDocs/structuresCalculators.ts`
- Modify: `/Users/boyu/code/tako/src/script/takoScriptDocs.ts`
- Modify relevant focused tests under `/Users/boyu/code/tako/tests`

- [ ] Write failing capability, type, normalization, GFN2 result, and g-xTB result tests.
- [ ] Let g-xTB advertise `stda`; remove the GFN2-only normalization branch.
- [ ] Keep new sTDA work accuracy-first by selecting GFN2 only when no prior/explicit sTDA method exists, without rewriting explicit g-xTB input.
- [ ] Dispatch WASM through the selected `TbCalculator`, propagate `result.method`, and return truthful engine/level metadata.
- [ ] Update hand-authored script/API docs and generated-source assertions without adding an XsTDA route.
- [ ] Run focused Bun tests and Rust WASM tests.

### Task 5: Refresh and verify the Tako UI

**Files:**
- Modify: `/Users/boyu/code/tako/src/components/CalculationSetupDialog.tsx`
- Modify: `/Users/boyu/code/tako/e2e/workspace-editor.spec.js`
- Modify only directly generated docs/artifacts required by the repository scripts

- [ ] Update the focused setup test to require GFN2 and g-xTB options, a GFN2 new-work default, and truthful result method.
- [ ] Add concise, readable accuracy/speed guidance to the existing sTDA section.
- [ ] Build/typecheck and run the focused Playwright test.
- [ ] Start the app and use the in-app browser to click both method choices and inspect the setup/result UI at desktop and narrow widths.
- [ ] Re-read the anti-slop law point by point; fix clipping, contrast, spacing, alignment, dead controls, and misleading labels.

### Task 6: Final verification, review, merge, and cleanup

**Files:**
- All scoped changes above

- [ ] Run ctb.rs affected tests plus the frozen benchmark and compare against the pre-change baseline.
- [ ] Run ase.rs focused and full feasible tests.
- [ ] Run Tako Rust, TypeScript, build, and focused browser tests.
- [ ] Inspect diffs for duplicate routing, hard-coded method labels, fallbacks, fitted terms, unrelated dirty hunks, and generated-file noise.
- [ ] Request one independent post-implementation code review if useful; implementation remains with the root agent.
- [ ] Merge the ctb.rs branch to main, then remove `.worktrees/stda-production-integration` and its branch.
- [ ] Report benchmark evidence, exact tests, known limitations, and untouched pre-existing failures.

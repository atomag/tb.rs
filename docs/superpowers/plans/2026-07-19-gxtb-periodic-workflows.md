# g-xTB Periodic Workflow Repair Implementation Plan

> **For agentic workers:** Execute this plan directly with the `executing-plans` workflow. Keep each production change behind a failing regression and run the listed focused verification after every task.

**Goal:** Make periodic g-xTB coordinates, electronic state, and native optimization geometry-consistent so translated atoms, displaced structures, MD frames, vibrations, and optimization endpoints remain physically reproducible.

**Architecture:** Canonicalize periodic coordinates exactly like checked-in tblite before constructing or evaluating g-xTB. Treat the geometry-dependent q-vSZP basis as geometry-owned and rebuild it after geometry changes. Preserve the complete compatible restart state exactly as checked-in tblite `check_wavefunction` does and as the released ARM restart boundary confirms. Extend the native optimizer with a calculator-factory route so every periodic g-xTB objective evaluation owns the basis prepared for that trial geometry while starting from the last accepted restart state.

**Source authority:** `ref/tblite/src/tblite/cutoff.f90` (`wrap_to_central_cell`, `shift_back_abc`), `ref/tblite/src/tblite/api/structure.f90` (canonicalization after structure creation and geometry update), and `ref/tblite/src/tblite/api/calculator.f90::check_wavefunction` (retain a dimension-compatible wavefunction across geometry updates). The state-transport regression pins both restart and `--norestart` boundaries from released ARM binary `xtb` 6.7.1 (`30c6303`, built 2026-05-14); no correction formula is inferred from their difference.

---

## Task 1: Source-backed coordinate canonicalization

**Files:**
- Modify: `crates/mctc/src/io/structure.rs`
- Modify: `crates/tb/src/xtb/calculator.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Test: `crates/mctc/src/io/structure.rs`
- Test: `crates/tb/tests/gxtb_periodic_workflows.rs`

1. Add failing unit tests for tblite's epsilon-sensitive fractional wrapping and for periodic g-xTB energy/gradient invariance under an integer lattice translation.
2. Run the focused tests and record the expected failure.
3. Implement a non-mutating `Structure::central_cell_canonicalized` helper matching the Fortran branch conditions exactly, with source paths beside the implementation.
4. Canonicalize g-xTB calculator construction and public singlepoint inputs without modifying caller-owned coordinates.
5. Re-run focused tests and formatting.

## Task 2: Geometry-state transport

**Files:**
- Modify: `../ase.rs/src/calculator.rs`
- Test: `../ase.rs/tests/gxtb_calculator.rs`

1. Add a periodic MgO regression that distinguishes the named released-binary restart and `--norestart` energies at the same frame.
2. Confirm the existing ASE stateful path matches the binary restart boundary and document the checked-in `check_wavefunction` source contract beside the transport.
3. Rebuild the geometry-owned g-xTB calculator while retaining a compatible complete restart state. Retain same-geometry caching and fail explicitly for layouts that cannot be transported.
4. Re-run the focused test plus existing water optimization, vibration, and MD regressions.

## Task 3: Native periodic optimizer

**Files:**
- Modify: `crates/tb/src/disp/type.rs`
- Modify: `crates/tb/src/disp/d4.rs`
- Modify: `crates/tb/src/disp/none.rs`
- Modify: `crates/tb/src/xtb/calculator.rs`
- Modify: `crates/tb/src/xtb/optimization.rs`
- Modify: `crates/tb/src/xtb/mod.rs`
- Test: `../ase.rs/tests/gxtb_calculator.rs`

1. Add a failing periodic g-xTB optimizer regression requiring the reported endpoint energy/forces to equal a restart replay from the same initial state.
2. Add a backend optimizer entry point driven by a geometry-to-calculator factory; each evaluation gets a fresh calculator, basis, and runtime plus the last accepted compatible restart state.
3. Add a g-xTB calculator rebuild method that preserves supported settings and dispersion configuration, and route the existing `xtb_optimize` entry point through the factory for g-xTB. The existing ASE `TbOptimizer` call then inherits the corrected route; keep the native reuse path for fixed-basis GFN2.
4. Assert restart-replay endpoint parity for both fixed-cell and cell-relaxing runs.
5. Run focused optimizer and periodic workflow tests.

## Task 4: Verification and integration

1. Run `cargo fmt --all -- --check` in both repositories.
2. Run focused mctc/tb/ASE regression suites, then the relevant workspace tests in proportion to runtime.
3. Inspect both diffs for source annotations, accidental fallback routes, debug output, and unrelated edits.
4. Commit isolated worktree changes, integrate them into the shared checkouts without touching the existing ASE QC changes, and rerun the focused tests from the shared workspace.

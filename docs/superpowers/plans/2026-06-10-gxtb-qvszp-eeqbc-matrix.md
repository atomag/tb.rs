# g-xTB q-vSZP/EEQBC Matrix Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Lower normalized q-vSZP shells into the existing `BasisSet` and add the first safe EEQBC2025 matrix/vector assembly layer.

**Architecture:** q-vSZP lowering uses `ref/qvSZP` tables and existing `Cgto`/`BasisSet` infrastructure, with one atom-specific basis type per atom because q-vSZP coefficients depend on atom-local qeff. EEQBC assembly follows the EEQBC paper/SI constrained linear-system equations and Rizin call structure, without pretending the full binary parameterization is complete.

**Tech Stack:** Rust, ndarray, nalgebra/mctc structures, local q-vSZP/EEQBC papers under `papers/`, Rizin C slices under `tmp/decomp/revng/prescf/rizin`.

---

### Task 1: q-vSZP BasisSet Lowering

**Files:**
- Modify: `crates/tblite/src/basis/type.rs`
- Modify: `crates/tblite/src/xtb/qvszp.rs`
- Test: `crates/tblite/tests/gxtb_qvszp.rs`

- [x] Write a failing test that builds a water q-vSZP `BasisSet` from real `basisq_gxtb` data and per-atom qeff values.
- [x] Run `cargo test -p tblite --test gxtb_qvszp` and verify the missing API failure.
- [x] Add `BasisSet::from_atom_cgtos` for atom-specific CGTO shells.
- [x] Add `QvszpBasisTable::gxtb_basis_set`.
- [x] Rerun `cargo test -p tblite --test gxtb_qvszp`.

### Task 2: EEQBC Matrix/Vector Assembly

**Files:**
- Modify: `crates/tblite/src/multicharge/eeqbc2025.rs`
- Test: `crates/tblite/tests/eeqbc2025_boundary.rs`

- [x] Write failing tests for paper-backed constrained matrix assembly: symmetric Coulomb-like `A`, bond-capacity-like `C`, and `xvec` RHS with total charge conservation.
- [x] Run `cargo test -p tblite --test eeqbc2025_boundary` and verify the missing API failure.
- [x] Add explicit parameter structs for electronegativity, hardness, Gaussian width, vdW scale, and bond-capacity decay.
- [x] Fill `cache.amat`, `cache.cmat`, and `cache.xvec` in `assemble` from positions/translations/CN/local charges.
- [x] Rerun `cargo test -p tblite --test eeqbc2025_boundary`.

### Task 3: Verification and Tracker

**Files:**
- Modify: `docs/gxtb-implementation-tracker.md`

- [x] Update status with q-vSZP lowering and EEQBC assembly scope.
- [x] Run Python decompile-tool tests.
- [x] Run q-vSZP and EEQBC Rust tests.
- [x] Run `cargo fmt --check`.

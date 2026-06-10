# g-xTB EEQBC PBC, H0 Shape, and ACP Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add multicharge-compatible periodic EEQBC2025 charge solving, wire a g-xTB H0 construction shape into the existing Hamiltonian infrastructure, and implement ACP only from paper/decompile-backed formulas and parameters.

**Architecture:** Keep finite EEQBC unchanged and add periodic assembly as a second path using the same parameter table, CN logic, cache, and LAPACK-translated Rust solver. Translate the `ref/multicharge` lattice-point, Wigner-Seitz, `get_cmat_3d`, `get_amat_3d`, and periodic `get_xvec` routines into safe Rust helpers inside `eeqbc2025.rs`. H0 g-xTB shape is structural plumbing over caller-supplied tables until real g-xTB H0 parameter tables are extracted; ACP is gated on available source/decompile/paper data.

**Tech Stack:** Rust, ndarray, existing `mctc`/`tblite` data structures, pure Rust LAPACK wrappers, `ref/multicharge` as parity reference, local paper text extraction through LiteParse or PDF text tools.

---

### Task 1: Periodic EEQBC Test Contract

**Files:**
- Create: `crates/tblite/tests/eeqbc2025_pbc.rs`
- Modify: `docs/gxtb-implementation-tracker.md`

- [x] **Step 1: Write a failing public API test**

Add a test that constructs a small periodic structure, calls `Eeqbc2025Model::solve_charges_periodic`, and compares charges plus total charge to a cached `ref/multicharge` result.

- [x] **Step 2: Run the focused test and verify it fails**

Run: `cargo test -p tblite --test eeqbc2025_pbc`

Expected: failure because `solve_charges_periodic` does not exist yet, or because no periodic assembly exists.

### Task 2: Multicharge PBC Geometry Helpers

**Files:**
- Modify: `crates/tblite/src/multicharge/eeqbc2025.rs`
- Test: `crates/tblite/tests/eeqbc2025_pbc.rs`

- [x] **Step 1: Add tests for lattice-point and Wigner-Seitz behavior**

Check cubic-cell translation counts and nearest-image selection, including all equidistant boundary images.

- [x] **Step 2: Implement helpers**

Translate `ref/mctc-lib/src/mctc/cutoff.f90` and `ref/multicharge/src/multicharge/wignerseitz.f90` into safe Rust helpers with column-major lattice-vector semantics matching `mctc::io::Lattice`.

- [x] **Step 3: Run tests**

Run: `cargo test -p tblite --test eeqbc2025_pbc`

Expected: helper tests pass; charge API test still fails until assembly is implemented.

### Task 3: Periodic EEQBC Matrix Assembly

**Files:**
- Modify: `crates/tblite/src/multicharge/eeqbc2025.rs`
- Test: `crates/tblite/tests/eeqbc2025_pbc.rs`

- [x] **Step 1: Implement periodic `cmat`, `amat`, and `xvec`**

Mirror `get_cmat_3d`, `get_amat_3d`, and the periodic correction in `get_xvec` from `ref/multicharge/src/multicharge/model/eeqbc.f90`.

- [x] **Step 2: Add `solve_charges_periodic`**

Generate CN translations from lattice and cutoff, solve the constrained system, and keep cache fields consistent with the finite path.

- [x] **Step 3: Verify parity**

Run: `cargo test -p tblite --test eeqbc2025_pbc`

Expected: charges match cached multicharge reference within a tight numeric tolerance.

### Task 4: H0 g-xTB Shape

**Files:**
- Modify: `crates/tblite/src/xtb/h0.rs`
- Test: existing H0 unit tests in `crates/tblite/src/xtb/h0.rs`

- [x] **Step 1: Write a failing constructor-shape test**

Test that a g-xTB H0 constructor accepts explicit parameter tables and preserves shell-value indexing expected by g-xTB/q-vSZP basis data.

- [x] **Step 2: Add `CoreMethod::Gxtb` and table constructor**

Expose only structural plumbing, not synthetic default data.

- [x] **Step 3: Run focused H0 tests**

Run: `cargo test -p tblite xtb::h0`

Expected: new shape test and existing H0 tests pass.

### Task 5: ACP Investigation and Implementation

**Files:**
- Modify or create under `crates/tblite/src/xtb/` only after formulas and parameters are identified.
- Modify: `docs/gxtb-implementation-tracker.md`

- [x] **Step 1: Extract/search g-xTB paper and SI text**

Use `lit` or local PDF extraction and search for ACP formulas and parameter names. Cross-check decompile strings/symbols in `tmp/decomp/gxtb_x64` and `ref/xtb-gxtb`.

- [x] **Step 2: Write failing tests from paper/decompile-backed constants**

If ACP data is present, write tests for energy/potential shape and at least one numeric fixture. If not present, document the exact missing source.

- [x] **Step 3: Implement ACP**

Add safe Rust code using existing array infrastructure and wire only the validated part into g-xTB.

### Task 6: Verification and Tracker

**Files:**
- Modify: `docs/gxtb-implementation-tracker.md`

- [x] **Step 1: Run focused tests**

Run EEQBC PBC, EEQBC boundary, q-vSZP, g-xTB, H0 focused tests, and formatting checks.

- [x] **Step 2: Update tracker**

Record implemented coverage, reference source, parity fixture provenance, and remaining missing items.

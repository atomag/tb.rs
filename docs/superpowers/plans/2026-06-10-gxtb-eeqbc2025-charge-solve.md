# g-xTB EEQBC2025 Charge Solve Implementation Plan

> **For agentic workers:** REQUIRED: use test-first implementation. Keep raw generated/decompiled artifacts out of production Rust; production code must trace to `ref/multicharge`, papers under `papers/`, or recovered g-xTB binary semantics.

**Goal:** Replace the synthetic EEQBC boundary with the real finite-system EEQBC2025 pre-SCF charge path from `ref/multicharge`, then expose those charges for q-vSZP lowering and g-xTB repulsion parity.

**Architecture:** EEQBC2025 owns atom numbers, computes mctc-style erf CN and electronegativity-weighted local charge (`qloc`), assembles the full `(natoms + 1)` capacitance/RHS/Coulomb system, solves it with the existing pure-Rust linear solver wrapper, and stores charges in the g-xTB cache. q-vSZP and repulsion consume the solved charges; H0/ACP are the next modules after this state is real.

**Reference Sources:**
- `ref/multicharge/src/multicharge/param.f90`
- `ref/multicharge/src/multicharge/param/eeqbc2025.f90`
- `ref/multicharge/src/multicharge/model/eeqbc.f90`
- `ref/multicharge/src/multicharge/model/type.F90`
- `papers/eeqbc-paper.txt`
- `papers/qvszp-paper.txt`

---

### Task 1: Tests for Real EEQBC2025 Shape and Parameters

**Files:**
- Modify: `crates/tblite/tests/eeqbc2025_boundary.rs`

- [x] Add tests that default EEQBC2025 parameters match selected `ref/multicharge` H/O values and global constants.
- [x] Add tests that cache work arrays and assembled `cmat`/`amat` are full `(N + 1) x (N + 1)` with the multicharge constraint slots.
- [x] Add tests for mctc-style erf CN and electronegativity-weighted `qloc`.
- [x] Add tests that the constrained charge solve conserves total charge.
- [x] Run `cargo test -p tblite --test eeqbc2025_boundary` and confirm the tests fail before production edits.

### Task 2: Parameter Extraction and Safe Rust Table

**Files:**
- Add: `crates/tblite/src/multicharge/eeqbc2025_param.rs`
- Modify: `crates/tblite/src/multicharge/eeqbc2025.rs`

- [x] Generate or port the full H-Lr EEQBC2025 arrays from `ref/multicharge`.
- [x] Include EEQBC2025 global constants: `kcnrad = 0.14`, `kbc = 0.60`, `cutoff = 25.0`, `cn_exp = 2.0`, `norm_exp = 0.75`.
- [x] Replace single-element vdW radius parameters with the mctc pair radius access required by `get_cmat_0d`.
- [x] Validate parameters at model construction and assembly time.

### Task 3: qloc, g-xTB CN, Assembly, and Solve

**Files:**
- Modify: `crates/tblite/src/multicharge/eeqbc2025.rs`
- Modify as needed: `crates/mctc/src/data/vdw_full.rs`

- [x] Implement finite mctc erf CN using EEQBC covalent radii.
- [x] Implement electronegativity-weighted `qloc`, including total charge per atom.
- [x] Correct effective radius to `rad * (1 - kcnrad * CN / avg_cn^norm_exp)`.
- [x] Assemble full `(N + 1)` `cmat`, `amat`, and `xvec = cmat * xtmp`.
- [x] Add `solve_charges` using the existing pure-Rust `tblite::lapack::solve_linear` wrapper.
- [x] Rerun EEQBC tests and format checks.

### Task 4: Feed g-xTB q-vSZP and Repulsion

**Files:**
- Modify: `crates/tblite/src/xtb/gxtb.rs`
- Modify: `crates/tblite/tests/gxtb_qvszp.rs`
- Modify: `crates/tblite/tests/gxtb_reference_fixtures.rs`

- [x] Store solved EEQBC charges in `GxtbModelCache`.
- [x] Feed charges into q-vSZP basis lowering and the existing g-xTB repulsion wrapper.
- [x] Add fixture/parity coverage against g-xTB binary exports or open-source references under `ref/`.

### Task 5: Next Modules

**Files:**
- Modify later: `crates/tblite/src/xtb/h0.rs` or existing H0 module
- Add later: ACP module

- [ ] Extend `xtb::h0` so g-xTB can express its H0 shape without GFN2 assumptions.
- [ ] Implement ACP one-electron contribution.
- [ ] Leave D4S-rev for a later slice.

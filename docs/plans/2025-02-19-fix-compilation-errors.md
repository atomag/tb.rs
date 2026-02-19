# Fix Compilation Errors Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task.

**Goal:** Fix all remaining compilation errors in the ctb.rs project to achieve a successful build.

**Current Status:**
- Multiple import path errors (e.g., `crate::env` should be `mctc::env`)
- Missing type exports (e.g., `OverlapIntegrals` not exported from `overlap` module)
- Keyword conflicts (e.g., `type` not escaped as `r#type`)
- Non-existent module paths (e.g., `crate::structure`, `crate::hamiltonian`)

**Architecture:** Fix errors in dependency order: core types → modules that use them → integration points.

---

## Phase 1: Fix Core Import Paths

### Task 1.1: Fix `crate::env` imports

**Files:**
- `crates/tblite/src/calculator.rs:5`
- `crates/tblite/src/results.rs:5`
- `crates/tblite/src/xtb/calculator.rs:6`
- `crates/tblite/src/xtb/gfn2.rs:8`
- `crates/tblite/src/xtb/gfn1.rs:5`
- `crates/tblite/src/xtb/h0.rs:9`
- `crates/tblite/src/xtb/ipea1.rs:5`
- `crates/tblite/src/xtb/singlepoint.rs:6`
- `crates/tblite/src/xtb/param.rs:5`
- `crates/tblite/src/basis/type.rs:5`
- `crates/tblite/src/integral/dipole.rs:5`
- `crates/tblite/src/integral/quadrupole.rs:5`
- `crates/tblite/src/integral/multipole.rs:5`
- `crates/tblite/src/integral/type.rs:5`
- `crates/tblite/src/wavefunction/moment.rs:5`
- `crates/tblite/src/wavefunction/charge.rs:5`
- `crates/tblite/src/wavefunction/density.rs:5`
- `crates/tblite/src/basis/slater.rs:5`
- `crates/tblite/src/basis/cgto.rs:5`

**Change:** Replace `use crate::env::` with `use mctc::env::`

**Step 1:** Replace all occurrences
```bash
sed -i 's/use crate::env::/use mctc::env::/g' <file>
```

**Step 2:** Verify no `crate::env` remains
```bash
grep -r "crate::env" crates/tblite/src
```
Expected: No matches

---

### Task 1.2: Fix `type` keyword escaping

**Files:**
- `crates/tblite/src/repulsion/mod.rs`
- `crates/tblite/src/wavefunction/mod.rs`
- `crates/tblite/src/disp/mod.rs`
- Any file with `mod type;` or `use type::`

**Change:** Replace `type` with `r#type` when used as module name

**Step 1:** Fix `mod type;` -> `mod r#type;`
```bash
sed -i 's/mod type;/mod r#type;/g' <file>
```

**Step 2:** Fix `use type::` -> `use r#type::`
```bash
sed -i 's/use type::/use r#type::/g' <file>
```

**Step 3:** Fix `super::type::` -> `super::r#type::`
```bash
sed -i 's/super::type::/super::r#type::/g' <file>
```

**Step 4:** Verify no unescaped `type` remains in module context
```bash
grep -r "mod type;" crates/tblite/src || echo "All fixed"
grep -r "use type::" crates/tblite/src || echo "All fixed"
```

---

### Task 1.3: Fix non-existent module paths

**Problem:** Code references `crate::structure`, `crate::hamiltonian` which don't exist.

**Solution:** These should use `mctc::io::Structure` and paths from `crate::xtb::h0` respectively.

**Files to fix:**
- `crates/tblite/src/coulomb/effective.rs:7` - `crate::structure::Structure`
- `crates/tblite/src/scf/iterator.rs:3` - `crate::structure::Structure`
- `crates/tblite/src/scf/iterator.rs:5` - `crate::hamiltonian::CoreHamiltonian`
- `crates/tblite/src/disp/none.rs:7` - `crate::structure::Structure`
- `crates/tblite/src/ncoord/type.rs:2` - `tblite::structure::Structure`
- `crates/tblite/src/repulsion/type.rs:1` - `mctc_structure::Structure`
- `crates/tblite/src/repulsion/effective.rs:1` - `mctc_structure::Structure`
- `crates/tblite/src/repulsion/cutoff.rs:1` - `mctc_structure::Structure`

**Changes:**

| Current | Fix |
|---------|-----|
| `crate::structure::Structure` | `mctc::io::Structure` |
| `crate::hamiltonian::CoreHamiltonian` | `crate::xtb::h0::CoreHamiltonian` |
| `tblite::structure::Structure` | `mctc::io::Structure` |
| `mctc_structure::Structure` | `mctc::io::Structure` |

---

## Phase 2: Fix Missing Exports

### Task 2.1: Export `OverlapIntegrals` from overlap module

**File:** `crates/tblite/src/integral/overlap.rs`

**Current:** `OverlapIntegrals` type is not defined or not exported.

**Fix:** Add to `overlap.rs`:
```rust
/// Overlap integrals container
pub struct OverlapIntegrals {
    pub overlap: Array2<Real>,
}
```

Or if it's meant to be a type alias:
```rust
pub type OverlapIntegrals = Array2<Real>;
```

---

### Task 2.2: Fix `ScfPotential` vs `Potential` naming

**File:** `crates/tblite/src/scf/potential.rs` and `crates/tblite/src/scf/mod.rs`

**Issue:** `mod.rs` tries to export `ScfPotential` but the type is named `Potential`.

**Fix:** Either:
- Rename `Potential` to `ScfPotential` in `potential.rs`, OR
- Change export in `mod.rs` to `pub use potential::Potential;`

---

### Task 2.3: Add missing `scf::info` module or remove its usage

**File:** `crates/tblite/src/scf/mod.rs` and `crates/tblite/src/coulomb/thirdorder.rs`

**Issue:** `thirdorder.rs` imports `crate::scf::info::ScfInfo` but `info` module doesn't exist.

**Fix:** Either:
- Create `crates/tblite/src/scf/info.rs` with `ScfInfo` type, OR
- Remove the import and define `ScfInfo` locally or use a different type

---

## Verification

After all fixes:
```bash
cargo build 2>&1 | grep "^error" | wc -l
```
Should output: `0`

Then run tests:
```bash
cargo test 2>&1 | tail -20
```
Should show passing tests.

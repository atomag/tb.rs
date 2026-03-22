# H0 Forward/Derivative Fortran-Parity Optimization Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove Rust-only H0 forward/derivative overhead while keeping the Rust implementation aligned with the Fortran `tblite` H0 routines and maintaining `|ΔE|/atom`, `max|ΔF|/atom`, and `max|Δvirial|/atom` at or below `1e-8` on the validation fixtures.

**Architecture:** Use `ref/tblite/src/tblite/xtb/h0.f90` as the reference point for both `get_hamiltonian` and `get_hamiltonian_gradient`. First isolate and measure Rust-only work, then split dense Fortran-equivalent H0 assembly from Rust sparse metadata materialization, replace hot-path hash/index bookkeeping with deterministic shell-pair ownership, hoist remaining derivative wrapper work out of inner loops, and only remove the final Hamiltonian symmetrization after proving direct assembly stays within the parity gate.

**Tech Stack:** Rust, `tblite`, `ndarray` at API boundaries, pure-Rust translated integral kernels, existing parity/perf scripts, Fortran `tblite` reference checkout in `ref/tblite`.

---

## File Map

**Fortran reference files:**
- `ref/tblite/src/tblite/xtb/h0.f90`
  - Reference for `get_hamiltonian`
  - Reference for `get_hamiltonian_gradient`

**Modify:**
- `crates/tblite/src/xtb/h0.rs`
  - Own forward fused H0 assembly, sparse metadata materialization, derivative wrapper overhead, and final Hamiltonian symmetrization behavior.
- `crates/tblite/src/scf/iterator.rs`
  - Own geometry-cache construction and consumers of `HamiltonianIntegrals`.
- `crates/tblite/src/integral/multipole_grad.rs`
  - Own derivative shell-pair workspace/view APIs if wrapper hoisting requires new stable accessors.
- `h0_todo.txt`
  - Record measured results and accepted/rejected optimization passes.

**Test in:**
- `crates/tblite/src/xtb/h0.rs`
  - Forward H0 parity tests, derivative wrapper parity tests, symmetrization equivalence tests.
- `crates/tblite/src/scf/iterator.rs`
  - Sparse-integral consumer parity tests for density-dependent potential assembly.
- `crates/tblite/src/integral/multipole_grad.rs`
  - Derivative workspace/view parity tests if new views are added.

**Primary verification commands:**
- `cargo test -p tblite --lib --tests`
- `python3 scripts/run_cli_parity_perf_matrix.py --repeats 3 --cases CO2.xyz TiO2_rutile.poscar Fe3O4_magnetite_primitive.poscar LaCl3_crystal.poscar`
- `python3 scripts/run_parity_physical_report.py --fixtures CO2.xyz TiO2_rutile.poscar Fe3O4_magnetite_primitive.poscar LaCl3_crystal.poscar --warn-tol-per-atom 1e-8 --fail-tol-per-atom 1e-8`

## Global Acceptance Rule

Every task in this plan is blocked on the same numerical rule:

- `|ΔE|/atom <= 1e-8`
- `max|ΔF|/atom <= 1e-8`
- `max|Δvirial|/atom <= 1e-8`

All comparisons are Rust vs the checked-in Fortran `tblite` reference.

If a step improves speed but violates this rule, reject it and revert or redesign before continuing.

### Task 1: Freeze the Fortran-Referenced H0 Baseline

**Files:**
- Modify: `crates/tblite/src/xtb/h0.rs`
- Modify: `crates/tblite/src/scf/iterator.rs`
- Modify: `h0_todo.txt`

- [ ] **Step 1: Add a forward-H0 test that compares dense Rust H0 assembly against the current Fortran-aligned path**

Add a test in `crates/tblite/src/xtb/h0.rs` that builds one molecular and one periodic fixture, runs:
- the current `build_integrals_and_hamiltonian_fused(...)`
- a dense-only helper that follows the same shell-pair traversal and direct dense writes

and asserts that:
- overlap matches
- H0 matches
- any dense dipole/quadrupole materialization needed by SCF consumers matches

Test sketch:

```rust
#[test]
fn test_forward_h0_dense_helper_matches_current_fused_builder() {
    let (h0, structure, basis) = sample_periodic_h0_fixture();
    let (integrals_fused, h0_fused) =
        h0.build_integrals_and_hamiltonian_fused(&structure, &basis, None).unwrap();
    let dense = h0.build_h0_dense_reference(&structure, &basis, None).unwrap();

    assert_abs_diff_eq!(dense.overlap, integrals_fused.overlap, epsilon = 1.0e-12);
    assert_abs_diff_eq!(dense.hamiltonian, h0_fused, epsilon = 1.0e-12);
}
```

- [ ] **Step 2: Add a derivative wrapper parity test that freezes current inner-loop behavior**

Add a test in `crates/tblite/src/xtb/h0.rs` that compares:
- current `get_hamiltonian_gradient_into(...)`
- a helper that reuses the same shell-kernel outputs but contracts via any new wrapper/view interface

and asserts equality for:
- `gradient`
- `sigma`
- `d_edcn`

- [ ] **Step 3: Run the targeted baseline tests**

Run:

```bash
cargo test -p tblite forward_h0_dense_helper_matches_current_fused_builder --lib
cargo test -p tblite derivative_wrapper_parity --lib
```

Expected: `PASS`

- [ ] **Step 4: Record the current baseline in `h0_todo.txt`**

Document:
- current perf ratios
- current parity gate
- reference Fortran routines
- the exact validation command set for this plan

- [ ] **Step 5: Commit**

```bash
git add crates/tblite/src/xtb/h0.rs crates/tblite/src/scf/iterator.rs h0_todo.txt
git commit -m "test: freeze h0 fortran parity baseline"
```

### Task 2: Measure Rust-Only Work in the Forward H0 Builder

**Files:**
- Modify: `crates/tblite/src/xtb/h0.rs`
- Modify: `h0_todo.txt`

- [ ] **Step 1: Add lightweight forward-H0 timing buckets around the fused builder**

Add debug-only timing around:
- translation generation
- adjacency construction
- dense shell-pair kernel generation
- sparse overlap-shell tracking
- sparse multipole block creation
- finalize/sort/dedup/index build
- final Hamiltonian symmetrization

Implementation sketch:

```rust
struct H0ForwardTiming {
    translations: Duration,
    adjacency: Duration,
    dense_kernel: Duration,
    sparse_build: Duration,
    finalize_sparse: Duration,
    symmetrize: Duration,
}
```

- [ ] **Step 2: Emit timings behind an env guard**

Use one guard such as:

```rust
let timing = std::env::var_os("CTB_DEBUG_H0_FORWARD_TIMING").is_some();
```

Expected output should identify which buckets are Fortran-equivalent and which are Rust-only.

- [ ] **Step 3: Run the heavy periodic fixtures with forward timing enabled**

Run:

```bash
CTB_DEBUG_H0_FORWARD_TIMING=1 cargo test -p tblite build_scf_geometry_cache --lib -- --nocapture
python3 scripts/run_cli_parity_perf_matrix.py --repeats 3 --cases TiO2_rutile.poscar Fe3O4_magnetite_primitive.poscar LaCl3_crystal.poscar
```

Expected:
- timing logs appear
- no parity changes

- [ ] **Step 4: Update `h0_todo.txt` with measured forward-H0 buckets**

Summarize which buckets are:
- Fortran-equivalent dense work
- Rust-only sparse bookkeeping
- uncertain/mixed

- [ ] **Step 5: Commit**

```bash
git add crates/tblite/src/xtb/h0.rs h0_todo.txt
git commit -m "perf: instrument forward h0 timing buckets"
```

### Task 3: Split Dense Fortran-Like H0 Assembly from Rust Sparse Materialization

**Files:**
- Modify: `crates/tblite/src/xtb/h0.rs`
- Modify: `crates/tblite/src/scf/iterator.rs`
- Test: `crates/tblite/src/xtb/h0.rs`

- [ ] **Step 1: Write a failing test for a dense-first H0 builder**

Add a test in `crates/tblite/src/xtb/h0.rs` that expects a new two-phase API:

```rust
let dense = h0.build_h0_dense_reference(&structure, &basis, shell_selfenergy)?;
let sparse = HamiltonianIntegrals::from_dense_components(&basis, &dense)?;
```

and asserts that it matches the current one-shot `build_integrals_and_hamiltonian_fused(...)`.

- [ ] **Step 2: Run the new dense-first test and verify it fails**

Run:

```bash
cargo test -p tblite dense_first_h0_builder_matches_fused_builder --lib
```

Expected: `FAIL`

- [ ] **Step 3: Introduce a dense H0 assembly result that mirrors Fortran outputs**

Add a struct in `crates/tblite/src/xtb/h0.rs` such as:

```rust
struct DenseH0Assembly {
    overlap: Array2<Real>,
    dipole: [Array2<Real>; 3],
    quadrupole: [Array2<Real>; 6],
    hamiltonian: Array2<Real>,
}
```

This helper must:
- follow Fortran `get_hamiltonian`
- write dense outputs directly
- avoid `HashMap`/`HashSet` work in the shell-pair loop

- [ ] **Step 4: Move sparse metadata/materialization into a second-phase builder**

Add a separate conversion path that builds:
- `overlap_shells`
- `multipole_blocks`
- `multipole_shells`
- `multipole_fock_shells`

from the dense result or from deterministic shell-pair records emitted by the dense pass.

- [ ] **Step 5: Switch `build_scf_geometry_cache(...)` to the two-phase API**

Update `crates/tblite/src/scf/iterator.rs` so geometry-cache construction uses:
- dense Fortran-like assembly first
- sparse metadata materialization second

- [ ] **Step 6: Run targeted forward-H0 and SCF consumer tests**

Run:

```bash
cargo test -p tblite dense_first_h0_builder_matches_fused_builder --lib
cargo test -p tblite build_scf_geometry_cache --lib
```

Expected: `PASS`

- [ ] **Step 7: Run the full library/tests suite**

Run:

```bash
cargo test -p tblite --lib --tests
```

Expected: `PASS`

- [ ] **Step 8: Commit**

```bash
git add crates/tblite/src/xtb/h0.rs crates/tblite/src/scf/iterator.rs
git commit -m "perf: split dense and sparse h0 assembly"
```

### Task 4: Remove Hot-Path HashMap/HashSet Ownership and Reverse-Block Discovery

**Files:**
- Modify: `crates/tblite/src/xtb/h0.rs`
- Modify: `crates/tblite/src/scf/iterator.rs`
- Test: `crates/tblite/src/xtb/h0.rs`

- [ ] **Step 1: Write a failing test for deterministic shell-pair block ownership**

Add a test that constructs known shell-pair spans and expects:
- stable block ordering
- stable reverse-block indices
- no dependence on insertion order

Test sketch:

```rust
#[test]
fn test_h0_shell_pair_block_ownership_is_deterministic() {
    let layout = build_shell_pair_block_layout(&basis, &structure).unwrap();
    assert_eq!(layout.block_of(span_ab), expected_ab);
    assert_eq!(layout.reverse_of(span_ab), Some(expected_ba));
}
```

- [ ] **Step 2: Run the deterministic-ownership test and verify it fails**

Run:

```bash
cargo test -p tblite shell_pair_block_ownership_is_deterministic --lib
```

Expected: `FAIL`

- [ ] **Step 3: Replace hot-path `HashSet`/`HashMap` ownership with deterministic shell-pair indexing**

Implement a shell-pair/block layout keyed by:
- `(row_shell, col_shell)` or
- precomputed shell-block spans in canonical order

Requirements:
- no `HashMap`/`HashSet` in the shell-pair hot loop
- reverse-block indices derived directly from canonical pair coordinates
- preserve existing sparse consumer semantics

- [ ] **Step 4: Remove or minimize `finalize_multipole_blocks(...)` post-pass work**

After deterministic ownership exists:
- reverse-block references should already be known
- sort/dedup work should become trivial or disappear

- [ ] **Step 5: Run targeted sparse-layout and SCF consumer tests**

Run:

```bash
cargo test -p tblite shell_pair_block_ownership_is_deterministic --lib
cargo test -p tblite apply_prepared_density_dependent_potential_from_integrals --lib
```

Expected: `PASS`

- [ ] **Step 6: Commit**

```bash
git add crates/tblite/src/xtb/h0.rs crates/tblite/src/scf/iterator.rs
git commit -m "perf: replace h0 sparse hash bookkeeping with deterministic layout"
```

### Task 5: Remove End-of-Pass Sort/Dedup/Index Materialization from the Critical Path

**Files:**
- Modify: `crates/tblite/src/xtb/h0.rs`
- Test: `crates/tblite/src/xtb/h0.rs`

- [ ] **Step 1: Write a failing test for preordered sparse-column output**

Add a test asserting that the builder produces:
- `overlap_shells`
- `multipole_shells`
- `multipole_fock_shells`

already ordered and deduplicated before finalization.

- [ ] **Step 2: Run the preordered sparse-column test and verify it fails**

Run:

```bash
cargo test -p tblite preordered_sparse_column_output --lib
```

Expected: `FAIL`

- [ ] **Step 3: Build shell columns directly in final consumer order**

Change the sparse materialization phase so:
- overlap spans are appended in final shell-column order
- multipole blocks are emitted in final order
- multipole Fock references are built without an extra sort pass

- [ ] **Step 4: Reduce finalization to validation-only checks**

Keep a debug assertion path, but avoid runtime sort/dedup in release if the builder already guarantees:
- stable order
- uniqueness
- reverse-block consistency

- [ ] **Step 5: Run targeted sparse-index tests**

Run:

```bash
cargo test -p tblite preordered_sparse_column_output --lib
```

Expected: `PASS`

- [ ] **Step 6: Commit**

```bash
git add crates/tblite/src/xtb/h0.rs
git commit -m "perf: remove h0 sparse finalization from hot path"
```

### Task 6: Hoist Remaining Derivative Wrapper/Access Overhead out of the Shell-Pair Loop

**Files:**
- Modify: `crates/tblite/src/xtb/h0.rs`
- Modify: `crates/tblite/src/integral/multipole_grad.rs`
- Test: `crates/tblite/src/xtb/h0.rs`

- [ ] **Step 1: Write a failing test for stable derivative kernel views**

Add a test that expects one workspace-owned view object to expose all row-major derivative slices without reconstructing a new borrowed bundle per shell pair.

Test sketch:

```rust
#[test]
fn test_h0_derivative_workspace_view_matches_current_slice_bundle() {
    let mut ws = MultipoleGradH0Workspace::default();
    populate_workspace(&mut ws);
    let view = ws.h0_view();

    assert_abs_diff_eq!(view.stmp()[0], ws.stmp[0], epsilon = 1.0e-13);
    assert_abs_diff_eq!(view.dstmp(0)[0], ws.dstmp_component(0)[0], epsilon = 1.0e-13);
}
```

- [ ] **Step 2: Run the derivative-view test and verify it fails**

Run:

```bash
cargo test -p tblite h0_derivative_workspace_view_matches_current_slice_bundle --lib
```

Expected: `FAIL`

- [ ] **Step 3: Add one stable workspace-owned H0 derivative view**

Expose a cached view from `MultipoleGradH0Workspace` or a small helper object so `get_hamiltonian_gradient_into(...)` can:
- borrow slices once
- avoid reconstructing `H0KernelSlices` for every shell pair
- keep current arithmetic order unchanged

- [ ] **Step 4: Hoist shell-invariant loads out of the innermost contraction path**

Move repeated loads such as:
- `pot.vdp`/`pot.vqp` atom component gathers
- shell metadata access
- slice-bundle creation

to the highest safe loop level that does not alter arithmetic order.

- [ ] **Step 5: Run targeted derivative parity tests**

Run:

```bash
cargo test -p tblite derivative_wrapper_parity --lib
cargo test -p tblite h0_gradient_into_matches_reference --lib
```

Expected: `PASS`

- [ ] **Step 6: Commit**

```bash
git add crates/tblite/src/xtb/h0.rs crates/tblite/src/integral/multipole_grad.rs
git commit -m "perf: hoist h0 derivative wrapper overhead"
```

### Task 7: Remove the Final Dense Hamiltonian Symmetrization Only After Proving It Is Redundant

**Files:**
- Modify: `crates/tblite/src/xtb/h0.rs`
- Test: `crates/tblite/src/xtb/h0.rs`

- [ ] **Step 1: Write a failing test that asserts direct forward assembly is already symmetric within the parity gate**

Add a test that:
- runs the dense Fortran-like builder before the final symmetrization
- measures `max_abs(H - H^T)`
- asserts the value is below a strict tolerance on representative molecular and periodic fixtures

Test sketch:

```rust
#[test]
fn test_direct_forward_h0_assembly_is_already_symmetric() {
    let dense = build_h0_dense_reference_without_symmetrize(...).unwrap();
    let asym = max_abs_diff(&dense.hamiltonian, &dense.hamiltonian.t().to_owned());
    assert!(asym < 1.0e-12, "unexpected forward H0 asymmetry: {asym:.3e}");
}
```

- [ ] **Step 2: Run the symmetry test and verify it fails or is inconclusive**

Run:

```bash
cargo test -p tblite direct_forward_h0_assembly_is_already_symmetric --lib
```

Expected: either `FAIL` initially or reveal where explicit paired updates still need cleanup

- [ ] **Step 3: Make direct assembly symmetry explicit in the traversal logic**

Only if needed, adjust dense writes so symmetry is guaranteed by construction while preserving the Fortran pairing logic.

- [ ] **Step 4: Remove the full-matrix symmetrization pass**

Delete or gate:

```rust
hamiltonian = (&hamiltonian + &hamiltonian.t()) * 0.5;
```

only after:
- the direct symmetry test passes
- parity vs Fortran remains within `1e-8/atom`

- [ ] **Step 5: Run targeted forward-H0 tests**

Run:

```bash
cargo test -p tblite direct_forward_h0_assembly_is_already_symmetric --lib
cargo test -p tblite forward_h0_dense_helper_matches_current_fused_builder --lib
```

Expected: `PASS`

- [ ] **Step 6: Commit**

```bash
git add crates/tblite/src/xtb/h0.rs
git commit -m "perf: remove redundant h0 symmetrization pass"
```

### Task 8: Final Fortran-Parity and Performance Acceptance

**Files:**
- Modify: `h0_todo.txt`

- [ ] **Step 1: Run the full Rust test suite**

Run:

```bash
cargo test -p tblite --lib --tests
```

Expected: `PASS`

- [ ] **Step 2: Run the physical parity report with the hard `1e-8/atom` gate**

Run:

```bash
python3 scripts/run_parity_physical_report.py \
  --fixtures CO2.xyz TiO2_rutile.poscar Fe3O4_magnetite_primitive.poscar LaCl3_crystal.poscar \
  --warn-tol-per-atom 1e-8 \
  --fail-tol-per-atom 1e-8
```

Expected:
- all reported Rust-vs-Fortran metrics stay at or below `1e-8/atom`
- no energy, force, or virial regressions

- [ ] **Step 3: Run the CLI perf matrix**

Run:

```bash
python3 scripts/run_cli_parity_perf_matrix.py \
  --repeats 3 \
  --cases CO2.xyz TiO2_rutile.poscar \
          Fe3O4_magnetite_primitive.poscar \
          LaCl3_crystal.poscar
```

Expected:
- parity status stays `ok`
- forward-H0 buckets improve on heavy periodic cases

- [ ] **Step 4: Re-run forward-H0 timing and compare against Task 2**

Run:

```bash
CTB_DEBUG_H0_FORWARD_TIMING=1 cargo test -p tblite build_scf_geometry_cache --lib -- --nocapture
```

Expected:
- reduced time in sparse bookkeeping/finalization buckets
- reduced or eliminated symmetrization bucket

- [ ] **Step 5: Update `h0_todo.txt` with accepted results**

Add:
- final timing buckets
- final perf ratios
- whether dense-first assembly and deterministic sparse layout were accepted
- whether the symmetrization pass was removed
- confirmation that the Fortran parity gate stayed within `1e-8/atom`

- [ ] **Step 6: Commit**

```bash
git add h0_todo.txt
git commit -m "docs: record h0 forward optimization acceptance results"
```

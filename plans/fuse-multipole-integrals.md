# Plan: Fuse Multipole Integrals

## Objective
Refactor `compute_multipole()` to use the existing `multipole_cgto_into()` infrastructure instead of calling three separate integral builders (overlap, dipole, quadrupole). This will reduce the computational overhead from 3 shell-pair traversals to 1, achieving ~2-3x speedup for integral computation while preserving exact numerical parity with the Fortran tblite reference.

## Background

### Current Implementation (Inefficient)
`crates/tblite/src/integral/multipole.rs:497-513`:
```rust
pub fn compute_multipole(...) -> Result<MultipoleIntegrals> {
    let overlap = overlap::compute_overlap(&adapter, structure, lattice)?;      // Pass 1
    let dipole = dipole::compute_dipole(&adapter, structure, lattice)?;          // Pass 2
    let quadrupole = quadrupole::compute_quadrupole(basis, structure, lattice)?; // Pass 3
    Ok(MultipoleIntegrals { overlap, dipole, quadrupole })
}
```

**Problem:** Each call traverses all shell pairs, computes primitive-pair data (eab, oab, est, pre, rpi, rpj, s1d), and performs Cartesian→spherical transforms. This work is repeated 3 times.

### Existing Optimized Implementation
`multipole_cgto_into()` (lines 115-259) already computes all three in ONE primitive-pair traversal:
- Computes overlap, dipole, and quadrupole simultaneously
- Shares the m0/m1/m2 moment ladders across all operators
- Performs one set of Cartesian→spherical transforms

**Numerical Parity Verification:** The test `test_workspace_kernel_matches_split_pair_kernels` (line 549) verifies that `multipole_cgto_into` produces identical results to the separate kernels (max diff < 1e-12).

## Implementation Steps

### Step 1: Create Fused Multipole Computation Function
**File:** `crates/tblite/src/integral/multipole.rs`

Create a new `compute_multipole_fused` function that mirrors the structure of `dipole::compute_dipole` but uses `multipole_cgto_into`:

1. Add a `Basis` trait implementation for `BasisAdapter` (already exists for overlap/dipole)
2. Create `compute_multipole_fused()` that:
   - Allocates output matrices for overlap, dipole, quadrupole
   - Iterates over atom pairs and lattice translations (same as dipole/overlap)
   - For each shell pair, calls `multipole_cgto_into()` to compute all three
   - Accumulates results into output matrices
   - Returns `MultipoleIntegrals`

**Key considerations:**
- Use `MultipoleCgtoWorkspace` as a persistent buffer (reuse across shell pairs)
- Match the exact iteration order of existing code to ensure numerical reproducibility
- Handle the traceless Cartesian projection (already done in `multipole_cgto_into`)

### Step 2: Update `compute_multipole` to Use Fused Path
**File:** `crates/tblite/src/integral/multipole.rs`

Replace the three separate calls with a single call to `compute_multipole_fused()`.

Keep the separate builders available for:
- Code that genuinely needs only overlap or only dipole
- Backward compatibility
- Testing

### Step 3: Update `build_integral_bundle_for_structure`
**File:** `crates/tblite/src/scf/iterator.rs:2273-2283`

Currently:
```rust
Ok(HamiltonianIntegrals {
    overlap: compute_overlap(basis, structure, structure.lattice.as_ref())?,
    dipole: compute_dipole(basis, structure, structure.lattice.as_ref())?,
    quadrupole: compute_quadrupole(basis, structure, structure.lattice.as_ref())?,
})
```

Replace with call to the fused `compute_multipole`.

### Step 4: Verify Numerical Parity
**File:** `crates/tblite/src/integral/multipole.rs` (tests)

Add comprehensive tests:
1. Compare fused output against separate builders for a small molecule
2. Compare against stored reference values from Fortran tblite (if available)
3. Verify periodic boundary conditions work correctly
4. Test with various angular momenta (s, p, d, f, g orbitals)

### Step 5: Performance Benchmark
Measure speedup:
```bash
cargo bench --package tblite  # before and after
```

Expected: 2-3x speedup for integral computation phase.

## Critical Constraints (DO NOT VIOLATE)

1. **Numerical Parity:** Results must match Fortran tblite within machine epsilon (1e-12 relative)
   - The test `test_workspace_kernel_matches_split_pair_kernels` already verifies this at the CGTO level
   - Full integral tests must also pass

2. **Operator Center Convention:** Multipole operators are centered on the `i` center (last AO index)
   - `multipole_cgto_into` already uses `rpi` (not `rpj`) for the shift
   - This matches tblite's `multipole_3d` convention

3. **Traceless Quadrupole:** The quadrupole must be traceless in Cartesian basis
   - `apply_traceless_cartesian_projection` already handles this
   - Order: xx, xy, xz, yy, yz, zz with factors 1.5 and trace subtraction

4. **Periodicity:** Must handle lattice translations correctly
   - Use same translation logic as dipole/overlap
   - Respect cutoff values

5. **Thread Safety:** The implementation must remain thread-safe
   - `MultipoleCgtoWorkspace` is not Sync; create per-thread or per-call

## Files to Modify

1. `crates/tblite/src/integral/multipole.rs` - Main implementation
2. `crates/tblite/src/scf/iterator.rs` - Update `build_integral_bundle_for_structure`
3. Add tests to verify parity

## Verification Checklist

- [ ] All existing tests pass
- [ ] New test: fused vs separate builders (max diff < 1e-12)
- [ ] New test: small molecule H2O integrals match reference
- [ ] New test: periodic system (if applicable)
- [ ] Benchmark shows expected 2-3x speedup
- [ ] No change in SCF convergence behavior
- [ ] No change in final energies/gradients

## Rollback Plan

If issues are found:
1. Revert `compute_multipole` to call separate builders
2. Keep `compute_multipole_fused` as alternative function for opt-in use
3. Investigate numerical differences before re-enabling

## Related Optimizations (Future Work)

This change enables further optimizations:
1. Cache translation lists across calls (Section 2.2 in todo.txt)
2. Pre-allocate workspace buffers for SCF iterations (Section 2.4)
3. Factor common primitive-pair setup (Section 1.3)
4. Parallelize shell-pair loop

These are NOT part of this plan but become easier after this refactoring.

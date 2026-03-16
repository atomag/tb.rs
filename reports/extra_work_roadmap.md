# Extra Work Reduction Roadmap

## Goal

Reduce Rust-only extra work while preserving `tblite` parity.

Current evidence on `CeCl3`:

- `target/release/parity_properties` is still about `2.26 s` real.
- Built-in SCF timing shows only about `230 ms` in the SCF loop.
- This means most remaining time is outside the SCF loop, mainly in final derivative and post-processing paths.

## What Upstream Fortran Is Doing

### 1. Reuse one SCF potential object across cycles

Fortran keeps a single `pot` object and resets it each cycle:

- `call pot%reset` in `tblite/src/tblite/scf/iterator.f90`

Rust still constructs a fresh `Potential` each cycle in:

- `crates/tblite/src/scf/iterator.rs`

### 2. Reuse D4 work arrays from the dispersion cache

Fortran stores and reuses:

- `gwvec`
- `dgwdq`
- `vvec`
- `dispmat`

inside `dispersion_cache`, then uses them directly in:

- `tblite/src/tblite/disp/d4.f90`

Rust now matches this for SCF D4 energy/potential.

### 3. Operate directly on wavefunction multipole storage

Fortran multipole potential and energy use:

- `wfn%qat(:, 1)`
- `wfn%dpat(:, :, 1)`
- `wfn%qpat(:, :, 1)`

directly in:

- `tblite/src/tblite/coulomb/multipole.f90`

Rust still has some repacking because internal quadrupole order differs from the Fortran multipole kernels.

### 4. Final derivatives are an explicit second stage

Fortran singlepoint separates SCF from final derivatives:

- Coulomb gradient
- dispersion gradient
- interaction gradient
- Hamiltonian gradient
- CN chain rule

in `tblite/src/tblite/xtb/singlepoint.f90`.

Rust follows the same high-level structure, so not all post-SCF work is duplicate work. The remaining task is to remove avoidable allocation and repacking inside that stage.

## Already Done

### Completed

1. Reused D4 SCF cache work arrays in Rust for `get_energy()` and `get_potential()`.
2. Reduced GFN2 multipole SCF repacking by borrowing `qat` and `dpat` directly and only repacking quadrupoles.
3. Removed duplicated nonsc D4 pre-SCF split calls.
4. Removed extra fixture assembly in `parity_properties`.
5. Removed full `pmat` and `xmat` clones in the post-SCF H0 derivative path.

## Roadmap

### Phase 1: Reuse `Potential` across SCF cycles

Priority: High

Why:

- Fortran reuses `pot` with `pot%reset`.
- Rust still allocates a fresh `Potential` in each call to `build_scc_potential_with_coulomb`.
- `Potential` owns several large arrays (`vat`, `vsh`, `vao`, `vdp`, `vqp`), so repeated allocation is unnecessary churn.

Approach:

1. Add a reusable `Potential` field to `ScfScratch`.
2. Change `build_scc_potential_with_coulomb` to take `&mut Potential` and call `reset()` instead of constructing a new one.
3. Keep channel dimensions stable and only reallocate on shape changes.

Rust anchors:

- `crates/tblite/src/scf/iterator.rs`
- `crates/tblite/src/scf/potential.rs`

Fortran anchor:

- `tblite/src/tblite/scf/iterator.f90`

Expected benefit:

- Lower allocator churn across all SCF cases.
- Likely modest wall-time reduction, but cheap and safe.

### Phase 2: Eliminate remaining multipole repacking in final derivatives

Priority: High

Why:

- The final derivative path still rebuilds dipole and quadrupole arrays before calling multipole gradient.
- This mirrors a now-removed SCF inefficiency.

Approach:

1. Introduce a shared multipole-input adapter used by both SCF and final derivatives.
2. Borrow `qat` and `dpat` directly.
3. Reuse one quadrupole scratch buffer for Fortran-order repacking.
4. If practical, move the internal quadrupole convention to match the multipole kernels and delete the reorder entirely.

Rust anchors:

- `crates/tblite/src/xtb/singlepoint.rs`
- `crates/tblite/src/scf/iterator.rs`
- `crates/tblite/src/coulomb/multipole.rs`

Fortran anchor:

- `tblite/src/tblite/coulomb/multipole.f90`

Expected benefit:

- Small-to-moderate reduction in final derivative overhead.
- Necessary cleanup before deeper multipole refactors.

### Phase 3: Refactor Rust multipole APIs to accumulate directly into `Potential`

Priority: Medium

Why:

- Fortran writes directly into `pot%vat`, `pot%vdp`, and `pot%vqp`.
- Rust still allocates temporary `vat`, `vdp`, and `vqp_fortran` buffers in the SCF multipole path.

Approach:

1. Add a direct accumulation entry point in `crates/tblite/src/coulomb/multipole.rs`.
2. Allow the method to write straight into the target `Potential`.
3. Keep any required quadrupole reorder localized to one boundary layer.

Rust anchors:

- `crates/tblite/src/scf/iterator.rs`
- `crates/tblite/src/coulomb/multipole.rs`

Fortran anchor:

- `tblite/src/tblite/coulomb/multipole.f90`

Expected benefit:

- Removes more temporary arrays from every GFN2 SCF cycle.
- Simplifies the call path.

### Phase 4: Reuse final-derivative scratch buffers

Priority: High

Why:

- SCF is only about `230 ms` on `CeCl3`.
- The remaining time is dominated by post-SCF derivative work.
- The derivative ladder still allocates many temporary matrices and vectors per call.

Approach:

1. Add a `FinalDerivativeScratch` object to `SinglepointRuntime`.
2. Reuse buffers for:
   - multipole derivative inputs
   - intermediate gradients and sigma tensors
   - any charge/magnet conversion scratch
3. Keep per-shape allocation only on dimension changes.

Rust anchors:

- `crates/tblite/src/xtb/singlepoint.rs`
- `crates/tblite/src/xtb/h0.rs`

Fortran anchor:

- `tblite/src/tblite/xtb/singlepoint.f90`

Expected benefit:

- More likely to matter for `parity_properties` than SCF-only changes.

### Phase 5: Measure and split the post-SCF ladder by bucket

Priority: High

Why:

- We already know SCF is not the dominant cost.
- The next changes should be driven by timing, not guesswork.

Approach:

1. Add timer buckets inside `compute_final_derivatives` for:
   - shell Coulomb
   - multipole Coulomb
   - dispersion
   - interactions
   - Hamiltonian gradient
   - CN chain rule
2. Compare `CeCl3`, `LaCl3`, and one medium non-heavy case.
3. Use that data to decide whether H0 gradient or multipole/dispersion deserves the next refactor.

Rust anchor:

- `crates/tblite/src/xtb/singlepoint.rs`

Expected benefit:

- Prevents spending time on low-impact cleanup.

### Phase 6: Consider in-place quadrupole convention unification

Priority: Medium

Why:

- A repeated source of Rust-only work is converting between internal quadrupole ordering and the Fortran multipole ordering.

Approach:

1. Audit every producer and consumer of `qpat`.
2. Decide whether switching storage convention is contained enough to be worth it.
3. If not, keep a single shared reorder scratch helper and avoid ad hoc conversions.

Rust anchors:

- `crates/tblite/src/wavefunction/type.rs`
- `crates/tblite/src/scf/iterator.rs`
- `crates/tblite/src/xtb/singlepoint.rs`
- `crates/tblite/src/coulomb/multipole.rs`

Expected benefit:

- Reduces recurring glue code.
- Could simplify both SCF and derivative paths.

## Recommended Execution Order

1. Reuse `Potential` across SCF cycles.
2. Add timing buckets inside `compute_final_derivatives`.
3. Reuse final-derivative scratch buffers.
4. Remove remaining multipole repacking in final derivatives.
5. Refactor multipole APIs to write directly into `Potential`.
6. Reevaluate whether quadrupole convention unification is still worth the churn.

## Stop Condition

If `parity_properties` time stops improving after Phase 4 and timing shows H0 derivative kernels dominate, stop chasing SCF allocation cleanup and switch to Hamiltonian-gradient kernel optimization.

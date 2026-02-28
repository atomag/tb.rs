# AI Agent Instructions for ctb.rs

## CRITICAL RULE: No Simplifications Allowed

**ALL algorithms MUST match the Fortran tblite reference implementation exactly.**

### Forbidden Practices

The following are **STRICTLY PROHIBITED**:

1. **Simplifying algorithms** - Reducing complexity vs Fortran
2. **Skipping terms** - Omitting terms in formulas or summations
3. **Approximating** - Using simpler approximations instead of exact calculations
4. **Combining** - Merging separate calculations into simplified forms
5. **Changing boundaries** - Modifying cutoffs or convergence criteria
6. **Removing features** - Deleting functionality to "simplify" code

### Mandatory Requirements When Working on This Codebase

1. **Always reference Fortran source** - Before implementing, locate the Fortran equivalent:
   - `tblite/src/tblite/**/*.f90` for main logic
   - `mctc-lib/src/mctc/**/*.f90` for utilities
   
2. **Match formulas exactly** - Every mathematical formula must be identical:
   - Same summation limits
   - Same damping functions
   - Same cutoffs
   - Same convergence criteria

3. **Preserve data structures** - Arrays, matrices, and tensor dimensions must match:
   - 4D Hubbard arrays: `hubbard(mshell, mshell, mol%nid, mol%nid)`
   - Multipole damping: `kdmp3`, `kdmp5` parameters
   - CN-dependent radii: `rad(:)` arrays

4. **Include all terms** - No omissions allowed:
   - Self-consistent charge-dependence in D4
   - Ewald summation for periodic systems
   - On-site multipole exchange-correlation kernels
   - Wigner-Seitz cell boundaries

5. **Verify numerical accuracy** - Test against reference values:
   - Energy matching within 1e-6 Hartree
   - Gradient matching within 1e-6 Hartree/Bohr
   - Forces matching Fortran implementation

### Current Simplifications That Must Be Fixed

See `todo.txt` SECTION 0 for the list of algorithmic simplifications that are currently present and **BROKEN**:

1. **D4 Dispersion** - Missing charge-dependence and self-consistency
2. **Coulomb (Charge)** - Missing Ewald summation and full Hubbard parameters
3. **Coulomb (Multipole)** - Missing CN-dependent radii and on-site kernels
4. **Periodic Support** - Missing Ewald and Wigner-Seitz cell
5. **Hamiltonian** - Verify distance polynomial formula
6. **Adjacency List** - Missing translation tracking

### Development Workflow

When adding new features:

1. **Locate Fortran equivalent**
   - Search `tblite/src/tblite/**/*.f90`
   - Identify relevant subroutines/functions
   - Document Fortran file and line numbers

2. **Study algorithm complexity**
   - Note data structures involved
   - Identify mathematical formulas
   - Mark any optimizations or approximations

3. **Implement faithfully**
   - Preserve all terms and summations
   - Match array dimensions and indexing
   - Use same convergence criteria

4. **Test thoroughly**
   - Compare energies to Fortran reference
   - Compare gradients and forces
   - Test on small molecules (H2, H2O, CH4)
   - Test periodic systems if applicable

5. **Document matches**
   - Add comments with Fortran references
   - Note any Rust-specific adaptations
   - Explain how numerical accuracy is preserved

### Code Style Guidelines

- Use `///` doc comments referencing Fortran source
- Add comments like: `// Reference: tblite/src/tblite/module.f90::subroutine_name`
- When deviating from Fortran structure, explain WHY (e.g., Rust borrow checker issues)
- Never deviate if it changes numerical accuracy

Example:
```rust
/// Charge-dependent C6 coefficient weighting
/// 
/// Reference: tblite/disp/d4.f90::weight_references
/// 
/// This function computes the charge-weighted reference coefficients
/// for D4 dispersion. The Fortran implementation uses gwvec, gwdcn, gwdq
/// arrays which are fully preserved here.
fn weight_references(...) {
    // Exact Fortran formula reproduced
    for (iat, izp) in (0..nat).zip(atomic_numbers) {
        // ... implementation matches Fortran line-by-line
    }
}
```

### Testing Requirements

All code must include:

1. **Unit tests** - Test individual functions vs Fortran reference
2. **Integration tests** - Test full SCF workflow vs reference
3. **Regression tests** - Catch accuracy regressions
4. **Periodic tests** - Test lattice sums (if applicable)

### Performance Considerations

Performance optimizations are welcome **ONLY IF**:

1. They preserve numerical accuracy within 1e-6 tolerance
2. They don't change the algorithm or its mathematical form
3. They're documented as Rust-specific adaptations
4. They include tests verifying accuracy is unchanged

Examples of acceptable optimizations:
- Using `ndarray` instead of Fortran arrays (same operations)
- Iterating with iterators instead of loops (same logic)
- Using `Rayon` for parallelization (same results, faster)

Examples of UNACCEPTABLE optimizations:
- Combining two separate Fortran loops into one
- Skipping high-order terms in multipole expansion
- Using approximate damping functions

### Review Checklist

Before submitting code, verify:

- [ ] Fortran reference identified and documented
- [ ] All mathematical formulas match exactly
- [ ] All summation limits are identical
- [ ] All damping functions match
- [ ] All cutoffs match
- [ ] Array dimensions match
- [ ] CN-dependence preserved (if applicable)
- [ ] Periodic handling matches (if applicable)
- [ ] Tests compare to Fortran reference values
- [ ] Energy matches within 1e-6 Hartree
- [ ] Gradients match within 1e-6 Hartree/Bohr
- [ ] Comments reference Fortran source lines

### Penalties for Violations

Any code that simplifies algorithms deviates from Fortran reference without preserving numerical accuracy will be:

1. **Rejected on review**
2. **Documented in todo.txt as a simplification**
3. **Marked as blocking correctness**
4. **Not merged until fixed**

### Questions?

If unsure whether a change preserves accuracy:

1. Ask: "Would this change the numerical result?"
2. Test: Compare before/after values
3. Reference: Check Fortran implementation
4. Document: Add references explaining preservation

Remember: **Accuracy is paramount. Speed is secondary.**

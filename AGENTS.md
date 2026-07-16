No FALL BACK!

## Policy: Evidence-Gated g-xTB Recovery

Do not invent, fit, or infer a production g-xTB correction term from a residual.
This prohibition includes new additive terms, coefficients, signs, damping
functions, periodic-image weights, selectors, and fallback routes.

A production formula or wiring change must have at least one explicit source:

1. an equation read from a rendered paper/SI page image;
2. the checked-in `ref/tblite` source; or
3. a named released-binary static/dynamic boundary capture.

Record the source next to the implementation and pin it with an isolated,
non-vacuous test before normal-runtime wiring. If paper and binary differ, keep
the paper equation and binary-only behavior separately named and tested; never
present binary-only behavior as paper theory. A residual is a localization
signal, not evidence for a formula. Candidate sweeps and coefficient fitting
are discovery-only and cannot authorize production code.

## Policy: No "Just Use LAPACK" Suggestions

When encountering performance issues with linear algebra routines (eigensolvers, linear solvers, etc.):

**DO NOT suggest:**
- Using external LAPACK libraries (Intel MKL, OpenBLAS, netlib)
- LAPACK FFI bindings
- Existing Rust LAPACK crates

**DO instead:**
1. Translate the Fortran LAPACK routine to Rust (follow existing patterns in `crates/algebra/src/lapack/`)
2. Profile and optimize the existing Rust implementation
3. Consider parallelization (Rayon), cache optimization, or algorithmic improvements

The project maintains pure Rust LAPACK translations for numerical parity with Fortran and portability. External LAPACK is not an acceptable solution unless explicitly requested by the user.

### Current Perf Note

- March 21, 2026: a macOS Apple Accelerate `dsyevd_` backend was tested behind the `accelerate-eigensolver` feature for the standard symmetric eigensolve stage.
- Result: parity was preserved, but the heavy periodic cases (`TiO2_rutile.poscar`, `Fe3O4_magnetite_primitive.poscar`, `LaCl3_crystal.poscar`) were not materially faster, and the SCF `eigensolver.solve` bucket was slightly slower than the pure Rust path.
- Treat this as evidence that the remaining runtime gap vs Fortran `tblite` is not primarily caused by the absence of an external LAPACK backend. Focus optimization work on the existing Rust solver/reduction path, matrix assembly, memory traffic, and algorithmic overhead instead.

## tblite Validation Scope

For `tblite` integral work, match the current Fortran reference implementation exactly.

- Keep generic integral recurrence logic, including the `g`-shell path, when it exists in `ref/tblite/src/tblite/integral/`.
- Do not force production GFN1/GFN2/IPEA1 parity runs to hit `g`; current upstream parametrizations only instantiate `l <= 2`.
- Treat app-level parity and perf reports as validation of the current production `tblite run` path.
- Validate translated-but-unused-by-current-parametrization branches such as `g` with direct recurrence or kernel tests against the Fortran source.

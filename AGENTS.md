No FALL BACK!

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

## tblite Validation Scope

For `tblite` integral work, match the current Fortran reference implementation exactly.

- Keep generic integral recurrence logic, including the `g`-shell path, when it exists in `ref/tblite/src/tblite/integral/`.
- Do not force production GFN1/GFN2/IPEA1 parity runs to hit `g`; current upstream parametrizations only instantiate `l <= 2`.
- Treat app-level parity and perf reports as validation of the current production `tblite run` path.
- Validate translated-but-unused-by-current-parametrization branches such as `g` with direct recurrence or kernel tests against the Fortran source.

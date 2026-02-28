# ctb.rs Translation Status Report

**Date:** 2026-02-26
**Project focus:** continuing Rust translation of `tblite`/`mctc` and maintenance of implementation gaps.

## Current Snapshot

- [x] Completed and wired: D4 dispersion (`crates/tblite/src/disp/d4.rs`) now returns D4 energy/gradient/potential via `dftd4`.
- [x] Completed: one-point flow and gradient pipeline includes finite-difference dispersion gradients and basis-reported repulsion/halogen hooks (`crates/tblite/src/xtb/singlepoint.rs`).
- [x] Completed: File readers for XYZ and Turbomole coord are implemented and exposed (`crates/mctc/src/io/read.rs`, `crates/mctc/src/io/mod.rs`).
- [x] Completed: Remaining `FileType` readers implemented for Gaussian, PDB, CIF, POSCAR, SDF, and QCSchema in `crates/mctc/src/io/read.rs` with reader exports updated.
- [x] Completed: I/O writers added for XYZ, Turbomole, Gaussian, PDB, CIF, POSCAR, SDF, and QCSchema in `crates/mctc/src/io/write.rs`, with dispatch and roundtrip tests.
- [x] Completed: Integral adapters / signatures for overlap and dipole are consistent with current `Structure` and optional lattice handling.
- [x] Completed: `app/src/main.rs` now wires end-to-end CLI workflows for `Energy`, `Optimize`, `Frequencies`, and `Dynamics` using `tblite` single-point routines.

## App Layer Completion
- [x] `app/src/main.rs` parses `Energy`, `Optimize`, `Frequencies`, and `Dynamics` commands.
- [x] `app/src/main.rs` includes non-periodic guards for geometry/frequency/MD and writes optimized structures, Hessians, and MD trajectories.

## Incomplete Areas

- [x] Halogen correction enabled in `XtbCalculator` for GFN2, GFN1, and IPEA1.
- [x] GFN1/IPEA1 repulsion now uses dedicated parameter pathways.
- [x] Higher-angular-momentum/fallback integral checks added for overlap, kinetic, and nuclear paths.
- [x] Halogen periodic image handling now uses lattice translation generation and minimum-image selection.
- [x] Remaining `mctc::io::FileType` writer-side parity gap is closed for existing formats; additional formats require new task entries if added.
- [x] Core `tblite` internal workflow modules for geometry optimization, frequencies, and MD are translated (`crates/tblite/src/{ceh,api,fit,external,lapack}` equivalents).
- [x] BLAS and LAPACK wrappers are translated through the shared `crates/algebra` backend (`crates/algebra/{blas,lapack}.rs`) with `tblite` wrappers in `crates/tblite/src/{blas.rs,lapack/mod.rs}`.

- [x] `crates/algebra` crate added for shared BLAS/LAPACK primitives, and `tblite`/`dftd4` are wired to reuse it.
- [x] BLAS parity expanded: `crates/algebra/src/blas.rs` and `crates/tblite/src/blas.rs` now expose `symv` and `trsm` in addition to `gemv`, `gemm`, and `dot`.
- [x] LAPACK parity expanded: `crates/algebra/src/lapack.rs` and `crates/tblite/src/lapack/mod.rs` now expose `getrf`, `getrs`, and `getri` wrappers and maintain compatibility signatures.

## Useful Status Commands

- `rg -n "TODO|unimplemented!|panic!|placeholder|not yet" crates/tblite crates/mctc crates/dftd4`

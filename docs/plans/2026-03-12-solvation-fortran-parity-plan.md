# Solvation Fortran Parity Closeout Audit

## Status

This document is no longer the live execution plan. It is retained as the
solvation closeout audit for the GFN2 solvation translation effort. The current
cross-cutting translation inventory is
`docs/tblite-gfn2-d4-test-translation-inventory.md`.

There is no `todo.txt` status board for this slice. The previous references to
`todo.txt`, ignored strict gates, partial solvation tables, simplified surface
paths, and fallback C-PCM paths were stale and no longer describe the current
tree.

## Objective

Translate the GFN2-coupled solvation backend and its upstream Fortran tests into
Rust with tight file/name/structure mirroring where practical:

- mirror `ref/tblite/src/tblite/solvation/*.f90` under
  `crates/tb/src/solvation/`;
- mirror `ref/tblite/src/tblite/api/solvation.f90` as
  `crates/tb/src/api/solvation.rs`;
- mirror upstream solvation unit tests from
  `ref/tblite/test/unit/test_solvation_*.f90` as same-name Rust integration
  tests under `crates/tb/tests/`;
- preserve upstream reference values, helper names, and variable names where
  Rust allows;
- avoid runtime fallback or substituted simplified behavior on the canonical
  solvation path;
- keep proof commands runnable from Cargo and commit the resulting state.

## Backend File Mapping

| Fortran source | Rust implementation | Audit status |
| --- | --- | --- |
| `solvation/alpb.f90` | `crates/tb/src/solvation/alpb.rs` | Translated |
| `solvation/born.f90` | `crates/tb/src/solvation/born.rs`, `gradient.rs` | Translated |
| `solvation/cds.f90` | `crates/tb/src/solvation/cds.rs`, `gradient.rs` | Translated |
| `solvation/cm5.f90` | `crates/tb/src/solvation/cm5.rs` | Translated |
| `solvation/cpcm.f90` | `crates/tb/src/solvation/cpcm.rs` | Translated |
| `solvation/cpcm_dd.f90` | `crates/tb/src/solvation/cpcm_dd.rs` | Translated |
| `solvation/data.f90` | `crates/tb/src/solvation/data.rs` | Translated |
| `solvation/data/alpb.f90` | `crates/tb/src/solvation/data/alpb.rs` | Translated with exact upstream `.fh` data included at compile time |
| `solvation/data/cds.f90` | `crates/tb/src/solvation/data/cds.rs` | Translated with exact upstream `.fh` data included at compile time |
| `solvation/data/shift.f90` | `crates/tb/src/solvation/data/shift.rs` | Translated with exact upstream `.fh` data included at compile time |
| `solvation/input.f90` | `crates/tb/src/solvation/input.rs` | Translated |
| `solvation/shift.f90` | `crates/tb/src/solvation/shift.rs` | Translated |
| `solvation/surface.f90` | `crates/tb/src/solvation/surface.rs`, `lebedev.rs` | Translated |
| `solvation/type.f90` | `crates/tb/src/solvation/type.rs` | Translated |
| `api/solvation.f90` | `crates/tb/src/api/solvation.rs` | Translated |

The `.fh` data include strategy is intentional: those files are upstream
parameter data, and using `include_str!` keeps the Rust loader tied to the exact
reference data while the parser, schema, selection logic, and error behavior are
implemented in Rust.

## Unit Test Mapping

| Upstream test file | Upstream cases | Rust mirror | Rust cases |
| --- | ---: | --- | ---: |
| `test_solvation_born.f90` | 24 | `crates/tb/tests/test_solvation_born.rs` | 24 |
| `test_solvation_cds.f90` | 15 | `crates/tb/tests/test_solvation_cds.rs` | 15 |
| `test_solvation_cpcm.f90` | 3 | `crates/tb/tests/test_solvation_cpcm.rs` | 6 |
| `test_solvation_shift.f90` | 5 | `crates/tb/tests/test_solvation_shift.rs` | 5 |
| `test_solvation_surface.f90` | 4 | `crates/tb/tests/test_solvation_surface.rs` | 4 |
| `api/solvation.f90` constructors | 3 constructor paths | `crates/tb/tests/test_api_solvation.rs` | 4 |

The C-PCM Rust mirror includes the three upstream energy/gradient/potential
cases plus additional public-helper checks for ddCOSMO derivative, Jacobi DIIS,
and spherical-dump routines.

## End-to-End Fixtures

The upstream GFN2 solvation CLI JSON fixtures
`ref/tblite/test/cli/01e..05e-gfn2xtb-solv.json` are translated into checked-in
Rust fixtures under `crates/tb/tests/fixtures/solvation/` and exercised by
`crates/tb/tests/solvation_parity.rs`.

Full `.resp` text-output mirroring is not part of this solvation backend
closeout. The backend parity gate compares numerical energies, component
metadata, atom-resolved values, gradients, and virials where the Rust API exposes
them.

## Proof Gates

Fresh closeout verification should run:

- `cargo fmt --check`
- `git diff --check`
- `cargo test -p tb --test test_solvation_born --test test_solvation_cds --test test_solvation_cpcm --test test_solvation_shift --test test_solvation_surface --test test_api_solvation -- --nocapture`
- `cargo test -p tb --test solvation_parity -- --nocapture`
- `cargo test -p tb --test solvation_integration -- --nocapture`
- `cargo test -p tb solvation -- --nocapture`
- `cargo test -p algebra -- --nocapture`

The audit should also check that no runtime solvation code contains a fallback,
`todo!`, or `unimplemented!` path and that no Rust test file is named
`*_fortran*`.

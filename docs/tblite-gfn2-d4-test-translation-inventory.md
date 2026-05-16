# tblite GFN2/D4 Test Translation Inventory

This inventory tracks Fortran test files that matter for GFN2-xTB, D4, spin, external fields, and GFN2-coupled solvation. The translation rule for new coverage is:

- Mirror upstream file names: `ref/tblite/test/unit/test_*.f90` -> `crates/tblite/tests/test_*.rs`.
- Mirror upstream helper names and variable names where Rust allows it.
- Prefer upstream fixture data and reference values over locally invented examples.
- Keep non-translated upstream cases listed explicitly instead of hiding them behind broad regression tests.

## Backend Translation State

| Fortran source | Rust implementation | State |
| --- | --- | --- |
| `src/tblite/xtb/gfn2.f90` plus GFN2 data includes | `crates/tblite/src/xtb/gfn2.rs`, `gfn2_h0_data.rs`, `gfn2_basis_data.rs`, `gfn2_coulomb_data.rs` | Translated backend/data with parameter sanity tests |
| `src/tblite/xtb/calculator.f90` GFN2 path | `crates/tblite/src/xtb/calculator.rs` | Translated enough for production GFN2 calculator construction |
| `src/tblite/xtb/h0.f90` GFN2 H0 path | `crates/tblite/src/xtb/h0.rs` | Translated/optimized with many internal parity tests |
| `src/tblite/xtb/singlepoint.f90` GFN2 runtime path | `crates/tblite/src/xtb/singlepoint.rs` | Translated runtime SCF/spin/derivative integration |
| `src/tblite/disp/d4.f90::new_d4_dispersion` and D4 energy/potential/gradient paths | `crates/tblite/src/disp/d4.rs`, `crates/dftd4/src/model/d4.rs` | D4 translated; cache now mirrors Fortran `(mref, nat, ncoup)` shape |
| `src/tblite/disp/d4.f90::new_d4s_dispersion` | `crates/tblite/src/disp/d4.rs`, `crates/dftd4/src/model/d4s.rs`, `crates/dftd4/src/data/wfpair.rs` | D4S translated with pair-dependent weights and upstream D4S test mirrors |
| `build/_deps/dftd4-src/src/dftd4/data/wfpair.f90` | `crates/dftd4/src/data/wfpair.rs` | Translated generated table/API mirror for `get_wfpair_val` |
| `build/_deps/dftd4-src/src/dftd4/model/type.f90` | `crates/dftd4/src/model/type.rs` | Translated as shared `DispersionModel` trait for D4/D4S dispatch |
| `src/tblite/solvation/born.f90` | `crates/tblite/src/solvation/born.rs`, `crates/tblite/src/solvation/gradient.rs` | Translated for upstream unit coverage, including D3/Bondi/COSMO radius sources, P16/Still/ALPB/GBSA kernels, gradients, and potentials |
| `src/tblite/solvation/alpb.f90` | `crates/tblite/src/solvation/alpb.rs` | Translated for ALPB/GBSA kernels, reference parameter loading, SCF potential, gradients, interaction results, and atom-resolved energies |
| `src/tblite/solvation/cds.f90`, `src/tblite/solvation/cm5.f90` | `crates/tblite/src/solvation/cds.rs`, `crates/tblite/src/solvation/cm5.rs`, `crates/tblite/src/solvation/gradient.rs` | Translated for upstream CDS unit coverage, including generic SASA behavior, CM5-coupled GFN1/GFN2 CDS, gradients, potentials, and unsupported-solvent errors |
| `src/tblite/solvation/cpcm.f90`, `src/tblite/solvation/cpcm_dd.f90` | `crates/tblite/src/solvation/cpcm.rs`, `crates/tblite/src/solvation/cpcm_dd.rs` | Translated for C-PCM/ddCOSMO energy, potential, derivative helpers, Jacobi DIIS, spherical dump, gradients, interaction results, atom-resolved energies, and prepared-cache adjoint invariants without recomputation fallbacks |
| `src/tblite/solvation/data.f90`, `src/tblite/solvation/data/{alpb,cds,shift}.f90` | `crates/tblite/src/solvation/data.rs`, `crates/tblite/src/solvation/data/{alpb,cds,shift}.rs` | Translated solvent schema, aliases, ALPB/GBSA/CDS/shift tables, and upstream data-module mirror checks |
| `src/tblite/solvation/input.f90`, `src/tblite/solvation/type.f90`, `src/tblite/solvation/shift.f90`, `src/tblite/solvation/surface.f90` | `crates/tblite/src/solvation/input.rs`, `crates/tblite/src/solvation/type.rs`, `crates/tblite/src/solvation/shift.rs`, `crates/tblite/src/solvation/surface.rs` | Translated canonical solvation stack assembly, model type labels, shift states, and SASA surface integration |
| `src/tblite/api/solvation.f90` | `crates/tblite/src/api/solvation.rs`, `crates/tblite/tests/test_api_solvation.rs` | Translated safe Rust API mirror for `new_cpcm_solvation_epsilon`, `new_gb_solvation_epsilon`, and `new_alpb_solvation_solvent` containers, with API-vs-direct GFN2 ALPB+CDS runtime parity for energy, per-atom energy, gradient, virial, and solvation metadata |

## Unit Test Translation Gaps

| Upstream file | Upstream cases | Current Rust coverage | Mirror target | State |
| --- | --- | --- | --- | --- |
| `ref/tblite/test/unit/test_dispersion.f90` | `e-d3-mb01`, `e-d4-mb01`, `e-d4s-mb01`, `e-d3-mb02`, `e-d4-mb02`, `e-d4s-mb02`, `p-d4-mb03`, `p-d4s-mb03`, `p-d4-mb04`, `p-d4s-mb04` | D4 and D4S upstream fixture mirrors exist; D3 still missing | `crates/tblite/tests/test_dispersion.rs` | D4/D4S translated; D3 out of current scope |
| `ref/tblite/test/unit/test_gfn2_xtb.f90` | `energy-atom`, `energy-atom-cation`, `energy-atom-anion`, `energy-mol`, `gradient-mol`, `convergence` | H/O atom parity and production fixtures exist; full 86-element atom/cation/anion and MB molecule tests are not mirrored | `crates/tblite/tests/test_gfn2_xtb.rs` | Not translated |
| `ref/tblite/test/unit/test_spin.f90` | `gfn1-e-spin`, `gfn2-e-spin`, `gfn1-g-spin`, `gfn2-g-spin` | Spin plumbing and Fe3O4 PBC spin production parity exist; upstream spin fixtures are not mirrored | `crates/tblite/tests/test_spin.rs` | GFN2 cases not translated |
| `ref/tblite/test/unit/test_xtb_external.f90` | `gfn1-efield`, `gfn2-efield`, `gfn1-dipole`, `gfn2-dipole`, `gfn1-empty`, `gfn2-empty` | External module exists, but upstream GFN2 external tests are not mirrored | `crates/tblite/tests/test_xtb_external.rs` | GFN2 cases not translated |
| `ref/tblite/test/unit/test_solvation_born.f90` | Born radii/derivative fixtures, P16/Still generic energies, GFN1/GFN2 ALPB/GBSA neutral and charged energies, gradients, potentials, unsupported-solvent case | Same-name Rust integration mirror covers all 24 upstream cases with upstream reference values and finite-difference checks | `crates/tblite/tests/test_solvation_born.rs` | Translated |
| `ref/tblite/test/unit/test_solvation_cds.f90` | Generic SASA energy/gradient/potential, GFN1/GFN2 ALPB/GBSA neutral and charged energies, SCF/non-SCF gradients, potential, unsupported-solvent case | Same-name Rust integration mirror covers all 15 upstream cases with upstream reference values and finite-difference checks | `crates/tblite/tests/test_solvation_cds.rs` | Translated |
| `ref/tblite/test/unit/test_solvation_surface.f90` | `surface-1`, `surface-2`, `surface-3`, `surface-4` | Same-name Rust integration mirror covers all upstream MB16-43 SASA reference values and finite-difference derivative checks; Lebedev grids now translated through 5810 points for the all-grid case | `crates/tblite/tests/test_solvation_surface.rs` | Translated |
| `ref/tblite/test/unit/test_solvation_shift.f90` | `solvation-shift-alpb-gfn1`, `solvation-shift-alpb-gfn2`, `solvation-shift-gbsa-gfn1`, `solvation-shift-gbsa-gfn2`, `unsupported-solvent` | Same-name Rust integration mirror covers all upstream shift reference arrays and unsupported-solvent behavior | `crates/tblite/tests/test_solvation_shift.rs` | Translated |
| `ref/tblite/test/unit/test_solvation_cpcm.f90` | `energy-mol`, `gradient-mol`, `potential-mol` | Same-name Rust integration mirror covers upstream C-PCM energy, gradient finite-difference, and potential finite-difference cases | `crates/tblite/tests/test_solvation_cpcm.rs` | Translated |

## Validation and CLI Gaps

| Upstream reference | Scope | Rust state |
| --- | --- | --- |
| `ref/tblite/test/validation/*/gfn2-xtb.json` | 20 GFN2 validation systems | Not translated into Rust tests |
| `ref/tblite/test/cli/01b..05b-gfn2xtb.{json,resp}` | GFN2 CLI JSON/RESP references | Not translated into Rust tests |
| `ref/tblite/test/cli/01e..05e-gfn2xtb-solv.json` | GFN2 solvation CLI JSON numerical references | Translated into checked-in `crates/tblite/tests/fixtures/solvation/01e..05e-gfn2xtb-solv.json` fixtures and exercised by `crates/tblite/tests/solvation_parity.rs` |
| `ref/tblite/test/cli/01e..05e-gfn2xtb-solv.resp` | GFN2 solvation CLI text-output references | Not translated as exact text-output Rust tests; numerical backend parity is covered by the JSON fixtures above |

## Current Verification Evidence

As of the current tracked state, the test harness lists successfully:

- `cargo test -p tblite -- --list` exits 0 and lists 929 library tests plus the same-name solvation mirror integration tests.

The same-name upstream solvation unit mirrors have been run directly:

- `cargo test -p tblite --test test_solvation_born -- --nocapture`: 24 passed.
- `cargo test -p tblite --test test_solvation_cds -- --nocapture`: 15 passed.
- `cargo test -p tblite --test test_solvation_cpcm -- --nocapture`: 6 passed.
- `cargo test -p tblite --test test_solvation_shift -- --nocapture`: 5 passed.
- `cargo test -p tblite --test test_solvation_surface -- --nocapture`: 4 passed.
- `cargo test -p tblite --test test_api_solvation -- --nocapture`: 4 passed.

The checked-in GFN2 solvation fixture parity suite has also been run:

- `cargo test -p tblite --test solvation_parity -- --nocapture`: 6 passed.

# tblite Test Translation Status

Focused inventory for upstream GFN2, Hamiltonian, dispersion, spin, validation, and CLI coverage.

Existing context worth keeping nearby:
- `reports/parity_tblite_validation_gfn2_current_fortran_2026-05-16_after_test_translation.md`: current upstream validation GFN2 sweep, 20/20 pass against current Fortran after the exact unit-test translations.
- `reports/parity_matrix_2026-05-16_translated_tests_followup.md`: production energy/force/virial parity subset after the test translations. Fe3O4 PBC spin, TiO2 PBC, LaCl3 PBC, charged molecules, and molecular cases passed; `CeCl3.xyz` spin-polarized remains a known nonconverged broad-path case.
- `reports/parity_status_2026-05-16_many_inputs_d4_d4s.md`: broad GFN2+D4/D4S status; D4/D4S direct tests passed, broad parity had only `CeCl3.xyz` failing.
- `reports/parity_tblite_validation_gfn2_current_fortran_2026-05-16.md`: current upstream validation GFN2 sweep, 20/20 pass against current Fortran.
- `reports/parity_status_2026-05-16_extended_divergence.md`: broader parity and remaining input-reader gaps.
- `reports/cli_parity_perf_matrix.md`: current production CLI comparison for heavy PBC cases; energy parity is covered, gradient/stress output shape is not yet comparable there.

Status legend: **translated** means a direct one-to-one Rust test exists; **partial** means lower-level or broader parity coverage exists but not the exact upstream test; **missing** means no equivalent Rust test was found.

| Upstream scope | Fortran tests | Rust status | Current Rust coverage | Likely target / action |
| --- | --- | --- | --- | --- |
| `ref/tblite/test/unit/test_gfn2_xtb.f90` | `energy-atom` / `test_e_pse` | translated | `crates/tblite/src/xtb/gfn2_fortran_tests.rs::test_e_pse` mirrors the 86-neutral-atom sweep. | Keep as canonical direct GFN2 unit mirror. |
| `test_gfn2_xtb.f90` | `energy-atom-cation` / `test_e_pse_cation` | translated | `crates/tblite/src/xtb/gfn2_fortran_tests.rs::test_e_pse_cation`, including upstream skips for Be/B/C. | Keep as canonical direct GFN2 unit mirror. |
| `test_gfn2_xtb.f90` | `energy-atom-anion` / `test_e_pse_anion` | translated | `crates/tblite/src/xtb/gfn2_fortran_tests.rs::test_e_pse_anion`, including upstream Cr skip. | Keep as canonical direct GFN2 unit mirror. |
| `test_gfn2_xtb.f90` | `energy-mol` / `test_e_mb01` | translated | `crates/tblite/src/xtb/gfn2_fortran_tests.rs::test_e_mb01` mirrors MB16-43/01 energy. | Keep as canonical direct GFN2 unit mirror. |
| `test_gfn2_xtb.f90` | `gradient-mol` / `test_g_mb02` | translated | `crates/tblite/src/xtb/gfn2_fortran_tests.rs::test_g_mb02` mirrors MB16-43/02 gradient. | Keep as canonical direct GFN2 unit mirror. |
| `test_gfn2_xtb.f90` | `convergence` / `test_convergence` | translated | `crates/tblite/src/xtb/gfn2_fortran_tests.rs::test_convergence` mirrors the Li/O two-atom EEQ-guess reference. | Keep as canonical direct GFN2 unit mirror. |
| `ref/tblite/test/unit/test_hamiltonian.f90` | `hamiltonian-h2`, `hamiltonian-lih`, `hamiltonian-s2`, `hamiltonian-sih4` | translated | `crates/tblite/src/xtb/h0_fortran_hamiltonian_tests.rs` mirrors the four upstream numeric H0 matrix tests. | Keep as canonical direct Hamiltonian unit mirror. |
| `ref/tblite/test/unit/test_dispersion.f90` | `e-d4-mb01`, `e-d4s-mb01`, `e-d4-mb02`, `e-d4s-mb02`, `p-d4-mb03`, `p-d4s-mb03`, `p-d4-mb04`, `p-d4s-mb04` | translated | `crates/tblite/src/disp/d4_fortran_tests.rs` mirrors these 8 D4/D4S tests one-to-one. | Keep as canonical direct D4/D4S unit mirror. |
| `test_dispersion.f90` | `e-d3-mb01`, `e-d3-mb02` | missing | `crates/tblite/src/disp/d3.rs` has D3 smoke/component tests, but `crates/tblite/tests/test_dispersion.rs` intentionally covers only D4/D4S. | Add upstream D3 energy cases to `crates/tblite/tests/test_dispersion.rs` if D3 parity is in scope; otherwise record D3 as out-of-current-GFN2-path. |
| `ref/tblite/test/unit/test_spin.f90` | `gfn2-e-spin` / `test_e_p10` | partial | Spin-polarization implementation and setup tests exist in `crates/tblite/src/spin.rs`, `crates/tblite/src/scf/spin.rs`, and `crates/tblite/src/xtb/singlepoint.rs`; no exact P10 energy with spin interaction on/off. | Add `crates/tblite/tests/upstream_spin.rs::test_upstream_spin_gfn2_energy_p10`. |
| `test_spin.f90` | `gfn2-g-spin` / `test_g_crcp2` | partial | Same lower-level spin/runtime coverage; no exact CrCP2 energy+gradient reference test. | Add `test_upstream_spin_gfn2_gradient_crcp2`. |
| `ref/tblite/test/validation/*/gfn2-xtb.json` and `coord` | 20 validation cases: `01_h3+` through `20_cacp2` | translated as script parity | `scripts/run_validation_gfn2_parity.py` covers all 20 against current Fortran; current report is 20/20 pass. No Cargo integration wrapper. | Keep script as validation gate. Optional: add a thin ignored Cargo test wrapper only if CI needs one entry point. |
| `ref/tblite/test/cli/meson.build` GFN2 run cases | `01b-gfn2xtb`, `02b-gfn2xtb`, `03b-gfn2xtb`, `04b-gfn2xtb`, `05b-gfn2xtb`; solvated `01e`-`05e-gfn2xtb-solv` | partial | Production parity scripts cover `ctb run`/`parity_properties` vs `tblite run`, plus selected CLI input files (`water.xyz`, `01-ala-xab.xyz`, `02-trp-xao.mol`, `03-ser-xar.sdf`, `07-mb33.xyz`). No one-to-one `.json`/`.resp` tester mirror. | Add a Rust/Python CLI tester equivalent for upstream `.json`/`.resp` cases if exact CLI output parity is required. |
| `ref/tblite/test/cli` input formats | `01-ala-xab.xyz`, `02-trp-xao.mol`, `03-ser-xar.sdf`, `04-val-xaj.gen`, `05-met-xbf.qchem`, `06-ammonia.tmol`, `07-mb33.xyz` | partial | `.xyz`, `.mol`, `.sdf` inputs are covered in parity reports. Direct `.gen`, `.qchem`, `.tmol` readers remain listed as gaps in `reports/parity_status_2026-05-16_extended_divergence.md`. | Add direct readers or conversion harnesses for `.gen`, `.qchem`, `.tmol` before claiming full CLI fixture translation. |

## Highest-Priority Missing Translations

1. Exact `test_spin.f90` GFN2 spin energy/gradient tests.
2. Upstream D3 dispersion energy tests, if D3 parity is still considered in scope.
3. One-to-one CLI `.json`/`.resp` tester mirror and direct `.gen`/`.qchem`/`.tmol` input coverage.
4. Optional ignored Cargo wrappers for the current script-based validation and production parity matrices.

## Notes

- D4/D4S backend translation is directly covered by `crates/tblite/src/disp/d4_fortran_tests.rs`; `crates/dftd4` also has component tests under `crates/dftd4/src/*`.
- The GFN2 unit mirror uses `InitialGuess::Zero` to reproduce upstream `new_wavefunction` plus `xtb_singlepoint` behavior: reference occupations and alpha/beta counts are initialized, while `qat/qsh` remain zero before SCF. Production parity scripts still use the production SAD guess unless explicitly changed.
- Current validation is 20/20 pass against current Fortran. In the latest production subset, `CO2`, `BF3`, `07-mb33`, `H2O_plus`, `NO3_minus`, `TiO2_rutile` PBC, `Fe3O4_magnetite_primitive` PBC spin-polarized, and `LaCl3_crystal` PBC passed energy/force/virial parity; `CeCl3.xyz` spin-polarized remains nonconverged.
- For new one-to-one translations, prefer names that preserve the upstream test name after a stable prefix, for example `test_upstream_gfn2_xtb_gradient_mol_mb02`.

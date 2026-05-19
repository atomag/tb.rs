# Current 1c Heavy Periodic Diagnosis

- Generated: `2026-05-20 01:50:11 `
- Git: `a53c2f0` on `codex/d4-lr-aes0-fastpath`
- Thread env: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`, `CTB_H0_THREADS=1`.
- Main cache: `reports/cli_parity_perf_artifacts/`; diagnostics: `reports/perf_investigation/current_1c/`.

## Production Grad Matrix

| Case | R/F time | Rust s | Fortran s | R/F RSS | dE Ha | max dG | max dS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TiO2_rutile.poscar` | 1.231 | 0.211624 | 0.171962 | 1.482 | 1.438e-10 | 1.178e-06 | 2.505e-05 |
| `LaCl3_crystal.poscar` | 1.343 | 0.215103 | 0.160195 | 1.508 | 1.299e-11 | 1.452e-07 | 3.682e-05 |
| `CeCl3_crystal.poscar` | 1.212 | 0.233791 | 0.192913 | 1.693 | -2.487e-14 | 7.445e-10 | 2.306e-08 |
| `Fe3O4_magnetite_primitive.poscar` | 1.240 | 0.720747 | 0.581156 | 1.603 | -4.263e-14 | 6.117e-11 | 1.360e-09 |

## Cycle Count vs Per-Cycle Work

| Case | Rust iter | Fortran iter | Cycle factor | Rust grad instructions | No-grad instr R/F | No-grad cycles R/F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TiO2_rutile.poscar` | 26 | 24 | 1.083 | 5.35B | 1.796 | 1.592 |
| `LaCl3_crystal.poscar` | 23 | 20 | 1.150 | 6.10B | 1.941 | 1.774 |
| `CeCl3_crystal.poscar` | 26 | 25 | 1.040 | 6.65B | 1.978 | 1.665 |
| `Fe3O4_magnetite_primitive.poscar` | 70 | 70 | 1.000 | 20.20B | 2.036 | 1.697 |

## Rust Internal Buckets, Grad Path

| Case | H0 forward ms | SCF loop ms | eigensolver ms | final deriv ms | H0 deriv ms | H0 kernel ms | H0 contraction ms | H0 kernel calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TiO2_rutile.poscar` | 52.323 | 3.389 | 2.710 | 102.834 | 100.952 | 93.227 | 5.801 | 45592 |
| `LaCl3_crystal.poscar` | 51.446 | 18.792 | 16.808 | 127.497 | 124.431 | 113.966 | 8.487 | 46062 |
| `CeCl3_crystal.poscar` | 66.034 | 38.206 | 34.478 | 131.260 | 128.191 | 116.885 | 9.267 | 45468 |
| `Fe3O4_magnetite_primitive.poscar` | 130.120 | 167.664 | 150.863 | 339.460 | 325.711 | 299.089 | 20.231 | 145028 |

## Diagnosis

- The remaining heavy-periodic gap is not primarily SCC potential or mixer overhead. In the Rust timing buckets, SCC potential stays below about `0.4 ms` even for Fe3O4, and mixer buckets are also small.
- Final H0 derivative work is the largest Rust-only bucket for gradient runs. Fe3O4 spends about `339 ms` in final derivatives, with about `326 ms` in `get_hamiltonian_gradient` and about `299 ms` in the H0 derivative kernel itself.
- H0 forward construction is also material before SCF starts: about `52-66 ms` for the smaller periodic crystals and `130 ms` for Fe3O4, almost entirely `dense_offsite`.
- SCF cycle count contributes for TiO2 and LaCl3 (`26 vs 24`, `23 vs 20`), but Fe3O4 is `70 vs 70`; its `1.24x` production time ratio is per-work overhead, not extra cycles.
- No-gradient runs already retire about `1.8-2.0x` Fortran instructions, so part of the excess is in non-gradient setup/SCF/H0 forward paths before final derivative execution.
- The next optimization target should be the Rust H0 periodic shell-pair kernels: `build_h0_dense_reference_impl` dense offsite traversal and `h0_gradient_partial_for_range` / `multipole_grad_cgto_h0_into`. Solver work is secondary for Fe3O4 but still material (`~151 ms` across 140 solves).

## Raw Artifacts

- `TiO2_rutile.poscar`: `reports/perf_investigation/current_1c/TiO2_rutile.poscar.rust.grad.debug1c.log`, `*.nograd.time1c.log`, and production cache under `reports/cli_parity_perf_artifacts/TiO2_rutile.poscar/`.
- `LaCl3_crystal.poscar`: `reports/perf_investigation/current_1c/LaCl3_crystal.poscar.rust.grad.debug1c.log`, `*.nograd.time1c.log`, and production cache under `reports/cli_parity_perf_artifacts/LaCl3_crystal.poscar/`.
- `CeCl3_crystal.poscar`: `reports/perf_investigation/current_1c/CeCl3_crystal.poscar.rust.grad.debug1c.log`, `*.nograd.time1c.log`, and production cache under `reports/cli_parity_perf_artifacts/CeCl3_crystal.poscar/`.
- `Fe3O4_magnetite_primitive.poscar`: `reports/perf_investigation/current_1c/Fe3O4_magnetite_primitive.poscar.rust.grad.debug1c.log`, `*.nograd.time1c.log`, and production cache under `reports/cli_parity_perf_artifacts/Fe3O4_magnetite_primitive.poscar/`.

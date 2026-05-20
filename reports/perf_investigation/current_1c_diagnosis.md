# Current 1c Heavy Periodic Diagnosis

- Generated: `2026-05-20 12:26:51 JST`
- Git: `c17e06b` on `codex/d4-lr-aes0-fastpath` (dirty worktree)
- Thread env: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`, `CTB_H0_THREADS=1`.
- Main cache: `reports/cli_parity_perf_artifacts/`; diagnostics: `reports/perf_investigation/current_1c/`.
- Patch note: includes `patch.tmp` H0 multipole writer/block-cache optimization applied to `crates/tblite/src/xtb/h0.rs`.

## Production Grad Matrix

| Case | R/F time | Rust s | Fortran s | R/F RSS | dE Ha | max dG | max dS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TiO2_rutile.poscar` | 1.113 | 0.196087 | 0.176147 | 1.502 | 1.438e-10 | 1.178e-06 | 2.505e-05 |
| `LaCl3_crystal.poscar` | 1.280 | 0.216776 | 0.169295 | 1.502 | 1.299e-11 | 1.452e-07 | 3.682e-05 |
| `CeCl3_crystal.poscar` | 1.331 | 0.229242 | 0.172291 | 1.713 | -2.487e-14 | 7.445e-10 | 2.306e-08 |
| `Fe3O4_magnetite_primitive.poscar` | 1.237 | 0.723318 | 0.584951 | 1.655 | -4.263e-14 | 6.117e-11 | 1.360e-09 |

## Cycle Count vs Per-Cycle Work

| Case | Rust iter | Fortran iter | Cycle factor | Rust grad instructions | No-grad instr R/F | No-grad cycles R/F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TiO2_rutile.poscar` | 26 | 24 | 1.083 | 5.16B | 1.654 | 1.418 |
| `LaCl3_crystal.poscar` | 23 | 20 | 1.150 | 5.94B | 1.797 | 1.537 |
| `CeCl3_crystal.poscar` | 26 | 25 | 1.040 | 6.49B | 1.885 | 1.554 |
| `Fe3O4_magnetite_primitive.poscar` | 70 | 70 | 1.000 | 19.72B | 1.947 | 1.611 |

## Rust Internal Buckets, Grad Path

| Case | H0 forward ms | SCF loop ms | eigensolver ms | final deriv ms | H0 deriv ms | H0 kernel ms | H0 contraction ms | H0 kernel calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TiO2_rutile.poscar` | 43.500 | 3.462 | 2.763 | 105.699 | 103.822 | 95.838 | 5.929 | 45592 |
| `LaCl3_crystal.poscar` | 49.084 | 19.428 | 17.408 | 129.757 | 126.636 | 115.937 | 8.662 | 46062 |
| `CeCl3_crystal.poscar` | 45.984 | 39.570 | 35.692 | 130.067 | 126.864 | 115.778 | 9.048 | 45468 |
| `Fe3O4_magnetite_primitive.poscar` | 129.503 | 172.583 | 154.927 | 352.888 | 338.320 | 310.153 | 21.524 | 145028 |

## What Extra Work Remains vs Fortran tblite

- `patch.tmp` removes a real Rust-only lookup cost in the sparse H0 multipole writer, and the refreshed production ratios moved down for the heavy periodic set: TiO2 `1.113x`, LaCl3 crystal `1.280x`, CeCl3 crystal `1.331x`, Fe3O4 `1.237x`.
- The remaining gap is still dominated by H0 work, not SCC potential or mixer overhead. In the Rust debug buckets, SCC potential remains sub-millisecond to `0.365 ms`; mixer work remains small compared with H0 and eigensolver buckets.
- Final gradient H0 derivative work is the biggest single Rust-side bucket: Fe3O4 spends `352.888 ms` in final derivatives, `338.320 ms` in H0 derivative, including `310.153 ms` in the H0 derivative kernel. The smaller periodic crystals still spend about `104-127 ms` in H0 derivative.
- H0 forward construction before SCF is also material and almost entirely `dense_offsite`: TiO2 `43.238 ms`, LaCl3 `48.764 ms`, CeCl3 `45.659 ms`, Fe3O4 `128.915 ms`. This remains extra production-path setup work compared with Fortran.
- Extra SCF cycles explain only part of the wall-time gap. TiO2 is `26 vs 24`, LaCl3 is `23 vs 20`, CeCl3 is `26 vs 25`, while Fe3O4 is exactly `70 vs 70`; Fe3O4 therefore isolates per-work overhead rather than convergence behavior.
- No-gradient probes still retire substantially more Rust instructions than Fortran: TiO2 `1.654x`, LaCl3 `1.797x`, CeCl3 `1.885x`, Fe3O4 `1.947x`. That means the extra work is present before final derivative execution too, mainly H0 forward/SCF/eigensolver support code and data movement.
- RSS remains consistently higher by about `4.8-7.9 MiB` on the heavy periodic production gradient runs. The likely contributors are Rust-side sparse integral metadata, per-run JSON/gradient buffers, `ndarray` matrices, and duplicated shell/block indices that Fortran keeps in flatter work arrays.

## Next Work Proposal

1. Split the H0 derivative timing bucket further around `multipole_grad_cgto_h0_into`, Cartesian-to-spherical transforms, and density/potential contractions. Right now `kernel` is too coarse and hides whether recurrence, transform, or contraction memory traffic is dominant.
2. Replace remaining per-shell-pair HashMap/index indirections in H0 forward with shell-pair-local cached block handles and precomputed row/column shell metadata arrays for the periodic traversal.
3. Audit H0 derivative allocation and scratch reuse across shell pairs. The no-gradient instruction ratios indicate setup/data movement overhead remains even without final derivatives, and the RSS delta points at metadata/matrix duplication.
4. For solver overhead, keep optimizing the pure Rust reduction/eigensolver path in `crates/algebra/src/lapack/`; do not pursue an external LAPACK backend. Fe3O4 still spends `154.927 ms` in eigensolver solves across 140 solves, but H0 derivative remains the larger bucket.

## Raw Artifacts

- `TiO2_rutile.poscar`: `reports/perf_investigation/current_1c/TiO2_rutile.poscar.rust.grad.debug1c.log`, `*.nograd.time1c.log`, and production cache under `reports/cli_parity_perf_artifacts/TiO2_rutile.poscar/`.
- `LaCl3_crystal.poscar`: `reports/perf_investigation/current_1c/LaCl3_crystal.poscar.rust.grad.debug1c.log`, `*.nograd.time1c.log`, and production cache under `reports/cli_parity_perf_artifacts/LaCl3_crystal.poscar/`.
- `CeCl3_crystal.poscar`: `reports/perf_investigation/current_1c/CeCl3_crystal.poscar.rust.grad.debug1c.log`, `*.nograd.time1c.log`, and production cache under `reports/cli_parity_perf_artifacts/CeCl3_crystal.poscar/`.
- `Fe3O4_magnetite_primitive.poscar`: `reports/perf_investigation/current_1c/Fe3O4_magnetite_primitive.poscar.rust.grad.debug1c.log`, `*.nograd.time1c.log`, and production cache under `reports/cli_parity_perf_artifacts/Fe3O4_magnetite_primitive.poscar/`.

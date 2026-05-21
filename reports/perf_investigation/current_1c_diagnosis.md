# Current 1c H0/Fixture Diagnosis

- Generated: `2026-05-21 15:11:18 JST`
- Git: `6e8192b` on `main` plus dirty `patch.tmp` merge.
- Thread env: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`, `CTB_H0_THREADS=1`.
- Main cache: `reports/cli_parity_perf_artifacts/`; diagnostics: `reports/perf_investigation/current_1c/`.
- Patch note: includes the weighted H0 derivative kernel in `crates/tblite/src/integral/multipole_grad.rs` and direct s/p/d H0 forward shell-pair path in `crates/tblite/src/xtb/h0.rs`.

## Full Fixture Matrix

- Command: `python3 scripts/run_cli_parity_perf_matrix.py --repeats 3`
- Scope: all 21 `tests/parity_systems` fixtures, production `ctb run` vs Fortran `tblite run`, gradients enabled.
- Result: all 21 fixtures are `ok`; refreshed report is `reports/cli_parity_perf_matrix.md`.

| Heavy case | R/F time | Rust s | Fortran s | R/F RSS | RSS delta MiB | dE Ha | max dG | max dS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TiO2_rutile.poscar` | 0.729 | 0.128922 | 0.176786 | 1.445 | 4.281 | +1.438e-10 | 1.178e-06 | 2.505e-05 |
| `LaCl3_crystal.poscar` | 0.778 | 0.126891 | 0.163074 | 1.449 | 4.578 | +1.300e-11 | 1.452e-07 | 3.682e-05 |
| `CeCl3_crystal.poscar` | 0.839 | 0.147050 | 0.175317 | 1.668 | 7.156 | -1.776e-14 | 7.445e-10 | 2.306e-08 |
| `Fe3O4_magnetite_primitive.poscar` | 0.912 | 0.532061 | 0.583456 | 1.554 | 6.641 | +2.132e-14 | 4.557e-11 | 1.012e-09 |

## Current Rust Heavy Buckets

| Case | H0 forward ms | Forward offsite ms | direct s/p/d pairs | generic pairs | SCF loop ms | eigensolver ms | final deriv ms | H0 deriv ms | H0 kernel ms | H0 contraction ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TiO2_rutile.poscar` | 22.192 | 21.944 | 64112 | 0 | 3.461 | 2.769 | 67.865 | 66.059 | 63.208 | 0.954 |
| `LaCl3_crystal.poscar` | 21.315 | 21.059 | 59214 | 0 | 18.851 | 16.873 | 67.727 | 64.737 | 61.667 | 1.117 |
| `CeCl3_crystal.poscar` | 21.327 | 21.066 | 58620 | 0 | 37.894 | 34.217 | 68.608 | 65.536 | 62.309 | 1.246 |
| `Fe3O4_magnetite_primitive.poscar` | 54.548 | 54.040 | 166416 | 0 | 164.085 | 147.616 | 200.795 | 187.135 | 177.204 | 3.451 |

## Exact Remaining Work Locations

1. Final H0 derivative kernel is still the largest Rust-side production bucket.
   - Call site: `h0_gradient_partial_for_range` calls `multipole_grad_cgto_h0_weighted_into` at `crates/tblite/src/xtb/h0.rs:3316`.
   - Kernel entry: `crates/tblite/src/integral/multipole_grad.rs:930`.
   - Current hot specialization: `multipole_grad_cgto_h0_weighted_spd_pair_into` at `crates/tblite/src/integral/multipole_grad.rs:1183`.
   - Measured work: 45,468-145,028 shell-pair kernel calls on heavy periodic fixtures; `kernel` is 61.7-177.2 ms while `contraction` is only 1.0-3.5 ms.
   - Interpretation: the patch removed most of the old derivative materialization/contraction waste. The remaining H0 derivative time is now primarily recurrence plus row-major transform work inside the weighted kernel, not density/potential contraction.

2. H0 forward setup is now all direct s/p/d, but it remains a real one-time setup bucket.
   - Offsite loop: `CoreHamiltonian::build_h0_dense_reference_impl`, `crates/tblite/src/xtb/h0.rs:2265-2424`.
   - Direct s/p/d worker: `accumulate_h0_shell_pair_direct_spd`, `crates/tblite/src/xtb/h0.rs:1039`.
   - Generic fallback: `multipole_cgto_into` plus `accumulate_h0_shell_pair_generic`, `crates/tblite/src/xtb/h0.rs:2388-2406`.
   - Measured work: heavy cases have 58,620-166,416 direct s/p/d shell pairs and exactly 0 generic pairs.
   - Interpretation: the remaining H0 forward bucket is not fallback/g-shell overhead. It is the direct s/p/d loop itself: primitive-pair recurrence, 10 Cartesian component buffers, spherical transform, and sparse/dense writes.

3. SCF heavy work is almost entirely the pure Rust generalized eigensolver.
   - Timing site: `crates/tblite/src/scf/driver.rs:514-535`.
   - Heavy periodic eigensolver solve totals: TiO2 2.769 ms, LaCl3 16.873 ms, CeCl3 34.217 ms, Fe3O4 147.616 ms.
   - Fe3O4 does 140 solves (`70` iterations x `2` spin channels), so solver time is expected to be a major bucket. This is not an external-LAPACK issue; keep optimizing the in-tree Rust reduction/eigensolver path.

4. RSS overhead is exact at process level, but current sparse instrumentation only explains a small part.
   - Measured process RSS deltas vs Fortran: TiO2 +4.281 MiB, LaCl3 +4.578 MiB, CeCl3 +7.156 MiB, Fe3O4 +6.641 MiB.
   - Sparse integral debug totals: TiO2 0.109 MiB, LaCl3 0.444 MiB, CeCl3 0.444 MiB, Fe3O4 0.685 MiB.
   - Sparse storage location: `SparseIntegralAccumulator` and shell-pair index tables at `crates/tblite/src/xtb/h0.rs:1248-1269`.
   - Dense always-live matrices in H0 setup: `overlap` and `hamiltonian` are allocated at `crates/tblite/src/xtb/h0.rs:2225-2232`.
   - Weighted H0 derivative workspace still allocates the legacy full buffers in `MultipoleGradH0Workspace::ensure_dims`, `crates/tblite/src/integral/multipole_grad.rs:404-417`, even though the weighted path reads only `stmp`, `dstmp`, and the first three `ddtmpi` blocks via `h0_weighted_component` at `crates/tblite/src/integral/multipole_grad.rs:359-363`.
   - Interpretation: sparse integrals are not the RSS root cause by themselves. The remaining RSS delta is distributed across dense `ndarray` matrices, wavefunction/SCF matrices, binary/runtime allocator overhead, and the over-wide H0 derivative workspace.

## What Changed vs Previous Diagnosis

- Heavy periodic wall time is now faster than Fortran for all four production gradient cases: TiO2 `0.729x`, LaCl3 `0.778x`, CeCl3 `0.839x`, Fe3O4 `0.912x`.
- H0 forward offsite time dropped from 43-129 ms to 21-54 ms.
- H0 derivative time dropped from 104-338 ms to 65-187 ms.
- H0 derivative contraction dropped from 5.9-21.5 ms to 1.0-3.5 ms, so contraction is no longer the main target.
- RSS remains higher, and the exact remaining measured overhead to attack is memory footprint rather than heavy periodic wall time.

## Next Work Proposal

1. Split `multipole_grad_cgto_h0_weighted_spd_pair_into` timing into recurrence vs transform vs final weighted write. The current `kernel` bucket is still too broad.
2. Add a weighted-only H0 derivative workspace that does not allocate `ddtmpj`, `dqtmpi`, `dqtmpj`, or unused `ddtmpi` blocks on the weighted path.
3. Reduce H0 forward temporary traffic in `accumulate_h0_shell_pair_direct_spd`: avoid clearing/transforming all 10 component buffers when a downstream path only needs overlap/H0 and sparse multipoles.
4. Add RSS accounting for SCF/wavefunction matrices so the remaining 4-7 MiB process RSS delta can be assigned rather than inferred.

## Raw Artifacts

- `reports/cli_parity_perf_matrix.md`
- `reports/cli_parity_perf_artifacts/manifest.json`
- `reports/perf_investigation/current_1c/TiO2_rutile.poscar.rust.grad.debug1c.log`
- `reports/perf_investigation/current_1c/LaCl3_crystal.poscar.rust.grad.debug1c.log`
- `reports/perf_investigation/current_1c/CeCl3_crystal.poscar.rust.grad.debug1c.log`
- `reports/perf_investigation/current_1c/Fe3O4_magnetite_primitive.poscar.rust.grad.debug1c.log`

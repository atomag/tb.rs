# CLI Parity + Perf Matrix (`tb run` vs `tblite run`)

- Rust binary: `target/release/tb`
- Fortran binary: `ref/tblite/build/app/tblite`
- Repeats per case: 3
- Cached artifacts: `reports/cli_parity_perf_artifacts_view_scratch_2026-05-28`
- Time tool: `/usr/bin/time -l`
- Threads: `OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1, NUMEXPR_NUM_THREADS=1, RAYON_NUM_THREADS=1, TB_H0_THREADS=1`
- Scope: production CLI path only, comparing `tb run` directly against `tblite run`
- Both sides are invoked with `--method gfn2 --guess sad --json <file> --grad <file> -s`, plus shared case-specific charge/spin overrides when required

## Summary

- Cases: 21 / 21 parity+perf runs completed with `ok` status.
- Time ratio Rust/Fortran: geomean `0.952`, median `1.072`, mean `0.994`.
- RSS ratio Rust/Fortran: mean `1.313`, median `1.318`; memory footprint remains higher on Rust even where time is faster.
- Fastest Rust cases are the heavier periodic systems: `LaCl3_crystal.poscar` `0.449x`, `TiO2_rutile.poscar` `0.457x`, `CeCl3_crystal.poscar` `0.504x`, and `Fe3O4_magnetite_primitive.poscar` `0.611x`.
- This 21-case matrix predates the targeted I9 selected-DSTEMR fallback cleanup below; in that snapshot the slowest Rust cases were fixed-overhead or eigensolver-heavy small systems: `I9_minus.xyz` `1.303x`, `SiH4.xyz` `1.217x`, `Xe.xyz` `1.214x`, `H4_square.xyz` `1.184x`.
- The targeted I9 energy-only run after the cleanup is now `0.84x` tblite wall time with constrained single-thread settings, while RSS remains `1.31x`.

## Hotspot Notes

- `I9_minus.xyz`: after the selected-DSTEMR cleanup below, SCF is still mostly `eigensolver.solve` (`~92%`), but the solve average is now `~1.09 ms` rather than `~10.7 ms`. The former hot spot was not `DLAR1V` itself; it was the clustered inverse-iteration completion fallback exhaustively trying all seeds/shifts after it already had a residual-tight vector.
- `Fe3O4_magnetite_primitive.poscar`: same shape as I9, with `eigensolver.solve` about 88% of SCF time over 174 solver calls. The useful work is still concentrated in tridiagonal reduction, divide-and-conquer, and reflector backtransform.
- `CeCl3.xyz`: the cost profile changes; `mixer.next` is about 53% of SCF time and `eigensolver.solve` about 41%. This is a mixer-history layout/dot-update problem more than an eigensolver problem.
- The direct active-orbital density experiment is intentionally off by default: it was slower in both I9 and CeCl3 due to scalar loop overhead and slightly changed the CeCl3 iteration trajectory. A real occupied-only solve needs true `RANGE='I'` support in `dsyevr`/`dstemr` before it is production-worthy.

## Targeted pure-Rust MRRR / `RANGE='I'` benchmark, 2026-05-28

This run uses the pure-Rust `sygvr` path with a DLARRE/DLARRV-style selected DSTEMR path: selected bisection scratch reuse, per-block root RRR metadata, Fortran-style quarter-point root-shift choice, signed tau retreat on element growth, and `DLAR1V` FP-vector construction from the shared root representation. Commands were energy-only CLI runs with `/usr/bin/time -l`; the high-resolution wall column below is measured around the command with `perf_counter` while RSS/instruction/cycle counters come from `/usr/bin/time -l`.

Internal `I9_minus.xyz` timing with `TB_DEBUG_SCF_TIMING=1 TB_DEBUG_EIGEN_TIMING=1`:

- Before this cleanup, I9 spent `~10.5 ms/solve` in selected `dsyevr`/`dstemr`; `TB_DEBUG_DSTEMR_TIMING` showed `~9.7 ms/solve` in the vector phase and only `~0.4 ms/solve` in bisection.
- The vector-phase excess came from `clustered_inverse_iteration_vector`: it was called only `~2.2` times per solve, but each call exhausted every seed and shift even after finding a good vector. The fix now accepts the first candidate whose tridiagonal residual is already below `1e-12 * scale`.
- After cleanup: SCF loop is `59.378 ms` for 51 iterations.
- Core `sygvr` average per solve at `n=81`: generalized reduction `0.139 ms`, selected `dsyevr`/`dstemr` `0.860 ms`, generalized backtransform `0.059 ms`.
- DSTEMR internal average per solve: selected bisection/DLARRE `0.405 ms`, vector construction `0.083 ms`, output copy `0.002 ms`; 48 root FP vectors are built, with `~2.2` clustered completion calls.

Follow-up cleanup, same date:

- Fortran `DSTEMR`/`DLARRE` keeps caller-owned workspace arrays across the solve, stores offdiagonal squares (`E2`), and uses looser selected-range bisection when vectors are requested because `DLARRV` can refine the eigenpairs. The Rust path now mirrors the low-risk parts: `SygvrSolver` reuses a `DsyevrScratch`, selected Sturm counts consume stored `E2`, selected vector roots use a stricter Fortran-style tolerance (`sqrt(eps) * 5e-8`, floored at `4eps`) instead of full `eps`, and output eigenvalues are recomputed from the tridiagonal Rayleigh quotient of the constructed vector.
- Final internal I9 timing over repeated debug runs: selected bisection/DLARRE is typically `0.37-0.38 ms/solve` after warmup, vector construction `0.11 ms/solve`, output copy `0.002 ms/solve`. Net `dsyevr` remains around `0.86-0.88 ms/solve`; the bisection reduction is partly offset by extra inverse-completion work from less exact starting roots.
- High-resolution I9 wall/RSS over 16 `/usr/bin/time -l` runs: Rust `0.0661 s` mean, `0.0661 s` median, `12.71 MiB` mean RSS; Fortran `tblite` `0.0782 s` mean, `0.0781 s` median, `9.72 MiB` mean RSS. Rust is `0.84x` wall time and `1.31x` RSS.
- RSS target note: stripping the Rust binary did not change resident memory. `tb --help` is only `~2.34 MiB`, but `tb run tests/parity_systems/H.xyz -s --solver sygvr` is already `~10.32 MiB` RSS versus `tblite` `~7.77 MiB`; therefore sub-`tblite` RSS for I9 cannot come from LAPACK scratch cleanup alone. The remaining RSS gap is mostly runtime/model/wavefunction baseline plus solver-output buffering, not selected bisection.

| Case | Rust command | Reference command | Rust real s | Reference real s | Notes |
| --- | --- | --- | ---: | ---: | --- |
| `I9_minus.xyz` | `tb --solver sygvr` selected `RANGE='I'` root RRR | `tblite --solver gvr` | mean `0.0669`, median `0.0673`, RSS `12.84 MiB` | mean `0.0793`, median `0.0784`, RSS `9.83 MiB` | Rust is now `0.84x` tblite wall time on this constrained-thread energy-only run, but still uses `1.31x` RSS and `1.68x` retired instructions. |
| `I9_minus.xyz` | `TB_DSTEMR_DISABLE_ROOT_RRR=1 tb --solver sygvr` | n/a | 0.62-0.63 | n/a | Old per-eigenvalue shifted representation path. |
| `I9_minus.xyz` | `TB_DISABLE_RANGE_I_SCF=1 tb --solver sygvr` full spectrum | n/a | 1.37 | n/a | True selected range remains the largest cut vs full Rust spectrum. |
| `CeCl3.xyz` | `tb --solver sygvr` | `tblite --solver gvr` | 0.15 | 0.36 | Rust is faster here; the profile is split between eigensolver and mixer-history work. |
| `TiO2_rutile.poscar` | `tb --solver sygvr` | `tblite --solver gvr` | 0.05 | 0.05 | Rough parity in this short energy-only run. |
| `LaCl3_crystal.poscar` | `tb --solver sygvr` | `tblite --solver gvr` | 0.07 | 0.07 | Rough parity in this short energy-only run. |

| Fixture | Energy Delta (Ha) | Max Grad Delta | Max Stress Delta | Rust Time s | Fortran Time s | Rust RSS MiB | Fortran RSS MiB | Time Ratio R/F | RSS Ratio R/F | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 07-mb33.xyz | -1.421085471520e-14 | 7.042977312466e-16 | 2.029626466893e-15 | 0.019750 | 0.018586 | 12.64 | 9.77 | 1.063 | 1.294 | ok |
| BF3.xyz | -1.421085471520e-14 | 9.131150696673e-16 | 2.155393918901e-15 | 0.007958 | 0.007303 | 10.95 | 8.31 | 1.090 | 1.318 | ok |
| CO2.xyz | -1.776356839400e-15 | 1.290708377022e-15 | 2.645031619366e-16 | 0.007929 | 0.007395 | 10.83 | 8.23 | 1.072 | 1.315 | ok |
| CeCl3.xyz | -5.329070518201e-15 | 5.742325885627e-10 | 6.584078449112e-09 | 0.142022 | 0.147106 | 14.11 | 13.55 | 0.965 | 1.042 | ok |
| CeCl3_crystal.poscar | +1.065814103640e-14 | 4.835815775595e-12 | 3.248143420898e-11 | 0.098208 | 0.194914 | 14.81 | 10.77 | 0.504 | 1.376 | ok |
| Fe3O4_magnetite_primitive.poscar | +3.552713678801e-14 | 5.187517082561e-13 | 1.339017785540e-11 | 0.416408 | 0.681155 | 18.39 | 12.31 | 0.611 | 1.494 | ok |
| H.xyz | +5.551115123126e-17 | 0.000000000000e+00 | 0.000000000000e+00 | 0.007519 | 0.006552 | 10.39 | 7.92 | 1.148 | 1.312 | ok |
| H2O_plus.xyz | +6.217248937901e-15 | 4.024558464266e-16 | 8.881784197001e-16 | 0.007877 | 0.006903 | 10.72 | 8.11 | 1.141 | 1.322 | ok |
| H4_square.xyz | +7.771561172376e-15 | 8.478966227049e-12 | 2.823261156110e-11 | 0.007638 | 0.006451 | 10.62 | 7.98 | 1.184 | 1.331 | ok |
| I2.xyz | -6.217248937901e-15 | 5.186823193171e-16 | 2.563053935756e-15 | 0.007999 | 0.007317 | 10.84 | 8.23 | 1.093 | 1.317 | ok |
| I9_minus.xyz | -7.105427357601e-15 | 6.819128595126e-13 | 1.380007219609e-12 | 0.060475 | 0.046396 | 13.19 | 10.31 | 1.303 | 1.279 | ok |
| KMnO4.xyz | -2.131628207280e-14 | 1.247886724509e-10 | 5.878588726915e-10 | 0.010024 | 0.009477 | 11.42 | 8.84 | 1.058 | 1.292 | ok |
| LaCl3.xyz | +2.664535259100e-14 | 5.386858493994e-16 | 3.673276960381e-15 | 0.010639 | 0.010589 | 11.33 | 8.95 | 1.005 | 1.265 | ok |
| LaCl3_crystal.poscar | +2.842170943040e-14 | 1.637976976276e-10 | 2.653855704637e-08 | 0.082090 | 0.182866 | 13.88 | 10.28 | 0.449 | 1.350 | ok |
| LuF3.xyz | +1.776356839400e-15 | 2.636635062683e-16 | 1.054711873394e-15 | 0.008463 | 0.007835 | 11.08 | 8.44 | 1.080 | 1.313 | ok |
| NH4_plus.xyz | +1.776356839400e-15 | 1.484002246245e-16 | 2.636779683485e-16 | 0.008056 | 0.007256 | 10.81 | 8.17 | 1.110 | 1.323 | ok |
| NO3_minus.xyz | +3.552713678801e-15 | 8.702285739379e-16 | 1.231653667944e-15 | 0.008315 | 0.007846 | 10.95 | 8.28 | 1.060 | 1.323 | ok |
| SiH4.xyz | +8.881784197001e-16 | 3.027561255788e-16 | 4.718447854657e-16 | 0.008062 | 0.006626 | 10.88 | 8.23 | 1.217 | 1.321 | ok |
| TiO2_rutile.poscar | +7.105427357601e-15 | 3.756414967276e-09 | 1.650605291337e-08 | 0.087934 | 0.192577 | 13.20 | 9.69 | 0.457 | 1.363 | ok |
| Xe.xyz | -4.440892098501e-16 | 0.000000000000e+00 | 0.000000000000e+00 | 0.007498 | 0.006177 | 10.44 | 7.92 | 1.214 | 1.318 | ok |
| XeF2.xyz | -5.329070518201e-15 | 4.842638904904e-16 | 4.189357194484e-16 | 0.007954 | 0.007504 | 10.84 | 8.30 | 1.060 | 1.307 | ok |

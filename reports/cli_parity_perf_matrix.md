# CLI Parity + Perf Matrix (`tb run` vs `tblite run`)

- Rust binary: `target/release/tb`
- Fortran binary: `ref/tblite/build/app/tblite`
- Repeats per case: 5
- Cached artifacts: `tmp/paper_bench`
- Time tool: `/usr/bin/time -l`
- Threads: `OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1, NUMEXPR_NUM_THREADS=1, TB_THREADS=1`
- Scope: production CLI path only, comparing `tb run` directly against `tblite run`
- Both sides are invoked with `--method gfn2 --guess sad --json <file> --grad <file> -s`, plus shared case-specific charge/spin overrides when required

| Fixture | Energy Delta (Ha) | Max Grad Delta | Max Stress Delta | Rust Time s | Fortran Time s | Rust RSS MiB | Fortran RSS MiB | Time Ratio R/F | RSS Ratio R/F | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 07-mb33.xyz | +7.105427357601e-15 | 7.433290094561e-16 | 1.023486850826e-15 | 0.014548 | 0.018239 | 10.30 | 9.78 | 0.798 | 1.053 | ok |
| KMnO4.xyz | -1.065814103640e-14 | 1.189243738209e-10 | 3.817964278063e-10 | 0.008107 | 0.010554 | 9.02 | 8.91 | 0.768 | 1.012 | ok |
| Fe3O4_magnetite_primitive.poscar | +9.367772905478e-05 | 8.830750633477e-04 | 4.685672437454e-01 | 0.220500 | 0.632929 | 14.83 | 12.02 | 0.348 | 1.234 | ok |
| TiO2_rutile.poscar | -5.398922627166e-02 | 2.928236351527e-02 | 6.037529962023e-01 | 0.056780 | 0.185652 | 10.38 | 9.77 | 0.306 | 1.062 | ok |
| LaCl3_crystal.poscar | +8.587572336083e-05 | 3.566125649382e-03 | 5.342193424349e-01 | 0.045517 | 0.170337 | 10.72 | 10.28 | 0.267 | 1.043 | ok |
| MnO2_pyrolusite.poscar | -1.078770968809e-02 | 2.358274905330e-02 | 4.401315129388e-01 | 0.064555 | 0.201805 | 10.33 | 9.78 | 0.320 | 1.056 | ok |
| NaCoO2_layered.poscar | -1.224299265456e-03 | 6.048268449757e-03 | 1.020303317823e+00 | 0.136571 | 0.376969 | 11.67 | 10.42 | 0.362 | 1.120 | ok |

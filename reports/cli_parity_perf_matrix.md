# CLI Parity + Perf Matrix (`tb run` vs `tblite run`)

- Rust binary: `target/release/tb`
- Fortran binary: `ref/tblite/build/app/tblite`
- Repeats per case: 5
- Cached artifacts: `reports/cli_parity_perf_artifacts`
- Time tool: `/usr/bin/time -l`
- Threads: `OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1, NUMEXPR_NUM_THREADS=1, RAYON_NUM_THREADS=1, TB_H0_THREADS=1`
- Scope: production CLI path only, comparing `tb run` directly against `tblite run`
- Both sides are invoked with `--method gfn2 --guess sad --json <file> --grad <file> -s`, plus shared case-specific charge/spin overrides when required

| Fixture | Energy Delta (Ha) | Max Grad Delta | Max Stress Delta | Rust Time s | Fortran Time s | Rust RSS MiB | Fortran RSS MiB | Time Ratio R/F | RSS Ratio R/F | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Fe3O4_magnetite_primitive.poscar | -1.421085471520e-14 | 1.564165463819e-13 | 4.508393658398e-12 | 0.241866 | 0.646417 | 12.64 | 12.19 | 0.374 | 1.037 | ok |
| TiO2_rutile.poscar | -3.552713678801e-15 | 1.396631199579e-09 | 2.240943486331e-08 | 0.054738 | 0.186600 | 9.06 | 9.67 | 0.293 | 0.937 | ok |
| LaCl3_crystal.poscar | +3.552713678801e-15 | 1.561253782506e-10 | 1.468479837730e-08 | 0.047408 | 0.175985 | 9.78 | 10.28 | 0.269 | 0.951 | ok |

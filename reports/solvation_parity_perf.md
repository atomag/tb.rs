# Solvation Fixture Parity + Performance

- Rust command: `cargo test -p tblite --test solvation_parity test_solvation_fortran_parity_against_checked_in_fixtures -- --nocapture`
- Fortran generator: `python3 scripts/generate_solvation_parity_fixtures.py --tblite-bin /Users/boyu/code/ctb.rs/ref/tblite/build/app/tblite --output-dir /Users/boyu/code/ctb.rs/reports/solvation_parity_perf_artifacts/fortran_generated --accuracy 0.001`
- Cached artifacts: `reports/solvation_parity_perf_artifacts`
- Repeats per suite command: `1`
- Accuracy factor: `0.001`
- Time tool: `/usr/bin/time -l`
- Rust parity is checked by the solvation fixture test against checked-in Fortran fixtures.
- Fortran parity is refreshed by regenerating all solvation fixture JSON into the artifact cache and comparing it with the checked-in cache.

| Suite | Status | Time s | Max RSS MiB |
| --- | --- | ---: | ---: |
| Rust solvation parity test | pass | 36.7503 | 44.78 |
| Fortran fixture regeneration | pass | 0.5024 | 21.58 |

| Fixture | Live Fortran vs Checked Cache Max Abs Delta | Live Fixture |
| --- | ---: | --- |
| 01e-gfn2xtb-solv | 7.105e-15 | `reports/solvation_parity_perf_artifacts/fortran_generated/01e-gfn2xtb-solv.json` |
| 02e-gfn2xtb-solv | 4.263e-14 | `reports/solvation_parity_perf_artifacts/fortran_generated/02e-gfn2xtb-solv.json` |
| 03e-gfn2xtb-solv | 1.421e-14 | `reports/solvation_parity_perf_artifacts/fortran_generated/03e-gfn2xtb-solv.json` |
| 04e-gfn2xtb-solv | 1.421e-14 | `reports/solvation_parity_perf_artifacts/fortran_generated/04e-gfn2xtb-solv.json` |
| 05e-gfn2xtb-solv | 2.842e-14 | `reports/solvation_parity_perf_artifacts/fortran_generated/05e-gfn2xtb-solv.json` |
| bf3_gfn2_cpcm_water | 8.882e-15 | `reports/solvation_parity_perf_artifacts/fortran_generated/bf3_gfn2_cpcm_water.json` |
| h2o_plus_gfn2_cpcm_water | 2.776e-17 | `reports/solvation_parity_perf_artifacts/fortran_generated/h2o_plus_gfn2_cpcm_water.json` |
| h4_square_gfn2_alpb_water_reference | 6.939e-18 | `reports/solvation_parity_perf_artifacts/fortran_generated/h4_square_gfn2_alpb_water_reference.json` |
| i2_gfn2_gbsa_water_reference | 5.329e-15 | `reports/solvation_parity_perf_artifacts/fortran_generated/i2_gfn2_gbsa_water_reference.json` |
| kmno4_gfn2_gbsa_water_reference | 2.402e-10 | `reports/solvation_parity_perf_artifacts/fortran_generated/kmno4_gfn2_gbsa_water_reference.json` |
| lacl3_gfn2_cpcm_water | 2.309e-14 | `reports/solvation_parity_perf_artifacts/fortran_generated/lacl3_gfn2_cpcm_water.json` |
| luf3_gfn2_cpcm_water | 8.882e-15 | `reports/solvation_parity_perf_artifacts/fortran_generated/luf3_gfn2_cpcm_water.json` |
| nh4_plus_gfn2_alpb_water_reference | 5.551e-17 | `reports/solvation_parity_perf_artifacts/fortran_generated/nh4_plus_gfn2_alpb_water_reference.json` |
| nh4_plus_gfn2_cpcm_water | 5.551e-17 | `reports/solvation_parity_perf_artifacts/fortran_generated/nh4_plus_gfn2_cpcm_water.json` |
| no3_minus_gfn2_cpcm_water | 1.776e-15 | `reports/solvation_parity_perf_artifacts/fortran_generated/no3_minus_gfn2_cpcm_water.json` |
| no3_minus_gfn2_gbsa_water_reference | 5.329e-15 | `reports/solvation_parity_perf_artifacts/fortran_generated/no3_minus_gfn2_gbsa_water_reference.json` |
| xef2_gfn2_cpcm_water | 3.553e-15 | `reports/solvation_parity_perf_artifacts/fortran_generated/xef2_gfn2_cpcm_water.json` |

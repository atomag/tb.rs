# tblite Fixture Parity + Performance

- JSON data: `reports/tblite_fixture_parity.json`
- Rust binary: `target/release/parity_properties`
- Fortran binary: `ref/tblite/build/app/tblite run`
- Repeats per case: `3`
- Accuracy factor: `0.001`
- Per-atom fail tolerance: `1.0e-08`
- Time tool: `/usr/bin/time -l`
- Threads: `OMP_NUM_THREADS=1` on both sides
- Scope: GFN2, SAD guess, gradients/virials enabled

| Fixture | Status | dE (Ha) | max|dF| | max|dV| | Rust iter | Rust time s | Fortran time s | Time R/F | Rust RSS MiB | Fortran RSS MiB | RSS R/F |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| validation/01_h3+ | pass | -6.661338147751e-16 | 1.110223024625e-16 | 1.665334536938e-16 | 4 | 0.0081 | 0.0071 | 1.139 | 10.23 | 8.00 | 1.279 |
| validation/02_heada | pass | 5.684341886081e-14 | 1.082033768141e-15 | 1.550615105067e-14 | 12 | 0.0155 | 0.0147 | 1.051 | 14.80 | 9.89 | 1.496 |
| validation/03_etlicl- | pass | 1.421085471520e-14 | 6.696032617270e-16 | 3.134645321090e-15 | 17 | 0.0094 | 0.0096 | 0.974 | 11.55 | 8.73 | 1.322 |
| validation/04_nebeo | pass | -1.598721155460e-14 | 4.787836793696e-16 | 1.887379141863e-15 | 17 | 0.0090 | 0.0084 | 1.062 | 10.78 | 8.38 | 1.287 |
| validation/05_b3o3me3 | pass | 3.197442310920e-14 | 9.922618282587e-16 | 3.233524559221e-15 | 14 | 0.0137 | 0.0128 | 1.070 | 12.98 | 9.16 | 1.418 |
| validation/06_bic221 | pass | 3.907985046681e-14 | 9.431691538886e-15 | 2.914335439641e-15 | 12 | 0.0112 | 0.0105 | 1.069 | 12.48 | 8.92 | 1.399 |
| validation/07_bipyrrol | pass | 7.105427357601e-15 | 1.557006260033e-12 | 4.912736883966e-15 | 16 | 0.0162 | 0.0142 | 1.138 | 13.41 | 9.41 | 1.425 |
| validation/08_ketene | pass | -3.552713678801e-15 | 1.040834085586e-15 | 3.122502256758e-15 | 13 | 0.0078 | 0.0071 | 1.097 | 11.03 | 8.34 | 1.322 |
| validation/09_fccf | pass | -3.552713678801e-15 | 3.902919654131e-13 | 6.730727086790e-16 | 10 | 0.0081 | 0.0075 | 1.077 | 10.75 | 8.31 | 1.293 |
| validation/10_nenacl | pass | 5.329070518201e-15 | 7.634518017774e-15 | 3.974598428158e-14 | 17 | 0.0087 | 0.0086 | 1.012 | 10.95 | 8.45 | 1.296 |
| validation/11_crown6+ | pass | -1.264766069653e-12 | 1.065120214250e-15 | 1.997013665545e-14 | 14 | 0.0450 | 0.0303 | 1.485 | 17.44 | 11.69 | 1.492 |
| validation/12_mgcl2h2o2 | pass | 0.000000000000e+00 | 1.742204470967e-15 | 8.611167334749e-15 | 19 | 0.0106 | 0.0098 | 1.085 | 11.59 | 8.78 | 1.320 |
| validation/13_al3n3h6 | pass | -1.776356839400e-15 | 9.181479361520e-14 | 5.958324111877e-13 | 17 | 0.0141 | 0.0132 | 1.062 | 12.64 | 9.17 | 1.378 |
| validation/14_sif5- | pass | 1.776356839400e-14 | 1.017145569075e-15 | 4.350686477750e-15 | 15 | 0.0097 | 0.0098 | 0.990 | 11.61 | 8.70 | 1.334 |
| validation/15_ylid | pass | -4.440892098501e-15 | 4.760224190797e-16 | 1.165734175856e-15 | 14 | 0.0088 | 0.0085 | 1.036 | 11.20 | 8.47 | 1.323 |
| validation/16_fshsf2 | pass | -2.131628207280e-14 | 1.072059108154e-15 | 2.472848315005e-15 | 16 | 0.0107 | 0.0099 | 1.078 | 11.62 | 8.77 | 1.326 |
| validation/17_c6cl6 | pass | -7.105427357601e-15 | 2.885539029940e-14 | 5.551115123126e-15 | 10 | 0.0204 | 0.0174 | 1.176 | 13.77 | 10.20 | 1.349 |
| validation/18_nebz | pass | -3.197442310920e-14 | 5.663004787326e-15 | 3.094746681143e-15 | 10 | 0.0106 | 0.0106 | 1.004 | 12.45 | 9.06 | 1.374 |
| validation/19_knapht+ | pass | 2.486899575160e-14 | 2.368764906446e-15 | 1.229060797427e-14 | 19 | 0.0175 | 0.0150 | 1.164 | 13.41 | 9.45 | 1.418 |
| validation/20_cacp2 | pass | -9.592326932761e-14 | 4.406652126532e-12 | 4.605874015517e-11 | 22 | 0.0215 | 0.0187 | 1.149 | 14.03 | 10.03 | 1.399 |
| cli/01b-gfn2xtb | pass | -7.105427357601e-15 | 1.094610513341e-15 | 3.795574965437e-15 | 16 | 0.0167 | 0.0150 | 1.117 | 13.67 | 9.42 | 1.451 |
| cli/02b-gfn2xtb | pass | 1.492139745096e-13 | 1.007223818239e-15 | 2.325917236590e-14 | 18 | 0.0465 | 0.0313 | 1.486 | 17.03 | 11.31 | 1.506 |
| cli/03b-gfn2xtb | pass | 4.263256414561e-14 | 1.155325835001e-15 | 1.602884491803e-15 | 17 | 0.0191 | 0.0173 | 1.104 | 13.73 | 9.67 | 1.420 |
| cli/04b-gfn2xtb-spin | pass | 4.263256414561e-14 | 7.945033519974e-16 | 3.309852392164e-15 | 17 | 0.0267 | 0.0218 | 1.223 | 15.58 | 9.94 | 1.568 |
| cli/06a-ammonia-tmol | pass | -1.065814103640e-14 | 7.788908407136e-16 | 2.035871471406e-14 | 11 | 0.1753 | 0.3129 | 0.560 | 13.08 | 9.12 | 1.433 |

Unsupported tblite CLI fixtures:

- `cli/02b-gfn2xtb-ceh-guess`: Rust parity fixture path does not currently expose tblite's CEH initial guess; the runner uses a SAD-normalized comparison for cli/02b-gfn2xtb (`/Users/boyu/code/ctb.rs/ref/tblite/test/cli/02-trp-xao.mol`)
- `cli/04a-gfn1xtb-gen`: Rust mctc reader does not currently support DFTB+ GEN input (`/Users/boyu/code/ctb.rs/ref/tblite/test/cli/04-val-xaj.gen`)
- `cli/05b-gfn2xtb-qchem`: Rust mctc reader does not currently support the qchem fixture format (`/Users/boyu/code/ctb.rs/ref/tblite/test/cli/05-met-xbf.qchem`)

Case notes:

- `cli/01b-gfn2xtb`: tblite CLI XYZ input
- `cli/02b-gfn2xtb`: tblite CLI MOL input; upstream CEH guess is not used
- `cli/03b-gfn2xtb`: tblite CLI SDF input
- `cli/04b-gfn2xtb-spin`: tblite CLI spin-polarized SDF input
- `cli/06a-ammonia-tmol`: tblite CLI Turbomole input, exercised with GFN2

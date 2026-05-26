# tblite Fixture Parity + Performance

- JSON data: `reports/tblite_fixture_parity.json`
- Rust binary: `target/release/parity_properties`
- Fortran binary: `ref/tblite/build/app/tblite run`
- Repeats per case: `1`
- Per-atom fail tolerance: `1.0e-08`
- Time tool: `/usr/bin/time -l`
- Threads: `OMP_NUM_THREADS=1` on both sides
- Scope: GFN2, SAD guess, gradients/virials enabled

| Fixture | Status | dE (Ha) | max|dF| | max|dV| | Rust iter | Rust time s | Fortran time s | Time R/F | Rust RSS MiB | Fortran RSS MiB | RSS R/F |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| validation/01_h3+ | pass | 3.330669073875e-16 | 1.110223024625e-16 | 2.359223927328e-16 | 3 | 0.3303 | 0.0072 | 45.839 | 10.25 | 7.98 | 1.284 |
| validation/02_heada | fail | 6.126654739091e-11 | 4.295506948531e-07 | 6.354698320909e-06 | 9 | 0.0146 | 0.0138 | 1.059 | 14.80 | 9.91 | 1.494 |
| validation/03_etlicl- | pass | 0.000000000000e+00 | 1.544771255357e-15 | 3.321128094758e-15 | 12 | 0.0088 | 0.0084 | 1.047 | 11.53 | 8.69 | 1.327 |
| validation/04_nebeo | fail | -1.113823699939e-09 | 6.972139549172e-07 | 1.901085818948e-06 | 21 | 0.0077 | 0.0077 | 1.007 | 11.16 | 8.33 | 1.340 |
| validation/05_b3o3me3 | fail | 9.180212146020e-11 | 2.956979473581e-06 | 1.881512046153e-05 | 12 | 0.0122 | 0.0113 | 1.081 | 13.16 | 9.17 | 1.434 |
| validation/06_bic221 | fail | -2.232027895843e-10 | 9.816159971584e-07 | 4.981659631337e-06 | 9 | 0.0105 | 0.0100 | 1.046 | 12.78 | 8.86 | 1.443 |
| validation/07_bipyrrol | fail | 1.416822215106e-11 | 3.311755115502e-06 | 4.264112329788e-06 | 12 | 0.0151 | 0.0132 | 1.146 | 13.67 | 9.52 | 1.437 |
| validation/08_ketene | fail | 2.353424122248e-10 | 8.538603677458e-06 | 4.458856000367e-06 | 10 | 0.0081 | 0.0078 | 1.040 | 10.89 | 8.33 | 1.308 |
| validation/09_fccf | fail | -3.047162522307e-11 | 1.570734340442e-07 | 7.227030402769e-07 | 8 | 0.0081 | 0.0077 | 1.047 | 10.80 | 8.28 | 1.304 |
| validation/10_nenacl | fail | -3.423377137324e-10 | 1.208316354962e-06 | 6.359699167791e-06 | 16 | 0.0090 | 0.0084 | 1.076 | 11.00 | 8.39 | 1.311 |
| validation/11_crown6+ | pass | -5.400124791777e-13 | 8.795048023202e-16 | 1.672273430842e-14 | 10 | 0.0347 | 0.0250 | 1.387 | 17.67 | 11.52 | 1.535 |
| validation/12_mgcl2h2o2 | fail | -6.218670023372e-10 | 2.281662647208e-06 | 1.269695277936e-05 | 16 | 0.0099 | 0.0096 | 1.028 | 11.70 | 8.88 | 1.319 |
| validation/13_al3n3h6 | fail | -2.813393962242e-10 | 6.925078454081e-07 | 3.345103221572e-07 | 15 | 0.0133 | 0.0115 | 1.152 | 12.83 | 9.06 | 1.416 |
| validation/14_sif5- | pass | 2.486899575160e-14 | 4.874572967495e-16 | 2.026157019941e-15 | 11 | 0.0091 | 0.0086 | 1.051 | 11.53 | 8.69 | 1.327 |
| validation/15_ylid | fail | -2.741806781614e-11 | 3.295062285307e-06 | 4.212854817769e-06 | 11 | 0.0081 | 0.0080 | 1.005 | 11.23 | 8.45 | 1.329 |
| validation/16_fshsf2 | fail | -7.717915195826e-11 | 3.949647865039e-06 | 5.426377840803e-06 | 12 | 0.0095 | 0.0089 | 1.067 | 11.55 | 8.73 | 1.322 |
| validation/17_c6cl6 | fail | 1.300293206441e-11 | 4.875393974668e-07 | 9.279783345362e-07 | 8 | 0.0181 | 0.0161 | 1.123 | 13.77 | 10.09 | 1.364 |
| validation/18_nebz | fail | 6.683364972560e-11 | 8.184298926506e-08 | 1.633686374652e-06 | 8 | 0.0104 | 0.0094 | 1.107 | 12.44 | 8.94 | 1.392 |
| validation/19_knapht+ | pass | 5.329070518201e-14 | 8.156452943608e-16 | 1.118549697310e-14 | 15 | 0.0153 | 0.0139 | 1.101 | 13.45 | 9.52 | 1.414 |
| validation/20_cacp2 | fail | 4.448601487184e-10 | 2.579789507937e-07 | 5.985479215515e-06 | 22 | 0.0218 | 0.0170 | 1.277 | 14.56 | 9.80 | 1.486 |
| cli/01b-gfn2xtb | fail | 5.595246932444e-09 | 1.622080966792e-05 | 3.725253488194e-05 | 11 | 0.0140 | 0.0133 | 1.052 | 13.86 | 9.52 | 1.456 |
| cli/02b-gfn2xtb | fail | 2.289795020260e-10 | 4.980830888368e-06 | 1.337490565068e-05 | 12 | 0.0347 | 0.0255 | 1.363 | 17.80 | 11.17 | 1.593 |
| cli/03b-gfn2xtb | fail | 1.395257243075e-09 | 3.986773045214e-06 | 1.770279694814e-05 | 12 | 0.0162 | 0.0143 | 1.138 | 14.52 | 9.64 | 1.506 |
| cli/04b-gfn2xtb-spin | fail | -1.941771188285e-10 | 3.836433602515e-06 | 1.519602218635e-05 | 11 | 0.0206 | 0.0165 | 1.250 | 15.92 | 9.95 | 1.600 |
| cli/06a-ammonia-tmol | fail | 6.424372145375e-11 | 7.650895751882e-08 | 1.123128445829e-06 | 8 | 0.1802 | 0.3120 | 0.578 | 13.19 | 9.16 | 1.440 |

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

Failures:

- `validation/02_heada` failed gate: |dE|/atom=2.269e-12, max|dF|/atom=1.591e-08, max|dV|/atom=2.354e-07, converged=True
- `validation/04_nebeo` failed gate: |dE|/atom=3.713e-10, max|dF|/atom=2.324e-07, max|dV|/atom=6.337e-07, converged=True
- `validation/05_b3o3me3` failed gate: |dE|/atom=5.100e-12, max|dF|/atom=1.643e-07, max|dV|/atom=1.045e-06, converged=True
- `validation/06_bic221` failed gate: |dE|/atom=1.488e-11, max|dF|/atom=6.544e-08, max|dV|/atom=3.321e-07, converged=True
- `validation/07_bipyrrol` failed gate: |dE|/atom=7.871e-13, max|dF|/atom=1.840e-07, max|dV|/atom=2.369e-07, converged=True
- `validation/08_ketene` failed gate: |dE|/atom=4.707e-11, max|dF|/atom=1.708e-06, max|dV|/atom=8.918e-07, converged=True
- `validation/09_fccf` failed gate: |dE|/atom=7.618e-12, max|dF|/atom=3.927e-08, max|dV|/atom=1.807e-07, converged=True
- `validation/10_nenacl` failed gate: |dE|/atom=1.141e-10, max|dF|/atom=4.028e-07, max|dV|/atom=2.120e-06, converged=True
- `validation/12_mgcl2h2o2` failed gate: |dE|/atom=6.910e-11, max|dF|/atom=2.535e-07, max|dV|/atom=1.411e-06, converged=True
- `validation/13_al3n3h6` failed gate: |dE|/atom=2.344e-11, max|dF|/atom=5.771e-08, max|dV|/atom=2.788e-08, converged=True
- `validation/15_ylid` failed gate: |dE|/atom=3.917e-12, max|dF|/atom=4.707e-07, max|dV|/atom=6.018e-07, converged=True
- `validation/16_fshsf2` failed gate: |dE|/atom=1.286e-11, max|dF|/atom=6.583e-07, max|dV|/atom=9.044e-07, converged=True
- `validation/17_c6cl6` failed gate: |dE|/atom=1.084e-12, max|dF|/atom=4.063e-08, max|dV|/atom=7.733e-08, converged=True
- `validation/18_nebz` failed gate: |dE|/atom=5.141e-12, max|dF|/atom=6.296e-09, max|dV|/atom=1.257e-07, converged=True
- `validation/20_cacp2` failed gate: |dE|/atom=2.118e-11, max|dF|/atom=1.228e-08, max|dV|/atom=2.850e-07, converged=True
- `cli/01b-gfn2xtb` failed gate: |dE|/atom=2.543e-10, max|dF|/atom=7.373e-07, max|dV|/atom=1.693e-06, converged=True
- `cli/02b-gfn2xtb` failed gate: |dE|/atom=6.361e-12, max|dF|/atom=1.384e-07, max|dV|/atom=3.715e-07, converged=True
- `cli/03b-gfn2xtb` failed gate: |dE|/atom=6.066e-11, max|dF|/atom=1.733e-07, max|dV|/atom=7.697e-07, converged=True
- `cli/04b-gfn2xtb-spin` failed gate: |dE|/atom=8.442e-12, max|dF|/atom=1.668e-07, max|dV|/atom=6.607e-07, converged=True
- `cli/06a-ammonia-tmol` failed gate: |dE|/atom=4.015e-12, max|dF|/atom=4.782e-09, max|dV|/atom=7.020e-08, converged=True

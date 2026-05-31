# tblite Fixture Parity + Performance

- JSON data: `reports/tblite_fixture_parity.json`
- Rust binary: `target/release/parity_properties`
- Fortran binary: `ref/tblite/build/app/tblite run`
- Repeats per case: `1`
- Accuracy factor: `0.001`
- Per-atom fail tolerance: `1.0e-08`
- Time tool: `/usr/bin/time -l`
- Threads: `OMP_NUM_THREADS=1` on both sides
- Scope: GFN2, case-specific initial guess, gradients/virials enabled

| Fixture | Status | dE (Ha) | max|dF| | max|dV| | Rust iter | Rust time s | Fortran time s | Time R/F | Rust RSS MiB | Fortran RSS MiB | RSS R/F |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| validation/01_h3+ | pass | -6.661338147751e-16 | 1.110223024625e-16 | 1.665334536938e-16 | 4 | 0.3255 | 0.0069 | 46.852 | 6.67 | 8.05 | 0.829 |
| validation/02_heada | pass | 4.973799150321e-14 | 1.066421256857e-15 | 1.447182217812e-14 | 12 | 0.0107 | 0.0138 | 0.780 | 9.12 | 9.95 | 0.917 |
| validation/03_etlicl- | pass | 1.065814103640e-14 | 9.827208491409e-16 | 2.624636619153e-15 | 17 | 0.0066 | 0.0083 | 0.800 | 7.55 | 8.72 | 0.866 |
| validation/04_nebeo | pass | -1.243449787580e-14 | 1.644517855226e-15 | 7.632783294298e-15 | 17 | 0.0059 | 0.0071 | 0.835 | 7.03 | 8.33 | 0.844 |
| validation/05_b3o3me3 | pass | 4.263256414561e-14 | 1.108488301149e-15 | 2.541369892306e-15 | 14 | 0.0088 | 0.0114 | 0.775 | 8.31 | 9.12 | 0.911 |
| validation/06_bic221 | pass | 2.842170943040e-14 | 7.910339050454e-15 | 3.802513859341e-15 | 12 | 0.0074 | 0.0094 | 0.787 | 7.97 | 8.95 | 0.890 |
| validation/07_bipyrrol | pass | -7.815970093361e-14 | 1.432826080006e-12 | 8.493206138382e-15 | 16 | 0.0105 | 0.0134 | 0.784 | 8.48 | 9.41 | 0.902 |
| validation/08_ketene | pass | -5.329070518201e-15 | 1.630640067418e-15 | 7.285838599103e-16 | 13 | 0.0059 | 0.0067 | 0.889 | 7.17 | 8.36 | 0.858 |
| validation/09_fccf | pass | 3.552713678801e-15 | 3.064909437356e-14 | 1.984523656517e-15 | 10 | 0.0054 | 0.0065 | 0.829 | 7.09 | 8.31 | 0.853 |
| validation/10_nenacl | pass | 3.552713678801e-15 | 2.853620117982e-15 | 1.410677130664e-14 | 17 | 0.0056 | 0.0073 | 0.764 | 7.17 | 8.45 | 0.848 |
| validation/11_crown6+ | pass | -1.186606368719e-12 | 9.679756995951e-16 | 1.834643548193e-14 | 14 | 0.0235 | 0.0276 | 0.851 | 10.92 | 11.62 | 0.940 |
| validation/12_mgcl2h2o2 | pass | 7.105427357601e-15 | 3.012184685708e-16 | 1.679212324746e-15 | 19 | 0.0071 | 0.0085 | 0.832 | 7.61 | 8.78 | 0.867 |
| validation/13_al3n3h6 | pass | 2.842170943040e-14 | 3.769814321819e-14 | 3.062793074715e-13 | 17 | 0.0086 | 0.0115 | 0.746 | 7.98 | 9.11 | 0.877 |
| validation/14_sif5- | pass | 2.486899575160e-14 | 1.039099362110e-15 | 6.855627177060e-15 | 15 | 0.0066 | 0.0079 | 0.836 | 7.53 | 8.75 | 0.861 |
| validation/15_ylid | pass | -4.440892098501e-15 | 4.514617846230e-16 | 1.609823385706e-15 | 14 | 0.0060 | 0.0070 | 0.857 | 7.17 | 8.47 | 0.847 |
| validation/16_fshsf2 | pass | -2.131628207280e-14 | 1.116294556791e-15 | 2.118531045037e-15 | 16 | 0.0069 | 0.0082 | 0.849 | 7.45 | 8.73 | 0.853 |
| validation/17_c6cl6 | pass | -4.263256414561e-14 | 2.454460246160e-14 | 9.749701295218e-15 | 10 | 0.0116 | 0.0155 | 0.751 | 8.89 | 10.03 | 0.886 |
| validation/18_nebz | pass | -2.486899575160e-14 | 9.290745256463e-15 | 1.790234627208e-15 | 10 | 0.0072 | 0.0089 | 0.809 | 7.84 | 9.00 | 0.872 |
| validation/19_knapht+ | pass | 4.263256414561e-14 | 1.778091562876e-15 | 1.076916333886e-14 | 19 | 0.0111 | 0.0141 | 0.786 | 8.72 | 9.45 | 0.922 |
| validation/20_cacp2 | pass | -9.592326932761e-14 | 6.371516161896e-12 | 3.319872154961e-11 | 22 | 0.0139 | 0.0175 | 0.793 | 8.84 | 9.94 | 0.890 |
| cli/01b-gfn2xtb | pass | 0.000000000000e+00 | 1.160530005428e-15 | 1.301042606983e-15 | 16 | 0.0109 | 0.0133 | 0.820 | 8.56 | 9.48 | 0.903 |
| cli/02b-gfn2xtb | pass | 1.136868377216e-13 | 1.252470349655e-15 | 2.287059430728e-14 | 18 | 0.0244 | 0.0290 | 0.841 | 10.55 | 11.23 | 0.939 |
| cli/02b-gfn2xtb-ceh-guess | pass | -7.105427357601e-15 | 3.849308721597e-09 | 1.134854682450e-08 | 18 | 0.0300 | 0.0320 | 0.937 | 10.91 | 11.52 | 0.947 |
| cli/03b-gfn2xtb | pass | 4.263256414561e-14 | 1.543903893619e-15 | 4.003741782554e-15 | 17 | 0.0120 | 0.0146 | 0.822 | 8.91 | 9.70 | 0.918 |
| cli/04b-gfn2xtb-spin | pass | 4.973799150321e-14 | 6.964914756047e-16 | 2.244732177914e-15 | 17 | 0.0160 | 0.0203 | 0.788 | 9.09 | 9.91 | 0.918 |
| cli/06a-ammonia-tmol | pass | -1.776356839400e-14 | 7.775897981066e-16 | 2.130240428500e-14 | 11 | 0.1119 | 0.3166 | 0.353 | 8.45 | 9.05 | 0.934 |

Unsupported tblite CLI fixtures:

- `cli/04a-gfn1xtb-gen`: Rust mctc reader does not currently support DFTB+ GEN input (`/Users/boyu/code/ctb.rs/ref/tblite/test/cli/04-val-xaj.gen`)
- `cli/05b-gfn2xtb-qchem`: Rust mctc reader does not currently support the qchem fixture format (`/Users/boyu/code/ctb.rs/ref/tblite/test/cli/05-met-xbf.qchem`)

Case notes:

- `cli/01b-gfn2xtb`: tblite CLI XYZ input
- `cli/02b-gfn2xtb`: tblite CLI MOL input; normalized to SAD guess
- `cli/02b-gfn2xtb-ceh-guess`: tblite CLI MOL input with CEH initial guess
- `cli/03b-gfn2xtb`: tblite CLI SDF input
- `cli/04b-gfn2xtb-spin`: tblite CLI spin-polarized SDF input
- `cli/06a-ammonia-tmol`: tblite CLI Turbomole input, exercised with GFN2

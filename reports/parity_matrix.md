# Full Parity Matrix vs Fortran tblite

Reference:
- Rust: `target/debug/parity_properties`
- Fortran: `tblite/build_debug/app/tblite run --json --grad -s`
- Threads: `OMP_NUM_THREADS=1` on both sides

| Fixture | Energy Delta (Ha) | Max Force Delta | Max Stress Delta | Status | Rust Converged | Rust Iterations |
| --- | ---: | ---: | ---: | --- | :---: | ---: |
| BF3.xyz | -2.255973186038e-13 | 7.579830860194e-14 | 2.798161008455e-13 | ok | true | 9 |
| CO2.xyz | -6.412648190235e-13 | 7.432249260475e-14 | 3.189948305504e-13 | ok | true | 7 |
| CeCl3.xyz | -5.422043258818e-09 | 5.512566257759e-07 | 4.812157888279e-06 | ok | true | 207 |
| Fe3O4_magnetite_primitive.poscar | -2.987789571307e-09 | 3.600029101286e-06 | 7.216038917512e-05 | ok | true | 74 |
| H.xyz | -2.775557561563e-14 | 0.000000000000e+00 | 0.000000000000e+00 | ok | true | 3 |
| H2O_plus.xyz | -3.597122599786e-13 | 1.023486850826e-13 | 1.074973443593e-13 | ok | true | 8 |
| H4_square.xyz | -2.482523075997e-09 | 1.556055414728e-12 | 7.281847000384e-12 | ok | true | 3 |
| I2.xyz | -1.820765760385e-13 | 1.077694791046e-13 | 5.416726095442e-13 | ok | true | 6 |
| I9_minus.xyz | +1.314504061156e-12 | 9.073117257508e-12 | 1.761153445301e-10 | ok | true | 51 |
| KMnO4.xyz | -1.017852468976e-11 | 1.210739980495e-10 | 2.426890355345e-10 | ok | true | 21 |
| LaCl3.xyz | +2.847500013559e-12 | 2.214826298709e-11 | 1.632319110607e-10 | ok | true | 18 |
| LaCl3_crystal.poscar | +4.067857162227e-12 | 8.062512463214e-12 | 3.378800017551e-11 | ok | true | 20 |
| LuF3.xyz | +4.085620730621e-13 | 7.658804146438e-14 | 4.454214774796e-13 | ok | true | 12 |
| NH4_plus.xyz | -3.161915174132e-13 | 5.374173328576e-15 | 2.507716256872e-14 | ok | true | 7 |
| NO3_minus.xyz | -9.734435479913e-13 | 2.701137924443e-14 | 9.371323161922e-14 | ok | true | 8 |
| SiH4.xyz | -2.495781359357e-13 | 5.051688234392e-14 | 3.266935333368e-13 | ok | true | 8 |
| TiO2_rutile.poscar | -3.261391157139e-12 | 3.111055371652e-10 | 6.143343750376e-10 | ok | true | 24 |
| Xe.xyz | +2.486899575160e-14 | 0.000000000000e+00 | 0.000000000000e+00 | ok | true | 2 |
| XeF2.xyz | +1.847411112976e-13 | 1.034461145216e-13 | 7.723127692927e-13 | ok | true | 9 |

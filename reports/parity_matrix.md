# Full Parity Matrix vs Fortran tblite

Reference:
- Rust: `target/debug/parity_properties`
- Fortran: `tblite/build_debug/app/tblite run --json --grad -s`
- Threads: `OMP_NUM_THREADS=1` on both sides

| Fixture | Energy Delta (Ha) | Max Force Delta | Max Stress Delta | Status | Rust Converged | Rust Iterations |
| --- | ---: | ---: | ---: | --- | :---: | ---: |
| BF3.xyz | -2.220446049250e-13 | 3.667431375948e-12 | 1.350963438340e-11 | ok | true | 9 |
| CO2.xyz | -1.936228954946e-13 | 6.843775546272e-12 | 3.043840179906e-11 | ok | true | 7 |
| Fe3O4_magnetite_primitive.poscar | -2.114695973887e-09 | 1.024102250273e-08 | 5.539726100068e-07 | ok | true | 70 |
| H.xyz | -2.775557561563e-14 | 0.000000000000e+00 | 0.000000000000e+00 | ok | true | 3 |
| H2O_plus.xyz | -1.231015289704e-12 | 3.629235800773e-12 | 7.704226145933e-12 | ok | true | 8 |
| H4_square.xyz | -2.482564154249e-09 | 1.858577094310e-12 | 8.884251841146e-12 | ok | true | 3 |
| I2.xyz | -1.945110739143e-13 | 2.117962272577e-12 | 1.063030566351e-11 | ok | true | 6 |
| I9_minus.xyz | -3.481659405224e-12 | 3.934116921123e-12 | 1.540849670079e-10 | ok | true | 51 |
| KMnO4.xyz | -7.478462293875e-12 | 2.706002644182e-10 | 8.664863424343e-10 | ok | true | 21 |
| LaCl3.xyz | +2.861710868274e-12 | 5.401035033711e-12 | 3.981213752766e-11 | ok | true | 18 |
| LaCl3_crystal.poscar | +4.636291350835e-12 | 1.040897172600e-12 | 4.290423571973e-11 | ok | true | 20 |
| LuF3.xyz | +1.108446667786e-12 | 4.340937331815e-13 | 2.872646565066e-12 | ok | true | 12 |
| NH4_plus.xyz | +5.808686864839e-13 | 9.099630771114e-13 | 4.625494431920e-12 | ok | true | 7 |
| NO3_minus.xyz | -8.366640713575e-13 | 4.785008327068e-12 | 1.688552075940e-11 | ok | true | 8 |
| SiH4.xyz | -5.773159728051e-15 | 8.291561881535e-13 | 5.445664752468e-12 | ok | true | 8 |
| TiO2_rutile.poscar | -8.846257060213e-13 | 1.095204378576e-10 | 6.160141841072e-11 | ok | true | 24 |
| Xe.xyz | +2.486899575160e-14 | 0.000000000000e+00 | 0.000000000000e+00 | ok | true | 2 |
| XeF2.xyz | +1.865174681370e-13 | 1.237845668523e-12 | 9.264141537235e-12 | ok | true | 9 |

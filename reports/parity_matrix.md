# Full Parity Matrix vs Fortran tblite

Reference:
- Rust: `target/debug/parity_properties`
- Fortran: `tblite/build_debug/app/tblite run --json --grad -s`
- Threads: `OMP_NUM_THREADS=1` on both sides

| Fixture | Energy Delta (Ha) | Max Force Delta | Max Stress Delta | Status | Rust Converged | Rust Iterations |
| --- | ---: | ---: | ---: | --- | :---: | ---: |
| BF3.xyz | -2.149391775674e-13 | 7.590629513832e-14 | 2.809714266805e-13 | ok | true | 9 |
| CO2.xyz | -6.377121053447e-13 | 7.421147030229e-14 | 3.208822096923e-13 | ok | true | 7 |
| CeCl3.xyz | -3.513823898516e-09 | 6.739877334862e-07 | 1.978098098585e-06 | ok | true | 218 |
| Fe3O4_magnetite_primitive.poscar | -2.190141401570e-09 | 1.024286734369e-08 | 5.807883276532e-07 | ok | true | 70 |
| H.xyz | -2.775557561563e-14 | 0.000000000000e+00 | 0.000000000000e+00 | ok | true | 3 |
| H2O_plus.xyz | -3.570477247195e-13 | 1.023764406582e-13 | 1.074418332081e-13 | ok | true | 8 |
| H4_square.xyz | -2.482532623915e-09 | 1.583692161786e-12 | 7.416717413833e-12 | ok | true | 3 |
| I2.xyz | -1.767475055203e-13 | 1.076372064396e-13 | 5.409769854303e-13 | ok | true | 6 |
| I9_minus.xyz | +1.300293206441e-12 | 2.408198640502e-12 | 5.913114442535e-11 | ok | true | 51 |
| KMnO4.xyz | -1.018207740344e-11 | 1.221901885229e-10 | 3.428252722123e-10 | ok | true | 21 |
| LaCl3.xyz | +2.856381797756e-12 | 5.158101756050e-12 | 3.801505985002e-11 | ok | true | 18 |
| LaCl3_crystal.poscar | +4.067857162227e-12 | 9.574934595191e-12 | 3.326963704531e-11 | ok | true | 20 |
| LuF3.xyz | +4.103384299015e-13 | 7.469372342861e-14 | 4.350964033506e-13 | ok | true | 12 |
| NH4_plus.xyz | -3.153033389935e-13 | 5.297845495633e-15 | 2.493838469064e-14 | ok | true | 7 |
| NO3_minus.xyz | -9.734435479913e-13 | 2.773996310435e-14 | 9.551734403423e-14 | ok | true | 8 |
| SiH4.xyz | -2.500222251456e-13 | 5.050820872654e-14 | 3.264784276258e-13 | ok | true | 8 |
| TiO2_rutile.poscar | -3.268496584496e-12 | 1.805021895840e-10 | 3.414600824314e-10 | ok | true | 24 |
| Xe.xyz | +2.486899575160e-14 | 0.000000000000e+00 | 0.000000000000e+00 | ok | true | 2 |
| XeF2.xyz | +1.882938249764e-13 | 1.036679422861e-13 | 7.739581545096e-13 | ok | true | 9 |

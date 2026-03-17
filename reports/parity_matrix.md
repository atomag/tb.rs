# Full Parity Matrix vs Fortran tblite

Reference:
- Rust: `target/debug/parity_properties`
- Fortran: `tblite/build_debug/app/tblite run --json --grad -s`
- Threads: `OMP_NUM_THREADS=1` on both sides

| Fixture | Energy Delta (Ha) | Max Force Delta | Max Stress Delta | Status | Rust Converged | Rust Iterations |
| --- | ---: | ---: | ---: | --- | :---: | ---: |
| BF3.xyz | -2.025046796916e-13 | 7.561269319001e-14 | 2.810199989378e-13 | ok | true | 9 |
| CO2.xyz | -6.359357485053e-13 | 7.498862641953e-14 | 3.189948305504e-13 | ok | true | 7 |
| CeCl3.xyz | -3.935703318803e-09 | 2.001890270853e-06 | 2.450735511489e-05 | ok | true | 198 |
| Fe3O4_magnetite_primitive.poscar | +1.166000629382e-11 | 2.450054308267e-06 | 4.986637151028e-05 | ok | true | 70 |
| H.xyz | -2.775557561563e-14 | 0.000000000000e+00 | 0.000000000000e+00 | ok | true | 3 |
| H2O_plus.xyz | -3.588240815589e-13 | 1.025290963241e-13 | 1.071365218763e-13 | ok | true | 8 |
| H4_square.xyz | -2.482543282056e-09 | 1.511373925317e-12 | 7.287452759297e-12 | ok | true | 3 |
| I2.xyz | -1.811883976188e-13 | 1.076163897579e-13 | 5.409214742791e-13 | ok | true | 6 |
| I9_minus.xyz | +1.364242052659e-12 | 2.828612344352e-12 | 6.858114076636e-11 | ok | true | 51 |
| KMnO4.xyz | -1.019273554448e-11 | 1.218984080342e-10 | 2.728365049349e-10 | ok | true | 21 |
| LaCl3.xyz | +2.845723656719e-12 | 1.623896460010e-11 | 1.196837243027e-10 | ok | true | 18 |
| LaCl3_crystal.poscar | +4.050093593833e-12 | 1.439515431227e-12 | 3.315761554212e-11 | ok | true | 20 |
| LuF3.xyz | +4.121147867409e-13 | 7.375350330463e-14 | 4.306277556765e-13 | ok | true | 12 |
| NH4_plus.xyz | -3.144151605738e-13 | 5.398459457240e-15 | 2.522981823461e-14 | ok | true | 7 |
| NO3_minus.xyz | -9.681144774731e-13 | 2.767057416531e-14 | 9.520856325551e-14 | ok | true | 8 |
| SiH4.xyz | -2.473576898865e-13 | 5.048392259788e-14 | 3.264923054136e-13 | ok | true | 8 |
| TiO2_rutile.poscar | -3.250733016102e-12 | 8.236419254959e-10 | 1.687134276035e-09 | ok | true | 24 |
| Xe.xyz | +2.442490654175e-14 | 0.000000000000e+00 | 0.000000000000e+00 | ok | true | 2 |
| XeF2.xyz | +1.918465386552e-13 | 1.034164073821e-13 | 7.726727244139e-13 | ok | true | 9 |

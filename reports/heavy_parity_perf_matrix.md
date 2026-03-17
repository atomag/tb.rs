# Heavy Parity + Perf Matrix vs Fortran tblite

- Rust binary: `target/release/parity_properties`
- Fortran binary: `tblite/build_debug/app/tblite`
- Repeats per case: 3
- Energy gate: `|Delta R-F| <= 1.0e-09 Ha`
- Time tool: `wait4 ru_maxrss fallback`

Cases:
- `LaCl3.xyz` closed-shell gas phase
- `CeCl3.xyz` spin-polarized singlet gas phase (`--spin-polarized` only)
- `LaCl3_crystal.poscar` heavy periodic closed-shell

| System | Rust Energy (Ha) | Fortran Energy (Ha) | Delta R-F (Ha) | Max Grad Delta | Max Stress Delta | Rust Converged | Rust Iterations | Rust Time s (med3) | Fortran Time s (med3) | Rust RSS MiB (med3) | Fortran RSS MiB (med3) | Time Ratio R/F | RSS Ratio R/F | Energy Gate |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| LaCl3_gas_phase | -15.011364529863 | -15.011364529866 | +2.870592652471e-12 | 5.158140841538e-12 | 3.801509194240e-11 | true | 18 | 0.028209 | 0.009847 | 21.69 | 8.88 | 2.865 | 2.444 | pass |
| CeCl3_gas_phase_spin_polarized | -14.555109392641 | -14.555109388471 | -4.169788070385e-09 | 1.188713777616e-06 | 1.388000831712e-05 | true | 198 | 0.099526 | 0.068984 | 23.38 | 10.53 | 1.443 | 2.220 | fail |
| LaCl3_crystal_PBC | -30.468565137303 | -30.468565137307 | +4.078515303263e-12 | 2.500174289062e-12 | 3.193820208303e-11 | true | 20 | 0.344096 | 0.137939 | 23.66 | 10.31 | 2.495 | 2.294 | pass |

Notes:
- `CeCl3_gas_phase_spin_polarized` failed energy gate: |ΔE|=4.170e-09 > 1.0e-09 Ha

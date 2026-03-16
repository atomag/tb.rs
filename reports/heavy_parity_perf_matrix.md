# Heavy Parity + Perf Matrix vs Fortran tblite

- Rust binary: `target/release/parity_properties`
- Fortran binary: `tblite/build_debug/app/tblite`
- Repeats per case: 3
- Energy gate: `|Delta R-F| <= 1.0e-09 Ha`
- Time tool: `/usr/bin/time -l`

Cases:
- `LaCl3.xyz` closed-shell gas phase
- `CeCl3.xyz` spin-polarized singlet gas phase (`--spin-polarized` only)
- `LaCl3_crystal.poscar` heavy periodic closed-shell

| System | Rust Energy (Ha) | Fortran Energy (Ha) | Delta R-F (Ha) | Max Grad Delta | Max Stress Delta | Rust Converged | Rust Iterations | Rust Time s (med3) | Fortran Time s (med3) | Rust RSS MiB (med3) | Fortran RSS MiB (med3) | Time Ratio R/F | RSS Ratio R/F | Energy Gate |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| LaCl3_gas_phase | -15.011364529863 | -15.011364529866 | +2.847500013559e-12 | 2.214826298709e-11 | 1.632319110607e-10 | true | 18 | 0.014645 | 0.008723 | 18.31 | 8.89 | 1.679 | 2.060 | pass |
| CeCl3_gas_phase_spin_polarized | -14.555109393893 | -14.555109388471 | -5.422043258818e-09 | 5.512566257759e-07 | 4.812157888279e-06 | true | 207 | 0.074054 | 0.068140 | 20.91 | 10.53 | 1.087 | 1.985 | fail |
| LaCl3_crystal_PBC | -30.468565137303 | -30.468565137307 | +4.067857162227e-12 | 8.062512463214e-12 | 3.378800017551e-11 | true | 20 | 0.508532 | 0.137343 | 20.67 | 10.27 | 3.703 | 2.014 | pass |

Notes:
- `CeCl3_gas_phase_spin_polarized` failed energy gate: |ΔE|=5.422e-09 > 1.0e-09 Ha

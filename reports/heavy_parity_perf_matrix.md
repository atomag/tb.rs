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
| LaCl3_gas_phase | -15.011364529863 | -15.011364529866 | +2.845723656719e-12 | 1.623896460010e-11 | 1.196837243027e-10 | true | 18 | 0.023241 | 0.008729 | 21.81 | 8.86 | 2.662 | 2.462 | pass |
| CeCl3_gas_phase_spin_polarized | -14.555109392407 | -14.555109388471 | -3.935703318803e-09 | 2.001890270853e-06 | 2.450735511489e-05 | true | 198 | 0.087532 | 0.068437 | 23.59 | 10.53 | 1.279 | 2.240 | fail |
| LaCl3_crystal_PBC | -30.468565137303 | -30.468565137307 | +4.050093593833e-12 | 1.439515431227e-12 | 3.315761554212e-11 | true | 20 | 0.343739 | 0.138674 | 23.56 | 10.31 | 2.479 | 2.285 | pass |

Notes:
- `CeCl3_gas_phase_spin_polarized` failed energy gate: |ΔE|=3.936e-09 > 1.0e-09 Ha

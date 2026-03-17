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
| LaCl3_gas_phase | -15.011364529863 | -15.011364529866 | +2.845723656719e-12 | 1.623896460010e-11 | 1.196837243027e-10 | true | 18 | 0.024429 | 0.010670 | 21.70 | 8.88 | 2.289 | 2.445 | pass |
| CeCl3_gas_phase_spin_polarized | -14.555109392407 | -14.555109388471 | -3.935703318803e-09 | 2.001890270853e-06 | 2.450735511489e-05 | true | 198 | 0.097894 | 0.070555 | 23.69 | 10.69 | 1.387 | 2.216 | fail |
| LaCl3_crystal_PBC | -30.468565137303 | -30.468565137307 | +4.050093593833e-12 | 1.439515431227e-12 | 3.315761554212e-11 | true | 20 | 0.382399 | 0.152472 | 23.53 | 10.28 | 2.508 | 2.289 | pass |

Notes:
- `CeCl3_gas_phase_spin_polarized` failed energy gate: |ΔE|=3.936e-09 > 1.0e-09 Ha

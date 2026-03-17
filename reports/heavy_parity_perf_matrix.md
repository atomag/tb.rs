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
| LaCl3_gas_phase | -15.011364529863 | -15.011364529866 | +2.875921722989e-12 | 5.158079150434e-12 | 3.801543064716e-11 | true | 18 | 0.028086 | 0.008455 | 22.33 | 8.83 | 3.322 | 2.529 | pass |
| CeCl3_gas_phase_spin_polarized | -14.555109393651 | -14.555109388471 | -5.179732198712e-09 | 8.760297009851e-07 | 1.112944864276e-05 | true | 247 | 0.151864 | 0.067545 | 24.08 | 10.53 | 2.248 | 2.286 | fail |
| LaCl3_crystal_PBC | -30.468565137303 | -30.468565137307 | +4.039435452796e-12 | 2.255744934376e-12 | 3.595625995609e-11 | true | 20 | 0.343682 | 0.132928 | 24.19 | 10.30 | 2.585 | 2.349 | pass |

Notes:
- `CeCl3_gas_phase_spin_polarized` failed energy gate: |ΔE|=5.180e-09 > 1.0e-09 Ha

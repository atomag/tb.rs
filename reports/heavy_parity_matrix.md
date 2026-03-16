# Heavy Parity Matrix vs Fortran tblite

Cases:
- `LaCl3.xyz` closed-shell gas phase
- `CeCl3.xyz` spin-polarized singlet gas phase (`--spin-polarized` only; `--unpaired 1` is incompatible with the model electron count)
- `LaCl3_crystal.poscar` heavy periodic closed-shell

| System | Rust Energy (Ha) | Fortran Energy (Ha) | Delta R-F (Ha) | Max Grad Delta | Max Stress Delta | Rust Converged | Rust Iterations |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| LaCl3_gas_phase | -15.011364529863 | -15.011364529866 | +2.856381797756e-12 | 5.158101756050e-12 | 3.801505985002e-11 | true | 18 |
| CeCl3_gas_phase_spin_polarized | -14.555109391985 | -14.555109388471 | -3.513823898516e-09 | 6.739877334862e-07 | 1.978098098585e-06 | true | 218 |
| LaCl3_crystal_PBC | -30.468565137303 | -30.468565137307 | +4.067857162227e-12 | 9.574934595191e-12 | 3.326963704531e-11 | true | 20 |

Notes:
- All listed heavy parity cases now converge on both Rust and Fortran tblite.

# Heavy Parity Matrix vs Fortran tblite

Cases:
- `LaCl3.xyz` closed-shell gas phase
- `CeCl3.xyz` unrestricted gas phase with Rust `--unpaired 1 --spin-polarized` and Fortran `--spin 1 --spin-polarized`
- `LaCl3_crystal.poscar` heavy periodic closed-shell

| System | Rust Energy (Ha) | Fortran Energy (Ha) | Delta R-F (Ha) | Max Grad Delta | Max Stress Delta | Rust Converged | Rust Iterations |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| LaCl3_gas_phase | -15.011364529863 | -15.011364529866 | +2.863487225113e-12 | 5.400923252467e-12 | 3.981235697018e-11 | true | 18 |
| CeCl3_gas_phase_spin_polarized | n/a | n/a | n/a | n/a | n/a | fail | n/a |
| LaCl3_crystal_PBC | -30.062960072402 | -30.468565137307 | +4.056050649043e-01 | 3.148184323699e-01 | 6.060322209413e-01 | false | 250 |

Notes:
- `CeCl3_gas_phase_spin_polarized` Rust failed: `Error: Invalid input: invalid spin request: nelectrons=24 num_unpaired=1 has incompatible parity for alpha/beta occupations`
- `CeCl3_gas_phase_spin_polarized` Fortran failed: `[Fatal] Singlepoint calculation failed`

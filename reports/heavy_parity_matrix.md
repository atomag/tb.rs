# Heavy Parity Matrix vs Fortran tblite

Cases:
- `LaCl3.xyz` closed-shell gas phase
- `CeCl3.xyz` unrestricted gas phase with Rust `--unpaired 1 --spin-polarized` and Fortran `--spin 1 --spin-polarized`
- `LaCl3_crystal.poscar` heavy periodic closed-shell

| System | Rust Energy (Ha) | Fortran Energy (Ha) | Delta R-F (Ha) | Max Grad Delta | Max Stress Delta | Rust Converged | Rust Iterations |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| LaCl3_gas_phase | -15.011364529863 | -15.011364529866 | +2.856381797756e-12 | 5.158101756050e-12 | 3.801505985002e-11 | true | 18 |
| CeCl3_gas_phase_spin_polarized | n/a | n/a | n/a | n/a | n/a | fail | n/a |
| LaCl3_crystal_PBC | -30.468565137303 | -30.468565137307 | +4.067857162227e-12 | 9.574934595191e-12 | 3.326963704531e-11 | true | 20 |

Notes:
- `CeCl3_gas_phase_spin_polarized` Rust failed: `Error: failed to generate parity fixture from /Users/boyu/code/ctb.rs/tests/parity_systems/CeCl3.xyz`
- `CeCl3_gas_phase_spin_polarized` Fortran failed: `ERROR STOP`

# g-xTB closed-binary macrocycle trace recovery

This note records the recovered closed-binary hooks used to extract full dry SCF macrocycle matrices from the static `xtb --gxtb` binary.

## Hook 1: diagonalization/density macrocycle

Symbol:

```text
tblite_scf_diag_mp_get_density_
```

Address in `xtb-6.7.1-gxtb-140526-linux-x86_64`:

```text
0x1212da0
```

This call fires once per printed SCF macrocycle. The recovered Intel Fortran descriptor arguments are:

| Register | Meaning |
|---|---|
| `rsi` at entry | solve Fock matrix \(F_m^{\mathrm{solve},\sigma}\), shape `[nao, nao, nspin]` |
| `rdx` | overlap matrix \(S\), shape `[nao, nao]` |
| `rcx` at return | orbital energies \(\epsilon_m^\sigma\), shape `[nmo, nspin]` |
| `r8` at return | occupations \(n_m^\sigma\), shape `[nmo, nspin]` |
| `r9` at return | density matrix \(P_m^\sigma\), shape `[nao, nao, nspin]` |
| `rsi` at return | MO coefficient matrix \(C_m^\sigma\), shape `[nao, nmo, nspin]` |

The matrix dump uses Intel Fortran descriptor memory order. For rank-2 matrices this is ordinary column-major order. For rank-3 matrices with shape `[nao, nao, nspin]`, the first AO index is fastest and spin is slowest.

## Hook 2: Mulliken shell charges

Symbol:

```text
tblite_wavefunction_mulliken_mp_get_mulliken_shell_charges_
```

Address:

```text
0x127bbe0
```

This call also fires once per printed SCF macrocycle. The recovered arguments are:

| Register | Meaning |
|---|---|
| `rsi` | overlap matrix \(S\) |
| `rdx` | density matrix \(P_m^\sigma\) |
| `rcx` | reference shell occupations |
| `r8` at return | shell charges \(q_m^{\mathrm{sh},\sigma}\) |

## Validation

The final density matrix extracted from `tblite_scf_diag_mp_get_density_` was compared against the final `xtbrestart` density record.

Water:

```text
max_abs = 0
rms     = 0
```

Fe3O4 PBC spin:

```text
max_abs = 2.220446049250313e-16
rms     = 8.33430437929576e-18
```

The final shell charges extracted from `get_mulliken_shell_charges_` match the final `xtbrestart` shell-charge record exactly for both water and Fe3O4. For water, atom charges aggregated from shell charges also match the public `charges` file to `3.1e-9 e`.

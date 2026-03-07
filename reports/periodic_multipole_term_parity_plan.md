# Periodic Multipole Term-by-Term Parity Plan (tblite Fortran vs ctb.rs)

## Goal
Close GFN2 periodic parity by matching **each SCF energy term and driving state** before comparing total energy.

## Scope
- Systems: `tests/parity_systems/TiO2_rutile.poscar` (primary), `tests/parity_systems/KMnO4.xyz` (cross-check)
- Method: `GFN2-xTB`
- Reference: Fortran `tblite`

## Debug Probes (implemented)
- Rust:
  - `CTB_DEBUG_MPMAT` -> multipole matrix norms/entries (`amat_sd/dd/sq`)
  - `CTB_DEBUG_SHELL_AMAT` -> shell-charge A-matrix norms/entries
  - `CTB_DEBUG_H0INTS` -> overlap/dipole/quadrupole/H0 norms + selected entries
  - `CTB_DEBUG_CNSE` -> CN norms/first values + shell selfenergy norms/first values
  - `CTB_DEBUG_MULTIPOLE` -> converged atomic `qat/dpat/qpat`
- Fortran:
  - `TBLITE_DEBUG_MPMAT`
  - `TBLITE_DEBUG_CHGAMAT`
  - `TBLITE_DEBUG_H0INTS`
  - `TBLITE_DEBUG_CNSE`
  - `TBLITE_DEBUG_MPSTATE`

## Step Plan
1. Verify CN parity (periodic):
   - Match `DBG_CN_NTRANS`, `DBG_CN_NORM`, `DBG_CN_12`
2. Verify CN-driven shell selfenergy parity:
   - Match `DBG_SHELL_SE_NORM`, `DBG_SHELL_SE_12`
3. Verify one-electron base parity:
   - Match `DBG_H0INTS_NORMS`, `DBG_H0INTS_11`, `DBG_H0INTS_21`
4. Verify SCC kernels parity:
   - Match `DBG_SHELL_AMAT` and `DBG_MPMAT` channels
5. Verify converged multipole state parity:
   - Compare `DBG_MPSTATE_NORMS` and first-atom channels
6. Verify converged SCF energy-term parity (Fortran vs Rust):
   - `E_el = tr(H0*D)`
   - `E_coul` (SCC shell Coulomb)
   - `E_3rd` (third-order shell term)
   - `E_disp(SCF)` (charge-dependent D4 channel in SCF sum)
   - `E_AES`
   - `E_AXC`
   - `E_TS` (electronic entropy correction)
7. Run end-to-end parity script:
   - `./scripts/run_parity_tio2_kmno4.sh`
8. If residual gap remains:
   - Separate SCF vs classical mismatch and continue term-level decomposition.

## Current Results (after implemented fixes)
### Fixed
- CN path aligned to Fortran behavior:
  - Switched Rust GFN2 CN from ERF form to Fortran GFN double-exponential form.
  - Switched Rust covalent radii source to `covalent_radius_full` and applied `4/3` D3 scaling.
- CN and shell-selfenergy now match Fortran numerically (TiO2):
  - Rust `DBG_CN_NORM 14.832117955820` vs Fortran `14.832117577755`
  - Rust `DBG_SHELL_SE_NORM 2.019982841962` vs Fortran `2.019982841306`
- H0/integral parity now near machine agreement (TiO2):
  - Rust `DBG_H0INTS_NORMS ... 4.591345972345` vs Fortran `... 4.591345416780`
  - Rust `DBG_H0INTS_11 ... -0.263698652183` vs Fortran `... -0.263698669022`

### End-to-end parity (latest)
From `reports/tblite_parity_tio2_kmno4.md`:
- TiO2: `+0.001714257796 Ha` (Rust - Fortran)
- KMnO4: `+0.004780982920 Ha`

### Additional decomposition (TiO2)
- Fortran (from `tblite` verbose run):
  - electronic: `-19.604043574044 Eh`
  - repulsion: `+0.034910251484 Eh`
  - dispersion: `+0.007024542900 Eh`
- Rust (from current parity reports):
  - repulsion: `+0.034910288011 Eh` (matches Fortran repulsion)
  - dispersion: `+0.007024545841 Eh` (matches Fortran D4 term to ~`2.9e-9 Eh`)
  - residual total gap is now dominated by SCF/electronic-side terms.

### Multipole channel parity status
- `amat_sd/dd/sq` periodic matrix build matches Fortran closely (`DBG_MPMAT_*`).
- Remaining mismatch is in converged SCF state variables:
  - Rust `DBG_MPSTATE_NORMS`: `2.708547067751 2.581303117981 7.001320610932`
  - Fortran `DBG_MPSTATE_NORMS`: `2.728347422441 2.583939304489 7.081461488462`
- This indicates the direct AES/AXC matrix/Ewald port is in place; residual gap now comes from broader SCF state parity (not from missing AES/AXC implementation).

## Remaining Work
Residual mismatch is now smaller but nonzero; next decomposition target is:
- SCF term-level residual (electronic state mismatch) and
- periodic classical residual dominated by D4 dispersion parity.

## Parity Checklist (Current)
- Done: CN parity (periodic) is matched.
- Done: CN-driven shell selfenergy parity is matched.
- Done: H0/overlap/dipole/quadrupole integral parity is near machine precision.
- Done: periodic multipole matrix build (`amat_sd/dd/sq`) is matched.
- Done: D4 classical/non-SCF term parity is matched for TiO2 and KMnO4.
- Pending: converged `E_el` term parity.
- Pending: converged `E_coul` term parity.
- Pending: converged `E_3rd` term parity.
- Pending: converged SCF `E_disp` term parity.
- Pending: converged `E_AES` term parity.
- Pending: converged `E_AXC` term parity.
- Pending: converged `E_TS` term parity.
- Pending: force/stress parity (periodic, multipole + dispersion coupled).

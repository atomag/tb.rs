# Parity Checklist (tblite Fortran vs ctb.rs)

## Scope
- Method: `GFN2-xTB`
- Systems:
  - `tests/parity_systems/TiO2_rutile.poscar`
  - `tests/parity_systems/KMnO4.xyz`
- Reference implementation: Fortran `tblite`

## Current Snapshot
- Total energy parity (`reports/tblite_parity_tio2_kmno4.md`)
  - TiO2: `+0.001714257796 Ha` (Rust - Fortran)
  - KMnO4: `+0.004780982920 Ha` (Rust - Fortran)
- D4 term parity (`reports/d4_parity_tio2_kmno4.md`)
  - TiO2 D4 delta: `+0.000000002941 Ha`
  - KMnO4 D4 delta: `~0.0 Ha`
- Note: the two report files above are stale relative to the current branch. Recent SCF-term fixes have reduced the remaining total gaps to `~1e-8 Ha`, but the cycle-level notes below are the current source-of-truth for what is still open.
- Latest cycle-comparison rerun after explicit `sygvr.rs` / `syevr.rs` cutover:
  - TiO2 final total delta: `-3.5182e-08 Ha`
  - KMnO4 final total delta: `-7.0099e-08 Ha`
  - The remaining first divergent quantity on both systems is still `qsh_norm` at `iter=1, pre_mix`.
- Latest `gvr`-matched projector comparison:
  - TiO2:
    - first reduced-projector divergence at `iter=1`: `dp11 = +1.114299154059e-07`
    - first AO-projector divergence at `iter=1`: `dfro = -4.769624695200e-09`
  - KMnO4:
    - first reduced-projector divergence at `iter=1`: `dp11 = +1.793112472948e-07`
    - first AO-projector divergence at `iter=1`: `dfro = -9.286848889900e-08`
  - Conclusion: the remaining closed-shell drift is already present in the reduced occupied projector `Y f Y^T` before the AO backtransform. `C f C^T` is smaller but still nonzero downstream.

## Do Not Repeat
- Done: Fermi/Aufbau occupation parity is no longer the closed-shell blocker.
  - Rust now uses tblite-matched Aufbau/Fermi filling in `crates/tblite/src/wavefunction/fermi.rs`.
  - `tests/parity_systems/H.xyz --unpaired 1` now has exact Rust/Fortran final total-energy parity, so the old open-shell occupation bug is fixed.
  - TiO2 and KMnO4 closed-shell cycle-1 state drift did not move after the Fermi fix:
    - TiO2 `dqsh_norm(iter=1, pre_mix) = -1.305959980158e-07`
    - KMnO4 `dqsh_norm(iter=1, pre_mix) = -3.177201826077e-07`
  - Conclusion: do not spend another investigation round on occupations/Fermi filling for the remaining TiO2/KMnO4 closed-shell drift.
- Done: generalized-eigen wrapper cleanup is no longer the closed-shell blocker.
  - Rust generalized EVP now uses one reduced-standard-form path in `crates/algebra/src/lapack.rs`, and `crates/tblite/src/scf/solver.rs` no longer adds its own symmetrize/regularize/renormalize fallback layer.
  - Parity rerun after that cutover still shows essentially the same cycle-1 closed-shell state drift:
    - TiO2 `dqsh_norm(iter=1, pre_mix) = -1.305959189679e-07`
    - KMnO4 `dqsh_norm(iter=1, pre_mix) = -3.177201790550e-07`
  - Conclusion: the remaining TiO2/KMnO4 drift is now more tightly isolated to the standard symmetric eigensolver used on the reduced problem, not the Rust SCF-local generalized-solver wrapper logic.
- Done: explicit `sygvr.rs` / `syevr.rs` orchestration and CubeCL-backed reduced-solve boundary are not the closed-shell blocker.
  - Rust now has dedicated `crates/algebra/src/lapack/sygvr.rs` and `crates/algebra/src/lapack/syevr.rs` modules, and the parity path goes through those explicit wrappers instead of the old flat helper.
  - The reduced standard solve is now called through `SyevrWorkspace`, which owns the runtime-selected backend object for reuse across calls.
  - Legacy branches have been removed from `crates/algebra/src/lapack_cubecl.rs`:
    - no macOS `dsyevr_` FFI path
    - no `unsafe` kernel launch path
    - no separate fallback/legacy backend split
  - The remaining backend is one pure-Rust tridiagonal + implicit-QL standard symmetric solve in `crates/algebra/src/lapack_cubecl.rs`.
  - Parity rerun after that backend swap still shows essentially the same cycle-1 closed-shell state drift:
    - TiO2 `dqsh_norm(iter=1, pre_mix) = -1.305958576836e-07`
    - KMnO4 `dqsh_norm(iter=1, pre_mix) = -3.177201861604e-07`
  - Conclusion: do not spend another round on `sygvr` orchestration, workspace ownership, or generic “switch the backend” work. Either there is still a semantic bug inside the current standard-solver translation itself, or the remaining drift is no longer primarily coming from the standard eigensolver.
- Done: a direct macOS Accelerate `dsyevr` spot-check does not remove the remaining drift.
  - A temporary `CTB_USE_ACCELERATE_DSYEVR=1` path was wired into `crates/algebra/src/lapack_cubecl.rs` so Rust could call vendor `dsyevr` for the reduced standard solve without changing the surrounding `sygvr` path, then removed after the result was recorded.
  - Targeted solver tests and builds passed, but the parity result stayed effectively unchanged:
    - TiO2 final delta `-3.5182e-08 Ha`, `dqsh_norm(iter=1, pre_mix) = -1.305958514664e-07`
    - KMnO4 final delta `-7.0099e-08 Ha`, `dqsh_norm(iter=1, pre_mix) = -3.177201781668e-07`
  - Conclusion: do not spend another round on “swap in vendor `dsyevr` and see if it fixes parity.” The remaining drift is elsewhere in the reduced-solve inputs/outputs or in downstream density reconstruction.
- Done: replacing the reduced standard solve with a new pure-Rust tridiagonal bisection + inverse-iteration backend did not remove the remaining drift.
  - Rust `crates/algebra/src/lapack/syevr.rs` now owns explicit `jobz/range/uplo` selection semantics instead of post-solve sorting/sign-fixing on top of the old backend.
  - Rust `crates/algebra/src/lapack_cubecl.rs` no longer uses the old implicit-QL reduced solver; it now computes ordered reduced eigenvalues directly from the tridiagonal problem and reconstructs eigenvectors via inverse iteration plus the Householder basis from the reduction.
  - Parity rerun after that replacement still stayed effectively unchanged:
    - TiO2 final delta `-3.5192e-08 Ha`, `dqsh_norm(iter=1, pre_mix) = -1.305962911147e-07`, reduced `de1(iter=1) = -1.702569940587e-08`
    - KMnO4 final delta `-7.0099e-08 Ha`, `dqsh_norm(iter=1, pre_mix) = -3.177201808313e-07`, reduced `de1(iter=1) = -3.103345580513e-09`
  - Conclusion: do not spend another round on “rewrite the reduced standard solver again” without new evidence from the reduced matrix or a proven algorithmic mismatch against LAPACK beyond the unchanged parity numbers above.
- Done: the wrapper-level behavior at `crates/algebra/src/lapack/syevr.rs:61` is not the main open question anymore.
  - Already aligned enough for parity work:
    - upper-triangle-only input handling
    - tblite-shaped `lwork` / `liwork` sizing
    - safe-minimum `abstol` threading into the reduced solve
    - full-spectrum / all-vectors handoff back into `sygvr`
  - Still intentionally not LAPACK-equivalent there:
    - fake `isuppz`
    - post-solve eigenpair sorting
    - sign canonicalization
  - Conclusion: do not spend another round on `SyevrWorkspace` buffer sizing or `sygvr` reduced-matrix staging unless the reduced matrix itself is shown to be wrong. Focus on the backend algorithm in `crates/algebra/src/lapack_cubecl.rs` and any remaining non-LAPACK wrapper post-processing.
- Done: direct reduced-projector vs AO-projector comparison is no longer hypothetical.
  - `scripts/compare_scf_cycles.py` now accepts `--fortran-solver`, and reduced/AO projector comparison must use `--fortran-solver gvr` when checking the `sygvr` path.
  - On both TiO2 and KMnO4, the first nontrivial mismatch is already present in the reduced occupied projector `Y f Y^T` at `iter=1`.
  - The AO projector `C f C^T` also differs at `iter=1`, but at a smaller scale than the reduced projector mismatch.
  - Conclusion: do not reopen “maybe it is only `trsm`/AO density reconstruction” as the primary hypothesis. The reduced-space solve/output is already implicated.
- Note: the remaining `H.xyz` state mismatch is only in the magnetization debug fields. That comes from a representation difference in the open-shell path, not from an energy-parity failure.

## Next Target: Density / Eigensolver
- Density build formula appears equivalent:
  - Rust: `Wavefunction::update_density` computes `P = C * diag(f) * C^T`.
  - Fortran: `get_density_matrix` computes the same contraction through a scratch matrix plus `gemm`.
- The higher-probability remaining differences are in the generalized EVP path:
  - Rust generalized path now mirrors the LAPACK-style reduction more closely:
    - uses upper-triangle semantics for `H`/`S`
    - factorizes `S` with an in-place upper-Cholesky step
    - reduces to the standard problem via triangular solves instead of explicit overlap inversion
  - Fortran `tblite/src/tblite/scf/diag.f90` + `tblite/src/tblite/lapack/sygvd.f90` / `sygvr.f90`
    - solves the generalized problem directly with LAPACK generalized-eigen solvers
    - uses the solver backend's Cholesky/backtransform workflow
  - Remaining open difference:
    - Rust now routes the reduced standard problem through `crates/algebra/src/lapack/syevr.rs`, and that wrapper delegates to a CubeCL tridiagonal + implicit-QL standard symmetric solve in `crates/algebra/src/lapack_cubecl.rs`
    - Fortran uses LAPACK `dsyevr` / `dsygvd` semantics on the reduced problem
- Working hypothesis for the remaining closed-shell drift:
  - the `P = C f C^T` formula is not the primary issue
  - tiny reduced-space occupied-projector differences from the standard eigensolve are propagating through the backtransform into `D1`, then `qsh1/qat1`
- Concrete next target inside Rust:
  - `crates/algebra/src/lapack/syevr.rs` and `crates/algebra/src/lapack_cubecl.rs` still do not implement faithful LAPACK `dsyevr` semantics
  - For parity, that stage is now implicated by direct reduced-space comparisons; the next checks should stay on reduced-space inputs/outputs before reopening any SCF-state code

## Recommended Comparison Order
- Done:
  - compare reduced occupied projector `Y f Y^T`
  - compare AO projector `C f C^T`
- Outcome:
  - `Y f Y^T` already differs at `iter=1` on both TiO2 and KMnO4
  - `C f C^T` also differs at `iter=1`, but less strongly
- Next:
  - compare reduced eigenvalues
  - compare selected reduced eigenvector entries / occupied subspace basis
  - compare `C^T S C - I` orthonormality residual after backtransform
- Only if the reduced projector somehow turns out to be numerically equivalent under a more invariant comparison should `trsm`/density reconstruction be reopened as the primary target.

## Reduced Standard Solve Targets
- Compare the reduced standard matrix immediately before the standard eigensolve:
  - Rust: `hmat` right before `self.syevr.solve_upper_all_vectors(...)` in `crates/algebra/src/lapack/sygvr.rs`
  - Fortran: `hmat` right after `wrap_sygst(...)` and before `lapack_syevr(...)` in `tblite/src/tblite/lapack/sygvr.f90`
- Then compare the standard eigensolver outputs directly:
  - reduced-space eigenvalues
  - selected reduced-space eigenvector entries
  - reduced occupied projector `Y * f * Y^T` instead of raw eigenvector signs alone
- Small implementation differences already identified and not to forget:
  - Rust `sygvr.rs` now mirrors the upper-triangle `potrf -> sygst -> syevr -> trsm` control flow more explicitly, but the reduced standard solve itself is still not LAPACK-equivalent
  - Rust `syevr.rs` now uses a CubeCL-selected pure-Rust tridiagonal bisection + inverse-iteration backend, while tblite `dsyevr` uses LAPACK `DSYTRD` plus `DSTEMR`/`DSTEBZ`/`DSTEIN` depending the path
  - Rust now passes `abstol` through directly and returns ordered eigenvalues from the backend itself, but the algorithm still is not `dsyevr`
  - Rust no longer post-sorts or production-canonicalizes eigenvectors; only the debug snapshot path canonicalizes signs so Rust/Fortran `DBG_SCF_REDUCED_Y` remain comparable
  - Rust `Sygvr` and `Sygvd` still share the same reduced standard solve, while tblite uses distinct LAPACK drivers

## Checklist
- Done: CN parity (periodic).
- Done: CN-driven shell selfenergy parity.
- Done: H0/overlap/dipole/quadrupole integral parity.
- Done: periodic multipole matrix parity (`amat_sd/dd/sq`).
- Done: D4 classical/non-SCF parity.
- Done: tblite-matched Fermi/Aufbau occupation path.
- Pending: converged `E_el` parity.
- Pending: converged `E_coul` parity.
- Pending: converged `E_3rd` parity.
- Pending: converged SCF `E_disp` parity.
- Pending: converged `E_AES` parity.
- Pending: converged `E_AXC` parity.
- Pending: converged `E_TS` parity.
- Pending: force/stress parity (periodic).

## SCF Term Definitions
- `E_el`
  - Definition: `tr(H0 * D)` (elementwise AO contraction).
  - Rust: `compute_scf_energy_fortran` in `crates/tblite/src/scf/iterator.rs`.
  - Fortran: `get_electronic_energy` in `tblite/src/tblite/scf/iterator.f90`.
- `E_coul`
  - Definition: shell-SCC Coulomb energy `0.5 * qsh^T * A * qsh`.
  - Rust: `shell_coulomb_energy` in `crates/tblite/src/scf/shell_coulomb.rs`.
  - Fortran: `coulomb%get_energy(...)` charge-shell channel in SCF iterator.
- `E_3rd`
  - Definition: third-order shell term `sum(gamma_shell * qsh^3 / 3)`.
  - Rust: `compute_third_order_energy` in `crates/tblite/src/scf/iterator.rs`.
  - Fortran: third-order contribution inside Coulomb container energy path.
- `E_disp(SCF)`
  - Definition: self-consistent dispersion energy from `dispersion%get_energy`, charge-dependent (not the non-SCF ATM term).
  - Rust: `dispersion.get_energy(...)` in `compute_scf_energy_fortran`.
  - Fortran: `dispersion%get_energy(...)` in `next_scf`.
- `E_AES`
  - Definition: multipole matrix electrostatic term from `{amat_sd, amat_dd, amat_sq}` contractions.
  - Rust: `TbliteMultipole::energy_aes` via `compute_gfn2_multipole_energies`.
  - Fortran: `get_energy_aes` in `tblite/src/tblite/coulomb/multipole.f90`.
- `E_AXC`
  - Definition: on-site multipole kernel term (`dkernel/qkernel` on dipole/quadrupole moments).
  - Rust: `TbliteMultipole::energy_axc` via `compute_gfn2_multipole_energies`.
  - Fortran: `get_energy_axc` in `tblite/src/tblite/coulomb/multipole.f90`.
- `E_TS`
  - Definition: electronic entropy correction from finite-temperature occupations.
  - Rust: `electronic_entropy_correction` in `crates/tblite/src/scf/iterator.rs`.
  - Fortran: `ts` returned by `next_density`, then distributed into `energies`.

## Cycle Mapping
- Fortran `iscf = 1` corresponds to Rust `iter = 1` (first SCF cycle after initial guess).
- Fortran `iscf = 2` corresponds to Rust `iter = 2` (first cycle after mixer update is applied).

## Step-0 / Step-1 Comparison Sequence
- Step 0 (pre-cycle-1 state, before first Hamiltonian update):
  - Compare `D0`, `qsh0`, `qat0`, `dpat0`, `qpat0`.
  - Compare static drivers: `H0`, overlap, dipole, quadrupole integrals, CN/selfenergy data.
- Step 1a (cycle 1 potential build):
  - Compare SCC potential channels before diagonalization: shell Coulomb, third-order, multipole (`vat/vdp/vqp`), dispersion potential contribution.
  - Compare resulting Fock matrix (`H0 + V_scc`) at cycle 1.
- Step 1b (cycle 1 post-diagonalization):
  - Compare `D1`, then updated `qsh1/qat1/dpat1/qpat1`.
  - Compare SCF term decomposition at cycle 1:
    - `E_el`, `E_coul`, `E_3rd`, `E_disp(SCF)`, `E_AES`, `E_AXC`, `E_TS`, and total.
- Step 1c (mixer handoff into cycle 2):
  - Compare mixer error/mixed vectors and resulting mixed state used to start cycle 2.
  - Then repeat Step 1a/1b for cycle 2 only if cycle-1 parity is clean.

## Reproduction
- Total parity report:
  - `./scripts/run_parity_tio2_kmno4.sh`
- D4 parity report:
  - `./scripts/run_d4_parity_tio2_kmno4.sh`
- Current cycle-level source-of-truth:
  - state/energy parity against default Fortran solver:
    - `scripts/compare_scf_cycles.py tests/parity_systems/TiO2_rutile.poscar --method gfn2 --guess sad --phase pre_mix --fortran-build-dir tblite/build_debug`
    - `scripts/compare_scf_cycles.py tests/parity_systems/KMnO4.xyz --method gfn2 --guess sad --phase pre_mix --fortran-build-dir tblite/build_debug`
  - reduced/AO projector comparison against matching Fortran `gvr` solver:
    - `scripts/compare_scf_cycles.py tests/parity_systems/TiO2_rutile.poscar --method gfn2 --guess sad --phase pre_mix --fortran-build-dir tblite/build_debug --fortran-solver gvr`
    - `scripts/compare_scf_cycles.py tests/parity_systems/KMnO4.xyz --method gfn2 --guess sad --phase pre_mix --fortran-build-dir tblite/build_debug --fortran-solver gvr`

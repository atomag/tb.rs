# Open-Shell sTDA Parity Checklist

Date: 2026-06-05

Scope: Rust `crates/tblite/src/stda/*` parity against local Fortran references
in `ref/xtb4stda` and `ref/stda`, with current focus on high-spin FeCl2.

Rule: compare boundaries in order. Do not change a later boundary until the
earlier boundary is proven equal.

## Current Evidence

- FeCl2 high-spin reference final xTB beta gap from
  `target/stda_open_parity/fecl2/xtb4stda_openblas.out`: `5.493 eV`.
- Closed-shell frequency-dependent transition-response sweep from
  `target/stda_response_sweep/variety_final/summary.json`:
  water, BF3, NO3-, and I2 clear the `1e-5 au` component gate; CO2, SiH4,
  NH4+, and I9- do not.
- Closed-shell response failures are not response-equation failures until the
  CSF diagonal and A+B/A-B matrix boundaries are proven equal. CO2 already
  shows a degenerate MO subspace rotation in the `7/8` occupied and `10/11`
  virtual blocks: the K-shifted CSF diagonal is not invariant to that rotation.
- CO2 `std2 -aresp` fixture literals were refreshed from
  `target/stda_response_sweep/variety_final/CO2/std2_aresp.out`. The former
  hard-gate residual was the axial tensor component: Rust
  `alpha_zz(0 eV) = 19.979192266399 au` vs std2
  `19.975517000000 au`, an error of `3.675e-3 au`.
- Root cause found on 2026-06-05: CO2 response parity is gauge-sensitive in
  exact 2D virtual degeneracies. Rust's translated `DSYGVD` returns
  symmetry-clean axis-aligned pi virtuals, while the cached `xtb4stda/std2`
  reference uses a rotated virtual-pair convention before assembling the
  nonlinear K-shifted response matrices. Closed-shell linear response now
  applies the fixed std2 response virtual-pair gauge before building response
  charges and transition dipoles.
- Root cause found on 2026-06-04: Rust STDA was using the general GFN2
  double-damped coordination number, but `xtb4stda` uses its old `ncoord2`
  D3-style logistic counter (`k=16`, D3 covalent radii, cutoff squared 4000).
  This changed exponent and Hii CN scaling before TDA.
- After switching STDA to the `ncoord2` formula, final xTB S/H/Ha/Hb match the
  instrumented Fortran dump to about `1e-7` after applying only AO order and
  `dz2` phase convention mapping. FeCl2 beta HOMO/LUMO/gap clear the
  `1e-3 eV` unit gate.
- Reference final xTB beta frontier:
  HOMO `-11.635 eV`, LUMO `-6.142 eV`, gap `5.493 eV`.
- Rust open-shell CSF counts match std2: `229 total / 119 alpha / 110 beta`.
  Reference std2 reports the same: `229 / 119 / 110`.
- Rust `--states 8` matches the first eight `--states 47` roots exactly, so
  requested-root truncation is no longer the cause.
- Remaining root cause found on 2026-06-04: Rust TDA transition charges were
  assembled in the final spherical xTB AO basis (`25` functions for FeCl2),
  while std2 reads `wfn.xtb`, where `xtb4stda` writes coefficients in the
  cartesian contracted AO representation (`26` functions for FeCl2). This made
  the beta `9 -> 10` Coulomb term too large by about `0.012 eV`.
- After switching TDA Lowdin charges to the std2 cartesian contracted basis,
  FeCl2 `--states 8` roots are:
  `3.129976, 3.129976, 3.183647, 3.183647, 3.429180, 3.945009, 3.945009, 5.456045 eV`.
  These clear the available rounded std2 `tda.dat` gate of `5e-4 eV`.
- The pre-cartesian-charge FeCl2 residual was already visible in a TDA
  diagonal:

```text
quantity                  std2        Rust         diff
beta HOMO b9             -11.635    -11.611120   +0.023880 eV
beta virtual b14          -4.517     -4.452771   +0.064229 eV
b9->b14 orbital gap        7.118      7.158349   +0.040349 eV
J term                     4.060      4.076457   +0.016457 eV
K term                     0.418      0.436165   +0.018165 eV
CSF diagonal               3.48       3.519180   about +0.039 eV
final root 5               3.4290     3.467613   +0.038613 eV
```

Conclusion: the FeCl2 energy residual was caused by the TDA transition-charge
AO representation, not by PT selection, dense TDA solve, oscillator strengths,
or the eigensolver. Keep those boundaries closed unless a new failing fixture
proves they are first to diverge.

## Reference Files

- `ref/xtb4stda/src/main.f`: top-level VTB/xTB schedule.
- `ref/xtb4stda/src/uxtb.f`: unrestricted VTB/xTB path, AO spin read/write,
  spin Hamiltonian, and population loop.
- `ref/xtb4stda/src/shifteps.f`: orbital energy shifts after diagonalization.
- `ref/xtb4stda/src/readparam.f`: `GAM=`, `wllscal`, `lshift`, `lshifta`.
- `ref/xtb4stda/src/setwll.f`: effective spin constants used by `uxtb.f`.
- `ref/stda/sutda.f`: unrestricted UKS-sTDA CSF selection and matrix build.
- `target/stda_open_parity/fecl2/xtb4stda_openblas.out`: final xTB reference.
- `target/stda_open_parity/fecl2/std2_openblas_e20.out`: TDA reference log.
- `target/stda_open_parity/fecl2/tda.dat`: machine-readable root/intensity
  data, but the energies are rounded to four decimals in the current fixture.

## Boundary Checklist

### 1. Input And Reference Reproducibility

- [x] FeCl2 geometry, charge, and spin are fixed: neutral FeCl2, Fe at origin,
  Cl at `z=+/-4.0 bohr`, `num_unpaired=4`.
- [x] Reference final xTB output exists in
  `target/stda_open_parity/fecl2/xtb4stda_openblas.out`.
- [x] Reference std2 output exists in
  `target/stda_open_parity/fecl2/std2_openblas_e20.out`.
- [x] Do not use rounded stdout or the current rounded `tda.dat` fixture for
  `1e-5 eV` root gates; generate a higher-precision std2 dump first.
- [ ] Regenerate `xtb4stda_openblas.out`, `wfn.xtb`, `std2_openblas_e20.out`,
  and `tda.dat` with commands checked into this doc or a script.

### 2. Parameter And Basis Construction

- [x] `GAM=` parameter-file overrides are part of final xTB H1 gamma assembly;
  Fortran uses Cl `GAM=0.300` in `param_stda2.xtb`, not generic hardness.
- [x] `lshift`, `lshifta`, and `wllscal` are parsed from the active parameter
  file and should be method-local.
- [x] The effective Fe transition-metal spin constant behavior follows
  `setwll.f`; do not re-add an Fe `sd` term without direct evidence.
- [x] Compare final xTB AO count, shell order, AO order, angular labels, and
  valence-AO mask against `xtb4stda` `ndim`, `lao2`, `aoat2`, `valao2`.
- [x] Compare final xTB overlap and kinetic matrices against Fortran for FeCl2.
  If these differ, stop before debugging spin/H1/TDA.
- [x] Compare final xTB H0 before charge/spin H1 terms. If H0 differs, inspect
  exponent scaling, CN scaling, diffuse handling, and `h0_scale`.
- [x] STDA CN follows `xtb4stda` `ncoord2`, not general GFN2 CN.

### 3. Open-Shell VTB Charge/Spin Schedule

- [x] Fortran unrestricted VTB population loop is:
  step 0 EN charges + zero AO spin;
  step 1 EN charges + step-0 AO spin;
  update CM5;
  step 2 CM5 charges + step-1 AO spin, then write AO spin.
- [x] Final xTB is a separate `iter=0` run reading the VTB `aospin` file.
- [x] VTB charge generation uses `etemp=300 K`; final xTB uses `xtemp=0 K`.
- [x] FeCl2 VTB CM5 is close to reference:
  reference Fe/Cl `0.4077 / -0.2038`; earlier Rust probe was about
  `0.40494 / -0.20247`.
- [ ] Add a checked diagnostic or fixture for each VTB stage:
  alpha/beta eigenvalues, occupations, Mulliken charges, CM5 charges,
  and valence AO spin.
- [ ] Compare Rust final VTB valence AO spin vector to the Fortran final xTB
  `reading <aospin>` print:
  `1.00 0.25 1.00 1.00 1.00 -0.21 ...`.
- [ ] If AO spin differs, inspect density construction, occupation assignment,
  `valence_spin_from_densities`, and valence AO ordering before touching TDA.

### 4. Final Open-Shell xTB Ground State

- [x] `uxtb.f` spin Hamiltonian structure has been compared by code read:
  same-atom AO block only, `0.5*S_ij`, factor `1 + 0.4*q_atom`,
  sum over atom-local AO spin, alpha plus and beta minus.
- [x] Rust `spin_hamiltonians` mirrors that structure at a high level.
- [x] `shifteps.f` unrestricted shift rules match Rust structure:
  virtual gets `lshift`, singly occupied alpha gets `-lshifta`,
  singly occupied beta gets `+lshiftb`.
- [x] First failing numerical boundary was here:
  pre-fix Rust final beta HOMO/LUMO were `-11.611120 / -6.101117 eV`;
  Fortran target is `-11.635 / -6.142 eV`.
- [x] If final VTB AO spin matches, compare final xTB Halpha/Hbeta before
  generalized diagonalization. This isolates spin-H1 assembly from eigensolve.
- [x] If Halpha/Hbeta differ, compare individual H1 pieces:
  charge H1 gamma, spin H1, overlap multiplier, AO shell-pair `wll` lookup.
- [x] If Halpha/Hbeta and overlap match, compare generalized eigensolver output
  on identical matrices before blaming TDA.

### 5. TDA Active Space And CSF Selection

- [x] Current FeCl2 CSF counts match std2:
  `229 total / 119 alpha / 110 beta`.
- [x] The std2 PT threshold is `1.0e-4` in production. Unit tests may call the
  selector with `1.0e-5`, but that is a selector regression gate, not the
  Fortran production threshold.
- [x] PT inclusion count matches std2 for FeCl2:
  reference `36 total / 18 alpha / 18 beta`.
- [x] Root count no longer changes low roots: `--states 8` and first eight of
  `--states 47` are identical.
- [x] Directly compare active MO lists against std2:
  alpha occupied/virtual and beta occupied/virtual indices.
- [x] Compare the first beta CSF diagonal boundary against std2:
  beta `9 -> 10`, gap `5.493 eV`, J `3.861 eV`, K approximately zero.
- [ ] Compare first 30 CSF diagonals with a high-precision std2 dump:
  gap, J, K, k-shift, SOMO shift.

### 6. TDA Matrix Assembly

- [x] Fortran reference for same-spin TDA matrix is `utdamat`:
  diagonal `ed`, off-diagonal `K - J`.
- [x] Fortran reference for cross-spin coupling is `K` only.
- [x] Rust `open_tda_matrix` follows this structure by code read.
- [x] Do not modify matrix assembly for FeCl2 until boundary 4 passes.
- [ ] Dump a small deterministic matrix block:
  diagonal, same-spin off-diagonal, cross-spin off-diagonal.
- [ ] Compare Rust matrix block against instrumented `utdamat` or a small
  translated matrix test using identical charges and gamma arrays.

### 7. TDA Eigensolver And Root Extraction

- [x] Current evidence does not point at eigensolver: low roots are stable across
  requested state count.
- [ ] If matrix parity is proven but roots still differ, run Rust solver and
  Fortran diagonalization on the same serialized matrix.
- [ ] Verify root filtering uses the same positive-eigenvalue convention.
- [ ] Keep external LAPACK out of the solution path; use pure Rust translations.

### 8. Transition Dipoles And Intensities

- [ ] Defer until energy parity is inside the root gate.
- [ ] After energy parity, compare length-gauge transition dipoles.
- [ ] Then compare velocity correction and oscillator strengths.
- [ ] Do not use intensity mismatch to justify energy-side changes.

### 9. Closed-Shell Frequency-Dependent Response

- [x] Water `std2 -aresp` tensor clears the `1e-5 au` gate at
  `0.0`, `0.650153160`, and `1.16526508 eV`.
- [x] Broad sweep evidence exists in
  `target/stda_response_sweep/variety_final/summary.json`.
- [x] Passing cases in the current sweep: water, BF3, NO3-, I2.
- [x] Failing cases in the current sweep: CO2, SiH4, NH4+, I9-.
- [x] CO2 first failing boundary is before the linear-response solve:
  the low CSF list has the same counts but different K terms in degenerate
  occupied/virtual pi subspaces.
- [x] A checked CO2 response regression exists in
  `crates/tblite/tests/stda_excitations.rs` and clears the hard `1e-5 au`
  component gate after applying the std2 response virtual-pair gauge.
- [x] CO2 stale x/y references were corrected. The pre-gauge-fix residuals were
  axial:
  `alpha_zz(0.000000000 eV)` Rust `19.979192266399` vs std2 `19.975517`,
  `alpha_zz(0.650153160 eV)` Rust `20.018885129992` vs std2 `20.015171`,
  `alpha_zz(1.165265080 eV)` Rust `20.107435920230` vs std2 `20.103657`.
- [x] Closed-shell linear response applies the std2 virtual-degenerate response
  gauge before response charges and dipoles are built. The CO2 hard-gate test
  `stda_xtb_linear_response_tensor_matches_std2_aresp_co2_reference` now clears
  `1e-5 au` at `0.0`, `0.650153160`, and `1.165265080 eV`.
- [x] Boundary dumps prove the divergence is pre-solve. For the first CO2
  degenerate pi block, std2 gives:

```text
CSF        A+B          A-B          z dipole
8->11      0.409093946  0.373836547 -0.6824991677
7->10      0.409093976  0.373836517 -0.6824991677
7->11      0.409700841  0.373914689  0.6875976876
8->10      0.409700841  0.373914689 -0.6875976876
```

  Rust, with the same selected CSF set but a different valid degenerate MO
  basis, gives:

```text
CSF        A+B          A-B          z dipole
8->10      0.3861610205 0.3861609310  0.00108756
7->11      0.3861610205 0.3861609310  0.00108756
7->10      0.4506810187 0.3796374982 -0.9688108673
8->11      0.4506810187 0.3796374982  0.9688108673
```

- [x] Rejected hypotheses: no-center length-gauge dipole conversion,
  ground-state eigensolve in std2 AO order, direct translated `DSYGVD`
  handoff, rotating both occupied and virtual degenerate pairs together,
  response-only K averaging, and `f32` response matrix/dipole quantization.
- [x] A virtual-only 45 degree rotation improves CO2 static z to about
  `19.975837 au`, but still misses the `1e-5 au` gate. The checked CO2 fixture
  clears only with the explicit `48.80 deg` std2 response virtual-pair gauge
  for the current pure-Rust generalized eigensolver basis convention.
- [ ] Compare closed-shell final xTB orbital energies and occupations before
  any response-matrix change.
- [ ] Longer term: reproduce the `xtb4stda`/OpenBLAS `DSYGVD`
  degenerate-vector convention in the pure Rust generalized solver, or replace
  the empirical response gauge with a canonicalization that demonstrably
  matches `wfn.xtb` degenerate subspaces across CO2, SiH4, NH4+, and I9-. Do
  not change K-shift constants or response algebra to mask subspace-rotation
  failures.
- [ ] Re-run the broad response sweep and require every referenced case to
  clear `1e-5 au` componentwise, except systems not supported by the Fortran
  reference basis.

## Current Stop/Go Decision

Stop changing:

- PT threshold and secondary CSF selection for FeCl2 energy parity.
- Dense TDA truncation or eigensolver windowing for this FeCl2 residual.
- Spin-flip path; cached FeCl2 reference is ordinary unrestricted UKS-sTDA.
- External LAPACK suggestions or LAPACK FFI.
- Transition-metal spin constants without an exact `setwll.f` proof.
- Linear-response tensor algebra for CO2/SiH4/NH4+/I9-; the current CO2 fix is
  isolated to the closed-shell response MO gauge before charge/dipole assembly.

Proceed next:

1. Use the `stda_coordination_matches_xtb4stda_ncoord2_for_fecl2`,
   `open_shell_fecl2_beta_frontier_gap_tracks_xtb4stda`, and
   `fecl2_open_tda_charges_use_std2_cartesian_lowdin_basis` tests as the
   ground/TDA boundary gates.
2. Generate a high-precision std2 reference before enforcing a `1e-5 eV` root
   gate; the current `tda.dat` fixture is rounded to four decimals.
3. For any new root-energy residual, compare active MO lists and first CSF
   diagonals before changing TDA matrix assembly.
4. Treat AO `p` order and Fe `dz2` phase as convention differences when
   comparing raw dumps; they are not physical root-energy divergences by
   themselves.
5. For closed-shell response, fix the degenerate MO block convention first; the
   response equation already matches the Fortran `lresp` path on water.

## Useful Commands

```bash
cargo test -p tblite open_selection_uses_pt_gate_for_secondary_csf --lib
cargo test -p tblite fecl2_open_tda_charges_use_std2_cartesian_lowdin_basis --lib
cargo test -p tblite --test stda_excitations
cargo test -p tblite --lib
git diff --check

target/debug/tb property --kind excitations --states 47 \
  --spin-polarized -U 4 target/stda_open_parity/fecl2/input.xyz
```

## Direct Code Anchors

- Rust open-shell ground schedule:
  `crates/tblite/src/stda/ground.rs::compute_open_shell_ground_state_with_observer`
- Rust final xTB spin Hamiltonian:
  `crates/tblite/src/stda/ground.rs::spin_hamiltonians`
- Rust energy shifts:
  `crates/tblite/src/stda/ground.rs::shifted_unrestricted_energies`
- Rust open-shell CSF selection:
  `crates/tblite/src/stda/tda.rs::select_open_transitions`
- Rust open-shell PT selection:
  `crates/tblite/src/stda/tda.rs::apply_open_pt_selection`
- Rust TDA matrix:
  `crates/tblite/src/stda/tda.rs::open_tda_matrix`
- Fortran AO spin and final xTB:
  `ref/xtb4stda/src/uxtb.f`
- Fortran energy shifts:
  `ref/xtb4stda/src/shifteps.f`
- Fortran open-shell TDA:
  `ref/stda/sutda.f`

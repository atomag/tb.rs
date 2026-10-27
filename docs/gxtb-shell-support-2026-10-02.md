# g-xTB shell Ewald support repair, 2026-10-02

## Result

The independently localized frozen-TB discontinuity is removed by converging the shell Coulomb Ewald summation support. This is separate from the preceding AES reciprocal-coefficient/support correction and the explicit smooth revD4 cutoff policy.

The saved LiC6 cell now has maximum Cartesian finite-difference error 1.5929283e-7 Ha/Bohr and maximum raw strain error 7.7865883e-6 Ha across isotropic and six symmetric directions. The unchanged strain gate is 2e-5 Ha; the preceding AES-only producer gave 5.8474e-5 Ha. Both runs use explicit smooth D4 50/25 Bohr radii, widths [5,5], strict SCF thresholds 1e-11 Ha/1e-9, 250 cycles and T=0. This numerical derivative result does not admit physical phonons or thermal stability at this unrelaxed geometry.

## Implementation and source boundary

`ShellCoulombCache` retains an Ewald convergence policy across rebuilds and geometry invalidation. The physical g-xTB charge owner selects 1e-12 support through `new_gxtb`; the generic constructor retains its historical 1.4901161193847656e-8 value. The compact resident geometry uses the same physical support. Alpha selection, near-zero guards, equations and SCF controls are unchanged.

The independent cutoff convergence argument follows checked-in `ref/tblite/src/tblite/coulomb/ewald.f90`, `get_dir_cutoff(alpha, conv)` and `get_rec_cutoff(alpha, volume, conv)`, lines 189–222. Reference source SHA256: 12551e7520d2567465b46e3c88ddc0981766f6514373f3d853c0fa4c9c839d11. This is numerical summation convergence, not a fitted correction.

## Nonvacuous support regressions

Three focused CPU unit tests pass, none ignored:

- Unscreened scalar Green function: historical maximum deviation 7.7276657e-12, physical deviation zero at printed f64 precision against 1e-15 support. Alpha is explicitly unchanged across support policies and changes from 0.3125 to 0.21875 across the strained fixture
- Full screened neutral contraction q=[1,-1] on that lattice: historical energy error 3.7879430e-10 Ha and alpha-crossing second-difference artifact 3.7108505e-10 Ha; physical values both zero at printed f64 precision against 1e-15 support
- Cache rebuild, geometry invalidation, unchanged generic policy and compact GPU translation handoff all match their fresh selected-policy counterparts

The initial unscreened test assumed its fixture error exceeded 1e-10 and correctly failed at 7.73e-12. The earlier repair changed that fixture discriminator to 1e-12 while tightening the actual physical accuracy bound from 1e-11 to 1e-13. That change alone was not accepted as sufficient: the added screened-energy test retains the original >1e-10 red discriminator for both energy and discontinuity, with <1e-13 green bounds. No scientific acceptance threshold or SCF tolerance was loosened.

Evidence: `benchmarks/gxtb-stress-consistency-20261002/shell-support-unit-final.json`. Three tests passed in 0.02 seconds; build plus execution 17.88 seconds. Owned rustfmt and patch-whitespace checks pass.

## Saved-state frozen ledger

Every strained geometry receives the identical cloned center state for the frozen contraction. The TB second energy differences for h=2.5e-5, 1.25e-5, 6.25e-6, 3.125e-6, 1.5625e-6, 7.8125e-7 are respectively:

7.0526376e-9, 1.7632158e-9, 4.4086867e-10, 1.1027446e-10, 2.7631231e-11, 6.9713124e-12 Ha.

They scale approximately quadratically instead of retaining the previously localized roughly -7.31e-10 Ha jump. AES independently retains quadratic scaling. Raw strain errors over this entire ladder stay below the same 2e-5 Ha gate, with maximum 7.7812925e-6 Ha. No favorable step was selected to replace the full ladder.

## Cold SCF and restart

The final shell-support producer converges the default cold saved LiC6 cell in 113 cycles at -226.95184045697988 Ha. Terminal |delta E|=1.7763568e-15 Ha and residual=6.0960324e-10 pass simultaneously. Fresh prepared-state restart converges in 3 cycles at identical energy. Force maximum remains 0.0294465 Ha/Bohr: this is not a relaxed cell.

The nonignored saved LiC6 regression covering the default cold root, explicit spin roots and restart passes (1 passed, 1 diagnostic intentionally ignored). These measurements supersede the preceding AES-only producer's 126-cycle count without revising its historical evidence. Multiple roots and original-input convergence remain separate questions.

## Immutable evidence and source identity

All artifacts below are in `benchmarks/gxtb-stress-consistency-20261002/`:

- `shell-support-lic6-regression.json`
- `shell-support-lic6-cold-baseline.json` and execution record
- `shell-support-lic6-smooth-derivatives.json` and execution record
- `shell-support-lic6-frozen-ladder.json` and execution record
- `shell-support-lic6-frozen-ladder-summary.json`
- `shell-support-unit-final.json`

Thermal runner SHA256: 8548d11325775ca5a77f4305d568aaf44e239b0e7eb7e413d9099a5bebe32307. LiC6 runner SHA256: 745a40b0050cf7124882dc867052fba67ca54378f33598eb0c3570a59a0112ec. These immutable binaries came from the recovered successful shell-support integration build; no production mathematics changed during revalidation. Subsequent source changes were owned rustfmt and added unit coverage.

Final source hashes:
- shell.rs: 5055d88b497f7fe3ac7e37fd513ff2726e00470d7c110e18cdfc56cca75789f6
- shell_ewald_tests.rs: 46e7c74193f18b59cf328af2bd67316245183f7dae5899c0cc9e476bfb3f1300
- gxtb/charge/mod.rs: 9f94cf0b97aa997740c6955f4d7dd2a08570974e474ff2eb8c4ce88c8ab7539c

Broader WebGPU and plugin gates are owned separately and are not claimed by this focused report. No commit, push, install, or cleanup was performed.

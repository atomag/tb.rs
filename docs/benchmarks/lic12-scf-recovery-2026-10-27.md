# LiC12 SCF recovery and independent continuation

Date: 2026-10-27. Host: osku, Apple Silicon, CPU-f64. Source baseline: `8ed868f6b9a848838d773ebfffc89e344b4da369`.

## Result and scope

The initial-reference path of the root-protected public calculator now obtains a finite, independently qualified LiC12 reference. The public Python test file passes all seven tests. Four evaluations, in order `+,-,-,+`, independently restore that reference and displace zero-based atom index 6 along y by exactly `1e-4` angstrom. All four qualify. Same-sign energies are identical in the recorded run. The central-force error is `5.082186282368006e-7 eV/angstrom`, below the requested `2e-5` threshold.

The ordinary `solve_primary` DIIS algorithm remains unchanged. The repair is an explicit, bounded initial-reference recovery policy used by `root_protection=True`. Local continuation never calls this basin-search policy. Model parameters, total charge, alpha/beta electron populations, zero electronic temperature, physical contributions, and qualification tolerances are unchanged. The result is a qualified local reference; no global minimum or complete positive-definite stability spectrum is certified.

The similar-wall-time objective remains open. Three alternating same-host runs give median times of 0.99527 s for the old reference attempt, which fails, and 4.71617 s for the repaired acquisition plus force/reference sealing, which succeeds. A separate recorded successful run spends 3.73267 s on energy-reference acquisition and 4.73176 s through sealing. These exclude compilation. Success and early failure perform different amounts of useful work; these measurements cannot support a speedup claim.

## Reproduction and the actual failure

Fixture: `crates/tb/tests/fixtures/gxtb/battery_derivatives/lic12.poscar`.

Fixture SHA256: `edf0a34f24e877126be79a1cb1a4cd7779199de1ad895ae5bef26128dbc57aed`.

The native case has 13 atoms, 52 AOs, and 49 valence electrons, with 25 alpha and 24 beta electrons. The baseline uses 250 iterations, an energy-change threshold of `1e-11 Ha`, and a Fock-RMS threshold of `1e-12 Ha`.

All 250 recorded electronic energies are finite. The first 40 macrocycles were also saved with physical, extrapolated, and solved Fock matrices, source/output densities and DIIS coefficients. The final density, coefficients and orbital eigenvalues are finite. No NaN/Inf failure was found in these checks.

The callback energy below is the electronic energy. It excludes the constant/pre-SCF energy contribution.

| Iteration | Electronic energy / Ha | Absolute energy change / Ha | Fock RMS / Ha |
|---:|---:|---:|---:|
| 2 | -38.778187991462694 | 1.777375962809913e-2 | 3.773719860026640e-2 |
| 10 | -38.813185292959970 | 9.301840719899701e-8 | 2.860032822714028e-6 |
| 50 | -38.813197657654370 | 1.333303817574461e-5 | 3.718232755773614e-5 |
| 100 | -38.813205224283490 | 9.951454273959826e-7 | 7.839517832668168e-6 |
| 200 | -38.813214138318750 | 8.593537472734170e-7 | 3.992044208047278e-6 |
| 250 | -38.813216937932530 | 7.015569281065837e-8 | 4.305469329772868e-7 |

At iteration 250, the total energy is `-464.38502593078135 Ha`. The terminal energy-change gate fails by about 7,016 times and the Fock-RMS gate by about 430,547 times. The former final message, `root has no finite converged SCF result`, combined two different failure classes and hid this evidence. Qualification now reports finite nonconvergence separately from nonfinite energies. `primary_history()` retains every completed primary macrocycle, including failed finite attempts.

The zero Fock residual on the first callback has no previous Fock difference to compare. Its energy-change gate is unsatisfied; that row does not constitute convergence.

## Numerical diagnosis

The overlap spectrum spans approximately 0.2397533 to 4.645467, giving a condition number near 19.4. Independent NumPy diagonalization of the saved matrices gives solved-Fock commutators around machine precision, with correct projectors away from the initial degeneracy. Full-spectrum and range-I baseline runs follow the same failure trajectory. These observations exclude an ill-conditioned overlap or the partial-spectrum eigensolver as the demonstrated cause of this case.

The initial alpha frontier is degenerate to numerical precision. Later alpha/beta gaps are about 4.7 eV, while the physical self-consistency residual remains large. Small-step checks of energy differences against the physical Fock contraction agree down to about `1e-14 Ha` on the saved trajectory. This supports local energy/Fock consistency; it does not prove every model term correct for every system.

For a fixed-point map `x -> G(x)`, linear mixing gives the local Jacobian `(1-alpha) I + alpha J`. A local multisecant fit to the saved trajectory suggests a stiff mode near -3.64 and a weakly unstable/neutral mode near +1.00065. These are fitted diagnostic estimates, not a certified response spectrum. They explain why scalar damping can suppress one direction while leaving another slow or unstable.

The full orbital response provides stronger evidence: bounded variational recovery detects negative-curvature directions and lowers the physical energy by about 1.50 eV. A positive occupied/virtual Fock gap alone does not establish positive orbital curvature, because the Hessian includes the density response of the Fock operator. The residual stagnation and negative curvature are therefore separate from a NaN/Inf arithmetic failure.

Changing periodic damping, extending Fock-difference history, or replacing the DIIS Gram solve by an affine SVD did not establish the requested contract. Twelve-vector commutator DIIS reached a higher-energy qualified root, but its displaced continuation failed. These experimental hooks were removed. The original DIIS implementation and state machine are unchanged.

## Implemented repair

`GxtbCpuRootSearch::qualify_reference_with_recovery` performs a bounded sequence:

```text
initial geometry
    -> at most 32 ordinary primary SCF cycles
    -> independent qualification
    -> bounded full-functional orbital trust region when needed
    -> finite determinant checkpoint
    -> ordinary SCF completion and independent restart qualification
    -> sealed immutable reference
         |-> restore reference -> +h -> qualify
         |-> restore reference -> -h -> qualify
         |-> restore reference -> -h -> qualify
         `-> restore reference -> +h -> qualify
```

Orbital rotations preserve the nonorthogonal-basis constraints: with `C^T S C = I`, an orthogonal rotation of the MO coefficients preserves both orthonormality and integer spin populations. The trust-region model includes the full Fock response. Negative-curvature directions are bounded, and acceptance uses an actual full-functional energy decrease. No dense orbital Hessian is formed.

The configured recovery cap is 96 Hessian-vector products, at most 24 per trust-region step, and at most 24 outer steps. The ordinary completion/restart cycle budget remains separate and is disclosed. Exhausting the Newton product budget yields a seed, never a certificate. The public recorded run uses 11 orbital steps, 96 Hessian-vector products, 219 physical Fock evaluations, and three negative-curvature steps. Its checkpoint still misses the Newton gradient target; 56 ordinary SCF cycles and a two-cycle fresh restart then obtain the final certificate.

The public acquisition has 32 primary cycles, 56 candidate cycles, two restart cycles, and 221 physical Fock checks/evaluations recorded separately. Reporting only 90 SCF cycles would omit substantial recovery work.

A single private fixed-geometry Fock workspace is reused across the outer iterations, center points, trial points and response products. Density-dependent sources are rebuilt on each call. The scalar energy ledger remains the acceptance owner. This avoids repeated response-workspace preparation without changing the functional.

## Exact public continuation result

Native plugin SHA256: `74d4914ccf35db2f2606b6e819036b83ca44e64f581689e608d4e4170f9ba00a`.

| Quantity | Recorded value |
|---|---:|
| Reference energy / eV | -12638.059939990482 |
| E(+1e-4 angstrom) / eV | -12638.059914568968 |
| E(-1e-4 angstrom) / eV | -12638.059964832840 |
| Analytical force F(6,y) / eV per angstrom | -0.25131986948717094 |
| Central force -(E+ - E-)/(2h) / eV per angstrom | -0.25131936126854270 |
| Absolute force error / eV per angstrom | 5.082186282368006e-7 |
| Plus-branch density distance | 9.494480433013314e-4 |
| Minus-branch density distance | 9.490127317453660e-4 |

Both branches satisfy the original `1e-11 Ha` energy and `1e-12 Ha` Fock thresholds and the independent physical certificate. Restoring the original geometry reproduces the reference energy with zero completed SCF cycles. Repeated same-sign evaluations give identical energies for the two evaluation orders.

The independently compiled Rust test also passes the exact angstrom stencil, with a force error of `3.527388443558266e-7 eV/angstrom`, and the strain derivative check gives `3.954249245103147e-6 GPa`. Its cold acquisition has a different recorded F(6,y), +0.4405799901719902 eV/angstrom, despite a reference energy in the same region. This is evidence that cross-entrypoint cold-reference identity requires a separate check; the cause of that difference has not been established here. The public values above are paired exclusively with their own sealed reference. Cross-build identity of the cold-selected electronic root has not been established. The verified contract is local continuation from the same reference within each run.

The older coarse native finite-difference check retains its `1e-3 Bohr` stencil. Its truncation error drops from `2.01912e-7` to `5.02254e-8 Ha/Bohr` on halving the step, consistent with a central difference's second-order error. The test now checks the Richardson limit at the unchanged `5e-8 Ha/Bohr` tolerance, and separately keeps the direct fine-step gate. The requested angstrom test has no relaxed tolerance.

## Validation and provenance

The public file `atomli/tests/test_gxtb_continuation.py` passes 7/7 tests against the freshly built plugin. The final isolated native root-search group reports 37 passed, 3 failed, 15 ignored. The three remaining failures also occur on an unchanged baseline checkout: `explicit_spin_candidates_preserve_population_and_derivative_state`, `lic12_thermal_candidate_returns_only_a_qualified_zero_temperature_root`, and `lic6_thermal_candidate_returns_only_a_qualified_zero_temperature_root`. Their assertions were left unchanged. The unchanged baseline group had 34 passed, 4 failed, 14 ignored, including the original failing LiC12 continuation test.

The final native executable was built with distinct Cargo target and intermediate-build directories; its manifest includes its SHA256 and verifies that both new regressions are present. An earlier run reused a baseline artifact from a shared build directory and is excluded from final validation. Use `isolated-final-root-regressions.*`, not `final-root-regressions.*`, for the final result.

The plugin was compiled from the working source in the sibling `ase.rs` checkout, using macOS Python-extension dynamic-lookup linker arguments. Old and new binaries were loaded from separate, fingerprinted directories. The system Python installation was not replaced. Existing unrelated edits in `ase.rs` were preserved.

Run the saved public reproducer with Python in the checkout:

```python
import subprocess
import sys
from pathlib import Path
script = Path.home() / "code/ctb.rs/benchmarks/gxtb-lic12-scf-20261027/verify_public_contract.py"
subprocess.run([sys.executable, str(script)], check=True)
```

The reproducer explicitly loads `python-fixed/atomli_tb.abi3.so`, captures the initial history before a later same-geometry call updates the latest-operation diagnostics, and writes `public-contract.json`. It requires the sibling `atomli` checkout and the recorded native plugin.

All raw evidence is under `benchmarks/gxtb-lic12-scf-20261027/`. Key records are `baseline-history.csv`, `baseline-matrices.stderr`, `baseline-matrix-analysis.json`, `energy-fock-path-check.json`, `public-contract.json`, `reference-timing.json`, `verification-summary.json`, `isolated-native-manifest.json`, and the baseline/final regression logs. Source edits were left in the working trees; no commit was created.

## Method and build references

Helmich-Paris, B. A trust-region augmented Hessian implementation for restricted and unrestricted Hartree-Fock and Kohn-Sham methods, arXiv:2012.08306; DOI 10.1063/5.0040798. https://arxiv.org/abs/2012.08306

PySCF orbital-gradient and response-Hessian source: https://pyscf.org/_modules/pyscf/soscf/newton_ah.html

Cargo target/build-cache ownership: https://doc.rust-lang.org/cargo/reference/build-cache.html

PyO3 0.23.5 macOS extension linking and distribution: https://pyo3.rs/v0.23.5/building-and-distribution.html

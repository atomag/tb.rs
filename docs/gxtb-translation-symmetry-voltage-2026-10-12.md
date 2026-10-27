# g-xTB LiC6: translation symmetry, electronic instabilities and voltage consequences

Date: 2026-10-12, Asia/Tokyo. Workspace: `ctb.rs`. All calculations use the current CPU-f64 finite Born–von Karman (BvK) g-xTB functional, fixed geometries, native dispersion, zero electronic temperature and exact Slater occupations.

## Result and completion status

The full physical energy and Fock are translation covariant on the previously recovered broken-symmetry LiC6 state. A newly constructed primitive-symmetry-preserving root passes ordinary SCF and independent restart, yet has a scalar-energy-verified finite-wavevector negative orbital mode. The lower, charge-ordered root has a further opposite-spin instability. Neither supplies an equilibrium LiC6 endpoint.

The three-grid LiC6 experiment has been executed on 2x2x2, 3x3x1 and 3x3x2 common-host meshes. It reveals a large unresolved finite-size effect and persistent instability. The complete matched graphite/LiC12/LiC6/Li voltage panel has **not** been recomputed or accepted. No new final voltage is reported, and the historical ~0.979 V remains an unqualified formal value.

This changes the immediate repair decision: enforcing primitive symmetry would hide a genuine instability of the implemented finite functional. A stable unrestricted ordered phase and a validated periodic physical model are required before equilibrium voltage acceptance. These tests do not establish that the real material has the predicted electronic order.

## 1. Full translation-covariance test

For a primitive-lattice translation represented by an AO permutation T, independently evaluate

\[
E[TPT^T]-E[P],\qquad F[TPT^T]-TF[P]T^T.
\]

The atom-centred orbitals retain their orientation under a pure translation. The same permutation must also preserve the nonorthogonal overlap S. Each translated density remains a pure, exactly 450-electron RHF determinant: Tr(PS)=450 and PSP=2P. This test uses the actual 108-C/18-Li broken state, whose density changes substantially under two primitive translations; it is not a vacuous check on an invariant density.

| Maximum error over all three primitive translations | Value |
|---|---:|
| Total energy | 3.63798e-12 Ha |
| Any energy-ledger component | 4.12115e-12 Ha |
| Physical Fock matrix element | 3.10862e-15 Ha |
| Overlap matrix element | 2.49800e-15 |

The tested scalar owners include EHT, ACP, shell terms, AES, combined exchange, charge-dependent repulsion and native dispersion. No translation-indexing or covariance violation was found in this experiment. Covariance is necessary for a correct periodic implementation; it does not validate a particular WS interaction domain or the infinite-crystal limit.

Evidence: `benchmarks/gxtb-translation-three-step-20261012/covariance.json` and `covariance.stdout/stderr`.

## 2. Symmetry-preserving and broken electronic roots

### Variational construction

The audit now constructs exact finite translation sectors with complex Bloch phases and real k/-k paired orbitals. The real and imaginary members of a pair have equal integer occupations. Allowed anti-Hermitian orbital rotations commute with primitive translations. Cayley updates preserve C^TSC=I, the occupation spectrum and Slater idempotency.

A translation average is applied only to the starting operator to form a symmetric seed. Optimized densities are never replaced by a group-averaged mixed density. Every final root is also checked against the unrestricted-in-translation ordinary Aufbau projector and the original independent SCF certificate. Fixed occupations within the optimization therefore cannot silently qualify an excited occupation pattern.

The initial 3x3x1 seed has a 0.103492 Ha one-body pairing penalty relative to its unconstrained starting Fock spectrum. After self-consistent orbital optimization, the ordinary Aufbau map agrees with the determinant within 3.45e-11. The initial penalty does not persist as a qualification failure.

The mathematics follows the finite k/supercell relation and symmetry-restricted orbital responses described in the PySCF `pbc.tools.k2gamma` and `soscf.newton_ah` sources. The physical g-xTB energy and Fock remain the same real-space finite-BvK operators. This is not an independently parameterized bulk k-space exchange model.

### Same-grid comparison: 108 C + 18 Li

Both the primitive-symmetric state and the previously recovered broken RHF state pass ordinary zero-temperature SCF and independent restart on the same geometry and interaction definition.

| Quantity | Primitive-symmetric | Broken charge-order state |
|---|---:|---:|
| Total energy / Ha | -4252.4015522762675 | -4252.496745741642 |
| Energy per C6 / Ha | -236.24453068201487 | -236.24981920786902 |
| Original primitive translations | Preserved | Broken along a and c |
| Full electronic stationarity certificate | Pass | Pass |
| Equilibrium stability | Rejected by finite-q mode | Rejected by opposite-spin mode |

The symmetric optimization required five accepted moves and 22 Hessian products. Its complete orbital-gradient norm reached 1.57435e-11. Ordinary SCF and independent restart each converged in two cycles. The largest primitive density error after ordinary SCF was 1.31e-14; the energy threshold remained 1e-11 Ha and Fock threshold 1e-12 Ha.

### The symmetric root is a genuine finite-q saddle

Release the translation constraint when applying the full real fixed-spin orbital Hessian. The 3x3x1 symmetric root gives:

\[
v^THv=-0.181595309711\ \mathrm{Ha/rad^2}.
\]

The Ritz residual is 8.50752e-7 Ha/rad², below the requested 1e-6 bound. Independent particle-conserving energy differences at rotations 0.02 and 0.01 rad give -0.18155298 and -0.18158475 Ha/rad². More than 0.9999999999999 of the mode weight lies outside the symmetry-preserving rotation space. Thus it is a translation-breaking instability, rather than failure to converge within the symmetric space.

### The lower broken root is also unstable to spin variation

An independent unrestricted real-orbital test on the requalified broken RHF state finds

\[
v^THv=-0.0152629222565\ \mathrm{Ha/rad^2}.
\]

The alpha/beta rotation overlap is -0.9999998917, identifying an opposite-spin mode. Scalar energy curvatures are -0.01525916 and -0.01526158 Ha/rad². Its Ritz residual, 7.81803e-5, is unresolved relative to 1e-6. Nevertheless, the independently negative energy curvature proves that this direction is unstable; it does not establish the lowest eigenvalue or a final magnetic ground state.

A separate S-metric Fourier decomposition of the broken density shows principal ordering components at q=(0,0,1/2) and q=(+/-1/3,0,0), in primitive reciprocal coordinates. They account for about 52.74% and 47.03% of its nonzero-q density weight. This is an order-parameter analysis, not the wavevector identification of the Ritz eigenvector. A two-point in-plane mesh cannot represent the period-three density component.

## 3. Three-dimensional sampling experiment

The common LiC6 input contains two primitive cells along c. Therefore the common-host meshes 2x2x2, 3x3x1 and 3x3x2 correspond to primitive grids 2x2x4, 3x3x2 and 3x3x4. The following results are in the same primitive-symmetry and restricted-spin class. Uniqueness or global continuity of all possible electronic roots is not asserted.

| Common-host mesh | C / Li / AO | E / Ha per C6 | Lowest sampled real charge curvature / Ha/rad² | Ritz residual | Interpretation |
|---|---|---:|---:|---:|---|
| 2x2x2 | 96 / 16 / 448 | -236.26087108192533 | +0.21091550 | 3.20205e-7 | No negative mode resolved in this fixed-spin real search |
| 3x3x1 | 108 / 18 / 504 | -236.24453068201487 | -0.18159531 | 8.50752e-7 | Verified finite-q saddle |
| 3x3x2 | 216 / 36 / 1008 | -236.24958120615455 | -0.11475232 | 2.00900e-3 | Verified negative energy direction; eigenmode search unresolved |

All three symmetric roots pass ordinary SCF and independent restart, and preserve the primitive density to ~1e-14. Their optimization gradient norms are at most 2.70e-11. The larger-cell negative direction is independently verified by scalar curvatures -0.11472825 and -0.11474574 Ha/rad², despite the larger Ritz residual.

The LiC6 energy shift from 2x2x2 to 3x3x2 is **+0.30721317 eV per C6**. Even the two 3x3 in-plane grids differ by **0.13743176 eV per C6**. These are substantially larger than a 10–20 meV/Li energy-convergence target.

Changing the supercell also changes the finite WS interaction domain. These differences cannot be uniquely attributed to pure k integration, and no thermodynamic-limit extrapolation was fitted.

## Consequences for voltage

With energies in eV per C6 and a one-electron insertion reaction,

\[
V_{\rm avg}=-(E_{\rm LiC6}-E_{\rm graphite}-\mu_{\rm Li}),
\qquad
\delta V_{\rm avg}=-\delta E_{\rm LiC6}.
\]

For the LiC12-to-LiC6 segment, half a Li is inserted per C6, so its conditional shift is -2 delta E_LiC6. These identities hold with the other phases fixed; they do not make a mixed-grid voltage a valid prediction.

At the same 3x3x1 grid, allowing the measured charge-order breaking lowers LiC6 by 0.14390812 eV/C6. Consequently, with all other endpoints fixed, it would **raise** the average insertion voltage by 0.14390812 V and the second-stage voltage by 0.28781624 V. This relaxation cannot by itself explain or cure an excessively positive voltage. The resulting broken state still has the spin instability above.

The isolated LiC6 contributions of changing the symmetric grid, relative to 2x2x2, are -0.44464493 V for 3x3x1 and -0.30721317 V for 3x3x2. These are **conditional sensitivities**, not new predicted voltages. Graphite and LiC12 were not recalculated on this new panel, neither unstable LiC6 root is accepted, and geometry/free-energy gates remain open. The old ~0.979 V has not been replaced by subtracting one of these values.

## Implementation changes and validation

Added audit modules:
- `crates/tb/src/xtb/gxtb/root_search/translation_probe.rs`: complete covariance test, symmetry-resolved Newton roots, unrestricted-in-translation Hessian, broken-root unrestricted spin test.
- `crates/tb/src/xtb/gxtb/root_search/translation_space.rs`: primitive-site mapping, complex Bloch sectors, pure real k-pair occupations and invariant generators.
- `benchmarks/gxtb-translation-three-step-20261012/analyze_order.py` and `summarize.py`: read-only density-order decomposition and reproducible evidence/voltage-sensitivity summary.

They are wired under `cfg(test)`. No production Hamiltonian, MFX/BO/AES parameter, dispersion coefficient, default SCF policy or acceptance threshold was changed. Three unit tests verify complex Hermitian eigenvalues/degeneracy, the nonorthogonal Slater metric, exact electron number and translation-preserving rotations. The physical covariance test, three separate material-grid cases and broken-root spin test were all executed; successful test execution includes the explicit detection of instability, rather than phase acceptance.

The first new complex audit eigensolver attempt failed a 1.31e-6-Ha eigenpair residual check and was rejected before optimization. It was replaced in the audit by a real Hermitian embedding using the existing native solver, with independent residual/orthogonality checks. This was an issue in the newly introduced audit path, not evidence against the pre-existing production eigensolver. Its failed logs and the initial Rust type-annotation compile failure are retained separately.

## Remaining repair decision

The tested symmetry loss is a variational instability of the current finite functional. A numerical constraint that forces the primitive state would suppress that evidence. The next defensible physical calculation is an unrestricted, potentially charge-ordered phase that passes full stationary, spin and orbital stability checks, followed by matched three-dimensional energy sampling for all reaction endpoints. Independent solid-state references are still needed to decide whether the resulting order is a real material feature, a finite-size artifact, or a limitation of the chosen periodic g-xTB model.

The complete equilibrium-voltage campaign remains open. No global minimum, infinite-crystal band gap, geometry relaxation, temperature correction, GPU validation or performance improvement is claimed. No commit or deployment was performed.

## Reproduction and provenance

All commands were executed serially through osku Python subprocess, with locked/offline Cargo and `target/response-vendor`. Example base command:

```text
cargo test --locked --offline --release --config 'source.vendored-sources.directory="target/response-vendor"' -p tb --lib symmetry_preserving_lic6_branch -- --ignored --nocapture --test-threads=1
```

Use `GXTB_SYMMETRY_MESH=2,2,2`, `3,3,1` or `3,3,2`. For reruns set `GXTB_TRANSLATION_OUTPUT_DIR` to a fresh workspace-relative benchmarks directory; existing evidence is protected against overwrite. The other ignored tests are `broken_state_energy_and_fock_are_translation_covariant` and `broken_lic6_unrestricted_stability`.

Primary evidence is `benchmarks/gxtb-translation-three-step-20261012/summary.json`, with all raw stdout/stderr, per-grid state matrices, result JSON and original-run source manifests in the same directory. Rebuild the summary with its `summarize.py`. The original-run manifest is retained separately from later audit-test/output-path edits.

Method sources: PySCF official `pbc.tools.k2gamma` and `soscf.newton_ah` documentation/source. They motivate the unitary representation and complete orbital response; they do not validate the physical accuracy of the g-xTB periodic extension.


# LiC12 remaining-issue diagnosis and completion

Date: 2026-10-27. Host: osku, Apple Silicon, CPU f64.

This report supersedes the remaining-issue section of the earlier LiC12 recovery report. The physical model, integer alpha/beta occupations, zero electronic temperature, energy threshold 1e-11 Ha, Fock threshold 1e-12 Ha, and independent root certificate are unchanged.

## Cross-entrypoint reference identity

The separate Atomli core and TB extensions have distinct PyO3 native type identities. A core-native Atoms object therefore entered the plugin's foreign-object adapter. That adapter used the public Angstrom getters and reconstructed native Bohr coordinates. Six coordinates changed by at most 8.881784197001252e-16 Bohr. The initial electronic frontier is degenerate, and this round trip selected a different broken-symmetry electronic root.

The cause was isolated within the same Rust executable and identical controls. Native geometry gave F(6,y)=+0.44057999017199023 eV/Angstrom. Replacing only its coordinates/cell with the exact public-boundary round trip gave -0.25131985962852932. The old public result was -0.25131986948717094; the maximum force-component difference between that public result and the native boundary reproduction was 2.0563011552247645e-8 eV/Angstrom. Both native references had energy -464.4401364099492 Ha, while their AO density distance was 3.579198972019055. Thus energy equality alone did not establish reference identity.

The fix transports native geometry between independently linked modules as a private versioned byte snapshot: ATLIGEO1, cell-presence flag, little-endian f64 positions and lattice vectors. It transfers values without a Rust pointer, allocator or object layout. Public positions, cells and displacements retain their Angstrom API. Foreign ASE objects without this private protocol retain the existing public-unit conversion path. Length, version and finite-value checks run before the temporary native geometry is updated.

The core and TB plugin expose geometry protocol version 1. The Python engine loader rejects a stale pair and reports both loaded binary paths. This prevents an old extension from silently reinstating the demonstrated lossy boundary.

With matching rebuilt extensions, all 39 reference-force components agree with the native Rust reference to 4.592393132440975e-11 eV/Angstrom. The remaining small difference is below the validation tolerance; no cross-entrypoint root mismatch remains in this reproduction. This is an identity result for this input and build environment, rather than a promise of unique cold-root selection for every degenerate electronic system.

## Recovery cost

The main overhead came from rebuilding geometry-dependent scalar energy owners at every trial density. A warmed fresh scalar evaluation took 95.561747375 ms. The existing persistent Fock response took 0.394739594 ms. The new private scalar workspace takes 0.362751281 ms on the same fixed density.

The workspace retains the shell interaction geometry, first-order offsite potential, AES geometry, spin constants, exchange geometry, repulsion cache, and the selected D4 geometry/constant ATM term. Density-derived charges, multipoles, exchange contractions, repulsion and D4 pair energy are refreshed on every evaluation. A borrow prevents geometry replacement during the workspace lifetime. The independent public fresh scalar ledger remains unchanged as the test oracle. The scalar summation order is also preserved.

Tests compare every named term and total against that oracle to 2e-12 Ha on molecular and periodic structures, restricted and unrestricted representations, displaced geometries, custom D4 cutoffs, repeated positive/negative density changes, and invalid-input recovery. Charges match exactly. The native recovery reference, force, work limits and exact-stencil result remain unchanged.

A serial A/B benchmark holds the effective public-boundary geometry and electronic root fixed. Both variants use 32 primary, 56 candidate and two restart SCF cycles, plus 221 separately counted physical Fock checks/evaluations. The baseline is the previous successful variational recovery implementation. Both variants finish successfully; compilation and imports are outside the timed region. Three runs per variant were interleaved on one host with one CPU thread.

| Median | Previous successful recovery | Cached scalar recovery |
|---|---:|---:|
| Energy reference acquisition / s | 4.101792208 | 1.476090625 |
| Acquisition, forces and reference sealing / s | 5.166450875 | 2.539241917 |
| CPU time through sealing / s | 5.158173 | 2.535727 |
| Process peak resident memory / bytes | 59359232 | 57737216 |

The energy-reference speed ratio is about 2.78 and the complete sealing speed ratio about 2.03. The earlier 0.995 s measurement was an unsuccessful reference attempt and is not used as a successful-work baseline. The exact-native-geometry path separately took 1.47048 s for energy acquisition and 2.46500 s through sealing in its recorded acceptance run. These are small-system, same-host measurements, not scaling claims.

## The three failing tests

The stretched-H2 test incorrectly assumed that an explicit unrestricted magnetic seed must return the restricted singlet root. An independent real orbital stability calculation finds an opposite-spin negative mode: curvature -0.30713793880222373, residual 3.93e-17, response step error 9.34e-14, spin overlap -1.0. Scalar central curvatures -0.3071037564295054 and -0.3071293929135521 independently confirm the descent direction. The unrestricted candidate lowers the energy from -0.9594062604818095 to -1.0038942353493152 Ha while retaining the same alpha/beta particle counts. The test now requires this physical improvement, checks the independent certificate, rejects a repeated equal-energy candidate, rejects altered populations, and preserves derivative-state ownership.

The LiC6 thermal test incorrectly required its cold primary to fail. It already converges in 18 cycles at -235.90260580570944 Ha. Cooling the thermal candidate reaches the higher root -235.90234630109364 Ha. Correct selection is NotLower. The test now verifies that decision and exact preservation of the incumbent density, energy and certificate.

The LiC12 thermal test incorrectly treated finite-temperature convergence as a guarantee of zero-temperature convergence. Its warm stage converges in 25 cycles; its 215-cycle zero-temperature cooling remains unresolved. The production implementation correctly returns Nonconverged within the shared budget and preserves the incumbent. The test now verifies rejection, population/state preservation and refusal to provide an unqualified reference, then explicitly performs the bounded variational recovery and verifies its certificate. A separate controlled one-cycle Li-bcc failure tests the successful thermal-recovery and fresh zero-temperature qualification path. No thermal failure is relabeled as convergence and no hidden thermal retry was added.

## Exact independent continuation

Zero-based atom index 6 is displaced along y by exactly +/-1e-4 Angstrom. Every evaluation restores the same sealed reference; order is +,-,-,+. The positive and negative branches all qualify, repeated same-sign energies match exactly, and returning to the reference geometry consumes zero completed SCF cycles.

| Quantity | Rebuilt public result |
|---|---:|
| Reference energy / eV | -12638.059939990482 |
| Analytical force F(6,y) / eV per Angstrom | +0.4405799901578364 |
| Central force -(E+ - E-)/(2h) / eV per Angstrom | +0.4405803429108346 |
| Absolute force error / eV per Angstrom | 3.527529982005895e-7 |
| Maximum public/native reference-force difference | 4.592393132440975e-11 |

The force-error requirement remains 2e-5 eV/Angstrom. Native strain-derivative error is 3.9542492451031474e-6 GPa. The result is a qualified local electronic reference. No global-ground-state or complete positive-definite stability certificate is claimed for LiC12.

## Acquisition evidence and public compatibility

The ase.rs calculator now retains initial acquisition evidence in reference_acquisition across same-geometry force requests and independent restores. Latest-operation work remains separate, so a zero-work reference restore does not erase the initial SCF history or falsely charge it again. This record includes all initial iterations, failure details, recovery Fock work, Hessian products and negative-curvature counts.

The ordinary solve_primary path is unchanged. The explicit root-protected acquisition path uses at most 32 warm-up SCF cycles before bounded variational recovery. Newton budget exhaustion returns a candidate determinant, which still needs ordinary SCF completion and the independent certificate. Local continuation never performs cold-root competition.

## Verification and reproducibility

The native root-search group passes 41 tests, with zero failures and 18 ignored opt-in diagnostics. The three additional ignored tests in this investigation are numerical provenance/cost probes; no formerly failing regression was ignored. The new independent scalar-workspace test passes. Both root-search documentation tests pass. The rebuilt public continuation and geometry-protocol files pass all 16 working-tree tests, including failure-state preservation, stale-binary rejection, malformed transport rejection and foreign-calculator lifecycle forwarding.

Evidence directory: benchmarks/gxtb-remaining-20261027/. Important records are entrypoint-cause.json, native-root.json, boundary-root.json, public-fixed-contract.json, paired-reference-timing.json, scalar-parity.*, cached-density-cost.*, integrated-root-tests.*, root-doctests.*, split-build-manifest.json and commit-scope-manifest.json. The saved verify_fixed.py and benchmark_reference.py reproduce the acceptance calculation and the controlled serial A/B benchmark using explicitly staged binaries.

The two staged extensions used for the working-tree public acceptance have SHA256 f58f072b832fde62c05c2896e4d82c816ee1ecdf9f37a98eee45fc2cfb03ebcb (core) and c987086b8f5adb82305652fdf289b0efe5ffbb33a3dc42f7dc949fdee810c736 (TB). Their paths are recorded in split-build-manifest.json. System/site-packages binaries are not replaced by these measurements.

Only the root-recovery, exact-geometry and continuation changes are selected for commits. Existing GPU, QC, release-version and separate battery/phonon workflow edits remain in their original working trees. Clean HEAD source copies with only the selected changes build both native extensions successfully, retaining the committed 0.1.7 package versions. Those binaries pass 24 public continuation, geometry-transport and engine-loader tests; six unrelated DFT/MLIP cases are deselected. The copied geometry matches the native reference bit for bit, and the maximum force-component difference remains 4.592393132440975e-11 eV/Angstrom. This selected-source result is recorded in commit-public-tests.stdout and commit-public-parity.json. Commit receipts are recorded with the evidence bundle.

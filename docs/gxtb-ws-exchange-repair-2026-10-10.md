# CPU Gamma exchange: Wigner-Seitz repair and acceptance

Date: 2026-10-10 (Asia/Tokyo). Repository: ctb.rs, atomli TB backend.
Scope: CPU-f64, real Gamma matrices. Changes remain uncommitted.

## Result

The identified MFX self-image alias is removed by the production CPU kernel.
All eight Li/C localized-density controls now have zero measured energy and
Fock error against their exact central-interaction limit. The old graphite
control had an error of 15.0826706063 Ha per carbon atom. Its previously ignored
physical-limit regression is now an ordinary passing test.

Complete energy/Fock density derivatives and all 24 frozen-density graphite
geometry stencils pass. Lithium charge transfer changes direction in the
accepted intercalation calculations. Kernel preparation becomes much cheaper;
no extra AO matrix, density transform, or matrix multiplication is introduced
into the prepared SCF Fock path.

Battery-voltage accuracy remains unqualified. Original-cell 2x2x2 arithmetic
improves from -368.314419 to -34.878229 V. A separately executed matched-host
panel gives -2.807543 V overall. That result still has the wrong insertion sign
and is unconverged. Primitive LiC12 and the larger matched graphite calculation
remain explicit electronic-root failures.

## Implemented physical approximation

The old MFX builder used an unweighted infinite image sum of the interaction
with the finite-cell coherent Gamma density. The new point-kernel construction
restricts the interaction to the electronic supercell's Wigner-Seitz domain.
For the atom-centered monopole endpoints of the SI148 Mulliken approximation,
this gives

\[
\gamma^{\mathrm{WS}}_{AB}
=\gamma_{AB}\!\left(\min_{\mathbf L}|\mathbf R_A-\mathbf R_B+\mathbf L|\right).
\]

Every one of the four SI153 placements uses this same symmetric coefficient.
The existing combined KFOCK density contractions, live shell-charge response,
onsite terms, spin factors, finite-system code and parameter values are kept.
The short-range bond-order correction retains its existing separate owner.
No screening-sign flip, fitted coefficient, charge clamp or voltage offset is
introduced. This is a defined finite-size approximation; it still requires
actual electronic-supercell convergence.

The physical source is `crates/tb/src/xtb/gxtb/exchange/wigner_seitz.rs`.
`exchange/periodic.rs::mfx` delegates to it, so coefficient preparation and its
explicit derivative use the same geometry. The old image sum is retained only
under `gxtb-audit` as `mfx_lattice_sum`; production has no alternate-mode switch.

The construction is adapted from Sundararaman and Arias, Phys. Rev. B 87,
165122 (2013), DOI 10.1103/PhysRevB.87.165122, Sec. II A, Eqs.10-12, to the
screened g-xTB point kernel in SI148/149/153. The rendered paper page is retained
under `benchmarks/gxtb-ws-exchange-20261010/ws-reference-page4.png`.
This work does not claim an implementation of full Gaussian four-center MIC
integrals or transfer the paper's Coulomb convergence proof to the complete
empirical g-xTB functional.

## CPU design and cost

The closest-vector calculation is performed once per unordered atom pair and
shared by its shell pairs. It uses the actual Euclidean lattice metric, with
reciprocal-norm bounds to enumerate a complete finite candidate set. Fractional
rounding provides an initial upper bound; it is insufficient by itself for skew
cells. No candidate-image vector is allocated. Invalid geometry, excessive
coordinate magnitude and pathological search extents are explicit errors.

The scalar-only and derivative traversals use const-generic specialization.
Derivative-only vector/dyad work is removed from scalar preparation. Existing
coefficient storage feeds the unchanged prepared KFOCK writer; there are no
additional AO matrices, FFTs, eigensolves or density transformations in an SCF
iteration. The older long-range image traversal is absent from production MFX.

The cost experiment uses one executable and fixed geometry, overlap, density
and shell charges. It times coefficient preparation separately from the actual
`DenseFockContribution::add_fock` writer. Three isolated process runs each use
reversed raw/WS pairs, giving 12 batches per variant per fixture; each warm
batch contains 32 Fock calls after two warmups. Results are medians:

| Case | Old MFX preparation, ms | WS preparation, ms | Old warm Fock, microseconds | WS warm Fock, microseconds |
|---|---:|---:|---:|---:|
| Graphite, primitive, 16 AOs | 104.535313 | 0.002167 | 12.669250 | 12.317062 |
| Graphite, 2x2x1, 64 AOs | 333.068021 | 0.020209 | 218.754516 | 219.085188 |
| LiC6, primitive, 28 AOs | 187.194417 | 0.003417 | 36.902984 | 36.925797 |
| LiC6, 2x2x1, 112 AOs | 681.206479 | 0.060188 | 868.824859 | 867.055297 |

Warm-Fock median differences range from -2.780% to +0.151%, with overlapping
observed timing ranges. These results support negligible added steady-state
cost. Literal zero wall-time overhead and whole-SCF speedup are not claimed;
the changed physical operator can change the number of electronic iterations.
The measured preparation improvement concerns MFX coefficient construction
alone. It excludes integral, electrostatic, dispersion and full SCF preparation.
The two resource-recorded processes peak at 60,784,640 and 62,898,176 bytes RSS;
each process executes both variants, so no per-variant RSS claim follows.

## Numerical validation

`gxtb_ws_exchange` has three passing tests. The localized-density test exercises
both ordinary and s-depleted occupations for graphite, Li metal, LiC6 and LiC12:
eight energy comparisons and eight Fock comparisons are exactly zero in the
reported floating-point results. The independent nonorthogonal four-index
SI148 exchange contraction agrees with the dense Fock to 9.71445e-17 Ha.
Its bilinear-symmetry error is 3.03577e-18; the density finite difference passes.
The isolated coordinate/affine-strain error is 3.26229e-10 in the test's native
units. Atom translation, unimodular lattice relabeling, finite isolation and
skew-cell nearest-image checks pass.

All four `gxtb_exchange_theory` tests pass, including the previously failing
localized-band gate. The old raw-kernel pathology remains reproducible through
the explicitly historical audit path. Two historical kernel-sampling tests
also pass; they characterize the old approximation and do not select it.

The complete graphite density regression and both LiC mixed-spin regressions
pass. Their fixed-cell energy/Fock finite-difference tolerances are unchanged.
A WS support domain grows with the supercell, so its exchange energy is not
invariant under the old coherent density lift. The measured size-dependent
energy and Fock changes now must equal an independently assembled SI153
prediction. All other component covariance requirements remain unchanged.
This replaces an obsolete equality with a quantitative physical prediction.

All 24 unchanged complete graphite frozen-density geometry stencils pass.
Maximum fixed-P/Pulay error is 2.88126e-7; independent metric-transport error is
3.16548e-7. Force rows are in Ha/Bohr and strain rows in Ha. The complete finite
isolation test and the native finite Li2/LiH/methane controls pass. Two periodic
kernel unit tests and all 10 crate doctests pass. Plain CPU library compilation
passes. These are scoped gates; full-workspace and GPU acceptance are separate.

At exact WS-face ties the energy is continuous and its derivative can be
nonunique. The implementation returns the equal-weight branch response. Smooth
force/strain validation applies away from these crossings. The boundary
convention is explicit and remains relevant to small-cell relaxation; no
claim of global differentiability is made.

## Measured electronic effect

At the original-cell 2x2x2 sampling, the Li Mulliken charge in LiC6 changes from
-1.382224 to +0.903369 electron charge units; LiC12 changes from +0.003440 to
+0.841488. In the 2x2x1 cells, the new values are +1.232450 and +1.000067.
These changes remove the previously observed large negative Li populations in
the tested accepted compounds. They do not establish complete bulk accuracy.

A separate bounded primitive LiC6 root search finds energy -245.9221068465 Ha,
slightly below its ordinary -245.9220312263 Ha baseline. Its Li Mulliken charge
is +2.072085 while its independent Lowdin charge is +0.843732. The large
partition difference is explicitly retained; Mulliken charge is not a literal
count of electrons removed from an isolated lithium atom. Lowdin Li populations
are 0.086956 s and 0.069313 p electrons. Mean carbon populations are 1.046716 s
and 3.093906 p electrons. The earlier primitive LiC6 Li p population was about
4.389 electrons. Thus the pathological Li p filling is removed in this test.
The bounded frontier probe has no negative direction; full coupled stability
remains unproven. The separate bounded LiC12 search still fails qualification.

## Voltage and sampling

The original primitive fixtures differ in their physical sizes: graphite has
an approximately 2.456 Angstrom in-plane vector, while LiC6/LiC12 have about
4.307/4.280 Angstrom vectors. Equal integer replication therefore gives different
reciprocal resolution and different WS supports. Equal mesh labels alone are
insufficient for cancellation of finite-size errors.

First, repeat the same original-cell baseline policy. All energies are
normalized to C6 for the hosts and one atom for lithium metal:

| Original-cell mesh | Previous overall, V | WS overall, V | WS first / second interval, V |
|---|---:|---:|---:|
| Primitive | Different earlier root-search policy | -179.105426 | Withheld: LiC12 unqualified |
| 2x2x1 | -663.390386 | -46.085551 | -134.556299 / +42.385196 |
| 2x2x2 | -368.314419 | -34.878229 | -89.014079 / +19.257621 |

Eleven of twelve original-cell phase cases qualify numerically. The missing
primitive LiC12 energy is never substituted by its failed iterate.

Second, the new opt-in `gxtb_ws_matched_phase` uses a common 12-carbon host cell:
graphite is expanded by a determinant-three sqrt(3)-by-sqrt(3) in-plane lattice
transform; LiC6 is doubled along c; LiC12 already has 12 carbons. The geometry
construction preserves threefold carbon coordination. All three host phases
then use 2x2x1 replication of those common cells, with a 3x3x3 lithium-metal
reference. Their physical cell dimensions are comparable; individual cell
relaxation and independent phase convergence still remain necessary.

This matched panel has four qualified states from one source and executable:
first interval -2.554669 V, second -3.060418 V, overall -2.807543 V. LiC12 is
0.126437 eV per C6 below the sampled endpoint tie line. These are formal
zero-temperature electronic energy differences, with unrelaxed geometries.
They still have an incorrect insertion-voltage sign.

A second matched 2x2x2 host panel was executed. Both intercalation phases
qualify, but graphite fails SCF qualification. Consequently the second matched
voltage is withheld and there is no successive-mesh voltage-convergence claim.
The corrected matched LiC6 at that size has Li Mulliken charge +0.772593.
The lithium-metal reference is reused from the same qualified 3x3x3 calculation.
`admitted_voltage_prediction_V` remains null throughout.

## Evidence and remaining work

`benchmarks/gxtb-ws-exchange-20261010/report.py` regenerates `final-evidence.json`.
It checks per-run source stability, nonzero executed tests, executable hashes,
phase identities, normalization, derivative-state energy agreement, within-panel
source/binary consistency and a common production-source fingerprint. The
ordinary and matched harnesses have separate declared source/executable identities.
The additional matched test file is the only source-set difference between them.
Voltage algebra, missing-intermediate handling and nonfinite/boolean rejection
have independent arithmetic controls in the reporting script.

Exact manifests and stdout/stderr are the `ws-*` files under
`benchmarks/gxtb-cpu-phase-repair-20261009/`. Initial failed covariance assertions
are retained as `ws-integrated-*`; the corrected analytic finite-size assertions
pass under `ws-predicted-*`. Preparation and warm-writer logs, binary hashes and
resource summaries are `cost*.json`, `cost*.stdout`, `cost*.stderr` in this folder.

The next physical gates are independently stable same-sector roots, relaxation
of each actual phase, matched physical sampling and 10-20 mV reaction-energy
convergence. The recovered-kernel screening-asymptote discrepancy also remains
open; this change preserves its parameter convention. The identified localized
MFX alias is fixed. A scientifically credible battery voltage is still open.

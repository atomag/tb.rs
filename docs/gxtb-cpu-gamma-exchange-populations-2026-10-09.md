# CPU Γ exchange, populations, and electronic-state qualification

Date: 2026-10-09. Scope: CPU-f64, real Γ matrices, Born–von Kármán supercells.
This is an implementation and numerical-evidence checkpoint. It does not close
the project's bulk-theory or battery-voltage acceptance gates.

## Outcome

Two demonstrated CPU periodic defects are repaired: repulsion self-image
counting and a mismatch between affine and symmetric-strain derivative
conventions. The complete graphite fixed-density regression and the
24-stencil fixed-density geometry regression now pass. A stronger
nonuniform, spin-polarized Li/C regression also passes, including the direct
KFOCK contraction, its live shell-charge response, physical runtime Fock,
periodic folding, image relabeling, and cache re-entry. An independent balanced
restricted/unrestricted representation check is exactly equal for all tested
energy and Fock quantities.

No numerical KFOCK coefficient or Li/C reference occupation was changed: the
current evidence does not justify such a change. The existing bulk exchange
operator is a lattice extension of a finite kernel, and remains distinct from
released periodic parity.

Electronic-state selection is a real unresolved issue. A bounded orbital search
finds graphite states substantially below the ordinary SCF result. The selected
lower state has no resolved negative eigenvalue in either complete real
fixed-spectrum restricted or balanced-unrestricted Hessian; tiny native
occupation-difference modes remain numerically unresolved. Population
checks confirm that the extreme Li charge is also present in an orthogonal
population partition. The recorded four-phase energy differences remain
physically inadmissible as battery-voltage predictions.

The authoritative overall theory status remains in
[the ownership-closure plan](superpowers/plans/2026-07-13-full-gxtb-theory-recovery.md).
This checkpoint does not promote that status to FULL-PARITY.

## Source-backed CPU repairs

### Periodic repulsion image counting

The relevant repulsion energy is

```text
E_rep = 1/2 Σ'_(A,B,T) Z_A(q_A) Z_B(q_B) K_AB(T).
```

The off-diagonal atom-pair loop writes symmetric matrix entries. A periodic
self-image has A=B, so writing both symmetric entries writes the same diagonal
entry twice. This broke primitive/supercell covariance, including the
charge-dependent Fock contribution.

The checked-in reference
`ref/tblite/src/tblite/repulsion/effective.f90` gives the half-weighted self-image
energy and strain convention. Its audited SHA-256 is
`41f3ff370a59daba5687d00c47b804c14c8af0837da4c51d3a83d594fe079ed5`.

Changes in `crates/tb/src/repulsion/gxtb.rs` and
`crates/tb/src/xtb/gxtb/model.rs`:

- The CPU model selects `GxtbRepulsionImageConvention::PeriodicPairs`.
- A diagonal image is written once; distinct-atom symmetric entries are written twice.
- Coordinate, CN, and strain derivatives use `PeriodicPairEnergy`, including
  the matching half-weight on a self-image response.
- The image convention participates in the cache identity.
- Released doubled-diagonal scalar behavior and historical derivative behavior
  remain explicitly named audit routes. Molecular terms are unaffected by the
  periodic self-image change.

The charge derivative is obtained from the same symmetric repulsion matrix;
it is not patched with a fitted offset. Both CPU cache owners and both CPU
gradient owners were reviewed. GPU/resident conventions were not changed and
are not covered by this CPU parity claim.

### Controlled graphite before and after

These are fixed-density representation errors, not independently optimized
SCF energy differences.

| Quantity | Before repair | After repair |
|---|---:|---:|
| Repulsion energy covariance, Ha per C4 | 2.8479962e-2 | 8.882e-16 |
| Repulsion Fock covariance, Ha | 6.7333946e-5 | 4.337e-18 |
| Complete energy covariance, Ha per C4 | Failed | 8.299e-12 |
| Complete Fock covariance, Ha | Failed | 4.079e-12 |
| KFOCK energy covariance, Ha per C4 | Already consistent | 8.306e-12 |
| Complete density finite-difference error, Ha | — | 8.797e-10 |

The assertions retain 1e-8 representation tolerances and 2e-6 density-derivative
tolerance. The main regression is
`gxtb_graphite_gamma_exchange_density_consistency` in
`crates/tb/tests/gxtb_graphite_gamma_density.rs`.
The repaired ordinary graphite Γ SCF energy is lower by approximately
0.0427201 Ha per C4; that small correction does not explain the much larger
exchange/root differences.

### Consistent anisotropy strain integration

The main H0 derivative accumulates a covector for symmetric strain, following
`ref/tblite/src/tblite/xtb/h0.f90` lines 450–452. Its audited SHA-256 is
`ac2201bde51a4444f5aa274653e75b26a3f8a4d459eb8e641ae1fed6f8b31ed6`.
The later anisotropy-field API returns the full affine covector G=dE/dA.
For a symmetric strain epsilon,

```text
G:epsilon = sym(G):epsilon.
```

The normal periodic post-H0 integration boundary in
`crates/tb/src/xtb/singlepoint/final_derivatives.rs` now adds sym(G).
The independent full-affine field API remains unchanged, including its
nonstationary rotational response. This is a source-backed conversion between
tensor conventions, not a fitted cancellation or a global stress projection.

Independent before/after records show exactly identical energies, all scalar
components and populations, P, C, occupations, orbital energies, S, fresh
physical Focks, orbital W and Cartesian gradients at both tested centers.
All 48 displaced scalar/source/metric records are also exactly identical.
Only the intended final strain contribution changes. The executed geometry
source is identical before and after; later metadata-label edits have no
numerical content.

## What the KFOCK audit establishes

The pinned released x64 executable is
`ref/xtb-gxtb/gxtb_x64/bin/xtb`, SHA-256
`1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26`.
Static source-boundary evidence gives the finite-kernel intercept
−0.2960502355, slope +0.018511538388678535, and radial power 1.
The negative damping parameter is real released behavior; flipping its sign
is not a justified repair. The rendered SI's indexed and matrix Fock formulas
have a coefficient discrepancy, so an isolated printed coefficient is not a
sufficient reason to alter the recovered runtime owner.

Static recovery shows a periodic branch in the named Mulliken-kernel wrapper
calling `get_gmulliken_3d_.A`, inspected at 0x1bf0130, whose body zero-fills its
output. This is not a captured top-level physical periodic SCF execution. It
does not establish whether the branch is supported, inactive, or a stub, and
does not establish complete released PBC energy/Fock parity. It therefore
does not justify changing physical periodic exchange to zero.

The current nonzero `crates/tb/src/xtb/gxtb/exchange/periodic.rs` is an
absolutely convergent lattice extension of the finite kernel, with a declared
1e-14 tail bound for the relevant negative-beta kernels. Finite binary
agreement, periodic internal consistency and physical bulk-model validation
remain separate claims.

The curated released-water KFOCK owner test passes its 1e-12 threshold.
Two stronger existing absolute-reference panels also pass on the final CPU
code: ten dense physical-spin KFOCK matrices across six finite fixtures,
including methane, and 48 named electronic scalar components plus six
subtotals, all at the unchanged 1e-10 thresholds. These compare against
released accepted-density captures; they are not merely energy/Fock
self-consistency tests and are not live total-SCF parity claims.

An independent read-only archive audit compares 44 generated parameter tables
and 176 Li/C/global scalar entries with the released static object. Every
active value is bitwise exact. Eight inactive H0 table-padding entries differ
only by the existing normalization of -0.0 to +0.0. No finite Li-containing
released KFOCK/population capture was found in the available fixture panel.
See [the parameter-reference audit](../benchmarks/gxtb-cpu-gamma-20261009/lic-parameter-reference-audit.md)
for the extraction method, source hashes and this coverage boundary.
See [the detailed reference audit](../benchmarks/gxtb-cpu-gamma-20261009/exchange-reference.md)
for addresses, source distinctions, and the documentation correction.

### Representation and spin coverage

Let U be N vertical identity blocks divided by sqrt(N). The coherent density
lift is P_sc = N U P Uᵀ. At fixed physical input density,

```text
E_sc/N = E_primitive,     Uᵀ F_sc U = F_primitive.
```

The nonzero metric occupations are multiplied by N. This matters: neutral
graphite with P=S⁻¹ admits a twofold lift at the Pauli boundary, but not a
neutral fourfold coherent lift. The original neutral fourfold proposal was
rejected and retained as a failed attempt; the separate fourfold charged
diagnostic is not a neutral physical state.

The graphite center has SP=PS=I. A first derivative there cannot exercise every
term quadratic in off-diagonal overlap products. The second regression,
`gxtb_lic6_gamma_mixed_spin_exchange_density_consistency`, therefore uses two
noncommuting neutral LiC6 density centers, separate alpha/beta channels,
four perturbation families, and two finite-difference steps:

- Electron number 25 → 50 and spin excess 1 → 2 are replicated consistently.
- Alpha-only, beta-only, charge, and spin perturbations remain Pauli-admissible.
- Every displaced density is checked in the full overlap metric.
- S, SP, SPS, 17 energy/Fock components, physical runtime Fock, direct KFOCK,
  live shell response, image relabeling, and A→B→A cache reuse are checked.
- Fixed-shell KFOCK finite differences are separated from the live shell
  chain rule, so one response cannot hide the other.

| Strong mixed-density gate | Maximum observed error |
|---|---:|
| Energy covariance, Ha per input cell | 1.359e-11 |
| Folded Fock covariance, Ha | 1.612e-10 |
| Complete component density derivative, Ha | 1.289e-9 |
| Fixed-shell direct KFOCK derivative, Ha | 1.349e-9 |
| Live KFOCK shell chain rule, Ha | 1.644e-9 |
| Physical runtime Fock, Ha | 4.441e-15 |

All 32 finite-difference records pass. SP−PS is at least 0.00381557 in absolute
maximum norm and off-diagonal SP is at least 0.00210318. Maximum lifted
alpha/beta occupations are 0.937286/0.864982, so this is not a boundary-only test.

The separate
`gxtb_lic6_gamma_balanced_restricted_unrestricted_density_identity`
checks R[P] against U[P/2,P/2] at nonuniform Li2C12 densities in 2×1×1 and
1×1×2 representations. Complete energy, physical Fock, KFOCK energy, direct
matrix, shell source, and shell Fock are bitwise equal in both cases. This
independently checks the restricted/unrestricted scale, which an internally
consistent but incorrectly scaled energy/Fock pair could otherwise evade.

## Li/C population audit

The table reference occupations remain unchanged:

| Element | s reference | p reference |
|---|---:|---:|
| Li | 0.38996458732473 | 0.61003541262674 |
| C | 1.03539398945965 | 2.96460601049032 |

The production convention is q0=n0−Nalpha−Nbeta and q1=Nbeta−Nalpha.
Small reference-table rounding is preserved. Restricted density is spin-summed;
unrestricted density has separate physical alpha/beta channels.

The old phase report assumed the first atom was Li and all later atoms were C.
That misclassified later Li atoms after replication. It now groups by actual
element, retaining counts, indices, ranges, shell populations, scalar Tr(PS)
cross-checks, and cached-charge residuals.

The independent Löwdin diagnostic uses the full, untruncated S^(1/2) and
D_sigma=S^(1/2) P_sigma S^(1/2). It checks complete density eigenoccupation
bounds, total and per-spin electron targets, atom/shell/AO maps, eigensystem
residuals, and a positive-metric lower bound based on observed reconstruction
error. Positive AO diagonals alone are never taken as proof of Pauli
admissibility. Six analytic tests include a genuine Mulliken partition artifact,
an invalid spectrum with apparently valid diagonals, a hidden spin transfer,
and an unresolved metric eigenvalue.

| Phase | Γ replication | Mean Li Mulliken q | Mean Li Löwdin q | Max force, eV/Å |
|---|---|---:|---:|---:|
| LiC6 | 1×1×1 | −3.617641 | −3.417388 | 23.9763 |
| LiC6 | 2×2×1 | −2.059240 | −2.084533 | 9.81393 |
| LiC12 | 1×1×1 | −3.815192 | −3.431847 | 6.16353 |
| LiC12 | 2×2×1 | −1.679140 | −1.652662 | 0.663363 |

All four density diagnostics pass the numerical particle and Pauli checks.
Their overlap condition numbers are approximately 19.4–24.4, with smallest
eigenvalues approximately 0.215–0.245; no eigenvectors are discarded.
The extreme negative charge therefore persists beyond a Mulliken-only
partition artifact. Neither partition is a physical state certificate, and
neither is used to clamp or retune the production density.

## CPU electronic-root algorithm and measured branches

The existing CPU certificate verifies strict convergence, particle counts,
the physical-Fock commutator, density representation, the occupied projector,
and an independent ordinary restart. Those conditions do not certify an
orbital minimum.

The initial limited probe tests up to three occupied by three virtual orbitals
per spin channel using exact metric-preserving rotations. It recomputes the
complete energy, including current charge-dependent repulsion and revD4.
Two angular steps, finite-step uncertainty, a Richardson slope, and center
energy agreement distinguish actual negative curvature from numerical noise.

Primitive graphite has two resolved negative directions; primitive lithium
metal has three among the three tested. Some larger-cell states have no
negative direction in this limited probe, which is not a full Hessian result.

The bounded escape workflow is:

1. Copy a qualified incumbent and its orbital frame immutably.
2. Rebuild every trial directly from that frame with unchanged occupations.
3. Recompute charges, multipoles, exchange, repulsion, and dispersion.
4. Require descent relative to the same complete scalar-energy owner.
5. Submit the best actual trial state to strict ordinary root qualification.
6. Select only a lower qualified root and re-probe it.
7. Preserve failed line samples, failed SCFs, ties, all work, and every branch.

Twelve small-angle seeds (±0.005, ±0.01, ±0.05 for two directions) all returned
to the original graphite saddle, despite genuine starting energy decreases.
A separate geodesic search expands through 0.05, 0.1, 0.2, 0.4, 0.8 and π/2,
with at most 16 golden refinements once a bracket is found. At π/2 an
occupied/virtual pair is swapped up to sign; PSD, particle count and the metric
occupation spectrum are preserved.

| Qualified graphite branch | Energy, Ha per C4 | Negative directions in limited probe |
|---|---:|---:|
| Ordinary initial SCF | −251.02807360278024 | 2 |
| First geodesic round | −261.81819834402944 | 1 |
| Second geodesic round | −272.57108665349915 | 0 |

The iterated experiment uses at most three rounds, twelve candidate SCFs and
3000 candidate-plus-restart cycles. The observed run used two rounds, six
lines and 36 line-energy evaluations.

The selected state is now checked with complete real fixed-spectrum Hessians.
Every exactly unequal occupation pair is included, with no occupation cutoff
or rounding. Each column uses fresh complete physical Focks at ±0.001 and
±0.0005 radians and the gradient in the displaced orbital frame,
g_ij=2(f_i-f_j)(C^T F C)_ij. This retains the orbital-gap contribution that an
AO-Fock-only finite difference would omit.

| Selected-state Hessian | Directions | Fock calls | Resolved negative modes | Unresolved near-zero modes | First resolved positive eigenvalue, Ha/rad² |
|---|---:|---:|---:|---:|---:|
| Restricted | 71 | 285 | 0 | 7 | 0.202180264959 |
| Balanced unrestricted | 142 | 569 | 0 | 14 | 0.101090132479 |

The respective curvature-resolution estimates are 2.34132e-4 and
1.66175e-4 Ha/rad². Finite-difference remainder estimates remain estimates;
eigensystem residuals are independently checked, at approximately 1.34e-15
and 1.95e-15 relative norm. The restricted matrix agrees with
Haa+Hab+Hba+Hbb to 2.51e-11 per element; alpha/beta blocks are exactly
symmetric and charge/spin mixing is negligible.

The native C reference populations yield 15.999999999799877 electrons and
a frontier restricted occupation of 1.9999999997998774; the first seven
occupations are exactly 2. An initial integer-only
Hessian admission failed explicitly before any Fock call; that failed run is
retained. The diagnostic was extended to the complete exact native spectrum,
not to rounded occupations. The additional tiny-difference directions explain
the seven/fourteen unresolved modes.

Six analytic Hessian tests pass, including a coupled negative mode whose
individual coordinate curvatures are all positive, moving-frame gap and spin
normalization, nonorthogonal metrics, exact near-integer populations, and
preflight budget/invalid-center rejection. Both physical probes leave the
selected root, its energy and work counters unchanged. These results support
the stated real, fixed-spectrum local manifolds; they do not certify a global
ground state, complex/spin-mixing directions, occupation changes or geometry.

A reviewed diagnostic defect was corrected: line descent had used the SCF
energy even though its allowed offset from the fixed-density energy exceeded
the tiny descent threshold. Line comparisons now use the same fixed-density
energy baseline; the SCF scalar remains separately recorded for candidate
selection. A flat-objective offset regression proves that this cannot create
false descent. The observed 10–21 Ha improvements are far larger than that
numerical offset.

See [the root-search design note](../benchmarks/gxtb-cpu-gamma-20261009/orbital-root-search-design.md)
for ownership, cycle accounting, and the distinction between an orbital-only
minimum, an Aufbau fixed point, and stability against occupation changes.

## Complete force and stress gate

The tests use declared 0.03/0.02 Bohr graphite distortions and primitive and
twofold representations. They retain nonzero carbon force, isotropic strain,
xy and yx shear, symmetric shear, exact rigid rotation, and two step sizes.

The doubled center initially failed strict qualification. Default, polished,
zero-charge, periodic-Pulay, thermal and AFM attempts are retained. A separate
128-Pulay-plus-ordinary experiment stayed inside 250 cycles but failed.
One declared 384-Pulay-plus-128-ordinary/restart experiment qualifies the
center without changing production settings or tolerances.

A continued-SCF xy stencil then exposed a 3.74256e-5 Ha discrepancy against
2e-6 tolerance. Independent frozen-P plus orbital-Pulay and full-metric
transported-density stencils reproduced it without displaced SCF. Additional
yx, symmetric-shear and rotation checks localized the mixed tensor convention:
symmetric shear already passed, while the tensor carried a spurious
7.50227e-5 Ha rotation term and the independent scalar rotation derivative was
at most 4.97e-9 Ha.

After the source-backed integration correction:

| Geometry check | Maximum observed absolute error |
|---|---:|
| 24 complete fixed-P/orbital-Pulay stencils | 2.50117e-7 |
| 24 independent metric-transport comparisons | 2.87640e-7 |
| Qualified continued-SCF doubled xy shear at h=1e-5 | 8.57155e-8 Ha |
| Scalar rigid-rotation derivative | 4.97380e-9 Ha |
| Anchored field-only affine component derivative | 6.85e-12 |

Force rows use Ha/Bohr and strain/rotation rows use Ha per input cell.
All frozen geometry gates pass their unchanged tolerances. Their field-only
energy anchors agree with static H1 to below 2.6e-19 Ha. A separate
frozen-field integral helper has a residual up to 1.22e-6 on matching
symmetric/cartesian contracts, within its declared 2e-6 gate; no stronger
component-parity claim is made.

The original continued-SCF test remains a failing opt-in gate because four
doubled-cell stencils have an unqualified side: both carbon-force step sizes,
coarse isotropic strain and coarse xy shear. Every stencil with both sides
qualified now passes. The remaining failures are preserved electronic-root
failures, not relabeled as analytic derivative successes. No additional
iteration budget or relaxed tolerance is inferred from the repaired tensor.

## Scalable CPU algorithm design

The [CPU phase-root and sampling plan](../benchmarks/gxtb-cpu-gamma-20261009/cpu-phase-root-and-sampling-plan.md)
specifies the next implementation boundary. The present dense Hessian is a
small-fixture reference: its 600-call cap permits at most 149 directions.
Doubled graphite and primitive LiC6/LiC12 exceed this cap and must not
silently inherit a stability certificate from a limited frontier probe.

The planned scalable path uses one complete fixed-geometry energy/Fock/state
owner, matrix-free Hessian actions from exact metric-preserving trials,
bounded lowest-mode iteration, independent residual and scalar-curvature
checks, and the same transactional root selection. Its first validation must
reproduce the completed 71/142 dense matrices and an actual negative mode.
A positive Ritz value from a partial subspace is explicitly limited-search
evidence, not exhaustive positivity.

This larger-phase matrix-free path is designed, not implemented or enabled.
The existing phase harness has not yet integrated the geodesic/dense workflow.
The plan also specifies consistent spin sectors, final-state reprobes after
polishing, complete source cohorts, geometry relaxation, translational
symmetry, independent phase sampling, and convex-hull admission of LiC12.

## Repeated phase-energy panel

These are the baseline solver workflow's stationary states on the supplied
structures, recalculated with the final CPU code after both repairs. The
twelve-case rerun completed: eleven states are numerically qualified and the
same LiC12 stacking case remains unqualified. Every phase's qualification
status, available energy, KFOCK energy, Li charge and population report is
exactly identical to the prior source cohort. All source, binary and fixture
guards pass.

The separate graphite geodesic branch is not inserted into this phase cohort.
The general phase/root workflow remains an explicit next implementation gate.

| Phase / input cell | 1×1×1 Γ, Ha | 2×2×1 Γ, Ha per input cell | 1×1×2 Γ, Ha per input cell |
|---|---:|---:|---:|
| Li bcc / Li2 | −15.3495713104 | −31.8957648810 | −42.9809676674 |
| Graphite / C4 | −251.0280736028 | −181.2570914770 | −206.5006718682 |
| LiC12 | −588.1115032801 | −487.0149493219 | Unqualified |
| LiC6 | −362.2190487837 | −263.4516753894 | −298.3297848478 |

All successful derivative/translation records meet the declared primitive
translation tolerance. This does not imply point-group or orbital stability.
The 2×2×1 Li-metal root has two detected negative directions and a 70.345 eV/Å
maximum force. Symmetry-zero forces in other cases do not establish cell
relaxation; their stress can remain large.

Odd-electron primitive LiC6/LiC12 use unrestricted spin excess one. Even-copy
baseline supercells use restricted spin excess zero. Thus these changes include
spin/branch selection as well as sampling; they are not a clean isolated
Brillouin-zone quadrature error estimate.

### Formal voltage arithmetic, explicitly unadmitted

For a C6 basis, G0=1.5 E(C4), G0.5=0.5 E(LiC12), G1=E(LiC6), and
mu_Li=0.5 E(Li2). Each voltage divides the reaction energy by its actual
0.5 or 1 transferred Li, using 27.211386245981 eV/Ha.

| Γ replication | C6→LiC12, V | LiC12→LiC6, V | Overall C6→LiC6, V |
|---|---:|---:|---:|
| 1×1×1 | −4697.977894 | +3500.794056 | −598.591919 |
| 2×2×1 | −1978.382273 | +651.454710 | −663.463782 |

Normalization closes to roundoff. These are diagnostic arithmetic results,
not battery predictions. LiC12 also lies above the sampled graphite/LiC6
endpoint tie line by 2049.69 and 657.459 eV per C6, respectively, so these
sampled energies do not support assigning two equilibrium plateaus.
The stacking cohort remains incomplete because LiC12 is unqualified.

The JSON field `admitted_voltage_prediction_V` remains null. Relaxation and
a 10–20 mV phase-difference convergence claim remain blocked by physical
root, geometry and sampling gates.

## Reproducibility and evidence

All files below are under `benchmarks/gxtb-cpu-gamma-20261009/` unless a source
path is given. The final build is
`build-20261009T040656610501Z/build.json`:

- Final source manifest SHA-256:
  `ccd886625af5560de6d981882fd0526f39992bc2f3d986544722d8563f1bd702`.
- Final executable SHA-256:
  `944d7a4db20f884d2a860de9f5ab8d13933ceba8025bfd5fdf905ab597b9e695`.
- Final twelve-case execution manifest:
  `final-phase-cohort-20261009T040820723569Z.json`.
- Exact cross-cohort energy/population and source-guard comparison:
  `final-cohort-comparison.json`.
- Rust 1.100 nightly, f7575a9da (2026-09-24), aarch64 Apple CPU.
- All four fixture hashes, source and binary before/after checks, commands,
  output, strict controls, recovery attempts and per-run timings are retained.

The earlier build `build-20261009T024545666166Z/build.json` and all twelve
earlier cases remain separate. Its source SHA is
`88db820321e3b0c97435c1b41eabf35291da496f3ffa8bfed13479453ea04ce5`.
The only production-manifest change between the two phase panels is
`crates/tb/src/xtb/singlepoint/final_derivatives.rs`. The complete summary
contains 24 phase records across two source snapshots; it never combines
their phase energies into a shared voltage cohort. Final-source voltage
arithmetic has two complete mesh cohorts and one explicitly incomplete
stacking cohort. Physical voltage admission remains null.

`run_cpu_gamma_panel.py` builds and records individual cases and assembles
`panel-summary.json`. Cohorts require identical source, executable, complete
fixture set and replication. Ten pure policy tests cover normalization,
tie-line ordering, parser failures, incomplete attempts and cohort isolation.

Useful commands from the repository root:

```sh
python3 benchmarks/gxtb-cpu-gamma-20261009/run_cpu_gamma_panel.py --build
python3 benchmarks/gxtb-cpu-gamma-20261009/run_cpu_gamma_panel.py --phase graphite --mesh 2,2,1
python3 benchmarks/gxtb-cpu-gamma-20261009/run_cpu_gamma_panel.py --summarize
```

Focused Rust tests use CPU release mode and `gxtb-audit`. The available offline
cache on this host needs:

```sh
cargo --config 'source.vendored-sources.directory="target/response-vendor"' test --offline --locked --release -p tb --features gxtb-audit --test gxtb_lic6_gamma_density
```

The opt-in full force/stress and root-search experiments require their exact
test name and `-- --exact --ignored --nocapture`. They are diagnostic/release
gates with explicit failed states, not a substitute for the physical admission
conditions above. No GPU run, Python-plugin replacement, parameter fitting,
charge clamping, structure replacement, or commit is claimed by this checkpoint.

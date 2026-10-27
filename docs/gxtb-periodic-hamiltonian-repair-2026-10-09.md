# Periodic physical Hamiltonian: repair and voltage diagnosis

Date: 2026-10-09. Repository: ctb.rs, atomli tight-binding backend.
Scope: CPU-f64, real Gamma matrices and explicitly repeated cells.

## Result

The missing periodic dipole-quadrupole (DQ) and quadrupole-quadrupole (QQ)
electrostatic terms are now implemented in the physical CPU Hamiltonian.
Their scalar energy, moment potential/Fock, coordination-number response,
Cartesian force and strain derivative use the same interaction and numerical
cutoff. The formerly failing finite-system isolation test now passes.

The voltage remains physically unacceptable. At the selected primitive states,
combined exchange contributes -1457.195892 V to the total -1478.047093 V overall
insertion energy difference. Its noncentral gamma-image contribution is
-1262.577250 V. This locates the dominant numerical contribution; it does not
establish a unique defect in the periodic exchange functional or its solver.
The independent kernel sum rejects a simple image-counting explanation in the
exercised same-atom Li channels. Severe Gamma-cell dependence remains, together
with unresolved electronic minima and unrelaxed structures.

## Implemented change

`crates/tb/src/xtb/gxtb/multipole/periodic_higher.rs` implements the two higher
multipole ranks from SI Eqs. 116/117. DQ decays as R^-4 and QQ as R^-5, so their
three-dimensional lattice sums are absolutely convergent. The finite numerical
operator uses an 80 Bohr radial cutoff and a 10 Bohr quintic window. This is a
controlled truncation, with an explicit component-level cutoff API; an infinite
tail or relaxed-state cutoff certificate is not claimed.

The geometry cache stores bare 3-by-6 DQ and 6-by-6 QQ tensors for each unordered
atom pair. Scalar and moment responses consume the same tensors. Analytic
geometry derivatives independently use the existing SI pair derivative owner,
including the radial-window derivative. Dipole response-scale derivatives
remain finite at zero scale. Periodic self images carry the half pair weight;
only the zero-translation same-atom interaction is excluded. Image and pair
work have explicit preflight limits.

`crates/tb/src/xtb/gxtb/multipole/electrostatics.rs` now includes these ranks in
physical periodic energy, potential and response paths. The explicitly named
historical released-binary replay still has zero DQ/QQ, preserving its different
contract. The old three-rank resident test helper rejects a request for physical
higher-rank Focks. GPU physical delivery is outside this checkpoint.

The first complete graphite geometry test exposed a tensor-convention mismatch
introduced at the integration boundary. The higher-rank pair API returns the
full affine derivative G=dE/dA; normal H0 uses symmetric strain. In
`crates/tb/src/xtb/singlepoint/derivatives/gxtb.rs`, only the new higher-rank sigma
contributions are converted to sym(G) on entry to the normal periodic writer.
For symmetric strain epsilon, G:epsilon = sym(G):epsilon. The independent full
affine API and its fixed-moment rotation response remain unchanged. Cartesian
gradients are unchanged by this conversion. All complete geometry tests then
pass without tolerance changes.

No KFOCK coefficient, reference population, charge clamp, image-removal
correction or empirical voltage offset was introduced.

## Source provenance

The implementation follows the rendered SI Eq. 116 on printed page 61 and its
damping definition on page 62 of `papers/gxtb-supporting-information.pdf`.
PDF SHA-256:
`a148c1ff2cdb90882bcffb54e4e447d0a3cdb6e13845236797805f763ef083d0`.
The inspected image is retained as
`benchmarks/gxtb-periodic-hamiltonian-20261009/si-equation-116.png`, SHA-256
`be0ff6d86e69fbe2c2aaca2f2afb14223a877cb630cea336f88589379eda7696`.
The symmetric-strain integration convention is also present in checked-in
`ref/tblite/src/tblite/xtb/h0.f90:450-452`.

## Numerical acceptance

At fixed neutral densities in a 320 Bohr cubic cell:

| Isolation test | Before: periodic minus finite, Ha | After, Ha |
|---|---:|---:|
| Li2 | -1.3351131215e-3 | -1.3142198441e-10 |
| LiH | -4.5654861495e-4 | -2.3001150939e-7 |

Both pass the unchanged 2e-5 Ha complete-energy gate. The remaining LiH offset
is mainly a decaying finite-image TB2 contribution. The complete Fock errors
at this box size are 2.21e-7 Ha for Li2 and 4.06e-7 Ha for LiH; these are reported
separately from the scalar acceptance threshold.

Four isolated higher-rank tests pass. Their largest observed moment/scale
finite-difference error is 1.36e-15, and the force/affine-strain comparison error
is 2.09e-11. Tests exercise nonzero self images, nonorthogonal geometry,
translation and replication, cache re-entry, the switch region, zero dipole
scale, finite isolation, cutoff refinement and historical-contract separation.

All 24 complete frozen-density graphite geometry stencils pass. The maximum
fixed-P plus orbital-Pulay error is 2.53285e-7 and the maximum independent
metric-transport error is 2.84595e-7. Force rows use Ha/Bohr; strain rows use Ha.
Both existing mixed-spin LiC density regressions and the complete graphite
density/replication test also pass. Three shared CPU density-evaluator tests,
two exchange-kernel sampling tests and the native finite-reference panel pass.
Li2/LiH/methane native-reference energies remain within 1.9e-11 Ha and printed
charges within 2.2e-8 electrons. The plain CPU library check passes.

Initial compile and geometry failures remain in the recorded evidence. They
are superseded by corrected-source tests, with unchanged physical tolerances.
Compilation and these scoped tests do not establish full model accuracy.

## Why the voltage is absurd

The component decomposition at the selected primitive densities closes to
approximately 1.2e-11 V. For the overall graphite-to-LiC6 reaction:

| Contribution | Formal voltage contribution, V |
|---|---:|
| Complete energy difference | -1478.047093 |
| Combined exchange, KFOCK | -1457.195892 |
| Noncentral gamma images within KFOCK | -1262.577250 |
| All terms other than KFOCK, combined | -20.851200 |

The image row is a subset of KFOCK. It is not an additional additive energy
and is never subtracted as a proposed voltage correction. The replay keeps
P, S, shell charges, onsite exchange and bond-order corrections fixed while
splitting the linear gamma-kernel contribution. All direct KFOCK replays and
component sums are checked against the actual production energy.

The shell-diagonal gamma kernel itself is large: the primitive Li p value is
18.5070915 Ha, compared with 0.2492990 Ha for its central contribution. Primitive
C p is 14.6034515 Ha versus 0.2334688 Ha centrally. An independent scalar sum over
integer lattice vectors reproduces the Li same-atom image contribution to
9.34e-12 Ha. Thus the exercised large kernel value is not explained by duplicate
image multiplicity. Full image-resolved density/exchange contractions and their
thermodynamic sampling limit remain separate unresolved validation surfaces.

A cheap shell-kernel diagnostic, without solving the full large supercells,
shows the maximum graphite self-image term decreasing from 14.36998 Ha at
1x1x1 to 1.74858 Ha at 2x2x2 and 0.00033711 Ha at 12x12x12. The corresponding Li
values are 18.25779, 2.14615 and 0.00003687 Ha. Only the kernel was evaluated on
that large ladder. No 12x12x12 phase energy or voltage-error bound is claimed.

## Effect of the repaired electrostatics

At the selected primitive densities, restored DQ/QQ terms contribute
-0.263046820 V to the first interval, -0.001240645 V to the second, and
-0.132143733 V overall with the default 80 Bohr cutoff. Extending that cutoff to
160 Bohr changes the overall contribution by -0.038316 mV at the same density.
This is a fixed-density response and cutoff study, distinct from a relaxed SCF
voltage correction. It is far too small to explain the kilovolt-scale error.

The earlier -32.698464 Ha primitive Li-metal root was not recovered within the
same bounded search after this Hamiltonian change. The selected Li-metal root
is now -15.349571 Ha. Consequently, comparing the complete current primitive
voltage against the previous report mixes Hamiltonian and electronic-branch
changes. That whole difference cannot be assigned to the restored AES ranks.

## New phase calculations

Twelve final-source phase cases completed with numerically qualified energies.
Each phase in a panel shares the same source, executable and declared policy.

| Gamma representation | First interval, V | Second interval, V | Overall, V |
|---|---:|---:|---:|
| Primitive, bounded root search | -6456.889229 | +3500.795043 | -1478.047093 |
| 2x2x1, baseline qualified SCF | -1978.345702 | +651.564929 | -663.390386 |
| 2x2x2, baseline qualified SCF | -974.350214 | +237.721375 | -368.314419 |

These are diagnostic arithmetic values. LiC12 lies above the sampled endpoint
tie line in every panel, so they do not define two equilibrium plateaus.
`admitted_voltage_prediction_V` remains null.

The two even-copy panels share the same baseline solver policy and zero total
spin excess. Adding stacking-direction sampling changes the formal overall
voltage by +295.075967 V. Their electronic minima remain unproven; this change
is not a clean, fully qualified quadrature-error estimate. The primitive panel
uses a different search policy and odd-electron compound spin sectors.

At 2x2x2, the LiC6 Li charge is -1.382224 and the LiC12 Li charge is +0.003440.
Their maximum residual forces are 2.825216 and 0.434004 eV/Angstrom,
respectively. The improved populations under denser sampling strengthen the
case for a severe finite-cell electronic problem, while leaving the physical
bulk functional and structural minima unresolved. Cells remain unrelaxed.

## Reproducibility

Final source manifest:
`f25356e2cf290ab19f456d18417b0451ceb7c00d12f36275be629c1669e8a471`.
Primitive phase executable:
`dca2379eda69c137a0fa18adbc3be99d70f12fddbe777c39ab3754dbb93b8456`.
Both even-copy panels use executable:
`e5ebeaaacfe5434723d2ba8fd96fb56222e8b54f9804d48c34b76a110f452249`.

Exact per-case manifests and logs are the `final-hamiltonian-*.json`, `.stdout`
and `.stderr` files under `benchmarks/gxtb-cpu-phase-repair-20261009/`.
`benchmarks/gxtb-periodic-hamiltonian-20261009/report.py` reproduces
`final-evidence.json`; five reporting tests exercise source, binary, policy,
normalization, malformed values, failed roots and derivative-state mismatch.
`validation-summary.json` records final source agreement and numerical maxima.

No commit, GPU physical validation, installed Python-extension delivery, full
workspace regression or performance acceptance is claimed by this report.

## Remaining repair target

The AES omission is closed for the tested physical CPU implementation.
The dominant open target is periodic KFOCK at physically qualified, sufficiently
sampled densities. The next decisive comparison must retain explicit image
indices through overlap-density products and exchange contractions and compare
against an independently assembled small-cell reference. A kernel-only sum and
an internally consistent energy/Fock pair cannot close that proof. Then compare
stable same-sector electronic roots across three-dimensional supercells and
relax each phase before admitting a voltage. No arbitrary 1/N factor, deleted
self-image term or coefficient fit is justified by the present evidence.

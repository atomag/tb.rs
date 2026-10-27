# CPU four-workstream repair and voltage-impact checkpoint

Date: 2026-10-09. Repository: ctb.rs, the atomli tight-binding backend.
Scope: CPU-f64, real Gamma calculations and explicit supercells.

## Decision

Work has begun on all four reported problems. The opt-in phase workflow now
compares electronic roots and can perform a qualified atomic descent step.
An independent reference test closes the previous finite Li-containing SCF
coverage gap. A new isolated-system limit test identifies a specific difference
between the finite and periodic AES models: two finite multipole channels are
explicitly zero in the periodic path.

There is still no admitted battery-voltage prediction. Recovering lower graphite
and lithium-metal roots makes the primitive diagnostic voltage more negative.
Initial atomic descent changes it by fractions of a volt. These results do not
support the earlier hope that improved root selection alone would repair the
voltage. The bulk Hamiltonian requires further independent validation.

## Status of the four workstreams

| Workstream | Implemented and measured | Remaining gate |
|---|---|---|
| Electronic-root selection | One complete CPU density evaluator; cold, periodic-Pulay, magnetic, warm/cool and bounded geodesic comparisons in all four phase cases; failed attempts retained. | This orchestrator is opt-in. Larger-phase complete coupled stability and matrix-free Hessian search are unfinished. Doubled graphite still fails strict SCF qualification. |
| Li/C populations | Same-density refreshed sources, full-metric population reports and charge-transfer orbital scans. Independent Li2 and LiH native SCF comparisons pass. | LiC6 and LiC12 remain strongly negative at Li. The sampled orbital directions provide local response evidence, without proving all possible charge-transfer directions. |
| Periodic physical model | Neutral finite-to-periodic isolation-limit test and rank-resolved AES diagnosis; actual native periodic reference runs preserve their failures. | Periodic DQ/QQ channels remain zero; a complete physical extension and its energy/Fock/CN/force/stress validation are unfinished. KFOCK bulk accuracy remains open. |
| Geometry and Gamma sampling | Primitive and 2x1x1 phase cohort with explicit spin sectors; selected-state translation checks; guarded atomic backtracking and final-state reprobes. | Only one atomic step was attempted per accepted phase; cells are unrelaxed. There is no converged mesh study or 10-20 mV voltage-convergence result. |

The previously repaired repulsion self-image and anisotropy strain defects
remain separate completed checkpoints. No exchange coefficient, reference
occupation or atomic charge was fitted or clamped in this work.

## CPU implementation

`crates/tb/src/xtb/gxtb/calculation/density.rs` adds
`GxtbCalculation::evaluate_cpu_density`, with explicit energy-only and
energy-plus-physical-Fock requests. The evaluator regenerates atom/shell charges,
spin populations and multipoles from each supplied density, sums the existing
electronic components, current-charge repulsion, native revD4 and atomic
increments, and obtains physical Focks through the normal full-ledger owner.
The exact canonical geometry and overlap are retained. Rich component geometry
is allocated lazily in a boxed cache and invalidated by geometry replacement.
Unsupported dispersion substitutions and auxiliary interactions are rejected.
The returned source state is explicitly distinct from a coherent SCF restart.

The first evaluator test exposed the compact runtime preparation's intentionally
omitted component Hamiltonians. That failed attempt is retained. The repair uses
a separate lazy complete-component preparation, with an active-overlap check;
it does not replace the ordinary SCF preparation.

`crates/tb/tests/gxtb_phase_repair.rs` connects the existing metric-preserving
geodesic helpers to all four phases. A primary convergence success no longer
suppresses the requested root comparison. Warm free energies never enter the
zero-temperature selection. Candidate SCFs include their independent-restart
budget. Previous roots, failed attempts, work and partial-stage records remain
visible. The default solver and its existing certificate semantics are unchanged.

`GxtbPeriodicSampling::translation_error` is now a public read-only permutation
audit. The phase workflow checks each selected spin density and overlap before
using a state as an input-cell-symmetric sampling result.

The geometry experiment uses actual qualified gradients and independently
continued electronic roots. It tries maximum atomic displacements of 0.002,
0.001 and 0.0005 Bohr, accepting only a lower qualified energy. It neither
optimizes the cell nor claims geometric convergence. Population and frontier
reports are regenerated after the accepted step. Earlier work remains in
snapshots even when a new continuation object becomes the selected calculation.

## Measured electronic roots

Energies below are Hartree per original input cell. The lithium reference input
contains two Li atoms; graphite contains four carbon atoms. All successful
selected states pass the declared 1e-8 input-cell translation check.

| Phase | Gamma replication | Qualified baseline | Selected root | After first atomic-step attempt |
|---|---|---:|---:|---:|
| Graphite C4 | 1x1x1 | -251.028073602780 | -272.571086653499 | -272.571086653499 |
| Li bcc / Li2 | 1x1x1 | -15.349571310404 | -32.698463960774 | -32.698463960774 |
| LiC6 | 1x1x1 | -362.219048783685 | -362.219048783685 | -362.224681831021 |
| LiC12 | 1x1x1 | -588.111503280144 | -588.111503280144 | -588.114380897939 |
| Graphite C4 | 2x1x1 | Unqualified | Unqualified | Not evaluated |
| Li bcc / Li2 | 2x1x1 | -42.684115717976 | -61.709084758161 | -61.709084758161 |
| LiC6 | 2x1x1 | -296.664459240977 | -296.676780619958 | -296.679005735125 |
| LiC12 | 2x1x1 | -519.595821757539 | -519.595821757539 | -519.597148463873 |

All eight test processes completed and preserved their records; seven selected
electronic states qualified. Process completion is separate from physical or
electronic admission. Doubled graphite's finite unconverged energy is retained
in its raw record and excluded from the voltage summary.

The primitive Li compounds have nominal spin excess one; all doubled cases
explicitly use zero total spin excess and allow balanced local moments. These
are stated finite-cell sectors. Their differences do not isolate a pure
Brillouin-zone integration error. The broader complete-Hessian work remains
necessary for the larger Li-containing phases; a nonnegative frontier probe
is insufficient for a full local-stability claim.

## Li/C population response

| Phase | Gamma replication | Li Mulliken charge at selected root | Li charge after atomic-step attempt |
|---|---|---:|---:|
| LiC6 | 1x1x1 | -3.617641 | -3.620999 |
| LiC12 | 1x1x1 | -3.815192 | -3.815305 |
| LiC6 | 2x1x1 | -2.960273 | -2.958662 |
| LiC12 | 2x1x1 | -2.560242 | -2.560222 |

The Li charge pathology remains. For a spectrum-preserving occupied/empty
rotation of +0.2 radians in primitive LiC6, the mean Li charge becomes less
negative by 0.047199 electron, while the complete energy rises by 0.315593 Ha.
The KFOCK component rises by 0.404200 Ha, partly offset by other terms.
This identifies a substantial exchange contribution along the measured path.
It does not prove a wrong KFOCK coefficient or a globally optimal charge state.
Primitive LiC12 also has a sampled uphill transfer direction: +0.008216 electron
at Li and +0.320550 Ha total, with +0.068892 Ha from exchange.

## Independent finite Li references

The existing native ARM64 g-xTB executable was run directly on Li2, LiH and
methane. Its identity is separate from the older x64 oracle:

`ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb`

SHA-256: `874673d108e5d30c0989e972b3e3596ba2624395a159c8c6ee4d6248aa7979bf`.

Inputs, stdout, stderr, charge files and binary hashes are retained under
`benchmarks/gxtb-cpu-phase-repair-20261009/native-reference/`.
The reusable native fixture is
`crates/tb/tests/fixtures/gxtb/cpu_phase_repair/native_finite_reference.json`.
The native command used zero electronic temperature and accuracy 0.01; its
printed SCF thresholds were 1e-8 Ha and 2e-7 density. Rust used the existing
stricter 1e-11 Ha and 1e-12 density controls.

| Finite control | Native energy, Ha | Absolute Rust/native energy difference, Ha | Maximum printed-charge difference, electrons |
|---|---:|---:|---:|
| Li2, 2.75 Angstrom | -14.984739288379 | 1.89e-11 | 1.45e-15 |
| LiH, 1.60 Angstrom | -8.0692014043233 | 1.48e-11 | 2.19e-8 |
| Methane | -40.494472048354 | 8.54e-12 | 5.94e-9 |

LiH gives Li charge +0.392174358 in Rust, consistent with the native result.
These tests materially narrow the search away from a universal Li population
sign or parameter-transcription error. They cover these finite systems only.

The same native executable was also tried on the actual periodic inputs.
Graphite aborted; LiC12 failed SCF convergence. Successful Li and LiC6 runs
therefore do not provide a complete independent four-phase voltage reference.
Partial printed energies from failed native runs are excluded.

## A specific periodic-model gap: missing AES ranks

A neutral molecule with its density fixed was evaluated in cubic cells of
80, 160 and 320 Bohr, with the finite calculation as the independent limit.
Overlaps agreed to roundoff and the KFOCK discrepancy decayed below the stated
1e-8 Ha isolation gate. The total energy retained a finite AES offset.

| Controlled system, L=320 Bohr | Total periodic-minus-finite energy, Ha | DQ contribution to difference, Ha | QQ contribution to difference, Ha |
|---|---:|---:|---:|
| Li2 | -0.001335113122 | -0.001650799918 | +0.000315686928 |
| LiH | -0.000456548615 | -0.000364612474 | -0.000091706130 |

The small remaining LiH difference includes a decaying finite-image TB2 term.
The surviving offsets are localized to dipole-quadrupole (DQ) and
quadrupole-quadrupole (QQ) terms. In
`crates/tb/src/xtb/gxtb/multipole/electrostatics.rs`,
`periodic_ewald_energy_terms` explicitly sets both to zero. The finite path
retains all five multipole ranks. Existing tests deliberately preserve that
released periodic convention.

This is a demonstrated difference between model definitions. It is not
sufficient evidence to label an arbitrary coefficient a coding error. A
physical periodic completion must derive energy, Fock, charge/CN response,
forces and strain from the same lattice operator while preserving the named
released-reference contract. A scalar-only correction is unacceptable.

The new opt-in isolation test still exits 101: its complete-energy tolerance
is 2e-5 Ha and the offsets above exceed it. It remains an explicit failing
model gate. No DQ/QQ terms were silently enabled. Their effect on bulk voltage
has not yet been measured, and these small-system offsets do not establish
an explanation for the kilovolt-scale battery error.

## Voltage effects

For energies per input cell, the formal interval arithmetic is

    V1 = 27.211386245981 * (3 E_C4 - E_LiC12 + E_Li2/2)
    V2 = 27.211386245981 * (-2 E_LiC6 + E_LiC12 + E_Li2/2)
    Voverall = (V1 + V2)/2.

Every value below is a diagnostic energy difference. None is an admitted
battery prediction or an equilibrium plateau. LiC12 is above the sampled
endpoint tie line, so the two-plateau interpretation is unsupported.

| Primitive Gamma workflow stage | C6 to LiC12, V | LiC12 to LiC6, V | Overall, V |
|---|---:|---:|---:|
| Qualified baseline | -4697.977894 | +3500.794056 | -598.591919 |
| After root comparison | -6692.667350 | +3264.750347 | -1713.958502 |
| After initial atomic-step attempts | -6692.589046 | +3264.978609 | -1713.805219 |

Root-selection effects are -1994.689457 V, -236.043709 V and -1115.366583 V,
respectively. Only graphite and lithium-metal energies change in that primitive
root comparison. The initial geometry effects are +78.304 mV, +228.262 mV and
+153.283 mV. These geometry changes come from one small accepted step for each
Li compound; they are not the full relaxation correction.

The doubled cohort has no complete voltage because graphite remains
unqualified. It cannot supply a mesh-convergence claim. Source snapshots,
executables, solver policies, failed roots and normalization are kept separate.
`admitted_voltage_prediction_V` remains null throughout.

## Validation and reproducibility

The plain CPU library check passes. Three new complete-density tests pass;
ten phase/helper controls pass; one finite-reference test covers the three
native molecules; nine independent Python voltage-policy tests pass. The final
source also passes both existing mixed-spin LiC density regressions and the
complete graphite fixed-density representation regression. The isolated-system
model test fails explicitly as recorded above. No whole-workspace, GPU,
installed Python-extension or performance acceptance is claimed.

Eight-case source manifest SHA-256:
`782d1a6aaa487c75e2dca9d124405e632a9c3d901529d5c6aa0aa9de0065878d`.

Native phase-test executable SHA-256:
`c224f4a6037492257e16b07f57b192e46b98d881778e492833d2e727862cd65c`.

The command and per-file identities are retained in each `cohort-*.json` file.
`cohort-execution.json` records all eight process outcomes. `summarize.py`
produces `voltage-effects.json` with exact energies, arithmetic, delta-voltage
contributions and the source/input hashes. `test_summarize.py` checks energy
normalization, voltage sensitivity, missing roots, incomplete runs, spin/control
cohort isolation, translation failures and tie-line interpretation.

Reproduce one case through the Python runner:

    python3 benchmarks/gxtb-cpu-phase-repair-20261009/run_case.py --test gxtb_phase_repair --filter phase_repair --ignored --label repeat-lic6 --env GXTB_REPAIR_PHASE=lic6 --env GXTB_REPAIR_MESH=1,1,1 --env GXTB_REPAIR_RELAX=1

Summarize the preserved cohort:

    python3 benchmarks/gxtb-cpu-phase-repair-20261009/summarize.py

## Next exit criteria

Complete the periodic AES model contract and its missing-rank response gates;
independently validate bulk KFOCK and Li/C charge transfer; complete scalable
coupled electronic stability and reliable continuation; then relax all four
lattices/structures and converge phase-energy differences with Gamma
supercells. Adding iterations or fitting a voltage offset cannot close these
gates. The numerical failure record must remain visible until each criterion
is met.

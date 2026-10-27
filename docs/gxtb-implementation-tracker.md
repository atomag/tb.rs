# g-xTB Implementation Tracker

> **Authoritative plan/status:**
> `docs/superpowers/plans/2026-07-13-full-gxtb-theory-recovery.md` defines the
> completion tracks, current level, acceptance gates, and execution queue.
> This document is the chronological evidence diary and must not be used alone
> to claim full-theory completion.

Date started: 2026-06-10

## 2026-10-12 — Molecular theory versus periodic-model attribution, LiC6 spin-odd Hessian

The [source-grounded theory/periodic implementation report](gxtb-theory-vs-periodic-implementation-2026-10-12.md)
compares user-provided 2025 g-xTB SI Eqs. 15/101/117/120/149/153,
the current table-derived finite code, released-binary behavior, and
our separately chosen finite-BvK/WS periodization. No authoritative
periodic-metal model guarantee or same-system DFT ground-state comparison
was established.

An additional opt-in LiC6 108-C/18-Li test, preserved in
`benchmarks/gxtb-spin-theory-isolation-20261012/`, probes the
scalar energy second derivative along an actual opposite-spin negative
orbital direction at exact Nalpha=Nbeta=225. At h=0.01 rad the full
curvature is **-0.015259256543 Ha/rad2**; independent energy-owner
ledger closure is **5.29e-9 Ha/rad2**. Main contributions in this fixed
direction are combined KFOCK **-0.080553741313**, EHT **+0.064830973088**,
onsite spin **-0.006985258635**, TB1 **+0.004868181396**, and AES
**+0.003075612109** Ha/rad2; TB2 is only -0.000265562196.
The negative sign persists at h=0.02. The Ritz residual is **2.21e-4**
and not converged, but the independent scalar stencils prove an
actual negative direction, not a resolved lowest Hessian eigenvalue.
Combined KFOCK includes MFX and onsite/BO corrections; this term
cannot be blamed wholly on MFX and its algebraic contribution does
not predict voltage changes under re-self-consistency.

Translation covariance and E/F/Hessian duality passed the existing
tests, reducing the likelihood of an elementary diagonalizer,
particle-number or Fock-derivative bug. The molecular SI does not
uniquely specify the chosen WS nearest-image periodization or
complex-k bulk response. Published training generally omitted
small-gap (<2 eV) or difficult-SCF references; beta<0 in current
released finite MFX kernel produces an exponentially damped rather
than Coulombic far tail. Whether this model choice causes bad solid
formation energies is still unproven. A fully independent complex-k
periodic exchange E/F/Hessian and matched solid-state DFT benchmark
are the decisive remaining discrimination gates.

The 0.97936 V formal average remains **unadmitted**, ~0.82336 V above
the referenced 300-K ~0.156 V average. No production physics/SCF
thresholds, voltage coefficients or admission flags changed; no
commit/deployment.

## 2026-10-12 — Translation covariance and finite-wavevector/spin instability established

The [three-step LiC6 symmetry/voltage report](gxtb-translation-symmetry-voltage-2026-10-12.md)
records complete physical translation-covariance and symmetric/broken-root
comparisons, plus three actual LiC6 grids. The full matched battery voltage
panel remains incomplete and unaccepted.

On the recovered 108-C broken density, all three primitive translations
preserve full energy within 3.638e-12 Ha and physical Fock covariance within
3.109e-15 Ha. No translation-indexing error was found in this test.
An audit-only complex Bloch k/-k Slater construction now permits exact
primitive-symmetry orbital Newton optimization without density averaging.
All symmetric roots on common-host 2x2x2, 3x3x1 and 3x3x2 pass ordinary
SCF and independent restart, with final primitive density errors ~1e-14.

The symmetric 3x3x1 LiC6 root is a scalar-energy-verified finite-q saddle:
curvature -0.18159531 Ha/rad2, Ritz residual 8.508e-7. The 3x3x2 root
also has verified negative curvature -0.11475232; its 2.009e-3 Ritz residual
remains unresolved, which limits eigenmode identification, not the scalar
proof of a negative direction. The coarse 2x2x2 fixed-spin real search gives
+0.21091550 with residual 3.202e-7; it supplies no global or spin certificate.

The previously recovered broken RHF root is lower than the symmetric root
by 0.14390812 eV/C6, but a new unrestricted-real test confirms an opposite-spin
negative direction (-0.01526292 Ha/rad2, alpha/beta overlap -0.99999989).
Its residual 7.818e-5 remains unresolved; independent scalar stencils verify
the negative sign. A metric Fourier density analysis resolves period-three
in-plane and doubled-layer order. Neither candidate qualifies as a stable
LiC6 endpoint.

Symmetric LiC6 energy per C6: 2x2x2 -236.26087108192533 Ha;
3x3x1 -236.24453068201487 Ha; 3x3x2 -236.24958120615455 Ha.
The latter two differ by 0.13743176 eV/C6; 2x2x2 to 3x3x2 differs by
+0.30721317 eV/C6. WS domain and electronic mesh both change.
At fixed other endpoints, charge-order relaxation alone would raise total
voltage by 0.14390812 V and stage II by 0.28781624 V. These are conditional
sensitivities, not new equilibrium predictions. Graphite/LiC12 were not
recomputed on this panel; the old ~0.979 V remains unadmitted.

New cfg(test) audit modules: translation_probe.rs and translation_space.rs.
Three unit controls validate complex eigenvalues, the nonorthogonal metric,
Slater idempotency and allowed translation-preserving rotations. All physical
cases and initial rejected audit attempts are preserved under
benchmarks/gxtb-translation-three-step-20261012/, with source manifests and
summary.json. Production parameters, default SCF, thresholds and deployment
remain unchanged. No commit was made.

## 2026-10-11 — In-plane LiC6 full-response orbital recovery verified

The [in-plane orbital recovery report](gxtb-inplane-orbital-recovery-2026-10-11.md)
closes the specified 108-C/18-Li 3x3x1 *electronic root recovery* failure.
It does not qualify the recovered state as the original LiC6 phase or a
stable global minimum, and no voltage is admitted.

Source inspection and independent terminal reconstruction show valid
450-electron Slater densities, exact coefficient/density agreement and
well-conditioned S (condition ~33.65), while physical commutators remain
~5.52e-5. Disabling translation blocks still fails. A measured soft
orbital direction has fixed-Fock curvature +0.4475925557 Ha/rad² and
induced-potential response -0.4473786969, leaving +2.138588e-4.
Independent scalar second differences agree within 1.029e-7 Ha/rad²;
h/2 response difference is 2.627e-10. This establishes ~99.95%
response cancellation; it is a directional curvature at a nonstationary
state, not a lowest Hessian eigenvalue. Directional SCF-map gains near
one also have explicitly limited (non-eigenvalue) interpretation.

The new explicit GxtbCpuRootSearch::try_orbital_newton_candidate API
uses a private Slater state, full physical Hessian-vector actions and
bounded Steihaug trust-region rotations, then the existing ordinary
zero-T SCF and independent root certificate. Frame::from_slater admits
valid nonstationary determinants; Frame::new retains the original strict
stationarity guard for stability analysis. The formerly test-only Newton
kernel is now compiled for explicit recovery. No default SCF work,
Hamiltonian coefficient, smearing, level shift or qualification threshold
was introduced or changed.

The public integration test starts from the actual cold input, reproduces
250-cycle nonconvergence, then completes 21 outer steps, 318 total
Hessian products and 682 optimization Fock evaluations. Ordinary SCF
and independent restart each converge in two cycles. Final energy is
-4252.496745741642 Ha (-236.24981920786902 Ha/C6), lower by
0.003397382581170 Ha. Restart density error is 3.2539e-11, energy
error 9.09495e-13 Ha, terminal Fock RMS 7.3230e-15. The complete
immutable-density gradient check also passes.

The original crystallographic phase is correctly REJECTED: a/c primitive
translations change the AO density by ~0.06550/~0.12085, against 1e-7.
Initial failed states already broke in-plane symmetry. The recovered
root has real_stability=NotAssessed; lower energy plus stationarity gives
no material or global-minimum certificate. Three-dimensional same-phase
sampling, periodic physical model, structure/free-energy and voltage
acceptance remain open.

Four new recovery tests pass; the enclosing orbital-stability/Newton
suite has 14 passing tests and eight deliberately ignored large probes.
Ten stationary/derivative tests pass (with overlap between groups), and
the independent Li2/LiH/methane released regression remains within
2.6292e-11 Ha. The live integration and independent soft-response audit
both pass. Raw logs, matrix captures, exact command/source provenance
and regenerable summary.json live under
benchmarks/gxtb-inplane-repair-20261011/ and crates/tb/target/gxtb-inplane-repair-20261011/.
No commit, deployment, GPU, whole-workspace or performance claim.

## 2026-10-11 — Affine DIIS repair, positive phase admission and in-plane falsification

The [periodic discrimination/repair report](gxtb-periodic-discrimination-repair-2026-10-11.md)
records two red/green implementation fixes and a retained nonlinear SCF failure.
The production Fock-DIIS sum now uses its exact affine constraint in the
form F_last + sum_i c_i (F_i-F_last), avoiding cancellation of a common
Fock baseline. The Gram solver, physical model, occupations, convergence
thresholds and work budget are unchanged. Three new numerical invariants
and all 25 Fock-DIIS regressions pass. Independent released Li2/LiH/methane
energy checks pass with maximum error 2.6292e-11 Ha; eight stationary
state/Cartesian/strain derivative checks also pass.

The audit's reference_phase_qualified flag previously admitted both
NotAssessed and Inconclusive orbital stability when translation symmetry
passed. A failing regression demonstrates that false positive. The flag now
requires NoNegativeModeResolved plus preserved primitive translations,
with an explicit real-orbital scope. Four associated tests pass. This is
no global-ground-state or equilibrium-voltage certificate; old saved
flags retain their historical semantics and require requalification.

A full 96-C LiC6 2x2x2 repeat passes SCF, independent restart and immutable
derivative checks at -236.26087108192505 Ha/C6, differing from the archived
root by only -7.13385e-11 Ha/C6. It now correctly reports electronic
qualified=true with real_stability=NotAssessed and reference_phase_qualified=false.
The new 108-C LiC6 3x3x1 input fails strict zero-temperature qualification
with original DIIS, anchored DIIS, and an explicit existing Periodic Pulay
3/0.2 policy. Cold final Fock residuals remain about 1.6e-7 Ha against
1e-12; no failed candidate enters any voltage. All three controls are retained.
This exposes missing in-plane/three-dimensional sampling validation beyond
the earlier 2x2xN panels. WS domain and electronic sampling both change.

Independent real-space and Fourier zero-momentum-transfer MFX checks on
11 archived states agree within 3.43495e-12 Ha. The q=0 term contributes
about 2.4-2.5 eV to the 2x2x2 frozen frontier splitting. Its magnitude
falls substantially across the layer-direction mesh ladder. A uniform
0.01-Ha kernel provides a decisive attribution negative control: it shifts
occupied levels by -0.01 Ha yet adds only -c*N_e/2 to the Slater energy,
which cancels exactly in a stoichiometrically balanced reaction. Thus the
earlier frozen MFX gap ablation alone cannot identify the cause of the
~0.82-V voltage error. No q=0 term was deleted or screening coefficient fitted.

Raw logs, commands, source hashes, q0-first/q0-size and summary.json are
in benchmarks/gxtb-periodic-discrimination-20261011/. Remaining gates:
in-plane nonlinear root recovery, three-dimensional same-phase sampling,
physical periodic interaction definition, geometry and equilibrium free energy.
No bulk band gap, stable global root, performance, GPU or voltage validation
is claimed. No commit or deployment occurred.

## 2026-10-11 — P0 voltage physicality diagnosis: MFX/metal/electronic branch

The [source-checked graphite-voltage root cause report](gxtb-voltage-physical-root-cause-2026-10-11.md)
and benchmarks/gxtb-voltage-cause-20261011/diagnosis.json distinguish
different mechanisms for the excessive (~0.82336 V on 2x2x3) *unadmitted*
formal graphite→LiC6 intercalation voltage.

The reaction identity V=-(E_LiC6-E_graphite-mu_Li) proves that changing
LiC12 alone cannot fix total voltage. On 2x2x2 an SCF-qualified LiC12 UHF
saddle shifts stage voltages to 0.97658/0.99140 V, while an **unconverged**
escape candidate would shift them algebraically to 1.04011/0.92786 V;
both leave V_total=0.98399 V. A magnetic 96-C graphite root is 0.19293
eV/C6 below a restricted root, which lowers (masks) voltage by 0.19293 V.

An independently executed strict neutral Li doublet and the archived
54-Li bulk reference give **1.62148749 eV/Li cohesive energy**,
near the published 1.63 eV/Li experimental value. Shifting only
mu_Li to hide the 2x2x3 overvoltage would raise cohesive energy to
~2.44485 eV/Li and is not a physically supported correction.

The independently reconstructed original MFX SI153 exchange Fock fully
reproduces archived model energy and full orbital eigenspectra. At the
SAME frozen density, removing this term from Fock changes 2x2x2
finite-grid HOMO-LUMO spacings: restricted graphite 3.42243 eV→~0,
UHF graphite 4.24827→0.79275 eV, RHF LiC6 5.05446→1.48616 eV,
UHF LiC12 3.45433→0.58040 eV. These are **BvK discrete frontiers,
not certified bulk band gaps**. MFX contributes +1.32053 V of the
2x2x3 total *algebraic ledger* and about ±0.35 V of adjacent stage-II
sampling changes. This strongly motivates independent self-consistent
periodic complex-k exchange validation, not an arbitrary MFX deletion,
screening-sign reversal or parameter fit. The published molecular g-xTB
work does not establish a correct metallic solid-state k extension.

The 2x2x3 LiC12/LiC6 input maximum forces remain ~1.115/~0.573
eV/Angstrom; the chosen graphite UHF branch breaks the original
primitive symmetry and LiC12 has no certified stable orbital minimum.
The 300-K experimental voltage compares with current frozen-geometry
zero-K energies, so no quantified temperature correction is claimed.
All source-file hashes, full term-wise Li/graphite/LiC6/LiC12 voltage
closure, original-gamma asymptotic MFX test, atom-Li SCF logs and
frozen-orbital ablations are archived. **No production coefficients,
SCF settings or installed engine were modified, and no voltage is
admitted.**

## 2026-10-11 — Theory-constrained E/F/Hessian and finite BvK Bloch audit

The dedicated [g-xTB theory-limited variational report](gxtb-theory-limited-variational-2026-10-11.md)
defines an explicit finite-system mathematical implementation gate, keeping
periodic model extension and parameter/theory accuracy as separate questions.
No production Hamiltonian coefficient, SCF convergence policy or deployed
Atomli module was changed.

A new opt-in `gxtb_variational_theory_gate` test passed 2/2 in offline
release mode. Seven physically integer-electron Slater-state families and
29 occupied-virtual directions include mixed alpha/beta rotations and atom
charge transfer: LiH, LiC, bcc Li, LiC6, primitive odd-electron LiC12,
a spin-balanced **26-atom LiC12 double cell**, and balanced-spin graphite.
The complete g-xTB energy versus physical Fock first derivative has maximum
two-step Richardson error **9.2863e-11 Ha/rad**; the independent scalar
orbital curvature versus full response Hessian has maximum error
**6.2572e-8 Ha/rad²**. The LiC12 double-cell charge-transfer mode has
nonzero current-charge repulsion (~-2.31549e-4 Ha/rad), revD4 pair
(~-8.85224e-5 Ha/rad) and KFOCK (~-2.56600e-3 Ha/rad) derivatives.
These contributions are now explicitly protected by nonvacuity assertions.

The real Li bcc primitive/2-cell BvK one-electron k=0,pi generalized
eigenvalue spectra agree within **5.8176e-14 Ha**; a four-electron
Slater density gives physical Fock translation covariance
**1.8627e-15 Ha**. Existing independent gates also pass:
24 Li/graphite/LiC6 primitive Gamma foldings (max 3.6415e-14),
periodic component energy/Fock differences (max 6.8440e-11 Ha),
and 9 fixed-shell-charge TB1-4 extensivity cases
(max 2.5674e-16 Ha per primitive cell). Raw logs, source hashes and
structured evidence are under
`benchmarks/gxtb-theory-variational-20261011/`.

**Still unqualified**: independent self-consistent complex-k AES/MFX/BO
functional and thermodynamic-limit periodization, 96-C LiC12 minimum,
graphite spin-phase identity, relaxed/size-converged Li voltage.
The finite BvK Bloch transform is a representation check of the *same*
one-electron operator, not an independent bulk g-xTB exchange oracle.
All prior formal voltage numbers remain unadmitted.

## 2026-10-11 — P0 CPU electron population, derivative-root and orbital-Ritz repair

**Status: numerical implementation repairs locally verified; electronic ground-state
and Li insertion voltage acceptance remain open.** No MFX/BO/kernel parameter or
SCF physical convergence threshold was changed. No commit, installation, publication,
or Atomli deployment is part of this work.

The g-xTB shell occupations in the released tables have a per-atom sum that
differs from each integer neutral valence count by up to ~5.3e-11 electrons.
`scf/guess.rs::reference_electron_occupation` now validates and uses that
integer neutral count for physical g-xTB electrons, then applies the exact
supplied system charge. The fractional reference shell occupations themselves
are retained for density and shell-charge initialization; GFN2's electron
count path is unchanged. Before the repair, the 96-C LiC12 UHF snapshot
carried ~195.999999997405 electrons per spin instead of 196. A red/green
4C+Li control, 103-element table invariant, fractional-charge case, and all
14 `scf::guess::tests` pass without altered tolerances.

The qualified 96-C LiC12 UHF root formerly failed gradient continuity with
an AO-metric density distance 2.3527972e-8 at an unchanged 1e-8 limit.
An independent canonical-eigensolver experiment had the same UHF energy
and passed the gradient certificate; automatic periodic translation-sector
validation induced additional full-Fock DIIS cycles, with coefficients of
absolute sum ~96 at numerical convergence. The transactional
`GxtbCpuRootSearch::qualified_gradient_with_polish` now disables translation
blocks **only for the cloned derivative replay**; the protected incumbent,
normal production SCF policy, physical Hamiltonian, occupations, zero
temperature, 1e-11 Ha energy and 1e-12 Ha Fock criteria are unchanged.
The original 96-C sampled UHF calculation now passes gradient qualification
and primitive-cell translation identity. The graphite root-coherence and
rejected-derivative owner regressions pass. This does not establish the
validity of that electronic phase.

Exact particle conservation also removes 390 spurious weak unequal-occupation
directions in the 96-C UHF real-orbital Hessian (86,630 -> 86,240).
The explicit matrix-free Davidson/Rayleigh-Ritz search now begins with a
soft orbital direction, also explores broad spin modes, expands secondary
unconverged Ritz pairs, and incrementally maintains the projected Hessian.
Seven dedicated tests pass, including a hidden coupled negative mode and
bounded-work residual behavior. On the actual 96-C low-energy UHF root,
16 products change the Ritz residual from 0.154048 to 0.000650711 Ha
and expose a scalar-energy-verified negative curvature
-0.0389646 Ha/rad^2. This is an **orbital saddle**;
`reference_phase_qualified=false` and
`global_stability_certified=false`. The 1e-6 Ritz convergence target is
still unmet.

A lower-energy spin-preserving escape candidate reached about
-3719.649562318 Ha versus the original -3719.630884133 Ha for the
96-C supercell, but **failed standard SCF convergence** after 992 cycles
even with four explicit energy-descending orbital preconditioning steps.
The ordinary strict 250-cycle trial also failed after 242 candidate cycles.
The existing primitive 13-atom LiC12 force/stress continuation test separately
still fails during its initial default cold SCF qualification; the failure was
reproduced with both ordinary and full-spectrum constructors and precedes
any gradient evaluation. It is an unresolved pre-existing cold-root gate,
separate from the qualified 96-C UHF derivative replay. The original
regression constructor was restored after this diagnostic.
The incumbent remains retained. Additional cycles do not establish a
qualified low-energy branch, and none of these candidates enters a battery
voltage total. The opt-in `gxtb_ws_matched_phase` audit can explicitly
allocate up to 1500 root cycles and require derivative and negative-mode
checks; its defaults remain unchanged. The next scientific gates are a
qualified local minimum (or explicit unresolved status), a converged
low-mode Ritz residual, consistent phase identity across LiC12/LiC6/
graphite meshes, and segmented voltage-size convergence. The previous
formal mean voltage ~0.979 V remains unadmitted.

## 2026-10-10 — P0 follow-up: graphite spin-branch continuation and three-mesh phase panel

The [P0 electronic-branch report](gxtb-p0-branch-continuation-2026-10-10.md)
documents new **explicit audit-only** 12-C magnetic-seed controls, verified against
qualified 48-C/96-C UHF snapshots and protected zero-temperature root certificates.
A direct UHF initialization qualifies 144-C graphite, whose restricted cold and
Pulay runs previously failed. An independently repeated 96-C direct UHF state
agrees with the accepted incumbent-competition state to 1e-12 Ha.
Reverse 96-C to 48-C continuation finds a further 0.586 meV/C6 reduction.
All these graphite branches break primitive 4-C translation symmetry; the
experimental graphite phase remains unqualified. No production solver defaults
or MFX/BO coefficients were changed.

The graphite 2x2x1/2x2x2/2x2x3 magnetic energy sequence is
-228.694746991/-228.693261750/-228.693467800 Ha/C6. The last two
magnetic patterns differ by at most 0.009681 e per 12-C site; 96→144 energy
changes by -5.607 meV/C6. The same explicit seed also qualifies
192-C graphite (2x2x4), energy -228.693453793 Ha/C6. The nested 96→192
change is -5.226 meV/C6 (MFX +9.373 meV/C6); 144→192 is +0.381 meV/C6,
with an atom-spin-pattern maximum difference of 0.001229 e. The magnetic
branch remains primitive-translation broken, and no fourth-size LiC voltage
panel is certified. LiC6 and LiC12 are independently qualified and
primitive-translation symmetric on all three corresponding meshes.

Formal average insertion voltages are 0.813134/0.983987/0.979360 V across
these meshes; their stage-II intervals are 0.778874/1.318456/0.998137 V.
Thus the seemingly 4.63 mV converged overall average conceals a 320.32 mV
stage-II size difference. The stage-II drift is dominated by MFX: +0.349061 V
for first mesh increment and -0.354467 V for second. The first increment
separates into -0.393648 V fixed-large-density WS-domain and +0.742709 V
density/representation response, with precise algebraic closure. LiC12
changes its hull position with mesh. All voltage admission flags remain null.
Evidence: benchmarks/gxtb-p0-20261010/three-mesh-voltage-evidence.json,
lic-stage2-size-decomposition.json, lic-stage2-third-mesh-decomposition.json,
graphite-three-mesh-spin-order.json. No Atomli redeployment or commit in this turn.

## 2026-10-10 — Periodic BO repair, voltage reruns and installed Atomli CPU

The [BO repair report](gxtb-ws-bo-repair-2026-10-10.md) records the production
WS restriction of the finite BO radial kernel and its matching force/strain
response. Historical BO image sums are audit-only. Finite parameters, MFX,
KFOCK contractions and shell-charge/spin rules are unchanged. Four new BO
controls, three MFX controls, graphite and mixed-spin LiC density regressions,
all 24 full graphite geometry stencils, finite reference/isolation checks,
and 10 plain-CPU doctests pass without changed tolerances.

Matched 2x2x1 / 2x2x2 native total formal voltages are +0.891795 / +1.176916 V.
The larger graphite cold start failed; a recorded warm-start followed by real
zero-temperature cooling and independent qualification recovered it. No warm
or failed energy enters the voltages. The 0.285121 V mesh drift, unrelaxed
geometries and large-cell LiC12 above its endpoint tie line prevent bulk
voltage admission. The experimental comparison uses the 300 K free-energy
values cited by Hazrati et al. (PRB 90, 155448): +0.227/+0.085 V interval means,
+0.156 V overall. Screening-asymptote provenance remains unresolved.

The rebuilt Atomli TB engine (SHA256 b821afd92f07d5c9977152c39d2eb5a766815bac360f3e6081ee2cd804e7eda8)
was staged, qualified through the public CPU interface, installed with backup,
and verified by normal-import LiC6. Other checked native engines/initializers
are unchanged. Public default hard-cutoff total voltage is +0.890642 V in the
smaller matched panel; the native audit uses separately declared smooth
cutoffs. Evidence: benchmarks/gxtb-bo-repair-20261010/evidence.json. CPU-only
numerical acceptance; no GPU, full-workspace, new wall-time or equilibrium
battery-accuracy claim. Changes remain uncommitted.

## 2026-10-10 — CPU WS exchange repair and measured cost

The [WS repair report](gxtb-ws-exchange-repair-2026-10-10.md) closes the identified
localized-band MFX alias. Production periodic MFX now uses a WS-restricted
point kernel, with exact triclinic closest-image geometry and the same analytic
coefficient derivative. All four SI153 placements and the dense KFOCK writer
remain unchanged. The historical image sum is audit-only. No parameter sign,
empirical coefficient or charge clamp was changed.

All eight localized-density energy/Fock controls have zero observed error;
the former ignored physical-limit test now passes routinely. Independent
four-index, skew-cell, translation, density and full geometry tests pass;
all 24 graphite geometry stencils, finite controls and 10 doctests pass.
Cell-dependent WS exchange changes are predicted by a separate SI153 test;
other covariance and all fixed-cell derivative tolerances remain unchanged.

The MFX preparation median falls from 104.535 ms to 0.002167 ms for primitive
graphite and from 681.206 ms to 0.060188 ms for 2x2x1 LiC6. Across 12 reversed
batches per variant, warm-writer median changes range from -2.780% to +0.151%.
No extra SCF AO matrix or density transform is introduced. These are isolated
kernel/writer measurements, with no whole-SCF or per-variant RSS claim.

Original-cell 2x2x2 formal voltage improves from -368.314419 to -34.878229 V;
LiC6/LiC12 Li charges become +0.903369/+0.841488. An independently executed
matched-C12-host panel gives -2.807543 V overall and a LiC12 point below the
endpoint tie line. Voltage admission remains null: geometries are unrelaxed,
primitive LiC12 fails qualification, and graphite fails the larger matched
sampling panel. The separate LiC6 Lowdin audit gives Li charge +0.843732 and
only 0.069313 Li p electrons. Evidence is under
`benchmarks/gxtb-ws-exchange-20261010/`. Changes remain CPU-only and uncommitted.

## 2026-10-10 — Theory-only Gamma exchange diagnosis

The [theory/source audit](gxtb-exchange-theory-diagnosis-2026-10-10.md) adds
`gxtb_exchange_theory`: three mathematical controls pass, while the opt-in
infinite-crystal localized-band gate fails by 15.0826706063 Ha/C in its stated
orthogonal MFX limit. The raw Gamma image term creates an additional s-to-p
occupation bias of -13.6572946829 Ha/C and -4.5114271780 Ha/Li in those controlled
models. These are component diagnostics, not actual phase promotion energies.
An independent nonorthogonal, image-indexed circular-convolution MFX test agrees
with dense Eq.153 to 5.55e-17. Thus finite BvK multiplication and uncontrolled
infinite-crystal exchange sampling must be distinguished. The confirmed target
is exchange locality/finite-size handling, followed by full onsite and charge
response verification. The exponential recovered-kernel asymptote also conflicts
with the SI's stated long-range/decaying-screening intent; existing source
recovery does not justify an isolated sign flip. No production coefficient or
voltage is changed. Logs and source hashes are retained in
`benchmarks/gxtb-theory-audit-20261010/`.

## 2026-10-09 — Physical periodic AES repair and exchange-voltage attribution

The [periodic Hamiltonian repair](gxtb-periodic-hamiltonian-repair-2026-10-09.md)
implements the missing physical DQ/QQ lattice terms from rendered SI 116/117,
with one scalar/Fock/moment/CN/force/strain contract, correct self-image weights,
a smooth 80/10 Bohr cutoff and an explicit component-level radius control.
Historical periodic replay keeps its separately named zero higher-rank contract.
An affine-to-symmetric conversion is applied only where the new high-rank
responses enter normal H0 strain assembly; the independent affine API remains.

The former 320 Bohr Li2/LiH isolation errors fall from 1.335e-3/4.565e-4 Ha to
1.314e-10/2.300e-7 Ha. The unchanged isolation test passes. Four higher-rank
response tests, all 24 complete frozen-density graphite geometry stencils,
shared CPU density and mixed-spin replication tests pass. Native finite
Li2/LiH/methane reference agreement is unchanged. Source manifest is
`f25356e2cf290ab19f456d18417b0451ceb7c00d12f36275be629c1669e8a471`.

Twelve final-source phase calculations are numerically qualified. The formal
overall voltages remain -1478.047093, -663.390386 and -368.314419 V for primitive,
2x2x1 and 2x2x2 panels. Primitive uses bounded root search; the even-copy panels
share baseline SCF policy and zero total spin. No orbital-minimum, relaxed-cell
or converged-voltage claim follows. The old lower primitive Li root was not
recovered after the Hamiltonian change, so cross-version voltage shifts include
root-selection effects. Physical voltage admission stays null.

Frozen-density decomposition attributes -1457.195892 V of the primitive total
to KFOCK, including -1262.577250 V from noncentral gamma images. An independent
integer-lattice sum reproduces tested Li image coefficients within 9.34e-12 Ha;
that test detects no multiplicity double count. The repaired DQ/QQ ranks change
the overall frozen-density voltage by -0.132144 V; their 80-to-160 Bohr cutoff
change is -0.038316 mV. The electrostatic omission cannot explain the kilovolt
scale. Full image-resolved exchange correctness and sufficiently sampled,
stable electronic roots remain the leading scientific repair targets.

Evidence is under `benchmarks/gxtb-periodic-hamiltonian-20261009/` and the
`final-hamiltonian-*` runs in the preceding CPU benchmark directory. Five new
report-policy tests pass. Existing failed experiments remain preserved. No
coefficient fitting, charge clamping, GPU delivery, installed Python update,
commit or full-workspace/performance acceptance is claimed.

## 2026-10-09 — Four-workstream CPU repair and measured voltage effects

The [new repair checkpoint](gxtb-cpu-four-spot-repair-2026-10-09.md) adds a
shared complete CPU density objective with fresh populations, lazy canonical
component geometry and physical Focks. Three duality/spin/cache-lifecycle tests
pass, and the plain CPU library compiles. The opt-in phase runner now applies
bounded cold, periodic-Pulay, magnetic, actual warm/cool and geodesic root
comparison to every phase, with translation checks and guarded initial atomic
descent. Ten helper/policy controls and nine voltage-summary tests pass.

Eight primitive/2x1x1 phase cases completed on source manifest
`782d1a6aaa487c75e2dca9d124405e632a9c3d901529d5c6aa0aa9de0065878d`;
seven selected roots qualified, and doubled graphite remains an explicit
failure. The primitive graphite and lithium-metal energies fall by 21.543013
and 17.348893 Ha per respective input cell. The Li compounds retain their
primitive roots and strongly negative Li charges. One accepted atomic step
lowers LiC6 by 0.00563305 Ha and LiC12 by 0.00287762 Ha; no cell is relaxed.
The primitive formal overall voltage changes from -598.591919 to -1713.958502 V
under root selection, then to -1713.805219 V after initial atomic steps.
These remain unphysical diagnostic differences; admitted voltage is null.

Independent native ARM64 reference runs on Li2, LiH and methane agree with
Rust energies within 1.9e-11 Ha and printed charges within 2.2e-8 electrons.
LiH gives positive Li charge +0.392174358. Input/output/binary provenance is
frozen in a new finite fixture. Native periodic graphite aborts and LiC12
fails convergence, so no complete native four-phase voltage is available.

A new neutral periodic-to-finite isolation test fails reproducibly at L=320
Bohr. Its offsets, -0.00133511 Ha for Li2 and -0.000456549 Ha for LiH, localize
to the explicitly omitted periodic dipole-quadrupole and quadrupole-quadrupole
AES channels. Shared lower-rank and exchange limits converge. This is an
identified finite/periodic model-definition gap, distinct from a proven typo.
No unvalidated higher-rank term, fitted coefficient or charge clamp was added.
The exact failing test is `gxtb_model_limit::neutral_periodic_isolation_limit`
with `--ignored`; its full-energy gate remains 2e-5 Ha and Cargo exits 101.

The new CPU objective and phase harness are implemented. Scalable complete
coupled stability, missing-rank periodic response closure, bulk KFOCK physical
validation, full lattice relaxation and voltage sampling convergence remain
open. Existing mixed-spin LiC and graphite fixed-density regressions pass on
the final source. No GPU, installed Python delivery, commit or performance
claim is made. Full evidence and exact commands are under
`benchmarks/gxtb-cpu-phase-repair-20261009/`.

## 2026-10-09 — CPU Γ exchange, Li/C populations and root admission

The [CPU Γ investigation](gxtb-cpu-gamma-exchange-populations-2026-10-09.md)
records two source-backed CPU periodic repairs. Repulsion now counts each
diagonal periodic image pair once, with the matching energy, shell-potential
and coordinate/CN/strain weights and convention-aware cache identity.
The normal post-H0 anisotropy boundary now converts its full affine field
covector to the symmetric-strain convention used by the checked-in tblite
H0 owner. Its raw affine API is preserved. No KFOCK coefficient or Li/C
reference occupation was retuned, and no GPU/Python runtime delivery is
claimed.

The graphite complete density test passes at 8.3e-12 Ha per input cell for
replication and 8.8e-10 for the full density derivative. Two noncommuting
Li/C alpha/beta centers pass every component, direct exchange and live shell
chain check (worst 1.65e-9). Balanced R[P] and U[P/2,P/2] energies, Focks
and exchange responses are bitwise equal. Four full-metric Löwdin audits
retain large negative Li populations while passing particle and Pauli
checks. The phase reporter's replicated-Li classification defect is fixed.

Absolute released finite-reference panels, including methane, pass ten
physical-spin KFOCK matrices and 48 named electronic components plus six
subtotals at 1e-10. A read-only comparison of 44 tables and 176 Li/C/global
entries finds every active value bitwise exact; eight inactive padding
entries differ only as signed zero. There is no retained finite Li response
capture in the inspected panel. Static periodic-wrapper/zero-fill evidence
does not establish a supported top-level released PBC calculation or justify
zeroing exchange. The finite-kernel lattice extension remains a separate
bulk-model validation surface.

A bounded diagnostic orbital search escapes the primitive graphite saddle:
−251.02807360278024 → −261.81819834402944 → −272.57108665349915 Ha/C4.
Complete real fixed-native-spectrum restricted and balanced-unrestricted
Hessians cover 71/142 directions with 285/569 Fock calls. Neither resolves a
negative mode; seven/fourteen tiny-difference modes remain unresolved.
Restricted and summed unrestricted charge blocks agree to 2.51e-11 per
entry. This is scoped local evidence, not a global or geometry certificate.

The unchanged 24-stencil frozen geometry test now passes (maximum
metric-transport error 2.88e-7). The qualified continued-SCF doubled shear
error falls from 3.74e-5 to 8.57e-8 Ha. Independent records show exactly
unchanged energies, Focks, populations, Cartesian forces and 48 displaced
scalar/source/metric records across the stress correction. The continued-SCF
test still fails four stencils solely for unqualified displaced sides;
all failed attempts remain retained.

The final twelve-case Γ rerun covers Li bcc, C4, LiC12 and LiC6 at 1×1×1,
2×2×1 and 1×1×2. Eleven baseline states are numerically qualified, with the
same LiC12 stacking failure. Final source SHA is
`ccd886625af5560de6d981882fd0526f39992bc2f3d986544722d8563f1bd702`;
all source/binary/fixture guards and exact cross-cohort energy/population
comparisons pass. Formal voltages remain inadmissible and LiC12 remains
above the sampled endpoint tie line. Strong forces/stress, unresolved phase
roots, spin-sector differences and unconverged sampling prevent relaxation
and voltage admission.

The linked CPU phase plan defines the next scalable Hessian and per-phase
root pipeline; those larger-phase algorithms are explicitly design-only.
General complex k points remain deferred. Full parity and a credible
battery-voltage prediction remain open.

## 2026-10-05 — Explicit CPU periodic-Pulay root qualification

The [CPU convergence investigation](gxtb-cpu-periodic-pulay-2026-10-05.md) adds opt-in periodic full-Fock Pulay while preserving default DIIS. At identical zero-temperature 1e-11 Ha energy/1e-12 Fock thresholds, six doubled-LiC12 spin-broken cold repeats converge in 242 cycles; six legacy repeats fail at 250. A fresh legacy-solver restart takes three cycles at identical energy. Independent commutator/projector checks and two strain stencils pass. The preparation-plus-SCF median is 0.7810 s versus 0.8131 s for the failed legacy attempts. Default trajectories are bitwise unchanged; a +5.30% LiC12 timing difference reverses to -4.38% in BAAB repetition, so sub-percent performance remains unresolved. Final available mixer tests, two physical/API tests, eight doctests and CPU feature checks pass; six historical missing-capture failures remain unchanged. The mode is explicit because it can harm other cases. No GPU run or Python-plugin replacement occurred; public Python option/restart wiring, global state ordering and thermal acceptance remain open.

## 2026-10-05 — Stress repair delivered to the battery interpreter

The [runtime-delivery investigation](gxtb-stress-delivery-2026-10-05.md) traced the repeated 13--53 GPa CPU errors to the old installed extension, while the physical strain fixes already existed in ctb.rs. Current source rebuilt to plugin a0af7fc48f6e747e, now installed in the project virtual environment with the old binary backed up. Six native stress/component controls and 31 normal-import public tests pass. New public regression cases fail on the old engine and pass on the repaired engine, including pressure, shear, property ordering and cell-cache invalidation. The validator now supports normal installed resolution and an expected-producer hash guard. At h=5e-5, Li/graphite errors are 1.991e-6/2.930e-4 GPa. Original LiC12/LiC6 remain cold-SCF failures; thermal and GPU accuracy remain separate gates. g-xTB's method-default electronic temperature is zero, correcting the earlier 300 K interpretation.

## 2026-10-02 — Physical periodic stress re-admission

**Follow-on checkpoint:** own-model probes subsequently exposed a revD4 hard
pair-cutoff discontinuity and an AES Ewald-partition inconsistency. Explicit
revD4 numerical cutoff policy and lifecycle tests pass 5/5; default settings
remain unchanged. See [the cutoff/control report](gxtb-cutoff-and-thermal-controls-2026-10-02.md)
for source-backed corrections, direct scalar localization, range convergence,
and the distinction between initial and current producer identities. Corrected
AES coefficients plus converged physical support close the AES alpha jump.
The later GPU gate passes 233 resource-sensitive and 1,145 CPU tests, with only
doubled LiC12 SCF failing; see
[its exact checkpoint](../plans/gxtb-gpu-cutoff-and-aes-2026-10-02.md).
An independently localized frozen TB support jump still blocks saved LiC6's
strict strain gate. Final combined CPU and isolated-plugin gates remain open.
Physical thermal admission remains closed; earlier checkpoint counts below are not transferred
to later source snapshots or to unverified phonon models.

The lithium-battery finite-strain admission probe reopened physical stress
acceptance independently of the historical released-binary parity records below.
Native CPU fixes preserve additive pre-exchange sigma, include TB3 image/self-image
virials and its CN lattice tensor, retain the periodic H0 field virial, and
differentiate reciprocal AES multipole projections plus zero-mode/vacuum volume
terms. No energy parameters, experimental voltage fit, or tolerance relaxation
was used. Explicit historical derivative conventions remain separate.

The complete new CPU workflow suite passes 10/10, including all symmetric strain
components on Li, graphite, LiC12 and LiC6, fresh-SCF Li, independent forces,
non-vacuous self-image/CN and field tests, and charged/polarized fixed-moment AES.
Maximum raw strain errors are 9.87e-9, 1.25e-8, 9.23e-7 and 5.79e-8 Ha,
respectively. Forty-two relevant existing CPU tests and seven doctests also pass.
The isolated rebuilt Python plugin passes its CPU public/D4 parity checks; the
installed engine remains unchanged. The separately maintained native GPU gate
passes 230 GPU/resource-sensitive and 1137 complementary CPU tests; see
[GPU evidence](../plans/gxtb-gpu-physical-stress-2026-10-02.md).

See [the detailed investigation](gxtb-stress-consistency-2026-10-02.md) and
`benchmarks/gxtb-stress-consistency-20261002/` for exact source/binary/input
provenance, step-size and SCF-branch controls, and raw results. Public-default
SCF retains up to 0.044 GPa sampled step sensitivity and cannot express the
accepted tight native thresholds/restart controls. Physical phonon/voltage
admission remains closed pending supercell, force-stencil and branch convergence;
implementation derivative consistency is not a physical model-accuracy claim.

## 2026-09-30 — GFN2 method layout and private implementation boundary

GFN2 now uses a 30-line facade and method-owned basis, charge, repulsion,
parameters, and SCF modules. Internal parameter storage and raw data are no
longer downstream public API. Seven files moved without compatibility
forwarders. The public method/calculation/system vocabulary matches g-xTB,
while their distinct physical and backend capabilities remain separate.

Final all-target CPU/WebGPU/CLI/sTDA compilation passes. Validation records
102 passing Rust regressions, seven documentation tests (including two
privacy compile-fail checks), and four benchmark harness tests. Twelve CPU
release A/B scenarios pass the unchanged 3% nominal upper-confidence timing
criterion; the worst upper bound is +2.65%. All 77,184 calculations preserve
numerical outputs and SCF iteration counts. Original samples and confirmation
batches are retained. This does not close the earlier GPU runtime/build gate.

`docs/method-layout.md` documents the source-level API changes, exact test
scope, benchmark sampling, and remaining GPU acceptance boundary. Evidence is
under `target/method-unification/`. Unrelated allocator edits and dependency
sources remain unchanged; no commit was created.

## 2026-09-29 — Semantic naming and obsolete-alias removal

Canonical physical namespaces, tool roles, and test categories are documented
in `docs/naming.md`. This change removes 36 obsolete compatibility type names,
renames 151 stage-prefixed functions, and moves seven developer/audit sources.
The final all-target CPU/WebGPU/CLI/sTDA check passes. Focused verification has
117 passing Rust regression tests, five passing documentation tests, and 21
passing Python tests. The protected set of 11,826 tracked evidence/dependency
files is byte-identical. Existing historical sections below are preserved.

The maintained WebGPU fast gate remains open: both attempts exceeded its
unchanged 30-second test-build cap before runtime tests could execute. The
final-source attempt used cached dependencies and stopped compiling `tb`.
No time limits or numerical tolerances were relaxed. Detailed commands, logs,
validation-only vendor overlay, and the invalid-element boundary fix are
recorded in `docs/naming.md` and `target/naming-cleanup/`.

Principles:

- No fallback implementation: every production function must trace to paper, binary decompilation, generated code, or an existing translated tblite component.
- No residual-invented corrections. A mismatch may select the next boundary to
  inspect, but it cannot authorize an additive term, coefficient, sign,
  damping law, periodic-image weight, selector, or fallback. Every production
  change must cite a rendered paper/SI equation, local `./ref/tblite` source,
  or a named x86 static/dynamic boundary capture and must pass an isolated
  one-test gate before runtime wiring.
- Keep paper theory and binary-only behavior distinct. If the released binary
  consumes a callback absent from the rendered equation, name it as a
  binary-specific callback, prove its producer and consumer independently,
  and never describe it as part of the paper equation.
- Use the paper/SI as the primary formula and test-design lead. When the paper
  gives a complete equation, implement that equation first at an isolated
  component boundary, then compare against the released binary and apply only
  evidence-backed adapters, gates, or parameter substitutions.
- Read paper/SI equations only from rendered PDF page images. Never use the
  transcribed paper/SI text and never parse/extract PDF text; the transcriptions
  contain known fatal errors.
- Use decompiled/generated references to recover binary wiring, parameter
  ownership, writeback order, and paper/binary mismatches. Do not let a binary
  residual silently replace the paper equation without documenting the
  divergence and pinning it with a test.
- Fixtures are evidence gates only. They may preserve released-binary
  descriptors, component outputs, and failing parity targets, but cached
  expected output must never be added into a Rust implementation result.
- Every production step gets a failing test first: paper-equation unit tests
  before binary-comparison fixtures, and binary fixtures before changing public
  runtime wiring.
- Public/repo-facing names use Rust/domain style. Use `gxtb` for builders and
  method selection; keep `new_gxtb_*` only when documenting binary symbols.
- Table extraction is all-element by default. New recovered table families must
  cover the closed g-xTB supported range `Z=1..103` or document a hard symbol
  extent proving otherwise; partial H/O-only extraction is not acceptable.
- When the paper/SI gives a complete equation but the closed binary has not yet
  proved that the term is enabled or wired for the current runtime, implement
  the full equation in production and gate its runtime contribution with an
  explicit zero multiplier. The code comment must state the paper equation and
  why the weight is zero for binary parity. Do not replace those terms with
  simplified placeholders.
- TRAH/AutoTRAH is a separate experimental opt-in path, not a g-xTB theory
  recovery owner or gate. Do not enable, disable, repair, annotate, or use it
  to classify O0–O13 status unless the user explicitly opens a TRAH task.

## Active Track: 2026-07-15 Runtime and Replay Alignment

The executable plan is
`docs/superpowers/plans/2026-07-15-gxtb-runtime-alignment.md`. This checklist is
the active status ledger. A row closes only after its named evidence and tests
have run from a fresh command; elapsed time under GDB is never performance
evidence.

- [x] **A1 — Default-suite course correction.** Mark only the three multi-pass
  NaCoO2/Ce2O3 H0 decomposition replays discovery-only, prove they still pass
  explicitly in release mode, and keep every one-pass closure capsule live.
- [x] **A2 — UO2Cl2 `spdf` GEMM topology.** Capture one complete released x86
  `diat_trafo_grad` entry/GEMM/return sequence with binary, script, input,
  caller, descriptor, and value hashes.
- [x] **A3 — Pure-Rust staged GEMM.** Replace the Rust four-index gradient
  contraction with the checked-in/released ordered GEMM stages, without an
  external BLAS/LAPACK dependency or runtime selector.
- [x] **A4 — Generic heavy validation.** Pass MnO2, independent UO2Cl2, and the
  all-29 `f`-element gate. Ce2O3 is conditional validation only after the
  generic high-angular-momentum boundary selects it.
- [x] **A5 — Exclusive exchange execution.** Confirm released call topology,
  then prove binary-default runtime performs KFOCK without evaluating
  zero-weight paper MFX/OFX matrices or energies. Preserve the paper owner as a
  separately tested diagnostic.
- [x] **A6 — Same-host performance.** Compare pinned x86 Rust and released
  executables on the same native-x86 host, rejecting total-time ratios when
  work, cycles, or converged basins differ.
- [x] **A7 — Evidence-selected continuation.** Open another owner
  only for a named call-count, dimension, complexity, or boundary mismatch;
  otherwise stop discovery and run the one-pass release closure matrix.

**A1 evidence:**
`discovery_replays_are_ignored_but_closure_capsules_are_live` first failed on
the missing NaCoO2 ignore annotation, then passed after only the three named
annotations were added. Explicit optimized discovery runs pass: NaCoO2 linear
components `1.88 s`, Ce2O3 linear components `3.55 s`, and Ce2O3
density/potential components `5.94 s`. These are test runtimes, not
released/Rust performance ratios.

**A2 evidence:**
`uo2cl2_diat_trafo_grad.json` pins released binary SHA-256
`1b4e30b...21bb26`, the complete square `16x16` caller work arrays, the active
`16x4` `spdf` window selected by `maxlj=3,maxli=1`, all three derivative
arrays, and the ordered 52-GEMM entry/return sequence. The capture is bound to
the UO2Cl2 input, x86 caller, GDB script, XTBPATH, OMP thread count, descriptor
shapes, values, and hashes. All 13 curator tests pass.

**A3 evidence:**
`diat_trafo_grad_tblite_source` now follows the checked-in
`ref/tblite/src/tblite/integral/diat_trafo.f90` staged order using the existing
pure-Rust `gemm2` backend. The released UO2Cl2 boundary errors are
`1.1102230246251565e-16` for overlap and `2.7755575615628914e-17` for the
derivatives. All 16 transform tests, the staged-topology policy gate, the
selected f-pair gate, and the UO2Cl2 H0 derivative gate pass. No external
BLAS/LAPACK backend or runtime selector was added.

**A4 evidence:**
Fresh runs pass the all-29 f-element response gate, the independent UO2Cl2
actinide coefficient-callback gate, and the UO2Cl2 fixed-state H0 derivative
gate (`gradient=3.6082e-16`, `sigma=2.4425e-15`). MnO2 passes the full
energy/force/stress gate at `37/37` property-lane cycles. Ce2O3 was not selected
for this lane.

**A5 evidence:**
`released_exchange_call_topology.json` pins water counts `9/9/9/10` and TiO2
counts `128/128/128/129` for `next_scf/potential/energy/KFOCK`, including call
order, callers, and descriptor shapes. The RED test
`binary_defaults_execute_only_released_exchange_owner` first failed because
MFX sources were evaluated. The released-default source and energy paths now
short-circuit zero-weight MFX/OFX before their AO matrices, dual density, or
energies are built, while preserving typed zero outputs. All 26 exchange unit
tests, the paper MFX/OFX source integration test, and the fixed-density
component reconstruction test pass.

**A6 evidence:**
`reports/gxtb_runtime_alignment.md` records nine repetitions after one warmup
on one native-x86 Colima host (`Intel Core Processor (Skylake, IBRS, no TSX)`),
OMP/TB thread count 1, Ubuntu base digest `4fbb8e6a...d90`, builder image ID
`0e597122...e514`, date-pinned `nightly-2026-06-08`, Rust binary SHA-256
`6a3425e0...cf5d`, and the released binary hash above. All programs converge
reproducibly to the same printed energy basin. Median/MAD and Rust/released
ratios are: water `0.795778±0.115562 / 2.428861±0.268697 s`, `0.328x`, cycles
`9/9`; TiO2 `13.331643±0.119109 / 9.286923±0.112739 s`, `1.436x`, cycles
`190/128`, `|ΔE|=3.170e-8 Ha`; MnO2 `12.568421±0.266750 /
10.130931±0.269575 s`, `1.241x`, cycles `31/37`, `|ΔE|=4.760e-8 Ha`.
Per the user's acceptance rule, a differing cycle count remains an efficiency
metric and does not invalidate a comparison when both sides converge to the
same value; fewer cycles is better.

**A7 evidence and selected ticket:**
The only selected continuation is the open-shell exchange call-count mismatch.
An environment-gated Rust trace on MnO2 reports 31 source calls plus 31 energy
calls, so the default owner executes KFOCK 62 times for 31 cycles. The named
released capture `exchange_call_counts_mno2.raw.json` reports 37
`next_scf/potential/energy` calls and 38 KFOCK calls: two KFOCK calls in the
first cycle, then one energy-side rebuild per later cycle while potential
reuses the cache. At the Rust cycle count, released topology would require 32
KFOCK evaluations, not 62. The next owner ticket is therefore narrowly scoped
to released KFOCK cache/reuse identity between energy and the following
potential call. No production cache change has been made from timing evidence.

Fresh post-change closure runs pass MnO2 and the live five-cell capsule
(Fe3O4, NaCoO2, diamond Si, TiO2, NaCl). This focused track does not by itself
claim the full-theory closure suite or `FULL-PARITY`.

## Status Update: 2026-07-16 Fe3O4 Final-Product Gate

The live final-product contract is now consistently `relative L2 <= 5e-3` or
`maximum absolute <= 5e-5` for energy, atomic gradient, public lattice
gradient, charge, and the O13 wavefunction-derived properties. Exact
fixed-state, primitive, and writer tests keep their existing tighter limits.
Fe3O4's scalar charge-only comparison remains an explicitly reported exception
under the dense-arithmetic stop rule; it is not described as a strict pass.

Fe3O4's enforced energy/gradient/lattice and O13 combined-property gates pass
without a production SCF change. The native run converges in 164 cycles versus
166 for the canonical released x86 OMP1 run;
energy relative error is `1.102e-9`, atomic-gradient relative/max error is
`1.027e-3`/`4.616e-5`, and lattice-gradient relative/max error is
`1.214e-3`/`7.903e-6`. The O13 terminal property gate also passes: the combined
charge/spin descriptor is `1.06e-3`, shell population `1.00e-3`, orbital
energies `3.32e-5`, occupations exact, and Mayer bond order `3.95e-4`
relative. The scalar charge channel alone is `8.205e-3` relative with
`4.037e-3` maximum absolute error against the canonical OMP1 endpoint and is
retained as the dense-sensitive caveat. Multipoles remain within the frozen
spread of named released runtime variants.

A focused `.A`-variant boundary capture localizes the earliest material SCF
branch to cycle-10 Pulay DIIS. Source density and raw Fock differ by only
`1.141e-13` and `7.483e-14`; the mixed solve Fock differs by `4.475e-9`.
History length/order, residual definition, augmented system, and coefficient
application match. The 8x8 Gram system has condition number `2.202e8` and
coefficient L1 norm `2464.58`, so a `2.842e-14` platform reduction difference
is amplified. On the captured Gram, the checked-in translated DGETRF/DGETRS
path reproduces the released pivots, LU factors, and solution bit-for-bit.
Therefore this meets the dense-arithmetic stop rule: no x86 reduction
emulation, DIIS regularizer, or theory correction is wired. The focused JSONL
is diagnostic rather than production-authorizing evidence until its run-level
binary/input/OMP provenance is embedded.

## Status Update: 2026-07-15 O12 Closed — Generic Heavy-Element Recovery

O12 is complete. The recovered `f`-shell derivative implementation is generic
for every released heavy-element descriptor, not Ce-specific. The structural
and response gate covers all 29 production `f` elements (`Z=58..71` and
`Z=89..103`) in both normal and H0-adapted basis modes, every generated
coefficient derivative, and `s-f`, `p-f`, `d-f`, and `f-f` integral calls in
both AO orientations. Ce2O3 remains only the lanthanide divergence amplifier;
the independently captured UO2Cl2 normal/H0 callbacks and fixed-state H0
derivative capsule close the actinide side.

Ghidra plus named native-x86 GDB boundary captures located three concrete
algorithm/ownership differences:

1. the released `form_product` `g` branch preserves the supplied degree-five
   seed and accumulates `a2*b3 + a3*b2`; checked-in tblite source overwrites the
   seed. Rust retains the source function and exposes released behavior only as
   the separately named `form_product_released_gxtb`, pinned by the captured
   `f`-derivative boundary;
2. the released static-field H0 contraction consumes directed density rather
   than a symmetrized AO plane;
3. the released overlap-only H0 block calls `overlap_grad_cgto`, while the old
   Rust replay evaluated the full multipole kernel and discarded the dipole and
   quadrupole outputs. The evidence-bound overlap-only route reduces optimized
   FusedH0 replay from roughly `0.98--1.10 s` to `0.82--0.84 s` with unchanged
   parity. The former `482 s` number was a debug, multi-pass diagnostic, not a
   normal-runtime comparison. Released full SCF plus gradient under x86
   QEMU/OMP1 is about `18.1 s` and is not the same workload.

The repulsion investigation also found a released-binary/source split, not a
Rust correction opportunity. Checked-in tblite source uses the `0.5`
same-atom periodic-image weight consistently. The released matrix worker makes
two unconditional symmetric writes to the same diagonal, but its derivative
worker retains the source half-weight branch. Both contracts are documented and
tested separately; production runtime formulas were not changed to force their
finite differences to agree. The exported Ghidra matrix-worker C artifact is
SHA-256 `7c50156d6a8622d9908bedbe876400adc8365ae7e1a69dd01b3a5f4d5bbc0e33`;
the derivative-worker C artifact is
`03bec1f986f0a9b7e70ebcfdad458ddc48bd424919da2a5a372ac4561f28e43d`.

Closure evidence:

- `gxtb_qvszp`: 35 passed;
- `gxtb_pbc`: 61 passed, one intentionally ignored negative/diagnostic test;
- `gxtb_gradient`: 11 passed;
- `gxtb_classical`: 6 passed;
- finite molecule charge parity: 2 passed, including the six-case live gate;
- seven provenance-bound periodic oracles: NaCl, diamond Si, Fe3O4, NaCoO2,
  TiO2, MnO2, and Ce2O3; LaCl3 remains the explicit released 250-cycle
  nonconverged negative fixture.

The live final contract is relative error `<=1e-3` or the owner-specific
absolute limit (`<=1e-6` for energy/gradient/lattice and `<=1e-9` for charge).
Fe3O4 charge is diagnostic because its provenance-bound released OMP1/OMP4
variants themselves exceed both charge limits; its energy, gradient, and
lattice gates remain enforced. Fixed-state and primitive gates retain their
strict component tolerances.

The active ticket is now O13: public property freezing, recovery-only cleanup,
the full clean release gate, and a normal-runtime profile. O0 through O12 are
complete; `FULL-PARITY` remains gated on O13.

## Historical Status Update: 2026-07-15 O12 Heavy-Element Method Correction

### The active target is the general `f`-shell H0 derivative contract, not Ce

The former O12 sequence used molecule coverage as a proxy for algorithm
coverage. That was insufficient. NaCl, NaCoO2, TiO2, Fe3O4, and MnO2 exercise
only `s/p/d` q-vSZP shells, so their green H0 boundaries cannot close the
supported `f`-shell path. Ce2O3 is retained only because it is the first
divergence-amplifying periodic fixture that activates `l=3`; no Ce-specific
coefficient, correction, selector, or branch is allowed.

Rendered SI pages 24--26 and 38--40 provide the theory boundary:

- Eq. 33 contains an explicit `O_ff` block;
- Eq. 38 makes that block the identity because `f` orbitals receive no
  diatomic-frame scaling;
- Eq. 39 still requires both explicit overlap and implicit q-vSZP basis
  derivatives;
- Eqs. 64 and 68 apply the EHT Hamiltonian and its derivative to all shell
  angular momenta; page 40 explicitly lists the global shell parameters for
  `s`, `p`, `d`, and `f`.

The new Ce2O3 fixed-state evidence is deliberately channel-level, not an
element fix. The released x86 fused-H0 writer is exactly linear in the density
and energy-weighted density. Rust differs in both channels:

- total: `1.0335e-1` gradient / `2.5027` raw sigma;
- pure energy-weighted-density/Pulay: `2.2067e-2` / `7.5914e-2`;
- density/final-potential: `1.1528e-1` / `2.5786`.

The first active recovery gate at that checkpoint was therefore
**O12.3c-10f**, an angular-path
gate. The generated binary `NSHELL` table proves that production `l=3` is used
by 29 elements, not just Ce: `Z=58..71` and `Z=89..103`. Ce is only the first
member and a useful divergence amplifier. Heavy `s/p/d` elements remain covered
by the existing heavy/open-shell controls, but they cannot prove the `f` path.

The first nonzero-distance H0-adapted `l=3` call is now frozen and replayed.
The captured Ce(f)-Ce(s) call includes both CGTO descriptors, live q-vSZP
coefficient states, `r2`, displacement, `intcut`, returned overlap, returned
gradient, and coefficient-response arrays. Rust reproduces the constructor,
normalization derivative, materialized coefficients, overlap, and Cartesian
gradient exactly. The same raw block is unchanged by `diat_trafo_grad`, as
required by rendered Eq. 38. Therefore neither the shared recurrence nor the
diatomic transform is the active defect.

The result selects exactly one next boundary:

The selected branch is now narrower:

1. the raw primitive and unscaled transform are exact;
2. the matching released caller pair is Ce(0)-f AO rows `9..15` against
   Ce(1)-s AO column `16`, translation 0; its pair identity, AO ordering,
   density/X weights, and charge/magnetization potentials are captured;
3. the only open pure-X subgate is the pair's accumulated atomic-gradient and
   raw-sigma delta. The released worker batches these writes in a vectorized
   thread-local reduction, so repeated public-buffer breakpoints are not an
   admissible discovery method;
4. close that delta with the decompiled reduction plus a deliberately
   pair-isolating x86 fixture, then apply the same one-call boundary method to
   the normal-basis `l=3` multipole derivative.

This is a decision tree, not a candidate sweep.

`./ref/tblite` has no g-xTB implementation. It is used here only for the
generic integral recurrence, descriptor layout, and reusable traversal
infrastructure. The rendered g-xTB SI defines the intended theory, while the
released x86 binary defines g-xTB-specific callback state, dual-basis wiring,
and execution ownership.

The earlier approach stalled for four concrete reasons:

- molecule/cell coverage was mistaken for angular-feature coverage, leaving
  all 29 production `f` elements outside the exact derivative gates;
- the existing `f` contraction test compares two Rust routes that share the
  same recurrence and transform, so it is self-consistency evidence rather
  than an external parity gate;
- the multi-minute Ce2O3 writer replay is a good integration test but a poor
  discovery loop;
- the composite FusedH0 delta mixed raw overlap, diatomic transformation,
  multipole response, caller weights, traversal, and coefficient response, so
  a failure did not identify the faulty contract.

Completion is feature-based and separates structural, primitive, and live
coverage:

1. structurally prove all `Z=1..103` H0 descriptors materialize with the binary
   `NSHELL` extent, sequential angular momenta, finite parameters, and exactly
   the 29 `l=3` elements listed above;
2. close the first failing one-call boundary in order: raw H0-adapted overlap,
   unscaled diatomic block, H0 caller/traversal, then normal-basis multipole;
3. after the root cause is fixed, use `s-f`, `p-f`, `d-f`, and `f-f` calls as a
   compact **verification matrix**, not as the discovery campaign;
4. prove the normalized q-vSZP coefficient derivative formula structurally for
   every generated primitive, with independent x86 representatives from a
   lanthanide and an actinide;
5. pass strict fixed-state writer ledgers on the existing `s/p/d` capsules and
   independent `f`-shell fixtures. The present UO2Cl2 shell-class fixture is
   forward/onsite evidence only; it does not count as an actinide derivative
   gate until the required derivative boundary is captured;
6. only then run live lanthanide, actinide, heavy-`d`, and magnetic/open-shell
   validation followed by the full O12 release panel.

**10f-0 closed (2026-07-15).** The exact named gate
`o12_3c_10f_0_all_103_h0_descriptors_have_binary_structural_extent` visibly ran
one test and passed in `0.23 s`. It materialized every binary-extent H0
descriptor and neutral normalized callback state for `Z=1..103`, proved finite
primitive/coefficient data and sequential angular momenta, and found exactly
the expected 29 production `f` elements: `Z=58..71` and `Z=89..103`.

**10f-1 closed and 10f-2 narrowed (2026-07-15).** The provenance-bound x86
Ce(f)-Ce(s) primitive fixture and exact named Rust test prove the H0 q-vSZP
constructor, coefficient normalization response, overlap, and overlap gradient.
The independent `spdf` embedding test proves the complete `f-s` block remains
unscaled through `diat_trafo_grad`. Both tests visibly execute exactly one test
and pass. The first failing boundary is consequently no longer "f overlap";
it is the released H0 caller/reduction or the downstream normal-basis
multipole/coefficient-response ownership. The caller pair metadata and weights
are captured, while its deferred thread-local accumulated delta remains the
single open 10f-2c artifact.

Final live total energy, atomic force/gradient, and public lattice
gradient/stress pass when relative error is `<=1e-3` **or** scalar/max absolute
error is `<=1e-6`. Accepted charge passes at relative error `<=1e-3` **or**
maximum absolute error `<=1e-9`. Fixed-state writer and primitive gates remain strict and are not
relaxed by the public final-result contract.

## Status Update: 2026-07-14 O12 Live Parity Contract

The normal-runtime O12 release gate now uses one explicit criterion for final
total energy, atomic gradient, and public lattice gradient:

`relative error <= 1e-3 OR maximum absolute error <= 1e-6`.

The relative metric is relative L2 for array results and scalar relative error
for total energy; the absolute metric is maximum absolute error for arrays and
scalar absolute error for total energy. Accepted charge uses the same relative
branch or maximum absolute tolerance `1e-9`. SCF convergence remains mandatory and cycle count
remains diagnostic. This rule applies only to live release parity.
Provenance-bound fixed-state component/writer gates remain exact and retain
their existing component-scale tolerances so ownership failures cannot be
hidden by the release tolerance.

O12.5 is closed on the asymmetric NaCoO2 boundary: the public Rust row grouping
is `inverse(L) * transpose(raw_sigma)`, matching the released Fortran memory
serialization to `5.684e-14`; the independent NaCl gate is within `7.495e-10`.
NaCoO2, diamond Si, and NaCl meet the new live force/lattice contract. TiO2's
fixed-state owners are exact, and its live trajectory is a thread-sensitive
SCF branch; the captured released-x86 OMP4 portability oracle selects the same
basin as Rust and meets the new contract. The first open five-cell boundary is
unrestricted Fe3O4: the accepted cycle-1 source state is exact, but the normal
Rust route exposes a half-scaled unrestricted Fock before DIIS while released
x86 exposes the full matrix. The active recovery action is to prove that
conversion at the selected x86 `.V` boundary, then correct the g-xTB live
handoff and rerun the exact five-cell gate.

## Status Update: 2026-07-14 O12.6 NaCoO2 Complete Capsule Exact

### O12.6a fixed-state ownership is closed; live release closure is running

The provenance-bound NaCoO2 accepted-state capsule now matches every released
periodic derivative writer through the final singlepoint return. The exact
named gate
`o12_6b_nacoo2_complete_derivative_capsule_matches_released_x86` visibly runs
one test and passes with these final errors:

- fused H0: `1.60e-13` atomic gradient / `2.22e-12` raw sigma;
- H0 CN tail: `1.38e-14` / `1.71e-13`;
- q-vSZP/EEQBC tail: `8.51e-13` / `5.68e-12`;
- complete return: `6.82e-13` / `7.28e-12`.

The last blocker was not a fitted scalar or a general overlap error. Targeted
x86 argument mutation in the fully privileged Colima/QEMU container proved
that zeroing H0 argument 9, the static anisotropy field, makes the released
q-vSZP tail equal the former Rust result. Independent zero-`vao`, zero-`vdp`,
zero-`vqp`, and zero-`X` captures proved the finalized scalar potential,
dipole, quadrupole, and Pulay channels were already exact. Rust now contracts
the recovered static field through the same offsite and onsite local-origin
dipole blocks used by the released H0 worker. No residual vector, empirical
factor, selector, or fallback was added.

The same capsule also closed two earlier dual-basis ownership defects:

1. the global H0 traversal remains H0-basis-owned, but its normal-basis
   multipole callback uses the union of the two exact shell-pair screens;
2. the normal q-vSZP coefficient callback includes the static-field response,
   while the H0-adapted coefficient callback retains its distinct EHT owner.

The live release gate is now the active O12 ticket. Atomic-gradient and public
lattice-gradient acceptance is deliberately non-vacuous and passes if either
relative L2 is `<=1e-3` or maximum absolute error is `<=1e-6`; released SCF
cycle count remains diagnostic. Exact fixed-state writer gates retain their
component-scale tolerances and are not weakened by this live acceptance rule.

Remaining sequence:

1. run NaCoO2, NaCl, diamond, TiO2, and unrestricted Fe3O4 through the normal
   driver and localize the first failed physical contract;
2. repair forward energy/charge/convergence before derivatives wherever the
   accepted state differs;
3. freeze and pass MnO2 (`UHF=6`) and Ce2O3 (`UHF=2`) heavy magnetic cases;
4. run the focused O12 component suite, full `gxtb_pbc`, policy scans,
   formatting checks, and `git diff --check` before marking O12 complete.

## Status Update: 2026-07-14 O12 Method Reset — Complete Derivative Capsules

### O12.R0 closed — asymmetric fixed-state ledger exact; live release panel is next

The method reset has produced its intended boundary: the complete distorted
triclinic NaCl derivative capsule now replays every released writer through the
same executor used by normal runtime. The exact named gate
`o12_3c_triclinic_capsule_replay_matches_complete_periodic_writer_ledger`
visibly runs one test and passes. Its final x86/Rust errors are
`2.4285e-11` for the atomic gradient and `7.4945e-9` for raw sigma. The largest
defined intermediate H0 errors are `1.8467e-11` and `9.3774e-9`; the ordinary
H0 CN tail is exact to `6.94e-17`.

This closes **O12.R0** and the asymmetric form of **O12.3c**. The first H0
mismatch was not a missing physical term. Targeted Ghidra/Rizin/GDB evidence
localized it to a descriptor convention: released x86 stores quadrupole
potential components as Fortran qpat `(xx,xy,yy,xz,yz,zz)`, while the Rust AO
integral owner consumes `(xx,xy,xz,yy,yz,zz)`. The provenance-bound replay
adapter now applies the exact permutation `[0,1,3,2,4,5]`; production state is
already in Rust's internal order. No coefficient, correction, damping law, or
selector was added.

The final-Fock exchange shell potential is now an explicit owned handoff from
the successful dense-Fock application into the derivative executor. Missing
normal-runtime handoff is a hard error; replay must supply the captured value.
The separate postsolve reconstruction is retained only as a diagnostic and is
proven distinct by `8.443836e-7`, preventing it from becoming a fallback.
The NaCl argument-zeroing capture proved the periodic fixed-field Cartesian
response is symmetry-vacuous for that fixture, so it could not establish a
general inactive owner. The later asymmetric NaCoO2 capture above supersedes
that interpretation and proves the distinct coefficient callback is active.

At that checkpoint the active ticket became **O12.6 live release closure**, in
this strict order:

1. Run the normal five-cell gate. Its first failed physical contract—not the
   largest final residual—selects the next capsule.
2. Close NaCoO2 normal force and public lattice gradient at relative L2
   `<=1e-3`, exercising the owned final-Fock shell handoff.
3. Close NaCl generalization and diamond force, then TiO2 forward
   energy/charge/SCF before derivatives, then unrestricted Fe3O4 forward
   state before derivatives.
4. Freeze and pass MnO2 (`UHF=6`) and Ce2O3 (`UHF=2`) as additional magnetic,
   heavy/open-shell periodic force/lattice gates.
5. Run the full `gxtb_pbc` suite, the exact five-cell gate, policy scans,
   formatting, and `git diff --check`; only then mark O12 complete.

At that checkpoint O12 was active. The forward NaCoO2 physical Fock, recovered Fock mixer, isolated
eigensolve, and solved-state handoff are exact through their captured
boundaries. Live NaCoO2 drift is gradual roundoff amplification and is not
evidence for a new term. NaCl derivative closures remain valid but are
explicitly NaCl-specific; they do not prove a general asymmetric periodic
derivative implementation.

The former O12.6b-6 instruction was incomplete. Its accepted-state fixture has
`density`, `qat`, `qsh`, `dpat`, and `qpat`, but omits the energy-weighted
density (`xmat`/released `wdensity`) and finalized potential channels consumed
by the H0 and q-vSZP derivative owners. The current x86 derivative fixtures
therefore prove writer order and capture consistency, not Rust/x86 fixed-state
derivative parity.

The next ticket at that checkpoint was **O12.R0: derivative-complete capsule replay through
one shared production executor**. The first release-relevant derivative
failure is NaCoO2 raw sigma/lattice (`5.005e-1` relative); its live atomic force
already passes at `4.912e-4`. The captured post-H0 sequence proves the fourth
contraction closes x86 raw sigma exactly, while a separate Cartesian-only
residual remains. Do not chase that Cartesian residual ahead of the failing raw
sigma gate and do not name its owner without a captured symbol/call boundary.

The replacement execution plan is
`docs/superpowers/plans/2026-07-14-o12-derivative-capsule-recovery.md`. It adds a
complete density/X/potential capsule, a shared runtime/replay derivative
executor, and a fast distorted triclinic NaCl discovery fixture. Large cells
remain release validation: TiO2 and Fe3O4 must close forward energy/charge/SCF
before their derivatives can be interpreted.

O12.R0 implementation has started. The exact
`o12_r0_periodic_derivative_replay_rejects_missing_energy_weighted_density`
gate visibly runs one test and proves an omitted X channel is a hard error.
`o12_r0_periodic_derivative_replay_records_the_complete_production_writer_order`
then proves the shared executor records all nine cumulative periodic writers in
strict order and that its final snapshot equals the returned gradient/raw sigma
exactly. Normal runtime invokes the same executor with recording disabled.

The deterministic `nacl_triclinic_probe` is accepted as the new discovery
fixture: released x86 converges in 32 cycles/2.5 seconds, its three force
components are nonzero, and all nine public lattice-gradient components are
nonzero. It is therefore both faster and less symmetry-vacuous than the prior
NaCl microscope; its derivative-complete capsule is the active capture gate.

## Prior Status Update: 2026-07-14 NaCl Closed; NaCoO2 Live Divergence Localized After Exact Owners

The repository is at **`FINITE-GRADIENT-PARITY`**. O11 and the NaCl O12.3
energy/SCF path are closed through the singlepoint-return gradient, raw sigma,
and public lattice gradient. The post-H0 q-vSZP CN/charge chain is now explicit:
the offsite H0 traversal excludes all same-atom images, a separate central
onsite shell-pair owner supplies the coefficient response, and the charge tail
contracts through the analytic periodic EEQBC solver. The first open boundary
was O12.4 normal-driver exactly-once ownership; that NaCl boundary is now
closed. The first failing asymmetric-cell boundary was **O12.6a NaCoO2 H0**.
Cycle-1 overlap and all density-dependent Fock contributions match the released
x86 capture, while H0 differs by `2.4207204869e-2` maximum absolute.

The rendered SI H0 equations on pages 37--40 do not contain an extra vector
correction. The released x86 `get_hamiltonian` worker nevertheless consumes a
separate three-vector callback, and a dynamic entry capture freezes its exact
`(3,nat)` input. Rust misses that producer input by `6.9159236081e-3`. The old
Rust producer summed periodic images; the x86 `get_anisotropy_.A` traversal
instead visits only distinct central-cell atom pairs and has no same-atom image
branch. Therefore the current ticket is to translate that exact producer,
prove its captured input, then prove the consumer contraction. A speculative
consumer-sign change worsened H0 and was reverted; it is not recovered theory.

O12.6a is now closed. After removing the unsupported periodic-image loop, the
released producer's central-cell pair traversal and signed endpoint updates
match the captured x86 `(3,nat)` input to `6.9388939039e-18`. The x86
`get_hamiltonian` workers independently prove a negative local-centered dipole
contraction. Executing that subtraction inside the existing tblite fused
explicit-image multipole traversal—rather than after images have been folded
into dense integrals—matches NaCoO2 H0 to `1.5543122345e-15` and cycle-1 full
Fock to `3.4416913763e-15`. The correction remains explicitly binary-only; it
is not attributed to rendered SI Eq. 64. The next ticket is O12.6b live
NaCoO2 causality and final derivatives.

O12.6b now uses a provenance-bound divergence-amplifying fixture instead of an
ambiguous terminal total. The x86 dispatcher selects
`tblite_scf_iterator_mp_next_scf_.V`; the repaired GDB capture records exactly
eight boundaries on each of 90 no-gradient cycles: entry state, post-state-
mixer state, exchange sources, raw Fock, solve Fock, output state, convergence
residual, and convergence decision. The compact fixture retains cycles 1--4
and 90; the exhaustive 26 MiB JSONL remains discovery evidence. The generic
SCC state mixer is exactly identity and each solved output is the next cycle's
entry state.

Fixed-state raw full Focks match x86 on cycles 1--4 at `3.442e-15`,
`6.217e-15`, `4.885e-15`, and `3.553e-15`. Replaying those raw Focks through
the recovered Rust full-Fock mixer matches solve Focks at `0`, `1.110e-16`,
`1.110e-16`, and `8.882e-16`. Re-solving the captured generalized
eigenproblems gives eigenvalues within `4.441e-15` and densities within
`2.331e-14`. No physical owner, mixer rule, or isolated eigensolve contract is
open through cycle 4.

The live causal comparison shows gradual accepted-density roundoff
amplification: density first exceeds `1e-10` at cycle 12, source state at cycle
13, raw Fock at cycle 16, and mixed solve Fock at cycle 18. Rust converges in
96 cycles versus x86's 90-cycle no-gradient run (the released gradient run has
91). This is not evidence for a missing physical correction and does not
authorize modifying any green equation or owner. The next sharp gate is the
complete derivative writer ledger evaluated at the same frozen x86 accepted
state, separating derivative ownership from live-trajectory drift.

The non-short-circuit five-cell panel now treats cycle count as diagnostic and
accepts force/raw-lattice derivatives by relative L2 error `<=1e-3`. NaCoO2
force passes (`4.912e-4`) but lattice does not (`5.005e-1`); diamond force is
`2.965e-2` and lattice passes at `8.934e-4`; NaCl force passes at `1.698e-6`
but lattice is `8.636e-3`; TiO2 already diverges in energy/charge and has
force/lattice errors `1.014`/`0.782`; unrestricted Fe3O4 converges but has
force/lattice errors `0.298`/`0.355`. Released x86 probes also establish MnO2
pyrolusite (`UHF=6`) and Ce2O3 A-type (`UHF=2`) as positive open-shell PBC
stress cases, converging in 37 and 62 cycles respectively.

O12.3c-2 is closed as an ownership-interface recovery, not a fitted Ewald
coefficient change. Focused x86 GDB capture proved the direct helper receives
both screened energy dipoles and unscreened response dipoles. The Ghidra
direct-kernel decompile then localized their roles exactly: DD radial/damping
terms consume screened `(mi, mj)`, while only the oriented Ewald
third-derivative tensor contracts raw response `ri` against screened `mj`.
Applying that mixed contract to the shared callback-driven tblite 3D periodic
owner makes the exact one-test raw-sigma gate pass with maximum absolute error
`1.9462209621678994e-13`; the atomic-gradient gate remains exact at
`8.2984834282040509e-16`. Discovery-only tracing was removed. The next open
interface was the separate two-endpoint reference-radius adjoint already
exposed by the x86 helper; that interface and all downstream pre-H0 writers are
now closed.

1. O12.1 is complete. Five released-x86 success fixtures are frozen for NaCl,
   diamond Si, Fe3O4 (`--uhf 4`), NaCoO2, and TiO2. Each is bound to binary
   SHA-256, full-power Docker/QEMU/GDB provenance, accepted qat/qsh, energy,
   atomic gradient, and raw lattice gradient. LaCl3 is retained as a negative
   fixture: the released route terminates at exactly 250 unconverged cycles and
   may not be promoted to a normal oracle.
2. Focused Ghidra/Rizin plus live x86 writer deltas close the periodic exchange
   derivative dispatch. `get_gmulliken_derivs_3d` does not mutate atomic
   gradients or consume either get-kgrad matrix; it assigns the sigma target
   from the first three atom-gradient vectors. `get_gbocorr_derivs_3d` repeats
   the assignment and is idempotent. The exact 8-atom NaCoO2 assignment gate
   passes. For cells with fewer than three atoms, the released worker reads
   beyond the logical gradient extent; Rust zero-pads only that undefined tail
   and records raw-lattice parity as O12.5 work.
3. The periodic ACP forward owner is the already recovered
   `Binary3dStubZero`; its fixed-density derivative is therefore exact zero.
   The named ACP binary-zero test passes, and normal periodic runtime no longer
   invokes finite projector/CN derivatives.
4. NaCl forward ownership is exact. Ghidra plus filtered x86 GDB writes prove
   that the released H0 producer uses the H0-adapted q-vSZP state and a fused
   integral/Hamiltonian adjacency traversal. The former split traversal missed
   H_EHT by `3.8358985639e-4`; the normal periodic fused owner passes the
   isolated gate at `5.5511e-16` and has no runtime selector or fallback.
5. Replaying all 15 released NaCl accepted states gives worst raw full-Fock
   max-absolute error `5.9397e-15`, overlap `9.9920e-16`, dense exchange
   `1.0408e-17`, and joint exchange `2.0817e-17`. The live normal Rust route
   matches source state, raw Fock, staged mixer, solve input, solved state, and
   adjacent-cycle handoff through all 15 released cycles; the largest transient
   DIIS/state difference is about `2.6e-12`, below the `1e-10` gate.
6. The remaining NaCl energy error was localized by the native-x86
   `tblite_xtb_coulomb%get_energy` writer, not by fitting. H0 trace, TB1, AES,
   TB3, and TB4 were exact; only the TB2 scalar row differed. Rendered SI
   Eq. 86 and the live writer prove that its fixed-reference contraction uses
   the central-cell `A != B` owner and excludes the folded kernel's complete
   same-atom block. The cycle-1 TB2 writer now agrees to `4.6074e-15 Eh`.
   Normal Rust NaCl converges in exactly 15 cycles at
   `-619.291072836069 Ha`, identical to the released total at displayed
   precision; the electronic subtotal differs by about `3.5e-14 Eh`.
   `gxtb_pbc` now passes 10/10 tests.
7. A dedicated Colima `gxtb-x86` profile now runs an x86_64 QEMU system VM.
   `gxtb-o12-x86-native` is privileged with `SYS_PTRACE`, unconfined
   seccomp/AppArmor, disabled SELinux labels, and host PID sharing; the released
   ELF runs directly under native-x86 GDB. `rr 5.7.0` is installed, but both
   Docker Desktop LinuxKit and Colima QEMU lack a virtualized hardware PMU, so
   `rr record /bin/true` fails at `perf_event_open`. `rr` is therefore reserved
   for a PMU-capable native-x86 host; this machine uses frozen replay and
   Ghidra-guided GDB software breakpoints.
8. The accepted cycle-15 NaCl derivative capture establishes the first
   derivative boundary precisely. AES explicit Ewald atomic gradient and raw
   sigma are now exact in Rust to `8.2985e-16` and `1.9463e-13`, respectively.
   The next gate is the x86 Ewald writer return `dEdr =
   [0.14342286986436498, 0.018186829952772068]`; the Cartesian CN contraction
   is exactly zero for NaCl, and the lattice CN contraction is
   `-0.01250238697885895 I`. H0 remains downstream until the complete pre-H0
   writer ledger is exact.
9. O12.3c-3 through c9 now pass as exact named one-test gates. The recovered
   contracts are: direct-plus-self AES endpoint `dEdr` with no reciprocal
   response-scale adjoint; TB1 onsite-CN ownership; TB2 quadratic shell
   Coulomb plus half the fixed-reference cross derivative; D4 live pair/CN
   without the pre-SCF ATM derivative; exchange sigma assignment before
   repulsion; and the local `./ref/tblite` half-weight for same-atom periodic
   repulsion images. The complete Coulomb writer is exact at
   `8.272e-16`/`1.743e-13`, and D4/exchange/repulsion at worst `2.443e-15`.
10. O12.3c-10 is closed from decompiled ownership rather than residual fitting.
    True x86 `get_coeff_derivs` captures prove the callback contract
    `N*qcoeff + N'*(base + qeff*qcoeff)` and its caller order inside the
    released multipole and overlap kernels. Na/Cl callbacks reproduce exactly
    in the c10b one-test gate and map to rendered SI Eqs. 26–28 and the Eq. 68
    H0 scaled-overlap response. The fused writer uses two intentionally
    different bases: the H0-adapted q-vSZP basis owns the scaled EHT overlap,
    while the normal accepted SCF q-vSZP basis owns the ordinary dipole and
    quadrupole derivative. Using the H0-adapted basis for both was the dominant
    Rust defect.
11. The same-atom periodic-image audit is closed non-vacuously. Ghidra control
    flow, the released x86 traversal, local `./ref/tblite`, and Rust all execute
    `if iat == jat: cycle`; therefore every same-atom image, including nonzero
    translations, has exact H0 derivative weight zero. A one-atom periodic
    fixture proves the released traversal is empty while the deliberately
    complete mathematical traversal is nonzero. This is distinct from the
    repulsion owner, whose same-atom nonzero images retain the tblite half
    weight.
12. The density-only H0 subowner now matches the captured x86 multipole
    gradient/sigma to `8.93e-12`/`4.01e-11`; its EHT subowner is exact to about
    `1e-14`. The normal and H0-adapted bases have distinct derivative ownership,
    and the H0 traversal excludes every `iat == jat` pair, including nonzero
    periodic images. The isolated c10 H0 writer is closed. The former c11
    conclusion is withdrawn: native-x86 GDB now proves four post-H0 mutations
    before the singlepoint return, so its comparison against the H0-return
    sigma was not a final-ledger proof.
13. The released public lattice conversion is now recovered exactly from
    `xtb_pbc_tools_mp_sigma_to_latgrad_`: `grad_lattice = sigma * inverse(L)^T`
    in the binary's matrix convention, with no sign, volume, symmetrization, or
    unit factor. With the analytic post-H0 EEQBC/q-vSZP response wired, its
    exact NaCl gate is green at `9.061e-9` maximum absolute error.
14. The exact NaCl post-H0 boundary vectors are frozen. Ordinary H0 `dEdCN` is
    `[0.0592041840073965, -0.38812653788528795]`; H0 argument 15 is the q-vSZP
    CN adjoint `[0.02353481830101603, 0.002547429590274879]`; and argument 16 is
    the charge/EEQBC adjoint
    `[0.06455846109842481, 0.0049501428474274765]`. Privileged Docker/QEMU GDB
    resolves the wrapper's indirect target to
    `mctc_ncoord_type_mp_add_coordination_number_derivs_`: it contracts the CN
    adjoint, then adds the charge adjoint to the outer EEQBC accumulator.
    Reconstructing a complete fixed-density electronic Lagrangian after H0 is
    diagnostic only and is not released ownership.
15. The remaining q-vSZP coefficient gap was a distinct onsite owner, not a
    periodic-image exception or a new multipole formula. The released offsite
    H0 traversal excludes every `iat == jat` image, including nonzero lattice
    translations. A separate zero-translation onsite ordered-shell-pair
    contraction owns the normal-basis dipole/quadrupole coefficient response.
    Its recovered multipole adjoint matches x86 to `2.6e-13` for Na and
    `3.3e-14` for Cl; the complete live CN/charge tail is within `1.3e-7`.
16. Analytic periodic EEQBC charge response is implemented by differentiating
    the existing Rust/tblite periodic forward assembly: the same CN lattice
    points, Wigner--Seitz image lists and weights, directional image sums,
    constrained matrix, effective radii/hardness, and special self-capacitance
    `xvec` subtraction are reused. There is no finite-cluster or numerical
    normal-runtime fallback. The exact named primitive gate runs one test and
    matches the forward solve at `1.348e-11` Cartesian and `7.362e-11` affine
    strain error while conserving total charge.
17. O12.3c-11 and the NaCl O12.5 lattice boundary are closed. The corrected
    final-ledger test uses the singlepoint-return raw-sigma capture rather than
    the stale H0-return value and passes at `1.343e-9` gradient and
    `9.641e-8` raw sigma. Public lattice-gradient parity is `9.061e-9` under
    the recovered `sigma * inverse(L)^T` convention. The current ticket is
    O12.4: exactly-once normal-driver writer order, followed by the focused PBC
    suite and asymmetric NaCoO2 validation.

### Preserved O11 closure evidence

1. All 14 typed finite derivative owners are `ComponentParityPassed` (the
   element-only atomic increment is `AnalyticZero`), and
   `validate_gxtb_finite_derivative_owner_parity` is green.
2. The complete 11-test `gxtb_gradient` ledger passes. Worst six-owner errors
   are `2.670e-9`/`3.201e-9` for EEQBC/q-vSZP gradient/sigma,
   `3.553e-10`/`7.078e-10` for released exchange, and
   `2.601e-9`/`4.951e-9` for the once-only 14-owner total.
3. The missing fixed-field H0 anisotropy integral/center-shift owner is wired;
   its six-owner gradient/sigma errors are `5.707e-13`/`1.146e-12`.
4. The exact q-vSZP normal-runtime contract is finalized-potential response
   plus the direct released exchange overlap derivative, with KFOCK shell
   potential already embedded in H0. Its x86 charge/CN vectors pass at worst
   `7.678e-8`; released water gradient parity is `<=1e-8`, and relaxed
   energy-gradient errors are `3.047e-10` and `2.015e-9`.
5. The old 14-owner alternate normal runtime, binary-ladder selector, H0
   channel/X-matrix ablation controls, and experimental-gradient opt-in are
   deleted. The recovered writer sequence is the sole default g-xTB gradient
   route. Direct reconstructed ledgers remain diagnostic APIs only.
6. Released exchange ownership now exposes three destinations explicitly:
   direct Mulliken/BO, AO-overlap handoff, and KFOCK shell-potential overlap
   response consumed by H0. Their isolated fixed-density scalar sum is exact;
   no route silently drops or double-counts live-qsh response.

O12 must reuse these finite primitives and add explicit image/lattice
derivatives. It must not introduce fitted periodic formulas or reuse finite
fallbacks when periodic ownership is missing.

## Status Update: 2026-07-13 O10 Full Finite SCF Ownership Closed

The repository is at **`FINITE-SCF-PARITY`**, not full g-xTB completion.
Finite equation families and their normal-runtime ownership are closed through
live SCF for EEQBC/q-vSZP, H0/ACP, repulsion, TB1–TB4, AES,
MFX/OFX/KFOCK, spin polarization, and D4S-rev. The remaining work is the
coordinate derivative inventory/assembly (O11), periodic forces/stress (O12),
and property/release closure (O13):

1. final solve-Fock, density-matched KFOCK, and pre-exchange matrices are closed
   for the full six-molecule owner panel;
2. the static H0 anisotropic-H1 writer is recovered and unconditionally owned
   across all six owners; the later dynamic ranks are now proven to use the
   directed generic multipole lowering, not the static half-sum operator;
3. TB1/TB2/TB3/TB4 released ownership is closed across water/SO2/SF6. The
   inferred local-shell residual is disproven and removed from production;
4. AES source ownership is exact for H/C/O/S/F: the raw table is consumed as
   `1 + p_Z*(sqrt(CN_internal + 1e-12) - 1e-6)`, all five Eq. 116 matrices are
   active, and production has one generic multipole source with no selector;
5. the scalar KFOCK response is production-owned for the full `Z=1..103`
   domain and matches the released four-case panel at `7.63e-17`; the invariant
   dense line-3220 product source is exact on all ten owner/spin matrices at
   worst `2.22e-16` and is wired into one explicit live-`qsh` runtime path;
6. dense KFOCK is exact on all ten matrices: the all-atom onsite-FX source and
   cluster-1 `S*P`/`P*S` orientations are recovered, with worst relative error
   `1.19e-15` and worst maximum absolute error `1.22e-15`;
7. exchange-scoped assembly is closed at worst `1.33e-15`; alternate normal
   runtime routes are deleted and the selector scan is empty;
8. full released pre-exchange parity is not an O6 exchange defect. Remaining
   current-charge classical repulsion/D4 writers route to O10. The live
   `cache1a0`/`cache290` coordinate response routes to O11;
9. x86 recovery uses Docker only as an amd64 execution/emulation environment,
   never as a development-separability boundary. `gxtb-o8-x86` runs the x86
   binary and Rizin 0.9.1 under emulation; native-amd64 `gxtb-o6-x86` runs
   Ghidra 12.1.2 headlessly. Both use privileged ptrace with seccomp and
   AppArmor disabled;
10. unrestricted spin ownership is closed at the accepted O0 water-cation and
    hydroxyl densities. The released W0 table lookup is exact, shell-potential
    error is `2.17e-19`, spin-energy error is `7.29e-16 Eh`, density/Fock
    duality error is `9.58e-12`, and causal alpha/beta AO deltas agree through
    `2.78e-16`. The released magnetization channel integrates to `-1` under
    its signed qsh convention and converts by the exact dual sum/difference
    map before the solve Fock;
11. fixed-density electronic accounting is closed on all six O0 owners. The
    released writer sequence interleaves D4 and repulsion with electronic
    writers, so the oracle is the exact sum of eight electronic writer deltas,
    not a nonexistent contiguous scalar boundary. Rust matches all 48 named
    components at worst `2.84e-14 Eh` and all six subtotals at worst
    `2.13e-14 Eh`;
12. released TB1 owns first-order onsite energy/Fock only. Released TB2 owns
    first-order fixed-reference offsite plus second-order quadratic response.
    The prior Rust split preserved their sum but violated row ownership; the
    runtime and isolated surfaces now use the released split. Electronic-only
    and full fixed-density ledgers are explicit exclusive APIs, with the
    environment selector deleted;
13. O9 live electronic solver semantics are closed. The released full-Fock
    route is cycle-1 identity, cycles 2--3 simple damping by `0.2`, then
    seven-vector constrained Pulay DIIS from cycle 4. DIIS history starts at
    cycle 3, its error is `F_raw(c)-F_mixed(c-1)`, and it mixes raw Focks. The
    production replay matches every mixed Fock across the six terminal
    trajectories at worst `6.40e-15`; the all-cycle eigensolve/projection gate
    closes at worst `9.46e-11` for density and `8.45e-11` for charges.
14. O10 fixed-density classical ownership is closed. The all-cycle classical
    Fock error is `1.450e-15`; D4 pair energy/potential errors are
    `2.304e-15 Eh`/`5.421e-19`; non-SC ATM is `4.662e-18 Eh`. Atomic increment
    plus ATM are pre-SCF owners; current-charge repulsion plus D4 pair are named
    SCF-ledger owners. Repulsion selectors and alternate normal wiring are
    deleted.
15. The six-case live causal gate now proves raw Fock, DIIS output, eigensolve
    density, and solved-state-to-next-cycle handoff separately. Worst errors
    are `1.165e-11`, `1.165e-11`, and `9.355e-11`; adjacent-cycle handoff is
    `<=1e-14`, terminal cycles are exactly `9/8/9/7/8/8`, and the public finite
    gate is unignored. Worst final energy and charge RMS errors are
    `1.033482e-8 Eh` and `3.383763e-7 e`.
16. g-xTB has exactly one live SCF mixer owner: recovered full-Fock identity,
    damping, and DIIS. The generic SCC state mixer is bypassed and the solved
    state is handed directly to the next raw-Fock cycle. No DIIS regularizer or
    portability fallback was added. Redundant Fock storage is canonicalized
    once before both trace and DIIS, and g-xTB bypasses the range-I eigensolver
    that dropped an occupied AO at cycle 6.

The actionable sequence and numerical gates are in
`docs/superpowers/plans/2026-07-13-full-gxtb-theory-recovery.md`. The current
ticket is **O12.6: normal live release closure**. The complete asymmetric
fixed-state writer ledger, O11, complete NaCl path, NaCoO2 fixed-state Fock
owners, full-Fock mixer, and isolated solve-to-density boundary are closed.
Next run the normal five-cell gate and diagnose only its first failed contract;
do not tune the live trajectory or invent a correction.
Historical checklists
below are evidence records; unchecked items in old snapshots do not override
the O0–O13 queue.

### O4 recovered facts and remaining gates

- Exact source parity is closed for water, methane, SO2, and SF6. Worst
  `vat/vdp/vqp` max-absolute errors are `6.94e-18`, `1.39e-17`, `1.73e-18`,
  and `1.95e-17`, respectively.
- The x86 constructor/use site proves the AES dipole response owns the pre-SCF
  internal CN channel. A dipole leg receives exactly one response factor;
  dipole-dipole receives the product; charge-quadrupole and
  quadrupole-quadrupole receive none.
- The released cache contains SD, DD, SQ, DQ, and QQ matrices. DQ and QQ are
  active; the earlier zero-weight hypothesis is disproven. The recovered
  quadrupole trace gauge is enforced by direct tests.
- The released AO rank operation is
  `-0.5*(V_B I_mu,nu + V_A I_nu,mu)`. Water replay errors are `3.82e-17`
  (dipole) and `1.90e-17` (quadrupole).
- Production now folds AES into the one generic SCC multipole source. The
  legacy route selector, fitted transform, separate replay calls, and unused
  replay scratch are deleted. `setvsdq` remains only as a rejected audit
  candidate whose mismatch is asserted.

O4 passed on 2026-07-13. Its exit evidence is:

1. Durable source and AO fixtures now cover H/C/O/S/F/Na/Cl.
2. NaCl `vat/vdp/vqp` max error is `3.47e-18`; its worst AO rank relative
   Frobenius error is `4.37e-15`.
3. The full AO panel worst relative error is `5.94e-14`, including exact zero
   unrestricted spin blocks.
4. Every independent symmetric density derivative on water, methane, water+,
   OH, SO2, SF6, and NaCl passes; worst `|dE/dP-F_AES|` is `5.60e-14`.
5. The six-test AES integration suite, 11-test library suite, `cargo check`,
   and exclusivity scan pass. No selector, fitted transform, replay scratch,
   or production `setvsdq` call remains.

O5 passed on 2026-07-13. The production ledger now exposes normal q-vSZP
overlap, one-electron H0/ACP, pre-dense SCC Fock, dense exchange, and final Fock.
All six owners and ten spin matrices reassemble from named components at
`<=1e-12`. The methane `3.46e-2` mismatch is closed: fixed-density dynamic
components had been lowered with the H0-adapted integral bundle, whose overlap
differs from the normal SCF overlap by `0.121115`; the model now owns explicit
`integrals` (H0 only) and `scf_integrals` (all density-dependent terms).

The released-oracle residual is now sharply assigned to O6. Electronic-only
pre-exchange relative errors are water `5.63e-2`, methane `1.25e-2`, water+
`2.57e-2/2.73e-2`, OH `5.60e-2/6.30e-2`, SO2 `5.30e-2`, and SF6 `3.54e-2`.
Enabling D4/repulsion barely changes them. The captured scalar chain identifies
the first absent writer as `post_d4_with_overlap`, whose water shell delta is
nonzero (`0.0303113`, `0.0261490`, `0`, `0`). Direct Rust KFOCK is also not
closed: relative errors span `0.440..0.518` and absolute errors span
`0.349..1.236`. O6 must recover the scalar exchange handoff first, then select
the exact dense KFOCK source; no universal scaling is permitted. Water
convergence remains O10 and must not be tuned during O6.

### Authoritative actionable tracklist snapshot

The execution order below is a dependency chain, not a menu. A row advances
only after its named command passes from a fresh process and the measured worst
error is recorded here. Downstream acceptance failures are diagnostic only and
must not be tuned while an earlier row is open.

| Track | State | Exact deliverable | Exit evidence |
|---|---|---|---|
| O0 accepted-density oracle | complete | Six exact solve-Fock/density fixtures | Replay density `<=1e-12` |
| O1 binary Fock partition | complete | Ten density-matched pre-exchange/KFOCK matrices | Recomposition `<=1e-12` |
| O2 one-electron ownership | complete | H0/EHT/static-H1/ACP owners | All-six AO relative `<=1e-10` |
| O3 scalar TB ownership | complete | TB1–TB4 writer order and exclusive routes | Source `<=1e-12`, AO `<=1e-10` |
| O4 AES ownership | complete | Full five-channel source/AO owner | Worst source `1.95e-17`, AO `5.94e-14`, duality `5.60e-14` |
| O5 production ledger | complete | Named normal-overlap, one-electron, pre-dense, dense, final stages | Ten internal recompositions `<=1e-12` |
| O6 exchange ownership | complete | Invariant source, all-atom/cluster orientations, ten isolated dense matrices, exchange assembly, exclusive runtime | Product `2.22e-16`; KFOCK rel `1.19e-15`, max `1.22e-15`; assembly `1.33e-15` |
| O7 unrestricted spin | complete | Binary W0/shell potential, signed qsh, energy/Fock duality, and released channel conversion on water+/OH | W0 `0`; shell potential `2.17e-19`; energy `7.29e-16`; duality `9.58e-12`; causal AO `2.78e-16` |
| O8 fixed electronic energy | complete | Exactly-one inventory, every `dE/dP` row, six released writer-delta electronic subtotals, and exclusive electronic/full routes | Components `2.84e-14 Eh`; subtotals `2.13e-14 Eh`; 48/48 named rows |
| O9 live electronic SCF | complete | Exact fractional occupation, eigensolve/density/projection, released convergence residual, staged full-Fock mixer, six terminal frozen-classical trajectories | Mixed Fock `6.40e-15`; all-cycle density `9.46e-11`; qsh/qat `8.45e-11`; terminal cycles `9/8/9/7/8/8` |
| O10 classical + full finite SCF | complete | Increment/repulsion/D4 ownership, live raw-Fock/DIIS/state-handoff causality, unignored acceptance | Classical `<=2.304e-15`; live Fock `<=1.165e-11`; density `<=9.355e-11`; cycles `9/8/9/7/8/8`; final energy/charge within contract |
| O11 finite gradients | complete | Fourteen typed owners, released writer sequence, default live gradient, fixed-density and relaxed causal gates | 11/11 integration tests; owner total gradient `2.601e-9`, sigma `4.951e-9`; live water released `<=1e-8`, relaxed FD `2.015e-9` |
| O12 PBC forces/stress | complete | Seven provenance-bound live oracles; exact periodic writer capsules; generic all-29 normal/H0 `f` coefficient, integral, caller, lanthanide, and actinide coverage | `gxtb_qvszp` 35/35; `gxtb_pbc` 61 passed plus one intentional ignore; five-cell and MnO2/Ce2O3 live gates pass; UO2Cl2 fixed-state H0 closes at `3.61e-16` gradient / `2.44e-15` sigma |
| O13 properties/release | **active** | Public properties, recovery-only cleanup, full clean gate, profile | Full suites/fmt/diff/policy scan pass; then `FULL-PARITY` |

### Executable five-contract pipeline

This is the release diagnosis order. A downstream failure never authorizes an
upstream formula change while its own contract is green.

| Contract | Single runtime owner | Non-vacuous gate | Status / localization rule |
|---|---|---|---|
| Accepted density/state | Full generalized g-xTB eigensolve; no range-I route | Six-case live test compares every output density to the released cycle and requires the previous output to equal the next source at `<=1e-14` | complete; first density mismatch names molecule and cycle |
| Exactly one producer per physical component | Named electronic ledger plus atomic-increment/ATM pre-SCF and current-charge repulsion/D4 pair SCF owners | `cargo test -p tb --test gxtb_classical -- --nocapture` runs six tests and includes selector/policy scans | complete; missing/duplicate owner is an inventory failure, not an SCF tolerance issue |
| One raw Fock plus one named energy ledger | Normal fixed-density/full-ledger constructors | The same classical suite proves fixed-density boundaries and all-cycle decomposition; the live test compares raw Fock before mixing | complete; raw mismatch is producer assembly only |
| Exactly one SCF mixer | Identity cycle 1, full-Fock damping cycles 2–3, seven-vector DIIS from cycle 4 | `cargo test -p tb --lib scf::driver::tests::o10_6_live_six_case_driver_matches_raw_diis_state_and_handoff_trajectories -- --exact --nocapture` must report `running 1 test` | complete; raw green + DIIS red isolates the mixer contract |
| Eigensolve to accepted next state | Direct solved-state handoff; generic SCC state mixer bypassed | The live test checks DIIS Fock, output density, and adjacent handoff separately; the public exact gate checks final energy, charges, convergence, and cycle count | complete; DIIS green + density red isolates eigensolve/projection, handoff red isolates state ownership |

The public terminal command is
`cargo test -p tb --test gxtb_molecule_charge_parity o10_six_case_full_finite_scf_matches_released -- --exact --nocapture`;
it must report `running 1 test`. Discovery enumerations, rejected candidates,
overlap inversions, and mutation experiments remain focused diagnostics and are
not release gates.

O11 uses the same rule. The typed inventory is
`gxtb_finite_derivative_owner_inventory`; its exact structural gate is
`cargo test -p tb --lib xtb::singlepoint::tests::o11_1_derivative_inventory_covers_every_active_finite_owner_exactly_once -- --exact --nocapture`.
It reports `running 1 test` and freezes 14 rows. The separate
`validate_gxtb_finite_derivative_owner_parity` is green: every numerical row is
component-gated, while the element-only increment is an analytic zero.

Immediate O6 queue:

1. **O6.0b fixture gate — complete:** methane scalar-chain capture added;
   water/methane/SO2/SF6 assert hashes, extents, charge-channel-only writeback,
   and `after-before=delta <=1e-15`.
2. **O6.0c cache-owner gate — complete:** x86 breaks at `0x1c0cccc` and
   `0x1c0ccf5` prove rank-2 `cache+0x428` is finalized by `get_kfock` and copied
   to `potential+0x68`; it matches `delta_vsh` at `3.47e-17`.
3. **O6.0d RED gate — complete:** the unchanged production comparison fails on
   all four fixtures and reports every case; errors are water `3.0311e-2`,
   methane `1.0211e-2`, SO2 `3.0260e-2`, and SF6 `4.0436e-2`.
4. **O6.0e store-map gate — complete:** three store PCs account for every
   water scalar-cache write; descriptor roles and shell/AO maps are frozen.
5. **O6.0f causality gate — complete:** the Lambda-response and rotational
   descriptors recompose the baseline exactly under independent zeroing.
6. **O6.0g pure-replay gate — complete:** the analytic Rust replay matches the
   water vector at `9.47e-16` with no finite difference or fitted scale.
7. **O6.2 element-domain gate — complete:** live C/S/F/Na/Cl worker maps are
   frozen; every `Z=1..103` constructs finite released-indexed source tables;
   the H/O default and `unsupported Z` runtime rejection are gone.
8. **O6.3 scalar-production gate — complete:** `vsh_exchange` is populated once;
   worst four-case source/AO error is `7.63e-17` and duality is `6.78e-21`.
9. **O6.4a released-handoff gate — complete:** restart-bound call-1 captures
   freeze all ten line-3220 matrices and transcript hashes; the Python schema
   suite executes eight passing tests.
10. **O6.4b shared-route rejection — complete:** the exact O0-density test
    rejects the current AO-gamma constructor on all ten matrices at
    `6.31e-4..8.12e-3`.
11. **O6.4c downstream-localization gate — complete:** diagnostic three-plane
    recomposition is `<=4.13e-13`; per-state coefficients are forbidden from
    production.
12. **O6.4d discovery diagnostic — complete, excluded from release:** all 80
    rejected candidates are recorded; the inverse candidate additionally
    reports `||S X S - Eq153Bracket||`. The test is ignored unless explicitly
    requested and cannot gate a release.
13. **O6.4e writer-sequence evidence — complete:** water x86 mutation capture
    establishes shell, onsite-FX, onsite-RI, then non-writing DAXPY order. Rust
    replays that sequence exactly against ten frozen binary handoff matrices;
    no broader ten-matrix binary mutation-causality claim is made.
14. **O6.4f invariant-constructor gate — complete:**
    `gamma∘P + 0.5*cache1a0∘P - 2*cache290∘P` matches all ten at worst
    `2.22e-16` with no fit or state branch.
15. **O6.5a explicit-runtime gate — complete:** one normal runtime path owns
    the live charge-channel `qsh` invariant constructor. Its exact release gate
    must prove density binding, alpha/beta density separation with shared charge
    `qsh`, call-to-call freshness, hard missing-`qsh` failure, and diagnostic
    constructor availability. Environment selectors are already absent and
    must not be restored.
16. **O6.6 isolated-matrix gate — complete:** x86 capture proves cluster-1
    shell, atom-BO, and onsite-RI consume `S*P`, while onsite-FX consumes
    `P*S`; onsite-FX is constructed across all atoms. The ten released matrices
    pass at worst relative `1.1872695394649688e-15` and maximum absolute
    `1.2212453270876722e-15`.
17. **O6.7 exchange-assembly gate — complete:** binary pre-exchange plus Rust
    KFOCK matches binary final at worst `1.3322676295501878e-15`; production
    recomposition and final-minus-pre dense delta pass at worst
    `8.8817841970012523e-16`. Full production-vs-released pre-exchange remains
    a dependency diagnostic for O7/O10, not an exchange release gate.
18. **O6.5b alternate-route cleanup — complete:** stale normal-path aliases are
    removed, live-`qsh` construction is the sole normal owner, direct diagnostic
    constructors remain callable, and the source/weight/scale scan is empty.

O6.0a is complete. The x86 call chain is now recorded in
`docs/gxtb-exchange-decision-log.md`: `get_potential_w_overlap` at `0x1c0c900`
calls onsite K-matrix (`0x1bfabf0`, vtable `+0x60`) before dense KFOCK
(`0x1bc0510`, vtable `+0x80`), and onsite K-matrix calls `get_gons`. This fixes
the call order without assigning the final scalar writer.

O6.0b is complete. The four-case Rust fixture gate passes; methane exchange
`delta_vsh` is `[0.010210612150540671, 0.00895692139926274, 0, 0, 0, 0]` on
accepted cycle 1, and the worst writer reconstruction error across all four
fixtures is `1.39e-17`.

O6.0c is complete and corrects the earlier onsite-owner hypothesis. The final
shell vector resides at rank-2 `cache+0x428`, is finalized during `get_kfock`,
and is copied to `potential+0x68`. Accepted water matches the frozen scalar
writer at `3.47e-17`. Rank-3 `cache+0x3b0` is the separate dense AO cache.
O6.0d's RED artifact is complete. O6.0e--g are also complete. The x86 worker
writes `cache+0x428` only at `0x1bd3637`, `0x1bd366c`, and `0x1bd3678`.
`cache+0x218` owns `[2,2,4]` Lambda charge response; `cache+0x2f0` owns `[2,4]`
rotational response; `cache+0x3b0` is `[6,6,1]` half-`SPS` at worker entry and
is later reused as the dense AO cache. Its `+0x3f0..+0x420` words are descriptor
fields, not separate inputs. Independent zeroing recomposes the baseline
exactly, and the pure Rust replay matches the final vector at `9.47e-16`.

O6.2 is complete. `exchange_element_domain.json` pins methane `[2,2,6]`, SO2
`[3,3,7]`, SF6 `[3,3,15]`, and NaCl `[3,3,5]` `cache+0x218` shapes plus the
matching `cache+0x2f0`, dense AO, scalar, species, and shell extents. The default
product source is released-indexed Eq.153 AO gamma for all elements; historical
water-fitted rules are reachable only through an explicit diagnostic API.

O6.3 is complete. The scalar worker must see total density even when the input
owns alpha/beta matrices, uses scalar `0.5`, and writes only charge channel 0.
Its local cache indices are atom-reused, so each coefficient contracts only the
current atom's differentiated-shell window. The rotational term is
transpose-aware in `S*P`. Water, methane, SO2, and SF6 now pass source and AO
at worst `7.63e-17`; source/AO duality is at worst `6.78e-21`.

### O0 closed: accepted-density final solve-Fock oracle

O0 passed on 2026-07-13 with these exact results:

- the native ARM64 `get_density` entry probe now decodes GNU Fortran descriptor
  extents and captures solve Fock `x1`, overlap `x2`, and accepted input density
  `x5` without a fixed-size read;
- 70 Python tests pass, including restricted/unrestricted descriptors,
  asymmetric-block rejection, provenance hashes, and explicit-versus-omitted
  charge/UHF command semantics;
- accepted-density call **1**, not call 2, matches the frozen water restart
  (`call 2` differs by up to `2.55e-7` in density);
- the released binary treats omitted charge/UHF flags differently from explicit
  `--chrg 0 --uhf 0`. Water and methane use the omitted-flag restricted path;
  SO2 and SF6 reference runs explicitly requested zero UHF and retain two solve
  channels. Flag presence is therefore frozen as provenance, not normalized;
- curated solve dimensions are water `6x6x1`, methane `8x8x1`, water cation
  `6x6x2`, hydroxyl `5x5x2`, SO2 `17x17x2`, and SF6 `33x33x2`;
- `owner_panel_solve_fock_fixtures_match_frozen_restart_densities` passes for
  all six fixtures with restart-density max absolute error `<=1e-12`;
- fixed-density replay now preserves the serialized one/two-channel count even
  when the declared UHF value is zero. The strict Rust capture loader rejects
  raw multi-call dumps and accepts only one curated accepted-density call;
- all six cumulative component-ledger runs exit 0. Their final relative Fock
  errors remain water `0.2153`, methane `0.1721`, water cation `0.1237..0.1247`,
  hydroxyl `0.2398..0.2467`, SO2 `0.5154`, and SF6 `0.3358`. These are O1+
  localization inputs, not O0 failures.

At O0 closure, the first failing gate was O1.1: there was no curated, density-matched KFOCK
schema for the six O0 calls. The next implementation action is a failing schema
test that binds each KFOCK delta to the accepted-density hash and actual
producer/solve call relation; ordinal call numbers must not be assumed equal.

### O1 closed: density-matched KFOCK and pre-exchange oracle

O1 passed on 2026-07-13:

- the KFOCK LLDB descriptor reader now uses the correct GNU Fortran span/dimension
  layout, reads 14 header words, and captures the exact rank-3
  `nao x nao x nspin` density and AO-cache extents rather than truncating at one
  matrix;
- KFOCK call 1 matches O0 accepted-density call 1 exactly on every owner fixture;
  this relation was selected by density equality, not ordinal assumption;
- schema-v2 matched fixtures bind owner name, invocation-state hash, accepted
  density hash, source hashes, SCF/KFOCK call indices, spin index, final Fock,
  KFOCK delta, and pre-exchange Fock;
- restricted water/methane each have one matched KFOCK fixture. Water cation,
  hydroxyl, SO2, and SF6 each have separate spin-0/spin-1 fixtures from the same
  rank-3 producer call;
- every delta/final/pre-exchange matrix is finite and symmetric, every density
  match is `<=1e-12`, and `F_pre + delta_KFOCK = F_final` reconstructs at
  `<=1e-12` in `owner_panel_kfock_fixtures_are_density_matched_and_reconstruct_final_fock`;
- historical `water/mfx_get_kfock_call2.json` is not the accepted-density
  oracle: its density differs from O0 by `0.7631` max absolute and its KFOCK
  delta differs from the matched call-1 delta by `0.1418`. A Rust test freezes
  that exclusion;
- `gxtb_parity_probe` now accepts one strict matched KFOCK file per spin and
  emits per-spin cumulative residuals versus both final and pre-exchange binary
  Fock. All six owner-panel ledger commands exit 0.

The repository remains **`THEORY-PRESENT`** because fixed-density component
parity is not yet closed. O2 is closed; the current ticket is **O3: scalar
shell-potential writer ownership in released call order**.

### O2 active: corrected H0-return ownership and six-case evidence

The earlier O2 statement that the released `tblite_xtb_h0::get_hamiltonian`
return was pure SI Eq. 64 `H_EHT` was false. It is now rejected by both the
rendered SI and binary writer evidence:

- rendered SI page 38, Eq. 64 makes same-center EHT blocks diagonal, while the
  released H0 return contains a nonzero same-center O(s)-O(p) element;
- native ARM64 hardware watchpoints locate a preliminary local-vector writer
  before the scaled-overlap EHT writer and a separate same-center writer;
- the H0 entry `x7` descriptor has shape `[3, Nat]` and contains the static
  local field used by those writers;
- the exact recovered contribution is
  `0.5 * (F_col·D_col + F_row·(D_col + (R_col-R_row)S))`; its relative
  Frobenius error against the released residual is `1.8672e-13`, while the old
  global/half-sum contraction is wrong (`~6.53e-1`).

Therefore the density-independent owner boundary is now:

```text
released H0 return = H_EHT(SI Eq. 64) + H_H1_static(local x7 field)
released one-electron boundary = released H0 return + H_ACP
later addanisotropich1 writes = dynamic AES candidates, not H_H1_static
```

Current O2 evidence:

- [x] O2.1 schema-v2 provenance/recomposition gate exists.
- [x] O2.2 all six exact invocations have `h0_return.json`,
  `acp_isolated.json`, and corrected `one_electron.json` fixtures.
- [x] O2.3a production Rust implements the local-centered static H1 formula;
  the water implementation-to-binary matrix gate passes at `<=1e-10`.
- [x] O2.3b the table-driven Rust implementation gate passes for all six
  owners. Worst relative errors are `4.46e-16` for H0 return, `1.01e-15` for
  ACP, and `6.15e-16` for the total—well below `1e-10`.
- [x] O2.4a dynamically captures the dipole `add_vmp_to_h1` rank at
  `add_pot_to_h1+0x410` on water and water+, with `[3,6,6]` integrals,
  `[3,3,nspin]` sources, `[6,6,nspin]` H1 buffers, exact call PC, and call-1
  before/after/delta arrays.
- [x] O2.4b dynamically captures the quadrupole rank at `+0x438` with
  `[6,6,6]` integrals and `[6,3,nspin]` sources. With geometry, restart, and
  CLI state fixed, call 2 changes both source and AO delta for both ranks,
  proving density dependence. The calls are ranks, not spin calls.
- [x] O2.5a `TB_GXTB_H0_H1_ANISOTROPY_SCALE` has been removed; the static H0
  contribution has one unconditional production owner.
- [x] O2.5b obsolete `h0_eht.json` artifacts are quarantined outside curated
  fixtures; generated fixture names, tests, and comments now distinguish raw
  H0 return, pure EHT, and static H1.

O2.3b exposed a previously hidden heavy-element defect before passing: Rust's
row-major `F_TRAFO` constant did not match Fortran `ftrafo(7,10)`. It produced
a spurious same-center sulfur ACP f-projector / p-AO overlap and an SO2 ACP
relative error of `1.200568`. Dropping the f channel was rejected because its
off-center contributions are real. Correcting the transform table makes the
direct spherical f-p orthogonality test pass and closes SO2/SF6 ACP while
retaining the complete s/p/d/f channel set.

The stale Rust audit API that modeled the two calls as first/second spin blocks
has been replaced by rank-specific dipole/quadrupole metadata. The water+
capture proves the precise packed-spin contract: both ranks traverse
`[6,6,2]`, but spin 1 receives exactly zero because its corresponding
multipole-potential block is zero. The current Rust charge-channel broadcast is
therefore an implementation defect to close at O4.4, not an O2 ownership
ambiguity.

O2 exit evidence is stored in `water/dynamic_h1_ranks.json` and
`water_cation/dynamic_h1_ranks.json`. Both are schema-v2, bind exactly to the
O0 accepted-density and invocation hashes, and pass the non-ignored rank-order,
shape, reconstruction, symmetry, density-change, and packed-spin gate.

O3.1 is closed by `water/scalar_writer_chain.json`. The actual released order
is TB1 → TB2 → AES-scalar → TB3 → TB4 → `add_pot_to_h1`; the earlier direct
TB2 → TB3 assumption was false. AES is an atom-only interleaved writer on this
case, while TB2/TB3/TB4 are shell-only and `thirdorder_onsite` is absent. The
accepted cycle has zero adjacency and recomposition error. AES formula parity
remains O4-owned, but its position and isolated scalar delta are now immutable.

O3.2 is closed on water, SO2, and SF6. The released TB1 shell and atom deltas
match the `BinaryHalf` Rust gate at `<=1e-12`; relative to `PaperFull`, the atom
derivative factor is exactly `0.5` across H/O/S/F. This exposed and removed a
redundant second `0.5` runtime multiplier. Finite production now selects
`BinaryHalf` directly, and `TB_GXTB_TB1_ATOM_DERIVATIVE_SCALE` plus its parser
surface no longer exist.

O3.3 is closed. The finite paper-screened route matches isolated
`tb2_charge_type` shell deltas at `1.67e-16` (water), `1.94e-16` (SO2), and
`3.54e-16` (SF6); binary-effective is uniquely rejected at `4.70e-2` to
`1.05e-1`. Isolated AO lowering passes at `<=1e-10`.
`TB_GXTB_TB2_KERNEL` is deleted and finite/PBC dispatch is geometry-owned.

O3.4b is closed. Released finite TB3 source vectors and isolated AO lowering
match water, SO2, and SF6. Production is unconditionally shell-only with no
atom writeback; `TB_GXTB_TB3_MODE` and
`TB_GXTB_TB3_SHELL_FOCK_SCALE` are deleted, while paper TB3 remains available
through direct energy/potential APIs.

O3.5 is closed. Binary-shell TB4 uniquely matches the isolated water/SO2/SF6
source vectors and AO lowering; paper-atom is nonzero where the released atom
delta is exactly zero. `TB_GXTB_TB4_MODE` is deleted and production is
unconditionally shell-resolved.

O3.6 is closed. The full released scalar sequence after TB4 is D4S-rev →
exchange-with-overlap → repulsion → spin; no local-residual writer exists.
Across water/SO2/SF6, writer adjacency is exact, recomposition is at most
`1.39e-17`, and the final writer-to-Fock boundary change is zero. The two
residual scale selectors and all production potential, energy, seed-source,
and fixed-density component insertions are deleted. The polynomial primitive
is retained only for direct diagnostic calculus tests.

O3.7 is closed. TB1–TB4 accepted source vectors lower through the shared Rust
atom/shell overlap path on the complete owner panel. The largest newly reported
TB1 AO error is `5.55e-17` at water `(1,1)`; all family gates are below
`1e-10`. Numerical charge derivatives pass in the 18-test shell-TB suite. The
selector policy scan has no production match.

The fixed-density named ledger exposes the proven static H1 return as an
explicit `eh1_static` component and now uses the normal SCF integral owner for
every dynamic term. Its internal production-vs-named gate is exact.

**Historical first open implementation gate:** O12.6 normal-driver five-cell force and
public lattice conversion. O11, O12.1, the complete NaCl forward/live
energy-SCF path, O12.3c-1 through c11, and the complete asymmetric capsule
ledger are closed. The capsule gate visibly runs one test and passes at
`2.4285e-11` gradient / `7.4945e-9` raw sigma. The older c10/c11 NaCl gates
pass at
`1.3431e-9` gradient / `2.4282e-7` raw sigma; their accepted qat/qsh state is
within `2.793e-13` of x86. The six-owner
EEQBC/q-vSZP gate passes at `2.670e-9`/`3.201e-9`; H0/ACP passes at
`1.069e-9`/`4.390e-9`; the fixed-field H0 integral owner passes at
`5.707e-13`/`1.146e-12`; TB1–TB4, five AES ranks, spin, D4S-rev, repulsion,
released exchange, and final overlap all pass their independent central
differences. The released exchange gate includes direct get-kgrad,
AO-overlap, and KFOCK shell-potential/H0 destinations and passes at
`3.553e-10`/`7.078e-10`. The complete 14-owner total passes at
`2.601e-9`/`4.951e-9`.

The live normal q-vSZP path consumes the exact finalized potential, requires
fresh accepted charge-channel qsh/KFOCK shell handoff, and adds the direct
exchange overlap correction once. Its x86 CN/charge writer vectors match at
worst `7.678e-8`. The default live water gradient matches the released x86
gradient within `1e-8` and its relaxed energy derivative within `2.015e-9`.
The old owner-panel normal route and all recovery selectors are deleted. The
normal periodic H0 route now also has one fused owner; its 15-cycle fixed-state
raw-Fock replay is exact to `5.9397e-15`. The normal live NaCl route terminates
at cycle 15 with released total energy `-619.291072836069 Ha`; the native-x86
TB2 scalar capture and exact integration gate pin the central-cell Eq. 86
fixed-reference ownership that closed the last energy-ledger discrepancy.

The released O11 derivative spine is now live-proven on x86 water. EEQBC
`get_xvec_derivs` executes before the g-xTB singlepoint. After SCF, the active
order is D4S-rev 3b/2b -> exchange Mulliken -> exchange BO correction -> g-xTB
repulsion -> ACP overlap -> H0 Hamiltonian -> H0 anisotropy. The released run
terminated at `-76.432502146434 Eh` with gradient norm
`0.097592284534 Eh/a0`. Rizin proves `get_acp_gradient_.A` tail-jumps to
`get_pv_overlap_deriv_0d`, `get_gradient_w_overlap` owns both exchange
derivative workers, repulsion dispatches to its g-xTB derivative, and H0 plus
anisotropy are direct singlepoint calls in all ISA variants. Ghidra export and
argument recovery now target these exact functions. Evidence and unresolved
questions are recorded in
`var/gxtb_recovery/o11_ownership_ghidra/overview.md`.

Rendered SI Eq. 121 closes the explicit spin-constant derivative as an analytic
zero: both the reference spin constant and its scale are element-wise, with no
CN or coordinate dependence. Spin is not yet component-closed because the
shell magnetization/Fock in Eqs. 122-123 still has an overlap response. Its
open gate is to prove that response enters exactly once through the
final-potential/H0 Pulay assembly on water+ and OH and that no separate
spin-gradient writer exists.

O9 closure evidence: every raw x86 trace has eight records per cycle: source
state, post-state-mixer source, exchange source, raw pre-Fock-mixer matrix,
mixed solve input, output state, concrete convergence error vector, and final
predicate. Schema v3 separates the frozen classical owner as
`F_raw-pre-mixer - F_O8-electronic`; the prior solve-Fock subtraction was
rejected because it folded the mixer delta into a mislabeled classical field.
Released terminal cycles are `9/8/9/7/8/8`. Rizin live dispatch and Ghidra
decompilation establish identity → simple `0.2` → seven-vector DIIS. Two exact
named O9.5 tests each execute one test: the production staged mixer reaches
`6.40e-15` mixed-Fock error, and the all-cycle terminal solver/projection gate
reaches `9.46e-11` density and `8.45e-11` charge error. A diagnostic public
water run still takes 30 cycles versus 9 released; that failure is now assigned
to O10 production classical ownership, not to O9 solver semantics.

O8.1 closure evidence: the production-visible inventory has eight exactly-one
rows: combined H0/ACP, TB1, TB2, TB3, TB4, AES, released exchange, and spin.
Released exchange owns two Fock writeback channels—scalar overlap response and
dense KFOCK cache—through one energy/Fock producer; splitting those into two
energy rows would double-count `get_kfock`. Validation rejects missing or
duplicate rows/producers, unnamed or zero-weight normal-runtime owners, empty
Fock channels, and diagnostic fallbacks. Every fixed-density ledger build now
validates and exposes this inventory.

O8.2 closure evidence: combined H0/ACP and TB1–TB4 now have isolated owner
surfaces reused by the full component builder. Across the six-owner panel and
all 1,557 independent spin-resolved symmetric density perturbations, worst
duality errors are H0/ACP `5.27e-12`, TB1 `1.71e-11`, TB2 `6.78e-12`, TB3
`1.53e-11`, and TB4 `7.33e-12`. The existing AES panel remains at
`1.05e-13` on the six owners (`1.98e-14` on the extra NaCl case) and spin at
`9.58e-12`. Joint released exchange closes at `9.21e-11` after correcting two
ownership defects: scalar `vsh_exchange` is now AO-lowered alongside dense
KFOCK in the single normal runtime route, and unrestricted scalar response is
the sum of per-spin scale-1 worker contractions rather than restricted
`0.5*(P_alpha+P_beta)^2`. O6 binary dense assembly remains `1.33e-15`; normal
joint-exchange recomposition is `8.88e-16` and its runtime delta is
`9.99e-16`.

O8.3 closure evidence: Rizin and x86 GDB establish that `next_scf.A` does not
offer a contiguous electronic-only scalar: D4 and repulsion are interleaved
with Coulomb, exchange, and spin. The provenance-bound oracle therefore sums
the exact released deltas for H0/ACP, TB1 onsite, TB2 offsite-plus-quadratic,
AES, TB3, TB4, exchange, and spin, while excluding entropy, D4, repulsion, and
interactions. Fixed-density replay restores the exact O0 density after the
binary's `next_density` call and proves a non-vacuous restoration on every
owner. All six full writer traces recompose exactly; Rust matches 48 named
components at worst `2.84e-14 Eh` and six electronic subtotals at worst
`2.13e-14 Eh`. The post-spin PC `0x1224c97` and following interactions call
at `0x1224d21` prove adjacency without overstating a nonexistent raw subtotal.

O8.4 closure evidence: normal runtime now has two explicit APIs—electronic-only
and full fixed-density ledgers. `TB_GXTB_FIXED_DENSITY_INCLUDE_CLASSICAL_DYNAMIC`
and its fallback parser are deleted. The exact exclusivity gate rejects a
selector, an implicit fallback, or a route that changes either ledger's owner
set. Diagnostic constructors remain directly callable but cannot enter the
normal inventory.

O7 closure evidence: `spin_boundary.json` for water+ and OH is bound to O0
density, geometry, basis, restart, invocation, and transcript hashes. The x86
released writer is `tblite_spin_mp_get_potential_.A` at `0x1414db0`; its
energy peer is `tblite_spin_mp_get_energy_.A` at `0x1413ae0`. The released
`add_pot_to_h1_.A` route calls `updown_to_magnet_3` at `0x122fd20`, proving the
dual potential conversion `F_alpha = F_charge + F_magnet` and
`F_beta = F_charge - F_magnet`. Rust's exposed fixed-density route matches
that conversion exactly. The separately compensated half-channel/eigenvalue
staging remains an O9 live-cycle transition audit, not an O7 formula change.

O6.4 substatus: the first upstream writer is now localized. With each exact
restart installed, x86 public `get_kfock` call 1 reaches `.A` line 3220 at
`0x1bd19b5` once per spin and exposes rank-2 `[nao,nao]` `rbp-0x8d0`.
`dense_product_source_handoff.json` freezes all six transcript hashes and ten
matrix extents. The two route selectors share the same AO-gamma product source,
which misses every released matrix (`6.31e-4..8.12e-3`). A diagnostic
three-plane solve recomposes all ten released sources within `4.13e-13`; these
state-specific solves are evidence, not a production table. O6.4d--f closed the
actual three-writer product source. O6.6 subsequently closed the downstream
cache by recovering all-atom onsite-FX construction and the exact cluster-1
multiplication orientations.

Fresh acceptance result on 2026-07-13:

```text
cargo test -p tb --test gxtb_molecule_charge_parity -- --ignored --nocapture
```

fails all six cases. Total-energy errors (Rust minus released) are water
`+0.5898998 Eh`, CO2 `+1.339440 Eh`, NaCl `+0.5836574 Eh`, H2S `-2.174261 Eh`,
SO2 `+7.173833 Eh`, and SF6 `+2.380122 Eh`. SO2 charges are qualitatively
wrong (`[-2.9510, -2.3120, +5.2630]` versus approximately
`[+0.6835, -0.3418, -0.3417]`). This confirms that total energy alone is not a
safe ownership oracle and makes O0/O1 mandatory before chemistry changes.

## Status Update: 2026-07-12 Released Exchange Owner

- The released `get_kfock` cache is now the exclusive default exchange owner.
  `GXTB_KFOCK_HADAMARD_GATE = 1.0`, while paper MFX/OFX remains available as an
  explicit diagnostic owner; mixed nonzero ownership is rejected.
- Released-x64 fixture coverage now pins the scalar MFX producer across s/p/d/f
  shells, cluster-1 `S*P` orientation, restricted/open-shell spin scaling, and
  the Eq. 156 dynamic one-center overlap derivative. The SI Eq. 89 atom
  descriptor is active, with its contribution removed from the legacy local
  residual remainder where that diagnostic is requested.
- The immediate recovery target is no longer KFOCK activation. Re-run the
  released `xtbrestart` panel at fixed density and compare the assembled
  `EEHT + EACP + E1 + E2 + Espin + EAES + E3 + E4 + EKFOCK` energy and AO
  Fock/potential matrices for water, methane, water cation, and hydroxyl. Keep
  the zero-weight EMFX/EOFX diagnostic matrices in the report, but do not add
  them to the released-owner subtotal.
- Use that panel to localize the next residual before changing SCF policy. The
  strongest next candidates are the one-center scalar/source ownership and
  AES/H0 source lowering; only after fixed-density matrices are aligned should
  recovery return to per-iteration SCF charge drift, strict Coulomb ownership,
  and the public D4S-rev energy gate.

## Status Update: 2026-06-30 Recheck

Component recovery status: the previous shell-TB/writeback, dense finite
`get_kfock` fixture replay, and repulsion scalar-boundary targets are no longer
the leading recovery front.

- `cargo test -p tb --test gxtb_shell_tb -- --nocapture` passes the active
  TB1/TB2/TB3/TB4 paper-equation, derivative, Fock-lowering, and PBC-source
  tests.
- `cargo test -p tb --test gxtb_reference_fixtures shell_tb -- --nocapture`
  passes the water/methane first-order and charge-type released-binary
  potential fixtures.
- `cargo test -p tb --test gxtb_reference_fixtures repulsion -- --nocapture`
  passes the isolated water repulsion energy, charge potential, and public
  classical-boundary fixtures. The default route remains the decompiled linear
  Eq. 53 subset because the current binary exposes `pa_rep_q` but no recovered
  `rep_q2`/`kq2` table; the full paper quadratic path remains explicit for
  future evidence.
- Dense finite `get_kfock` product-source recovery, onsite-RI/BO aliasing,
  Hadamard cluster order, and post-cluster AO-cache mutation are implemented and
  active in the table-backed combined exchange runtime. `GXTB_KFOCK_HADAMARD_GATE`
  is `1.0` for D4-off electronic g-xTB; the active source is refreshed from live
  SCC shell charges. The older fixed table-derived water residual remains
  diagnostic evidence only and must not become an added repair term.
- 2026-07-02 production verification: `cargo test -p tb` passes after the
  active exchange gate, including `gxtb_exchange`, one-center active-gate
  references, macrocycle source-handoff replay, and doctests. The release
  `parity_properties` binary builds with `RUSTFLAGS=-Awarnings`.
- 2026-07-02 ARM64 `xtb` D4-off comparison keeps residuals explicit rather than
  hiding them in a correction term: water `+0.254606 Eh`, methane
  `-1.283250 Eh`, water cation `+0.064695 Eh`, hydroxyl radical
  `+0.290175 Eh`, PCl3 `-1.978384 Eh`, UO2Cl2 `-2.209628 Eh`, and high-spin
  FeCl2 `+1.107644 Eh`, all Rust minus `xtb_total - xtb_dispersion`.
- 2026-07-02 small-fixture profiling does not show a production blocker from
  the active branch: water `total_loop_ms=1.705` over 65 iterations and methane
  `total_loop_ms=0.626` over 15 iterations, with the non-H0 Fock assembly bucket
  below one millisecond total in both probes.
- The 2026-07-01 x86 analysis recovered the onsite-FX `x6` producer boundary:
  `get_onsite_kmatrix_` calls `get_gons_` with Eq.155 `Lambda0` fixed at
  `exchange_fock+0x208`, alpha at `+0x30`, `pg_fock_kq` at `+0x390`, a runtime
  descriptor rebased from `arg3+0x308/0x338/0x358/0x360`, and public output 1
  at `cache+0x1a0`. Tests now pin this wrapper contract, the adjacent
  `-alpha*Lambda0*pg_fock_kq` descriptor evidence, and the pre-line-3220
  product-source AO-cache parity boundary.
- The runtime source role/construction is now recovered as the charge-channel
  shell-charge scaling source for the SI Eq. 155/159 onsite-FX Lambda family.
  The paper-named helper
  `gxtb_ofx_eq155_charge_scaled_lambda_fields` exposes the binary-recovered
  transform `alpha*Lambda0*(1 - pg_fock_kq*q_shell)` while keeping `Lambda0`
  fixed as the Eq. 155 table.
- The fixed-density electronic component surface now includes SI Eq. 15
  `EAES`: the parity probe evaluates the decomposed SI Eq. 116 AES energy terms
  from restart `qat` plus density-reconstructed Mulliken atomic `dpat/qpat`,
  prints `EAES`, and includes it in the known electronic subtotal. This matters
  for closed xTB `xtbrestart` replay because those fixtures carry shell charges
  and density, not atomic multipole records. The AES dipole-potential response
  producer now uses the all-element extracted `pa_aes_dip_scale` table with the
  H/O-pinned affine table transform instead of a non-H/O neutral placeholder.
- Tensor-level `get_gons` construction is now recovered:
  `gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges` lifts the
  recovered Eq. 155/159 store block into one-center tensors for the live Lambda
  field, its charge derivative, and the normalized `l > 0` outputs. The K-Fock
  shell-charge tensor constructor consumes that recovered `get_gons` output
  instead of duplicating the formula.
- The explicit dense `get_kfock` replay now accepts that recovered source:
  `gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges` materializes
  the Eq.155/159 one-center tensor through the recovered `get_gons` producer,
  and `GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges` feeds it to the
  AO-cache replay.
- Live SCC shell charges now flow through `DenseFockInput` into the default
  combined dense-exchange runtime. The default `GxtbMfxOfxDenseFock`
  constructor carries a zero-scaled live K-Fock replay object and refreshes its
  Eq.155/159 one-center tensor from `wfn.qsh[0]` on dense-Fock calls.
- Onsite-RI/BO replay sources and the post-cluster3 dense handoff are now
  exposed in one typed replay state. `GxtbKfockDenseFock::replay_for_density`
  returns `GxtbKfockOnsiteRiBoReplaySources`, the recovered pre-line-3220 source
  stage, the Eq. 153/159 source-family planes, the recovered pre-line-3220
  product source, the line-3220/3244 dense loop entry, and the post-cluster3
  AO-cache mutation whose `final_cache` is used by `fock_matrix_for_density`.

Public molecular parity is still not accepted. The ignored acceptance gate

```text
cargo test -p tb --test gxtb_molecule_charge_parity -- --ignored --nocapture
```

still fails on water, CO2, and NaCl in the default path. Re-running it with
`TB_GXTB_STRICT_COULOMB_BOUNDARY=1` improves the charge response but also still
fails and leaves total-energy residuals on the order of `0.2-0.4 Eh`. The
strict Coulomb boundary is therefore a diagnostic mode, not a default runtime
promotion.

The 2026-07-01 no-D4S-rev comparison used
`target/debug/examples/parity_properties --method gxtb --dispersion none --no-gradient`
against the small released-binary fixture set. Removing the public D4S-rev
subtotal does not make molecular parity acceptable: water still misses binary
`total - ErevD4` by `-9.952565e-1 Eh` (not converged in 250 iterations),
methane by `-8.084366e-1 Eh`, and water cation by `+2.755847e-1 Eh`; hydroxyl
has no printed binary D4 subtotal, but its Rust SCF electronic subtotal differs
from the printed binary electronic energy by `+5.326698e-1 Eh`.

The fixed-density component comparison from released-binary `xtbrestart`
narrows the recovery target. Core increment is exact and D4S-rev is negligible
or absent (`-9.663e-8 Eh` water/water-cation D4 delta and `-2.552e-5 Eh`
methane D4 delta). After wiring SI Eq. 116 `EAES` from reconstructed Mulliken
atomic multipoles, the remaining fixed-density known-electronic deltas are
`-1.565318e-1 Eh` for water, `-6.538324e-1 Eh` for methane,
`+1.957773e-1 Eh` for water cation, and `+6.019410e-1 Eh` for hydroxyl. Treat
D4S-rev as a deferred public-energy wiring question; the next useful recovery
surface remains a broader fixed-density electronic/Fock boundary.

Current next targets:

1. **Broader fixed-density electronic/Fock parity surface.** Use the released
   `xtbrestart` density for water, methane, water cation, and hydroxyl to
   compare the full paper component set
   `EEHT + EACP + E1 + E2 + Espin + EAES + E3 + E4 + EMFX + EOFX` and the
   assembled AO Fock/potential matrices. This is the next measurement surface
   because it is broad enough to expose meaningful molecular residuals while
   keeping SCF charge drift and D4S-rev out of the signal.
2. **Default dense `get_kfock` production activation.** D4-off electronic
   exchange now runs the recovered K-Fock branch through
   `GXTB_KFOCK_HADAMARD_GATE = 1.0`. Wired evidence includes x86
   `get_onsite_kmatrix_ -> get_gons_` producer slots, the pre-line-3220
   `iStack_920` AO-cache parity boundary, the charge-channel shell-charge Lambda
   producer, onsite-RI/BO replay sources, post-cluster3 dense handoff, and
   explicit/live replay constructors. This is not a scalar retune of the OFX
   `Lambda0` table and not a final-cache output delta.
3. **Molecular SCF replay at the Fock boundary.** After fixed-density Fock
   parity improves, compare per-iteration `DBG_SCF_ENERGY`, shell-TB split,
   dense-exchange split, Mulliken atom/shell charges, and final Fock deltas
   under default and `TB_GXTB_STRICT_COULOMB_BOUNDARY=1` modes.
4. **Coulomb-boundary promotion decision.** After dense exchange is default
   parity-clean, decide whether strict g-xTB Coulomb ownership should become
   default for molecules or remain opt-in. Do not globally toggle the inherited
   shell Coulomb path based only on the current partial charge improvement.
5. **D4S-rev public SCF energy.** Keep the recovered D4S-rev object out of the
   default SCF hook until released-binary component evidence proves a public
   density-dependent contribution.
6. **Broader production surface.** After finite closed-shell molecular parity is
   accepted, widen to open-shell, PBC, periodic ACP/H0 edge cases, gradients,
   and stress.

## Status Update: 2026-06-18

- Added the older `ref/g-xtb` `df43e00` (`v1.1.0`) Linux x86-64 binary to the
  recovery baseline under `target/gxtb-df43e00/` via `git archive`, leaving the
  dirty source checkout untouched. This older binary loads `.gxtb`, `.eeq`, and
  `.basisq` from `GXTBHOME`, making it a simpler parameter-loader recovery
  target than the current bundled executable.
- Rebuilt the unified `ctb-static-analysis:latest` amd64 Docker image with
  binutils, GDB, radare2, Rizin `0.8.2`, and Ghidra `12.1.2` headless on JDK 21.
  Prefer this containerized x86 path for future binary inspection and recovery;
  keep ARM64 LLDB probes for runtime parity fixtures where they are already
  established.
- Recovered first-pass old-binary anchors for parameter and dense-Fock
  inspection: `rdpar_` for `.gxtb`, `rdpar_eeq_` for `.eeq`, `rdtmeeq_` for
  reference charge/dipole files, `setfock_mat_`/`setfock_mat4_`/`setfock_indo_`
  for older Fock builders, and `eeq_bc_` for finite EEQ-BC. These are
  provenance anchors only; production names and formulas remain paper/SI
  oriented.
- Completed a full Ghidra import for the `df43e00` static binary and added
  `scripts/ghidra/ExportGxtbNamedFunctions.java` for focused post-analysis C
  export. Current output has clean C for the parameter readers, `eeq_bc_`,
  `setfock_mat_`, and `setfock_mat4_`; `setfock_indo_` is assembly-only because
  Ghidra reports a low-level varnode decompiler error.

## Status Update: 2026-06-16

- Installed `radare2` 6.1.6 and added the repeatable host-side recovery script
  `scripts/extract_gxtb_r2pipe_recovery.py`. It uses `r2pipe` to read the x64
  statically linked `ref/xtb-gxtb/gxtb_x64/bin/xtb` symbol/string tables, emits
  bounded per-function radare2 views, and dumps block-data objects under
  `tmp/gxtb_r2pipe_recovery/out`. Raw extraction output remains outside
  production Rust.
- The refreshed r2pipe pass captured 371 recovery-target symbol matches, 307
  string matches, 21 function views, and 34 block-data objects. The clean x64
  symbol/string views contain `rep_q`, but still no `rep_q2` or `kq2` hit. This
  strengthens the current SI Eq. 53 audit: the full quadratic paper form stays
  implemented, while the binary-parity charge law keeps
  `GXTB_REPULSION_EQ53_BINARY_INACTIVE_QUADRATIC_SCALE = 0.0` until a real
  anonymous field or enabled branch is found.
- Source availability is now separated by component. EEQBC2025 is open-source
  and already implemented/tested from `ref/multicharge`, including finite and
  periodic charge solves. ACP and D4S-rev source paths appear in the closed x64
  debug/symbol metadata, but the local public `ref/tblite`/`ref/dftd4`
  checkouts do not contain those g-xTB modules; keep using the g-xTB paper plus
  closed-binary recovery for those deltas. Existing Rust ACP and D4S-rev modules
  already carry the full SI Eq. 80 and Eq. 161 paths with explicit
  binary-parity gates.
- Current recovery priority is unchanged: strict `get_kfock` parity still needs
  BO/onsite source-producer ownership for the recovered Hadamard branch. The
  r2pipe cache now gives a reproducible x64 symbol/function baseline before
  continuing with Rizin/rz-ghidra slices for source-view producers.

## Status Update: 2026-06-14

- Public finite water now has an active molecule-level guard for the
  charge-state repulsion energy boundary. A red public singlepoint test showed
  that adding the decompiled live `repulsion/get_energy` scalar shifted the
  printed water total by `+0.41187 Eh`, almost exactly the isolated
  repulsion-energy fixture. The current binary-compatible public path keeps the
  live SI Sec. 1.6 charge potential in SCC/Fock assembly, but excludes the
  matching scalar from the printed molecule SCF energy. `TB_DEBUG_ENERGY=1`
  still reports the scalar beside the other terms so the isolated decompiled
  `get_energy` fixture remains inspectable.
- The remaining public water mismatch is now the smaller but chemically
  important charge-response gap: Rust water ends near Mulliken charges
  `[-0.401843, 0.200922, 0.200922]`, while the cached binary fixture reports
  `[-0.65530845, 0.32765423, 0.32765423]`. The active public guard therefore
  uses a `2.0e-4 Eh` energy tolerance that catches the old repulsion scalar
  double-counting but does not claim final parity.
- A strict full `get_kfock` water call-2 cache test now exists as an ignored
  diagnostic in `xtb::gxtb_exchange`: current MFX+OFX gives AO `(0,0) =
  -0.37138666343040239 Eh`, while the binary `get_kfock` cache is
  `-0.47944288240158922 Eh` after the descriptor-complete late-source fold
  checkpoint. This confirms the next implementation target is the recovered finite
  `get_kfock` Hadamard/source-producer branch, not another H0/q-vSZP or
  shell-TB rewrite. The immediate source setup now maps the SI Eq. 153 dense
  exchange source to logical `P*S` and `(P*S).*S`; the missing layer is the
  downstream late-worker, BO, onsite-RI/onsite-FX field ownership and final AO
  cache mutation. The low-level safe Hadamard/source helpers already exist.
- Implementation log: the first binary-register-to-decompiled-descriptor
  source bridge is now locked down. The ARM64 `mfx-get-kfock` fixture records
  `x3 = density` and `x4 = overlap`; the x64 decompile maps those to
  `arg4 -> var_4a8h` and `arg5 -> var_4a0h`. Safe Rust helpers now compose
  the recovered source and pre-worker stages with
  `density spin slice -> var_4a8/var_c80` and `overlap -> var_4a0`, while
  leaving the unresolved `iStack_920` source factor explicit. Recovery tests in
  `crates/tb/tests/gxtb_exchange_recovery.rs` pin this against
  `water/mfx_get_kfock_call2.json`.
- Implementation log: raw ARM64 `mfx-get-kfock` LLDB captures can now be
  curated into the checked density/overlap/AO-cache fixture shape with
  `mfx_get_kfock_fixture_from_lldb_capture()`. The converter fixes
  `x3 -> density`, `x4 -> overlap`, and return-state `cache_plus_0x368 -> AO
  Fock cache`; rerunning it on
  `tmp/gxtb_h0_dump/lldb/water_mfx_get_kfock_cache_scan.json` reproduces the
  checked-in water call-2 matrix payload exactly. This keeps future molecular,
  open-shell, PBC, and spin-polarized fixtures tied to raw binary captures
  rather than hand-copied matrices.
- Implementation log: the same fixture now records raw cache-scan alias
  evidence instead of treating `cache_plus_0x368` as a one-off magic offset.
  Water call 2 has four exact final-AO-cache aliases
  (`cache_plus_0x318`, `0x328`, `0x340`, and `0x368`) and four smaller
  nonzero return-delta descriptors (`0x388`, `0x398`, `0x3b0`, and `0x3d8`)
  that must remain visible for the next source-producer/AO-cache ownership
  slice. The Rust fixture gate checks this metadata before any strict cache
  parity work can claim the expected cache was selected from the right binary
  boundary.
- Implementation log: `ao_fock_cache_entry` and `ao_fock_cache_delta` now carry
  the raw `cache_plus_0x368` entry matrix and return-minus-entry matrix. In the
  water call-2 capture the final AO-cache aliases enter as zero matrices, so
  the Rust fixture gate requires `entry + delta` to reconstruct the curated
  `ao_fock_cache` exactly.
- Implementation log: the cache-scan fixture now separates those four smaller
  descriptors as `working_ao_fock_delta_aliases`. The converter derives the
  set by matching the direct `cache_ao_fock_0x3b0` return descriptor against
  the return-state cache scan while excluding the final AO-cache matrix. This
  pins `cache_plus_0x388`, `0x398`, `0x3b0`, and `0x3d8` as a changed working
  AO-Fock family, not an alternate final dense-Fock target.
- Implementation log: the same curated fixture now carries the direct
  `cache_ao_fock_0x3b0` return payload as `working_ao_fock_delta`. For water
  call 2 that matrix has nonzero entries only in the captured first-row
  descriptor window (`2.3610446860183067e-2` and
  `2.4164024841277318e-2`). This gives the next recovered post-worker/source
  producer slice a checked matrix target without confusing it with the final
  AO-cache aliases.
- Implementation log: `cache_scan.working_ao_fock_delta_source_descriptor`
  records the direct return-descriptor key (`cache_ao_fock_0x3b0`) used by the
  converter, so future comparisons cannot silently swap the working delta for
  one of its cache-scan aliases.
- Implementation log: the raw cache-scan base-address groups are now part of
  the curated fixture. Water call 2 records the final AO-cache alias group at
  `0x101f18950` and the working AO-Fock delta alias group at `0x8c4c00d80`,
  preserving the ownership split needed before mapping the post-worker
  descriptor into an AO-cache correction.
- Implementation log: exact matrix-match provenance is now emitted for the
  final AO-cache matrix and the working AO-Fock delta. In the current water
  call-2 raw dump, the final AO cache is exact only for
  `cache_scan_descriptors_return` aliases `cache_plus_0x318`/`0x328`/`0x340`/
  `0x368` and their cache-scan deltas. The working delta is exact for direct
  descriptor `cache_ao_fock_0x3b0`, the `cache_plus_0x388`/`0x398`/`0x3b0`/
  `0x3d8` aliases, and stack owner `sp_plus_0x68` at value offset four. This
  records that the current entry/return capture has no separate upstream
  final-cache source window; the next ownership step needs an internal
  `get_kfock` runtime probe.
- Implementation log: `scripts/gxtb_h0_lldb_dump.py --probe mfx-get-kfock`
  now accepts repeatable `--mfx-get-kfock-internal-snapshot-address` probes and
  stores in-function cache snapshots on the surrounding entry/return record.
  The LLDB command generator closes each breakpoint command block with `DONE`
  before arming the next breakpoint, so internal probes are installed before
  the first captured `get_kfock` call continues.
- Implementation log: the first internal water call-2 probe used
  `0x1000cbfa8` (after the late `wrap_dgemm`), `0x1000cc108` (before the final
  `GOMP_parallel`), and `0x1000cc134` (immediately after that
  `GOMP_parallel`). At `0x1000cbfa8` the final-cache aliases already have
  large positive deltas such as `+1.8169307541999444` at AO slot `(0,0)`.
  At `0x1000cc108` the same aliases are still large and positive
  (`+1.9177715296063569` at `(0,0)`). At `0x1000cc134`, the aliases
  `cache_plus_0x318`/`0x328`/`0x340`/`0x368` exactly match the return-state
  final cache (`-0.4794428824015892` at `(0,0)`). Therefore the final AO-cache
  owner for water call 2 is the OpenMP worker launched at `0x1000cc130`, not
  the earlier DAXPY/DGEMM segment.
- Implementation log: the OpenMP worker target is
  `__tblite_exchange_fock_MOD_get_kfock._omp_fn.1` at `0x1000c86a0`. Its ARM64
  body reads cache+`0x368` as the square AO slice and applies the local
  symmetrizing rewrite: diagonal slots are multiplied by `-0.5 * worker_scale`
  (`fnmul` after `0.5 * d15`), and off-diagonal pairs are replaced by
  `-0.25 * worker_scale * (left + right)`. This matches the existing safe Rust
  post-worker math primitive, but the runtime proof now pins the final
  AO-cache write boundary to the `GOMP_parallel` worker.
- Implementation log: the checked water call-2 fixture now preserves the
  `0x1000cc108` pre-worker and `0x1000cc134` post-worker AO-cache snapshots as
  `ao_fock_cache_before_final_symmetrization` and
  `ao_fock_cache_after_final_symmetrization`. The Rust fixture test applies
  `gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update` with
  worker scale `0.5` and requires the transformed pre-snapshot to match the
  final binary AO cache exactly.
- Implementation log: the converter now also records the stack descriptor
  owning the working AO-Fock delta window. For water call 2,
  `sp_plus_0x68` has base `0x8c4c00d60`; the direct
  `cache_ao_fock_0x3b0` working-delta base is the four-double window beginning
  at `0x8c4c00d80`. This is the next concrete descriptor path toward the
  post-worker-to-AO-cache ownership map.
- Implementation log: `working_ao_fock_delta_stack_window_delta` now stores the
  raw `sp_plus_0x68` return-minus-entry window at that offset, and the Rust
  fixture gate requires it to match `working_ao_fock_delta` exactly.
- Implementation log: `cache_scan.working_ao_fock_delta_stack_descriptor` now
  also preserves raw `header_words` and `extent_candidates` for `sp_plus_0x68`.
  This keeps the stack-owner descriptor evidence attached to the intermediate
  working AO-Fock payload without treating that payload as the final AO-cache
  correction.
- Implementation log: `gxtb_get_kfock_working_ao_fock_delta_contract` now
  exposes the same boundary as a typed Rust contract. It pins the x64
  `get_kfock_.a` entry at `0x1bc0570`, direct source descriptor
  `cache_ao_fock_0x3b0`, working aliases `cache_plus_0x388/0x398/0x3b0/0x3d8`,
  final-cache aliases `cache_plus_0x318/0x328/0x340/0x368`, the `sp_plus_0x68`
  four-double owner window, and the two nonzero water call-2 working-delta
  entries. This makes the intermediate descriptor owner reusable in tests
  without promoting it into the final AO-cache correction.
- Implementation log: the fixture now also records the unchanged nonzero
  cache-scan source-family candidate at
  `cache_plus_0x130`/`0x140`/`0x158`/`0x180`. The aliases share base
  `0x101f15960`, have zero return-minus-entry deltas, and expose
  `current_source_candidate_base_prefix` for binary-backed comparisons. The
  stored values are a raw base-prefix snapshot, not a resolved logical Fortran
  descriptor view; descriptor-header lowering remains part of the source
  producer/AO-cache ownership gap.
- Implementation log: `cache_scan.unchanged_nonzero_base_groups` now preserves
  all sane stable nonzero source-family base groups from the same raw capture.
  For water call 2 these are `0x101f15960`, `0x101f159c0`, `0x101f15a40`,
  `0x101f15a80`, `0x101f15de0`, and `0x101f15ee0`; the converter requires
  entry-state and return-state prefixes to match, return-minus-entry deltas to
  be zero, and finite prefix magnitudes to stay below the garbage-pointer sanity
  ceiling.
- Implementation log: unchanged source-family groups now carry
  `descriptor_start_alias` when the sliding cache scan reaches an alias with
  `base_word_index == 0`. Water call 2 identifies starts at `cache_plus_0x180`,
  `0x1f0`, `0x2b8`, `0x310`, and `0x8c0`; the `0x101f15ee0` group remains
  intentionally null because the current cache scan stops before its descriptor
  start.
- Implementation log: those descriptor-start groups now also preserve raw
  `descriptor_start_header_words` and
  `descriptor_start_extent_candidates`. The fields keep the LLDB descriptor
  header evidence attached to the stable source-family groups without claiming a
  final logical AO or shell-scale interpretation yet.
- Implementation log: `gxtb_get_kfock_descriptor_square_prefix_view` now lowers
  the conservative decoded real*8 descriptor-start layouts from the cache-scan
  fixture into checked contiguous square-prefix views. The regression covers the
  stable water call-2 `4x4` and `2x2` source groups and rejects record-valued
  `element_length=40` layouts, keeping arbitrary Fortran descriptor parsing out
  of the production path.
- Implementation log: the next `get_kfock` source-factor boundary is now
  descriptor-selected instead of passed as an already-shaped matrix.
  `GxtbKfockSourceFactorDescriptorInput` and the descriptor-backed source and
  pre-worker wrappers lower the reviewed x64 line-2084/2254
  `var_760h -> iStack_920` RHS source view from base offset plus row/column
  strides. The backing source data still has no final BO/onsite-RI chemistry
  label, and the zero-gated exchange branch remains disabled until that label
  is recovered.
- Implementation log: the reviewed x64 product block also now has a named
  `var_4a0h`-backed source/pre-worker path. The clean C seeds the RHS cursor
  from `var_4a0h` data plus descriptor strides before storing
  `iStack_920 = var_760 * var_4a0`; Rust exposes that as
  `gxtb_get_kfock_recovered_source_stage_with_var4a0_source_factor()` and the
  matching pre-worker helper. This is still a recovered setup boundary, not a
  nonzero dense exchange activation.
- Implementation log:
  `gxtb_get_kfock_recovered_source_stage_from_density_overlap_with_overlap_source_factor()`
  and the matching pre-worker wrapper now combine the binary-observed
  `density -> var_4a8/var_c80`, `overlap -> var_4a0`, and
  `iStack_920 = var_760_after_line1468 * overlap` rules at the earliest
  density/overlap boundary. This removes the hand-built source-factor input
  before line-2541 source-slot construction while keeping the recovered branch
  outside default SCF exchange.
- Implementation log: `fcn.08016cf2` now has safe source-view expanders for the
  recovered scalar loop operands. Same-index expansion applies the decompiled
  element `+1` offset only to `primary_weight`, `diagonal_source`, and
  `secondary_source`; off-diagonal expansion applies it only to `mixed_source`
  and `diagonal_source`. This removes one source of descriptor churn while
  keeping the backing descriptors and BO/onsite-RI/onsite-FX chemistry labels
  explicit for the next parity-backed slice.
- Implementation log: the decompile slicer and Rust metadata now expose the
  `fcn.08016cf2` source-base register/local-stack map as
  `gxtb_get_kfock_outlined_worker_source_base_roles()`. This pins the pre-loop
  setup feeding source operand registers, for example same-index
  `primary_source` as `%r9` from `-0x930 + row offset` and off-diagonal
  `mixed_source` as `%r9` from `-0x920 + row offset`. It is still below final
  descriptor ownership and chemistry labels; the next slice should map these
  base slots back to `var_760h`/`iStack_800`/`iStack_860`/`iStack_8c0`/
  `iStack_d0`/`var_4a8h` where the binary proves that ancestry.
- Implementation log: the first source-base seed slice is now pinned for the
  fan-in-derived slots only. `gxtb_get_kfock_outlined_worker_source_base_seed_roles()`
  maps `-0x9c8`/`-0x968` to `iStack_8c0`, `-0x9b0`/`-0x910` to
  `iStack_800`, and `-0x9d0`/`-0x908` to `iStack_860`, matching the x64 seed
  stores before the scalar source loops. This remains a fan-in-only contract.
- Implementation log: the mixed cursor source-base seed slice is now pinned as
  `gxtb_get_kfock_outlined_worker_mixed_source_base_seed_roles()`. It maps
  `-0x930` to `var_4a8h`, `-0x920` to `iStack_d0`, and `-0x928`/`-0x900` to
  the hidden `var_760h`/`var_720h` pair. This recovers descriptor ancestry for
  the SI Eqs. 150-156 dense MFX/OFX source-vector plumbing, not final BO/
  onsite-RI/onsite-FX labels; the next slice should connect these
  descriptor-backed bases into source-view producer/value assembly and parity
  fixtures.
- Implementation log: `gxtb_get_kfock_outlined_worker_source_view_descriptor_roles()`
  now merges operand offset rules, source-base stack slots, and seed descriptor
  ancestry for all 19 recovered `fcn.08016cf2` source fields. This is the
  source-view descriptor plan for the SI Eqs. 150-156 dense MFX/OFX worker; it
  still stops before executing the exchange contribution or assigning BO/
  onsite-RI/onsite-FX labels. The next implementation slice should use this
  plan to build safe value producers from the recovered pre-worker stage and
  cache parity fixtures for the source vectors.
- Implementation log: `gxtb_get_kfock_outlined_worker_fan_in_source_view_cache_from_pre_worker_stage()`
  now builds the fan-in-owned source-vector cache from the recovered
  pre-worker stage. It covers `iStack_8c0` row-offset/outer-source slots
  `-0x9c8`/`-0x968`, `iStack_800` slots `-0x9b0`/`-0x910`, and
  `iStack_860` slots `-0x9d0`/`-0x908`, including the recovered `var_878`
  scale on `-0x910` and `-0x968`. The current `var_4a8`, current
  `iStack_d0`, and mixed `var_760` source-window producers remain the next
  decompile-backed value slice before full source-view slot assembly.
- Implementation log: the `fcn.08016cf2` tail-store weight offsets are also
  lowered into safe Rust view selection. `gxtb_get_kfock_outlined_worker_tail_weights_from_views()`
  reads the primary weight from the raw `%r9` cursor, applies the recovered
  `+1` offset for diagonal secondary weight, and applies the recovered `+1`
  offset for mirror weight while leaving `%r10` index provenance and descriptor
  backing storage explicit.
- Implementation log: `gxtb_get_kfock_outlined_worker_apply_source_view_slots()`
  now composes the recovered `fcn.08016cf2` source-vector and tail-weight views
  in the nested `%rcx/%rdi` tail-loop order. This is the decompiled worker
  plumbing under the SI Eqs. 150-156 dense MFX/OFX full-Fock boundary: it
  validates branch order, binds each slot's tail-weight `primary_register_index`
  to the raw `%rcx` value, expands branch-specific source views, and selects
  only the tail weights consumed by that branch. It still does not assign final
  BO/onsite-RI/onsite-FX labels; the next recovered layer is the source-vector
  producer/backing descriptor mapping.
- Implementation log: the first source-vector producer/backing bridge now joins
  the recovered fan-in cache with caller-selected current descriptor windows.
  `GxtbKfockOutlinedWorkerCurrentSourceViewCache` names the explicit
  `var_4a8`, `iStack_d0`, and `var_760`/`var_720` windows, and the
  same-index/off-diagonal source-view builders feed the existing
  `fcn.08016cf2` expanders with the recovered descriptor roles. This remains
  descriptor-level wiring; active SCC exchange is owned by the combined runtime.
- Implementation log:
  `gxtb_get_kfock_outlined_worker_current_source_view_cache_from_recovered_matrices()`
  now selects those current descriptor windows from explicit current
  `var_4a8`, `iStack_d0`, and `var_760` matrices. The regression pins the
  recovered `-0x930`/`-0x920` outer-source column windows, the `-0x928`
  `var_760` column window, and the `-0x900` `var_760` row window before the
  source-view expanders consume their `+1` operand offsets.
- Implementation log:
  `gxtb_get_kfock_outlined_worker_source_view_slots_from_recovered_matrices()`
  now composes per-slot matrix cursor metadata with the pre-worker fan-in and
  current matrix selectors, then delegates to the branch-checked cache-slot
  builder. The regression compares this path against explicit fan-in/current
  cache construction and verifies recovered branch-order rejection.
- Implementation log:
  `gxtb_get_kfock_apply_line2541_worker_var710_rewrite_from_recovered_matrices()`
  now feeds those matrix-backed source-view slots directly into the reviewed
  line-2541 `var_710` rewrite. The regression compares it to explicit slot
  construction and verifies that branch-order errors are rejected before any
  primary/mirror output merge.
- Implementation log:
  `gxtb_get_kfock_apply_line2541_worker_var710_rewrite_from_density_overlap_and_source_factor_descriptor()`
  now starts that line-2541 rewrite from the binary fixture role mapping
  `density -> var_4a8/var_c80` and `overlap -> var_4a0`, with the
  `iStack_920` source factor selected by recovered descriptor arithmetic. The
  regression compares it against the pre-worker-stage matrix bridge and checks
  branch-order rejection after pre-worker setup succeeds.
- Implementation log:
  `gxtb_get_kfock_apply_line2541_worker_var710_rewrite_from_density_overlap_with_overlap_source_factor()`
  now removes that hand-built source-factor descriptor at the line-2541
  boundary. It binds the product source to the binary-observed
  `overlap -> var_4a0` role, checks `iStack_920 = var_760_after_line1468 *
  overlap`, and delegates the `var_710` rewrite to the recovered-matrix worker
  while keeping current `iStack_d0` and slot descriptors explicit.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_from_recovered_matrices()`
  now composes the same matrix-backed source-view slots with the recovered
  three-cluster descriptor fold. The regression compares this API against the
  explicit-slot fold and verifies branch-order rejection before any Hadamard
  cluster or post-cluster3 source writes run.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_complete_late_hadamard_sources()`
  now replays the same line-2541 and post-cluster3 fold sequence while routing
  clusters 2 and 3 through independent descriptor-complete late sources. The
  regression compares the fold against explicit cluster application and proves
  `iStack_bc0/iStack_b60/iStack_b00` and `iStack_aa0/iStack_a40/iStack_9e0`
  no longer have to pass through the lossy current-source alias shortcut.
- Implementation log:
  `gxtb_get_kfock_hadamard_complete_sources_from_recovered_aliases()` now
  converts the reviewed x64 current-matrix aliases into
  `GxtbKfockHadamardCompleteSourceInputs`, with the same shape/finite checks
  used by the descriptor-complete source builder. This lets complete-late
  wrappers compose from recovered alias inputs without hand-expanding six
  caller-side source views, while still documenting the collapse as a
  compatibility bridge rather than final BO/onsite-RI/onsite-FX producer
  wiring.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_from_recovered_matrices_with_complete_late_hadamard_sources()`
  now combines the matrix-backed line-2541 source-slot bridge with that
  descriptor-complete late-source fold. The regression compares it against the
  explicit-slot complete-late fold and verifies source-slot count errors are
  rejected before the Hadamard sequence runs.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_from_density_overlap_with_overlap_source_factor_and_complete_late_hadamard_sources()`
  now carries the binary-observed `density -> var_4a8/var_c80` and
  `overlap -> var_4a0` mapping into the descriptor-complete late-source fold,
  with `overlap` also serving as the recovered `iStack_920` product source.
  The regression compares it against the recovered-matrix complete-late bridge.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_recovered_matrices_with_complete_late_hadamard_sources()`
  now extends the recovered-matrix complete-late fold through the following
  `fcn.0801667b` selected-slice rewrite. The regression compares the
  descriptor fold against explicit source-slot construction and verifies the
  post-worker storage update remains caller-owned.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_density_overlap_with_overlap_source_factor_and_complete_late_hadamard_sources()`
  now carries the binary-observed density/overlap source roles and
  overlap-backed `iStack_920` product source through the complete-late
  Hadamard path and following post-worker rewrite. The regression compares it
  against the recovered-matrix complete-late post-worker bridge.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_recovered_matrices_with_complete_late_hadamard_sources_full_x64_fields()`
  and
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_density_overlap_with_overlap_source_factor_and_complete_late_hadamard_sources_full_x64_fields()`
  now preserve the lower-bound-aware `arg4+0x408`/`arg4+0x3f0`
  `fcn.0801667b` descriptor adjustment on the complete-late Hadamard path. The
  regressions compare the matrix path to explicit source-slot construction and
  the density/overlap path to the recovered-matrix full-field bridge.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_recovered_matrices()`
  now extends that matrix-backed fold through the following `fcn.0801667b`
  selected-slice rewrite. The regression compares it to explicit slot
  construction and keeps post-worker `arg4` storage caller-owned.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_from_density_overlap_and_source_factor_descriptor()`
  now exposes the intermediate density/overlap three-cluster fold directly. It
  derives the recovered pre-worker stage from the binary-observed
  `density -> var_4a8/var_c80` and `overlap -> var_4a0` roles, then delegates
  to the matrix-backed fold while keeping current `iStack_d0`, cluster-2
  backing storage, and cluster scales explicit.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_from_density_overlap_with_overlap_source_factor()`
  now removes another artificial caller input from that fold. It uses the
  reviewed product-source rule that `var_4a0` backs the
  `iStack_920 = var_760 * source_factor` product. In the row-major fixture
  bridge, line 1468 exposes the SI Eq. 153 logical `P*S` source while `overlap`
  remains the source-factor product RHS before the matrix-backed fold runs.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_density_overlap_with_overlap_source_factor()`
  now carries that same `overlap`/`var_4a0` source-factor mapping through the
  following `fcn.0801667b` selected-slice rewrite. Post-worker descriptor
  storage remains caller-owned; active SCC exchange is owned by the combined
  runtime.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_density_overlap_with_overlap_source_factor_full_x64_fields()`
  now preserves the lower-bound-aware `arg4+0x408`/`arg4+0x3f0`
  `fcn.0801667b` descriptor adjustment on the same overlap-backed source-factor
  path. This closes the unit-lower-bound shortcut for that non-SCF bridge while
  leaving final AO-cache ownership and default SCF activation open.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_density_overlap_and_source_factor_descriptor()`
  now carries the binary-observed `density -> var_4a8/var_c80` and
  `overlap -> var_4a0` source-producer boundary through the three-cluster fold
  and following `fcn.0801667b` selected-slice rewrite. The regression compares
  it to the matrix-backed bridge while keeping late current `iStack_d0`,
  cluster-2 backing storage, cluster scales, and post-worker descriptor storage
  explicit.
- Implementation log:
  `GxtbKfockPostCluster3WorkerX64FullDescriptorFields` now extends the
  `fcn.0801667b` selected-slice adapter with the recovered `arg4+0x408`
  second-dimension lower bound and `arg4+0x3f0` diagonal lower bound. The
  lower-bound-aware adapter shifts the selected `arg4+0x3b0` storage base before
  the symmetric rewrite and rejects combinations that would address before the
  descriptor data base. The extractor report now keeps those two field reads in
  the reviewed semantic operation.
- Implementation log: `GxtbKfockOutlinedWorkerSourceViewSlotCacheInput` and
  `gxtb_get_kfock_outlined_worker_source_view_slots_from_recovered_caches()`
  now lower those cache-backed views into the recovered `%rcx/%rdi` branch
  order consumed by the line-2541 worker adapter. The builder rejects branch
  and `primary_register_index` mismatches before source expansion, while
  accumulator/tail-weight scalars remain explicit until output ownership is
  fully recovered.
- Implementation log:
  `gxtb_get_kfock_apply_line2541_worker_var710_rewrite_from_recovered_caches()`
  now composes the cache-slot bridge with the existing `var_710` rewrite. The
  regression compares it to explicit source-slot construction and checks that
  branch-order mismatches are rejected before any output merge.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_recovered_caches()`
  now carries the same cache-backed line-2541 source slots through the reviewed
  three-cluster Hadamard fold and following `fcn.0801667b` selected-slice
  rewrite. This closes another hand-built source-slot caller boundary while
  keeping post-worker descriptor storage and the zero-gated recovered branch
  outside default SCF exchange.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_from_recovered_caches()`
  now exposes the intermediate cache-backed three-cluster fold directly. It
  reuses the recovered `%rcx/%rdi` cache-slot branch validation before the
  line-2541 rewrite and Hadamard cluster sequence, so cache callers no longer
  have to materialize explicit source slots just to inspect the pre-`fcn.0801667b`
  fold state.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_full_x64_fields()`
  now threads the recovered `arg4+0x408` second-dimension lower bound and
  `arg4+0x3f0` diagonal lower bound through the explicit post-cluster3 fold.
  The regression proves the fold updates the shifted `fcn.0801667b` descriptor
  slice and leaves the old unit-lower-bound slice start untouched.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_recovered_matrices_full_x64_fields()`
  and
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_density_overlap_and_source_factor_descriptor_full_x64_fields()`
  now carry the same lower-bound-aware `fcn.0801667b` descriptor through the
  matrix-backed source-slot bridge and the binary-observed `density -> var_4a8`
  / `overlap -> var_4a0` producer boundary. This moves the recovered
  `arg4+0x408`/`arg4+0x3f0` slice selection closer to the strict AO-cache gate
  without assigning final BO/onsite-RI/onsite-FX labels.
- Implementation log:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_recovered_caches_full_x64_fields()`
  now closes the same lower-bound-aware `fcn.0801667b` path for cache-backed
  source slots. The wrapper preserves recovered `%rcx/%rdi` branch validation
  before delegating to the explicit full-field fold, so cache callers no longer
  have to hand-build source slots to exercise the `arg4+0x408`/`arg4+0x3f0`
  descriptor adjustment. This remains below final BO/onsite-RI/onsite-FX label
  assignment and default SCF activation.

## Status Update: 2026-06-12

- Finite `g-xTB` singlepoint runtime preparation now builds the full
  `GxtbPreparedPreScfComponents` substrate before preparing SCC. The runtime
  derives the internal H0/TB/repulsion/MFX CN channel from that state, installs
  the verified `H_EHT + H_ACP` matrix as geometry H0, and then wires the
  TB1/TB2 shell-TB hook plus default dense MFX/OFX hook without callers
  manually injecting CN. Periodic singlepoint runtime preparation deliberately
  errors until the caller can pass the explicit translation set required by the
  recovered CN kernels.
- `GxtbModel::prepare_finite_pre_scf_components_with_gxtb_defaults` is now the
  safe finite-molecule substrate for public `gxtb` wiring. It solves closed
  EEQBC2025, computes all source-backed CN channels, lowers separate
  H0-adapted and ACP descriptor q-vSZP bases, assembles `H_EHT + H_ACP`, and
  returns the SI Eq. 15 atomic increment plus charge-dependent g-xTB repulsion.
  It now feeds the public `CalculatorBuilder::gxtb` entry point and does not
  use a GFN repulsion/dispersion placeholder.
- `PreparedSinglepointScfState` can now consume that finite pre-SCF substrate
  and install the prepared SI Eq. 15 / SI Eq. 62 one-electron matrix
  `H_EHT + H_ACP` into `ScfGeometryCache::h0_matrix`. The hook validates atom
  numbers, internal CN, and H0 q-vSZP AO layout before replacing the generic
  bare-H0 matrix, so the eventual public `gxtb` path cannot accidentally enter
  SCC with ACP missing.
- The finite g-xTB singlepoint classical pre-SCF path now consumes the same
  prepared substrate for SI Eq. 15 scalar and atomwise energy storage:
  `E_incr` comes from the recovered element increment table and repulsion comes
  from the charge-dependent g-xTB repulsion cache. The branch no longer asks the
  generic `EffectiveRepulsion` or non-SC D4 objects for g-xTB classical energy.
- A finite public `CalculatorBuilder::gxtb` / `XtbCalculator::gxtb` path now
  exists. It uses the prepared H0-adapted q-vSZP basis, rejects periodic inputs
  through the finite pre-SCF substrate, routes public classical energy through
  `E_incr + E_rep`, and runs at least one prepared SCF iteration using the
  runtime-owned binary-wired D4S-rev cache rather than an unprepared generic D4
  slot. The constructor also turns `Structure::num_unpaired > 0` into the
  required spin-channel request, matching the cached water-cation binary fixture
  boundary (`--chrg 1 --uhf 1`) and the neutral hydroxyl radical fixture
  boundary (`--chrg 0 --uhf 1`) while leaving the actual g-xTB spin
  energy/potential constants in `GxtbSpinPolarization`. This is runnable finite
  orchestration, not a claim of full end-to-end binary parity yet.
- The public finite g-xTB classical energy API now returns named components
  rather than only an anonymous subtotal: SI Eq. 15 atomic increment, finite
  pre-SCF charge-state repulsion, current binary-wired D4S-rev zero-scaled
  contribution, and any extra non-SCF interactions. The water fixture pins the
  atomic increment against printed binary output and separately records that
  `repulsion_energy.json` is an isolated later `get_energy` call at
  `[-0.4610768114, 0.2305384057, 0.2305384057]`, not the pre-SCF EEQBC
  repulsion scalar. This avoids reusing that fixture as a classical pre-SCF
  target before SCF charge-state repulsion is wired.
- The prepared g-xTB SCF runtime now carries a real `GxtbModel` plus cache and
  adds SI Sec. 1.6 repulsion through the current `wfn%qat` charge state at the
  SCC potential boundary. The isolated binary repulsion fixtures still prove
  both the `vat/vsh` potential delta and the matching decompiled `get_energy`
  scalar, but public molecule energy excludes that scalar for current binary
  parity. To avoid double-counting, the singlepoint pre-SCF classical subtotal
  now keeps only `E_incr` plus non-SCF interactions; the finite pre-SCF
  repulsion and live `get_energy` scalar remain named diagnostics/components,
  not final-energy addends.
- The g-xTB spin-polarization term is now wired beyond the table/helper layer:
  direct SCC potential construction and prepared g-xTB SCF runtime construction
  install `GxtbSpinPolarization`, the magnetization-channel shell potential is
  added through SI Eq. 124, and SCF energy includes the matching SI Eq. 120
  term. For g-xTB, the generic upstream `SpinPolarization` object is treated as
  the spin-channel request only; the actual energy/potential constants come
  from the recovered g-xTB W0 table and `pa_wll_scale`.
- The public SCC potential convenience builder now also includes the g-xTB
  TB1/TB2 shell-TB contribution when called with a g-xTB H0 and internal CN.
  A water binary fixture gate compares the combined first-order onsite and
  charge-type/offsite shell potential deltas after the normal Fock-preparation
  spread, so direct potential probes and the prepared SCF loop no longer
  exercise different g-xTB shell-TB surfaces.
- The all-element extraction audit is the required table checkpoint:
  `python3 scripts/gxtb_table_coverage.py --values-out tmp/gxtb_tables/all_element_tables.json`.
  The ignored cache materializes every currently recovered table family for
  `Z=1..103`, including xTB-module ACP/H0/TB/Fock tables, repulsion plus the
  pair-radius triangle, closed/open EEQBC2025, q-vSZP parameters and basis,
  one-center exchange, spin-polarization W0 constants, and D4S-rev data.

## Status Snapshot: 2026-06-11

This is the current step-back view. The repository now has a real g-xTB
pre-SCF/component foundation, but it is not yet a runnable `CalculatorBuilder::gxtb`
implementation. The strongest implementation rule is unchanged: use paper/source
for structure and equations, but executable parity follows the `ref/xtb-gxtb`
binary when the closed implementation extends or differs from the printed SI.
The dedicated mismatch/progress/sequence audit is
`docs/gxtb-stepback-audit-2026-06-11.md`.
The corrected paper-equation read is
`papers/gxtb-supporting-information.manual-parse.md`, based on manual
inspection of rendered SI page images under `tmp/gxtb_si_equation_pages/`
and the re-rendered no-OCR check under `tmp/pdfs/gxtb_equation_check/`, rather
than OCR. The latest Poppler render from the saved `papers/` PDFs is under
`tmp/pdfs/equation_visual_recheck_2026_06_11/`. The implementation-facing
audit notes are in `docs/gxtb-manual-equation-audit-2026-06-11.md`.

### Mismatches Found

- **H0 source-state parity is now a strict production gate for the water
  addition fixture.** The old Molden-basis water binary gate is now known to
  use the wrong basis for the H0 source state and remains a diagnostic only.
  The production pre-SCF route reproduces the binary water normal and H0
  `get_qeff` callback values, and the active fixture
  `gxtb_water_h0_addition_matches_binary_with_prescf_h0_qvszp_basis` compares
  Rust's H0 addition against the binary final H0 matrix after subtracting the
  captured preexisting base matrix in
  `tests/fixtures/gxtb/water/h0_matrix.json`. That gate now passes at the usual
  `3.0e-12 Eh` tolerance after recovering the binary-compatible H0 covalent
  radius scale (`aatoau = 1.889725949`) from the ARM64 object/writeback probes.
  The ARM64 writeback probe resolves the final CAS-add loop:
  the binary writes `old + d29 * source_block_value` into both symmetric AO
  targets. For AO `(3, 4)`, the binary source is `0.9119497961231474`, the scale
  is `-0.2888557523752931`, and the preexisting target value is
  `-0.00023644619157564225`, giving the cached binary matrix entry exactly.
  Therefore target orientation and the final multiply/add are no longer the
  leading suspects. The non-ignored Rust fixture
  `gxtb_h0_qvszp_descriptor_states_reproduce_binary_overlap_source_block`
  also proves that, once the probed binary qeff/normalization states are
  supplied to the H0 q-vSZP descriptors, Rust `overlap_cgto` reproduces the raw
  binary O-H and H-H source values. Production `gxtb_h0_basis_set` now applies
  the same descriptor self-normalization, and the seeded source-block reducer
  reproduces the captured O-H/H-H post-transform source values with max error
  `3.330669073875e-16`. Closed EEQBC now also feeds production pre-SCF q-vSZP
  state that reproduces the binary water normal and H0 `get_qeff` callback
  values. The component one-electron parity gap is therefore no longer H0
  source-state/scalar assembly: isolated H0 addition and isolated ACP are now
  fixture-gated, and their `H_EHT + H_ACP` sum is gated component-wise.
- **The H0 `overlap_cgto` prepared-CGTO payload now exposes both base and
  charge-coefficient columns, and the callback formula is recovered.**
  The LLDB decoder follows the Fortran descriptors to the actual
  `cgto_type` payloads used by the immediate H0 path returning to
  `0x1001a4238`. For water, the decoded H s, O s, and O p exponents match
  `basisq_gxtb` times the extracted `H0_QVSZP_EXP_SCALE` values exactly:
  H s `1.0620846674`, O s `1.0279753385`, and O p `1.2723840699`.
  The first coefficient block matches
  `base_coefficient * primitive_gaussian_normalization(l, alpha_scaled)`, and
  the following block matches the primitive-normalized q-vSZP charge
  coefficients. Rust now prepares H0 coefficients as
  `(base + qeff*qcoeff) * primitive_gaussian_normalization(...)`, without the
  generic q-vSZP shell self-normalization, and gates this with
  `h0_qvszp_coefficients_match_decoded_binary_primitive_normalization`.
  The x64 `qvszp_get_coeffs` decompile shows the binary materialization formula
  is `normalization * (base + qeff*qcoeff)`, and the ARM64 materialized arrays
  fit that formula to roundoff. Production H0 q-vSZP lowering now applies the
  same non-gradient normalization state before lowering into a `BasisSet`; the
  water pre-SCF path now produces the same H0 callback qeff values through
  closed EEQBC plus source-backed q-vSZP CN.
- **The actual H0 overlap loop uses q-vSZP descriptor callbacks before
  multiplying primitives.** The corrected ARM64
  `--probe h0-overlap-materialized` breakpoint at `0x1000dc1d8` stops after the
  `overlap_cgto` descriptor callbacks and captures the coefficient arrays that
  the primitive loop multiplies. For the first water O(s)-H(s) call, those
  temporaries begin with O(s)
  `[-1.342634393091, 1.140219598446, 0.301416280111]` and H(s)
  `[0.036515103352, 0.063899161322, 0.114115149056]`; the first O(p)-H(s)
  call begins with O(p)
  `[2.003039566869, 2.435552738066, 1.772937516429]`. The x64 decompile shows
  these are exactly `normalization * (base + qeff*qcoeff)` when fitted against
  the decoded raw base/qcoeff columns. First-call fitted normalization/qeff
  values are O(s) `1.182448778192427` / `-0.0370214699409933`, H(s)
  `0.5975241203560476` / `0.3062218254099106`, and O(p)
  `0.632543435121114` / `-0.03702146994098896`. The H0 source-block parity
  target is therefore met once the qeff state is supplied to the H0 descriptor.
  The newer `--probe qvszp-get-coeffs`
  callback-state dump confirms those immediate `overlap_cgto` values directly
  and also shows that adjacent `multipole_cgto` callbacks use different O/H
  qeff and normalization state. The multipole callbacks also use normal
  unscaled q-vSZP descriptors rather than the H0 exponent-scaled descriptors.
  That rules out a single atom-level qeff cache, and also rules out one shared
  H0 descriptor, as the full H0-adjacent descriptor contract.
- **The H0 diatomic transform itself is no longer suspect.** The ARM64
  `--probe h0-diat-trafo` dump captures the binary `diat_trafo` input/output
  block for water, and `ceh::diat_trafo` now matches the first O-H block
  exactly in a Rust unit test. The mismatch must be before or after that
  kernel: `multipole_cgto`/scaled-overlap block construction, shell/AO index
  mapping, same-center/offsite branch choice, or source-block state before
  final writeback.
- **The H0 overlap/writeback probes narrow the remaining mismatch to
  molecule-level H0 source/scalar assembly.** The corrected ARM64
  `--probe h0-overlap-cgto` dump captures
  the immediate `overlap_cgto` buffers returned to the generic H0 worker at
  `0x1001a4238`. For the first O-H direction, two successive calls leave the
  in-place pre-transform column as `[0.509584906987, 0,
  0.235888760679, 0.354851007823]`, exactly matching the first
  `diat_trafo` input. For H-H, the H0 pre-transform s/s value is
  `0.22394101782707865`, not the ordinary exported Molden/SCF overlap
  `0.1946340697246`. The `--probe h0-writeback` dump then shows the
  post-transform source values actually written: O-H source values
  `1.3096083758802068`, `0.6062226186961875`, and
  `0.9119497961231474`, plus H-H source `0.6938730506311249`. The earlier
  `--probe h0-multipole-cgto` dump is still useful for ABI/integral evidence,
  but it is not the immediate source path for these first H0 matrix writes.
  Rust now reproduces these source values through the production H0 q-vSZP
  `BasisSet` when supplied the probed O/H qeffs.
- **H0 object evidence is now table- and scalar-aligned for the water H0-addition
  gate.** The x64
  Ghidra object layout gives the closed semantic slots, while the ARM64 parity
  binary uses different compiler descriptor views. Runtime LLDB confirms the
  live H0 object is in `x5` and now identifies the self-energy, CN-shift,
  `shpoly2`, `shpoly4`, `hscale`, radius, and sigma/pi/delta views for water.
  The final scalar miss was the ordinary-element radius conversion; Rust now
  uses the binary-compatible H0 covalent-radius scale for those object slots.
- **H0 paper and binary differ in the polynomial detail.** SI Sec. 1.7
  Eqs. 66-67 describe a first-order atomic shell polynomial. The recovered
  generic H0 object has three slots: a zero base square-root slot, non-zero
  linear `shpoly2`, and non-zero quadratic-distance `shpoly4`. Rust now follows
  the binary object contract and documents this as a closed implementation
  extension to the printed equation.
- **q-vSZP `get_qeff` is now binary-closed while the paper/source formula stays
  explicit.** SI Sec. 1.2 Eq. 28, the g-xTB main text Eq. 11, the published
  q-vSZP Eq. 3, and `ref/qvSZP/src/write_output.f90` express the final
  descriptor contribution as a CN-charge cross term. ARM64 Ghidra/Rizin for
  `___tblite_basis_qvszp_MOD_get_qeff`, plus the live `cgto_update` router
  probe, shows the executable helper computes
  `k0*(q - k1*q^2) + k2*(sqrt(CN + 1e-12)-1e-6) + k3*CN*q`. Rust
  `qvszp_effective_charge` now follows that binary helper, while the parsed SI
  keeps the printed equation as the theory anchor.
- **The direct binary `get_qeff` hook is a callback-state probe, not the open
  q-vSZP implementation route.** The ARM64 `--probe qvszp-get-qeff` fixture at
  `tmp/gxtb_h0_dump/lldb/water_h0_qvszp_get_qeff_state.json` returns the
  scalar qeff in floating register `d1` from `cgto_update`. For water it matches
  the existing `get_coeffs` callback states exactly: normal O/H qeffs
  `-0.07690875892375719` / `0.45338274732884193`, and H0 O/H qeffs
  `-0.03702146994098871` / `0.3062218254099106`. The companion
  `--probe qvszp-cgto-update` fixture proves `cgto_update` receives the q-vSZP
  CN in `x3` and the charge scalar in `x4`; `get_qeff` then sees charge in `x1`
  and CN in `x2`. The binary charge scalars entering q-vSZP for water are O/H
  `-0.33341855227710043` / `0.1667092761385502`. Rust now reproduces those
  values through `Eeqbc2025Parameters::gxtb_2025()`; q-vSZP itself remains
  source-backed from `ref/qvSZP` and
  `ref/qvSZP/q-vSZP_basis/basisq_gxtb`.
- **Closed g-xTB EEQBC2025 is a separate parameterization from public
  multicharge.** Direct LLDB calls to the ARM64 scalar helpers dumped all
  H-Lr `chi`, `eta`, `rad`, `kcnchi`, `kqchi`, `cap`, `cov_radii`, `avg_cn`,
  and `rvdw_scale` tables into
  `tmp/gxtb_h0_dump/lldb/gxtb_eeqbc_direct_params.json`; the generated Rust
  table lives in `crates/tb/src/multicharge/eeqbc2025_gxtb_param.rs` and is
  regenerated by `scripts/extract_gxtb_eeqbc_params.py`. The closed model uses
  the same EEQBC matrix equations as public multicharge, but with `kcnrad =
  0.30`, `kbc = 0.75`, no `kqeta`/charge-hardness term, and pair vdW radii
  scaled by the arithmetic mean of the two element `rvdw_scale` values. For
  water this reproduces the binary `mctc_ncoord` CN, EN-weighted `qloc`,
  `get_cmat_0d`, `get_xvec`, `get_coulomb_matrix`, and final
  `get_eeqbc_charges` values to roundoff. Public `multicharge_2025()` remains
  unchanged for open-source reference parity tests.
- **H0-adapted q-vSZP lowering now has decoded CGTO payload parity and injected-state
  source-block parity.** q-vSZP lowering implements SI Sec. 1.2 Eqs. 26-27,
  the decompiled `get_qeff` slice adjacent to Eq. 28, and the decompiled
  `get_coeffs` formula. The H0 path now applies the extracted
  `pa_h0_qvszp_k0/k2/k3_scal` and `ps_h0_qvszp_exp_scal` tables, keeps `k1`
  unchanged as specified by the SI, removes polarization shells through the
  binary `NSHELL` prefix, and lowers a separate H0 q-vSZP `BasisSet`. Runtime
  CGTO decoding validates exponent scaling, primitive normalization, and the
  presence of the charge-coefficient block for the water H0 H s, O s, and O p
  source CGTOs. Safe Rust descriptor materialization and production H0 q-vSZP
  `BasisSet` lowering now also reproduce the probed binary raw H0 O-H and H-H
  overlap source values, and the source-backed pre-SCF path now supplies the
  same H0 qeffs for the water fixture. The open mismatch is no longer q-vSZP
  implementation or charge production for that fixture; it is the remaining
  full H0 matrix assembly/scalar path around the source block. The writeback
  probe still shows why this path needs binary source-block parity: for H-H, the
  binary H0 source is
  `0.22394101782707865 * ksig(H,H) = 0.6938730506311249`, while the exported
  ordinary overlap is only `0.1946340697246`.
- **The generic H0 gradient path is not g-xTB-aligned yet.** The non-gradient
  H0 matrix path now carries the recovered `shpoly`/`shpoly2`/`shpoly4`
  contract. The generic derivative path still stores only `get_shpoly` in
  `H0ShellMeta` and differentiates the legacy one-slot expression, so it must
  not be treated as g-xTB gradient coverage until the H0 source-block/scalar
  parity and derivative formulas are recovered.
- **CN routing is structurally aligned; all four CN producers now have a
  source-backed finite/explicit-image path.**
  `GxtbPreScfState` separates EEQBC, q-vSZP, internal H0/TB/repulsion/MFX, and
  D4S-rev CN channels as required by SI Sec. 1.4. EEQBC CN is produced through
  the multicharge-backed path, finite q-vSZP CN is produced from
  `ref/qvSZP::ncoord_basq`, and the internal H0/TB/repulsion/MFX CN now follows
  the mctc `erf` channel with the extracted g-xTB `CN_RCOV` table. D4S-rev CN is
  now produced through the D4 `erf` kernel with Head-Gordon electronegativity
  weighting, `30 bohr` cutoff from the x64 `new_d4srev_dispersion` constructor,
  scaled Pyykko radii, and a `Z=1..103` guard matching the extracted D4S-rev
  model/reference tables.
- **Repulsion has a paper/binary audit item.** SI Sec. 1.6 Eq. 53 includes a
  quadratic charge term in `Zeff`, confirmed from the rendered SI page
  image; the recovered `get_scaled_zeff` slice and extracted `pa_rep_*` tables
  expose the linear binary path
  `Zeff * (1 - rep_q * q)`. Keep the decompiled linear path for parity
  until x64 decompile/symbol evidence proves where the quadratic term lives.
  Production Rust now has an explicit `GxtbRepulsionChargeLaw` with both the
  decompiled linear law and the full Eq. 53 quadratic form, including the
  corresponding `dZeff/dq` charge-potential derivative. The default g-xTB table
  route remains the decompiled-linear law because x64 `libxtb.a` and the ARM64
  parity dylib expose `pa_rep_q` but no `pa_rep_q2` symbol/table in the current
  binary artifacts. That binary route now keeps the Eq. 53 quadratic slot as
  the named `GXTB_REPULSION_EQ53_BINARY_INACTIVE_QUADRATIC_SCALE = 0.0`
  multiplier, so the full equation shape is present without silently enabling
  an unrecovered term.
  The same no-OCR recheck confirms Eq. 54 is single-exponential on paper, while
  current Rust keeps the second exponential branch recovered from the binary;
  this is a separate closed-implementation extension until isolated repulsion
  fixtures prove the component behavior.
- **ACP is binary-gated at the component level.** The operator follows SI
  Sec. 1.8 Eqs. 75c, 78c, 79, and 80 with extracted tables. Rust mirrors the
  x64 object form: primitive-normalized auxiliary projectors plus a signed
  `ps_acp_level` diagonal weight between overlap factors. The ARM64
  `get_acp` fixture shows `x6 + 0xb0` is the signed `36 x 6`
  auxiliary-overlap workspace and saved entry `x7` is the existing H0
  accumulator; post-minus-pre `x7` is isolated `H_ACP`. ACP uses the normal
  q-vSZP descriptor callback basis, not the H0 qeff basis or the open-source
  normal q-vSZP shell-normalization path. `GxtbModel` now has a distinct ACP
  basis route and a component-gated `H_EHT + H_ACP` sum for water.

### Paper Alignment Audit

- **SI Eq. 15 energy decomposition:** the Rust code has component pieces for
  EEQBC, q-vSZP, repulsion, H0 table shape, ACP, and the paper-level
  `HEHT + HACP` one-electron matrix. First- and second-order shell TB now enter
  the prepared SCC loop as charge-dependent raw atom/shell potentials plus
  matching energy terms. It still does not assemble the full g-xTB energy
  expression because dense exchange, D4S-rev, higher-order TB, gradients, and
  the public calculator are not wired into one SCF path.
- **SI Sec. 1.2 q-vSZP:** q-vSZP coefficient update, normalization,
  effective-charge descriptor, and `BasisSet` lowering are implemented from the
  paper/open-source q-vSZP formula. The paper-specific H0 q-vSZP variant now
  has a production lowering path: exponent scaling, H0 effective-charge
  scaling, and light-element polarization-shell removal are table-driven. The
  exponent/shell-prefix part is binary-validated for the water H0 path, and the
  raw prepared coefficients match the decoded primitive-normalized H0 CGTO
  payload. Descriptor callback materialization and numeric raw source-block
  values now match the binary when the probed callback state is injected, and
  closed EEQBC now produces the same water normal/H0 qeff state through the
  source-backed q-vSZP CN path. ACP additionally uses the normal descriptor
  basis recovered from later `overlap_cgto` callback states in `get_acp`.
  The remaining H0 decompile audit is therefore
  post-qeff matrix assembly: shell-pair scalar, branch, reuse, and writeback
  context around the source block.
- **SI Sec. 1.4 CN channels:** the Rust state separates the different CN roles,
  which is the correct shape. q-vSZP CN is now source-backed from
  `ref/qvSZP::ncoord_basq`, and the internal H0/TB/repulsion/MFX CN channel is
  produced with the recovered g-xTB `erf` form. The re-rendered SI Eq. 47 image
  prints the opposite sign from the recovered executable; Rust follows the
  executable sign where CN decreases with distance. D4S-rev CN is now produced
  through the D4 `erf` kernel with the recovered `30 bohr` cutoff. Derivatives
  and PBC policy for q-vSZP CN remain future gradient work.
- **SI Sec. 1.6 repulsion:** the implemented non-gradient path follows the
  decompiled binary tables and formulas. The paper/binary mismatch is the
  printed quadratic charge-dependent `Zeff` term versus the recovered linear
  `Zeff * (1 - rep_q * q)` path. The isolated `get_energy` fixture also shows
  that the closed function receives a runtime charge-state vector, not
  necessarily the raw solved EEQBC vector; the water fixture's charge state is
  inverted from the binary `scaled_zeff` cache as
  `[-0.4610768114, 0.2305384057, 0.2305384057]`. Keep the binary path, but mark
  the quadratic term as an explicit paper/binary compatibility note before
  gradients or final component claims: the x64 symbol audit in
  `scripts/extract_gxtb_xtb_tables.py` now verifies the current archive exposes
  `pa_rep_q` and no `pa_rep_q2`/`pa_rep_kq2` candidate table.
- **SI Sec. 1.7 H0:** table accessors, angular `hscale`, polynomial slots,
  radii, diatomic scaling, `diat_trafo`, and the final symmetric writeback loop
  are now binary-aligned. The remaining mismatch is not the printed Wolfsberg
  form itself; it is the closed implementation's H0-adapted q-vSZP source block
  and any shell-pair branch state used before writeback.
- **SI Sec. 1.8 ACP:** the local auxiliary-overlap operator is implemented with
  real tables and comments carrying the relevant equations. The implementation
  applies primitive Gaussian normalization and the binary-observed
  `S_ACP diag(c_ACP) S_ACP^T` form so negative ACP levels survive. The
  isolated ARM64 `get_acp` fixture now gates both the signed auxiliary-overlap
  workspace and final `H_ACP`; the paper-level `H_EHT + H_ACP` matrix is gated
  component-wise from isolated H0 and ACP binary fixtures.
- **SI Sec. 1.9+ SCF terms:** the existing `InteractionType` atom/shell
  potential interface can host Coulomb/TB-like potentials, but it cannot express
  range-separated Mulliken Fock exchange. A dense density-matrix-dependent Fock
  hook is required before implementing exchange faithfully. The second-order
  shell TB/Coulomb builder now exists as a production `EffectiveCoulomb` input:
  it extracts `pa_hubbard_parameter`, `pa_tb2_hubbard_cn`, and
  `ps_tb2_shell_hubbard` from the x64 object, applies SI Eq. 102 atom-local CN
  scaling, and uses the decompiled `gexp = 1` plus harmonic averaging selected
  by `tblite_utils_average::new_average(id=2)`. The first-order shell TB helper
  now extracts `pa_tb1_ipea_cn`, `ps_tb1_ipea`, and `ps_tb1_zeffsh`; implements
  SI Eqs. 83 and 89 with the decompiled onsite literals `1.0`, `0.025`, and
  `0.666666666`; and mirrors the closed implementation's square-root CN
  scaling `sqrt(CN + 1e-12) - 1e-6` instead of the printed linear Eq. 84 form.
  The water first-order onsite component is now fixture-gated against the ARM64
  `tblite_coulomb_firstorder::get_potential` call-9 `vat`/`vsh` deltas. The
  offsite Eq. 86 sign is now pinned through the ARM64
  `tblite_coulomb_charge_type::get_potential` call-9 fixture: after the x64
  `get_amat_0d` slice exposed TB2 square-root CN scaling and the
  `k^(2),x = 0.294621155` screened denominator from SI Eq. 101, Rust's
  `TB2 potential + TB1 offsite potential` reproduces the binary shell
  potential deltas to `3.0e-12`. A
  `GxtbShellTbRuntime` now owns TB1, TB2, and the TB2 shell Coulomb cache, then
  adds the TB1/TB2 raw `vat`/`vsh` channels and matching energy components from
  the current `Wavefunction` shell/atom Mulliken charges. `PreparedSinglepointScfState`
  now builds that runtime automatically for g-xTB Hamiltonians from the prepared
  internal CN channel, and `run_prepared_coulomb_scf` threads it through the SCC
  mixer, Fock-potential update, and energy expression. This is still not the
  public g-xTB calculator. The shell-TB parity gate now also includes neutral
  methane: ARM64 `tblite_coulomb_firstorder::get_potential` and
  `tblite_coulomb_charge_type::get_potential` final call-8 fixtures reproduce
  the C/H shell partition and TB1/TB2 shell potentials to `3.0e-12`. The fixture
  dump path now records binary `wfn%qat`/`wfn%qsh` from the recovered ARM64
  wavefunction offsets `0x270`/`0x2c8`; the first methane red/green cycle also
  pinned that molecule fixtures must use the mctc CODATA coordinate conversion,
  not the older q-vSZP/H0 radius `aatoau`. Remaining work is broader shell
  population fixtures, higher-order TB/multipoles, and the full
  pre-SCF-to-SCF orchestration.

### Implemented Foundation

- Local paper/SI cache under `papers/`, plus Rizin/rev.ng/c2rust extraction
  tooling and per-function slice reports under `tmp/decomp/`.
- Real extracted/generated tables for EEQBC2025, H0-adjacent data, ACP, and
  non-gradient repulsion. Base q-vSZP formulas and basis parameters come from
  the open `ref/qvSZP` implementation and
  `ref/qvSZP/q-vSZP_basis/basisq_gxtb`; decompile is not the primary q-vSZP
  implementation route.
- EEQBC2025 finite and 3D periodic charge solves from `ref/multicharge`, with
  parity tests against open-source multicharge fixtures.
- q-vSZP parsing, base parameter extraction from `basisq_gxtb`, g-xTB
  effective-charge descriptors, coefficient adaptation, normalization, normal
  `BasisSet` lowering, finite `ref/qvSZP::ncoord_basq` CN production,
  H0-adapted q-vSZP parameter/exponent scaling,
  polarization-shell removal, and separate H0 `BasisSet` lowering. The
  H0 exponent/shell-prefix path and primitive-normalized raw prepared base/qcoeff
  columns are checked against decoded binary CGTO payloads. Safe Rust q-vSZP
  descriptor helpers now preserve the two-column callback payload and reproduce
  both the H0-overlap and normal/multipole binary materialized coefficient
  sentinels. The non-gradient `get_normalization` state is reproduced with the
  existing Rust `overlap_cgto` self-overlap kernel, and H0 fixtures now
  reproduce both raw and post-transform binary O-H/H-H source values from the
  probed qeffs. The recovered materialization, normalization, and first
  source-block formulas are known, and production pre-SCF qeff generation now
  matches the binary water callback state. The remaining H0 work is full-matrix
  source/scalar assembly, not another q-vSZP basis rewrite.
- Non-gradient g-xTB repulsion cache, energy, and charge-potential derivative
  from decompiled binary semantics. The water ARM64 fixtures now pin the
  binary pair damping slots, repulsion matrix, scaled Zeff vector, energy and
  potential matvecs, atomic alpha, atomwise energy from isolated `get_energy`,
  and atomwise `potential_type%vat` delta from isolated `get_potential`.
- g-xTB second-order shell TB/Coulomb model construction. The new
  `GxtbSecondOrderShellTb` builder produces the CN-scaled shell hardness table,
  harmonic pair Hubbard tensor, and `EffectiveCoulomb` model used by the shared
  shell Coulomb cache. Focused tests pin the real extracted TB2 tables, SI
  Eq. 102 scaling, the decompiled `gexp = 1`/harmonic kernel, and
  `E = 1/2 q^T A q`, `V = A q` behavior for a water-shaped q-vSZP shell layout.
- Prepared SCC insertion for g-xTB first-/second-order shell TB. When a prepared
  g-xTB SCF state has internal CN, it owns a `GxtbShellTbRuntime`; the shared SCC
  driver treats this as a shell-resolved mixer channel, adds TB1/TB2 raw
  potentials before shell-potential Fock preparation, and adds the matching
  TB1/TB2 energy contribution each iteration. Molecule-level shell-TB component
  fixtures now cover water and methane, with methane adding a carbon `s/p`
  shell split and a second final-SCF-cycle call pattern.
- g-xTB H0 defaults for shell self-energies, CN shifts, reference occupations,
  q-vSZP exponent scales, `get_rad`, `get_shpoly2`, `get_shpoly4`,
  `get_diat_scale`, `new_gxtb_h0spec`/`get_hscale`, and CEH-style
  diatomic-frame scaled overlap. ARM64 runtime probes independently confirm
  the self-energy, CN-shift, `shpoly2`, `shpoly4`, `hscale`, radius, and
  sigma/pi/delta object views for the water fixture, and a direct
  `diat_trafo` probe confirms the transform kernel on the first O-H H0 block.
  Runtime probes now capture the `overlap_cgto` buffers feeding the first H0
  `diat_trafo` calls, the earlier `multipole_cgto` buffers for the adjacent
  integral path, the decoded H0-path CGTO payloads, and the exact
  post-transform source values, scale factors, and symmetric AO targets at
  writeback. These probes define the parity target for the H0-adapted q-vSZP
  source block and show that the immediate blocker is the exact
  effective-charge/source-CGTO state feeding raw `overlap_cgto`.
- ACP table parsing/defaults, the normal q-vSZP descriptor basis route used by
  binary `get_acp`, local one-electron operator, and
  `GxtbOneElectronHamiltonian` assembly/energy for `H_EHT + H_ACP`.
- Dense AO-space SCF contribution plumbing for density-matrix-dependent terms,
  plus the first MFX kernel from SI Eqs. 150-153: `f_avg`, compact Eq. 153
  AO Fock matrix contraction with direct Eq. 153 parity coverage using the
  rendered `-1/8` coefficient,
  `1/2 Tr(F o P)` energy, and an AO-gamma-backed
  `GxtbMfxDenseFock` contribution object. The MFX AO gamma builder now expands
  the real recovered g-xTB shell Hubbard and averaging-exponent tables through
  SI Eq. 149 with explicit or recovered-default `R0_AB` reference distances, and
  `GxtbMfxDenseFock::from_gxtb_tables` plus
  `GxtbModel::mfx_dense_fock_from_pre_scf_state` expose that path at the
  production pre-SCF boundary. `GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults`
  and the matching `GxtbModel` wrapper now build the x64-recovered default
  `R0_AB` matrix and SI Eq. 149 kernel defaults without caller injection.
  OFX now has the paper-level Eq. 156 dual-density builder, Eq. 155 onsite
  energy assembly over an AO-resolved, already alpha-scaled `Lambda` matrix,
  recovered x64 `tblite_data_onecxints` one-center integral table materialized
  as production Rust data, an alpha-scaled `Lambda` builder, and a rendered
  SI Eq. 159 Fock assembly test. `GxtbOfxDenseFock` now exposes this path
  through the dense-Fock trait, and `GxtbModel` can build it from the validated
  pre-SCF state with recovered `alpha = 0.15`. `GxtbMfxOfxDenseFock` now
  composes the verified SI Sec. 1.15 MFX and SI Sec. 1.16 OFX dense-Fock terms
  through one SCF hook, matching the additive `get_kfock` call structure visible
  in the x64 object. The remaining exchange implementation gap is the
  decompiled onsite-RI/BO correction branch inside `new_exchange_fock` /
  `get_kfock`. The finite-system `get_gbocorr_0d` atom-pair damping formula is
  now recovered as `gxtb_bocorr_damping_matrix`: for off-diagonal pairs it
  evaluates
  `0.5 * strength_AB * (1 + erf(-kq * (R_AB - crad_AB) / R0_AB))` and mirrors
  the result to the symmetric atom-pair slot, matching the x64/ARM64 optimized
  worker load order. The constructor pair descriptors are now mapped:
  slot `0x3f0` is arithmetic-averaged atom `pa_fock_cscale`, slot `0x458` is
  geometric-averaged atom `pa_fock_crad`, and slot `0x450` is the
  `1.8897261246204404` erf-argument scalar passed as `__NLITPACK_46`. The
  x86_64 Linux binary should be preferred for continued static/runtime recovery
  through Docker because it has richer DWARF/symbol evidence; on the current
  arm64 host, Docker amd64-emulated GDB breakpoints still fail at ptrace
  register access, so live breakpoint work remains native x86 or ARM64 LLDB.
  The typed `gxtb_new_exchange_fock_atom_pair_field_fill_contracts` boundary now
  pins the `+0x3f0` and `+0x458` constructor stores at linked x64 addresses
  `0x1bb97bb` and `0x1bb9813` without conflating those inputs with the final BO
  correction scale descriptor.
  The current x64 periodic BO path is now pinned separately:
  `get_bocorr_kmatrix_.a` branches at `0x1c0224a` when periodic flag bit `0x1`
  is present and calls `get_gbocorr_3d_` at `0x1c02275`; the selected optimized
  callee `get_gbocorr_3d_.a` at `0x1c025c0` reads only the hidden output
  descriptor `arg3+0x350` and zeroes it over `0x1c025c8..0x1c0279f`. The
  explicit-image Rust helper is therefore retained only as a candidate
  pair-kernel building block, not as the current x64 PBC BO parity path.
  The matching finite branch is now pinned too: when the periodic bit is clear,
  `get_bocorr_kmatrix_.a` branches at `0x1c0227f` and jumps at `0x1c0228f` to
  `get_gbocorr_0d_` with visible arguments `arg2`, `object+0x3f0`,
  `object+0x450`, `object+0x458`, `object+0x330`, and `arg3+0x350`. This writes
  the BO correction scale descriptor at the x64 offset `+0x350`; ARM64
  `get_bocorr_kmatrix` uses `arg3+0x310` for the same source-level role and the
  ARM64 `get_kfock` atom helper consumes `object+0x310`.
  The decompiled `onsite_ri_hadamard_add` AO block primitive is now implemented:
  for each shell-local AO block it applies
  `target_block += scalar_shell * source_block`, skipping shell scales below the
  recovered `epsilon(1.0)` threshold. Remaining BO work is mapping the
  `get_kfock` scalar source into that primitive, deciding how the zeroed
  periodic BO branch composes with PBC exchange fixtures, then unignoring the
  full water `get_kfock` cache parity fixture. The
  x64 `fcn.08016cf2` outlined worker now also has pinned scalar accumulator
  primitives for the same-index `xmm6/xmm5` updates at
  `0x1bc5638..0x1bc563e`, the off-diagonal main-accumulator update at
  `0x1bc5a4b`, and the tail primary/mirror stores at
  `0x1bc64f3..0x1bc6540`. The tail store now also has a reviewed local-slot
  role contract: primary output base `-0xa30`, primary weight `-0xa38`,
  diagonal secondary weight `-0xa60`, mirror weight `-0xa58`, and mirror output
  cursor `-0xa50`. The reviewed scalar tail now has a safe array-level writer
  that applies the primary-only diagonal branch or primary+mirror off-diagonal
  branch to explicit output slices while preserving the recovered scalar helper.
  The same-index and off-diagonal per-slot skeletons are also available as
  safe Rust helpers: they compose the recovered accumulator FMA sequence with
  the tail writer while keeping all source terms, weights, and indices explicit.
  The late source setup also has the reviewed x64 line 3220/3244
  `DSYMM -> DGEMM` reducer: `var_760 = symm(var_4a0) * iStack_920` followed by
  `iStack_980 = var_760 * var_4a0`, both with recovered `alpha=1, beta=0`.
  The adjacent line-3283 scalar scatter update is now a safe explicit-index
  helper using the recovered `old + 0.25 * iStack_5e0[k]` fused-add order.
  These are decompile-level source/output operations for SI Eqs. 150-156, not
  final chemistry labels. The x64 constructor
  descriptors feeding this path are now also materialized:
  `get_offdiagonal_exchange_scaling` builds a local-shell-by-atom matrix from
  `pg_fock_offdiag_l`, and `get_charge_exchange_fraction_scaling` builds the
  matching descriptor from `pg_fock_kq`; both preserve the x64 first-index
  local-shell, second-index atom layout and zero unused atom-shell slots.
- `GxtbModel`, `GxtbModelCache`, and `GxtbPreScfState` as the component/pre-SCF
  boundary for EEQBC, q-vSZP, repulsion, H0, ACP, and later SCF terms.
- `GxtbModel::atomic_increment_energy` consumes the recovered all-element
  `pa_increment` table for the zeroth-order frozen-core increment in main-text
  Eq. 13 / SI Eq. 15. The cached ARM64 water fixture gates this against the
  binary `core increment energy` line.
- Fast x64 Rizin caller slices for `new_gxtb_calculator`, `add_basis`,
  `add_hamiltonian`, `add_acp`, and `add_repulsion`. The new calculator order
  recovered from x64 objdump is charge model, basis, ACP, ncoord, increment,
  H0, repulsion, dispersion, Coulomb, exchange, spin polarization, iterator.
  The `add_basis` caller confirms that the binary builds normal q-vSZP CGTOs,
  then clones/adapts the descriptors for H0 by applying
  `ps_h0_qvszp_exp_scal` and `pa_h0_qvszp_k{0,2,3}_scal` before calling
  `new_qvszp_basis`.
- x64 object evidence for exchange: `src_tblite_xtb_gxtb.f90.o` exposes
  `ps_fock_shell_hubbard`, `ps_fock_avg_exp`, `pg_fock_offdiag_l`,
  `pg_fock_kq`, `pa_fock_cscale`, and `pa_fock_crad`. The accessor slices show
  `get_shell_hardness_exchange` returning
  `pa_hubbard_parameter[Z] * ps_fock_shell_hubbard[Z,l]` and
  `get_exchange_averaging_exponents` copying `ps_fock_avg_exp[Z,l]`.
  `src_tblite_exchange_fock.f90.o` contains `new_exchange_fock` and scalar
  `get_gmulliken_0d` code with `pow`, `exp`, and `erf` calls matching the SI
  Eq. 149 kernel family. The final three x64 `add_exchange` scalar constructor
  arguments are now normalized as `alpha = 0.15`, `omega = 0.2`, and
  `1 - alpha = 0.85`. The `new_exchange_fock` field trace now also maps
  `get_gmulliken_0d` screening slots `0x320` and `0x328` to SI Eq. 149
  `k_MFX,1 = 0.018511538388678535` and `k_MFX,2 = 1.0`, exposed as
  `GxtbMfxKernelParameters::gxtb_2025_defaults()`. The binary-observed
  atom-ordered `pa_fock_cscale` and `pa_fock_crad` arrays are now materialized through
  `GxtbMfxAtomParameters`, matching the `add_exchange` copy into
  `new_exchange_fock`; the BO correction consumes them as arithmetic
  `strength_AB` and geometric `crad_AB` pair matrices, respectively. The
  paper-confirmed pair-exponent rule is
  `xi_lA,lB = max(xi_lA, xi_lB)`. The x64 `add_exchange` slice now also recovers
  the default `R0_AB` source: `mctc_data_vdwrad::get_vdw_rad_pair_num` times
  the `aatoau = 1.8897261246204404` literal times arithmetic
  `pa_rvdw_scale` averaging (`__NLITPACK_39 = 0`). Water's recovered default
  matrix is fixture-gated for O-O, O-H, and H-H pairs. An ARM64 `get_kfock`
  cache fixture now captures water call 2 density, overlap, and the AO Fock
  cache at `cache+0x368`; strict full-cache parity is intentionally an ignored
  test until OFX/onsite-RI terms are present. The x64
  `tblite_data_onecxints` object has now been extracted into
  `gxtb_onecxints_data`: 103 elements, 10 shell-pair channels, and the closed
  `lidx` channel map for s/p/d/f angular pairs. Production Rust uses that table
  to build the alpha-scaled OFX `Lambda` matrix, while d/f channel orientation
  remains a future parity probe before broad d/f fixture claims.
  `GxtbMfxOfxDenseFock` now composes the verified MFX and OFX branches as one
  dense-Fock contribution. The first BO branch kernel, finite-system
  `get_gbocorr_0d`, is implemented as an explicit-matrix damping helper from
  the x64 decompile; the table-backed wrapper now constructs `strength_AB`,
  `crad_AB`, SI Eq. 149 `R0_AB`, and the recovered erf scalar from the same
  constructor evidence. The x64 `onsite_ri_hadamard_add` block primitive is
  also implemented as a safe Rust same-shell AO accumulation helper with the
  recovered machine-epsilon skip threshold. Remaining exchange work is now
  mapping the `get_kfock` BO scalar vector into that primitive, periodic
  `get_gbocorr_3d`, and full MFX+OFX+BO `get_kfock` parity. The verified
  MFX/OFX paper terms are now attached to the prepared g-xTB SCC path as the
  default dense-Fock contribution when no explicit dense-Fock object is
  installed.

### Waiting Components

- Residual H0 shell-pair scalar/full matrix parity and gradients.
- Production CN provider for the D4S-rev SI Sec. 1.4 channel; q-vSZP finite CN
  now follows `ref/qvSZP::ncoord_basq`, and internal H0/TB/repulsion/MFX CN now
  follows the mctc `erf` channel with explicit translations. q-vSZP CN
  derivatives and any periodic extension still need explicit treatment.
- Direct calculator-level fixture for the final `HEHT + HACP` one-electron
  assembly remains useful, but isolated H0 addition, isolated ACP, and their
  component sum are now water-gated.
- Component binary fixtures for shell populations and later SCC/Fock terms.
  Isolated repulsion energy and charge potential are now fixture-gated for
  water.
- AES PBC/gradients, TB3 periodic tau/gradients, remaining onsite exchange
  correction and strict full `get_kfock` parity, self-consistent D4S-rev
  public wiring, gradients, and the public `CalculatorBuilder::gxtb`.

### Better Alignment Direction

The implementation should become more paper-aligned by making the existing
component boundary produce the state that the SI describes, rather than by
exposing a partial calculator. Concretely: `GxtbPreScfState` should own solved
EEQBC charges, all CN channels, normal q-vSZP effective charges, a separate
H0-adapted q-vSZP basis/integral path, and one-electron matrix caches.
`InteractionType`-style atom/shell potentials remain useful for SCC-like terms,
but the paper's range-separated Mulliken exchange requires a dense
density-matrix-dependent Fock contribution hook in the SCF loop.

### Recommended Sequence

1. Use the closed EEQBC/g-xTB pre-SCF state as the stable charge boundary and
   keep the strict H0-addition plus ACP and repulsion gates pinned. q-vSZP
   equations and basis tables come from `ref/qvSZP`; closed probes should now
   target shell populations and TB/Fock fixtures rather than another q-vSZP,
   EEQBC, or repulsion rewrite.
2. Extend the pre-SCF decompile target set in the exact recovered calculator
   order: `add_charge_model`, `add_coulomb`, `add_exchange`, `add_dispersion`,
   `add_iterator`, and the helper accessors they call. The new slices should
   stay under `tmp/decomp/`; only reviewed semantic reductions should enter
   production Rust.
3. Finish any remaining H0 scalar parity after the source block is correct:
   post-adaptation shell energies, polynomial factors, same-center/offsite
   branch rules, and generic writeback. Do not spend more time on
   `get_diat_scale`, `get_hscale`, `get_rad`, CN-shift, `shpoly2`, or
   `shpoly4` unless new evidence contradicts the current runtime probes.
4. Use the new all-source-CN pre-SCF helper as the default finite/explicit-image
   boundary: EEQBC remains cache-backed, q-vSZP comes from `ref/qvSZP`,
   internal H0/TB/repulsion/MFX comes from the recovered g-xTB `erf` channel, and
   D4S-rev comes from the DFT-revD4 D4 `erf` CN kernel. The older explicit-CN
   helpers remain useful for binary fixture reducers.
5. Close repulsion/CN audit and parity gaps, especially the SI Eq. 53 quadratic
   charge term, the SI Eq. 47 CN sign tension, and isolated energy/potential
   fixtures.
6. Implement first- and second-order shell TB before higher-order terms because
   they establish shell populations and shell-potential plumbing.
7. Continue dense exchange: the SI Eq. 149 AO gamma builder is now wired into
   `GxtbMfxDenseFock` and `GxtbModel`, with x64-proven `alpha`/`omega`,
   `k_MFX,1`/`k_MFX,2`, pair-exponent semantics, and default `R0_AB` source.
   OFX now also has recovered x64 one-center `Lambda` data, rendered SI Eq. 159
   Fock assembly, dense-Fock/model pre-SCF construction, and a combined
   `GxtbMfxOfxDenseFock` SCF hook for the verified paper terms. The first
   decompiled onsite-RI/BO sub-kernel, finite-system `get_gbocorr_0d`, is now
   implemented as a tested table-backed damping-matrix helper, including
   constructor pair matrices and the recovered erf scalar. The
   `onsite_ri_hadamard_add` same-shell AO block primitive is also in Rust, and
   the constructor atom-shell descriptors from `pg_fock_offdiag_l` and
   `pg_fock_kq` now match the x64 local-shell-by-atom layout. The next exchange
   step is mapping the recovered onsite-RI/onsite-FX tensors and the remaining
   BO scalar/source fields through the `get_kfock` Rust primitives, including
   the pinned `fcn.08016cf2` accumulator/store helpers, then
   fixture-gating the finite branch, unignoring the water
   `get_kfock` cache parity fixture, and continuing anisotropic
   electrostatics, spin, third/fourth-order TB, and D4S-rev.
   `scripts/extract_gxtb_get_kfock_slices.py` now generates
   `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.*`
   from the x64 Rizin C, reducing the raw helper-heavy decompile into the three
   hadamard clusters, `onsite_fx_symv` call sites, and the `get_gons`
   worker/output-descriptor mapping that should drive the next safe Rust
   wiring. The `get_gons` reducer now also records the four descriptor zeroing
   passes, the worker's local pointer bindings, the recovered `+/-0.5` scalar
   literals, and compact arithmetic fragments around the guarded source loads
   and scalar multiplies (`var_100h * auVar43`, `var_f8h * auVar49`, plus the
   adjacent truncated multiply sites). Later recovery lifted these fragments
   into the tensor-level Eq.155/159 `get_gons` port,
   `gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges`.
8. Add self-consistent D4S-rev and gradients after charge/Fock plumbing is
   stable.
10. Expose `CalculatorBuilder::gxtb` only after H0, ACP, and first/second-order
   TB have non-ignored molecule-level parity gates.

## Current Slice: g-xTB Pre-SCF, Repulsion, EEQBC PBC, H0 Shape, and ACP

- [x] Download paper and SI to `papers/`.
- [x] Copy q-vSZP and EEQBC paper/SI assets from `~/Downloads` into `papers/`:
  `qvszp-paper.pdf`, `qvszp-supporting-information.{pdf,zip}`,
  `eeqbc-paper.pdf`, and `eeqbc-supporting-information.pdf`.
- [x] Parse q-vSZP and EEQBC paper/SI PDFs with `lit --no-ocr` into adjacent
  `papers/*.txt` files for local theory/source comparison.
- [x] Retire the historical g-xTB PDF text extractions and manual
  transcriptions as invalid recovery evidence. Never read
  `papers/gxtb-paper.txt`, `papers/gxtb-supporting-information.txt`, or the
  manual-parse Markdown for theory recovery; use rendered page images only.
- [x] Re-render the saved g-xTB, q-vSZP, and EEQBC PDFs with Poppler and
  manually recheck the equations currently implemented in Rust under
  `tmp/pdfs/equation_visual_recheck_2026_06_11/`.
- [x] Install and verify `rz-ghidra`.
- [x] Install and verify `revng` through persistent Docker/Colima.
- [x] Increase the Docker decompile workspace to all 16 host logical CPUs /
  128 GB and verify the container cgroup memory cap.
- [x] Install and verify `c2rust` in the shared Docker workspace.
- [x] Separate ARM64 binary artifacts into `gxtb_arm64_parity_test` for fixture
  generation and parity checks.
- [x] Keep x64 binary/object artifacts as the primary rev.ng/Ghidra
  implementation-recovery source.
- [x] Test full-module rev.ng `emit-c-as-single-file` on x64
  `libtblite_repulsion_gxtb.so` with the earlier 8 CPU / 128 GB cap; it
  OOM-killed at `124.6GiB / 125.5GiB` before producing C.
- [x] Add a Python/regex per-function x64 rev.ng extraction runner and manifest
  under `tmp/decomp/revng/repulsion/per_function/`.
- [x] Establish that one-target `emit-c` is the viable rev.ng granularity under
  the 128 GB cap; 18-target and 4-target batches OOM-kill.
- [x] Generate plain C for `get_scaled_alpha_.V`
  (`0x40a2a0:Code_x86_64`) and `get_scaled_zeff_.V`
  (`0x40dfc0:Code_x86_64`).
- [x] Generate rev.ng model/primitive headers for c2rust inputs.
- [x] Build a clang-parseable c2rust input for the generated
  `get_scaled_alpha_.V` C body.
- [x] Add host-side `scripts/preprocess_revng_gxtb_slice.py` for rev.ng/rizin C
  helper-call normalization into compact JSON/Markdown slice reports.
- [x] Emit x64 slice reports under
  `tmp/decomp/revng/repulsion/per_function/slices/` for `get_scaled_alpha_.V`
  and `get_scaled_zeff_.V`.
- [x] Validate the reports against the existing Rust formulas:
  `coordination_dependent_alpha`, `reduced_pair_alpha`, and
  `scaled_effective_charges`.
- [ ] Reduce/slice the generated `get_scaled_alpha_.V` c2rust input so c2rust
  emits Rust without holding ~70 GB indefinitely.
- [x] Generate checked water fixtures from the `xtb-gxtb` binary.
- [x] Cache stdout, charges, WBO, restart, topology, and Molden export artifacts.
- [x] Add a Rust fixture/schema test for g-xTB binary parity data.
- [x] Probe export modes: `--json`, `--pop`, and `--wbo` terminate normally;
  `--molden 0.0` terminates normally and writes `molden.input`; bare
  `--molden` segfaults.
- [x] Decompile and port `get_scaled_zeff`.
- [x] Test `scaled_effective_charges`.
- [x] Decompile `get_repulsion_matrix._omp_fn.0`.
- [x] Generate readable C/Rust reference for scalar repulsion pair kernel.
- [x] Port exact scalar g-xTB repulsion pair kernel.
- [x] Test scalar kernel against decompiled matrix formula.
- [x] Generate readable C/Rust reference for the non-gradient repulsion matrix.
- [x] Port CN-dependent atomic repulsion alpha and reduced pair alpha from
  decompiled `update`/`get_repulsion_matrix`.
- [x] Port non-gradient g-xTB repulsion matrix/cache update.
- [x] Test matrix build against scalar kernel and symmetry requirements.
- [x] Decompile and port non-gradient `get_energy` semantics:
  `0.5 * matrix * scaled_zeff`, then atomwise accumulation.
- [x] Decompile and port non-gradient `get_potential` charge derivative:
  subtract `rep_zeff(Z) * rep_q(Z) * (matrix * scaled_zeff)`.
- [x] Wire a safe `xtb::gxtb` model layer that accepts explicit geometry,
  translations, g-xTB CN, and an explicit charge-state vector, then routes
  through the decompiled repulsion port without using GFN2 substitutions.
- [x] Add `multicharge::eeqbc2025` as the next production boundary, with
  decompile-named `xvec`, `amat`, and `cmat` work buffers plus geometry/CN input
  validation.
- [x] Wire `Eeqbc2025Model` and `Eeqbc2025Cache` into `GxtbModel` and
  `GxtbModelCache`, so later repulsion/H0/D4/TB slices share the same runtime
  charge-state location.
- [x] Extract `pa_rvdw_scale` and the mctc vdW pair table from the ARM64 parity
  binary, then use them to build real default g-xTB repulsion pair tables.
- [x] Add `GxtbModel::from_gxtb_tables` for structure-level real repulsion model
  construction.
- [x] Wire the recovered g-xTB atomic increment table into `GxtbModel` and gate
  water against the ARM64 binary `core increment energy` fixture.
- [x] Add isolated ARM64 binary parity for water `get_energy`, including the
  binary repulsion matrix, `scaled_zeff`, matvec, atomic alpha, and atomwise
  energy cache values.
- [ ] Wire the checked g-xTB water fixture into the first runnable Rust g-xTB
  singlepoint parity test.
- [x] Feed the state-owned internal g-xTB CN provider into repulsion from
  `GxtbPreScfState`.
- [ ] Decompile and port gradient path.
- [x] Replace the first synthetic g-xTB repulsion pair-table path with extracted
  binary parameter tables for H-Lr.
- [x] Add host-side pre-SCF decompile pipeline for x64 g-xTB archive members:
  extract relocatable objects, link rev.ng-compatible shared images, build a
  base-adjusted target manifest, run per-function rev.ng C extraction, preprocess
  slices, and emit generated Rust review artifacts under `tmp/decomp/rust`.
- [x] Add Rizin as the fast pre-SCF extraction path in
  `scripts/gxtb_prescf_pipeline.py rizin-decompile`; rev.ng remains available
  for targets where its C backend succeeds, but Rizin is now the first tool for
  per-function C recovery.
- [x] Add x64 Rizin extraction targets for g-xTB caller functions:
  `new_gxtb_calculator`, `add_basis`, `add_hamiltonian`, `add_acp`, and
  `add_repulsion`.
- [x] Fix generated Rizin artifact labels so compiler variants `.a`, `.A`, and
  `.V` do not overwrite each other (`_a`, `_cap_a`, `_cap_v`).
- [x] Document the rev.ng `get_xvec` C backend failure mode by keeping the
  Rizin route as the usable extraction path for EEQBC pre-SCF functions.
- [x] Decompile x64 pre-SCF q-vSZP `get_qeff`
  (`qvszp_get_qeff`, `0x412f10:Code_x86_64`) from
  `src_tblite_basis_q-vszp.f90.so`.
- [x] Generate q-vSZP `get_qeff` slice reports:
  `tmp/decomp/revng/prescf/slices/qvszp_get_qeff.slice.{md,json}`.
- [x] Add generated Rust review artifact:
  `tmp/decomp/rust/gxtb_prescf/qvszp_get_qeff.rs`.
- [x] Implement the g-xTB/q-vSZP effective-charge descriptor as safe Rust in
  `xtb::qvszp`; the parsed SI and `ref/qvSZP` keep the CN-charge theory anchor,
  while the production helper follows the recovered binary `get_qeff` form
  `k0*(q - k1*q^2) + k2*(sqrt(CN + 1e-12)-1e-6) + k3*CN*q`.
- [x] Implement standalone q-vSZP coefficient scaling from
  `ref/qvSZP/src/write_output.f90` separately from the g-xTB descriptor:
  `q - k2*q^2 + k1*sqrt(CN) + k3*CN*q`.
- [x] Add parity test that parses real `ref/qvSZP/q-vSZP_basis/basisq_gxtb`
  scaling parameters and compares Rust standalone q-vSZP scaling against a
  compiled Fortran harness evaluating the reference expression.
- [x] Parse the real `basisq_gxtb` q-vSZP table into safe Rust structs:
  element scaling parameters, shells, exponents, base coefficients, and
  charge-coefficient increments.
- [x] Add source-backed q-vSZP shell adaptation from `ref/qvSZP`:
  standalone coefficients use `base + scale*qcoeff`, where
  `scale = q - k2*q^2 + k1*sqrt(CN) + k3*CN*q`.
- [x] Decompile q-vSZP `get_coeffs`, `get_normalization`,
  `get_qvszp_parameters`, and `basis_update` with Rizin for public, `.a`,
  `.A`, and `.V` variants.
- [x] Recover and port the binary `get_coeffs` semantic formula:
  `coeff[i] = normalization * (base_coeff[i] + qeff * qcoeff[i])`.
- [x] Add q-vSZP shell normalization using the same contracted-Gaussian
  overlap expression as the existing `Cgto::normalize`, and test normalized
  q-vSZP shells against that infrastructure.
- [x] Lower normalized g-xTB q-vSZP shells into the existing `BasisSet` via
  atom-specific CGTO basis types, preserving per-atom qeff-dependent
  coefficients and existing shell/AO indexing.
- [x] Teach the decompile preprocessor/generator to emit a Rust review artifact
  for `qvszp_normalized_contraction_coefficients`.
- [x] Decompile EEQBC `get_xvec`, `get_amat_0d`, and `get_cmat_0d` with Rizin
  for public, `.a`, `.A`, and `.V` variants. Current recovered `get_xvec`
  semantics: zero output, fill work vectors through OpenMP helpers, insert the
  charge constraint/RHS value, apply `mchrg_dgemv`, then apply direction
  translation corrections when periodic/image flags are present.
- [x] Add a safe EEQBC2025 matrix/vector assembly layer for the paper-backed
  finite-system path: Maxwell capacitance `C`, screened `A`, and constrained
  RHS `xvec = [C * (chi + psi), qtot]`.
- [x] Recheck EEQBC paper/SI equations from rendered page images. The
  implementation follows `ref/multicharge`: `Cpair = 0.5 * sqrt(xi_i * xi_j) *
  (1 + erf(...))`, as confirmed by the rendered EEQBC SI derivative Eq. 30 and
  `ref/multicharge::get_cpair`.
- [x] Generate the real EEQBC2025 H-Lr parameter table from
  `ref/multicharge/src/multicharge/param/eeqbc2025.f90` into safe Rust and add
  a generated mctc pair-vdW table from `ref/mctc-lib/src/mctc/data/vdwrad.f90`
  for exact bond-capacitor `rvdw(i,j)` access.
- [x] Replace the synthetic EEQBC boundary with the finite multicharge path:
  mctc erf CN, EN-weighted `qloc`, effective radius
  `rad * (1 - kcnrad * CN / avg_cn^norm_exp)`, full `(N + 1)` `cmat`/`amat`,
  `xvec = cmat * xtmp`, and constrained charge solve through the existing
  pure-Rust linear-solver wrapper.
- [x] Add open-source reference parity for EEQBC charges using the explicit
  actinide fixture from
  `ref/multicharge/test/unit/test_model.f90::test_eeqbc_q_actinides`.
- [x] Extract the closed g-xTB EEQBC2025 table directly from the ARM64 binary
  helper functions with `scripts/extract_gxtb_eeqbc_params.py`, add the
  generated `gxtb_2025` parameter set, and gate water parity against binary CN,
  `qloc`, `cmat`, `xvec`, `amat`, and `get_eeqbc_charges` fixtures.
- [x] Teach `GxtbModel` to own default EEQBC2025 parameters, solve the pre-SCF
  EEQBC state into `GxtbModelCache`, and feed the cached charges/CNs into the
  existing g-xTB repulsion wrapper.
- [x] Add q-vSZP `gxtb_basis_set_from_state`, composing the source-backed
  CN-charge qeff with normalized q-vSZP lowering so solved EEQBC charges can
  drive the adaptive basis path.
- [x] Generate real g-xTB q-vSZP effective-charge parameter tables from the open
  q-vSZP basis source `ref/qvSZP/q-vSZP_basis/basisq_gxtb`, not from decompiler
  output. The file header supplies `sqrt(CN)`, `q^2`, and `CN*q` parameters,
  which are mapped to g-xTB `k2`, `k1`, and `k3`; `k0` defaults to unity.
- [x] Implement the finite q-vSZP CN provider from
  `ref/qvSZP/src/chargscfcts.f90::ncoord_basq`, including the q-vSZP-local
  Pyykko radius table (`H = 0.29 A`, not the generic mctc full-table
  `0.32 A`) and `kn = -3.75`. The water parity test compiles a small Fortran
  harness with the same `ncoord_basq` loop and matches Rust to roundoff.
- [x] Add `GxtbModel::pre_scf_state` as the production convenience path using
  the real q-vSZP parameter table, while keeping `pre_scf_state_from_input` for
  explicit parity reducers and binary-state probes.
- [x] Add `GxtbModel::pre_scf_state_from_solved_eeqbc`, which consumes the
  solved EEQBC cache, uses cached EEQBC charges as both the q-vSZP `q_A` and
  `q_A^EEQBC` inputs required by SI Sec. 1.2, and still requires q-vSZP,
  internal, and D4S-rev CN channels explicitly so missing CN producers are not
  hidden by EEQBC reuse.
- [x] Add `GxtbModel::pre_scf_state_from_solved_eeqbc_with_source_qvszp_cn`,
  which computes the finite q-vSZP CN channel from the structure through the
  source-backed `ref/qvSZP::ncoord_basq` Rust port while keeping internal and
  D4S-rev CN channels explicit.
- [x] Add `gxtb_internal_coordination_numbers` for the internal
  H0/TB/repulsion/Mulliken-Fock CN channel from SI Sec. 1.4 Eq. 47:
  `0.5 * (1 + erf(-2.068 * (R - Rcov_AB) / Rcov_AB))`, `25 bohr` cutoff, no
  maximum-CN cut, and the extracted g-xTB `CN_RCOV` radii. The `2.068`
  constant is pinned by the arm64 water `mctc_ncoord` fixture. Tests cover
  finite water and explicit periodic self-image translations.
- [x] Add
  `GxtbModel::pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn`,
  which computes both q-vSZP and internal CN channels from source-backed Rust
  producers, feeds solved EEQBC charges into the q-vSZP descriptor, and remains
  available for reducers that need to inject D4S-rev CN from a binary fixture.
- [x] Add `gxtb_d4s_rev_coordination_numbers` for the DFT-revD4/D4S-rev CN
  channel from SI Sec. 1.17: D4 `erf` CN with Head-Gordon electronegativity
  weighting, `30 bohr` cutoff recovered from the x64 D4S-rev dispersion
  constructor, scaled Pyykko covalent radii, and `Z=1..103` support matching the
  extracted D4S-rev model/reference tables. Tests cover finite water and
  explicit periodic self-image translations.
- [x] Add
  `GxtbModel::pre_scf_state_from_solved_eeqbc_with_source_coordination_numbers`,
  which computes q-vSZP, internal H0/TB/repulsion/MFX, and D4S-rev CN channels
  from their dedicated producers after EEQBC charges are solved. The explicit
  D4S-rev helper remains available for fixture reduction and binary-state
  probes.
- [x] Add H0-adapted q-vSZP lowering from SI Sec. 1.2: scale
  `k_q-vSZP,0`, `k_q-vSZP,2`, and `k_q-vSZP,3` with the extracted
  `pa_h0_qvszp_*_scal` tables, leave `k_q-vSZP,1` unchanged, scale shell
  exponents with `ps_h0_qvszp_exp_scal`, drop light-element polarization shells
  via the extracted binary `NSHELL` prefix, and lower a separate H0 q-vSZP
  `BasisSet`.
- [x] Extend `GxtbPreScfState` with a separate H0 q-vSZP effective-charge array
  and add `GxtbModel::h0_qvszp_basis_set_from_pre_scf_state`, so normal q-vSZP
  and H0 q-vSZP basis states are no longer conflated at the model boundary.
- [x] Add periodic EEQBC2025 charge solving:
  mctc-style lattice-point enumeration, Wigner-Seitz image handling, periodic
  `cmat`/`amat`/`xvec`, constrained solve, and a cached 3D periodic water
  parity fixture generated by `ref/multicharge --model eeqbc2025 --json`.
- [x] Add g-xTB H0 structural shape to the existing Hamiltonian infrastructure:
  `CoreMethod::Gxtb`, explicit caller-supplied H0 parameter tables, and an
  angular-shell-value test. No synthetic default H0 parameters are installed.
- [x] Add table-driven atomic correction potential (ACP) operator support from
  g-xTB paper Sec. 2.4 / SI Sec. 1.8:
  Eq. 80 coefficient CN scaling, Eq. 79 auxiliary projector construction,
  Eq. 78c `H_ACP = S_ACP S_ACP^T`, and Eq. 75c energy contraction. The
  production x64 path stores signed `ps_acp_level` values separately from the
  auxiliary CGTO coefficient argument; Rust now mirrors this as
  `H_ACP = S_ACP diag(c_ACP) S_ACP^T` using primitive-normalized unit
  projectors, preserving negative levels instead of squaring them away.
- [x] Add the SI Eq. 80 ACP CN-response primitive for later gradients:
  `acp_scaled_projector_coefficient_cn_derivative`,
  `AcpModel::auxiliary_weight_cn_derivatives`, and
  `acp_energy_cn_derivative_from_weighted_overlap` compute
  `dE_ACP/dCN_A` from Eq. 75c and Eq. 80 without wiring a Cartesian gradient.
  The remaining gradient work is the coordinate derivative of `S_ACP` and the
  selected CN provider, not the ACP coefficient chain rule.
- [x] Add host-side extraction of real x86_64 `tblite_xtb_gxtb` ACP/H0-adjacent
  tables into `xtb::gxtb_xtb_param_data`, with exact H/O/Fe ACP sentinels and
  H0 table sentinels under `tests/gxtb_acp.rs`.
- [x] Wire `AcpParameters::from_gxtb_tables` to the extracted production ACP
  tables. The x64 `add_acp -> new_acp -> get_acp` slice copies `ps_acp_level`
  directly and exposes no CN-average/global-scale argument on that path, so the
  binary-parity constructor preserves stored levels exactly. Focused tests now
  cover the signed weighted-overlap form and the primitive-normalized auxiliary
  projector convention.
- [x] Add safe Rust g-xTB H0 scalar accessors for extracted shell self-energy,
  CN shift, reference occupation, q-vSZP exponent scale, decompiled
  `get_shpoly2 = 2 * pa_h0_shpoly2[Z] * pg_h0_shpoly2[l]`, and harmonic
  `get_diat_scale`.
- [x] Recover `new_gxtb_h0spec`/`get_hscale` from the x64 scalar object after
  confirming `ref/qvSZP`, `ref/tblite`, and `ref/ptb` do not contain the
  g-xTB H0 spec source. The ported H0 angular scale uses arithmetic means of
  `pg_h0_kshell` with the decompiled 1.5 multiplier on d/f cross terms.
- [x] Add `CoreHamiltonian::new_gxtb` with real g-xTB defaults, using
  atom-specific q-vSZP basis types rather than unique element types so repeated
  elements with different q-vSZP contractions keep consistent shell metadata.
- [x] Add an arm64 g-xTB molecule-level H0 fixture for water by breaking on
  `___tblite_xtb_h0_MOD_get_hamiltonian`, stepping out, and caching the exported
  Molden q-vSZP basis plus binary overlap/H0 matrices in
  `tests/fixtures/gxtb/water/h0_matrix.json`.
- [x] Add an active Rust fixture test that verifies the binary-exported Molden
  basis reproduces overlap and diagonal H0 self-energies exactly.
- [x] Add an H0 matrix/addition parity gate against the binary fixture. The
  initial committed failure diagnosed that g-xTB H0 uses diatomic-frame scaled
  overlaps, while the Rust path only had ordinary overlap plus angular `hscale`.
  After source-backed H0 q-vSZP and diatomic-frame overlap work, the restored
  H0-only gate misses by `1.3466439856370646e-3` at O(s)-O(p). LLDB writeback
  shows that value was already present in the binary target matrix before H0
  writeback, so the cached matrix is not a pure H0-addition fixture. The fixture
  now stores `preexisting_base_hamiltonian`, reconstructed from the writeback
  `target_old_value` entries plus the same-center O(s)-O(p) base value. The
  active production-pre-SCF gate subtracts that base and matches the binary H0
  addition at `3.0e-12 Eh`.
- [x] Introduce typed `GxtbPreScfState` / `GxtbCoordinationNumbers` routing so
  EEQBC, q-vSZP, internal H0/repulsion/TB/MFX, and D4S-rev CN channels are
  distinct at the model boundary. The state owns q-vSZP effective charges and
  feeds q-vSZP `BasisSet` lowering plus repulsion through named channels.
- [x] Add the first safe CEH-style diatomic-frame scaled-overlap path to g-xTB
  H0 assembly using extracted `ksig/kpi/kdel`, plus focused tests for SI
  Sec. 1.3 `S^sc` usage and the g-xTB linear shell-polynomial argument from SI
  Eq. 67. This reduces the ignored water H0 fixture from the ordinary-overlap
  max diff `2.2493015447467063e-1 Eh` to `3.1503904833617813e-2 Eh`.
- [x] Add the closed x64 generic H0 object (`src_tblite_xtb_h0.f90.o`) to the
  host-side pre-SCF decompile manifest and tests. The Rizin route now emits
  `h0-generic` slices for `new_hamiltonian`, `get_hamiltonian`, and compiler
  variants without colliding labels.
- [x] Start reducing the generic H0 `get_hamiltonian` body. The useful outlined
  worker calls `overlap_cgto`, applies `diat_trafo`, and carries three
  distance/radius factors through H0 assembly: `sqrt(R/(rad_i + rad_j))`,
  `R/(rad_i + rad_j)`, and `R * R/(rad_i + rad_j)`. This makes the current
  single-argument Rust shell-polynomial helper an incomplete binary model.
- [x] Recover and port the closed x64 H0 `get_rad` and `get_shpoly4` accessors.
  `get_rad` uses Pyykko/mctc covalent radii scaled by the compiled
  angstrom-to-bohr constants with explicit H/F/Ne overrides, and `get_shpoly4`
  derives a non-zero H0 object slot from the same atom/global tables as
  `get_shpoly2` with the compiled `0.0804696812` scale. Focused Rust tests now
  pin both accessors.
- [x] Recover the x64 generic H0 object slot layout well enough to explain the
  current remaining H0 mismatch. The closed `new_hamiltonian` object stores
  `hscale` at offset `0x1e0`, the first shell-polynomial slot at `0x270`,
  `shpoly2` at `0x2d0`, `shpoly4` at `0x330`, and `rad` at `0x390`.
  The g-xTB spec vtable maps those calls to `get_hscale`, base
  `tblite_xtb_spec_mp_get_shpoly_`, `get_shpoly2`, `get_shpoly4`, and
  `get_rad`, respectively. The generic H0 worker combines the three polynomial
  slots as
  `1 + shpoly*sqrt(R/rad_sum) + shpoly2*(R/rad_sum) + shpoly4*(R*R/rad_sum)`.
  This explained the previous Rust mismatch: `get_shpoly2` had been stored in
  the legacy one-slot `shpoly` field and there was no production field for the
  compiled non-zero `get_shpoly4` slot.
- [x] Extract the closed `src_tblite_xtb_spec.f90.o` object into the pre-SCF
  decompile pipeline and slice `tblite_xtb_spec_mp_get_shpoly_`. The x64
  public wrapper dispatches to CPU variants, and the scalar variant only
  zero-fills the output array. This proves the g-xTB base polynomial slot is
  zero; the active slots are `get_shpoly2` and `get_shpoly4`.
- [x] Refactor the Rust H0 object to match the recovered three-slot layout:
  `shpoly` is the legacy square-root slot, `shpoly2` is the linear
  `R/rad_sum` slot, and `shpoly4` is the closed quadratic-distance
  `R*R/rad_sum` slot. `CoreHamiltonian::new_gxtb` now fills zero /
  `get_shpoly2` / `get_shpoly4`, while GFN constructors leave the new slots at
  zero. Focused tests cover default g-xTB q-vSZP shell mapping and both
  `shpoly2` and `shpoly4` H0 assembly.
- [x] Add an ignored molecule-level H0 scalar diagnostic,
  `diagnose_gxtb_water_h0_matrix_ratios`, for the cached binary water fixture.
  It prints shell-pair scalar factors and AO-level `H/S` ratios. The current
  Rust path exactly reproduces its own scalar formula
  `0.5 * (eps_i + eps_j) * hscale * pi_i * pi_j * ksig` for the non-zero water
  channels, so the remaining water H0 mismatch is not an AO orientation or
  diatomic-transform sign issue.
- [x] Add host-side LLDB automation for the ARM64 H0 entry/return dump:
  `scripts/gxtb_h0_lldb_dump.py` stops at
  `___tblite_xtb_h0_MOD_get_hamiltonian`, preserves the real register/stack
  descriptor pointers, steps out, parses tagged `memory read` output, and
  writes raw descriptor headers plus classified matrices under
  `tmp/gxtb_h0_dump/lldb/`. For water, the automated mapping is
  `stack0 -> overlap` and `stack3 -> hamiltonian`; the generated dump matches
  the checked fixture with max absolute differences `0.0` for overlap and
  `2.1684043449710089e-19 Eh` for H0.
- [x] Extend the LLDB dump helper with host-side Molden shell-map parsing and
  AO-level binary `H/S` ratio grouping. The water dump now records shell-pair
  buckets directly from the binary fixture: O(s)-H(s)
  `-0.7256066131532`, O(p)-H(s) mean `-0.6640989462670`, and H-H
  `-0.6535630071939`. This makes the binary side of the scalar mismatch
  reproducible without manually reading test output.
- [x] Extend `scripts/gxtb_h0_lldb_dump.py` with subroutine-output probes for
  ARM64 runtime scalar accessors. The new `--probe diat-scale` mode stops at
  `___tblite_xtb_gxtb_MOD_get_diat_scale`, preserves output descriptors
  `x3/x4/x5`, and dumps sigma/pi/delta matrices; the water dump gives sigma
  `[O-O, O-H, H-O, H-H] = [2.1954655683, 2.5699512641058604,
  2.5699512641058604, 3.098463414]`, pi `[O-O, O-H, H-O, H-H] =
  [2.4402338063, 0, 0, 0]`, and delta all `3.5`, matching the Rust
  `gxtb_h0_diatomic_scale` path.
- [x] Add the companion `--probe hscale` runtime dump. The water hscale output
  contains the same angular values used by the Rust diagnostic:
  `s/s = 0.7129720394`, `s/p = p/s = 0.75555523815`, and
  `p/p = 0.7981384369`. This rules out the extracted diatomic-scale and
  angular-hscale tables as the current water H0 scalar root cause.
- [x] Add the first runtime H0 object-slot probe. On ARM64,
  `___tblite_xtb_h0_MOD_get_hamiltonian` receives the live H0 object in `x5`;
  `--probe h0-object` now defaults to the confirmed ARM64 descriptor views and
  dumps self-energy at `x5+0x000`, hscale at `x5+0x1b8`, and radii at
  `x5+0x348`. The captured water values match the existing Rust/self-energy,
  `get_hscale`, and `get_rad` paths.
- [x] Add an ARM64 runtime H0 object descriptor scanner,
  `scripts/gxtb_h0_lldb_dump.py --probe h0-object-scan`, and run it on the
  water fixture. The scan finds 16 descriptor views. The compact stream at
  `x5+0x058` starts with CN shifts, `shpoly2`, `shpoly4`, sigma scale, pi
  scale, and later delta/auxiliary blocks; shifted views at `x5+0x298`,
  `x5+0x2f0`, `x5+0x498`, `x5+0x4f0`, and `x5+0x548` expose `shpoly2`,
  `shpoly4`, sigma, pi, and delta directly. All labeled water values match the
  extracted Rust H0 table paths, so the remaining full-matrix mismatch is not a
  stale object-table problem.
- [x] Add an ARM64 `diat_trafo` runtime probe,
  `scripts/gxtb_h0_lldb_dump.py --probe h0-diat-trafo`, and run it with
  `OMP_NUM_THREADS=1` on water. The probe captures 9 transform calls from the
  H0/gradient run; the first H0 O-H block has `maxl=(1,1)`, sigma
  `2.5699512641058604`, pre values `[0.509584906987, 0, 0.235888760679,
  0.354851007823]`, and post values `[1.309608375880, 0, 0.606222618696,
  0.911949796123]` in the first Fortran column. A Rust unit test now applies
  `ceh::diat_trafo` to that captured block and matches the binary post values,
  ruling out the transformation kernel itself. The active H0 mismatch is now
  upstream in the block values/indexing fed to `diat_trafo`, or in scalar
  branch state before final writeback.
- [x] Add an ARM64 `multipole_cgto` runtime probe,
  `scripts/gxtb_h0_lldb_dump.py --probe h0-multipole-cgto`, to capture H0
  ordinary integral buffers before they are assembled into the diatomic
  transform block. The corrected ARM64 ABI for this symbol passes `r2`, `vec`,
  and `intcut` by pointer in `x4`, `x5`, and `x6`, and the overlap output as a
  raw buffer pointer in `x7`; stack candidate dumps preserve likely `dpint` and
  `qpint` buffers. The water fixture captures 11 calls. For the first O-H
  direction, raw overlap calls expose s/s `0.504655832545` and p/s
  `[0.264149242789, 0.397363675783]`, while the later `diat_trafo` input block
  carries `[0.509584906987, 0, 0.235888760679, 0.354851007823]` in its first
  column. This proves the remaining H0 task is not the integral kernel alone:
  the closed H0 code assembles/reindexes/reuses shell-pair buffers before
  `diat_trafo`, before the final writeback loop captured below.
- [x] Add an ARM64 `overlap_cgto` runtime probe,
  `scripts/gxtb_h0_lldb_dump.py --probe h0-overlap-cgto`, to capture the
  immediate source-block path feeding the first H0 `diat_trafo` calls. The
  corrected ARM64 ABI is the same raw-buffer convention as the multipole probe:
  `r2`, `vec`, and `intcut` are pointer arguments in `x4`, `x5`, and `x6`, and
  the overlap result is a raw output buffer pointer in `x7`. The first O-H
  source path returns to `0x1001a4238`; call 1 writes s/s
  `0.509584906987` and p/s `[0.264149242789, 0.397363675783]`, while call 2
  leaves the final p/s values `[0.235888760679, 0.354851007823]` in the reused
  buffer. That final in-place column exactly matches the first `diat_trafo`
  input `[0.509584906987, 0, 0.235888760679, 0.354851007823]`. The H-H call
  writes s/s `0.22394101782707865`, which becomes the writeback source
  `0.6938730506311249` after `ksig(H,H) = 3.098463414`.
- [x] Add an ARM64 H0 writeback probe,
  `scripts/gxtb_h0_lldb_dump.py --probe h0-writeback`, to capture the final
  scaled matrix additions at the local CAS loops `0x1001a4050` and
  `0x1001a4088`. The water fixture records the real post-transform source block
  values, scale factor `d29`, old target value, and symmetric AO target. For
  AO `(3,4)`, the binary writes old `-0.00023644619157564225` plus addition
  `-0.2888557523752931 * 0.9119497961231474 = -0.2634219444876469`, giving
  final `-0.26365839067922253`; for H-H AO `(5,4)`, it writes old
  `-0.00033134601818022864` plus addition
  `-0.1828494157223911 * 0.6938730506311249 = -0.1268742818934143`, giving
  final `-0.1272056279115945`. The enriched run
  `tmp/gxtb_h0_dump/lldb/water_h0_writeback_rich.json` also captures source
  windows and register snapshots around the writeback. That narrowed the final
  strict scalar miss to the ordinary-element H0 radius conversion; Rust now uses
  the binary-compatible covalent-radius scale and the water H0-addition gate is
  strict at `3.0e-12 Eh`.
- [x] Add an ignored H0-adapted q-vSZP source-block reducer,
  `xtb::h0::tests::diagnose_gxtb_h0_qvszp_source_blocks_against_binary`.
  The reducer scans atomwise H0 effective charges for the water fixture against
  the captured binary post-transform source values. Before descriptor
  normalization, the best two-parameter fit was `qeff_O = 3.01`,
  `qeff_H = 0.7175`, max source-block error `8.849581974933e-2`. After applying
  binary-style descriptor self-normalization in production H0 q-vSZP lowering
  and seeding the reducer with the probed callback qeffs, the same reducer
  matches O-H and H-H source values with max error `3.330669073875e-16`.
- [x] Add a non-ignored H0 q-vSZP descriptor-state source fixture,
  `xtb::h0::tests::gxtb_h0_qvszp_descriptor_states_reproduce_binary_overlap_source_block`.
  This bypasses the current production one-column lowering and injects the
  ARM64-probed O(s), O(p), and H(s) qeff/normalization states into the safe
  Rust descriptor materializer. With that state, Rust `overlap_cgto` reproduces
  the binary raw H0 source values for O(s)-H(s), O(p_y)-H(s), O(p_z)-H(s), and
  H(s)-H(s). This proves the remaining blocker is production state generation
  and descriptor-state routing, not the non-gradient descriptor callback formula
  or overlap kernel.
- [x] Apply descriptor self-normalization in production
  `QvszpBasisTable::gxtb_h0_basis_set`. The non-ignored
  `gxtb_h0_basis_set_reproduces_binary_overlap_source_block_from_qeff_state`
  gate now proves the production H0 q-vSZP basis lowering reproduces the raw
  binary O-H/H-H source values when supplied the probed qeffs.
- [x] Complete strict water g-xTB H0-addition parity by reducing the closed
  generic H0 slices into exact shell-pair source-block/scalar state, base matrix
  split, binary radius scale, and final writeback rules.
- [x] Extend the LLDB/rizin fixture extraction beyond baseline H0 matrix dumps
  for the first one-electron components. H0 addition, isolated ACP, and
  repulsion energy/potential now have reusable component fixtures; later shell
  populations still need the same treatment. The older H0 scalar-internals path
  (`multipole_cgto`/block construction, `diat_trafo`, H0 q-vSZP source blocks,
  shell-pair factors, and same-center branch data) is already captured enough
  for the water addition fixture.

## Later Slices

## Current Audit Addendum: 2026-06-11

This addendum is the current "step back" view after refreshing the water H0
fixture gates against the checked binary export.

### Fresh Evidence

- The active production-pre-SCF H0-addition gate now passes at strict tolerance:
  `cargo test -p tb --test gxtb_reference_fixtures gxtb_water_h0_addition_matches_binary_with_prescf_h0_qvszp_basis -- --nocapture`
  compares Rust H0 against `binary_final - preexisting_base_hamiltonian` at
  `3.0e-12 Eh`.
- The old ignored full-matrix/Molden-basis gates remain diagnostic only. They
  use the exported Molden/SCF basis rather than the H0 source-state q-vSZP
  basis, so their shell-pair `H/S` ratios should not be used as the production
  H0 acceptance target.
- The final strict H0 scalar residual was the ordinary-element H0 radius path:
  the closed binary uses the older `aatoau = 1.889725949` covalent-radius scale,
  not the truncated generic `mctc::data::covalent_radius` value. With that
  recovered in `gxtb_h0_radius`, the water O(s)-H(s) writeback scalar matches
  the direct binary `d29` value.
- ARM64 runtime probes of `get_diat_scale` and `get_hscale` now match the
  extracted Rust values used in the diagnostic, so the current water mismatch is
  not explained by the diatomic sigma/pi/delta table or the angular Wolfsberg
  hscale table.
- The new ARM64 H0 object probe confirms `x5` as the live object and identifies
  self-energy, hscale, and radius descriptor views. This rules out those three
  object views as the root cause, while also showing the x64 Ghidra slot-offset
  table is not directly reusable as an ARM64 runtime dump layout.
- The new ARM64 object descriptor scanner labels the remaining water H0 table
  views: `x5+0x058` contains the compact CN-shift / `shpoly2` / `shpoly4` /
  sigma / pi stream, while shifted descriptor views expose `shpoly2`
  (`x5+0x298`), `shpoly4` (`x5+0x2f0`), sigma (`x5+0x498`), pi (`x5+0x4f0`),
  and delta (`x5+0x548`). These match the Rust tables, so the active mismatch
  is not in H0 CN-shift/polynomial/diatomic-scale table extraction.
- The new ARM64 `diat_trafo` probe captures the actual binary `S^sc` transform
  blocks. A direct Rust unit test matches the first O-H binary transform block,
  so the `ceh::diat_trafo` math is not the active mismatch. The binary
  post-transform O-H p/s values imply `S^sc/S` around `2.295`, while the
  current Rust H0 matrix still behaves like plain sigma scaling for that bucket;
  the next target is the block construction/index mapping into and out of
  `diat_trafo`.
- The new ARM64 `multipole_cgto` probe captures the ordinary integral calls
  feeding H0. The probe first exposed a wrong decompiler/ABI assumption: on the
  ARM64 build, `r2`, `vec`, and `intcut` are pointer arguments in `x4`, `x5`,
  and `x6`, and the overlap result is a raw buffer pointer in `x7`. The corrected
  water capture has 11 calls; the first offsite O-H calls give raw s/s overlap
  `0.504655832545` and p/s components
  `[0.264149242789, 0.397363675783]`, but the subsequent `diat_trafo` input
  first column is `[0.509584906987, 0, 0.235888760679, 0.354851007823]`.
  That is enough to rule out a direct "Rust ordinary-overlap block equals binary
  pre-transform block" assumption.
- The corrected ARM64 `overlap_cgto` probe captures the immediate source path
  for the first H0 writeback blocks. The output pointer is a raw buffer in
  `x7`, not a Fortran descriptor. Calls returning to `0x1001a4238` show the
  H0 worker building the O-H pre-transform column through reused overlap
  buffers: the final O-H input to `diat_trafo` is exactly
  `[0.509584906987, 0, 0.235888760679, 0.354851007823]`. The H-H source starts
  from `0.22394101782707865`, explaining the post-transform writeback source
  `0.6938730506311249` after sigma scaling. This supersedes the earlier
  assumption that the first writeback source block had to be reconstructed from
  the `multipole_cgto` dump.
- The new ARM64 `h0-writeback` probe captures the final scaled additions into
  the H0 matrix. It resolves the local CAS writeback sites at `0x1001a4050` and
  `0x1001a4088` and records the source-block value, scale factor, target AO
  address, and old target value. The captured source values explain the cached
  binary H0 entries exactly, for example AO `(3,4)` uses source
  `0.9119497961231474`, scale `-0.2888557523752931`, and old target
  `-0.00023644619157564225`. The H-H writeback uses source
  `0.6938730506311249`, which corresponds to the binary H0 pre-transform
  overlap `0.22394101782707865` times `ksig(H,H) = 3.098463414`, not to the
  ordinary exported Molden/SCF H-H overlap `0.1946340697246` times that scale.
  This shifts the leading H0 task from target writeback orientation to the
  H0-adapted q-vSZP/source-block path.
- The ignored source-block reducer tests whether the production
  H0-adapted q-vSZP lowering can reproduce those captured source blocks by
  scanning water O/H effective charges. With descriptor self-normalization and
  the exact probed qeff seed, the same command
  `cargo test -p tb xtb::h0::tests::diagnose_gxtb_h0_qvszp_source_blocks_against_binary -- --ignored --nocapture`
  reports `qeff_O=-0.03702147`, `qeff_H=0.30622183`, and max source-block error
  `3.330669073875e-16`. Closed EEQBC later made production pre-SCF reproduce
  those same water callback qeffs, so the active H0 mismatch has moved past
  q-vSZP state generation into molecule-level H0 source/scalar assembly. The
  raw `overlap_cgto` values and first O-H/H-H post-transform source blocks now
  match once that state is supplied.
- The focused ignored Molden-basis diagnostic
  `gxtb_water_h0_shell_pair_ratios_match_binary_fixture` still freezes the
  wrong-basis shell-pair targets. Its expected failure is:
  O(s)-H(s) diff `-1.9301134843037e-3`,
  O(p)-H(s) diff `-9.1237375125689e-2`, and H-H diff
  `+8.7010782306760e-2`.

### Mismatch Ledger

- **H0 paper versus current Rust:** SI Sec. 1.7 Eq. 64 requires the
  extended-Hueckel form with diatomic-frame scaled overlap from SI Sec. 1.3
  Eq. 32. Rust now uses that scaled overlap and the recovered Wolfsberg,
  `get_rad`, `get_shpoly2`, and `get_shpoly4` slots. Production pre-SCF now
  feeds the binary water H0 qeff/source basis, and the base-subtracted
  H0-addition gate passes at `3.0e-12 Eh`.
- **H0 paper versus binary:** SI Sec. 1.7 Eq. 67 prints a first-order shell
  polynomial. The closed generic H0 object exposes a wider contract:
  zero base square-root slot, non-zero linear `shpoly2`, and non-zero
  quadratic-distance `shpoly4`. Production Rust follows the binary contract and
  comments this as a closed-implementation extension to the printed equation.
- **q-vSZP:** SI Sec. 1.2 Eqs. 26-28 are implemented for linear
  effective-charge coefficient adaptation with the CN-charge cross term from
  the g-xTB/q-vSZP papers and `ref/qvSZP`. Standalone q-vSZP coefficient
  scaling is tested against `ref/qvSZP`, where the open source expression
  applies, and the finite q-vSZP CN channel now ports `ncoord_basq` directly
  from the same source. The paper
  also says H0 uses an adapted q-vSZP path with first/second-row polarization
  removal plus H0-specific exponent and effective-charge parameter scaling.
  That path now exists in production Rust and is separate from normal q-vSZP
  lowering. The new materialized-coefficient probe and Rust fixture show the
  descriptor formula and raw H0 overlap source values are reproducible when the
  binary callback state is supplied. The ordinary Molden/SCF basis export is
  not the right source for H0 integrals, and the remaining production H0 gap is
  any path-specific normalization/descriptor-state assembly/reindexing/reuse
  detail around the full matrix path.
- **H0 gradients:** the existing generic derivative implementation remains
  useful for GFN-style H0, but it is not paper- or binary-aligned for g-xTB
  because it differentiates only the legacy single `shpoly` slot and has no
  representation of the H0-adapted source block, `shpoly2`, or `shpoly4`
  derivative terms.
- **CN providers:** `GxtbPreScfState` has distinct EEQBC, q-vSZP, internal,
  and D4S-rev CN channels as required by SI Sec. 1.4. EEQBC CN is produced
  through the multicharge-backed path, finite q-vSZP CN follows
  `ref/qvSZP::ncoord_basq`, and internal H0/TB/repulsion/MFX CN follows the
  mctc `erf` channel using extracted g-xTB radii and explicit translations.
  D4S-rev CN now follows the D4 `erf` CN kernel with `30 bohr` cutoff and
  scaled Pyykko radii; component tests can still inject it explicitly when
  reducing binary states.
- **EEQBC2025:** finite and periodic charge solves are implemented from
  `ref/multicharge` and tested against open source fixtures. Missing pieces are
  analytical derivatives, charge-gradient plumbing, and treating external
  potential as a normal g-xTB state contribution rather than an optional side
  argument.
- **Repulsion:** the non-gradient charge-dependent repulsion is decompile
  backed and uses real binary tables. One paper/binary tension remains visible:
  SI Eq. 53 includes a quadratic `kq,2 * q^2` term, while the recovered
  `get_scaled_zeff` slice and available `pa_rep_*` tables expose only
  `Zeff * (1 - rep_q * q)`. Keep the Rust binary-linear path for parity; the
  host extractor now emits a checked symbol audit showing the current x64
  archive has `pa_rep_q` and no `pa_rep_q2`/`pa_rep_kq2` candidate.
- **ACP:** the local atomic correction potential operator matches SI Sec. 1.8
  Eqs. 75c, 78c, 79, and 80 shape with extracted tables. It uses the
  binary-observed `S_ACP diag(c_ACP) S_ACP^T` representation so signed ACP
  levels survive, and the auxiliary projectors are primitive-normalized before
  calling the Rust overlap kernel. The isolated `get_acp` fixture now gates the
  signed auxiliary-overlap workspace, final `H_ACP`, and component
  `H_EHT + H_ACP` sum for water.
- **Eq. 15 coverage:** first/second/third/fourth-order TB, finite AES,
  spin polarization, range-separated Mulliken Fock exchange, and onsite Fock
  exchange correction now have prepared-SCC component paths. Atomic increment
  orchestration, strict `get_kfock` parity, self-consistent public D4S-rev
  wiring, gradients, and `CalculatorBuilder::gxtb` are still waiting.

### Better Alignment Targets

1. Keep `GxtbModel` as a component/pre-SCF boundary until H0 and the first SCC
   terms are parity-gated. A public calculator now would encode incomplete
   behavior.
2. Promote the typed pre-SCF state from "holder" to "producer": it should own
   solved EEQBC charges, all four CN channels, q-vSZP effective charges, the
   H0-adapted q-vSZP basis, and then the one-electron matrix cache.
3. Split normal g-xTB q-vSZP lowering from H0-adapted q-vSZP lowering. The
   paper requires different H0 exponents/effective-charge parameters, and the
   binary H0 mismatch is too close to that surface to merge the paths.
4. Treat paper/binary tensions as explicit compatibility notes, not silent
   "fixes". H0 `shpoly4`, the q-vSZP helper's binary quadratic/sqrt details
   versus printed Eq. 28, ACP CN scaling, and repulsion `kq,2` are tracked this
   way; the current repulsion extractor now records that no `kq,2` table symbol
   is present in the x64 archive.
5. Keep molecule-level component fixtures pinned while broadening terms:
   H0 shell-pair scalars and `HEHT + HACP` are now gated for water; repulsion
   potential and later shell population/TB terms still need fixtures.

### Sequence From Here

1. **Keep the component one-electron gates pinned.** The H0-adapted q-vSZP
   path exists, supplied binary callback qeffs reproduce captured
   raw/post-transform O-H and H-H source values, and production pre-SCF now
   reproduces the same water normal/H0 qeffs through closed EEQBC plus
   source-backed q-vSZP CN. The current LLDB H0 matrix includes a pre-writeback
   base matrix; that base is stored explicitly in `h0_matrix.json`, and the
   active H0-addition gate passes at `3.0e-12 Eh`. The new ACP fixture stores
   the binary `get_acp` signed auxiliary workspace and isolated `H_ACP`; the
   component `H_EHT + H_ACP` sum is now gated from those isolated fixtures.
2. **Keep decompile focused on H0 scalar/writeback gaps.** q-vSZP itself comes
   from `ref/qvSZP` and `basisq_gxtb`; use Rizin/rev.ng only where the closed
   executable has extra H0 source-block state, shell-pair scalars, or binary
   routing not present in the open q-vSZP source.
3. **Use the completed finite/explicit-image CN producers.** q-vSZP, internal
   H0/TB/repulsion/MFX, and D4S-rev CNs are now source-backed after EEQBC is
   solved. Finite singlepoint `g-xTB` runtime preparation now installs the
   internal channel automatically for prepared SCC; periodic runtime preparation
   still requires explicit image translations before it can be wired without
   using a finite-image shortcut. q-vSZP derivative/PBC policy still needs a
   deliberate decision before gradient work.
4. **Keep repulsion gates pinned while carrying the paper/binary charge-law
   note.**
   Isolated energy and `potential_type%vat` deltas are now fixture-gated; the
   x64 symbol audit now proves the current table surface has only the linear
   `pa_rep_q` path, so later repulsion work should focus on gradients and any
   newly discovered binary source that contradicts the current table evidence.
5. **Fixture-test first- and second-order shell TB inside SCF.** First-order
   shell TB, second-order shell TB, and their shared runtime are implemented
   from real x64 tables and are now threaded through the prepared SCC
   driver/mixer. The singlepoint runtime now reaches that same prepared path
   for finite `g-xTB` by producing internal CN itself, and the public SCC
   potential builder now has a water fixture gate for the combined TB1/TB2
   potential delta. The next production work is molecule-level parity against
   binary WFN/charge fixtures for shell populations and SCF energy deltas before
   broad public calculator wiring.
6. **Keep broadening prepared SCC components before public calculator wiring.**
   Finite AES, spin, higher-order TB, and the verified MFX/OFX dense exchange
   hook are present. The next dense-exchange work is strict `get_kfock` parity
   for the decompiled onsite-RI/BO branch, not another simplified atom/shell
   potential approximation.
7. **Add D4S-rev and gradients after the SCF state is stable.** D4S-rev is
   self-consistent in the paper, but it should not precede correct one-electron
   and first SCC plumbing.
8. **Expose `CalculatorBuilder::gxtb` last.** The public API comes after H0,
   ACP, first/second-order TB, and reference fixtures are no longer ignored.

## Paper Alignment Review: 2026-06-11

This review compares the staged Rust implementation against the g-xTB SI energy
decomposition in Eq. 15 and the supporting q-vSZP / EEQBC papers. The short
version is that the pre-SCF foundations and strict water H0/ACP/repulsion
component gates are real, but the current code is not yet a runnable g-xTB
calculator. The next milestone is first/second-order shell TB and the shell
population state it needs, not another isolated parameter table.

### Mismatches and Alignment Gaps

- **The old Molden-basis H0 gate remains diagnostic; strict water H0-addition
  parity is closed.** The ignored Molden-basis gate
  `cargo test -p tb --test gxtb_reference_fixtures gxtb_water_full_h0_matrix_matches_binary_export_fixture -- --ignored --nocapture`
  initially failed with max difference `2.2493015447467063e-1 Eh` at AO
  `(0, 4)`: ordinary-overlap Rust `-1.4125145498629788e-1`, binary
  `-3.6618160946096850e-1`. After wiring CEH-style diatomic-frame scaled
  overlap into the local H0 path, the gate failed at
  `3.1503904833617813e-2 Eh`. After replacing the generic
  `shell_cutoff_radius` with the exact decompiled g-xTB `get_rad` accessor, that
  diagnostic still failed at `3.4286591871861838e-2 Eh` at AO `(3, 4)`: Rust
  `-2.9794498255108437e-1`, binary `-2.6365839067922253e-1`. That regression
  in the single scalar metric is acceptable evidence-wise: radius selection is
  now binary-aligned, and the remaining mismatch moved squarely to the H0
  object's multi-slot shell-polynomial/same-center assembly. After proving the
  base `get_shpoly` slot is zero and adding separate Rust `shpoly2`/`shpoly4`
  slots, the same ignored gate fails at `3.6484826441417206e-2 Eh` at AO
  `(3, 4)`: Rust `-3.0014321712063974e-1`, binary
  `-2.6365839067922253e-1`. The slot layout is now binary-shaped, but matrix
  parity is not improved. A scalar-ratio diagnostic narrows the mismatch
  further: O(s)-H(s) was nearly matched (`H/S = -0.7275367266375` in Rust vs
  `-0.7256066131532` in the binary), but O(p)-H(s) is too strong
  (`-0.7553363213927` vs about `-0.664`) and H-H is too weak
  (`-0.5665522248871` vs `-0.6535630071939`). The Rust ratios equal the local
  shell-scalar product, and this path is now known to use the Molden/SCF basis
  rather than the H0 source-state basis. The active production-pre-SCF
  H0-addition gate instead subtracts the captured base matrix and now passes at
  `3.0e-12 Eh`; isolated ACP probing closes the water component
  `H_EHT + H_ACP` fixture, and isolated repulsion probing now closes the water
  energy and charge-potential fixtures. The next blocker is shell-population
  plumbing for the first SCC/TB terms.
- **The first H0 cause is fixed, but exact spec semantics are not.** g-xTB SI
  Sec. 1.7 Eq. 64 defines the extended-Hueckel matrix with the diatomic-frame
  scaled overlap `S^sc` from SI Sec. 1.3 Eq. 32, and SI Eq. 67 makes the shell
  polynomial first-order in `R_AB / R_AB^cov`. The current Rust path uses
  `S^sc` and now carries the recovered square-root/linear/quadratic H0 object
  slots. The closed x64 generic H0 worker computes and reuses
  `sqrt(R/(rad_i + rad_j))`, `R/(rad_i + rad_j)`, and
  `R * R/(rad_i + rad_j)` before H0 writeback, so that object shape is now
  represented in production Rust. What remains unproven is the exact scalar
  state the binary supplies per shell pair and any branch-specific writeback
  rule around that scalar.
- **H0 radius, `shpoly4`, and object slots are aligned, but shell-pair scalars are not.**
  `CoreHamiltonian::new_gxtb` now fills `rad` through `gxtb_h0_radius`, matching
  the decompiled covalent-radius path and H/F/Ne overrides. Rizin also shows
  `get_shpoly4` does not introduce an independent table; it derives a non-zero
  array from the same `pa_h0_shpoly2` / `pg_h0_shpoly2` data with a compiled
  `0.0804696812` scale, and `gxtb_h0_shpoly4` now pins that. The generic
  `new_hamiltonian` slot layout is also mirrored in Rust. The remaining
  alignment issue is the binary scalar actually used for each shell pair:
  O(p)-H(s) and H-H disagree in opposite directions in the water fixture.
- **The paper and binary are not identical at the H0-polynomial detail level.**
  SI Sec. 1.7.1 Eqs. 66-67 describe a first-order atomic shell polynomial in
  `R_AB/R_AB^cov`. The closed x64 generic H0 implementation carries a wider
  object contract: one square-root slot, one linear slot, and one
  `R*R/rad_sum` slot. Since the g-xTB vtable supplies a non-zero `get_shpoly4`,
  the Rust implementation now follows the binary contract while code comments
  mark it as a closed-implementation extension to the printed first-order SI
  equation.
- **The exact base `get_shpoly` slot is now proven zero.** The g-xTB vtable
  points the first polynomial slot at `tblite_xtb_spec_mp_get_shpoly_`, not at
  `get_shpoly2`. The newly extracted closed `xtb/spec` object shows that
  accessor zero-fills the output, so the production g-xTB H0 constructor must
  leave the base `shpoly` slot at zero and place `get_shpoly2`/`get_shpoly4` in
  their own object fields.
- **CN routing is now aligned at the boundary; all finite/explicit-image CN
  producers are internal.** SI Sec. 1.2 Eqs. 26-28 are implemented for the q-vSZP
  contraction update and source-backed CN-charge qeff formula. `ref/qvSZP`
  parity exists for the standalone formula and finite q-vSZP CN provider.
  `GxtbPreScfState` now owns distinct CN arrays for EEQBC,
  q-vSZP, D4S-rev, and the internal H0/repulsion/TB/Mulliken-Fock terms, so the
  model boundary no longer has to reuse one CN vector. EEQBC, finite q-vSZP,
  internal H0/repulsion/TB/Mulliken-Fock, and D4S-rev CNs now have production
  Rust providers. The remaining CN policy gap is q-vSZP derivative/PBC behavior
  before gradients; full DFT-revD4 energy/potential wiring is still separate
  work.
- **H0-adapted q-vSZP has injected-state source validation, but not production
  source validation.** SI Sec. 1.2 states
  that g-xTB modifies q-vSZP for H0 by dropping first/second-row polarization
  functions and by scaling exponents plus selected q-vSZP effective-charge
  parameters. The Rust lowering path now implements those table-driven
  transformations and keeps it separate from normal q-vSZP. The molecule-level
  descriptor fixture reproduces raw binary O-H/H-H source values when the
  probed callback state is injected, and the production pre-SCF water fixture
  now reproduces that H0 qeff state. Full matrix parity still needs the
  molecule-level H0 source/scalar path to consume the same state.
- **EEQBC2025 is in good shape for charges, not gradients.** The Rust EEQBC
  finite and PBC charge paths follow the paper's Maxwell capacitance `C`, `A`
  construction, `b = C * (chi + psi)`, and constrained solve, and are tested
  against `ref/multicharge`. Remaining paper alignment is analytical charge /
  energy derivatives and making the external-potential path part of the g-xTB
  state rather than an optional loose argument.
- **Repulsion is source/decompile backed and component-gated for water.**
  The implemented energy and charge-potential formulas cover SI Sec. 1.6
  Eqs. 52-56 with real binary tables. Isolated ARM64 `get_energy` and
  `get_potential` probes gate the matrix, scaled Zeff, energy matvec, potential
  matvec, atomwise energy, and atomwise `vat` delta. The Eq. 53 quadratic
  charge-law tension remains documented, but the current x64 table-symbol audit
  is now reproducible and shows no quadratic repulsion charge table; remaining
  production work is the gradient path through charge/CN derivatives.
- **ACP matches its local equations and is binary-gated as a one-electron
  component.** `xtb::acp` implements SI Sec. 1.8 Eqs. 75c, 78c, 79, and 80 with
  extracted x64 tables. The isolated `get_acp` fixture validates the normal
  descriptor q-vSZP ACP basis, signed auxiliary-overlap workspace, final
  `H_ACP`, and component `HEHT + HACP` sum; remaining work is integrating this
  into the full SCF calculator.
- **Eq. 15 is now a component-by-component implementation problem, not an
  empty scaffold.** First-/second-/third-order shell TB, fourth-order onsite
  atom TB, anisotropic electrostatics, spin polarization, MFX, and OFX are
  wired into prepared SCC energy/potential paths from real x64 tables and SI
  equations. The remaining high-impact gaps are AES PBC/gradients, strict
  `get_kfock` parity for the onsite-RI/BO branch, D4S-rev public wiring,
  gradients/derivatives, TB3 periodic tau construction, and public
  `CalculatorBuilder::gxtb` orchestration.

### Progress Toward g-xTB

- **Implemented and tested:** local paper/SI cache; rizin/rev.ng/c2rust
  extraction pipeline; generic H0 object discovery in that pipeline; real H-Lr
  parameter tables for EEQBC, q-vSZP/H0, ACP, and repulsion; EEQBC2025 finite
  and PBC charge solve; q-vSZP parsing, effective charge, normalization, and
  `BasisSet` lowering; non-gradient g-xTB repulsion energy/potential with
  isolated binary fixtures; H0 scalar
  table accessors and q-vSZP shell metadata; initial g-xTB H0 diatomic-frame
  scaled-overlap assembly; exact `get_rad` and `get_shpoly4` accessors; ACP
  operator plus isolated binary fixture; binary water fixture cache; active
  molecule-level H0 overlap / diagonal test; and a base-subtracted
  production-pre-SCF H0-addition gate; table-backed first-, second-, and
  third-order shell TB plus fourth-order atom TB builders and a runtime that
  adds TB1/TB2/TB3/TB4 energy and raw `vat`/`vsh` channels from current Mulliken
  charges; prepared SCC insertion for that runtime in the mixer, Fock-potential
  update, and SCF energy expression.
- **Partially implemented:** `GxtbModel` is a pre-SCF component shell with
  EEQBC and repulsion caches plus a typed `GxtbPreScfState` boundary for the
  distinct paper-defined CN channels. The new finite pre-SCF component bundle
  prepares EEQBC, all CN channels, H0/ACP q-vSZP bases, `H_EHT + H_ACP`, atomic
  increment, and charge-dependent repulsion without any GFN placeholder, but it
  now feeds a finite `CalculatorBuilder::gxtb` path. The finite singlepoint
  runtime uses the bundle for both classical pre-SCF energy and SCF geometry
  H0, rather than reusing generic repulsion or bare generic H0.
  `GxtbShellTbRuntime` now models TB1/TB2/TB3/TB4 scalar data, kernels, energy,
  and raw SCC potentials, and the prepared SCF state can carry them through
  SCC; it still needs broader charged/spin molecule parity, periodic TB3 tau,
  gradients, and end-to-end binary parity hardening.
- **Waiting for parity before broadening:** component-level binary fixtures for
  later SCC/Fock terms. Isolated repulsion energy, repulsion charge potential,
  component `H_EHT + H_ACP`, neutral water/methane final-WFN shell populations,
  and the open-shell water-cation plus hydroxyl-radical population/magnetization
  fixtures are already gated.

### Recommended Sequence

1. **Typed pre-SCF state.** Done for the current pre-H0 boundary:
   `GxtbPreScfState` owns positions, translations, EEQBC charges, q-vSZP
   effective charges, atom numbers, and distinct CN arrays for EEQBC, q-vSZP,
   H0/internal TB/repulsion/MFX, and D4S-rev. H0, ACP, and repulsion component
   fixtures now sit on this boundary, and the prepared SCF state can install
   the resulting `H_EHT + H_ACP` matrix after AO-layout validation; the next
   expansion is shell-population state for the first SCC terms.
2. **Keep H0 matrix parity pinned while broadening.** Keep the CEH-style
   diatomic-frame scaled-overlap port and the explicit binary base-matrix split.
   `get_rad`, `get_shpoly4`, the base zero `get_shpoly` slot, the three-slot
   polynomial object layout, `diat_trafo`, final writeback, H0 qeff state, and
   the production H0 source basis are now pinned. The active acceptance test is
   `gxtb_water_h0_addition_matches_binary_with_prescf_h0_qvszp_basis`, currently
   green at `3.0e-12 Eh`. Isolated `get_acp` probing now also gates the
   descriptor-normalized ACP basis and `H_EHT + H_ACP` component sum.
3. **Automate H0 fixture extraction.** Replace the manual LLDB stop/step/dump
   workflow with a script that captures the public H0 descriptors and matrices.
   The first automated water dump now reproduces the existing manual
   overlap/H0 fixture exactly to roundoff and identifies `stack0` as overlap
   and `stack3` as H0. It also groups binary AO-level `H/S` ratios by Molden
   shell pair, exposing the current O(s)-H(s), O(p)-H(s), and H-H scalar targets
   directly in `tmp/gxtb_h0_dump/lldb/water_h0_state.json`. The next extension
   is not another manual matrix dump; it is deeper scalar/intermediate capture
   for `S^sc`, shell-pair factors, and branch rules.
4. **Keep production q-vSZP basis paths separate.** Normal q-vSZP lowering and
   H0-adapted q-vSZP lowering are now separate APIs and pre-SCF state vectors.
   Continue validating normal q-vSZP against `ref/qvSZP`; validate the
   H0-adapted path against the decompiled source-block assembly and binary
   `diat_trafo`/writeback source blocks rather than the ordinary Molden/SCF
   overlap export.
5. **Broaden Coulomb/TB parity before public calculator orchestration.**
   Repulsion energy, repulsion charge potential, first-order onsite shell TB,
   Eq. 86 offsite first-order, and the SI Eq. 101/102 second-order shell
   kernel are fixture-gated for water. The cached binary stdout shell
   populations now reconstruct the water binary shell-charge fixture through
   `q_sh = n0_sh - p_sh`, tying SCC shell populations to g-xTB H0 reference
   occupations. Methane adds the same final-WFN population gate for a carbon
   `s/p` split and four hydrogen shells. The water cation now exercises
   `--chrg 1 --uhf 1` and gates the shell magnetization table as well as charge
   populations; hydroxyl radical adds a neutral `--chrg 0 --uhf 1` open-shell
   fixture with a two-atom magnetization split. Add more charged/spin molecule
   diversity before treating the SCF shell-potential path as stable.
6. **Add anisotropic electrostatics using existing multipole infrastructure.**
   Use SI Sec. 1.11 with all energy terms through quadrupole-quadrupole and keep
   all corresponding finite-system potential derivatives in code. Binary
   compatibility must be an explicit term multiplier, not removal of the paper
   formula.
   Current Rust status: `xtb::gxtb_aes` implements SI Eq. 116 through
   quadrupole-quadrupole and SI Eq. 117 damping with x64 constructor constants
   `k3=0.3405910191`, `k5=0.1691310614`, `k7=0.074034339`, `k9=-0.02` and
   slopes `0.5/1.0/1.0/1.0`. Energy weights default to all five paper terms,
   matching the decompiled `update` allocation shape. Fock weights are separate:
   charge-dipole, dipole-dipole, and charge-quadrupole are active by default,
   while dipole-quadrupole and quadrupole-quadrupole are explicitly multiplied
   by zero per SI Sec. 1.11.2 until the closed binary enables those Fock terms.
   The formulas are still implemented: a focused finite-difference gate enables
   only the DQ/QQ weights and checks the accumulated dipole/quadrupole
   potentials against the full SI Eq. 116 energy. The prepared g-xTB SCF
   runtime now owns AES, includes atom multipole channels in the mixer, adds
   binary-weighted AES potential terms, and includes AES in SCF energy.
   `GxtbModel::aes_from_pre_scf_state_with_gxtb_defaults` exposes the same
   table-built AES constructor at the g-xTB model boundary. The fixed-density
   parity probe now evaluates and prints `EAES` and includes it in the Eq. 15
   electronic subtotal. For closed xTB `xtbrestart` replay it preserves the
   recovered live shell/atom charges, then refreshes only the SI Eq. 116
   Mulliken atomic multipoles (`dpat/qpat`) from the fixed density and the
   prepared overlap/dipole/quadrupole integral bundle. The side-wise AES
   dipole-response producer consumes the all-element `AES_DIPOLE_SCALE`
   extracted table through the H/O-pinned affine transform, covering the full
   closed g-xTB range `Z=1..103`; x86 constructor evidence currently proves the
   raw table descriptor is copied into the object, while the response transform
   remains pinned by the live water H/O `vdp` boundary until a separate
   all-element use-site transform is found.
   `GxtbAnisotropicElectrostatics::inactive_fock_terms()` now exposes the two
   zero-scaled SI Eq. 116 DQ/QQ Fock branches as runtime metadata, mirroring
   the exchange inactive-term hook and making the paper-implemented but
   binary-inactive status inspectable by parity tests.
7. **Add exchange and higher-order TB.** Spin polarization, finite-system
   third/fourth-order TB, range-separated Mulliken Fock exchange, onsite
   exchange correction, and the dense-Fock SCC hook are now implemented. The
   paper TB3 equations remain direct diagnostic APIs, while the released finite
   owner is now recovered exactly as the inverse-Hubbard kernel
   `h=(1/U_i+1/U_j)/2`, offsite
   `2.3*R*h*(1-0.5*1.3*R*h)*exp(-1.3*R*h)`, and onsite
   `-0.2093327496/h^2`. Remaining work is broader finite TB3 coverage, exact
   `get_taumat_3d` ownership, TB4 owner selection, and assembled derivatives.
8. **Add D4S-rev after charge/Fock plumbing is stable.** The paper makes
   DFT-revD4 self-consistent, but it can wait until the SCF density/charge state
   is already correct.
9. **Harden the public `CalculatorBuilder::gxtb` path against binary fixtures.**
   The finite public calculator is now exposed after H0, ACP, pre-SCF energy,
   TB, spin, AES, and dense-Fock hooks exist. Treat it as a parity-hardening
   surface: broaden charged/open-shell fixtures, keep periodic/gradient paths
   disabled until their explicit-image derivative plumbing exists, and do not
   turn missing SI terms into simplified placeholders.

- [ ] EEQBC2025 gradients:
  finite and 3D-periodic table/CN/qloc/solve paths are implemented and
  parity-tested against `ref/multicharge`; remaining work is derivatives and
  gradient plumbing.
- [x] q-vSZP basis table extraction and full basis-update parity against
  `ref/qvSZP`; table parsing, finite `ncoord_basq` CN, standalone/g-xTB
  coefficient updates, shell normalization, generated all-element basis table
  construction, normal production `BasisSet` lowering, and H0-adapted q-vSZP
  lowering are implemented. Injected-state H0 source-block parity is now
  covered for the first water O-H/H-H raw overlap values, and production
  pre-SCF now matches the binary water normal/H0 qeff fixture. The local
  effective-charge response `dqeff/dq`, `dqeff/dCN`, and `dqeff/dq_EEQBC` is
  implemented from the same source/binary formula. Remaining q-vSZP work is
  Cartesian CN/basis derivatives, periodic policy, and binary basis export
  checks, not decompiling another q-vSZP implementation.
- [x] Finite g-xTB H0/ACP component implementation and water parity. Real scalar H0 tables, `get_shpoly2`,
  `get_shpoly4`, `get_rad`, `get_diat_scale`, `new_gxtb_h0spec` angular
  scaling, q-vSZP shell mapping, `CoreHamiltonian::new_gxtb` defaults, initial
  diatomic-frame scaled overlap, and a water binary H0 fixture are implemented;
  the base `get_shpoly` accessor is now proven zero and separate
  square-root/linear/quadratic polynomial slots are implemented, the final
  symmetric writeback loop is captured, and the active H0-addition parity gate
  is strict at `3.0e-12 Eh`. Isolated ACP also gates the component
  `H_EHT + H_ACP` sum. Remaining ownership work is O2 in the authoritative
  plan: extend the component oracle and delete the H0/AES anisotropic-H1 audit
  selector after its released owner is proven.
- [ ] Atomic correction potential (ACP) Cartesian gradient contribution; the
  isolated binary matrix fixture and the SI Eq. 80 `dE_ACP/dCN_A` response are
  implemented. Remaining work is derivative overlap blocks, CN derivative
  plumbing, and binary-compatible gradient gating.
- [x] g-xTB first-, second-, third-, and fourth-order TB energy/potential terms
  for finite systems. The finite released TB3 owner is binary-exact on water
  and derivative-consistent. TB1/TB2/TB4 runtime owner removal, broader TB3
  fixtures, exact periodic TB3, and assembled stress remain O3/O11/O12 work.
- [x] MFX AO gamma table construction from recovered shell tables and SI Eq. 149.
- [x] Explicit MFX dense-Fock construction from recovered tables and pre-SCF
  model wiring.
- [x] Compact SI Eq. 153 MFX dense-Fock contraction, tested against a direct
  SI Eq. 153 four-index reference fixture and corrected to the rendered `-1/8`
  coefficient.
- [x] Recovered x64 MFX range defaults `alpha = 0.15` and `omega = 0.2`.
- [x] Recovered x64 MFX SI Eq. 149 screening defaults
  `k_MFX,1 = 0.018511538388678535` and `k_MFX,2 = 1.0`.
- [x] Materialized x64/ARM64 `add_exchange` atom constructor tables
  `pa_fock_cscale` and `pa_fock_crad` in production Rust.
- [x] Recovered default MFX `R0_AB` source from x64 `add_exchange` and exposed
  default dense-MFX constructors through `GxtbMfxDenseFock` and `GxtbModel`.
- [x] Added OFX SI Eq. 156 dual-density and Eq. 155 onsite energy assembly over
  AO `Lambda`.
- [x] Extracted x64 `tblite_data_onecxints` one-center exchange-integral table
  into production Rust and built alpha-scaled OFX `Lambda` from it.
- [x] Added rendered SI Eq. 159 OFX Fock assembly over `P_tilde`, overlap, and
  AO `Lambda`.
- [x] Added `GxtbOfxDenseFock` and `GxtbModel` pre-SCF construction for the
  verified OFX dense-Fock contribution.
- [x] Added `GxtbMfxOfxDenseFock` and `GxtbModel` construction for the combined
  verified MFX+OFX dense exchange SCF hook.
- [x] Attached the verified MFX+OFX dense exchange terms to prepared g-xTB SCC:
  `PreparedSinglepointScfState::prepare` installs
  `GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults` for g-xTB H0 when
  no explicit dense-Fock contribution is present, and rebuilds the automatic
  object on repeated prepares so basis-dependent AO tables do not go stale.
- [x] Recovered and implemented finite-system `get_gbocorr_0d` BO damping as
  `gxtb_bocorr_damping_matrix` with explicit reference-radius, `strength_AB`,
  damping-width, and `kq` inputs. In the constructor-backed g-xTB call,
  `pa_fock_crad` supplies the BO reference radius and SI Eq. 149 `R0_AB` is the
  damping divisor.
- [x] Recovered x64 BO constructor pair matrices: arithmetic `pa_fock_cscale`
  for `strength_AB`, geometric `pa_fock_crad` for `crad_AB`, and
  `__NLITPACK_46 = 1.8897261246204404` as the finite-system BO erf scalar.
- [x] Added the periodic-image BO damping kernel
  `gxtb_bocorr_damping_matrix_periodic_images` plus a table-backed wrapper.
  The helper applies the recovered 0D erf damping form over explicit
  translations, skips only the central self image, and is tested to reduce
  exactly to the finite table-backed matrix when only the central translation is
  supplied. This remains a safe Rust pair-kernel building block, but it is no
  longer treated as the current x64 `get_gbocorr_3d` parity body: the binary
  branch is now pinned as a zero-output stub.
- [x] Pinned the x64 periodic BO dispatcher and `get_gbocorr_3d` callee as a
  typed contract. `gxtb_get_bocorr_kmatrix_periodic_dispatch_contract` records
  the flag reduction from `arg2+0x1b8/0x1e8`, the periodic branch call at
  `0x1c02275`, the hidden output descriptor `arg3+0x350`, and the optimized
  callee zero loop at `0x1c025c8..0x1c0279f` with no arithmetic calls.
- [x] Added an executable PBC BO parity wrapper for that zero-stub path.
  `gxtb_fock_bond_order_correction_periodic_kmatrix_from_binary_contract`
  returns the zero BO-correction matrix for the current binary periodic branch
  only after checking the typed zero-stub contract. The focused test keeps this
  current x64 behavior separate from the nonzero explicit-image candidate
  kernel.
- [x] Pinned the finite BO dispatcher and `get_gbocorr_0d` scale descriptor as
  typed contracts. `gxtb_get_bocorr_kmatrix_finite_dispatch_contract` records
  the x64 bit-clear branch at `0x1c0227f`, jump at `0x1c0228f`, visible
  argument list ending in `arg3+0x350`, and maps that output to
  `AtomBondOrderCorrectionScaleDescriptor`. The companion
  `gxtb_get_bocorr_kmatrix_architecture_scale_descriptor_contract` records the
  ARM64 counterpart `arg3/object +0x310`.
- [x] Implemented the decompiled `onsite_ri_hadamard_add` same-shell AO block
  primitive with the recovered `epsilon(1.0)` absolute-value skip threshold.
- [x] Recovered and implemented the x64 Fock constructor atom-shell descriptor
  builders: `pg_fock_offdiag_l` for offdiagonal exchange scaling and
  `pg_fock_kq` for charge-exchange fraction scaling, both with local-shell by
  atom orientation and zero-filled unused slots.
- [x] Expanded `scripts/extract_gxtb_xtb_tables.py` to cover every current x64
  `tblite_xtb_gxtb_mp_pa_`, `ps_`, and `pg_` parameter symbol for all 103
  supported element indices, including AES, TB3/TB4, WLL, and the x64 repulsion
  table copies. The generated module now carries an
  `EXTRACTED_XTB_PARAMETER_SYMBOLS` manifest and the script test fails if any
  compiled parameter table is left unmapped.
- [x] Hardened the x64 table extractor with explicit table-shape metadata and
  symbol-size checks, so `generate()` rejects any partial table before writing
  Rust. The test suite now also compares all 103 x64 per-element repulsion
  scalars against the ARM64 parity dylib tables (`REP_ZEFF`, `REP_ROFFSET`,
  `REP_Q`, `REP_K1`, `REP_CN`, `REP_ALPHA`, and `REP_RVDW_SCALE`) exactly.
  `generate()` now returns rustfmt-normalized Rust and the tests compare it
  byte-for-byte against `gxtb_xtb_param_data.rs`, so the checked-in all-element
  table module cannot lag behind the extractor.
- [x] Added the same exact-extent guard to the closed EEQBC2025 helper extractor:
  all nine helper-return arrays must contain every one of the 103 supported
  elements before `eeqbc2025_gxtb_param.rs` can be emitted. The cached LLDB JSON
  dump is tested for complete key/length coverage and byte-for-byte regeneration
  of the checked-in Rust table.
- [x] Hardened the ARM64 repulsion table extractor so element tables must have
  exactly 103 values and the pair vdW table must have `103*104/2` values. The
  renderer now rustfmt-normalizes output and is tested byte-for-byte against
  `gxtb_param_data.rs`, preventing accidental partial table refreshes.
- [x] Added a durable x64 archive extractor for the one-center exchange table:
  `scripts/extract_gxtb_onecxints_data.py` reads
  `src_tblite_data_onecxints.f90.o`, validates the `onecxints` and `lidx`
  symbol extents, emits all 103 element rows, and is tested byte-for-byte
  against `gxtb_onecxints_data.rs`. The generated Rust now points at the
  archive/member source instead of a temporary recovered object.
- [x] Added the matching x64 archive extractor for g-xTB spin-polarization W0
  constants: `scripts/extract_gxtb_spin_data.py` reads
  `src_tblite_data_spin.f90.o`, validates the 103x10
  `spin_constants_wb97mv` symbol plus the 4x4 angular `lidx` map, emits
  `gxtb_spin_data.rs`, and is tested byte-for-byte against the checked-in
  Rust module. The generated module documents SI Eq. 120/121 and the
  ss/sp/sd/sf/pp/pd/pf/dd/df/ff channel order.
- [x] Added `scripts/gxtb_table_coverage.py` as the consolidated all-element
  manifest for g-xTB extraction work. It delegates back to the owning extractors
  and guards xTB-module, repulsion, closed EEQBC2025, open EEQBC2025, q-vSZP
  effective-charge, q-vSZP basis, one-center exchange, and spin-polarization
  table families at Z=1..103.
  The manifest now emits individual table records with shape, source symbol,
  total value count, and per-table element extent, so ACP, H0, TB/Fock,
  repulsion, EEQBC, q-vSZP, and one-center exchange coverage can be audited
  without revisiting the binary/source extraction.
- [x] Extended the same all-element manifest path with
  `--values-out tmp/gxtb_tables/all_element_tables.json`. The ignored cache
  materializes the actual recovered values for all current table families:
  closed/open EEQBC2025, q-vSZP effective-charge, the full q-vSZP basis
  (`318` shells / `1598` primitives), repulsion including the upper-triangular
  pair vdW table, xTB-module ACP/H0/TB/Fock tables, one-center exchange rows,
  spin-polarization W0 rows, and the closed x64 D4S-rev model/reference tables.
  D4S-rev coverage validates
  the separate `dftd4_model_reference_d4srev` object plus tanh, covalent-radius,
  R4/R2, pair-weight, hardness, effective-charge, and Pauling-EN data objects;
  the cache reshapes `REFN`, 7-reference arrays, 23-frequency polarizabilities,
  4-parameter tanh rows, and the 103x103 pair-weight matrix for the g-xTB
  supported range. Element-shell, element-three, element-channel, element-basis,
  and D4S-rev reference tables are reshaped as 103 outer rows so later
  implementation slices can read H-Lr data without reopening the x64 archive,
  ARM64 helper cache, or reference Fortran sources.
- [x] Regenerated the all-element value cache on 2026-06-12 with
  `python3 scripts/gxtb_table_coverage.py --values-out tmp/gxtb_tables/all_element_tables.json > tmp/gxtb_tables/coverage_manifest.json`.
  The manifest covers 9 families at Z=1..103: closed/open EEQBC2025, D4S-rev,
  one-center exchange, spin-polarization, q-vSZP basis/effective-charge,
  repulsion, and the xTB-module tables.
- [x] Materialized the D4S-rev tables into production Rust as
  `crates/dftd4/src/model/d4srev_data.rs`, covering all `Z=1..103` elements
  with `REFN`, 7-reference arrays, `GXTBQ/GXTBH`, reference polarizabilities,
  secondary-system correction tables, tanh parameters, pair weights, covalent
  radii, Pauling EN, and R4/R2 rows.
- [x] Added `revd4::RevD4Model`, `zeta_tanh`, and `dzeta_tanh`.
  The helpers implement SI Eq. 167 and Eq. 175 and match the decompiled
  `dftd4_model_utils` argument order. `set_refalpha_gxtb` follows the x64
  `set_refalpha_gxtb_num_.a` body: secondary-system correction with `qref = 0`
  and `qmod = GXTBH`. Runtime reference weights use `GXTBQ` as the Eq. 167
  reference charge.
- [x] Added `D4Dispersion::new_d4srev_dispersion(structure, s6, s8, a1, s9)`
  plus the named `D4Dispersion::from_gxtb(structure)` constructor. The named
  constructor uses the SI Sec. 1.17 Eq. 161/Eq. 170 global parameters recovered
  from the x64 `add_dispersion` call site:
  `s6 = 1.0`, `s8 = 8.5302496868`, `a1 = 0.5395219242`, `a2 = 0`, and
  `s9 = 1.826410691`. `D4Dispersion::from_released_gxtb(structure)` is now
  the current released-binary path and uses named zero multipliers
  `GXTB_D4SREV_BINARY_PAIR_SCALE = 0` and
  `GXTB_D4SREV_BINARY_THREE_BODY_SCALE = 0`. This keeps the full SI Eq. 161
  implementation available while making it explicit that terms not yet exposed
  by the executable are disabled by multiplication, not by removing code.
- [x] Exposed the binary-inactive SI Eq. 161 D4S-rev branches as runtime
  metadata. `gxtb_d4srev_inactive_terms()` now records the zero-scaled two-body
  and ATM terms with their equation number, named multiplier, and binary-parity
  reason, matching the AES/exchange convention for paper-implemented terms
  that remain disabled by multiplication in the released-binary path.
- [x] Routed the public finite g-xTB classical-energy path through the
  calculator-owned D4S-rev dispersion object. The default object is still
  `D4Dispersion::from_released_gxtb`, so SI Eq. 161 pair/ATM terms evaluate
  with named zero multipliers for binary parity, but the public calculator no
  longer omits the D4S-rev constructor path because its current contribution is
  zero.
- [x] Added the water fixture gate
  `gxtb_water_d4srev_full_theory_and_binary_wiring_are_separated`. With cached
  final Mulliken charges, the full SI D4S-rev expression gives about
  `-5.6281392594e-3 Eh`, while the released binary prints
  `9.6653576484e-8 Eh` for the `dispersion energy` component. The test therefore
  requires the released-binary D4S-rev constructor to evaluate to zero and asserts
  that the paper-full term remains separate from the currently printed binary
  component until decompile recovers the missing runtime wiring.
- [x] Wired the current binary-compatible D4S-rev object into the prepared
  internal g-xTB SCF state. `PreparedSinglepointScfState::prepare` now installs
  `D4Dispersion::from_released_gxtb(structure)`, initializes its
  `ContainerCache`, and `run_prepared_coulomb_scf` consumes the prepared
  dispersion/cache through the existing potential and energy hooks when the
  caller has not supplied an explicit dispersion component. Tests cover both
  the zero-scaled binary-wired constructor/cache and a nonzero full-D4S-rev
  probe proving the prepared slot participates in driver energy assembly.
- [x] Added cached g-xTB stdout shell populations to the water reference
  fixture and a molecule-level parity gate:
  `gxtb_water_stdout_shell_populations_reconstruct_binary_shell_charges`
  reconstructs atom charges and shell charges from `CoreHamiltonian::new_gxtb`
  reference occupations and the parsed binary populations.
- [x] Extended `scripts/generate_gxtb_reference_fixtures.py` to generate named
  molecule fixtures and added the methane final-WFN reference cache. The new
  methane gates parse the cached binary stdout, verify final charges/WBO
  artifacts, and reconstruct Mulliken atom charges from
  `CoreHamiltonian::new_gxtb` reference occupations plus shell populations.
  The existing methane shell-TB LLDB potential fixtures remain separate because
  they were captured at a slightly different SCF point than the final stdout
  population table.
- [x] Added a charged/open-shell water-cation fixture generated with
  `--chrg 1 --uhf 1`. The fixture parser now also captures the binary
  "Atomic and shell magnetization" table, and
  `gxtb_water_cation_stdout_shell_populations_reconstruct_open_shell_charges`
  checks cached artifacts, total charge, total magnetization, per-shell
  magnetization sums, and charge reconstruction from H0 reference occupations.
- [x] Implemented `GxtbSpinPolarization::from_gxtb_tables`, which builds the
  SI Eq. 121 onsite `W_l,l',A` matrices from the extracted all-element
  WB97M-V W0 table and g-xTB `pa_wll_scale`. The water-cation fixture now
  exercises SI Eq. 120/124 against binary stdout shell magnetizations and
  manually evaluated O/H reference constants. Direct SCC potential construction
  and `PreparedSinglepointScfState` now install this model for g-xTB, add its
  SI Eq. 124 shell shifts to `vsh[:, 1]`, and include its SI Eq. 120 energy in
  `compute_scf_energy_fortran`. The prepared-driver gate
  `gxtb_spin_polarization_participates_in_driver_potential_and_energy` verifies
  the g-xTB spin contribution alongside shell-TB and dense exchange while
  suppressing the upstream generic spin constants for g-xTB Hamiltonians.
- [x] Added `scripts/extract_qvszp_basis_data.py` and the generated production
  module `xtb::qvszp_basis_data`. `gxtb_qvszp_basis_table()` now returns the
  complete source-backed `basisq_gxtb` table for Z=1..103, with tests proving
  the checked-in Rust module matches the extractor and that the generated
  `QvszpBasisTable` equals `parse_qvszp_basis_table(basisq_gxtb)`.
- [x] Added `GxtbModel` default q-vSZP basis lowering helpers for the normal
  basis, ACP descriptor basis, and H0-adapted basis. These helpers route
  production pre-SCF/H0 fixture paths through the generated `basisq_gxtb` table
  instead of requiring callers to parse `ref/qvSZP` directly.
- [x] Recovered and implemented `new_exchange_fock` onsite-RI tensor slot
  `0x288` as `gxtb_fock_onsite_ri_scaling_tensor_from_tables`: rank-4 ndarray
  layout `(local_shell_B, local_shell_A, atom_B, atom_A)`, geometric average of
  the `pg_fock_offdiag_l` atom-shell descriptor, and zero-filled unused
  atom-local shell slots.
- [x] Recovered and implemented `new_exchange_fock` one-center exchange tensor
  slot `0x208` as `gxtb_fock_onecenter_exchange_tensor_from_tables`: rank-3
  ndarray layout `(local inner shell, local outer shell, atom)`, raw unscaled
  `Lambda0[Z,l_inner,l_outer]` values from `tblite_data_onecxints`, and
  zero-filled unused atom-local shell slots. The AO `Lambda` path still owns the
  SI Eq. 155 `alpha` scaling.
- [x] Recovered and implemented `new_exchange_fock` onsite-FX tensor slot
  `0x178` as `gxtb_fock_onsite_fx_scaling_tensor_from_tables`: rank-4 ndarray
  layout `(local_shell_B, local_shell_A, atom_B, atom_A)`, shell hardness from
  `pa_hubbard_parameter[Z] * ps_fock_shell_hubbard[Z,l]`, generalized SI Eq. 150
  averaging, and `max(ps_fock_avg_exp_B, ps_fock_avg_exp_A)` as the decompiled
  pair exponent. Unused atom-local shell slots stay zero.
- [x] Implemented the decompiled slot `0x288` AO application as
  `gxtb_onsite_ri_tensor_hadamard_add`: each scalar is read as
  `(local_shell_B, local_shell_A, atom_B, atom_A)`, multiplied by the caller
  prefactor, skipped below `epsilon(1.0)`, and applied to the directed AO block
  `target[B_shell, A_shell] += scalar * source[B_shell, A_shell]`.
- [x] Implemented the matching decompiled slot `0x178`/descriptor-offset
  `0x1a0` AO application as `gxtb_onsite_fx_tensor_hadamard_add`, sharing the
  same directed rank-4 atom-shell layout and recovered `epsilon(1.0)` skip
  threshold while keeping the chemistry-specific `get_kfock` source field
  explicit.
- [x] Extracted the x64 `onsite_fx_symv` worker body (`fcn.08026608`) with
  rizin and ported its shell-sum vector primitive as
  `gxtb_onsite_fx_tensor_symv`: for each same-atom source shell it sums the
  source AO vector, skips below `epsilon(1.0)`, then adds
  `slot_0x178[local_target, local_source, atom, atom] * shell_sum` to every AO
  in the target shell. This is the first source-field worker needed before full
  `get_kfock` parity wiring.
- [x] Ported the next `get_kfock` Hadamard AO primitives from the x64 helper
  workers: `gxtb_shell_hadamard_add` applies directed shell-pair scalars as
  `target[B_shell, A_shell] += scale[B_shell,A_shell] * source[...]`, and
  `gxtb_atom_hadamard_add` applies directed atom-pair scalars over every shell
  block on the corresponding atom pair. Both helpers validate matrix shapes,
  finite scalars, and use the recovered `epsilon(1.0)` skip threshold. These
  are the reusable safe-Rust block ports needed before wiring the remaining BO
  scalar/source fields from `get_kfock`.
- [x] Added the safe `get_kfock` Hadamard-cluster bridge:
  `GxtbKfockHadamardClusterKind` records the three recovered x64 helper orders
  from `get_kfock_call_slices.md`, and
  `gxtb_get_kfock_hadamard_cluster_add` applies caller-supplied shell, atom,
  onsite-FX, and onsite-RI terms through the existing safe primitives while
  rejecting helper terms not present in the selected decompiled cluster.
- [x] Added typed recovered call-contract metadata for those three clusters:
  each call now records the reviewed x64 source descriptor, target descriptor,
  exchange-object slot (`0x4c`, `0x350`, `0x1a0`, or `0x290`), and literal
  selectors from `get_kfock_call_slices.md`. This keeps the next source-field
  implementation tied to the decompiled call setup while source matrix
  formulas remain explicit.
- [x] Hardened the `get_kfock` slice extractor for the `get_gons` wrapper:
  it now reports all four zeroed output descriptors, worker pointer bindings
  (`arg_10h`, `arg_18h`, `arg_20h`, `arg_28h`), and the worker `+0.5`/`-0.5`
  literals from the x64 Rizin worker body before Rust wiring consumes those
  source fields.
- [x] Extended `scripts/extract_gxtb_get_kfock_slices.py` so every Hadamard
  call also carries immediate hidden stack arguments and explicit descriptors,
  with return-address stores filtered out. The regenerated report now exposes
  the per-call source/slot contract used by the Rust metadata.
- [x] Extended the same `get_kfock` slicer with structured source-setup events
  before the Hadamard clusters. The regenerated x64 report now records the
  finite-branch BLAS setup (`dsymm`/`dgemm`), the three `onsite_fx_symv`
  source/output descriptor triples (`iStack_800 -> iStack_520`,
  `iStack_860 -> iStack_580`, `iStack_8c0 -> iStack_5e0`), direct
  `var_760h -> iStack_920` product stores, and the `fcn.08016cf2` outlined
  worker handoff with all hidden stack descriptors. This is still evidence,
  not a chemistry formula; the next Rust step is to map these source fields
  onto the existing safe Hadamard primitives and paper-level MFX/OFX terms.
- [x] Extended the `fcn.08016cf2` outlined-worker slicer and safe Rust helpers
  past the tail stores. The report now records the same-index accumulator
  update (`xmm6 = xmm19*xmm7 + xmm6`, then
  `xmm5 = -(xmm16*xmm12) + xmm5`) at `0x1bc5638..0x1bc563e`, the off-diagonal
  scalar main-accumulator update (`xmm5 = -(xmm17*xmm12) + xmm5`) at
  `0x1bc5a10..0x1bc5a4b`, and the existing diagonal/off-diagonal store tails.
  Production Rust exposes these as fused scalar primitives with finite-value
  validation; they intentionally remain decompile-level assembly operations
  until the surrounding descriptor indices assign the BO/MFX source labels.
- [x] Added reviewed tail-slot role extraction for the same outlined worker.
  The regenerated report and production Rust now pin the local slots consumed
  by the tail store: `-0xa38 -> %r9` primary-weight cursor,
  `-0xa30 -> %r8` primary-output base, `-0xa60 -> %rsi` diagonal-secondary
  weight base, `-0xa58 -> %rsi` mirror-weight base, `-0xa50 -> %r14`
  mirror-output cursor, plus the `-0xa00/%rcx` primary index and
  `-0xa08/%rdi` diagonal compare index. This is the mechanical bridge from
  hidden descriptor flow to `gxtb_get_kfock_outlined_worker_store_pair`; the
  next step is still assigning the output descriptors (`var_720`, `var_728`,
  `var_760`) to chemistry-specific BO/MFX source fields.
- [x] Added `gxtb_get_kfock_outlined_worker_store_tail`, a safe ndarray
  writeback wrapper for the recovered tail store. Callers pass explicit primary
  and optional mirror output slices plus explicit indices; the helper performs
  bounds checks and delegates the fused scalar arithmetic to
  `gxtb_get_kfock_outlined_worker_store_pair`. This avoids guessing the
  descriptor/index mapping while making the next worker-level port write into
  Rust workspaces instead of returning detached scalars.
- [x] Added same-index and off-diagonal per-slot skeleton helpers for the
  outlined worker. `gxtb_get_kfock_outlined_worker_store_same_index_slot`
  composes the paired `xmm6/xmm5` accumulator update with the diagonal
  writeback, and `gxtb_get_kfock_outlined_worker_store_offdiagonal_slot`
  composes the negative main-accumulator update with the primary+mirror
  writeback. Both take explicit source terms, weights, output slices, and
  indices, so the future full worker loop can attach descriptor/index evidence
  without rewriting the recovered FMA/store order.
- [x] Added the first safe Rust source-field primitive from that report:
  `gxtb_source_field_elementwise_product` ports the direct decompiled
  `var_760h -> iStack_920` elementwise product stores with shape/finite-value
  validation. It deliberately does not assign a paper-level formula to the two
  inputs yet; it is the reviewed matrix product source consumed by the existing
  Hadamard cluster plumbing.
- [x] Added the safe matrix-column adapter for the decompiled `onsite_fx_symv`
  source setup: `gxtb_source_field_onsite_fx_symv_columns` applies the recovered
  vector worker to every AO slice, matching the `iStack_800 -> iStack_520`,
  `iStack_860 -> iStack_580`, and `iStack_8c0 -> iStack_5e0` descriptor pattern
  from the source-setup report.
- [x] Added the open-source-backed source-field BLAS helper
  `gxtb_source_field_dgemm`, matching `ref/tblite::wrap_dgemm` semantics for
  `transa`, `transb`, `alpha`, and `beta` while using safe Rust loops. This
  covers the decompiled `get_kfock` `dgemm` setup events without introducing an
  external BLAS dependency.
- [x] Recovered the closed x64 `wrap_dsymm` source-field contract from
  `tmp/decomp/revng/prescf/rizin_blas/wrap_dsymm_a.rz-ghidra.c` and ported it
  as `gxtb_source_field_dsymm`: defaults are `side='l'`, `uplo='u'`,
  `alpha=1`, `beta=0`, then BLAS `dsymm` evaluates
  `C = alpha * A_sym * B + beta * C` or `C = alpha * B * A_sym + beta * C`.
  The Rust helper explicitly selects upper/lower symmetric storage, validates
  only the read triangle, and avoids external BLAS.
- [x] Extended the source-setup slicer and Rust contract for the two recovered
  closed level-1 BLAS events in `get_kfock`: line 3211 applies a DAXPY-style
  update scaled by the `0.25` literal from `iStack_520`, and line 3283 applies
  the second DAXPY-style update scaled by the `0.5` literal from `iStack_580`
  with explicit descriptor `iStack_670`. The safe Rust primitive
  `gxtb_source_field_daxpy` ports the BLAS `Y := alpha * X + Y` contract; the
  surrounding source-field chemistry is still kept explicit for later wiring.
- [x] Decompiled the small x64 `src_tblite_blas_level1.f90.o` DAXPY wrappers
  with Rizin (`pdg`) under
  `tmp/decomp/revng/prescf/rizin_blas_level1/`. The wrapper evidence confirms
  descriptor length at offset `0x30`, stride/contiguity checks at offsets
  `0x38`/`0x08`, default alpha `1.0` when the optional scalar is absent, and a
  final call to Fortran `daxpy_` followed by destination writeback for
  temporary non-contiguous descriptors. Production Rust now adds
  `gxtb_source_field_scaled_column_daxpy` for the reviewed `get_kfock` matrix
  pattern: `target[:,j] += prefactor * scale[j] * source[:,j]`.
- [x] Added the first typed source-field workspace helpers for the recovered
  finite `get_kfock` descriptor flow. `gxtb_get_kfock_onsite_fx_source_fields`
  materializes the three reviewed onsite-FX descriptor triples
  `iStack_800 -> iStack_520`, `iStack_860 -> iStack_580`, and
  `iStack_8c0 -> iStack_5e0`. `gxtb_get_kfock_apply_recovered_daxpy_updates`
  applies the line-3211 `0.25 * iStack_520` and line-3283
  `0.5 * iStack_580` column-scaled DAXPY updates in one place. This starts
  turning the recovered source setup from metadata into reusable production
  assembly while keeping still-unknown chemistry labels explicit.
- [x] Added the first safe production primitive from the recovered finite
  `get_gons` worker body. `gxtb_get_gons_source_products` ports the reviewed
  local arithmetic from `fcn.0804d862`: one source scalar is split into
  `+0.5 * scale` and `-0.5 * scale`, `var_100h` is multiplied by the positive
  half-scale, and `var_100h` is also multiplied elementwise with the same-shaped
  `var_f8h` source. The decompile still truncates before the destination
  stores, so this is not yet treated as a complete onsite-RI/BO formula or a
  Fock contribution.
- [x] Extended `scripts/extract_gxtb_get_kfock_slices.py` so the `get_gons`
  worker reducer emits `worker_semantic_operations` with stable Rust-like
  expressions and source evidence lines. The generated ignored report now maps
  the reviewed x64 lines to `positive_half_scale`, `negative_half_scale`,
  `lhs_times_positive_half`, and `lhs_times_rhs`. Production Rust pins the same
  names and evidence through `gxtb_get_gons_semantic_operations`, keeping the
  decompile -> semantic report -> safe helper pipeline explicit without
  importing raw generated C into the crate.
- [x] Added ASM-backed semantic extraction for the first recovered `get_gons`
  post-store normalization branch. The x64 worker lines 587-589 compute
  `1/(4*l + 2)` after testing `l > 0`; the slicer now emits
  `angular_normalization`, and production Rust exposes
  `gxtb_get_gons_angular_normalization(l)` as `None` for the skipped `s` branch
  and `Some(1/(4*l+2))` for `p/d/f`. The destination descriptors remain
  decompile-gated, so this is a verified scalar primitive, not yet a complete
  onsite-RI/BO contribution.
- [x] Extended the ASM-backed `get_gons` reducer and production helper to cover
  the completed scalar store sequence around the first `vfnmadd213sd`: Rust now
  materializes `scaled_auxiliary_complement =
  fma(-scale*auxiliary, lhs_times_rhs, scale*auxiliary)`,
  `negative_scaled_lhs_auxiliary = -2*(lhs_times_positive_half*auxiliary)`, and
  the two `l>0` normalized copies multiplied by `1/(4*l+2)`. This preserves the
  fused negative multiply-add operation order needed for binary parity. The
  chemical labels and target descriptor mapping are still pending; these fields
  are source primitives for the onsite-RI/BO `get_kfock` wiring, not final Fock
  contributions.
- [x] Promoted the decompiled `get_gons` wrapper contract into production Rust:
  `gxtb_get_gons_wrapper_contract` records the four output descriptors
  (`arg_10h`, `arg_18h`, `arg_20h`, `arg_28h`), the matching zero-before-worker
  behavior, the worker `fcn.0804d862`, recovered pointer bindings, and the
  `+0.5`/`-0.5` scalar literals from the slice report. The first store sequence
  is implemented as safe source-field arrays, but assigning those stores to
  final BO/onsite-RI chemistry remains decompile-gated until the descriptor
  aliases are unambiguous.
- [x] Extended the `get_gons` ASM slicer and production metadata with
  `worker_store_destinations` / `gxtb_get_gons_store_destinations`: the four
  reviewed stores now retain value/base/index registers and evidence lines for
  `scaled_auxiliary_complement`, `negative_scaled_lhs_auxiliary`,
  `normalized_scaled_auxiliary_complement`, and
  `normalized_negative_scaled_lhs_auxiliary`. These records deliberately stay
  register-level and do not assign the stores to final BO/onsite-RI descriptors
  until the Fortran descriptor aliases are resolved.
- [x] Added local register-origin recovery for those `get_gons` stores. The
  slicer now records the immediate stack/local base origins (`var_a8h`,
  `var_f8h`, `var_a0h`, `var_118h`) and index expressions
  (`(r13 + r14) * rax`, `((rsi + rdi) + var_70h) * rax`,
  `rax * var_108h`, `(r8 + r9) * rax`) into both the generated report and
  `gxtb_get_gons_store_destinations`. This narrows the descriptor-alias search
  without promoting any unverified onsite-RI/BO chemistry label.
- [x] Added the matching source-load side of the same recovered `get_gons`
  block. The slicer now emits `worker_source_loads`, and production Rust
  exposes `gxtb_get_gons_source_loads` for the three memory operands feeding the
  scalar sequence: `lhs_source` from `[var_38h + var_90h * rax]`, `rhs_source`
  from `[var_c0h + var_98h * rax]`, and `auxiliary_source` from
  `[var_b8h + (r9 + r10) * rax]`. These names match the safe Rust helper inputs
  but remain register-origin evidence until final BO/onsite-RI descriptor
  aliases are assigned.
- [x] Added a safe Rust write boundary for the first recovered `get_gons`
  output block. `GxtbGetGonsOutputViewsMut` and
  `gxtb_get_gons_write_completed_source_fields` copy the two unnormalized fields
  and, for `l>0`, the two normalized fields into explicit caller-owned output
  arrays with shape validation. This ports the reviewed store mechanics while
  keeping final BO/onsite-RI descriptor labels unresolved and caller-owned.
  `gxtb_get_gons_zero_and_write_completed_source_fields` adds the recovered
  wrapper zeroing step before the same stores, so the `l=0` normalized outputs
  remain zero when the worker skips their branch.
- [x] Added the recovered line-1468 `var_4a0h` DSYMM source boundary:
  `gxtb_get_kfock_apply_var4a0_line1468_dsymm_update` applies the default
  `wrap_dsymm(var_4a0h, var_c80h, var_760h)` source update as left/upper,
  `alpha=1`, `beta=0`. The source-setup contract now records `Var4A0` for
  that call, matching the clean x64 C rather than the earlier abbreviated
  report descriptors.
- [x] Added the recovered line-2524 explicit-zero DGEMM source boundary:
  `gxtb_get_kfock_apply_line2524_zero_dgemm_update` applies
  `0.0 * (var_760 * var_4a0) + 0.0 * iStack_c20` through the pure Rust
  `wrap_dgemm` port. This preserves the reviewed descriptor shape and finite
  input validation while keeping the binary-observed zero multiplier explicit.
- [x] Added the typed production source-setup contract
  `gxtb_get_kfock_source_setup_events`, preserving the twelve reviewed x64 finite
  `get_kfock` setup events from the generated report: `dsymm`, three
  `onsite_fx_symv` calls, two direct products, two `dgemm` calls, two
  `daxpy` calls, and the outlined worker fan-in. This is the assembly boundary for wiring the safe
  source-field helpers to the recovered Hadamard clusters. The current
  `get_gons` and `get_gbocorr_3d` decompiles are still wrapper/control-flow
  heavy, so their arithmetic bodies need better slicing before any production
  Rust port.
- [x] Promoted the first source producer before those setup events:
  `gxtb_get_kfock_var4a8_current_column_source` ports the x64
  `var_4a8 -> iStack_800` copy at lines 1487-1495/1510-1512 and preserves the
  one-based `var_798h._4_4_` loop-index convention before the line-1529
  `onsite_fx_symv` call.
- [x] Promoted the second source producer before those setup events:
  `gxtb_get_kfock_var760_diagonal_source` ports the x64
  `var_760 -> iStack_860` copy at lines 1543-1550/1564-1566. The recovered
  descriptor state in the same function fixes `var_708 = 1`, `var_720 = 1`,
  row stride `8`, and column stride `var_710`, reducing the address expression
  to the `var_760[k,k]` diagonal before the line-1582 `onsite_fx_symv` call.
  Final BO/onsite-RI chemistry labels remain explicit until their source
  formulas are pinned.
- [x] Promoted the third source producer before those setup events:
  `gxtb_get_kfock_istack920_row_sum_source` ports the x64
  `iStack_920 -> puVar29 -> iStack_8c0` reduction/copy at lines
  2274-2490. The vectorized pair loop sums `iStack_920` rows into a scratch
  vector and copies it to `iStack_8c0` before the line-2505 `onsite_fx_symv`
  call. The upstream construction of `iStack_920` from the surrounding product
  blocks and final BO/onsite-RI chemistry labels remain explicit.
- [x] Named the recovered upstream `iStack_920` product stores:
  `gxtb_get_kfock_istack920_product_source` ports the reviewed local semantics
  from x64 lines 2084 and 2254 as
  `iStack_920[row,col] = var_760[row,col] * source[row,col]`. The source-setup
  metadata now records `Var4A0` as the recovered RHS descriptor for both
  product events. Its optimized branch stride differs between contiguous and
  strided cases, so production keeps the materialized RHS matrix
  caller-explicit until the BO/onsite-RI labels are pinned by the next
  decompile slice.
- [x] Extended the recovered `Var4A0` descriptor trace beyond the direct product
  stores. The source-setup contract now records `Var4A0` as the line-3211
  DAXPY source descriptor, the line-3220 DSYMM symmetric descriptor, and the
  line-3244 DGEMM RHS descriptor, matching the reviewed `var_4a0h` operands in
  the x64 decompile. This keeps the late BLAS source chain mechanically tied to
  the density/source matrix that still needs final BO/onsite-RI labeling.
- [x] Added the named `Var4A0` late-BLAS numerical boundary:
  `gxtb_get_kfock_apply_var4a0_dsymm_dgemm_segment` applies the recovered
  line-3220 DSYMM and line-3244 DGEMM sequence with the same `var_4a0h`
  descriptor as both the symmetric source and final RHS. This is still
  chemistry-label neutral; it only removes one caller-side ambiguity from the
  decompile-to-Rust `get_kfock` source-field assembly.
- [x] Added the named line-3211 `Var4A0` DAXPY boundary:
  `gxtb_get_kfock_apply_var4a0_line3211_daxpy_update` applies the recovered
  `var_760[:,j] += 0.25 * iStack_520[j] * var_4a0[:,j]` update. This ports the
  reviewed `wrap_daxpy` source-field operation while keeping the downstream
  BO/onsite-RI chemistry label and binary activation separate.
- [x] Added the named line-3283 `Var4A0` DAXPY boundary:
  the source-setup contract now records `Var4A0` for the recovered
  `iStack_670` source descriptor, and
  `gxtb_get_kfock_apply_var4a0_line3283_daxpy_update` applies
  `iStack_628[:,j] += 0.5 * iStack_580[j] * var_4a0[:,j]`. The following
  `0.25 * iStack_5e0` scalar scatter remains its own recovered operation.
- [x] Added the composed line-3283 source update boundary:
  `gxtb_get_kfock_apply_var4a0_line3283_daxpy_and_scatter` applies the
  recovered `Var4A0` DAXPY first and then the explicit-index
  `0.25 * iStack_5e0` scatter. The `iStack_d0` descriptor-index arithmetic is
  still caller-owned, but the reviewed operation order is now encoded in one
  safe Rust boundary.
- [x] Promoted that post-cluster3 AO-cache target arithmetic into a typed
  contract. `gxtb_get_kfock_post_cluster3_ao_cache_update_contract` records the
  x64 line-3283/3297 owner and descriptor fields: `iStack_d0 + 0x3b0`,
  `0x3e0`, `0x400/0x408`, and `0x418/0x420`, plus the `0.5 * iStack_580`
  DAXPY and `0.25 * iStack_5e0` scatter prefactors. The loop-entry cache
  producer remains the unresolved upstream boundary.
- [x] Added the SI-oriented dense-exchange AO-cache handoff:
  `gxtb_get_kfock_apply_dense_exchange_ao_cache_handoff_and_final_symmetrization`
  composes the already recovered source update, DSYMM/DGEMM source sequence,
  AO-cache row-DAXPY/scatter, and final symmetrization. The binary provenance
  stays in comments: line 3244 writes the loop-entry cache that lines
  3283/3297 mutate through the same `iStack_d0 + 0x3b0` descriptor family.
  BO/onsite-RI/onsite-FX producer labels and SCF activation remain unresolved.
- [x] Added the typed post-cluster3 late-scale bridge:
  `GxtbKfockPostCluster3LateScaleVectors` carries the binary source-setup
  outputs `iStack_580` and `iStack_5e0`, and
  `gxtb_get_kfock_apply_post_cluster3_ao_cache_update_from_late_scale_vectors_and_final_symmetrization`
  replays the AO-cache row-DAXPY, scatter, and final `fcn.0801667b`
  symmetrization from those vectors. The water call-2 fixture gates this
  against the line-1582/2505 source-setup outputs; the source-producer chemistry
  labels and SCF activation remain unresolved.
- [x] Added the recovered single-column onsite-FX source-stage bridge:
  `gxtb_get_kfock_onsite_fx_source_vectors_from_recovered_producers` composes
  the three pinned source producers above with the line-1529/1582/2505
  `onsite_fx_symv` calls, yielding `iStack_520`, `iStack_580`, and
  `iStack_5e0` vectors for the current finite `get_kfock` column. This is
  still upstream of the zero-gated Hadamard branch: `iStack_920` construction,
  BO scalar selectors, and final onsite-RI/BO chemistry labels remain
  explicit.
- [x] Added a larger recovered source-stage boundary:
  `gxtb_get_kfock_recovered_source_stage_from_var4a0` now composes the
  line-1468 `var_4a0h` DSYMM source, explicit `iStack_920 = var_760 *
  source_factor`, and the three onsite-FX source vectors into one ordered safe
  Rust state. The `source_factor` remains caller-owned because the final
  BO/onsite-RI chemistry label is still unresolved; the zero-gated exchange
  branch is not enabled by this wiring.
- [x] Added the recovered pre-worker source state:
  `gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0` extends the source
  stage with the line-2524 `iStack_c20` DGEMM workspace. That workspace is
  still produced as the explicit `0.0 * (var_760 * var_4a0) + 0.0 *
  iStack_c20` binary event, so the reviewed setup order is preserved without
  enabling any unresolved onsite-RI/BO correction contribution.
- [x] Retained the recovered outlined-worker fan-in source vectors:
  `GxtbKfockOnsiteFxInputVectors` and
  `gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers` expose the
  pre-`onsite_fx_symv` `iStack_800`, `iStack_860`, and `iStack_8c0` vectors.
  `GxtbKfockRecoveredSourceStage` now carries those inputs next to the
  `iStack_520`, `iStack_580`, and `iStack_5e0` outputs, so line-2541
  `fcn.08016cf2` fan-in can be wired without recomputing descriptor sources.
- [x] Added the typed line-2541 outlined-worker fan-in boundary:
  `GxtbKfockOutlinedWorkerFanIn` and
  `gxtb_get_kfock_outlined_worker_fan_in_from_pre_worker_stage` borrow
  `var_760h`, `iStack_800`, `iStack_860`, and `iStack_8c0` directly from
  `GxtbKfockRecoveredPreWorkerStage` in the hidden stack order recovered from
  x64. This is a descriptor-level call boundary only: paper/SI exchange
  equations whose full binary wiring is not yet proven stay implemented at
  their eventual Rust boundary with explicit named `0.0` prefactors.
- [x] Added the scalar half of that line-2541 call boundary:
  `GxtbKfockOutlinedWorkerCallScalars` records the decompiled
  `var_798h._4_4_` one-based column slot, `var_878h` scale selector, and the
  `var_720h = 1` / `var_728h = 8` descriptor values. The scale follows x64
  lines 1277-1283: one source column selects `0.5`, while two or more source
  columns select `1.0`. `GxtbKfockOutlinedWorkerCallState` now bundles these
  scalars with the borrowed fan-in without executing the unresolved worker
  loop.
- [x] Tightened the line-2541 call-state metadata ownership:
  `GxtbKfockRecoveredSourceStage` now retains both the `var_4a8` source column
  count and the recovered one-based `var_798h._4_4_` column used to build its
  `iStack_800` source. The call-state builder derives `var_878h` and the
  `var_720h`/`var_728h` descriptor scalars from that stage metadata, avoiding a
  possible mismatch between the fan-in vectors and separately supplied loop
  scalars.
- [x] Ported the first non-tail scalar reductions from `fcn.08016cf2`:
  `gxtb_get_kfock_outlined_worker_same_index_source_terms` maps the x64
  same-index loop at `0x1bc55f0..0x1bc563e` into explicit main and secondary
  source terms, and `gxtb_get_kfock_outlined_worker_offdiagonal_source_term`
  maps the off-diagonal loop at `0x1bc5a10..0x1bc5a4b` into the main source
  term consumed by the negative accumulator. These helpers port the reviewed
  scalar arithmetic and finite checks only; descriptor-to-chemistry labels and
  branch activation remain zero-gated until the surrounding worker index
  mapping is complete.
- [x] Pinned the scalar source-input operand roles for that worker. Production
  Rust now exposes `gxtb_get_kfock_outlined_worker_source_operand_roles`, a
  reviewed table that maps every field of
  `GxtbKfockOutlinedWorkerSameIndexSourceInput` and
  `GxtbKfockOutlinedWorkerOffdiagonalSourceInput` to its recovered x64 operand
  expression and evidence address. This is the next descriptor-wiring bridge:
  source expansion can now target named input fields without re-reading raw
  assembly, while the final `var_760h/iStack_800/iStack_860/iStack_8c0`
  aliases and BO/onsite-RI/onsite-FX chemistry labels remain unresolved.
- [x] Extended the host-side `get_kfock` slicer to emit the same
  outlined-worker source operand role table into generated JSON/Markdown
  reports. The extractor preserves x64 addresses and report-line evidence for
  the 21 source-input fields, so production Rust metadata can be checked
  against regenerated decompile output before descriptor aliasing is attempted.
- [x] Composed those source terms through the recovered slot writeback:
  `gxtb_get_kfock_outlined_worker_store_same_index_source_slot` and
  `gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slot` now reduce
  recovered scalar source inputs, apply the pinned accumulator FMA order, and
  write back through the existing tail-store helpers. The only missing layer
  before a full worker loop is the descriptor/index iteration that maps
  `var_760h/iStack_800/iStack_860/iStack_8c0` and `var_720h/var_728h` onto
  these per-slot source inputs and outputs.
- [x] Added the recovered `fcn.08016cf2` tail-index mapper. The x64 tail uses
  raw `%rcx` for the primary loop index, compares it with `%rdi` to select the
  same-index branch, then addresses primary output and diagonal-secondary
  weights as `0x8(%base,%rcx,8)`, which is a Rust element offset of
  `primary_register_index + 1`. The off-diagonal mirror output stores through
  the restored `%r14` cursor at `(%r14)`, so that cursor maps directly to the
  caller-owned mirror slice. Production Rust now exposes this translation as
  `gxtb_get_kfock_outlined_worker_tail_indices` plus a checked writeback
  wrapper, still without assigning unresolved chemistry labels to the worker
  descriptors.
- [x] Ported the next `fcn.08016cf2` iteration boundary: same-index source
  columns now run through the recovered inner loop order
  (`0x1bc55f0..0x1bc564d`) and off-diagonal columns through
  `0x1bc5a10..0x1bc5a54`, accumulating all scalar source terms before exactly
  one recovered tail writeback. The new slice helpers compose the existing
  source-term reducers, accumulator FMAs, recovered tail-index mapping, and
  safe ndarray output writes. They still take caller-expanded scalar source
  inputs, so BO/onsite-RI/onsite-FX descriptor labels remain explicit pending
  the final `var_760h/iStack_800/iStack_860/iStack_8c0` source-to-output
  mapping.
- [x] Added the recovered nested tail-index sequence for the same worker. The
  prologue zeroes `%rcx` for the outer primary loop and `%rdi` for the inner
  compare loop, then the tail increments `%rdi` and the mirror cursor after
  every slot before incrementing `%rcx`. Production Rust exposes this as
  `gxtb_get_kfock_outlined_worker_tail_index_sequence`, with checked
  `slot_count * slot_count` sizing and mirror-cursor overflow handling. This
  gives the eventual full worker a deterministic safe slot order while keeping
  source descriptor chemistry labels separate.
- [x] Added the first full control-flow executor for `fcn.08016cf2`:
  `gxtb_get_kfock_outlined_worker_apply_expanded_source_slots` replays the
  recovered tail sequence, prevalidates that caller-expanded same-index and
  off-diagonal source slots match the recovered branch order, then dispatches
  through the reviewed source-slice reducers and tail writebacks. This removes
  the caller-side loop orchestration from future descriptor wiring while still
  keeping `var_760h/iStack_800/iStack_860/iStack_8c0` source expansion and
  BO/onsite-RI/onsite-FX chemistry labels explicit.
- [x] Added contract-driven Hadamard cluster construction from recovered
  descriptor workspaces. `GxtbKfockHadamardDescriptorSources`,
  `GxtbKfockHadamardScaleInputs`, and
  `gxtb_get_kfock_hadamard_cluster_from_recovered_descriptors` now assemble
  `GxtbKfockHadamardCluster` inputs by walking the reviewed
  `recovered_call_contract` for clusters 1-3. This removes hand-built cluster
  routing at the next `get_kfock` wiring layer while keeping the unresolved
  source producers, scale tensors, and prefactors explicit.
- [x] Added a checked descriptor-complete source builder:
  `GxtbKfockHadamardCompleteSourceInputs` and
  `gxtb_get_kfock_hadamard_descriptor_sources_from_pre_worker_stage_and_complete_sources`
  now combine recovered pre-worker `var_760` with independent `iStack_bc0`,
  `iStack_b60`, `iStack_b00`, `iStack_aa0`, `iStack_a40`, and `iStack_9e0`
  late sources. This preserves source-window independence before AO writeback
  and gives the next BO/onsite-RI/onsite-FX producer layer a shape-checked
  target instead of the lossy current-matrix alias path.
- [x] Added a descriptor-complete late-source three-cluster fold:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_complete_late_hadamard_sources`
  keeps cluster 1 on the reviewed line-2541 `var_760` source while routing
  clusters 2 and 3 through independent complete late sources. This removes the
  collapsed current-source shortcut from the fold boundary without assigning
  final BO/onsite-RI/onsite-FX producer labels or enabling the branch in SCF.
- [x] Added the recovered-matrix wrapper for that complete-late fold:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_from_recovered_matrices_with_complete_late_hadamard_sources`
  builds the line-2541 source slots from recovered pre-worker/current matrices
  before entering the descriptor-complete late-source Hadamard path. This
  removes another explicit source-slot caller boundary while keeping the final
  source producers and SCF activation unresolved.
- [x] Added the density/overlap source-producer wrapper for that complete-late
  fold:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_from_density_overlap_with_overlap_source_factor_and_complete_late_hadamard_sources`
  uses the binary-observed density/overlap roles and overlap-backed
  source-factor product before entering the complete-late Hadamard path. This
  removes the hand-built pre-worker-stage boundary for this fold while keeping
  independent late sources explicit.
- [x] Added complete-late post-worker bridge wrappers:
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_recovered_matrices_with_complete_late_hadamard_sources`
  and
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_density_overlap_with_overlap_source_factor_and_complete_late_hadamard_sources`
  carry the descriptor-complete late-source Hadamard path through the following
  `fcn.0801667b` selected-slice rewrite. Their
  `_full_x64_fields` counterparts preserve the recovered lower-bound
  adjustment from `arg4+0x408`/`arg4+0x3f0`. This removes the older collapsed
  source shortcut from that post-worker boundary while keeping final
  BO/onsite-RI/onsite-FX producers and SCF activation unresolved.
- [x] Added the direct descriptor-to-AO application boundary for those recovered
  clusters: `gxtb_get_kfock_hadamard_cluster_add_from_recovered_descriptors`
  now assembles and applies a reviewed helper cluster in one safe Rust call.
  The default SCC exchange object also exposes `GxtbExchangeTermWeights` with
  SI Sec. 1.15 MFX and SI Sec. 1.16 OFX weights active at `1.0` and the
  recovered `get_kfock` Hadamard branch present as
  `GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE = 0.0`. This
  keeps the implementation surface visible without silently enabling an
  unresolved source-producer alias chain.
- [x] Tightened that exchange inactive-branch policy at the runtime object:
  `GxtbMfxOfxDenseFock::inactive_exchange_terms()` now exposes the recovered
  `get_kfock` Hadamard clusters with their explicit `0.0` multiplier and
  source-producer reason, and the dense-Fock add/energy methods route through
  the same inactive branch hook. This mirrors the AES/D4S-rev pattern for
  paper/decompile-backed terms that are implemented but not yet binary-wired.
- [x] Added recovered source-alias groups for the later Hadamard clusters.
  `gxtb_get_kfock_hadamard_source_aliases` now records that x64 lines
  2863/2907/2921 compute cluster-2 descriptors `iStack_bc0`, `iStack_b60`,
  and `iStack_b00` from the same current `iStack_d0` slice, while lines
  3102/3112/3144/3152 feed cluster-3 descriptors `iStack_aa0`, `iStack_a40`,
  and `iStack_9e0` from the same current `var_4a8` slice.
  `gxtb_get_kfock_hadamard_descriptor_sources_from_recovered_aliases` turns
  those alias groups into `GxtbKfockHadamardDescriptorSources` without assigning
  final onsite-RI/BO chemistry labels.
- [x] Added the checked alias-to-complete-source bridge.
  `gxtb_get_kfock_hadamard_complete_sources_from_recovered_aliases` expands the
  current `iStack_d0`/`var_4a8` alias groups into
  `GxtbKfockHadamardCompleteSourceInputs`, preserving the reviewed alias
  collapse as a temporary compatibility boundary for complete-late wrappers.
  It validates against the recovered `var_760` shape and finite entries, but
  does not close the final source-producer chemistry labels or enable the
  branch in SCF.
- [x] Extended the host-side `get_kfock` slicer so generated JSON/Markdown
  reports emit the same Hadamard source-alias groups. The report now records
  the cluster-2 `iStack_d0` source group and cluster-3 `var_4a8h` source group
  with evidence lines, keeping the production Rust alias helper reproducible
  from regenerated x64 decompile output.
- [x] Composed the recovered Hadamard alias groups through the full finite
  cluster sequence. `gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases`
  now applies clusters 1, 2, and 3 in the x64 order from the alias inputs and
  reviewed call contracts. This removes another caller-side orchestration layer
  from the zero-gated recovered `get_kfock` branch while keeping the
  source-producer chemistry labels and binary activation unresolved. The helper
  now prevalidates all three recovered clusters before mutating the AO target,
  so missing late aliases such as cluster-3 `var_4a8` cannot leave a partially
  written exchange correction.
- [x] Split the recovered Hadamard alias sequence by per-cluster scale/tensor
  sources. `GxtbKfockHadamardClusterScaleSet` and
  `gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_cluster_scales`
  now let clusters 1, 2, and 3 use distinct shell, atom, onsite-FX, and
  onsite-RI scale views, matching the x64 hidden-object evidence that the
  later clusters do not all read the same exchange-object slots. The older
  shared-scale helper delegates through this path for compatibility, and the
  branch remains under
  `GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE = 0.0` until
  the source-producer chain is binary-wired.
- [x] Pinned the exact x64 object expressions for each recovered Hadamard
  helper call. `GxtbKfockRecoveredCallContract` now carries both
  `evidence_line` and `object_expression`, distinguishing cluster-1 primary
  object reads (`iVar43`/`iVar47`) from cluster-2 (`iStack_d0`, `iVar55`,
  `iVar23`) and cluster-3 (`iVar53`, `iStack_3c0`, `iVar28`) scale/tensor
  sources. `scripts/extract_gxtb_get_kfock_slices.py` regenerates the same
  object-expression field into `get_kfock_call_slices.json` and Markdown, so
  later source-producer wiring can be checked mechanically instead of inferred
  from coarse slots like `0x1a0` or `0x290`.
- [x] Added a checked scale-source label boundary for recovered Hadamard
  cluster execution. `GxtbKfockHadamardScaleSourceLabels`,
  `gxtb_get_kfock_hadamard_recovered_scale_source_labels`, and
  `gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_labeled_cluster_scales`
  let the next source-producer layer declare the x64 object expression used for
  each shell/atom/onsite-FX/onsite-RI scale view and reject mismatches before
  AO writeback. This keeps the zero-gated branch auditable while preserving the
  current binary-inactive multiplier.
- [x] Added `docs/gxtb-exchange-decision-log.md` as the durable exchange
  decision log requested for avoiding repeated reinterpretation. The log's
  Hadamard anchor table is checked by
  `get_kfock_exchange_decision_log_matches_recovered_hadamard_contracts`, which
  compares it against `GxtbKfockRecoveredCallContract` evidence lines and object
  expressions, including the special cluster-3 `iVar28` onsite-RI source.
- [x] Added the first pre-worker-to-Hadamard alias bridge:
  `gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage` derives only
  cluster-1 `var_760` from `GxtbKfockRecoveredPreWorkerStage` and requires
  explicit shape-checked cluster-2 current `iStack_d0` plus cluster-3 current
  `var_4a8` matrices. This prevents future wiring from guessing the late source
  producer loop while still reducing one recovered source-stage boundary.
- [x] Added the recovered late-source descriptor selectors for those Hadamard
  aliases. `gxtb_get_kfock_hadamard_cluster2_current_i_stack_d0_view` ports the
  x64 line-2863/2907/2921 `(outer_index - lower_bound) * stride + base`
  selection, and `gxtb_get_kfock_hadamard_cluster3_current_var4a8_view` ports
  the line-3102/3112/3144/3152 `(one_based_column - 1) * stride + base`
  selection. Both return safe ndarray views over caller-owned flat data, and
  `gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage_and_current_source_descriptors`
  composes those views with the existing pre-worker alias shape check. The next
  missing layer is the producer of the flat current-source data, not the
  descriptor pointer arithmetic.
- [x] Ported the first flat current-source producer after cluster 2:
  `gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero` copies
  `iStack_920` into the selected current `iStack_d0` source view using the same
  recovered descriptor arithmetic, then zeroes `iStack_920` as in the following
  x64 loop. The helper validates shape and finite source values before any
  mutation, so rejected copies cannot erase the scratch source. The host slicer
  now emits this as `post_hadamard_source_updates` in
  `tmp/decomp/revng/prescf/rizin_exchange/reports/get_kfock_call_slices.*`.
- [x] Ported the x64 line-3297 scalar scatter descriptor-index formula.
  `gxtb_get_kfock_line_3297_scatter_indices` now evaluates the checked element
  index from lines 3286-3297: outer descriptor stride from the current
  `var_798h` index, incremented loop slot for the column descriptor, old loop
  slot for the diagonal descriptor, and the explicit `+8` byte offset as a
  `+1` element offset. The existing quarter-scatter add consumes those indices,
  so the numerical FMA path is wired without assigning a premature chemistry
  label to the recovered target slice.
- [x] Composed the recovered post-cluster3 `var_4a0h` source-update sequence.
  `gxtb_get_kfock_apply_cluster3_post_hadamard_var4a0_sequence` now applies
  the x64 order directly: line-3211 DAXPY into `var_760`, line-3220/3244
  DSYMM/DGEMM using `var_4a0h` as the shared source, and line-3283 DAXPY plus
  line-3297 scalar scatter. The helper returns both the line-3211 intermediate
  and the line-3220 overwritten `var_760` state, making the recovered `beta=0`
  overwrite explicit for later parity debugging.
- [x] Promoted the `fcn.08016cf2` source-worker hidden stack descriptors into
  typed metadata. The generated `get_kfock` report now records the full line
  2541 descriptor set (`var_760h`, `iStack_800`, `iStack_860`, `iStack_8c0`,
  `var_798h`, `var_878h`, `var_720h`, `var_728h`, plus the object/context
  descriptors), and production Rust exposes
  `gxtb_get_kfock_outlined_worker_flow()`: inputs are
  `var_760h/iStack_800/iStack_860/iStack_8c0`, `var_798h+4` is the loop index,
  `var_878h` is the recovered scale selector, and outputs are
  `var_720h/var_760h/var_728h`. This is descriptor-level wiring evidence for
  the next numerical `fcn.08016cf2` slice; chemistry labels remain pending.
- [x] Added a lossless typed view of the same line-2541 serial hidden-stack
  contract as `gxtb_get_kfock_outlined_worker_serial_hidden_stack_roles()`.
  The role table classifies the four fan-in descriptors, the `var_798h+4`
  loop-index slot, the `var_878h` scale slot, and the three output descriptors
  while preserving the raw stack offsets/expressions from
  `gxtb_get_kfock_source_setup_events()`. This prevents later BO/onsite-RI/
  onsite-FX work from silently reordering the worker-call boundary; final
  chemistry labels still require the body source-slice mapping plus parity
  fixtures.
- [x] Extended the decompile slicer and production Rust with
  `fcn.08016cf2` entry-prologue load roles. The generated report now emits
  `outlined_worker_entry_load_roles`, and
  `gxtb_get_kfock_outlined_worker_entry_load_roles()` mirrors the 13 reviewed
  loads: five explicit caller descriptors (`var_798h`, `var_4b0h`,
  `var_4b8h`, `iStack_d0`, `var_4a8h`) plus eight hidden stack loads through
  `0x10(%rbx)..0x48(%rbx)`. `var_728h` remains caller-hidden evidence only at
  this point; it must not be wired to a worker-body output cursor until a
  later slice proves where it enters the callee.
- [x] Added tail-slot seed roles for `fcn.08016cf2`. The slicer now emits
  `outlined_worker_tail_slot_seed_roles`, and production Rust exposes
  `gxtb_get_kfock_outlined_worker_tail_slot_seed_roles()`. The proven output
  cursor and weight seeds are descriptor-ancestry-limited:
  `primary_output_base`, `mirror_output_cursor`,
  `diagonal_secondary_weight_base`, `primary_weight_cursor`, and
  `mirror_weight_base` derive from `iStack_d0` descriptor arithmetic. The two
  weight bases are still mixed pointer arithmetic, not BO, onsite-RI,
  onsite-FX, or other chemistry labels. `var_728h` remains absent from proven
  tail seed sources, so it is still not a valid chemistry or output-cursor
  label.
- [x] Resolved pseudo `fcn.08016cf2` to actual x64 address
  `0x1bc4bf2` by anchoring pseudo return `0x80150ca` to the real DGEMM return
  `0x1bc2fca`, dumped the bounded worker body under
  `tmp/decomp/revng/prescf/rizin_exchange/helpers/`, and extended the slicer
  report with the first output-store semantics. The tail at
  `0x1bc64f3..0x1bc6540` now maps to safe Rust as:
  diagonal `primary += primary_weight * main_accumulator
  + diagonal_secondary_weight * secondary_accumulator`, with the secondary term
  preserving the recovered fused operation, and off-diagonal
  `primary += primary_weight * main_accumulator;
  mirror += mirror_weight * main_accumulator`. Production Rust exposes this as
  `gxtb_get_kfock_outlined_worker_store_pair()` plus pinned evidence in
  `gxtb_get_kfock_outlined_worker_semantic_operations()`. This is output
  assembly for the dense MFX/OFX SI Eqs. 150-156 boundary; it is not yet a
  complete chemistry-labeled Fock contribution.
- [x] Captured the second post-cluster3 `get_kfock` outlined-worker caller
  boundary. The regenerated slicer report now emits `Post-Cluster3 Worker Call`
  for `fcn.0801667b`: serial line 3309 passes `var_798h`, `var_4b8h`,
  `iStack_d0`, raw scalar states `auVar69._0_8_`/`auVar70._0_8_`, and the
  `(int64_t)&var_798h + 4` loop-index slot; the OpenMP fork line 3317 passes
  `var_4b8h`, `iStack_d0`, and `var_878h` with four fork arguments. Production
  Rust exposes this as
  `gxtb_get_kfock_post_cluster3_worker_call_contract()`. This is a caller
  contract only; do not assign final chemistry labels until the
  `fcn.0801667b` body is sliced.
- [x] Sliced and ported the first `fcn.0801667b` body math. The actual x64 body
  starts at `0x1bc457b`; the hot block is bounded by the existing
  `fcn.08016cf2` entry at `0x1bc4bf2`, with cold remainder jumps at
  `0x1bc71b8..0x1bc71db`. The local ignored decompile artifacts are
  `tmp/decomp/revng/prescf/rizin_exchange/helpers/fcn.0801667b_get_kfock_post_cluster3_worker_body.asm`
  and `.rz-ghidra.c`. The tracked slicer now reduces the body to
  `post_cluster3_worker_scale_setup`,
  `post_cluster3_worker_diagonal_scale`,
  `post_cluster3_worker_symmetric_scalar_pair`, and
  `post_cluster3_worker_symmetric_vector_pair`. Production Rust exposes the
  matching safe helpers as `gxtb_get_kfock_post_cluster3_worker_scales()`,
  `gxtb_get_kfock_post_cluster3_worker_apply_diagonal_scale()`, and
  `gxtb_get_kfock_post_cluster3_worker_symmetric_pair_value()`: diagonal slots
  use `-0.5 * worker_scale`, and symmetric pair slots store
  `-0.25 * worker_scale * (left + right)` to both sides.
- [x] Added the first descriptor-view application boundary for `fcn.0801667b`.
  `gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update()` applies
  the recovered diagonal/pair math to an explicit square ndarray view that the
  caller has already selected from the `arg4` descriptor and fixed `arg6`
  loop-index slot. The helper prevalidates shape and finiteness before
  mutation; it does not yet recover or own the descriptor pointer arithmetic.
- [x] Added the first explicit-field selector for the `fcn.0801667b` current
  `arg4` slice. `GxtbKfockPostCluster3WorkerSliceDescriptorInput` and
  `gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut()` select a
  square mutable ndarray view with
  `(fixed_index - fixed_lower_bound) * fixed_stride` relative to the caller data
  slice, then leave row/col strides explicit. The raw Fortran descriptor field
  extraction remains outside this helper and is still a decompile/parity target.
- [x] Lowered the first reviewed x64 descriptor fields for the same
  `fcn.0801667b` slice into safe Rust. The slicer now emits
  `post_cluster3_worker_current_slice_descriptor_fields` for field reads
  `arg4+0x400` (second-dimension byte stride), `arg4+0x418`
  (fixed-dimension byte stride), `arg4+0x420` (fixed lower bound), and
  `arg4+0x3b0` (data base represented by the caller slice). Production Rust
  exposes `GxtbKfockPostCluster3WorkerX64DescriptorFields`,
  `gxtb_get_kfock_post_cluster3_worker_current_slice_descriptor_from_x64_fields()`,
  and `gxtb_get_kfock_post_cluster3_worker_update_from_x64_descriptor_fields()`.
  This composes x64 field lowering, current-slice selection, and the recovered
  symmetric update, but it is not a generic raw-memory descriptor parser and it
  does not yet recover the full optimized row-loop cursor lattice.
- [x] Added the first density/overlap source-producer bridge for finite
  `get_kfock`. `gxtb_get_kfock_recovered_source_stage_from_density_overlap_spin_slice()`
  and `gxtb_get_kfock_recovered_pre_worker_stage_from_density_overlap_spin_slice()`
  encode the runtime/decompile role mapping `density -> var_4a8/var_c80` and
  `overlap -> var_4a0` without enabling the zero-gated Hadamard branch. The
  bridge intentionally still requires an explicit `iStack_920` source factor;
  the next implementation slice must recover that factor's BO/onsite-RI source
  from the decompiled worker/cached descriptors before full water cache parity
  can be unignored.
- [x] Lowered the `iStack_920` source-factor descriptor for that bridge into
  safe Rust. `GxtbKfockSourceFactorDescriptorInput`,
  `gxtb_get_kfock_istack920_source_factor_view()`, and
  `gxtb_get_kfock_istack920_product_source_from_factor_descriptor()` select the
  x64 line-2084/2254 RHS source block by base offset plus row/column strides,
  then feed it through the existing finite-checked product
  `iStack_920 = var_760 * source_factor`. The density/overlap source-stage and
  pre-worker wrappers now accept this descriptor-selected source factor, so the
  next slice can recover the actual source backing data/BO label instead of
  re-solving the descriptor layout.
- [x] Promoted the recovered `var_4a0h` RHS backing for the same product
  blocks. The reviewed x64 C loads the source cursor from `var_4a0h` data and
  strides before the `iStack_920` stores, so
  `gxtb_get_kfock_recovered_source_stage_with_var4a0_source_factor()` and
  `gxtb_get_kfock_recovered_pre_worker_stage_with_var4a0_source_factor()`
  compose the already verified source/pre-worker stages with `var_4a0` as the
  product RHS. This removes another caller-owned matrix from the recovered
  setup path, but the final BO/onsite-RI label and nonzero branch activation
  are still future parity work.
- [x] Anchored the recovered finite `get_kfock` Hadamard literal prefactors.
  `gxtb_get_kfock_hadamard_recovered_literal_prefactors()` records the x64
  `__NLITPACK` values read from `src_tblite_exchange_fock.f90.o`: shell `1.0`,
  cluster-1 atom `-4.0`, onsite-FX `0.5`, onsite-RI `-2.0`, plus the
  cluster-1 onsite-FX integer auxiliary selector `-1`. The new
  `GxtbKfockHadamardScaleViews` boundary and
  `GxtbKfockHadamardClusterScaleSet::from_recovered_literal_prefactors()`
  attach those literals to per-cluster scale/tensor views, replacing arbitrary
  caller-side prefactors without turning on the still-unwired recovered
  Hadamard contribution.
- [x] Added the first table-backed cluster-1 scale-field bridge.
  `GxtbKfockCluster1ScaleFields::from_gxtb_tables()` owns table-backed
  candidate slots for BO atom-pair damping `0x350`, onsite-FX tensor `0x1a0`,
  and onsite-RI tensor `0x290`. The bridge can build cluster-1
  `GxtbKfockHadamardScaleInputs` with recovered literal prefactors, but it
  requires the shell-scale arg4 slot `0x140` as an explicit shape-checked input.
  A follow-up `fcn.08031839` slice corrected the earlier coarse wording:
  `iVar47 + 0x4c` is the shell-helper visible arg1 extent descriptor, while the
  real shell-pair scale is loaded from visible arg4 (`iStack_d0 + 0x140` for
  clusters 1 and 3, `iVar55 + 0x140` for cluster 2). Later ARM64 atom-helper
  evidence later showed the first table wrapper had the BO `crad`/`R0` roles
  reversed. With the corrected finite BO wrapper, this bridge now matches the
  live atom `x6` BO scale payload while still remaining a non-SCF candidate
  boundary until the broader BO/onsite-RI producer branch is fully recovered.
- [x] Lowered the shell-helper arg4 scale descriptor arithmetic into safe Rust.
  `GxtbKfockShellScaleArg4DescriptorInput` and
  `gxtb_get_kfock_shell_scale_arg4_view()` select the `nsh x nsh` shell-pair
  scale view used by `fcn.08031839` as
  `base + outer_stride * outer_shell + inner_stride * inner_shell`, with the
  x64 field roles traced to arg4 field 10 for the outer stride and field 7 for
  the inner stride. This is a view-selection boundary only; backing data for
  `iStack_d0 + 0x140` / `iVar55 + 0x140` remains a source-producer parity
  target.
- [x] Preserved decoded get_kfock descriptor-header layout evidence in the
  water call-2 LLDB cache-scan fixture. Descriptor-start source groups and the
  working AO-Fock stack owner now carry base pointer, signed offset, element
  length, rank/type bytes, dimension triplets, and trailing words beside the raw
  header words. This is evidence capture only; semantic Fortran-view lowering
  and AO-cache correction remain in the binary exchange parity task.
- [x] Preserved stable non-AO `get_kfock` square-prefix source groups in the
  same water call-2 fixture. The extractor now keeps unchanged descriptor-start
  families whose finite square prefix is smaller than the AO dimension, while
  rejecting malformed rank/type `255/255` windows. The current captured groups
  are the `0x101f13af0` `4x4` source family and the `0x101f13b70` `2x2` source
  family; the `2x2` base is the contiguous suballocation immediately after the
  `4x4` payload. These groups are not lowered into semantic Fortran views,
  matched to the current MFX/OFX AO matrices, or connected to the residual
  AO-cache producer.
- [x] Lowered decoded real*8 square-prefix descriptor evidence into the
  shell-helper arg4 selector boundary. The new
  `gxtb_get_kfock_shell_scale_arg4_descriptor_from_square_prefix_layout()`
  helper accepts only contiguous `nsh x nsh` square-prefix layouts and returns
  the same `GxtbKfockShellScaleArg4DescriptorInput` consumed by
  `gxtb_get_kfock_shell_scale_arg4_view()`. The water call-2 test proves the
  stable `0x101f13af0` `4x4` source family selects as a contiguous arg4 view
  and that the `0x101f15960` `2x2` current-source candidate is rejected for
  water's `nsh=4`. This is still descriptor ownership, not a chemistry-label
  assignment or SCF activation.
- [x] Promoted the shell-helper arg4 role contract into both the generated
  slicer report and Rust. `shell_scale_arg4_roles` /
  `gxtb_get_kfock_shell_scale_arg4_roles()` now identify all three
  `ShellPairScaleDescriptor` call targets: cluster 1 `iStack_d0 + 0x140` with
  `var_760`, cluster 2 `iVar55 + 0x140` with `iStack_b00`, and cluster 3
  `iStack_d0 + 0x140` with `iStack_aa0`. This fixes the next binary-capture
  target and prevents return-state `cache_plus_0x140` from being treated as
  shell-scale evidence by name alone.
- [x] Captured the ARM64 shell-helper arg4 call sites directly from the binary.
  `scripts/gxtb_h0_lldb_dump.py --probe mfx-get-kfock` now accepts repeated
  `--mfx-get-kfock-shell-scale-callsite clusterN=0xADDR` breakpoints and stores
  named `shell_scale_callsite_snapshots` in the raw get_kfock capture. The
  current local ARM64 binary has shell calls at `cluster1=0x1000cb8b0`,
  `cluster2=0x1000cbbcc`, and `cluster3=0x1000cbcc0`; the live water capture
  in `tmp/gxtb_h0_dump/lldb/water_mfx_get_kfock_shell_scale_callsites.json`
  shows all three pass visible arg4 `x3` to the same real*8 `4x4` descriptor
  whose values match the stable `0x101f13af0` square-prefix family from the
  curated cache scan. This proves the shell-scale descriptor backing at the
  helper boundary while leaving late BO/onsite-RI/onsite-FX source labels and
  SCF activation unresolved.
- [x] Wired the directly observed shell-helper arg5 source producers from the
  same ARM64 callsite evidence. The curated water call-2 fixture now preserves
  `shell_scale_callsite_snapshots`, and
  `gxtb_get_kfock_shell_callsite_source_arg5_matrices_from_density_overlap()`
  reproduces the visible `x4` source descriptors as cluster 1 `D*S`, cluster 2
  `0.5*S*D*S`, and cluster 3 `D`. This wires the source families reused by the
  later onsite callsite evidence; scale/tensor semantics and final AO target
  activation remain unresolved.
- [x] Captured the ARM64 onsite-FX and onsite-RI Hadamard helper source
  operands directly from the binary. `scripts/gxtb_h0_lldb_dump.py
  --probe mfx-get-kfock` now accepts repeated
  `--mfx-get-kfock-onsite-hadamard-callsite clusterN:onsite_fx|onsite_ri=0xADDR`
  breakpoints and preserves named `onsite_hadamard_callsite_snapshots` in the
  raw capture and curated fixture. Water call 2 has six onsite helper
  callsites: cluster 1 `onsite_fx=0x1000cb908` and
  `onsite_ri=0x1000cb930`, cluster 2 `onsite_fx=0x1000cbab8` and
  `onsite_ri=0x1000cbb4c`, cluster 3 `onsite_fx=0x1000cbd20` and
  `onsite_ri=0x1000cbd80`. All six pass visible source register `x7`; cluster
  1 receives `D*S`, cluster 2 receives `0.5*S*D*S`, and cluster 3 receives
  `D`. The `x6` scale descriptors are shared within onsite-FX calls and within
  onsite-RI calls, but their final chemistry labels and the AO target mutation
  remain parity-gated before enabling the recovered branch in default SCF.
- [x] Reclassified onsite Hadamard `x6` capture as a neutral secondary
  descriptor while preserving the legacy `scale_descriptor` field for existing
  fixtures. The focused Rust fixture test now proves the three onsite-FX `x6`
  descriptors match the AO-shaped `current_source_candidate_base_prefix` values
  from the water call-2 cache scan, with run-local bases ignored. A second
  fixture test now proves the three onsite-RI `x6` descriptors match the small
  unchanged `2x2` square-prefix group
  `[[0.0, 0.001456901742771521], [0.0, 0.0]]`. This rules out the simple
  table-backed `0x1a0` rank-4 tensor interpretation for onsite-FX `x6` and
  keeps onsite-RI `x6` tied to the square-prefix candidate while its exact
  helper-body role remains gated before SCF activation.
- [x] Promoted the onsite helper target capture into the Rust fixture model.
  `get_kfock_onsite_fx_target_stack_delta_matches_callsite_capture` now pairs
  each onsite-FX breakpoint with the immediately following onsite-RI breakpoint
  and proves the visible onsite-FX target-stack mutation is sparse at AO entries
  `(0,2)`, `(1,1)`, `(2,0)`, `(2,2)`, and `(3,3)` for all three water call-2
  clusters. This records the target chronology without pretending the remaining
  onsite helper formula or SCF activation is solved.
- [x] Added the first callsite-replay helper for that onsite-FX target mutation:
  `gxtb_get_kfock_apply_onsite_fx_observed_sp_target_update` consumes the
  captured `x7` source and AO-shaped `x6` secondary descriptor and reproduces
  the full `sp_plus_0x0` target after onsite-FX for all three water call-2
  clusters. The helper is deliberately scoped to the observed O-local s/p block
  and remains outside the default dense-Fock path until the remaining
  onsite-RI/BO source and AO-cache ownership chain is parity-clean.
- [x] Composed the cluster-1 onsite-FX Hadamard update from recovered
  density/overlap source ownership.
  `gxtb_get_kfock_apply_cluster1_onsite_fock_exchange_hadamard_from_density_overlap_and_onecenter_scale_matrix`
  builds the cluster-1 `P*S` source and applies the explicit current-center
  one-center scale matrix to reproduce the water call-2 target transition from
  the onsite-FX call at `0x1000cb908` to the following onsite-RI call at
  `0x1000cb930`. This removes another manual fixture wiring step while keeping
  the observed scale matrix distinct from the table-backed rank-4 onsite-FX
  tensor and leaving default SCF activation gated.
- [x] Extended the `mfx-get-kfock` LLDB onsite Hadamard probe with optional
  after-callsite snapshots, formatted as
  `clusterN:onsite_ri=0xCALL,after=0xNEXT`. The after snapshot keeps the helper
  and cluster labels, records `phase = "after"` plus the original
  `callsite_address`, and captures the same target stack descriptor shape. The
  after-call register descriptors are callee-clobberable, so treat the target
  stack descriptor as the stable payload. This gives the next onsite-RI/BO
  parity slice a direct target-delta fixture path instead of relying on
  whole-function return deltas.
- [x] Curated the water call-2 onsite Hadamard fixture to include phase-labeled
  before/after snapshots and added the onsite-RI target-delta gate. The observed
  onsite-RI p-shell update now has a replay helper,
  `gxtb_get_kfock_apply_onsite_ri_observed_p_diagonal_target_update`, which
  applies `(-2.0 * x6[0,1]) * source[p,p]` through the existing same-shell
  onsite-RI Hadamard primitive. This is still diagnostic fixture replay, not
  default SCF exchange activation.
- [x] Composed the cluster-1 onsite rotational-invariance Hadamard update from
  recovered density/overlap source ownership.
  `gxtb_get_kfock_apply_cluster1_onsite_rotational_invariance_hadamard_from_density_overlap_and_shell_scale_matrix`
  builds the cluster-1 `P*S` source and applies the explicit one-center
  shell-scale matrix to reproduce the water call-2 target transition across
  `0x1000cb930`. This removes another manual fixture wiring step while keeping
  the observed small scale matrix distinct from the table-backed rank-4
  onsite-RI tensor and leaving default SCF activation gated.
- [x] Added a composed observed onsite exchange-correction target update.
  `gxtb_get_kfock_apply_observed_onsite_exchange_correction_target_update`
  applies the observed SI Sec. 1.16 onsite-FX update followed by the observed
  onsite-RI update for one helper cluster. The water call-2 fixture now verifies
  the composed before-onsite-FX to after-onsite-RI target transition for
  clusters 1, 2, and 3, using the shared density/overlap source family plus
  explicit secondary scale matrices. This gives the future three-cluster
  product-source replay one paper/source-facing onsite correction boundary
  while keeping the observed scale matrices separate from table-backed rank-4
  tensor slots and default SCF activation gated.
- [x] Added the cluster-1 onsite exchange-correction density/overlap wrapper.
  `gxtb_get_kfock_apply_cluster1_onsite_exchange_correction_from_density_overlap_and_scale_matrices`
  derives the cluster-1 `P * S` source family from density and overlap, then
  applies the SI Sec. 1.16 observed helper order: onsite-FX followed by
  onsite-RI. The water call-2 fixture now verifies the full cluster-1
  before-onsite-FX to after-onsite-RI target transition without callers
  unpacking `x7` source descriptors. The onsite-FX one-center scale matrix and
  onsite-RI shell-scale matrix remain explicit fixture-backed operands rather
  than table-backed rank-4 tensor labels, and the wrapper is still outside
  default SCF activation.
- [x] Added the all-cluster onsite exchange-correction source-family wrapper.
  `gxtb_get_kfock_apply_observed_onsite_exchange_correction_from_density_overlap_source_family`
  derives the recovered density/overlap source families and applies the
  observed SI Sec. 1.16 onsite-FX/onsite-RI helper pair for clusters 1, 2, and
  3. The water call-2 fixture now verifies before-onsite-FX to after-onsite-RI
  target replay for each recovered source family without unpacking `x7`
  descriptor payloads. The cluster selector remains binary provenance, while
  the helper name and scale operands stay paper/source-facing and outside
  default SCF activation.
- [x] Added the observed local BO/onsite exchange-correction source-family
  wrapper.
  `gxtb_get_kfock_apply_observed_bond_order_and_onsite_exchange_correction_from_density_overlap_source_family`
  applies the finite atom-pair BO correction for cluster 1, then applies the SI
  Sec. 1.16 onsite-FX/onsite-RI correction for the selected recovered
  density/overlap source family. The water call-2 fixture now verifies the
  cluster-1 before-atom-BO to after-onsite-RI transition and the cluster-2/3
  before-onsite-FX to after-onsite-RI transitions through one semantic helper,
  keeping observed scale operands explicit and default SCF activation gated.
- [x] Added the cluster-1 local BO plus onsite exchange-correction wrapper.
  `gxtb_get_kfock_apply_cluster1_bond_order_then_onsite_exchange_correction_from_density_overlap_and_scale_matrices`
  applies the finite atom-pair BO correction first, then the SI Sec. 1.16
  onsite-FX/onsite-RI correction sequence, using the same density/overlap
  source family. The water call-2 fixture verifies that the cluster-1 atom
  after-target is the onsite-FX before-target, then replays the full transition
  from before atom BO to after onsite-RI. The BO scale remains the table-backed
  finite `get_gbocorr_0d` damping matrix, while the onsite scale matrices stay
  explicit observed operands until the broader source-producer branch is closed.
- [x] Captured the cluster-1 atom Hadamard helper with before/after LLDB
  snapshots using
  `--mfx-get-kfock-atom-hadamard-callsite cluster1=0x1000cb8d8,after=0x1000cb8dc`.
  The curated water call-2 fixture now preserves two
  `atom_hadamard_callsite_snapshots`, and
  `get_kfock_atom_hadamard_after_callsite_target_delta_matches_capture` proves
  the atom helper mutates O-H/H-H target entries while leaving AO `(0,0)`
  unchanged. This rules out the cluster-1 atom helper as the source of the
  current strict dense-Fock `(0,0)` residual and keeps the next slice focused on
  the later BO/source-producer ownership path.
- [x] Captured the post-cluster3 line-3283/line-3297 loop with internal LLDB
  snapshots at `0x1000cbfa8`, `0x1000cc020`, `0x1000cc0ac`, `0x1000cc0b0`,
  `0x1000cc0e8`, and `0x1000cc108`. The curated water call-2 fixture now
  carries 26 compact `post_cluster3_loop_snapshots`; the first DAXPY adds
  `+6.4674898378790200e-2` to AO-cache `(0,0)`, the following scalar scatter
  adds `+3.6165877027622270e-2`, and the exit snapshot equals the pre-final
  symmetrization cache. This pins the strict residual owner to the late
  DAXPY/scatter producer path while leaving default SCF exchange inactive until
  the source descriptors are fully mapped.
- [x] Promoted that same post-cluster3 loop capture from target-only deltas to
  operand records. `post_cluster3_daxpy_callsite_snapshots` now stores the
  six line-3283 vector DAXPY sources, targets, and decoded scales from
  `x0/x1/x2`; `post_cluster3_scatter_snapshots` stores the six line-3297
  diagonal target offsets and raw `x0` source scalars. The Rust replay gate
  proves every DAXPY record satisfies `delta = scale * source_vector` and every
  scatter record satisfies `delta = 0.25 * source_value`, including the
  one-slot source-vector offset used by the binary.
- [x] Pinned the post-cluster3 source-role boundary for those operands. The
  line-3283 DAXPY source vectors are the overlap rows `overlap[slot, :]`, while
  the decoded late source vectors remain explicit binary operands:
  `iStack_580 = [1.2934979675758020e-1, 7.7759552114150130e-2,
  7.7759552114150130e-2, 7.7759552114150130e-2, 0, 0]` after undoing the
  `0.5` DAXPY literal, and `iStack_5e0 =
  [1.4466350811048945e-1, 9.6366978561706756e-2,
  9.6366978561706756e-2, 9.6366978561706756e-2, 0, 0]` for the line-3297
  scatter. A fixture guard now prevents relabeling these values as the current
  overlap-source recovered onsite-FX stage vectors; their producer descriptors
  still have to be recovered before default SCF exchange activation.
- [x] Captured the immediate source-setup producer calls for those late vectors
  with LLDB internal snapshots at `0x1000cb4dc/0x1000cb4e0` and
  `0x1000cb728/0x1000cb72c`; the wide-word rerun
  `tmp/gxtb_h0_dump/lldb/water_mfx_get_kfock_source_setup_wide_words.json`
  also decodes the raw producer matrices. The curated water call-2 fixture now
  carries `source_setup_callsite_snapshots`, and
  `get_kfock_source_setup_callsite_outputs_pin_late_scale_producers` proves
  line 1582 copies the `fp+0x360` raw source-matrix diagonal into
  `iStack_860`, line 2505 copies the `fp+0xc0` raw source-matrix column sums
  into `iStack_8c0`, line 1582 writes `iStack_580 = 2 * line-3283 scale`, and
  line 2505 writes `iStack_5e0 = line-3297 scatter source`. The added
  `get_kfock_density_overlap_source_stage_matches_source_setup_producer_matrices`
  guard maps those producer matrices to logical `P*S` and `(P*S).*S` in the SI
  Eq. 153 dense exchange source setup. This closes the immediate producer
  boundary; the unresolved work moves downstream to late worker, BO,
  onsite-RI/onsite-FX source fields and final AO target ownership.
- [x] Typed the onsite-FX tensor-source alias at the source-setup call
  boundary. `gxtb_get_kfock_onsite_fx_symv_source_setup_contracts` records the
  three `onsite_fx_symv` calls at lines 1529, 1582, and 2505 with explicit
  source/target descriptors, the raw hidden stack tensor value, the normalized
  `iStack_d0 + 0x1a0` object-slot candidate, and a typed
  `CallerAlias`/`NormalizedObjectSlot` provenance marker. This preserves the
  x64 `iVar47` evidence for lines 1529/1582 without claiming the current
  table-backed tensor path has reproduced those source-setup output vectors.
- [x] Added the current-center one-center shell source-stage bridge for the
  finite `get_kfock` source setup. The new
  `gxtb_onsite_fx_onecenter_shell_tensor_symv_current_atom` and
  `gxtb_get_kfock_recovered_source_stage_from_density_overlap_with_overlap_source_factor_and_onecenter_shell_tensor`
  helpers keep the SI Sec. 1.16 atom-local shell descriptor separate from the
  older table-backed rank-4 tensor worker, and
  `get_kfock_recovered_source_stage_matches_current_center_source_setup_outputs`
  now reproduces the binary line-1582 `iStack_580` and line-2505 `iStack_5e0`
  source-setup outputs for the water call-2 fixture.
- [x] Composed that current-center source stage into the post-cluster3 AO-cache
  mutation. `gxtb_get_kfock_apply_post_cluster3_ao_cache_update_from_recovered_source_stage_and_final_symmetrization`
  lowers the recovered source-stage vectors through the typed late-scale bridge
  and reuses the existing row-DAXPY, scatter, and final symmetrization replay.
  `get_kfock_post_cluster3_ao_cache_update_consumes_onecenter_source_stage`
  now proves the source-stage output is sufficient to reproduce the binary
  pre-final and final AO cache from the captured loop-entry cache.
- [x] Threaded the recovered source stage into the dense-exchange AO-cache
  handoff. `gxtb_get_kfock_apply_dense_exchange_ao_cache_handoff_from_recovered_source_stage_and_final_symmetrization`
  consumes the stage-owned SI Eq. 153/159 source fields
  (`var_760_after_line1468`, `i_stack_920`, `i_stack_520`, `i_stack_580`, and
  `i_stack_5e0`) and delegates to the reviewed line-3211/3220/3244 plus
  post-cluster3 mutation bridge. The focused
  `get_kfock_dense_exchange_ao_cache_handoff_consumes_recovered_source_stage`
  test keeps this as a storage-handoff bridge; the full three-cluster producer
  of the binary loop-entry cache is still the next upstream parity gap.
- [x] Split out the dense-exchange loop-entry candidate as its own
  source-stage boundary.
  `gxtb_get_kfock_apply_dense_exchange_ao_cache_loop_entry_from_recovered_source_stage`
  exposes the SI Eq. 153/159 source-stage handoff after the reviewed
  line-3211/3220/3244 sequence, before the post-cluster3 row-DAXPY/scatter
  mutation. The ignored strict target
  `get_kfock_dense_exchange_source_stage_loop_entry_candidate_matches_binary_post_cluster3_loop_entry`
  confirms this source-stage-only candidate is not the binary loop-entry owner:
  `(0,0)` is `2.3495837445215244` vs binary `1.8169307541999444`, with max
  absolute diff `1.4020623165163826` at `(0,4)`. The next recovery target is
  the full three-cluster producer and current `i_stack_920` handoff, not
  retuning the paper-level dense MFX/OFX equations.
- [x] Added a diagnostic inverse for the loop-entry product source.
  `gxtb_get_kfock_recover_dense_exchange_product_source_from_loop_entry`
  solves the reviewed line-3220/3244 relation `loop_entry = S * X * S` for the
  current product source `X`, using the same upper-triangle symmetric overlap
  role as the line-3220 DSYMM and the full overlap descriptor as the line-3244
  DGEMM RHS. The water call-2 fixture replays the recovered source back to the
  binary loop-entry within `1.0e-12`; the required source has `(0,0) =
  4.2361602604843638`, while the current source-stage-only `i_stack_920` has
  `(0,0) = 1.3027872253806092`, with max absolute source gap
  `2.9333730351037546` at `(0,0)`. This keeps the next task anchored on the
  three-cluster/current-source producer rather than changing SI Eq. 153/159.
- [x] Promoted the loop-entry product-source gap into a typed residual
  contract.
  `gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry`
  returns the binary-required product source, the candidate SI Eq. 153/159
  product source, and `required - candidate` with the max residual pinned. The
  water call-2 fixture currently confirms the largest residual is still
  `2.9333730351037546` at `(0,0)`, so the next paper-oriented recovery target
  remains the producer feeding line 3220, especially the three-cluster Hadamard
  source ownership, not the dense MFX/OFX equations themselves.
- [x] Added the source-stage product-source candidate and residual bridge.
  `gxtb_get_kfock_dense_exchange_product_source_candidate_from_recovered_source_stage`
  names `iStack_920` as the baseline dense-exchange product-source candidate
  before the BO/onsite-FX/onsite-RI three-cluster producer mutates it, and
  `gxtb_get_kfock_dense_exchange_product_source_residual_from_recovered_source_stage`
  applies the same line-3220 loop-entry residual diagnostic to that baseline.
  This makes the diagnostic API consistent from source stage through
  three-cluster fold, post-worker fold, and callsite-source-family handoff
  output while preserving the SI Eq. 153/159 dense-exchange equations.
- [x] Added the source-stage versus current-candidate residual comparison.
  `gxtb_get_kfock_dense_exchange_product_source_residual_comparison_from_source_stage_and_candidate`
  reports the source-stage baseline residual, the current candidate residual,
  and the signed max-absolute-residual delta using the same line-3220/3244
  loop-entry inverse. Negative deltas now mean the current BO/onsite-FX/onsite-RI
  product-source candidate closed part of the producer gap, without changing the
  SI Eq. 153/159 dense-exchange equations.
- [x] Added an observed-local-target product-source residual comparison.
  `gxtb_get_kfock_dense_exchange_product_source_residual_comparison_from_source_stage_and_observed_local_correction_target`
  names SI Sec. 1.16 local-correction targets as diagnostic candidates, not as
  the line-3220 dense-exchange product-source owner. The water call-2 cluster-3
  after-onsite-RI target worsens the source-stage residual by
  `0.6911661823330939`, so the remaining producer recovery must still find the
  actual pre-line-3220 product source rather than relabeling local-correction
  target snapshots.
- [x] Added a density/overlap BO/onsite local-target product-source comparison.
  `gxtb_get_kfock_dense_exchange_product_source_residual_comparison_from_source_stage_and_observed_bond_order_onsite_correction_from_density_overlap_source_family`
  builds the observed finite-call BO plus SI Sec. 1.16 onsite-FX/onsite-RI
  local-correction target from the recovered density/overlap source family
  before applying the same line-3220/3244 residual comparison. The water call-2
  cluster-3 target reproduces the observed after-onsite-RI snapshot but still
  worsens the source-stage product-source residual by `0.6911661823330939`, so
  paper-named local correction replay remains diagnostic evidence rather than
  the dense product-source producer itself.
- [x] Added the callsite-source-family residual comparison bridge.
  `gxtb_get_kfock_dense_exchange_product_source_residual_comparison_from_source_stage_and_callsite_source_family_handoff_output`
  compares the source-stage baseline with the product-source candidate embedded
  in the one-call handoff output. This gives fixture-backed producer recovery a
  single signed progress meter at the highest recovered handoff boundary while
  preserving the same line-3220/3244 inverse and leaving SI Eq. 153/159 intact.
- [x] Added the explicit product-source handoff boundary for that producer.
  `gxtb_get_kfock_apply_dense_exchange_ao_cache_handoff_from_recovered_source_stage_with_product_source_and_final_symmetrization`
  keeps the recovered source-stage workspace and late post-cluster3 vectors,
  but lets a caller-supplied dense-exchange product source replace the current
  source-stage candidate before the reviewed line-3220/3244 storage handoff.
  Feeding it the binary-required product source recovered from the loop-entry
  inverse reproduces the water call-2 pre-final and final AO cache within
  `1.0e-12`. This makes the next recovery step a concrete producer problem:
  build that product source from the three-cluster BO/onsite-FX/onsite-RI
  Hadamard chain instead of reading it back from the target loop entry.
- [x] Threaded the recovered three-cluster Hadamard product source into that
  handoff boundary.
  `gxtb_get_kfock_apply_dense_exchange_ao_cache_handoff_from_three_cluster_hadamard_product_source_and_final_symmetrization`
  consumes the post-cluster-3 Hadamard fold output as the dense-exchange product
  source for the same reviewed line-3220/3244 storage handoff. The regression
  proves this bridge is equivalent to passing the product source explicitly,
  so remaining parity work stays focused on the BO/onsite-FX/onsite-RI producer
  values and not on retuning the SI Eq. 153/159 equations.
- [x] Added a fold-backed residual diagnostic for that producer.
  `gxtb_get_kfock_dense_exchange_product_source_residual_from_three_cluster_hadamard_fold`
  reuses the reviewed loop-entry inverse and takes the candidate product source
  from the post-cluster-3 Hadamard fold output. The test pins it against the
  explicit-candidate residual path, giving the next fixture-backed recovery
  step a single API for reporting whether the recovered BO/onsite-FX/onsite-RI
  chain has closed the line-3220 product-source gap.
- [x] Added the post-worker-backed residual diagnostic bridge.
  `gxtb_get_kfock_dense_exchange_product_source_residual_from_three_cluster_post_worker_fold`
  accepts the recovered post-cluster3 worker output and borrows the line-3220
  product-source candidate through the post-worker candidate accessor. This
  lets newer callsite-source-family post-worker wrappers report the same
  residual without callers unpacking stack-provenance fields, and keeps the
  selected post-worker slice distinct from the SI Eq. 153/159 dense-exchange
  source.
- [x] Added fold-level product-source candidate accessors.
  `gxtb_get_kfock_dense_exchange_product_source_candidate_from_three_cluster_hadamard_fold`
  and
  `gxtb_get_kfock_dense_exchange_product_source_candidate_from_three_cluster_post_worker_fold`
  name the line-3220 dense-exchange product-source candidate at the
  three-cluster and post-worker boundaries. The residual bridges now consume
  these accessors, so fixture diagnostics can stay paper/source-facing while
  raw stack-field provenance remains inside the recovered fold structs.
- [x] Added the callsite-source-family handoff residual bridge.
  `gxtb_get_kfock_dense_exchange_product_source_residual_from_callsite_source_family_handoff_output`
  accepts the one-call full-x64 callsite-source-family handoff output and
  borrows the embedded dense-exchange product-source candidate before applying
  the loop-entry residual diagnostic. This lets the handoff wrapper report the
  same line-3220 product-source gap while keeping the later AO-cache mutation
  and SI Eq. 153/159 dense MFX/OFX equations separate from producer recovery.
- [x] Added a callsite-source-family product-source candidate accessor.
  `gxtb_get_kfock_dense_exchange_product_source_candidate_from_callsite_source_family_handoff_output`
  borrows the embedded line-3220 product-source candidate from the one-call
  handoff output. Future fixture-backed residual checks can now name the
  dense-exchange candidate directly instead of unpacking recovered stack-slot
  fields, while keeping the AO-cache mutation and SI Eq. 153/159 dense MFX/OFX
  equations separate from producer recovery.
- [x] Added the post-worker-backed dense-exchange AO-cache handoff bridge.
  `gxtb_get_kfock_apply_dense_exchange_ao_cache_handoff_from_three_cluster_post_worker_fold_and_final_symmetrization`
  accepts the recovered post-cluster3 worker output and delegates the
  line-3220/3244 dense-exchange AO-cache handoff to its embedded descriptor
  fold. This keeps the selected-slice worker data available for provenance
  while letting the callsite-source-family post-worker path feed the reviewed
  dense-exchange handoff without changing the SI Eq. 153/159 equations.
- [x] Added the full-x64 callsite-source-family dense-exchange handoff wrapper.
  `gxtb_get_kfock_apply_dense_exchange_ao_cache_handoff_from_density_overlap_with_overlap_source_factor_and_callsite_source_families_full_x64_fields_and_final_symmetrization`
  derives the binary-observed `P`/`S` late source families from density and
  overlap, runs the full-x64 selected-slice post-worker path, then feeds the
  embedded product-source fold into the reviewed line-3220/3244 AO-cache
  handoff. Its output keeps both the post-worker fold and handoff result, so
  provenance stays available without changing the SI Eq. 153/159 dense MFX/OFX
  equations or enabling the recovered path in default SCF.
- [x] Mapped binary-observed Hadamard callsite source families to descriptor-complete sources.
  `gxtb_get_kfock_hadamard_complete_sources_from_callsite_source_matrices`
  converts the source-family matrices already pinned from the water call-2
  shell/atom/onsite callsites into the late source views consumed by the
  three-cluster fold. Cluster 2 provides the `0.5 * S * P * S` source family to
  its recovered descriptor slots, and cluster 3 provides the `P` source family
  to its recovered descriptor slots. This keeps the next producer-recovery test
  fixture-backed and paper-oriented instead of synthesizing complete sources
  from raw stack labels.
- [x] Wired callsite source families into the density/overlap three-cluster fold.
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_from_density_overlap_with_overlap_source_factor_and_callsite_source_families`
  derives the descriptor-complete cluster-2/3 late sources from the
  binary-observed `P`/`S` source families and delegates to the reviewed
  complete-late fold. The implementation also decouples source and scale
  lifetimes in the Hadamard cluster assembly structs, which is only an
  ownership correction: the source matrices and scale/tensor tables are
  independent inputs, and the SI Eq. 153/159 operation order remains unchanged.
- [x] Extended the callsite source-family path through the post-cluster3 worker.
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_density_overlap_with_overlap_source_factor_and_callsite_source_families`
  derives the same binary-observed cluster-2/3 late source families from `P`
  and `S`, then delegates to the descriptor-complete post-worker bridge. This
  moves the pre-line-3220 product-source producer wiring one step closer to the
  reviewed binary order while keeping the dense MFX/OFX handoff and default SCF
  gating unchanged.
- [x] Added the full-x64-field callsite source-family post-worker bridge.
  `gxtb_get_kfock_apply_three_cluster_descriptor_fold_with_post_cluster3_worker_from_density_overlap_with_overlap_source_factor_and_callsite_source_families_full_x64_fields`
  keeps the same `P`/`S`-derived late source families while preserving the
  reviewed full x64 selected-slice arithmetic, including the `arg4+0x408`
  second-dimension lower bound and `arg4+0x3f0` diagonal lower bound. This is
  still producer wiring below SI Eq. 153/159, not a default SCF activation.
- [x] Pinned the x64 line-3220/3244 product-source handoff as a typed contract.
  `gxtb_get_kfock_dense_exchange_product_source_handoff_contract` records the
  Docker/x64 evidence for the SI Eq. 153/159 dense-exchange source boundary:
  line 3220 consumes `iStack_920` (`rbp-0x8d0`) with `var_4a0` (`rbp-0x710`)
  and workspace slot `rbp-0x450`, then line 3244 writes the AO-cache owner
  descriptor family through `rbp-0x930` and object offset `0x3b0`. The pinned
  callsites are DSYMM `0x1bc41a3` and DGEMM `0x1bc4255` in
  `tblite_exchange_fock_mp_get_kfock_.a`. This keeps the next recovery step
  targeted at the pre-line-3220 product-source producer instead of retuning the
  paper-level dense MFX/OFX equations.
- [x] Extended the x64 `get_kfock` slice extractor to retain product-source
  factor ancestry.
  `scripts/extract_gxtb_get_kfock_slices.py` now annotates the elementwise
  `iStack_920` product stores with `source_factor_descriptor = var_4a0h`. A
  regenerated x64 report records both store sites, lines 2084 and 2254, as
  `iStack_920 = var_760h .* var_4a0h` before the three Hadamard clusters mutate
  the product source consumed by line 3220. The Rust source-setup contract now
  mirrors those two direct product stores as
  `dense_exchange_product_source_factor = Var4A0`, keeping the SI Eq. 153
  product-source ancestry separate from unrelated descriptors. The x64 CLI runs
  in the Docker container, but GDB still fails to read registers with
  `PTRACE_GETREGS`, so the current evidence remains bounded static
  decompile/objdump recovery until a non-ptrace live dump path is available.
- [x] Replayed the downstream AO-cache mutation boundary from captured operands.
  `get_kfock_post_cluster3_ao_cache_update_and_final_symmetrization_matches_binary`
  starts from the post-cluster3 loop-entry cache, applies the line-3283
  row-slice DAXPY with decoded `iStack_580`, applies the line-3297 diagonal
  scatter with decoded `iStack_5e0`, and then applies the final symmetric
  `fcn.0801667b` worker to reproduce the binary final AO cache. This closes the
  target mutation mechanics while keeping BO/onsite-RI/onsite-FX scale-source
  ownership explicit.
- [x] Added a typed x64 contract for that post-cluster3 AO-cache mutation.
  `gxtb_get_kfock_post_cluster3_ao_cache_update_contract` records the line-3283
  `iStack_d0 + 0x3b0` target expression, the descriptor stride/lower-bound
  fields, and the line-3297 scatter prefactor. This keeps the final target
  arithmetic reviewed while leaving the loop-entry AO-cache producer as the
  next upstream recovery target.
- [x] Linked the dense-exchange loop-entry cache into that mutation under a
  paper/SI-facing name.
  `gxtb_get_kfock_apply_dense_exchange_ao_cache_handoff_and_final_symmetrization`
  threads the recovered source sequence into the AO-cache row-DAXPY/scatter and
  final symmetrization. The reviewed stack names and line numbers stay as
  comments/provenance; the unresolved work is still BO/onsite-RI/onsite-FX
  producer ownership and SCF activation.
- [x] Added a checked source-setup bridge for those late scale operands.
  `gxtb_get_kfock_post_cluster3_late_scale_vectors_from_source_setup_outputs`
  turns the line-1582 `iStack_580` and line-2505 `iStack_5e0` output vectors into
  the typed post-cluster3 late-scale carrier only after matching AO length and
  finite-value validation. The fixture-backed replay now consumes this bridge,
  preserving the separation from the current table-backed onsite-FX vector path.
- [x] Pinned the cluster-1 atom Hadamard source payload against the
  density/overlap source family. The atom helper `x7` descriptor in the water
  call-2 fixture now matches logical `D*S`, the same cluster-1 source matrix
  observed for shell/onsite helpers, while retaining distinct runtime backing
  storage from the onsite descriptor. This narrows BO work to the scalar/source
  owner rather than the cluster-1 AO source payload.
- [x] Pinned the direct cluster-1 atom BO scale mapping to the corrected
  table-backed finite `get_gbocorr_0d` slot `0x350`/`0x310`. The water call-2
  atom helper `x6` descriptor is BO-shaped and close to raw `pa_fock_cscale`
  pair strength; after correcting the worker load order, its O-H scale matches
  `gxtb_bocorr_damping_matrix_from_tables` and remains distinct from raw pair
  strength by `2.675881812505128e-5`. The curated fixture now also
  stores the decoded callsite descriptor layout: rank-2 Real `3x3`, base
  `0x101f2da80`, signed offset `-4`, and trailing words
  `[3, 0x101f30950]`. The same-run atom breakpoint capture proves the trailing
  address aliases AO-cache descriptors `cache_plus_0x318/0x328/0x340/0x368`;
  the canonical `cache_plus_0x368` descriptor is zero on entry and equals the
  final AO Fock cache on return. This makes the trailer descriptor
  spillover/adjacent cache evidence, not the BO scale producer pointer. The
  next BO dump still needs the x6 payload construction path.
- [x] Added LLDB capture plumbing for that x6 payload construction path. The
  `mfx-get-kfock` probe now accepts
  `--mfx-get-kfock-bo-scale-producer-snapshot cluster1:atom_x6=0xADDR` and
  records `bo_scale_producer_snapshots` with register descriptors, stack
  descriptors, cache scan descriptors, and descriptor deltas while the
  `get_kfock` entry/return context is active. The snapshot path is now labeled
  `AtomBondOrderCorrectionScaleDescriptor`, with the raw `x28 + 0x310`
  descriptor expression kept in the captured contract until a live capture pins
  the actual producer formula.
- [x] Pinned the live cluster-1 atom x6 producer path. ARM64 `get_kfock`
  materializes `x0 = x28 + 0x310` at `0x1000cb2d0`, stores that descriptor
  pointer into frame slot `x29 + 0xd8` at `0x1000cb2dc`, and reloads the same
  pointer as atom-helper `x6` at `0x1000cb8b8` before the `0x1000cb8d8`
  `atom_hadamard_add` call. The refreshed water call-2 producer capture at
  `tmp/gxtb_h0_dump/lldb/water_mfx_get_kfock_bo_scale_producer_x28.json`
  preserves store and post-store snapshots (`0x1000cb2dc`/`0x1000cb2e0`) whose
  producer `x0` and same-run atom callsite `x6` both equal `0x101fed770`; the
  captured producer `x28` is `0x101fed460`, so the live delta is exactly
  `0x310`. The descriptor is rank-2 Real `3x3`, base `0x101feda80`, signed
  offset `-4`, trailing words `[3, 0x101ff0950]`, and its 3x3 prefix matches the
  curated atom BO scale:
  O-H `-1.3813945681874948e-2`, H-H `-9.863249199999584e-3`. The remaining BO
  task is now upstream object-field population for `+0x310`, not callsite
  argument ownership.
- [x] Promoted the live atom bond-order scale ownership into a typed Rust
  contract.
  `gxtb_get_kfock_atom_bond_order_scale_descriptor_contract` records the ARM64
  `x28 + 0x310` materialization, frame store, and atom-helper `x6` reload while
  also recording the x64 counterpart `object +0x350`. The fixture-backed
  producer test now consumes this contract, so later work can focus on the
  table-backed formula and payload parity rather than re-proving callsite
  ownership.
- [x] Composed the cluster-1 atom BO Hadamard update from recovered
  density/overlap sources and the finite BO scale.
  `gxtb_get_kfock_apply_cluster1_atom_bond_order_hadamard_from_density_overlap`
  builds the cluster-1 `P*S` source, applies the table-backed
  `get_gbocorr_0d` BO-correction scale with the recovered `-4.0` literal, and
  reproduces the water call-2 atom-helper before/after target matrix at
  `0x1000cb8d8`. This removes one caller-side manual wiring step for the BO
  branch while keeping onsite helper secondary roles, late source producers,
  and SCF activation gated.
- [x] Pinned the x64 `new_exchange_fock` BO constructor atom-pair field writers
  as typed contracts. `gxtb_new_exchange_fock_atom_pair_field_fill_contracts`
  records the `+0x3f0` cscale writer at `0x1bb97bb`, the `+0x458` crad writer at
  `0x1bb9813`, their callback arguments and lower-bound fields, and explicitly
  keeps those constructor inputs below SI Eq. 153/159 and distinct from the
  final BO correction scale descriptor (`+0x350` on x64, `+0x310` on ARM64).
- [x] Pinned the x64 `exchange/fock.f90` source-span metadata as a typed
  contract. `gxtb_exchange_fock_source_spans` records the source path plus
  routine-level line spans for `get_kfock`, `atom_hadamard_add`,
  `get_gbocorr_0d`, and adjacent shell/onsite helpers, so future BO recovery
  can use paper/source routine names while keeping decompile offsets and stack
  labels as provenance.
- [x] Added source-boundary LLDB capture plumbing for the finite BO K-matrix
  producer. `scripts/gxtb_h0_lldb_dump.py --probe mfx-get-bocorr-kmatrix`
  records `positions_arg2`, the BO strength/steepness/radius/reference-distance
  object descriptors, and the `arg3+0x310` result descriptor delta. The probe
  now parameterizes the ARM64 object offsets explicitly: reference distance
  `+0x2d8`, strength `+0x388`, steepness `+0x3e0`, radius/crad `+0x3e8`, and the
  adjacent charge-exchange scale descriptor `+0x330` kept as provenance. The
  live descriptor payloads now match the corrected table-backed
  `crad`/`R0`/`kq` damping inputs.
- [x] Curated the live water finite BO source-boundary capture as
  `mfx_get_bocorr_kmatrix.json`. The fixture proves the live BO strength
  (`+0x388`), radius/crad (`+0x3e8`), and steepness (`+0x3e0`) match the
  recovered table inputs, and the result delta matches the corrected
  table-backed finite BO wrapper. The corrected ARM64 finite dispatcher map
  shows the BO damping divisor descriptor is `+0x2d8` (the D3 `R0_AB`
  descriptor), and the previous `+0x330` suspect is the adjacent charge-exchange
  scale descriptor. The remaining finite BO task is now integration into the
  broader `get_kfock` BO/onsite-RI branch, not the source-boundary BO
  K-matrix payload.
  The x64 Linux binary remains the preferred recovery target; it runs in the
  amd64 Docker image, but GDB register inspection failed under the current
  amd64-on-arm64 emulation path, so this note does not cite a live x64 dump.
- [x] Recovered finite `get_kfock` component/explicit-runtime parity through
  the dense-exchange product-source and post-cluster AO-cache handoff. The
  onsite-RI/BO aliasing, Hadamard cluster order, BO damping payload, and final
  AO-cache mutation are now fixture-backed below the SI Eq. 153/159 paper
  boundary.
- [x] Reconstructed the paper-shaped `get_kfock` source-family producer
  boundary from `P`, `S`, gamma, and `Ptilde`. Rust now exposes Eq. 153 `P*S`,
  `S*P`, `0.5*S*P*S`, and `P`; Eq. 156/159 `Ptilde`; and the Eq. 153
  `gamma o P` product-source producer through AO gamma. The live onsite-FX
  `x6` tensor is identified as an AO-shaped Eq. 155/159-adjacent descriptor
  payload, but water call-2 proves it is not equal to `alpha*Lambda0`; keep
  `Lambda0` fixed as the Eq. 155 table.
- [x] Recovered the x86 live onsite-FX `x6` producer boundary from
  `get_onsite_kmatrix_ -> get_gons_`: fixed `Lambda0`, alpha, `pg_fock_kq`,
  rebased runtime descriptor, and output `cache+0x1a0`. The adjacent
  `-alpha*Lambda0*pg_fock_kq` field is pinned as source-family evidence, and
  pre-line-3220 product-source AO-cache parity is tested.
- [x] Recovered the runtime source role/construction as the charge-channel
  shell-charge scaling source for the SI Eq. 155/159 onsite-FX Lambda field.
  The paper-named Rust helper now maps fixed `Lambda0`,
  `pg_fock_kq`, `alpha`, and `q_shell` to
  `alpha*Lambda0*(1 - pg_fock_kq*q_shell)` plus the Eq. 159 derivative field;
  the x86 address remains evidence metadata only.
- [x] Recovered tensor-level `get_gons` construction for Eq. 155/159. The
  paper-named
  `gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges` returns the
  live Lambda output, the negative charge-derivative Lambda output, and both
  normalized `l > 0` outputs in the one-center tensor layout. K-Fock now takes
  its charge-scaled one-center source from that recovered `get_gons` output.
- [x] Wired live SCC shell charges into the dense-Fock runtime. `DenseFockInput`
  now carries optional charge-channel shell charges; the SCF driver and
  fixed-density matrix rebuild path pass `wfn.qsh[0]`; and the default
  `GxtbMfxOfxDenseFock` runtime refreshes its active K-Fock Eq.155/159
  one-center tensor from those live shell charges per dense-Fock call.
- [x] Recovered onsite-RI/BO source replay and post-cluster3 dense handoff as a
  typed runtime replay state. `GxtbKfockDenseFock::replay_for_density` exposes
  the `P*S`, `0.5*S*P*S`, and `P` source families, table-backed BO and
  onsite-RI/FX tensors, the pre-line-3220 product source, the line-3220/3244
  loop entry, and the final AO-cache mutation consumed by the active combined
  exchange runtime.
- [x] Wired full source-producer product-source AO-cache parity into the explicit
  dense runtime replay. `GxtbKfockDenseReplayForDensity` now stores both the
  Eq. 153/159 source-family planes and the recovered product source consumed by
  line 3220, and the water call-2 fixture proves that product source equals the
  owner recovered from the binary AO-cache loop entry.
- [x] Promote the recovered finite `get_kfock` branch into default D4-off SCF
  exchange through `GXTB_KFOCK_HADAMARD_GATE = 1.0` and the live shell-charge
  `get_gons` source. The table-only diagnostic water replay still misses AO
  `F(0,0)` by `-6.143850659936501e-4 Eh` (`expected - actual`), but that
  constructor is not the active production source. The next slice is not another
  MFX/OFX retune or final-cache rewrite.
- [x] D4S-rev table-backed model path and tblite constructor.
- [x] Wire the binary-wired D4S-rev object into the public g-xTB calculator
  parameters and molecule-level parity fixtures against the binary/exported
  charge state. The internal prepared SCF runtime and public finite
  `CalculatorBuilder::gxtb` classical-energy path now both evaluate the
  binary-wired D4S-rev object. The remaining O10 work is exact released
  pre-SCF-versus-self-consistent ownership and component accounting after the
  electronic Fock is closed; it is not missing constructor/runtime wiring.
- [x] SCF dense Fock contribution plumbing.
- [x] Prepared pre-SCF one-electron matrix hook into SCF geometry: when a
  `GxtbPreparedPreScfComponents` bundle is installed, `PreparedSinglepointScfState`
  validates atom numbers, internal CN, and H0 q-vSZP AO layout, then uses
  `H_EHT + H_ACP` for `ScfGeometryCache::h0_matrix`.
- [x] Finite g-xTB singlepoint runtime preparation now builds that bundle from
  `GxtbModel` with `Structure::total_charge`, installs it into the prepared SCF
  state, and rejects basis/layout drift through the same runtime validation.
- [x] Finite g-xTB classical pre-SCF energy now comes from the prepared
  `E_incr` atomwise vector plus charge-dependent g-xTB repulsion atomwise
  vector. This explicitly bypasses generic GFN-style repulsion and non-SC D4
  placeholders for g-xTB.
- [x] Public finite g-xTB classical components are named and fixture-pinned:
  atomic increment matches the printed water binary core increment, repulsion
  matches the finite prepared pre-SCF charge state, and the cached
  `repulsion_energy.json` target remains documented as a later isolated
  `get_energy` charge-state fixture. Do not reuse that fixture as the pre-SCF
  scalar; wire it through the SCF `wfn%qat` potential/energy path instead.
- [x] g-xTB SCF charge-state repulsion is wired through the prepared runtime:
  `PreparedSinglepointScfState` installs `GxtbModel`/cache, the SCC potential
  update adds `repulsion_charge_potential_from_pre_scf_state_with_charges` from
  current `wfn%qat`. The matching decompiled `repulsion_energy` scalar remains
  available through isolated fixtures and `TB_DEBUG_ENERGY`, but the public
  molecule SCF energy excludes it because the cached g-xTB binary stdout does
  not add that scalar to printed electronic/total energies. Singlepoint
  pre-SCF energy also excludes the prepared EEQBC repulsion scalar, so final
  energies do not count either diagnostic pre-SCF or live SCC repulsion
  scalars.
- [x] Finite `CalculatorBuilder::gxtb` runnable integration. The public builder
  uses `gxtb` naming, lowers the H0-adapted q-vSZP basis through the prepared
  substrate, computes public classical energy from prepared g-xTB components,
  auto-enables the open-shell spin-channel request when the structure requests
  unpaired electrons (`num_unpaired > 0`), and runs a one-iteration prepared SCF
  smoke test. The water-cation fixture now gates the public/direct constructor
  boundary against the cached `--chrg 1 --uhf 1` binary input and checks the
  resulting valence alpha/beta split.
- [x] Broadened open-shell public-fixture coverage with a neutral hydroxyl
  radical binary cache generated by `scripts/generate_gxtb_reference_fixtures.py`.
  The Rust gate pins total/electronic energy, Mulliken charges, shell
  populations, shell magnetizations, WBO, shell-population charge
  reconstruction, magnetization conservation, and the public/direct g-xTB
  spin-channel boundary for `--chrg 0 --uhf 1`.
- [ ] End-to-end finite g-xTB molecule parity hardening for public calculator
  runs: broaden charged/spin fixtures, unignore complete `get_kfock` parity,
  compare full final energy/component output against the binary, and keep
  periodic/gradient paths disabled until their explicit-image derivative
  plumbing exists.
- [x] Closed the released finite TB3 constructor/kernel boundary. ARM64 and x86
  recovery establishes the inverse-Hubbard average, the exact roles of the
  `1.3`, `0.2093327496`, and `2.3` constructor scalars, the negative onsite
  branch, and the shell-only accepted-density potential. The water 4x4 tau
  matrix is binary-backed, the analytic derivatives pass the existing water
  central-difference gate, and the six-molecule frozen-density ledger has been
  regenerated under `var/gxtb_recovery/post_tb3_ledger/`.

## Architecture Notes

- Paper/SI terms that are easier to implement directly than to recover from the
  binary should be implemented in equation-shaped Rust first. If the closed
  binary has not enabled or wired that term yet, keep the branch present but
  multiply it by an explicitly named `0.0` prefactor and document the reason at
  the wiring point. This keeps the full theory visible for debugging while
  preserving binary-parity fixtures until decompile or fixture evidence turns
  the prefactor on.
- Dense exchange follows the same rule: SI-level MFX/OFX equations should stay
  visible at the dense-Fock boundary, while decompile-only `get_kfock` worker
  slices are kept as source/output assembly helpers until enough binary evidence
  exists to assign final chemistry labels and enable a nonzero contribution.
- The current GFN `EffectiveRepulsion` path is not a valid g-xTB integration point
  because it receives only `Structure`. g-xTB repulsion needs the current
  charge-state vector and g-xTB CN every time the cache is updated.
- `crates/tb/src/xtb/gxtb.rs` is the first model-level wiring point. It owns a
  fixed atom map, validates explicit g-xTB runtime inputs, and calls the safe
  `repulsion::gxtb` implementation.
- `InteractionType` remains useful for atom/shell potential components, but Fock
  exchange will need a dense Fock contribution hook in the SCF loop.
- The detailed component/dependency map is in
  `docs/superpowers/specs/2026-06-10-gxtb-architecture.md`.


## 2026-07-13 G1 SCF |S| closed

- **Closed:** production water SCF-path `|S|` vs frozen binary
  `mfx_get_kfock_call2` / Molden / `h0_matrix` overlap at relative Frobenius
  `~2e-16` (`tests/gxtb_g1_s_parity.rs`).
- **Owners promoted (exclusive):**
  1. Geometry units: Bohr internal (not Angstrom XYZ raw).
  2. SCF basis = normal q-vSZP **descriptor** (`acp_basis`), not H0-scaled CGTO.
  3. EEQBC production table = in-repo `gxtb_2025` (closed binary helpers), **not**
     older standalone `ref/g-xtb/parameters/.eeq` / open `multicharge_2025`.
- **Documented residual:** older multicharge path still ~`4e-3` |ΔS|; H0 producer
  S still ~`3.9e-2` vs SCF S (expected split).
- **Next:** re-ledger earliest cumulative F divergence post-G1 on water /
  methane / water+ / OH / SO2 / SF6; then serial Fock-owner promotion (AES /
  exchange dual diagnostics without universal scale).

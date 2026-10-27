# Public GPU g-xTB Li terminal certificate investigation (2026-10-02)

## Status
Focused exact Li regression is green with unchanged gates. Native broad-gate and
isolated timing are complete with the remaining failures documented below;
public-plugin revalidation is pending. The first
compensated-update candidate was rejected and rolled back. The subsequent native-X
frame plus one paired physical polar correction is active for validation.
No tolerances, correction limits, physical geometry, installation, or commits changed.

## Input and public/native coverage
- Public input: qc.rs-evidence/battery-completion-20261002/fixtures.json,
  SHA256 928a67cf329139557c99e77708f8004ba1b49ba2cc0fe7c3bf6de8694d989a29.
- Regression reproduces all Li cell/position digits, including tiny rotation and
  displacement, then scales both by 0.9999. It creates a fresh calculator.
- Public defaults derive from ScfOptions::default(): energy 1e-6, density 2e-5.
- Existing physical-stress acceptance uses 1e-10/1e-8 and compares the central GPU
  derivative to CPU finite-difference energies. That is a valid derivative oracle,
  but does not cover fresh strained GPU energies at public defaults.

## Verified failure and certificate semantics
Pinned baseline binary:
target/public-li-certificate-20261002/tb-a2abde31481593a1
SHA256 a2abde31481593a199789ba42ee939c259f5bc216029126e479040b85e498f2a.

Exact Li regression failed in 0.789 s after 6 SCF macrocycles and 16 terminal
corrections. Initial stationarity was 3.4111086e-4; final was 3.644031e-5, above
the unchanged 1.8e-5 gate. Metric 6.171592e-7 and electron error 8.884706e-8 passed.
The original public plugin gave the same failure class with a different initial
rounding trajectory. Terminal flags [1,16,0,3] mean enabled, 16 corrections, no
more corrections, rejected. The second flag is not a bit mask.

The residual reaches about 3.5e-5 by correction 3, then oscillates, with excursions
at corrections 7 and 13. This does not support increasing the correction cap.

## Independent device-matrix proof
Test-only diagnostics read F, C, S, projected H, direction, and occupations.
The physical state is not changed by these reads.

- F and GPU H are exactly symmetric in the captured f32 values.
- Independent f64 C^T F C and S C H_ov reproduce the GPU stationarity to about 1e-12.
- Occupations are exactly [1,0,...,0].
- The unresolved mode couples the occupied orbital to the last virtual orbital.
  The gap is about 4.14285 Hartree, not a low-gap degeneracy.
- S condition number is 644.67958. The relevant coefficient columns have scales
  about 0.1885 and 4.7867.
- At correction 4, the requested direction is 1.2518135e-6. The virtual-column
  updates are below half an f32 ULP. Polar normalization then cancels the
  representable occupied-column motion. Actual C changes by only 1.49e-8.
- Reconstructing rotation, f32 storage, polar repair, and f32 storage in independent
  f64 arithmetic reproduces every captured corrected C to at most 4.24e-22.
- The history stores the requested rotation. At correction 4 its requested value
  is -6.25907e-7, but realized antisymmetric metric-frame motion is +7.78289e-10.

Symmetry, certificate reduction, incorrect matrix ownership, and low-gap
preconditioning were investigated and are not supported as explanations.

## Isolated red regression
terminal_subulp_rotation_preserves_realized_secant_displacement uses the actual
two-orbital S/C block and sixteen small rotations. The original GPU kernels give:
- requested accumulated rotation: -1.0014508006861433e-5
- realized rotation: +1.5565278504122614e-9
- metric defect: 6.26498302538003e-7

Immutable numerical-red binary SHA256:
5293d0e3be8a16ee725416f103906696316e3dd244ef2fef5f1abbdb1fd38e17.
Build: 25.588 s. Exact test: 0.449 s, one test selected.

## Rejected candidate
A two-low-plane compensated update transformed both high and low coefficients
through orbital and polar corrections. Density, Fock, and certificate all
continued using the same published high C. Two buffers were cleared on every
terminal entry; scalar/nonperiodic correction was unchanged.

Candidate cost: 8*n*n bytes, two buffer clears per terminal entry, no additional
compute dispatches. This is 512 bytes for n=8 and 32768 bytes for n=64.

Candidate binary SHA256:
f9d714cde81ad3b055fecc536db1a0ace310858b90599ce4e748a78567ea9210.
Build: 25.555 s.

The isolated regression passed: realized -9.894830916058176e-6, metric
1.844776513577808e-7. The exact Li case failed after two corrections:
stationarity 3.0233063e-5 and metric 1.781442e-6 > 1e-6.
Thus this candidate is not accepted and is not active in production.

## Precision limits and remaining work
A frozen-Fock f64 generalized eigensolve, rounded to high-only f32 C, gives
stationarity 7.84e-8 and metric 1.27e-7. This proves representability for that
frozen F only. It does not prove a self-consistent high-only solution or convergence
of the density-dependent method. All frozen-Fock update variants converge, so
those tests alone are not discriminating.

Graphite finite-difference stress errors increase as strain shrinks, consistent
with an energy-noise floor, but no cause or corrected accuracy is established.
Do not treat small-strain GPU finite differences or the frozen-Fock proof as
evidence of complete physical stress acceptance.

A cheaper fixed-reference frame B=C_entry with Q initially identity was tested
only in arithmetic, using the actual high-C metric defect for polar correction.
It recovers cumulative displacement but gives intermediate metric defects
1.89e-6 to 2.07e-6. It is rejected without production implementation.
Evidence: replay-fixed-frame.py and fixed-frame-replay.json. A separate
orthonormal-frame prototype used an f64-derived X, so its apparent pass is not
production-precision evidence. The next diagnostic captures the actual f32 X.

Next discriminating experiment: apply rotations in a balanced orthonormal frame,
materialize the same high-only C for all physical contractions, and test the
exact nonlinear Li case under the existing 16-correction and quality gates.
The first Q-only normalization trial reached physical stationarity 8.886e-6 but
failed the real high-C metric at 1.09657e-6. Its failing matrices identified
E[0,7] as the defect; all other metric components were <=2.084e-7.
A single physical polar correction was then added, applying the identical defect
to Q while rebuilding physical density/Fock from the corrected high C.

## Focused passing frame correction
Active candidate binary SHA256:
60399e073a7a8d4ab969e8de9513f2bec4bffdcf9d3dc9858c553ab34ef10068.

The exact public compressed Li test now passes after 6 macrocycles and 7 terminal
corrections; final stationarity is 2.8530903e-7. Test wall time was 0.190 s.
The isolated two-orbital regression and poisoned-Q generation-reset check pass
with realized motion -9.71816498e-6 and final metric 1.68853821e-7.

Eleven affected numerical/lifecycle controls passed: signed-mode reset, historical
scalar secant/Newton, occupation-block gauge, certificate ownership, metric oracle,
normal Li CPU/FD agreement, smooth-cutoff geometry replacement, and explicit TiO2
reuse/geometry/lattice/translation tests. Each selected one actual test, without
unavailable-device skips. The registry initially found 195 kernels versus its old
hard-coded 192; expected count and unique ownership were updated for exactly the
three new frame kernels. A nonsymmetric n=2/17/31 poisoned-output f64 oracle for
all three kernels is added and awaiting the final build/test.

The active method stores one n*n f32 Q buffer, regenerates Q=X^T S C on every
terminal entry (two startup matrix dispatches), and adds five dispatches per
periodic terminal correction (four matrix and one copy) for the paired physical
normalization. No scalar/nonperiodic correction path changes. Density, energy,
Fock, and certificate consume the same corrected high C.

Evidence: x-frame-first-tests.json (rejected Q-only variant),
x-frame-failed-matrices.json, x-frame-metric-analysis.json,
x-frame-physical-first-tests.json, x-frame-healthy-controls.json.
An initial reversed A/B timing record, healthy-reversed-ab.json, may overlap
another CPU diagnostic and is not isolated performance evidence. It will be
remeasured after host work is idle; no speedup or overhead claim is made.

## First candidate rollback verification
The rejected low-part candidate was restored to these hashes before the later X-frame work:
- scf/f32_native/mod.rs:
  a87328c1cc3f497f0f61a8237d4a8645ca2fa8734930db589f3d20fdfdcd060d
- scf/f32_native/webgpu/eigensolver.rs:
  e4e765a2b7530d5e6939ca8139100269c17290e9b692a43c0a908e65220e405a
- xtb/gxtb/backend/webgpu/gxtb_resident_scf.rs:
  23f7c8bfcb6fb25d6fd74dc25de44d4cf3d25d0624e79b395c07085f76841951

These matched the pre-low-candidate source states with the diagnostics/red
regressions at rollback; they are historical, not the current X-frame source hashes. Candidate shader was moved out of the production source tree into
the evidence directory. Candidate source snapshots and hashes are preserved.

## Evidence
All relative to ctb.rs/target/public-li-certificate-20261002/:
- fresh-compressed-red.json
- fresh-compressed-matrices.json
- matrices-analysis.json
- reconstruct-rotation.py
- rotation-reconstruction-proof.json
- high-only-attainability.json
- compare-frozen-updates.py
- frozen-fock-update-comparison.json
- replay-small-rotations.py
- small-rotation-replay.json
- rotation-red-numerical.json
- compensated-first-tests.json
- failed-compensated-candidate/manifest.json and scoped-worktree.patch

Builds used release, offline, response-vendor overlay, two build jobs, and a 30 s
cap; exact commands record when --locked was supplied. Focused device tests retained
an 8 s cap.

## Final native verification (23:52 UTC)
Final maintained binary SHA256:
fdd035633f954edf06ef6ab224a6e471b96822a569cbe15fe6945f0852bd1867.
Source hashes are in final-source-manifest.json.

- Build: 26.489 s (30 s cap).
- Resource-sensitive suite: 16.593 s (55 s cap), 237 passed, one failed,
  14 explicitly ignored.
- Complementary CPU suite: 1.467 s (30 s cap), 1154 passed, none failed,
  one explicitly ignored.
- The sole maintained failure is the pre-existing doubled LiC12 physical audit:
  CPU unconverged after 250 cycles; GPU response rejects SCF status 6.
- Registry now validates 195 unique entries and 155 sources. All three new
  kernels pass nonsymmetric f64 n=2/17/31 oracles and poisoned write coverage.
- Exact compressed public Li and the two-generation poisoned-Q reset pass.
- Production GPU correction source is frozen pending downstream public-plugin
  rebuild. There is no claim that the whole g-xTB project gate is green.

The opt-in fresh self-GPU finite-difference audit selected one real test but was
blocked by its independent tight CPU reference at scale 0.9999:
solve_linear: LU decomposition failed (energy 1e-10, density 1e-8).
The preceding fresh GPU energy succeeded. The audit did not finish its GPU
central-difference pair, so no self-GPU stress finite-difference acceptance is
claimed. Evidence: final-fresh-li-self-fd.json.

## Isolated healthy-workload cost observations
Other builds and physical jobs were held for the reversed A/B window.
All eight executions passed. These are two repetitions of end-to-end unchanged
regression workloads, not a GPU kernel microbenchmark; Li includes CPU reference
and finite-difference work. The small sample does not establish a speed claim.

- Li baseline 0.4163/0.4577 s; candidate 0.4505/0.4543 s.
  Mean difference +0.0154 s (+3.52%).
- TiO2 geometry lifecycle baseline 1.1025/1.0773 s; candidate 1.0857/1.0763 s.
  Mean difference -0.0089 s (-0.82%).
- Peak process RSS across repetitions: Li baseline 196.2–197.3 MB versus
  candidate 195.3–198.1 MB; TiO2 baseline 293.7–294.8 MB versus candidate
  293.3–297.0 MB. These process figures do not measure the 4*n*n-byte GPU
  frame buffer directly.
- Immutable baseline 8536ec3a1210bcdc83d5bc9849da8fd8393fe964aab30f3a037a111c65f93109;
  candidate 248df3bc7466848add9a846a2d143b5df34162e7000c301c17783803e697f9cb.
  The later maintained binary differs only by the remaining registry source-count
  assertion for this GPU work; exact manifests retain all build provenance.

Evidence: healthy-reversed-ab-isolated.json, final-maintained-gate.json,
final-maintained-gate-driver.json, final-maintained-binary.json,
final-source-manifest.json.


## Public acceptance reopened (2026-10-03)

Staged plugin unstrained Li fails after five cycles, flags [1,1,0,2], metric
1.0103666e-6 above the unchanged 1e-6 gate. Native compressed success does not
establish public acceptance; no installed plugin was replaced.

The native POSCAR fixture uses mctc conversion 1.8897261246204404, while Atomli
uses 1/0.52917721092. Separately loaded plugins can resolve atomli._core.Atoms
through foreign getters, adding another roundtrip. Actual getter y is
1.7366357731994488 versus fixture 1.736635773199449 Angstrom. Getter hex evidence:
ase.rs/target/gxtb-frame-plugin-20261002/public-li-getters.json.
This is a coverage mismatch, not proof of an incorrect binding.

Native POSCAR-center and single-conversion Atomli-center controls pass.
Single-conversion nine-geometry audit fails at +1.25e-5, metric1.0517324e-6.
Independent f64 C^TSC confirms E07/E70=1.051732413e-6, others<=5.05e-8.
An extra polar arithmetic pass halves E07 to5.25861723e-7, consistent with one
paired AO correction rounding away. No production remedy has been added;
exact foreign-getter center/panel tests are being built.
Evidence: fresh-center-red-selected.json, atomli-center-red.json,
atomli-nine-strains-red.json, atomli-nine-strains-matrices.json,
positive-strain-metric-arithmetic.json. The first fresh-center-red.json selected
zero tests because of a wrong module path and is not acceptance evidence.

After independent CPU DIIS repair, tight CPU Li FD error5.37e-6 passes3e-4 Ha,
but fresh GPU energy FD error2.91218e-3 fails at h1e-4. This separate precision
issue does not alone prove the analytic stress operator incorrect.
Evidence: tight-li-self-fd-after-quotient.json.

### Bounded second physical polar candidate

Exact foreign-getter native center also passes; the nine-geometry panel still
rejects +1.25e-5. This leaves a native/public producer difference unresolved.
Both builds use the same execution policy and identical Naga30 Metal backend
sources; do not label the discrepancy a binding bug. Evidence:
foreign-getter-red-matrices.json (binary080f2ccc05bace7a).

The candidate uses exactly two physical polar passes, each followed by the
identical Q transform. The second pass recomputes C^TSC from the actual high C,
then publishes its corrected high C before all density/Fock/energy/certificate
consumers. It adds six dispatches and no storage versus the one-pass candidate.
All acceptance tolerances and the sixteen correction limit are unchanged.
Prior files are retained in before-two-physical-polar/ with SHA manifest.

Build26.23s, binary464c25f6790108e7093cf998846dac6a80d57b1d57f3b272f6fbac89617e26b4.
Captured2x2 physical-metric oracle passes bitwise versus independently rounded
f64 update; sub-ULP/reset preserves97.36% motion, metric1.05e-7.
All nine native public geometries now certify (panel1.77s), as do the earlier
compressed control and twelve healthy controls including repeatedSCF,
geometry/lattice/translation replacement and analytic Li versus CPU FD.
Evidence: build-two-physical-polar.json, two-physical-polar-focused.json,
two-physical-polar-healthy.json. Actual public plugin acceptance and isolated
incremental cost remain pending at this checkpoint.

Energy precision follow-up must examine components/operators, not assume a
final scalar f32 cast: resident device_energy is hi+lo and total_energy is
classical_total[2]+classical_total[3], reconstructed in f64 on host.
The ignored energy-component panel is prepared for the next shared build.

### Final certificate validation and precision limits

The parent verified actual staged plugin 78dd2f5343db54a0: all nine public Li
geometries now compute successfully. Public Li self-FD discrepancies remain
0.310 / 1.031 / 0.762 / 6.480 GPa; graphite remains
0.0846 / 0.932 / 1.277 / 3.572 GPa. These are distinct from certificate acceptance.
Raw evidence: ase.rs/target/gxtb-validated-plugin-20261003/public-gpu-verification.json.

The final maintained gate builds in 26.34 s, runs resource tests in 17.02 s
(241 pass, one existing doubled-LiC12 SCF failure, 16 ignored), and CPU tests in
1.47 s (1159 pass, zero failures, one ignored). Slowest resource test is 7.496 s.
Overall gate is still false because of LiC12; all timing caps are preserved.
Final binary: ae48b2786f6dbdc14025aadef237b5a48e16360fc517b484d147dc6671ac250e.
Evidence: two-polar-maintained-gate.json, two-polar-final-binary.json,
two-polar-final-source-manifest.json.

Isolated reversed A/B of one versus two physical polar passes, with identical
CPU production in the two pinned binaries, passes all eight runs. Mean Li time
is 0.45352 versus 0.45228 s (difference -0.00123 s / -0.27%); TiO2 geometry
lifecycle is 1.09433 versus 1.08082 s (-0.01351 s / -1.23%). Two repetitions
cannot establish a speedup; they show no resolved end-to-end penalty here.
RSS ranges: Li 196.03-196.33 MB baseline, 196.31-196.43 MB candidate;
TiO2 293.78-302.61 MB baseline, 295.06-296.73 MB candidate.
Evidence: second-polar-reversed-ab-isolated.json, second-polar-ab-summary.json.

The fresh native component panel completed all 27 GPU-default, CPU-default and
CPU-tight samples. Pre-SCF energies agree within 1.07e-14 Ha. CPU-default and
CPU-tight energies agree exactly at all nine geometries. GPU electronic errors
range from -5.62e-7 to +9.33e-7 Ha; their endpoint differences divided by 2h
account for the observed FD discrepancy. Native GPU self-FD errors are
0.002912 / 0.010571 / 0.004266 / 0.063213 Ha per isotropic strain, while
CPU self-FD errors are about 1e-8 Ha. GPU analytic traces agree with CPU within
5.52e-6 Ha across the nine geometries. This localizes the unresolved issue to
electronic operator/state precision, rather than pre-SCF energy or final scalar
casting. It does not yet distinguish represented-state error from operator
arithmetic. A frozen-density full-f64-functional comparison is the next test.
Evidence: li-energy-components.json, li-energy-component-analysis.json.

### Full f64 functional at the captured GPU density

The ignored same-module diagnostic directly reuses prepare_gxtb_trace_state and
lic12_probe_spin_energy, retaining normal method hooks, revD4, repulsion and
exclusive dense exchange. It exports the accepted GPU density, coefficients,
occupations and overlap without changing them. The f64 functional calibrates to
the CPU converged electronic energy within 4.44e-16 Ha at all nine geometries.

Maximum reported-GPU minus f64-at-GPU-density error is 9.1985e-7 Ha; maximum
f64-at-GPU-density minus f64-at-CPU-density error is 4.4778e-8 Ha. The first
quantity includes upstream integral, population and operator arithmetic; it
must not be described as only a final reduction error. Finite-difference error
contributions, in Ha per isotropic strain, are:

| h | Operator/integral arithmetic | Represented state | Total GPU-minus-CPU FD |
|---|---:|---:|---:|
| 1e-4 | 0.00267637 | 0.000230435 | 0.00290680 |
| 5e-5 | 0.01033491 | 0.000230474 | 0.01056538 |
| 1.25e-5 | 0.00207118 | 0.002188886 | 0.00426006 |
| 6.25e-6 | 0.06393110 | -0.000723297 | 0.06320780 |

Operator arithmetic dominates the largest discrepancy, while the two sources
are comparable at h=1.25e-5. No normalization or chemical-potential correction
has been introduced. Tr(P S_cpu) differs from two by at most 1.918e-7;
Tr(P S_gpu) by at most 1.977e-7. The same high C has maximum metric defect
1.516e-7 with S_gpu, versus 1.371e-5 with S_cpu, exposing overlap representation
sensitivity. This does not invalidate the certificate on its actual operator.

Diagnostic-only build: webgpu,diagnostic-tests, release/offline/locked,
29.61 s with two jobs. Immutable binary
aacdb903884aaf5df8344f475ef4c47331a4d5553d06123370db470e67265e0c.
One selected ignored test passes, nine complete density comparisons, 2.63 s
process time. An unrelated cancellation-only diagnostic edit landed during
this build; the reused full-functional helper was byte-identical according to
its owner and production was unchanged. Do not claim a frozen whole diagnostic
source snapshot. Normal aggregate acceptance above is a separate build.
Evidence: build-frozen-density-diagnostic.json, li-frozen-density-functional.json,
li-frozen-density-analysis.json. Probe source:
crates/tb/src/scf/driver/public_li_precision_probe.rs.

### Returned-state convergence audit (read-only, 2026-10-03)

The resident GPU historical DIIS criterion is not a returned-state RMS
certificate. resident_fock_diis_main.wgsl:206-241 measures raw F(P_i) against
the previously mixed operator before it publishes the next mixed operator
and the spectral stage constructs P_(i+1). The macrocycle subsequently rebuilds
F(P_(i+1)) and its energy, but gxtb_resident_scf_control_main.wgsl:98-136
still reads the earlier error_rmsd and latches energy and density separately.
Consequently final control.diagnostics[1] remains that historical input RMS.
Both terminal readbacks expose it as density_rmsd
(gxtb_resident_scf.rs:2390,3037), and resident_driver.rs:828 exposes it as delta_p.
Terminal corrections update energy diagnostics but do not replace this RMS.
It must not be interpreted as proof that the returned density satisfies the
user-requested DIIS threshold, for example 1e-8.

A distinct physical certificate protects the precision-reconditioned path:
metric repair is enabled when periodic_aes is present, at every supported AO
dimension, or for finite systems with 528 < n <= 1088
(gxtb_resident_scf.rs:981-1017; eigensolver.rs:1756-1762).
The restricted resident constructor then allocates terminal refinement.
Finite systems with n <= 528 lack this terminal certificate. Any hypothetical
finite n > 1088 also fails this predicate, although this audit does not assert
that such dimensions are supported by the surrounding eigensolver. This audit
covers this restricted closed-shell resident route only, not other GPU routes.

On entry, diis.current_fock() already owns complete F(Preturned), including
exchange, copied by the post-density handoff. The certificate evaluates
occupied-virtual stationarity of this physical Fock and current C. Each
density-changing terminal correction regenerates P, all density-dependent
Fock owners and energy, then checks the same new physical state before
acceptance (gxtb_resident_scf.rs:1727-1891). Its fixed stationarity bound is
1.8e-5, with at most 16 periodic or four finite corrections. Corrected states
also require metric error <=1e-6 and electron error <=5e-5. The initial
zero-correction compact check is stationarity only; it does not independently
repeat those two quality reductions. Nonfinite and occupation-order checks
also gate terminal acceptance. These thresholds are not rescaled from the
requested historical DIIS RMS tolerance.

Explicit orbital materialization performs equal-occupation block
canonicalization against the same physical Fock. It leaves the published
density and warm basis unchanged and checks the resulting canonical AO
residual <=2e-5, metric <=2e-6 and electron error <=5e-5
(canonical.rs:59-145; spectral_canonical_check.wgsl:19-40).
Thus published energy and density remain from the same physical generation;
exported C is a checked gauge rotation, not a new self-consistent density step.

The authoritative last solved high-f32 mixed operator is the first n*n plane
of diis.previous_mixed_fock(), exposed by final_mixed_fock() at
gxtb_resident_scf.rs:1976. Its second plane retains DIIS compensation and was
not part of the high-only matrix diagonalized. Before terminal correction,
this provides a direct same-output F-minus-solved-M diagnostic. After orbital
correction, that M is historical: corrected C is produced by physical orbital
updates, so comparing it to the old M is not an equivalent convergence
contract. The current physical stationarity certificate is the applicable
guard. This read-only audit introduces no GPU production changes and makes
no claim that the fixed certificate establishes the tighter requested RMS.

### Bounded contract reproduction panel

The subsequent CPU-guard aggregate is a separate parent-owned producer:
target/gxtb-returned-guard-final-20261003/07084640570ba366/tb-tests,
SHA 07084640570ba3667e16a9c467380d1a6b1e2fea8aac1105d5768862cbe6bbea.
Parent reports 242 resource passes, one known LiC12 failure and 1166 CPU passes.
The earlier timing and gate evidence above retain their original producer labels.

A cfg(test)-only diagnostic was added in resident_driver.rs, using physical F
and last high-M arrays already read by the existing runtime parity diagnostic.
An ignored case-selector test uses finite caffeine (66 AO) and the exact
public Li geometry (8 AO), each with default and explicit 1e-10 energy/1e-8
Fock-RMS controls. Production logic is unchanged. This is an instrumented
numerical diagnostic, not an uninstrumented timing comparison.

Build: release/offline/locked, two jobs, 26.33 seconds, immutable binary
target/gpu-returned-contract-20261003/tb-f123d6514fba73a7,
SHA f123d6514fba73a76a9c49d983a10634f1d9b6edf34b03f6bb8faac60ca3549f.
Four separate selected test invocations completed in 2.06 seconds total;
each had an eight-second process limit. Evidence: build.json and cases.json
in target/gpu-returned-contract-20261003/.

| Case | Accepted/cycles | Historical RMS | Final physical F minus last high-M RMS |
|---|---|---:|---:|
| Caffeine default | yes / 14 | 5.9567624e-6 | 4.3973366e-6 |
| Caffeine tight | no / 250 | 5.9546416e-8 | 6.8632323e-8 |
| Li default | yes / 5, two corrections | 1.6324597e-5 | 6.6704946e-7 (historical M) |
| Li tight | yes / 37, zero corrections | 1.2377259e-11 | exactly zero in high-f32 |

No actual false acceptance was found in these four controls. Caffeine default
satisfies its effective 2e-5 requested Fock RMS, and tight caffeine correctly
rejects the unattained 1e-8 target. Tight Li's zero-correction final F and
solved high-M agree exactly, although its physical AO orbital residual is
1.0117159e-6. This demonstrates why the orbital and Fock metrics cannot be
interchanged. Default Li's physical stationarity certificate is 3.6491006e-6,
with canonical AO residual 4.292277e-6; after correction its old M is no longer
the generating operator. Stale diagnostics are demonstrated, but a molecular
false-acceptance claim would exceed this evidence.

The existing public contract calls the result FullyConverged and documents
ScfResult.delta_p as final-iteration density RMS. In this g-xTB route that field
actually carries historical Fock-DIIS RMS. Default density=1e-5 is method-mapped
to 2e-5; an explicit 1e-8 passes through unchanged. No GPU precision-capability
check qualifies that request. Accurate diagnostics should name historical
Fock RMS, current F-minus-generating-M RMS, and current physical orbital
stationarity separately, including generation and actual threshold.

A minimal candidate safeguard for the uncorrected finite route is a
nonmutating current F-minus-solved-high-M reduction on convergence candidates,
requiring the existing requested RMS threshold while preserving DIIS history.
For corrected periodic states, an old-M check is not a valid substitute:
a coherent new generating-operator validation would require an explicit
additional map/eigensolve and revalidation of the resulting density/Fock.
Simply using min(1.8e-5, requested_RMS) for the orbital certificate has no
mathematical justification. Likewise, terminal energy is updated after
correction but its historical energy latch is not requalified. Any stronger
accuracy claim must define and validate this final-state contract explicitly;
no threshold relaxation or production implementation is proposed as validated.

### Truthful optional diagnostics implementation

The reviewed implementation adds new diagnostic types and a pure accessor,
without changing existing publicly constructible result structs or numerical
solver behavior. Native GxtbCalculation::resident_scf_diagnostics reads the
retained control/certificate; Atomli get_gxtb_scf_diagnostics exposes versioned
scalar JSON through a default optional Calculator trait method. Its geometry
and cache checks do not call calculate. See gxtb-resident-scf-diagnostics.md
for the schema, norms, units and generation semantics.

A calculation-private validity flag is cleared on a new attempt, solve/readback
failure, reset, geometry replacement, mutable/exported/imported state, interaction
changes and other mutating operations. Successful read-only orbital publication
can enrich canonical evidence within the same solve generation. The returned
terminal record requires an executed certificate, not just allocated buffers.
Zero-correction metric/electron checks are None, and canonical residual remains
None until successful checked publication. Latest historical RMS comparison
is distinct from latched historical stopping flags.

Focused release/offline/locked WebGPU build completed in 25.94 seconds.
Pinned binary target/gpu-returned-contract-20261003/tb-c7dd81260e1833ae,
SHA c7dd81260e1833aea83174ef66efb1573ab041df5e019de82e4dc52afe9666f4.
All six focused tests pass: decoder absent/failure/nonfinite cases, scalar-only
lifecycle and independent-context ownership, and the four numerical cases above.
The lifecycle test observes exactly 112 payload bytes and zero compute
dispatches for the periodic accessor. Numerical energies and acceptance match
the prior instrumented producer. Evidence: metadata-build.json and
metadata-focused.json in target/gpu-returned-contract-20261003/.

Serialization derives are enabled only for tests or the optional serde feature;
ASE's existing xtb feature explicitly enables tblite/serde for its JSON boundary.
Ordinary CTB release library checks pass without enabling serde: default features
in 12.38 seconds, and --no-default-features in 6.22 seconds, both offline/locked.
Evidence: feature-checks.json. The actual ASE/PyO3 feature path, staged public
accessor verification and final maintained aggregate remain parent-coordinated
validation steps; their outcomes must be recorded separately from these tests.

### Final aggregate and public plugin verification (2026-10-03)

Independent exact-source review approved the metadata implementation, including
conditional serialization, private-context ownership, invalidation, pure Python
cache matching and absent-check semantics. The actual pinned PyO3 version uses
downcast_into rather than cast_into; the one-line compatibility correction was
independently reviewed. ASE Cargo.lock gained only serde in the existing tb
dependency list, with no package upgrades or downloads.

The final maintained aggregate lists 1429 tests: 244 resource/GPU passes,
one unchanged doubled-LiC12 SCF failure and 17 ignored; 1166 CPU passes,
zero CPU failures and one ignored. Resource runtime is 17.2989 seconds,
CPU runtime 1.4219 seconds, and slowest resource test 7.413 seconds.
The aggregate build was cached (0.076 seconds); the fresh matching producer
build was 25.94 seconds, as recorded above. All established time bounds hold.
The overall gate remains false solely because of the known LiC12 failure.
Final binary:
target/gxtb-diagnostics-final-20261003/c7dd81260e1833ae/tb-tests,
SHA c7dd81260e1833aea83174ef66efb1573ab041df5e019de82e4dc52afe9666f4.
Gate: target/gxtb-diagnostics-final-regression-20261003.json,
SHA e6075b64e9218f528657a23eefd846ec3d8c4c905425406162bc377f489e5f3d.
The adjacent parent-owned manifest/source snapshot records stable sources.

The final isolated Atomli plugin was built and tested, not installed:
 /Users/boyu/code/ase.rs/target/gxtb-diagnostics-plugin-20261003/a0af7fc48f6e747e/atomli_tb.abi3.so
SHA a0af7fc48f6e747e2586575ecb766fc89dff29ed29c3ea550a099e9af309d213.
The final locked fast-profile incremental build completed in 3.49 seconds.
The prior compile attempt exposed and led to the pinned-PyO3 fix; both receipts
are retained. This verifies the actual ASE xtb/serde and Python extension path
in addition to the ordinary no-serde CTB checks.

All 49 public diagnostic assertions pass across CPU, finite caffeine GPU and
periodic Li GPU. Before-solve/CPU/mismatched-geometry views return None; repeated
queries preserve generation and numerical results. Public CPU and GPU numerical
panel records are exactly identical to their prior checkpoints, including all
nine accepted public Li geometries. Zero-correction metric/electron None behavior
is separately proven by the native tight-Li test, because the public constructor
does not expose those tight controls.

Public receipts are under ase.rs/target/gxtb-diagnostics-plugin-20261003/:
manifest.json, build-final.json, lock-serde.patch, diagnostics-cpu.json,
diagnostics-li.json, diagnostics-caffeine.json, public-cpu-verification.json,
public-gpu-verification.json and validation-summary.json. The validation summary
SHA is 7980c32113158c8eda669e0cf8199325d07d87d610b9d1c4c01938de281ed717.

This checkpoint fixes the public Li certificate failure and exposes truthful
convergence evidence. It does not resolve the doubled-LiC12 SCF failure or
the measured GPU energy finite-difference precision boundary. No GPU
false-acceptance claim is supported by the bounded four-case investigation.
Production sources are frozen; no install, commit, push or cleanup was performed.

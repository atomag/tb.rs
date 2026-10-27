# g-xTB endmember qualification, 2026-10-03

## Decision

The bounded CPU-f64 endmember experiment does **not** admit a battery voltage,
phonon spectrum, ZPE, or vibrational free energy. It does not establish the
LiC12 staging plateau, and it is not evidence about r2SCAN accuracy.

The small Gamma-cell model can yield internally consistent energies and
derivatives while failing electronic-sampling and phase-identity gates:

- Li2 reaches an own-model stationary point and passes the tested derivative
  controls. Every single-axis doubling substantially changes its electronic
  energy, creates nonzero forces, and invalidates transferring that minimum.
- The C4 relaxation converges only after a separately bounded continuation.
  Its endpoint is not retained graphite: the three-neighbor 1.418 Å carbon
  network has disappeared. Its derivatives pass, but it fails phase identity
  and has enormous in-plane Gamma-supercell sensitivity.
- Proper even-formula LiC6 cells (14 atoms, Li2C12, 50 valence electrons) fail
  cold SCF at the original fixture geometry, with either in-plane or c-axis
  doubling. A separate expanded, historical own-model path geometry produces
  a reproducible restricted root, but does not reach geometry stationarity.

These are boundaries of the tested Gamma-cell branches and settings, not a
proof that every periodic g-xTB formulation or electronic state is unstable.
No new production implementation defect was demonstrated by this panel.
A trustworthy next endmember attempt must establish electronic-sampling
convergence while retaining the intended phases, then re-relax and validate
responses under the final numerical policy. Reusing these small-cell phonons
or subtracting their energies would bypass those gates.

## Matched declared controls

- Native CPU f64; no GPU fallback or f32 energy-FD interpretation
- SCF energy threshold 1e-11 Ha; density/Fock stopping setting 1e-9
- Maximum 250 SCF cycles per operation
- Method-default electronic temperature 0 K, restricted neutral cells
- Integral cutoff 1e-10; no occupation rounding
- Explicit smooth revD4: CN 30, pair 50, ATM 25 Bohr, widths [5,5] Bohr
- Each optimizer call: at most 100 geometry cycles
- Geometry thresholds: force RMS 5e-6 and max 1e-5 Ha/Bohr; scaled cell
  RMS 5e-6 and max 1e-5
- Fresh post-relaxation cold state and independent restart; energy,
  force, strain, occupations, charges, spin, temperature and electron
  identities checked at their declared limits
- Independent current-frame strain-per-atom RMS/max stationarity check on
  the returned cold and restarted state, in addition to optimizer metrics

The raw alpha/beta occupation sum and actual electron counts are checked
against Li=1/C=4 valence electrons without modifying any occupation.
The even-formula preparation repeats the structure **before** SCF.

The public optimizer result does not expose its terminal electronic state,
and the calculator intentionally resets its cached state after optimize.
Therefore optimizer-to-cold comparison covers energy, force and strain;
optimizer occupation identity is explicitly unverified. The independently
computed final cold/restart pair receives the full state-identity gate.

## Li2 result and sampling boundary

Starting from the two-atom conventional bcc fixture, relaxation reaches
stationarity in 12 cycles/13 evaluations. The fresh energy is
-15.148947732444695 Ha and the cold-versus-optimizer energy difference is zero.
The cell length is approximately 8.104251 Bohr (4.288 Å).

Final fresh force maximum is 4.57e-17 Ha/Bohr. Current-frame
strain-per-atom max/RMS is 6.97e-7/4.03e-7 Ha.

All 48 atomic/strain points complete:
- Atomic central-FD steps 0.001 and 0.0005 Bohr: maximum error
  8.8820653e-13 Ha/Bohr
- Six symmetric strain directions, steps 1.25e-5 and 6.25e-6:
  maximum raw derivative error 3.5768935e-9 Ha

At this same geometry, cold Gamma calculations in each doubled cell converge,
but the energy per original Li2 cell changes by +0.0775434613 Ha, approximately
+2.110 eV. The maximum force becomes 6.3060472e-4 Ha/Bohr. This exceeds
the geometry gate and is vastly larger than a battery voltage precision budget.
No repeated-cell stationarity or sampling convergence is claimed.

## C4 result and phase identity

The first bounded 100-cycle call does not reach geometry thresholds.
A cold-start continuation from its endpoint reaches them after 64 further
cycles/71 evaluations. This continuation is explicit; the original call was
not relabeled as successful and its 100-cycle limit was not raised.

The fresh final force max/RMS is 5.22820e-6/2.59551e-6 Ha/Bohr, and
current-frame strain-per-atom max/RMS is 1.25822e-6/5.39075e-7 Ha.

All 72 atomic/strain points complete:
- Maximum atomic derivative error 2.7031116e-9 Ha/Bohr
- Maximum strain derivative error 1.4037035e-7 Ha

These are numerical controls on a **distorted C4 candidate**. They are not a
graphite free-energy admission. The starting fixture has three 1.41805665 Å
C neighbors per C atom. The final candidate has first neighbors near
1.93496744 Å and next near 2.486 Å; no C neighbors lie below 1.8 Å.
Its cell volume changes from 35.0882 to 74.1818 Å³ with strong shear.
The final connectivity check enumerates every periodic image within 4 Å
using inverse-lattice norm bounds, so it remains valid for the sheared cell.

Doubling each cell axis changes energy per original C4 cell by:
- axis 0: +18.4944981 eV; force max 1.91969e-5 Ha/Bohr
- axis 1: +21.8272476 eV; force max 1.57076e-2 Ha/Bohr
- axis 2: +0.0522263 eV; force max 3.40325e-6 Ha/Bohr

No phase, sampling, or phonon admission follows from the converged optimizer
or small derivative errors.

## Even-formula LiC6

The original fixture, repeated twice in-plane or along c, is a neutral
Li2C12 cell with 14 atoms and 50 valence electrons. Both cold restricted
attempts fail at 250 SCF cycles. No derivative/phonon stencil is launched.

A distinct starting geometry is constructed by repeating the saved historical
own-model LiC6 path geometry. Only geometry is reused; historical scalar
energies and state identities are not transferred.

This expanded candidate cold-converges in 23 cycles. Its restart has zero
energy change, unchanged occupations, charge difference 3.60e-10 and strain
difference 2.64e-10 Ha. However, the candidate already lacks the original
graphitic network: nearest C distances are about 2.10–2.38 Å.

Its bounded optimizer returns without convergence after 52 cycles/evaluations:
- force max/RMS: 0.011779695/0.004026134 Ha/Bohr
- scaled cell max/RMS: 0.009258785/0.004834773 Ha

The final guarded producer independently reproduces this outcome. No further
continuation, derivative stencil or phonon calculation is admitted.

## Independent cutoff sensitivity

The larger-radius controls recompute fresh states at the saved geometries.
They are fixed-geometry sensitivity measurements, not reoptimized minima or
thermal convergence bounds. CN remains 30 Bohr.

| Fixed-geometry change | Li2 meV/cell | Distorted C4 meV/cell |
|---|---:|---:|
| pair/ATM 50/25 -> 120/70, widths [5,5] | +14.855219 | +0.674158 |
| pair 120 -> 140, ATM fixed 70 | -0.089447 | -0.015578 |
| ATM 70 -> 80, pair fixed 120 | +0.164019 | +0.011932 |
| widths [5,5] -> [10,10], radii 120/70 | -0.085708 | -0.004735 |

The 50/25 -> 120/70 change also changes Li strain derivative by
1.21506e-3 Ha and C4 by 8.32850e-5 Ha. Thus the old geometries cannot be
silently treated as stationary under the longer-range policy. The independent
pair and ATM increments avoid interpreting cancellation as convergence.
LiC6 has no range-converged equilibrium admission.

## Scope and verification

New opt-in runner:
`crates/tb/tests/gxtb_endmember_qualification.rs`

It records raw observations, actual state identity, exact geometry/input
hashes, compiled runner and executable hashes, and failed stages. It refuses
existing output paths, invalid/odd LiC6 repetition, saved identity mismatch,
nonfinite/mismatched electronic states, unconverged SCF, and failed geometry
or branch gates.

Sampling is explicitly measurement-only. Displaced/strained samples use
independent clones of the converged center state; fresh displaced-geometry
branch identity is explicitly **not** established. No acoustic sum rule,
negative-mode clipping, thermal model or voltage formula is used.

The runner was independently reviewed and two focused guard/repetition tests
pass. Owned rustfmt check and repository patch-whitespace check pass.
Only the added experiment runner changed among the Rust/WGSL/Cargo source
snapshot paths during this work. Production sources, installed plugin,
maintained native test binary, and prior evidence remain untouched.
No install, dependency change, commit, push, cleanup, or GPU job occurred.

Intermediate runner mistakes are retained as failed diagnostic receipts:
the first reviewed harness tried to retrieve the optimizer's intentionally
reset state and rejected integer-zero versus floating-zero saved charge
metadata. Both harness errors were corrected; they are not production SCF
failures and their outputs are not scientific admissions.

## Exact evidence and reproduction

Evidence directory:
`benchmarks/gxtb-endmembers-20261003/`

Final fail-closed runner:
`bin/dacf2b9a42a05add/gxtb_endmember_qualification`
SHA256:
`dacf2b9a42a05add13cc1829954fe36001e211ae1eb63f8967bf0af91f4d0914`

Compiled runner source SHA256:
`60a837135eff2fa7510425f3d4ff971dbc1a660a87f870ee6a18175750692d91`

Derivative/sampling producer:
`bin/ad6e2262138b2be4/gxtb_endmember_qualification`
SHA256:
`ad6e2262138b2be424d60b6f1b0cf8e767b383d2ad67c3b5c02eccd78af244c4`
The only subsequent source change adds a fail-closed check on the optimizer
result; final guarded Li and failed-LiC6 relaxation replays agree.

Build uses locked/offline vendor overlay, one job, release profile and
`--test gxtb_endmember_qualification --features periodic-tests`.
All four thread-count environment variables are one. Builds are capped at
30 seconds, focused tests at 8 seconds, individual scientific processes at
30–180 seconds with process-group termination. All recorded jobs exited
without a timeout; maximum range-control process took 17.94 seconds.
These opt-in scientific probes are separate from the maintained 8-second
per-test native gate.

Key receipts:
- Build and source identity: `build.json`, `build-final.json`, `build-guarded.json`
- Latest guard/repetition tests: `guarded-tests.json`
- Li: `liBcc-relax-guarded.json`, `liBcc-derivatives-final.json`,
  `liBcc-sampling-final.json`
- C4: `graphite-relax.json`, `graphite-continuation-final.json`,
  `graphite-derivatives-final.json`, `graphite-sampling-final.json`
- LiC6: `lic6-center.json`, `lic6-cdouble-center.json`,
  `lic6-even-saved-center-final.json`, `lic6-even-saved-relax-guarded.json`
- Phase identity: `geometry-topology-certified-range.json`
- Cutoffs: `range-summary.json` and the eight `*-range-*.json` point records
- Process receipts: `center-processes.json`, `relax-processes.json`,
  `final-processes.json`, `continuation-processes.json`, `guarded-processes.json`

The separate prior repair/validation status remains in
[g-xTB final public validation](gxtb-final-public-validation-2026-10-02.md).
This experiment neither erases its known LiC12 failure nor upgrades its
physical acceptance status.

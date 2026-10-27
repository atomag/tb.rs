# Doubled LiC12 zero-temperature SCF diagnosis (2026-10-02)

## Result

The corrected physical AES implementation remains enabled. The public 26-atom
LiC12_2x1x1 stress case still has no accepted CPU oracle at the requested
T = 0, energy change < 1e-10 Ha, density/Fock residual < 1e-8, maximum 250
iterations. Subsequent opt-in orbital-driver ownership defects were fixed (see
23:27 follow-up below), but no accepted Aufbau-consistent root is established.
This is not a validated converged electronic root, and its energies
must not be used for a stress finite difference.

A separate confirmed orbital-diagnostics defect was fixed in
`crates/tb/src/scf/info.rs`: casting electron counts just below an integer
selected the previous HOMO. Zero-temperature diagnostics now use actual
occupation support, with the density assembly cutoff. Finite-temperature
diagnostics explicitly use a reference-Aufbau frontier rather than the last
thermal tail. The reported difference is an orbital spacing, not a fundamental
or ensemble band gap. Five added tests plus the ten existing tests pass.
The complete 250-cycle baseline energy/residual trajectory is exactly unchanged
after this diagnostics-only fix.

## Final diagnostic and provenance

Owned probe: `crates/tb/tests/gxtb_lic12_scf_probe.rs`.
It is ignored/opt-in and reports nonconvergence rather than treating a successful
test-process exit as numerical acceptance.

Final immutable probe:
`benchmarks/gxtb-stress-consistency-20261002/lic12-scf/probe-c004bca200d9cd5b`

SHA-256:
`c004bca200d9cd5bf6ea9eb862272b903ce1ddb33afb832ce3839ab973e330d4`

Final verified records:
- `benchmarks/gxtb-stress-consistency-20261002/lic12-scf/verified-baseline.json`
- `benchmarks/gxtb-stress-consistency-20261002/lic12-scf/verified-kdiis.json`

Earlier records retain useful raw SCF trajectories, but their experimental
`physical_fock` fields are superseded by these verified records. The first
prototype used the electronic-only ledger, which omits classical potential
hooks; the next prototype truncated a near-integer occupation count in its
independent eigensolve. Neither affected the SCF itself. Final records use the
complete normal-runtime fixed-density Fock and 49-orbital occupied support.

All commands used OSKU, one CPU build job, single-thread runtime controls,
bounded builds, and 8-second per probe caps. No temperature or requested
acceptance tolerance was changed. No commit, push, installation, or cleanup.

## Evidence

Final AES summation support precision is 1e-12.

| Run | Cycles | Total energy, Ha (unconverged) | Terminal abs(delta E), Ha | Terminal residual |
| --- | ---: | ---: | ---: | ---: |
| Default restricted | 250 | -885.8404011864926 | 7.19035285e-3 | 1.06324416e-3 |
| Restart of default | 250 | -885.8405374544069 | 7.95499251e-3 | 2.04199177e-3 |
| Full matrix, no translation blocks | 250 | -885.8332135291103 | 1.01742619e-3 | 1.92599625e-3 |
| Explicit KDIIS | 250 | -885.8428305041668 | 2.01825886e-3 | 1.32845934e-3 |
| Alternating magnetic seed, amplitude 0.2 | 250 | -885.8618441165172 | 1.28164523e-7 | 1.94574807e-5 |

The final default residual never falls below 8.820682997e-4 after the first
artificial zero-residual row. It oscillates rather than merely reaching the
iteration budget near the requested tolerance.

104 AOs, overlap eigenvalues 0.2151309198543 through 4.645429426459,
condition number 21.5934995751. This rules out a nearly singular AO overlap as
the observed cause.

The default run has a single restricted logical channel and alpha/beta electron
counts 48.99999999935108 each. There are 49 occupied orbitals. Magnetic seeds
enable two logical channels with the same nominal 49/49 electron populations;
their lower unconverged energies are not evidence of an accepted lower root.

For the final default state, an independent full generalized eigensolve of the
complete unshifted physical Fock gives:
- max abs(F P S - S P F) = 1.39119628245e-2
- metric-Aufbau projector change Frobenius norm = 2.86103771605
- physical HOMO-LUMO spacing = 2.297581727e-3 Ha
- DIIS solve-output spacing = 1.384959743e-4 Ha

These two spacings describe different operators at an unconverged state. The
bare-Fock stationarity and projector checks prevent mistaking a small proxy
gradient for an accepted SCF solution. Explicit KDIIS reports a cycle gradient
of 1.17e-12, but its complete physical commutator is 1.13e-2 and projector change
2.857. Energy/density acceptance correctly rejects it.

The pre-final-domain coefficient trace had maximum sum(abs(DIIS coefficients))
18.378, not an exploding high-gain history. None exceeded 64. This does not prove
the Gram system is well-conditioned, but a coefficient-cap-only change has no
evidence of curing this failure.

Default/SAD/EEQ, Zero, CEH, exact full-matrix/translation-disabled routes, KDIIS,
and six explicit bounded magnetic-pattern/amplitude starts were tested.
No strictly converged root was found. This does not prove that no T=0 root exists.

Generic `ScfOptions.mixer_damping=0.1` and `MixerSettings::Linear{alpha:0.1}`
produce exactly the same 250-cycle trace as default g-xTB. The g-xTB path owns
a separate seven-vector full-Fock DIIS policy and skips generic state mixing.
These controls are not a usable g-xTB robustness intervention.

The GPU owner separately observed the same doubled-cell failure:
`converged=0 scf=6`, rather than a completed derivative response. CPU baseline
energy matches exactly. Independent CPU/GPU numerical acceptance is still open.

## Bounded next algorithm investigation

Do not roll back the physical AES correction and do not promote a numerical
workaround into the default policy.

1. Build a separate opt-in native driver probe using the established
   `prepare_gxtb_trace_state` / `run_prepared_coulomb_scf` route. First prove
   its unshifted trajectory matches the public calculation with all classical
   hooks retained; the example tests that disable D4 are not suitable here.
2. Own the actual `GxtbScfPolicy` full-Fock DIIS / `ScfSettings.level_shift`
   path, not the unused generic mixer controls. The current native shift
   implementation is already tested to act after Fock DIIS and before the
   generalized eigensolve, with no shift on the first macrocycle.
3. Test a small explicit list of shift-continuation trials at unchanged T=0,
   retaining each result and the exact schedule. Reserve part of the same
   250-cycle per-attempt budget for an unshifted terminal solve. Never accept
   the shifted solve as the physical result.
4. Require simultaneous terminal energy/residual thresholds, the complete bare
   physical Fock commutator and Aufbau-projector consistency, and an unshifted
   independent restart. A tiny orbital-rotation gradient alone is insufficient.
5. If a trial works, verify cold/restart and the strained +/-h cells on the same
   physical branch; then gradients/stress finite differences. Preserve all
   branch energies and avoid claiming a global ground state from multistart.
6. Only after such evidence consider a named explicit bounded robustness
   policy. Default released-binary trajectory parity, invalid/nonfinite policy
   settings, reset/restart, and relevant existing CPU/GPU gates remain required.

At this checkpoint there is no confirmed production SCF robustness fix.
The diagnostics bug is fixed and independently regression-tested; the SCF
blocker remains explicit.

## Functional consistency and bounded ODA follow-up (22:36 UTC)

The ignored native probe now also checks the physical fixed-density functional
against the complete unshifted Fock. Every perturbed density reconstructs shell
charges and atomic multipoles; D4, charge-dependent repulsion, dense exchange,
and the normal method hooks remain enabled.

The direction connects the eighth native density to the next one-cycle restart
density (AO Frobenius norm 3.4576949378669). At interpolation positions
0, 0.5, and 1 and central-difference steps 1e-3, 3e-4, and 1e-4, the largest
difference between dE/dt and Tr(F dP/dt) is 4.0909257926e-10 Ha.
Reconstructed endpoint SCF energies differ by 0 and 7.1054273576e-15 Ha.
This is a non-vacuous consistency gate along a failing SCF direction, not a
proof covering every density or physical component independently.
The diagnostic passed in 7.07 s under the unchanged 8 s cap.

Evidence: `lic12-scf/energy-fock-fd.json`, `energy-fock-fd.log`, and immutable
binary `functional-216fa195f801ad0b` (full SHA-256
`216fa195f801ad0bcef6d303012917520cbebdb5d6275ad1938e45134b473d2d`),
all beneath the benchmark directory above.

A separate, explicitly opt-in ODA continuation used one cold native cycle,
99 monotone damped-density updates, and 150 unshifted native terminal cycles.
The ODA evaluator's complete Fock matches the independent full ledger to
9.1593399532e-16. Each ODA update made one Fock/energy evaluation, one endpoint
energy evaluation, and one accepted trial-energy evaluation: 99 Fock and
297 energy evaluations in the ODA portion, in addition to the 151 native cycles
and independent initial-Fock/terminal-stationarity checks. No backtracking
retries were needed; these extra energy evaluations are not counted as free
SCF work. Runtime was 1.7605 s internally (2.1361 s process wall time).

The ODA energies decreased every step, but its final density was not accepted:
step 99 had an AO Aufbau-projector displacement of 2.2381 and damping 0.005083.
The subsequent unshifted solve still exhausted 150 cycles, with
abs(delta E) = 6.2355402801e-3 Ha, residual = 1.3941202846e-3,
physical commutator max = 9.5499238128e-3,
metric Aufbau-projector displacement = 2.8516607967, and
2.0329923248 electrons outside the instantaneous Aufbau support.
There was no accepted terminal result, so independent restart and stress
finite differences were not attempted.

Evidence: `lic12-scf/oda-continuation.json`, `oda-continuation.log`, and immutable
binary `oda-7cd93eb92a731356` (full SHA-256
`7cd93eb92a7313564650b01481ed962e89044a37bee9504ceb79dccf57a8869a`).
The probe source is `crates/tb/src/scf/driver/lic12_robustness_probe.rs`.
All production formulas, default SCF policy, temperature, acceptance tolerances,
and the 250-cycle per-attempt budget are unchanged. These results narrow the
failure to a robust stationary-root/occupation problem; they do not establish
a global minimum, absence of a root, or a production solver cure.


## Confirmed orbital-driver repairs and final checkpoint (23:27 UTC)

Four independently localized bookkeeping/wiring defects in explicit KDIIS/TRAH
paths were repaired without enabling these policies by default:

1. Restricted logical occupations are alpha + beta, whereas the wavefunction
   stores two raw arrays. The old restoration copied the logical sum into alpha
   and left beta unchanged. A zero-step regression demonstrated raw [1,0.5]
   becoming [2,0.75]. The driver now snapshots/restores raw arrays separately
   from logical orbital-layout occupations, validating every channel before
   mutation. Unequal alpha/beta and unrestricted cases are covered.
2. A cold g-xTB EEQBC charge seed has zero AO density and placeholder orbitals.
   An orbital rotation cannot replace its first diagonalization. An initial-only
   representation check now requires P=C f C^T and C^T S C=I before bypassing
   the eigensolve. Coherent saved restarts remain direct; partial/charge-only
   seeds bootstrap a complete orbital frame. The 1e-8 representation check does
   not relax any SCF acceptance threshold.
3. Active TRAH suppresses extrapolation, but g-xTB still requires its full-Fock
   convergence residual. The mixer now has an observation-only operation using
   the identical packed full-matrix RMS formula. It records accepted source
   Focks before trial rotations, never extrapolates or fills DIIS history.
   Rejected steps have infinite residual. Reset and return-to-unshifted
   baselines are tested.
4. Occupied-only range-I left 55 of 104 virtual columns identically zero.
   A physical Fock could therefore have a large AO commutator but a zero
   projected orbital gradient. Exact same-density main-driver/full-ledger
   comparison matched to 3.33e-16, excluding a stale physical Fock; the red
   orbital metric showed 49 ones and 55 zeros. Orbital optimizers now disable
   occupied-only and reduced-subspace eigensolve routes. Default density-only
   execution retains its original optimization.

The maintained, nonignored complete-frame regression exercises both KDIIS and
TRAH on this 104-AO fixture, requiring full metric orthogonality, particle
number, and consistency of a convergence label with an independent physical
commutator. Other new tests cover zero-step density identity, raw-array
rollback/invalid snapshots, cold bootstrap, coherent restart and return to
unshifted execution, and the observation-only Fock residual.

Production paths changed:
- `crates/tb/src/scf/driver/fock_provider.rs`
- `crates/tb/src/scf/driver/convergence.rs`
- `crates/tb/src/scf/driver/orbital_control.rs`
- `crates/tb/src/scf/driver/state_machine.rs`
- `crates/tb/src/scf/fock_diis.rs`

Tests and evidence:
- `raw-occupation-red-executed.log` pins the first defect.
- `trah-startup-red.log` pins the missing-residual/cold-start failure.
- `trah-frame-red.json` and `trah-frame-red-executed.log` pin missing virtuals.
- `trah-frame-green.json` proves a complete frame and physical Fock parity;
  after three cycles the gradient is 0.0132245 and status is correctly
  MaxIterationsReached, rather than the previous spurious 3e-14 convergence.
- `final-default-parity-summary.json`: exact equality of all 250 default
  energy/residual/orbital-gradient rows; public/native first-eight difference 0.
- `final-scf-host-suite.log`: 253 passed, 6 blocked by absent optional released
  x86 files under `var/gxtb_recovery`, 7 ignored, 1.88 s. All new regressions
  pass, including the corrected genuinely full-frame saved restart.
  This diagnostic-feature run is not a clean full-suite pass; the six missing
  capture dependencies are explicitly unresolved.
- Frozen CPU binary `validated-orbital-3f93c0f5608a5c87`, SHA-256
  `3f93c0f5608a5c8714d68c4544c42edd5efb748aa8598520f506e88056560454`.

### Separately authorized physical experiment

The original 8 s maintained-test cap remains unchanged; both timeout receipts
are retained. After explicit authorization, the same opt-in physical attempt
was run with a separate 120 s process cap and the same total 250 macrocycle
budget, T=0, energy 1e-10 and residual 1e-8 criteria. No parameter sweep was run.

It completed in 10.6534 s: TRAH stopped after 93 cycles at electronic energy
-34.707901361254606 Ha, with 4009 AO sigma calls and 8018 finite-difference Fock
builds. This is a nearly stationary NON-AUFBAU branch:
- physical commutator max 4.6443794474e-8
- exactly 1.9999999987 electrons outside the instantaneous Aufbau support
- metric Aufbau-projector displacement 2.8284271238
- physical rank 52 occupied while ranks 49--51 are empty

The remaining 157 unshifted cycles did not retain an acceptable root:
abs(delta E)=9.4585078120e-3 Ha, residual=1.1709158693e-3,
physical commutator=2.2060117729e-2 and Aufbau displacement=2.8817226996.
Overall `accepted=false`. Independent restart and stress finite differences
were not triggered. A stationary-orbital TRAH convergence label is not an
Aufbau/ground-state certificate, and no production convergence-policy change
has been made to conflate them.

Artifacts: `trah-physical-experiment-120s.json`, corresponding log and status
JSON, using immutable `final-orbital-2f67b45d734306d2` SHA-256
`2f67b45d734306d2dca3b0c712816569ed331c21a24e818979e8ab5bf98784ea`.
Its production source is identical to the final validated binary; only the
saved-restart test fixture was corrected afterward.

The next declared discriminator is the physical occupied-rank-52 to
unoccupied-rank-49 rotation in both signs, with actual energy curvature and
particle-count checks. Any alternate seed attempt must retain the same
physical gates and total macrocycle budget. Unrestricted/spin alternatives,
if tested, are a distinct explicitly labeled CPU model, not a GPU claim.

### Declared restricted frontier rotation (23:30 UTC)

The physical occupied rank 52 and unoccupied rank 49 map to native columns
48 and 49 with absolute metric overlaps 0.999999999996 and 0.999999999988.
A fixed declared angle set preserves occupations, orthonormality and electron
count while reevaluating the entire physical functional.

Both rotation signs raise the energy: curvature is +0.02492477336 Ha/rad^2
at h=1e-3 and +0.02492380290 at h=1e-2, with first derivative about 1.87e-8.
Angles +/-0.1 cost about 1.2413e-4 Ha; +/-0.5 cost 2.8139e-3 Ha; a full pi/2
occupation swap costs 0.01081296955 Ha. The unrotated functional exactly
reproduces the native energy. All ten evaluations retain 97.999999998706
electrons to numerical precision.

Thus the tested restricted pair rotation is locally stabilizing, not an
energy-lowering escape justified merely by the ordering of Fock eigenvalues.
No new restricted seed was launched from this discriminator. This is not a
full orbital-stability proof or a global-minimum claim.

Evidence: `frontier-52-to-49-curvature.json` and corresponding log;
immutable `frontier-e2380654068bfc52`, SHA-256
`e2380654068bfc52313bdf18fa7f2a6b2a3029541dc32c358bcc258b4be73f4a`.
The separately authorized experiment took 10.9864 s process wall time.

### Opposite-spin discriminator (23:35 UTC)

A distinct, explicitly unrestricted CPU representation with Nalpha=Nbeta
reproduces the restricted energy exactly at zero rotation. Rotating the same
physical 52-to-49 pair by +theta in alpha and -theta in beta has negative
curvature: -0.03427170725 Ha/rad^2 at h=1e-3 and -0.03426499120 at h=1e-2.
Both global-spin-flipped signs give the same energies: +/-0.1 lowers energy
by 1.6798977856e-4 Ha and +/-0.5 lowers it by 2.4529958843e-3 Ha.
Each spin retains 48.999999999353 electrons. This proves instability in the
tested opposite-spin direction, not convergence or a global minimum.

Evidence: `opposite-spin-frontier-curvature.json` and log; immutable
`opposite-spin-21068cfc13ebec74`, SHA-256
`21068cfc13ebec74561753b05a4a2ee2b132ffbf13867c56ec463ca7839e5eb1`.
Runtime was 11.0198 s under the separately authorized physical-experiment cap.

This justifies one smaller declared +0.1/-0.1 CPU spin-broken start.
Its per-spin full-energy/Fock derivative gate passes with errors
8.3203e-11 and -2.2124e-12 Ha before any new solve. The 93-cycle source cost
is included in the total 250-cycle attempt budget. Results must still pass
independent full physical Focks, per-spin Aufbau projectors and restart.
This alternate spin model is not a repaired restricted/GPU oracle.

Method interpretation remains conservative: g-xTB paper section 2.1 requires
strict Aufbau at zero temperature
(https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/685434533ba0887c335fc974/original/gx-tb-a-general-purpose-extended-tight-binding-electronic-structure-method-for-the-elements-h-to-lr-z-1-103.pdf).
TRAH's discussion of negative-gap determinant minima explains why orbital
stationarity alone need not certify an Aufbau solution
(https://arxiv.org/html/2012.08306, section V). A positive tested pair curvature
is not a complete stability analysis.

### Single declared spin-broken attempt (23:40 UTC)

The +0.1/-0.1 start was followed by one bounded, explicitly unrestricted CPU
attempt: 93 restricted source cycles + 100 spin-TRAH cycles + 57 unshifted
cycles = 250. The full run took 50.2782 s under the authorized 120 s experiment
cap, with 13476 sigma calls, 26952 finite-difference Fock builds and five
additional seed/energy-derivative evaluations. No solver parameters, temperature
or acceptance thresholds were loosened.

The final electronic energy is -34.71822765922832 Ha. Energy change
3.0560e-11 Ha passes, but the final full-Fock residual 1.4184e-7 does not.
Independent per-spin physical checks also fail:
- commutator maxima 6.4089e-7 and 3.8291e-7
- metric Aufbau-projector differences 0.00436246 and 0.0649432
- respective physical gaps 1.4361e-5 and 1.4428e-5 Ha
- populations remain 48.999999999351 electrons per spin

The smaller-gap spin-broken state is a closer candidate, not an accepted root.
The report says `accepted=false`; no independent-restart certificate or stress
finite difference was attempted. This result cannot certify the original
restricted/GPU model, establish a global minimum, or justify extending the
250-cycle budget without a separately declared experiment.

Evidence: `opposite-spin-attempt.json`, log and status JSON; immutable
`spin-attempt-46ef83949965e3b2`, SHA-256
`46ef83949965e3b220527fbb04e3721b791dd23e48c35944f9dc1d337d9c5260`.

### Persisted-state replay and distinct fresh restart (23:47 UTC)

The first spin attempt did not serialize its terminal wavefunction. With explicit
approval, its identical 250-cycle source chain was reproduced once solely to
save state: 50.4205 s process time, identical terminal trace and independent
stationarity to the original run. This is recorded reproduction overhead,
not another initial-condition search.

The native NPZ serializer saved all density/coefficient channels, raw occupations,
orbital energies, charges/multipoles, reference counts and temperature. Every
stored float was checked bit-for-bit after reloading. The producer manifest
includes the immutable binary/probe hashes, primitive geometry text/hash and
exact doubling operation, model/options, whole-checkpoint SHA-256 and individual
raw NPY member hashes. Input checkpoint:
- `opposite-spin-source-checkpoint.npz` (357930 bytes)
- SHA-256 `4c7edb2678eb9f8ca86af871fd4920056e10a854667c620d02d4f82e01a77178`
- provenance `opposite-spin-source-checkpoint-manifest.json`

A separate process loaded this checkpoint into a fresh basis and method
preparation. Its reconstructed physical energy matched exactly. It then ran
ordinary unshifted SCF for the separately authorized 250 additional cycles
at the unchanged zero temperature, 1e-10 Ha energy and 1e-8 residual thresholds.
The 120 s process cap was retained; actual runtime was 1.8775 s.

This restart failed (`accepted=false`, `MaxIterationsReached`):
- electronic energy -34.71822643387965 Ha, 1.22535e-6 Ha above the input
- energy change 2.66879e-6 Ha; full-Fock residual 2.99645e-5
- independent alpha/beta commutators 6.57528e-5 / 1.01482e-4
- metric Aufbau-projector errors 1.33305 / 0.869496
- electron counts remain 48.999999999351 per spin

The initial diagonalization already raises energy by 1.63195e-5 Ha. The
subsequent trace oscillates, with 21–27 uphill steps in every 50-cycle block.
Block median residuals decrease from 1.09e-3 to 1.98e-4, but even the last-block
minimum is 1.58e-5; thus there is a recovering envelope after destabilization,
not a monotonically converging continuation of the much better saved state.
Blindly repeating ordinary DIIS or calling this a slow stationary tail is
unsupported. A future discriminator would preserve the saved occupied subspace
while completing a full metric-orthonormal virtual frame, check zero-step
identity, and then test a safeguarded variational continuation; that experiment
has not been run here.

Logical source-plus-restart cost is 500 cycles. Actual counted cost including
the source reproduction is 750 cycles. No qualification restart or stress
finite difference ran because physical acceptance failed. This remains an
explicitly unrestricted CPU experiment and makes no cold-default/GPU claim.

The output is independently retained as
`opposite-spin-restarted-checkpoint.npz`, SHA-256
`e2491b3f51f4d3a76b5f1adf11b9859d8fd24c1f138c9efce46bdc41fb7a9204`.
Evidence: `opposite-spin-saved-restart.json`, log, trend JSON and
`opposite-spin-restarted-checkpoint-manifest.json`. The immutable executable is
`saved-spin-d0d299f18940b007`, SHA-256
`d0d299f18940b007a79abb2a096d39a680a48f7e111d67d9e34bba724fe34929`.

### Strict-gradient saved-state variational continuation (2026-10-03 00:22 UTC)

The full saved coefficient frame was measured rather than assumed: both full
and occupied C^T S C errors are 1.7764e-15, density reconstruction is exactly
zero, and no coefficient columns are zero. Thus this checkpoint already has a
valid full frame; the earlier occupied-only/stale-frame hypothesis was wrong.

The first completion diagnostic failed its 1e-10 representation check because
eigen-based whitening introduced 2.1218e-10 error into an otherwise sound frame.
Replacing only that diagnostic transformation with Cholesky whitening avoided
the error without changing physical thresholds or renormalizing occupied
coefficients. S has eigenvalue bounds 0.2151309 and 4.6454294 (condition 21.5935).
Complement construction and virtual-block canonicalization preserve occupied
coefficients bitwise, yield full metric error 2.8866e-15, and give exactly zero
density and physical-energy changes under a zero rotation. Both failed and
passing gate receipts remain in the artifact directory.

One explicitly approved variational restart then used the better pre-DIIS
checkpoint, unchanged physical criteria and 250 additional cycles. The only
solver accuracy change was diagnostic TRAH gradient tolerance 1e-10; micro
tolerance floor stayed 1e-8. Process time was 12.1518 s under the 120 s limit
(not an isolated performance benchmark). It used 1496 sigma evaluations and
2992 finite-difference Fock builds.

The initial accepted step lowers electronic energy by 5.7304e-11 Ha to
-34.718227659285624 Ha. The remaining 249 cycles are identical: orbital
gradient 1.639599e-7, energy change zero and full-Fock change zero. The status
is correctly MaxIterationsReached, not FullyConverged, because the tightened
orbital-gradient guard fails. Independent alpha/beta commutators now pass at
8.00357e-9 / 9.05003e-9, but Aufbau-projector differences remain
1.171956e-4 / 7.408704e-6. Gaps remain positive near 1.436e-5 Ha; populations
are unchanged. The report remains accepted=false; no qualification restart ran.

This is exact stagnation rather than evidence that more identical macrocycles
would help. Source inspection identifies an additional candidate boundary:
orbital_step_is_acceptable requires directional descent exceeding
1e-12 * max(||g||,1) * max(||step||,1). That absolute floor can reject small
valid descent steps while a tighter gradient target is unmet. The Davidson
micro tolerance floor is another candidate. A single saved-state micro-step
measurement of direction, predicted decrease and acceptance margin would
distinguish them without another continuation; it has not yet been run.

Logical original-source plus this branch is 500 cycles; actual cumulative cost
including the original source, its reproduction, failed ordinary restart and
this variational restart is 1000 cycles. Input/completed-input/terminal
checkpoints are separate and lossless. Terminal:
`spin-variational-terminal.npz`, SHA-256
`7b0a4c4d75079edde7f37a486f080421bb9fc1cc6680355d5801d5fdb4d04f10`.
Evidence: `spin-frame-preflight.json.preflight.json`,
`spin-frame-cholesky-gate.json`, `spin-variational-restart.json`, associated
logs and `spin-variational-restart-manifest.json`. Immutable binary
`frame-cholesky-ef06c62e62805b0e`, SHA-256
`ef06c62e62805b0e77f54fa7b1db9bcf16817d104135ecd6911ac341a0382dd9`.

### Superseded micro-step discriminator (2026-10-03 00:26 UTC)

Correction at 00:33 UTC: this diagnostic incorrectly supplied generic spin
polarization in addition to the g-xTB method-owned spin response. Production
GxtbIterationPolicy::generic_spin_polarization returns None. Therefore this
section and terminal-micro-curvature.json do not represent the production
Hessian and cannot justify a production fix. The earlier full variational
continuation used the correct production path and remains valid evidence.
The probe ownership is corrected; the same read-only comparison must be rerun.
Original receipts below are retained to make the correction auditable.

The saved terminal state was evaluated with zero macrocycles and zero accepted
state updates. Two radii use the same physical state and solver settings.
At radius 0.4, g·step = -6.5412e-9 passes the descent guard. The returned
micro residual is 37453.4 against target 1.6396e-8, while the predicted decrease
is 6.5207e-4 Ha. Actual energies for +step and -step both rise, by 1.0380e-3
and 1.2771e-3 Ha. At radius 1e-8, g·step = -1.6353e-16 fails the absolute
1e-12 guard; actual energy differences are zero and 7.1054e-15 Ha, at numerical
resolution. The micro solve is cut off by the six-vector reduced-space budget.

This falsifies a simple descent-floor-only explanation. It does not yet prove
the Hessian is wrong: the residual is measured before trust-radius clipping,
and a 0.4-radian trial can have appreciable higher-order energy terms. The next
discriminator is a small-angle energy/gradient finite difference along the
normalized proposed direction, compared with its sigma curvature and a
post-clipping residual. Changing the directional guard alone or accepting this
micro solve is unsupported by the current evidence.

Evidence: `terminal-micro-step.json` and log. Runtime 0.8592 s internally,
1.2153 s process time; 12 sigma / 24 finite-difference Fock builds and five
energy evaluations. Immutable `terminal-micro-30c7b9a48f3d4fb0`, SHA-256
`30c7b9a48f3d4fb0f7f3dd6b96591a56207b2860a7f19e9c86d1620e50888a2d`.

### Corrected production-owner micro check (2026-10-03 00:35 UTC)

With generic spin omitted exactly as in the production g-xTB policy, direct
sigma curvature is +0.02876672480. Independent energy and physical-gradient
curvatures at h=1e-3 are +0.02876674898 and +0.02876674680. The sigma-vector
error is 2.3523e-8 at h=1e-3 and 2.3521e-6 at h=1e-2, consistent with
second-order finite differences. Direct and cached sigma curvatures agree.
This removes the production-Hessian inconsistency claim: it arose in the
diagnostic's duplicated spin owner, not the physical continuation.

The correctly constructed production micro proposal has norm 9.7705e-7,
g·step = -2.74616e-14 and relative descent cosine 0.171424. Its predicted
decrease is 1.37308e-14 Ha; actual +step decreases energy by 1.42109e-14 Ha,
near floating-point resolution. The guard rejects it because its absolute
descent floor is 1e-12. The micro residual is 4.5366e-8 versus target
1.6396e-8, not the enormous residual in the superseded diagnostic. Clipping
to radius 1e-8 still leaves gradient-scale residual 1.6225e-7.

This evidence supports a scale-invariance regression for the descent-direction
prefilter, followed by independent review of a relative directional test.
It does not authorize changing energy/trust-ratio/stationarity/Aufbau acceptance,
claim an accepted root, or prove that changing the prefilter alone will make
the tightly conditioned projector converge.

Evidence: `terminal-micro-owner-corrected.json` and log; zero macrocycles and
accepted updates, 14 sigma / 28 FD-Fock plus four independent physical-gradient
Fock builds, nine energy evaluations, 1.3583 s process time. Immutable
`micro-owner-corrected-3056da55cbc3529e`, SHA-256
`3056da55cbc3529ed55a4646e072e98c5e6cab0d5b3d808e517b0374432b03b8`.

### Scale-invariant prefilter fix and causal recheck (2026-10-03 00:43 UTC)

Independent review approved replacing the absolute descent floor with the
dimensionless directional condition g·s/(||g||||s||) < -1e-12. Each vector is
normalized by its maximum absolute component before products, avoiding
underflow/overflow; trust-radius comparison is likewise scaled. Actual energy,
trust-ratio, orbital-gradient, full-Fock and physical Aufbau gates are unchanged.
This only permits an otherwise valid trial to be evaluated.

Maintained red/green regressions cover independent gradient/step magnitudes
from 1e-200 to 1e200, as well as ascent, orthogonal/near-orthogonal, zero,
nonfinite and over-radius rejection. The red fails and both green tests pass.
All 258 available host SCF tests pass (13 diagnostic tests ignored; the same
six unavailable optional capture fixtures explicitly skipped). The corrected
physical micro diagnostic now admits the small descent direction while retaining
the same sigma/energy evidence and accepting no state update on its own.
Sources were formatted only over the modified regions.

One approved causal recheck then started from the retained strict-TRAH terminal
checkpoint, with 250 cycles/120 s maximum. It took 46.1483 s and used
5964 sigma / 11928 finite-difference Fock builds. Two trials were accepted:
each decreases computed energy by 1.4210855e-14 Ha. Gradient improves from
1.6396e-7 to 4.4501e-8. Independent commutators are 2.1907e-9 / 1.4527e-9,
and Aufbau-projector errors improve to 7.1173e-8 / 2.7760e-7, still failing
the unchanged 1e-8 gate. The electronic energy is -34.71822765928565 Ha.
Status remains MaxIterationsReached and accepted=false. Rejected-step residual
is deliberately infinity (serialized as JSON null), not a zero residual.

The next numerical boundary is documented explicitly: cycle 3 predicts a
1.7545e-15 Ha decrease and lowers the trial gradient to 2.3605e-8, but subtraction
of total energies reports a one-ULP increase of 7.1054e-15 Ha. The unchanged
trust-ratio gate rejects it. Shrinking to minimum radius1e-8 gives predicted
decrease5.9004e-17 with the same one-ULP increase. There are 992 rejected trial
records. Energy differences at this scale cannot certify true descent from
these total-energy values; no relaxation or repeated continuation is justified.
A future numerical investigation would need an independently validated accurate
energy-difference evaluation, not a larger iteration budget or looser acceptance.

Selected-path count is 750 cycles; actual cumulative experimental count is1250
including source reproduction and the discarded ordinary-DIIS branch.
The raw probe report retains its earlier branch-count constants; the separate
final JSON and manifest explicitly correct them for this input checkpoint.
No independent qualification restart or stress finite difference ran.

Terminal checkpoint `spin-descent-fixed-terminal.npz`, SHA-256
`497447411de577fae7ebb2745d3e96fa7e06cac22d9acaa46f365efe252a3644`.
Evidence: `descent-red.log`, `descent-green.log`,
`descent-all-host-scf-status.json`, `terminal-micro-descent-green.json`,
`spin-descent-fixed-restart.json`, its raw report/log/manifest, and
`spin-descent-fixed-rejections.json`. Immutable binary
`descent-green-acc3bc2fe4ef6179`, SHA-256
`acc3bc2fe4ef6179c9e4e06620140474ee3e0c7ea0c669e8ca1f5c71fdd0e1c1`.

## Cancellation-safe energy-difference diagnostic (2026-10-03 00:49 UTC)

Qualification added at 01:01 UTC: the ideal Cayley path below is downhill, but
rounding in the actual stored, inactive-canonicalized trial changes its energy
at this scale. The later actual-density-segment test finds the first rejected
stored endpoint uphill. This section does not establish that accepting that
first production trial would be correct; see the endpoint follow-up below.

A read-only probe reloads the unchanged last checkpoint and reproduces the
first rejected radius-0.4 micro-step, norm 5.896728686470281e-7. No macrocycle,
density acceptance, occupation change, or checkpoint write occurs. The physical
model remains unrestricted CPU g-xTB at zero temperature. Generic spin is
excluded; method hooks own g-xTB spin, and the full physical Fock ledger includes
the same density-dependent owners as the total-energy evaluation.

For the exact production Cayley path Q(t)=(I-tK/2)^(-1)(I+tK/2), the probe
evaluates Q'(t)=(I-tK/2)^(-1) K (I-tK/2)^(-1). At each point it independently
contracts the physical Fock with P'(t) and contracts the freshly computed
orbital gradient with Q(t)^T Q'(t). Composite Simpson quadratures use four and
eight panels. A second tiny magnitude (0.1 times the trial) and a norm-0.01
control test scale dependence and reliable total-energy subtraction. The
large control also has a midpoint central-difference check at t=0.5 +/-0.001.

| Case | Direct total delta (Ha) | Integrated delta, eight panels (Ha) | Four/eight difference (Ha) |
| --- | ---: | ---: | ---: |
| First rejected trial | +7.1054273576e-15 | -1.7545185454e-15 | 1.7590e-24 |
| One tenth trial | 0 | -3.3335839505e-16 | 1.3250e-24 |
| Norm-0.01 control | +5.0124048556e-7 | +5.0124048357e-7 | 3.4191e-16 |

Maximum AO/orbital derivative disagreements are 3.11e-23, 2.78e-24, and
5.59e-19 Ha respectively. Tiny-case quadrature disagreements relative to the
integrated differences are 1.00e-9 and 3.97e-9. The large control differs from
direct subtraction by 1.99e-15 Ha, below one absolute-energy ULP (7.1054e-15);
its midpoint energy finite difference differs from the analytic path derivative
by 2.39e-13 Ha. These are observed numerical consistency estimates, not a
rigorous interval bound on all floating-point/model errors.

A bounded two-level Cayley toy has an analytic delta of -1.99e-16 Ha that
absolute-energy subtraction rounds to zero; both quadratures recover it.
Its larger rotation has analytic delta 1.0001499868755625e-6 Ha, eight-panel
error about 9.16e-19 Ha, and unchanged positive sign.

Disjoint production DBG_SCF_ENERGY subtotals were differenced before a
compensated sum: seeded H0 trace, Coulomb, shell TB, third order, dense exchange,
dispersion, interactions, generic spin (zero), method spin, method repulsion,
field, AES, and AXC. Entropy is already in the seeded trace (zero here).
This avoids double-counting diagnostic aggregate fields. It still gives
+2.7963742433e-15 Ha for the first tiny trial and -2.4286128664e-16 for its
tenth-sized counterpart: rounding inside component evaluations remains.
Thus compensated summation of already rounded component scalars is insufficient
to establish the first tiny sign. The integrated physical derivative resolves
a decrease on this diagnostic with independent path/scale/control agreement.
No production energy or trust-ratio policy has been changed on this evidence.

The exact test passes in 2.299 s under its unchanged eight-second process cap.
It evaluates 33 physical path Focks and 33 path energies in addition to initial
preparation and one micro-solver. Selected-path/actual experimental macrocycle
counts stay 750/1250. Earlier rejection receipts and input NPZ hash are retained.
Evidence: `cancellation-gate.json`, `cancellation-gate-analysis.json`,
`cancellation-gate-exact.log`, `cancellation-gate-exact-status.json`.
The first command selected zero tests; its separate log/status are retained and
are not counted as validation. An initial missing module qualification compile
failure is likewise retained. Qualified build took 19.63 s. Probe source SHA
`88b860c0dd2879125badfe82c1c5856e4835098a9d52bd2274803727b865761d`;
immutable binary `cancellation-d18d82289e477bee`, full SHA
`d18d82289e477bee60b9f973f44b6944e845e99c5c15d5168df992a330eda417`.

## Guarded physical endpoints (2026-10-03 01:01 UTC)

Independent review led to stronger diagnostic assertions and exact production
endpoint checks. The test now uses the same prepared method runtime for energy
and full Fock, without a default-calculator substitution. It explicitly limits
scope to T=0, fixed raw occupations, Cayley rotations, this CPU g-xTB fixture,
no applied field, and enabled stabilizers. Simpson four/eight/sixteen panels,
reverse direction, a smaller step, positive and negative sub-ULP analytic toys,
finite/error failure cases, and reliable large-step finite differences pass.

The initial added assertion that raw occupations were exactly 0/1 failed.
Inspection of the unchanged saved NPZ finds one value 0.9999999993510826 in
each spin, all others 0 or 1; raw total is 97.99999999870217. Its origin was
not investigated here. Integration needs fixed raw occupations, not exact
idempotency; the corrected test preserves these values without clipping or
rounding. The failed assertion receipt remains in cancellation-guarded.log.

The exact production endpoint comes from trah_trial_wavefunction_from_step,
including source-Fock inactive canonicalization and update_density. Its
maximum density difference from the directly reconstructed Cayley endpoint is
6.66e-16 for the first rejected trial. Though small in density, the absolute
physical-Fock-weighted difference is 2.45425e-14 Ha, larger than the proposed
energy decrease. Thus the ideal-path result plus an endpoint allowance is
explicitly marked unresolved for tiny cases.

A second diagnostic integrates the same full physical Fock along the straight
segment between the actual stored source and trial densities. Intermediate
densities are quadrature points only, never accepted SCF states. The endpoint
density difference is retained directly, and contractions use compensated sums.

| Case | Ideal Cayley delta (Ha) | Actual stored-density segment delta (Ha) | Segment empirical allowance (Ha) |
| --- | ---: | ---: | ---: |
| First rejected trial | -1.7545185727e-15 | +2.1122281094e-15 | 8.38e-19 |
| One tenth trial | -3.3335839667e-16 | -1.6294591790e-15 | 8.38e-20 |
| Reverse trial | +5.2635542845e-15 | +1.1256727667e-15 | 8.38e-19 |
| Norm-0.01 control | +5.0124048355e-7 | +5.0124048516e-7 | 1.42e-14 |

The first stored endpoint is uphill on this diagnostic; its prior rejection
must not be called an implementation error merely from the ideal path result.
The smaller actual endpoint is downhill although direct total subtraction
reports +7.1054273576e-15 Ha, so the general cancellation problem remains.
No production acceptance change or macrocycle continuation has been made.

The allowance records quadrature refinement disagreement, absolute contraction
magnitude, matrix dimension, machine epsilon, and measured Cayley linear-solve/
orthogonality/metric defects. It remains an empirical diagnostic estimate, not
a rigorous bound on physical-Fock construction. First-trial maximum AO absolute
contraction is 5.67e-7 versus orbital contraction 3.55e-15; AO/orbital derivative
disagreement is 4.47e-23. Solve/orthogonality/metric defects are respectively
2.22e-16, 4.44e-16, and 9.33e-15. Initial density identity is exact. Intermediate
evaluations followed by source reevaluation restore energy bitwise and Fock
matrices exactly in all four cases. Large-step endpoint differences retain
the positive sign and agreement at ordinary absolute-energy rounding scale.

Corrected diagnostic passes in 2.1605 s, with 153 energies and 149 full Fock
builds inside the enhanced test, plus initial micro-solver preparation.
Counts of accepted updates and macrocycles are zero; prior experimental cycle
counts and checkpoint SHA remain unchanged. Evidence:
`cancellation-endpoint.json`, `cancellation-endpoint-summary.json`,
`cancellation-endpoint.log`, `cancellation-endpoint-status.json`.
Source SHA `c7a8cfb10ef060343919bd32577a5f931a310969a93e208a1decf2f49fa8affd`;
binary SHA `9c5a6978dcd200800dd492f602af1b1f6dc7871c3786e09b24f45d149faed482`.
Build time 19.74 s. Shared energy helper remains unchanged for GPU diagnostics.

At 01:05 UTC, the final review gap was closed: actual-density-segment resolution,
signs (+,-,+,+), refinement agreement and large-step subtraction agreement are
now explicit assertions, rather than merely recorded observations. A separate
analytic straight-density-segment quadratic recovers -1.995e-16 and +2.005e-16 Ha
while total subtraction gives zero, and verifies zero-segment unresolved status,
NaN/infinite sample rejection and a larger positive control. The exact real
results remain unchanged. This enhanced test passes in 2.0534 s; source SHA
`4081fe13c44c2125a9c410b6ff6737c387ce1647a9cb51ebdc711d66e7196eb1`,
binary SHA `21e3ed6851b27ffeb2daa53079ddf1615f329f69da970b608e5673dbf37f1a92`.
Evidence: `cancellation-segment-asserted.json`, its log/status and build receipts.
The 64*epsilon*n*sum(abs(F*dP)) term is a contraction allowance, not a bound on
full-Fock construction; the status remains explicitly empirical. No production
acceptance change has yet been made.


## Reviewed production sampler and bounded recheck (2026-10-03 01:27 UTC)

The private driver/energy_difference.rs sampler handles actual stored baseline
and trial densities for explicitly supported CPU-f64 g-xTB hooks at T=0 with
fixed raw occupations. It verifies endpoint populations/Focks, forks current
method hooks, clones the exact active exchange Fock and uses a local D4 cache.
Current field/stabilizer/dispersion options are retained. Unsupported additional
owners are not silently replaced. Success, error, NaN and exhausted-budget
paths leave caller caches unchanged.

It returns signed delta, empirical uncertainty, status and evaluation count.
Seventeen samples provide four/eight/sixteen-panel quadratures. Cancellation
risk is detected for either sign from absolute-energy scale and predicted
reduction. First and retry decisions and monitors share the same reduction;
previousE+delta is never used. The whole estimated ratio interval must clear
the existing acceptance threshold. Poor/good model-quality straddles
conservatively shrink/do not grow the radius. Unresolved/failed estimates
cannot accept. At-risk CPU g-xTB with unsupported owners deliberately rejects
and may stall; unrelated methods and positive-temperature routes retain direct
behavior. Large direct decisions, including positive quotient overflow, are
unchanged. Reason codes and underlying errors are retained in TB_DEBUG_TRAH.
The uncertainty is empirical, not a full-Fock construction error bound.

Validation passes: four focused units; real first/retry/monitor endpoint tests;
GPU/hybrid/standalone exclusions; unsupported T/occupations/owner; NaN density,
bad endpoint Fock and budget exhaustion; complete exchange cache identity.
Available host SCF tests pass262/262, with13 ignored and the same6 absent
optional capture fixtures excluded. Frozen hashes and exact receipts:
density-difference-reviewed-test-status.json. Binary SHA
626e650be29a3f0be5bf8ed654d9e8501b55e6b350d300365f5010f5fdbb362c.
Build20.13s, endpoint test2.52s, available-host tests1.85s.

One approved causal recheck from spin-descent-fixed-terminal.npz finishes
250cycles in88.1709s under the120s cap. This is a prepared unrestricted CPU
restart, not cold-default/GPU convergence. Three trials are accepted (cycles1,2,
and cycle3 retry1); gradient improves4.45007e-8 to1.97694e-8 and then stalls.
All992 difference estimates are resolved; no failures/unsupported/unresolved.
They cost16864 sampled full Focks and43.5569s. Separately, orbital micro-solvers
cost5952 sigma evaluations /11904 finite-difference Fock builds. These costs are
not treated as free iterations.

The final minimum-radius trial predicts2.00581e-17Ha decrease, while the actual
stored endpoint increases energy1.01226e-14Ha. The trust gate rejects that
endpoint despite a slightly smaller trial gradient. This is the measured
boundary; representation/constraint rounding is a hypothesis supported by
earlier endpoint evidence, not a newly isolated defect. Measuring Tr(S deltaP),
metric defects and constraint-related energy terms for that exact root would
be a discriminating next experiment. No additional continuation has run.

Terminal E=-34.718227659285645Ha, MaxIterationsReached, residual infinity
(JSON null), accepted=false. Independent commutators9.47744e-10/7.41426e-10;
Aufbau-projector errors4.76709e-8/1.54788e-7 fail the unchanged1e-8 gate.
No qualification restart or stress FD runs. Selected-path count1000 and actual
experimental count1500 include earlier reproduction and discarded DIIS work.
Input checkpoint remains unchanged. Verified virtual-frame completion preserves
occupied density but changes the orbital frame, so the first actual trial here
is not bitwise identical to the earlier standalone diagnostic trial.

Terminal density-difference-causal-terminal.npz SHA
6fb9a7f6a25b9c76e3ac2739923c617115740c10ceafccb401b71d9cf2fad35c.
Evidence: density-difference-causal.json, retained raw report, log, manifest
(all estimator/first/retry records and timings), and
density-difference-causal-summary.json. Production sources are frozen.

### Zero-update terminal constraint discriminator (2026-10-03 01:38 UTC)

The approved diagnostic reconstructs a minimum-radius (1e-8) trial from the
retained terminal checkpoint using the production Cayley/inactive-canonical
constructor and unchanged micro settings. No macrocycles or accepted state
updates occur. Probe-only build19.93s; one ignored test passes in2.66s under8s.
Production remains frozen. Binary SHA
a8cb2a2eb1d858d111b52accec701a336b6003e5c970c3fff2ab63a0ff913f2f.

The reconstructed trial predicts2.0058835241e-17Ha decrease. Integration between
its actual stored density endpoints gives +9.9690475646e-15Ha (empirical
uncertainty1.22693e-20); Simpson4/8/16 agree. Direct subtraction gives
+1.4210854715e-14Ha. This fresh replay is not bitwise the final logged trial:
the latter predicted2.005813e-17Ha and measured+1.0122598745e-14Ha. Thus the
decomposition below applies to the newly pinned reconstructed endpoint,
not a claim of exact historical trial identity.

The baseline-Fock linear energy contributions are:
- Direct Cayley density versus baseline: +6.31513921e-16Ha total
- Inactive canonicalization versus Cayley: +9.33816571e-15Ha total
- Production update_density versus canonical weighted-C reconstruction: exactly0

The production endpoint loses1.93694798e-14/1.57376558e-14 electrons by
compensated Tr(S deltaP), alpha/beta. Its full metric defects are
1.27675648e-14/8.21565038e-15; the baseline defects are9.99200722e-15 for both.
Raw occupations are bitwise unchanged, including their preexisting numerical
noninteger sum48.99999999935108 per spin. P-C f C^T is exactly zero at all four
stored stages. Refreshed population changes are reported separately; stage
NPZs retain source population fields to preserve the actual trial constructor.

Using the stable small-deltaC expansion for delta(C^T S C), the leading
sum_i f_i Fmo_ii deltaMetric_ii is +1.01365700e-14Ha, and the full symmetrized
occupation/Fmo multiplier contraction agrees at this scale. This supports
constraint/representation roundoff dominating the predicted tiny orbital
decrease, especially during inactive canonicalization. It is not a rigorous
error bound or proof of a new implementation defect: large sign changes or
degenerate-block rotations can weaken the numerical deltaC expansion, and
density formation also rounds. No constraint energy has been subtracted from
the acceptance test, and no state was normalized.

Evidence: terminal-constraint.json (all per-spin stages and quadratures),
terminal-constraint-status.json (input/output hashes), and build/test logs.
Baseline checkpoint hash equals the input6fb9a7f6...; Cayley checkpoint SHA
7f7bf349aef3d9989969cc90b25bf7e8db14b90c7dc1bfb40bd72934c20aa399.
Canonical and production checkpoints are byte-identical, SHA
d8608a785318b0c4e8508264fdfde1b6f88cbe11a8d303abeef2db8cde1264d9.
Selected/experimental cycle counts remain1000/1500. No physical continuation.

### Exact gauge groups and independent original-contract probe (01:50 UTC)

The retained root's actual inactive groups are [0,48) at exactly1,
[48,49) at0.9999999993510826, and [49,104) at0, for both spins.
Its singleton fractional occupation already differs from1 by more than the
old1e-10 grouping tolerance. Occupied gauge transforms contain sign flips and
off-diagonal rotations up to2.13e-7/1.03e-7. Simply retaining Cayley density
after changing C would leave P-CfC^T=9.99e-16/7.77e-16, reproduced by the next
update_density. No retain-P-only patch was adopted.
See terminal-occupation-gauge.json.

A separate invariant defect was confirmed: the old canonicalizer mixed
occupations1 and1-5e-11 by45 degrees, despite describing that operation as
density-preserving gauge. The production fix changes only canonicalization's
occupation grouping to exact equality; the active-rotation layout threshold
is unchanged. Exactly equal integer and fractional blocks still rotate.
Restricted nspin=1 continues to use logical f_alpha+f_beta with its one C/P;
raw alpha/beta arrays remain unchanged. No public API or density convention
was expanded.

The red test is retained in exact-group-red.log. Green tests cover near-equal
separation, exact-equal integer/fractional groups, nonidentity metric, successive
gauge then zero/tiny physical steps, raw occupation preservation, F-weighted
P-CfC^T, particle count, and native NPZ restart/update_density materialization.
Six filtered checks pass; available host SCF tests pass264/264 with13 ignored
and the same6 missing optional captures excluded. The first green harness
invocation had a duplicate flag and ran no tests; its receipt is retained,
and the corrected pinned invocation plus post-format build both pass.
This invariant repair does not resolve the current LiC12 stagnation.

The separate zero-update original-contract diagnostic forms unshifted Aufbau
orbitals from F(P) using a Cholesky-whitened full eigensolve, builds P*, and
independently computes F(P*) using the same full functional owners. Preserving
the exact raw occupations is the primary comparison:
- E(P*)-E(P)=+7.10542736e-15Ha
- Production packed full-Fock RMS=2.59922956e-10, matching direct full-matrix RMS
- Both original1e-10Ha/1e-8 pair thresholds pass
- Particle changes are -3.04e-14/-2.44e-14 per spin

This is one-map proximity, not SCF convergence history or strict certificate
acceptance. At the newly rebuilt F(P*), independent Aufbau-projector errors
are1.21285e-6/4.38977e-6 and still fail1e-8; the gap is about1.436e-5Ha.
Commutators are4.58e-11/6.92e-11. This explicitly separates original energy/Fock
threshold proximity from the stricter orbital/projector conditions.

A separately labeled exact-integer occupation comparison changes electron
number by+6.489e-10 per spin and energy by+1.69571024e-10Ha, failing the original
energy threshold. It is diagnostic only and must not replace the preserved
input occupations. Compensated density products differ by at most2.78e-16;
metric defects remain around5e-15, with no demonstrated material improvement.
No accepted update, macrocycle, normalization, or continuation occurred.

Evidence: original-contract.json and original-contract-status.json; test1.20s
under8s, build20.23s. Immutable diagnostic binary SHA
5b49f76c32ce2708c3982e7ffe608ebcc75c61fa64c6b2f9cb07b339dfe0cb8c.
Preserved-occupation projection checkpoint SHA
a576ce40338ba465ce3598696944ec312df1ab68087f118a0046f62fc9c8b292.
Exact-integer diagnostic checkpoint SHA
db5f0d101e34f58788bed8b23b8b03addea35238c55ff7c41a2d13f9a7b3e135.

### Original-contract repeated SCF/restart validation rejected (01:55 UTC)

A separately authorized original-contract experiment uses ordinary unshifted
native SCF, T0, unrestricted CPU, thresholds1e-10Ha/1e-8, fresh preparation,
and the retained checkpoint's exact raw occupations/electron targets.
The saved nel values themselves are48.99999999935108 per spin; no integer
rounding or new fixed-occupation policy was needed.

The center reports FullyConverged after3 actual cycles, with deltaE
7.61630758e-11Ha and packed full-Fock residual1.18824168e-9. Cycle2 had
deltaE0 and residual2.59921226e-10. Exact raw occupations/nel are preserved.
However, fresh physical diagnostics of the center show commutators
5.43570e-7/5.38309e-7 and Aufbau-projector errors0.05224/0.05391.

The required independent fresh restart fails after250cycles:
MaxIterationsReached, deltaE0.00623610019Ha, residual0.00162131902,
E=-34.71302503775527Ha, differing from the center by+0.00520262145Ha.
Thus the original-contract center+restart gate is rejected. No force/stress
finite-difference stencil was run, and no usable reaction/voltage accuracy
claim follows. This result supersedes any temptation to interpret the earlier
one-map threshold proximity as stable SCF convergence.

Read-only center identity checks give P-CfC^T exactly0 in both channels.
A returned coefficient/density ownership mismatch is therefore not established;
the small intercycle residual and poor fresh stationarity are consistent with
an unstable SCF mapping/mixing regime near the small gap. No production fix or
threshold change was inferred from this result.

Both solves together take2.1793s (253additionalcycles) under the120s process
cap. Actual accumulated experimental cost is1753cycles. This diagnostic
lineage has1253cycles including its1000-cycle retained input; it does not
replace the previous checkpoint as an accepted root.
Evidence: original-restart.json (complete3+250cycle histories),
original-restart.log/status.json, and original-restart-center-identity.json.
Binary SHA2eb674418c21b8c36808785d898e8b8faa41f79c6e096b9758ae1165494851d0.
Center checkpoint SHA
60e2cb3fec8d4d1fb121570a33059e215e4cad15fd7a5dcbd90210e2525d0294.
Failed restart checkpoint SHA
07d74e75a23c2910d6980e3f43a09885de70bf5d8833672daf833e1db6756a39.

### Returned-center energy/residual ownership (01:59 UTC)

The missing no-cycle identity check evaluates the verified full physical
functional directly at saved returned P3. Its energy is exactly
-34.71822765920947Ha, bitwise matching the reported center energy. Refreshed
shell populations differ by at most1.33e-15. Energy ownership is therefore
correct for this state.

Cycle3 uses simple damping0.2; DIIS begins atcycle4, so there are no terminal
DIIS coefficients or high-gain extrapolation. The effective raw-Fock weights
are0.64,0.16,0.20 across the first three source generations.
The driver records RMS[F(P2)-M2] before forming
M3=0.2F(P2)+0.8M2, diagonalizing M3, and building P3. The energy is evaluated
after that update on P3. Source: fock_diis.rs extrapolate_for_cycle and
state_machine.rs mixer/update_density/energy ordering.

The complete saved C/emo frame reconstructs the diagonalized M3 as
S C diag(emo) C^T S. Full metric defects are1.9984e-15/1.8859e-15;
reconstructed eigen-equation defects are6.52e-16/5.00e-16. g-xTB unrestricted
eigenvalues have no half-exposed factor and no terminal range-I substitution.
The independent packed RMS[F(P3)-M3] is1.310941922e-7, exceeding the original
1e-8 threshold, whereas the reported preceding-generation residual was
1.188241683e-9. This identifies the temporal difference; it does not justify
changing the released residual convention without a separately reviewed
terminal-validation policy.

Evidence: returned-center-identity.json/log/status.json; zero SCF cycles,
0.278s. Binary SHA
0d00443e953cc5fd77b021843aba1799a944f37bd2a6f9d4daeefd55c69ffb92.
Production unchanged at this diagnostic checkpoint; original center/restart remains rejected.

### Scoped returned-state convergence guard repaired (02:17 UTC)

The explicitly authorized repair adds a physical returned-state guard only
when the existing convergence/latch logic proposes returning a result.
Ordinary unshifted CPU-f64 g-xTB candidates rebuild full F(Pnew) with actual
method, spin, dispersion, external-field, interaction, stabilizer and dense
exchange owners. A nonmutating FockDiisMixer comparator uses its authoritative
retained mixed operator Mnew and the unchanged packed full-Fock RMS convention.
No coefficient/eigenvalue reconstruction or mixer-history insertion is used.
The check runs before terminal range-I/recanonicalization operations.

Failed candidates continue within the original iteration budget. A rejection
at the final cycle returns nonconvergence, not FullyConverged. Candidate energy
and published residual refer to the same returned density. Trace fields retain
input_fock_rmsd and returned_state_fock_rmsd separately, and callbacks/results
use the checked candidate residual. Internal subspace-solver policy still uses
the historical input residual; independent review caught and corrected an
initial coupling here. Historical latch semantics remain intact, but every
subsequent return proposal is independently checked.

The synchronous CPU candidate build adds dense exchange exactly once, accounts
for its Fock build/time, and clears transient exchange generation state before
continuing. Initial scope deliberately excludes KDIIS/AutoTRAH/TRAH, requested
level shifting, unknown hooks, hybrid/resident GPU, and generation-pipeline
ownership. The resident GPU has a separate prior-generation DIIS residual and,
for some scopes, a distinct occupied-virtual certificate; this CPU repair does
not claim to enforce the requested full-Fock RMS on those GPU paths.

The bounded3-cycle red replay previously returned FullyConverged with
residual1.18824e-9. On the repaired code, the identical energy/density trajectory
returns MaxIterationsReached with1.31094192208e-7, agreeing with independent
saved-operator reconstruction. No original energy/temperature/physical
threshold was relaxed.

Final corrected-source validation:
- Three-cycle red-to-green replay passes in0.459s
- Four-cycle guarded/control runs match bitwise for source/raw/mixed/solved
  Focks, C, raw occupations, densities and energy; two real candidate checks
  versus zero in the forced-continuation control,1.152s total
- Test-only return suppression is thread-local with RAII restoration and absent
  from production; no environment or public API acceptance bypass was added
- Comparator tests cover no-reference/reset, nonfinite input, exact packed RMS,
  no history mutation and subsequent-mixing parity
- Capability tests exclude GPU/hybrid and unknown hooks
- Available host SCF tests:266passed,0failed,18ignored; the same6 optional
  capture fixtures remain excluded,1.854s

Independent actual-source review approved the corrected ownership separation.
Producer SHA
09ae6db30072affee4a58b853cbfc7354eed37ab06c2ffc99d376bdfb26ab1a8.
Build20.10s. Exact source hashes and check receipts are retained in
returned-guard-final-manifest.json; parity report returned-guard-final.json;
red/green/final-three-cycle receipts remain separate.
The red/green and repeated parity reproductions add25cycles to the previously
recorded1753, totaling1778experimentalcycles. They extend no accepted root.
No further physical restart or derivative stencil was run. Production frozen
for the maintained aggregate; original LiC12 root remains unqualified.


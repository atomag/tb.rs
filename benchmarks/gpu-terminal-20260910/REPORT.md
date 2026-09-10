# Resident WebGPU terminal stationarity: verified checkpoint

Date: 2026-09-10. Candidate: `terminal-final2`.

## Outcome

The frozen final2 binary passes the independent occupied-virtual stationarity,
metric, density/projector, particle-count, same-density energy, and finite-state
gates in all eight diagnostic lifecycle cases at 792 and 1024 AOs. The 40
observations are accounted for in `final2-physical0-summary.json`.

The original canonical-orbital all-column residual contract remains open: seven
of those observations exceed 2e-5. Uniform performance and uniform peak-RSS
improvement also remain open. The longer six-update 792-AO experiment is
14.74–15.01% slower than the frozen baseline and reaches slightly higher peak
RSS. These limitations are machine-readable in `final-audit.json`.

This checkpoint completes the final2 evidence campaign and the identified
consumer compilation repairs. It does not close every numerical or performance
requirement. Earlier reports remain evidence for their own revisions.

## Implementation retained

The initial physical certificate computes only `F*Cvirt` and
`Cocc^T*(F*Cvirt)`, retaining twofold f32 accumulation and reducing tile maxima.
Two dispatches use existing metric-product storage. Failed stationarity enables
a bounded device-controlled tangent/secant correction, metric repair, density
reconstruction, physical Fock rebuild, and repeated certificate/quality checks.
At most four corrections are encoded; each accepted diagnostic observation in
this campaign used zero or one.

The coarse pre-correction density is retained in dead DIIS history storage as a
geometry predictor. The returned physical density and the predictor have distinct
roles. The rejected local-warm solver and the neutral orbital-basis predictor
experiment were removed. Preparation work also removes redundant shell-pair
records and duplicate dipole storage, and avoids explicit initialization payloads
for dead history planes. The combined benchmark does not isolate an additive RSS
contribution for each individual change.

The supported precision route remains the existing finite, restricted,
integer-occupation 529–1024-AO domain. The established route remains active through
528 AOs. Native GPU arithmetic remains f32, including compensated pairs.

## Explicit acceptance semantics

For an overlap-orthonormal frame with fixed restricted occupations,

\[
P=2C_oC_o^{\mathsf T},\qquad H=C^{\mathsf T}F[P]C,
\qquad H_{ov}=C_o^{\mathsf T}F[P]C_v.
\]

Vanishing occupied-virtual coupling is the first-order orbital-stationarity
condition for this density. Within-block rotations preserve the density.
Stationarity alone does not prove a global minimum or individual canonical
orbitals. The zero condition is block-rotation invariant; a finite entrywise
maximum threshold depends on the chosen frame.

Final2 explicitly changes the internal correction trigger from 1.8e-5 to 1.9e-5.
The matching device acceptance limit changes with it. The independent f64
stationarity limit remains 2e-5, and the device/f64 agreement allowance remains
1e-6. The largest observed disagreement is 4.3211e-8. This empirical evidence
supports the tested cases and hardware; it is not a universal rounding-error
bound. Ordinary SCF energy/density thresholds and sweep budgets are unchanged.

The canonical residual is independently retained:

\[
R=F[P]C-SC\operatorname{diag}(\varepsilon).
\]

Full within-block canonicalization of the rebuilt physical Fock is absent.
Rayleigh diagonal publication and sorting do not establish this stronger
contract. The all-column limit remains 2e-5, with failures reported below.

| Diagnostic quantity | 792 AO | 1024 AO | Acceptance |
|---|---:|---:|---:|
| Independent f64 occupied-virtual maximum | 1.8855254e-5 | 1.7606994e-5 | <=2e-5; pass |
| Maximum device/f64 discrepancy | 2.8856153e-8 | 4.3210796e-8 | <=1e-6; pass |
| Maximum all-column residual | 5.6001646e-5 | 5.3495075e-5 | <=2e-5; fail |
| All-column failing observations | 4/20 | 3/20 | Open |

The other physical gates retain metric/projector bounds of 2e-6, Fock/shell/atom
bounds of 1e-6, electron-count error of 5e-5, and same-density total-energy error
of 2e-5 Eh. Post-correction device metric quality is checked at 1e-6.

## Reversed five-mode timing and memory

Source: `final2-matrix0-summary.json`; raw records are in
`../gpu-native-memory/final2-matrix0-*.json`. Processes were serialized and both
baseline/candidate orders were run. The table reports pooled warm per-call
medians and the maximum process peak RSS across the two orders. It does not
report an operation-local allocation delta or physical bus traffic.

| AO | Lifecycle | Baseline ms | Final2 ms | Time change | Baseline RSS MiB | Final2 RSS MiB |
|---:|---|---:|---:|---:|---:|---:|
| 792 | Runtime fresh state | 1708.428 | 1711.400 | +0.17% | 320.55 | 252.06 |
| 792 | Runtime restart | 299.411 | 302.769 | +1.12% | 320.64 | 250.41 |
| 792 | Device restart | 215.931 | 219.028 | +1.43% | 322.83 | 253.30 |
| 792 | Geometry update, three updates | 406.230 | 414.516 | +2.04% | 353.06 | 304.67 |
| 792 | Fresh session | 1934.349 | 1902.832 | -1.63% | 400.08 | 342.42 |
| 1024 | Runtime fresh state | 3780.934 | 3918.815 | +3.65% | 515.66 | 388.88 |
| 1024 | Runtime restart | 405.829 | 348.211 | -14.20% | 515.34 | 389.33 |
| 1024 | Device restart | 389.714 | 271.736 | -30.27% | 515.33 | 389.47 |
| 1024 | Geometry update, three updates | 756.154 | 765.431 | +1.23% | 538.09 | 465.42 |
| 1024 | Fresh session | 4139.152 | 4220.773 | +1.97% | 617.16 | 523.22 |

At 1024 AO, runtime-restart cycles change from `[23,4,2,2,4]` to
`[23,2,2,3,3]`, and device-restart cycles change from `[23,4,2,4,2]` to
`[23,2,2,2,2]`. Short geometry cycles change from `[23,3,2,6]` to
`[23,4,2,3]`. Cycle redistribution matters when comparing per-call medians.
Every variant reproduces its own energies and cycle sequence across process
orders. Numerical corrections do not require baseline/candidate bitwise identity.

## Longer geometry sequences expose residual regressions

`extended_geometry.py` runs six successive displacements of 0.002 bohr, with a
CPU reference at each geometry. Baseline, compact (1.8e-5 trigger), and final2
(1.9e-5 trigger) execute in orders B/C/F and F/C/B. All numerical, reverse-order
identity, and warm residency checks pass. Source: `final2-geometry6-summary.json`.

| AO | Variant | Warm median ms | Six-update total change versus baseline, first/reverse order | Peak RSS MiB | Warm macrocycles |
|---:|---|---:|---|---:|---|
| 792 | Baseline | 403.738 | Reference | 359.203 | 2,2,3,2,2,2 |
| 792 | Compact | 452.851 | +20.99% / +21.18% | 339.281 | 2,2,3,6,2,2 |
| 792 | Final2 | 488.768 | +14.74% / +15.01% | 364.828 | 2,2,3,2,2,2 |
| 1024 | Baseline | 757.551 | Reference | 612.688 | 3,2,6,2,4,3 |
| 1024 | Compact | 846.326 | +2.04% / +2.22% | 531.609 | 4,2,3,2,2,2 |
| 1024 | Final2 | 781.785 | +1.29% / +1.65% | 549.547 | 4,2,3,5,3,2 |

At 792 AO, final2 improves the whole-sequence cost relative to compact while its
per-call median increases. Both measures are retained. The six-update result
prevents claiming that the short-window geometry regression has been eliminated.
Peak RSS is also sensitive to sequence length: final2's longer 792-AO maximum
exceeds the baseline by about 5.6 MiB.

## Coverage and observational boundaries

The final timing evidence contains 78 processes and 342 observations: 44
processes/174 observations in the large five-mode campaign, 20/70 in the 66/528-AO
fresh/geometry controls, and 14/98 in the six-update comparison. All relevant
independent CPU energy limits pass: 2e-5 Eh through 528 AO and 5e-5 Eh at the two
large sizes. All 96 audited final2 warm persistent observations report zero new
GPU buffers, pipelines, and devices. This does not imply zero driver allocation,
zero host allocation, or constant process RSS.

`TB_DEBUG_RESIDENT_PARITY` forces host-state materialization in the physical
audit. Timed energy-only calls omit that flag. Their restart trajectories can
differ. Accordingly the 40 independently audited physical states and the timing
observations are separate populations. The GPU certificate is active in the
timed implementation, while an independent f64 audit of every exact timed
trajectory remains additional coverage to establish.

## Regression and consumer repairs

`maintained-final2.json` covers 1,283 listed library tests: 1,278 pass, zero fail,
and five existing manual audits are ignored. The serialized partition passes
163 tests in 47.948 s; the complementary CPU partition passes 1,115 in 7.547 s.
The existing build, partition, and per-test hard limits were retained.

Five TB doctests and 123 sTDA tests pass, with three existing sTDA ignores. The
all-target/all-feature Cargo check passes after two minimal consumer fixes:
`gxtb_one_electron.rs` receives an explicit `Array1::<f64>` test annotation, and
the recovery-only parity CLI uses `from_inactive_released_binary_audit` for its
historical D4 audit. The focused repaired integration test passes. The benchmarked
runtime and the production D4 factory are unchanged by these repairs.

The original failed checks are retained in `final2-consumers.json` and
`final2-test-compile-repair-v2.json`; successful combined evidence is in
`final2-consumers-verified.json` and `final2-all-target-v3.json`. A separate
all-feature test attempt enabled optional OpenBLAS and failed to link `dsyevd_`;
that record remains `final2-test-compile-repair.json`. The focused native test
uses `webgpu,binary-audit-tests`. Successful all-feature checking does not prove
that the optional OpenBLAS backend links or executes.

## Provenance and reproduction

Final binary: `target/gpu-native-memory-terminal-final2`.
SHA-256: `c187bc5dbc5b3ae79a261614435acb6cad79d551723299aef6d95fcedb83b3ea`.

Frozen source: `target/gpu-native-memory-terminal-final2.zip`.
SHA-256: `2464f92a30208fa37eb7b8aa7a9ef8a1a963f4de1be502eeaccabc5c47c43f1c`.

`closure_audit.py` checks all 18,742 archived files and the binary/archive/input/
record hashes. The benchmarked runtime source is unchanged. The two exact
post-freeze consumer repairs are independently hashed and represented by
`test-compile-fix.patch` and `audit-tool-compile-fix.patch`. `changes.patch`
isolates the 18 TB paths differing between the frozen baseline and final2.
All patches pass a reverse applicability check without being applied.

The observed HEAD is `916296d3a552ab42557b2cfe90b07406563c0b79`.
No commit was made during this continuation. The working tree and source archive
are deliberately distinguished, including this report and tracklist updates.
The recorded environment is arm64 macOS 27 with rustc 1.100.0-nightly
`908501772` and Cargo 1.100.0-nightly `e8cb624d5`.

From the repository root, `python3 benchmarks/gpu-terminal-20260910/closure_audit.py`
recomputes the closeout audit from retained evidence. The original measurement
commands and controls are stored in their JSON records. Re-measurements require
fresh record labels and serialized GPU execution; prior evidence is preserved.

## Remaining acceptance work

The open requirements are full canonical-orbital acceptance against rebuilt
`F[P]`, independent physical auditing of exact energy-only restart trajectories,
reduced correction/rebuild cost on longer geometry sequences, and stable RSS
across sequence lengths. Broader chemistry, lower-AO precision-route promotion,
and cross-vendor validation are outside the coverage established here.

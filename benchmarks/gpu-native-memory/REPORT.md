# GPU-native precision, KFOCK traffic, and scratch checkpoint

Date: 2026-09-10 (Asia/Tokyo). Repository: `~/code/ctb.rs`.

## Status and attribution

The new KFOCK lifetime/fusion and spectral scratch changes are implemented and tested. They preserve the starting checkpoint's energies and cycle sequences exactly across the measured lifecycles. At 1024 AOs they remove 28 MiB of explicit AO-square scratch and one large-KFOCK dispatch per evaluation. They do not demonstrate a material end-to-end speedup or a consistent reduction in process peak RSS.

The repository already contained the precision-aware solver and nested Jacobi suppression when this work began. Those changes were preserved and revalidated, not newly authored in this patch. Their design and earlier ablations are in `benchmarks/gpu-precision-20260909/REPORT.md`. The starting binary was rebuilt and matched that checkpoint exactly.

An expanded physical audit exposes an existing limitation: displaced-geometry terminal states can fail the raw-Fock generalized-residual gate while passing the mixed-Fock eigensystem, metric, density, energy, and charge gates. Baseline and candidate diagnostic metrics are identical. Therefore the memory/traffic patch is behavior-preserving, but the whole numerical/performance effort is not closed.

## Precision-aware GPU algorithm retained

The large-system route uses compensated twofold-f32 contractions for Rayleigh projection, then repairs the orbital metric before producing the density and rolling the orbital frame into the next SCF step. With E = C^T S C - I, the correction is C_new = C (I - E/2). In exact arithmetic, its metric defect is -3 E^2/4 + E^3/4; actual GPU rounding remains and is measured independently. This removes the leading metric drift rather than attempting to overcome it with extra macrocycles.

Twofold intermediate values retain leading and trailing f32 components in cancellation-sensitive operations. Final matrix/coefficient/density storage remains f32. This is selective higher-accuracy arithmetic, not a complete IEEE binary64 emulator or a claim of binary64 accuracy for the whole calculation. The SCF thresholds and Jacobi sweep budgets were not relaxed.

Precision-reconditioned warm reuse remains enabled only for 529..=1024 AOs. The earlier promotion at 528 failed its stricter energy gate and remains rejected. At 66/528 AOs, the retained route still requires 17/17 GPU cycles versus 14/16 CPU cycles. No universal cycle-count parity is claimed.

Nested Jacobi work descriptors are produced and zeroed on the GPU after convergence, nonfinite input, or exhausted work. Parent SCF stop and generation reset are respected. Workgroup launches for stopped subproblems are suppressed; the host still encodes command slots. The previous synthetic six-sweep extrapolation is not a molecular measurement, and dispatch-count share is not execution-time share.

## New KFOCK lifetime schedule

The implementation represents ten logical AO-square scratch values with five physical buffers. Scalar response is evaluated immediately after its early dependencies, before their storage is reused.

| Physical plane | Successive logical values |
|---|---|
| A | P*S; then S*product_source on the unfused path |
| B | S*P*S; then source accumulator; then complete Fock |
| C | product source; then source*overlap |
| D | cluster 1; then raw exchange Fock |
| E | cluster 2 through finalization |

Aliasing is between dispatches after final reads. No GEMM writes into one of its active input buffers. The compensated exchange-energy reduction is retained and still reads the completed raw exchange matrix.

For n > 256, `gxtb_kfock_source_matmul_main.wgsl` fuses S*product_source with the source-combine epilogue. It preserves the original 16x16 tile, 8x8 workgroup, and ordered f32 FMA chain. An opaque uniform-zero bit operation preserves the original rounding boundary before the epilogue. The small-matrix route remains unchanged. The graph records the energy-pass index dynamically so bootstrap skips energy only, not a Fock dependency.

Fusion eliminates one full matrix store/load pair and one dispatch: 8*n^2 logical bytes per exchange evaluation, or 8 MiB at 1024 AOs. This is dataflow accounting, not a measured DRAM-traffic or bandwidth-counter result.

## New spectral workspace reuse

The F*X temporary and sorted-eigenvector storage have disjoint lifetimes and now share a buffer. The metric-repair residual uses the projected/Jacobi matrix after eigensolve and sorting have finished. Spin channels execute serially and share only transient residual storage; persistent coefficients and densities remain distinct.

KFOCK saves five f32 square planes and the large-system spectral path saves two more: 28 MiB at 1024 and 16.7498 MiB at 792. At <=528, where metric repair is not enabled, the savings are six planes instead of seven.

The 1024 fresh-run allocation telemetry falls from 260,917,720 to 231,557,568 bytes, including 24 bytes of smaller schedule storage. Allocation counters are not instantaneous resident memory. Warm lifecycle observations make no new GPU allocations, but this alone does not establish lower peak RSS.

## Verification

`fast-regression-v2.json` passes 1,273 maintained tests with five existing opt-in tests ignored. The serialized partition passes 158 tests in 47.158 s, with no test exceeding the unchanged 8 s cap; the CPU partition passes 1,115 tests in 7.503 s. Five doctests and three affected sTDA consumers also pass.

The new KFOCK test covers 1, 17, 66, 132, 257, and 528 AOs, three changing generations, NaN-poisoned scratch, nonidentity overlap, changing derivative inputs, exact unaliased-GPU output parity, independent f64 energy contraction, symmetry, and bootstrap dependency/energy-skip checks. The first CPU f32 epilogue oracle exposed a one-ULP contraction difference; it was replaced with exact unaliased-GPU comparison plus an independent f64 arithmetic bound, not a relaxed physical gate.

The existing 24-solve clustered-spectrum/metric-replacement test now poisons shared scratch. A new two-spin analytic test checks four changing orbital frames with nonidentity metric, independent f64 projectors, generalized residuals, and separate persistent spin state. Shader registry validation remains f32-only. The earlier registry inventory failure was corrected from 113 to 114 kernels and 109 to 110 sources; validation was not disabled.

The reversed-order campaigns contain 56 GPU processes and 216 observations. Baseline and final energies and cycle sequences are identical. All 72 audited warm final non-session observations have zero new buffers, pipeline compilations, and device requests.

## Measured performance

Apple M4 Max / Metal, offline release-lto build, one-thread CPU controls. Each GPU case runs A/B and B/A. Warm medians exclude the first observation; geometry medians cover displaced updates. Restart sequences may vary in cycle count, identically between versions. Diagnostic physical-audit times are excluded.

| AOs | Lifecycle | Starting precision checkpoint, ms | New patch, ms | Change |
|---:|---|---:|---:|---:|
| 792 | Prepared fresh SCF | 1715.119 | 1710.234 | -0.285% |
| 792 | Evolving device restart | 215.810 | 217.013 | +0.557% |
| 792 | Frozen host restart | 300.347 | 299.249 | -0.366% |
| 792 | Geometry update | 402.745 | 406.340 | +0.893% |
| 792 | Fresh session | 1902.626 | 1901.028 | -0.084% |
| 1024 | Prepared fresh SCF | 3791.655 | 3785.749 | -0.156% |
| 1024 | Evolving device restart | 390.551 | 390.316 | -0.060% |
| 1024 | Frozen host restart | 404.854 | 406.168 | +0.324% |
| 1024 | Geometry update | 759.402 | 762.415 | +0.397% |
| 1024 | Fresh session | 4096.383 | 4113.425 | +0.416% |

These sub-percent changes do not establish an end-to-end speedup. The isolated alias-only 1024 experiment is also time-neutral. The new patch is a verified reduction in storage and logical traffic, not the source of the earlier large spectral speedup.

Peak RSS is not consistently improved. At 1024 prepared fresh SCF, the maximum across the two processes is 515.688 -> 515.281 MiB. At 1024 geometry update, it is 521.406 -> 543.344 MiB, including a higher candidate run that remains in the evidence. Some other lifecycles fall, but no general RSS reduction is established. Allocator/driver lifetime and peak attribution remain unclosed.

The earlier precision checkpoint separately measured 792 cycles 20 -> 17 and 1024 cycles 29 -> 23, with fresh times 2402.964 -> 1711.663 ms and 5514.742 -> 3791.600 ms. Those are prior measurements, not the new patch's A/B results.

## Independent fresh CPU energy checks

| AOs | GPU / CPU cycles | Absolute energy error, microhartree | Unchanged gate, microhartree | CPU warm time, ms |
|---:|---:|---:|---:|---:|
| 66 | 17 / 14 | 3.763 | 20 | 7.415 |
| 528 | 17 / 16 | 12.546 | 20 | 1187.256 |
| 792 | 17 / 17 | 30.500 | 50 | 3821.273 |
| 1024 | 23 / 23 | 25.430 | 50 | 11182.708 |

Each CPU process has two observations, only one of which is warm. These are independent converged-energy comparisons, distinct from same-density reconstruction and SCF energy-change thresholds. Small GPU cases are not necessarily faster than CPU. Equal large-system cycle counts do not imply binary64-equivalent total energies.

## Expanded physical audit: known failure retained

Fresh and evolving-device-restart all-column physical audits pass at both large sizes. Across 14 candidate observations, ten pass all gates and four displaced-geometry observations fail only the raw-Fock residual gate of 2e-5. All geometry diagnostic metric dictionaries are exactly identical to the starting binary, independently rerun.

| AOs | Largest displaced raw-Fock residual | Largest mixed-Fock residual in geometry case | Largest metric error in geometry case |
|---:|---:|---:|---:|
| 792 | 5.010e-5 (FAIL) | 1.498e-6 | 2.944e-7 |
| 1024 | 5.125e-5 (FAIL) | 1.793e-6 | 2.737e-7 |

The numerical identity R_raw = R_mixed + (F[P] - F_mixed) C distinguishes solving the mixed eigensystem from satisfying the physical terminal state. The observed small mixed-Fock residual and larger raw-Fock residual implicate outer-SCF stopping consistency rather than a new scratch regression. This is a supported diagnosis, not a fully resolved root-cause proof for every system.

The all-column raw-Fock residual also contains possible canonicalization errors within equally occupied subspaces; rotations within those subspaces do not change the density. Its failure alone therefore does not prove an equally large occupation-changing stationarity error. The next diagnostic must separate occupied-virtual coupling (or the occupation-weighted commutator) from within-subspace canonicalization before choosing a correction.

A subsequent algorithm should certify that physical stationarity residual on device and investigate residual-driven subspace correction with selective twofold arithmetic. It must preserve occupation/metric/energy gates and be judged by total work, not hide the mismatch with a looser threshold or an arbitrary extra macrocycle. That correction is not implemented here, and the original all-column gate remains failed rather than being reclassified as a pass. The stricter all-lifecycle numerical claim remains false.

`physical.py` returns nonzero for the retained geometry failures. `audit.py` verifies provenance and baseline equivalence and records `strict_full_physical_gate_passed: false`; its successful integrity audit is not an all-physics pass.

## Evidence and reproduction

Primary records in this directory: `final-audit.json`, `source-audit.json`, `final-matrix-summary.json`, `small-controls-summary.json`, `physical-summary.json`, `physical-baseline-summary.json`, `fast-regression-v2.json`, `doctests.json`, and `consumers.json`. Raw per-process JSON retains commands, controls, outputs, hashes, and peak RSS. Rejected/intermediate observations remain recorded.

Starting binary: `target/gpu-native-memory-baseline`
SHA256: `c58c70aff35835b9e4235f21b709459095be1ed246d651f62142c3d087fc260b`

Final binary: `target/gpu-native-memory-final`
SHA256: `94fbd98e508e32dea2c4498130b8e1eb46feae5ba2097f1377f4eeeac93eff5e`

Final source archive: `target/gpu-native-memory-final.zip`
SHA256: `3e8d1f42bdc44261082c95632aadbadbd186e8993d5f3a589eee1d0daa62154b`

The archive and current source audit cover 18,734 files. `changes.patch` isolates this work from the preexisting dirty snapshot, rather than diffing all concurrent work against HEAD. Its SHA256 is `94d33a09993eb855816d08a8b9d652daae7c85e96f7d339db2b23e7e1558fabe`. Reverse-apply checking and whitespace checking pass; no patch was reverted and no commit made.

Reproduction from repository root:

```text
python3 benchmarks/gpu-native-memory/accept.py reproduce-large
python3 benchmarks/gpu-native-memory/accept.py reproduce-small --sizes 66 528 --modes runtime-fresh geometry-update
python3 benchmarks/gpu-native-memory/physical.py
python3 benchmarks/gpu-native-memory/physical.py --variant baseline --geometry-only
python3 benchmarks/gpu-native-memory/audit.py
```

Acceptance uses retained binaries and new labels for new measurements. The physical/audit scripts inspect existing immutable evidence when it is present. Run the build runner with a new label for a new source checkpoint.

The five production source files changed are the new fused shader, its registry and registry test, `scf/f32_native/webgpu/eigensolver.rs`, and `xtb/gxtb/backend/webgpu/gxtb_kfock.rs`. Existing precision, charge, and other working-tree changes were preserved.

## Remaining scope

The physical terminal-state mismatch after geometry changes, consistent peak-RSS reduction, sub-529 precision-route promotion, guaranteed short restarts, broad chemistry coverage, and cross-vendor validation remain open. The integration is not yet evidence for a universal robust f32 SCF algorithm or a publication-ready overall speedup claim. The strongest new results are exact-behavior lifetime reuse, a rounding-preserving fused KFOCK epilogue, reduced explicit storage/traffic, and a reproducible localization of the remaining geometry residual discrepancy.

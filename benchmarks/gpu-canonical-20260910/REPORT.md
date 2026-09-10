# CPU/GPU canonical-state repair — verified integration report

Date: 2026-09-10. Parent checkpoint: `c199863b4540872e41b4b5ff235a551de9b95521`.

## Integration decision

Accept the verified correctness repair and repository cleanups. The original all-column physical-Fock canonical residual failure is closed for the tested 792/1024-AO lifecycles. Two live-history ownership errors and a stale metric-product assumption are corrected. All maintained native tests and the downstream consumer gates pass.

Performance remains qualified. The repaired GPU route is faster than the single-thread native CPU control in all six measured cases. Every final GPU median is slightly or materially higher than the historical GPU baseline, which failed the stronger canonical-output gate. Geometry-update median overhead is 17.31% at 792 AOs and 16.20% at 1024 AOs. Uniform runtime and peak-RSS improvement remain open. The machine-readable audit records `correctness_accepted=true`, `performance_measured=true`, and `universal_speedup=false` separately.

## Root causes and algorithm

The original orbitals solved the DIIS-mixed Fock more closely than the rebuilt physical Fock. Equal-occupation rotations preserve density, so occupied–virtual stationarity alone could pass while the all-column canonical residual failed. CPU and GPU now canonicalize each equal-occupation block directly by Rayleigh–Ritz:

\[
H_b=C_b^{\mathsf T}F[P]C_b,\quad H_bU_b=U_b\Lambda_b,\quad C'_b=C_bU_b.
\]

The CPU uses the native f64 symmetric eigensolver, including singleton, fractional-occupation and two-spin cases. It avoids the former full rotation matrix, identity-metric generalized subproblems and redundant final projection. These structural savings are verified by source and tests; no isolated CPU canonicalizer speedup is claimed.

The GPU uses tiled compensated twofold-f32 contractions and the existing block-Jacobi solver on shared square scratch. Publication updates coefficients and eigenvalues together, leaves density and the persistent spectral predictor untouched, and checks the actual full canonical residual. Explicit state requests materialize canonical data once; energy-only trajectories keep device-owned state. The preexisting precision-aware metric retraction is retained.

For the terminal physical correction decision, let H_off contain the unequal-occupation blocks of H=C^T F[P] C. The repaired certificate computes

\[
B=SC H_{\mathrm{off}},\qquad
\eta=\max_{\mu,\,b\in\{o,v\}}\|B_{\mu,b}\|_2.
\]

Each occupation-block row norm is invariant under rotations within its block and bounds every corresponding canonical residual component in exact arithmetic. The occupied and virtual norms are kept separate, avoiding an unnecessary combination of errors from disjoint output columns. The internal trigger remains 1.8e-5; the final independent all-column gate remains 2e-5. SCF stopping thresholds, Jacobi budgets and the four-correction terminal cap are unchanged.

A speculative checkpoint formerly wrote the density into a still-live DIIS error-history plane. The guarded GPU snapshot now writes only for a stopped, nonempty, converged, error-free generation. New-generation validity is reset before history is reused.

The later retained-SC experiment introduced another lifetime error: it wrote the low half of an old SC product into `sorted_vectors`, which still held the previous accepted secant tangent. Its retained SC also preceded the coefficient retraction. The final code removes that snapshot, refreshes SC from the current coefficients, and keeps secant history bitwise intact. A red-to-green regression with populated secant history, a nonidentity metric and NaN-initialized scratch independently verifies this behavior.

The refreshed SC remains valid through the immediate quality check. `encode_terminal_quality_from_stationarity` reuses it, removing exactly one duplicate cubic metric multiplication per terminal correction. Its lifetime is explicitly documented and tested through downstream orthogonality and particle-count reductions. Detailed derivations and ownership constraints are in `DESIGN.md`.

## Numerical and software verification

The final maintained library run passes **1,283 tests**, with **zero failures and five existing ignored audits**. The serialized partition takes 48.372 s within its unchanged 55 s cap; its slowest test takes 6.986 s within the unchanged 8 s per-test cap. The CPU partition takes 7.528 s. Five TB doctests, 123 sTDA tests and all-target/all-feature Cargo checking pass; the three existing sTDA ignores remain.

The final frozen binary passes all 40 independent physical observations over fresh, runtime-restart, device-restart and six-update geometry lifecycles at both AO sizes:

| Quantity | Maximum observed | Acceptance limit |
|---|---:|---:|
| 792-AO all-column raw-Fock residual | 1.377457154e-5 | 2e-5 |
| 1024-AO all-column raw-Fock residual | 1.116439938e-5 | 2e-5 |
| Full overlap-metric defect | 4.210594760e-7 | 2e-6 |
| Density-projector discrepancy | 2.145936620e-7 | 2e-6 |
| Particle-count error | 2.423838964e-6 | 5e-5 |
| Independent fixed-density total-energy difference, Eh | 9.133273124e-6 | 2e-5 |

The separately executed timing campaign has 24 GPU timing processes, six CPU reference processes, 128 GPU timing observations and 32 CPU timing observations. All 52 audited candidate warm observations create zero new GPU buffers, pipelines or devices. The 24 exact-trajectory prefix audits request canonical output only after the last energy operation and require the entire energy/cycle signature to equal the corresponding uninstrumented prefix. All pass, including repeated-state queries with zero additional readback. Thus materializing diagnostics and exact energy-only trajectories are audited separately.

Independent total-energy errors against the converged CPU controls stay within 5e-5 Eh. Fresh SCF cycles match CPU at 17 for 792 AOs and 23 for 1024 AOs. Geometry and restart cycles can still differ from CPU; this is retained in the raw records and remains a performance target.

## New benchmark results

Host: Apple M4 Max, 16 logical CPUs, 128 GiB memory, macOS 27.0 build 26A5421a, native arm64. Project toolchain: rustc 1.100.0-nightly (908501772, 2026-08-30), LLVM 23.1.0. Release-LTO build, serialized reversed A/B process orders. CPU controls use one thread. Recorded controls include TB_THREADS=1, RAYON_NUM_THREADS=1, OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1 and VECLIB_MAXIMUM_THREADS=1.

The fixtures are `bench_data/caffeine12_dense.xyz` and `bench_data/caffeine15_h2_17_1024ao.xyz`, with fixture hashes pinned in every measurement. Runtime-fresh uses three observations, device-restart six, and geometry-update one initial state plus six 0.002-displacement updates. Medians exclude the initial observation. Peak RSS is the maximum whole-process value over the two process orders, including startup; it is distinct from warm GPU buffer allocation telemetry.

| AOs | Lifecycle | CPU median, ms | Historical GPU, ms | Repaired GPU, ms | GPU change | CPU/GPU ratio | Historical RSS, MiB | Repaired RSS, MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 792 | Runtime fresh state | 3899.002 | 1777.637 | 1812.397 | +1.96% | 2.15x | 249.97 | 250.28 |
| 792 | Device restart | 734.810 | 185.723 | 188.419 | +1.45% | 3.90x | 251.03 | 249.75 |
| 792 | Geometry update | 1253.842 | 487.490 | 571.877 | +17.31% | 2.19x | 339.47 | 368.94 |
| 1024 | Runtime fresh state | 11416.037 | 3940.946 | 3955.064 | +0.36% | 2.89x | 387.50 | 386.84 |
| 1024 | Device restart | 1765.704 | 273.941 | 281.473 | +2.75% | 6.27x | 388.12 | 386.80 |
| 1024 | Geometry update | 2641.523 | 787.412 | 915.005 | +16.20% | 2.89x | 554.64 | 548.08 |

Across the complete six-update geometry sequence, overhead is **20.76% and 21.00% at 792 AOs**, and **14.66% and 14.39% at 1024 AOs** in the two process orders. The 792-AO peak RSS increases by 29.47 MiB, while 1024-AO geometry peak RSS decreases by 6.56 MiB. Neither a uniform RSS improvement nor a statistically established general speedup is claimed. The timing sample sizes and full sequences are preserved.

The historical GPU baseline is `terminal-final2`, binary SHA-256 `c187bc5dbc5b3ae79a261614435acb6cad79d551723299aef6d95fcedb83b3ea`. It previously failed seven of 40 full-column canonical residual observations. These comparisons expose the cost of the stronger output contract; they do not establish equal accuracy of the baseline and candidate.

## Cleanup and evidence

Unused production shader `spectral_terminal_row_bound.wgsl`, stale `ROW_STATUS.txt`, and the hard-coded failed row-release verifier are archived under `history/`; the old verifier has a `.txt` suffix and is outside maintained entry points. Failed experiments and execution incidents are preserved for attribution.

`campaign.py` now requires all expected rows before reporting complete success, verifies nonempty observation coverage, convergence, finite numbers, binary/fixture provenance, and the exact command and controls of prefix audits. `verify_release.py` independently checks all completed numerical gates, test counts, medians, reversed signatures, prefix identities, resource counts and source hashes. A partial campaign cannot satisfy release acceptance.

The verified final binary is `target/gpu-native-memory-canonical-final`:

```text
binary SHA-256: 19166bffaa05cad4b4a39d63421cc6840e3bef93ea95c179ea6a3ae60abfdc9a
source archive: target/gpu-native-memory-canonical-final.zip
archive SHA-256: d488f406842e6657598b0311df3a0598bcb3f7b76e82108f21e00a8ed6c9832a
```

All 1,289 archived runtime/configuration files match the source prepared for integration. The versioned `final-evidence.json.gz` contains the final audit, raw accepted measurements and preserved earlier failures. Its SHA-256 is `aa9516e4f4357643aab5fe936d77cbd9d42ea3e8df5586b61f5f4c0c17cb0467`. Expanded local records include `FINAL_AUDIT.json`, `final-maintained.json`, `final-consumers.json`, `final-physical-summary.json`, and `final-campaign-summary.json`. Raw JSON and frozen build caches remain ignored on disk for reproducibility.

## Reproduction

Run commands from the repository root, serially. The build label must be unused, or reuse an already verified immutable build and its matching evidence.

```text
python3 benchmarks/gxtb-fast-regression.py --evidence benchmarks/gpu-canonical-20260910/recheck-maintained.json
python3 benchmarks/gpu-native-memory.py build canonical-recheck
python3 benchmarks/gpu-canonical-20260910/physical.py recheck-physical --build canonical-recheck
python3 benchmarks/gpu-canonical-20260910/campaign.py recheck-campaign --build canonical-recheck --audit
cargo test --offline -p tb --doc --features webgpu
cargo test --offline -p stda --all-features -- --test-threads=1
cargo check --offline -p tb -p stda -p tb-cli --all-features --all-targets
python3 benchmarks/gpu-canonical-20260910/verify_release.py
```

The last command audits the frozen final acceptance records by default; it performs no Git operations and launches no benchmarks. Regenerating a new full release additionally requires matching maintained and consumer records. Recorded benchmark data can be inspected after checkout by decoding the gzip JSON evidence bundle. The frozen executables and source zip are local build artifacts, and their hashes permit independent identity verification.

## Remaining scope

The numerical failure and ownership defects are resolved within this acceptance matrix. Remaining work is reducing terminal physical-Fock rebuilds and geometry-cycle variability, establishing consistent peak-RSS reduction, expanding chemical/conditioning coverage, and testing additional GPU vendors. Optional external OpenBLAS/LAPACK linking was not part of the validated native path; no claim is made that its historical `dsyevd_` issue is repaired. These limits remain visible rather than being converted into passing gates.

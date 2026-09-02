# Resident g-xTB AO-size overhead sequence

Date: 2026-09-02

## Scope

This report records the requested optimization sequence

\[
R4 \rightarrow R5 \rightarrow R7 \rightarrow R6 \rightarrow R8,
\]

with a measured CPU/WebGPU crossover guardrail developed in parallel. All work was performed on one integration branch from commit `26319dba`. A candidate entered production only after numerical, convergence, wall-time, telemetry, and resident-set-size gates.

The accepted implementation commits are:

| Commit | Decision |
| --- | --- |
| `dea2e515` | R4: opt-in resident GPU stage timestamps |
| `f02d84cc` | R6: SYGVD congruence panel width 128 |
| `ebeead93` | R8: bounded KFOCK matrix workgroup specialization |
| `00ce6535` | explicit measured CPU/WebGPU crossover policy |

R5 required no source change. R7 was measured and rejected.

## Acceptance protocol

For each production candidate and every measured AO dimension:

\[
\left|\Delta E\right| \le 2\times 10^{-5}\ E_{\mathrm h},
\]

SCF cycle count could not increase, wall time could not regress by more than 0.5%, and peak RSS could not increase by more than 5%. Structural kernel changes also had to improve at least two representative dimensions by 0.5% or more. Submission, hard-wait, upload, and readback counts could not increase without a measured total-time benefit.

Measurements used release-LTO binaries, offline Cargo builds, `RAYON_NUM_THREADS=12`, warm medians excluding repetition zero, balanced execution order, and process-level maximum RSS from `/usr/bin/time -l`.

## R4 — stage-resolved GPU timestamps

R4 adds opt-in timestamp-query instrumentation under `TB_DEBUG_WEBGPU_STAGE_TIMESTAMPS`. The normal production command stream remains unchanged when the variable is absent. When enabled, the complete resident macrocycle is divided into seven timestamped compute passes:

1. initial Mulliken projection;
2. potential and base Fock construction;
3. KFOCK coefficient construction;
4. KFOCK;
5. DIIS;
6. occupied-subspace update;
7. post-update Mulliken projection.

The query set is resolved into the existing terminal readback transaction. The instrumented test therefore retains one submission and one hard wait. Both normal and timestamp modes passed the complete-resident macrocycle test. The diagnostic is accepted because its disabled path has no production resource or command-stream overhead.

Evidence: `target/assistant_exec/resident_overhead_sequence_20260902/r4-tests/summary.json`.

## R5 — convergence-semantic parity

The production resident policy currently uses the maintained generation graph as its compatibility execution backend. Direct comparison at 66, 132, and 198 AOs established exact equality for energy, SCF cycles, submissions, dispatches, hard waits, uploads, and readbacks. The compatibility-generation counter has no numerical role, and removing it produced no resolvable timing change. R5 is therefore recorded as `verified_no_code_change`.

Evidence: `target/assistant_exec/resident_overhead_sequence_20260902/r5-semantic-parity/decision.json`.

## R7 — tile-local KFOCK fusion

R7 fused the tiled \(SPS=(PS)^{\mathsf T}S\) producer with two cluster consumers and moved an independent invariant product into an existing source-vector dispatch. Direct KFOCK parity and SCF cycle counts were preserved, and the GPU KFOCK route removed one dispatch per generation.

| AO | baseline / ms | R7 / ms | change | baseline dispatches | R7 dispatches |
| --- | --- | --- | --- | --- | --- |
| 66 | 15.559 | 15.591 | -0.203% | 240 | 225 |
| 132 | 42.421 | 42.651 | -0.544% | 256 | 240 |
| 198 | 105.218 | 105.379 | -0.153% | 272 | 255 |
| 396 | 576.229 | 577.234 | -0.175% | 153 | 153 |

The 132-AO case exceeded the 0.5% wall-time gate and the 5% RSS gate. The candidate was fully reverted.

The result shows that dispatch elimination has value only when fusion also reduces memory traversal or arithmetic. Expanding an AO-sized dispatch to \(N^2\) invocations to absorb independent work raised the launch-wide work footprint enough to erase the structural saving.

Evidence: `target/assistant_exec/resident_overhead_sequence_20260902/r7-benchmark/decision.json`.

## R6 — blocked generalized eigensolver

### Alternative solver rejection

The maintained `sygvr`/MRRR route was substantially slower than `sygvd` at every completed dimension and changed the SCF cycle count at 132 and 198 AOs. Remaining repetitions were terminated after multiple hard gate violations. `sygvd` remains the production generalized solver.

Evidence: `target/assistant_exec/resident_overhead_sequence_20260902/r6-solver-tournament/decision.json`.

### Accepted SYGVD panel reduction

The congruence transformation panel width was tested at 128, 192, and 256. Width 192 was the baseline; width 128 passed every gate.

| AO | panel 192 / ms | panel 128 / ms | change | cycles equal | ΔE / Eh |
| --- | --- | --- | --- | --- | --- |
| 66 | 15.310 | 15.339 | -0.193% | yes | 0.000e+00 |
| 132 | 42.376 | 42.426 | -0.119% | yes | 0.000e+00 |
| 198 | 104.905 | 101.775 | 2.984% | yes | 2.274e-12 |
| 264 | 205.904 | 203.128 | 1.348% | yes | 0.000e+00 |
| 330 | 360.648 | 357.554 | 0.858% | yes | 0.000e+00 |
| 396 | 578.293 | 570.128 | 1.412% | yes | 0.000e+00 |

The direct congruence, residual, and orthonormality tests passed. Width 128 reduces the retained zero-triangle work while keeping each panel large enough for the existing matrix kernels.

Evidence:

- `target/assistant_exec/resident_overhead_sequence_20260902/r6-panel-tournament/summary.json`
- `target/assistant_exec/resident_overhead_sequence_20260902/r6-accepted-gate/summary.json`

## R8 — dimension-specialized KFOCK matrix workgroups

Three arithmetic-equivalent \(16\times16\) tiled square-matrix kernels were compared:

- `8×8`: 64 threads, four outputs per thread;
- `16×8`: 128 threads, two outputs per thread;
- `16×16`: 256 threads, one output per thread.

All variants retain the same depth-order FMA sequence. The isolated release-LTO kernel measurements were:

| N | 8×8 / ms | 16×8 / ms | 16×16 / ms |
| --- | --- | --- | --- |
| 66 | 0.032903 | 0.032851 | 0.032812 |
| 96 | 0.032993 | 0.032806 | 0.032780 |
| 132 | 0.036176 | 0.034406 | 0.034648 |
| 198 | 0.047520 | 0.039071 | 0.050781 |
| 256 | 0.062017 | 0.056476 | 0.077670 |

The first unbounded selector regressed at 396 AOs and was rejected. The accepted bounded selector is:

\[
K(N)=
\begin{cases}
16\times16, & 0\le N\le 96,\\
16\times8, & 97\le N\le 256,\\
8\times8, & N\ge 257.
\end{cases}
\]

End-to-end results relative to accepted R6 were:

| AO | R6 / ms | R8 bounded / ms | change | cycles equal | ΔE / Eh |
| --- | --- | --- | --- | --- | --- |
| 66 | 15.448 | 15.185 | 1.700% | yes | 0.000e+00 |
| 132 | 42.328 | 41.859 | 1.108% | yes | 0.000e+00 |
| 198 | 101.722 | 101.260 | 0.454% | yes | 0.000e+00 |
| 264 | 205.149 | 204.817 | 0.162% | yes | 0.000e+00 |
| 330 | 357.603 | 358.265 | -0.185% | yes | 0.000e+00 |
| 396 | 574.662 | 575.168 | -0.088% | yes | 0.000e+00 |

Bitwise matrix parity passed at \(N=31,66,96,132,198,256\). Direct KFOCK CPU-reference parity, WGSL registry validation, selector-boundary tests, and the complete resident macrocycle test also passed.

A single 198-AO process initially exceeded the RSS gate. An independent nine-pair confirmation measured:

| Metric | R6 | bounded R8 |
| --- | ---: | ---: |
| median RSS | 77.55 MiB | 74.56 MiB |
| maximum RSS | 90.86 MiB | 90.20 MiB |
| median wall time | 101.749 ms | 101.114 ms |

Evidence:

- `target/assistant_exec/resident_overhead_sequence_20260902/r8-microbenchmark/summary.json`
- `target/assistant_exec/resident_overhead_sequence_20260902/r8-bounded-benchmark/decision.json`
- `target/assistant_exec/resident_overhead_sequence_20260902/r8-rss-confirmation/summary.json`
- `target/assistant_exec/resident_overhead_sequence_20260902/r8-final-gate/summary.json`

## Measured CPU/WebGPU crossover guardrail

The final R6+R8 binary was measured with CPU f64 and the generation pipeline in five balanced blocks.

| AO | CPU / ms | pipeline / ms | winner | winner margin |
| --- | --- | --- | --- | --- |
| 66 | 7.843 | 15.097 | CPU | 92.496% |
| 132 | 40.562 | 41.783 | CPU | 3.009% |
| 198 | 96.374 | 101.369 | CPU | 5.184% |
| 264 | 210.532 | 203.178 | generation pipeline | 3.493% |
| 330 | 364.712 | 355.140 | generation pipeline | 2.625% |
| 396 | 585.285 | 570.987 | generation pipeline | 2.443% |

The smallest stable measured GPU win is 264 AOs. The public threshold is therefore

\[
N_{\mathrm{AO}}^{\mathrm{crossover}}=264.
\]

The explicit `MeasuredCrossover` policy resolves before any WebGPU resource acquisition:

\[
N_{\mathrm{AO}}<264 \Rightarrow \text{CPU f64},
\qquad
N_{\mathrm{AO}}\ge264 \Rightarrow \text{WebGPU generation pipeline}.
\]

Released defaults and all existing explicit policies remain unchanged. `ScfExecutionPolicy::gxtb_measured_crossover()` provides the opt-in guardrail. The threshold is a pinned measurement for the validated platform and workload family; callers can retain explicit policies for other hardware or lifecycle regimes.

A same-binary route-equivalence tournament showed exact equality in energy, SCF cycles, submissions, dispatches, waits, uploads, and readbacks. Median crossover/explicit timing ratios at 66–396 AOs were 0.999009, 0.997968, 0.999937, 0.999055, 1.000080, 0.998167.

Evidence:

- `target/assistant_exec/resident_overhead_sequence_20260902/crossover-final/summary.json`
- `target/assistant_exec/resident_overhead_sequence_20260902/crossover-tests/summary.json`
- `target/assistant_exec/resident_overhead_sequence_20260902/crossover-route-gate/summary.json`

## Cumulative production result

The pre-R6/R8 pipeline binary and the final accepted pipeline binary were preserved and compared in five balanced blocks.

| AO | start / ms | final / ms | reduction | dispatches | cycles equal | ΔE / Eh | max RSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 66 | 15.874 | 15.082 | 4.988% | 240 | yes | 0.000e+00 | 38.73→37.16 |
| 132 | 42.373 | 41.855 | 1.223% | 256 | yes | 0.000e+00 | 58.08→54.31 |
| 198 | 105.432 | 101.577 | 3.656% | 272 | yes | 2.274e-12 | 90.56→79.42 |
| 264 | 207.731 | 205.709 | 0.974% | 153 | yes | 0.000e+00 | 136.05→135.02 |
| 330 | 365.507 | 363.816 | 0.463% | 153 | yes | 0.000e+00 | 188.95→185.14 |
| 396 | 585.486 | 576.426 | 1.547% | 153 | yes | 0.000e+00 | 238.00→237.69 |

The final pipeline is faster at every measured AO size. Dispatch counts are unchanged, locating the improvement in arithmetic blocking, workgroup occupancy, and memory locality rather than host-side launch reduction.

## Structured proof of acceptance

**〈1〉 Theorem.** The accepted sequence reduces measured g-xTB overhead across the tested AO-size range while preserving the released numerical and convergence contracts.

**〈2〉1.** R4 changes production execution only when an explicit diagnostic environment variable is present. Its normal and instrumented tests retain one submission and one hard wait.

**〈2〉2.** R5 establishes exact production resident/generation semantic equality at all resident-eligible benchmark dimensions.

**〈2〉3.** R7 violates the wall-time and RSS gates and is absent from the accepted source tree.

**〈2〉4.** R6 panel width 128 preserves residual, orthonormality, energy, and SCF-cycle behavior and improves the 198–396 AO region while staying inside the small-size regression bound.

**〈2〉5.** R8 preserves bitwise matrix products, direct KFOCK parity, complete-macrocycle behavior, and the large-size baseline route. It improves small and medium KFOCK matrix work.

**〈2〉6.** The cumulative preserved-binary comparison reports reductions at every measured dimension, with the largest absolute energy difference equal to \(2.274\times10^{-12}\ E_{\mathrm h}\), far inside the acceptance tolerance.

**〈2〉7.** The opt-in crossover policy selects CPU where CPU is measured faster and WebGPU where the generation pipeline is measured faster, with no material selection overhead.

**〈1〉 Conclusion.** The accepted source changes satisfy the timing, numerical, convergence, telemetry, and RSS requirements across 66–396 AOs. QED.

## Build and test resource record

Representative release-LTO costs from this campaign include:

| Operation | Wall time | Peak RSS |
| --- | ---: | ---: |
| final crossover benchmark build | 64.018 s | 1559.14 MiB |
| crossover boundary test, first link | 107.830 s | 3251.75 MiB |
| cached crossover constructor test | 0.076 s | 56.06 MiB |

All raw logs and machine-readable decisions remain under `target/assistant_exec/resident_overhead_sequence_20260902/`.

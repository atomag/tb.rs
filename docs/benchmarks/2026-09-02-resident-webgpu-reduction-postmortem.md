# Resident WebGPU reduction merge and rejection postmortem

Date: 2026-09-02

Scope: finite, restricted, zero-temperature g-xTB SCF on the native-f32 WebGPU path.

## 1. Merge decision

`main` was fast-forwarded from `e7c2c83f552c1e82516d1c0d0002719b0669db68` to `1851772814988a23626be38c6c2d5dd2b744cba4`.

The retained implementation consists of two commits:

| Commit | Retained contribution |
| --- | --- |
| `c3af72c1aa0a78c3ad3019f151a94e970a8c2f47` | Calculation-owned, resident KFOCK coefficients and removal of repeated coefficient preparation. |
| `1851772814988a23626be38c6c2d5dd2b744cba4` | Resident SCF graph infrastructure, eligibility boundaries, WGSL kernels, telemetry, and standalone single-submit graph tests. |

The production `WebGpuF32ResidentScfRequired` policy has distinct parsing, validation, and session ownership. Its current hook backend is the maintained generation graph. `GxtbScfHooks::uses_generation_graph` includes the resident session and records `compatibility_generations`. The complete resident macrocycle graph is compiled and tested independently. The production hook has no `resident_macrocycle` override at this checkpoint.

This separation is intentional. It preserves the fast production route while retaining the resident graph as validated infrastructure for the next kernel-level reductions.

## 2. Structured acceptance argument

### Claim 1

The two retained commits are suitable for `main`.

#### Proof

1. The merge is a fast-forward. No conflict resolution or history synthesis occurred.
2. `cargo fmt --all -- --check` completed successfully in 2.003 s.
3. The offline release-LTO WebGPU check completed successfully in 18.000 s.
4. The native-f32 WGSL registry test passed.
5. All five `gxtb_resident_scf::tests` passed.
6. Direct KFOCK parity against the CPU reference passed.
7. The standalone complete resident macrocycle test passed and verified one shared state plus one submission.
8. Both resident eligibility tests passed, including rejection of every unsupported boundary.
9. The merged 66-AO production benchmark preserved 14 SCF cycles and the generation-pipeline energy.
10. The resident policy added no warm-time regression relative to the generation pipeline.

Therefore, the retained commits satisfy the correctness and production-speed gates. QED.

### Validation record

| Gate | Result | Wall time | Peak RSS |
| --- | ---: | ---: | ---: |
| Formatting check | pass | 2.003 s | — |
| Offline release-LTO WebGPU check | pass | 18.000 s | — |
| Native-f32 WGSL registry | 1 passed | 122.107 s | — |
| Resident SCF module tests | 5 passed | 0.202 s | — |
| Direct KFOCK parity | 1 passed | 0.202 s | — |
| Complete resident macrocycle, shared state, one submission | 1 passed | 0.120 s | 56.20 MiB |
| Eligible finite restricted request | 1 passed | 0.061 s | 56.08 MiB |
| Unsupported-boundary rejection matrix | 1 passed | 0.058 s | 55.98 MiB |

The monolithic all-library invocation exceeded the remote 600 s wall limit after the targeted GPU gates passed. It produced no test-failure record. The timeout carries no pass status and remains recorded in the validation artifact.

## 3. Merged production benchmark

Protocol: `runtime-fresh`, 66-AO caffeine, 15 observations, warm median excludes repetition zero, release-LTO binary.

| Policy | Warm median | Warm range | SCF cycles | Energy / Eh | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU f64 | 7.758 ms | 7.576–12.345 ms | 14 | -678.4818725989041 | 15.38 MiB |
| Generation pipeline | 15.504 ms | 15.278–15.772 ms | 14 | -678.4818705991539 | 33.97 MiB |
| Resident policy, compatibility backend | 15.444 ms | 15.222–15.957 ms | 14 | -678.4818705991539 | 36.77 MiB |

The absolute CPU/GPU energy difference is

\[
\left|\Delta E\right| = 1.9997502\times 10^{-6}\ E_{\mathrm h}.
\]

The resident-policy warm median is approximately 0.4% lower than the generation-pipeline median in this run. The two routes have identical energy and iteration count because the resident policy currently uses the generation graph as its compatibility backend.

The release-LTO lifecycle benchmark build took 77.428 s and reached 1,558.2 MiB peak RSS.

## 4. Rejected implementations

### 4.1 Owned production macrocycles and projector-refactor branch

The clean branch `5aa6eddddd2fb2a8d0f03576e73791f21986da56` routed the resident policy through owned macrocycles and restored numerical convergence.

Final direct measurement:

| Route | Warm median | SCF cycles | Energy / Eh | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Generation pipeline | 20.421 ms | 14 | -678.4818700480514 | 37.50 MiB |
| Owned resident macrocycles | 97.929 ms | 17 | -678.4818706992288 | 40.17 MiB |

The resident route is 4.80 times slower and requires three additional SCF cycles. Numerical convergence alone is insufficient for production acceptance. This branch was deleted after its benchmark and source inventory were retained as artifacts.

### 4.2 Two-stage small-KFOCK graph

The isolated direct kernel passed numerical parity and reduced one KFOCK evaluation from 12 dispatches to 2. Full-SCF behavior moved in the opposite direction:

| Metric | Baseline resident graph | Two-stage KFOCK |
| --- | ---: | ---: |
| Warm median | 123.155 ms | 393.998 ms |
| SCF cycles | 12 | 29 |
| Dispatches | 480 | 640 |
| Submissions | 1 | 2 |
| Hard waits | 1 | 2 |

The one-workgroup graph serialized the matrix work and changed accumulated f32 error enough to degrade the nonlinear SCF trajectory. The additional 17 cycles multiplied every remaining per-cycle cost.

### 4.3 Full-basis single-workgroup eigensolver

The full-basis solver passed direct spectral parity. Molecular timings showed severe scaling:

| AO dimension | Warm median |
| ---: | ---: |
| 66 | 92.925 ms |
| 132 | 1,458.603 ms |
| 198 | 8,376.673 ms |

For comparison, the maintained generation pipeline measured approximately 15.5 ms, 44.6 ms, and 105.4 ms for the same dimensions in the corresponding campaigns.

The algorithm performs cubic work while exposing approximately one workgroup of parallelism. Increasing the matrix dimension raises work rapidly without a corresponding rise in active thread groups. Fixed-size local arrays and inactive lanes add pressure. The design is useful as a parity oracle and unsuitable as the production eigensolver.

### 4.4 Dispatch-count reductions without compute reduction

Several graph variants reduced dispatch bookkeeping while leaving queue execution dominant:

| Candidate, 66 AO | Warm median | SCF cycles |
| --- | ---: | ---: |
| One-pass chunk | 79.020 ms | 15 |
| Fused pass | 91.169 ms | 15 |
| Direct-dispatch probe | 91.022 ms | 15 |
| Nine-stage KFOCK | 102.523 ms | 17 |

These results show that dispatch count is a diagnostic variable rather than the optimization objective. A smaller dispatch count can coexist with lower occupancy, more arithmetic, worse memory locality, or extra SCF cycles.

### 4.5 Jacobi sweep reduction

Four Jacobi sweeps produced approximately 1,823 ms wall time and reached the 250-cycle limit. Eight or more sweeps clustered near 123.25 ms with stable convergence in the scratch graph. Reducing solver work below the convergence threshold increases total work through the outer SCF recurrence.

### 4.6 CPU f64 polish

An eight-cycle CPU polish corrected the f32 resident energy. It added approximately 17 ms for 132 AOs and 45 ms for 198 AOs after resident runs that already required approximately 1.45 s and 8.4 s. CPU polish remains useful for diagnosis and controlled fallback. It does not address the queue-compute bottleneck.

### 4.7 Cross-branch adapter overlays

Adapter tournaments copied partial source sets between divergent branches. Several attempts failed because shader modules, trait methods, D4 preparation, telemetry fields, or public API changes were outside the selected dependency closure. No candidate received an accepted production decision.

The lesson is procedural: future candidates should start from current `main`, land as narrow commits, and carry their source dependencies plus direct tests in the same branch.

## 5. Failure model

For a calculation with \(m\) SCF cycles, use the decomposition

\[
T_{\mathrm{total}}
=
T_{\mathrm{setup}}
+T_{\mathrm{submission}}
+mT_{\mathrm{cycle}}
+T_{\mathrm{terminal}}.
\]

The experiments support five conclusions.

1. The accepted compatibility route has already reduced host-side lifecycle overhead to a small fraction of warm time.
2. The dominant scratch-resident cost is GPU queue execution inside \(T_{\mathrm{cycle}}\).
3. A change in SCF cycles \(m\) has multiplicative impact across all cycle kernels.
4. Whole-matrix one-workgroup kernels reduce launch count while collapsing parallelism.
5. f32 accumulation order is part of the convergence algorithm. Direct kernel parity at a loose local tolerance does not guarantee an unchanged SCF trajectory.

For the owned-macrocycle branch,

\[
\frac{T_{\mathrm{resident}}}{T_{\mathrm{pipeline}}}
=
\frac{97.929}{20.421}
\approx 4.80.
\]

The cycle-count ratio is \(17/14\approx1.21\); the remaining factor comes from a substantially more expensive resident cycle. Both terms require correction before production wiring.

## 6. Next reductions

### R4. Add stage-resolved GPU timestamps

Instrument potential construction, KFOCK, DIIS, spectral solve, density/xmat construction, Mulliken projection, and terminal copies with timestamp queries. Host `wait_ms` aggregates all queue work and cannot rank kernels precisely. This instrumentation should remain benchmark-only until its overhead is quantified.

Expected result: an exact per-stage queue-time budget for 66, 132, 198, and 396 AOs.

### R5. Make resident SCF convergence semantically identical to the maintained pipeline

Reproduce the maintained full-Fock DIIS residual, normalization, history admission, level-shift schedule, and release criteria in the device graph. Compare every cycle against a deterministic pipeline trace.

Acceptance condition: identical cycle count on the benchmark matrix and no energy drift above \(2\times10^{-5}\ E_{\mathrm h}\).

This reduction has multiplicative value because every avoided SCF cycle removes one execution of all resident kernels.

### R6. Replace the single-workgroup spectral solver with a blocked multi-workgroup solver

Use a tiled symmetric eigensolver with many active workgroups. Candidate designs include blocked Jacobi with tile-pair sweeps and a tiled Householder-to-tridiagonal path followed by the existing pure-Rust tridiagonal algorithms where transfer economics permit it. The GPU design must preserve symmetry, use coalesced tiles, and avoid global full-matrix barriers inside one workgroup.

Acceptance condition: direct residual and orthogonality parity, equal SCF cycles, and a warm-time improvement at 132 and 198 AOs with no 66-AO regression.

### R7. Fuse KFOCK locally within tiles

Fuse producer-consumer operations only when a tile can remain in workgroup memory. Retain many workgroups across the matrix. Avoid a graph that assigns the complete KFOCK contraction to one workgroup.

Candidate unit: one output tile per workgroup with static coefficient panels reused across charge and rotational response terms. Accumulate with a stable pairwise order or compensated partial sums.

Acceptance condition: unchanged full-SCF cycles and at least a 10% KFOCK timestamp reduction.

### R8. Introduce dimension-specialized kernels

Compile shape classes such as \(N\le64\), \(N\le96\), \(N\le128\), \(N\le192\), and \(N\le256\). Each class should use exact workgroup-memory bounds and dispatch geometry. Persistent pipeline caching amortizes the additional compilation.

Expected result: fewer inactive lanes, lower local-memory pressure, and improved occupancy without changing arithmetic.

### R9. Keep the wavefunction resident across geometry steps and materialize lazily

For geometry optimization and molecular dynamics, preserve coefficient, density, weighted-density, DIIS, and Mulliken buffers across calls with unchanged topology. Read back scalar convergence and energy eagerly. Materialize full matrices only when a caller requests host-visible results or when topology changes.

Expected result: lower terminal copy cost and lower setup cost across trajectories. This reduction is most relevant after the resident cycle itself reaches competitive queue time.

### R10. Add an evidence-based crossover router

The 66-AO CPU path is approximately twice as fast as the current GPU generation path. Benchmark CPU, generation pipeline, and future resident kernels over a dimension and reuse grid. Select the route from an immutable measured policy table keyed by AO range, topology reuse, and supported SCF features.

This router protects small systems from GPU launch overhead and preserves GPU acceleration where arithmetic intensity is sufficient.

### R11. Compact control and terminal transfers

Pack convergence status, cycle count, energy components, gap, and residual norms into one aligned control block. Reuse one mapped staging buffer. Copy coefficient, density, and weighted-density ranges independently so unused public outputs incur no transfer.

This is lower priority than R5–R7 because the large scratch measurements are queue-compute dominated.

## 7. Acceptance protocol for future candidates

Each candidate starts from current `main` and is evaluated independently.

\[
R_t = \frac{t_{\mathrm{candidate}}}{t_{\mathrm{baseline}}},
\qquad
R_{\mathrm{RSS}} = \frac{M_{\mathrm{candidate}}}{M_{\mathrm{baseline}}}.
\]

Required gates:

1. Formatting, offline release-LTO check, WGSL registry, direct kernel parity, and relevant SCF integration tests pass.
2. Absolute energy change is at most \(2\times10^{-5}\ E_{\mathrm h}\).
3. SCF cycle count does not increase on any acceptance case.
4. No benchmark dimension has \(R_t>1.005\).
5. A structural kernel replacement must show a measurable aggregate improvement; target \(R_t\le0.995\) on at least two representative dimensions.
6. Peak RSS remains within 5% unless a larger allocation yields a separately demonstrated wall-time benefit.
7. Submissions, hard waits, uploads, and readbacks do not increase without a measured net benefit.
8. Report medians, dispersion, energy, cycle count, telemetry, and peak RSS directly.

## 8. Cleanup result

Fifteen resident-reduction campaign worktrees were removed, including all dirty scratch implementations and detached benchmark checkouts. Fourteen rejected, backup, scratch, temporary, or now-redundant local branch references were deleted.

The remaining local branches and worktrees are:

| Branch | Worktree |
| --- | --- |
| `main` | `target/worktrees/resident-main` |
| `refactor/phased-architecture-migration` | primary checkout |

The primary checkout and its unrelated dirty state were preserved exactly. Benchmark logs and pre-cleanup inventories remain under `target/assistant_exec/resident_merge_cleanup_20260902/`. No remote push was performed.

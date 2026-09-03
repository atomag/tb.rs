# g-xTB WebGPU prediction-first experiment ledger

Date: 2026-08-29

## Purpose

Every optimization experiment in this workstream starts with a falsifiable expectation. A run is accepted only after the observed structural counters, numerical behavior, and timing are compared with the recorded expectation. A mismatch opens a diagnosis entry before another implementation or benchmark run.

The ordering is:

1. state the mechanism;
2. predict structural counter changes;
3. predict a timing interval and the systems on which it should apply;
4. state numerical invariants and tolerances;
5. run the experiment;
6. compare observation with prediction;
7. explain and correct any mismatch;
8. rerun the same frozen protocol.

Performance alone cannot accept a change. Numerical agreement alone cannot establish that the intended pipeline was exercised.

## Frozen systems and baseline

The primary finite-system panel is:

| Label | AO dimension | Spin channels | Role |
|---|---:|---:|---|
| caffeine | 66 | 1 | small closed-shell latency case |
| Cu(acac)2 | 79 | 2 | small unrestricted latency case |
| caffeine6 | 396 | 1 | large eigensolver and KFOCK case |

The pre-change warm SCF observations are:

| System | WebGPU SCF loop | CPU-f64 SCF loop | WebGPU cycles | Dominant observed cost |
|---|---:|---:|---:|---|
| caffeine | 23.716 ms | 8.108 ms | 14 | three host/device bridge boundaries |
| Cu(acac)2 | 29.994 ms | 17.016 ms | 11 | three host/device bridge boundaries |
| caffeine6 | 682.192 ms | 604.307 ms | 18 | CPU eigensolver and CPU KFOCK |

The current bridge topology has, per ordinary SCF macrocycle:

| Counter | Current value |
|---|---:|
| blocking readback boundaries | 3 |
| queue submissions | 6 |
| AO-square readbacks | 2 |
| compact potential readbacks | 1 |
| temporary readback staging allocations | 3 |

The numerical reference for each candidate is the immediately preceding accepted implementation under the same execution policy. CPU-f64 remains the independent high-precision audit.

## Common measurement protocol

Each performance case uses:

- a release build from a recorded executable SHA-256;
- `RAYON_NUM_THREADS=8`;
- `OMP_NUM_THREADS=8`;
- `VECLIB_MAXIMUM_THREADS=8` on macOS;
- one cold process observation followed by at least five warm observations;
- median and median absolute deviation for wall time;
- SCF bucket timings, submission/readback counters, and byte counts;
- final energy, SCF iteration count, electron-count error, orthogonality error, density RMS, and Fock-error RMS;
- analytical-gradient comparison for the gradient panel;
- separate latency and throughput reports for batching.

A timing result is rejected as inconclusive when the median absolute deviation exceeds 10% of the median or when thermal/power state changes are visible across the sample.

## Numerical gates

Unless a phase states a tighter gate, the following limits apply:

| Quantity | Gate |
|---|---:|
| convergence state | identical |
| final energy versus preceding accepted WebGPU route | <= 1.0e-5 Eh |
| final energy versus CPU-f64 audit | <= 1.0e-3 Eh |
| SCF iteration count | no increase greater than 1 |
| electron-count error | <= 2.0e-5 electrons |
| `max_abs(C^T S C - I)` | <= 2.0e-4 |
| density RMS versus preceding route | <= 2.0e-4 |
| analytical gradient versus preceding route | max component <= 2.0e-4 Eh/bohr |
| analytical gradient versus CPU-f64 audit | max component <= 2.0e-3 Eh/bohr |
| finite values | required for every reported state |

A trajectory-sensitive change also records cycle-by-cycle energy, density RMS, gap, and DIIS coefficients.

## Experiment P0: acceptance instrumentation

### Mechanism

Add telemetry for submissions, dispatches, hard waits, upload calls/bytes, readback calls/bytes, staging allocations, encode time, wait time, and decode time. Add a machine-readable result record containing the prediction and comparison verdict.

### Prediction

Instrumentation disabled: wall-time difference within +/-1%.

Instrumentation enabled: wall-time increase below 3% for caffeine6 and below 7% for caffeine/Cu(acac)2.

The current structural counts should reproduce three hard waits and six submissions per macrocycle.

### Mismatch diagnosis

- Counter mismatch: identify uninstrumented submission/readback sites before performance work.
- Disabled-mode slowdown: remove branches or atomics from the hot path.
- Enabled-mode slowdown above the interval: buffer telemetry locally and aggregate after SCF.

## Experiment P1: lifetime, session updates, and benchmark modes

### Mechanism

Retain the WebGPU instance, adapter, device, queue, and compiled pipelines independently of calculation-resident buffers. Add a public same-topology geometry update on `PreparedCalculation`. Benchmark four distinct modes:

1. calculator reuse with a new runtime and fresh wavefunction;
2. persistent runtime with a fresh wavefunction;
3. persistent runtime with a compatible SCF restart;
4. persistent runtime across a same-topology geometry update.

### Prediction

Structural:

- device requests after the first persistent-runtime run: 0;
- pipeline compilations after warm-up: 0;
- same-topology geometry update retains shared device and pipelines;
- a changed topology invalidates calculation-resident buffers explicitly.

Timing:

| System | Persistent-runtime preparation expectation |
|---|---:|
| caffeine | <= 1.0 ms after warm-up |
| Cu(acac)2 | <= 1.5 ms after warm-up |
| caffeine6 | <= 10 ms after warm-up |

A fresh-wavefunction persistent-runtime run should preserve the cold SCF iteration count within one cycle. A restart run is expected to converge in 1-4 cycles for an unchanged geometry.

### Mismatch diagnosis

- Device/pipeline recreation: lifetime ownership remains coupled to the calculation session.
- Preparation above interval with zero device/pipeline creation: inspect geometry component rebuilding and cache identity.
- Changed iteration count in fresh-state mode: wavefunction state leaked across benchmark modes.
- Geometry update energy mismatch: calculator/prepared-component invalidation is incomplete.

## Recorded result: P1 compile and ownership-isolation gate

Prediction recorded before execution:

- formatting and compilation succeed;
- two native blocking contexts have one shared device/pipeline identity;
- calculation-resident projector, potential, and Fock resources remain distinct;
- both geometry-update contract tests pass;
- the four-mode lifecycle benchmark builds in release mode.

Observation:

- `cargo fmt --all`: passed;
- shared lifetime test: 1 passed, 0 failed;
- geometry-update tests: 2 passed, 0 failed;
- `gxtb-gpu-lifecycle-bench` release build: passed;
- only pre-existing algebra dead-code warnings were emitted.

Verdict: **matched**.

The P1 timing experiment remains separate. Its pre-recorded timing and iteration expectations below are unchanged.

## Recorded mismatch: P1 chained restart protocol

Initial observation:

- shared device and pipeline reuse matched;
- persistent fresh-state preparation medians were 0.259 ms (caffeine), 0.396 ms (Cu(acac)2), and 7.247 ms (caffeine6), all inside the predicted bounds;
- fresh-state iteration counts matched calculator-reuse counts exactly;
- caffeine and Cu(acac)2 unchanged-geometry restarts required two cycles;
- one caffeine6 chained restart required five cycles, outside the predicted 1-4 range.

Diagnosis:

The benchmark reused the wavefunction produced by each warm restart as the input to the next repetition. The f32 path produced accepted energies differing at approximately the 1e-6 Eh scale, so each repetition had a different initial electronic state. This tested cumulative restart-state evolution in addition to runtime reuse.

Correction before rerun:

- freeze the first accepted wavefunction;
- restore that same wavefunction before every warm repetition;
- retain the same `SinglepointExecutionRuntime` and shared WebGPU device;
- keep the original 1-4 cycle expectation and add the expectation that all warm restart repetitions have the same iteration count and energy within 1e-10 Eh.

## Accepted result: P1 lifecycle and benchmark isolation

Final executable SHA-256:

```text
caed3b26367033b3580d3b4de478c6ad107e0ee00856649e45fee562c670d8bc
```

All automated gates matched.

| System | Persistent fresh preparation median | Fresh cycles | Frozen restart cycles |
|---|---:|---:|---:|
| caffeine | 0.282 ms | 14 | 2 |
| Cu(acac)2 | 0.420 ms | 11 | 2 |
| caffeine6 | 7.128 ms | 18 | 3 |

Further observations:

- every warm calculation reported zero device requests and zero pipeline compilations;
- fresh-state energies and iteration counts matched calculator-reuse runs exactly;
- frozen restart energies were identical across all repetitions;
- the independent reset geometry-update test matched a freshly rebuilt calculation in convergence state, iteration count, and energy within 1e-12 Eh;
- current structural counters were verified as three hard waits and six submissions per SCF cycle for every system and lifecycle mode;
- same-topology geometry updates retained device/pipeline ownership and converged in 2 cycles for caffeine and Cu(acac)2 and 2-4 cycles for caffeine6;
- geometry-update preparation includes rebuilding geometry-dependent q-vSZP and pre-SCF components and therefore measured 3.509 ms, 3.968 ms, and 27.545 ms, respectively. These costs are separate from same-geometry persistent-runtime preparation.

Verdict: **matched and accepted**.

Raw final records are stored under `target/gxtb_gpu_lifecycle_2026-08-29-final`.

## Experiment P2: fused potential-to-base-Fock hybrid path

### Mechanism

Encode all resident potential passes and the base-Fock pass in one command buffer. Feed potential outputs directly into the Fock assembly graph. Read back only the completed base Fock. Keep density and energy-weighted density on CPU while the CPU eigensolver owns coefficients and occupations.

### Prediction

Structural counters per macrocycle:

| Counter | Current | P2 expected |
|---|---:|---:|
| blocking readback boundaries | 3 | 1 |
| queue submissions | 6 | 2 |
| AO-square readbacks | 2 | 1 |
| compact potential readbacks | 1 | 0 |
| temporary staging allocations | 3 | 0-1 |

Warm SCF-loop intervals:

| System | Expected P2 loop | Expected change |
|---|---:|---:|
| caffeine | 11.5-14.5 ms | 39-52% faster |
| Cu(acac)2 | 18-22 ms | 27-40% faster |
| caffeine6 | 660-675 ms | 1-3% faster |

The phase should strongly benefit the latency cases. The large case has a limited ceiling because CPU eigensolve and KFOCK remain dominant.

Numerical:

- base Fock versus the existing split WebGPU path: max absolute difference <= 3.0e-5 Eh;
- cycle and final-state gates from the common table;
- density and weighted density should match the CPU authoritative path to floating-point roundoff because their CPU implementations are retained.

### Mismatch diagnosis

- Counts remain above expectation: a legacy hook is still dispatching or reading back.
- Small-system speedup below 25% with correct counts: inspect GPU pass duration, command encoding, dynamic packing, and CPU density cost.
- Large-system speedup above 8%: verify identical cycle count and eigensolver path before accepting.
- Numerical Fock mismatch: compare potential buffers before Fock assembly and verify spin/channel packing.

## Experiment P3: CPU KFOCK / GPU base-Fock overlap

### Mechanism

Return an asynchronous base-Fock ticket after submission. Build CPU KFOCK from the same density while the GPU computes Mulliken-dependent potential and base Fock. Join once before Fock DIIS. Use an explicit dimension threshold.

### Prediction

Initial threshold hypothesis: enable overlap for `nao >= 192`; disable it below that value.

For caffeine6, measured CPU KFOCK is about 9.5 ms per cycle. The potential/base-Fock branch is expected to hide 3-6 ms per cycle, producing a 5-12% SCF-loop improvement over P2.

For caffeine and Cu(acac)2, the threshold should keep wall time within +/-2% of P2.

Structural:

- the base-Fock ticket is submitted before CPU KFOCK begins;
- exactly one join occurs before DIIS;
- no additional queue submission or readback is introduced.

### Mismatch diagnosis

- No overlap in a timeline trace: CPU KFOCK starts after ticket wait or command submission is deferred.
- Large-system improvement below 3% with verified overlap: GPU branch is shorter than anticipated, CPU KFOCK has moved, or host scheduling overhead is high.
- Small-system regression: raise the threshold or use an inline sequential branch.
- Numerical mismatch: confirm both branches consume the same density generation and that cache generation tags are preserved.

## Experiment P4: resident Mulliken and GPU KFOCK

### Mechanism

Keep density, compact Mulliken state, potentials, base Fock, and KFOCK intermediates resident. Wire the existing KFOCK WGSL kernels to a typed Rust graph. Validate every kernel boundary against the recovered CPU implementation before enabling the complete graph.

### Prediction

Kernel-level numerical gates:

| Output | Gate versus CPU-f64 converted to f32 |
|---|---:|
| `P*S`, `S*P`, `S*P*S` | max abs <= 3.0e-5 |
| compact Mulliken shell/atom state | max abs <= 3.0e-5 |
| KFOCK matrix | max abs <= 7.5e-5 Eh |
| KFOCK energy | abs <= 2.0e-4 Eh |

Structural:

- no density readback before Mulliken/potential/KFOCK;
- no potential readback;
- KFOCK AO-square intermediates remain resident;
- only an explicitly requested audit maps intermediate buffers.

Timing expectation for caffeine6: KFOCK contribution falls from about 9.5 ms/cycle on CPU to 2-6 ms/cycle on GPU. Combined with overlap/fusion, the SCF loop is expected in the 510-610 ms range if the cycle count is preserved.

Small systems may remain latency-limited; acceptance for them requires no regression greater than 5% in the resident path.

### Mismatch diagnosis

- Correct kernels and weak speedup: inspect matrix layout, workgroup occupancy, repeated buffer creation, and unfused GEMM passes.
- KFOCK mismatch concentrated onsite: inspect one-center vector/scalar-response indexing.
- KFOCK mismatch offsite: inspect pair-static layout, live lambda/gamma state, and transpose conventions.
- Iteration drift with acceptable matrix gate: tighten reductions or accumulation precision.

## Experiment P5: DIIS and eigensolver

### Mechanism

P5a computes the seven-vector DIIS Gram matrix on GPU and retains the CPU-f64 coefficient solve. P5b adds a higher-precision resident coefficient solve after P5a parity. P5c wires the existing `n <= 256` spectral graph into the resident SCF path. P5d introduces an occupied-space block solver boundary for larger systems.

### P5a prediction

- readback extent: at most 8 x 8 scalar values;
- DIIS coefficients versus CPU full-vector Gram: max abs <= 5.0e-5;
- one compact readback boundary remains;
- matrix history stays resident.

P5a should improve transfer volume and is expected to change small-system wall time by -5% to +2%. Its main value is closing the resident data graph safely.

### P5b prediction

A compensated/double-single Gram and refined solve should reduce coefficient error below 5.0e-7 and preserve the exact recovered cycle schedule: cycle 1 identity, cycles 2-3 damping 0.2, history from cycle 3, DIIS from cycle 4, seven vectors.

### P5c prediction

For caffeine and Cu(acac)2, a fully resident spectral cycle should remove the CPU eigensolver boundary. Target warm-loop intervals:

| System | Expected P5c loop |
|---|---:|
| caffeine | 6-12 ms |
| Cu(acac)2 | 10-18 ms |

Required spectral gates:

- eigenvalue max abs <= 2.0e-4 Eh;
- orthogonality gate from the common table;
- density and weighted-density gates from the common table;
- Aufbau electron count within 2.0e-5;
- SCF cycle count increase <= 1.

### P5d prediction

For caffeine6, the occupied-space solver should reduce the measured eigensolver stage from about 20 ms/cycle to 8-14 ms/cycle while satisfying:

- generalized residual <= 2.0e-5;
- occupied subspace projector max abs difference <= 3.0e-4;
- final common numerical gates.

The expected complete-loop interval after P4 and P5d is 300-500 ms, conditional on preserved iteration count.

### Mismatch diagnosis

- Gram mismatch: reduction order/precision issue; compare per-history dot products.
- Spectral residual passes and SCF drifts: inspect eigenvector ordering, degeneracy handling, occupation assignment, and DIIS error definition.
- Jacobi slower than CPU: measure sweep count and shader duration; keep CPU latency mode for that dimension.
- Occupied solver rejects often: enlarge frontier/subspace and inspect residual preconditioner.

## Experiment P6: device-loop chunks and independent-system batching

### Mechanism

Encode two to four resident cycles per command buffer using an active/converged status flag. Separately batch independent systems into dimension/spin buckets. Pipeline CPU preparation, GPU execution, and CPU finalization across batches.

### Prediction

Cycle chunks:

- four-cycle mode reduces submissions per encoded cycle by about 4x;
- small-system resident-loop latency improves by 10-25%;
- convergence result and accepted cycle are identical because later encoded cycles become no-ops after the converged flag is set.

Independent batches:

| Batch size | Expected GPU throughput versus sequential GPU |
|---:|---:|
| 2 | 1.5-1.9x |
| 4 | 2.4-3.5x |
| 8 | 3.5-6.0x |
| 16 | 5.0-9.0x, subject to memory/occupancy limits |

Latency for a single member may rise; the batch acceptance metric is systems/second. Every member must match its independent result under the common numerical gates.

### Mismatch diagnosis

- Chunk count reduction without speedup: shader work dominates or command encoding remains per cycle.
- Incorrect converged cycle: status visibility/order or active-flag check is wrong.
- Batch scaling saturates early: profile occupancy, buffer stride/padding, and memory bandwidth.
- One member contaminates another: inspect offset tables, bind ranges, and per-system DIIS/status indexing.

## Acceptance verdict schema

Each experiment result must provide:

```json
{
  "experiment_id": "P2",
  "implementation_revision": "git-tree-or-patch-identity",
  "executable_sha256": "...",
  "system": "caffeine",
  "prediction": {
    "mechanism": "...",
    "expected_counters": {},
    "expected_timing_ms": [11.5, 14.5],
    "numerical_gates": {}
  },
  "observation": {
    "counters": {},
    "timing_samples_ms": [],
    "median_ms": 0.0,
    "numerical_metrics": {}
  },
  "verdict": "matched|mismatched|inconclusive",
  "diagnosis": "required when verdict is mismatched or inconclusive",
  "next_change": "required before rerun"
}
```

A result without a pre-existing prediction entry is exploratory evidence and cannot accept a production change.

## Recorded result: P0 telemetry bookkeeping gate

Prediction recorded before execution: the telemetry patch would compile with the `webgpu,runtime-diagnostics` feature set and both focused bookkeeping tests would pass without touching numerical kernels.

Command:

```text
cargo test -p tb --features webgpu,runtime-diagnostics webgpu::telemetry -- --nocapture
```

Observation:

- build succeeded;
- two focused telemetry tests passed;
- zero focused failures;
- no production performance benchmark was executed at this stage;
- the only diagnostics were pre-existing dead-code warnings in the algebra crate.

Verdict: **matched**.

Next gate: P1 lifecycle and benchmark-mode implementation. Its timing experiment remains blocked until the lifecycle code and mode-isolation tests compile.


### P2 production-wiring compile gate

Recorded before formatting, compilation, or execution.

- **Invariant:** the legacy required-WebGPU route remains available; the fused-hybrid policy preserves the recovered CPU KFOCK, full-Fock DIIS, eigensolver, occupation, density, and xmat semantics.
- **Intervention:** complete the reusable asynchronous readback ticket, wire the fused potential-to-base-Fock graph into `ScfGxtbScfPolicy::WebGpuF32FusedHybridRequired`, and retain CPU density/xmat.
- **Static expectation:** `cargo fmt --check` and the targeted `tb` WebGPU test build compile without unresolved ticket/telemetry symbols or borrow conflicts.
- **Structural expectation per production SCF cycle:** exactly 2 submissions, 1 hard wait, 1 readback, and 1 AO-square matrix readback for the fused base Fock; no compact potential readback; no GPU density or xmat dispatch.
- **Numerical expectation:** fused base-Fock entries differ from the split WebGPU path by at most `3.0e-5` Ha; final energy differs from the legacy required-WebGPU path by at most `1.0e-6` Ha and the SCF iteration count is unchanged.
- **Predicted first failure from static audit:** the pre-existing uncommitted branch is internally incomplete around reusable staging/ticket definitions and may fail before reaching fused physics. Such a failure is classified as infrastructure mismatch and must be repaired before evaluating timing.
- **Falsifier:** any potential readback in fused mode, any GPU density/xmat call, more than one hard wait per cycle, numerical excess, or changed iteration count.
- **Observation 1:** the first `cargo check -p tb --features webgpu,runtime-diagnostics --offline` failed in 8.13 s before fused execution. The predicted missing ticket/staging infrastructure was present, together with a duplicate visibility qualifier, duplicate geometry-update API, missing hook imports, and a private ticket path. No shader, parity, trajectory, or timing gate was reached.
- **Assessment 1:** mechanism prediction matched; the exact integration defect set was broader than the static audit.
- **Decision:** repair infrastructure and rerun this unchanged gate before evaluating P2.



- **Observation 3:** `cargo fmt --all`, `cargo fmt --all -- --check`, and `cargo check -p tb --features webgpu,runtime-diagnostics --offline` all passed. The check completed in 5.87 s and emitted only the pre-existing algebra dead-code warnings.
- **Compile verdict:** **matched and accepted**.
### P2 isolated and production parity gate

Recorded before test compilation or execution.

- **Isolated graph expectation:** on the maintained synthetic restricted fixture, fused potential-to-Fock output matches the existing split potential-plus-Fock output with maximum absolute AO entry error `<= 3.0e-5` Ha. Telemetry after one warm isolated fused call reports 2 submissions, 1 hard wait, 1 readback, and exactly one staging allocation or reuse.
- **Production expectation:** on maintained finite closed-shell and unrestricted real fixtures, fused-hybrid and legacy required-WebGPU calculations have identical convergence state, SCF iteration count, and final energy within `1.0e-6` Ha. Fused mode performs CPU density and CPU energy-weighted density.
- **Structural expectation:** fused production mode emits no compact potential readback and no density/xmat WebGPU readback; aggregate SCF telemetry is exactly 2 submissions, 1 hard wait, and 1 readback per Fock call, plus any one-time preparation readbacks outside the SCF telemetry reset boundary.
- **Falsifier:** AO entry excess, any changed iteration count, energy excess, non-finite state, compact potential readback, or GPU density/xmat activity.
- **Observation:** pending.
- **Decision:** pending.


### P2 parity test-support mismatch

- **Observation:** the first isolated test command did not execute the test. Test compilation failed on a P1 lifecycle benchmark integer charge assigned to `f64` and a resident-isolation test calling a missing `WebGpuContext::fork_session`.
- **Assessment:** unrelated test-support infrastructure blocked P2; no numerical or counter observation exists.
- **Correction:** type the charge as `f64` and implement session forking that shares device/pipelines while creating independent resident graphs, staging pool, and telemetry.
- **Rerun expectation:** unchanged isolated P2 prediction.


### P2 isolated zero-counter mismatch

- **Observation:** the isolated graph executed through all numerical Fock comparisons, then failed at the first telemetry assertion (`submissions=0`, expected `4` for two preliminary resident calls).
- **Diagnosis:** telemetry increments and snapshots were intentionally disabled without `TB_DEBUG_WEBGPU_TELEMETRY`; the numerical fused comparison had not yet reached its own counter block.
- **Correction:** enable telemetry automatically in unit-test builds only. Production collection remains flag-gated, preserving the P0 disabled-overhead contract.
- **Rerun expectation:** unchanged AO and structural counter predictions.


### P2 isolated warm-pool staging refinement

- **Observation:** numerical checks and operation counters reached the preliminary staging assertion. Two resident Fock calls reported four submissions, two dispatches, two waits, and two readbacks as expected. The persistent staging pool was already warm, producing zero allocations and two reuses instead of one allocation plus one reuse.
- **Diagnosis:** allocation provenance occurred before the telemetry reset; the intended invariant is acquisition count and reuse, independent of the reset boundary.
- **Correction:** require `staging_allocations + staging_reuses = 2` and `staging_reuses >= 1`. The fused one-call gate remains `allocations + reuses = 1`.
- **Rerun expectation:** all numerical and structural gates pass.


### Accepted result: P2 isolated fused graph

The release-mode isolated experiment executed the maintained unrestricted synthetic fixture after explicitly constructing the split host reference with the same TB1/TB2/TB3/TB4/spin/AES packing equations as the fused shaders.

Observed result:

- maximum AO entry difference remained within the frozen `3.0e-5` Ha gate;
- submissions: 2;
- dispatches: 10;
- hard waits: 1;
- readback calls: 1;
- exactly one staging acquisition, satisfied by allocation or persistent-pool reuse;
- test result: 1 passed, 0 failed.

Verdict: **matched and accepted**.


### Accepted result: P2 production fused-hybrid parity

The maintained water and hydroxyl-radical calculations compared `WebGpuF32FusedHybridRequired` against the accepted legacy `WebGpuF32Required` route.

Observed result:

- convergence state: identical;
- SCF iteration count: identical;
- total and SCF energy differences: within the frozen `1.0e-6` Ha gates;
- accepted density/charge wavefunction gates: passed;
- legacy topology: 6 submissions and 3 hard waits per macrocycle;
- fused topology: 2 submissions and 1 hard wait per macrocycle;
- fused dispatches: 9 per closed-shell cycle and 10 per unrestricted cycle;
- compact potential, GPU density, and GPU xmat readbacks were absent from the fused cycle.

Verdict: **matched and accepted**.


### P2 concrete three-system timing run

Recorded before benchmark-harness compilation or execution.

Protocol:

- benchmark mode: persistent runtime with a fresh electronic state;
- policies: accepted legacy bridge and accepted fused hybrid;
- repetitions: 7 per policy/system;
- repetition 0 is cold and excluded from the warm median;
- warm median uses repetitions 1-6;
- threads: `RAYON_NUM_THREADS=8`, `OMP_NUM_THREADS=8`, `VECLIB_MAXIMUM_THREADS=8`;
- telemetry, SCF timing, and singlepoint timing enabled;
- executable SHA-256 recorded after build;
- identical geometry, charge, unpaired count, convergence settings, and fresh-state iteration count required across policies.

Frozen expected fused SCF-loop intervals:

- caffeine: 11.5-14.5 ms, 14 cycles;
- Cu(acac)2: 18-22 ms, 11 cycles;
- caffeine6: 660-675 ms, 18 cycles.

Structural expectation: fused telemetry reports exactly `2 * iterations` submissions, `iterations` hard waits, and `iterations` readbacks for each fresh-state calculation. Legacy reports `6 * iterations`, `3 * iterations`, and `3 * iterations`, respectively.

Harness compile expectation: the new optional `legacy|fused` argument preserves the existing default and all four lifecycle modes; release compilation succeeds without changing library behavior.

Mismatch rules follow the existing P2 diagnosis table.


### P2/P3 policy-separation gate

Recorded before source modification, formatting, or compilation.

- `WebGpuF32FusedHybridRequired` becomes the P2 sequential fused path: one fused GPU compute submission, one copy submission, one wait, CPU density/xmat, and CPU KFOCK outside the GPU interval.
- `WebGpuF32FusedHybridOverlapRequired` becomes the P3 path. It submits the fused ticket before CPU KFOCK only when `nao >= 192`; smaller dimensions execute the same sequential P2 path.
- Both policies preserve identical numerical operations, cycle counts, and structural counts. Their only intended difference for eligible dimensions is ordering/overlap.
- Benchmark labels become `legacy`, `fused`, and `overlap`; legacy remains the default.
- Formatting, library compilation, and benchmark compilation are expected to pass.
- Existing P2 parity tests should continue to pass unchanged.
- Falsifier: any numerical path difference, extra submission/readback, early submission below 192 AOs, or deferred submission at/above 192 AOs.


### P2 trajectory-authority diagnostic

Recorded before benchmark modification, compilation, or execution.

Purpose: determine whether the fused path's CPU density construction moved the caffeine6 trajectory toward the CPU-f64 authority or introduced a new drift. The one-electron matrix remains the same required WebGPU-f32 prepared matrix; only iterative SCF kernels select CPU-f64.

Prediction based on the prior accepted CPU measurements:

- caffeine: 14 cycles;
- Cu(acac)2: 11 cycles;
- caffeine6: 16 cycles;
- fused and CPU final energies should agree more closely than fused and legacy for caffeine6; target fused-versus-CPU absolute energy difference `<= 1.0e-6` Ha;
- CPU timing is diagnostic and has no acceptance interval in this run.

Falsifier: CPU retains 18 caffeine6 cycles, fused is farther from CPU energy than legacy, or any convergence state differs.


### P2 mismatch diagnosis and P2b one-submission correction

The frozen P2 timing run mismatched despite exact structural counts. Observed warm medians were 15.613 ms (caffeine), 23.936 ms (Cu(acac)2), and 595.993 ms over 16 cycles (caffeine6). Stage analysis showed that the bridge replacement behaved as designed: caffeine potential/Fock/density bridge buckets fell from 1.092 to 0.608 ms/cycle, Cu(acac)2 from 1.368 to 0.834 ms/cycle, and caffeine6 reached 37.250 ms/cycle, inside the original per-cycle model.

The caffeine6 cycle-count mismatch was traced to numerical authority. A separately pre-registered CPU-f64 diagnostic produced cycle counts 14/11/16 and fused-versus-CPU energy differences of `1.43e-10`, `1.57e-10`, and `1.13e-9` Ha. The legacy bridge differed by `2.46e-7`, `8.01e-8`, and `2.16e-6` Ha. The fused CPU-density trajectory is retained.

P2b correction, recorded before source modification:

- append the AO-square copy to the fused compute encoder and use `map_buffer_on_submit`;
- submissions per fused cycle: 2 -> 1;
- hard waits/readbacks remain 1/1;
- dispatch count and numerical outputs remain unchanged;
- expected reduction: 0.08-0.25 ms/cycle for the small systems;
- target warm fused loops: caffeine 12.8-14.5 ms, Cu(acac)2 20.5-22.5 ms;
- caffeine6 target is evaluated on the CPU-authoritative 16-cycle trajectory: 585-600 ms;
- energy versus CPU-f64 `<= 1.0e-6` Ha and exact CPU cycle count remain required.

Falsifier: any extra wait/readback, changed dispatch count, numerical drift, or small-system latency still above the revised interval after a repeated low-noise run.


### P2b concrete low-noise timing run

Recorded before execution. The accepted one-submission binary is run for 11 persistent-fresh fused repetitions per system; repetition 0 is excluded and repetitions 1-10 define the median and MAD. The frozen P2b intervals, CPU-authoritative cycle counts, energy gate, thread settings, and exact one-submission/one-wait/one-readback counters remain unchanged.


### P2b observed verdict and P3a cached-replay diagnostic

P2b observed one-submission warm medians:

- caffeine: 14.3665 ms, MAD 0.0875 ms — matched;
- Cu(acac)2: 20.9355 ms, MAD 0.1090 ms — matched;
- caffeine6: 600.5390 ms, MAD 0.9835 ms — exceeded the 600.0 ms ceiling by 0.539 ms (0.09%).

All P2b calculations satisfied exact one-submission/one-wait/one-readback counters, CPU-authoritative cycles 14/11/16, and the `1e-6` Ha energy gate. Verdict: **structural and numerical acceptance; quantitative timing mismatch at the caffeine6 boundary**.

Source-informed P3a prediction, recorded before execution:

- current overlap occurs between the fused GPU ticket and `dense_fock_add`;
- `dense_fock_add` consumes the prior energy-stage cache and measured approximately 0.75 ms/cycle for caffeine6;
- the expensive approximately 9.5 ms/cycle KFOCK cache construction remains in `energy.dense_fock`;
- caffeine and Cu are below the 192-AO threshold and should remain within +/-2% of P2b;
- caffeine6 expected improvement is 0-2.5% versus P2b, corresponding to 585.5-600.6 ms;
- exact cycles, energy, submissions, waits, readbacks, and dispatches must remain unchanged.

A larger improvement would falsify the source-level critical-path model; an improvement near zero confirms that cross-cycle prefetch is required.


### P3a paired interleaved diagnostic

Recorded before execution to remove the benchmark-order confound observed in the initial P3a run.

Protocol:

- caffeine6 only;
- 12 fused/overlap process pairs;
- process order alternates by pair;
- each process performs three persistent-fresh calculations; repetition 0 is discarded and repetitions 1-2 are averaged;
- primary estimator is the median within-pair difference, rather than medians from separate time blocks.

Prediction from telemetry and source order:

- overlap hides a portion of the approximately 0.8 ms/cycle dense cache replay;
- paired SCF-loop improvement: 0.3-2.0%;
- paired total WebGPU wait reduction: 2-8 ms per 16-cycle calculation, equivalent to 0.125-0.5 ms/cycle;
- energy, cycles, submissions, dispatches, waits, and readbacks remain exact;
- unrelated CPU-stage medians should cancel within pair.

Falsifier: median paired improvement outside 0.3-2.0%, wait reduction outside 2-8 ms, or any numerical/structural mismatch.


### Accepted result: P3 current-cycle overlap

The paired/interleaved caffeine6 experiment used twelve alternating fused/overlap process pairs. Each process retained two warm observations after one discarded cold observation.

Observed result:

- median relative SCF-loop improvement: `0.9711806%`;
- median loop saving: `5.64275 ms` per 16-cycle calculation;
- median WebGPU blocking-wait saving: `6.68325 ms`;
- exact energies, 16-cycle trajectories, 16 submissions, 144 dispatches, 16 waits, and 16 readbacks for both policies.

Verdict: **matched and accepted**. The present P3 implementation overlaps current-cycle GPU base-Fock work with the cached CPU dense-Fock replay. The expensive next-generation KFOCK construction still occurs in the energy stage.


### P4/P5 existing primitive baseline

Recorded before focused test execution.

P4 canonical KFOCK products:

- `PS`, `SP`, and `0.5*SPS` match native-f32 references with maximum absolute error `<= 6.0e-5`;
- exactly one submission, three dispatches, one hard wait, and one batched readback.

P5 compact DIIS:

- all entries of the symmetric Gram matrix agree with direct f64 dot products within relative tolerance `2.0e-5`;
- one submission, one dispatch, one hard wait, one readback of `history^2 * 4` bytes.

P5 resident spectral probe:

- occupations, eigenvalues, coefficients, density, and energy-weighted density agree with the one-shot graph within `2.0e-6`;
- two calls yield two submissions, fourteen dispatches, two waits/readbacks, one staging allocation plus one reuse, and one dynamic Fock upload because static buffers are retained.

A compile failure is classified separately from numerical mismatch. Any counter or tolerance failure blocks full-graph integration.


### P3b cross-cycle generation-pipeline gate

Recorded before release build or execution.

- **Intervention:** after the new density and Mulliken state are finalized, prepare the next SCC potential and submit the next fused base-Fock ticket before current-generation CPU KFOCK energy/cache construction. The following cycle consumes that ticket and matching generation cache.
- **Scope:** finite g-xTB, standard full-Fock SCF, `nao >= 192`; accepted P2/P3a policies remain unchanged.
- **Structural prediction for caffeine6:** 16 consumed Fock tickets plus one speculative terminal ticket give 17 submissions, 153 dispatches, 16 hard waits, and 17 readback calls. The terminal ticket is dropped after convergence and does not add a hard wait.
- **Numerical prediction:** exact 16-cycle trajectory and energy agreement with P3a within `1.0e-10` Ha; full-Fock DIIS history and accepted density gates remain unchanged.
- **Timing protocol:** six alternating P3a/P3b process pairs; each process runs three persistent-fresh calculations, discards repetition zero, and averages repetitions one and two. Primary estimator is the median within-pair SCF-loop difference.
- **Timing prediction:** 0.3-2.0% median paired SCF-loop improvement. A smaller result confirms that the remaining base-Fock interval is already hidden; a larger result falsifies the critical-path model.
- **Falsifier:** any changed energy/cycle, missing generation cache, extra consumed-cycle wait, structural count mismatch, or median paired regression.


### Accepted result: P3b cross-cycle generation pipeline

The six alternating caffeine6 process pairs completed with two warm persistent-fresh observations per process.

Observed result:

- exact energy in every run: `-4070.9108919535392` Ha;
- exact SCF trajectory length: 16 cycles;
- P3a topology: 16 submissions, 144 dispatches, 16 waits, 16 readbacks;
- P3b topology: 17 submissions, 153 dispatches, 16 waits, 17 readbacks;
- median paired SCF-loop improvement: `1.8793144%`;
- median loop saving: `11.1790 ms` per calculation;
- median wall saving: `11.2045 ms` per calculation;
- median WebGPU blocking-wait saving: `15.32925 ms`;
- five of six pairs favored P3b.

The warm P3b WebGPU join wait was approximately `0.4-0.5 ms` over all 16 consumed cycles. The extra submission/readback is the speculative terminal generation and adds no hard wait. Verdict: **matched and accepted**.


### P4a tiled resident GEMM gate

Recorded before release benchmark execution.

- **Intervention:** replace one-output-per-thread global-memory square matrix multiplication with a portable `16x16` workgroup-tiled kernel using two 256-element workgroup arrays and deterministic FMA order.
- **Correctness:** sizes `1,15,16,17,31,64` agree with both the previous WebGPU kernel and direct f64 accumulation; maximum tiled-versus-naive difference `<= 2.0e-6`.
- **Structural prediction:** each correctness call remains one submission, one dispatch, one wait, and one readback. Canonical KFOCK products remain one submission, three dispatches, one wait, and one batched readback.
- **Throughput protocol:** seven alternating naive/tiled samples with resident input/output buffers and pipeline/bind-group reuse. Per-sample repeat counts are 256 for `n=66,79`, 64 for `n=256`, and 32 for `n=396`.
- **Speedup prediction:** `0.80-1.35x` at `n=66`, `0.85-1.45x` at `n=79`, `1.15-3.50x` at `n=256`, and `1.25-4.50x` at `n=396`.
- **Falsifier:** any parity or pipeline-validation failure, regression beyond the small-size intervals, or speedup below `1.15x/1.25x` at `n=256/396`.

Observed V1 result:

- `n=66`: `0.035289063 -> 0.034743164 ms`, `1.015712x`;
- `n=79`: `0.034769531 -> 0.034700035 ms`, `1.002003x`;
- `n=256`: `0.063780594 -> 0.081442719 ms`, `0.783134x`;
- `n=396`: `0.210783844 -> 0.260675781 ms`, `0.808605x`.

Correctness, telemetry, and full-pipeline validation passed. The large-size timing prediction was rejected. The 256-thread workgroup performs only one output per lane and pays two workgroup barriers for every 16-wide K tile; on this Metal backend the scheduling, barrier, and per-thread overhead exceed the saved storage loads.

V2 correction, recorded before implementation: retain the `16x16` data tile while reducing execution to an `8x8` workgroup. Each lane owns a `2x2` register microtile and cooperatively loads four elements of each workgroup tile. Frozen speedup intervals are `0.90-1.40x`, `0.90-1.50x`, `1.05-3.00x`, and `1.10-4.00x` for `n=66,79,256,396`, respectively.

Accepted V2 result:

- `n=66`: `0.035847816 -> 0.036094074 ms`, `0.993177x`;
- `n=79`: `0.035994629 -> 0.035852051 ms`, `1.003977x`;
- `n=256`: `0.100853516 -> 0.078100266 ms`, `1.291334x`;
- `n=396`: `0.242597656 -> 0.191098969 ms`, `1.269487x`.

All correctness, structural, and timing intervals matched. The register microtile removes the V1 large-matrix regression while preserving neutral small-matrix behavior. Verdict: **matched and accepted**.


### P4a complete real-coefficient KFOCK gate

Recorded before focused execution.

- **Fixture:** maintained curated water density, overlap, shell charges, basis, and released KFOCK owner.
- **Intervention:** materialize exact live finite-system AO-pair coefficients from the production parameter table, bond-order damping, charge-scaled Lambda tensor, rotational scales, and shell-charge derivative fields; execute the complete 11-dispatch graph in one command buffer.
- **Reference:** CPU released owner supplies the AO cache, shell-response handoff, and exchange energy for the identical density generation. The AO cache is reconstructed from the combined CPU Fock by undoing its final shell-potential lowering.
- **Numerical prediction:** maximum AO-cache, scalar-response, and exchange-energy errors each `<= 8.0e-5` in native-f32.
- **Structural prediction:** one submission, eleven dispatches, one hard wait, and one batched readback; all registered WGSL pipelines validate on Metal.
- **Falsifier:** missing exact coefficient owner, any numerical excess, non-finite output, asymmetric cache, or structural counter mismatch.

Accepted result:

- AO dimension: 6;
- maximum AO-cache error: `1.082541704056e-7` Ha;
- maximum scalar-response error: `1.587504475098e-9`;
- exchange-energy error: `1.632335251411e-7` Ha;
- topology: one submission, eleven dispatches, one hard wait, one batched readback;
- all registered WGSL pipelines validated on Metal.

The direct coefficient pack reproduces the maintained released owner far inside every frozen numerical gate. Verdict: **matched and accepted**.

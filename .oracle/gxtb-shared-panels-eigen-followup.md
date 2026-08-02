# Result: no production patch

No experiment completed every acceptance gate. The untouched original archive remains the production result, and the retained repository-relative diff is empty.

| Experiment                           | Verdict          | Decisive result                                                                                                                                                                                                                                                                                  |
| ------------------------------------ | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| A2 shared-panel lower GEMM           | **Rejected**     | It eliminated the intended repeated packing and improved the serial kernel by 1.25–1.28×, but became 20–30% slower at effective four workers. Caffeine12 parallel paired median was negative; only two of five pairs favored A2.                                                                 |
| B2 packed symmetric rank-(2k) update | **Rejected**     | It was bitwise exact and modestly reduced the 792-AO trailing update, but did not reduce total `DSYTRD` reliably. Caffeine12 parallel paired median was (-0.1693) s; only two of five pairs favored B2.                                                                                          |
| B3 exact-grouping parallel `DORMTR`  | **Not accepted** | It materially accelerated the 792-AO `DLARFB` and passed the nine-pair caffeine12 performance gate, but caffeine6 did not show reproducible end-to-end improvement. In addition, the candidate’s full algebra/D4/TB suite was not completed and observed to conclusion in this execution window. |
| B2+B3                                | **Rejected**     | The combined result was favorable on caffeine12, but B2 loses independently. Retaining it would hide a losing component. It also received only five caffeine12 pairs, below the nine-pair gate.                                                                                                  |
| Final combined candidate             | **None**         | A2 and B2 are rejected. B3 remains promising but is not merge-ready under the stated gates.                                                                                                                                                                                                      |

The changes were confined to algebraic contractions and reflector application. No g-xTB/GFN2 energy expression, MFX formula, coefficient, damping function, selector, D4 term, or scientific wiring was altered. The published g-xTB MFX construction explicitly uses a symmetric four-matrix-multiplication evaluation, while the GFN2 supporting information defines the underlying scientific energy and potential expressions; neither was changed.

## 1. Baseline and environment

All experiments started from:

```text
/mnt/data/ctb_followup/snapshot/ctb-rs
```

This was extracted independently from the untouched source ZIP. The prior per-worker packed-lower experiment, 32-reflector `DORMTR` experiment, per-tile `DSYTRD` experiment, and D4/cohort correctness patch were not present.

Available toolchain:

```text
rustc 1.97.0-nightly (507271bc1 2026-05-17)
cargo 1.97.0-nightly (4d1f98451 2026-05-15)
LLVM 22.1.4
target: x86_64-unknown-linux-gnu
```

Host:

```text
CPU:             AMD EPYC 9V74 VM
affinity:        logical CPUs 0-4
cgroup cpu.max:  400000 100000
effective quota: 4 CPU equivalents
memory.max:      4 GiB
```

`TB_THREADS=11` was issued throughout the parallel campaign. The existing runtime capped it to four effective workers. These results must not be extrapolated to eleven workers.

`perf` was unavailable. Consequently, the reported packing bytes are logical packing-volume proxies from the implementation, not measured DRAM or cache traffic.

Untouched baseline binary:

```text
path:   /mnt/data/ctb_followup/binaries/tb_baseline
size:   9,056,384 bytes
SHA256: 5e51148514486d200e1738975619f41f562ca361f1040f8981640a9d46e5877c
```

The baseline release build passed:

```sh
CARGO_NET_OFFLINE=true \
cargo build --locked --offline --release -p tb-cli --bin tb
```

All variants also completed this release CLI build.

Candidate binaries:

| Variant | SHA-256                                                            |
| ------- | ------------------------------------------------------------------ |
| A2      | `3baee3e36890b2b3c80274ff0b2a82abf63404969e566ad3c431056c34939128` |
| B2      | `05d79541a4c3a1d9e610082c85293b6437a0d897982d76ecdc0ca59bd5988bb6` |
| B3      | `21dddd545687c8e41ce781ebbda2850098072bb3e67ff405dee4705d09ac5e38` |
| B2+B3   | `77adeff6788263b0c3bc89d42273cddff199add70195e0358ab30a2f6494b1ec` |

## 2. A2: shared-panel packed-lower implementation

### Actual algorithm

The isolated A2 source modified the lower backend and the vendored `matrixmultiply` internals.

For each lower-triangle contraction it:

1. Partitioned the output into contiguous triangular row wedges.
2. Entered the detected `matrixmultiply` kernel once per (K_C\times N_C) panel.
3. Packed the immutable (B) panel exactly once.
4. Published the packed panel to the existing algebra cohort.
5. Gave each cohort worker one disjoint output-row wedge and private (A)-packing storage.
6. Waited for cohort completion before reusing the shared (B) buffer.
7. Advanced to the next (K_C) panel in increasing contraction-index order.
8. Used the normal microkernel for strictly lower microtiles.
9. Computed diagonal microtiles into temporary storage and copied only (j\leq i).

There was no new pool, executor thread, thread flag, or scientific change. `TB_THREADS` remained the sole control.

### Bitwise proof

**Claim A2.1.** Every retained lower-triangle element has the same bit pattern as full GEMM.

**Proof.**

〈A2.1.1〉 Row wedges are disjoint and cover every output row exactly once.

〈A2.1.2〉 The reduction dimension is not partitioned. Every output element encounters (k=0,1,\ldots,K-1) in the original increasing order.

〈A2.1.3〉 Strictly lower microtiles use the existing detected microkernel unchanged.

〈A2.1.4〉 A diagonal microtile is computed by that same microkernel; masking occurs only after computation.

〈A2.1.5〉 The upper triangle is not written.

〈A2.1.6〉 Focused release tests compared `to_bits()` for all lower entries, preserved upper sentinels, and passed for awkward dimensions, worker counts one through four, and AO dimensions 396, 528, and 792. ∎

Focused command:

```sh
TB_THREADS=11 \
CARGO_NET_OFFLINE=true \
cargo test --locked --offline --release -p algebra \
  shared_panel_lower -- --nocapture --test-threads=1
```

Result:

```text
2 passed
0 failed
```

### Packing reduction

The baseline performs one (B)-prefix packing region for each 32-row band and each (K_C) block. A2 packs each complete (B) panel once.

| AO size | Baseline regions/call | A2 regions/call | Baseline logical (B) bytes/call | A2 logical (B) bytes/call | A2 panel barriers/call |
| ------: | --------------------: | --------------: | ------------------------------: | ------------------------: | ---------------------: |
|     396 |                    26 |               2 |                       8.737 MiB |                 1.196 MiB |                      2 |
|     528 |                    51 |               3 |                      19.658 MiB |                 2.127 MiB |                      3 |
|     792 |                   100 |               4 |                      62.793 MiB |                 4.786 MiB |                      4 |

This confirms that A2 removes both sources of duplication:

* no repeated 32-row band prefixes;
* no duplicate (B)-panel packing by individual workers.

The cost is that one baseline cohort dispatch becomes two, three, or four panel dispatch/barrier phases.

### Isolated lower-kernel result

Each entry is a median of nine alternating measurements.

| AO size | Baseline, 1 worker | A2, 1 worker | Speedup | Baseline, effective 4 | A2, effective 4 | Speedup |
| ------: | -----------------: | -----------: | ------: | --------------------: | --------------: | ------: |
|     396 |          1.7363 ms |    1.3796 ms |  1.259× |             0.7819 ms |       1.1218 ms |  0.697× |
|     528 |          3.9899 ms |    3.1799 ms |  1.255× |             1.5836 ms |       2.1866 ms |  0.724× |
|     792 |         13.8832 ms |   10.8821 ms |  1.276× |             4.7986 ms |       5.9699 ms |  0.804× |

Thus, A2 succeeds as a serial packing optimization but fails as the requested parallel operation. The shared-panel barriers and contiguous-wedge execution outweigh the packing reduction at four workers.

On the real caffeine12 path at effective four workers, the diagnostic-cycle medians were:

```text
baseline KFOCK total:       44.266 ms
A2 KFOCK total:             46.204 ms

baseline main products:     16.087 ms
A2 main products:           17.428 ms

baseline lower dispatch:     4.435 ms/call
A2 panel dispatch total:     3.922 ms/call
```

The lower dispatch itself nominally decreased in that one diagnostic run, but the complete KFOCK graph became slower. A2 therefore fails both the isolated parallel kernel and production-stage gates.

## 3. B2: dedicated packed symmetric rank-(2k) update

### Actual algorithm

B2 retained the existing 32-reflector `DLATRD` panel construction and Householder order.

It replaced the two general-GEMM calls issued separately for every (64\times64) trailing tile with a dedicated operation for

[
A \leftarrow A - V W^{T} - W V^{T}.
]

For each reflector panel it:

1. Packed (V) and (W) once in both operand orientations required by the existing microkernel.
2. Published the immutable packed operands.
3. Assigned disjoint upper- or lower-symmetric (64\times64) tiles to existing cohort workers.
4. For an off-diagonal tile, executed the two terms in the baseline order:
   [
   C\leftarrow C-VW^{T},
   \qquad
   C\leftarrow C-WV^{T}.
   ]
5. For a diagonal tile, accumulated into worker-private storage and copied only the stored triangle.
6. Preserved upper/lower storage conventions and all panel/reflection ordering.

The focused comparison retained a test-only copy of the prior two-GEMM update and compared results bit-for-bit.

Focused command:

```sh
TB_THREADS=11 \
CARGO_NET_OFFLINE=true \
cargo test --locked --offline --release -p algebra \
  packed_rank2k_matches_tiled_gemms_bitwise \
  -- --nocapture --test-threads=1
```

Result:

```text
2 passed
0 failed
```

Coverage included:

```text
upper and lower storage
n=131, k=9
worker counts 1 through 4
n=396, 528, 792 with k=32
```

### Measured packed work

For one complete `DSYTRD` solve:

| AO size | Pack regions | Packed-byte proxy | One-worker packing time | Effective-four packing time |
| ------: | -----------: | ----------------: | ----------------------: | --------------------------: |
|     396 |          152 |         2.375 MiB |                0.133 ms |                    0.383 ms |
|     792 |          608 |         9.500 MiB |                0.641 ms |                    2.858 ms |

At caffeine12/effective four:

| Stage                     |              Baseline |                    B2 |
| ------------------------- | --------------------: | --------------------: |
| `DSYTRD` panel generation |             98.277 ms |             99.905 ms |
| Trailing rank-(2k) update |             10.179 ms |              9.858 ms |
| Unblocked tail            | approximately 0.03 ms | approximately 0.03 ms |

The targeted trailing update improved by only about

[
\frac{10.179}{9.858}=1.033,
]

or 3.2%. Panel generation remains almost ten times larger and is sequentially dependent. At 396 AOs/effective four, B2’s update instead regressed from 1.356 ms to 1.912 ms.

B2 is therefore shape-sensitive and does not make the complete `DSYTRD` reliably faster.

## 4. B3: exact-grouping parallel `DORMTR`

### Actual algorithm

B3 modified only:

```text
crates/algebra/src/lapack/dlarfb.rs
crates/algebra/src/lapack/dormql.rs
crates/algebra/src/lapack/dormqr.rs
```

It kept:

```text
reflector batch size:       8
DLARFT construction:        unchanged
compact-WY grouping:        unchanged
reflector traversal order:  unchanged
upper/lower conventions:    unchanged
transposition direction:    unchanged
```

For each existing `DLARFB` batch:

* left-side application splits (C) by columns and splits `WORK` by the corresponding rows;
* right-side application splits (C) by rows and splits `WORK` by the corresponding rows;
* each output element belongs to exactly one worker;
* each worker calls the unchanged serial `dlarfb_view` for its disjoint output slice;
* the existing cohort supplies the worker team and completion barrier;
* nested matrix operations remain serial inside a cohort worker, as required by the existing no-nesting policy;
* a worker-side `Result` is converted to a panic and propagated by the cohort rather than swallowed.

There is no change in the arithmetic performed for an individual output element.

### Bitwise proof

**Claim B3.1.** B3 preserves the serial `DLARFB` bit pattern.

**Proof.**

〈B3.1.1〉 `DLARFT` is executed once before partitioning and produces the same (T) matrix.

〈B3.1.2〉 The reflector batch consists of the same eight reflectors.

〈B3.1.3〉 For side `L`, different output columns are independent. For side `R`, different output rows are independent.

〈B3.1.4〉 Each partition calls the unchanged `dlarfb_view`; thus all operations contributing to one output element have the same association and order as serial execution.

〈B3.1.5〉 The partitions are disjoint, so no reduction or cross-worker accumulation is introduced.

〈B3.1.6〉 Focused tests compared both (C) and the corresponding `WORK` slices using `to_bits()` and passed. ∎

Focused command:

```sh
TB_THREADS=11 \
CARGO_NET_OFFLINE=true \
cargo test --locked --offline --release -p algebra \
  parallel_dlarfb_is_bitwise_exact \
  -- --nocapture --test-threads=1
```

Result:

```text
2 passed
0 failed
```

Coverage included:

* side `L` and `R`;
* transpose and non-transpose;
* forward and backward reflectors;
* awkward matrix boundaries;
* two, three, and four workers;
* the production `DORMTR` dimensions derived from 396, 528, and 792 AOs.

### Production-stage profile

The following is one diagnostics-enabled caffeine12/effective-four run, with medians over 17 eigensolves. Absolute diagnostic wall time is perturbed by instrumentation.

| Stage                           |    Baseline |          B3 |                   Ratio |
| ------------------------------- | ----------: | ----------: | ----------------------: |
| `DSYTRD` panel generation       |   98.277 ms |   98.317 ms |               unchanged |
| `DSYTRD` trailing update        |   10.179 ms |   10.121 ms |               unchanged |
| Tridiagonal eigensolve          |   30.749 ms |   27.450 ms | unrelated run variation |
| `DORMTR` `DLARFT`               |    1.217 ms |    1.164 ms |   essentially unchanged |
| `DORMTR` `DLARFB`               |   37.876 ms |   21.026 ms |              **1.802×** |
| Complete `DORMTR`               |   39.197 ms |   22.585 ms |              **1.736×** |
| SCF eigensolver total, 17 calls | 3369.022 ms | 3035.877 ms |              **1.110×** |
| Full SCF                        | 5581.153 ms | 5250.354 ms |                  1.063× |
| End-to-end diagnostic wall      | 5892.733 ms | 5569.909 ms |                  1.058× |

B3 does not touch the tridiagonal eigensolve. The observed tridiagonal difference must not be attributed to B3.

At one worker, caffeine12 `DLARFB` remained essentially unchanged:

```text
baseline: 36.857 ms
B3:       36.815 ms
```

At 396 AOs/effective four, the benefit was much smaller:

```text
baseline DLARFB: 6.101 ms
B3 DLARFB:       5.856 ms
```

This explains why caffeine12 benefits much more clearly than caffeine6.

## 5. Paired release benchmarks

A positive paired difference means the candidate was faster:

[
\Delta_i=T_{\mathrm{baseline},i}-T_{\mathrm{candidate},i}.
]

Every configuration received one warmup. Caffeine6 used five pairs; caffeine8 used three pairs; caffeine12 used at least three, with B3’s effective-four acceptance case using nine.

### Summary

| Variant | System     | Requested/effective threads | Pairs | Baseline median | Candidate median | Paired median (\Delta) | Pairs favoring candidate |
| ------- | ---------- | --------------------------: | ----: | --------------: | ---------------: | ---------------------: | -----------------------: |
| A2      | caffeine6  |                         1/1 |     5 |        1.4665 s |         1.4258 s |              +0.0223 s |                      4/5 |
| A2      | caffeine6  |                        11/4 |     5 |        1.3294 s |         1.3524 s |              +0.0318 s |                      3/5 |
| A2      | caffeine8  |                         1/1 |     3 |        2.7603 s |         2.7822 s |              −0.0219 s |                      1/3 |
| A2      | caffeine8  |                        11/4 |     3 |        2.4148 s |         2.3964 s |              +0.0427 s |                      2/3 |
| A2      | caffeine12 |                         1/1 |     3 |        8.1081 s |         8.0206 s |              +0.1498 s |                      2/3 |
| A2      | caffeine12 |                        11/4 |     5 |        6.7262 s |         6.6870 s |          **−0.0060 s** |                  **2/5** |
| B2      | caffeine6  |                         1/1 |     5 |        1.4561 s |         1.4390 s |              +0.0272 s |                      4/5 |
| B2      | caffeine6  |                        11/4 |     5 |        1.4112 s |         1.3612 s |              −0.0431 s |                      1/5 |
| B2      | caffeine8  |                         1/1 |     3 |        2.7648 s |         2.8061 s |              −0.0549 s |                      1/3 |
| B2      | caffeine8  |                        11/4 |     3 |        2.5509 s |         2.5742 s |              −0.0233 s |                      1/3 |
| B2      | caffeine12 |                         1/1 |     3 |        8.0996 s |         7.9793 s |              +0.1360 s |                      2/3 |
| B2      | caffeine12 |                        11/4 |     5 |        6.5087 s |         6.7263 s |          **−0.1693 s** |                  **2/5** |
| B3      | caffeine6  |                         1/1 |     5 |        1.4724 s |         1.4653 s |              +0.0071 s |                      3/5 |
| B3      | caffeine6  |                        11/4 |     5 |        1.3702 s |         1.3669 s |          **−0.0064 s** |                  **2/5** |
| B3      | caffeine8  |                         1/1 |     3 |        2.7808 s |         2.7843 s |              −0.0035 s |                      1/3 |
| B3      | caffeine8  |                        11/4 |     3 |        2.4888 s |         2.3371 s |              +0.2065 s |                      3/3 |
| B3      | caffeine12 |                         1/1 |     3 |        8.0983 s |         8.0987 s |              −0.0106 s |                      1/3 |
| B3      | caffeine12 |                        11/4 |     9 |        6.7333 s |         6.4758 s |          **+0.2729 s** |                  **8/9** |
| B2+B3   | caffeine6  |                         1/1 |     5 |        1.4544 s |         1.4400 s |              +0.0072 s |                      4/5 |
| B2+B3   | caffeine6  |                        11/4 |     5 |        1.3038 s |         1.3191 s |              −0.0217 s |                      2/5 |
| B2+B3   | caffeine8  |                         1/1 |     3 |        2.7629 s |         2.7616 s |              −0.0090 s |                      1/3 |
| B2+B3   | caffeine8  |                        11/4 |     3 |        2.4894 s |         2.3896 s |              +0.0477 s |                      2/3 |
| B2+B3   | caffeine12 |                         1/1 |     3 |        8.1113 s |         8.0592 s |              +0.0173 s |                      2/3 |
| B2+B3   | caffeine12 |                        11/4 |     5 |        6.6091 s |         6.2040 s |              +0.4281 s |                      5/5 |

Unpaired medians can disagree with the paired median because of drift during the alternating campaign. Candidate decisions used the paired differences and favor counts.

### Raw B3 caffeine12 effective-four pairs

| Pair |   Baseline |         B3 | Baseline − B3 |
| ---: | ---------: | ---------: | ------------: |
|    1 | 6.663271 s | 6.475822 s |   +0.187449 s |
|    2 | 6.957318 s | 6.551601 s |   +0.405717 s |
|    3 | 6.733342 s | 6.419070 s |   +0.314272 s |
|    4 | 6.805596 s | 6.543316 s |   +0.262280 s |
|    5 | 6.695041 s | 6.461388 s |   +0.233653 s |
|    6 | 6.635263 s | 6.362386 s |   +0.272877 s |
|    7 | 6.839788 s | 6.240950 s |   +0.598838 s |
|    8 | 6.837906 s | 6.495546 s |   +0.342360 s |
|    9 | 6.499548 s | 6.502011 s |   −0.002464 s |

Statistics:

```text
paired median improvement: 0.272877 s
paired mean improvement:   0.290554 s
pairs favoring B3:         8 of 9
unpaired median speedup:    1.0398×
```

This passes the explicit caffeine12 paired threshold. It does not erase the caffeine6 result, where only two of five parallel pairs favored B3.

### B3 RSS and CPU

| System     | Requested/effective threads | Baseline RSS |     B3 RSS |         Baseline CPU |               B3 CPU |
| ---------- | --------------------------: | -----------: | ---------: | -------------------: | -------------------: |
| caffeine6  |                         1/1 |   118.67 MiB | 118.55 MiB |                  99% |                  99% |
| caffeine6  |                        11/4 |   122.63 MiB | 122.58 MiB |                 125% |                 132% |
| caffeine8  |                         1/1 |   192.10 MiB | 189.74 MiB | recorded in raw data | recorded in raw data |
| caffeine8  |                        11/4 |   193.89 MiB | 193.68 MiB |                 133% |                 134% |
| caffeine12 |                         1/1 |   390.59 MiB | 386.58 MiB | recorded in raw data | recorded in raw data |
| caffeine12 |                        11/4 |   395.03 MiB | 395.79 MiB |                 145% |                 143% |

The caffeine12 parallel RSS increase was approximately 0.76 MiB and is reasonable.

## 6. Numerical parity

All preliminary production executions of A2, B2, B3, and B2+B3 preserved exact output at both `TB_THREADS=1` and requested `TB_THREADS=11`:

| System     |      Exact total energy | Converged | Iterations |
| ---------- | ----------------------: | --------- | ---------: |
| caffeine6  | `-4070.910905468435` Ha | true      |         16 |
| caffeine8  | `-5427.889112229190` Ha | true      |         16 |
| caffeine12 | `-8141.820060058615` Ha | true      |         17 |

Unlike the rejected 32-reflector experiment, B3 did not change caffeine12’s final printed digit.

## 7. Commands actually used

Release builds:

```sh
CARGO_NET_OFFLINE=true \
cargo build --locked --offline --release -p tb-cli --bin tb
```

Focused A2:

```sh
TB_THREADS=11 CARGO_NET_OFFLINE=true \
cargo test --locked --offline --release -p algebra \
  shared_panel_lower -- --nocapture --test-threads=1
```

Focused B2:

```sh
TB_THREADS=11 CARGO_NET_OFFLINE=true \
cargo test --locked --offline --release -p algebra \
  packed_rank2k_matches_tiled_gemms_bitwise \
  -- --nocapture --test-threads=1
```

Focused B3:

```sh
TB_THREADS=11 CARGO_NET_OFFLINE=true \
cargo test --locked --offline --release -p algebra \
  parallel_dlarfb_is_bitwise_exact \
  -- --nocapture --test-threads=1
```

Diagnostics builds:

```sh
CARGO_NET_OFFLINE=true \
cargo build --locked --offline --release \
  -p tb-cli --bin tb \
  --features tb/runtime-diagnostics
```

Diagnostics runs:

```sh
TB_THREADS=<1-or-11> \
TB_DEBUG_SINGLEPOINT_TIMING=1 \
TB_DEBUG_RUNTIME_TIMING=1 \
TB_DEBUG_SCF_TIMING=1 \
TB_DEBUG_GXTB_KFOCK_TIMING=1 \
TB_DEBUG_EIGEN_TIMING=1 \
TB_DEBUG_DSYEVD_TIMING=1 \
TB_DEBUG_DSYTRD_SPLIT=1 \
TB_DEBUG_DORMQL_SPLIT=1 \
<diagnostic-binary> \
  energy -m gxtb -a normal bench_data/<system>_dense.xyz
```

Uninstrumented paired runs:

```sh
TB_THREADS=<1-or-11> \
/usr/bin/time -v -o <time-file> \
  <baseline-or-candidate> \
  energy -m gxtb -a normal \
  bench_data/<system>_dense.xyz
```

The baseline/candidate order alternated by pair.

## 8. Incomplete verification

The following prevents B3 from being proposed for merge:

1. The full B3 TB library test was launched, but its final completion result was not observed before the execution window closed.
2. The complete B3 algebra and D4 library suites were not subsequently run to completion in this follow-up.
3. The existing ignored GEMM crossover test was not completed in this follow-up.
4. B3’s caffeine6 effective-four campaign did not show reproducible improvement: two of five pairs favored B3 and the paired median was (-0.0064) s.
5. No Apple arm64/Rust 1.98 result exists yet.

Compilation and focused parity tests are not substitutes for these missing gates.

## 9. Remaining ceiling

At caffeine12/effective four, B3 moves `DORMTR` from approximately 39.2 ms to 22.6 ms per eigensolve. The resulting remaining `DSYEVD` work is dominated by:

[
\begin{aligned}
T_{\mathrm{DSYTRD}} &\approx 108.5\ \mathrm{ms},\
T_{\mathrm{tridiagonal}} &\approx 28\text{–}31\ \mathrm{ms},\
T_{\mathrm{DORMTR,B3}} &\approx 22.6\ \mathrm{ms}.
\end{aligned}
]

Within `DSYTRD`, panel generation is approximately 98.3 ms and the trailing update only about 10.1 ms. Thus, further work on the rank-(2k) update alone has a hard ceiling of roughly 9% of `DSYTRD`, even before overhead. A substantive next eigensolver project must reduce panel-generation cost or overlap panel work with trailing updates while preserving the current Householder order.

For the lower GEMM, A2 demonstrates that reducing packing bytes is insufficient when every (K_C) panel introduces another cohort barrier. A viable successor would require a persistent multi-phase cohort operation that keeps workers inside one dispatched region across all panels, with an internal deterministic panel barrier. Merely wrapping A2 differently or adjusting thresholds would not address the measured loss.

## 10. Retained diff

There are no retained changed files.

The repository-relative production diff is empty because no candidate completed all acceptance requirements:

```diff
```

No production patch is supplied.

Measurement artifacts:

* [Environment report](sandbox:/mnt/data/ctb_followup/artifacts/environment_initial.json)
* [All paired summaries](sandbox:/mnt/data/ctb_followup/artifacts/paired_summary_all.json)
* [A2 raw paired runs](sandbox:/mnt/data/ctb_followup/artifacts/paired_a2.jsonl)
* [B2 raw paired runs](sandbox:/mnt/data/ctb_followup/artifacts/paired_b2.jsonl)
* [B3 raw paired runs](sandbox:/mnt/data/ctb_followup/artifacts/paired_b3.jsonl)
* [B2+B3 raw paired runs](sandbox:/mnt/data/ctb_followup/artifacts/paired_b23.jsonl)
* [A2 isolated lower probe, one worker](sandbox:/mnt/data/ctb_followup/artifacts/a2_isolated_lower_t1.log)
* [A2 isolated lower probe, requested 11/effective 4](sandbox:/mnt/data/ctb_followup/artifacts/a2_isolated_lower_t11.log)
* [Baseline caffeine12/effective-four profile](sandbox:/mnt/data/ctb_followup/artifacts/profile_baseline_caffeine12_t11.log)
* [A2 caffeine12/effective-four profile](sandbox:/mnt/data/ctb_followup/artifacts/profile_a2_caffeine12_t11.log)
* [B2 caffeine12/effective-four profile](sandbox:/mnt/data/ctb_followup/artifacts/profile_b2_caffeine12_t11.log)
* [B3 caffeine12/effective-four profile](sandbox:/mnt/data/ctb_followup/artifacts/profile_b3_caffeine12_t11.log)
* [B2+B3 caffeine12/effective-four profile](sandbox:/mnt/data/ctb_followup/artifacts/profile_b23_caffeine12_t11.log)

B3 remains the only experiment worth carrying into a subsequent clean verification pass. It should not be merged until the complete offline suites are green and the caffeine6/Apple arm64 measurements establish that the large-system gain does not introduce a small-system regression.

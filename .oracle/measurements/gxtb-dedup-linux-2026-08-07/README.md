# g-xTB duplicate-work removal: time and RSS

Measured on `mango` (Linux x86_64, 64 cores, 503 GiB, load average ~5 at start)
with four threads. Both binaries were built from the same source tree, differing
only by `gxtb-dedup.patch`, with `rustc 1.99.0-nightly (dc3f85158)` and the
`release-lto` profile: `opt-level = 3`, fat LTO, one codegen unit,
`panic = "abort"`. The baseline files were verified SHA-256 identical to `HEAD`
(`2ae89969`) before building.

The workload is end-to-end `tb run -m gxtb --grad`, g-xTB energy plus analytical
gradient. Each implementation received one warmup followed by five measured
repetitions per case, with execution order alternated between repetitions.

Peak RSS is `os.wait4` `ru_maxrss` for the measured child. It is deliberately
not GNU `time -v`: this host carries GNU time 1.7, whose "Maximum resident set
size" is a documented four-fold overstatement on Linux.

## The change

Three duplicated operations were removed from the g-xTB SCF:

1. `update_repulsion_cache` rebuilt the geometry-only repulsion matrix, an
   `O(natoms^2 * ntrans)` pair loop with two transcendentals per pair, on every
   call. The energy and potential owners each call it once per SCF iteration.
   It now retains its exact producing inputs and rebuilds only when they change.
2. The SI Eq. 86 first-order offsite shell potential, an `O(nsh^2)` contraction
   of fixed reference charges against the fixed Eq. 101 kernel, was rebuilt by
   both the potential and the energy owner every iteration. It is now built once
   per kernel state.
3. `gxtb_matrix_dot` was a second copy of `hadamard_trace`; it now delegates.

## Result: correctness

| Case | Atoms | Relative energy | Relative gradient Frobenius | Relative virial Frobenius | SCF iteration delta |
|---|---:|---:|---:|---:|---:|
| caffeine12 | 288 | 0 | 0 | 0 | 0 |
| eugenol cluster | 384 | 0 | 0 | 0 | 0 |
| RhO2 rutile 1x1x2 PBC | 6 | 0 | 0 | 0 | 0 |

Bit-identical on every metric, on both molecular and periodic cases, on a
different architecture and toolchain from where the test suite was run.

## Result: end-to-end wall time and RSS

Medians of five repetitions.

| Case | Base wall (s) | Cand wall (s) | Base RSS (MiB) | Cand RSS (MiB) |
|---|---:|---:|---:|---:|
| caffeine12 | 9.0795 | 8.9665 | 354.11 | 354.05 |
| eugenol cluster | 12.2042 | 12.1552 | 579.24 | 572.10 |
| RhO2 rutile PBC | 1.6217 | 1.6236 | 12.93 | 12.88 |

**This benchmark does not establish an end-to-end speedup.** The per-sample
distributions interleave on every case; the run-to-run spread within one
implementation exceeds the difference between implementations. The caffeine12
median favours the candidate by 1.24% only because the baseline happened to draw
a wider spread (sigma 0.134 s against 0.073 s), and the baseline holds the
fastest single sample on both molecular cases.

The 7.1 MiB eugenol RSS gap in the table above is a build artifact, not an
effect of the patch. It is cleanly separated in that build pair (baseline
579.07-579.37, candidate 572.04-572.19, no overlap), but it does not reproduce
against an independently linked pair of the same two source trees: with the
instrumented build the same case gives baseline 583.14 MiB against candidate
582.94 MiB, a 0.20 MiB difference with fully overlapping samples. Fat LTO code
layout moved a high-water mark. The patch only ever adds retained state, so a
memory reduction was never the predicted sign.

## Result: direct attribution

Wall time cannot resolve a change this small, so the changed call sites were
measured directly with the crate's own per-bucket timers
(`TB_DEBUG_SCC_POTENTIAL_TIMING`, `TB_DEBUG_SCF_ENERGY_TIMING`). These require
`--features tb/runtime-diagnostics`: the workspace pins
`tb = { default-features = false }`, so the ordinary CLI compiles them out.
Timer overhead is present in both implementations equally. Medians of three
repetitions, summed over all SCF iterations.

| Case | Bucket | Baseline (ms) | Candidate (ms) | Change |
|---|---|---:|---:|---:|
| caffeine12 | energy.gxtb_repulsion | 29.614 | 1.494 | -95.0% |
| caffeine12 | potential.gxtb_repulsion | 28.884 | 2.979 | -89.7% |
| caffeine12 | energy.shell_tb | 22.832 | 9.345 | -59.1% |
| caffeine12 | potential.shell_tb | 18.912 | 7.832 | -58.6% |
| caffeine12 | **total** | **100.243** | **21.650** | **-78.6 ms** |
| eugenol | energy.gxtb_repulsion | 48.791 | 1.529 | -96.9% |
| eugenol | potential.gxtb_repulsion | 48.228 | 6.097 | -87.4% |
| eugenol | energy.shell_tb | 21.060 | 8.643 | -59.0% |
| eugenol | potential.shell_tb | 18.724 | 8.948 | -52.2% |
| eugenol | **total** | **136.804** | **25.218** | **-111.6 ms** |
| RhO2 PBC | energy.gxtb_repulsion | 4.863 | 0.013 | -99.7% |
| RhO2 PBC | potential.gxtb_repulsion | 4.904 | 0.488 | -90.0% |
| RhO2 PBC | **total** | **9.872** | **0.573** | **-9.3 ms** |

The removed work is real and it is large where it lives: the repulsion buckets
drop by 87% to 99.7%, and the residual is the one cold build per geometry plus
the input comparison that guards it.

It is also, in context, small: 78.6 ms of 9.02 s is 0.87% of caffeine12,
111.6 ms of 11.96 s is 0.93% of eugenol, and 9.3 ms of 1.63 s is 0.57% of the
RhO2 cell. That is the whole story of the flat wall-clock table above. These
terms are `O(natoms^2)` and `O(nsh^2)` against an SCF dominated by `O(nao^3)`
exchange, so removing all of their duplication cannot move the total by more
than about one percent, and one percent is below this benchmark's noise floor.

Keep the change for the redundancy it removes and for not paying twice per
iteration for a matrix that cannot change during the SCF. Do not cite it as a
performance improvement.

## Reproducer

`benchmark.py` produces `results.json` (end-to-end wall and RSS, all raw
samples). `buckets.py` produces `buckets.json` (per-bucket attribution, needs
the `tb/runtime-diagnostics` build). `gxtb-dedup.patch` is the exact change
measured. Both scripts expect `~/ctb-bench/{baseline,candidate}` source trees
and the fixtures named in their `CASES` tables.

Binary SHA-256, `release-lto`:

- baseline `3379558328a2702a801af27617eb05067b4dfdfd6a7b64a4e86bf34f009eb6b3`
- candidate `e6393529c5bf54cc69bbeb8283e5629d05eead2339441d4df8e681a7e49260bf`

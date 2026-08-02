# B3 local Apple arm64 validation

## Scope

B3 keeps LAPACK's existing eight-reflector `DORMQL`/`DORMQR` grouping and
parallelizes each `DLARFB` over independent output slices:

- side `L`: columns of `C` and corresponding rows of `WORK`;
- side `R`: rows of `C` and corresponding rows of `WORK`.

Each slice executes the unchanged serial `DLARFB` arithmetic. The existing
persistent algebra cohort executes the slices, and `TB_THREADS` remains the
only thread control.

## Binaries

Both ordinary release binaries came from the same dirty source tree and were
built with the same compiler, lockfile, offline dependency set, and release
profile.

| Binary | SHA-256 |
| --- | --- |
| Pre-B3 baseline | `828c9b7cb2298e0c33858f131ece6b7d6c771eea8ef341451faa6bcaa58adc66` |
| B3 candidate | `88b56f5ef4becd68d620f0b383b54348affeacc56e2d1e722166812d2a68f100` |

## End-to-end protocol

- macOS Apple arm64;
- one warmup for each binary, fixture, and thread count;
- alternating baseline/candidate execution order;
- `/usr/bin/time -lp`;
- five pairs for caffeine6 and caffeine8;
- nine pairs for caffeine12;
- `TB_THREADS=1` and `TB_THREADS=11`;
- paired gain is `baseline - candidate`, so positive is faster;
- RSS values are median peak resident set sizes.

| Fixture | Threads | Pairs | Baseline median | B3 median | Paired median gain | B3 wins | Baseline RSS | B3 RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| caffeine6 | 1 | 5 | 0.790 s | 0.800 s | -10 ms | 0/5 | 149.48 MiB | 135.03 MiB |
| caffeine6 | 11 | 5 | 0.610 s | 0.580 s | +10 ms | 3/5 | 159.11 MiB | 158.55 MiB |
| caffeine8 | 1 | 5 | 1.690 s | 1.700 s | 0 ms | 1/5 | 212.38 MiB | 212.58 MiB |
| caffeine8 | 11 | 5 | 1.170 s | 1.290 s | +10 ms | 3/5 | 233.69 MiB | 237.36 MiB |
| caffeine12 | 1 | 9 | 5.000 s | 5.080 s | +30 ms | 5/9 | 454.31 MiB | 452.83 MiB |
| caffeine12 | 11 | 9 | 2.990 s | 2.920 s | **+70 ms (2.34%)** | **8/9** | 483.09 MiB | 481.06 MiB |

The caffeine8 campaign encountered a temporary machine-wide slowdown that
affected both binaries. Paired differences are therefore more informative
than the two independent medians for that row.

Every measured run preserved:

| Fixture | Total energy | SCF iterations |
| --- | ---: | ---: |
| caffeine6 | `-4070.910905468435` Ha | 16 |
| caffeine8 | `-5427.889112229190` Ha | 16 |
| caffeine12 | `-8141.820060058614` Ha | 17 |

## Stage verification

Separate runtime-diagnostics builds were made from the pre-B3 source archive
and the B3 tree. Three alternating caffeine12 runs at `TB_THREADS=11` produced:

| Implementation | Typical median `DORMTR` per eigensolve | Sum over 17 solves |
| --- | ---: | ---: |
| Baseline | 14.30-14.32 ms | 239.97-241.79 ms |
| B3, uncontended runs | 10.00-10.12 ms | 162.70-170.10 ms |

This is a 1.41-1.43x reduction in the intended `DORMTR` stage and saves about
70-79 ms across the SCF. `DSYTRD` and the tridiagonal stage stayed flat. One
B3 diagnostics run was affected by a large scheduling outlier; its median
per-solve `DORMTR` was still 10.83 ms, but one solve dominated the run total.

The local stage gain is smaller than the Oracle Linux result because the Apple
baseline already executes `DORMTR` in about 14 ms rather than about 39 ms.

## Verification

- focused bitwise `DLARFB` slice equivalence: 1 passed;
- full algebra library: 436 passed, 0 failed, 1 ignored measurement test;
- full D4 library: 41 passed, 0 failed;
- full TB library: 1,211 passed, 0 failed;
- offline locked release build: passed;
- release caffeine12 smoke run at 11 threads: exact energy and 17 iterations;
- `git diff --check`: clean.

## Result

B3 is a real implementation of the proposed exact-grouping algorithm and a
reproducible caffeine12 improvement on this Apple host. It does not establish a
clear win for caffeine6, which remains at or below the dispatch crossover.

Raw campaign data:

```text
/tmp/ctb-b3-local.j70eTi/campaign-20260802
/tmp/ctb-b3-local.j70eTi/profile-20260802-paired
```

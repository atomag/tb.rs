# Oracle refinement and Apple DLATRD validation

## Oracle run

- Project:
  `https://chatgpt.com/g/g-p-68c85554c2448191b5c8a2c53cc9a5ad-xtb/project`
- Engine: browser
- UI model target: Pro
- Session: `recent-math-performanc-research`
- Attachments: offline-buildable source ZIP and the three earlier Oracle
  performance reports
- Harvested memo:
  `.oracle/recent-math-performance-research.md`

The browser capture timed out after 40 minutes, but the completed 938-line
answer was harvested from the same project conversation. No duplicate Oracle
run was created.

## Review of Oracle's refinement

Oracle found no recent exact mathematical eigensolver with a plausible
crossover at dense orders 396 through 792:

- two-stage and communication-avoiding reductions target much larger,
  distributed, or GPU cases and add eigenvector back-transformations;
- structured divide-and-conquer relies on approximate low-rank compression;
- finite density purification changes the numerical result and requires many
  dense products;
- the exact virtual-complement projector removes only 21.62% of vector work,
  leaves `DSYTRD` untouched, and changes cancellation order;
- exact KFOCK support fusion has only a small implementation-level ceiling.

Its highest-upside exact recommendation was a panel-persistent, output-owned
`DLATRD` executor. The proposed workers would own output entries while
preserving every inner reduction order.

Local code review refined the smallest prototype. A naïve output dot product
would read half of the row-major symmetric matrix through strided columns.
Instead, every worker walks source rows in baseline order and applies each
source row only to its fixed output interval. This preserves:

- the baseline order of additions for every output;
- the existing contiguous triangular row traversal;
- the one-stage Householder algorithm, block size, signs, and panel order;
- disjoint output ownership with no cross-worker reduction.

The first prototype parallelized only the dominant symmetric matrix-vector
phase. It reused the existing cohort for each phase and did not add Oracle's
larger persistent phase-barrier API.

## Thread-policy overhead found during testing

The first frozen-binary campaign showed a fixed 10 ms caffeine6 serial loss.
`thread_count()` was rereading `TB_THREADS` and querying available parallelism
once per panel even when the requested count was one.

The final implementation uses one cached thread request and cohort capacity for
all algebra kernels. The separate GEMM-only cached resolver was removed.
`TB_THREADS` remains the only thread control.

## Fair binaries

The fair baseline contains B3 and the cached thread policy, but not the
output-owned `DLATRD` kernel. The candidate adds only that kernel.

| Binary | SHA-256 |
| --- | --- |
| B3 plus cached policy | `7d2cd512b5510c50b7eac8f392cb2e7d5caf899f2e7a82ae7a88fd2655485edd` |
| B3 plus cached policy and DLATRD | `0716426af3da95bb66670d51e9250cb716fd02838d3aa8a5d53a5b29e5da7723` |
| Diagnostic baseline | `fca8326b2f1d1e18f32cf922ee6fb09528121572ff4bf8a625a6d69c73e7e4e4` |
| Diagnostic candidate | `c1463a5c487ae502c29d3f08f574cae3ced4a3074d4477bfe0d4c70b4e210c41` |

## Complete DSYTRD

Five alternating caffeine12 diagnostic pairs at `TB_THREADS=11`:

| Implementation | Median `DSYTRD` per solve | Median sum over 17 solves |
| --- | ---: | ---: |
| Fair B3 baseline | 64.383 ms | 1081.564 ms |
| Output-owned DLATRD | 44.388 ms | 747.444 ms |

Complete `DSYTRD` improved by about 1.45x. The reduction saves about 334 ms
across the 17 SCF eigensolves and clears Oracle's 1.35x component gate.

## Fair release campaign

Protocol:

- one warmup per binary, fixture, and thread count;
- alternating baseline/candidate order;
- `/usr/bin/time -lp`;
- nine pairs for caffeine6 and caffeine8;
- fifteen pairs for caffeine12;
- `TB_THREADS=1` and `TB_THREADS=11`;
- paired gain is `baseline - candidate`.

| Fixture | Threads | Pairs | Baseline median | Candidate median | Paired median gain | Candidate wins | Baseline RSS | Candidate RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| caffeine6 | 1 | 9 | 0.780 s | 0.780 s | 0 ms | 2/9 | 134.97 MiB | 135.17 MiB |
| caffeine6 | 11 | 9 | 0.560 s | 0.560 s | 0 ms | 1/9 | 159.69 MiB | 162.19 MiB |
| caffeine8 | 1 | 9 | 1.590 s | 1.580 s | +10 ms | 5/9 | 212.28 MiB | 211.38 MiB |
| caffeine8 | 11 | 9 | 1.040 s | 1.020 s | +20 ms (1.92%) | 8/9 | 236.50 MiB | 236.19 MiB |
| caffeine12 | 1 | 15 | 4.810 s | 4.830 s | 0 ms | 6/15 | 452.88 MiB | 452.86 MiB |
| caffeine12 | 11 | 15 | 2.770 s | 2.420 s | **+350 ms (12.64%)** | **15/15** | 483.58 MiB | 484.47 MiB |

Every run preserved:

| Fixture | Total energy | SCF iterations |
| --- | ---: | ---: |
| caffeine6 | `-4070.910905468435` Ha | 16 |
| caffeine8 | `-5427.889112229190` Ha | 16 |
| caffeine12 | `-8141.820060058614` Ha | 17 |

## Final rebuilt-binary confirmation

After the final source cleanup and full release rebuild, the production binary
had SHA-256
`6122c5dd630f133cc360a77d8b9e8455358ab88db12bee8d0320eba214556d62`.
Five fresh alternating pairs against the fair B3 baseline confirmed that the
measured gain was still present:

| Fixture | Threads | Baseline median | Final median | Paired median gain | Final wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| caffeine6 | 1 | 0.760 s | 0.760 s | 0 ms | 1/5 |
| caffeine8 | 11 | 1.010 s | 0.990 s | +20 ms (1.98%) | 4/5 |
| caffeine12 | 11 | 2.700 s | 2.370 s | **+310 ms (11.48%)** | **5/5** |

The caffeine12 median peak RSS moved from 483.50 MiB to 484.08 MiB, an
increase of 0.58 MiB. Every run again preserved the exact energy and iteration
count in the table above.

## Verification

- focused output-owned SYMV bitwise test: passed across upper/lower storage,
  orders 31, 32, 33, 67, and 127, and forced worker counts 2 through 11;
- algebra library: 437 passed, 0 failed, 1 ignored;
- D4 library: 41 passed, 0 failed;
- TB library: 1211 passed, 0 failed;
- locked offline release build: passed.

## Decision

Retain the output-owned symmetric panel kernel. The simplest real
implementation already exceeds Oracle's complete-`DSYTRD` gate, so a larger
panel-persistent phase-barrier executor is not justified yet. Its remaining
theoretical benefit is only the cohort dispatch time between the current
symmetric phases, which should be measured before expanding the synchronization
surface.

Raw data:

```text
/tmp/ctb-dlatrd-symv.07E5Tv/profile-caffeine12-t11
/tmp/ctb-dlatrd-symv.07E5Tv/release-campaign
/tmp/ctb-dlatrd-symv.07E5Tv/cached-fair-profile
/tmp/ctb-dlatrd-symv.07E5Tv/cached-fair-campaign
```

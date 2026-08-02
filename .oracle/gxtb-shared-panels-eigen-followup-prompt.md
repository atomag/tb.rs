Continue in this same xTB project conversation from your completed
`gxtb-packed-lower-eigensolve` response.

Your prior A and B experiments are rejected exactly as you recommended:

- Do not retain or resubmit the per-worker packed-lower implementation. Although
  it reduced isolated work, its final caffeine12 effective-four-worker campaign
  regressed from 6.5808 s to 6.7114 s.
- Do not retain or resubmit the 32-reflector DORMTR grouping or the per-tile
  general-GEMM DSYTRD update. They regressed runtime and changed caffeine12's
  last printed energy digit.
- Do not include the unrelated prior D4/cohort correctness patch.

The user authorizes another implementation follow-up, but only code that
demonstrably reduces both relevant compute and end-to-end production runtime may
be proposed for merge. Start each experiment from the untouched original
archive snapshot.

Implement and independently measure the refined designs identified by your own
evidence:

## A2: shared-panel packed-lower operation

Implement a phased lower-triangle contraction in the existing algebra cohort:

1. Pack each immutable K_C x N_C right-hand panel once, not once per worker.
2. Publish the shared packed panel to the existing cohort.
3. Let workers update disjoint lower output row wedges.
4. Complete a deterministic panel barrier before reusing the shared buffer.
5. Preserve increasing contraction-index order and exact lower-triangle bits.
6. Propagate worker failures. Do not add a serial fallback, new pool, new thread
   control, or nested executor.

Measure actual pack-region counts and logical packed bytes. Confirm that the
implementation removes both repeated lower bands and cross-worker duplicate B
packing. A wrapper around the prior A experiment is not sufficient.

## B2: packed symmetric rank-2k DSYTRD update

Keep the existing 32-reflector panel generation and exact Householder order.
Replace the experimental per-tile entry into two general GEMMs with one
dedicated packed symmetric update:

    A <- A - V W^T - W V^T

Pack V and W once per trailing panel, assign disjoint symmetric tiles to the
existing cohort, and accumulate the two terms in exactly the same order used by
the current implementation for each retained output element. Preserve upper and
lower storage behavior and all existing LAPACK conventions.

## B3: exact-grouping DORMTR parallel application

Keep the current reflector batch size of eight and the existing compact-WY
grouping unchanged. Parallelize each existing DLARFB batch only across disjoint
output rows or columns so that each output element retains the same arithmetic
association and bit pattern. Do not alter reflector grouping, direction, or
sign conventions.

Treat A2, B2, and B3 as three isolated experiments. Also measure B2+B3 and the
combination of every accepted experiment. Do not hide a losing component inside
a combined result.

## Acceptance requirements

Only retain an experiment if all of the following hold:

1. It is a real algorithmic implementation and reduces the intended measured
   compute/packing/update work.
2. Focused serial-versus-parallel tests are bitwise exact where the current
   backend is bitwise exact.
3. All algebra tests pass. Any candidate retained for final delivery must also
   pass the full D4 and TB library suites and the release CLI build offline.
4. Caffeine6, caffeine8, and caffeine12 preserve exact printed total energy,
   convergence, and SCF iteration count at TB_THREADS=1 and TB_THREADS=11.
5. Its targeted production stage becomes faster, not merely its synthetic
   microbenchmark.
6. End-to-end uninstrumented runtime improves reproducibly. Use paired,
   interleaved runs. For caffeine12 effective-parallel acceptance, require at
   least nine measured pairs, a positive paired median, at least six of nine
   pairs favoring the candidate, and a median improvement large enough to
   exceed observed host drift. Report the raw paired times.
7. Peak RSS remains reasonable and is reported.
8. No new thread flag, external LAPACK/BLAS dependency, FFI, scientific formula
   change, silent fallback, partial result, or dead experimental code.

The host is capped at four effective CPUs. Issue TB_THREADS=11 and state the
cap, but do not extrapolate a four-worker result to eleven workers. The primary
agent will rerun accepted candidates on the local Apple arm64 host before
merging.

Use existing diagnostics plus focused temporary instrumentation as needed.
Remove temporary probes from final patches. If hardware counters remain
unavailable, distinguish logical packing proxies from measured traffic.

At minimum profile:

- lower-GEMM pack regions, packed bytes proxy, per-panel barrier/dispatch count,
  isolated 396/528/792 kernels, KFOCK main products and total;
- DSYTRD panel generation and trailing update separately, tridiagonal solve,
  DORMTR DLARFT and DLARFB application separately;
- full eigensolver, SCF, end-to-end wall time, CPU utilization, and peak RSS.

Run the existing offline build and suites:

```sh
CARGO_NET_OFFLINE=true cargo build --locked --offline --release -p tb-cli --bin tb
CARGO_NET_OFFLINE=true cargo test --locked --offline -p algebra --lib
CARGO_NET_OFFLINE=true cargo test --locked --offline -p dftd4 --lib
CARGO_NET_OFFLINE=true cargo test --locked --offline -p tb --lib
```

Add only focused non-vacuous algorithm/parity tests. Do not add broad defensive
tests.

Return:

1. an accepted/rejected verdict for A2, B2, B3, B2+B3, and the final combined
   candidate;
2. source-level explanation of each actual implementation;
3. isolated compute evidence, production-stage profiles, raw paired benchmark
   samples, medians/spreads, energy/iteration parity, CPU, and RSS;
4. exact commands and outputs;
5. a repository-relative inline unified diff for each accepted candidate,
   separately applicable against the original archive, plus downloadable patch
   files if convenient.

If nothing passes, return no production patch and say so. Do not relax the
acceptance criteria to manufacture a win.

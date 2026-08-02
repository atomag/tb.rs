Continue in the same xTB project conversation from
`gxtb-shared-panels-eigen`. The user asks for a deeper failure analysis, a
source-grounded proposal that removes real work, and an implementation tested
against production end-to-end runtime. Use the already attached and extracted
offline source archive and your accumulated measurement artifacts.

Do not repeat the rejected A2 or B2 designs. Do not manufacture a win by tuning
thresholds, changing benchmark protocol, combining a losing component with a
winner, or relaxing numerical parity.

## First: explain why the prior ideas failed

Build a quantitative postmortem from the measurements and source:

1. A2 removed nearly all duplicate B packing and improved the one-worker lower
   kernel by 1.25-1.28x, yet made the four-worker kernel 20-30% slower. Separate
   the cost of panel packing, shared-panel publication, panel barriers,
   contiguous-wedge occupancy, microkernel utilization, A packing, cache
   traffic, and cohort wake/wait behavior. Determine which costs are measured,
   which are derived from source, and which remain hypotheses. Explain whether
   a persistent multi-phase cohort region can actually remove the decisive
   cost, or merely move an unavoidable synchronization point.

2. B2 reduced the trailing rank-2k update but not total DSYTRD. Break the
   approximately 98 ms panel-generation stage down by real symbol and operation:
   Householder generation, symmetric matrix-vector products, prior-reflector
   corrections, dot/axpy/scaling work, memory passes, allocations, and packing.
   Establish the arithmetic and memory-traffic ceiling of each substage. The
   previous target was only about 9% of DSYTRD, so do not optimize another small
   leaf without a whole-stage cost model.

3. B3 cut caffeine12 DORMTR from roughly 39.2 ms to 22.6 ms and passed nine
   paired caffeine12 runs, but caffeine6 was neutral/noisy. Explain the size
   crossover from actual DLARFB shapes, worker work, dispatch count, and nested
   serial GEMM behavior. Determine whether the small-case result is harmless
   noise or a real overhead that needs a source-derived work policy.

Do not begin a new algorithm until this postmortem identifies the dominant
remaining removable work and its maximum end-to-end payoff.

## Second: close the promising B3 experiment

Recreate B3 alone from the untouched archive snapshot. It must retain the
existing eight-reflector compact-WY grouping and only partition independent
output rows/columns.

Complete all missing gates:

```sh
CARGO_NET_OFFLINE=true cargo build --locked --offline --release -p tb-cli --bin tb
CARGO_NET_OFFLINE=true cargo test --locked --offline -p algebra --lib
CARGO_NET_OFFLINE=true cargo test --locked --offline -p dftd4 --lib
CARGO_NET_OFFLINE=true cargo test --locked --offline -p tb --lib
```

Also run focused release-mode bitwise tests and production caffeine6/8/12
energy/iteration checks at `TB_THREADS=1` and requested `TB_THREADS=11`.
Repeat paired uninstrumented timing if rebuilding changes the binary. Report
binary hashes and raw pairs.

If B3 remains exact, passes all suites, retains its large-system stage and
end-to-end gain, and introduces no reproducible small-system regression, return
it as a separately applicable repository-relative inline unified diff against
the untouched archive. Do not couple any other experiment to this patch.

## Third: discover and test one real reduction

Profile the untouched baseline at finer granularity, including temporary timers
and operation/byte counts where hardware counters are unavailable. Inspect both:

- the dominant DSYTRD panel-generation path; and
- the serial KFOCK `product_source`/`cluster1`/`cluster2` and final-lowering
  graph.

Choose the single highest-confidence change whose cost model predicts at least
a 2% caffeine12 end-to-end improvement and that removes arithmetic, packing,
allocation, or full-memory passes rather than merely redistributing the same
work. The solution mechanism is yours to discover from the real code. It may be
an algorithmic reuse, batching, fusion, level-2-to-level-3 transformation, or
elimination of a repeated production computation, but every transformed
scientific operation must remain source-supported and numerically pinned.

Before implementation, state:

- the exact symbols and production call count;
- current and proposed operation/memory-pass counts;
- the affected fraction of end-to-end time;
- the theoretical maximum gain;
- dependency and floating-point-order constraints;
- why this proposal avoids the mechanisms that defeated A2 and B2.

Then implement the smallest complete candidate in an isolated copy and test it.
Do not retain it unless:

- focused numerical tests pass, with bitwise equality wherever current paths
  are bitwise deterministic;
- exact caffeine energies, convergence, and SCF iterations match the candidate's
  untouched baseline on the same host;
- the targeted production stage is faster;
- caffeine12 requested-11/effective-parallel uses at least nine interleaved
  pairs, with positive paired median and at least six pairs favoring the
  candidate;
- caffeine6 and caffeine8 show no reproducible end-to-end regression;
- release build and full algebra, D4, and TB suites pass;
- peak RSS and CPU utilization are reported;
- no dead probes or failed experiments remain.

Keep `TB_THREADS` as the sole thread control. No external LAPACK/BLAS, FFI,
second pool, silent serial fallback, scientific formula/parameter change,
residual-fitted correction, or malformed-state substitution is allowed.

The local acceptance host, which you cannot execute on, is Apple arm64 with
Rust 1.98 nightly. Its current `TB_THREADS=11` medians are:

```text
caffeine6   0.62 s, -4070.910905468435 Ha, 16 iterations
caffeine8   1.13 s, -5427.889112229190 Ha, 16 iterations
caffeine12  2.84 s, -8141.820060058614 Ha, 17 iterations
```

The last caffeine12 digit differs from your Linux baseline because this is a
different target. The primary agent will compare candidate and baseline on the
same Apple binary/toolchain; do not treat the cross-target final digit as a
candidate regression.

## Deliverables

Return:

1. the quantitative failure postmortem;
2. B3's final accepted/rejected verdict and complete verification;
3. the newly proposed reduction's cost model, implementation, and isolated
   verdict;
4. raw paired timing tables, stage profiles, CPU, RSS, exact outputs, commands,
   and test results;
5. a separate inline unified diff for B3 if accepted;
6. a separate inline unified diff for the new reduction if accepted;
7. no production diff for any failed experiment.

Print every accepted patch inline even if you also provide a downloadable copy.
The primary agent will review and reproduce all results locally before merging.

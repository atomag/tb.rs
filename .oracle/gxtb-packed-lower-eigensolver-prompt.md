Continue from your completed `gxtb-parallel-overhead-audit` analysis in this
same ChatGPT project conversation. Reuse the already attached, extracted,
offline-buildable `ctb-rs` source release and your existing baseline evidence.
You have a Rust compiler and may edit/build/profile inside your sandbox.

The user now explicitly asks you to implement and experimentally verify the
first two directions you ranked:

1. Replace the repeated 32-row lower-band GEMM packing with a technically
   complete lower-triangle contraction that retains/reuses packed panels across
   compatible bands and fuses compatible KFOCK final-lowering traversals where
   that measurably helps.
2. Improve the pure-Rust symmetric eigensolver by implementing a genuinely
   blocked/parallel `DSYTRD` and `DORMTR` path with larger trailing updates and
   batched deterministic reflector application. Include the tridiagonal stage
   in the profile so the remaining ceiling is explicit.

These must be real implementations, not threshold tuning, renamed wrappers,
extra thread flags, finer tiling around the same repeated packing, or diagnostic
scaffolding presented as the result. First inspect the real source and choose
the smallest complete algorithms that preserve the existing numerical
contracts. If either proposed direction is technically unsound in this backend,
cannot preserve the required contraction/Householder order, or loses in actual
measurements, demonstrate that, remove the failed experiment from the final
patch, and explain the next source-supported design. Do not retain dead
experimental code.

Keep this work separate from the D4/cohort correctness patch you produced in
the prior response. Performance patches must be returned against the original
attached archive snapshot, without those unrelated D4/cohort edits. Preserve
all unrelated dirty-tree work already present in the archive.

Non-negotiable repository constraints:

- `TB_THREADS` remains the sole thread control. Do not add another flag, pool,
  executor, or silent serial fallback.
- No external LAPACK, BLAS/LAPACK FFI, or LAPACK crate. Work only in the
  project's pure-Rust algebra implementation.
- Do not change g-xTB/GFN2/D4 equations, coefficients, damping functions,
  selectors, scientific wiring, or accumulation semantics.
- Do not invent a scientific correction from residuals.
- Preserve deterministic arithmetic. The lower-triangle backend must retain the
  contraction-index order and reflection/lowering semantics. Eigensolver
  changes must preserve the project's LAPACK parity conventions, eigenvalue
  ordering, eigenvector convention/sign handling, residual bounds, and SCF
  behavior.
- No malformed-state fallback, partial result, or swallowed worker failure.
- Avoid broad defensive tests. Add only focused, non-vacuous algorithm/parity
  tests that pin new behavior not already covered.

Required experimental structure:

A. Preserve an untouched baseline binary and record compiler, target, CPU,
   cgroup/affinity, effective worker capacity, and binary hash.

B. Build and measure three isolated variants against the same baseline:

   1. packed-lower/KFOCK implementation only;
   2. blocked `DSYTRD`/`DORMTR` implementation only;
   3. both accepted implementations combined.

Do not attribute a combined result to one component. Interleave baseline and
variant measurements to reduce drift.

C. Profile the real production caffeine path using the repository's existing
diagnostics. At minimum report:

- full SCF wall time and end-to-end wall time;
- KFOCK total plus main products, `product_source`, `cluster1`, `cluster2`,
  final lowering/products, number of packed regions/panels, packing bytes or a
  defensible measured proxy, cohort dispatch count, and time;
- generalized congruence reduction, `DSYTRD`, tridiagonal eigensolve,
  `DORMTR`, and eigenvector back-transformation;
- effective CPU utilization and peak RSS.

Use hardware counters when available. If unavailable, state that clearly and
do not turn cache/bandwidth hypotheses into measured facts.

D. Run one warmup and at least five interleaved measured release runs for
baseline and each retained variant at `TB_THREADS=1` and the largest effective
worker count. Also issue `TB_THREADS=11` as requested and report if the
environment caps it. Benchmark:

- `bench_data/caffeine6_dense.xyz`;
- `bench_data/caffeine8_dense.xyz`;
- `bench_data/caffeine12_dense.xyz`.

If the full matrix would be prohibitively long, caffeine6 must receive the full
five-run A/B campaign; caffeine8/caffeine12 may receive at least three
interleaved runs, but label that limitation.

For every run verify and report exact total energy, convergence, SCF iteration
count, median wall time, spread, speedup, and median peak RSS. Do not claim a
gain when ranges overlap without an appropriate uncertainty statement.

E. Verification gates:

```sh
CARGO_NET_OFFLINE=true cargo build --locked --offline --release -p tb-cli --bin tb
CARGO_NET_OFFLINE=true cargo test --locked --offline -p algebra --lib
CARGO_NET_OFFLINE=true cargo test --locked --offline -p dftd4 --lib
CARGO_NET_OFFLINE=true cargo test --locked --offline -p tb --lib
```

Run focused release-mode lower-GEMM bitwise tests, eigensolver eigenvalue and
eigenvector/residual tests, and the existing ignored GEMM crossover measurement
where relevant. Test serial and parallel results across awkward matrix sizes,
worker counts, lower-triangle boundaries, repeated/clustered eigenvalues, and
the actual AO sizes 396, 528, and 792. Exact end-to-end energy and iteration
parity are mandatory.

Before editing, inventory the existing implementation and state what context is
missing. Then implement, compile, profile, test, and benchmark. Distinguish
measured facts, source-supported conclusions, estimates, and blocked checks.

Deliver:

1. a concise verdict for each direction: accepted, rejected, or still
   experimental, with measured evidence;
2. changed files and an explanation of the actual algorithm implemented;
3. exact build/test/profile/benchmark commands and outputs;
4. baseline-versus-A-versus-B-versus-combined tables for time, speedup, and RSS;
5. remaining serial fractions and the next limiting stage;
6. a repository-relative unified diff inline in the answer for only the
   retained performance changes, plus a downloadable patch if convenient.

Do not say files were changed without printing the inline patch. Do not claim
success from compilation alone. The primary agent will inspect and reproduce
the patch locally before accepting it.

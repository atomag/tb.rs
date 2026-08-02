You start with no memory of this repository. The attached ZIP is the complete
buildable project context for this review. Inventory it first and report any
missing build or runtime context before drawing conclusions. SOURCE_RELEASE.md
describes the archive, exact offline commands, exclusions, toolchain, current
benchmark, and verification results. AGENTS.md is authoritative.

Objective: independently diagnose why ctb.rs g-xTB parallel scaling is weak,
identify the actual algorithmic and implementation overhead, and produce the
smallest technically complete corrections plus a verification plan. This is a
pure-Rust xTB implementation. It intentionally translates and optimizes its own
LAPACK routines and must not use external LAPACK, MKL, OpenBLAS, netlib, FFI, or
Rust LAPACK crates. There must be one runtime thread control, TB_THREADS. Do not
add another thread flag or nested private pool. No silent fallback is allowed.
Do not change production g-xTB equations, coefficients, damping, selectors, or
wiring without an evidence source permitted by AGENTS.md.

Observed evidence:

- KFOCK exchange was about 32.6% of an SCF iteration and is the largest serial
  block.
- Sending its GEMM work through the parallel backend did not help: roughly
  89.4 ms serial versus 94.7 ms with threads.
- The eigensolve achieved only about 1.30x.
- Current caffeine6 end-to-end release timing, one warmup plus five measured
  runs: TB_THREADS=1 median 0.75 s and 135.0 MiB peak RSS; TB_THREADS=11 median
  0.56 s and 159.6 MiB. Both produce -4070.910905468435 Ha and converge in 16
  iterations.
- Larger replicated caffeine systems approach external xtb runtime more closely
  than expected, suggesting an unfavorable scaling term or repeated work.
- Recent work routed dense density/X projector products through the existing
  algebra backend and reduced repeated D4S-rev reference-weight calculations by
  computing per (atom, partner species). It also removed malformed-state
  truncation/zero substitution. Do not redo those changes.

Required investigation:

1. Build the archive with:
   CARGO_NET_OFFLINE=true cargo build --locked --offline --release -p tb-cli --bin tb
   Compile or run the relevant existing tests using the commands in
   SOURCE_RELEASE.md. Clearly separate reproduced facts from hypotheses and
   checks blocked by your environment.
2. Trace the real caffeine6 SCF call path, especially KFOCK exchange, GEMM
   dispatch, persistent worker/cohort synchronization, allocation and copying,
   reductions, eigensolver parallel work, density/X construction, D4, and any
   work repeated per spin, shell, atom pair, or SCF cycle. Cite repository paths
   and symbols.
3. Explain why the present parallel GEMM route loses time. Quantify or bound
   dispatch, barrier, task-granularity, packing/transposition, cache/memory
   bandwidth, load-balance, false-sharing, and serial-fraction costs where the
   source permits. Distinguish algorithmic overhead from thread-runtime
   overhead.
4. Rank clean algorithm-level improvements by expected end-to-end gain,
   implementation surface, numerical risk, memory/RSS cost, and scaling range.
   Prefer eliminating repeated work, changing contraction/order, batching or
   fusing existing computations, and raising useful work per dispatch over
   fine-grained tiling.
5. Audit the current cleanup for correctness risks, especially the new exact
   shape/channel invariants and release-mode assert cost. Identify any invariant
   that rejects a valid state, any remaining silent fallback in the scoped
   g-xTB/GFN2/D4/algebra path, or any assertion placed inside a materially hot
   loop.

If you find a correction that is source-supported, formula-preserving, and
likely worthwhile, implement the smallest complete version in your sandbox.
Return a repository-relative unified diff inline in your answer even if you
also provide a downloadable patch. Preserve unrelated dirty-tree work. Do not
invent scientific behavior. Report every changed file and the exact build,
test, and benchmark commands and outputs you actually ran. Do not claim a gain
without an A/B measurement from equivalent release builds.

Acceptance gates for any proposed patch:

- existing algebra, D4, and TB library tests remain green;
- caffeine6 energy remains -4070.910905468435 Ha and 16 SCF iterations;
- compare one warmup plus at least five runs at TB_THREADS=1 and TB_THREADS=11,
  recording median wall time and peak RSS;
- no new thread-control surface, no external LAPACK, no silent fallback, and no
  unsupported scientific formula/wiring change;
- state remaining uncertainty and any larger-system benchmark needed before
  production adoption.

Do not give a generic parallelism essay. Review and, where justified, compile
and modify this exact archive.

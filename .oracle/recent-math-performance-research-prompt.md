You start without memory of this repository. The attached offline source ZIP is
the complete buildable ctb.rs project context. The attached Oracle reports
contain measured performance experiments that must inform, but not constrain,
your independent research.

As of 2026-08-02, research recent mathematical and numerical-linear-algebra
advances that could produce a materially better exact algorithm for this
project's g-xTB large-molecule runtime. Browse the web and cite primary sources:
papers, authors' preprints, official project documentation, and source from
released research implementations. Do not rely on unsourced summaries.

The practical target is Apple arm64, roughly 11 workers, dense AO dimensions
396, 528, and 792, repeated across 16-17 SCF iterations. The current bottlenecks
are:

- pure-Rust generalized symmetric eigensolve, especially one-stage DSYTRD panel
  generation, tridiagonal eigensolve, and DORMTR;
- serial or weakly scaling KFOCK source/cluster/final-lowering work;
- memory traffic, packing, and synchronization at these medium matrix sizes.

Prior experiments established:

- lowering GEMM thresholds and finer tiling do not help;
- per-worker lower-triangle packing improved a synthetic kernel but not
  end-to-end runtime;
- packing one shared panel added synchronization and made four-worker kernels
  20-30% slower;
- optimizing DSYTRD's trailing rank-2k update targeted only about 9% of DSYTRD;
- retaining the existing eight-reflector grouping while partitioning independent
  DLARFB output slices is promising: about 1.74x DORMTR and 4% caffeine12
  end-to-end improvement on a four-CPU Linux VM;
- DSYTRD panel generation remains dominant.

The repository constraints are absolute:

- pure Rust implementation; no external LAPACK/BLAS library, FFI, or LAPACK
  crate;
- `TB_THREADS` is the sole thread control and existing cohort is the only
  worker runtime;
- deterministic numerical behavior and current LAPACK/g-xTB conventions;
- no approximate exchange, fitted correction, changed scientific formula,
  reduced-precision production shortcut, or silent fallback;
- current production needs more than half the eigenvectors, so a simple
  selected-spectrum solver is not automatically beneficial.

Search especially, but not exclusively, for work published or substantially
advanced during 2020-2026 on:

- communication-avoiding or two-stage symmetric tridiagonalization;
- successive band reduction, tiled/bulge-chasing eigensolvers, and compact
  Householder representations;
- deterministic parallel divide-and-conquer or MRRR improvements;
- algorithms that avoid explicit eigenvectors or reduce back-transformation
  while still producing the occupied density required by SCF;
- exact density-matrix/projector construction that could replace unnecessary
  full eigenvector work without approximating the physics;
- exact tensor/contraction restructuring, symmetry, sparsity, or low-rank
  identities applicable to KFOCK at molecular AO sizes;
- cache-oblivious or communication-lower-bound-achieving algorithms whose
  constants are plausible at n=396-792, not only distributed matrices with
  n>>10,000.

Distinguish a mathematical reduction from a faster implementation of the same
work. Reject ideas that merely move work, require distributed-memory scale,
depend on GPU hardware, change floating-point association incompatibly, or have
crossovers far above this project.

For each serious candidate:

1. cite the exact primary source and relevant equation/algorithm;
2. state whether it is exact or approximate;
3. map it to repository paths and current production data flow;
4. give operation count, memory-traffic/synchronization model, extra RSS, and
   numerical-order implications;
5. estimate crossover and maximum end-to-end gain from the attached measured
   fractions;
6. identify the smallest isolated prototype and decisive falsification test;
7. explain why it avoids the failures in the attached experiments.

Rank the best three implementable ideas. Then recommend one next experiment
with a concrete, source-supported algorithm outline and acceptance protocol.
Be willing to conclude that no recent breakthrough improves on careful blocked
Householder methods at these dimensions.

Do not implement code in this research turn. The output is a sourced technical
research memo for a subsequent implementation decision.

# Shared SYGVD Execution Workspace Design

## Goal

Reduce retained g-xTB PF-SCF and periodic Reynolds memory without adding
arithmetic, reconstruction, synchronization, or per-cycle allocation overhead.

## Evidence

The caffeine12 PF-SCF heap retains six square matrices for every local problem:

- previous local density;
- current local density;
- prepared overlap Cholesky factor;
- cached congruence matrix `X = U^-1`;
- cached transpose `X^T`;
- congruence reduction workspace.

The 17 dimer problems therefore retain 103 allocator-rounded 144 KiB buffers,
and the 12 monomer problems retain 73 allocator-rounded 48 KiB buffers after
including one worker buffer of each size. The setup-only Cholesky factor remains
live after `X` and `X^T` have been built. The congruence workspace and DSYEVD
scratch are private to each problem even though each worker solves its assigned
problems sequentially.

Fresh caffeine12 energy-only baselines for the current optimized binary are:

| Threads | Median time | Median peak RSS |
| --- | ---: | ---: |
| 1 | 3.16 s | 406.375 MiB |
| 4 | 1.72 s | 412.781 MiB |

## Ownership Design

Split prepared SYGVD state from mutable execution storage.

Prepared state remains solver-owned:

- matrix order;
- `X`;
- materialized `X^T`.

Execution storage moves into a reusable workspace:

- the square congruence product buffer;
- DSYEVD scratch;
- internal eigenvalue scratch.

The overlap Cholesky factor, its diagonal inverse, and triangular-solve packing
storage are released explicitly after a caller declares preparation complete.
They are setup artifacts and are not read by prepared solves.

The ordinary solver API keeps an owned execution workspace, preserving existing
call sites. A new prepared-solve entry point accepts an external workspace.
PF-SCF creates monomer and dimer workspaces per actual worker. Periodic Reynolds
creates one workspace because its equal-sized sectors are solved sequentially.

## Preserved Performance Decisions

- Retain both `X` and `X^T`. Reconstructing the transpose or using a transposed
  view would change the hot GEMM access pattern.
- Retain both local density generations. They permit deterministic assembly
  without locks or full global per-worker update matrices.
- Allocate external workspaces during setup and reuse them for every cycle.
- Perform no Cholesky factorization, inverse construction, or new matrix copy in
  an SCF cycle.
- Preserve the current worker partition and numerical operation order.

## Rejected Alternatives

Packed local densities could reduce storage further, but require a full-density
temporary plus packing and packed-index assembly. This is deferred because the
runtime tradeoff is uncertain.

Dropping `X^T`, reconstructing overlap factors, or returning to triangular
solves saves memory by adding hot-path work. Those approaches violate the
no-overhead requirement.

## Validation

1. A focused algebra test must show that a solver still produces the same
   selected generalized eigenpairs after setup storage is released and an
   external workspace is supplied.
2. Existing spatial projector and periodic translation tests must pass.
3. The complete `tb` library suite must pass.
4. Caffeine6/8/12 energy, gradient, and virial results must retain the existing
   iteration counts and remain within the `1e-3` relative acceptance cap.
5. RhO2 PBC energy and derivatives must agree with the pre-change binary within
   roundoff or the existing acceptance cap.
6. Live heap inspection must show the setup factor and per-problem execution
   buffers are no longer retained.
7. Interleaved optimized benchmarks must show reduced RSS and no repeatable
   runtime regression beyond one percent. A regression over that gate rejects
   the change.

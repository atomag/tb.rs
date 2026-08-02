# Exact-grouping parallel DLARFB design

## Objective

Reduce the `DORMTR` portion of the pure-Rust symmetric eigensolver without
changing Householder grouping or the arithmetic performed for any output
element.

The production path is:

```text
DSYEVD
  -> DORMTR
  -> DORMQL or DORMQR
  -> DLARFT for one eight-reflector block
  -> DLARFB to apply that block
```

`ILAENV` fixes the real-valued `DORMQL`/`DORMQR` block size at eight. The
previous 32-reflector experiment changed floating-point association and was
slower. This design leaves the block size and compact-WY representation
unchanged.

## Considered approaches

1. **Partition independent DLARFB output slices.** For left application,
   partition output columns and the matching rows of `WORK`. For right
   application, partition output rows and matching rows of `WORK`. Each worker
   calls the unchanged serial `dlarfb_view` on its own slice. This is the
   selected approach because it introduces no cross-worker reduction and keeps
   each output element's operation order unchanged.

2. **Parallelize internal GEMMs globally.** This would broaden nested scheduling
   across every LAPACK caller and make ownership and crossover behavior harder
   to control. It is not selected.

3. **Increase the reflector block size.** The tested 32-reflector variant
   regressed `DORMTR` and changed the final caffeine12 digit. It is rejected.

## Components and data flow

`dlarfb_view` remains the serial, validated implementation.
`dlarfb_parallel_view` validates once, selects a worker count from the existing
`TB_THREADS` policy, partitions `C` and `WORK` into disjoint views, and invokes
the serial implementation in the existing persistent cohort.

- Side `L`: split `C` on `Axis(1)` and `WORK` on `Axis(0)`.
- Side `R`: split both `C` and `WORK` on `Axis(0)`.
- `V` and `T` are immutable and shared.
- Nested GEMM/TRMM work stays serial because the cohort marks worker context.
- Worker errors are impossible after top-level validation; any violation
  propagates as a cohort panic rather than falling back.

`DORMQL` and `DORMQR` call the parallel wrapper. No other LAPACK caller changes.

## Numerical contract

Each output element remains within one worker. It sees the same eight
reflectors, `T`, `V`, contraction order, GEMM microkernel, triangular multiply,
and subtract sequence as the serial call. There is no reduction across workers.
Serial and parallel `C` and `WORK` must therefore match bit-for-bit.

## Verification

One focused parameterized test compares forced multi-worker execution with
`dlarfb_view` using `to_bits()` for:

- left and right application;
- forward and backward storage;
- transpose and non-transpose;
- awkward split boundaries.

After the focused test passes:

1. run the algebra library suite;
2. build the release CLI;
3. run exact caffeine6/8/12 energy and iteration checks;
4. benchmark baseline and candidate binaries with one warmup and interleaved
   paired runs at `TB_THREADS=1` and `TB_THREADS=11`;
5. record wall time and peak RSS.

The experiment is rejected if it changes numerical output or fails to improve
large-system end-to-end time without a reproducible small-system regression.

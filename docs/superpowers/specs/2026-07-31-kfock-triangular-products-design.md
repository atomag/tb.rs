# KFOCK Triangular Products Design

## Goal

Remove work from the normal finite KFOCK path by computing the symmetric
`S * P * S` intermediate in one triangle while retaining the packed pure-Rust
GEMM microkernel and the single `TB_THREADS` worker cohort.

## Production contract

The implementation is real only if all of the following hold:

1. `GxtbKfockDenseFock::production_cache_and_scalar_response_with_nspin_and_exact_blocks`
   invokes the triangular kernel for an ordinary finite SCF density.
2. The reconstructed symmetric intermediate matches the existing full product.
3. A test-only counter proves the production invocation instead of merely
   exercising a helper.
4. Full SCF energy and convergence remain unchanged within the established
   parity tolerance.
5. End-to-end time is measured against commit `b5c891b4`.

## Considered approaches

### Row-banded packed lower product

Split output rows into disjoint bands. For each band, call the existing
`matrixmultiply` kernel for the rectangle strictly below the band and for its
diagonal block. Ignore the diagonal block's upper half, then mirror the computed
lower triangle. Assign bands to the persistent worker cohort.

This retains packed GEMM throughput, computes roughly 52 percent of a full
product with fixed 32-row bands, and adds no thread flag. This is the selected
approach.

### Existing scalar SYR2K

The checked-in algebra SYR2K evaluates scalar dot products and is serial. Wiring
it into production would satisfy the formula superficially but would not be the
optimized implementation. It is rejected.

### Full GEMM with a fused postpass

This can remove one allocation and one matrix addition, but it does not remove
the cubic product. It remains a useful control and may be retained independently
if measured, but it is not the triangular algorithm.

## Algebra

Let `D = P * S`. For exactly symmetric `P` and `S`,

`S * P * S = S * D = D^T * S`.

The product is symmetric, so only its lower triangle is required. The normal
SCF density and overlap are symmetric within the established 32-ulp contract
already used to replace `S * P` with `(P * S)^T`. Generic inputs outside that
contract continue through the existing full product.

For the later product, the recovered worker scales satisfy

`diagonal_scale = 2 * symmetric_pair_scale`.

Therefore the product contribution after worker symmetrization is one triangle
of

`pair_scale * (U * S + S * U^T)`.

This final-stage fusion is a second milestone. It is retained only if its packed
implementation beats the existing full GEMM and postpass.

## Validation

- Algebra lower-product test against full GEMM, including non-multiple band
  dimensions and sliced, non-standard-layout operands.
- KFOCK symmetric-product test for contiguous and scattered exact AO blocks.
- Production-call test that resets and reads a test-only triangular call count.
- Existing full diagnostic replay parity test.
- Full algebra and TB library suites.
- Serial and `TB_THREADS=11` caffeine12_dense end-to-end timing.

## Measured result

Three interleaved release runs against `b5c891b4` on `caffeine12_dense`
produced these medians:

| Threads | Metric | Baseline | Triangular | Change |
|---:|---|---:|---:|---:|
| 1 | KFOCK products | 37.049 ms | 30.762 ms | -17.0% |
| 1 | KFOCK total | 76.631 ms | 71.567 ms | -6.6% |
| 1 | SCF loop | 4729.190 ms | 4669.183 ms | -1.27% |
| 11 | KFOCK products | 6.145 ms | 5.231 ms | -14.9% |
| 11 | KFOCK total | 14.626 ms | 13.545 ms | -7.4% |
| 11 | SCF loop | 2771.575 ms | 2740.208 ms | -1.13% |

Every run converged in 17 iterations to `-714.436720171212 Ha`. The original
64-row experiment was rejected because 13 uneven tasks left a
40-million-operation critical-path band on 11 workers; 32 rows gives 25 tasks.

The final rank-2k fusion was evaluated algebraically but not implemented. Its
two triangular products perform at least the same cubic work as the existing
one full GEMM, and band over-computation raises that to about 104 percent before
dispatch and mirroring. It is not a clean algorithm-level reduction.

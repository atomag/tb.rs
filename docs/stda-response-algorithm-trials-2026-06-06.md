# sTDA Response Algorithm Trials, 2026-06-06

Scope: single-core `stda_response_probe bench_data/caffeine.xyz --states 128` plus
the release `stda_excitations` parity suite.

## Decisions

- Kept: the packed SSPR update now calls an explicit contiguous `saxpy_prefix`
  helper. This matches OpenBLAS' SSPR shape without changing arithmetic order.
- Rejected: CG over the Schur response operator. It cleared a small synthetic
  packed test, but missed the hard CO2 `1e-5 au` gate and broke down on caffeine.
- Rejected: BiCGSTAB-style Krylov over the same operator. It cleared the small
  synthetic packed test, but broke down on water, CO2, and caffeine parity cases.
- Rejected for production: the translated full-upper `SSYTRF`/`SSYTRI`/`SSYTRS`
  baseline. It preserves parity, but the unblocked full-storage path creates far
  more work and memory traffic than packed storage on the caffeine response case.
- Implemented for the full-storage experimental path: a blocked upper
  `SSYTRF` panel factorization shaped like `SLASYF`. It factors one or two
  pivots at a time, stores updated panel columns in `W = U12 * D`, delays the
  leading update, and applies that update through tiled GEMM-shaped loops.
- Implemented for the full-storage experimental path: an upper `SSYTRI2X`-style
  inverse comparator. It performs `SSYCONV`-style conversion, inverts the unit
  upper triangular factor, applies blockwise `inv(U^T) inv(D) inv(U)`, and
  restores the symmetric permutations. It is correct on 1x1 and 2x2 pivot
  tests, but it is slower than the existing unblocked full inverse in the pure
  Rust scalar kernels measured here.
- Added pure Rust f32 panel kernels for the experimental `SYTRI2X` path:
  blocked unit-upper `STRTRI`, unit-upper triangular panel multiply, right-side
  unit-upper triangular solve, and transposed-panel `SGEMM` over contiguous
  slices. These reduce the `SYTRI2X` comparator cost, but still do not beat the
  packed production inverse.
- Reworked the local panel kernels into compiler-friendly counted loops:
  contiguous SAXPY/scale helpers, an eight-lane pointer-counted dot product,
  and a column/SAXPY form for the unit-upper panel multiply. This gives LLVM
  straight-line contiguous memory streams instead of iterator reductions or
  row-major walks over column-major storage.
- Kept production direct inverse path for nonzero frequencies. Current parity
  does not support replacing `SSPTRI` with an iterative Schur contraction path,
  and current timing does not support replacing packed factorization with an
  unblocked full-storage factorization. The blocked factorization now exists,
  but the translated `SYTRI2X` inverse does not yet make full storage worth
  promoting to production.
- Rejected: exact coupled block response solves for nonzero frequencies. The
  algebraic Schur complement is correct, but the caffeine cached std2 reference
  tracks the explicit inverse-Schur route; both f32 packed block solving and a
  pure Rust f64 dense block solve produced `alpha_xx(1.165265080 eV) =
  440.337188720703`, outside the accepted `440.171356` reference window. The
  explicit packed inverse-Schur path passes the same test.

## Measurements

Baseline before this trial:

| Variant | Real s | RSS bytes | Instructions | Cycles | Output |
| --- | ---: | ---: | ---: | ---: | --- |
| Direct inverse baseline | 1.29 | 47,906,816 | 15,266,162,976 | 5,409,378,918 | Reference |

Current accepted change:

| Variant | Real s | RSS bytes | Instructions | Cycles | Output |
| --- | ---: | ---: | ---: | ---: | --- |
| SSPR via `saxpy_prefix` | 1.22 | 46,039,040 | 15,257,119,596 | 5,397,869,536 | Exact diff |
| SSPR via `saxpy_prefix`, repeat | 1.23 | 45,940,736 | 15,256,988,026 | 5,396,520,614 | Exact diff |
| Final packed production recheck | 1.29 | 46,055,424 | 15,280,857,013 | 5,401,996,482 | Exact diff |

Full-storage trial:

| Variant | Real s | RSS bytes | Instructions | Cycles | Output |
| --- | ---: | ---: | ---: | ---: | --- |
| Full-upper unblocked baseline | 5.20 | 80,101,376 | 163,212,303,144 | 20,694,723,629 | Exact diff |
| Full-upper with column-base loops and no inverse column allocation | 3.96 | 79,921,152 | 115,175,855,891 | 15,535,766,872 | Exact diff |
| Full-upper optimized, static frequency only | 0.85 | 63,127,552 | 30,202,141,245 | 3,607,685,086 | Static output |
| Full-upper optimized, one dynamic frequency | 2.18 | 80,281,600 | 61,758,557,773 | 9,444,940,275 | Dynamic output |

The optimized full path still retires roughly 7.5x the instructions of the
accepted packed path for the standard caffeine three-frequency probe. The static
split shows the loss is already present in one full `SSYTRF`/`SSYTRS` solve; the
dynamic split adds the full `SSYTRI` inverse plus another shifted full solve.

Blocked factorization microbenchmarks:

| n | Packed `SSPTRF` ms | Full unblocked ms | Full blocked best ms | Best block |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.201 | 0.682 | 0.293 | 64 |
| 256 | 0.324 | 1.867 | 1.010 | 32 |
| 512 | 1.814 | 11.719 | 7.147 | 16 |

Response-shaped microbenchmarks:

| n | Packed inverse ms | Full blocked + `SYTRI` ms | Full blocked + `SYTRI2X` ms | Packed 3-RHS solve ms | Full blocked 3-RHS solve ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.230 | 0.395 | 0.413 | 0.096 | 0.222 |
| 256 | 0.989 | 1.608 | 1.490 | 0.305 | 0.987 |
| 512 | 8.778 | 13.618 | 11.522 | 2.079 | 7.249 |

`SYTRI2X` block-size sensitivity after the local panel kernels:

| n | Block 16 ms | Block 32 ms | Block 64 ms |
| ---: | ---: | ---: | ---: |
| 128 | 0.384 | 0.392 | 0.458 |
| 256 | 1.513 | 1.538 | 1.632 |
| 512 | 11.485 | 11.665 | 11.906 |

Follow-up kernel trials:

| Trial | Result |
| --- | --- |
| Right-packed `SGEMM_TN` with 1x4 RHS dots | Rejected. Same-binary A/B was inconsistent: one run had `n=512` at `9.998 ms` vs direct `10.047 ms`, the repeat flipped to `10.400 ms` vs direct `10.306 ms`. |
| Packed-both-panel 4x4 `SGEMM_TN` tile | Rejected. `n=512 full_blocked_sytri2x_ms` rose to `11.001 ms`; product accumulators and packing cost outweighed reduced panel reads. |
| Four-column `STRMM_UN` update | Rejected. `n=512 full_blocked_sytri2x_ms` rose to `12.500 ms`; streaming four output columns at once cost more than rereading the small upper-prefix vector. |
| Raw-pointer `STRSM_RU` scale/SAXPY | Rejected. `n=512 full_blocked_sytri2x_ms` was `10.431 ms`, slower than the slice-based helper path. |
| Raw-pointer diagonal-block `STRTRI` | Rejected. `n=512 full_blocked_sytri2x_ms` was `10.215 ms`, above the `10.095 ms` fresh direct baseline. |

BLAS-shape comparison:

- `STRMM_UN` is the specialized `STRMM('L','U','N','U')` case. Reference BLAS
  uses the same column/rank-1 recurrence: for each output column and each
  prefix row `k`, update `B(1:k-1,j)` from `A(1:k-1,k) * B(k,j)`.
- `STRSM_RU` is the specialized `STRSM('R','U','N','U')` case. Reference BLAS
  uses the same forward right-side solve: scale current `B(:,j)`, then subtract
  previous solved columns `B(:,k) * A(k,j)`.
- For `n=512`, `block=16`, this schedule performs about `21.27M` `STRMM_UN`
  multiply-add updates and `0.95M` `STRSM_RU` multiply-add updates. The ratio
  is about `22.3x`, so `STRMM_UN` is the dominant triangular-panel cost by
  algorithmic work, not just Rust overhead.
- Temporary direct timing of the `strtri_unit_upper_blocked` schedule at
  `n=512`, `block=16`, `50` repeats: copy-in `0.011 ms`, `STRMM_UN` `2.252 ms`,
  `STRSM_RU` `0.103 ms`, copy-out `0.010 ms`, diagonal `STRTRI` `0.012 ms`.
  The useful target is therefore reducing or reshaping the left-side
  triangular multiply; panel copies and right-side solve are secondary.

Conclusion: the blocked panel factorization is useful as an algorithmic
building block, cutting full factorization time by roughly 1.6-2.3x. It is not
yet useful as a production response replacement because packed factorization is
still faster. The first local Level-3-shaped kernels reduced the `n=512`
`SYTRI2X` comparator from the earlier `25.456 ms` to `22.673 ms`; rewriting the
hot loops into compiler-friendly contiguous counted loops reduced it further to
`11.522 ms`, now faster than full blocked `SYTRI` (`13.618 ms`) in this
microbenchmark. It still loses to packed inverse (`8.778 ms`), so full storage
remains experimental.

Blocked `STRMM_UN` source-panel trials:

- Kept only the scalar `STRMM_UN` reference and the packed-source MR4 trial in
  test code. The no-pack MR8 and packed-source MR8 helpers, correctness tests,
  and benchmark columns were removed after the timing below showed no useful
  production path.
- Correctness matched the scalar/naive product with `max_abs_diff=0`.
- Timing from `cargo test -p tblite bench_strmm_un_panel_scalar_vs_blocked --release -- --ignored --nocapture`:

| rows | cols | Scalar ms | No-pack MR8/NR4/KC16 ms | Packed-source MR4/NR4/KC16 ms | Packed-source MR8/NR4/KC16 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 16 | 0.011 | 0.024 | 0.015 | 0.017 |
| 256 | 16 | 0.044 | 0.090 | 0.045 | 0.053 |
| 512 | 16 | 0.169 | 0.342 | 0.145 | 0.187 |

The no-pack kernel is rejected. It reuses output tiles better, but introduces
strided reads of the source panel across columns and much higher register
pressure. Packing only the tiny `KC * cols` source panel into row-major scratch
fixes the source read pattern, and the MR4/NR4 kernel becomes useful for large
isolated panels. MR8 remains slower because the larger accumulator set creates
too much register pressure.

The packed MR4 kernel is not wired into `SYTRI2X`: a thresholded `start >= 256`
trial preserved correctness but made the full path slower. Fresh scalar
baseline before the threshold trial had `n=512 full_blocked_sytri2x_block_16`
at `10.295 ms`; the thresholded packed-source run reported `10.732 ms`, then
`11.093 ms` on repeat. The scalar schedule was restored. The isolated kernel
win does not yet survive the complete inverse schedule.

Final cleanup recheck after removing the MR8 benchmark paths:

| rows | cols | Scalar ms | Packed-source MR4/NR4/KC16 ms | Max abs diff |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 16 | 0.012 | 0.014 | 0.000e0 |
| 256 | 16 | 0.041 | 0.040 | 0.000e0 |
| 512 | 16 | 0.161 | 0.135 | 0.000e0 |

Direct in-place `STRTRI` panel update:

- Replaced the temporary `a -> panel -> a` copy schedule inside
  `strtri_unit_upper_blocked` with direct updates to the target matrix columns.
- The first raw-pointer attempt preserved correctness but made the full
  response inverse path slower, likely because it lost useful no-alias slice
  information.
- The retained implementation uses `split_at_mut` to expose disjoint source and
  target columns while reusing the same contiguous SAXPY/scale helpers as the
  copied-panel path.
- Correctness matched the copied-panel schedule and the full upper inverse
  checks.
- Timings were noisy. Two runs after the retained split-slice implementation:
  `n=512 full_blocked_sytri2x_block_16` reported `11.283 ms`, then `10.107 ms`.
  The final formatted-code run reported `10.974 ms`. The comparable
  copied-panel runs in this investigation were roughly `10.295-10.859 ms`.
  Treat this as a small/noisy memory-traffic cleanup rather than a decisive
  algorithmic speedup.

Direct in-place `SYTRI2X` `U01` panel update:

- Removed the large `u01` scratch panel and the `a -> u01 -> a` trip from the
  experimental `SYTRI2X` inverse comparator.
- The retained path keeps two small row scratch buffers, applies `D^-1` to the
  `U01` panel in place, accumulates `U01(original)^T * D^-1 * U01(original)`
  directly into the destination upper block, then applies the `U^T` panel
  multiply in place.
- Added a regression that compares the direct panel phase against the old
  copied-panel phase with both 1x1 and 2x2 pivots.
- Final same-binary recheck:
  `n=512 full_blocked_sytri2x_ms=10.269 ms`,
  `full_blocked_sytri2x_block_16_ms=10.354 ms`, and
  `packed_inverse_ms=8.479 ms`. The cleanup removes avoidable panel memory
  traffic but still does not make full storage a production win.

## Failed Inverse-Free Trials

CG production trial:

- `stda_excitations`: 21 passed, 2 failed.
- CO2 `alpha(1.165265080 eV)[2,2]` differed by `1.168e-5 au`, above the
  hard `1e-5 au` gate.
- Caffeine failed with `response CG lost positive curvature`.

BiCGSTAB-style production trial:

- `stda_excitations`: 17 passed, 6 failed.
- Water and CO2 response tests failed with `response Krylov has zero correction`
  after 3-4 iterations.
- Caffeine failed with the same zero-correction breakdown at iteration 199.

Full-storage production trial:

- `stda_excitations`: 23 passed.
- `diff -u /tmp/ctb_caffeine_baseline.out /tmp/ctb_caffeine_full_upper_opt.out`
  was empty.
- Rejected because the measured work increased from about 15.26B retired
  instructions to about 115.18B retired instructions.

Direct block-Schur solve:

- The equivalent nonzero-frequency system is
  `[A+B  -wI; -wI  A-B] [x; y] = [b; 0]`, whose Schur complement is
  `(A+B - w^2 (A-B)^-1) x = b`.
- This avoids explicitly building `(A-B)^-1`, but it is not the current std2
  parity contract. The small synthetic Schur test matched, but caffeine
  dynamic response did not: both the f32 packed block solve and a pure Rust f64
  dense block solve returned `alpha_xx(1.165265080 eV) = 440.337188720703`
  versus the cached std2 `440.171356` value. Restoring the explicit
  inverse-Schur route made the caffeine test pass.
- Revisit this only after a real blocked `SSYTRF`/`SSYTRF_AA` panel path exists
  and passes parity against std2, because then the block system can use Level-3
  updates and batched three-RHS solves without changing the numerical contract.

## Verification

- `cargo test -p tblite --test stda_excitations --release -- --nocapture`
  passed: 23 passed.
- `cargo test -p tblite sytri2x_u01_direct_panel_matches_copied_panel_phase --release -- --nocapture`
  passed.
- `cargo test -p tblite upper --release -- --nocapture` passed: 13 passed,
  1 ignored.
- `cargo test -p tblite bench_strmm_un_panel_scalar_vs_blocked --release -- --ignored --nocapture`
  passed and produced the final MR4-only timing table above.
- `cargo test -p tblite bench_full_upper_factorization_variants --release -- --ignored --nocapture`
  passed and produced the final `SYTRI2X` recheck above.
- `cargo test -p tblite saxpy_prefix_updates_contiguous_column_slice --release`
  passed.
- `cargo test -p tblite full_upper --release` passed: 3 passed.
- `cargo test -p tblite full_upper --release -- --nocapture` passed after the
  blocked panel and `SYTRI2X` implementation: 6 passed.
- `cargo test -p tblite sytri2x_full_upper_inverse_matches_unblocked --release -- --nocapture`
  passed.
- `cargo test -p tblite strtri_unit_upper_blocked_matches_unblocked --release -- --nocapture`
  passed.
- `cargo test -p tblite sgemm_tn_upper_matches_naive_panel_product --release -- --nocapture`
  passed.
- `cargo test -p tblite strmm_ut_panel_matches_naive_product --release -- --nocapture`
  passed.
- `cargo test -p tblite bench_full_upper_factorization_variants --release -- --ignored --nocapture`
  passed and produced the blocked-factorization and `SYTRI2X` timing tables
  above.
- `diff -u /tmp/ctb_caffeine_baseline.out /tmp/ctb_caffeine_saxpy.out` was
  empty.
- `diff -u /tmp/ctb_caffeine_baseline.out /tmp/ctb_caffeine_saxpy_2.out` was
  empty.
- `diff -u /tmp/ctb_caffeine_baseline.out /tmp/ctb_caffeine_full_upper_opt.out`
  was empty.
- `diff -u /tmp/ctb_caffeine_baseline.out /tmp/ctb_caffeine_final_packed_2.out`
  was empty.
- `cargo fmt --check && git diff --check` passed.

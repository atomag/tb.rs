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
- Kept production direct inverse path for nonzero frequencies. Current parity
  does not support replacing `SSPTRI` with an iterative Schur contraction path,
  and current timing does not support replacing packed factorization with an
  unblocked full-storage factorization. The blocked factorization now exists,
  but the translated `SYTRI2X` inverse does not yet make full storage worth
  promoting to production.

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
| 128 | 0.036 | 0.197 | 0.106 | 32 |
| 256 | 0.201 | 1.449 | 0.773 | 32 |
| 512 | 1.803 | 11.266 | 5.626 | 32 |

Response-shaped microbenchmarks:

| n | Packed inverse ms | Full blocked + `SYTRI` ms | Full blocked + `SYTRI2X` ms | Packed 3-RHS solve ms | Full blocked 3-RHS solve ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.123 | 0.215 | 0.398 | 0.058 | 0.128 |
| 256 | 0.914 | 1.513 | 2.651 | 0.297 | 0.881 |
| 512 | 8.583 | 12.304 | 22.673 | 2.096 | 6.974 |

`SYTRI2X` block-size sensitivity after the local panel kernels:

| n | Block 16 ms | Block 32 ms | Block 64 ms |
| ---: | ---: | ---: | ---: |
| 128 | 0.343 | 0.356 | 0.387 |
| 256 | 2.770 | 2.725 | 2.721 |
| 512 | 24.681 | 24.168 | 23.161 |

Conclusion: the blocked panel factorization is useful as an algorithmic
building block, cutting full factorization time by roughly 1.7-2.1x. It is not
yet useful as a production response replacement because packed factorization is
still faster. The local Level-3-shaped kernels reduced the `n=512` `SYTRI2X`
comparator from the earlier `25.456 ms` to `22.673 ms` by default. This still
loses to full blocked `SYTRI` (`12.304 ms`) and packed inverse (`8.583 ms`), so
full storage remains
experimental.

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
- This avoids explicitly building `(A-B)^-1`, but it factors a `2n x 2n`
  indefinite matrix for each frequency. With unblocked full-storage
  factorization already slower at `n`, the dense unblocked `2n` path is not a
  viable production route.
- Revisit this only after a real blocked `SSYTRF`/`SSYTRF_AA` panel path exists
  and passes parity, because then the block system can use Level-3 updates and
  batched three-RHS solves.

## Verification

- `cargo test -p tblite --test stda_excitations --release -- --nocapture`
  passed: 23 passed.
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

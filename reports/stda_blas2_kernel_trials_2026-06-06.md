# sTDA BLAS-2 Kernel Trials, 2026-06-06

Scope: single-core `stda_response_probe` on `bench_data/caffeine.xyz --states 128`.

Command shape:

```sh
cargo build -p tblite --example stda_response_probe --release
/usr/bin/time -l env \
  TB_THREADS=1 TB_H0_THREADS=1 RAYON_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 \
  target/release/examples/stda_response_probe bench_data/caffeine.xyz --states 128
```

All trial outputs matched the baseline probe text exactly by `diff -u`.

## Result

No production kernel rewrite was kept. The current iterator-shaped packed kernels remain the best measured form on this target. Several variants lowered retired instructions, but every such variant increased cycles on the caffeine response probe.

## Measurements

| Variant | Real s | Instructions | Cycles | Decision |
| --- | ---: | ---: | ---: | --- |
| Baseline | 1.64 | 15,271,196,617 | 5,404,074,599 | Reference |
| Baseline repeat | 1.23 | 15,272,576,942 | 5,404,464,695 | Reference |
| Raw pointer leaf kernels for scale/axpy/dot/SSPR/SPMV | 2.42 | 51,669,820,323 | 8,882,807,003 | Rejected |
| Raw pointer leaf kernels with inline hints | 2.44 | 51,720,000,575 | 8,891,497,253 | Rejected |
| Split SPMV into separate SAXPY and dot loops | 1.77 | 15,698,290,404 | 6,117,194,680 | Rejected |
| Two-column SPMV helper for 2x2 SSPTRI pivots | 1.59 | 15,287,115,666 | 5,411,071,883 | Rejected |
| Two-column SPMV plus branchless SSPR | 1.62 | 15,267,529,028 | 5,437,815,853 | Rejected |
| Branchless SSPR only | 1.58 | 15,257,971,140 | 5,419,637,919 | Rejected |
| Netlib-style SSPR with `chunks_exact` unroll | 2.21 | 42,744,847,687 | 8,004,924,763 | Rejected |
| Netlib-style SSPR with indexed four-lane unroll | 2.38 | 56,190,596,853 | 8,689,682,032 | Rejected |
| Indexed SPMV row loop over pre-sliced arrays | 1.58 | 15,271,542,480 | 5,420,354,375 | Rejected |
| Inline hints on packed BLAS leaves | 1.59 | 15,286,928,380 | 5,438,810,613 | Rejected |
| Local unchecked SPMV row loop | 1.61 | 15,278,132,082 | 5,462,673,949 | Rejected |
| Fuse returned SPMV dot during each final row update | 1.60 | 15,291,786,632 | 5,431,843,089 | Rejected |
| Fuse returned SPMV dot in final column only | 1.59 | 15,279,149,175 | 5,422,199,912 | Rejected |
| Tight final-column fused SPMV dot | 1.58 | 15,280,382,342 | 5,427,076,429 | Rejected |
| Sliced iterator ISAMAX | 1.91 | 15,232,010,521 | 5,438,124,699 | Rejected |
| Sliced counted-loop ISAMAX | 1.59 | 15,230,784,342 | 5,436,388,396 | Rejected |
| Sliced counted-loop ISAMAX plus branchless SSPR | 1.57 | 15,214,943,573 | 5,425,389,767 | Rejected |
| Pointer-loop ISAMAX | 1.61 | 15,232,536,737 | 5,456,192,780 | Rejected |

## Notes

- SSPR branch removal cuts retired instructions, but the branch matches netlib BLAS and improves cycles here.
- Manual SSPR unrolling is much worse than the existing iterator loop; the safe chunked and indexed forms both generated substantially more work.
- Splitting SPMV into separate SAXPY and dot loops makes memory traffic worse.
- Removing the final SPMV `SDOT` pass is too small a saving and costs more codegen work than it saves in this benchmark.
- The current Rust probe retires fewer instructions than the Fortran/OpenBLAS `std2 -xtb -e 20 -aresp 2` run observed in earlier profiling; the remaining gap is throughput/IPC in the packed inverse path, not simply missing translated BLAS-2 loops.

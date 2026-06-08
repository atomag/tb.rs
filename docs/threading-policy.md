# Threading Policy

The default runtime is serial. Parallel work must be explicitly requested and must stay behind a
shared policy gate so one-core builds and wasm runs do not pay thread scheduling costs by default.

Use `TB_THREADS` to request threading globally. Every project-owned threaded kernel must inherit
that setting by default. Use a kernel-specific variable only to override it for a known hotspot; today
H0 gradients use `TB_H0_THREADS`, generalized reductions use `TB_DSYGST_THREADS`, and triangular
matrix multiplies use `TB_DTRMM_THREADS`. Valid values are `auto` or a positive integer. Invalid
values panic instead of silently falling back.

Thread counts are capped by:

- available host parallelism
- number of independent work items
- estimated work divided by the kernel's minimum work per thread
- target support; `wasm32` stays serial

Do not add Rayon as a default dependency. Prefer `std::thread::scope` for coarse, measured kernels
where the inputs are already split into independent ranges and the merge cost is small. Add a new
kernel-specific environment override only after profiling shows the serial kernel is a real runtime
bucket.

Candidate future kernels should be evaluated in this order:

1. Reduce allocation and memory traffic in the serial path.
2. Prove the loop has independent ranges and deterministic reduction.
3. Use `crate::parallel::thread_count_from_env` and `crate::parallel::balanced_ranges`.
4. Benchmark with `TB_THREADS=1`, `TB_THREADS=auto`, and explicit counts on one-core and multicore
   hosts.

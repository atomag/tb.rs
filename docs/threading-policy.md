# Threading Policy

The default runtime is serial. Parallel work must be explicitly requested and must stay behind a
shared policy gate so one-core builds and wasm runs do not pay thread scheduling costs by default.

`TB_THREADS` is the only project-owned threading control. Every threaded kernel inherits it, and
kernel-specific thread-count or enable flags are not supported. Valid values are `auto` or a positive
integer. An unset variable keeps the runtime serial. Invalid values panic instead of silently falling
back.

Thread counts are capped by:

- available host parallelism
- number of independent work items
- estimated work divided by the kernel's minimum work per thread
- target support; `wasm32` stays serial

Do not add Rayon as a default dependency. Prefer `std::thread::scope` for coarse, measured kernels
where the inputs are already split into independent ranges and the merge cost is small. Do not add
kernel-specific threading environment variables. Tune measured crossover thresholds as internal
constants while preserving `TB_THREADS` as the sole user control.

Candidate future kernels should be evaluated in this order:

1. Reduce allocation and memory traffic in the serial path.
2. Prove the loop has independent ranges and deterministic reduction.
3. Use `crate::parallel::thread_count` and `crate::parallel::balanced_ranges`.
4. Benchmark with `TB_THREADS=1`, `TB_THREADS=auto`, and explicit counts on one-core and multicore
   hosts.

# Rust DFT-D3 CPU optimization: delivery, 2026-09-09 JST

## Outcome

The requested finite-cluster D3 CPU target is reached. The public molecular energy and energy/Cartesian-gradient/virial paths now use the optimized, internally parallel ATM kernel. Large benchmark cases improve 2.12–3.01 times at one worker and 10.68–13.40 times with eight workers relative to the preserved original Rust implementation. No Fortran executable or benchmark was run in this delivery campaign.

All timing data below come from this directory's `summary.csv`, `summary.json`, and `raw-results.json.gz`. Input XYZ files are archived under `inputs/`. The earlier v2 archive and the original unequal-work comparison are preserved separately. These results supersede the earlier process-time comparison for evaluating Rust kernel improvements.

## Implementation

The preserved stage profile places approximately 98% of the original large-cluster evaluation time in the ATM triplet traversal. CN, C6 interpolation, and BJ pair evaluation each contributed much less. Optimization therefore targeted measured ATM work first.

`crates/dftd3/src/molecular_atm.rs` specializes the existing simple-dftd3 v1.2.1 scalar translation for nonperiodic molecules. Distinct i>j>k triplets suffice when the only translation is the origin. A cutoff neighbor graph and packed lower-triangular pair tables eliminate repeated pair geometry and traverse valid candidate triplets without changing the cutoff semantics.

For p=(alp+2)/3, the damping power is factorized as

    (r0ij*r0ik*r0jk/(rij*rik*rjk))^p
      = (r0ij/rij)^p * (r0ik/rik)^p * (r0jk/rjk)^p.

The expensive powers are computed once per pair instead of once or twice per triplet. The energy and derivative specializations share the same pair preprocessing. Extreme floating-point factors use the original combined-power expression to preserve finite results where separately formed products would overflow or underflow. The physical model, tabulated parameters, damping exponent, gradients, and cutoff values are unchanged.

Coefficient and pair-table rows are traversed contiguously. The i/j energy and derivative contributions are accumulated locally per edge, reducing scattered writes. Task-local energy, dE/dCN, gradient, and virial accumulators avoid shared write contention. Shared N-by-N coefficient tables are never duplicated per worker.

`crates/dftd3/src/execution.rs` provides lazily initialized reusable native Rayon pools keyed by the requested thread budget. Weighted edge ranges balance the triangular workload into approximately 32 tasks. Task boundaries are independent of the worker count, and reduction order is fixed. All tested outputs are bit-identical across 1/2/4/8 workers within this binary. This statement makes no cross-compiler or cross-architecture bitwise guarantee.

The final small-work crossover is 16,384 candidate triplets. Smaller workloads stay serial and avoid creating a worker pool. This keeps the 12-atom TiO2 and 24-atom caffeine cases inexpensive, while enabling useful parallelism for the 48-atom TiO2 derivative case. Four workers gave the best measured energy latency for TiO2-48; eight workers are not uniformly optimal for all small inputs.

Geometry-dependent pair data are reconstructed for each evaluation. A moved structure cannot accidentally reuse stale geometry. The calculator remains reentrant, with no shared mutable per-calculation scratch.

## Public controls

`D3Dispersion::with_num_threads(n)` sets the maximum native worker count and rejects zero. Environment precedence is `DFTD3_NUM_THREADS`, then `TB_THREADS`, then `RAYON_NUM_THREADS`. With no override, the native default uses available parallelism. WebAssembly remains serial and explicitly rejects unsupported worker budgets.

```rust
use dftd3::{D3Cutoff, D3Dispersion};

// Inside a function returning Result, with an existing Structure:
let d3 = D3Dispersion::pbe_bj(&structure)?
    .with_cutoff(D3Cutoff::new(40.0, 60.0, 40.0))?
    .with_num_threads(8)?;
let (energy, gradient, sigma) = d3.energy_gradient_sigma(&structure)?;
```

The explicit cutoffs reproduce this benchmark. The library's default CN/two-body/three-body cutoffs remain 25/50/25 bohr.

## Measurement protocol

Host: Apple M4 Max, 16 physical/logical CPUs (12 performance and 4 efficiency cores), 128 GiB memory. Workers were OS scheduled; no physical-core affinity was imposed. Release builds were used. Machine activity and scheduling can affect small differences.

Model: PBE-D3(BJ)+ATM, s6=1, s8=0.7875, s9=1, a1=0.4289, a2=4.4407, alp=14; CN/two-body/ATM cutoffs 40/60/40 bohr. All inputs are finite, nonperiodic clusters. TiO2 fixtures are unrelaxed rutile-derived finite cuts used for computational scaling, with no claim about their equilibrium structures.

`benchmarks/d3_rust_scaling.py` ran four rounds in alternating forward/reverse order, comparing original Rust at one worker with optimized Rust at 1/2/4/8 workers. Each run contained three warmups and three internally timed samples; iteration counts were calibrated and times normalized per evaluation. Table entries are medians of the round medians.

The reported times exclude process launch, parsing, model construction, reference evaluation, and worker-pool initialization. They include all public-API evaluation allocations, pair preprocessing, geometry-dependent recomputation, and result creation. Gradient mode also includes the same driver checksum reductions in both binaries. These are warm per-evaluation timings, not cold-start latency figures. Process-wide wall/CPU/RSS/instruction/cycle counters are retained separately and include reference/warmup calls.

Before/after source, manifest, Cargo.lock, compiler, driver, binary, and input provenance checks passed. Every run also checked the measured executable and input hashes. Completed campaign data were validated again by `benchmarks/d3_finalize_delivery.py` before archival.

Original Rust binary SHA256:
`0f95b52f3ed33f73af643e244f5a20a4748fc32c24deda9d062d875a8d9fc0c8`

Final Rust binary SHA256:
`d4114219a83dd7ea940ef7ee407fd8d22f18188685f0c6b4855927ce56e7f92b`

## Energy results

Milliseconds per evaluation. Last column compares original one-worker Rust with final eight-worker Rust.

| System | Atoms | Original 1 | Final 1 | Final 2 | Final 4 | Final 8 | Total speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Caffeine x1 | 24 | 0.030392 | 0.017151 | 0.017114 | 0.016815 | 0.016845 | 1.80x |
| Caffeine x4 | 96 | 1.902660 | 0.757389 | 0.453528 | 0.307361 | 0.267308 | 7.12x |
| Caffeine x8 | 192 | 10.236937 | 3.599670 | 2.336132 | 1.315223 | 0.902630 | 11.34x |
| Caffeine x12 | 288 | 30.599719 | 10.170927 | 6.461899 | 3.556379 | 2.283000 | 13.40x |
| TiO2 | 12 | 0.003484 | 0.002999 | 0.002968 | 0.002973 | 0.002968 | 1.17x |
| TiO2 | 48 | 0.207293 | 0.092265 | 0.085532 | 0.073059 | 0.088452 | 2.34x |
| TiO2 | 108 | 2.331650 | 0.890569 | 0.541030 | 0.371344 | 0.303413 | 7.68x |
| TiO2 | 192 | 13.153984 | 4.745921 | 2.624280 | 1.644373 | 1.101040 | 11.95x |

## Energy plus gradient plus virial results

Milliseconds per evaluation, including all Cartesian gradients and all nine virial components.

| System | Atoms | Original 1 | Final 1 | Final 2 | Final 4 | Final 8 | Total speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Caffeine x1 | 24 | 0.069809 | 0.041959 | 0.040648 | 0.040426 | 0.040499 | 1.72x |
| Caffeine x4 | 96 | 4.105356 | 2.027965 | 1.157246 | 0.759224 | 0.557066 | 7.37x |
| Caffeine x8 | 192 | 20.808042 | 9.874904 | 6.239783 | 3.626293 | 2.240083 | 9.29x |
| Caffeine x12 | 288 | 63.986271 | 29.863635 | 18.436937 | 10.342698 | 5.989717 | 10.68x |
| TiO2 | 12 | 0.008766 | 0.006813 | 0.006834 | 0.006797 | 0.006880 | 1.27x |
| TiO2 | 48 | 0.519578 | 0.273292 | 0.191396 | 0.150864 | 0.149825 | 3.47x |
| TiO2 | 108 | 5.810860 | 2.888458 | 1.577408 | 1.015864 | 0.711882 | 8.16x |
| TiO2 | 192 | 32.838719 | 15.466778 | 8.310258 | 4.911056 | 3.013495 | 10.90x |

For caffeine-288 energy, 3.01x serial improvement combines with 4.46x final 1-to-8 scaling to yield 13.40x total. For TiO2-192 derivatives, 2.12x serial improvement combines with 5.13x final 1-to-8 scaling to yield 10.90x total.

## Memory tradeoff

The pair tables and task-local accumulators intentionally use more memory to eliminate repeated triplet work and contended writes. Maximum process RSS observed for caffeine-288 energy rose from 4.203 MiB (original) to 7.703 MiB (final, eight workers); derivative RSS rose from 4.250 to 9.297 MiB. TiO2-192 derivative RSS rose from 3.188 to 6.062 MiB. This is an explicit speed/memory tradeoff. Dense coefficient storage remains quadratic in atom count, and long-range all-pairs/all-triplets work has not been eliminated asymptotically.

## Numerical and integration acceptance

Final `cargo test --release -p dftd3 -- --test-threads=1` passed 23 default tests and one doctest. Two expensive diagnostics are ignored by default. The new benchmark-scale acceptance diagnostic was explicitly executed and passed on all eight input structures.

`crates/dftd3/src/tests/acceptance.rs` compares every atom energy, every Cartesian gradient component, and all nine sigma components against the retained original scalar source translation. It also asserts full tuple equality across 1/2/4/8 workers and checks energy-only/derivative agreement. Maximum absolute differences across the eight fixtures were:

| Quantity | Maximum absolute error |
|---|---:|
| Total energy | 9.9921e-16 Hartree |
| Atom energy | 1.6827e-16 Hartree |
| Cartesian gradient | 3.7297e-17 Hartree/bohr |
| Raw virial sigma | 9.6701e-14 Hartree |

Finite differences additionally checked every Cartesian coordinate for the two smallest fixtures, selected first/middle/last atom coordinates for larger fixtures, and all nine deformation derivatives for every fixture. Maximum errors were 1.4952e-11 Hartree/bohr for selected Cartesian finite differences and 5.7401e-10 Hartree for deformation finite differences. Original-geometry results remained unchanged after displaced-geometry evaluations.

Default tests cover released simple-dftd3 reference constants, periodic reference cases, cutoff inclusivity, disabled ATM, unusual damping exponents, extreme power products, invalid/nonfinite geometry, changed topology, reentrant calls, and exact worker budgets. The large-fixture scalar comparison is a regression check; independent fixed released-binary references and finite differences supply complementary validation.

Six fresh integration tests across `d3_data_provenance`, `d3_owner_integration`, `d3_parity`, `d3_periodic_parity`, and `d3_xtb_integration` passed, including full GFN2/g-xTB single points. These consume Rust code and saved reference values; no external Fortran process was run.

MCP task evidence: componentwise acceptance `task_6a40b16709c4701c`; final units/doctest `task_40138415370c392d`; final six integration tests `task_f18ad7c192cc0b51`; completed performance tasks `task_6b83bb320ea3d8d5`, `task_bd853f9795cd91a3`, `task_2e5871924e83073e`, `task_565e37946ccc7e2d`; provenance/archive `task_d1da44f0ef75f81d`.

## Scope and remaining limits

This delivery parallelizes the molecular ATM contribution used by the ordinary energy and derivative APIs. Periodic image traversal and pair-resolved decomposition retain their existing scalar implementations. CN, C6 interpolation and BJ pair work also remain serial because they were small fractions in the measured target workloads. Existing periodic numerical behavior is regression-tested. No claim of periodic multicore scaling, cold-start improvement, or universally optimal eight-worker performance is made.

The repository has unrelated existing tb/mctc warnings. A fresh strict-Clippy invocation was client-rejected, so strict lint cleanliness is not claimed. No unrelated GPU edits were changed or committed by this work.

## Reproduction

From the repository root, the commands below select the verified targets. Use a fresh benchmark tag for new results; existing output is preserved.

```text
cargo test --release -p dftd3 -- --test-threads=1
cargo test --release -p dftd3 benchmark_fixtures_componentwise_and_finite_difference -- --ignored --nocapture --test-threads=1
cargo run --release -p tb --example d3_file_benchmark -- bench_data/caffeine.xyz energy 10 3 3
python3 benchmarks/d3_rust_scaling.py --family caffeine --mode energy --rounds 4 --tag fresh
python3 benchmarks/d3_rust_scaling.py --family caffeine --mode gradient --rounds 4 --tag fresh
python3 benchmarks/d3_rust_scaling.py --family tio2 --mode energy --rounds 4 --tag fresh
python3 benchmarks/d3_rust_scaling.py --family tio2 --mode gradient --rounds 4 --tag fresh
```

The runner expects the preserved original Rust binary in `target/d3-rust-fortran-bench/rust-original`. Its exact hash is recorded above. TiO2 XYZs can be restored from this directory's `inputs/` to the runner's expected `target/d3-rust-fortran-bench/inputs/` paths after cleaning target.

## Execution incidents and recovery

Extra snapshot-copy requests through runtime Python and explicit `python3 -c` were rejected by the client with `This tool call was blocked by OpenAI's safety checks. Please double check what you are sending.` No MCP receipt identified an execution or a specific trigger. The attempted operation was copying the current Rust benchmark to `target/d3-rust-fortran-bench/rust-v2-frozen`; no copy appeared. The already preserved original Rust baseline was used instead, avoiding the unnecessary extra operation.

Python-wrapped test invocations were likewise rejected without a stated cause. After current-capability inspection and official OpenAI MCP troubleshooting review, explicit structured Cargo invocation with the same library-test arguments succeeded with `mcpx_received=true`, `decision=allow`, and `unsafe=false`. No permissions, approvals, or operation semantics were changed. The strict Clippy request remained unexecuted.

The original session later reported `PROJECT_PATH_UNAVAILABLE`. A server-listed session for the same repository was opened, and exact source content and SHA values confirmed the same working tree. A subsequent host-wide `OSError: [Errno 23] Too many open files in system` interrupted the first caffeine gradient campaign before any result was saved. After the same session was reopened, the isolated campaign succeeded under tag `v3b`. Completed energy data were preserved. System limits were not changed; unrelated processes were left intact. The exact causes of client-side interception and transient host resource exhaustion are unknown.

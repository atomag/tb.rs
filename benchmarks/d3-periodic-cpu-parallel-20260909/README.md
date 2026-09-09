# Periodic CPU D3: parallel delivery, 2026-09-09

## Acceptance

The target is met for the existing perturbed periodic TiO2-192 input, CSO+ATM and explicit Z+ATM, for energy and full analytical derivatives. Efficiency is `T1 / (8*T8)` with the same optimized binary, input, f64 arithmetic, cutoffs, output scope and algorithm at both thread counts. Final acceptance and an independent preceding campaign both passed. These are measured median efficiencies on the M4 Max; they are workload- and host-dependent.

Final warm milliseconds per complete public evaluation (`acceptance-final.csv`):

| Scheme | Output | 1 worker | 4 workers | 8 workers | 1-to-8 speedup | Efficiency at 8 |
|---|---|---:|---:|---:|---:|---:|
| CSO | Energy | 119.588 | 31.954 | 16.471 | 7.260x | 90.75% |
| CSO | Energy + gradient + virial | 284.976 | 76.900 | 39.320 | 7.248x | 90.60% |
| Z | Energy | 118.680 | 31.452 | 16.154 | 7.347x | 91.83% |
| Z | Energy + gradient + virial | 279.539 | 76.092 | 38.788 | 7.207x | 90.09% |

The optimized one-worker path is 5.59-5.67x faster for energy and 3.72-3.73x faster for derivatives than the preserved original Rust measurements. Combining this with parallelism gives 41.0-41.2x and 26.9-27.0x respective improvements over the original serial implementation. The efficiency denominator always uses the new optimized one-worker measurement.

For context, the previous same-host Fortran/8 measurements were 135.504/134.964 ms for CSO/Z energy and 172.698/171.360 ms for derivatives. The new Rust/8 values are about 8.2-8.4x faster for energy and 4.4x faster for derivatives. These Fortran timing results are reused from `../d3-cso-z-cpu-20260909/`; this pass recaptured numerical references without repeating that timing sweep.

## Implementation

`crates/dftd3/src/periodic_atm.rs` and `periodic_atm/kernel.rs` own the new image-triplet implementation. Evaluation-local cutoff neighbor rows avoid repeatedly scanning rejected translations. A bounded pair/image power cache factors the expensive ATM power expression into reusable pair powers. All values remain f64. The original combined expression remains available when individual powers or cache domains are unsuitable; no interaction or cutoff is discarded.

Image work is split into fixed candidate-count packets, approximately 65,536 candidates each on this configuration. Heavy centers enter first, with each center's packets kept adjacent for locality. Rayon work stealing handles the remaining imbalance. Packet boundaries and reductions are independent of worker count.

Workers write into disjoint, padded regions of a flat accumulation arena. The 128-byte guards separate cache-line ownership. Energy, CN adjoints, Cartesian gradients and virial use private accumulation and an ordered final reduction. Shared reference/C6/image tables are never cloned per worker. Energy-only and derivative kernels are separately monomorphized.

Periodic CN, pair evaluation and CN chain-rule stages use the same worker budget. Their callbacks use padded arenas rather than per-task heap allocation. Geometry-only image preparation overlaps CN/C6 preparation; after their dependency boundary, independent pair and ATM work overlap in the same pool. C6 interpolation itself remains a small serial operation whose latency can overlap geometry work. No nested pool can expand the requested budget.

The existing reusable native pool registry is retained. On macOS, dedicated workers use user-initiated QoS at every budget, including one worker. The caller's scheduling policy is unchanged. No hard affinity or CPU-frequency control is imposed. Molecular execution retains its existing specialization. Pair-resolved diagnostic output retains its scalar traversal.

The first balanced implementation plateaued around 88-89% efficiency. Compact-index experiments and intermediate profiles are retained in this directory. The delivered version uses contiguous f64 power tables, padded pair/CN arenas, integer-grid translation lookup and dependency-aware stage overlap. Geometry-dependent data are reconstructed on every evaluation, including repeated and changed geometries.

## Numerical verification

Fresh component references were captured through `reference.f90` using simple-dftd3 v1.6.0, revision `6004cfd62ad2a248ad32167392bd08c674da6161`. The two calls output total energy, all 576 Cartesian components and all nine virial components. Source/library/executable hashes are in `reference-provenance.json`.

Across both schemes and 1/4/8 workers, maximum relative errors versus Fortran were 4.83e-12 for energy, 3.80e-12 for gradient L2 and 2.52e-11 for virial Frobenius norm. Maximum absolute gradient and virial component differences were 7.31e-16 Hartree/Bohr and 3.80e-12 Hartree. Atom energies, gradients and virials were bit-identical across worker counts in the tested binary. Complete records are in `delivery-components.txt`.

The delivery gates pass: 44 default CPU tests; 47 tests with the WebGPU feature; the explicitly selected large componentwise acceptance; one doctest; three xTB owner/integration tests; scoped formatting and diff checks; and Clippy with the three pre-existing baseline lint categories allowed. Default suites retain opt-in hardware/performance tests (four in CPU mode, thirteen with WebGPU); the large TiO2 component test was run explicitly. Coverage includes all seven damping families, chain/slab/bulk and skew cells, self images, cutoff boundaries, full finite differences, changed/restored geometry and lattice, invalid inputs, and concurrent calls. The historical v1.2.1 and corrected v1.6 ATM Cartesian conventions remain distinct.

## Protocol, memory and limitations

Host: M4 Max, 12 performance plus 4 efficiency cores, 128 GiB RAM. Compiler: the repository release profile with Rust 1.100.0-nightly (908501772, 2026-08-30). Both schemes use 25/50/25-Bohr CN/pair/ATM cutoffs and ATM scaling 1. CSO uses PBE parameters; Z uses explicit s6=s8=s9=1, a1=200770, alp=14.

Final acceptance consists of four forward/reverse rounds, 48 measured processes, five timed samples per process and eight complete evaluations per sample. Each process has at least one second of warmup. The timed scope includes image/power reconstruction, allocations, CN/C6, pair/ATM work, derivatives, reductions, checksums and result return. Process launch, parsing, model/pool initialization, warmups and output I/O are excluded.

All measurements and slow samples are retained. The preceding campaign encountered a large serial excursion; the independent final campaign still passed all four targets. One final Z-energy eight-worker round reached 20.780 ms, while the final median was 16.154 ms. The minimum efficiency margin is narrow (Z derivatives: 90.09%); scheduling variability can move individual rounds across 90%. No general 90% guarantee is made for other sizes, cutoffs or hardware.

Median process peak footprints at eight workers are 43.0-47.8 MiB, including allocator/runtime overhead. The optional f64 power cache is bounded at 64 MiB; private scratch scales with atom count times packet count. Memory is exchanged for less repeated geometry and power evaluation.

## Reproduction and provenance

Build the `d3_cpu_damping_benchmark` release example, then run `acceptance.py` with an unused `--label`, `--rounds 4 --iterations 8 --samples 5 --warmup-ms 1000`. The runner refuses overwriting an existing result and verifies input/binary hashes before each measured process. `acceptance-final.json` contains every sample, parameters, counters, load observations, source hashes and the passing target flag. `delivery-provenance.json` confirms the final source, input and binary still match; its derived ratios use the archived earlier baseline. `before.json` identifies the preserved original executable.

No production arithmetic, cutoffs, parameter data or damping conventions were weakened. Changes are uncommitted. Unrelated existing work was left untouched.

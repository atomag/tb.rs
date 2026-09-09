# D3 CSO/Z CPU scaling versus simple-dftd3 v1.6.0

Date: 2026-09-09

## Result

The Rust CPU implementation is substantially faster than tagged simple-dftd3 v1.6.0 on the 288-atom molecular workload at 1, 4, and 8 threads. The periodic 192-atom workload has a different scaling profile: Rust is faster at one thread, while the current Rust periodic traversal is effectively serial and the OpenMP Fortran implementation overtakes it at 4 and 8 threads.

All timings below are milliseconds per complete public evaluation. `gradient` includes energy, all Cartesian gradients, and the full virial tensor.

### Molecular caffeine-288

| Scheme | Mode | Rust 1T | Rust 4T | Rust 8T | Fortran 1T | Fortran 4T | Fortran 8T | Rust 1→8 | Fortran 1→8 | 8T result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CSO | energy | 9.794 | 3.567 | 2.314 | 37.275 | 10.284 | 5.601 | 4.23× | 6.65× | Rust 2.42× faster |
| CSO | gradient | 30.572 | 10.770 | 6.266 | 74.197 | 23.787 | 13.184 | 4.88× | 5.63× | Rust 2.10× faster |
| Z | energy | 9.713 | 3.515 | 2.184 | 36.708 | 10.174 | 5.497 | 4.45× | 6.68× | Rust 2.52× faster |
| Z | gradient | 29.829 | 10.018 | 5.956 | 74.654 | 23.911 | 13.008 | 5.01× | 5.74× | Rust 2.18× faster |

The molecular Rust implementation has a large serial advantage and obtains roughly 4.2–5.0× scaling at eight threads from its parallel molecular ATM path. Fortran scales more strongly, around 5.6–6.7×, but does not erase the Rust serial advantage by eight threads.

### Periodic perturbed TiO2-192

| Scheme | Mode | Rust 1T | Rust 4T | Rust 8T | Fortran 1T | Fortran 4T | Fortran 8T | Rust 1→8 | Fortran 1→8 | 8T result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CSO | energy | 677.862 | 673.938 | 669.356 | 963.077 | 261.648 | 135.504 | 1.01× | 7.11× | Fortran 4.94× faster |
| CSO | gradient | 1059.882 | 1026.763 | 1027.197 | 1135.310 | 320.394 | 172.697 | 1.03× | 6.57× | Fortran 5.95× faster |
| Z | energy | 662.958 | 659.517 | 666.798 | 956.221 | 260.083 | 134.964 | 0.99× | 7.09× | Fortran 4.94× faster |
| Z | gradient | 1043.116 | 1072.526 | 1026.701 | 1157.974 | 322.120 | 171.360 | 1.02× | 6.76× | Fortran 5.99× faster |

At one thread Rust is 1.42–1.44× faster for periodic energy and 1.07–1.11× faster for periodic gradients. Rust's 4T/8T values remain close to its 1T value because `with_num_threads` currently parallelizes the optimized molecular ATM specialization; the periodic image-pair and periodic ATM traversals retain the scalar reference traversal. simple-dftd3 parallelizes those periodic loops with OpenMP and reaches 6.57–7.11× scaling at eight threads.

This identifies periodic CPU parallelization as the high-value remaining D3 CPU performance task. The measured one-thread Rust advantage means a deterministic parallel periodic traversal has enough headroom to be competitive with, and potentially exceed, the Fortran implementation. That is a projection from the measured serial results; no parallel Rust periodic result is claimed here.

## Numerical parity

The benchmark runner rejects result drift between the two implementations before summarizing timings. Across all measured rounds and thread counts, the maximum relative differences against the Rust 1T result were:

- total energy: `4.79e-12`
- gradient squared L2 norm: `9.04e-11`
- virial squared Frobenius norm: `5.90e-11`

These checks supplement the componentwise and finite-difference CSO/Z correctness tests in the `dftd3` suite.

## Workloads and parameters

`caffeine288` is `bench_data/caffeine12_dense.xyz`, converted once to Bohr in the archived benchmark input. It uses CN/two-body/ATM cutoffs of 40/60/40 Bohr.

`tio2_perturbed192` is the periodic 192-atom fixture from `benchmarks/d3-periodic-wgpu-20260909/inputs/perturbed192.pbc`. It uses its existing 25/50/25-Bohr CN/two-body/ATM cutoffs.

CSO uses the tagged v1.6.0 PBE parameterization: `s6=1`, `s9=1`, `a1=0.24`, `a2=2.5`, `a3=0`, `a4=6.25`, `alp=14`.

Z uses the explicit upstream-compatible benchmark parameters `s6=1`, `s8=1`, `s9=1`, `a1=200770`, `alp=14`. Tagged v1.6.0 ships no named Z parameter set.

## Measurement protocol

Host: Apple M4 Max, 16 physical/logical CPUs (12 performance + 4 efficiency), 128 GiB unified memory. No CPU affinity was imposed.

Rust was built with `cargo build --release` using `rustc 1.100.0-nightly (908501772 2026-08-30)`. Thread budgets were 1, 4, and 8 through the public `D3Dispersion::with_num_threads` path and matching DFTD3/Rayon environment variables.

Fortran is simple-dftd3 v1.6.0, revision `6004cfd62ad2a248ad32167392bd08c674da6161`, built in release mode with GNU Fortran 16.2.0 and OpenMP enabled. Runs used `OMP_NUM_THREADS=1/4/8`, `OMP_DYNAMIC=FALSE`, and `OMP_SCHEDULE=dynamic,1`.

Both drivers construct their model once, perform reference/warmup evaluations outside the timed samples, and repeatedly call the complete dispersion API in-process. Each configuration has four alternating forward/reverse backend/thread-order rounds. A pilot selects the iteration count to target about 60 ms of timed work where practical; each measured process performs three warmups and three timed samples. The table reports the median of the four round medians.

The benchmark excludes process launch, input parsing, and model construction from the reported per-evaluation time. The same archived coordinates, lattice, cutoffs, parameters, and derivative mode are supplied to Rust and Fortran.

## Artifacts

- `summary.csv`: compact timing and scaling table.
- `results.json`: pilots, every measured round, parameters, compiler versions, binary/input hashes, and derived summary.
- `provenance.json`: post-run source, binary, input, result, and host hashes/checks.
- `fortran_driver.f90`: in-process OpenMP benchmark driver.
- `run.py`: calibration, alternating-order runner, numerical gates, and summarizer.
- `inputs/`: exact benchmark inputs consumed by both backends.

The post-run provenance check confirmed that both benchmark binaries, both drivers, and both inputs still matched the hashes recorded at measurement time. Production D3 source was unchanged during the timing campaign; the working tree already contained the uncommitted CSO/Z implementation before benchmarking.

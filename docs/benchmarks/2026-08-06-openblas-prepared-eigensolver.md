# Prepared OpenBLAS eigensolver experiment

## Change

The optional `openblas-eigensolver` feature sends full-spectrum standard
symmetric eigensolves to LP64 OpenBLAS `dsyevd_`. The existing Rust generalized
solver still prepares and reuses the overlap factorization, reduces each Fock
matrix, and back-transforms the eigenvectors. This avoids the released
`xtb` binary's repeated generalized-overlap preparation while using the same
OpenBLAS symmetric eigensolver family observed in that binary.

Selected-vector calls remain on the pure Rust implementation. The feature does
not change SCF parameters, electronic temperature, occupations, convergence
criteria, or chemistry equations.

## Protocol

- Apple silicon macOS
- four threads:
  `TB_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
  GOTO_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4`
- Rust profile: `opt-level=3`, fat LTO, one codegen unit, `panic=abort`
- OpenBLAS:
  `ref/xtb-gxtb/gxtb_arm64_parity_test/lib/libopenblas.0.dylib`
- released comparator:
  `ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb`
- comparator SHA-256:
  `874673d108e5d30c0989e972b3e3596ba2624395a159c8c6ee4d6248aa7979bf`
- cold processes; each released-binary repetition used a distinct directory
  so `xtbrestart` could not turn later samples into restart runs
- RSS: `/usr/bin/time -l` maximum resident set size

## Rust baseline versus feature

| Case | Baseline median | Feature median | Wall reduction | Baseline RSS | Feature RSS |
|---|---:|---:|---:|---:|---:|
| caffeine12, 288 atoms | 2.911 s | 2.380 s | 18.3% | 548.6 MiB | 395.9 MiB |
| eugenol cluster, 384 atoms | 4.067 s | 3.566 s | 12.3% | 961.8 MiB | 693.1 MiB |
| RhO2 rutile 1x1x2 | 0.546 s | 0.552 s | -1.1% | 15.44 MiB | 15.63 MiB |

The full tagged comparisons were:

| Case | Relative energy | Relative gradient | Relative virial/stress |
|---|---:|---:|---:|
| caffeine12 | 1.12e-16 | 7.40e-15 | 2.43e-14 |
| eugenol cluster | 0 | 3.99e-13 | 8.50e-13 |
| RhO2 rutile 1x1x2 | 1.18e-11 | 6.15e-5 | 6.18e-6 |

All are below the requested `1e-3` cap.

## Feature versus released ARM64 binary

| Case | Feature median | Released median | Feature time advantage | Feature RSS | Released RSS |
|---|---:|---:|---:|---:|---:|
| caffeine12, 288 atoms | 2.380 s | 3.73 s | 36.2% | 395.9 MiB | 353.0 MiB |
| eugenol cluster, 384 atoms | 3.566 s | 3.93 s | 9.3% | 693.1 MiB | 549.4 MiB |

The measured 960-orbital standard symmetric stage fell from roughly
109-113 ms to 53-56 ms per SCF cycle. The complete prepared generalized solve
fell from about 124 ms to 68 ms.

RhO2 is too small for eigensolver acceleration to amortize OpenBLAS dispatch;
the unchanged approximately 0.55-second result is consistent with its measured
non-eigensolver-dominated work split.

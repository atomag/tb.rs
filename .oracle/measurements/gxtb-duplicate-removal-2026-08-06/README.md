# g-xTB duplicate-work removal benchmark

Measured on Apple silicon macOS with four threads. Each implementation received
one warmup followed by three measured repetitions, with execution order
alternated between repetitions. The workload was end-to-end g-xTB energy plus
analytical gradient. Peak RSS is the macOS `/usr/bin/time -l` maximum resident
set size.

Both binaries used the `release-lto` profile: `opt-level = 3`, fat LTO, one
codegen unit, and `panic = "abort"`.

| Case | Atoms | Baseline wall (s) | Candidate wall (s) | Wall change | Baseline RSS (MiB) | Candidate RSS (MiB) | RSS reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| caffeine12 | 288 | 2.9708 | 2.9467 | -0.81% | 545.64 | 419.66 | 23.09% |
| eugenol cluster | 384 | 4.1027 | 4.1600 | +1.40% | 960.19 | 721.02 | 24.91% |
| RhO2 rutile 1x1x2 PBC | 6 | 0.5593 | 0.5602 | +0.16% | 15.42 | 14.17 | 8.11% |

The timing result is flat within roughly plus or minus 1.4%; this benchmark does
not establish an end-to-end speedup. The retained-memory reduction is large and
consistent on the molecular cases.

Numerical comparison:

| Case | Relative energy | Relative force/gradient Frobenius | Relative virial Frobenius | SCF iteration delta |
|---|---:|---:|---:|---:|
| caffeine12 | 0 | 1.422e-15 | 1.504e-14 | 0 |
| eugenol cluster | 0 | 2.205e-13 | 7.059e-13 | 0 |
| RhO2 rutile 1x1x2 PBC | 0 | 0 | 0 | 0 |

The baseline binary SHA-256 was
`bfdbc3b51876c82923cbea886a45de3438d538a2429376c09f1ccd8ce12bbcf2`.
The candidate binary SHA-256 was
`c653ca821b12b3f935eded02bd4d2ea351cc0a3c1ac98a813c5a6cbd802c51ce`.

`results.json` contains the raw samples and complete gradient/virial comparison
data. `benchmark.mjs` is the reproducer.

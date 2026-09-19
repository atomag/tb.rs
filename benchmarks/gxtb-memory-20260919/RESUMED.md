# Resumed verification: g-xTB memory reductions 1–3

Verified on 2026-09-19 through osku in `~/code/ctb.rs`. Baseline commit: `88e76344bc42f1a05b42e78b93c6e107f71d603a`. All source and build-input hashes match the saved implementation manifest; the rebuilt candidate executable is byte-identical to the measured candidate. No production files were changed during this verification, and no commit was made.

## Fresh 1024-AO ABBA measurements

| Allocation | Baseline MiB | Candidate MiB | Saved MiB | Proposed saving MiB | Reduction |
|---|---:|---:|---:|---:|---:|
| host_materialization | 164.777 | 16.718 | 148.059 | 136.000 | 89.85% |
| cpu_diis_1spin | 136.000 | 68.066 | 67.934 | 67.934 | 49.95% |
| cpu_diis_2spin | 272.000 | 136.133 | 135.867 | 135.867 | 49.95% |
| gpu_integrals | 64.000 | 40.000 | 24.000 | 24.000 | 37.50% |
| gpu_diis | 100.000 | 58.041 | 41.959 | 41.959 | 41.96% |

All five finite-size comparisons meet their proposed targets. Sixteen fresh isolated processes used baseline/candidate/candidate/baseline order. The preceding archived campaign covers 512 and 1024 AOs. Host allocation high-water counts allocation requests on the caller thread; GPU payloads use actual buffer sizes. Tests are unoptimized with debug information. These figures establish isolated allocation reductions, without establishing release-mode or whole-SCF peak savings.

The host probe uses a synthetic hydrogen basis with diagonal and first-neighbor support. Its baseline and candidate checksums both equal 133239.234375. The archived point-1-only comparison obtains the same host allocation peak reduction while keeping the GPU integral buffer at 64 MiB. Extra savings beyond 136 MiB include the removed H0 copy and sparse-construction temporaries.

## Latest process RSS medians

| Probe | Baseline MiB | Candidate MiB | Baseline range MiB |
|---|---:|---:|---:|
| host_materialization | 295.930 | 171.203 | 287.703–304.156 |
| cpu_diis_1spin | 147.656 | 80.047 | 147.656–147.656 |
| cpu_diis_2spin | 283.664 | 148.062 | 283.656–283.672 |
| gpu_diis | 115.430 | 87.469 | 115.391–115.469 |

RSS is the macOS process high-water and includes setup. Host materialization RSS varies across processes; its allocation-request peak is identical across repeated runs. Separate rows have different lifetimes and must not be summed into an application peak.

## Numerical and timing acceptance

Fresh numerical coverage: 1125 CPU tests plus 177 serial tests passed in the maintained gate, with zero recorded assertion failures and 10 ignored tests. The sole unfinished NaCl derivative test passed in isolation, giving 1303 unique passed library tests across the combined runs. Five doctests passed. `git diff --check` passed.

The timing gate remains OPEN: the serial subset reached the unchanged 55-second aggregate cap; the CPU subset completed in 16.778 seconds. An initial isolated candidate NaCl run also timed out at the unchanged 8-second cap. That result is retained. Reversed ABBA control timings were candidate >=8 seconds, baseline 7.370 seconds, baseline 7.108 seconds, candidate 7.140 seconds (test execution times for completed runs). The check bypasses DIIS and exercises CPU fixed-density periodic derivative preparation and writers. The observations do not establish a reproducible change-specific slowdown. Earlier baseline aggregate controls also timed out. No cap or tolerance was relaxed; successful isolated completion does not convert the aggregate gate into a pass.

The existing numerical tests include directed multipole decoding, water/H2S/FeCl2/caffeine integral comparisons, released CPU DIIS mixer trajectories, and bitwise dense-versus-packed GPU DIIS state/coefficients through rollover and reset at odd dimensions.

## Scope

Implemented: direct mapped-readback-to-sparse host decoding; upper-triangular f64 CPU Fock DIIS with weighted Gram products; 40-byte GPU integral records; triangular raw/compensated-error GPU DIIS histories. Seven-vector policy, error precision, SCF tolerances, and directed multipole conventions are retained.

Remaining: the larger block-sparse GPU integral pipeline from section 3.2. GPU integral storage is currently compact and dense at 40*n*n bytes. Stable timing acceptance and release-mode whole-SCF profiling also remain open.

Sources and the original patch are under `benchmarks/gxtb-memory-20260919/`. Fresh machine-readable evidence is in `resumed-summary.json` and `resumed-evidence.json.gz`; raw runs remain under `var/memory-123/resumed-*`. Run `python3 benchmarks/gxtb-memory-123.py` from the repository root to repeat the original two-size ABBA campaign with preserved baseline/candidate binaries.

Baseline executable SHA-256: `00aa91b39667b745d23e14573da39a9c11b1ac3038e1063421e99e78494b17b0`.
Candidate executable SHA-256: `bc037f655a516575dcd68115c192d39653deede6256689d0cffba7c921e90dc2`.

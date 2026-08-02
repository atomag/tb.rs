# Local Apple arm64 performance baseline

This baseline was captured from the current dirty working tree at
`8fc00a4657aa09c8de1c21a1dd5d47d35b600da4`.

Binary:

```text
target/release/tb
SHA-256 828c9b7cb2298e0c33858f131ece6b7d6c771eea8ef341451faa6bcaa58adc66
```

Environment:

```text
rustc 1.98.0-nightly (f20a92ec0 2026-06-07)
cargo 1.98.0-nightly (0b1123a48 2026-06-01)
LLVM 22.1.6
aarch64-apple-darwin
macOS 27.0
```

Protocol:

- release build with `--locked --offline`;
- one unmeasured warmup per system/thread configuration;
- five measured runs with `/usr/bin/time -lp`;
- `TB_THREADS=1` and `TB_THREADS=11`;
- medians below; RSS is the median maximum resident set size.

| System | Threads | Median wall | Range | Median RSS | Total energy | Iterations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| caffeine6 | 1 | 0.80 s | 0.78-0.81 s | 135.08 MiB | -4070.910905468435 Ha | 16 |
| caffeine6 | 11 | 0.62 s | 0.59-0.62 s | 159.22 MiB | -4070.910905468435 Ha | 16 |
| caffeine8 | 1 | 1.66 s | 1.65-1.68 s | 212.67 MiB | -5427.889112229190 Ha | 16 |
| caffeine8 | 11 | 1.13 s | 1.11-1.13 s | 233.67 MiB | -5427.889112229190 Ha | 16 |
| caffeine12 | 1 | 4.70 s | 4.63-4.76 s | 452.84 MiB | -8141.820060058614 Ha | 17 |
| caffeine12 | 11 | 2.84 s | 2.81-2.84 s | 483.12 MiB | -8141.820060058614 Ha | 17 |

Raw outputs and timing files are retained at:

```text
/tmp/ctb-local-baseline.yeUnm7
```

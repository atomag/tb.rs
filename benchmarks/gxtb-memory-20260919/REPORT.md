# g-xTB memory reductions 1–3 — measured 2026-09-19

Baseline: `88e76344bc42f1a05b42e78b93c6e107f71d603a`. Repository: `~/code/ctb.rs`. No commit was made.

Implemented direct mapped-readback-to-sparse host decoding, triangular CPU Fock DIIS, compact 40-byte GPU integral records, and triangular GPU DIIS histories. GPU integral storage remains dense: the larger block-sparse GPU pipeline proposed in section 3.2 is outside this implementation.

## Measured allocation sizes

Thirty-two isolated processes ran in baseline/candidate/candidate/baseline order at 512 and 1024 AOs. CPU DIIS includes one- and two-spin cases. The saved binaries include identical allocation probes; the test profile is unoptimized with debug information. MiB = 2^20 bytes.

| Path | AOs | Spins | Baseline MiB | Candidate MiB | Saved MiB | Proposed saving MiB |
|---|---:|---:|---:|---:|---:|---:|
| CPU DIIS | 512 | 1 | 34.000 | 17.033 | 16.967 | 16.967 |
| CPU DIIS | 512 | 2 | 68.000 | 34.066 | 33.934 | 33.934 |
| GPU DIIS additional buffers | 512 | 1 | 25.000 | 14.521 | 10.479 | 10.479 |
| Host materialization allocation peak | 512 | 1 | 41.390 | 4.361 | 37.029 | 34.000 |
| CPU DIIS | 1024 | 1 | 136.000 | 68.066 | 67.934 | 67.934 |
| CPU DIIS | 1024 | 2 | 272.000 | 136.133 | 135.867 | 135.867 |
| GPU DIIS additional buffers | 1024 | 1 | 100.000 | 58.041 | 41.959 | 41.959 |
| Host materialization allocation peak | 1024 | 1 | 164.777 | 16.718 | 148.059 | 136.000 |

GPU integral records separately measure 16 → 10 MiB at 512 AOs and 64 → 40 MiB at 1024 AOs. The 37.5% record reduction is exact. All finite-size allocation targets pass.

The CPU saving is 68*s*n*(n−1) bytes. GPU history saving is 42*n*(n−1) bytes. The host-intermediate target is 136*n^2 bytes; the measured host high-water reduction is about 148.059 MiB at n=1024. The point-1-only ABBA run confirms this host saving independently of GPU record compaction. It also removes a copied H0 vector and reduces sparse-construction temporaries.

## Process resident-set high-water

These are OS-reported process peaks for the isolated probes, including setup. They are separate from allocation payloads and GPU resource sizes. They do not measure full-SCF peak memory.

| Probe at 1024 AOs | Baseline median MiB | Candidate median MiB |
|---|---:|---:|
| CPU DIIS | 147.664 | 80.055 |
| CPU DIIS (two spins) | 283.672 | 148.062 |
| GPU DIIS additional buffers | 115.445 | 87.383 |
| Host materialization allocation peak | 269.359 | 171.188 |

Host allocation accounting is test-only and thread-local; GPU payload uses actual Buffer::size(); process RSS uses macOS time -l. The materialization probe uses a synthetic hydrogen basis with diagonal and first-neighbor support. Identical output checksums and a separate exact directed-block/component test verify equivalence. Do not add different rows to infer one application peak.

## Correctness and timing verdict

The final candidate has complete numerical test coverage across the bounded gate and the isolated completion: 1303 passed, zero failed, and 10 ignored. Five public doctests pass. The production WebGPU library compiles without warnings. The exact directed-integral decoder test and real water/H2S/FeCl2/caffeine integral oracles pass. CPU released-mixer trajectory tests pass. GPU dense-versus-packed DIIS output, state and coefficients match bit-for-bit through history rollover and reset at odd dimensions 5, 17, 33 and 65.

The aggregate timing gate remains OPEN. An earlier implementation run passed the unchanged full gate (53.399 s GPU subset, 16.540 s CPU subset). Final baseline and candidate control runs both hit the 55 s GPU aggregate cap with one unfinished NaCl test and zero recorded numerical failures. That test then passed independently in 7.355 s for baseline and 7.361 s for candidate, below the unchanged 8 s/test limit. Final CPU subset: 1125 passed, one ignored, 16.907 s. No timeout or numerical tolerance was raised. Independent completion establishes numerical coverage; it does not turn the timed-out gate into a pass.

Microbenchmark timing is archived, including cold-start outliers in earlier runs. This work does not establish a release-mode or whole-SCF speedup.

## Numerical and storage contracts

CPU keeps seven raw-Fock and seven error history vectors plus three work vectors, all f64. Triangular Gram products weight off-diagonal terms by two and use the original full-matrix RMS denominator. Finite symmetric Focks are checked before packing. CPU reduction order changes while its algebra and test tolerances are retained.

GPU retains both components of compensated errors and preserves the existing dense logical Gram traversal/reduction order. Only histories are triangular; the current/previous/latest working-vector interfaces remain dense. General-vector diagnostic replay retains its dense mode. Compact integral records preserve directed origin-centered multipoles, component ordering, periodic image treatment and existing screening. No energy/density threshold, seven-vector policy, precision model, or physics parameter was changed.

## Source and reproduction

Key owners: `crates/tb/src/xtb/h0/integrals.rs`, `crates/tb/src/xtb/gxtb/backend/webgpu/gxtb_prepared.rs`, `crates/tb/src/scf/fock_diis.rs`, `crates/tb/src/scf/fock_diis_packed.rs`, `crates/tb/src/scf/f32_native/webgpu/diis.rs`, and their WGSL producers/consumers.

From the repository root, run `python3 benchmarks/gxtb-memory-123.py`. It compares the preserved `var/memory-123/baseline-tests` and `candidate-tests` and rewrites `var/memory-123/final-abba.json`. These binaries are retained locally; do not overwrite the baseline when rebuilding.

Cargo commands used an offline vendor overlay via `--config source.vendored-sources.directory="var/memory-123/vendor"`. Missing exact locked dependencies were sourced from the existing sibling qc.rs vendor tree. Cargo.toml, Cargo.lock and .cargo/config.toml were unchanged.

Baseline executable SHA-256: `00aa91b39667b745d23e14573da39a9c11b1ac3038e1063421e99e78494b17b0`.

Final candidate executable SHA-256: `bc037f655a516575dcd68115c192d39653deede6256689d0cffba7c921e90dc2`.

`summary.json` contains machine-readable medians and exact byte comparisons. `evidence.json.gz` retains all raw final ABBA observations, point-1 isolation, passed/failed gate runs, isolated completion and build records. `manifest.json` pins source/build inputs and binary hashes. `implementation.patch` includes modified and newly added source/harness files.

## Resumed verification

See `RESUMED.md` for fresh hash verification, a repeated 1024-AO ABBA campaign, and the current timing-gate status. `resumed-summary.json` and `resumed-evidence.json.gz` preserve the new measurements, including the isolated timeout.

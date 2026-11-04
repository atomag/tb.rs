# revgxtb CPU/GPU performance implementation — 2026-11-04

## Status and provenance

Implemented in the working tree based on `841f53daeff818cd885b231b712c604b453eed3b`. No commit was made. Physical coefficients, grids, screening cutoffs, active-space selection, CC iteration limits, and solver tolerances are unchanged.

Hardware: Apple M4 Max, 16 CPU cores, 128 GiB unified memory; macOS 27.0.1. Compiler: `rustc 1.100.0-nightly (f7575a9da 2026-09-24)`. Timing uses the release build with direct WGSL through the Metal backend. The source-free precompiled backend has separate numerical acceptance.

Preserved executable SHA-256:

```text
baseline_final  dda1be9d15276a87e4a650389445ff38ff06c8bbb3ba8b4f0eb17b3d3e506c18
final           1606a7dbb3ea2234f7f572d6eb03a82b659a15c3aaee9078e2c2d859606da9d1
final-unit      ddd5317bd5e821bc002ec2c47c5c198c3560ab36ee13251b811b6c716e066f6f
```

`target/revgxtb-opt/final-provenance.json` records compiler details, executable hashes, and 1,214 source/input/configuration hashes. All source hashes matched at delivery verification. `Cargo.lock`, vendor sources, and `.cargo/config.toml` are unchanged. Builds use the existing `target/revgxtb-vendor` overlay.

## Measurement method

The benchmark is `crates/tb/tests/revgxtb_perf.rs`. Each backend and workload runs in a separate process under `/usr/bin/time -l`. Each process performs one first call and five warm calls. The second round reverses baseline/optimized order and workload order. The reported times are pooled medians of ten warm calls per variant and workload, from 48 serial processes in the final matrix.

Warm refers to process/device/pipeline state. Every timed call constructs a fresh native calculation, external space, and model. Timings include native preparation/SCF, physical integrals/grid preparation, GPU activation where applicable, lazy CPU-cache construction, complete orbital minimization, CCSD(T), density/fragment corrections, and terminal result materialization. Executable startup and JSON serialization are outside the per-calculation timer. Whole-process elapsed time is also retained in the evidence.

Peak RSS and peak memory footprint are the maximum of the two process peaks; each peak includes its first call and five warm calculations. These are whole-process OS metrics. GPU RSS is distinct from device-buffer size, and RSS and footprint must be kept separate.

First-call measurements are retained independently. OS/driver cache state is uncontrolled. For example, water/grid-2 GPU first calls were 173.38/174.15 ms before and 181.10/183.92 ms after. The warm speedup does not establish a first-call speedup. Coarse water also showed substantial CPU timing variation between rounds; its pooled result is descriptive.

## Full-workflow wall time

All times are milliseconds. Speedup is baseline time divided by final time.

| Workload | Grid | CPU before | CPU after | CPU speedup | GPU before | GPU after | GPU speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| H2O | 0 | 7.250 | 6.118 | 1.185x | 18.431 | 18.156 | 1.015x |
| H2O | 2 | 61.612 | 35.859 | 1.718x | 71.573 | 63.331 | 1.130x |
| CH4 | 1 | 64.818 | 34.121 | 1.900x | 68.233 | 62.138 | 1.098x |
| H2O dimer | 1 | 97.704 | 52.093 | 1.876x | 85.237 | 77.987 | 1.093x |
| C3H8 | 1 | 455.226 | 239.506 | 1.901x | 271.171 | 249.852 | 1.085x |
| CH4 dimer | 1 | 284.822 | 148.196 | 1.922x | 188.071 | 173.535 | 1.084x |

Propane saves 215.720 ms (47.388%) on CPU and 21.318 ms (7.862%) on GPU. Its solve-plus-CC stage falls from 397.552 to 181.606 ms on CPU and from 177.331 to 164.522 ms on GPU. GPU activation falls from 35.704 to 27.487 ms. Water/grid-2 GPU activation falls from 11.376 to 4.941 ms.

The CPU improvement changes backend selection for these fixtures: the final CPU calculation is faster than the final GPU calculation in all six measured cases. Larger systems and other GPU hardware require their own crossover measurements.

## Measured memory tradeoff

Values are MiB (2^20 bytes), reported as baseline -> final.

| Workload / grid | CPU peak RSS | CPU peak footprint | GPU peak RSS | GPU peak footprint |
|---|---:|---:|---:|---:|
| H2O / 0 | 17.55 -> 17.88 | 8.67 -> 8.94 | 94.17 -> 93.88 | 275.99 -> 276.16 |
| H2O / 2 | 21.53 -> 35.16 | 12.58 -> 26.20 | 96.89 -> 105.50 | 293.03 -> 297.66 |
| CH4 / 1 | 23.38 -> 39.06 | 14.45 -> 30.13 | 98.62 -> 108.02 | 294.99 -> 301.30 |
| H2O dimer / 1 | 30.48 -> 53.41 | 21.53 -> 44.44 | 115.73 -> 122.89 | 327.83 -> 324.14 |
| C3H8 / 1 | 83.80 -> 135.33 | 74.88 -> 126.39 | 174.41 -> 169.56 | 429.81 -> 435.00 |
| CH4 dimer / 1 | 52.11 -> 98.89 | 43.16 -> 89.97 | 139.12 -> 147.62 | 379.75 -> 373.28 |

CPU caching deliberately exchanges memory for time. Propane's AO grid occupies 59,633,088 bytes and its occupied-MO grid occupies 9,618,240 bytes. The default optional-storage budget is 128 MiB. It excludes the existing chunk scratch, density/XC arrays, integrals, and CC workspaces; it is not a whole-process RSS limit.

The initial staged-GPU candidate opened a compute pass for each slab and reached approximately 241 MiB peak RSS for propane. Batching the CC command sequence removed that regression. The final GPU footprint still varies by workload and can increase even when RSS decreases.

## Implemented changes

### CPU API and grid storage

`PhysicalWb97mV::energy_fock` returns an explicit error when GPU activation has released its host integral storage. The previous out-of-bounds panic is covered by a regression. A CPU-space clone retained before activation remains a valid dense oracle. No automatic CPU fallback is introduced.

`with_cpu_grid_budget(bytes)` controls the optional CPU grid storage. The default is 128 MiB; zero preserves streaming. AO values/gradients are initialized lazily, owned by the prepared geometry, and shared by clones. Occupied-MO values live for one evaluation and use the remaining budget. AO-only, MO-only, combined, and streaming paths are tested. Original 512-point chunk ordering is preserved. Changing the budget resets this space's cache; changed geometry requires a rebuilt space.

The occupied-Fock path borrows cached AO slices without copying and reuses occupied-MO values between density construction and the XC back-contraction. This removes repeated Gaussian evaluation and one forward grid GEMM where the budget permits.

Owners: `crates/tb/src/xtb/revgxtb/wb97mv.rs`, `wb97mv/cache.rs`, and `wb97mv/cpu_tests.rs`.

### GPU activation, VV10, and small occupied dimensions

Validation and f64-to-double-single packing now occur in the same pass. AO generation retains its bounded 512-point CPU scratch, while uploads combine chunks into approximately 16 MiB staging batches. For propane, the grid-upload loop uses four submissions in place of 59. This count follows the actual batch dimensions; the timing column includes CPU AO generation and staging work.

The resident VV10 pair loop uses one double-single reciprocal instead of three. With h = g + g', the exact rearrangement is:

\[
 r = [g g' h]^{-1},\qquad t = w_j r,\qquad d = t r g'(g+h).
\]

An exact power-of-two normalization is applied before forming the cubic denominator. Screening, density cutoffs, weights, and derivative conventions are retained. Existing signed-weight, cutoff, empty-grid, screening, and derivative tests pass.

The shared rectangular GEMM entry has specialized paths for at most four occupied outputs and for at most four occupied rows in the back-contraction. These avoid padded occupied lanes and AO-tail multiply-accumulates. The back-contraction retains split-K execution. Wider shapes and the legacy square-GEMM entry retain their existing behavior.

Owners: `crates/tb/src/scf/f32_native/webgpu/revgxtb.rs`, `shaders/native_f32/wgsl/gxtb_response_matmul_main.wgsl`, and `revgxtb_vv10_resident.wgsl`.

### CC integral transformation and Cayley columns

CPU and GPU now use four one-index contractions, retaining packed pair symmetry between the two halves. Quarter-transform scratch targets 2 MiB, with a minimum of one pair. One packed half-transform remains. The implementation allocates no full unpacked AO n^4 tensor and no AO-pair/MO-pair product matrix K.

For AO count n, active MO count m, p = n(n+1)/2, and r = m(m+1)/2, the leading mathematical operation counts are:

\[
 F_{\mathrm{old}} = 2p^2r + 2pr^2,\qquad
 F_{\mathrm{new}} = 2(p+r)nm(n+m).
\]

For propane, n = 62 and m = 24: 2,640,065,400 -> 576,623,808 mathematical FLOPs, a 4.58x reduction in this transform. The wall-time table reports the measured full calculation separately. Global packed AO integral storage remains quartic.

The GPU unpack/pack kernels copy double-single words; existing compensated GEMM performs the arithmetic. CPU tests compare all transformed pair entries against a direct four-index AO sum, including slab boundaries, signed coefficients, and alternate coefficient layouts. The GPU has its own direct-sum comparison and repeated-execution test. CC preparation/solve/postprocessing uses the existing recorded-command path to combine adjacent compute stages.

CPU CC construction now forms only selected external columns using the identity already implemented on GPU:

\[
 C_Q = F_Q - \tfrac12(C_{\mathrm{occ}}+C_{\mathrm{ref}})B^T.
\]

The dense external-space rotation block and unused external columns are eliminated. Active-space caps remain six occupied, eight native virtual, and ten external orbitals per fragment. The existing four-cycle CC policy is unchanged.

Owners: `crates/tb/src/xtb/revgxtb/ccsd/transform.rs`, `src/scf/f32_native/webgpu/revgxtb/ccsd/transform.rs`, `ccsd/prepare.rs`, `revgxtb/matched.rs`, `shaders/native_f32/wgsl/revgxtb_ccsd_transform.wgsl`, and `src/xtb/revgxtb/wb97mv.rs`.

### Precompiled module-cache repair

Validation exposed a module-cache alias: build.rs emits entry-specific SPIR-V modules, while the runtime had keyed them only by common source filename. The precompiled cache now includes the entry point in its identity. Direct WGSL retains source-level module sharing. A dedicated two-entry regression and all selected precompiled GPU/public tests pass. The registry contains 274 direct entries in 172 sources and 278 precompiled entries, including shared D4 entries.

## Numerical and test acceptance

Across all baseline/final benchmark comparisons, maximum absolute differences are energy 2.274e-13 Ha, density entries 4.547e-13, orbital-gradient entries 5.780e-13, and coordinates 2.204e-14. Final CPU/GPU maximum differences are energy 7.674e-13 Ha, density 3.271e-13, gradient 3.888e-13, and coordinates 2.250e-14. Every compared iteration count agrees. These measurements use the original acceptance bounds; none was loosened.

Every GPU benchmark uses one 16-byte optimizer checkpoint before terminal output and asserts one terminal materialization. The resident execution audit verifies zero CPU semilocal-XC/CC evaluator calls.

Final validation:

| Gate | Result |
|---|---|
| Full release serial/resource-sensitive unit phase | 273 passed, 18 ignored, 0 failed; 18.699 s |
| Full release complementary CPU unit phase | 1,287 passed, 42 ignored, 0 failed; 4.750 s |
| Final direct-WGSL public integration | 4 passed, 3 opt-in tests ignored |
| Final capped-space/fragment acceptance | 1 test passed, covering six retained-coordinate cases |
| Precompiled GPU/unit/registry tests | 18 passed, 1 opt-in timing test ignored |
| Precompiled public integration | 4 passed, 3 opt-in tests ignored |
| CPU-only cache/staged-transform/Cayley tests | 4 passed |
| Crate doctests | 17 passed |
| Strict rustdoc | Passed with RUSTDOCFLAGS=-D warnings |
| Final source fingerprints and git diff --check | Passed |

The complete maintained gate remains open on rebuild time. Its 30-second release-unit rebuild limit was exceeded. A later combined final release build of unit/integration/benchmark binaries completed in 37.949 s. The full release test phases subsequently passed with the unchanged 55-second serial, 30-second CPU, and 8-second per-resource-test limits. The earlier default-debug gate also timed out; the historical accepted gate used release. No caps were increased and no timed-out run was relabeled as a complete pass.

## Reproduction and evidence

The final runner is `benchmarks/revgxtb-opt.py`; aggregation and numerical validation are in `benchmarks/revgxtb-opt-report.py`. Preserved binaries are under `target/revgxtb-opt/`. Each final case has `baseline_final-...-r2/r3` and `final-...-r2/r3` JSON outputs plus `-process.json` records with command, executable hash, wall time, RSS, footprint, retired instructions, cycles, stdout, and stderr.

Example fresh measurements, using unused round numbers, through Python:

```python
import subprocess
for repeat, labels in [(4, ["baseline_final", "final"]),
                       (5, ["final", "baseline_final"])]:
    for label in labels:
        subprocess.run(["python3", "benchmarks/revgxtb-opt.py", label,
                        "cpu", "C3H8", "1", "--round", str(repeat)], check=True)
```

The recorded final matrix uses rounds 2 and 3. Recreate its summary with:

```python
import subprocess
subprocess.run(["python3", "benchmarks/revgxtb-opt-report.py",
                "--before", "baseline_final", "--after", "final",
                "--output", "target/revgxtb-opt/summary-final.json"], check=True)
```

Primary evidence: `summary-final.json`, `verified-final-matrix.json`, `final-provenance.json`, `baseline-provenance.json`, `final-build.json`, `final-validation.json`, `precompiled-validation-v2.json`, `precompiled-public.json`, `cpu-only-validation.json`, `doctest-validation.json`, and `rustdoc-validation.json`, all under `target/revgxtb-opt/`. Intermediate binaries/results and failed gate records are retained. Preserve this directory before cleaning target.

This acceptance covers the existing tested molecular revgxtb paths on M4 Max. Broader hardware crossover measurements, discrete-GPU performance, larger basis sets, and the release-unit rebuild budget remain separate gates.

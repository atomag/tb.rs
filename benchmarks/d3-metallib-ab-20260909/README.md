# Offline Metal D3: actual compilation and measured execution

Date: 2026-09-09. Hardware: Apple M4 Max, macOS 27.0 build 26A5421a. Production base: `916296d3a552ab42557b2cfe90b07406563c0b79`.

## Result

All twelve D3 compute entry points were exported from the actual wgpu/Naga path, compiled with Apple `metal`, linked with `metallib`, loaded and executed. Native M4 binary archives were also generated, serialized and subsequently loaded with `FailOnBinaryArchiveMiss`. This is an executed experiment, rather than an estimate from earlier compilation timings.

Offline O2, O3 and binary-archive paths show no material steady-state speed improvement over the runtime WGSL path. O2 and O3 produce byte-identical MetalLib files for all twelve entries. Returned energy, atom energies, gradients, virial and CN arrays are bit-identical between WGSL/O2/O3/archive for all 32 matched configurations per alternative in the main campaign. Precise-math compilation is substantially slower on the larger workloads and provides no uniform improvement in final result accuracy.

## Steady execution

Each result is milliseconds per full resident energy, Cartesian-gradient and virial evaluation. GPU time is the elapsed span from the earliest native Metal command-buffer GPUStartTime to the latest GPUEndTime, after waiting for all buffers. It includes scheduling gaps between command buffers; it is not an instruction-only kernel duration.

| Case | Scheme | Runtime WGSL GPU | O2 GPU | O3 GPU | O2 + archive GPU | Safe/precise GPU | Runtime WGSL wall | O2 wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| caffeine24 | CSO | 0.105490 | 0.105880 | 0.105336 | 0.108471 | 0.106015 | 0.147536 | 0.147132 |
| caffeine24 | Z | 0.107819 | 0.106522 | 0.105812 | 0.108611 | 0.108394 | 0.150597 | 0.148557 |
| caffeine288 | CSO | 0.294965 | 0.294781 | 0.294777 | 0.295142 | 0.715172 | 0.344151 | 0.339917 |
| caffeine288 | Z | 0.295003 | 0.295309 | 0.294840 | 0.294704 | 0.715352 | 0.337974 | 0.342111 |
| tio2_6 | CSO | 0.749542 | 0.749121 | 0.749361 | 0.749010 | 1.025769 | 0.816331 | 0.812508 |
| tio2_6 | Z | 0.749128 | 0.749307 | 0.749361 | 0.749482 | 1.026274 | 0.815411 | 0.813346 |
| tio2_192 | CSO | 6.529182 | 6.528320 | 6.529293 | 6.528428 | 12.259993 | 6.600676 | 6.604331 |
| tio2_192 | Z | 6.529254 | 6.528516 | 6.528743 | 6.529333 | 12.283855 | 6.602061 | 6.600322 |

The main campaign has 160 serial processes: four alternating forward/reverse rounds, four workloads, two damping schemes and five compilation/loading modes. Each process uses ten warmups and five measured batches. Batch counts are 64 for molecular cases, 32 for TiO2-6, and 16 for TiO2-192. Input parsing, CPU reference calculations, context/model creation, first evaluation and explicit result readbacks are outside the recurring timed region. All slow samples are retained. `raw-results.json.gz` contains every sample, output array, startup breakdown, memory counter and stderr receipt.

The TiO2 cutoffs are 25/50/25 Bohr and molecular cutoffs 40/60/40 Bohr for CN/pair/ATM. PBE-CSO and explicit Z (`s6=s8=s9=1`, `a1=200770`, `alp=14`) match CPU settings. All modes keep the same equations, bounds checks, workgroup initialization, buffer layout, image capacity and dispatch graph.

A separate paired 32-process campaign tests `-Os` against fresh runtime WGSL controls; `size-comparison.json.gz` retains its results.

| Case | Scheme | Paired WGSL GPU ms | -Os GPU ms | Change |
|---|---|---:|---:|---:|
| caffeine288 | CSO | 0.295130 | 0.295381 | +0.085% |
| caffeine288 | Z | 0.295719 | 0.295262 | -0.155% |
| tio2_192 | CSO | 6.526807 | 6.527082 | +0.004% |
| tio2_192 | Z | 6.531829 | 6.529853 | -0.030% |

These small changes are within the observed run-to-run variation; there is no consistent size-optimized speedup. The size-optimized library payload is also larger for these shaders (112,477 bytes versus 105,325 bytes for O2/O3).

## Startup and cache behavior

The following medians pool the eight TiO2-192 CSO/Z processes per mode in the main campaign. The system shader cache was already warm. Shader/library work is measured within HAL load_shader; PSO work includes native pipeline-state creation and optional archive file loading. It excludes outer WGSL parse/validation and buffer construction. Context + model includes those additional D3 setup steps and initial uploads, and excludes raw adapter/device creation.

| Mode | Shader/library ms | Native PSO ms | Total shader + PSO ms | Context + model ms |
|---|---:|---:|---:|---:|
| wgsl | 2.161835 | 0.419793 | 2.566399 | 9.909750 |
| o2 | 0.518354 | 0.409769 | 0.949457 | 8.008876 |
| o3 | 0.538979 | 0.432146 | 0.995771 | 8.230896 |
| archive | 0.541731 | 1.093313 | 1.651752 | 9.040750 |
| safe | 0.599043 | 0.453875 | 1.074293 | 9.278771 |

A precompiled MetalLib contains AIR/intermediate code; GPU-specific pipeline compilation can remain. The first offline-O2 pilot required 145.945 ms for D3 context construction and 248.495 ms for model/pipeline construction, despite loading precompiled libraries. That observation is a first-use sample, with no globally cold-cache guarantee. It must not be compared as a controlled ratio with the warm table above.

Three freshly linked application binaries were also tested with rotated mode order and an immediate second cycle. They did not consistently recreate the earlier hundreds-of-milliseconds cache misses: first-cycle total shader/PSO work ranged approximately 1.48–9.38 ms, versus 0.77–2.45 ms on the second cycle. Their raw results are in `first-use.json.gz`. We did not flush global Metal caches or infer the undocumented cache key.

The native archive path provides a stronger behavioral proof: all twelve pipeline requests succeeded with `FailOnBinaryArchiveMiss`; substituting precise-math libraries while keeping the O2 archives failed with an explicit archive-miss error. That negative test is recorded in `archive-mismatch.log`. There is no hidden fallback to runtime GPU code compilation in the tested archive-hit path. Archive-file bookkeeping can cost more than an already warm system PSO cache, explaining why archive mode is slightly slower to initialize than warm MetalLib-only loading in this campaign.

## How the experiment was implemented

The production D3 crate and installed vendor tree were never edited. A copy of wgpu-hal under `target/d3-metallib-ab/` was patched to export the exact generated MSL and reflection metadata, and to load compiled library bytes through the same native loader used by wgpu MetalLib passthrough. The patch preserves hidden buffer-size bindings, dynamic workgroup-memory sizes, entry names and immutable-buffer masks. Straight passthrough without this metadata would give an invalid comparison.

The high-level application still creates WGSL shader modules, so outer Naga parse/validation remains in this prototype. The offline path bypasses per-pipeline MSL generation and source-to-library compilation; optional native archives bypass backend pipeline code generation on a cache hit. This is an experimental loader patch, not a newly integrated public D3 deployment feature.

Native command-buffer timing is necessary on this backend: one 16-evaluation periodic batch produced 225 native command buffers. Timing only the final buffer would measure the wrong work. Earlier query-based timer probes produced zero or reversed endpoints and were discarded. The final instrumented backend retains all native command buffers, waits for every completion and measures the complete GPU span. The host wall timer includes those waits and timing extraction. Instrumentation is identical in every compared mode.

Compiler: Apple metal 32023.883. Flags shared by all offline builds: `-std=metal4.0 -fpreserve-invariance`. O2/O3 use their named optimization levels and the compiler's default fast math. Safe uses `-O3 -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise`. All compiler commands, file sizes and SHA-256s are archived. No compiler warnings were emitted for these flags.

## Numerical acceptance

All main and size-comparison runs check full original and changed-geometry outputs against Rust f64 CPU D3, followed by restored-geometry consistency. No comparison relies solely on a norm checksum. The maximum relative L2 errors across both campaigns and original/changed geometries are:

- energy: 1.975368392e-07; relative Linf 1.975368392e-07; maximum absolute component error 4.181957447e-07.
- atom_energies: 2.153639363e-07; relative Linf 4.374038384e-07; maximum absolute component error 1.072677222e-08.
- gradient: 1.753953726e-05; relative Linf 4.114080504e-05; maximum absolute component error 3.193191420e-08.
- virial: 1.409156527e-05; relative Linf 1.111517319e-05; maximum absolute component error 5.704715056e-07.
- cn: 3.553965457e-07; relative Linf 9.008082107e-07; maximum absolute component error 4.660570056e-06.

All remain below 1e-3. Existing f32 input quantization remains in every mode; precise transcendental functions therefore do not imply uniformly lower final derivative errors. No Fortran process was rerun.

## Delivery and reproduction

`metal-artifacts-m4max.tar.gz` packages exact generated MSL, metadata, O2/O3/safe/size MetalLib variants and native M4 archives. The default O2 library payload is 105,325 bytes, reflection metadata 750 bytes, and native archives 392,816 bytes: 498,891 bytes total for an O2+archive configuration before packaging. Archives were generated and tested only on this M4 Max/macOS build. Compatibility on other GPUs/OS builds is unverified; these Metal artifacts do not target Mango/A100 Vulkan.

`probe/` contains the exact measured Rust source and Cargo manifest/lock. `wgpu-hal.patch` is the isolated loader/timing patch. `reproduce.py` verifies production-source hashes, prepares a fresh target directory, applies the patch, builds the harness, exports/compiles all libraries, generates archives, and runs CPU-checked archive loading. Add `--benchmark` to rerun the four-round main campaign. It refuses an existing output directory.

```text
python3 benchmarks/d3-metallib-ab-20260909/reproduce.py --target target/d3-metallib-new-run --benchmark
```

All 34 baseline D3 files and all 117 primary experiment binary/source/input/artifact identities matched after timing. The machine had other activity: the observed one-minute load average ranged 4.54–7.81. Benchmarks were serialized and their order reversed; no statistical equivalence bound is claimed from four rounds.

The archived reproduction script was executed end-to-end in a fresh `target/d3-metallib-reproduction` directory: source/patch verification, Rust build, all four offline compilation profiles, archive generation and CPU-checked archive-hit execution passed. See `reproduction-test.log`.

Production stays at the committed implementation. This experiment and its evidence are uncommitted.

## Documentation consulted

- Apple Metal libraries: https://developer.apple.com/documentation/metal/metal-libraries
- Apple binary archives: https://developer.apple.com/documentation/metal/metal-binary-archives
- Apple archive-miss option: https://developer.apple.com/documentation/metal/mtlpipelineoption/failonbinaryarchivemiss
- Apple GPU command-buffer timing: https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpuendtime
- Apple offline binary generation and optimization: https://developer.apple.com/videos/play/wwdc2022/10102/

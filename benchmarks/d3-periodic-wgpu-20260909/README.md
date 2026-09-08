# Periodic GPU-resident DFT-D3 delivery — 2026-09-09 JST

## Outcome

The periodic titanium-dioxide acceptance target is achieved on the Apple M4 Max GPU through wgpu 30.0.1 / Metal. The complete periodic D3(BJ)+ATM evaluation, including energy, Cartesian gradients and nine image-aware virial components, executes in directly authored f32 WGSL. Fresh simple-dftd3 v1.2.1 Fortran outputs and the existing Rust f64 CPU implementation independently serve as references.

Seven periodic cases passed four final hardware rounds at the unchanged 1e-3 relative tolerance. Maximum GPU/Fortran errors were 1.5714e-7 for energy, 1.8705e-5 for gradient L2, 3.0822e-5 for gradient Linf, 2.1484e-6 for virial Frobenius norm and 2.2538e-6 for virial Linf. GPU/CPU results agree to the same reported precision. Maximum CPU/Fortran relative discrepancies were 1.0561e-12 for energy, 2.5394e-12 for gradient L2 and 2.2491e-12 for virial Frobenius norm.

The numerical target uses the explicitly named `ReferenceV121` Cartesian-gradient convention. A reference-release inconsistency was discovered and verified during this work; an independent `EnergyDerivative` mode is also implemented and tested. These modes and their different purposes are explained below.

## Important reference finding: periodic ATM Cartesian multiplicity

Pinned source: simple-dftd3 v1.2.1, commit `3425201769e7c56e98e3831f9bdb7be71cfaec0d`, `src/dftd3/damping/atm.f90::get_atm_dispersion_derivs`. The source multiplies energy, dE/dCN and sigma by `triple_scale(iat,jat,kat)`, whose repeated-basis factors are 1/2 or 1/6. Its Cartesian updates omit that factor. The checked-in Rust CPU source translation has the same behavior. Consequently these periodic Cartesian outputs can differ from derivatives of the reported energy when basis indices repeat across different images.

This was verified with fresh Fortran energy finite differences, before GPU comparison. On `perturbed6`, the atom-2 y derivative (zero-based indexing) is 4.9696408446764366e-5 Hartree/bohr from an h=1e-5 central energy difference, while the reference reports 4.73363692017665e-5. The complete existing CPU/Fortran gradient differs from all-coordinate energy finite differences by 4.578724405e-2 in relative L2 norm on this fixture. The issue is already present in the reference implementation; it is much larger than the GPU f32 discrepancy.

`PeriodicGradientConvention::ReferenceV121` reproduces the existing Rust CPU and pinned Fortran outputs, including that Cartesian convention. This is the default of `GpuPeriodicD3::new` and the convention used in the comparison table. `PeriodicGradientConvention::EnergyDerivative` differentiates the periodic dispersion energy with consistent image multiplicities. Select this mode when energy/force consistency is required. It matches all 18 Cartesian components of the perturbed six-atom cell against independent f64 energy finite differences with relative L2 error 1.234593872e-5, relative Linf error 2.339721749e-5 and maximum absolute error 1.291414364e-9 Hartree/bohr. Its nine virial components agree with simultaneous cell-and-position deformation finite differences at 8.094674099e-8 relative error. Energy and sigma are bit-identical between the two conventions in this test.

The convention switch is a direct implementation of the source multiplicity difference, with no fitted parameters or empirical force correction. The CPU kernels were left unchanged. `reference-gradient-diagnostic.json` and `final-tests.txt` retain the observations. Energy-consistent gradient behavior was explicitly validated on the perturbed six-atom diagnostic; the seven-fixture reference comparison uses ReferenceV121 throughout.

## GPU implementation

The new public type is `dftd3::webgpu::GpuPeriodicD3`, with implementation in `crates/dftd3/src/webgpu/periodic.rs` and directly authored shader in `crates/dftd3/src/webgpu/periodic.wgsl`. It composes with the existing `GpuD3Context` and uses the original molecular shader's f32 algebra helpers, static element tables and C6 interpolation. The molecular `GpuD3` API retains its previous nonperiodic behavior.

The periodic graph has seven stages: lattice inverse and image bounds; periodic neighbors/CN/reference weights; C6 interpolation; BJ/ATM image interactions; per-atom tile reduction; CN chain-rule gradient and virial; final energy/virial reduction. All seven stages execute on the GPU. Host construction validates and packs static topology, coordinates and the lattice. It never evaluates CPU dispersion, coordination numbers or geometry-dependent neighbor lists.

Image bounds derive from reciprocal lattice-row lengths and the largest cutoff. Fractional pair displacement is recentered, followed by complete integer image enumeration over the bound. This changes the enumeration origin while retaining every image within the radial cutoff. Nonzero self-images are included. Chain, slab and bulk axes have explicit bit masks, and skew lattices use the same general matrix algebra. The device regenerates the inverse, bounds and neighbors on every evaluation, including after a GPU-written lattice change.

ATM neighbors are compacted into deterministic per-lane lists, with a checked capacity of 128 entries per lane by default. Work is split over 64 tiles per basis atom, each using 64 invocations. Every central atom gathers unordered pairs of distinct image sites. Shared C6 data remain quadratic in the basis size. Atom-owned gather and fixed tree reductions avoid floating-point atomics and cubic intermediate storage. A neighbor-capacity violation sets the result error flag; no truncated neighbor sum is accepted silently.

Virial contributions use actual translated pair and triplet displacement vectors, including self-images and CN chain-rule terms. A periodic cell can have zero basis-coordinate forces while carrying nonzero stress, so the molecular sum of positions times gradients is insufficient. The final periodic reduction reads the explicit image virials. It does not reuse the molecular virial shortcut.

## f32 design

Reference weights use shifted exponential normalization and normalized analytical weight derivatives. CN and ATM damping use stable sigmoids with bounded exponential arguments. BJ denominators are scaled through reciprocal powers. ATM angular polynomials are dimensionless, squared distances are divided by a common scale, inverse distances replace large high-order products, and logarithmic pair factors stabilize damping. Workgroup trees and tiled summations limit long serial accumulation depth. Integer neighbor indices are stored as exactly representable normal f32 values, avoiding subnormal bit-pattern storage.

Both shaders validate through Naga with optional capabilities disabled. No shader f64 emulation, float-atomic extension or subgroup feature is required. The WGSL and wgpu specifications were consulted at `https://www.w3.org/TR/WGSL/` and `https://docs.rs/wgpu/30.0.1/wgpu/`. Precision statements here are supported by hardware measurements on the tested Metal adapter, rather than cross-backend assumptions.

## Resident input/output composition

`GpuPeriodicD3::encode` records all periodic stages in a caller-provided command encoder without buffer allocation, CPU synchronization, readback or CPU neighbor construction. Pipelines are cached in the shared context; model buffers persist between calls. `positions_buffer` and `cell_buffer` expose GPU inputs; the first 48 bytes of the latter are three vec4 lattice columns in bohr. `encode_from_buffers` accepts GPU-resident positions and lattice sources. `result_buffer` uses the established molecular packed layout, including an error flag, energy/BJ/ATM totals, sigma rows, atom energies, CN, Cartesian gradients and dE/dCN.

A hardware test applies a shearing transformation to both coordinates and lattice with a WGSL producer, runs the full D3 graph, and consumes energy, an individual gradient component and an off-diagonal virial component in another WGSL shader. This entire chain is one GPU submission, with readback only after the consumer finishes. The results are compared to the separately captured Fortran sheared-cell reference. Changed/restored cells, translated basis coordinates and repeated resident execution are also tested.

Every downstream consumer must check the result header's error field. Host geometry updates invalidate the result until the next evaluation. Queue-write updates must follow submission of previously encoded work; multiple geometries in one command buffer should use encoded GPU copies. Invalid host updates preserve the previous valid geometry. GPU-side invalid geometry/cells and capacity exhaustion produce errors and can be followed by a successful restored evaluation.

## Fortran reference protocol

`reference.f90` links the existing pinned `libs-dftd3.a` and `libmctc-lib.a`, with matching module files and gfortran 16.2.0 using -O3 -fopenmp. The driver reads explicit bohr coordinates/lattice, periodic flags, parameters and cutoffs, then emits energy, all Cartesian gradient rows and all sigma rows with 17 decimal digits. Fresh captures used eight OpenMP threads and static scheduling. `benchmarks/d3_periodic_reference.py` generated fixtures from the checked-in `tests/parity_systems/TiO2_rutile.poscar`; perturbed cases have explicit nonzero displacements, and `sheared6` deforms lattice and coordinates together.

Parameters in every case are s6=1, s8=0.7875, s9=1, a1=0.4289, a2=4.4407, alp=14. Cutoffs are CN/BJ/ATM=25/50/25 bohr, except `long6`, which uses 40/60/40 bohr. Input files under `inputs/` preserve the exact structures and settings. Reference arrays and driver/input checksums are retained in `reference.json` and `reference/`. Reference executables, static libraries and relevant source hashes were additionally verified and frozen during the final GPU acceptance campaign.

## Accuracy results

Scalar relative error is |E_gpu-E_ref|/|E_ref|. Gradient error is ||g_gpu-g_ref||_2/||g_ref||_2; virial uses the analogous Frobenius norm. Independent Linf-normalized errors are also required below 1e-3. Every component is checked, with absolute errors reported for interpretation of tiny values. The table reports maxima across four rounds against fresh Fortran ReferenceV121 results.

| Case | Basis atoms | Energy relative | Gradient L2 relative | Virial relative |
|---|---:|---:|---:|---:|
| Rutile primitive | 6 | 1.5714e-7 | 3.3418e-6 | 1.3476e-7 |
| Perturbed primitive | 6 | 9.4681e-8 | 1.3174e-5 | 7.8146e-8 |
| Perturbed/sheared cell | 6 | 4.4641e-8 | 1.5448e-5 | 1.3920e-7 |
| Rutile 1x1x2 | 12 | 1.5714e-7 | 3.6354e-6 | 1.4703e-7 |
| Perturbed 2x2x2 | 48 | 7.0029e-8 | 7.7654e-6 | 1.9329e-7 |
| Perturbed 4x4x2 | 192 | 1.3625e-7 | 6.5852e-6 | 1.5987e-7 |
| Perturbed primitive, longer cutoffs | 6 | 1.5605e-7 | 1.8705e-5 | 2.1484e-6 |

Maximum absolute gradient error is 1.60894e-9 Hartree/bohr and maximum absolute virial error is 3.81660e-7 Hartree across the seven cases. Atomwise energy and CN comparisons also pass. Doubling the ideal rutile cell gives twice its GPU energy within the 1e-6 extensivity gate. Reference-compatible Cartesian gradients should not be used to assert supercell force invariance because of the upstream convention described above.

`summary.csv` and `summary.json` preserve all comparison norms, absolute errors and timings. Each `run-*.txt` contains the complete GPU arrays and CPU/Fortran/GPU comparison output. Source, reference, input and executable hashes remained unchanged throughout all four runs, and a separate post-archive recheck also passed.

## Tests and execution observations

Final command: `cargo test --release -p dftd3 --features webgpu -- --include-ignored --nocapture --test-threads=1`. Result: 34 passed, zero failed, zero ignored, followed by one passing doctest. The test executable completed in 5.14 seconds in the recorded final run. This includes the pre-existing molecular GPU tests, original CPU/Fortran oracles, CPU parallel checks, seven periodic Fortran fixtures, explicit physical-gradient finite differences, periodic GPU producer/consumer composition, overflow and invalid-input recovery, partial periodic axes and a one-atom skew-cell self-image check. Explicit hardware tests require an adapter; unavailable hardware is an error.

Clippy for the library completed with exit code zero. Six existing warnings remain in unchanged CPU source: three range-loop suggestions, two large constant arrays and one complex return type. There were no new periodic implementation warnings in that run. Strict warning-free workspace linting is outside this result.

Four-round median host encode + submit + completion time, averaged over three resident evaluations with result readback excluded, was 1.0013 ms for perturbed6, 3.4613 ms for perturbed48, 6.6590 ms for perturbed192 and 3.2179 ms for long6. These are descriptive resident wall-time observations, with unpinned host scheduling. They are distinct from hardware timestamp measurements and are not presented as controlled CPU/GPU speedup ratios.

Persistent model buffers use 1,613,744 bytes for the six-atom cases, 12,966,512 bytes for 48 atoms and 52,747,376 bytes (50.30 MiB) for 192 atoms. Fixed neighbor capacity is intentionally conservative. The implementation rejects unsupported buffer sizes, image extents greater than 32 along an active axis, per-atom enumeration above 4,194,304 candidate sites and neighbor-list overflow. It never changes cutoffs to fit the budget. Other backends, arbitrary extreme cell shapes and every element/parameter combination have not been exhaustively tested.

## Public use and reproduction

Enable `dftd3/webgpu`. A periodic Structure contains its lattice and active boundary directions. Choose the gradient convention explicitly in applications:

```rust
use dftd3::{D3Cutoff, D3Parameters};
use dftd3::webgpu::{GpuPeriodicD3, PeriodicGradientConvention};

// Inside an async function returning Result, with an existing shared context:
let d3 = GpuPeriodicD3::new_with_convention(
    context,
    &structure,
    D3Parameters::PBE_BJ,
    D3Cutoff::default(),
    PeriodicGradientConvention::EnergyDerivative,
).await?;
d3.encode(&mut encoder);
// Downstream WGSL may consume d3.result_buffer() in the same submission.
```

For exact parity with the existing CPU/pinned Fortran convention, select `ReferenceV121`. The standalone periodic API composes with existing GPU buffers; this delivery does not automatically replace D3 inside the separate g-xTB SCF graph.

The reference capture is already retained; rerunning it is unnecessary for GPU validation. The commands below can be run through Python subprocess argument arrays. Select a fresh archive directory for another acceptance campaign:

```text
cargo test --release -p dftd3 --features webgpu -- --include-ignored --nocapture --test-threads=1
python3 benchmarks/d3_periodic_gpu_validation.py --output benchmarks/d3-periodic-new-run --rounds 4
```

Toolchain: rustc 1.100.0-nightly (908501772 2026-08-30), GNU Fortran 16.2.0, wgpu 30.0.1. Hardware: Apple M4 Max IntegratedGpu, Metal.

Final Rust test executable SHA256: `cf9b76564c38dac9337665d490fc0f1e5908a14887523387ed22e4bdb6d44991`.
Periodic WGSL SHA256: `9a048fddeaad184ba4d4a074d65e8e97d6fa7fbfb0907055a3c8a4c30f58ae31`.

MCP evidence: fresh Fortran references `task_b6d7f494ae45e064`; independent Fortran finite differences `task_691e34cd39698875`; periodic lifecycle/convention acceptance `task_3582163d5f9643f9`; final full regression `task_29d2e831e632b95d`; Clippy `task_16a74bc286a0e64f`; four-round archive `task_8ab1949cfa12b22e`; post-archive recheck `task_4cd88b65ebcc869f`.

## MCP invocation notes and delivery state

The initial Python inspection incorrectly supplied a top-level cwd. Runtime returned BAD_REQUEST and executed no program. Omitting cwd in runtime-Python mode resolved it. A later edit supplied an incorrect SHA for the newly created shader; the atomic batch returned STALE_REVISION and applied no changes. The current source was reread, the actual content reviewed, and the edit reconstructed with its current revision. Neither incident was a safety-filter rejection. Subsequent commands used the validated Python runtime form and results were recovered using existing task IDs. No approval controls were changed and no unrelated processes were modified. The exact invocation constraints are recorded in PLAN.md.

Implementation and benchmark evidence are uncommitted. Existing unrelated tb/GPU edits and the preceding molecular GPU work remain intact. The local .gitignore exceptions preserve the intentional JSON evidence when this directory is staged in a later commit.

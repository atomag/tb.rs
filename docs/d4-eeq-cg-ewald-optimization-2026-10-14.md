# EEQ2019 CPU/GPU workload reduction: CG, D4 handoff and periodic Ewald

Date: 2026-10-14. Repository: /Users/boyu/code/ctb.rs. Base HEAD was `27582b5c`. Changes remain uncommitted and existing unrelated working-tree edits are preserved.

## Delivered implementation

The independent GPU EEQ2019 owner resides in `crates/dftd4/src/webgpu/eeq_gpu.rs`; its canonical WGSL entry points are in `crates/dftd4/src/shaders/eeq2019.wgsl`. Small finite molecules retain the original single-workgroup fused projected-CG implementation (N <= 128). Expanding that fused route to 256 and 512 atoms was tested, caused an observed slowdown, and was reverted.

For larger finite molecules, the multi-workgroup projected-CG matrix-vector multiplication is conditionally dispatched with GPU-generated indirect arguments. A distinct argument buffer is written through a dedicated bind group, maintaining WebGPU's mutually exclusive storage-write/indirect usage contract for each dispatch. After convergence or curvature failure, the indirect matvec grid becomes zero; the light scalar step commands remain recorded and observe the status. The existing terminal convergence/residual/charge-constraint rejection gates remain active. Systems using multi-axis dispatch remain on the explicit direct fallback.

In `crates/dftd4/src/webgpu/eeq.rs`, `eeq_gpu.rs`, `pass.rs`, and the EEQ WGSL shader, the D4 terminal high/low charge-potential records are read by a GPU import kernel into the EEQ adjoint RHS. The D4 evaluation, potential import, GPU adjoint and Cartesian/virial response are encoded into one command buffer and submitted once. There is no intermediate D4 readback or CPU->GPU dE/dq upload. Two terminal staging buffers are mapped for the final D4 result and EEQ response. Initialization and new-geometry EEQ charge solves still read back charges for the public host-side charge API. The public CPU-f64 default is unchanged; GPU-f32 is an explicit choice. Transactional topology replacement retains the selected GPU mode.

The CPU-f64 3D bulk Ewald owner retains its Ewald descriptor, wrapped geometry, reciprocal vectors, phases and real-space translation stencil across KKT construction and adjoint contraction. `charges.rs` also avoids building the molecular Gaussian Coulomb matrix only to overwrite it with the bulk Ewald matrix. For N <= 256, an `OnceLock` memoizes the triangular real-space pair derivative vectors and virial matrices after first use. Subsequent adjoints for an unchanged geometry reuse them. Large systems compute pairs on demand, avoiding unbounded quadratic cache growth. This preserves the existing Ewald formula, and updates create a new descriptor/cache. Chain and slab still reject automatic EEQ and require external charges.

## Numerical gates

The default `eeq_gpu` and `eeq_gpu_integration` tests compare 3-, 65- and 256-atom GPU values with CPU-f64 EEQ. Additional opt-in release tests cover 512 and 1025 atoms; these checks remain opt-in to keep debug tests bounded. The optimized large GPU charge test passed with max charge error 4.34e-6 (512 atoms) and 5.94e-6 (1025); corresponding GPU adjoint gradient errors were 3.30e-8 and 2.27e-8 Ha/Bohr. The full GPU EEQ+D4 release tests passed against the f64 reference: N=512 energy error 8.09e-7 Ha, gradient max 1.50e-8 Ha/Bohr, strain max 1.77e-6 Ha; N=1025 energy error 2.79e-6 Ha, gradient max 1.97e-8 Ha/Bohr, strain max 3.04e-6 Ha. Existing tolerances were unchanged. Geometry-update and GPU topology-replacement checks passed. The existing periodic energy, force, strain, supercell replication and finite-difference checks passed after caching.

## Measurement protocol and artifact identities

Device: Apple M4 Max, Metal; optimized Rust release build; mixed C/O/N/H grids with 3.1, 3.3, 3.7 Bohr spacings. D4 CN/pair/ATM cutoffs were 12/12/6 Bohr, widths 2/1 Bohr, ATM enabled. Results are fixture- and machine-specific. Context/device initialization and compilation are separate from warm timings. The new-geometry case perturbs the first atom by +0.027 Bohr, times `update_geometry()` followed immediately by `evaluate()`, and reports their sum as `update_total_ms`. For regular benchmarks, each of three isolated processes executed warmups and seven warm evaluations; medians are across process medians. The narrow crossover was verified separately by A/B/B/A serial ordering with two processes per implementation.

Final measured release binary SHA256: `071cef0a3482a003ec837531619a811bb5f1d1e085a2821948506e7d968bf1c1`. Preserved raw result directories: `target/d4-eeq-gpu-20261014/newgeometry-*`, narrow-comparison result files `newgeometry-abba.json` and `newgeometry-abba-refined.json`. Earlier bridge validation release binary: `b2f7dbd894dcd696ba3de39655b4dbf61f22411cf012650ab9ce6edda2a3a196`.

### Molecular new-geometry cost (ms, update plus first evaluation)

| N | CPU-f64 EEQ + GPU D4 | GPU-f32 EEQ + GPU D4 | Comparison |
|---:|---:|---:|---|
| 384 | 9.290 | 12.667 | ABBA |
| 448 | 11.896 | 14.693 | ABBA |
| 512 | 14.728 | 17.806 | ABBA |
| 576 | 20.224 | 21.493 | ABBA |
| 592 | 24.606 | 22.481 | ABBA |
| 608 | 24.161 | 23.581 | ABBA |
| 624 | 24.275 | 23.792 | ABBA |
| 640 | 25.646 | 24.393 | ABBA |
| 768 | 51.482 | 31.705 | isolated process medians |
| 896 | 63.350 | 36.909 | isolated process medians |
| 1025 | 88.263 | 48.980 | isolated process medians |
| 1536 | 249.262 | 74.168 | isolated process medians |
| 2048 | 570.790 | 113.941 | isolated process medians |
| 3073 | 1843.638 | 268.319 | isolated process medians |

The per-new-geometry crossover on this particular fixture is approximately 580-600 atoms, bracketed by the 576- and 592-atom ABBA measurements; numerical noise and shape-dependent kernel/blocking effects make this an empirical range. At 1536/2048/3073 atoms, the GPU new-geometry route is ~3.36x/~5.01x/~6.87x faster. A CPU-f64 LU charge factorization scales cubically and dominates large fresh geometries. The GPU charge solve remains finite-molecule-only and uses f32.

### Warm fixed-geometry cost (ms)

| N | CPU-f64 EEQ + GPU D4 | GPU-f32 EEQ + GPU D4 |
|---:|---:|---:|
| 1536 | 28.722 | 37.297 |
| 2048 | 46.726 | 55.363 |
| 3073 | 95.183 | 126.298 |

After CPU-f64 LU caching, its adjoint response remains cheaper than the current GPU projected solve and GPU response at these sizes. Hence the crossover depends strongly on the geometry-change workload. The GPU D4/EEQ response still uses two terminal host mappings; eliminating even these would require a new combined device-side reduction and a shared terminal error certificate.

### Periodic Ewald warm-response measurements

On the 32-atom bulk fixture, previously measured charge response was 5.772 ms (pre-pair-cache release), versus 0.380 ms after caching. At 64 atoms, 21.404 ms became 0.772 ms. These correspond to approximately 93.4% and 96.4% reductions in the repeated response stage. Full warm total changed from 12.433 to 5.759 ms (32 atoms) and 29.463 to 8.291 ms (64 atoms). The version-to-version measurements were taken in separate batches and are not a strict paired A/B/B/A performance certificate. Charge preparation and each geometry update continue to rebuild the dense Ewald matrix and LU; no equal savings apply to those stages. Cached triangular real-space response storage remains quadratic up to the explicit 256-atom cap.

## Remaining limits and next optimization opportunities

The fixed 96-iteration command schedule still records small step commands after convergence, even though heavy GPU matvec dispatch is dynamically suppressed. The GPU projected algorithm stores a dense f32 Coulomb matrix and may fail its residual/curvature checks; it intentionally has no silent CPU fallback. All periodic EEQ charge/adjoint work remains CPU f64 and 3D bulk only. Preparing charges from each new molecular geometry still incurs a GPU-to-host charge readback for the public API; the actual evaluated D4-to-EEQ gradient chain is resident. The GPU response kernel remains O(N^2), repeats pair derivatives by atom, and may be worth a separate algorithmic reduction before broadening GPU EEQ defaults. Large-system f32/CPU-f64 parity was directly measured only through 1025 atoms, although larger finite-molecule benchmarks completed.

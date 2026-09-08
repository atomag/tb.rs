# GPU-resident DFT-D3 delivery — 2026-09-09 JST

## Acceptance

The requested caffeine/TiO2 finite-cluster target is achieved on the Apple M4 Max GPU through wgpu's Metal backend. The complete geometry-dependent D3(BJ)+ATM energy, Cartesian gradient and raw virial evaluation executes in directly authored f32 WGSL. No Fortran process was run. The production GPU path neither evaluates D3 on the CPU nor falls back to the CPU when inputs or hardware are unsupported.

Four acceptance rounds passed on all eight checked-in fixtures. Every round also repeats ten complete resident graphs without geometry reuploads or intermediate result downloads and verifies exact repeatability within the tested binary/device. Maximum relative errors across the fixtures are 1.527691e-7 for energy, 1.134751e-5 for gradient L2, 2.521328e-5 for gradient Linf, and 6.630230e-6 for virial Frobenius norm. The target is 1e-3. Maximum Cartesian component absolute error is 3.488489e-8 Hartree/Bohr; maximum virial component absolute error is 3.198610e-7 Hartree.

Evidence is in `summary.csv`, `summary.json`, `run-0.txt` through `run-3.txt`, `final-tests.txt`, and `finite-difference.txt`. These files are generated from actual hardware execution. The JSON includes source, input, driver, manifest, lockfile and executable SHA256 values. Before/after checks and a final independent recheck passed.

## Implementation and residency

The optional `dftd3/webgpu` feature exports `webgpu::GpuD3Context` and `webgpu::GpuD3`. The implementation is isolated in `crates/dftd3/src/webgpu/`; CPU kernel algorithms and unrelated tb/GPU work are unchanged.

`GpuD3Context` owns the shared device, queue, bind-group layout and five cached compute pipelines. It can request a hardware adapter or reuse an application's existing wgpu device and queue. `GpuD3` owns persistent buffers for one topology. Host setup packs static element/reference tables and converts coordinates; it never computes coordination numbers, interpolated C6 coefficients, energies or derivatives.

The directly authored `d3.wgsl` defines this command graph:

1. `coordination_weights`: atom-owned exponential CN gather, tree reduction, Gaussian reference normalization and analytical weight derivatives.
2. `c6_pairs`: GPU C6 interpolation, both directional CN derivatives, distances, CN radial derivatives and ATM logarithmic pair factors; symmetric pair storage.
3. `bj_atm`: BJ and ATM energy, direct Cartesian gradients and dE/dCN, with atom-owned accumulation.
4. `cn_gradient`: the complete CN chain-rule gradient contribution.
5. `reduce_result`: device totals, BJ/ATM decomposition, net gradient and the nine raw virial components.

All five stages are recorded by `GpuD3::encode` in the caller's command encoder. This operation has no buffer allocation, queue submission, host wait, readback or CPU D3 call. All intermediates remain device-resident. `submit` and native `readback` are separate convenience methods; a caller can keep results entirely on-device through `result_buffer`. GPU-generated geometry can be provided through `encode_from_positions`, or an upstream shader can write `positions_buffer` before D3 is encoded.

A hardware test chains a WGSL geometry producer, the complete D3 graph, and a WGSL consumer of energy, gradient and sigma in one command submission. Its only readback occurs after the consumer finishes. The producer moves an atom and the consumer's results are checked against the changed f64 CPU geometry. This provides a non-vacuous integration proof of GPU-to-GPU residency.

Output records are vec4<f32>: header `[E, E_BJ, E_ATM, error]`, three sigma rows, net gradient, then two records per atom `[E_i, BJ_i, ATM_i, CN_i]` and `[gx, gy, gz, dE/dCN_i]`. Consumers must require a zero error flag. Initial results and host geometry updates invalidate that flag until the graph completes. Every evaluation overwrites its own outputs, avoiding accumulation across geometries. Queue-write geometry updates must occur after previously encoded work is submitted; use encoded GPU copies for multiple geometries in one command buffer.

## f32 algebra and GPU execution design

The numerical source is the retained simple-dftd3 v1.2.1 translation, source commit `3425201769e7c56e98e3831f9bdb7be71cfaec0d`, specifically `src/dftd3/ncoord.f90`, `model.f90`, `damping/rational.f90`, `damping/atm.f90`, and tblite's D3 stage wiring. Static tables are packed directly from the same checked-in Rust reference data.

Gaussian interpolation uses a shifted exponential normalization. With reference CN c_r and atom CN c,

\[
\ell_r=-4(c-c_r)^2,\quad
w_r=\frac{e^{\ell_r-\max_s\ell_s}}{\sum_s e^{\ell_s-\max_t\ell_t}},\quad
\frac{\partial w_r}{\partial c}=8w_r(c_r-\sum_s w_s c_s).
\]

This avoids premature f32 underflow and subtraction of large unnormalized derivative terms. CN and ATM damping use a stable sigmoid whose exponential argument is always nonpositive.

BJ denominators are expressed with a common squared-distance scale and reciprocal powers. ATM angular polynomials use dimensionless squared distances divided by their maximum. The distance product is represented through inverse distances, avoiding formation of large fifteenth-order distance products. ATM damping uses the sum of logarithmic pair factors, followed by a bounded sigmoid. Analytical derivatives follow the same scaled algebra; no fitted corrections, finite-difference production gradients or changed damping parameters are used.

One workgroup owns one atom's result. Triplets are gathered separately by each of their three atoms, trading redundant arithmetic for no floating-point atomic updates and no cubic intermediate storage. Workgroup tree reductions reduce long serial summation depth. A GPU pair table is shared across all atom groups. Molecular virial is obtained on-device from the complete analytic gradient,

\[
\sigma_{ab}=\sum_i g_{ia}(R_{ib}-R_{0b}),
\]

with a common origin. Host coordinates are centered in f64 before f32 packing, preserving small separations under large absolute translations. External GPU producers must supply coordinates in the documented f32 domain.

The graph uses core workgroup barriers, f32 arithmetic and storage buffers. Naga validation passes with optional shader capabilities disabled; no f64 emulation, subgroup requirement or float-atomic extension is used. Relevant API/specification references consulted: `https://www.w3.org/TR/WGSL/` (31 August 2026 draft) and `https://docs.rs/wgpu/30.0.1/wgpu/struct.Device.html`. Floating-point results are validated empirically on the actual target backend; no cross-backend bitwise claim is made.

## Precision results

PBE-D3(BJ)+ATM; s6=1, s8=0.7875, s9=1, a1=0.4289, a2=4.4407, alp=14. CN/BJ/ATM cutoffs are 40/60/40 Bohr in both implementations. Library CPU defaults remain 25/50/25 Bohr. Inputs are the archived caffeine aggregates and unrelaxed rutile-derived finite TiO2 clusters in `benchmarks/d3-rust-delivery-20260909/inputs/`.

For scalar E, relative error is |E_gpu-E_cpu|/|E_cpu|. For gradients and sigma the reported values are normwise errors, ||X_gpu-X_cpu||/||X_cpu||. Every component participates in the norm and absolute-error checks; tiny or exactly zero individual components do not receive an artificial componentwise relative-error interpretation. The executable also enforces Linf-normalized errors below 1e-3 and separately checks CN, BJ and ATM energies, so cancellation between physical terms cannot mask an error.

| Fixture | Atoms | Energy relative | Gradient L2 relative | Virial relative | Maximum gradient absolute, Eh/Bohr |
|---|---:|---:|---:|---:|---:|
| Caffeine x1 | 24 | 1.528e-7 | 1.123e-5 | 6.630e-6 | 1.335e-8 |
| Caffeine x4 | 96 | 6.654e-8 | 8.731e-6 | 1.768e-6 | 1.636e-8 |
| Caffeine x8 | 192 | 2.560e-8 | 1.135e-5 | 2.858e-6 | 3.488e-8 |
| Caffeine x12 | 288 | 2.709e-9 | 1.133e-5 | 1.756e-6 | 2.862e-8 |
| TiO2 | 12 | 2.278e-8 | 1.375e-6 | 6.322e-7 | 9.974e-10 |
| TiO2 | 48 | 4.746e-8 | 1.979e-6 | 2.719e-7 | 7.632e-9 |
| TiO2 | 108 | 1.461e-8 | 2.313e-6 | 2.106e-7 | 1.784e-8 |
| TiO2 | 192 | 1.111e-8 | 2.417e-6 | 2.859e-7 | 1.547e-8 |

The maximum separate ATM-energy relative error is 1.893059e-6; CN relative error is at most 3.404069e-7. Full C6 matrices and atomwise energies are additionally tested on a nontrivial small molecular probe.

## Tests and finite-difference convergence

The final command `cargo test --release -p dftd3 --features webgpu -- --include-ignored --nocapture --test-threads=1` completed with 29 passed, zero failed, zero ignored, followed by one passing doctest. It explicitly executes all hardware tests, the original released-reference CPU tests, periodic CPU regressions, CPU parallel checks and the prior benchmark-scale acceptance test. The entire test executable completed in 1.79 seconds in the final run. Missing hardware is an error for explicitly selected GPU tests, never a passing skip.

Hardware checks include initial result invalidation, repeated results, moved/restored geometry, separate BJ-only and ATM-only evaluations, custom damping exponent, all-zero/sub-epsilon scaling, single atoms/dimers, finite-difference gradients and all nine deformation derivatives, large absolute translations, host nonfinite input, device-injected NaN/infinity/out-of-domain positions, changed topology, periodic rejection, coincident pairs and recovery after failed input.

An initial central deformation stencil with h=0.005 gave GPU relative error 3.38364e-3. The same f64 CPU stencil gave 3.29031e-3. Halving h reduced CPU error to 8.25525e-4, confirming the leading second-order stencil error; GPU error at the half step was 9.85146e-4. Richardson extrapolation from these two independently evaluated GPU stencils gave 4.81856e-4 relative error. The unchanged threshold is 1e-3. GPU-energy finite-difference Cartesian gradients gave 2.97496e-4. No production formula or acceptance tolerance was changed to accommodate this test.

Clippy completed with exit code zero after resolving the new GPU buffer-limit conversion and wgpu auto-trait recursion-depth findings. Six existing CPU-source warnings remain: three range-loop suggestions, two large constant arrays and one existing return-type complexity warning. Strict warning-free Clippy is not claimed. The original strict invocation and final output are retained in `clippy.txt` and `clippy-final.txt`.

## Timing and memory observations

The acceptance executable measures host command encoding + submission + completion for ten graphs and divides by ten, with no intermediate transfers or final readback inside that region. This is descriptive resident graph wall time, distinct from hardware timestamp duration and from a comparative CPU/GPU speed benchmark. Four-round median was 0.608100 ms for caffeine-288 and 0.367054 ms for TiO2-192, including the full gradients and virial. Small cases are dispatch-dominated and first-case/device effects are visible; no speedup claim is based on these observations.

Persistent device allocation is 2,717,456 bytes for caffeine-288 and 1,220,528 bytes for TiO2-192, excluding cached pipelines and explicit readback staging. The dominant pair storage is 32*N*N bytes. There is no O(N^3) buffer. Default device storage-buffer limits can restrict the atom count below the explicit 4096-atom upper guard.

## Scope and reproduction

This is a standalone molecular D3 GPU API with GPU-buffer composition hooks. It does not automatically replace D3 inside the unrelated g-xTB SCF GPU execution graph. Periodic D3 GPU evaluation is explicitly rejected. Pair-resolved NxN energy decomposition is not a GPU public output in this delivery; total/atomwise energies, BJ/ATM totals, CN, C6 and analytic derivatives are available. Browser WebGPU, Vulkan and discrete NVIDIA/AMD execution have not been hardware-tested here. The 1e-3 guarantee is the demonstrated acceptance gate for these fixtures and parameter settings, not a universal guarantee for arbitrary geometries, near-cutoff discontinuities or every supported element.

The public module documents numerical-domain restrictions and error-status handling. Normal supported geometry remains entirely on-device after initial upload. Unsupported inputs return errors; no silent precision approximation or CPU result substitution occurs.

Reproduce from the repository root using the commands below via Python subprocess or the development runner. A new campaign needs a new output directory to preserve existing evidence.

```text
cargo test --release -p dftd3 --features webgpu -- --include-ignored --nocapture --test-threads=1
cargo build --release -p dftd3 --features webgpu --example d3_gpu_acceptance
python3 benchmarks/d3_gpu_validation.py --output benchmarks/d3-wgpu-new-run --rounds 4
```

Build: rustc 1.100.0-nightly (908501772 2026-08-30), wgpu 30.0.1, release profile. Adapter: Apple M4 Max, Metal, hardware IntegratedGpu.

Final acceptance executable SHA256:
`ed4838523c5e0e44013f8530da04692df7e44c1b1e6c26c4d9bf8bdd71286093`

WGSL SHA256:
`cdfe16439e3e54fa6594bfcffa3e69a9a9a296e16575a65e7f4cda1d74b81e57`

MCP evidence: final suite/build `task_8b10cdb2f44a821f`; hardware finite differences `task_f8a081758b098069`; four-round acceptance `task_abfde3101447354c`; final provenance/scope check `task_4a5873f4478887a6`. Changes are left uncommitted for review. Unrelated pre-existing GPU work is preserved.

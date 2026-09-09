# Periodic D3 on NVIDIA A100 — 2026-09-09

## Outcome

The exact GPU-resident D3 implementation from tb.rs commit `32ec126a1d93c1fdbd455d6446b4a068ac13fc3f` runs correctly and quickly on NVIDIA A100 through wgpu/Vulkan. All seven periodic TiO2 fixtures pass the archived Fortran-reference accuracy gates. On the 192-atom perturbed cell, one completed evaluation takes 6.981 ms median and a 20-evaluation resident batch takes 7.117 ms/evaluation. The same 20-evaluation harness on Apple M4 Max/Metal takes 6.581 ms/evaluation, so the current portable WGSL is about 8.1% slower on A100 for this largest matched batch. Single-evaluation medians are 6.981 ms on A100 and 6.830 ms on M4 Max, a 2.2% difference.

The result demonstrates cross-backend portability with essentially the same large-system throughput. It does not demonstrate an A100 advantage yet. The current graph uses portable WGSL, 64-thread workgroups, fixed tree reductions and no NVIDIA/subgroup-specific path.

## Provenance and hardware

The source was transferred as an exact `git archive` of commit `32ec126a` because the Mango host cannot authenticate to the repository origin. Archive SHA256: `768ba94fe1b0b244354a550c5297c078fff10c36959fa31728b290c8b6d686eb`. The benchmark-only harness SHA256 is `0f2a59bfe8298199b4e32d0d44d8a0a4f0bed0f95429c6a8022b34e6415a8438`. The periodic WGSL SHA256 is `9a048fddeaad184ba4d4a074d65e8e97d6fa7fbfb0907055a3c8a4c30f58ae31` on both hosts.

A100 benchmark binary SHA256: `6d60c5ba46930c5f101fa56667a42d15ec1e0c8b133f8ba3ca7593dd9dc62d5c`.

Mango has four NVIDIA A100-PCIE-40GB GPUs, driver 580.178.04, compute capability 8.0. wgpu selected PCI bus `0000:81:00.0`, reported as a Vulkan discrete GPU with subgroup size 32. Before and after benchmarking that device reported 0% GPU utilization. It carried an unrelated idle allocation of about 4874 MiB throughout; the D3 process returned to that baseline after exit.

## Accuracy on A100

The committed hardware acceptance test was run directly on A100/Vulkan against the same archived Fortran arrays used for the M4 acceptance. Every periodic fixture passed the unchanged 1e-3 relative gate for energy, Cartesian gradient and virial.

For the 192-atom perturbed TiO2 case, maximum measured relative errors were:

- energy: 6.3141e-8
- gradient L2: 6.3523e-6
- virial Frobenius: 4.9614e-8

Across the seven A100 timing cases, the largest observed relative errors were of order 1e-7 in energy, 1.92e-5 in gradients and 2.33e-6 in virial. The f32 rounding pattern differs slightly from Metal while remaining well inside the numerical contract.

## A100 timing

Three process rounds were run. Single-call latency uses one complete graph per submission with nine samples. Throughput batches many complete graphs into one command buffer, with five samples. Each process recreates its context/model outside the recurring timed region and verifies its result against the archived reference.

| Case | Basis atoms | A100 one-call, ms | A100 batched, ms/eval | Persistent D3 buffers, MiB |
|---|---:|---:|---:|---:|
| Rutile primitive | 6 | 1.357 | 1.416 | 1.54 |
| Perturbed primitive | 6 | 1.369 | 1.405 | 1.54 |
| Sheared primitive | 6 | 1.369 | 1.337 | 1.54 |
| Rutile 1x1x2 | 12 | 1.630 | 1.678 | 3.08 |
| Perturbed 2x2x2 | 48 | 2.650 | 2.718 | 12.37 |
| Perturbed 4x4x2 | 192 | 6.981 | 7.117 | 50.30 |
| Perturbed primitive, 40/60/40 cutoffs | 6 | 3.793 | 3.932 | 1.54 |

For 48 and 192 atoms, a separate mode that materializes the complete result to the host measured 2.668 ms and 7.001 ms respectively. These are independent process measurements; subtracting them from resident medians is not a reliable estimate of readback cost.

## Direct M4 Max comparison

The same benchmark harness and WGSL were used on both hosts. The primary M4 measurements below use one completed evaluation per submission. The final row uses a newly repeated identical 20-evaluation batch on each host.

| Workload | M4 Max/Metal, ms | A100/Vulkan, ms | A100 / M4 |
|---|---:|---:|---:|
| TiO2-48 one-call | 2.186 | 2.650 | 1.21x |
| TiO2-192 one-call | 6.830 | 6.981 | 1.02x |
| TiO2-192, identical 20-evaluation batch | 6.581 | 7.117 | 1.08x |
| Long-cutoff TiO2-6 one-call | 2.833 | 3.793 | 1.34x |

Small-cell timings are dispatch-sensitive and can reverse ordering across runs. The 192-atom result is the most useful current cross-device comparison: throughput is very close, with M4 Max ahead by roughly 8% in the identical batch protocol.

## A100 utilization and memory observations

A separate 100-evaluation resident run of TiO2-192 was sampled with `nvidia-smi`. Its timed samples were 7.963, 6.901 and 6.895 ms/evaluation; the first sample includes clock-ramp effects. During active samples:

- mean reported GPU utilization: 85.4%; steady samples were mostly 94–100%
- maximum SM clock: 1410 MHz
- mean/maximum observed power: 158.7 / 201.1 W
- NVIDIA memory-utilization metric: 0% in all sampled intervals
- device memory usage rose from about 4874 MiB idle to 5100 MiB active, an observed process-associated delta of about 226 MiB

`GpuPeriodicD3::allocated_bytes()` reports 50.30 MiB for TiO2-192. The ~226 MiB device-memory delta includes Vulkan/wgpu/driver and other process allocations and must not be added to the 50.30 MiB model value as if they were disjoint allocations.

The utilization counter indicates the GPU is continuously busy during the long batch. It does not establish full SM arithmetic occupancy. The zero memory-utilization reading makes DRAM bandwidth saturation unlikely in this run. Detailed attribution requires Nsight Compute or Vulkan timestamp/occupancy instrumentation.

## Startup

A100 context creation is expensive in this standalone process benchmark: roughly 355–369 ms median across cases. Periodic model initialization after the context is about 7.5 ms. For the 192-atom case the first evaluation is about 7.04 ms. The equivalent fresh M4 process measured about 21.8 ms context creation and 9.3 ms model initialization. Persistent reuse is therefore especially important on the A100/Vulkan path.

## Interpretation

The portable implementation already transfers cleanly from Metal to Vulkan and preserves the numerical target. A100's much higher nominal peak compute does not improve this workload yet. The current execution shape is branch-heavy and synchronization-heavy: periodic neighbor/image traversal, 64-thread workgroups, explicit barriers/tree reductions, and many small-to-medium dispatches. The A100 subgroup is 32 lanes, while the portable shader does not use subgroup-native reductions.

High-value A100-specific follow-up work is therefore profiling and execution-shape tuning: timestamp each stage, inspect achieved occupancy/instruction mix with Nsight, evaluate subgroup reductions, tune workgroup/tile dimensions, compact the fixed neighbor representation, and consider stage fusion or persistent work queues. Any backend-specific optimization should retain the existing portable path and the current Fortran-reference accuracy gates.

Raw A100 measurements are in `results.json` in this directory. Production source was not modified on Mango.

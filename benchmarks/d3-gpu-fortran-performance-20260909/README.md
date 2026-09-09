# Periodic D3 GPU versus Fortran: speed and memory, 2026-09-09 JST

## Result

The committed GPU implementation is substantially faster on these periodic TiO2 workloads and has a substantially higher memory footprint. For the perturbed 192-atom cell, the full resident GPU evaluation takes 6.830 ms versus 280.013 ms for eight-thread Fortran with dynamic scheduling: 41.0x. Including complete host result materialization gives 6.892 ms, or 40.6x. Peak process footprint is 228.30 MiB for the GPU process versus 4.94 MiB for Fortran; the declared D3 GPU model buffers are 50.30 MiB.

The production implementation remains at main commit 32ec126a1d93c1fdbd455d6446b4a068ac13fc3f. Only benchmark drivers, an example manifest entry and measurement artifacts were added. No production kernels, parameters, cutoffs or numerical tolerances were modified.

## Compared work and timing boundaries

Host: Apple M4 Max, 16 logical/physical CPUs (12 performance and 4 efficiency cores), 128 GiB memory. GPU backend: Metal. GPU arithmetic is f32; the pinned simple-dftd3 v1.2.1 library is f64, built using gfortran 16.2.0 with -O3 -fopenmp. Exact library, compiler, source, input and binary provenance is retained in results.json. The GPU benchmark uses the normal public GpuPeriodicD3 API; Fortran calls get_dispersion with energy, gradient and sigma output arguments.

Every evaluation computes PBE-D3(BJ)+ATM energy, all Cartesian gradients and all nine raw virial components. Both implementations use the explicit ReferenceV121 gradient convention. This comparison measures implementation, precision and hardware differences together. It does not isolate a same-kernel, same-precision hardware speedup. The known v1.2.1 periodic Cartesian multiplicity issue is documented in ../d3-periodic-wgpu-20260909/README.md; no convention was changed for timing.

All inputs and reference arrays come unchanged from ../d3-periodic-wgpu-20260909/. Cutoffs are CN/BJ/ATM = 25/50/25 bohr, except long6 at 40/60/40 bohr. Numerical gates check each full output array against the pinned reference on every run: 1e-3 relative L2 and Linf for GPU, and 1e-8 for Fortran. GPU maximum observed relative errors remained 1.5714e-7 for energy, 1.8705e-5 for gradients and 2.1484e-6 for virial.

The initial sweep measures Fortran at 1, 2, 4 and 8 threads with OMP_SCHEDULE=static, plus GPU resident, single-call completion latency and host-materialized output modes. It uses calibrated equal iteration counts for each case across all backends, three samples per process, three warmups and one initial reference evaluation. Four rounds reverse both case and backend order. Its data are in results.json and summary.csv.

The primary paired comparison uses OMP_SCHEDULE=dynamic,1, GNU libgomp's documented default. It compares Fortran/8, GPU resident and GPU host-result modes with exactly one complete evaluation per timed sample, three samples, three warmups and one initial evaluation. Four rounds reverse case and backend order. Data are in default-schedule/results.json and default-schedule/summary.csv. Benchmark processes never overlap one another.

GPU resident timing includes command encoding, submission and waiting for the complete graph. Host-result timing additionally includes allocation, copying, mapping and unpacking of all returned results. Fortran output arrays are available on the host at the end of its timed call. Initial context/model construction, process launch, parsing, first evaluation and warmups are outside recurring evaluation timing and retained separately. No CPU dispersion result is substituted into GPU execution. The completion boundary follows wgpu Device::poll(PollType::Wait); Fortran uses omp_get_wtime on the calling thread.

## Primary speed comparison

Milliseconds per full evaluation. Values are medians of four process-level sample medians. GPU resident and GPU-to-host measurements are independent runs. Small-case timing variability can make the latter appear faster; subtracting these independently sampled medians would not estimate readback overhead reliably.

| Periodic TiO2 case | Basis atoms | Fortran 8T dynamic | GPU resident | GPU + host result | Resident speedup |
|---|---:|---:|---:|---:|---:|
| Rutile primitive | 6 | 28.220 | 1.671 | 1.403 | 16.9x |
| Perturbed primitive | 6 | 28.258 | 1.652 | 1.075 | 17.1x |
| Sheared primitive | 6 | 27.560 | 1.229 | 1.331 | 22.4x |
| Rutile 1x1x2 | 12 | 31.496 | 3.037 | 1.701 | 10.4x |
| Perturbed 2x2x2 | 48 | 75.964 | 2.186 | 2.206 | 34.7x |
| Perturbed 4x4x2 | 192 | 280.013 | 6.830 | 6.892 | 41.0x |
| Perturbed primitive, 40/60/40 cutoffs | 6 | 471.275 | 2.833 | 2.868 | 166.3x |

Changing Fortran's OpenMP schedule matters. At 192 atoms, the static-scheduling sweep measured 688.274 ms at eight threads; dynamic scheduling measured 280.013 ms. At 48 atoms the corresponding values were 190.894 and 75.964 ms. The primary ratios use the faster dynamic configuration. The static one-thread baseline was 2139.587 ms for 192 atoms; the primary comparison above emphasizes the parallel Fortran result.

The GPU path builds compact image-neighbor candidates and uses scaled f32 algebra and many independently owned interaction tiles. The pinned Fortran source traverses basis-index and lattice-image loops and uses f64 arithmetic. These structural differences are part of the measured advantage. No claim is made that another periodic Fortran algorithm or implementation would have the same timing.

## Memory accounting

The following are medians of each process's peak values from the primary paired comparison. All units are MiB (2^20 bytes). macOS /usr/bin/time -l reports maximum RSS and peak memory footprint separately. Declared GPU model buffer bytes come from GpuPeriodicD3::allocated_bytes and exclude shared pipelines and transient readback allocations.

| Case | Fortran 8T peak footprint | GPU peak footprint | Fortran peak RSS | GPU peak RSS | GPU model buffers |
|---|---:|---:|---:|---:|---:|
| Rutile6 | 3.86 | 179.45 | 6.94 | 26.33 | 1.54 |
| Perturbed6 | 3.89 | 179.55 | 6.97 | 26.39 | 1.54 |
| Sheared6 | 3.85 | 179.57 | 6.94 | 26.45 | 1.54 |
| Rutile12 | 3.85 | 181.25 | 6.94 | 26.58 | 3.08 |
| Perturbed48 | 3.80 | 190.42 | 6.89 | 26.45 | 12.37 |
| Perturbed192 | 4.94 | 228.30 | 8.02 | 26.43 | 50.30 |
| Long6 | 3.94 | 179.54 | 7.02 | 26.43 | 1.54 |

These counters measure different things. The 26.43 MiB GPU-process RSS for 192 atoms does not describe its entire memory cost; the same process's peak footprint was 228.30 MiB. GPU model-buffer bytes must not be added to process footprint or treated as a separate disjoint RAM allocation. The measurements include process initialization and transient peaks. They do not establish the incremental footprint of D3 inside an already-running g-xTB application.

The initialization-only probes help localize the overhead. A context-only process, before any periodic model, had a median peak footprint of about 11.41 MiB. Initializing the six-atom periodic model and completing its uploads already reached about 175.53 MiB, despite declared model buffers of only 1.54 MiB. At 192 atoms, initialization-only footprint was 222.05 MiB. This demonstrates a large cost outside the declared D3 buffers; allocation-level attribution among Metal, pipeline construction, command submission and driver bookkeeping was not performed in this pass.

Within the 192-atom model buffers, the fixed-capacity image-neighbor records reserve exactly 48 MiB: 192 atoms x 64 lanes x 128 records/lane x 32 bytes/record. This is about 95.4% of the 50.30 MiB model budget. Compact neighbor storage is an evident memory-optimization candidate. The much larger initial footprint jump deserves a separate allocator/driver investigation. No memory optimization was included in these measurements.

## Startup, variability and interpretation

Fresh-context plus periodic-model initialization medians were approximately 20.6-22.0 ms in the default-schedule comparison. Fortran model initialization was approximately 0.27-0.35 ms. These observations include normal OS/driver caches and exclude executable launch and parsing, so they are not guaranteed first-ever cold-start times. Some initial sweep processes incurred much larger setup delays. Reusing the context and model is important to the resident performance figures.

The machine was active, and no CPU core affinity was imposed. The static sweep's 1-minute load average changed from 4.50 to 12.25; the default-schedule comparison ran with load averages about 8.79 to 9.29. The 192-atom default-schedule GPU round medians ranged from 6.767 to 23.958 ms, including one slow round. Its host-result range was 6.836 to 22.077 ms. Fortran/8 ranged from 277.157 to 280.712 ms. All samples were retained. The 41.0x result is a median observation under these conditions, with no latency guarantee or isolated-machine confidence interval.

The shorter GPU cases show significant scheduling variation: rutile12 resident round medians span 1.174-3.993 ms. Fortran/8 static was slightly faster than dynamic for that case (27.769 versus 31.496 ms in separate sweeps); the table consistently uses the paired default-schedule dataset rather than selecting each backend's fastest observation.

## Reproduction and provenance

Drivers: crates/dftd3/examples/d3_periodic_benchmark.rs and fortran_benchmark.f90. The example's modes are resident, latency, host, init and context. The Fortran driver accepts evaluate or init. Every timed call computes full energy/gradient/virial outputs. The reference model is rebuilt only during initialization; evaluation-local scratch is included in timed calls as implemented by each public API.

Build commands are stored in build-commands.json; compiler output is in build-*.txt. The CMake flags file confirms -O3 -fopenmp for the linked Fortran library. The comparison scripts are benchmarks/d3_gpu_fortran_performance.py and benchmarks/d3_default_schedule_comparison.py. Existing result files are protected against overwrite. The first script accepts --output for a fresh static-sweep archive. The default-schedule script intentionally targets this delivery's stored source/binary identity and rejects an existing output.

Fortran timing executable SHA256: 7933cc8c8d6d36d6e62cef068bd4773afd2970bd9e34f8fb00e6c28a41e7dfcf.
GPU timing executable SHA256: 9383130d1230e1608236ccfb63a3d867f4a272bf218927398748d08ceb41c240.

The static sweep contains 196 measured processes; the default-schedule paired sweep contains 84. Every completed timing run passed its componentwise-array-derived numerical gates. Source, library, input, reference and executable hashes remained unchanged throughout both campaigns and the final recheck. The files contain raw output arrays, all timed samples, setup observations, peak RSS/footprint, and CPU instruction/cycle counters when supplied by macOS. CPU counters do not include GPU instructions or cycles.

A preliminary 192-atom calibration found about 1.96 s per one-thread Fortran evaluation. A four-iteration batch exceeded the 20-second process budget. The final protocol reduced its repeated-call count to one, kept the same budget, and verified that no prior benchmark process remained before continuing. Timed-out data are excluded. All final calls used identical per-case evaluation counts across compared backends. Production code remained unchanged; benchmark additions are uncommitted.

Documentation consulted: GNU libgomp OMP_SCHEDULE and omp_get_wtime; wgpu 30.0.1 Device::poll; Apple Darwin getrusage documentation and Metal memory-accounting guidance. The maintained Darwin source specifies ru_maxrss in bytes; the older archived Apple manual uses an obsolete unit description. The table uses the actual macOS byte counters divided by 2^20.

# D3 WGSL → Metal compilation benchmark — 2026-09-09

This benchmark isolates D3 shader/pipeline construction from recurring periodic D3 execution on Apple M4 Max / Metal. Production source is unchanged; the probe lives under `target/d3-shader-compile-probe` and is intentionally not part of the crate.

## Controlled ten-process campaign

The probe creates a Metal adapter/device, constructs the five molecular D3 compute pipelines, constructs a periodic TiO2-192 model (which lazily creates seven periodic pipelines), constructs a second model on the same context to expose the in-process pipeline cache, then measures the first evaluation and a resident repeated-evaluation batch.

The first process observed a cold shader/pipeline cache miss:

- device creation: 9.638 ms
- five molecular pipelines: 120.017 ms
- seven periodic pipelines, isolated as first-minus-cached model construction: 98.086 ms
- total molecular + periodic pipeline construction attributable to the cold miss: 218.104 ms
- resident TiO2-192 evaluation: 6.589 ms

The following nine fresh processes hit the Metal/system cache. Their medians were:

- five molecular pipelines: 1.877 ms
- seven periodic pipelines: 3.175 ms
- total cached pipeline construction: 5.052 ms
- resident TiO2-192 evaluation: 6.587 ms

Thus the controlled cold pipeline cost was equivalent to about 33.1 complete resident TiO2-192 evaluations, while recurring D3 throughput was unchanged within the run-to-run noise of this campaign.

A separate rebuilt-host-binary experiment kept the WGSL unchanged and observed another cache miss: 216.595 ms for molecular pipelines and 378.195 ms for periodic pipelines. The immediate rerun of that same rebuilt binary dropped to 1.887 ms and 2.022 ms respectively. This establishes that cold misses can be several hundred milliseconds; it does not by itself prove the exact Metal cache key.

## WGSL frontend cost

An independent Naga 30 frontend probe measured:

- molecular WGSL parse: 0.641 ms
- molecular validation: 0.090 ms
- combined molecular+periodic WGSL parse: 1.216 ms
- combined validation: 0.171 ms

The WGSL parse/validation cost is therefore tiny relative to a cold Metal pipeline miss. The expensive path is downstream MSL/library/pipeline-state compilation.

## wgpu 30 Metal behavior

The installed wgpu-hal 30.0.1 Metal backend translates Naga IR to MSL, calls Metal `newLibraryWithSource`, and creates the compute pipeline state. Metal advertises binary-archive capability on this hardware, but the current wgpu-hal Metal `PipelineCache` implementation is a no-op. wgpu 30 does expose unsafe shader passthrough for MSL and MetalLib, making an offline precompiled-MetalLib A/B technically possible.

## Interpretation

WGSL→Metal compilation can dominate first-use latency, but it does not materially affect steady resident D3 kernel speed. Persistent D3 contexts already eliminate the cost within a process. For distribution where first launch matters, the next experiment should compare the current WGSL path with an offline MetalLib/binary-archive path while keeping the shader mathematics and dispatch graph identical.


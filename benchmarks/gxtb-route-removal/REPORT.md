# g-xTB: remove performance routes and avoidable work

Date: 2026-12-06. Branch: `gxtb-work-reduction-20261206`.
Original reference: `a129cf4e06e6ef814cc41a739dbc6264c50d0123`.
Previous optimization: `a5f3804b450d769e7105a63c709e33708cc1dc52`.
Accepted production executable SHA-256: `c2423b6a5cf3f37a6c5bb1bcd4f48cdcdcf978c75170854c90542013de1911d9`.

## Result and acceptance status

The six revised production paths use one algorithm each. The size, density and occupation-ratio performance switches added by the earlier optimization are removed. Numerical acceptance thresholds are unchanged.

The final maintained suite has **1,555 passed tests, five existing baseline failures and 56 ignored tests**. All 1,588 original test names remain with their original status. The accepted source adds 21 passing tests and seven ignored benchmarks over the original baseline. There are no new failures.

The final whole-calculation panel covers seven fixtures on each backend and three revisions: **588 calculation checks pass**, with zero reported energy, gradient and stress differences, unchanged iteration counts and convergence. Historical panels and the final panel together retain 1,470 checks.

The largest final paired whole-calculation reductions versus the original are **28.73% CPU / 19.35% GPU** for the 802-orbital polyene, **10.23% CPU / 10.75% GPU** for LiH128, and **1.24% CPU / 7.80% GPU** for dense caffeine. The direct GPU exchange comparison improves at all five tested sizes, including the previously slower 66-orbital case.

These are measured results on the specified hardware and fixtures. Small controls still have negative point estimates. The CPU water estimate is −0.28%, with an interval spanning zero. Several GPU whole-calculation intervals are wide. Those observations remain in the data; this report does not certify that every workload runs faster.

[measurements.json](measurements.json) contains timing pairs, hashes, numerical errors, component records, actual work counters, complete test events and rejected-trial evidence. No timing samples were discarded.

## Why cases became slower, and what changed

| Cause or observation | Evidence | Accepted change |
|---|---|---|
| CPU panels were too narrow. | Dense N528 made 84 BLAS calls across 17 panels. The fine panels reduced arithmetic while adding call overhead. | Coalesce equal support spans at a 64-AO outer grain, with 16-AO inner bounds. The case uses three panels and 14 calls, an 83.33% call reduction. |
| CPU support preparation missed the first solve's cache lifetime. | The first caffeine solve constructed 21 descriptors; later solves constructed one. Gradient finalization also constructed an unused descriptor. | Start the run lifetime after the first exchange owner is installed; reuse exact support within the fixed-overlap run. Rebuild on a new run or changed partition. Remove the unused gradient descriptor. |
| Small CPU source loops lost compiler hoisting. | The outlined generic traversal reloaded dimensions, strides and basis pointers inside loops. The source stages slowed while product time changed little. | Inline the small pair traversal and flatten panel/component views. Remove 12 ndarray view constructions per component and four-product sequence. |
| GPU support handling added metadata work and synchronization. | The scalar-list trials remained slower at N66. Naga 30.0.1 lowers a workgroup-uniform load to a barrier/load/barrier sequence. | Store exact ascending maximal runs and put the loop counts in a uniform table. Every lane advances its own cursor; barrier control no longer needs shared support metadata. Prepare and upload support once per geometry. |
| GPU tail and shared-value handling did unused work. | Partial tiles wrote all 16 depths. Scalar shared arrays used four load expressions for each four-output dot step. | Write only the physical tail depth and load adjacent values as pairs. A dot step uses two vector load expressions, with the same payload. Keep the fixed depth of 16. |
| Extra exchange dispatches handled compatible work separately. | Original restricted graphs used 11 passes at small sizes and 10 at larger sizes. | Fuse scalar response with onsite response, and fuse finalization with the last spin channel's complete-Fock write. Restricted graphs now use eight passes; unrestricted graphs use 17. |
| A first certificate fusion gave some workgroups twice the work and twice the accumulators. | Small and virtual-side controls became slower in development. | Give each producer workgroup one SC or compact-FC tile and one accumulator matrix. Use the same balanced four-stage schedule for all shapes. |
| Early GPU ATM rewrites left lanes idle or changed rounding boundaries. | Dense mask/list trials slowed by 10–70%. Radial reuse and scalar-term staging failed the unchanged numerical gates. | One 64-lane workgroup per center computes ordered triangle factors cooperatively. Lane 0 keeps the original final expression and accumulation order. |
| Some large GPU timing spikes had no extra commands or transfers. | In an earlier panel, dense caffeine warm SCF time varied from about 1,223 to 438 ms while command/transfer counts stayed the same. | Retain the observations without assigning an unsupported cause. Compare immutable binaries in interleaved order and isolate exchange in a shared GPU context. |

Wider exchange tiles were explicitly rejected. Depth 64 reduced barriers but lost 37.47% on dense N528; depth 32 lost 3.00% at N66. Returning to depth 16 alone still lost 4.77% at N66. The accepted paired-value layout then gave +2.65% at N66 and +11.65% at N528. The trial records are preserved. Occupancy and compiler scheduling are possible explanations for the wider-tile losses; no hardware-counter measurement established those mechanisms.

The first finalizer fusion also changed some complete-Fock values by one ULP. The raw Fock is not bitwise symmetric. The accepted kernel writes each original raw entry, reloads its own canonical raw value, and evaluates the original completion expression. One upper-triangle invocation owns each mirrored complete pair. The unrestricted alpha completion stays after beta's last use of shared scratch. Restricted and unrestricted bitwise tests pass, including repeated poisoned scratch. This memory-rounding boundary is part of the accepted implementation.

## The six algorithms and their work

| Path | Production algorithm | Work removed and remaining cost |
|---|---|---|
| CPU exchange overlap products | Cached exact support panels, coalesced at a 64-AO outer grain; BLAS products. | Removes repeated preparation and many small calls. Panel bounds may include internal zeros. Dense N528 uses 465,134,720 MAC terms versus 515,332,224 for full dense products: 9.74% fewer. |
| GPU resident exchange products | One 16-depth exact-run kernel for right, transpose-right and source products, with paired shared values. | Skips absent support and physical tail padding; removes metadata synchronization and three small-graph/two large-graph passes through compatible fusions. Dense N528 keeps the same matrix-product FMA count as the original; its gain comes from execution layout and fewer passes. |
| CPU subspace metric | Cached exact nonzero row runs for every supported matrix/subspace shape. | With Z = nnz(S), the combined F/S action changes from 4N²M to 2M(N² + Z). The 2NM² Rayleigh work remains. Dense S has no arithmetic saving. |
| GPU initial terminal certificate | Balanced producer, projection and reduction, with four stages for every shape. | SC stays complete; FC uses m = min(occupied, virtual) columns. Initial stages fall from five to four. Work is 2N³ + 2N²m + 6Nov. Full-H recertification after correction keeps its required role. |
| CPU ATM | Ordered atom/image neighbors plus reuse of the outer edge's radial/screen/switch terms. | Traversal is O(A²L + sum zᵢ²). Screened-edge evaluations change from 3Tₐ to 2Tₐ + P, where Tₐ is the accepted triplet count and P is participating outer image pairs. Dense traversal can remain cubic. |
| GPU ATM | Stable neighbors and a cooperative 64-lane workgroup per center, with ordered accumulation. | Candidate bodies change from A·choose(A−1,2) to sum choose(zᵢ,2), plus A(A−1) pair probes. Each retained candidate keeps its original radial/distance arithmetic. Dense candidate count is unchanged; the dense gain comes from better GPU use. |

The CPU panel trade is deliberate and measured. At N528, nine initial 64-AO grains merge into three panels: outer/inner spans 0..128/0..400, 128..448/0..528 and 448..528/128..528. Actual panels can exceed 64 AO. The accepted panels perform 8.47% more MAC terms than the rejected fine-panel version (428,798,720), while removing 70 BLAS calls.

For GPU exchange, the four dense products evaluate 16N·ceil(N/2)² scalar FMAs. Even N gives 4N³; odd N includes the unused second component of each active output pair. For the original small path, three products use padded P = 16·ceil(N/16) and the transpose product uses physical depth, giving 3P³ + N³. The following counts exclude epilogues and other kernels.

| AO dimension | Original four-product FMAs | Accepted FMAs | Fewer FMAs |
|---:|---:|---:|---:|
| 5 | 12,413 | 720 | 94.20% |
| 6 | 12,504 | 864 | 93.09% |
| 35 | 374,651 | 181,440 | 51.57% |
| 66 | 1,823,496 | 1,149,984 | 36.94% |

Shared-store expressions for a complete 16×16 depth tile change from 512 scalar stores to 256 vec2 stores. Both write 512 floats. A physical tail of depth t writes 32t floats instead of 512. Two vec2 shared loads replace four scalar load expressions per dot step; both carry 16 bytes. Global matrix reads and the four FMAs per active output pair/depth are unchanged by vector pairing. These are source-level work counts, not native instruction or memory-bandwidth measurements.

For m supported depth tiles, the accepted exchange loop has 2m−1 explicit barriers when m>0, and none for empty support. The larger-depth experiments are excluded from this claim. Every consumed shared value has one writer before its barrier. Native pipeline construction therefore disables redundant requested workgroup initialization for these entries; browser initialization stays enabled.

GPU ATM adds 384·A·ceil(A/64) source-level integer scan additions, 13 explicit barriers plus a workgroup-uniform load per candidate block, one storage barrier per center, and two barriers per term tile. These fixed costs matter at tiny sizes.

## Conditions retained and exact scope

The removed routes are performance selectors inside the six revised owners. Exact support, bounds, matrix orientation, physical spin, cutoffs, damping, periodic images, cache validity and device capacity remain part of the algorithms. The smaller occupied/virtual axis controls matrix extents and algebraic orientation within the single certificate schedule.

Existing SCF numerical acceptance, correction and full-solver recovery are preserved. Removing those checks would change the numerical contract. CPU subspace eligibility and resident terminal eligibility are byte-identical to the original baseline. The subspace option stays disabled in the whole-calculation panel; the isolated test measures that path directly.

Original generic selectors outside these six owners remain: SparseAoMatrix's N≥512/density≤20% policy; square-matmul selectors used by spin-overlap trace, standalone direct KFOCK and generic matrix helpers; and the separate dynamic-D4 graph's existing atom-count limit. The new resident four-product graph bypasses the old matrix-size selector. This commit does not claim a repository-wide removal of all conditional control flow.

The retired certificate variants and dense ATM reference are test-only. Temporary rounding probes and runtime experiment hooks have been removed. The native catalog validates 244 direct entries, four precompiled additions and 67 optional wgxtb entries.

## Component measurements

The following isolated measurements target the six algorithms. Their source stayed unchanged after each accepted component test. The final whole-calculation panel uses the final production executable listed above.

| Path and case | Reference time (ms) | Accepted time (ms) | Time reduction |
|---|---:|---:|---:|
| CPU exchange, N512 | 4.039569 | 1.250014 | 69.06% |
| CPU exchange, N1024 | 12.875986 | 6.326014 | 50.87% |
| CPU subspace, N256/M96 band | 1.175041 | 0.904333 | 23.04% |
| CPU subspace, N512/M192 band | 9.380416 | 6.989750 | 25.49% |
| CPU ATM, 96 separated atoms | 0.063867 | 0.010308 | 83.86% |
| CPU ATM, 384 separated atoms | 1.009158 | 0.111233 | 88.98% |
| GPU exchange support, N1024/block64 | 7.891000 | 2.572542 | 67.40% |
| GPU exchange support, N1024/block256 | 7.920672 | 3.759589 | 52.53% |
| GPU certificate, N128/occupied32 | 0.138633 | 0.119076 | 15.71% paired |
| GPU certificate, N256/occupied160 | 0.286977 | 0.267516 | 8.65% paired |
| GPU certificate, N1024/occupied256 | 12.384112 | 7.935474 | 36.25% paired |
| GPU ATM, 192 dense atoms | 7.306386 | 4.940396 | 32.38% |
| GPU ATM, 384 separated atoms | 10.119589 | 0.077958 | 99.23% |

CPU overlap compares prepared panels with the old scalar CSR loop and includes one descriptor construction per evaluation. CSR can perform fewer arithmetic terms; the measured benefit includes BLAS execution and preparation. CPU ATM compares traversals that share the current radial implementation. GPU support-pruning controls compare full and sparse support within the unified kernel. These reference definitions differ from a complete original-revision calculation.

Negative controls are retained: CPU subspace dense N128/M4 changes from 52.380 to 52.518 µs (−0.26%); dense N256/M96 changes from 1.186125 to 1.181000 ms (+0.43%). CPU ATM dense24 changes from 121.275 to 121.433 µs (−0.13%), and dense192 from 69.071375 to 69.081750 ms (−0.015%). CPU ATM three atoms increases by 0.009 µs. GPU ATM two/three atoms increase by 0.562/0.094 µs. Isolated point estimates of this size do not establish a repeatable performance change.

### Direct original-versus-current GPU exchange graph

This comparison uses the same GPU context and buffers. The original graph is reconstructed from original kernels. Raw Fock, scalar response, energy and complete Fock are checked after every timed call. Product stages are checked independently. Each path has four warmup batches, then 12 alternating pairs of 64 cycles. Restricted spin is timed; separate unrestricted bitwise gates cover its response and scratch lifetimes.

| AO | Passes: original → accepted | Original median (ms) | Accepted median (ms) | Paired reduction | Interval (%) |
|---:|---:|---:|---:|---:|---:|
| 5 | 11 → 8 | 0.048523 | 0.039132 | 18.93% | [18.10, 20.22] |
| 6 | 11 → 8 | 0.051235 | 0.040999 | 19.80% | [16.46, 21.17] |
| 35 | 11 → 8 | 0.085588 | 0.072928 | 15.81% | [13.76, 16.24] |
| 66 | 11 → 8 | 0.124917 | 0.122630 | 2.65% | [0.64, 7.80] |
| 528 | 10 → 8 | 1.950654 | 1.662409 | 11.65% | [8.72, 22.67] |

The time columns are independent medians. The reduction column is the median of within-pair reductions, so dividing the two time columns can give a different result. Each interval uses the third through tenth ordered paired reductions. All five direct-graph intervals are above zero in this accepted run.

## Whole-calculation measurements

Hardware: Apple M4 Max, 16 CPU cores, 128 GiB RAM, macOS 27.2.1, native WebGPU/Metal. Rust nightly 1.100.0 (f7575a9da, 2026-09-24), Cargo 98a09e7e7, and the existing local wgpu/Naga 30.0.1 patches. TB and BLAS thread limits are one for comparison.

Each executable stays alive. Each request resets the electronic solve while retaining geometry and reusable resources. The panel has two warmups and 12 measured rounds. Original, previous and accepted revisions run sequentially in all six orders, twice each. No benchmark calculations run simultaneously.

Positive reductions mean less time. The primary statistic is the median of 100·(1 − accepted/reference) within each round. The intervals are the third through tenth ordered paired reductions: nominal 96.1426% coverage for independent representative pairs. Temporal drift limits that assumption; there is no multiple-case adjustment.

### CPU whole calculations

| Case (AO) | Original median (ms) | Accepted median (ms) | Paired reduction vs original | Interval (%) | Paired reduction vs previous |
|---|---:|---:|---:|---:|---:|
| LiH (5) | 0.490521 | 0.500730 | +1.93% | [-3.35, 22.68] | +3.86% |
| Water (6) | 0.349500 | 0.351749 | -0.28% | [-4.36, 5.21] | +1.38% |
| Benzyl radical (35) | 7.377687 | 7.338396 | +0.10% | [-1.11, 1.12] | +0.76% |
| Caffeine (66) | 18.741042 | 18.620604 | +0.56% | [-0.24, 2.37] | +1.44% |
| Dense caffeine8 (528) | 738.844250 | 730.312645 | +1.24% | [0.74, 1.65] | +0.91% |
| LiH128 (640) | 720.380166 | 645.755166 | +10.23% | [9.86, 10.93] | +8.90% |
| Polyene C160H162 (802) | 1716.794105 | 1223.959333 | +28.73% | [28.33, 29.03] | +29.09% |

Intervals versus the previous revision are also retained in measurements.json.

### GPU whole calculations

| Case (AO) | Original median (ms) | Accepted median (ms) | Paired reduction vs original | Interval (%) | Paired reduction vs previous |
|---|---:|---:|---:|---:|---:|
| LiH (5) | 8.747229 | 8.502396 | +2.79% | [0.88, 3.80] | +1.50% |
| Water (6) | 9.031041 | 8.692188 | +2.31% | [-2.03, 5.51] | +2.68% |
| Benzyl radical (35) | 27.784521 | 27.482229 | +1.53% | [-0.43, 2.33] | +0.85% |
| Caffeine (66) | 47.310730 | 47.038916 | +0.12% | [-2.46, 1.32] | +0.19% |
| Dense caffeine8 (528) | 445.945167 | 413.357875 | +7.80% | [-15.09, 13.70] | +0.89% |
| LiH128 (640) | 299.292479 | 262.184646 | +10.75% | [-4.91, 22.27] | +3.34% |
| Polyene C160H162 (802) | 546.543541 | 454.917396 | +19.35% | [3.37, 33.01] | +4.06% |

Intervals versus the previous revision are also retained in measurements.json.


The final CPU water estimate is a 0.792 µs paired increase, with six faster and six slower pairs. It supplies no resolved sign. The largest CPU cases improve in all 12 pairs against the original. Final GPU point estimates are positive for all seven fixtures; the dense-caffeine and LiH128 intervals still span zero. The GPU polyene estimate has an interval above zero in this panel.

Earlier unfavorable panels remain in the JSON. A previous GPU caffeine comparison and a benzyl comparison had intervals entirely below zero and motivated the direct exchange diagnosis. Unchanged executables also showed timing drift across panels. Process-presence records are diagnostic hints and do not measure GPU occupancy. No timing spike was discarded or assigned to an unmeasured background cause.

## Actual GPU work and memory

| Warm GPU calculation | Dispatches: original → accepted | Reduction | Submissions / hard waits | Upload / readback bytes |
|---|---:|---:|---:|---:|
| LiH | 740 → 689 | 6.89% | 3 / 3 | 372 / 1,108 |
| Dense caffeine8 | 27,017 → 26,967 | 0.19% | 4 / 4 | 1,141,504 / 57,048 |

Submission, wait and transfer counts are unchanged. Final warm requests have zero buffer allocations and zero pipeline compilations. The older telemetry lacks the compilation field, so its missing value supplies no count.

| First request | Allocation count: original → accepted | Cumulative allocated bytes: original → accepted | Increase |
|---|---:|---:|---:|
| LiH | 144 → 144 | 18,864 → 35,224 | 16,360 bytes |
| Dense caffeine8 | 205 → 205 | 50,166,952 → 50,331,288 | 164,336 bytes |

Exact-run storage uses 4(4T + R) bytes, where T = ceil(N/16) and R is the number of stored run words after adjacent-list reuse. Fully dense support uses R=1, or 16T+4 bytes. A fixed 16 KiB uniform count table covers the existing N²-in-u32 index domain through N=65,535. Row and column directories remain independent. Packed scalar/onsite metadata has a 12-byte header and replaces three production buffers with one. Geometry preparation owns the support bundle, so SCF cycles construct and upload neither table.

Exchange shared storage is 2,176 bytes per workgroup, 128 bytes above the prior scalar layout. The padding is never consumed. The complete-Fock fusion has no new scratch allocation. It evaluates N(N+1)/2 canonical entries, reads that many raw entries, and writes all N² complete values. Raw Fock still has its original independent values.

GPU ATM adds 4A² bytes of neighbor capacity and 1,280 bytes of shared storage per workgroup. At 192 atoms, the neighbor suffix is 144 KiB. Allocated neighbor capacity remains quadratic even when traversal is sparse. The existing 8A-byte energy prefix remains. CPU neighbor vectors initially reserve about 64A bytes on this 64-bit build; periodic images can require further growth.

The uniform table and neighbor capacity are real memory costs. The measured cold allocation counter is cumulative bytes allocated during the first request; it is not peak resident memory. The final warm requests allocate no buffers and compile no pipelines.

## Numerical and build verification

All whole-calculation comparisons require convergence, identical iteration counts, finite values and correct shapes. Energy tolerance is 1e−10 Ha. CPU gradient/stress tolerance is 1e−10; GPU tolerance is 1e−8. All 588 final checks report zero errors. No tolerance or acceptance gate was relaxed.

Coverage includes dense/sparse/empty and nonsymmetric support; exact run order and packed-count capacity; repeated poisoned scratch; physical tails through N529; an explicitly selected N513 integral producer; both certificate orientations; direct/indirect execution and alias lifetimes; and unrestricted spin. CPU ATM energy, gradient and stress pass bitwise finite/PBC damping and cutoff gates. GPU ATM passes bitwise real-element caffeine at 24/192 atoms, boundary counts 31/32/33/65, cutoffs and the 1,056-atom case. The certificate's largest recorded f64-oracle error is 2.44285e−11.

The five preserved suite failures are:

- scf::driver::resident_gpu::pbc_resident_tests::physical_stress_tests::periodic_resident_d4_cutoff
- scf::driver::resident_gpu::pbc_resident_tests::physical_stress_tests::periodic_resident_lithium_stress
- scf::driver::resident_gpu::pbc_resident_tests::physical_stress_tests::resident_scalar_diagnostics
- scf::f32_native::webgpu::gxtb_periodic::tests::periodic_preparation_dense_planes
- xtb::gxtb::root_search::recovery_tests::explicit_spin_candidates_preserve

These existing assertions mean the complete suite is not green. Every original baseline status is preserved. Detailed terminal events, including failures and ignored tests, are in the JSON.

The accepted seven-owner test build took **37.34 s** and the production benchmark build **21.98 s**. Each build used an independent 90-second timeout. Repository manifests and dependency lockfiles are unchanged. The existing saved resolved lock/configuration was used because the local vendor snapshot is incomplete; actual wgpu/Naga is 30.0.1. The missing uploaded nightly archive was not used.

## Reproduction and evidence

The committed [gxtb-paired-live-compare.py](../gxtb-paired-live-compare.py) accepts immutable executable paths with --revision label:absolute-executable. Each --case is cpu|gpu:absolute-xyz:charge:spin:energy|gradient. Use a new output path, --rounds 12 --warmups 2, and the same fixture hashes. Diagnostic telemetry runs separately. The JSON records all executable, input, changed-source and evidence hashes, build metadata and timing orders.

The accepted test executable is caeee04d54e1970a7ca581e3e62e1962ad8b57d27317c18c2959967fa218a299. The accepted direct exchange measurements use e6b1716240d7ba32e0536f4c97e76cbd1a7f42731090c0704afe9484e559a7bc; only test-only diagnostic cleanup followed that measurement, and the final production source is unchanged.

Full raw logs, source trials and immutable binaries remain in target/route-removal-evidence. The committed JSON preserves timing samples and checks without copying large result vectors or binaries. The earlier optimization report remains historical and is superseded by this report for these six paths.

Primary API references used during implementation: [wgpu 30.0.1 pipeline compilation options](https://docs.rs/wgpu/30.0.1/wgpu/struct.PipelineCompilationOptions.html) and the [WGSL specification](https://www.w3.org/TR/WGSL/). The correctness of skipped initialization is established by the source write-before-read audit and tests; the timings establish its effect only as part of the complete accepted kernel.

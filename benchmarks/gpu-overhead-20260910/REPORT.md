# GPU/CPU overhead ablations — verified results

Canonical baseline commit: `667d70bc62657a324822aba6bee08b7d4ffc5008`. The baseline already satisfies the canonical-output accuracy gates.

## Implemented changes

GPU compensated products use a 16×16 output tile with 64 threads and four outputs per thread. Per-output accumulation order and rounding boundaries are preserved. The one-shot old-shader comparator was retired after the ablation; a permanent f64 oracle covers all four production kernels.

The native CPU symmetric matrix-vector kernel combines row dot products and symmetric updates in one traversal, using four independent f64 accumulation lanes and checked fixed-size chunks. Tail, offset, zero-coefficient and unused-triangle behavior are tested.

Later terminal corrections reuse the immediately preceding full projected Fock. The quality check stores its metric defect in dead Jacobi-vector scratch, preserving both the projected Fock and the previous secant tangent. The first correction still computes its full projection. Two unchanged matrix products are omitted from each later correction.

Production cleanup subsequently retired the unconsumed `resident_subspace.rs` implementation, the standalone resident predictor and terminal publish shaders, the obsolete metric reference shader, the superseded `gpu-terminal` benchmark campaign, and canonical `history/`. The production `ResidentDispatch` helper remains in its dedicated module. Geometry-predictor reuse of DIIS history is absent from the final production graph.

## Full implementation acceptance before dead-path cleanup

The complete overhead implementation was first frozen as `target/gpu-native-memory-overhead-final`, SHA-256 `f37228c568993fff7818d218ec9f162ad1b540c02ca993ef6cb9b881daf80c56`. On that frozen implementation, all 40 independent physical observations and 24 exact energy-only trajectory-prefix audits passed. The full canonical residual limit remained `2e-5`, the large-system CPU energy gate remained `5e-5 Eh`, and SCF thresholds, Jacobi sweep budgets, and terminal correction caps were unchanged.

The corresponding full ablation matrix was:

| Backend | AOs | Lifecycle | Baseline ms | Candidate ms | Change |
|---|---:|---|---:|---:|---:|
| GPU | 792 | runtime-fresh | 1963.561 | 1936.934 | -1.36% |
| GPU | 792 | device-restart | 203.535 | 192.708 | -5.32% |
| GPU | 792 | geometry-update | 634.418 | 600.141 | -5.40% |
| GPU | 1024 | runtime-fresh | 4686.620 | 4045.210 | -13.69% |
| GPU | 1024 | device-restart | 420.810 | 318.350 | -24.35% |
| GPU | 1024 | geometry-update | 1217.012 | 1151.111 | -5.41% |
| CPU | 792 | runtime-fresh | 4213.687 | 3693.573 | -12.34% |
| CPU | 792 | device-restart | 792.584 | 706.356 | -10.88% |
| CPU | 792 | geometry-update | 1365.071 | 1290.965 | -5.43% |
| CPU | 1024 | runtime-fresh | 11561.087 | 10302.561 | -10.89% |
| CPU | 1024 | device-restart | 1771.419 | 1612.909 | -8.95% |
| CPU | 1024 | geometry-update | 2551.862 | 2401.505 | -5.89% |

## Final clean-tree freeze

After dead-path cleanup and documentation reconciliation, the source tree was frozen again with the immutable benchmark harness. Build-time source hashing reported `source_unchanged=true`.

Final binary: `target/gpu-native-memory-overhead-freeze-clean`, SHA-256 `44fc353c5f5b45edc1e05d4abb7373f18ffd5164217d8f5cb31268eef7e56d9a`.

Final source archive: `target/gpu-native-memory-overhead-freeze-clean.zip`, SHA-256 `bdefa37768b5ce25f9f616695f4a636091011023d25d90c1ccc654e9141e4b2c`.

The standard production checks are warning-free for both `webgpu` and `webgpu,gxtb-audit`. The final maintained gate lists 1,285 tests and passes 1,281 with four existing ignored audits. Its serialized resource-sensitive partition completes in 50.997 s under the 55 s gate; the slowest test completes in 7.657 s under the 8 s hard limit. The complementary CPU partition passes 1,116/1,116 in 7.758 s. An immediately preceding run hit the time gate when one resource-sensitive test took 8.342 s; isolated repetition took 7.589 s and the complete unchanged rerun passed without any threshold adjustment.

The final clean binary was then compared again against the immutable canonical baseline with serialized reversed A/B process order. For each variant, the AB and BA executions reproduce the same energy/cycle signature. Warm measurements show no buffer allocation, pipeline compilation, or device request churn. The maximum baseline/candidate energy difference over the matrix is `1.600681571289897e-6 Eh`, well inside the unchanged `5e-5 Eh` large-system gate.

| Backend | AOs | Lifecycle | Baseline ms | Clean freeze ms | Change |
|---|---:|---|---:|---:|---:|
| GPU | 792 | runtime-fresh | 1715.294 | 1630.471 | -4.95% |
| GPU | 792 | device-restart | 188.787 | 176.286 | -6.62% |
| GPU | 792 | geometry-update | 577.485 | 489.678 | -15.21% |
| GPU | 1024 | runtime-fresh | 3929.325 | 3665.921 | -6.70% |
| GPU | 1024 | device-restart | 280.554 | 257.810 | -8.11% |
| GPU | 1024 | geometry-update | 918.156 | 806.783 | -12.13% |
| CPU | 792 | runtime-fresh | 3911.949 | 3495.434 | -10.65% |
| CPU | 792 | device-restart | 738.293 | 679.082 | -8.02% |
| CPU | 792 | geometry-update | 1314.357 | 1260.466 | -4.10% |
| CPU | 1024 | runtime-fresh | 11759.373 | 10391.815 | -11.63% |
| CPU | 1024 | device-restart | 1818.264 | 1703.723 | -6.30% |
| CPU | 1024 | geometry-update | 2531.460 | 2378.847 | -6.03% |

All 12 final clean-tree timing rows are improvements. Baseline/candidate cycle sequences can differ when the optimized path changes convergence scheduling; each variant remains deterministic under reversed process order and satisfies the unchanged energy acceptance gate.

Evidence summaries are `overhead-freeze-gpu-summary.json` (SHA-256 `412ebe8381b892c4056e0a21ea324f07a51743938cb66cbd6938d4fd55d3e6cc`) and `overhead-freeze-cpu-summary.json` (SHA-256 `b2ea93f17afd6240d2b97d1e29dd15e5fa5241910b651a818a76c6f4e00cb7e7`). These summaries, both maintained-gate records, the clean-freeze build record, and all final raw reversed A/B records are packed into `overhead-evidence.json.gz`, SHA-256 `47bb5ec224ca9b8e06bf892adcfc1b3fe19fd307393aeb7b5bffbce54a18ffb5`. The earlier 40 physical observations and 24 exact-prefix audits retain provenance to the `overhead-final` binary above; the final clean-tree matrix supplies the post-cleanup binary/fixture/energy/performance provenance.

RSS is retained as evidence and is not uniformly reduced. The bounded 12-to-16-sweep Jacobi recovery remains an explicit correctness path. Resident execution continues to prohibit silent CPU fallback. Further optimization opportunities include Jacobi scheduling and physical-Fock rebuilds; these measurements establish the tested implementation and hardware cases only.

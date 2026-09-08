# Native resident g-xTB performance closure — 2026-09-08

## Accepted result

The finite, restricted, integer-occupation native WebGPU path meets the requested
792-AO target: it is faster than the current single-thread CPU reference and its
whole-process peak RSS is below 2x CPU in both CPU→GPU and GPU→CPU process orders.
Prepared fresh SCF, geometry replacement, frozen-state restart, evolving device restart
and fresh-session calculation setup all pass. Performance acceptance stops at 792 AOs;
1024 AO is outside this cycle.

Final release-LTO binary:
`target/release-lto/gxtb-gpu-lifecycle-bench-native-final-v2`
SHA256 `f93b4161c1799a14bbe57c12388422115fb3afa21254772b9249d21620723b52`.

Verified 857-file source archive:
`target/gxtb-native-final-20260908-v2-source.zip`
SHA256 `2c8e193beafbdc578dca295b4e68382a5af33b96b6d83923594c685383d54394`.
The release build finished in 74.697 s under a 90 s hard cap; all source hashes were
identical before and after compilation and every archive member was rehashed.

The previous `9c875999...` package is superseded. The correction after that pin restores
complete virtual orbitals in the public CPU Range-I terminal state. The current CPU
benchmark therefore includes the canonical terminal state required by the public
calculation API, matching the state-completeness contract already enforced on GPU.

## 792-AO acceptance

Warm timings are medians after the first observation. RSS is whole-process peak memory.
Ranges below are the two reversed process orders.

| Lifecycle | CPU warm ms | GPU warm ms | GPU/CPU time | GPU/CPU RSS |
|---|---:|---:|---:|---:|
| prepared fresh | 4324.523–4361.817 | 2494.084–2497.005 | 0.572–0.577 | 0.900–0.907 |
| geometry update | 1295.874–1376.686 | 550.565–559.856 | 0.407–0.425 | 0.655–0.658 |
| frozen-state restart | 820.094–831.989 | 254.773–256.263 | 0.306–0.312 | 0.901–0.911 |
| evolving device restart | 747.780–792.177 | 358.930–359.260 | 0.454–0.480 | 0.905–0.911 |
| fresh session including preparation | 4469.480–4470.209 | 2725.449–2726.356 | 0.610–0.610 | 0.805–0.840 |

All ten lifecycle/order records pass independent physical, energy, speed and memory
gates. Prepared-fresh GPU execution is about 42% faster than CPU; geometry updates are
about 58–59% faster and frozen-state restart about 69% faster. Peak GPU RSS is below
CPU in every 792-AO lifecycle measurement.

## Numerical closure

The exact final binary passes every 792-AO same-density full-state gate without a
tolerance change:

| Quantity | Error |
|---|---:|
| total energy vs same-density CPU reconstruction | 8.171e-6 Eh |
| maximum Fock element | 3.424e-7 Eh |
| maximum shell potential | 5.104e-8 Eh |
| maximum atom potential | 2.816e-8 Eh |
| full metric orthogonality | 3.675e-6 |
| density projector | 1.141e-7 |
| full generalized residual | 1.450e-5 |
| mixed-Fock full residual | 1.217e-5 |
| electron count | 2.629e-6 electrons |

All 792 coefficient columns participate in the residual and metric checks. Runtime
CPU/GPU total-energy error is `2.5928081e-5 Eh`, below the unchanged `5e-5 Eh` 792-AO
gate. The final resident solve takes 20 cycles versus 17 for CPU; exact f32/f64 cycle
parity is not used as a physical-accuracy criterion.

A late regression review found that CPU Range-I SCF returned the accepted density and
energy but left unrequested virtual MO columns incomplete in the public state. That
broke downstream water and UO2Cl2 sTDA consumers. The fix rebuilds the accepted-density
Fock once at convergence and materializes the complete canonical spectrum; it does not
change the SCF recurrence, accepted density, convergence thresholds or energy model.
A public-state regression now checks every MO column for finite S-normalization and
checks `C f C^T` against the accepted density. The full `stda --all-features` suite then
passes 123 tests with 3 explicit ignored audits and no failures.

## Size characterization

The same final binary and CPU policy are used at every size. The 528-AO row uses the
longer seven-observation reversed pair because an earlier five-observation pair exposed
order-sensitive timing noise; that shorter record is retained as evidence.

| AOs | CPU warm ms | GPU warm ms | GPU/CPU time | GPU/CPU RSS | Result |
|---:|---:|---:|---:|---:|---|
| 66 | 8.459–8.543 | 90.435–90.855 | 10.635–10.691 | 2.483–2.726 | fixed overhead |
| 264 | 205.963–206.991 | 479.818–482.938 | 2.318–2.345 | 1.178–1.211 | memory only |
| 330 | 355.852–361.829 | 642.063–653.170 | 1.804–1.805 | 1.006–1.017 | memory only |
| 396 | 633.379–887.386 | 936.674–937.274 | 1.056–1.480 | 0.702–0.730 | CPU faster |
| 528 | 1255.540–1343.857 | 1144.476–1151.419 | 0.857–0.912 | 0.958–0.958 | pass |
| 792 | 4324.523–4361.817 | 2494.084–2497.005 | 0.572–0.577 | 0.900–0.907 | pass |

The measured execution crossover is between 396 and 528 AOs for these replicated
caffeine fixtures. The 2x process-memory bound is met from 264 AOs upward. 66 AOs is
intentionally reported as a fixed WebGPU/device/process-overhead regime, not a GPU win.

## Geometry reuse

Compatible algebra workspaces survive geometry invalidation. On the final 792-AO
geometry sequence, post-warmup replacements use 212–213 GPU buffer allocations and
about 184.7–189.8 MB of GPU allocations per update. The historical pre-reuse boundary
was 298 allocations, so the retained reuse work removes roughly 29% of those allocation
events. Updates still perform 3–4 readbacks in this benchmark and are not allocation-
free; this limitation is explicit rather than hidden by the speed result.

## Performance changes retained

- Four-cycle scalar checkpoints stop native command scheduling after device convergence
  instead of encoding the entire 250-cycle budget. Density/Fock/eigensystem matrices
  remain resident and the numerical iteration budget is unchanged.
- DIIS Gram products use cooperative 256-lane compensated reductions and compute each
  symmetric Gram pair once instead of serial single-lane scans and mirrored duplicates.
- Block-Jacobi local work is size-dependent: 8 local sweeps through 32 AOs, 2 through
  96 AOs and 1 above 96. Unchanged global residual/spectrum/metric gates decide success.
- Eigenvector normalization uses compensated norm accumulation and reciprocal-square-
  root refinement at the reproduced near-unit f32 boundary.
- `density_compensated_main` computes `P = C diag(f) C^T` with occupied-only tiles,
  one symmetric owner and compensated products/sums.
- Population, potential-energy and repulsion reductions retain compensated low parts
  through the cancellation boundaries exposed by 792-AO reference tests.

## Bounded regression policy

Multi-minute default regression was treated as a defect rather than accepted as normal.
The maintained gate is `benchmarks/gxtb-fast-regression.py`:

- build hard cap: 30 s;
- resource-sensitive/WebGPU partition: serialized, 55 s hard cap and 8 s/test critical limit;
- complementary CPU partition: parallel, 30 s hard cap.

The final run covers all 1,271 listed library tests: 152 pass and 5 are ignored in the
serialized partition in 50.610 s; 1,114 pass in the complementary partition in 7.794 s.
No maintained serialized test exceeds the 8 s limit. All-target/all-feature compilation
for `tb`, `stda` and `tb-cli` passes, and all five maintained tb doctests pass. Both
benchmark-runner fault-injection suites pass (4 + 11 tests).

Acceptance-scale tests were reduced at their actual invariants rather than by weakening
tolerances: the default cubic block-Jacobi oracle stops at 528 AOs while 792 remains a
release full-state gate; periodic D4 and anisotropy finite differences use minimal
non-vacuous periodic cells; duplicate/benchmark-scale caffeine fixtures were removed;
CeCl3 Mulliken parity is now a direct same-density contraction; and the exhaustive
periodic NaCl relaxed-gradient finite-difference audit remains opt-in `slow-tests`.
Timeouts are failures to localize, not a reason to raise the maintained caps.

## Rejected and historical experiments

Identity-rotation elision and broader workgroup-memory zero-initialization exemptions
passed numerical probes but did not provide convincing timing wins and were reverted.
An over-short local-Jacobi policy produced a nonfinite small-matrix failure and was
rejected. Timestamp/stage probes that yielded unusable Metal timestamps were reverted.
Host-fenced stage, charge and contribution tracing used for localization was removed
from production. Raw experiment records remain local ignored evidence under
`benchmarks/`; the maintained scripts, plan and this report are source controlled.

# CPU g-xTB numerical optimization implementation report

## Decision

All three requested methods were implemented and measured sequentially. All three were discarded under the requirement to retain no repeatable speed regression and introduce no size-conditioned route or fallback.

The original baseline remained the best accepted version throughout. The retained production runtime reduction is **0% for each method**. Production numerical code was restored byte for byte. Zero new test functions remain. Benchmark tools, measured results, and rejected candidate snapshots remain available.

| Method | Useful measured result in a rejected candidate | Acceptance failure | Final state |
|---|---|---|---|
| Symmetric weighted Gram density products | About 2.7–2.9% lower kernel time at 768 AOs | Large regressions at 64 and 256 AOs; a tuned signed-density diagnostic still regressed 12.5% at 64 AOs | Discarded |
| Occupation-selected eigenvectors | 3.1–4.3% lower complete thermal SCF time at 330 AOs in the best uniform revision | Water thermal SCF regressed 4.2–4.5% | Discarded |
| Fused TB3 charge-potential contractions | 45.5–79.9% lower kernel time for 64–2048 shells in the factored variant | Factored variant regressed complete water calculations; original-order variants retained small-kernel regressions | Discarded |

Negative runtime changes in the tables below mean faster execution. Candidate gains are experimental results; none is a shipped gain.

## Measurement conditions

The host was an Apple M4 Max running macOS 27.2.1 on aarch64. Builds used nightly-2026-09-25-aarch64-apple-darwin, the release profile with optimization level 3 and fat LTO, and the native Accelerate backend. TB_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, and VECLIB_MAXIMUM_THREADS were set to 1.

The reference source was commit 3a76f1a10643e8d9bb951aa2e1692b1c2e665d2e. Builds used the isolated checkout at /Users/boyu/code/ctb-cpu-numerics-build-20261206. The original vendor configuration lacked several locked registry versions, so this checkout used one fixed offline lockfile and a fixed absolute path-patch configuration for all comparisons. The experiment did not change the main repository lockfile. Later external commits and their lockfile changes were preserved.

Baseline and candidate binaries were copied to separate immutable stage folders. Comparisons used A–B–B–A process order. Kernel warm-up was excluded. Complete SCF comparisons excluded each process's first repetition. Warm SCF runs reused geometry setup while resetting the electronic state for every repetition. Kernel runs called the actual production methods. The TB3 shape panel used hydrogen-grid g-xTB basis inputs and included output reset and the method's existing scratch allocation.

The normal SCF panel used water, caffeine, a dense five-caffeine cluster, and benzyl radical. Thermal calculations used kT = 0.001 and 0.005 Hartree. The gradient panel used water, caffeine, and benzyl radical.

The long water check used process-level medians to avoid treating thousands of repetitions within one process as independent experimental units. No confidence intervals or cross-platform speed claims are asserted.

Every build was given a 90-second hard timeout. The first cold baseline attempt reached this limit and was stopped; a subsequent attempt completed. The final restored build completed in **38.91 seconds**.

## 1. Symmetric weighted Gram density products

### Implementation and work model

The candidate formed the density and energy-weighted density through the existing weighted Gram primitive, then mirrored the computed triangle. Signed weights were separated into positive and negative Gram contributions.

For n basis functions and r active orbitals,

\[
P=C\,\operatorname{diag}(f)\,C^{T}.
\]

The leading dense-product work is approximately

\[
F_{\mathrm{full}}\simeq 2n^{2}r.
\]

Computing one triangle requires approximately

\[
F_{\mathrm{triangle}}\simeq n(n+1)r,
\qquad
1-\frac{F_{\mathrm{triangle}}}{F_{\mathrm{full}}}
=\frac{n-1}{2n}.
\]

This approaches a 50% arithmetic reduction. For signed W, the total positive and negative column count remains r. Packing, scaling, native-call overhead, zeroing, and mirroring still cost time.

### Production-kernel results

Source receipt: target/gxtb-cpu-numerics-20261206/stage1-density.json.

| Kernel | AOs | Baseline | Candidate | Runtime change |
|---|---:|---:|---:|---:|
| P | 64 | 2.505208 µs | 4.453042 µs | +77.75% |
| P | 256 | 80.157013 µs | 113.057847 µs | +41.05% |
| P | 768 | 1.442392 ms | 1.403102 ms | −2.72% |
| Signed W | 64 | 2.564307 µs | 5.048307 µs | +96.87% |
| Signed W | 256 | 80.033229 µs | 143.189931 µs | +78.91% |
| Signed W | 768 | 1.411435 ms | 1.370818 ms | −2.88% |

The first mirror implementation made strided writes. A blocked slice-copy diagnostic reduced its measured mirror cost from 68.615 to 10.567 µs at n = 256, and from 669.099 to 97.780 µs at n = 768.

Even after that tuning, the best small signed-W diagnostic measured **4.957542 → 5.576771 µs**, a **12.49% regression** at n = 64. This is a separate diagnostic with its own baseline; it must not be mixed with the production-kernel timings above. Its maximum elementwise difference was \(1.4211\times10^{-14}\).

The measurements support a backend-overhead explanation: small native accumulation calls, packing and scaling, and mirroring consumed more time than the saved multiplication work. They do not identify the precise implementation cost inside Accelerate.

**Decision:** discard. Both modified electronic-state files were restored to their original hashes. No matrix-size threshold or alternate runtime route was retained.

## 2. Occupation-selected eigenvectors

### Implementation and work model

The candidate connected the physical Fermi occupation calculation to the eigenvector-selection callback. It retained the full eigenvalue spectrum and raw occupation tails. The first version could perform DSTERF and then DSTEDC, which duplicated eigenvalue work for the common selected-column counts.

The uniform revision removed this duplicate pass. It performed one full tridiagonal DSTEDC solve, then selected the required AO back-transforms. It still needed a full terminal canonical solve because the existing result contract exposes a complete canonical orbital frame.

For m selected columns,

\[
T_{\mathrm{backtransform,full}}=\Theta(n^{3}),
\qquad
T_{\mathrm{backtransform,selected}}=\Theta(n^{2}m).
\]

The dense reduction and full tridiagonal work remain. Traces selected 43 of 66 columns for the first caffeine iteration and 209–213 of 330 for the cluster. This removes roughly 35–37% of column-dependent back-transform work. It does not remove that fraction of the whole eigensolve.

For I SCF iterations, the needed break-even condition is

\[
I\left(T_{\mathrm{full}}-T_{\mathrm{selected}}\right)
>
T_{\mathrm{terminal}}+T_{\mathrm{selection\ overhead}}.
\]

### Best uniform candidate: complete thermal SCF

Source receipt: target/gxtb-cpu-numerics-20261206/stage2-once-thermal.json.

| Case | kT / Hartree | Baseline | Candidate | Runtime change |
|---|---:|---:|---:|---:|
| Water, 6 AOs | 0.001 | 87.583 µs | 91.250 µs | +4.19% |
| Water, 6 AOs | 0.005 | 98.417 µs | 102.8335 µs | +4.49% |
| Caffeine, 66 AOs | 0.001 | 7.004479 ms | 6.956438 ms | −0.69% |
| Caffeine, 66 AOs | 0.005 | 7.038396 ms | 7.066729 ms | +0.40% |
| Dense caffeine cluster, 330 AOs | 0.001 | 278.145833 ms | 266.216105 ms | −4.29% |
| Dense caffeine cluster, 330 AOs | 0.005 | 280.841292 ms | 272.249125 ms | −3.06% |

Water had 400 retained repetitions per version; the other cases had 20. Reported energies matched exactly and SCF iteration counts were unchanged. Benzyl radical used the unchanged unrestricted policy and served as a control; its sub-percent changes are not credited as optimization gains.

The first-version traces recorded 14 → 15 solver calls for caffeine and 16 → 17 for the cluster. The uniform revision retained the structural terminal solve. In the first-version caffeine trace, eigensolver plus occupation time increased from 4.263 to 4.868 ms. These buckets must be combined because the occupation calculation moved into the solver callback.

The extra terminal operation is established by the implementation and traces. The water timings show that the saved transforms did not amortize the total added cost in the best uniform revision.

**Decision:** discard. All 11 affected source and test files were restored and hash-checked. The temporary new test was removed.

## 3. Fused TB3 cubic charge potential

### Exact mathematical model

For shell charges q, shell derivatives \(\Gamma\), and the generally nonsymmetric coefficient matrix \(\tau\),

\[
E_3=\frac13\sum_{ij}\Gamma_i\tau_{ij}q_i^2q_j,
\]

\[
v_i=\frac23\Gamma_iq_i(\tau q)_i+
\frac13\left[\tau^T(\Gamma q^2)\right]_i.
\]

The factored candidate formed \(w_i=\Gamma_iq_i^2\), traversed each coefficient row once, and accumulated both contractions.

Leading arithmetic changed from approximately \(6m^2\) to \(4m^2+O(m)\) operations: about one-third less work. Logical coefficient-matrix reads changed from \(2m^2\) to \(m^2\). One scratch vector replaced the old scratch vector, so the allocation count did not increase.

This halves logical coefficient reads. It does not halve all memory traffic: the fused transpose accumulator performs read-modify-write operations.

### Factored indexed variant: kernel gains

Source receipt: target/gxtb-cpu-numerics-20261206/stage3-indexed-kernel.json.

| Shells | Baseline | Factored candidate | Runtime reduction |
|---|---:|---:|---:|
| 64 | 2.415400 µs | 1.316433 µs | 45.50% |
| 512 | 334.053750 µs | 125.219558 µs | 62.52% |
| 2048 | 11.428026 ms | 2.298811 ms | 79.88% |

A matched four-shell harness also measured 26.094 → 23.429 ns. Thus a slower four-shell TB3 kernel did not explain the whole-water regression.

### Complete-water regression

Source receipt: target/gxtb-cpu-numerics-20261206/stage3-water-confirm.json.

This check used four ABBA rounds, eight processes per version, and 1,000 retained repetitions per process.

| Operation | Baseline process-median aggregate | Candidate | Runtime change |
|---|---:|---:|---:|
| Water energy | 89.750 µs | 91.646 µs | +2.11% |
| Water gradient | 271.229 µs | 274.6875 µs | +1.28% |

All four ABBA blocks had the slower sign for each operation. The slowdown was treated as real.

An instrumented check found the same nine SCF iterations, ten Fock calls, and ten solver calls in both builds. SCC and solver medians were unchanged at the printed timer resolution. The positive shift appeared in energy.dense_fock. The timers printed in one-microsecond increments; nested buckets cannot be added as independent costs.

The dense-Fock source has value-dependent exact-equality, exact-zero, and symmetry predicates. Changing \(\tau\Gamma q q\) into \(\tau(\Gamma q^2)\) changes floating-point rounding and can alter a numerical trajectory. The specific predicate responsible for the measured shift was not instrumented, so this remains a supported explanation rather than a proven single cause.

### Original-product-order variants

The next candidate retained one coefficient traversal while evaluating each transpose contribution as

\[
((\tau_{ij}\Gamma_i)q_i)q_i.
\]

It retained the original multiplication and summation order. It still halved logical coefficient reads, but it gave up the one-third arithmetic reduction.

In a three-round ABBA water check with 6,000 retained repetitions per version, energy changed from 88.000 to 87.719 µs and gradient time from 272.19825 to 271.458 µs. These sub-percent differences are treated as effectively flat. Reported energies, gradients, and kernel output checksums matched exactly.

The larger ordered kernels still improved by 40.62%, 58.99%, and 78.74% at 64, 512, and 2048 shells. However, eight-shell performance remained worse.

| Uniform ordered variant | Eight-shell baseline | Candidate | Runtime change |
|---|---:|---:|---:|
| Indexed row view | 47.538 ns | 49.389 ns | +3.89% |
| Owned flat coefficient slice | 47.645 ns | 51.269 ns | +7.61% |
| Inlined slice helper, indexed loop | 48.832 ns | 52.293 ns | +7.09% |
| Inlined slice helper, zipped loop | 49.278 ns | 64.473 ns | +30.84% |

The flat-slice and helper attempts added no scratch allocation or size-based alternate route. They tested whether row-view setup, alias checks, and indexed-loop checks explained the remaining overhead. They did not remove the measured regression.

A compiler review found nonlocal LTO code-generation differences in dense-Fock between the original and fused builds. The ordered and factored candidates retained the same observed dense-Fock instruction and call-site structure. The water regression disappeared with ordered products, which supports the numerical-trajectory explanation over those particular inlining differences. This does not exclude every instruction-layout effect.

**Decision:** discard every TB3 candidate. A size threshold would violate the requested design. The production charge file and its temporary existing-test extension were restored byte for byte.

## Reproducibility, correctness, and final state

The original and refreshed baseline had identical executable __TEXT,__text bytes: 4,799,204 bytes, SHA-256 86da7cd9b93b060141b2fa7c013b172cfef4c1377ad829e35a1deb5b6edfb1b7. Their whole-file hashes differed outside this section. This control resolved an initial concern about dependency drift; the observed wider dependency edits predated the experiment.

The last restored build succeeded in 38.91 seconds. Its memory benchmark hash matches the refreshed baseline, and its kernel benchmark hash matches the original-algorithm small-shape harness. The normal benchmark outputs therefore no longer contain a rejected candidate.

Validation included successful candidate builds, production-kernel measurements, complete SCF convergence and energy checks, gradient comparisons for TB3, source review, and byte-for-byte restoration checks. Stage 2 energies and iteration counts matched. The factored TB3 gradient panel had a maximum reported difference of \(8.5140\times10^{-15}\), with identical reported energies. No formal unit-test suite was run for acceptance after the performance candidates were rejected. No new test functions or temporary test extensions remain.

Final restoration checks verified both stage-1 files, all 11 stage-2 files, both stage-3 files, and unchanged pre-existing BLAS modifications. Scoped numerical source diffs were empty. The current external commit and committed lockfile were left intact.

Only benchmark/report changes remain from this work:

- The optional gxtb-cpu-kernels-bench binary and its Cargo registration.
- The memory-phases-bench thermal parameter.
- The ABBA comparison script.
- This report and the machine-readable summary.

No production numerical route, selector callback change, new fallback, or size-conditioned dispatch was retained.

## Artifact map

Repository: /Users/boyu/code/ctb.rs

Report: bench_data/gxtb-cpu-numerics-20261206.md

Machine-readable summary: bench_data/gxtb-cpu-numerics-20261206.json

Raw receipts and immutable binaries: target/gxtb-cpu-numerics-20261206/

Key evidence includes stage1-density.json, gram-profile-sliced.json, stage2-once-thermal.json, stage3-indexed-kernel.json, stage3-water-confirm.json, stage3-ordered-water.json, stage3-ordered-kernel.json, the ordered slice/helper/zip kernel receipts, water-tb3-attribution/summary.json, build-fingerprint.json, build-restored.json, stage3-restoration-verification.json, and final-restoration-check.json.

Stage-2 original and rejected source snapshots are also retained in /Users/boyu/code/ctb-cpu-numerics-stage2-backup-20261206. Rejected TB3 source snapshots are in the corresponding stage folders.

To repeat a saved comparison, run the Python comparison script with immutable stage folders. For example:

~~~text
python3 /Users/boyu/code/ctb.rs/scripts/compare_gxtb_cpu_numerics.py \
  /Users/boyu/code/ctb.rs/target/gxtb-cpu-numerics-20261206/baseline \
  /Users/boyu/code/ctb.rs/target/gxtb-cpu-numerics-20261206/tb3_indexed \
  /Users/boyu/code/ctb.rs/target/gxtb-cpu-numerics-20261206/repeated-tb3.json \
  --suite tb3 --rounds 3
~~~

These are CPU g-xTB results. They establish the measured tradeoffs for this build and host. They provide no GPU performance measurement.

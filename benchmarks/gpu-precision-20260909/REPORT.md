# GPU-native, precision-reconditioned spectral SCF

## Result and scope

The implementation is integrated into the main working tree. On the measured finite,
restricted, integer-occupation g-xTB fixtures, prepared fresh SCF now takes 17 cycles
at 792 AOs and 23 cycles at 1024 AOs, matching the independent CPU reference counts.
The previous GPU route took 20 and 29 cycles. Warm fresh wall time falls by 28.77%
and 31.25%, respectively. All fixed numerical gates pass. The new precision route is
active for 529 through 1024 AOs; the established numerical route remains active at
528 AOs and below. GPU-side Jacobi work suppression applies to both routes.

Two short 792-AO lifecycle measurements regress: frozen host-state restart by 4.62%
and geometry replacement by 6.70%. Restart sequences still contain varying iteration
counts. These observations limit a universal performance claim. No convergence
threshold was relaxed, no physical energy correction was introduced, and no native
f64 GPU operation or external eigensolver was added. All changes remain uncommitted.

## Reproduced cause and rejected approaches

The earlier dispatch-count diagnosis overstated what had been established. Actual
1024-AO molecular cycles require 10-11 block-Jacobi sweeps, whereas the synthetic
known-spectrum example needed six. Fenced attribution puts approximately 49% in the
spectral stage, 32% in density/base-Fock construction, 13% in DIIS and the remainder
in exchange/reductions. These diagnostic stage times include synchronization and
are excluded from accepted performance measurements.

Reusing the previous orbital frame without correcting its overlap metric is fast
and inaccurate. The rejected 1024-AO trial gives -10197.061939597712 Eh against
-10197.062264197086 Eh CPU, a discrepancy of about 324.6 microhartree. Its electron
count is 1143.999585262825 instead of 1144 and its maximum full metric error is
9.965866e-6. Same-density energy reconstruction differs by only about 6.99
microhartree. This localizes a substantial failure to loss of metric orthogonality
in the reused frame; it also demonstrates why compensated scalar reduction alone
cannot repair an inaccurate density representation.

A metric-corrected trial substantially improves this behavior. Adding compensated
Rayleigh projection further reduces fresh-cycle counts to the CPU counts. The
intermediate main candidate exposed an avoidable restart cost: cycle one discarded
the accepted frame. The final implementation preserves that frame only for an
explicit restart within the same geometry-owned graph. Rejected and intermediate
source/binary records remain in this directory and in the isolated workspace.

## Algorithm

Let B be the previous complete repaired orbital frame and F the current mixed Fock
matrix. A fresh calculation starts with B = X, the prepared orthogonalizer. Subsequent
large-system cycles form the Rayleigh matrix

\[
T = B^T F B,
\]

using tiled compensated f32 products. The product F B is stored as two f32 components
per entry; its low component participates in the second contraction. The existing
residual-controlled block-Jacobi method diagonalizes T. The physical coefficients
are reconstructed as C = B U.

Before density formation, compute

\[
E = C^T S C-I, \qquad C_{\mathrm{new}}=C(I-\tfrac12E).
\]

Both S C and the cancellation-sensitive subtraction of the identity use compensated
products. For symmetric E, exact arithmetic gives

\[
C_{\mathrm{new}}^TSC_{\mathrm{new}}-I
=(I-\tfrac12E)(I+E)(I-\tfrac12E)-I
=-\tfrac34E^2+\tfrac14E^3.
\]

Thus a small first-order metric defect becomes second-order. The final f32 output
has a rounding floor; this is a local refinement result, with no global convergence
claim for arbitrary defective input frames. The correction acts on the complete
metric and contains no division by individual eigenvalue gaps. Tests cover exact
threefold clusters contained within equal-occupation blocks. This does not establish
robustness at a closing occupied/virtual gap or for unsupported fractional occupations.

The corrected coefficients feed both the density and the next orbital frame. The
refinement is a first-degree specialization of inverse-factor polynomial refinement
[1]. Its residual polynomial is derived above. TwoSum and FMA product-error transforms
follow [2]. An opaque, zero-valued uniform XOR preserves required rounding boundaries
under Metal fast-math, following the project's existing compensated kernels.

This is targeted emulated precision at cancellation-sensitive contractions. It is
not a complete IEEE binary64 emulator. Final projected matrices, coefficients and
density storage remain f32. The extra scratch consists of a two-component matrix
product and a one-component metric defect, totaling 3 N^2 f32 values, or 12 MiB at
1024 AOs. Scratch capacity is reused. The compensated projection replaces two
ordinary matrix products; metric repair adds three GPU dispatches.

## GPU-native stopping and ownership

The Jacobi graph owns three tightly packed indirect dispatch records for local
rotation, tile transformation and norm work. Parent-gated initialization restores
them. Jacobi control clears the records upon convergence, nonfinite failure or
exhausted sweep budget. The remaining encoded rotation/update/norm dispatches then
launch zero workgroups. The original maximum sweep budgets remain available.

CPU command slots are still encoded. This change suppresses expensive GPU workgroup
launches for completed subproblems; it does not remove every host encoding operation.
Initialization, convergence control and sorting remain governed by the parent SCF
schedule. Tests exercise exhaustion, NaN propagation, reset, disabled parent work,
cursor accounting and WebGPU buffer-usage validation.

Explicit host or device restart permits use of the accepted repaired frame at cycle
one only while the geometry-owned composed graph survives. A geometry signature
change removes that graph and retains only compatible algebra storage. Buffer size
compatibility alone never authorizes reuse of the old initial frame. The 12-to-16
sweep retry clears both restart flags. Optional timestamp instrumentation uses the
same numerical basis selection. A standalone spectral API accepting X without S
rebuilds a cached graph that carries a physical S owner.

## Measurement protocol

Hardware is Apple M4 Max, 40 GPU cores, 16 logical CPU cores and 128 GiB unified memory;
backend Metal; macOS 27.0 build 26A5421a. Rust is 1.100.0-nightly, commit
90850177249efe0321573c569aec5d12b257f8d6, LLVM 23.1.0. Release-LTO is used. The final
build takes 63.421 s under the separate 90 s release-acceptance cap. Exact commands
and host facts are retained in main-final-v1-build.json and host.json.

Every benchmark process uses one configured CPU thread, with TB_THREADS, Rayon,
OpenMP, OpenBLAS and Accelerate thread controls set to one. Each size/lifecycle has
an independent CPU process followed by old/new GPU processes in both AB and BA
orders. There are six observations for frozen and evolving restart, three for fresh
state/session, and a warmup plus three displacements for geometry replacement.
The table pools warm observations from both GPU process orders, excluding the first
observation. All runs are serial. Sample counts are modest; confidence intervals and
cross-host statistical generalization are not claimed.

Prepared fresh timing excludes initial preparation. Fresh-session timing includes
preparation, with process-global device/pipeline caches warm after observation zero.
Geometry timing includes replacement. Frozen host-state restoration is outside the
energy timer; spectral-frame cache evolution is retained, so repeated restoration of
the same density can still give varying iteration counts. Device restart retains the
evolving accepted state. Peak RSS is whole-process maximum, reported as the maximum
of the reversed processes. API bytes measure payloads, not physical memory-bus traffic;
wait time includes device work. Diagnostic parity/fenced runs are excluded.

## Final performance

Negative time change denotes improvement. All rows pass the fixed independent CPU
energy gate. Every AB/BA energy-and-cycle sequence is identical to its reverse-order
counterpart.

| AOs | Lifecycle | Old GPU ms | New GPU ms | Change ms | Change % | CPU ms | Old/new peak RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 792 | prepared fresh | 2402.964 | 1711.663 | -691.302 | -28.77 | 3786.493 | 318.047 / 321.812 |
| 792 | frozen host restart | 249.979 | 261.534 | +11.555 | +4.62 | 724.013 | 318.062 / 321.906 |
| 792 | evolving device restart | 329.110 | 180.544 | -148.566 | -45.14 | 719.829 | 321.812 / 321.391 |
| 792 | geometry replacement | 383.804 | 409.534 | +25.730 | +6.70 | 1231.238 | 324.688 / 355.891 |
| 792 | fresh session | 2593.340 | 1905.810 | -687.530 | -26.51 | 4475.448 | 397.297 / 404.609 |
| 1024 | prepared fresh | 5514.742 | 3791.600 | -1723.142 | -31.25 | 11219.884 | 513.422 / 515.703 |
| 1024 | frozen host restart | 556.867 | 288.593 | -268.274 | -48.18 | 1757.476 | 514.094 / 515.859 |
| 1024 | evolving device restart | 404.636 | 384.587 | -20.049 | -4.95 | 1759.800 | 512.172 / 515.766 |
| 1024 | geometry replacement | 1030.544 | 779.453 | -251.091 | -24.36 | 2622.895 | 533.734 / 543.562 |
| 1024 | fresh session | 5915.695 | 4092.597 | -1823.098 | -30.82 | 12141.874 | 635.609 / 619.703 |

Prepared fresh GPU speedups over this CPU reference are 2.21x at 792 and 2.96x at
1024. The improvement is not uniformly memory-reducing. The larger geometry RSS
increase at 792 is reported explicitly. All 60 audited non-session warm GPU
observations have zero new buffers, pipeline compilations and device requests.

Fresh cycle counts are 20 -> 17 at 792 and 29 -> 23 at 1024. Frozen 792 restart counts
change from 2/2/2/2/2 to 3/3/4/4/2, explaining why its time does not improve. Frozen
1024 changes from 3/3/3/3/3 to 4/2/2/4/2. Evolving device restarts are 3/2/2/5/2 at
792 and 4/2/4/2/3 at 1024 on the final candidate. Residual short-restart variation
remains. A guaranteed two-cycle restart has not been established.

## Numerical acceptance

The physical gates remain 20 microhartree through 528 AOs and 50 microhartree at
792/1024. For prepared fresh state, the old/new independent CPU errors are
25.928/30.500 microhartree at 792 and 12.436/25.430 microhartree at 1024. The absolute
self-consistent energy bias therefore increases in these two comparisons while
remaining below the unchanged gate. Improved orthogonality and lower cycle count
must be distinguished from improved absolute total-energy agreement.

Every-column final-state checks on the exact final binary give the following fresh
values. Additional device-restart observations pass the same gates.

| Quantity | 792 AOs | 1024 AOs |
|---|---:|---:|
| maximum full S-metric error | 2.415e-7 | 2.309e-7 |
| maximum density-projector discrepancy | 1.190e-7 | 1.154e-7 |
| full generalized residual | 1.349e-5 | 1.641e-5 |
| full mixed-Fock generalized residual | 1.074e-6 | 1.040e-6 |
| electron-count absolute error | 2.424e-6 | 1.050e-7 |
| maximum Fock-element discrepancy, Eh | 4.032e-7 | 3.704e-7 |
| maximum shell-potential discrepancy, Eh | 5.064e-8 | 5.100e-8 |
| maximum atom-potential discrepancy, Eh | 2.758e-8 | 2.865e-8 |
| same-density total-energy discrepancy, microhartree | 8.465 | 7.427 |

Same-density reconstruction and independent converged CPU energies are separate
comparisons. All coefficient columns participate in full residual/metric checks;
finite outputs, electron count, Fock, potentials and density are checked independently.

## Regression and small controls

The maintained main-tree library gate passes 1271 tests with five explicit ignored
audits. Its serialized partition passes 156 tests in 46.910 s, with no test exceeding
the 8 s cap; the CPU partition passes 1115 in 7.468 s. The final incremental build
check takes 0.250 s. Five doctests, three affected sTDA consumers and the explicit
geometry-generation ownership test pass. Earlier stale registry-count/test-call
failures and their repairs remain recorded. No selected-test-zero result is counted
as verification. Final whitespace validation passes.

The independent compensated reference test covers 1,7,16,17,33,132 dimensions and
full output entries. The clustered warm test covers 24 solves and a same-size metric
change; maximum metric error is about 7.16e-8. Reset tests exercise nonfinite and
exhaustion errors as well as nested parent-stop behavior.

Additional reversed controls at 66/528 AOs preserve baseline energies and cycles.
66-AO timing is 81.038 -> 80.665 ms, a noise-level -0.46%, and remains much slower than
the 7.522 ms CPU reference. 528-AO timing is 1120.037 -> 1099.465 ms, -1.84%, with
17 cycles and 12.546 microhartree CPU error on both versions. These small controls
validate the retained old numerical route; they do not close the rejected 528-AO
precision-route experiment.

## Evidence and reproduction

The final audit passes 50 large-system processes containing 220 observations,
eight full-state observations, 60 warm residency observations and a 1398-file
source archive. All archive entries, binary and input hashes are verified; current
source mismatches are empty. Small controls add ten processes and 30 observations.

Baseline binary: target/gpu-precision-main-baseline
SHA256: 697781bcb9f971cb247e4853a8d8bd9a33e87e93109c2d6bdafdffcef27409c8
Baseline source archive: target/gpu-precision-main-baseline-source.zip
SHA256: cc97830b3df3649453a3b6fdaa10520c4785f580243cdc2862e76c8a1adcad0c

Final binary: target/gpu-precision-main-final-v1
SHA256: c58c70aff35835b9e4235f21b709459095be1ed246d651f62142c3d087fc260b
Final source archive: target/gpu-precision-main-final-v1-source.zip
SHA256: 9054f5c4478546a7aa2935b2cdd061782e77e04d12924d115806165dd45a1b99

792 fixture: bench_data/caffeine12_dense.xyz
SHA256: 3ea4cc35dc3a2c5672a95ec0b836c75a8ad9ffcba2bda6a60015de8e1bd703b7
1024 fixture: bench_data/caffeine15_h2_17_1024ao.xyz
SHA256: d91bbc07ca2d43d2637bfa992042a75469ee2e0c842e09ad9564f454eb45645d

The primary records are main-matrix1-summary.json, main-v1-full-state-summary.json,
main-fast-regression-v6.json, small-main-v1-summary.json and final-audit.json.
Raw cases use main-matrix1-{mode}-{size}-{cpu|ab-baseline|ab-candidate|ba-candidate|
ba-baseline}.json. Both stdout and stderr, exact arguments, first observations,
subsequent observations, timing and RSS are preserved. run.py distinguishes execution
validity from physical acceptance. accept.py evaluates the independent physical gate;
audit.py verifies provenance, complete observations, reverse-order identity and residency.

A new serial measurement campaign against the retained binaries can be invoked from
the repository root with a new label:

```text
python3 benchmarks/gpu-precision-20260909/accept.py reproduce-main-v1 --candidate ../gpu-precision-main-final-v1
python3 benchmarks/gpu-precision-20260909/audit.py
```

The second command audits the recorded final campaign. It checks current source
against the pinned archive and therefore fails if those sources subsequently change.
The build records preserve the exact Cargo invocation; all repository command runs
in this investigation were launched through Python. Preexisting dirty work was
preserved. Three stale charge-refactor API/test references were repaired to allow
integration, and their compilation/test evidence is retained separately.

## Limits and interpretation for publication

This establishes an implemented, f32-only GPU spectral SCF improvement on two large
molecular fixtures and their tested lifecycle variations. It does not establish all
chemical families, periodic or fractional-occupation support, metallic-gap robustness,
all dimensions in the enabled range or cross-vendor GPU performance. Thresholds were
preserved, and failures/short-lifecycle regressions are part of the result.

The mathematical ingredients have published precedents. The supported engineering
contribution is their precision placement, metric-reconditioned SCF recurrence,
nested device stopping and generation-safe lifecycle integration on this target.
Any novelty or broad generalization claim needs a dedicated literature review and
broader independent experiments. Code, rejected variants and measurements provide
a reproducible basis for such a study.

## References

[1] A. Habib, J. Finkelstein and A. M. N. Niklasson, Efficient Mixed-Precision Matrix
Factorization of the Inverse Overlap Matrix in Electronic Structure Calculations
with AI-Hardware and GPUs, arXiv:2404.19163 (2024), Eqs. 12-15. The implementation
uses the explicitly derived first-degree specialization.

[2] T. Ogita, S. M. Rump and S. Oishi, Accurate Sum and Dot Product, SIAM Journal
on Scientific Computing 26, 1955-1988 (2005), DOI:10.1137/030601818, Algorithms
3.1 and 3.5. The relevant algorithm pages and reference equations were rendered
and inspected during implementation.

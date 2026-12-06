# g-xTB: six CPU/GPU work reductions

Date: 2026-12-06. Baseline: `a129cf4e06e6ef814cc41a739dbc6264c50d0123`.
Branch: `gxtb-work-reduction-20261206`.
Worktree: `/Users/boyu/code/ctb-gxtb-reduction`.

## Result and acceptance status

All six reductions are implemented. The numerical regression gate passes relative to the baseline: the maintained suite has 1,544 passing tests, five failures already present at the baseline, and 55 ignored tests. The additional 513-AO producer integration check and the explicitly run component benchmarks pass. The finite-system comparison panel contains 1,456 successful calculations across seven structures and both backends; reported energies, gradients, and SCF iteration counts agree with their same-backend baseline results.

Performance claims are narrower. Controlled component tests show less work and lower times for the selected paths. Several full-calculation GPU controls have large timing variation and slower aggregate medians. These measurements do **not establish a blanket wall-time no-regression guarantee**. The raw slower results are retained in `measurements.json`. Concurrent Metal compilation and another GPU benchmark process were observed during the measurement session. The final paired certificate test began with neither process present, and compares alternating paths in one context.

The existing checkout at `/Users/boyu/code/ctb.rs` had unrelated changes. Implementation and the commit are confined to the isolated worktree. Shared ignored build artifacts were used for the build cache.

## Six changes and measured scope

Here, $N$ is the AO count, $m$ is the trial-space width, $o$ is the occupied count, $v=N-o$, and $A$ is the atom count.

| Owner | Newly removed work | Measured component time reduction | Production selection |
|---|---|---:|---|
| CPU exchange/KFOCK | Four successful overlap CSR constructions become one per evaluation: 75% fewer constructions | 12.1–13.5% | Existing N>=512 and at most 20% exact nonzero overlap policy |
| GPU exchange/KFOCK | Skip guaranteed-zero 16x16 overlap depth tiles in four products; 50–93.75% fewer depth-tile products on the fixtures | 18.5–75.8% | N>=512 and at most 50% active tiles |
| CPU subspace action | Skip only exact-zero overlap updates in fused FC and SC | 22.5–25.3% on the two larger fixtures | N>=128, at least 50% exact zeros, m>=16; existing opt-in policy |
| GPU terminal certificate | Compute through the occupied side when sufficiently smaller; 53.3% fewer algebraic FLOPs in the two initial products at o=N/4 | 21.3–28.2%, median paired reduction | N>=512 and 2o<=v |
| CPU ATM | Ordered atom-image neighbors remove remaining k/image probes; 97.21–99.30% fewer probes on separated-triangle fixtures | 86.3–89.4% versus the controlled traversal oracle | Existing physical cutoffs |
| GPU finite ATM energy | Neighbor masks and intersections remove 99.9776–99.9986% of candidate triples reaching distance tests on those fixtures | 83.1–98.5% | A>=64 and pair density<=35% |

These percentages describe different units of work. They cannot be added or multiplied to predict a whole-SCF speedup. No new physical truncation or convergence tolerance was introduced.

### 1. CPU exchange: prepare overlap CSR once

`GxtbPreparedOverlap` is created once for an exchange evaluation and carried through the existing source-field preparation. The same overlap descriptor serves four products. Its lifetime is one evaluation; this change does not cache it across all SCF iterations.

The baseline already had sparse arithmetic. The new saving is repeated preparation of the same sparse operand. Dense and small cases retain their previous products. Right-operand preference, lower-triangle symmetry handling, and summation order remain intact.

| N | Four-contraction baseline, ms | Prepared overlap, ms | Time reduction |
|---:|---:|---:|---:|
| 512 | 4.095930 | 3.598319 | 12.15% |
| 1024 | 12.523930 | 10.834375 | 13.49% |

Fixture: overlap band |i-j|<=2 and dense other operands. Nine alternating timing pairs were used. Other operand sparsity scans and the multiplications themselves remain.

Source: `crates/tb/src/xtb/gxtb/exchange/source_field.rs` and `exchange/kernel/dense_fock.rs`.

### 2. GPU exchange: exact sparse overlap tiles

Three specialized shader entries serve the four overlap-dependent products. Host overlap inputs provide exact nonzero tile support. Device-produced overlap uses the existing integral-tile support as a conservative bound. No device readback or extra GPU sparsity pass is needed.

Let $T=\lceil N/16\rceil$ and $B$ be the active overlap tile count. A dense contraction visits $T^3$ depth-tile products; the sparse route visits $TB$. The skipped fraction is $1-B/T^2$. Separate row and column lists handle nonsymmetric diagnostic inputs. Tile indices remain ordered. Empty and partial tiles write all required output elements.

| N | Block width | Active/all tiles | Baseline, ms | Sparse, ms | Time reduction |
|---:|---:|---:|---:|---:|---:|
| 512 | 64 | 128/1024 | 1.710083 | 0.810813 | 52.59% |
| 512 | 256 | 512/1024 | 1.731297 | 1.410708 | 18.52% |
| 1024 | 64 | 256/4096 | 11.256021 | 2.720495 | 75.83% |
| 1024 | 256 | 1024/4096 | 9.168521 | 4.268865 | 53.44% |

These are complete repeated KFOCK cycles, with seven alternating pairs and eight cycles per sample. Sparse 529-AO tests cover partial tiles, poisoned scratch, repeated outputs, and energy equality. The 513-AO producer integration test covers the integral-support route.

Source: `backend/webgpu/gxtb_kfock.rs`, `gxtb_scf.rs`, `gxtb_fused.rs`, and `gxtb_kfock_sparse_matmul.wgsl`.

### 3. CPU subspace action: omit zero metric updates

The geometry-stable packed overlap records whether the sparse specialization is eligible. Fock updates keep their full contraction and original order. Only updates with S_ik=0 are omitted. Full-dimension trial spaces defer to the existing full solver.

The algebraic operation counts for the fused action are

$$
W_{\mathrm{dense}}=4N^2m,\qquad
W_{\mathrm{sparse}}=2N^2m+2\,\operatorname{nnz}(S)m.
$$

| N | m | nnz(S) | Fewer algebraic FLOPs | Dense, ms | Sparse, ms |
|---:|---:|---:|---:|---:|---:|
| 256 | 96 | 15584 | 38.11% | 1.149458 | 0.890541 |
| 512 | 192 | 61888 | 38.20% | 9.219583 | 6.891708 |

A forced n=128,m=4 benchmark was 8.1% slower. Production therefore requires m>=16. The m=16 boundary case was 79.656 to 61.158 microseconds. The CPU subspace policy remains disabled by default; this is a reduction in the existing opt-in solver path.

Source: `crates/tb/src/scf/subspace_solver.rs`.

### 4. GPU certificate: use the smaller occupied contraction

The selected route uses the identity

$$
H_{ov}=C_o^{\mathsf T}FC_v
=\left[C_v^{\mathsf T}\left(F^{\mathsf T}C_o\right)\right]^{\mathsf T}.
$$

It forms $F^{\mathsf T}C_o$, then the smaller projection, and stores its transpose in the original layout. The explicit transpose preserves the expression for nonsymmetric diagnostic $F$.

At $o=N/4$, the first product has 66.7% fewer algebraic terms. The two initial products together have costs

$$
W_{\mathrm{old}}=2N^2v+2Nov,\qquad
W_{\mathrm{new}}=2N^2o+2Nov,
$$

a 53.3% reduction at this occupation. Subsequent full AO, metric, and quality checks remain.

| N | o | Route | Original median, ms | Selected median, ms | Median paired time reduction |
|---:|---:|---|---:|---:|---:|
| 256 | 64 | Original virtual fallback | 0.387891 | 0.339787 | 1.80% |
| 512 | 128 | Occupied | 1.733456 | 1.349547 | 21.26% |
| 1024 | 256 | Occupied | 13.537745 | 10.018620 | 28.23% |
| 512 | 192 | Original virtual fallback | 1.734820 | 1.736331 | 0.26% |

Each row uses one context and buffer set, one warm pair, nine measured pairs, alternating order, and 16 certificates per sample. The final column is the median of paired percentage reductions; it is a different statistic from the ratio of the two independently reported medians. Both routes check an independent f64 AO-row oracle; the maximum absolute oracle error was 2.443e-11.

Early mixed-shader and small-shape measurements exposed regressions. The original virtual shader is restored byte-for-byte. Separate occupied entries and one shared selection predicate now control direct and indirect encoding. Boundary tests cover the threshold. An executed N=512,o=128 test requires identical direct/indirect partial buffers and checks the independent oracle.

Source: `scf/f32_native/webgpu/eigensolver.rs`, the resident indirect schedule, and `spectral_terminal_occupied_certificate.wgsl`.

### 5–6. ATM: reuse neighbors on CPU and GPU

CPU energy and derivatives reuse ordered atom-image neighbors, displacement vectors, and squared distances. The previous i-j cutoff was already present; the new traversal removes the remaining dense k/image probes. It retains periodic images, triple multiplicity, and the original j-k displacement arithmetic.

GPU finite classical energy uses a conservative neighbor-mask prepass and ascending bit intersections. The original cutoff still makes the final physical decision. Existing GPU gradient and periodic neighbor paths, and CPU curvature, are outside the new speedup claim.

| Atoms | CPU k/image probes, old -> new | CPU time, microseconds | GPU candidate triples, old -> new | GPU time, microseconds |
|---:|---:|---:|---:|---:|
| 96 | 4592 -> 128 | 217.083 -> 29.608 | 428640 -> 96 | 632.224 -> 107.135 |
| 192 | 18400 -> 256 | 436.067 -> 59.933 | 3483840 -> 192 | 2408.792 -> 113.703 |
| 384 | 73664 -> 512 | 1255.317 -> 133.625 | 28090752 -> 384 | 9891.281 -> 152.948 |

The CPU reference is dense candidate traversal inside the new owner: both variants cache i-edge geometry. This timing includes neighbor construction and derivative evaluation, and excludes model/coefficient preparation. It is not a full old-implementation timing.

The GPU reference is the unchanged dense shader. Timing includes the mask dispatch, encoding, and amortized wait/readback. Host route selection, allocations, and pipeline setup occur outside this component interval. Full-calculation measurements include their costs.

For $q$ separated triangles with $A=3q$ and one image, CPU probes change from $(9q^2-q)/2$ to $4q$. GPU candidates reaching distance tests change from $A(A-1)(A-2)/2$ to $A$. Neither count includes graph construction.

CPU geometry/triple work retains $O(A^2L+\sum_i z_i^2)$, plus unchanged coefficient work. Here $L$ is the image count and $z_i$ is the retained atom-image neighbor count. GPU route selection and masks retain quadratic costs; the sparse energy owner costs $O(A^2+E\lceil A/32\rceil+T_{\mathrm{candidates}})$, where $E$ is the directed edge count. Both retain a quadratic floor at fixed coordination.

CPU finite/periodic parity tests require bitwise equality for energy, gradients, and stress, across both damping modes and hard/smooth cutoffs. GPU tests require bitwise dense/sparse energy parity for 96 and 129 atoms. The corrected cutoff fixture contains an active triangle: it has nonzero energy at/below 25 bohr and zero energy at the adjacent f32 value above the cutoff.

Source: `disp/d4/atm_neighbors.rs`, `disp/d4/mod.rs`, `backend/webgpu/gxtb_resident_d4.rs`, and `gxtb_resident_classical_main.wgsl`.

## Full-calculation measurements

Immutable baseline and candidate executables were compared in ABBA order, with five calculations per process and the first excluded from warm medians. Seven finite structures cover small, compact, open-shell, dense, extended, and electron-poor cases. Each backend is compared with its own baseline.

| Structure | AO count | Backend | Operation | Baseline warm median, ms | Candidate warm median, ms | Time reduction |
|---|---:|---|---|---:|---:|---:|
| C160H162 | 802 | CPU | Energy | 1701.517 | 1703.916 | -0.14% |
| C160H162 | 802 | GPU | Energy | 515.855 | 493.944 | 4.25% |
| 128 LiH units | 640 | CPU | Energy | 728.010 | 714.652 | 1.83% |
| 128 LiH units | 640 | GPU | Energy | 313.468 | 278.118 | 11.28% |
| Eight caffeine units | 528 | CPU | Energy | 778.153 | 762.977 | 1.95% |
| Eight caffeine units | 528 | GPU | Energy | 425.478 | 442.477 | -4.00% |

The dense caffeine rows use three calculations per process. These point estimates are descriptive; the GPU distributions overlap and contain outliers.

Longer BAAB controls used 33 calculations per process. Their time reductions were: water CPU/GPU +1.56%/+1.51%; caffeine -0.75%/+0.66%; benzyl radical -0.30%/+1.06%; LiH -0.07%/-5.09%. A final 17-calculation GPU follow-up gave dense caffeine -12.63% and LiH -2.31%. In that dense candidate batch, several calls took 1.17–2.47 seconds while the second candidate process returned to roughly 0.39–0.61 seconds. These slower observations are retained. Whole-calculation GPU performance neutrality remains unproven under the observed timing variation.

All 1,456 successful calculations passed convergence, finite-value, shape, energy, gradient, and iteration checks. Maximum reported energy and gradient differences were zero. The harness accepts energy error<=1e-10 Ha, CPU derivative error<=1e-10, and GPU derivative error<=1e-8; no tolerance was relaxed.

The generic periodic NaCl benchmark was rejected by the unchanged baseline because Gamma-only periodic g-xTB requires explicit fixed exchange radii. It is excluded from the finite timing panel. Dedicated periodic ATM parity tests remain part of validation.

The supplied extended structures are explicit performance geometries, without a claim of geometry optimization: C160H162 uses alternating 1.34/1.46 Angstrom C-C bonds, 30-degree zigzag bonds, and 1.09 Angstrom C-H bonds; LiH128 uses 1.596 Angstrom bonds and 6.0 Angstrom repeat spacing.

## Tests, build, and reproducibility

The final maintained schedule covers serial GPU tests, the CPU tests, and six owner crates. Result: **1,544 passed, five baseline failures, 55 ignored; zero new failures**. The same five failures occur before and after this change:

- `periodic_resident_d4_cutoff`: resident response rejects SCF/status.
- `periodic_resident_lithium_stress`: resident response rejects SCF/status.
- `resident_scalar_diagnostics`: the fused checkpoint fails its certificate.
- `periodic_preparation_dense_planes`: dense-plane upload assertion.
- `explicit_spin_candidates_preserve`: recovery outcome assertion.

The added shader entries are registered consistently: 246 direct entries, 171 direct sources, and 250 precompiled entries before optional wgxtb additions. Native WGSL parsing and validation pass. Hardware execution was checked with native WebGPU/Metal; this report does not claim execution on other GPU backends.

Host: Apple M4 Max, 16 CPU cores, 128 GiB RAM, macOS 27.2.1 arm64. Rust: 1.100.0-nightly (f7575a9da, 2026-09-24). Cargo: 1.100.0-nightly (98a09e7e7, 2026-09-21). Runtime tests use one TB/BLAS thread. Builds use release mode and eight jobs. Every build was bounded by 90 seconds; the final paired-test build took 38.68 seconds, and the final benchmark executable build took 22.79 seconds.

The existing repository uses local dependency patches and has an incomplete vendor tree. Both revisions were built with the same existing patches and separately resolved lock, using wgpu 30.0.1. Repository Cargo.lock and dependency sources were unchanged. Resolved lock SHA-256: `875f0caac196a7abea35cab14a7ba68ae64707af72384b7574757df82ae45166`. Build features: `webgpu,serde_json,runtime-diagnostics`.

The raw host evidence and immutable executables remain in `target/work-reduction-evidence/`. The committed `measurements.json` retains summaries, timing samples, component outputs, test failure details, executable/input hashes, and rejected/earlier measurement runs. `benchmarks/gxtb-work-reduction-compare.py` is the reproducible end-to-end comparison harness. Its acceptance flag concerns numerical checks; time differences are reported for separate assessment.

Example rerun through Python, from this worktree:

```python
from pathlib import Path
import os
import subprocess
import sys

root = Path.cwd()
evidence = root / "target/work-reduction-evidence"
env = dict(os.environ, TB_THREADS="1", OMP_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
subprocess.run(
    [str(evidence / "candidate-test-tb"),
     "terminal_ov_paired_work_reduction_benchmark",
     "--ignored", "--nocapture", "--test-threads", "1"],
    env=env, timeout=60, check=True,
)
subprocess.run(
    [sys.executable, str(root / "benchmarks/gxtb-work-reduction-compare.py"),
     "--baseline", str(evidence / "baseline-memory"),
     "--candidate", str(evidence / "candidate-memory"),
     "--output", str(evidence / "new-lih128-comparison.json"),
     "--repetitions", "5", "--order", "ABBA",
     "--case", f"gpu:{root}/benchmarks/gxtb-work-reduction-20261206/lih128.xyz:0:0:energy:warm"],
    timeout=180, check=True,
)
```

The output path must be new. Build both revisions with matching release features and dependency resolution before replacing the immutable benchmark executables.

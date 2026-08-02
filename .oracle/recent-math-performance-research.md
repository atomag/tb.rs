# Technical research memo

## Exact algorithmic options for accelerating ctb.rs g‑xTB at (n=396)–(792)

**Date:** 2026-08-02

## Executive decision

I did not find a 2020–2026 algorithmic breakthrough that is both exact under this project’s numerical conventions and likely to outperform a carefully implemented one-stage blocked Householder eigensolver at (n\le 792) on one Apple arm64 socket.

The recent literature has advanced two-stage tridiagonalization, bulge chasing, structured divide-and-conquer, spectral-projector construction, and communication-avoiding eigensolvers. The published gains, however, generally depend on at least one condition absent here: matrices of order (4{,}000)–(40{,}000+), distributed memory, GPUs, mixed precision, approximate low-rank compression, or a changed SCF/eigenvector evaluation order. Reference LAPACK 3.12.1 still does not provide eigenvectors in its two-stage `DSYEVR_2STAGE` or `DSYEV_2STAGE` paths, which is revealing: eigenvector recovery remains the difficult and costly part. ([HPCRL][1])

The best three implementable directions are therefore:

| Rank | Direction                                                                            | Kind                                    |                        Expected maximum practical gain | Confidence |
| ---: | ------------------------------------------------------------------------------------ | --------------------------------------- | -----------------------------------------------------: | ---------- |
|    1 | Retain eight-reflector grouping and partition independent `DLARFB` output slices     | Faster implementation of identical work |                  About 4% end-to-end, already measured | High       |
|    2 | Persistent-cohort, output-owned parallelism inside `DLATRD` panel generation         | Faster implementation of identical work | About 5–10% end-to-end if panel speed reaches 1.4–1.8× | Medium     |
|    3 | Deterministic task parallelism in the existing tridiagonal divide-and-conquer solver | Faster implementation of identical work |                                  About 2–4% end-to-end | Medium     |

The most interesting genuine mathematical reduction is an **exact virtual-space complement construction of the occupied density projector**. It turns the “more than half the eigenvectors are occupied” objection around by computing the smaller unoccupied subspace. For the reported systems it reduces the requested vector count by only (21.62%), leaves `DSYTRD` entirely untouched, introduces subtractive cancellation and a different floating-point path, and has an end-to-end ceiling of roughly 3–4%. It is therefore not ranked in the best three.

The one new research experiment I recommend is a **panel-persistent, exact-order `DLATRD` executor**. It directly attacks the measured 91% panel share of `DSYTRD`, introduces neither packing nor a shared packed panel, and can be falsified in an isolated panel benchmark before modifying the full eigensolver.

---

## 1. Evidence and exactness standard

The repository inspection confirms this production flow:

```text
crates/algebra/src/lapack/sygvd.rs
  → generalized congruence transformation
  → crates/algebra/src/lapack/dsyevd.rs
       → dsytrd.rs
          → dlatrd.rs
          → symmetric rank-2k trailing update
       → dstedc.rs / dlaed0.rs / dlaed3.rs
       → dormtr.rs → dormql.rs or dormqr.rs → dlarfb.rs
  → generalized eigenvector back-transformation
```

Inside `dlatrd.rs`, each reflector requires a sequential `DLARFG` dependency followed by `DSYMV`, several `DGEMV` operations, a dot product and vector corrections. The trailing rank-(2k) operation is already blocked; it is not the dominant part of the measured `DSYTRD`.

The KFOCK graph resides primarily in:

```text
crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs
crates/tb/src/xtb/gxtb_exchange/source_field.rs
crates/tb/src/xtb/gxtb_exchange/mfx.rs
```

Its production symmetric-density graph already reuses ((PS)^T=SP), uses exact AO/shell support, evaluates a lower triangle where applicable, and follows the g‑xTB MFX formulation. The g‑xTB model requires a generalized eigenproblem

[
FC=SC\Lambda,\qquad C^{T}SC=I,
]

and the range-separated Mulliken-approximated Fock-exchange construction is part of the method rather than an optional acceleration target.

I use two separate meanings of “exact”:

[
\begin{aligned}
E_{\mathrm{math}} &: \text{same finite-dimensional g-xTB equations in real arithmetic},\
E_{\mathrm{order}} &: \text{same reflector grouping and per-output floating-point reduction order}.
\end{aligned}
]

An algorithm can satisfy (E_{\mathrm{math}}) but fail (E_{\mathrm{order}}). The rejected 32-reflector `DORMTR` experiment did exactly that: it was mathematically equivalent, but changed the final caffeine12 energy by (10^{-12}) Ha. Under the repository’s current acceptance standard, such an algorithm is not a production-compatible replacement.

---

## 2. Measured scope and hard ceilings

The first Oracle report found, on caffeine6 with one worker:

[
f_{\mathrm{KFOCK}}=36.72%,\qquad
f_{\mathrm{eig}}=36.04%,\qquad
f_{\mathrm{other}}=27.25%.
]

KFOCK improved only (1.405\times) at an effective four workers, while the eigensolver improved (1.016\times). Within `DSYEVD`, `DSYTRD`, the tridiagonal eigensolver and `DORMTR` were effectively flat.

The follow-up caffeine12 diagnostics give the more relevant large-case split:

| Eigensolver component, (n=792)   |             Time per solve |
| -------------------------------- | -------------------------: |
| `DSYTRD` panel generation        |                (98.277) ms |
| `DSYTRD` trailing update         |                (10.179) ms |
| Tridiagonal eigensolver          | approximately (28)–(31) ms |
| Baseline `DORMTR`                |                (39.197) ms |
| Exact-grouping parallel `DORMTR` |                (22.585) ms |

Thus panel generation represents about

[
\frac{98.277}{98.277+10.179}=90.61%
]

of `DSYTRD`. Optimizing the trailing update cannot repair the reduction as a whole, and the measured packed rank-(2k) experiment confirmed that limitation.

For planning, let a component occupy fraction (f) of end-to-end time and be accelerated by (s). The resulting speedup is

[
S_{\mathrm{e2e}}=\frac{1}{1-f+f/s}.
]

Using the diagnostic component times and the (6.7333) s caffeine12 release median as an approximate normalization gives:

| Component         | Estimated wall fraction | (s=1.5) |  (s=2) | Infinite-speed ceiling |
| ----------------- | ----------------------: | ------: | -----: | ---------------------: |
| `DSYTRD` panel    |                  24.81% |  1.090× | 1.142× |                 1.330× |
| Tridiagonal solve |                   7.57% |  1.026× | 1.039× |                 1.082× |
| Baseline `DORMTR` |                   9.90% |  1.036× | 1.052× |                 1.110× |

These are engineering estimates rather than a measured decomposition because instrumented component timings and uninstrumented wall timings are being combined. They are nevertheless adequate for rejecting algorithms whose best-case ceilings are too small.

A single dense `f64` matrix occupies:

[
\begin{array}{c|c}
n & 8n^2\text{ bytes}\
\hline
396 & 1.196\ \mathrm{MiB}\
528 & 2.127\ \mathrm{MiB}\
792 & 4.786\ \mathrm{MiB}.
\end{array}
]

At these dimensions, an additional full matrix is affordable; repeated traversal, private packing and barriers are more important than capacity alone.

---

# 3. What recent research does—and does not—offer

## 3.1 Two-stage tridiagonalization and successive band reduction

A two-stage solver first reduces the dense matrix to bandwidth (b), then bulge-chases the band to tridiagonal form. The first stage uses blocked QR and updates of the form

[
A\leftarrow A-ZY^T-YZ^T,
]

turning much of the reduction into BLAS-3 work; the second-stage arithmetic is commonly expressed as (O(nb^2)). This is mathematically exact in real arithmetic. ([arXiv][2])

For eigenvectors, however, the actual workflow is:

[
\text{dense}\to\text{band}\to\text{tridiagonal}
\to Z_T
\to Z_B
\to Z_A.
]

The tridiagonal eigenvectors must first be transformed back to band form and then back to the original dense basis. Zhou et al.’s 2025 operation summary gives approximately (4n^3/3) work for dense-to-band reduction, (3n^3/2) for tridiagonal-to-band eigenvector recovery and (2n^3) for band-to-dense recovery when all vectors are required. Their paper identifies the first back-transformation as a performance bottleneck. ([HPCRL][1])

Their 2D Fusion method improves this back-transformation, but on an A100 the reported overall FP64 eigendecomposition improvement is only (1.06\times) for matrices larger than (24{,}000); acceleration is described as minimal below that range. Their other results use the SW26010-Pro or mixed precision. The smallest performance plots begin at (n=4{,}000), still five times the largest production dimension here. ([HPCRL][1])

Reference LAPACK’s current status supplies an independent implementation-level warning. In LAPACK 3.12.1, both `DSYEV_2STAGE` and `DSYEVR_2STAGE` document `JOBZ='V'` as unavailable; the band-to-tridiagonal routine likewise says that retaining Householder data for later application is unavailable. ([Netlib][3])

**Decision:** reject as a near-term ctb.rs direction. It is (E_{\mathrm{math}}), but not (E_{\mathrm{order}}); it adds a second reflector sequence and two eigenvector-recovery stages; and every demonstrated crossover is far above (n=792). A pure-Rust implementation would also have to build the entire missing eigenvector machinery, not merely port dense-to-band reduction.

Estimated extra RSS is at least one or two full matrices plus band/reflector storage, about (5)–(15) MiB at (n=792). That amount is affordable, but the additional matrix sweeps and barriers are not.

## 3.2 Communication-avoiding multi-stage methods

Solomonik, Ballard, Demmel and Hoefler’s communication-avoiding symmetric eigensolver reduces communication asymptotically through multiple band stages and analyzes the algorithm in a bulk-synchronous distributed-memory model. It is an important mathematical result, but its benefit comes from matrix replication, many processors and a hierarchy of distributed communication costs. ([ACM Digital Library][4])

At eleven shared-memory workers and (n\le792), a full matrix is under 5 MiB. The project is not operating in the bandwidth/latency scaling regime for which asymptotic inter-node communication savings amortize extra stages. Multi-stage reduction would instead create more phase boundaries and reflector applications.

**Decision:** exact but inapplicable. It moves the problem into a distributed-memory regime rather than reducing this workload.

## 3.3 Structured divide-and-conquer

The 2020 PSDC method observes that the divide-and-conquer eigenvector update contains a Cauchy-like matrix and accelerates its multiplication using rank structure. Later PBSDC work extends structured methods to banded symmetric problems. These are significant advances for distributed matrices, but the acceleration relies on numerically low-rank off-diagonal blocks and approximate structured multiplication. ([arXiv][5])

That violates (E_{\mathrm{order}}) and, depending on truncation, strict (E_{\mathrm{math}}). It also introduces rank detection, tolerances and distributed data movement. Its constants are aimed at large ScaLAPACK problems, not a (792\times792) tridiagonal eigenproblem.

Sobczyk’s 2024–2025 deterministic complexity analysis establishes nearly (O(n^2)) arithmetic for a tridiagonal divide-and-conquer solver accelerated by a Fast Multipole Method, and nearly matrix-multiplication-time bounds for the dense Hermitian problem. This is an important theoretical result, but it relies on fast matrix multiplication/FMM machinery, polylogarithmic accuracy factors and a very different implementation model. No released implementation establishes a crossover near (n=792). ([arXiv][6])

**Decision:** reject structured compression and asymptotically fast variants. Retain only ordinary, uncompressed Cuppen divide-and-conquer and expose its existing exact parallelism.

## 3.4 MRRR

Reference `DSTEMR` can compute an index interval (IL{:}IU), returning only (M=IU-IL+1) vectors, and represents the current authoritative route for selected tridiagonal eigenvectors. ([Netlib][7])

I found no 2020–2026 shared-memory MRRR result that simultaneously offers deterministic current-order behavior, a production implementation, and a plausible (n<800) crossover. The best-known accuracy improvements use mixed precision; recent high-performance developments predominantly target GPUs or distributed systems.

For the present full-spectrum path, switching from divide-and-conquer to MRRR does not automatically help. MRRR’s principal operation-count advantage is for a genuinely small requested subset. The complement-space construction discussed below creates such a subset, but only (43.94%) of the spectrum rather than a small extreme cluster.

## 3.5 Avoiding eigenvectors through density purification

Rubensson, Jarlebring and Lorentzon’s 2026 SP8 recursion treats the zero-temperature density matrix as the spectral projector

[
D=f_\mu(X_0),\qquad
X_0=\frac{\lambda_{\max}I-H}{\lambda_{\max}-\lambda_{\min}},
]

and recursively sharpens a matrix polynomial toward the step function. Their degree-eight component polynomial can be evaluated with three matrices in memory and three dense matrix multiplications per recursion. In their double-precision aspirin example, accelerated SP8 reaches its stopping point after approximately 15 matrix multiplications. ([arXiv][8])

For (n=792), one dense GEMM represents approximately

[
2n^3 = 9.936\times10^8\ \text{flops}.
]

Fifteen such products are about (14.9) GFLOP, versus leading counts near (0.66) GFLOP for one-stage tridiagonalization and roughly (1.0) GFLOP for applying all Householder vectors. GEMM is much more efficient than BLAS-2, so the flop comparison alone does not settle the crossover, but SP8 would need extremely efficient sustained GEMM and a favorable gap to compete at these sizes.

More decisively:

* the finite iteration is a controlled numerical approximation to the projector, not the same floating-point result as diagonalization;
* SP8 requires HOMO/LUMO-containing intervals, and the 2026 work states that propagating or estimating those intervals through an SCF loop was not addressed;
* it returns no orbitals or orbital energies, so a conventional full eigensolve is still needed at least at the final iteration;
* its three-matrix minimum is (14.36) MiB at (n=792), before overlap transformations and GEMM scratch;
* its numerical error worsens with small gaps and higher polynomial degree. ([arXiv][8])

Steinbach and Bannwarth’s 2025 semiempirical implementation is even less directly applicable because its principal gains use consumer GPUs and mixed precision. The official tblite density-purification integration remained an open implementation issue as of the latest indexed project state. ([American Chemical Society Publications][9])

**Decision:** reject for production. SP8 is exact only in the ideal polynomial limit; a useful finite computation is not (E_{\mathrm{order}}), and the demonstrated implementation strategy violates the hardware and precision constraints.

## 3.6 Q-Next and changed SCF formulations

Seidl and Barca’s 2022 Q-Next algorithm is a diagonalization-free, highly parallel alternative to conventional DIIS-oriented SCF iteration. It combines second-order SCF ideas with quasi-Newton updates. ([American Chemical Society Publications][10])

This is not merely a different way to evaluate the same density at each macrocycle. It changes the SCF state evolution, convergence accelerator, intermediate Fock matrices and likely the sequence of accepted densities. Even if it converges to the same stationary solution, it is not compatible with the current LAPACK/g‑xTB iteration conventions or exact end-to-end parity requirement.

**Decision:** scientifically interesting, but outside the allowed solver substitution surface.

## 3.7 Direct band solve and FEAST hybrids

PDESHEP reduces a dense matrix to band form and applies FEAST spectrum slicing directly to the banded problem, thereby avoiding band-to-tridiagonal reduction. It reported about (1.25\times) improvement over ELPA for SCF sequences using 4,096 processes. ([arXiv][11])

This method is iterative, distributed, includes contour solves and data redistribution, and is designed for sequences of very large eigenproblems. It replaces one deterministic direct stage with a convergence-tolerance-controlled spectrum-slicing calculation.

**Decision:** reject. It moves work into many shifted band solves and distributed redistribution, with a crossover and architecture unrelated to this project.

---

# 4. Serious implementable candidates

## Candidate 1 — Exact-grouping parallel `DLARFB` output slicing

### 1. Source and algorithm

A compact Householder block is represented as

[
Q=I-VTV^T,
]

with the exact transposition and triangular conventions determined by `DLARFT`/`DLARFB`. Applying it from the left has the form

[
C\leftarrow C-VT(V^TC).
]

Columns of (C) are independent for left application; rows are independent for right application. Compact WY blocking is the standard mechanism for converting reflector application to matrix-matrix work. ([SIAM Ebooks][12])

The project experiment retained the existing batch of eight reflectors, the same `DLARFT`, reflector order and `dlarfb_view`; it only divided independent output slices among the existing cohort workers.

### 2. Exactness

This is (E_{\mathrm{math}}) and has already demonstrated (E_{\mathrm{order}}) in focused `to_bits()` tests. There is no cross-worker reduction. Each output element is still evaluated by the same serial kernel.

### 3. Repository mapping

```text
crates/algebra/src/lapack/dlarfb.rs
crates/algebra/src/lapack/dormql.rs
crates/algebra/src/lapack/dormqr.rs
crates/algebra/src/lapack/dormtr.rs
crates/algebra/src/parallel/cohort.rs
```

No changes are required in `dsyevd.rs`, `dsytrd.rs`, the g‑xTB layer or scientific data flow.

### 4. Work, traffic, synchronization and RSS

The arithmetic count is unchanged, approximately (2n^3) when all (n) eigenvectors are transformed. The output matrix is partitioned only in a non-reduction dimension.

Logical reads and writes of (C) remain of the same order. Each worker rereads the small (V) and (T) blocks, but (b=8) makes those blocks negligible. Scratch is

[
O(pnb),
]

and the measured caffeine12 RSS increase was about (0.76) MiB. Synchronization is one cohort completion per existing eight-reflector block; no additional panel-level packing barrier is introduced.

### 5. Crossover and maximum gain

At (n=792), the measured changes were:

[
37.876\ \mathrm{ms}\to21.026\ \mathrm{ms}
]

for `DLARFB`, and

[
39.197\ \mathrm{ms}\to22.585\ \mathrm{ms}
]

for complete `DORMTR`, a (1.736\times) stage speedup. Nine caffeine12 pairs gave a (0.2729) s median improvement with eight of nine pairs favorable, approximately 4% end-to-end. Caffeine6 was near the crossover and did not show a reproducible gain.

The ideal ceiling from the baseline `DORMTR` fraction is about 11%; the measured implementation realizes roughly 4%.

### 6. Smallest prototype and falsification test

The prototype already exists conceptually: parallelize one `DLARFB` batch with unchanged grouping. The decisive remaining test is full Apple arm64 acceptance at eleven actual workers, plus the complete algebra, D4 and TB suites.

### 7. Why it avoids previous failures

It does not pack a lower triangle, publish a shared packed panel, alter the reflector batch, or split a reduction dimension. Its only synchronization is at boundaries that already exist between reflector groups. This is exactly why it succeeded where shared-panel lower GEMM and 32-reflector regrouping failed.

**Verdict:** the strongest merge candidate, subject to completion of the omitted test and Apple acceptance gates.

---

## Candidate 2 — Persistent-cohort, exact-order `DLATRD` panel parallelism

### 1. Source and algorithm

For one symmetric Householder step, after constructing (v) and (\tau), the unblocked mathematical kernel can be written

[
\begin{aligned}
x &= \tau Av,\
\alpha &= -\frac{\tau}{2}v^Tx,\
w &= x+\alpha v,\
A &\leftarrow A-vw^T-wv^T.
\end{aligned}
]

Equivalently,

[
w=\tau Av-\frac{\tau^2}{2}(v^TAv)v.
]

The current blocked `DLATRD` performs corresponding `SYMV`/`GEMV` work while constructing (V) and (W) for the trailing rank-(2k) update. Recent work continues to identify the BLAS-2 `SYMV`-heavy direct reduction as the conventional bottleneck. ([arXiv][2])

The proposed implementation does **not** alter the one-stage algorithm. It gives each worker a disjoint range of output entries for the large `SYMV` and `GEMV` operations. For every owned output (y_i), that worker traverses the complete reduction index (j) in the current order. The leader remains responsible for `DLARFG`, scalar dot products that feed subsequent reflectors, and panel progression.

One cohort reservation spans the entire 32-reflector panel. Workers remain resident and advance through explicit deterministic phases:

[
\texttt{SYMV}\rightarrow
\texttt{correction GEMV}\rightarrow
\texttt{scalar/AXPY}\rightarrow
\texttt{next reflector}.
]

### 2. Exactness

The algorithm is (E_{\mathrm{math}}). It can be (E_{\mathrm{order}}) because no reduction dimension is divided: one worker owns each scalar result.

This condition is strict. Calling a generic GEMV on different submatrix shapes may change SIMD grouping. The prototype must use a per-output kernel whose inner loop and compiler-visible accumulation pattern are identical to the baseline. Bitwise equivalence is a required test, not an assumption.

### 3. Repository mapping

```text
crates/algebra/src/lapack/dlatrd.rs
crates/algebra/src/lapack/dsytrd.rs
crates/algebra/src/parallel/cohort.rs
crates/algebra/src/parallel.rs
```

`dsytrd.rs` should retain the present block size and trailing-update implementation. No change is required to `dsyevd.rs`, `dormtr.rs` or g‑xTB.

### 4. Work, traffic, synchronization and RSS

The total one-stage tridiagonalization count remains

[
\frac{4}{3}n^3+O(n^2).
]

No packing is introduced. The panel matrix is read directly in its current triangular representation.

The arithmetic intensity of `SYMV` remains low; parallelism may therefore saturate memory bandwidth before eleven workers. The central cost is no longer cohort creation, because the cohort remains reserved for a panel, but phase barriers remain after dependent vector operations. At (n=792) there are about 25 panels and 792 sequential reflector dependencies.

Four private (n)-vectors for eleven workers require approximately

[
4\cdot11\cdot792\cdot8
=278{,}784\ \text{bytes}
\approx0.266\ \text{MiB}.
]

Even allowing more scratch, an RSS increase below 1 MiB is realistic.

### 5. Crossover and maximum gain

Using the measured caffeine12 panel fraction:

[
\begin{array}{c|c|c}
\text{Panel speedup} & \text{wall reduction} & \text{end-to-end speedup}\
\hline
1.5\times & 8.27% & 1.090\times\
1.75\times & 10.63% & 1.119\times\
2.0\times & 12.41% & 1.142\times.
\end{array}
]

The absolute mathematical ceiling is a 24.81% wall reduction or (1.330\times) end-to-end, but that would require eliminating panel generation entirely.

A plausible crossover is between (n=396) and (n=528). At (n=396), phase barriers may consume the gain; at (n=792), each large `SYMV` has enough output entries and approximately 5 MiB of matrix data to provide useful shared-memory work.

### 6. Smallest prototype and decisive falsification test

Implement only the upper-storage `DLATRD` panel used by production. Keep the trailing update serial or baseline-identical. Test one panel at dimensions 396, 528 and 792 with the exact production block size.

Falsify the direction immediately if any of the following occurs:

* any `A`, `W`, `E` or `TAU` bit differs from baseline;
* the (n=792) panel speedup is below (1.35\times) at eleven workers;
* phase-wait time exceeds 20% of panel time;
* (n=396) regresses by more than 0.5%;
* full `DSYTRD` gains less than (1.20\times), indicating that uninstrumented overhead erases the panel win.

### 7. Why it avoids previous failures

It introduces no per-worker matrix packing, no single shared packed operand, no extra lower-band GEMM fragmentation and no altered reflector grouping. It targets the 90.6% measured panel share rather than the 9.4% trailing update. Synchronization remains a risk, but it is associated with true Householder dependencies rather than avoidable publication of packed panels.

**Verdict:** highest-upside new experiment consistent with current conventions.

---

## Candidate 3 — Deterministic parallelism in the existing tridiagonal divide-and-conquer solver

### 1. Source and algorithm

Cuppen divide-and-conquer splits the tridiagonal matrix into children and represents the merge as

[
T=
\begin{bmatrix}
T_1&0\
0&T_2
\end{bmatrix}
+\rho zz^T.
]

After the child eigendecompositions, the merged eigenvalues are roots of the secular equation

[
f(\lambda)
==========

1+\rho\sum_{i=1}^{k}\frac{z_i^2}{d_i-\lambda}
=0.
]

The roots and their corresponding eigenvector columns are independent after deflation decisions and child results are fixed. Task-based D&C work has previously exploited this structure for multicore processors; recent distributed structured methods confirm that eigenvector formation is the expensive merge component, although their low-rank approximation should not be adopted here. ([Inria HAL][13])

### 2. Exactness

Use ordinary, uncompressed Cuppen D&C. This is (E_{\mathrm{math}}) and can preserve (E_{\mathrm{order}}) if:

1. the split tree is unchanged;
2. deflation and permutations remain serial and in the current order;
3. each `DLAED4` secular root remains a single-worker computation;
4. output columns are owned rather than reduction dimensions;
5. parent merges begin only after both children complete.

### 3. Repository mapping

```text
crates/algebra/src/lapack/dstedc.rs
crates/algebra/src/lapack/dlaed0.rs
crates/algebra/src/lapack/dlaed1.rs
crates/algebra/src/lapack/dlaed2.rs
crates/algebra/src/lapack/dlaed3.rs
crates/algebra/src/lapack/dlaed4.rs
crates/algebra/src/parallel/cohort.rs
```

The best initial target is the independent root/output-column loop in `dlaed3.rs`. A second stage may execute independent leaf solves and same-level merges from `dlaed0.rs`.

### 4. Work, traffic, synchronization and RSS

The worst-case arithmetic of classical D&C remains (O(n^3)), with substantial savings possible through deflation. The secular-root phase is (O(k^2)): (k) roots, each requiring (O(k)) work. Eigenvector updates remain matrix products.

Use a static schedule over root indices and output columns. One barrier is needed after root computation and one after vector normalization/update; a task-tree implementation additionally requires approximately

[
O(\log_2(n/n_{\mathrm{leaf}}))
]

merge-level barriers.

Per-worker `DLAED4` scratch is (O(n)). Eleven vectors at (n=792) occupy only about (68) KiB; several private arrays remain well below 1 MiB. Avoid duplicating complete eigenvector matrices.

### 5. Crossover and maximum gain

The tridiagonal stage occupies approximately 7.57% of caffeine12 wall time. Therefore:

[
\begin{array}{c|c}
\text{Stage speedup} & \text{end-to-end speedup}\
\hline
1.5\times & 1.026\times\
2.0\times & 1.039\times\
3.0\times & 1.056\times\
\infty & 1.082\times.
\end{array}
]

A realistic target is 2–4% end-to-end. This is smaller than the panel opportunity but still material when combined with exact `DORMTR` slicing.

### 6. Smallest prototype and decisive falsification test

Parallelize only the top-level `DLAED4` roots in `dlaed3.rs`, using one private `delta` buffer per worker. Keep all deflation, permutation, normalization and final matrix multiplication unchanged.

Reject if:

* any eigenvalue or tridiagonal eigenvector bit differs;
* the complete tridiagonal stage gains less than (1.25\times) at (n=792);
* root computation improves but `dlaed3` as a whole gains less than 10%;
* nested cohort exclusion causes serial execution of the subsequent matrix products;
* clustered or repeated eigenvalue tests expose nondeterministic root ordering.

### 7. Why it avoids previous failures

The work units are genuinely independent secular equations or output columns. No shared panel is repeatedly published; no operand packing is added; there are only a few tree-level barriers rather than a barrier per matrix panel. The arithmetic inside every root remains serial and identical.

**Verdict:** third-ranked, bounded but credible.

---

## Candidate 4 — Exact occupied-density construction from the virtual complement

This is the strongest genuine mathematical reduction found.

### 1. Identity

Let the complete generalized eigenvector matrix be partitioned as

[
C=[C_o\ C_v],\qquad C^TSC=I.
]

Because (C) is square,

[
CC^T=S^{-1}.
]

For a closed-shell, integer-occupation calculation,

[
P=2C_oC_o^T.
]

Therefore,

[
\boxed{
P=2S^{-1}-2C_vC_v^T
}
]

and, per spin in an unrestricted calculation,

[
P_\sigma=S^{-1}-C_{v,\sigma}C_{v,\sigma}^T.
]

This is exact in real arithmetic and follows directly from the generalized eigenproblem and (S)-orthonormality used by g‑xTB.

The corresponding occupied energy-weighted density is

[
W_o=2C_o\Lambda_oC_o^T
======================

2S^{-1}FS^{-1}-2C_v\Lambda_vC_v^T.
]

That second identity is important because the first alone may not cover every gradient or response consumer.

### 2. Reduction obtained

The reported occupation counts are:

[
\begin{array}{c|c|c}
n&n_o&n_v=n-n_o\
\hline
396&222&174\
528&296&232\
792&444&348.
\end{array}
]

Thus

[
\frac{n_o-n_v}{n_o}=21.62%.
]

The number of tridiagonal eigenvectors and `DORMTR` columns could be reduced by (21.62%). `DSYTRD` is unchanged.

Reference `DSTEMR` supports precisely the needed suffix index interval through `RANGE='I'`, (IL=n_o+1), (IU=n). ([Netlib][7])

### 3. Repository mapping

```text
crates/algebra/src/lapack/dstemr.rs
crates/algebra/src/lapack/dsyevr.rs or range helpers
crates/algebra/src/lapack/dormtr.rs
crates/algebra/src/lapack/sygvd.rs
crates/tb/src/scf/driver.rs
crates/tb/src/wavefunction/type.rs
```

The current range-I production path would need suffix selection, and the SCF driver’s intentional g‑xTB restriction on the selected path would have to be revisited explicitly.

### 4. Work, traffic, RSS and numerical order

Current density construction costs approximately

[
2n^2n_o
]

flops as a dense product. The complement version costs approximately

[
2n^2n_v+O(n^2),
]

giving about 21.4–21.5% density-formation savings at the three dimensions.

An explicit (S^{-1}) matrix is another (n^2) elements: 4.79 MiB at (n=792). Because (S) is fixed within a singlepoint, construction can be amortized across SCF iterations.

The arithmetic is not (E_{\mathrm{order}}). It replaces a sum of positive occupied outer products with subtraction from (S^{-1}). Small density entries can suffer cancellation. Degenerate states around the occupation boundary also require a pinned eigenvector/subspace convention.

The energy-weighted identity is more problematic: forming (S^{-1}FS^{-1}) adds two dense products per macrocycle unless an existing congruence intermediate can be reused exactly.

### 5. Gain ceiling

Only the selected-vector tridiagonal and `DORMTR` portions scale with (n_v/n_o). Before the existing `DORMTR` optimization, the proportional ceiling is approximately

[
0.2162(7.57%+9.90%)=3.78%
]

of wall time. After exact-grouping parallel `DORMTR`, it falls to approximately 2.9%.

### 6. Prototype and falsification

The smallest prototype is an isolated generalized eigenproblem:

1. compute the normal occupied density;
2. request only virtual suffix vectors;
3. form (2S^{-1}-2C_vC_v^T);
4. compare every density bit, Mulliken channel, KFOCK cache and final energy.

The direction is falsified for current production if exact density bits cannot be obtained, or if constructing the energy-weighted density erases the saved eigensolver work.

### 7. Why it is not a simple selected-spectrum failure

It directly addresses the “occupied set is more than half” problem by selecting the smaller complement. It is a genuine reduction rather than moving the same vector work.

**Verdict:** mathematically elegant, but the limited (21.62%) reduction, unchanged panel cost and changed cancellation order keep it below the top three.

---

## Candidate 5 — Exact KFOCK traversal fusion

The production MFX expression is a fitted shell/AO kernel whose interatomic coupling depends on shell parameters and distances. Its associated AO kernel is generally full rank. No exact source-supported low-rank, tensor-hypercontraction or separable identity exists for this specific g‑xTB expression. Off-diagonal hierarchical low rank would be a numerical approximation, even if highly accurate.

The remaining exact possibility is an implementation transformation: enumerate the exact AO/shell support once and interleave compatible `product_source`, `cluster1` and `cluster2` updates while preserving each output accumulator’s original order.

Repository targets are:

```text
crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs
crates/tb/src/xtb/gxtb_exchange/source_field.rs
```

The cubic products remain unchanged at approximately

[
3.5n^3
]

multiply-adds. Only (O(n^2)) support enumeration, metadata reads and output traversals are reduced.

At caffeine6, the three serial source/cluster stages total about 18.2 ms per stable cycle, but complete removal is impossible. A 20–30% reduction of those stages would imply roughly 1–3% end-to-end improvement at caffeine6 and a smaller percentage at (n=792), where cubic products dominate.

This avoids the shared-panel failure because there is no shared packed matrix and no new worker barrier. The decisive prototype is a fused support iterator with `to_bits()` comparisons for every intermediate output. It should be rejected if the fused pass saves less than 10% of the combined source/cluster time.

**Verdict:** exact and low risk, but not a material large-molecule algorithmic improvement.

---

# 5. Ranked implementation decision

## Rank 1: exact eight-reflector `DORMTR` output slicing

This is the only direction with an already observed production-scale end-to-end improvement, exact final energy, unchanged grouping and negligible RSS. Its remaining work is validation rather than algorithm discovery.

Expected gain: approximately 4%; component ceiling about 11%.

## Rank 2: panel-persistent exact-order `DLATRD`

This has the highest remaining upside because it targets 90.6% of measured `DSYTRD`, which itself is approximately one quarter of caffeine12 wall time. It is more difficult than `DORMTR`: reflector dependencies force multiple phase barriers, and `SYMV` is bandwidth-bound. Nevertheless, it is the only proposed experiment whose plausible gain reaches 5–10% without changing the mathematical algorithm.

Expected gain: 5–10%; optimistic 12%; absolute ceiling 24.8% wall reduction.

## Rank 3: deterministic parallel Cuppen divide-and-conquer

The current implementation contains exact task and output-column parallelism that has not yet been exposed. The stage is smaller, but the implementation surface is contained and the numerical order can be preserved.

Expected gain: 2–4%; absolute ceiling 7.6% wall reduction.

The complement projector ranks fourth because its true mathematical saving is limited and its floating-point representation changes. KFOCK support fusion ranks fifth. Two-stage, purification, FEAST and structured compression are rejected for this production range.

---

# 6. Structured conclusion

### Proposition

Under the stated project constraints and for (396\le n\le792), the surveyed 2020–2026 literature does not supply a new exact mathematical eigensolver or density-construction algorithm that is more likely to improve g‑xTB end-to-end time than exact-order parallelization of the present blocked Householder pipeline.

### Proof

**〈1〉1.** Two-stage tridiagonalization replaces BLAS-2-heavy dense reduction with dense-to-band BLAS-3 work.

**〈1〉2.** When eigenvectors are required, it adds band-to-tridiagonal and tridiagonal-to-band/band-to-dense transformations.

**〈1〉3.** The newest 2D Fusion work reports only (1.06\times) total FP64 improvement on an A100 for (n>24{,}000), and minimal benefit for smaller matrices. ([HPCRL][1])

**〈1〉4.** Reference LAPACK 3.12.1 still does not make two-stage eigenvector computation available. ([Netlib][3])

**〈1〉5.** Therefore two-stage methods lack a demonstrated crossover remotely near (n=792) and require a numerically reordered second reflector sequence.

**〈2〉1.** Recent structured divide-and-conquer reductions obtain their lower cost by approximating Cauchy-like eigenvector matrices with low-rank structured blocks. ([arXiv][5])

**〈2〉2.** Approximate compression is prohibited, while uncompressed D&C performs the same mathematical work as the existing solver.

**〈2〉3.** Therefore only implementation parallelism from these methods transfers to ctb.rs.

**〈3〉1.** Density purification constructs a spectral projector without eigenvectors.

**〈3〉2.** The recent SP8 method requires three dense multiplications per recursion and about 15 in its favorable aspirin example, together with spectral-bound information. ([arXiv][8])

**〈3〉3.** Finite stopping changes the density matrix relative to the current eigensolver, while the fastest semiempirical implementation uses mixed precision and GPUs.

**〈3〉4.** Therefore purification does not satisfy the current numerical-order requirement and lacks a demonstrated CPU crossover below 800.

**〈4〉1.** The virtual-complement identity reduces the requested vectors from (n_o) to (n_v).

**〈4〉2.** In production,

[
n_v/n_o=348/444=0.7838,
]

so only (21.62%) of vector work is removed.

**〈4〉3.** `DSYTRD` panel generation, the largest stage, is unaffected.

**〈4〉4.** Consequently the end-to-end ceiling is approximately 3–4%, before accounting for (S^{-1}), energy-weighted density or changed cancellation.

**〈5〉1.** The g‑xTB MFX kernel is already evaluated through exact symmetry and support information.

**〈5〉2.** Its distance- and shell-dependent coupling has no generic exact low-rank factorization.

**〈5〉3.** Hence recent sparse, screened and low-rank Fock methods would change the model or introduce approximation.

**〈6〉1.** Exact `DLARFB` output slicing has already produced a roughly 4% end-to-end improvement.

**〈6〉2.** `DLATRD` output operations and Cuppen secular roots contain further independent-output parallelism without changing reduction order.

**〈6〉3.** These transformations address measured bottlenecks and add little RSS.

**〈6〉4.** Therefore careful exact-order implementation of the existing blocked Householder/D&C pipeline dominates the available recent mathematical alternatives at these dimensions. ∎

This proposition is an evidence-based engineering conclusion, not an impossibility theorem for all future algorithms.

---

# 7. Recommended next research experiment

## Panel-persistent, output-owned `DLATRD`

Completing the existing `DORMTR` validation is release work. The next **new** algorithm experiment should target `DLATRD` panel generation.

### Algorithm outline

**〈A〉1.** Preserve the current block size, upper-storage production path, Householder signs, `DLARFG` calls, panel order and trailing rank-(2k) update.

**〈A〉2.** Reserve the existing algebra cohort once at the start of a panel.

**〈A〉3.** Assign each worker a fixed contiguous interval of output indices. The assignment must be deterministic for a given (n) and worker count.

**〈A〉4.** For every `SYMV`- or `GEMV`-equivalent panel operation, worker (r) computes only outputs in its interval. It traverses the full reduction dimension in the baseline order:

[
y_i\leftarrow
\sum_{j=j_0}^{j_1} a_{ij}x_j.
]

No partial sums are communicated or combined.

**〈A〉5.** The caller/leader performs dependent scalar work: reflector generation, dot products that define correction coefficients, panel metadata and the progression to the next reflector.

**〈A〉6.** Use deterministic phase counters inside the reserved cohort:

```text
publish operands
→ parallel output-owned SYMV/GEMV
→ barrier
→ leader scalar correction
→ parallel vector update
→ barrier
→ next reflector
```

**〈A〉7.** Release the cohort only after the panel is complete. The unchanged trailing update then executes normally.

This is supported by the direct Householder dependency structure and by the recent literature’s continued identification of `SYMV`-heavy one-stage reduction as the memory-bound bottleneck. It deliberately does not adopt the recent GPU or two-stage remedies. ([arXiv][2])

## Acceptance protocol

### Gate 1 — isolated numerical identity

For upper and lower storage, dimensions

[
n\in{31,32,33,127,396,528,792},
]

panel widths including the production width, and worker counts (1) through (11), require bitwise equality of:

[
A,\quad W,\quad E,\quad \tau
]

after every reflector and at the end of each panel.

Coverage must include random symmetric matrices, clustered spectra, repeated eigenvalues, very small off-diagonal entries and matrices captured from production immediately before `DSYTRD`.

Any mismatch rejects the design.

### Gate 2 — isolated performance on Apple arm64

Use eleven actual cohort workers, not a quota-limited substitute. Alternate baseline and candidate measurements after warm-up.

Required medians:

| Dimension |        Required panel result |
| --------: | ---------------------------: |
|       396 |     no more than 0.5% slower |
|       528 | at least (1.25\times) faster |
|       792 | at least (1.50\times) faster |

Instrument separately:

[
T_{\mathrm{compute}},\quad
T_{\mathrm{phase\ wait}},\quad
T_{\mathrm{leader}},\quad
T_{\mathrm{cohort\ reserve/release}}.
]

Reject if phase waiting exceeds 20% of (n=792) panel time. This gate is decisive because the shared-panel experiment already showed that reducing data movement is useless when extra synchronization dominates.

### Gate 3 — complete `DSYTRD`

At (n=792), require:

[
S_{\mathrm{DSYTRD}}\ge1.35.
]

A (1.50\times) panel gain predicts about (1.42\times) complete `DSYTRD` if the trailing update is unchanged; the lower (1.35\times) gate allows measurement and integration overhead.

Require extra RSS below 1 MiB.

### Gate 4 — full eigensolver parity

Require bitwise eigenvalues and eigenvectors against baseline for the focused algebra corpus, including clustered and repeated eigenvalues.

Then run the complete release algebra suite before any g‑xTB performance claim.

### Gate 5 — production acceptance

With exact-grouping parallel `DORMTR` disabled, first isolate the panel change. Run alternating baseline/candidate campaigns:

* caffeine6: 9 pairs;
* caffeine8: 9 pairs;
* caffeine12: 15 pairs.

Acceptance requires:

[
\begin{aligned}
\text{caffeine12 median improvement} &\ge 5%,\
\text{pairs favoring candidate} &\ge 12/15,\
\text{caffeine8 regression} &\le 0,\
\text{caffeine6 regression} &\le 0.5%.
\end{aligned}
]

Every system must retain the exact printed energy, convergence status and iteration count at both `TB_THREADS=1` and `TB_THREADS=11`.

Only after the panel candidate independently passes should it be combined with the eight-reflector `DORMTR` output slicing. The combination should then be rebenchmarked rather than assuming additive gains.

---

## Final recommendation

Do not begin a pure-Rust two-stage eigensolver, SP8 purification solver, Q-Next SCF rewrite, structured low-rank D&C implementation or communication-avoiding multi-stage reduction for this production range.

Finish the exact-grouping `DORMTR` validation as the nearest merge candidate. For new research, prototype the panel-persistent, output-owned `DLATRD` executor exactly as specified above. It is the only untested direction that directly attacks the dominant measured work, preserves the one-stage mathematical algorithm, avoids the known packing/shared-panel failures, and has a credible path to more than a 5% end-to-end improvement at (n=792).

[1]: https://hpcrl.github.io/ICS2025-webpage/program/Proceedings_ICS25/ics25-51.pdf "https://hpcrl.github.io/ICS2025-webpage/program/Proceedings_ICS25/ics25-51.pdf"
[2]: https://arxiv.org/html/2410.02170v1 "https://arxiv.org/html/2410.02170v1"
[3]: https://netlib.org/lapack/explore-html//df/d7c/group__heevr__2stage_ga0d7da91fa2a129169de051cd182ca2e5.html "https://netlib.org/lapack/explore-html//df/d7c/group__heevr__2stage_ga0d7da91fa2a129169de051cd182ca2e5.html"
[4]: https://dl.acm.org/doi/10.1145/3087556.3087561 "https://dl.acm.org/doi/10.1145/3087556.3087561"
[5]: https://arxiv.org/pdf/2008.01990 "https://arxiv.org/pdf/2008.01990"
[6]: https://arxiv.org/abs/2410.21550 "https://arxiv.org/abs/2410.21550"
[7]: https://www.netlib.org/lapack/explore-html/d4/dec/group__stemr_ga71cbf49a0387762afa39582e6abbe466.html "https://www.netlib.org/lapack/explore-html/d4/dec/group__stemr_ga71cbf49a0387762afa39582e6abbe466.html"
[8]: https://arxiv.org/pdf/2606.24701 "https://arxiv.org/pdf/2606.24701"
[9]: https://pubs.acs.org/doi/10.1021/acs.jctc.5c00262 "https://pubs.acs.org/doi/10.1021/acs.jctc.5c00262"
[10]: https://pubs.acs.org/doi/10.1021/acs.jctc.2c00073 "https://pubs.acs.org/doi/10.1021/acs.jctc.2c00073"
[11]: https://arxiv.org/pdf/2012.00506 "https://arxiv.org/pdf/2012.00506"
[12]: https://epubs.siam.org/doi/10.1137/0908009 "https://epubs.siam.org/doi/10.1137/0908009"
[13]: https://inria.hal.science/hal-01078356v3/document "https://inria.hal.science/hal-01078356v3/document"

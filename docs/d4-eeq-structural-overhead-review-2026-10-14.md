# EEQ2019 / D4 CPU–GPU structural overhead review

Date: 2026-10-14. Workspace: `/Users/boyu/code/ctb.rs`. Base HEAD at start: `27582b5c`. The review concerns the independent `dftd4` crate and its GPU EEQ/D4 chain. Existing unrelated working-tree modifications were retained. Changes remain uncommitted.

## Assessment

Three high-value algorithmic opportunities dominate:

1. **Finite-cutoff D4 geometry/ATM:** The current GPU triple contraction repeatedly scans an atom-index range for each nearby pair. A compact physical-neighbor graph makes the candidate work scale with local neighbor count rather than global atom count. It can also replace dense C6 factor planes with active-pair storage.
2. **Default CPU EEQ direct factorization:** The KKT system is factored with general LU by default. The existing symmetric Schur–Cholesky implementation has a measured approximately 2× preparation advantage for 1025–1536-atom molecular fixtures at f64 parity. A rigorously checked SPD fast path and explicit LU fallback are a separate pending product change.
3. **Periodic Ewald:** The original real-space matrix assembly scanned a global translation cuboid for every atom pair; reciprocal contributions include an exactly separable Fourier feature representation. Real-space exact analytic range pruning was implemented and measured; a matrix-free projected solver using reciprocal structure factors remains a larger follow-on opportunity.

The GPU EEQ charge/adjoint still schedules 96 iterative steps, including a one-invocation reduction traversing all atoms. Indirect dispatch already suppresses converged matvec work. D4→EEQ transfers dE/dq entirely on the device in one submission. Two terminal host map/readback operations remain and can be combined. A separate reduced-CG scheduling design should be judged against both arithmetic and command overhead.

## A. Measured CPU constrained linear algebra

The f64 EEQ problem is
\[
\begin{bmatrix}J&\mathbf 1\\ \mathbf 1^T&0\end{bmatrix}
\begin{bmatrix}q\\\lambda\end{bmatrix}
=
\begin{bmatrix}b\\Q\end{bmatrix}.
\]
Current direct LU factors the entire indefinite `(N+1)^2` block. If the physical `J` is SPD, a Cholesky factor can be reused for `u=J^{-1}b`, `v=J^{-1}\mathbf 1`, giving
\[
\lambda=\frac{\mathbf 1^Tu-Q}{\mathbf 1^Tv},\qquad q=u-\lambda v.
\]
For a non-SPD `J`, the checked generic LU route remains required. Constrained-subspace convexity alone does not imply `J\succ0`. A robust fast-path gate needs full KKT residuals, finite checks, charge conservation and failure recovery. It must preserve the original default's reference behavior until accepted.

An isolated release example was added as `crates/dftd4/examples/eeq_solver_review.rs`. `cargo build -j 4` and `RAYON_NUM_THREADS=4`, `OMP_NUM_THREADS=4`, `VECLIB_MAXIMUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4` cap concurrency. Measurements include charge matrix assembly and factorization/charge solve; the fixed-geometry response column measures an additional adjoint/Cartesian gradient calculation.

| N | LU prepare ms | Cholesky prepare ms | Projected CG prepare ms | LU adjoint ms | Cholesky adjoint ms | Projected CG adjoint ms |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.245 | 0.307 | 0.167 | 0.404 | 0.163 | 0.254 |
| 256 | 2.868 | 1.559 | 1.799 | 1.384 | 1.179 | 2.444 |
| 512 | 8.314 | 5.039 | 6.892 | 2.532 | 2.543 | 10.152 |
| 1025 | 60.618 | 30.780 | 40.468 | 8.456 | 8.352 | 54.604 |
| 1536 | 207.596 | 103.131 | 98.220 | 17.712 | 16.459 | 129.770 |

Cholesky charge vectors differed from LU by at most `6.83e-13` on these test fixtures. Projected CG also matched the reference tolerance, yet repeated adjoints are substantially slower. The optional CPU `ProjectedCg` multiplies a `nalgebra::DMatrix` in row-outer/column-inner order even though the allocation is column-major. The inner loop therefore incurs strided reads. Matrix-native GEMV or a separately packed row-major operator is worth an isolated cost comparison; no speedup has yet been measured for this proposed rewrite.

## B. Implemented exact real-space Ewald pruning

Original `crates/dftd4/src/charges/periodic.rs` created translations out to `Rcut + sum(|cell_column|)` and scanned the complete cuboid at every pair. The physical integrand admits only `|Delta + T| <= Rcut`. For fixed lattice integers `n1,n2`, let `d = Delta + n1 a + n2 b`. The remaining integer obeys
\[
(\mathbf c\cdot\mathbf c)n_3^2+
2(\mathbf d\cdot\mathbf c)n_3+
(\mathbf d\cdot\mathbf d-R_{\rm cut}^2)\le0.
\]
Reciprocal-cell row norms give rigorous bounds for `n1,n2`, then quadratic roots bound `n3`. The final Cartesian distance cutoff is still checked. The implementation adds conservative one-index padding at boundaries and verifies all emitted images. Gaussian Coulomb, response slopes, charge constraints, units and periodic multiplicities remain unchanged.

For typical C/O/N/H benchmark geometries, an estimated 4,275–5,175 global cuboid translations per pair contained only ~150–156 physical candidates. This means 28–33× more original image checks than useful images for the sampled pairs; the observed wall-time improvement is more moderate because surviving `erfc` evaluations dominate the cost.

**Frozen-binary A/B/B/A, bulk EEQ-f64 preparation:**

| Atoms | Old solve ms | Bounded solve ms | Reduction | Old update + first evaluation ms | New update + first evaluation ms |
|---:|---:|---:|---:|---:|---:|
| 32 | 5.772 | 4.073 | 29.4% | 18.252 | 13.852 |
| 64 | 20.424 | 14.263 | 30.2% | 49.862 | 37.742 |
| 128 | 73.782 | 55.764 | 24.4% | 187.199 | 134.347 |
| 256 | 299.137 | 196.320 | 34.4% | 638.918 | 415.171 |

Release baseline SHA256 `f2c58dddedf638bafb735fa70ebb33a4a5880c869083aacf3d282cbd69c1cae4`, bounded prototype SHA256 `0d1808b49c7496c83c5fd6c4f40e027006123609436ea193e354de6e0251ecc2`. The full observations are preserved in `target/d4-eeq-gpu-20261014/review-direct-range-abba.json`.

A new independent skew-cell unit gate compares the original exhaustive and optimized analytic enumeration as integer image sets over several displacements, rejecting duplicates or missing translations. Existing periodic D4 charge, derivative, finite-difference, image relabeling and supercell replication tests also passed.

## C. Reciprocal Fourier algebra

The current real symmetric reciprocal contribution is
\[
J^{\rm rec}_{ij}=\sum_{G}w_G
\left[\cos(G\cdot R_i)\cos(G\cdot R_j)
+\sin(G\cdot R_i)\sin(G\cdot R_j)\right]
=CWC^T+SWS^T.
\]
The reciprocal part can be applied without constructing its `N×N` dense matrix:
\[
J^{\rm rec}p=C[W(C^Tp)]+S[W(S^Tp)].
\]
With `M` retained reciprocal vectors, each matrix-free application costs `O(NM)` versus the existing reciprocal dense matrix construction `O(N²M)`. A complete matrix-free EEQ projected solver still requires the unchanged real-space operator and robust preconditioning, and must preserve KKT charge-constraint residuals.

Exact numerical Fourier matrix/operator parity was verified on physical benchmark-sized periodic cells with numpy f64 under a four-thread BLAS limit; maximum error was below `5e-17` for N<=1025. Original reciprocal vector counts were 146–158. For N=3073, dense pair-wise Fourier summation would inspect ~1.492 billion G contributions, whereas a structure-factor matvec requires about `2NM = 971,068` features before exploiting conjugate pairing.

`G/-G` have identical real contributions. The implementation now retains one representative and doubles its weight. This halves reciprocal feature storage and work algebraically without changing Ewald physics. The original 128-atom bulk response stage measured 3.233 ms versus 1.868 ms after reciprocal symmetry, while the 32/64/256-atom response changes were small or variable. The half-space benchmark record is `target/d4-eeq-gpu-20261014/review-halfG-abba.json`. Keep these stage measurements separate from total timings.

## D. Highest-leverage D4 GPU redesign: neighbor graph

`crates/dftd4/src/shaders/gxtb_response_d4_geometry.wgsl` evaluates `i→j` atom pairs, and for active ATM `ij` edges scans global `k=0..j`, rejecting almost every `ik,jk` candidate by the 6-Bohr cutoff. `crates/dftd4/src/webgpu/pass.rs` allocates dense `factor_planes × N² × 16` bytes for C6/charge/CN derivatives, including far pairs that never participate in pair or ATM interactions. Reference model asymmetry and periodic image multiplicities already have guarded paths; they must remain represented.

The cutoff candidate counts below were derived from precisely the `d4_expanded_cost.rs` cubic-grid molecule fixture, with 12/6 Bohr pair/ATM cutoffs:

| N | Active directed 12-Bohr pairs | ATM inner `k` candidates scanned | Cutoff-valid centered ATM triples | Scan/valid |
|---:|---:|---:|---:|---:|
| 256 | 23,928 | 584,902 | 20,745 | 28.2 |
| 1025 | 130,972 | 10,954,365 | 101,253 | 108.2 |
| 2048 | 288,402 | 45,798,012 | 215,379 | 212.6 |
| 3073 | 454,738 | 105,979,783 | 334,005 | 317.3 |

At 3073 atoms, only 4.82% of dense directed atom pairs lie within the 12-Bohr pair cutoff. A single dense C6 factor plane still occupies approximately 151.1 MB (144.1 MiB); two planes occupy twice that. A full cell list / CSR adjacency / unique-pair C6 representation can reduce the active storage and candidate work toward `O(Nz)` for pairs and `O(Nz²)` for ATM when local density and cutoff are bounded (`z`: local neighbor count). Include periodic image identity within the key. The triangulation/multiplicity and all nine strain derivatives need independent oracle validation. This future design can yield much larger speedups than local float-operation elimination, but a runtime speedup ratio has not yet been measured.

## E. GPU EEQ and other duplicate work

`eeq2019.wgsl` includes separate `eeq_cn` O(N²) and `eeq_matrix` O(N²) passes; `eeq_response` traverses every partner again. Pair distance and Gaussian width data are recomputed. The response now reads the already resident EEQ Coulomb `J_ij` rather than recomputing its `erf`. The numerical gates passed but overall A/B/B/A time changes at 256–2048 atoms were below noise. A proposed triangular GPU EEQ matrix build computed each symmetric off-diagonal entry once and stored both orientations; its measured runtime was also neutral and that prototype was reverted.

The current large-system `eeq_step` uses one invocation to iterate all N values, calculate dot products, update the Krylov vectors and project out total-charge drift. There are up to 96 recorded rounds. Heavy matvec dispatches are dynamically zeroed after convergence, but step dispatches remain. A better design should first measure actual iteration count, the heavy matvec time, single-workgroup reduction time, number of encoded commands, and the distinct energy-vs-adjoint RHS costs. A preconditioned or grouped solver can reduce physical work; periodic matrix-free structure factors are another option. Numerical residuals must be checked by explicitly applying `J` after convergence; relying exclusively on recursive CG residual can conceal f32 drift.

D4 CN and EEQ CN are distinct parameterizations (cutoffs, radii and charge models). Sharing generic distance data is valid. Sharing their values or thresholds requires a proof that the model is unchanged. The separate D4 replay already avoids a CPU/GPU intermediate charge-potential transfer. One GPU submission still uses two host staging readbacks; merging their final records may save submission/wait and map overhead for small systems, and will have less impact than high-order pair/ATM work for large systems.

## Proposed implementation order

1. GPU molecular compact pair list + CSR neighbor intersections for ATM, with strict independent reference tests and a small-source F32-vs-compensated A/B. Preserve a dense compatibility route for small or unusually dense cells.
2. CPU `Eeq2019State::new_fast`: guarded Cholesky with full KKT residual and explicit direct LU fallback, plus acceptance over polar, charged, metal and near-singular fixtures. Keep the legacy direct solver available to preserve binary reference behavior.
3. Matrix-free periodic EEQ reciprocal structure-factor matvec, retaining exact real-space geometry bounds. Benchmark convergence/preconditioning before removing dense factorization.
4. GPU projected-CG reduction and numerical instrumentation, and combined terminal readback. Prefer workload measurements over unconditional kernel merging.
5. CPU projected-CG contiguous matvec packing, pair-derivative reuse and limited 4-core parallel pair evaluation where determinism/timing benefits are measured.

All proposed approximate fast-multipole or hierarchical far-field strategies must carry explicit error bounds and derivative checks. Pure exact Fourier factorization and finite-cutoff spatial enumeration already preserve the modeled Hamiltonian.

## Boundaries and reproducibility

The review uses Apple M4 Max/Metal; molecular grids and cutoffs from `crates/dftd4/examples/d4_expanded_cost.rs`. CPU concurrency was limited to at most four via `cargo -j 4` plus `RAYON_NUM_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `VECLIB_MAXIMUM_THREADS` set to 4. Hardware GPU tests were serialized. A/B/B/A timing compares frozen optimized executable bytes; exact binary SHA values and raw process results are recorded under `target/d4-eeq-gpu-20261014/`.

Core sources reviewed: `src/charges/{periodic,projected,response,schur}.rs`, `src/charges.rs`, `src/webgpu/{eeq_gpu,eeq,pass}.rs`, `src/shaders/{eeq2019,standalone,gxtb_response_d4_factors,gxtb_response_d4_geometry}.wgsl`. The 2026-10-14 D4 deduplication review and prior independent periodic EEQ report document earlier changes and known precision limits.

Current production changes for this review: exact Ewald half-space reciprocal symmetry, exact per-pair real-space image enumeration, an explicit skew image-set acceptance test, and resident EEQ `erf` value reuse. The CPU solver review example is diagnostic-only. The default CPU LU selector, molecular GPU charge model, numerical cutoffs, and D4 dispersion formulas remain unchanged.

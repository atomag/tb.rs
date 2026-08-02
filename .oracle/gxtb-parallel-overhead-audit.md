# Review result

The weak caffeine6 scaling is not caused by one defective thread switch. It is the combined result of:

1. A KFOCK contraction graph in which only the large matrix products scale; shell/source construction, packing, matrix allocation, cache matching, and final lowering remain serial or memory-bound.
2. A pure-Rust generalized eigensolver whose dominant `DSYTRD`/tridiagonal/`DORMTR` work is almost unchanged by `TB_THREADS`.
3. GEMM tasks that are too small or fragmented to amortize per-region synchronization and per-worker packing. The lower-triangle backend compounds this by issuing many separate prefix GEMMs.
4. Some (O(n_{\mathrm{AO}}^2)) repeated work, but no single small repeated-work deletion large enough to explain or repair the end-to-end gap.

I did not find a small, source-authorized performance patch that could be adopted safely. In particular, lowering the GEMM threshold would be host-specific, and the two substantive fixes—restructuring the KFOCK contraction graph and parallelizing the pure-Rust tridiagonal reduction—have materially larger numerical and implementation surfaces.

I did find two remaining silent-failure paths not covered by the recent cleanup. I patched those:

* D4 no longer converts a missing or incorrectly sized atomic-charge channel to zero, truncates a short potential buffer, or silently rebuilds malformed geometry-index caches.
* Failure to create a persistent algebra worker no longer silently reduces the worker cohort.

The patch changes no g-xTB/GFN2 equation, coefficient, damping function, selector, scientific wiring, thread-control surface, or external-library dependency.

The requested `TB_THREADS=11` command was executed, but this host exposes a four-CPU cgroup quota. Rust therefore capped the persistent cohort at four workers. A genuine eleven-worker acceptance run remains blocked by the environment.

## 1. Archive inventory and reproducibility boundary

The archive contains 5,511 entries: 4,684 files and 827 directories, with 75,050,088 bytes uncompressed. It has one repository root, `ctb-rs`, and no symlink entries.

The buildable context is complete for the prescribed offline workflow:

* `Cargo.toml`, `Cargo.lock`, and `.cargo/config.toml`
* lockfile-matched `vendor/`
* workspace crates `mctc`, `dftd4`, `hdf5-lite`, `tb`, `stda`, `algebra`, and `app`
* CLI source
* unit and integration tests and fixtures
* caffeine6, caffeine8, and caffeine12 inputs
* performance scripts and design notes
* checked-in `ref/tblite` material
* `AGENTS.md` and `SOURCE_RELEASE.md`

The archive intentionally omits `.git`, build outputs, caches, temporary experiments, reports, external reference repositories, papers, captures, crash logs, and credentials. Consequently:

* There is no missing context for the stated offline build, tests, or normal caffeine execution.
* There is no Git history or dirty-tree metadata with which to reconstruct the exact earlier 89.4 ms versus 94.7 ms KFOCK experiment.
* There are no prior performance captures to use as a machine-local baseline.
* An external `xtb` comparison was not part of this verification.
* The original unrelated snapshot state was preserved; only two files were changed.

There is one material toolchain mismatch. `SOURCE_RELEASE.md` records verification with:

```text
rustc 1.98.0-nightly (f20a92ec0 2026-06-07)
cargo 1.98.0-nightly (0b1123a48 2026-06-01)
macOS 27.0 arm64
```

The supplied portable toolchain is:

```text
rustc 1.97.0-nightly (507271bc1 2026-05-17)
cargo 1.97.0-nightly (2026-05-15)
LLVM 22.1.4
Linux x86_64
```

Compiler-sensitive optimization results must therefore be reconfirmed with the release toolchain.

The execution host was Debian 13 on an Intel Xeon Platinum 8370C. The affinity mask contained five CPUs, but cgroup `cpu.max` was `400000 100000`, or four CPU equivalents. Rust reported an available parallelism/cohort capacity of four. `perf` and `numactl` were unavailable, so hardware-counter attribution of LLC misses, memory bandwidth, cache-to-cache transfers, and NUMA effects was blocked.

## 2. Reproduced build and test results

The prescribed release build passed:

```sh
CARGO_NET_OFFLINE=true \
cargo build --locked --offline --release -p tb-cli --bin tb
```

Result:

```text
Finished `release` profile
elapsed: 1m43s
```

The baseline release binary was preserved as:

```text
/mnt/data/ctb_review/tb_baseline
size:   9,055,824 bytes
SHA256: bf84d8ad429b629f703b3f711bfc20d9a55bc39fcbbe78be34165751b4071180
```

The prescribed pre-patch tests passed:

| Command                                          |                                   Result |
| ------------------------------------------------ | ---------------------------------------: |
| `cargo test --locked --offline -p algebra --lib` | 435 passed, 0 failed, 1 ignored; 44.31 s |
| `cargo test --locked --offline -p dftd4 --lib`   |              41 passed, 0 failed; 0.02 s |
| `cargo test --locked --offline -p tb --lib`      |         1,211 passed, 0 failed; 210.78 s |

These reproduce the archive’s recorded pass counts. The absolute caffeine timings do not reproduce the archived Apple timing because the CPU, operating system, compiler revision, architecture, quota, and executable format differ.

## 3. Actual caffeine6 call path

The normal production path is:

```text
app/src/main.rs
  Commands::Energy
  → run_singlepoint

crates/tb/src/xtb/execution.rs
  execute_xtb_singlepoint

crates/tb/src/xtb/singlepoint.rs
  xtb_singlepoint_with_runtime_impl
  → prepare_singlepoint_runtime
  → prepare_classical_prescf
  → run_scf_with_temperature_annealing
  → run_scf

crates/tb/src/scf/driver.rs
  run_prepared_coulomb_scf
```

`PreparedSinglepointScfState::prepare` in `crates/tb/src/scf/runtime.rs` creates the basis-, overlap-, integral-, exchange-, D4-, and model-side prepared state before entering the SCF loop. The g-xTB basis/integral and KFOCK parameter topology are therefore not reconstructed in every macrocycle.

The normal macrocycle in `crates/tb/src/scf/driver.rs` performs, in order:

1. Fock construction, including the dense exchange contribution.
2. Generalized symmetric eigensolve.
3. Occupation and density construction.
4. Mulliken charge/channel refresh.
5. Accepted-density energy evaluation, including KFOCK and D4.

The important KFOCK detail is that its accepted-density energy call also constructs the AO cache required by the next macrocycle’s Fock build:

* `GxtbMfxOfxDenseFock::energy` in
  `crates/tb/src/xtb/gxtb_exchange/dense_fock.rs`
* `GxtbMfxOfxDenseFock::add_fock` in the same file
* `GxtbKfockDenseFock::production_cache_and_scalar_response_with_nspin_and_exact_blocks` in
  `crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs`

For the released default topology, diagnostic MFX/OFX owners are inactive and recovered KFOCK is the sole dense exchange owner.

For each spin channel, `production_cache_and_scalar_response_with_nspin_and_exact_blocks` performs the following normal symmetric-density graph:

[
\begin{aligned}
A_1 &= P S,\
A_2 &= \tfrac12 S P S,\
v   &= \operatorname{colsum}!\left(A_1\circ S\right),\
X_1 &= \operatorname{product_source}(P),\
X_2 &= \operatorname{cluster1}(SP,PS),\
X_3 &= \operatorname{cluster2}!\left(\tfrac12 SPS\right),\
F_K &= X_3+
\left(X_2+\tfrac14 S,v_{\mathrm{onsite}}
+\tfrac12 S X_1\right)S
+\text{row/scatter/symmetric lowering}.
\end{aligned}
]

The accepted SCF density satisfies the established symmetry tolerance, so (SP) is normally reused as ((PS)^\mathsf T). The normal graph therefore costs approximately

[
3.5,n_{\mathrm{AO}}^3
]

multiply-adds, in addition to several (O(n_{\mathrm{AO}}^2)) traversals. For caffeine6, (n_{\mathrm{AO}}=396), giving

[
3.5(396)^3=217{,}346{,}976
]

multiply-adds, or about (4.35\times10^8) floating-point operations when one multiply-add is counted as two FLOPs.

Caffeine6 is closed-shell, so there is one spin-density channel. In an unrestricted calculation, the outer exchange loop repeats the dense products, cache storage, and energy contraction once per spin channel.

### Next-Fock cache overhead

`GxtbReleasedNextFockCache`, at `crates/tb/src/xtb/gxtb_exchange/dense_fock.rs:435–475`, retains:

* a full clone of the overlap matrix;
* one full clone of each spin-density matrix;
* shell charges;
* AO KFOCK caches;
* scalar responses.

The next `add_fock` call scans the overlap, shell charges, and every spin-density element for exact equality before accepting the cache. The cache eliminates a much larger contraction replay, but its own copy and match cost is (O(n_{\mathrm{AO}}^2 n_{\mathrm{spin}})).

Measured on caffeine6:

* cold, uncached first KFOCK Fock add: 112.939 ms;
* normal cached Fock add: median 0.768 ms;
* exact cache comparison itself: approximately 0.15 ms.

This is genuine repeated work, but it is below 0.1% of the full run and is not a priority correction.

## 4. Structured diagnosis

### Theorem

On caffeine6, the current end-to-end scaling is bounded primarily by the nearly unscaled eigensolver and by non-GEMM/packing work inside KFOCK. The persistent cohort’s fixed synchronization cost makes small GEMMs slower, but dispatch alone is not large enough to explain all of KFOCK’s effective serial fraction.

### Proof

**〈1〉1.** A diagnostic release build was made with the repository’s existing timing feature:

```sh
CARGO_TARGET_DIR=/mnt/data/ctb_review/target_diag \
CARGO_NET_OFFLINE=true \
cargo build --locked --offline --release \
  -p tb-cli --bin tb \
  --features tb/runtime-diagnostics
```

It passed in 1m45s.

The run used existing diagnostic variables only; none was added by the patch:

```sh
TB_THREADS=<N> \
TB_DEBUG_SINGLEPOINT_TIMING=1 \
TB_DEBUG_RUNTIME_TIMING=1 \
TB_DEBUG_SCF_TIMING=1 \
TB_DEBUG_GXTB_KFOCK_TIMING=1 \
TB_DEBUG_EIGEN_TIMING=1 \
TB_DEBUG_DSYEVD_TIMING=1 \
TB_DEBUG_D4_UPDATE_TIMING=1 \
/mnt/data/ctb_review/target_diag/release/tb \
  energy -m gxtb -a normal bench_data/caffeine6_dense.xyz
```

These instrumented absolute times include diagnostic overhead and are not acceptance wall times. They are useful for component proportions and speedups.

**〈1〉2.** At one thread, the 16-cycle SCF loop took 3,222.926 ms:

| Component                                |         Time | Fraction |
| ---------------------------------------- | -----------: | -------: |
| KFOCK energy cache construction          | 1,045.543 ms |   32.44% |
| KFOCK Fock add, including first cold add |   137.787 ms |    4.28% |
| Total KFOCK                              | 1,183.330 ms |   36.72% |
| Generalized eigensolve                   | 1,161.484 ms |   36.04% |
| Density construction                     |    54.126 ms |    1.68% |
| Mulliken refresh                         |    49.821 ms |    1.55% |
| All remaining work                       |   774.165 ms |   24.02% |

Thus,

[
T_1=K_1+E_1+O_1
=1183.330+1161.484+878.112
=3222.926\ \mathrm{ms}.
]

The fractions, checked symbolically, are

[
f_K=0.367160,\qquad
f_E=0.360382,\qquad
f_O=0.272458.
]

**〈1〉3.** With `TB_THREADS=11`, but an actual capacity of four:

[
K_4=842.049\ \mathrm{ms},\quad
E_4=1143.453\ \mathrm{ms},\quad
O_4=821.712\ \mathrm{ms}.
]

Therefore,

[
T_4=2807.214\ \mathrm{ms}
]

and

[
S_{\mathrm{SCF}}=\frac{T_1}{T_4}=1.148.
]

KFOCK itself reached only

[
S_K=\frac{1183.330}{842.049}=1.405,
]

while the eigensolver reached

[
S_E=\frac{1161.484}{1143.453}=1.016.
]

**〈1〉4.** Even an infinitely fast KFOCK cannot produce an end-to-end speedup larger than

[
S_{\max,K}=\frac{1}{1-f_K}=1.580.
]

An ideal four-way KFOCK with everything else serial is bounded by

[
S_{K,4}=\frac{1}{1-f_K+f_K/4}=1.380.
]

If both KFOCK and the eigensolver were ideal four-way stages, the bound would instead be

[
S_{K+E,4}
=========

# \frac{1}{f_O+(f_K+f_E)/4}

2.201.
]

The eigensolver therefore has to improve for useful whole-loop scaling beyond approximately 1.4× on caffeine6.

**〈1〉5.** Treating KFOCK’s measured 1.405× four-worker speedup with Amdahl’s law gives an effective non-scaling fraction

[
s_{\mathrm{eff}}
================

# \frac{1/S_K-1/4}{1-1/4}

0.615.
]

This 61.5% is not a claim that 61.5% of its instructions are literally serial. It combines:

* serial shell/source stages;
* output lowering;
* allocation;
* per-worker packing;
* dispatch and barriers;
* cache and memory-bandwidth contention;
* imperfect parallel occupancy.

**〈1〉6.** The detailed stable-cycle KFOCK times identify the split:

| KFOCK stage             |  1 worker | 4 workers | Speedup |
| ----------------------- | --------: | --------: | ------: |
| Main products           | 21.622 ms | 10.468 ms |   2.07× |
| Onsite fields           |  0.036 ms |  0.035 ms |   1.03× |
| `product_source`        |  6.064 ms |  5.830 ms |   1.04× |
| `cluster1`              |  6.345 ms |  6.341 ms |   1.00× |
| `cluster2`              |  5.807 ms |  5.897 ms |   0.98× |
| Final lowering/products | 21.763 ms | 12.961 ms |   1.68× |
| Total                   | 62.068 ms | 42.007 ms |   1.48× |

The three source/cluster stages alone remain approximately

[
18.216\ \mathrm{ms}\rightarrow18.069\ \mathrm{ms}.
]

**〈1〉7.** Density construction is not the present primary limiter. The recent backend routing reduced it from 54.126 ms to 33.920 ms, or 1.60×. On larger replicas it reached about 2×. The requested recent density/X work should not be redone.

**〈1〉8.** D4 is also not a per-cycle dominant limiter after the recent reference-weight caching. An accepted-density energy evaluation prepares the charge derivative tensors, and the following potential evaluation reuses them. I observed one cold potential operation of approximately 20.99 ms and subsequent cached operations around 0.004–0.005 ms.

Two separate geometry/reference updates do occur before SCF—one for the SCF owner and one for the classical owner—at approximately 36.6 ms and 39.2 ms. This is once per singlepoint, not once per SCF cycle.

**〈1〉9.** Hence the measured weak scaling follows from the source structure and the component timings, rather than from a missing thread setting. ∎

## 5. Why the parallel GEMM route can lose

The relevant implementation is:

* `crates/algebra/src/threading.rs`
* `crates/algebra/src/parallel.rs`
* `crates/algebra/src/parallel/cohort.rs`
* `crates/algebra/src/blas_backend/gemm_parallel.rs`
* `crates/algebra/src/blas_backend/gemm_lower_parallel.rs`

`TB_THREADS` is the only runtime thread control. `gemm_thread_count` limits it by the persistent cohort capacity and forces nested cohort work to remain serial.

The full GEMM route partitions the output (M\times N), never the reduction dimension (K). The source thresholds are:

```text
MIN_TOTAL_WORK = 900,000
WORK_PER_WORKER = 300,000
row grain       = 8
column grain    = 16
```

A column grain of 16 `f64` values is 128 bytes, which also reduces cache-line sharing at tile boundaries.

The persistent cohort has no work queue or work stealing. A parallel region:

1. reserves the cohort;
2. publishes a fixed set of pieces;
3. wakes helpers through condition variables;
4. runs piece zero on the caller;
5. waits for completion;
6. releases the reservation.

Nested work and a failed cohort reservation execute serially by design. Prior to the patch, a helper-thread creation failure also silently reduced the cohort; that was not an acceptable fallback and was corrected.

The backend source explicitly notes that each worker invokes `matrixmultiply` with its own packing allocations because no persistent packing scratch is shared.

### Measured crossover

The existing ignored crossover test was run in release mode:

```sh
CARGO_NET_OFFLINE=true \
cargo test --locked --offline --release -p algebra \
  -- --ignored --nocapture gemm_crossover
```

It passed. Representative results at a four-worker capacity were:

| Shape                   |      Serial | Four-worker speedup | Parallel time | Gap from ideal four-way |
| ----------------------- | ----------: | ------------------: | ------------: | ----------------------: |
| (64\times64\times32)    |     10.8 µs |               0.19× |       56.8 µs |                 54.1 µs |
| (96\times96\times48)    |     32.9 µs |               0.49× |       67.1 µs |                 58.9 µs |
| (128\times128\times64)  |     73.7 µs |               1.02× |       72.3 µs |                 53.8 µs |
| (200\times200\times100) |    285.9 µs |               1.64× |      174.3 µs |                102.8 µs |
| (320\times320\times160) |  1,098.2 µs |               2.36× |      465.3 µs |                190.8 µs |
| (396\times667\times396) |  7,251.5 µs |               2.18× |    3,326.4 µs |              1,513.5 µs |
| (792^3)                 | 32,753.6 µs |               3.46× |    9,466.4 µs |              1,278.0 µs |

This provides two bounds:

* Fixed publish/wakeup/completion plus small-task packing costs are approximately 50–60 µs for tiny products.
* At production-sized shapes, the remaining nonideal cost is no longer just the fixed barrier. Repacking, memory traffic, and imperfect execution overlap contribute another 1.3–1.5 ms.

### Lower-triangle fragmentation

`gemm_lower_parallel.rs` divides the result into 32-row bands. Each band invokes a separate `general_mat_mul` over its required prefix. This preserves the lower-triangle operation count but repeatedly enters the packed GEMM path.

For four LPT-balanced workers, the computed maximum-load/ideal-load ratios are:

[
\begin{array}{c|c}
n & \text{max load}/\text{ideal load}\
\hline
396 & 1.0475\
528 & 1.0052\
792 & 1.0045
\end{array}
]

Thus load imbalance is bounded at about 4.75% on caffeine6 and below 1% on the larger replicas. It is not the main problem.

The aggregate logical right-hand operand prefixes seen across all lower bands are:

| (n) | Aggregate prefixes | One full matrix |  Ratio |
| --: | -----------------: | --------------: | -----: |
| 396 |           8.74 MiB |       1.196 MiB |  7.30× |
| 528 |          19.66 MiB |       2.127 MiB |  9.24× |
| 792 |          62.79 MiB |       4.786 MiB | 13.12× |

This is a logical operand-footprint bound, not a hardware-counter measurement of actual bytes fetched. It nevertheless explains why band-by-band packing becomes increasingly unattractive: the triangular arithmetic saving is partially exchanged for repeated prefix packing and cache traffic.

### Cache, bandwidth, and false sharing

At (n=396), one dense `f64` matrix is about 1.196 MiB. Several KFOCK intermediates coexist, and each worker may create packing storage. The graph therefore stops behaving as a cache-resident sequence even though an individual matrix is modest.

Memory bandwidth and LLC pressure are probable contributors, but could not be quantified without counters. This remains a hypothesis.

False sharing is not supported as a material explanation:

* full GEMM normally assigns disjoint row regions;
* column partitions use 128-byte grains;
* lower-triangle work uses 32-row bands;
* only worker-boundary lines can be shared.

The source layout actively limits false sharing, and no counter evidence contradicts that.

### Relation to the reported 89.4 ms versus 94.7 ms result

That exact historical comparison cannot be recreated from this archive because `.git`, the prior executable, and the pre-change tree are absent. The present archive on this host shows some KFOCK benefit at four workers.

The reported loss is nevertheless consistent with the current mechanism: for a contraction decomposed into small or band-fragmented GEMMs, approximately 50–60 µs per region, repeated packing, and serial source/lowering stages can exceed the arithmetic saved. Raising the number of workers does not improve those serial stages and increases packing and wakeup traffic.

## 6. Eigensolver limitation

The generalized eigensolver is implemented in:

* `crates/algebra/src/lapack/sygvd.rs`
* `crates/algebra/src/lapack/dsyevd.rs`

The overlap factorization/inverse state is reusable. Congruence reduction and eigenvector back-transformation use blocked GEMMs, but `dsyevd` still contains the sequentially dependent symmetric tridiagonal reduction and associated transformations.

For caffeine6, the median per-solve breakdown was:

| Stage                            |  1 worker | 4 workers |
| -------------------------------- | --------: | --------: |
| Generalized congruence reduction |  5.847 ms |  3.844 ms |
| `DSYEVD`                         | 60.905 ms | 62.948 ms |
| Back-transformation              |  3.408 ms |  1.930 ms |

Inside `DSYEVD`:

| Stage                  |  1 worker | 4 workers |
| ---------------------- | --------: | --------: |
| `DSYTRD`               | 30.743 ms | 30.820 ms |
| Tridiagonal eigensolve | 20.524 ms | 20.744 ms |
| `DORMTR`               |  9.209 ms | 10.869 ms |

The parallel GEMMs around the solve improve, but the core eigensolver is effectively flat.

A range-selected solver is not a simple correction here. Caffeine6 requires 222 vectors out of 396, and caffeine12 requires 444 out of 792—more than half the spectrum. The source already chooses the full divide-and-conquer path when a majority of vectors is requested because it is cheaper than subset recovery. In addition, the g-xTB range-I path is intentionally disabled in `crates/tb/src/scf/driver.rs`.

The clean performance target is therefore the pure-Rust blocked `DSYTRD`/`DORMTR` implementation, not an external LAPACK backend and not a second thread pool.

## 7. Larger replicated systems

One instrumented run per configuration was made for caffeine8 and caffeine12. These are diagnostic checks, not five-run acceptance benchmarks.

| System     | AOs | Iterations |                  Energy | Instrumented wall, 1 worker | Instrumented wall, 4 workers |
| ---------- | --: | ---------: | ----------------------: | --------------------------: | ---------------------------: |
| caffeine8  | 528 |         16 | (-5427.889112229190) Ha |                      6.24 s |                       5.47 s |
| caffeine12 | 792 |         17 | (-8141.820060058615) Ha |                     16.73 s |                      14.11 s |

Component scaling:

| System     | KFOCK energy | KFOCK add | Density | Eigensolver |
| ---------- | -----------: | --------: | ------: | ----------: |
| caffeine8  |        1.70× |     1.41× |   2.10× |       1.08× |
| caffeine12 |        1.99× |     1.42× |   1.95× |       1.13× |

This confirms the user’s scaling observation. The useful (O(n^3)) matrix work becomes large enough to amortize dispatch and packing, while the eigensolver remains the dominant weakly scaling term. Larger replicas therefore move closer to the performance of a mature implementation even though the asymptotic eigensolver limitation remains.

## 8. Ranked algorithm-level improvements

These gains are engineering estimates derived from the measured fractions and ceilings. They are not measured claims.

| Rank | Change                                                                                                                                                     |                            Expected end-to-end range | Surface     | Numerical risk                                                     | RSS cost                                           | Useful range                          |
| ---: | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------: | ----------- | ------------------------------------------------------------------ | -------------------------------------------------- | ------------------------------------- |
|    1 | Replace repeated lower-band GEMM packing with a dedicated packed-lower traversal; retain/reuse RHS panels; fuse compatible final KFOCK lowering traversals |                         caffeine6 4–8%; larger 8–15% | Medium–high | Low–medium if (K)-order and reflection order are preserved         | A few MiB to (O(n^2)), depending on scratch design | Approximately (n_{\mathrm{AO}}\ge300) |
|    2 | Improve the pure-Rust blocked `DSYTRD` and `DORMTR`: larger trailing updates, batched reflector application, deterministic cohort parallelism              |                       caffeine6 5–12%; larger 10–20% | High        | High; Householder signs/order and eigenvector parity are sensitive | Low–moderate panel scratch                         | Approximately (n_{\mathrm{AO}}\ge300) |
|    3 | Share an accepted-density (P S)/support-graph object between Mulliken/projector work and KFOCK rather than rescanning AO support and matrices              | 1–3% on caffeine6, increasing as (O(n^2)) work grows | Medium      | Medium because accumulation order must remain pinned               | Low–moderate                                       | Broad                                 |
|    4 | Share only immutable D4 geometry/reference state between the SCF and classical owners while retaining separate charge/derivative ownership                 |                              About 0.8% on this host | Medium      | Low arithmetic risk; medium ownership/wiring risk                  | Neutral or lower                                   | Small and medium systems              |
|    5 | Add shape-aware batching and persistent packing scratch to the existing algebra cohort, controlled only by `TB_THREADS`                                    |                1–4% where many medium products occur | Medium      | Low if reduction order is unchanged                                | Per-worker scratch                                 | Medium products                       |
|    6 | Replace the KFOCK cache matrix equality scan with an accepted-density generation token                                                                     |                 Below 0.1% in caffeine6 measurements | Low         | Low                                                                | Neutral                                            | Not a current priority                |

Fine-grained tiling alone should not be the first change. The current evidence favors raising useful work per packing/dispatch and eliminating repeated traversals.

## 9. Correctness audit

### Exact density/channel invariants

`Wavefunction::update_density` in `crates/tb/src/wavefunction/type.rs` now requires:

* `nspin` to be one or two;
* exact coefficient and density shapes;
* exact occupation-vector lengths;
* exact active occupied prefixes.

These invariants match the project’s restricted/unrestricted wavefunction representation. I found no valid production state rejected by them.

The checks are standard `assert!` operations and therefore remain active in release mode, but they occur once per density update or once per spin—not in the cubic inner multiplication loop. Their cost is immaterial relative to the measured 2–4 ms density GEMMs per cycle.

No materially hot normal-energy assertion was found. A bound assertion in the TRAH response path is inside shell processing, but that path is not exercised by the normal caffeine energy calculation.

### Remaining malformed-state risks

The following risks remain after the patch:

1. `refresh_mulliken_channels_from_integrals_precomputed` in `crates/tb/src/wavefunction/type.rs` still uses minimum channel counts and skips non-square or mismatched optional integral channels. The function is generic and supports optional multipole layouts, so changing it globally without method-specific construction evidence could reject a legitimate generic caller. The production g-xTB/GFN2 prepared state should instead validate its exact required channel layout once before entering the SCF loop.

2. Some D4 reference loops still use:

   ```rust
   model.get_ref_count(izp).min(mref)
   ```

   This is normally tautological, but it would truncate a corrupt model table. The proper correction is a constructor-time invariant that every reference count is bounded by `mref`, followed by direct iteration.

3. The default `Dispersion::get_potential_into` in `crates/tb/src/disp/type.rs` still uses minimum-length behavior for generic implementations. D4 overrides that method and is exact after this patch, so this does not affect the scoped D4 production path.

4. Cohort reservation contention and nested cohort work execute serially. That behavior is documented scheduling rather than substitution of malformed scientific state. Worker creation failure, however, was silent and has been corrected.

### Patched D4 fallbacks

The supplied GFN2 SI derives the D4 Fock contribution from an atomwise charge-dependent potential,

[
F^{D4}_{\kappa\lambda}
======================

\frac12 S_{\kappa\lambda}(d_A+d_B),
\qquad \kappa\in A,\ \lambda\in B.
]

It does not define a scientific branch in which a missing charge channel is silently interpreted as an all-zero charge vector or a short potential vector is accepted. Rejecting those malformed states is therefore formula-preserving.

## 10. Implemented patch

Changed files:

```text
crates/tb/src/disp/d4.rs
crates/algebra/src/parallel/cohort.rs
```

No other repository files were modified.

The patch applies cleanly against the extracted original snapshot:

```text
git apply --check ctb_scaling_review.patch
exit status: 0
```

[Download the reviewed patch](sandbox:/mnt/data/ctb_review/ctb_scaling_review.patch)

Repository-relative unified diff:

```diff
--- a/crates/tb/src/disp/d4.rs
+++ b/crates/tb/src/disp/d4.rs
@@ -1915,13 +1915,7 @@
                     "D4S-rev dense dispersion matrix cache not available after update".to_string(),
                 )
             })?;
-            let fallback_indices;
-            let element_indices = if d4_cache.element_indices.len() == nat {
-                d4_cache.element_indices.as_slice()
-            } else {
-                fallback_indices = model.element_indices(structure);
-                fallback_indices.as_slice()
-            };
+            let element_indices = cached_element_indices(d4_cache, nat)?;

             for iat in 0..nat {
                 let izp = element_indices[iat];
@@ -3167,18 +3161,52 @@
     diagnostic_env_var_os!("TB_DEBUG_D4_DERIV").is_some()
 }

-fn wavefunction_charge_slice<'a>(wavefunction: &'a Wavefunction, nat: usize) -> Cow<'a, [Real]> {
-    let Some(qat) = wavefunction.qat.first() else {
-        return Cow::Owned(vec![0.0; nat]);
-    };
+fn wavefunction_charge_slice<'a>(
+    wavefunction: &'a Wavefunction,
+    nat: usize,
+) -> Result<Cow<'a, [Real]>> {
+    let qat = wavefunction.qat.first().ok_or_else(|| {
+        Error::InvalidInput(
+            "D4 dispersion requires an atomic-charge channel in the wavefunction".to_string(),
+        )
+    })?;
     if qat.len() != nat {
-        return Cow::Owned(vec![0.0; nat]);
+        return Err(Error::InvalidInput(format!(
+            "D4 atomic-charge channel has {} entries, expected {nat}",
+            qat.len()
+        )));
     }
     if let Some(slice) = qat.as_slice_memory_order() {
-        Cow::Borrowed(slice)
+        Ok(Cow::Borrowed(slice))
     } else {
-        Cow::Owned(qat.iter().copied().collect())
-    }
+        Ok(Cow::Owned(qat.iter().copied().collect()))
+    }
+}
+
+fn cached_element_indices(
+    d4_cache: &DispersionCache,
+    nat: usize,
+) -> Result<&[usize]> {
+    if d4_cache.element_indices.len() != nat {
+        return Err(Error::InvalidInput(format!(
+            "D4 element-index cache has {} entries, expected {nat}",
+            d4_cache.element_indices.len()
+        )));
+    }
+    Ok(d4_cache.element_indices.as_slice())
+}
+
+fn cached_species_atoms(
+    d4_cache: &DispersionCache,
+    nspecies: usize,
+) -> Result<&[Vec<usize>]> {
+    if d4_cache.species_atoms.len() != nspecies {
+        return Err(Error::InvalidInput(format!(
+            "D4 species cache has {} entries, expected {nspecies}",
+            d4_cache.species_atoms.len()
+        )));
+    }
+    Ok(d4_cache.species_atoms.as_slice())
 }

 fn d2zeta_dq2(a: Real, c: Real, qref: Real, qmod: Real) -> Real {
@@ -3344,7 +3372,7 @@
         let model = self.model.as_model();
         let mref = model.get_max_ref();
         let ncoup = model.ncoup();
-        let q = wavefunction_charge_slice(wavefunction, nat);
+        let q = wavefunction_charge_slice(wavefunction, nat)?;
         // SCF asks for the accepted-density energy before it asks for that
         // density's next potential. Build charge derivatives here so both
         // scalars can share one D4 tensor traversal.
@@ -3397,13 +3425,7 @@
             .dgwdq
             .as_ref()
             .expect("D4 cache allocation must provide dgwdq");
-        let fallback_indices;
-        let element_indices = if d4_cache.element_indices.len() == nat {
-            d4_cache.element_indices.as_slice()
-        } else {
-            fallback_indices = model.element_indices(structure);
-            fallback_indices.as_slice()
-        };
+        let element_indices = cached_element_indices(d4_cache, nat)?;
         if d4_cache.active_dispersion_partners.len() != nat {
             return Err(Error::InvalidInput(format!(
                 "D4 multi-coupling active-pair cache has {} rows, expected {nat}",
@@ -3449,7 +3471,7 @@
         let model = self.model.as_model();
         let mref = model.get_max_ref();
         let ncoup = model.ncoup();
-        let q = wavefunction_charge_slice(wavefunction, nat);
+        let q = wavefunction_charge_slice(wavefunction, nat)?;
         d4_cache.ensure_weight_state(model, structure, q.as_ref(), false);

         let mut energies = Array1::zeros(nat);
@@ -3483,13 +3505,7 @@
         let dispmat = d4_cache.dispmat.as_ref().ok_or_else(|| {
             Error::InvalidInput("D4 dispersion matrix cache not available after update".to_string())
         })?;
-        let fallback_indices;
-        let element_indices = if d4_cache.element_indices.len() == nat {
-            d4_cache.element_indices.as_slice()
-        } else {
-            fallback_indices = model.element_indices(structure);
-            fallback_indices.as_slice()
-        };
+        let element_indices = cached_element_indices(d4_cache, nat)?;
         if d4_cache.active_dispersion_partners.len() != nat {
             return Err(Error::InvalidInput(format!(
                 "D4 multi-coupling active-pair cache has {} rows, expected {nat}",
@@ -3543,7 +3559,7 @@
         }

         let d4_cache = self.require_cache(cache)?;
-        let q = wavefunction_charge_slice(wavefunction, nat);
+        let q = wavefunction_charge_slice(wavefunction, nat)?;
         let model = self.model.as_model();
         d4_cache.ensure_q_state(model, structure, q.as_ref());
         let (c6, dc6dcn, dc6dq) = d4_cache.get_cached_state();
@@ -3691,8 +3707,13 @@
         potential: &mut Array1<Real>,
     ) -> Result<bool> {
         let nat = structure.natoms;
-        let active_nat = nat.min(potential.len());
-        if active_nat < 2 {
+        if potential.len() != nat {
+            return Err(Error::InvalidInput(format!(
+                "D4 response potential has {} entries, expected {nat}",
+                potential.len()
+            )));
+        }
+        if nat < 2 {
             return Ok(true);
         }

@@ -3710,8 +3731,8 @@
             ));
         }

-        let q = wavefunction_charge_slice(base_wavefunction, nat);
-        let dq = wavefunction_charge_slice(response_wavefunction, nat);
+        let q = wavefunction_charge_slice(base_wavefunction, nat)?;
+        let dq = wavefunction_charge_slice(response_wavefunction, nat)?;
         let q = q.as_ref();
         let dq = dq.as_ref();
         d4_cache.ensure_weight_state(model, structure, q, true);
@@ -3721,21 +3742,8 @@
         }

         let mref = model.get_max_ref();
-        let fallback_indices;
-        let element_indices = if d4_cache.element_indices.len() == nat {
-            d4_cache.element_indices.as_slice()
-        } else {
-            fallback_indices = model.element_indices(structure);
-            fallback_indices.as_slice()
-        };
-        let fallback_species_atoms;
-        let species_atoms = if d4_cache.species_atoms.len() == model.unique_vec.len() {
-            d4_cache.species_atoms.as_slice()
-        } else {
-            fallback_species_atoms =
-                species_atoms_for_indices(element_indices, model.unique_vec.len());
-            fallback_species_atoms.as_slice()
-        };
+        let element_indices = cached_element_indices(d4_cache, nat)?;
+        let species_atoms = cached_species_atoms(d4_cache, model.unique_vec.len())?;

         let gwvec = d4_cache
             .gwvec
@@ -3788,7 +3796,7 @@
             dvvec.view_mut(),
         );

-        for iat in 0..active_nat {
+        for iat in 0..nat {
             let izp = element_indices[iat];
             for iref in 0..model.get_ref_count(izp).min(mref) {
                 potential[iat] += dvvec[[iref, iat]] * dgwdq[[iref, iat, 0]]
@@ -3806,7 +3814,13 @@
         wavefunction: &Wavefunction,
         potential: &mut Array1<Real>,
     ) -> Result<()> {
-        let nat = structure.natoms.min(potential.len());
+        let nat = structure.natoms;
+        if potential.len() != nat {
+            return Err(Error::InvalidInput(format!(
+                "D4 atom potential has {} entries, expected {nat}",
+                potential.len()
+            )));
+        }
         if nat < 2 {
             return Ok(());
         }
@@ -3815,7 +3829,7 @@
         let model = self.model.as_model();
         let mref = model.get_max_ref();
         let ncoup = model.ncoup();
-        let q = wavefunction_charge_slice(wavefunction, structure.natoms);
+        let q = wavefunction_charge_slice(wavefunction, structure.natoms)?;

         // First check that the geometry-side dispersion storage exists and
         // compute weight references if needed.
@@ -3836,12 +3850,16 @@

         d4_cache.ensure_weight_state(model, structure, q.as_ref(), true);
         if let Some(cached_potential) = d4_cache.cached_scf_potential.as_ref() {
-            if cached_potential.len() >= nat {
-                for iat in 0..nat {
-                    potential[iat] += cached_potential[iat];
-                }
-                return Ok(());
-            }
+            if cached_potential.len() != nat {
+                return Err(Error::InvalidInput(format!(
+                    "D4 cached atom potential has {} entries, expected {nat}",
+                    cached_potential.len()
+                )));
+            }
+            for iat in 0..nat {
+                potential[iat] += cached_potential[iat];
+            }
+            return Ok(());
         }
         // Now cache is guaranteed to have valid gwvec, gwdcn, dgwdq.
         if ncoup > 1 {
@@ -3854,13 +3872,7 @@
                 .as_ref()
                 .expect("D4 cache allocation must provide dgwdq");
             let dispmat = d4_cache.dispmat.as_ref().expect("dispmat must exist");
-            let fallback_indices;
-            let element_indices = if d4_cache.element_indices.len() == structure.natoms {
-                d4_cache.element_indices.as_slice()
-            } else {
-                fallback_indices = model.element_indices(structure);
-                fallback_indices.as_slice()
-            };
+            let element_indices = cached_element_indices(d4_cache, structure.natoms)?;
             if d4_cache.active_dispersion_partners.len() != structure.natoms {
                 return Err(Error::InvalidInput(format!(
                     "D4 multi-coupling active-pair cache has {} rows, expected {}",
@@ -3965,6 +3977,82 @@
     use super::*;
     use mctc::io::Element;
     use nalgebra::Point3;
+
+    #[test]
+    fn test_d4_rejects_missing_or_wrong_length_atomic_charge_channel() {
+        let mut missing = Wavefunction::default();
+        missing.qat.clear();
+        let missing_error = wavefunction_charge_slice(&missing, 3).unwrap_err();
+        assert!(
+            missing_error
+                .to_string()
+                .contains("requires an atomic-charge channel"),
+            "unexpected missing-channel error: {missing_error}"
+        );
+
+        let mut wrong_length = Wavefunction::default();
+        wrong_length.qat = vec![Array1::from_vec(vec![0.0, 0.0])];
+        let length_error = wavefunction_charge_slice(&wrong_length, 3).unwrap_err();
+        assert!(
+            length_error
+                .to_string()
+                .contains("has 2 entries, expected 3"),
+            "unexpected wrong-length error: {length_error}"
+        );
+    }
+
+    #[test]
+    fn test_d4_rejects_malformed_geometry_index_caches() {
+        let cache = DispersionCache::new(3);
+        let element_error = cached_element_indices(&cache, 3).unwrap_err();
+        assert!(
+            element_error
+                .to_string()
+                .contains("element-index cache has 0 entries, expected 3"),
+            "unexpected element-index cache error: {element_error}"
+        );
+        let species_error = cached_species_atoms(&cache, 2).unwrap_err();
+        assert!(
+            species_error
+                .to_string()
+                .contains("species cache has 0 entries, expected 2"),
+            "unexpected species cache error: {species_error}"
+        );
+    }
+
+    #[test]
+    fn test_d4_rejects_truncated_atom_potential_buffer() {
+        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
+        let positions = vec![
+            Point3::new(0.0, 0.0, 0.0),
+            Point3::new(0.96, 0.0, 0.0),
+            Point3::new(-0.24, 0.93, 0.0),
+        ];
+        let structure = Structure::new(elements, positions).unwrap();
+        let d4 = D4Dispersion::from_gfn2(&structure);
+        let ctx = Context::default();
+        let mut cache = ContainerCache::new();
+        d4.update_with_cache(&structure, &mut cache).unwrap();
+
+        let mut wavefunction = Wavefunction::default();
+        wavefunction.qat = vec![Array1::from_vec(vec![-0.5, 0.25, 0.25])];
+        let mut truncated = Array1::zeros(2);
+        let error = d4
+            .get_potential_into(
+                &ctx,
+                &structure,
+                &mut cache,
+                &wavefunction,
+                &mut truncated,
+            )
+            .unwrap_err();
+        assert!(
+            error
+                .to_string()
+                .contains("D4 atom potential has 2 entries, expected 3"),
+            "unexpected truncated-potential error: {error}"
+        );
+    }

     #[test]
     fn test_d4_new() {
--- a/crates/algebra/src/parallel/cohort.rs
+++ b/crates/algebra/src/parallel/cohort.rs
@@ -112,14 +112,12 @@
     fn spawn_helpers(&'static self) {
         let mut started = 0usize;
         for index in 1..self.capacity {
-            let spawned = std::thread::Builder::new()
+            std::thread::Builder::new()
                 .name(format!("tb-algebra-{index}"))
-                .spawn(move || self.helper_loop(index));
-            if spawned.is_err() {
-                // Fewer helpers than requested simply means `run` runs the
-                // remaining pieces on the calling thread.
-                break;
-            }
+                .spawn(move || self.helper_loop(index))
+                .unwrap_or_else(|error| {
+                    panic!("failed to spawn persistent algebra worker {index}: {error}")
+                });
             started += 1;
         }
         self.helpers.store(started, Ordering::Relaxed);
```

## 11. Post-patch build and tests

The three focused malformed-state tests passed:

```sh
CARGO_NET_OFFLINE=true \
cargo test --locked --offline -p tb --lib \
  test_d4_rejects -- --nocapture
```

Result:

```text
3 passed
0 failed
1,211 filtered out
17.57 s
```

The exact release build was then repeated:

```sh
CARGO_NET_OFFLINE=true \
cargo build --locked --offline --release -p tb-cli --bin tb
```

Result:

```text
Finished `release` profile
elapsed: 1m11s
```

Patched binary:

```text
/mnt/data/ctb_review/tb_patched
size:   9,067,288 bytes
SHA256: 034096ba82faae340b1c1769e85b7e934f47a2a28e43d956b0925f87ffbdea71
```

The exact prescribed test commands were repeated:

| Command                                          |                        Post-patch result |
| ------------------------------------------------ | ---------------------------------------: |
| `cargo test --locked --offline -p algebra --lib` | 435 passed, 0 failed, 1 ignored; 47.40 s |
| `cargo test --locked --offline -p dftd4 --lib`   |              41 passed, 0 failed; 0.02 s |
| `cargo test --locked --offline -p tb --lib`      |         1,214 passed, 0 failed; 213.80 s |

The increase from 1,211 to 1,214 TB tests is exactly the three new D4 invariant tests.

The portable toolchain did not contain `rustfmt`, so a formatter invocation was not available. The release compiler accepted the formatting, and all tests passed.

## 12. Interleaved release A/B benchmark

Baseline and patched binaries were built with the same compiler, release profile, lockfile, vendored source, and runtime environment.

Each binary/thread configuration received one warmup. Five measured runs were then alternated between baseline and patched binaries. Each run used:

```sh
TB_THREADS=<1-or-11> \
/usr/bin/time -v -o <time-file> \
  /mnt/data/ctb_review/<tb_baseline-or-tb_patched> \
  energy -m gxtb -a normal \
  bench_data/caffeine6_dense.xyz
```

Results:

| Binary   | Requested `TB_THREADS` | Effective capacity | Measured wall times            | Median wall | Median of per-run peak RSS |
| -------- | ---------------------: | -----------------: | ------------------------------ | ----------: | -------------------------: |
| Baseline |                      1 |                  1 | 4.29, 4.46, 4.45, 4.51, 4.51 s |      4.46 s |                 118.04 MiB |
| Patched  |                      1 |                  1 | 4.29, 4.63, 4.31, 4.57, 4.49 s |      4.49 s |                 117.37 MiB |
| Baseline |                     11 |                  4 | 4.24, 3.82, 3.94, 3.97, 4.03 s |      3.97 s |                 122.68 MiB |
| Patched  |                     11 |                  4 | 3.85, 4.07, 4.09, 3.99, 4.14 s |      4.07 s |                 122.54 MiB |

All warmups and all 20 measured executions produced:

```text
Total energy: -4070.910905468435 Ha
SCF converged: true
SCF iterations: 16
```

The high-resolution process-clock medians were:

```text
baseline, 1 worker:  4.477 s
patched,  1 worker:  4.507 s
baseline, 4 workers: 3.989 s
patched,  4 workers: 4.083 s
```

The sample ranges overlap substantially. The patch is outside the valid production hot path and no performance improvement is claimed. Conversely, these five-run samples are insufficient to classify the small median differences as a regression.

The baseline speedup on this restricted host was approximately:

[
\frac{4.46}{3.97}=1.123.
]

The patched speedup was approximately:

[
\frac{4.49}{4.07}=1.103.
]

Average reported CPU utilization in the multi-worker runs was about 122–127%, despite a four-worker capacity. That is consistent with the measured large serial/synchronization fraction.

## 13. Acceptance status and remaining uncertainty

The patch clears the gates that this environment can exercise:

* algebra tests green;
* D4 tests green;
* TB tests green;
* exact caffeine6 energy retained;
* 16 SCF iterations retained;
* one warmup plus five runs completed at requested `TB_THREADS=1` and `TB_THREADS=11`;
* peak RSS recorded;
* no new thread control;
* no external LAPACK, FFI, or LAPACK crate;
* no scientific equation, coefficient, damping, selector, or wiring change;
* two remaining silent fallbacks removed.

The following gates remain environment-limited:

1. `TB_THREADS=11` was requested but only four workers were available under the cgroup quota. True eleven-worker scaling is unverified.
2. The supplied Rust 1.97 nightly differs from the recorded Rust 1.98 release compiler.
3. No hardware counters were available to separate packing traffic, LLC misses, memory bandwidth, and synchronization stalls.
4. The larger caffeine8/caffeine12 checks were single diagnostic runs, not five-run release A/B benchmarks.
5. No chemically distinct large-system set or unrestricted/open-shell scaling set was benchmarked.

Before adopting a KFOCK or eigensolver performance change, the required production campaign is:

```text
same Rust 1.98 release toolchain
unrestricted host with at least 11 physical worker CPUs
TB_THREADS=1, 4, and 11
one warmup plus at least 10 interleaved measured runs
caffeine6, caffeine8, caffeine12
non-replicated large molecules
open-shell cases with nspin=2
periodic cases
exact energy/iteration and eigenvector parity checks
peak RSS
task-clock, cycles, LLC misses, cache-to-cache traffic, and memory bandwidth
```

The highest-value next implementation is a dedicated packed-lower KFOCK contraction that reuses panels across the 32-row bands. The highest-value scaling project is the pure-Rust blocked `DSYTRD`/`DORMTR` path. Neither should be merged on threshold-only timing evidence or on this four-worker host alone.

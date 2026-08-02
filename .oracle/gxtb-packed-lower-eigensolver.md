# Verdict

Neither performance direction clears the production acceptance gates on this host.

| Direction                                      | Verdict                | Decisive evidence                                                                                                                                                                                                                                                                                     |
| ---------------------------------------------- | ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Packed/reused lower-triangle GEMM              | **Rejected for merge** | The implementation is complete and bitwise exact, and the isolated (792\times792) lower GEMM improved substantially. However, the final seven-pair caffeine12 parallel campaign regressed from a 6.5808 s baseline median to 6.7114 s, a 1.95% loss. Only one of seven paired runs favored the patch. |
| Blocked/parallel `DSYTRD` and batched `DORMTR` | **Rejected**           | At 792 AOs, parallel `DSYTRD` improved only 1.7%, while `DORMTR` regressed 74%. It also changed caffeine12’s last printed energy digit from `-8141.820060058615` to `-8141.820060058614` Ha.                                                                                                          |
| Combined A+B                                   | **Rejected**           | It inherited the eigensolver parity failure and was slower than baseline in the main campaign.                                                                                                                                                                                                        |
| Retained performance patch                     | **None**               | The final source remains identical to the original archive snapshot. The prior D4/cohort correctness patch is not included.                                                                                                                                                                           |

Direction 1 is not algorithmically incorrect. It is a valid packed-lower implementation with exact lower-triangle results. It is rejected because its end-to-end benefit is not stable and it loses on the largest parallel production case. Direction 2 is rejected both for performance and for violating the required exact end-to-end numerical parity.

## 1. Source context and baseline

The source archive contains 5,511 entries: 4,684 files and 827 directories, totaling 75,050,088 uncompressed bytes. It includes:

* `AGENTS.md` and `SOURCE_RELEASE.md`;
* workspace manifests, lockfile, `.cargo/config.toml`, and lockfile-matched `vendor/`;
* the `algebra`, `tb`, `dftd4`, CLI, and other workspace crates;
* unit and integration tests and fixtures;
* caffeine6, caffeine8, and caffeine12 benchmark inputs;
* existing runtime diagnostic instrumentation.

The context is complete for the prescribed offline build and runtime. Missing context remains:

* `.git`, commit history, and dirty-tree metadata;
* old binaries and hardware-counter captures;
* the exact Rust 1.98 nightly used for the recorded source release;
* an unrestricted eleven-CPU execution environment.

All performance work was done in isolated copies made from the original snapshot. The prior D4/cohort patch was absent. The untouched original source remained at:

```text
/mnt/data/ctb_perf/snapshot/ctb-rs
```

The available toolchain was:

```text
rustc 1.97.0-nightly (507271bc1 2026-05-17)
cargo 1.97.0-nightly (4d1f98451 2026-05-15)
LLVM 22.1.4
target: x86_64-unknown-linux-gnu
```

This differs from `SOURCE_RELEASE.md`, which records Rust 1.98 nightly on macOS arm64.

The execution environment was:

```text
CPU:             AMD EPYC 9V74 VM
logical CPUs:    5, affinity 0-4
cgroup cpu.max:  400000 100000
effective quota: 4 CPU equivalents
memory.max:      4 GiB
```

Rust reported an available parallelism of four. Every requested `TB_THREADS=11` run was therefore capped at an effective four-worker cohort. No actual eleven-worker measurement was possible.

`perf` was unavailable. Cache misses, memory bandwidth, cache-to-cache transfers, branch statistics, and NUMA traffic were therefore not measured. The packing volumes below are source-derived logical packing proxies, not hardware memory-traffic measurements.

### Preserved binaries

| Variant                |            Size | SHA-256                                                            |
| ---------------------- | --------------: | ------------------------------------------------------------------ |
| Untouched baseline     | 9,055,912 bytes | `332b402ae66c694b79e5c5d5c2cfabd31e2b597eeda9812c8357ce4abd087c0d` |
| A: packed lower        | 9,087,464 bytes | `deab5bced310549276d664898dce7f2551778deeba8e8f7fcebff744f5c4c388` |
| B: blocked eigensolver | 9,115,528 bytes | `5986ceb824fd28fefb9499e033df78f6ca2b3f1b82475e71f10dff13f7eceafc` |
| A+B                    | 9,144,624 bytes | `3a12dcdaf6fc3c2e482669921eba7daab42be3ce6f0ac6ff1f9edc588937d555` |

The final A binary and the earlier A campaign binary had byte-identical `.text` sections:

```text
SHA-256(.text):
3703eafd59495492965b09e1e48d8dc72f7a8abc26c132d00126301761039f1e
```

Thus, the conflicting A benchmark campaigns were not caused by different generated machine code.

## 2. Production paths inspected

The production calculation follows:

```text
app/src/main.rs
  run_singlepoint

crates/tb/src/xtb/execution.rs
  execute_xtb_singlepoint

crates/tb/src/xtb/singlepoint.rs
  xtb_singlepoint_with_runtime_impl
  prepare_singlepoint_runtime
  run_scf_with_temperature_annealing
  run_scf

crates/tb/src/scf/driver.rs
  run_prepared_coulomb_scf
```

The KFOCK path of interest is:

```text
crates/tb/src/xtb/gxtb_exchange/dense_fock.rs
  GxtbMfxOfxDenseFock::energy
  GxtbMfxOfxDenseFock::add_fock

crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs
  GxtbKfockDenseFock::
    production_cache_and_scalar_response_with_nspin_and_exact_blocks
```

The lower-triangle multiply is reached through:

```text
crates/tb/src/xtb/gxtb_exchange/source_field.rs
  GxtbExactAoBlocks::symmetric_product_into
    → algebra::blas::gemm_lower_into
    → lower-triangle reflection
```

The baseline lower backend is:

```text
crates/algebra/src/blas_backend/gemm_lower_parallel.rs
```

It splits the lower triangle into 32-row bands, schedules bands using an LPT assignment, and invokes `matrixmultiply::dgemm` independently for each band and its required right-hand prefix. This causes repeated entry into the packer and repeated packing of overlapping (B) prefixes.

The generalized eigensolver path is:

```text
crates/algebra/src/lapack/sygvd.rs
  → DSYEVD('V', 'U')

crates/algebra/src/lapack/dsyevd.rs
  → DSYTRD
  → tridiagonal eigensolve
  → DORMTR
```

Production caffeine uses the upper-storage path. The lower-storage copy in `DSYTRD` is not the production bottleneck.

The scientific MFX expression and its use of the full valence density were treated as immutable. The g-xTB method description specifies the Mulliken-approximated range-separated Fock-exchange expression and notes that its symmetric evaluation uses four matrix multiplications.  The supporting information provides the corresponding derivation.  No exchange equation, parameter, damping function, selector, or accumulation semantics was changed.

## 3. Direction 1: packed lower-triangle contraction

### 3.1 Algorithm implemented

The isolated A experiment changed:

```text
Cargo.lock
crates/algebra/Cargo.toml
crates/algebra/src/blas_backend/gemm_lower_parallel.rs
vendor/matrixmultiply-0.3.10/.cargo-checksum.json
vendor/matrixmultiply-0.3.10/src/gemm.rs
vendor/matrixmultiply-0.3.10/src/lib.rs
```

The implementation added a specialized vendor entry point conceptually equivalent to:

```rust
dgemm_lower_rows(
    m,
    k,
    n,
    row_offset,
    alpha,
    a,
    rsa,
    csa,
    b,
    rsb,
    csb,
    beta,
    c,
    rsc,
    csc,
)
```

It was a real lower-triangle kernel, not a threshold change or another layer of 32-row calls.

The algorithm was:

1. Partition the lower triangle into contiguous row wedges, balanced by triangular work.
2. Align wedge boundaries to the detected microkernel’s (M_R=8) row grid, including valid tail-aligned boundaries.
3. Assign one wedge to each existing algebra cohort worker.
4. Within one wedge, enter the detected `matrixmultiply` microkernel once.
5. For every (K_C\times N_C) panel:

   1. pack the relevant (B) panel once;
   2. retain it while iterating all compatible (M_C) row blocks;
   3. pack each (A) row block;
   4. skip strictly upper microtiles;
   5. run ordinary kernels on strictly lower microtiles;
   6. run diagonal microtiles into an aligned temporary tile and copy only entries satisfying (j\leq i).
6. Preserve the original (k=0,1,\ldots,K-1) contraction-index order for every output element.
7. Leave the upper triangle untouched for the existing reflection/lowering operation.

The existing cohort remained the only thread runtime. There was no new environment variable, pool, executor, nested cohort, or serial fallback.

### 3.2 Why no KFOCK traversal fusion was retained

The final KFOCK lowering in `kfock/dense_fock.rs` includes:

```text
cluster1
scaled_column_daxpy
overlap × product_source
source_accumulator × overlap
scaled_row_daxpy
scatter
symmetric_worker_update
```

The two matrix products dominate its asymptotic work. The surrounding passes are (O(n_{\mathrm{AO}}^2)), and several write into the same result in a prescribed order.

A fusion that merged their additions into a GEMM epilogue would change the order in which independent KFOCK terms are added. A fusion limited to adjacent (O(n^2)) traversals had too little measured scope to justify extra specialized code. No safe fusion produced a measurable production benefit, so no fusion was retained.

### 3.3 Correctness proof

**Claim A1.** The experimental lower kernel computes the same lower-triangle values as the existing full GEMM path.

**Proof.**

〈A1.1〉 Each lower output element is assigned to exactly one wedge because the row wedges are contiguous, disjoint, and cover rows (0,\ldots,m-1).

〈A1.2〉 Strictly upper microtiles are omitted only when every element in the tile has (j>i).

〈A1.3〉 Strictly lower microtiles use the unchanged detected `matrixmultiply` kernel.

〈A1.4〉 For a diagonal microtile, the unchanged kernel computes the full tile into temporary storage. Copying only (j\leq i) changes neither the computed value nor the contraction order of a retained element.

〈A1.5〉 Packing changes storage order, but the microkernel traverses the reduction dimension in the same increasing-(k) order used by the existing backend.

〈A1.6〉 The upper-triangle destination is never written.

〈A1.7〉 Release-mode tests compared `to_bits()` for every lower element against full GEMM, preserved upper sentinels, and passed for awkward boundaries, worker counts one through four, and actual AO dimensions 396, 528, and 792. ∎

Focused output:

```text
running 3 tests
packed_lower_matches_full_gemm_bitwise_at_boundaries ... ok
packed_lower_matches_full_gemm_bitwise_at_production_ao_sizes ... ok
wedge_boundaries_cover_rows_and_balance_triangular_work ... ok

test result: ok. 3 passed; 0 failed; 0 ignored
```

### 3.4 Packing reduction

Let (w) be the effective worker count. With (K_C=256), the approximate number of separately packed regions per lower call is:

[
P_{\mathrm{old}}
================

\left\lceil\frac{n}{32}\right\rceil
\left\lceil\frac{k}{256}\right\rceil,
]

whereas the experiment uses:

[
P_{\mathrm{A}}
==============

w
\left\lceil\frac{k}{256}\right\rceil.
]

These are vendor packing-region counts, not cohort dispatch counts.

| AO size | Old row bands | Old panels/call | A panels, one worker | A panels, four workers |
| ------: | ------------: | --------------: | -------------------: | ---------------------: |
|     396 |            13 |              26 |                    2 |                      8 |
|     528 |            17 |              51 |                    3 |                     12 |
|     792 |            25 |             100 |                    4 |                     16 |

The logical (B)-operand volume presented to the packing operations was:

| AO size | Baseline/call | A, one worker/call | A, four workers/call |
| ------: | ------------: | -----------------: | -------------------: |
|     396 |     8.737 MiB |          1.196 MiB |            3.686 MiB |
|     528 |    19.658 MiB |          2.127 MiB |            6.574 MiB |
|     792 |    62.793 MiB |          4.786 MiB |           14.744 MiB |

The production diagnostics recorded 17 lower calls for caffeine6 and caffeine8 and 18 for caffeine12. The corresponding full-singlepoint logical packing proxies were:

| System     |     Baseline | A, one worker | A, four workers |
| ---------- | -----------: | ------------: | --------------: |
| caffeine6  |   148.54 MiB |     20.34 MiB |       62.66 MiB |
| caffeine8  |   334.19 MiB |     36.16 MiB |      111.76 MiB |
| caffeine12 | 1,130.28 MiB |     86.14 MiB |      265.39 MiB |

Each lower call still performs one cohort dispatch. The algorithm reduces packer regions inside that dispatch; it does not remove the dispatch or its completion barrier.

The existing crossover test places the all-in parallel setup plus small-task packing overhead at roughly 24–45 µs for the smallest shapes on this host. That is not an isolated measurement of the cohort barrier itself; no direct barrier timer existed, and I did not retain extra diagnostic scaffolding.

### 3.5 Isolated lower-GEMM measurements

Median lower-GEMM probe results were:

| Size | Baseline, one worker | A, one worker | Ratio | Baseline, four workers | A, four workers | Ratio |
| ---: | -------------------: | ------------: | ----: | ---------------------: | --------------: | ----: |
|  396 |             1.734 ms |      1.372 ms | 1.26× |               0.781 ms |        0.765 ms | 1.02× |
|  528 |             3.971 ms |      3.147 ms | 1.26× |               1.510 ms |        1.606 ms | 0.94× |
|  792 |            13.773 ms |     10.960 ms | 1.26× |               4.778 ms |        2.988 ms | 1.60× |

The probe was removed after measurement. It demonstrates that the new implementation eliminates real repeated packing, but it also exposes shape sensitivity at four workers.

### 3.6 Production KFOCK profile

These are medians over SCF cycles from one diagnostics-enabled caffeine6 run. Diagnostics perturb absolute time; these values are for attribution, not acceptance timing.

| Stage, ms/cycle          | Baseline, 1 |   A, 1 | Baseline, effective 4 | A, effective 4 |
| ------------------------ | ----------: | -----: | --------------------: | -------------: |
| Main products            |       6.060 |  5.660 |                 3.668 |          3.603 |
| `product_source`         |       0.798 |  0.797 |                 0.851 |          0.849 |
| `cluster1`               |       1.199 |  1.192 |                 1.167 |          1.406 |
| `cluster2`               |       0.825 |  0.826 |                 0.810 |          0.855 |
| Final lowering/products  |       6.414 |  6.258 |                 3.666 |          3.663 |
| Total cache construction |      15.332 | 14.768 |                10.357 |         10.427 |

At one worker, the packing reduction is visible. At four workers, the complete KFOCK stage is flat within diagnostic noise. The unchanged serial source/cluster stages and the fact that every worker still privately packs its own (B) panels limit the effect.

### 3.7 Rejection proof

**Claim A2.** The packed-lower experiment cannot be accepted as a production scaling correction.

**Proof.**

〈A2.1〉 It passes bitwise lower-GEMM tests and exact caffeine energies, so rejection is not based on arithmetic correctness.

〈A2.2〉 It reduces isolated serial lower-GEMM time by approximately 21% and improves the isolated (792^2) four-worker case substantially.

〈A2.3〉 The first complete campaign was mixed: caffeine8 improved nominally, caffeine6 was tied, and caffeine12 was slightly slower.

〈A2.4〉 A supplemental campaign then appeared favorable for caffeine12. Because the first and supplemental results conflicted, a final binary was rebuilt and checked; its machine-code `.text` was identical to the prior A binary.

〈A2.5〉 The final seven-pair caffeine12 `TB_THREADS=11` campaign produced:

[
T_{\mathrm{baseline}}=6.580849\ \mathrm{s},
\qquad
T_{\mathrm A}=6.711412\ \mathrm{s},
]

and therefore

[
S_{\mathrm A}
=============

# \frac{T_{\mathrm{baseline}}}{T_{\mathrm A}}

0.98055.
]

〈A2.6〉 The paired A-minus-baseline median was (+0.35076) s and the paired mean was (+0.23181) s. Only one of seven pairs favored A.

〈A2.7〉 Caffeine12 at the largest effective worker count is the most relevant available production scaling case.

〈A2.8〉 The user’s acceptance criterion does not permit retaining a change that loses in actual production measurements. ∎

The implementation is therefore rejected, despite its local kernel result.

## 4. Direction 2: blocked `DSYTRD` and `DORMTR`

### 4.1 Algorithm implemented

The isolated B experiment changed:

```text
crates/algebra/src/lapack/dsytrd.rs
crates/algebra/src/lapack/dormql.rs
crates/algebra/src/lapack/dormqr.rs
crates/algebra/src/lapack/dormtr.rs
```

#### `DSYTRD`

The experiment retained the existing 32-reflector panel generation and Householder order, but changed the trailing symmetric update:

1. Retain the sequential `DLATRD` panel generation.
2. Divide the trailing symmetric matrix into disjoint (128\times128) blocks.
3. Assign lower/upper symmetric blocks using deterministic LPT scheduling.
4. Enter one existing cohort region per panel.
5. Give each worker private scratch.
6. Update each assigned block using the same two product terms of the rank-(2k) update.

No second thread pool or control was introduced.

#### `DORMTR`

The experiment changed the generic reflector batch from eight to 32:

1. Accumulate 32 consecutive reflectors.
2. Form one compact-WY triangular factor using the existing `DLARFT`.
3. Apply the batch using `DLARFB`.
4. Preserve reflector traversal direction and LAPACK upper/lower conventions.

This was a genuine blocked algorithm, not a wrapper or threshold change.

### 4.2 Focused numerical verification

The experimental solver passed focused tests covering:

* upper and lower `DSYTRD`;
* scalar-panel and blocked reduction comparisons;
* `DORMTR`;
* upper/lower `DSYEVD` eigenvectors;
* repeated and clustered eigenvalues;
* generalized `SYGVD` residuals and orthogonality;
* actual 396-, 528-, and 792-dimensional production executions.

The release algebra suite passed:

```text
435 passed; 0 failed; 1 ignored
```

Thus, conventional LAPACK residual and orthogonality checks did not reveal a gross numerical failure.

### 4.3 Eigensolver profile

Caffeine6 medians:

| Stage, ms              | Baseline 1 |    B 1 | Baseline effective 4 | B effective 4 |
| ---------------------- | ---------: | -----: | -------------------: | ------------: |
| `DSYTRD`               |     14.808 | 15.171 |               14.870 |        15.144 |
| Tridiagonal eigensolve |      7.424 |  7.424 |                7.810 |         7.465 |
| `DORMTR`               |      5.649 | 11.294 |                6.481 |        11.639 |

The baseline caffeine6 one-worker generalized congruence reduction and eigenvector back-transformation medians were 3.461 ms and 2.052 ms, respectively. Those surrounding GEMM stages were not the target of B.

Larger effective-four-worker results were:

| System     | Stage       |   Baseline |          B | B/baseline |
| ---------- | ----------- | ---------: | ---------: | ---------: |
| caffeine8  | `DSYTRD`    |  33.496 ms |  34.533 ms |      1.031 |
| caffeine8  | Tridiagonal |  11.900 ms |  13.281 ms |      1.116 |
| caffeine8  | `DORMTR`    |  10.985 ms |  21.815 ms |      1.986 |
| caffeine12 | `DSYTRD`    | 109.662 ms | 107.768 ms |      0.983 |
| caffeine12 | Tridiagonal |  29.153 ms |  31.712 ms |      1.088 |
| caffeine12 | `DORMTR`    |  29.269 ms |  50.952 ms |      1.741 |

At 792 AOs, the largest tested case, the `DSYTRD` improvement is only:

[
\frac{109.662}{107.768}=1.0176.
]

That saving is overwhelmed by the (74%) `DORMTR` regression and the slower tridiagonal stage.

### 4.4 Exact parity failure

Caffeine12 produced:

```text
baseline/A: -8141.820060058615 Ha
B/AB:       -8141.820060058614 Ha
```

All four variants converged in 17 iterations, but B and AB differ by (10^{-12}) Ha in the printed total.

The likely source is the change from eight-reflector to 32-reflector compact-WY grouping. The reflector sequence is mathematically equivalent, but changing the grouping changes floating-point association. The project requires exact end-to-end energy parity, not only bounded residuals.

### 4.5 Rejection proof

**Claim B1.** The experimental eigensolver must be rejected.

**Proof.**

〈B1.1〉 The blocked implementation is real and passes standard residual and orthogonality tests.

〈B1.2〉 `DSYTRD` is flat or slower at 396 and 528 AOs and improves only 1.7% at 792 AOs.

〈B1.3〉 Increasing the `DORMTR` block from eight to 32 roughly doubles caffeine6/caffeine8 time and increases caffeine12 time by 74%.

〈B1.4〉 The altered reflector grouping changes caffeine12’s exact printed energy.

〈B1.5〉 Both the performance and exact-parity acceptance gates fail. ∎

The B source was removed from the final tree. No dead experimental eigensolver code is retained or exported as a proposed patch.

## 5. Full diagnostics-enabled SCF and end-to-end profile

One diagnostics-enabled caffeine6 production run per variant gave:

| Requested threads | Variant  | End-to-end |        SCF |
| ----------------: | -------- | ---------: | ---------: |
|                 1 | Baseline | 1,285.8 ms | 1,208.1 ms |
|                 1 | A        | 1,191.3 ms | 1,126.4 ms |
|                 1 | B        | 1,330.3 ms | 1,261.3 ms |
|                 1 | A+B      | 1,342.3 ms | 1,276.2 ms |
|   11, effective 4 | Baseline | 1,154.9 ms | 1,087.3 ms |
|   11, effective 4 | A        | 1,115.2 ms | 1,050.6 ms |
|   11, effective 4 | B        | 1,212.7 ms | 1,145.9 ms |
|   11, effective 4 | A+B      | 1,248.2 ms | 1,179.8 ms |

These one-run diagnostic timings are not acceptance measurements. In particular, the apparent A improvement here did not survive the uninstrumented caffeine12 paired campaign.

## 6. Interleaved release benchmark matrix

Each cell below is:

```text
median seconds [minimum, maximum] / speedup vs baseline / median RSS MiB
```

Caffeine6 used one warmup plus five measured runs. Caffeine8 and caffeine12 used one warmup plus three measured runs in this full four-variant matrix, as permitted for the larger systems.

| System     | Requested/effective threads |                                  Baseline |                           A: packed lower |                            B: eigensolver |                                       A+B |
| ---------- | --------------------------: | ----------------------------------------: | ----------------------------------------: | ----------------------------------------: | ----------------------------------------: |
| caffeine6  |                         1/1 | 1.4352 [1.4117, 1.5073] / 1.000× / 118.69 | 1.4211 [1.4026, 1.4790] / 1.010× / 118.60 | 1.5099 [1.5034, 1.5585] / 0.951× / 118.79 | 1.5443 [1.5085, 1.6452] / 0.929× / 118.81 |
| caffeine6  |                        11/4 | 1.4019 [1.2681, 1.4379] / 1.000× / 122.69 | 1.4006 [1.3096, 1.4450] / 1.001× / 122.55 | 1.4463 [1.3877, 1.4940] / 0.969× / 122.75 | 1.4841 [1.3699, 1.5153] / 0.945× / 122.59 |
| caffeine8  |                         1/1 | 2.7841 [2.7575, 2.8281] / 1.000× / 190.03 | 2.7215 [2.6797, 2.7532] / 1.023× / 190.24 | 2.9989 [2.9173, 3.0665] / 0.928× / 192.37 | 2.8976 [2.8741, 2.9340] / 0.961× / 191.09 |
| caffeine8  |                        11/4 | 2.4247 [2.3349, 2.4825] / 1.000× / 194.86 | 2.3649 [2.2476, 2.4319] / 1.025× / 193.96 | 2.5346 [2.4780, 2.6941] / 0.957× / 195.23 | 2.6248 [2.5995, 2.6577] / 0.924× / 195.58 |
| caffeine12 |                         1/1 | 7.9487 [7.9016, 8.0841] / 1.000× / 391.11 | 7.9810 [7.9099, 8.0251] / 0.996× / 390.90 | 8.4110 [8.3404, 8.4656] / 0.945× / 391.58 | 8.3804 [8.2932, 8.5846] / 0.949× / 388.00 |
| caffeine12 |                        11/4 | 6.5760 [6.5421, 6.7453] / 1.000× / 395.97 | 6.6632 [6.5200, 6.7271] / 0.987× / 393.70 | 6.8488 [6.7430, 6.9836] / 0.960× / 397.98 | 6.8390 [6.4933, 7.1505] / 0.962× / 394.58 |

Several ranges overlap; no positive production claim is made from nominal differences in this table.

### Final rebuilt-A campaign

The final A binary received a separate interleaved campaign:

| System            | Threads | Baseline median [range] |        A median [range] | Nominal speedup |      Baseline/A RSS |
| ----------------- | ------: | ----------------------: | ----------------------: | --------------: | ------------------: |
| caffeine6, (n=5)  |       1 | 1.4260 [1.4215, 1.4750] | 1.4160 [1.3989, 1.4216] |          1.007× | 118.63 / 118.68 MiB |
| caffeine6, (n=5)  |    11→4 | 1.3765 [1.3047, 1.5082] | 1.3672 [1.2528, 1.4083] |          1.007× | 122.75 / 122.59 MiB |
| caffeine8, (n=3)  |       1 | 2.7815 [2.7501, 2.8014] | 2.7519 [2.7402, 2.7639] |          1.011× | 189.83 / 189.76 MiB |
| caffeine8, (n=3)  |    11→4 | 2.5039 [2.4671, 2.5233] | 2.4984 [2.4842, 2.5594] |          1.002× | 193.55 / 193.68 MiB |
| caffeine12, (n=3) |       1 | 8.1900 [8.0552, 8.2589] | 8.1151 [8.0533, 8.2784] |          1.009× | 388.65 / 390.82 MiB |
| caffeine12, (n=7) |    11→4 | 6.5808 [6.1952, 6.7335] | 6.7114 [6.5460, 6.9491] |      **0.981×** | 395.91 / 394.96 MiB |

For the final caffeine12 parallel campaign:

```text
paired A-baseline median: +0.35076 s
paired A-baseline mean:   +0.23181 s
pairs favoring A:         1 of 7
```

A prior supplemental campaign had shown the opposite direction on caffeine12. The contradiction, followed by the final seven-pair loss with identical A machine code, demonstrates that the optimization is not robust on this virtualized four-CPU environment. It is not acceptable as a production scaling correction.

### Numerical outputs

| System     | Baseline             | A    | B                    | A+B                  | Iterations |
| ---------- | -------------------- | ---- | -------------------- | -------------------- | ---------: |
| caffeine6  | `-4070.910905468435` | same | same                 | same                 |         16 |
| caffeine8  | `-5427.889112229190` | same | same                 | same                 |         16 |
| caffeine12 | `-8141.820060058615` | same | `-8141.820060058614` | `-8141.820060058614` |         17 |

Every measured run reported convergence. Only A maintains exact energy parity at all three dimensions.

Single-thread runs used approximately 99–100% CPU. Requested eleven-thread runs, capped at four effective workers, generally reported approximately 122–148% process CPU rather than approaching 400%. This is consistent with substantial serial work and synchronization/wait time, but it does not identify cache or bandwidth behavior.

## 7. Verification commands and results

All commands were issued through Python `subprocess` with:

```text
RUSTROOT=/mnt/data/ctb_perf/rust_min/rust-nightly-x86_64-unknown-linux-gnu
PATH=$RUSTROOT/cargo/bin:$RUSTROOT/rustc/bin:$PATH
LD_LIBRARY_PATH=$RUSTROOT/rustc/lib:$LD_LIBRARY_PATH
CARGO_NET_OFFLINE=true
```

### Required release build

```sh
CARGO_NET_OFFLINE=true \
cargo build --locked --offline --release -p tb-cli --bin tb
```

Baseline result:

```text
Finished `release` profile
approximately 48.2 s
```

Final A result:

```text
Finished `release` profile [optimized] target(s) in 38.31s
```

B and A+B also built successfully in release mode; their hashes are listed above.

### Required full suites on A

```sh
CARGO_NET_OFFLINE=true \
cargo test --locked --offline -p algebra --lib
```

```text
438 passed; 0 failed; 1 ignored
37.46 s
```

The increase from 435 baseline algebra tests to 438 is the three focused packed-lower tests.

```sh
CARGO_NET_OFFLINE=true \
cargo test --locked --offline -p dftd4 --lib
```

```text
41 passed; 0 failed
```

```sh
CARGO_NET_OFFLINE=true \
cargo test --locked --offline -p tb --lib
```

```text
1211 passed; 0 failed
139.00 s
```

### Focused packed-lower release tests

```sh
TB_THREADS=11 \
CARGO_NET_OFFLINE=true \
cargo test --locked --offline --release -p algebra \
  gemm_lower_parallel::tests \
  -- --nocapture --test-threads=1
```

```text
3 passed; 0 failed
```

The tests covered awkward microkernel boundaries, worker counts one through four, upper-triangle sentinel preservation, and exact AO dimensions 396, 528, and 792.

### Existing ignored GEMM crossover

```sh
TB_THREADS=11 \
CARGO_NET_OFFLINE=true \
cargo test --locked --offline --release -p algebra \
  -- --ignored --nocapture gemm_crossover --test-threads=1
```

```text
1 passed; 0 failed
```

Representative output:

```text
96x96x48       serial 20.6 us, four-worker speedup 0.41
128x128x64     serial 47.5 us, four-worker speedup 0.93
396x667x396    serial 4589.2 us, four-worker speedup 2.14
792x792x792    serial 23014.6 us, four-worker speedup 2.21
```

### Eigensolver tests

The B variant was run through release algebra tests and focused `dsytrd`, `dormtr`, `dsyevd`, and `sygvd` filters under `TB_THREADS=11`:

```text
435 passed; 0 failed; 1 ignored
```

Focused repeated/clustered-eigenvalue, upper/lower, residual, and orthogonality tests passed.

I did not run the complete D4 and TB suites for B or A+B after the caffeine12 exact-energy failure and decisive performance regression. That is an incomplete gate for those discarded variants, but further testing could not make either variant acceptable. The original baseline and A did receive the complete prescribed suites.

### Profiling command

Diagnostics binaries were built with:

```sh
CARGO_NET_OFFLINE=true \
cargo build --locked --offline --release \
  -p tb-cli --bin tb \
  --features tb/runtime-diagnostics
```

Production profiles used:

```sh
TB_THREADS=<1-or-11> \
TB_DEBUG_SINGLEPOINT_TIMING=1 \
TB_DEBUG_RUNTIME_TIMING=1 \
TB_DEBUG_SCF_TIMING=1 \
TB_DEBUG_GXTB_KFOCK_TIMING=1 \
TB_DEBUG_EIGEN_TIMING=1 \
TB_DEBUG_DSYEVD_TIMING=1 \
<diagnostic-binary> \
  energy -m gxtb -a normal bench_data/<system>.xyz
```

### Benchmark command

Each warmup and measured run used:

```sh
TB_THREADS=<1-or-11> \
/usr/bin/time -v -o <time-file> \
  <baseline-or-variant-binary> \
  energy -m gxtb -a normal bench_data/<system>.xyz
```

Baseline and variant order was alternated between paired runs.

## 8. Remaining ceiling and next source-supported designs

The baseline diagnostics show that the generalized eigensolver becomes a larger fraction of SCF time with system size:

| System/thread setting      | Eigensolver/SCF |
| -------------------------- | --------------: |
| caffeine6, one worker      |          48.18% |
| caffeine6, effective four  |          52.08% |
| caffeine8, effective four  |          54.81% |
| caffeine12, effective four |          57.83% |

At caffeine12/effective four, median `DSYEVD` time was 172.184 ms per solve:

| `DSYEVD` stage         |                 Time | Fraction |
| ---------------------- | -------------------: | -------: |
| `DSYTRD`               |           109.662 ms |    63.7% |
| Tridiagonal eigensolve |            29.153 ms |    16.9% |
| `DORMTR`               |            29.269 ms |    17.0% |
| Other                  | approximately 4.1 ms |     2.4% |

KFOCK dense energy plus add was approximately 19.7% of caffeine12’s instrumented effective-four-worker SCF time. The eigensolver is therefore the next limiting stage even if KFOCK is improved.

### Next lower-triangle design

The rejected A implementation reuses packed (B) within a worker, but all four workers still pack overlapping (B) panels privately. The next technically supported design is a phased packed-lower operation:

1. One shared owner packs a (K_C\times N_C) (B) panel once.
2. Publish that immutable packed panel to the existing cohort.
3. Workers update disjoint lower output row blocks.
4. Complete a deterministic panel barrier.
5. Reuse or overwrite the shared panel for the next (K_C/N_C) position.

This preserves contraction-index order while eliminating cross-worker duplicate (B) packing. It requires a phased/panel barrier in the existing cohort abstraction, not a private pool. It should be implemented only with explicit worker-failure propagation and without a silent serial path.

### Next `DSYTRD` design

The B experiment parallelized triangular blocks but still let each task enter two general GEMMs and repack the same panel operands. The next implementation should be a dedicated packed symmetric rank-(2k) update:

[
A \leftarrow A - V W^{T} - W V^{T},
]

with:

1. the existing 32-reflector panel and Householder generation unchanged;
2. (V) and (W) packed once per trailing panel;
3. disjoint symmetric tiles assigned to the existing cohort;
4. both product terms accumulated in the exact existing order within each output element;
5. no per-tile general-GEMM packing.

That targets the actual repeated work without changing reflector order or panel size.

### Next `DORMTR` design

Increasing the reflector batch from eight to 32 was the wrong transformation for this numerical contract. The next design should retain the existing batch size and compact-WY grouping and instead parallelize the application of each existing `DLARFB` batch over disjoint matrix columns or rows. That preserves the current Householder association and should retain exact parity more readily.

The tridiagonal eigensolve itself remains an explicit ceiling. A later pure-Rust deterministic divide-and-conquer implementation could parallelize independent secular subproblems, but it is a separate, higher-risk project and should not be coupled to the `DSYTRD` update work.

## 9. Final changed files and inline diff

The isolated experiments touched the files listed above, but both experiments were removed from the final review tree. The original source snapshot and final retained source are identical.

There are therefore **no retained changed files**.

The repository-relative retained performance diff is intentionally empty:

```diff
```

No final downloadable patch is proposed.

For inspection only, the technically complete but rejected packed-lower experiment is available here. It is **not recommended for merge**:

[Rejected packed-lower experiment](sandbox:/mnt/data/ctb_perf/artifacts/ctb_packed_lower_performance.patch)

Supporting measurement artifacts:

* [Environment and toolchain report](sandbox:/mnt/data/ctb_perf/artifacts/environment_report.json)
* [Baseline/A/B/A+B benchmark summary](sandbox:/mnt/data/ctb_perf/artifacts/benchmark_summary.json)
* [Final rebuilt-A campaign summary](sandbox:/mnt/data/ctb_perf/artifacts/final_a_summary.json)
* [Additional caffeine12 parallel paired runs](sandbox:/mnt/data/ctb_perf/artifacts/final_c12_t11_extra.jsonl)
* [Production diagnostic profile](sandbox:/mnt/data/ctb_perf/artifacts/profile_summary.json)
* [Packing-region and logical-byte proxy](sandbox:/mnt/data/ctb_perf/artifacts/packing_proxy.json)
* [Isolated lower-GEMM probe results](sandbox:/mnt/data/ctb_perf/artifacts/lower_gemm_probe.json)

The remaining uncertainties are the four-CPU quota, virtualized-host timing drift, lack of hardware counters, and the Rust 1.97-versus-1.98 toolchain mismatch. A true eleven-worker physical-host result is still required before drawing conclusions about the scaling range beyond four workers, but neither rejected implementation should be carried forward unchanged to that campaign.

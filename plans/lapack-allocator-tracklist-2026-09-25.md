# LAPACK allocator refactor: measured first tranche

Stage-two results and the cumulative LOC audit are recorded in
`plans/lapack-allocator-stage2-2026-09-27.md`. The measurements below remain the
historical stage-one record.

Date: 2026-09-25. Host: Osku, Apple M4 Max, 16 logical CPUs, arm64, macOS 27.0.
Repository: `/Users/boyu/code/ctb.rs`.
Starting revision: `d4bb73bc96831ab90f430aa813b67fc17bbb3b3e`; the starting worktree was clean.
The changes described here are uncommitted.

## Implementation and scope

The DLAED divide-and-conquer merge layer now uses allocator-backed local vectors.
`Dlaed1Scratch`, `Dlaed3Scratch`, `Dlaed7Scratch`, and `Dlaed9Scratch` have been removed.
These four types contained 22 fields, including nested scratch owners. Their numerical
work arrays still exist as local variables; the persistent field/constructor hierarchy
has been replaced with one reusable `ScratchPool` owned by `Dlaed0Scratch`.

The shared implementation is `crates/algebra/src/lapack/scratch.rs`. A `ScratchFrame`
exclusively borrows the pool. `Vec<T, &ScratchFrame>` manages initialization, growth,
and element destruction. The frame implements `std::alloc::Allocator`, recycling
layout-compatible blocks between calls. Individual deallocations release blocks for
reuse; frame destruction also makes deliberately forgotten allocations reusable.
Backing allocations retain stable addresses while pool metadata grows. The cache's
block count follows peak simultaneous allocation demand; this is a reusable cache,
with retained capacity, rather than a hard process-memory budget.

DLAED7's temporary secular matrix is an `ArrayViewMut2` over allocator-backed flat
storage. No allocator-generic ndarray fork, additional dependency, production global
allocator replacement, numerical formula change, worker-partition change, or tolerance relaxation
was introduced. Numerical loops still receive ordinary slices and matrix views.
The existing `portable_simd` feature remains; the allocator operations used here compile
without an additional allocator feature gate on the installed 1.100 nightly.

The higher-level DSYEVD matrix-owner handoffs, buffer loans and selected-vector layouts
remain intact. DLAED0's other persistent work arrays, DSTEMR, and the other LAPACK
scratch families have not been migrated in this tranche. SCF geometry/restart semantics
and GPU storage have not been refactored.

## Baseline recorded before the implementation changed

The existing `memory-phases-bench` was built and copied to an immutable baseline
executable before any LAPACK source changes. A new standalone algebra benchmark was
then added as instrumentation and also built against unchanged LAPACK sources.
The original source files were copied into the artifact directory before refactoring.

The initial 396-AO g-xTB final-gradient run measured 0.682203042 s for the first
calculation and a 0.4566485 s median for subsequent calculations. Each used 16 SCF
iterations. Peak RSS was 121,438,208 bytes. Its complete gradients and energy are
retained in `baseline-gradient-396.json`; its energy was -4070.910905468435 Hartree.
The later comparisons rerun this same frozen baseline executable beside the candidate.

Compiler: `rustc 1.100.0-nightly (f7575a9da 2026-09-24)`, LLVM 23.1.1,
host target `aarch64-apple-darwin`. Both variants use the `release` profile,
not `release-lto`, with identical build options and locked dependencies.

The checked-in vendor tree lacked four packages present in Cargo.lock: fixedbitset
0.5.7, foldhash 0.1.5, hashbrown 0.15.5 and petgraph 0.8.3. Their crate archives were
verified against Cargo.lock SHA-256 checksums and recovered into a separate vendor
overlay under the artifact directory. Cargo.lock, Cargo.toml and `.cargo/config.toml`
remain unchanged. Builds used the command-line override
`source.vendored-sources.directory="target/allocator-lapack-20260925/vendor"`
together with `--release --locked --offline`. The gradient binary requires
`-p tb --features serde_json --bin memory-phases-bench`; the kernel benchmark uses
`-p algebra --example allocator_bench`.

## Measurement protocol

Builds and measurements were serialized. Frozen A/B binaries were run in A/B/B/A
process order, followed by targeted confirmation measurements. No source was rebuilt
inside timed regions. Binary, input and source SHA-256 digests are recorded.
`/usr/bin/time -l` captured peak RSS, user/system time, instructions retired, cycles,
page activity and context switches. Existing phase-timing output was present in both
gradient binaries and is retained in the stderr records.

`TB_THREADS` is set explicitly. OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and
VECLIB_MAXIMUM_THREADS are set to 1. These are pure-Rust CPU solver measurements;
no external LAPACK backend is selected. The g-xTB harness requests `cpu_reference()`
and the default SYGVD eigensolver. Its warm mode retains prepared geometry and resets
the electronic state before every solve; complete SCF/gradient work is repeated.
GFN2 uses fresh calculation objects. All molecular cases are neutral, closed-shell
caffeine or dense caffeine clusters. This does not constitute a periodic, open-shell,
GPU, geometry-optimization or full molecular-dynamics performance campaign.

The kernel benchmark uses a deterministic dense symmetric matrix and identity overlap.
Every eigenvalue and requested eigenvector column enters the output hash. Independent
residual and norm checks cover spread-out columns 0, k/2 and k-1, outside the timed
region. Whole-process allocation counting is enabled only during the solve and is
identical for both binaries. Matrix restoration and result hashing are outside timing.

### Eigensolver results

Times below are median warm solve times. Positive changes mean slower execution.

| Order / vectors | Threads | Baseline, ms | Allocator, ms | Change |
| --- | ---: | ---: | ---: | ---: |
| 66 / 66 | 1 | 0.251750 | 0.253417 | +0.66% |
| 396 / 396 | 1 | 16.608230 | 16.630229 | +0.13% |
| 792 / 792 | 8 | 39.997230 | 40.227208 | +0.57% |
| 792 / 400 | 8 | 36.453813 | 36.870813 | +1.14% |

The 66-order figures use four 2,000-solve processes, excluding the first 1,000
observations in each. This resolves the substantial process-to-process variation
seen in the initial short-duration runs. The other kernel cases use four 15-solve
processes, excluding the first solve. Raw short-duration results are retained and
have not been overwritten. Subsequent whole-solver allocation counts were unchanged:
119, 877, 3,298 and 2,876 respectively. The allocator's own warm-frame test records
zero backing allocations after warm-up. This does not imply allocation-free complete
LAPACK solves: existing GEMM and other allocations remain.

All compared output hashes matched. The largest sampled residual was
2.456368441983159e-15; residual/norm acceptance remains 1e-10 in the benchmark.

### End-to-end final gradients

All cases use eight configured CPU threads. Times include final-gradient production.

| Method / AO count / lifecycle | Baseline, ms | Allocator, ms | Change | SCF iterations |
| --- | ---: | ---: | ---: | ---: |
| g-xTB / 66 / warm geometry | 16.633625 | 16.353334 | -1.69% | 14 |
| g-xTB / 396 / warm geometry | 459.033646 | 457.888916 | -0.25% | 16 |
| g-xTB / 792 / warm geometry | 1677.467355 | 1671.343084 | -0.37% | 17 |
| GFN2 / 66 / fresh calculation | 9.572313 | 9.621729 | +0.52% | 21 |

The 66- and 396-AO g-xTB rows use A/B/B/A with seven calculations per process,
excluding the first. The 792-AO row uses the complementary B/A/A/B confirmation,
four calculations per process, excluding the first. GFN2 uses four 64-calculation
processes, excluding the first 16 observations to stabilize the short-case timing.
SCF iteration counts match across variants; all calculations converged.

The maximum observed absolute final-gradient difference was **0.0 Hartree/Bohr**.
The explicitly permitted limit is 1e-3 Hartree/Bohr. Energies also matched in the
full final comparison campaign. Existing unit-test tolerances were not weakened.

An earlier 792-AO aggregate suggested about a 10% improvement. Its baseline process
medians were 1.6685 and 2.0945 s while candidate medians were near 1.667 s. The
complementary order produced baseline medians of 1.6765 and 1.6784 s and candidate
medians of 1.6701 and 1.6754 s. The apparent 10% improvement is therefore not used
as an accepted speedup claim. The evidence supports source simplification with
near-baseline elapsed time; small systematic overhead remains possible.

### Memory and counters

Peak RSS is not uniformly lower. In the 792-AO gradient confirmation, baseline
peak RSS was 332,890,112 bytes and candidate peak RSS reached 337,330,176 bytes
(317.47 versus 321.70 MiB). In the final full-vector 792-order kernel campaign,
baseline RSS ranged from 85,721,088 to 86,441,984 bytes and candidate RSS ranged
from 92,307,456 to 104,955,904 bytes. The selected-vector kernel had lower candidate
RSS. These observations do not support a general memory-reduction claim.

One matched large-gradient process recorded baseline/candidate instruction counts
of 433,264,233,627 / 433,047,991,619 and cycle counts of
100,813,942,232 / 100,600,206,267. These are entire-process counters, including
preparation and four calculations. All individual counters and RSS observations
are retained with the raw measurements. The host was not reserved exclusively,
and operating-system scheduling and transient effects remain sources of variance.

## Validation

The complete algebra library suite passed: **471 passed, 4 ignored, 0 failed**.
The downstream SCF solver selection passed: **8 passed, 0 ignored, 0 failed**.
The algebra doctest target collected zero tests and contributes no extra numerical
evidence. Compilation of the untouched tb test code emitted existing-style unused
import/variable/dead-code warnings; no allocator warning remained in algebra.

All **five allocator tests passed under Miri with strict provenance**. Coverage
includes repeated warm reuse with reinitialization, non-LIFO releases, preservation
of other live buffers during growth, 256-byte alignment, zero-sized allocation,
zero-sized element types, ordinary element destruction, failed growth preserving
old storage, grow_zeroed, shrinking, allocator-wide zero initialization, and recovery
after unwinding/forgotten vectors. Miri's sysroot was bootstrapped separately from
the repository vendor replacement, then tests ran against the repository normally.

The benchmark runner's case selection, warm-up exclusion, reverse order and rejection
of unknown cases were exercised. `git diff --check` passed. A final SHA audit confirmed
that all compiled Rust files still match the frozen candidate and Cargo.lock is unchanged.
No commit has been created.

## Reproducibility and artifacts

Repository harnesses: `crates/algebra/examples/allocator_bench.rs` and
`benchmarks/lapack-allocator-compare.py`.
All raw records, binaries, build logs and source snapshots are under
`target/allocator-lapack-20260925/` on Osku; this directory is build-artifact storage.

Important records are `source-before.json`, `before/`, `baseline-manifest.json`,
`baseline-kernel.json`, `baseline-gradient-396.json`, `candidate-final-manifest.json`,
`candidate-final.patch`, `final-kernel-abba.json`, `final-gradient-abba.json`,
`timing-confirmation.json`, `validation-final.json`, and `miri-tests-final.log`.
The earlier exploratory comparisons are retained separately. The comparison runner
was subsequently extended with explicit case, warm-up and order controls; Rust
implementation and frozen benchmark binaries were unchanged by that extension.

| Frozen executable | SHA-256 |
| --- | --- |
| baseline-kernel | a85c6b27671cfd3890159889d330f798ece2a8d45134f2c74e0335b68c183bf5 |
| candidate-final-kernel | 36fc41f5009bf51f1bf5855a5296dbd93cdb44a8c3104ca4dee17083238194d1 |
| baseline-gradient | 5d817ae020d35316fdfd1e31581f257cca4ad075c30675e437f5609f51d5968d |
| candidate-final-gradient | 4056c768b96d185e6fa988da3d761a1161bf519610389c9e5d4830ae5032273d |

To repeat comparisons from the repository root, invoke the Python runner through
Python/subprocess. For the small kernel select `kernel`, `--case n66-k66-t1`,
`--repetitions 2000`, `--warmup 1000`; for fresh GFN2 select `gradient`,
`--case gfn2-caffeine`, `--repetitions 64`, `--warmup 16`; for the complementary
large-gradient run select `gradient`, `--case gxtb-cpu-caffeine12_dense`,
`--repetitions 4`, `--warmup 1`, `--order BAAB`. Provide a new output JSON path.
The runner verifies executable digests and refuses to overwrite an existing report.
Preserve the original frozen executables when conducting subsequent refactors.

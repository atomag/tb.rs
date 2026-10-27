# LAPACK allocator migration — stage two

Repository: `/Users/boyu/code/ctb.rs`, Osku (Apple M4 Max).
Original revision: `d4bb73bc96831ab90f430aa813b67fc17bbb3b3e`.
Changes remain uncommitted. Implementation, numerical and memory-safety checks pass.
The cumulative implementation is now smaller; end-to-end speedup is not claimed.

## Implementation

DLAED0 and DSTEDC now use the existing shared `ScratchPool` and allocation frame.
Their routine-specific scratch structs, constructors, resize helpers and submatrix
copy-out/copy-back helpers are gone. Leaf and merge kernels accept `ArrayRef2`, so
allocator-backed matrix views can be passed directly. The existing DLAED0 modes
0/1/2, split handling, rotation order, eigenvalue ordering and selected-vector
behavior remain covered. DSTEDC no longer owns an unused square QSTORE in mode 2.

DSYEVD owns the pool used by the tridiagonal call chain. Its unused workspace-query
vectors and empty max-norm workspace were removed. These private values were never
returned through this Rust API. The `z` output-owner loans, unwind guard, compact
selected-vector layouts and other solver workspaces remain unchanged.

Together with stage one, six routine-specific scratch types are removed:
Dlaed0Scratch, Dlaed1Scratch, Dlaed3Scratch, Dlaed7Scratch, Dlaed9Scratch and
DstedcScratch. No new unsafe implementation, dependency, foreign library, global
allocator replacement or numerical tolerance relaxation was added in stage two.

## LOC audit

Counts compare the cumulative migration against the original revision, after normal
rustfmt formatting. They include comments and blank lines. Implementation counts
exclude test-module tails and dedicated *_tests.rs files; interspersed test-only
imports/helpers are conservatively included. Benchmark and report files are separate.

| Measure | Net lines |
| --- | ---: |
| Implementation, including the shared allocator | -423 |
| Nonblank implementation | -359 |
| Complete affected algebra library, including allocator and new tests | -92 |

DLAED0 implementation: 660 -> 305 lines. DSTEDC: 350 -> 259. DSYEVD: 613 -> 578.
The new borrowed-storage tests add 185 lines. The entire 271-line allocator file,
including its existing tests, is included in the complete-library total.
Detailed per-file counts are saved in `loc-final.json`.

## Baseline and measurement protocol

Before editing, all stage-one Rust hashes were verified against its frozen manifest.
The stage-one binaries and affected sources were copied into the new artifact directory,
and immediate 396/792-order kernel and 396-AO gradient baselines were measured.
The pre-stage-one original executable was also retained for diagnostic controls.

Both compared builds use rustc 1.100.0-nightly (f7575a9da 2026-09-24), LLVM 23.1.1,
release profile, the same locked dependencies and the existing checksum-verified
vendor overlay. No Cargo manifest, lockfile or persistent Cargo configuration changed.
The build override is `source.vendored-sources.directory="target/allocator-lapack-20260925/vendor"`.

Frozen binaries were compared sequentially in ABBA and BAAB process order. Builds
and performance runs were serialized. The runner records binary/input hashes, full
numerical outputs, SCF iterations, cold/warm times and `/usr/bin/time -l` RSS/counters.
TB_THREADS was fixed per case; OMP/OpenBLAS/VECLIB thread limits were 1.
The immediate baseline in the tables is the completed stage-one implementation.

### Eigensolver measurements

| Order / vectors | Threads | Before ms | After ms | Change | Warm allocations before -> after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 66 / 66 | 1 | 0.254167 | 0.251000 | -1.25% | 119 -> 114 |
| 396 / 396 | 1 | 16.754250 | 16.588480 | -0.99% | 877 -> 858 |
| 792 / 792 | 8 | 39.989563 | 39.473688 | -1.29% | 3298 -> 3262 |
| 792 / 400 | 8 | 36.555896 | 36.193083 | -0.99% | 2876 -> 2840 |

The 66-order case used 2000 solves/process with 1000 excluded warm-up solves.
Other kernel cases used 21 solves/process, excluding the first. All eigenvalue and
requested-eigenvector hashes matched. Maximum sampled residual: 2.456368441983159e-15.
These are modest measured differences, without a statistical guarantee of speedup.

### Final gradients and the large-case timing caveat

All gradient cases used eight configured threads. Warm g-xTB calculations retained
geometry and reset the electronic state; GFN2 used fresh calculation objects.

| Case | Before ms | After ms | Change | SCF iterations |
| --- | ---: | ---: | ---: | ---: |
| g-xTB, 66 AOs, ABBA | 16.661354 | 16.215771 | -2.67% | 14 |
| g-xTB, 396 AOs, ABBA | 455.823042 | 454.190667 | -0.36% | 16 |
| GFN2, 66 AOs, ABBA | 9.694979 | 9.646688 | -0.50% | 21 |
| g-xTB, 792 AOs, initial ABBA | 1663.693417 | 1855.451334 | +11.53% | 17 |
| g-xTB, 792 AOs, BAAB confirmation | 1661.453542 | 1664.812625 | +0.20% | 17 |
| g-xTB, 792 AOs, second ABBA | 1667.718271 | 1856.199542 | +11.30% | 17 |

The initial gradient campaign used seven calculations/process, excluding the first.
Confirmation runs used four; GFN2 used 64 with 16 warm-up observations excluded.
All gradients and energies in these comparisons matched exactly; maximum absolute
force/gradient difference was 0.0 Hartree/Bohr against the permitted 1e-3 limit.

The large-case discrepancy was investigated rather than discarded. Some processes
remain near 1.66 s/calculation and others near 2.04 s. Detailed SCF timing localizes
the excess to energy.dense_fock: about 626 ms in the slow mode versus 277 ms normally.
DSYEVD stage timings remain similar in both modes. In a diagnostic run the final
candidate's tridiagonal stage totaled 382.131 ms across three calculations, versus
406.089 ms for the stage-one baseline, even while its overall SCF was slower.

Crucially, the untouched pre-allocator original executable reproduced the same slow
mode: 2.038816875 s, 626.393 ms dense-Fock energy, 709.726 ms eigensolver, 17 SCF cycles.
Thus the slow mode predates this refactor. Its underlying cause and occurrence rate
are unresolved; no unconditional end-to-end performance or no-regression claim is
made for that case. All runs, including slow runs, are preserved. No SCF or Fock
implementation was modified during the investigation.

In the initial 792-AO gradient ABBA comparison, maximum observed RSS was 321.91 MiB
before and 315.09 MiB after. The raw reports retain all RSS values and whole-process
instruction/cycle counts. The host was not exclusively reserved.

## Validation and artifacts

Full algebra library: 474 passed, 4 ignored, zero failures. Downstream SCF solver:
8 passed, zero failures. Algebra doctests collected zero tests. All five allocator
tests and three borrowed-matrix tests passed strict-provenance Miri. Native tests
cover row/column-major padded views, tall reduction bases, varying orders, analytic
Toeplitz spectra, full residual/orthogonality checks, untouched padding, split blocks
and reuse after errors. Miri uses smaller explicitly selected matrix sizes.

All records are under `target/allocator-lapack-20260927/`: `before.json`, `before/`,
`candidate-final-manifest.json`, `final-source/`, `candidate-final.patch`,
`final-kernel-small.json`, `final-kernel-abba.json`, `final-gradient-abba.json`,
`final-gfn2-abba.json`, `final-gradient-baab.json`, `final-gradient-repeat-abba.json`,
`large-gradient-diagnosis.json`, `scf-bucket-diagnosis.json`,
`original-slow-mode-control.json`, `validation-final.json`, `miri-final.json`,
`loc-final.json` and `summary-final.json`. Earlier intermediate binaries are retained.

Reuse `benchmarks/lapack-allocator-compare.py` with this directory as --artifacts.
Choose a new output filename. Existing case/order/repetition/warm-up controls apply.
The final source/binary SHA audit and git diff --check passed; Cargo.lock is unchanged.
Higher-level DSYEVD loans and the remaining DSTEMR/DORMTR/DSYTRD workspace families
are outside this tranche.

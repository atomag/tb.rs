# Numerical-owner migration and overhead validation — 2026-11-04

## Delivered scope

This change extracts independently testable numerical owners from the existing
`tb` package: `tb-core`, `tb-scf`, `tb-gfn2`, `tb-gxtb`, `tb-revgxtb`, and
`tb-shaders`. The public `tb` API keeps compatibility exports and original type
identity. Each implementation crate is unpublished. An architecture check prevents
reverse dependencies from numerical owners to the integration layer or GPU stack.

The migration is based on `841f53daeff818cd885b231b712c604b453eed3b` plus the
already validated revgxtb performance changes in the working tree. The runtime
baseline below is the optimized executable immediately before the crate split,
so these results isolate migration overhead from the earlier algorithm changes.
The commit also retains those approved performance changes; see
`plans/revgxtb-performance-2026-11-04.md` for their independent measurements.

Ownership is documented in `docs/theory-workspace.md`. About 40,000 Rust source
lines leave `tb/src`: 360,025 before the migration, 320,067 after it. This is the
first numerical-owner phase. Method preparation, the integrated SCF driver,
accepted-state lifecycle, and GPU resident graphs still live in `tb`.
`tb-runtime` and `tb-webgpu` have not been extracted. Full theory/session isolation
requires further dependency-boundary work; the remaining `tb` crate is substantial.

## Overheads removed

The q-vSZP generated constructor and its value types now belong to `tb-gxtb`.
The compatibility adapter moves the returned Vec into the existing table type;
it introduces no clone, second basis allocation, or dynamic dispatch. The generator
writes the canonical owner. All 5,524 numeric tokens match the original, and the
compiled all-element test compares all 103 elements with the reference source.

Shader generation is an optional owner. CPU-only production dependency graphs
contain neither Naga, wgpu, nor `tb-shaders`. Shader modules are parsed/validated
once per source instead of once per entry. Generated files are rewritten only
when their bytes change. The SPIR-V writer is enabled only for precompiled builds,
and the shader crate's unused target-side Naga test dependency has been removed.
The direct/source-free catalogs retain 274/278 entries. Expanded numerical code
matches the baseline for all 13 resident revgxtb shader sources checked.

The scientific formulas, selected spaces, screening tolerances, optimizer policy,
CC cycle limits, and release optimization settings are unchanged. The experimental
32-codegen-unit trial remains a measurement only; release keeps 16 codegen units.

## Build measurements

Host: Apple M4 Max, macOS; Rust 1.100.0-nightly (f7575a9da, 2026-09-24).
`benchmarks/theory-build.py` runs release unit-target probes under `/usr/bin/time -l`,
disables both Rust compiler wrappers and incremental compilation, retains external
dependency artifacts, and verifies that touched source bytes remain unchanged.
These are rebuild measurements, rather than fully clean toolchain/dependency builds.
The compiler RSS column is the OS process high-water mark, not the sum of parallel
compiler-process memory.

| Focused numerical-owner test target | Wall time (s) | Compiler peak RSS (MiB) |
|---|---:|---:|
| GFN2 | 1.527 | 205.23 |
| g-xTB, including q-vSZP constructor | 1.128 | 222.22 |
| revgxtb CC/XC | 0.472 | 204.28 |
| SCF numerical algorithms | 0.819 | 230.59 |

Focused tests complement the complete suite. They are a different coverage scope.
All 47 relocated original tests remain in the full gate; no original test was
removed. The resulting unit inventory is 1,622 tests versus 1,620 before migration.

| Full release unit inventory rebuild | First run (s / MiB) | Reversed-order run (s / MiB) |
|---|---:|---:|
| Before migration | 35.955 / 4,907.56 | 34.833 / 4,868.59 |
| After migration | 35.693 / 4,985.70 | 33.634 / 4,970.20 |

The first after-run also recompiled several workspace dependencies. These samples
show that the complete suite remains dominated by the integrated `tb` unit target.
The 30-second full rebuild gate remains open. A 32-codegen-unit trial took 31.762 s
and also missed that cap; it was excluded from the production profile.

The earlier 1.71-second targeted-library result used the machine's user-level
sccache configuration. It is unsuitable as evidence of actual compiler throughput.
The measurements above explicitly disable that cache.

## Runtime and RSS

Each backend/case uses a separate process: one first call plus five warm calls,
repeated in reversed variant/workload order. The table pools ten warm calls per
variant/case. Each timed calculation includes fresh native and external-space
preparation, activation/cache construction, orbital optimization, CC correction,
and terminal materialization. Peak RSS is the maximum of the two process peaks,
including first calls. Driver/cache state is uncontrolled. All times are ms; RSS
is MiB. There were 48 processes in the primary comparison.

| Case / grid | CPU before → after | GPU before → after | CPU peak RSS before → after | GPU peak RSS before → after |
|---|---:|---:|---:|---:|
| H2O / 0 | 5.442 → 5.503 | 18.478 → 18.110 | 18.06 → 18.33 | 95.03 → 93.75 |
| H2O / 2 | 35.875 → 36.061 | 63.087 → 63.525 | 35.12 → 35.38 | 111.89 → 105.23 |
| CH4 / 1 | 34.348 → 34.469 | 62.120 → 62.272 | 37.34 → 37.52 | 107.88 → 107.81 |
| H2O dimer / 1 | 52.968 → 53.309 | 78.016 → 78.105 | 54.17 → 57.81 | 123.41 → 130.30 |
| C3H8 / 1 | 247.105 → 246.156 | 249.555 → 250.057 | 141.48 → 140.94 | 166.58 → 175.70 |
| CH4 dimer / 1 | 156.164 → 153.743 | 174.227 → 174.430 | 98.70 → 95.08 | 147.61 → 154.64 |

Measured warm-time changes range approximately from -2.0% to +1.1%. This small
sample supports runtime preservation for these fixtures; it does not establish a
universal zero-overhead guarantee or a first-call improvement.

Some primary GPU RSS peaks increased. Three additional isolated propane runs per
variant gave baseline RSS 171.27, 166.27, 166.34 MiB and migrated RSS 166.45,
187.97, 166.27 MiB. The corresponding footprint ranges were 429.20–432.91 and
429.27–432.02 MiB. The increase is therefore inconsistent across repeats. Resident
buffer/command source is unchanged, and all checked expanded shader code matches.
These observations do not identify the cause of the RSS variability. Report the
raw peaks; do not describe the migration as a GPU memory reduction.

All baseline/final energies, density entries, gradients, coordinates and iteration
counts agree exactly in the primary matrix. Final CPU/GPU maximum energy difference
is 7.674e-13 Ha. Every measured GPU case retains one 16-byte optimizer checkpoint
and one terminal materialization. Before/after performance executable sizes are
18,411,600 and 18,570,096 bytes.

## Validation and remaining gates

The final complete unit run has 1,562 passed, 60 previously opt-in tests ignored,
and zero failures. Serial/resource-sensitive execution took 17.925 s; the entire
CPU phase including relocated tests took 6.437 s. Original 55/30-second phase and
8-second individual resource-test limits were retained.

Public API tests: 9 passed. Public ownership/type identity: 5 passed. Direct and
precompiled GPU/public suites pass. The explicit gxtb-audit q-vSZP suite has 23
passing tests; the separate slow all-element basis comparison passes. The default
feature selection gives zero tests in gxtb_qvszp and is excluded from acceptance
claims. Generator tests: 3 passed. Strict rustdoc, 17 doctests, architecture checks,
and CPU-only compilation pass.

The complete repository-policy suite reports 25 passed and four pre-existing
failures: the dft_grid facility import, duplicate ScfResult naming, two undeclared
experimental Rust sources, and a recursive scanner entering an old benchmark
symlink loop. Offending source files and the recursive scanner match the baseline
byte-for-byte. These tests remain enabled and their limits/assertions were retained.
The complete repository gate is therefore not green. No full-workspace CI or
cross-hardware acceptance claim is made.

## Evidence and reproduction

Compact durable evidence: `benchmarks/theory-migration-20261104/summary.json`.
Detailed source/binary fingerprints, compiler reports, stdout/stderr, test events,
and before-workspace reconstruction are under `target/theory-migration/`.
Runtime process records are under `target/revgxtb-opt/migration-before-*` and
`migration-after-*`. Preserve these paths before cleaning `target`.

Use the architecture script and numerical-owner commands in `docs/theory-workspace.md`.
For measured compilation, run `benchmarks/theory-build.py` through Python with
explicit packages, source touch path and a new evidence filename. The original
`benchmarks/gxtb-fast-regression.py` remains the maintained bounded acceptance gate.

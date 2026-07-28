# Linux x86 Build Guide Design

## Goal

Add a dedicated guide for producing fast, slim `tb` executables on Linux
x86-64. Base every recommendation on the measurements collected on
`wu@172.25.23.10`.

## Audience

The guide serves developers who need one of two artifacts:

- a portable Linux x86-64 executable;
- a host-tuned executable for a known machine.

Readers should be able to copy a command, identify the resulting executable,
and verify its compiler, features, stripping, and panic behavior.

## Location

Create `docs/linux-x86-build.md`. Add a short link from
`docs/offline-build.md`; keep the existing document focused on vendoring and
offline dependency resolution.

## Content

The guide will contain:

1. Required Linux tools and the repository's nightly Rust requirement.
2. Commands that update and record the active nightly compiler.
3. The fast development release and the maximum-runtime `release-lto` profile.
4. Portable and `target-cpu=native` build commands.
5. Optional feature builds, including `json-output`.
6. A two-stage PGO procedure with representative g-xTB and GFN2 training cases.
7. ELF inspection commands for size, debug sections, symbols, dependencies,
   and unwind imports.
8. A benchmark checklist that fixes CPU affinity and thread environment.
9. Measured build-time, size, and runtime tradeoffs from the EPYC 7702P host.
10. Current limitations: live CLI strings remain in the executable, prebuilt
    `std` retains backtrace/unwind support, and current periodic reference
    parity must gate reference-relative performance claims.

## Technical Boundaries

The guide will keep platform selection in rustc and LLVM. It will describe
portable SIMD and `target-cpu=native`; it will not prescribe hand-written
Linux intrinsics.

The guide will not recommend an external LAPACK backend for Rust. The Fortran
tblite executable remains a comparison oracle.

The guide will distinguish three claims:

- compiler variants produce identical current Rust results;
- the release profile removes project panic unwinding and symbol/debug data;
- current Rust output does not yet restore periodic oracle parity.

## Validation

Before delivery:

- run every non-destructive inspection command against the Linux artifact;
- check shell snippets for valid quoting and paths;
- verify Markdown links and `git diff --check`;
- confirm the documented toolchain and measurements from saved benchmark
  artifacts;
- review the prose for direct language, active voice, and unsupported claims.

## Out of Scope

This documentation change will not alter numerical kernels, g-xTB wiring,
Cargo features, or the release profile. It will not automate PGO in a release
script or check training profiles into the repository.

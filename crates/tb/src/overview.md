# `tb`

`tb` is the maintained tight-binding library in this workspace. It provides
GFN2-xTB, g-xTB, CEH, self-consistent-field infrastructure, response
properties, and the numerical kernels needed by those methods.

## Supported public facade

New calculation-facing code should enter through these modules:

- [`calculation`] owns calculation requests, results, the object-safe
  [`Calculator`](calculation::Calculator) contract, builders, and prepared
  calculations.
- [`method`] owns maintained method identities and method-specific calculator
  constructors.
- [`properties`] owns optional response and analysis requests and results.
- [`error`] owns the crate-wide [`Error`](error::Error) and
  [`Result`](error::Result) contract.
- [`Context`] carries per-calculation execution context, and [`TraceSink`]
  receives optional runtime diagnostics.

The feature-gated `tb::audit` namespace exposes released-binary observations
and replay tools. It is an audit boundary rather than a calculation API.
`tb::xtb`, `tb::ceh`, `tb::solvation`, and selected
I/O/analysis modules form the documented expert API. Other translated
implementation namespaces remain
public for source compatibility and are hidden from the generated root index.
Their exact classification is governed in `docs/api-stability.md`.

A request can be configured without reaching into an implementation module:

```rust
use tb::calculation::{CalculationOptions, CalculationRequest};

let request = CalculationRequest::with_options(CalculationOptions::default())
    .retain_electronic_state(true);
assert!(request.retain_electronic_state);
```


## API stability classes

Root modules are classified as stable facade, expert API, audit API, or hidden
compatibility implementation. Narrow legacy aliases are deprecated only after
first-party callers use their canonical owner.

## Method-neutral electronic contracts

The [`electronic`] namespace owns prepared Hamiltonian integrals and reexports
the shared wavefunction, density, and potential contracts consumed by SCF and
concrete methods.

## Method-owned parameter adapters

Method parameter tables and their construction adapters live under their method
owners. GFN2 basis, Coulomb, repulsion, and SCF preparation bind generic kernels
through `xtb::gfn2`, while method-neutral data contracts remain under
[`electronic`].

## Dependency direction

Arrows point from a consumer package to a package it depends on. The governed
workspace graph is:

```text
algebra   -> {}
mctc      -> {}
hdf5-lite -> {}
dftd4     -> {algebra, mctc}
tb        -> {algebra, dftd4, hdf5-lite, mctc}
stda      -> {algebra, mctc, tb}
tb-cli    -> {mctc, stda, tb}
```

Shared versions and internal package paths are owned by the workspace manifest;
member manifests inherit them with `workspace = true`. This keeps upstream
version selection separate from downstream feature selection.

The package graph is already acyclic. The source graph still contains legacy
reverse edges among method-neutral infrastructure and method implementations.
Refactoring therefore proceeds by ownership inversion inside `tb` before any
additional crate split:

1. keep the facade and its Rustdoc complete and stable;
2. move method-neutral contracts inward, with method implementations depending
   on those contracts;
3. remove reverse dependencies from generic SCF, basis, integral, and
   wavefunction owners into `xtb` or `ceh` implementations;
4. reassess crate boundaries only after the source-module graph is acyclic.

## State ownership

[`CalculationRequest`] owns an optional initial electronic state. The final
state is returned only when requested. [`CalculationResult`] is the single
calculation-result owner; method implementations populate it and do not define
parallel public result types.

This ownership rule keeps restart state explicit and avoids hidden mutable
state crossing calculator boundaries.

## Feature groups

- `runtime-diagnostics` enables the per-calculation diagnostic sink and is part
  of the default feature set.
- `openblas-eigensolver` selects the explicit OpenBLAS eigensolver adapter.
- `param-io`, `api`, `post-processing`, and `restart-json` expose optional I/O
  and analysis surfaces.
- `gxtb-audit` exposes audit observations. `recovery-tests`, `parity-tests`,
  `periodic-tests`, `finite-difference-tests`, and `slow-tests` gate validation
  tiers rather than production algorithms.

## Generated documentation contract

The crate overview is this file, included directly by `lib.rs`. Public facade
modules deny missing documentation locally. The workspace documentation gate
also rejects broken or private intra-doc links:

```text
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked --offline
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked --offline
RUSTDOCFLAGS="-D warnings" cargo doc -p tb --all-features --document-private-items --no-deps --locked --offline
cargo test --workspace --doc --locked --offline
```

Generated HTML is written under `target/doc/tb/index.html`.

[`calculation`]: crate::calculation
[`method`]: crate::method
[`properties`]: crate::properties
[`error`]: crate::error
[`Context`]: crate::Context
[`TraceSink`]: crate::TraceSink
[`CalculationRequest`]: crate::calculation::CalculationRequest
[`CalculationResult`]: crate::calculation::CalculationResult

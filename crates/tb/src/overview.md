# `tb`

`tb` implements maintained GFN2-xTB and g-xTB calculations, a separate CEH
interface, SCF infrastructure, response properties and their numerical kernels.

## Supported public facade

Construct a method with [`Gfn2`] or [`Gxtb`] and prepare a concrete
[`Gfn2Calculation`] or [`GxtbCalculation`]. A session retains its method
configuration, prepared system, accepted electronic state and reusable work.
Runtime method selection uses [`XtbModel`] and [`XtbCalculation`].

Energy, nuclear gradients and atom-resolved energy decomposition are separate
operations. Their [`EnergyResult`], [`GradientResult`] and [`AtomicEnergyResult`]
values contain the requested observables. The accepted state remains in the
calculation until explicitly exported.

```rust
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use tb::xtb::{Gxtb, ScfOptions, StateReuse};

let structure = Structure::new(
    vec![Element::Hydrogen, Element::Hydrogen],
    vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
)?;
let mut calculation = Gxtb::default().prepare(structure.clone())?;
let energy = calculation.energy(&ScfOptions::default())?;
assert!(energy.convergence.converged);

let overlap = calculation.overlap();
assert_eq!(overlap.dim(), (calculation.basis().nao(), calculation.basis().nao()));

let state = calculation.take_state()?;
assert!(calculation.state().is_none());
calculation.replace_state(state)?;

let mut displaced = structure;
displaced.positions[1].x += 0.01;
calculation.replace_structure(displaced, StateReuse::Preserve)?;
let gradient = calculation.gradient(&ScfOptions::default())?;
assert_eq!(gradient.gradient.dim(), (2, 3));
# Ok::<(), tb::Error>(())
```

[`properties`] contains optional response requests and results. [`Context`] and
[`TraceSink`] provide execution context and diagnostics. The `gxtb-audit` feature
enables released-binary observations and explicit replay snapshots.

## State ownership

A prepared system owns its structure and immutable geometry products. The
calculation session owns accepted electronic state and mutable work. State import
validates every spin-channel shape and moves the supplied storage. Compatible
geometry replacement preserves density and orbital allocations. Failed geometry
or interaction preparation leaves the active structure and state intact.

`GxtbCalculation::overlap` returns a borrowed matrix. Audit snapshots make explicit
copies and retain the prepared geometry cache. No electronic state is embedded in
an ordinary energy or gradient result.

## Dependency direction

The production package graph is:

```text
algebra   -> {}
mctc      -> {}
hdf5-lite -> {}
dftd4     -> {mctc}
revd4     -> {dftd4}
tb        -> {algebra, dftd4, hdf5-lite, mctc, revd4}
stda      -> {algebra, mctc, tb}
tb-cli    -> {mctc, stda, tb}
```

SCF receives immutable matrix inputs through a borrowed `ScfProblem`. Internal
method-runtime ownership, remaining reverse imports, scratch separation and
resident device authority are still being migrated. The current status and
remaining work are recorded in `docs/architecture.md`.

The [`electronic`] namespace owns shared electronic state and integral contracts.
Method parameter adapters live under their physical method owners. Numerical
kernel paths remain available to expert callers where required by decomposition
and validation; retired calculation facades have no forwarding aliases.

## Generated documentation contract

This overview is included by `lib.rs`. API item documentation and executable
examples are validated separately from numerical parity tests. The governed
public, all-feature and private-item documentation checks are:

```text
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked --offline
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked --offline
RUSTDOCFLAGS="-D warnings" cargo doc -p tb --all-features --document-private-items --no-deps --locked --offline
cargo test --workspace --doc --locked --offline
```

[`Gfn2`]: crate::xtb::Gfn2
[`Gxtb`]: crate::xtb::Gxtb
[`Gfn2Calculation`]: crate::xtb::Gfn2Calculation
[`GxtbCalculation`]: crate::xtb::GxtbCalculation
[`XtbModel`]: crate::xtb::XtbModel
[`XtbCalculation`]: crate::xtb::XtbCalculation
[`EnergyResult`]: crate::xtb::EnergyResult
[`GradientResult`]: crate::xtb::GradientResult
[`AtomicEnergyResult`]: crate::xtb::AtomicEnergyResult
[`properties`]: crate::properties
[`electronic`]: crate::electronic
[`Context`]: crate::Context
[`TraceSink`]: crate::TraceSink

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

let overlap = calculation.overlap()?;
assert_eq!(overlap.dim(), (calculation.basis().nao(), calculation.basis().nao()));

let state = calculation.take_state()?;
assert!(calculation.state()?.is_none());
calculation.replace_state(state)?;

let mut displaced = structure;
displaced.positions[1].x += 0.01;
calculation.replace_structure(displaced, StateReuse::Preserve)?;
let gradient = calculation.gradient(&ScfOptions::default())?;
assert_eq!(gradient.gradient.dim(), (2, 3));
# Ok::<(), tb::Error>(())
```

[`properties`] contains optional response requests and results. [`Context`] and
[`TraceSink`] provide execution context and diagnostics.

`Gxtb` exposes one active production physics contract: the maintained current-release
g-xTB model with energy, potential and derivative paths kept variationally consistent.
Paper-equation comparisons and executable-replay captures are validation evidence only;
they are not model-selection options and never alter a production `Gxtb` calculation.
The opt-in `gxtb-audit` feature exists solely for first-party recovery and provenance tools.

## State ownership

A prepared system owns its structure and immutable geometry products. The
calculation session owns accepted electronic state and mutable work. State import
validates every spin-channel shape and moves the supplied storage. Compatible
geometry replacement preserves density and orbital allocations. Failed geometry
or interaction preparation leaves the active structure and state intact.

`GxtbCalculation::overlap` and state accessors return fallible borrowed views,
propagating device readback errors and caching successful materialization. Audit
snapshots make explicit copies and retain the prepared geometry cache. No electronic state is embedded in
an ordinary energy or gradient result.

## Dependency direction

The production package graph is:

```text
algebra   -> {}
mctc      -> {}
dftd3     -> {mctc}
dftd4     -> {mctc}
revd4     -> {dftd4}
tb        -> {algebra, dftd3, dftd4, integral, atomio, solvation, spg, mctc}
stda      -> {algebra, mctc, tb}
tb-cli    -> {mctc, stda, tb}
```

`dftd4` owns the D4, D4S, and revD4 models and canonical GPU shaders.
`revd4` retains type-identical compatibility reexports. The independent molecular
`dftd4::webgpu::GpuD4` pass accepts explicit charges and supports direct device
input binding. The specialized TB SCF and periodic adapters reuse the shared
shader owner while retaining their own lifecycle and admission policies.

SCF receives immutable matrix inputs through a borrowed `ScfProblem` from a
single integral/H0 geometry owner. GFN2-specific Coulomb, repulsion and halogen
objects belong to its concrete prepared system; g-xTB constructs no inactive
GFN2 objects. Session-owned GPU telemetry distinguishes actual API payloads and
explicit buffer allocation from process peak RSS. The architecture and validation
scope are recorded in `docs/architecture.md`.

The [`electronic`] namespace owns shared electronic state and integral contracts.
Method parameter adapters live under their physical method owners. Numerical
kernel paths remain available to expert callers where required by decomposition
and validation; retired calculation facades have no forwarding aliases.

## Reusable response calculations

The independent `stda` crate accepts borrowed orbitals, occupations, energies and
dipole integrals through `ResponseInput`. `PreparedResponse` retains Cartesian
overlap, its Löwdin factor and response work across requests. Explicit state,
basis or geometry replacement invalidates only the corresponding products.
Repeated frequencies reuse a bounded cache of completed tensors; new frequencies
use reusable factor, pivot and right-hand-side storage. Result values own their
arrays and never alias the caller's mutable state.

Standalone xTB4sTDA and g-xTB adapters are available. A GFN2 input adapter requires
an explicit supported response-model selection; this provider does not establish
a separately parameterized GFN2 response method. The distinct source-derived
g-xTB TDA kernel and the released periodic model's molecular large-cell limit
remain separately documented model-scope boundaries.

The `stda` examples `response_input` and `caffeine_lifecycle` exercise independent
borrowing and deterministic caffeine 1/2/4/8-cluster lifecycle measurements.
Coordinates use Bohr, orbital energies Hartree, response frequencies/excitations
eV, and dipoles/polarizability atomic units. Session adapters require convergence;
external arrays retain explicit caller responsibility for geometry association.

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

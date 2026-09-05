# API stability classes

Repository policy checks the public root module classification below.

## Stable facade

```text
context electronic error properties xtb
```

Calculation clients use `tb::xtb::{Gfn2, Gxtb, ScfOptions}` and the concrete
`Gfn2Calculation` or `GxtbCalculation` returned by preparation. Runtime selection
uses the closed `XtbModel` and `XtbCalculation` enums. Energy, gradient and
atomwise operations have distinct result types; accepted electronic state stays
in the session until explicitly moved out.

## Expert public API

```text
ceh io param post_processing solvation
```

`param` and `post_processing` remain feature-gated. CEH has its own concrete
calculation interface. Native post-processing owns its scalar dictionary.

`tb::WebGpuTelemetrySnapshot` and `GxtbCalculation::gpu_telemetry` are opt-in
expert diagnostics. Counters are per calculation context, cumulative across state
and geometry changes, and count API payloads and explicit application GPU buffers.
They exclude driver-private allocations and physical bus traffic. The internal
`diagnostics` module remains private.

The `stda` crate exports `ResponseInput`, `StdaBasis`, `StdaOrbitals` and
`StdaSpinState` as its explicit response-data boundary. `prepare_xtb_ground_state`
owns standalone xTB4sTDA data; `prepare_gxtb_response` borrows converged electronic
arrays. Their Rustdoc documents units, matrix ordering, validation and ownership.
No separately parametrized GFN2 response method is implied by these data types.

## Audit API

```text
audit
```

`gxtb-audit` enables released-binary observations and replay. Audit matrix
snapshots explicitly own their copies; normal session overlap access is borrowed.

## Crate-private infrastructure

```text
experiment parallel
```

These modules provide development experiment tracking and internal threading.

## Numerical implementation modules

The following root modules expose existing numerical contracts to expert callers
and tests and remain hidden from the generated root index:

```text
adjlist basis blas classical container coulomb data disp external fit
integral lapack localization mesh multicharge ncoord optimize output pairwise
periodic_pair repulsion scf spin time wignerseitz
```

Their current visibility does not permit adding forwarding compatibility paths.
Independent numerical owners retain their canonical paths during the ownership
migration.

## Removed compatibility interfaces

The compiled root no longer exports `calculation`, `method`, `api`, `results`, or
`wavefunction`. Callers use concrete sessions and `electronic` directly.

The old SCF shell-Coulomb module, H0 integral re-exports, repulsion parameter
re-exports and g-xTB namespace aliases have been removed from compiled module
interfaces. Canonical owners are `xtb::gfn2::shell_coulomb`,
`electronic::integrals`, `xtb::gfn2`, and `xtb::gxtb` physical submodules.

Physical removal of retired source files is a separate required check. The
orphan-source test remains strict while the guarded removal is pending. Further
nominal aliases and internal shared runtime owners are still migration work;
this classification does not declare the full migration complete.

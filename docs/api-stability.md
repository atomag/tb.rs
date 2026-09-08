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

### Resident-state access (2026-09-07)

`GxtbCalculation::state()` and `XtbCalculation::state()` now return
`Result<Option<&ElectronicState>>`; their mutable counterparts return
`Result<Option<&mut ElectronicState>>`. Callers propagate the readback error
before testing whether a state exists, for example `calculation.state()?`.
Direct GFN2 and CEH accessors retain their existing infallible signatures.
This is a source-level API change; maintained CLI, response, test and example
consumers are migrated together.

Supported resident energy-only calculations retain density and MO coefficients
on the device. The first explicit state query reads both matrices and fills the
session's existing host storage. Subsequent queries borrow the cached state
without a transfer. `take_state`, gradients, atomwise analysis and geometry
replacement materialize pending matrices before requiring host ownership.
`reset_state` discards pending state without a readback. Consecutive energy calls
can restart from the device density directly. A device execution error during a
pending-state restart clears that state because its device generation may have
been overwritten; no stale host matrix is exposed.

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
`StdaSpinState` as its explicit response-data boundary. `PreparedResponse` retains
geometry and active-space work; `ResponseWorkStats` exposes its allocation/build
boundaries. `prepare_xtb_ground_state` owns standalone xTB4sTDA data;
`prepare_gxtb_response` borrows caller-verified converged arrays. Session adapters
check convergence; `prepare_gfn2_response` also requires an explicit supported
response-model choice. This provider adds no separately parameterized GFN2 model.

Coordinates are Bohr, orbital energies Hartree, excitation/frequency inputs eV,
and dipoles/response tensors atomic units. Borrowed coefficients have AO rows and
MO columns. Results own their arrays. Explicit input or geometry replacement
invalidates the corresponding caches transactionally. Geometry products survive
frequency changes, scratch capacity survives compatible shape changes, and at
most eight completed dynamic tensors are retained. Existing method and shape
errors remain errors; unconverged session states are rejected.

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

Retired source files have been physically removed; the unchanged strict audit
reports zero orphan Rust sources. GFN2-specific model objects belong to its
concrete prepared system. The shared SCF geometry owns one lifetime pin for H0 and
integrals and supplies a borrowed problem to numerical kernels. Explicit internal
method dispatch remains separate from this public API classification.

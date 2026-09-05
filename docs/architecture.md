# Calculation ownership and repository governance

This document distinguishes implemented boundaries from remaining migration work.
Numerical formulas, captured references and parity tolerances are unchanged by
the ownership migration.

## Supported public facade

`tb::xtb::{Gfn2, Gxtb}` own method configuration and prepare concrete
`Gfn2Calculation` and `GxtbCalculation` sessions. `XtbModel` and `XtbCalculation`
provide closed dispatch for the CLI. CEH has a separate concrete session.

`energy`, `gradient` and `atomic_energies` return `EnergyResult`, `GradientResult`
and `AtomicEnergyResult`. Accepted electronic state belongs to the calculation;
`take_state` and `replace_state` transfer ownership explicitly. The public result
owner is `xtb/result.rs` and has no electronic-state field.

`tb::audit` remains the feature-gated released-binary observation boundary.
Compatibility calculator traits, builders, request objects and forwarding aliases
are excluded from the new public calculation interface.

## Package dependency graph

The governed production graph is:

```text
algebra      -> []
mctc         -> []
hdf5-lite    -> []
dftd3        -> [mctc]
dftd4        -> [mctc]
revd4        -> [dftd4]
tb           -> [algebra, dftd3, dftd4, hdf5-lite, mctc, revd4]
stda         -> [algebra, mctc, tb]
tb-cli       -> [mctc, stda, tb]
```

DFT-D3 numerical kernels are owned by `dftd3`, with no `tb` dependency.
`tb::disp::d3` retains the tight-binding lifecycle adapter. Shared lattice
construction and cutoffs are owned by `mctc::lattice`.

DFT-D4 coefficient algorithms and DFT-revD4 reference data have independent
package ownership. `dftd4` owns generic D4/D4S models and depends only on `mctc`
among first-party packages. `revd4` owns the g-xTB reference tables and tanh
charge scaling and depends only on `dftd4`. Neither package imports `tb`, SCF
state or method execution policy.

## Module ownership

Both maintained calculation sessions retain their concrete method configuration.
Each prepared system owns the input structure. Sessions own the accepted
`ElectronicState` and reusable work buffers.

Geometry replacement prepares the next system and validates state compatibility
before changing the active session. Installed interaction owners are moved after
their geometry update succeeds with a fresh cache. Failed preparation leaves the
old structure and accepted matrix allocations intact. Preserved state retains its
matrix allocations; reset leaves the state slot empty.

`scf::problem::ScfProblem` is a reference-only view of prepared H0, integral and
projection data. Passing this view through the driver, initial guess and resident
execution does not clone matrix storage or reference counts.

`GxtbCalculation::overlap` borrows the prepared normal-basis overlap. Explicit
audit snapshots copy the requested matrices while retaining the prepared runtime
cache. Audit execution reuses the session runtime.

`tb::disp::d4` is the tight-binding lifecycle adapter over `dftd4` and `revd4`.
The closed `DispersionCorrection` owner selects none, boxed D3 or boxed D4.
Only D4 enters the charge-dependent SCF path through the borrowed `scf_d4`
accessor. D3 remains in the charge-independent classical ledger.

Canonical generic facilities remain `tb::blas`, `tb::lapack`, `tb::parallel`,
`tb::electronic::hdf5`, and `tb::solvation::lebedev`. Native post-processing owns
`post_processing::dictionary`.

### Internal ownership work still pending

The public session migration is implemented. The following internal work remains:

* consolidate `PreparedSinglepointScfState` and method runtime data into
  method-owned system/work structures;
* replace the remaining `Arc<PreparedSystem>` storage paths and H0/integral
  storage wrappers with the prepared system's borrowed problem;
* remove reverse `scf` imports of xTB implementations and finish static method
  adapter dispatch;
* separate accepted electronic state from mapping, projector and derivative
  scratch;
* consolidate resident GPU authority and transfer reporting;
* remove remaining nominal compatibility aliases and physically remove retired
  source files through the guarded removal operation.

No orphan-source exemption or compatibility shim is used to declare these steps
complete.

### Dispersion lifecycle

`dftd3`, `dftd4` and `revd4` own the numerical implementations; `tb::disp`
contains the tight-binding lifecycle adapters. D3 remains in the
charge-independent energy path. D4 can contribute to SCF. Concrete
method configurations distinguish native dispersion from explicit D3 ablations.
The current internal `DispersionCorrection` owner is retained until the remaining
method-local runtime split is completed.

## STDA response boundary

`stda::ResponseInput` contains the response model, AO basis, logical orbital
channels and three common-origin electric-dipole matrices. Its solver methods
consume borrowed data and have no calculation-session dependency. The constructor
validates dimensions and finite values. Coefficients are `(nao, nao)` with AO rows
and MO columns; orbital energies are in Hartree, structure coordinates in Bohr,
and response request frequencies and excitation energies in eV. Occupations count
electrons per spatial orbital. Electric dipoles and polarizabilities use atomic
units. Matching geometry/AO ordering and SCF convergence remain caller obligations.

`prepare_xtb_ground_state` retains the separate xTB4sTDA ground-state route and
returns owned data. `prepare_gxtb_response` and existing g-xTB session adapters
borrow accepted coefficients and energies. Unrestricted occupations are borrowed;
restricted raw alpha/beta occupations require one logical `O(nao)` sum. The basis
metadata and electric-dipole integrals are prepared once per response input. A
subsequent response request does not re-import the ground state. The response-only
constructor also accepts caller-owned basis and integrals by reference.

The existing std2-compatible linear-response gauge copies coefficients only when
rotating a degenerate orbital pair. Input orbitals remain unchanged. Active-space
solver arrays still allocate; this interface does not claim an allocation-free
response algorithm. Response workspace still constructs the Cartesian overlap
and its Löwdin factor using the existing response-specific basis convention;
these differ from the ground-state spherical overlap. Their reuse across requests
remains separate work. `ResponseInput::new` uses the established `StdaXtb` or
`StdaGxtb` response models. A separately parametrized GFN2 response model and the
distinct `GxtbTda` kernel have not been added by this ownership refactor.

The standalone `cargo run -p stda --release --offline --example response_input`
example passes explicit borrowed arrays. `crates/stda/tests/response_input.rs`
checks closed/open-shell parity, SOS/linear response, caller allocation addresses,
column-major input and invalid-array/request errors.

## Testing tiers

Fast validation includes AST rule tests, default compilation, all supported
calculation targets, concrete API tests and ownership regression tests. Numerical
validation includes captured one-center and molecular energy/charge/force tests,
shell-Coulomb derivatives, solvation and feature-gated periodic/recovery fixtures.

Ownership tests check matrix addresses as well as values, malformed spin-channel
shapes, moved state import/export, solvation retention and failed geometry
preparation. Snapshot tests verify that exporting matrices leaves the prepared
geometry usable.

AST rule tests include negative examples for strings, unrelated identifiers,
application-local namespaces, restricted visibility and Rust macro token trees.
Each codemod is applied only to its reviewed file scope.

Supported production and maintained-target checks are:

```text
cargo check --workspace --all-features --lib --bins --examples --locked --offline
cargo check -p tb -p tb-cli -p stda --all-features --all-targets --offline
ast-grep test -c tools/ast-grep/sgconfig.yml --skip-snapshot-tests
```

`hdf5-lite` omits upstream-only `tempfile` and system-HDF5 test dependencies. Its
production targets and the maintained calculation test targets have separate
validation scopes.

## Lint policy

Workspace packages retain inherited lint policy. `dbg!`, `todo!` and
`unimplemented!` remain denied. Numerical translation allowances preserve direct
Fortran/LAPACK correspondence. Migration commits must keep formula changes
separate from structural changes.

## Vendor integrity

All vendored checksum files remain authoritative. The migration does not modify
vendor code, numerical reference arrays or fixture tolerances.

## Performance review

The lifecycle benchmark uses concrete method preparation and persistent sessions.
It distinguishes fresh sessions, fresh electronic state, fixed restart state and
same-topology geometry replacement. GPU policy is selected on the method before
preparation. Benchmark output states whether restart restoration is included in
wall time. Report timing and process RSS separately; cold preparation, warm SCF,
and state-transfer work have different measurement boundaries.

### Native GPU telemetry

`GxtbCalculation::gpu_telemetry` returns cumulative, session-owned counters when
`TB_DEBUG_WEBGPU_TELEMETRY=1` was set before context creation. `None` means that
no instrumented native context exists. Use `WebGpuTelemetrySnapshot::delta_since`
between completed operations. Counters survive electronic resets and geometry
replacement; independent calculation contexts do not contribute to each other.

`buffer_bytes` sums explicit application `Buffer::size()` allocations. Initial
mapped writes and subsequent queue/belt writes are reported separately, so total
host payload is `initialization_bytes + upload_bytes`. Readback payload excludes
alignment padding; `staging_bytes` includes it and measures cumulative readback
traffic rather than live storage. Private driver/`wgpu` staging allocations and
physical memory-bus traffic are outside this measurement boundary. Peak process
RSS is measured separately with macOS `time -l`; it is not a per-operation delta.

Geometry changes continue to invalidate geometry-dependent resident matrices.
Identical immutable uniform payloads can reuse calculation-local handles across
geometry updates. The cache compares complete bytes and length, never overwrites
an existing buffer, and retains at most 64 buffers of at most 256 payload bytes.
Its bounds control resource retention only; they do not select a numerical method.

The instrumented pre-optimization and paired A/B records for this continuation
are `benchmarks/architecture-continuation-20260905-before.json` and
`benchmarks/architecture-continuation-20260905-final-paired.json`. The earlier
`architecture-continuation-20260905-paired.json` remains as an intermediate
measurement. The final formatted build was measured again because its binary
checksum changed. Timing, RSS and API payloads are kept together with commands
and binary checksums. These measurements cover two molecular fixtures and four
native lifecycle modes. Other GPU workloads require separate verification.
See `architecture-continuation-2026-09-05.md` for actual outcomes and open gates.

## Architecture audit

The `architecture-audit` tool records source dependencies and public exposure.
The orphan-source test remains active. Removing an old module declaration is
insufficient while its unreferenced implementation remains in the repository.
Generated audit reports must be refreshed after the final physical source cleanup;
existing graph-budget checks must remain enforced.

## Governed Rustdoc publication

The three governed views remain `rustdoc-public`, `rustdoc-all-features`, and
`rustdoc-private`. The crate overview is included by `lib.rs`; executable examples
must use concrete sessions and canonical type owners.

```text
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked --offline
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked --offline
RUSTDOCFLAGS="-D warnings" cargo doc -p tb --all-features --document-private-items --no-deps --locked --offline
cargo test --workspace --doc --locked --offline
```

The existing publication workflow controls Pages deployment. Source cleanup,
private-item documentation and remaining nominal alias removal are required
before this migration can be marked complete.

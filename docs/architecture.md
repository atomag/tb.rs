# Calculation ownership and repository governance

This document records the maintained calculation and response ownership boundaries.
Structural optimizations preserve numerical formulas. External-reference and
CPU/GPU comparisons use the approved relative tolerance 1e-3 plus a documented,
observable-specific absolute floor. Convergence, finite values and valid shapes
remain independent requirements. Historical records retain their original gates.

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
tb-core      -> [algebra, dftd3, mctc]
tb-scf       -> [algebra, tb-core]
tb-gfn2      -> [mctc, tb-core]
tb-gxtb      -> [mctc]
tb-revgxtb   -> [algebra, tb-core]
tb-shaders   -> []  # GPU-only; Naga is an external build dependency
tb           -> [algebra, dftd3, dftd4, hdf5-lite, mctc,
                 tb-core, tb-scf, tb-gfn2, tb-gxtb, tb-revgxtb,
                 tb-shaders (optional)]
stda         -> [algebra, mctc, tb]
tb-cli       -> [mctc, stda, tb]
```

DFT-D3 numerical kernels are owned by `dftd3`, with no `tb` dependency.
`DispersionCorrection` in `crates/tb/src/disp/correction` supplies the tight-binding
lifecycle adapter; the obsolete `tb::disp::d3` module has been removed. Shared
lattice construction and cutoffs are owned by `mctc::lattice`.

DFT-D4 coefficient algorithms and DFT-revD4 reference data have one numerical
owner: `dftd4`. It owns the generic D4/D4S models, g-xTB reference tables and tanh
charge scaling, and depends only on `mctc` among first-party packages. `revd4`
is a compatibility facade over `dftd4`. Neither package imports `tb`, SCF state
or method execution policy.

## Numerical implementation crates

The first theory-workspace migration gives numerical code and its unit tests
independent compilation owners. `tb-core` owns shared errors, Hamiltonian
contracts, trace routing, coordination contracts and LAPACK-flavoured algebra
wrappers. `tb-scf` owns DIIS, density mixing and convergence. `tb-gfn2` owns GFN2
parameter assembly and coordination-number kernels. `tb-gxtb` owns canonical
g-xTB tables and repulsion kernels. `tb-revgxtb` owns RCCSD(T), staged AO-to-MO
transformations and semilocal XC. Original public `tb` paths re-export these
implementations without copying numerical arrays or adding dynamic dispatch.

`tb-shaders` owns validation, include expansion and direct/precompiled catalogs.
It parses each WGSL module once and preserves entry-specific SPIR-V identities.
The canonical shader assets remain under `crates/tb/shaders` and
`crates/dftd4/src/shaders`; this keeps existing generation/provenance paths stable.
CPU-only `tb` builds have no shader build script, Naga or wgpu dependency.

Prepared calculations, private theory-to-SCF adapters, basis construction,
accepted-state ownership, geometry caches and resident GPU graphs still belong to
`tb`. A separate `tb-runtime` or `tb-webgpu` package is not part of this first
migration. Moving those owners requires disentangling their existing shared
lifecycle contracts. The numerical split creates useful build boundaries now
without changing those contracts or the scientific algorithms.

`scripts/check_theory_workspace.py` enforces the package direction and generator
owners. `benchmarks/gxtb-fast-regression.py` includes every numerical-owner unit
suite in its existing shared CPU-phase time budget. See
[`theory-workspace.md`](theory-workspace.md) for development commands and ownership.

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

`tb::disp::d4` is the tight-binding lifecycle adapter over the unified `dftd4` owner.
The closed `DispersionCorrection` owner selects none, boxed D3 or boxed D4.
Only D4 enters the charge-dependent SCF path through the borrowed `scf_d4`
accessor. D3 remains in the charge-independent classical ledger.

Canonical integration-facing generic facilities remain `tb::blas`, `tb::lapack`, `tb::parallel`,
`tb::electronic::hdf5`, and `tb::solvation::lebedev`. Native post-processing owns
`post_processing::dictionary`.

### Internal ownership and lifetime pins

GFN2-specific Coulomb, repulsion and halogen objects belong to `Gfn2System`.
`GxtbSystem` retains its own prepared graph and constructs no inactive GFN2
objects. Shared execution borrows the applicable model through the concrete
method contract; missing required GFN2 input is an error.

`PreparedSinglepointScfState` transfers an incoming prepared owner into its
method runtime. Its pending slot is empty after successful preparation.
`ScfGeometryStorage` owns one integral/H0 pair or one lifetime pin to the prepared
g-xTB graph, with an optional backend H0 override. The solver receives only
`ScfProblem` references. The ownership regression checks three strong references
in its isolated setup (caller, method runtime, geometry) and unchanged matrix
addresses. Failed preparation retains the incoming graph for a corrected retry.

The shared orchestration and closed method-runtime dispatch remain explicit
internal implementation details. Remaining Arc handles pin immutable graph or
device-cache lifetimes; they do not duplicate the prepared numerical matrices.
Geometry updates invalidate dependent buffers; electronic resets retain valid
geometry work. Retired source files have been physically removed and the strict
orphan-source audit reports zero. No exemption is used.

### Dispersion lifecycle

`dftd3`, `dftd4` and `revd4` own the numerical implementations; `tb::disp`
contains the tight-binding lifecycle adapters. D3 remains in the
charge-independent energy path. D4 can contribute to SCF. Concrete
method configurations distinguish native dispersion from explicit D3 ablations.
The internal `DispersionCorrection` is the sole closed owner of the selected
correction. Numerical kernels and parameter tables remain in independent crates;
calculation-specific caches stay with the session work.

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

`ResponseInput::prepare` creates a `PreparedResponse` with one geometry snapshot,
Cartesian response overlap, Löwdin factor and geometry interaction data. These
use the response-specific basis convention, distinct from spherical ground-state
overlap. Repeated spectrum, SOS and linear-response requests reuse these products.
Only one spectrum and one linear-response active space are retained at a time.

The std2-compatible response gauge uses copy-on-write for a rotated degenerate
pair, preserving caller orbitals. Linear response retains A+B and the A-B inverse;
the original A-B allocation is released after inversion. A single contiguous pass
assembles the frequency-dependent packed operator. Factor, pivot and RHS capacity
is reused through active-space shape changes. The static tensor and eight dynamic
3x3 tensors are cached by the actual f32 frequency operator. New frequencies
require factorization, while cached operators require no matrix traversal.
`ResponseWorkStats` distinguishes builds, factorizations, scratch capacity and
retained packed-matrix bytes; these are separate from process RSS.

Replacing electronic input clears state-dependent products and tensor caches;
unchanged AO functions retain geometry work. Geometry or AO-function changes
rebuild overlap and Löwdin preparation. Invalid replacement leaves the prior
prepared response usable. Public inputs validate dimensions, atom/AO maps, finite
values, method choice and request scope; session adapters also check convergence.

`prepare_gfn2_response` borrows a converged GFN2 session with an explicit
`StdaXtb` or `StdaGxtb` response-model choice. This is a ground-state provider,
with no claim of a separately parameterized GFN2 response method. The distinct
source-derived `GxtbTda` kernel and the released periodic model's molecular
large-cell ground-state limit remain separate documented model-scope limitations.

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
ast-grep test -c tools/ast-grep/sgconfig.yml
cargo test --workspace --release --locked --offline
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

All vendored checksum files remain authoritative. Numerical reference arrays
remain source-owned. The periodic STDA reference now records an independent
Fortran std2 calculation on frozen native orbitals, with input/output/binary
checksums and the previous Rust-only self-reference retained in its provenance.
The approved relative tolerance policy is recorded independently from code fixes.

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

Complete GPU Fock tickets overwrite the destination directly. The combination
shader writes both triangles from the canonical upper entries, removing host
zeroing, accumulation and subsequent symmetry passes. Partial tickets retain
additive semantics. A hardware test poisons redundant inputs and checks exact
symmetry and the canonical expression. Scalar readback converts directly into its
final f64 allocation. Device payload counters measure API requests; reducing host
passes can improve memory traffic without changing GPU payload bytes.

`caffeine_lifecycle` constructs deterministic 1/2/4/8-monomer clusters from
`bench_data/caffeine.xyz`, verifies its SHA-256 and checks intermolecular distances.
They are constructed benchmark geometries. The runner records original transforms,
charge/spin, SCF convergence, energies, roots, oscillator strengths and response
tensors, together with timing, RSS and GPU allocation/transfer counters. Final
paired runs use frozen correctness-equivalent binaries and isolated serial runs.

Earlier CO2/07-mb33 measurements and interrupted candidate caffeine measurements
are historical evidence with their original scope. Current results and exact
source/binary provenance are recorded in `five-item-closure-2026-09-05.md`.

## Architecture audit

The `architecture-audit` tool records source dependencies and public exposure.
The orphan-source test remains active. Removing an old module declaration is
insufficient while its unreferenced implementation remains in the repository.
Generated audit reports and graph budgets are checked on the final source. The
strict zero-orphan test and existing graph-budget checks remain enforced.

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

The publication workflow validates the `xtb` and `electronic` public entry points
and the private SCF view before Pages deployment. The removed `calculation` entry
must remain absent. Completion evidence is tied to final test logs and Git hashes.

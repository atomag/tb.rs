# Final architecture and governance

This document records the package and module boundaries after the phased architecture migration. It is normative for first-party imports, dependency direction, lint ownership, and test selection.

## Supported public facade

Calculation-facing code uses `tb::calculation` for `CalculationRequest`, `CalculationResult`, `Calculator`, `CalculatorBuilder`, `CalculationOptions`, and `PreparedCalculation`. Maintained method identities and constructors use `tb::method::{XtbCalculator, XtbMethod}`. Binary archaeology, recovery observations, and replay primitives use `tb::audit`, which exists only with the `gxtb-audit` feature.

Implementation modules remain available where numerical decomposition requires them. They are organized around equation and storage ownership, and they do not define a second calculation contract.

## Package dependency graph

The production workspace graph is exact and acyclic:

```text
algebra      -> []
mctc         -> []
hdf5-lite    -> []
dftd4        -> [mctc]
revd4        -> [dftd4]
tb           -> [algebra, dftd4, hdf5-lite, mctc, revd4]
stda         -> [algebra, mctc, tb]
tb-cli       -> [mctc, stda, tb]
```

The DFT-D4 coefficient engine and DFT-revD4 reference model are independent numerical owners. `dftd4` contains generic D4/D4S models and depends only on `mctc` among first-party packages; `revd4` contains the g-xTB-specific reference tables and tanh charge scaling and depends only on `dftd4`. Neither package imports `tb`, SCF state, or calculator policy. The remaining `tb` modules exchange theory-specific state through shared calculation and SCF contracts; splitting those mutually coordinated modules would create facade crates or cyclic dependencies without isolating another independent numerical owner.

## Module ownership

`tb::calculation` owns the request/result contract and the public calculator trait. `tb::method` owns maintained method identities and constructors. The private calculator implementation modules assemble concrete runtime state.

`tb::scf` owns method-neutral iteration, convergence, occupation, mixing, eigensolver, and Fock-provider control. GFN2 and g-xTB implement the hook boundary while retaining theory-specific energy, potential, and response owners.

`tb::xtb::gxtb` is organized by physical role: charge expansion, exchange, multipole electrostatics, spin polarization, environment, preparation, response, and model assembly. `tb::audit` is the only external boundary for recovery and released-binary observation code.

Generic facilities have one owner inside `tb`: `tb::blas`, `tb::lapack`, `tb::parallel`, and `tb::wavefunction::hdf5`. Generic D4/D4S equations, EEQ charges, coordination numbers, damping, and molecular dispersion evaluation are owned by the standalone `dftd4` package. g-xTB DFT-revD4 tables and charge scaling are owned by the standalone `revd4` package. `tb::disp::d4` is the tight-binding lifecycle adapter over those packages. Lebedev quadrature is owned by `tb::solvation::lebedev`.

### Dispersion lifecycle and dispatch

`tb::disp::d3` and `tb::disp::d4` are independent directory modules. D3 owns its charge-independent coordination interpolation, rational pair term, ATM term, source tables, and dedicated parity tests. D4 owns the tight-binding lifecycle adapter around the standalone D4 coefficient engines; its numerical core, concrete runtime methods, and tests are separate files.

Maintained calculators store one closed `DispersionCorrection` owner with exactly three variants: none, boxed D3, and boxed D4. Boxing keeps the calculator field at the former two-word size and preserves one allocation per active model. Family selection, geometry rebuilding, and D4 diagnostics use inherent enum methods instead of virtual calls.

Only D4 can enter the electronic SCF path. `DispersionCorrection::scf_d4` performs the exhaustive family match and returns `Option<&D4Dispersion>` directly to the prepared SCF boundary. D3 remains entirely in the non-SCF classical ledger. No trait-object entry point, compatibility dispatcher, fallback, or alias remains in the dispersion migration surface.

## Lint policy

Maintained workspace packages inherit the root Clippy policy. `dbg!`, `todo!`, and `unimplemented!` are denied. Source-translated numerical code retains local allowances where a mechanical rewrite would obscure LAPACK/Fortran correspondence. The shared `dlatrd` output wrapper has one documented `mut_from_ref` exception whose caller partitions disjoint mutable ranges.

`hdf5-lite` keeps a local lint table because it is a curated upstream-derived implementation. Its table includes the same hard placeholder/debug bans plus narrow translated-code allowances.

## Vendor integrity

Every file named by a vendored `.cargo-checksum.json` must exist and match its recorded SHA-256 digest. Repository policy checks the complete vendor tree. `.gitignore` explicitly re-includes `vendor/**/src/target/**`, because a Rust source module may legitimately use the directory name `target`.

## Testing tiers

Tier 1, fast governance, runs formatting, the default all-target compile graph, the supported all-feature production graph, actionable Clippy, forced workspace documentation examples, public API policy, repository policy, and one GFN2 plus one g-xTB molecular smoke test.

Tier 2, scientific feature coverage, runs molecular parity, one-center parity, periodic D4, periodic g-xTB workflow, and finite-difference AES tests.

Tier 3, full default regression, runs `cargo test --workspace --locked --offline`, including unit, integration, and documentation tests enabled by default.

Tier 4, recovery audit, explicitly enables `recovery-tests` or `recovery-tools`. These tests can inspect released-binary contracts without becoming production runtime selectors.

The supported all-feature production check is:

```text
cargo check --workspace --all-features --lib --bins --examples --locked --offline
```

The localized `hdf5-lite` package deliberately sets its library test target to `test = false` and omits upstream-only `tempfile` and system-HDF5 cross-check dependencies. Consequently, the governance matrix checks all production libraries, binaries, and examples under all features, while maintained explicit integration targets are compiled or run separately.

## Performance review

Release performance is compared against the Phase 0 commit using identical binaries, fixtures, thread limits, and repeated high-resolution batches. On the 70-atom C10 fixture, Phase 5 changed GFN2 median time by +0.39% and RSS by +0.32%, while g-xTB median time changed by -0.17% and RSS by +0.23%. The complete protocol and absolute values are recorded in `architecture-migration.md`.

## Generated Rust documentation

The generated crate overview is owned by `crates/tb/src/overview.md` and included
from `crates/tb/src/lib.rs`. API details belong on their Rust items as `//!` and
`///` documentation. Hand-written architecture records describe governance and
migration history; they do not duplicate field-by-field API documentation.

The fast CI tier builds default public, all-feature public, and private-item
maintainer documentation without dependency documentation, treating every
warning as an error:

```text
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked --offline
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked --offline
RUSTDOCFLAGS="-D warnings" cargo doc -p tb --all-features --document-private-items --no-deps --locked --offline
```

The first command validates the default consumer surface, the second validates
all feature-gated public APIs, and the third renders private `tb` implementation
items for maintainers. Doctests remain a separate executable documentation gate.

## Source dependency inversion plan

The Cargo package graph is acyclic and mechanically pinned. A source-level audit
still finds a large strongly connected component spanning method-neutral
infrastructure and method implementations. The cleanup sequence is therefore:

1. maintain a complete documented facade in `tb::calculation`, `tb::method`,
   `tb::properties`, `tb::error`, and `tb::context`;
2. move shared contracts into method-neutral owners before moving algorithms;
3. remove dependencies from generic SCF, basis, integral, and wavefunction code
   into `xtb` and `ceh` implementation modules;
4. reduce compatibility exports only after first-party consumers use the facade;
5. reconsider crate extraction after the module graph becomes acyclic.

This sequence prevents a package split from merely reproducing the current
source cycle across crate boundaries.

## D1: canonical calculation contract owner

`crates/tb/src/calculation/api.rs` is the sole owner of `Calculator`,
`CalculatorBuilder`, `CalculationRequest`, and `CalculationResult`. Concrete
constructor methods are inherent implementations in the xTB and CEH owners. The
neutral contract exposes `Any`-based checked downcasting, while the xTB module
provides the compatibility `dyn Calculator::as_xtb` extension. Consequently the
calculation contract no longer imports a concrete method implementation or a
parallel calculator module. Repository policy rejects restoration of
`src/calculator.rs` and rejects `crate::xtb`/`crate::ceh` references in the
contract owner.

## D2: method-neutral electronic contracts

`tb::electronic` is the canonical shared state boundary. Sparse overlap and
multipole storage, traversal descriptors, and SCF projection caches are owned by
`electronic::integrals`. xTB H0 retains generation and transformation algorithms
and reexports the public data types for compatibility. SCF, wavefunction, and
method adapters import the neutral owner directly; repository policy rejects
compatibility-path use for these shared contracts in generic consumers.

## D3: method-owned GFN2 adapters

GFN2 parameter-table selection and projection are owned by
`xtb::gfn2::adapters`. Generic basis, Coulomb, repulsion, and SCF modules retain
reusable numerical kernels and data structures. The GFN2 shell-Coulomb
implementation is physically owned by `xtb::gfn2::shell_coulomb`; the former SCF
path is a temporary compatibility export scheduled for D4. Public inherent
constructor syntax remains unchanged.

## D4: classified compatibility surface

Every public root module is assigned a stability class in
`docs/api-stability.md`. Stable and expert modules remain visible in generated
Rustdoc. Public translated implementation modules remain source-compatible while
being hidden from the generated root index. First-party callers use canonical
`electronic` and `xtb::gfn2` paths; the displaced H0 integral, shell-Coulomb, and
GFN2 repulsion accessor paths are hidden deprecated aliases.

## Architecture audit

The dependency-free `architecture-audit` workspace tool scans `crates/tb/src`
and constructs a deterministic graph from explicit top-level `crate::module`
references. It records fan-in, fan-out, Tarjan strongly connected components,
forbidden reverse edges from method-neutral facades, and root API exposure.
`docs/architecture-audit.md` is generated output. The checked baseline in
`tools/architecture-audit/baseline.txt` contains monotonic upper bounds: edge
count, largest SCC, and public exposure may stay equal or decrease, while the
forbidden reverse-edge budget is permanently zero. CI rejects stale reports and
budget regressions with:

```text
cargo +nightly run -p architecture-audit --locked --offline -- --check
```

Routine graph changes refresh the report with `--write`. Updating an upper-bound
baseline requires the explicit `--write-baseline` option and architecture review.

## D5: executable architecture metrics

D5 makes the source dependency audit executable and CI-owned. The tool, generated
report, upper-bound baseline, repository policy, and CI command form one governed
contract. It adds no third-party dependency and does not participate in runtime
calculation code.

## Governed Rustdoc publication

The `rustdoc` workflow builds three independent documentation trees in isolated
Cargo target directories:

- `rustdoc-public`: default-feature workspace documentation and the GitHub Pages
  source artifact.
- `rustdoc-all-features`: workspace documentation with every supported feature.
- `rustdoc-private`: all-feature `tb` documentation including private and hidden
  compatibility items for maintainers.

Every view treats Rustdoc warnings as errors, uses the checked offline dependency
set, provides a root landing page for `tb/index.html`, and is uploaded as a review
artifact. Pull requests build and validate all three views without requesting
Pages permissions. Pushes to `main`, version tags, and manual dispatches also
upload the public tree as `github-pages`. A separate deployment job owns the only
`pages: write` and `id-token: write` permissions, targets the protected
`github-pages` environment, and serializes deployments through the `pages`
concurrency group.

## D6: published documentation contract

D6 makes generated documentation a release artifact with independently reviewable
public, all-feature, and maintainer views. Repository policy governs the build
commands, artifact names, action major versions, event boundary, deployment
permissions, environment, and public landing path.

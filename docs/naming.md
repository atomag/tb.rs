# Naming conventions

Active names describe a physical quantity, operation, data layout, or execution policy.
A module supplies the domain context: use `gxtb::charge::Expansion`,
`gxtb::exchange::Fock`, and `gxtb::spin::Polarization`. Avoid repeating the model
and domain in compatibility type synonyms.

GFN2 and g-xTB share the `method`, `system`, and `calculation` roles. GFN2's
parameter tables and component construction stay crate-private under its own
namespace. The ownership and visibility contract is specified in
`docs/method-layout.md`; matching roles do not require identical public APIs
for capabilities supported by only one method.

## Canonical API

| Concern | Canonical path |
| --- | --- |
| Model and prepared system | `tb::xtb::gxtb::{Model, PreparedSystem, ResponseLevel}` |
| Atomic environment | `tb::xtb::gxtb::environment::{AtomicEnvironment, AtomMap}` |
| Shell charge expansion | `tb::xtb::gxtb::charge::{Expansion, Energy, FirstOrder, SecondOrder, ThirdOrder, FourthOrder}` |
| Combined exchange | `tb::xtb::gxtb::exchange::{Fock, Energy}` |
| Individual exchange terms | `tb::xtb::gxtb::exchange::mulliken::{Fock, Kernel}` and `exchange::onsite::Fock` |
| Multipole electrostatics | `tb::xtb::gxtb::multipole::electrostatics::{Electrostatics, DampingParameters, EnergyTerms}` |
| Spin polarization | `tb::xtb::gxtb::spin::Polarization` |
| SCF execution | `tb::xtb::gxtb::scf::{ExecutionPolicy, OneElectronPolicy, IterationPolicy, AdapterSelector}` |
| SCF runtime cache | `tb::xtb::gxtb::scf::RuntimeCache` |
| One-electron contributions | `tb::xtb::gxtb::one_electron::{Hamiltonian, Energy}` |
| Fixed-density audit | `tb::audit::{ComponentSources, ComponentFockAssembly, FockReplay}` |
| Exchange audit | `tb::audit::exchange` |

For callers that use several physical components, import `tb::xtb::gxtb` and
qualify the component. This keeps `charge::Energy` and `exchange::Energy`
unambiguous. Same-name facade re-exports expose a single nominal type; retired
long-form synonyms and forwarding modules are removed.

## Tools and test categories

`gxtb-audit` remains the library's opt-in binary-audit API. The CLI's
`audit-tools` feature builds tools in `app/examples/audit/`. Parity tools live
in `app/examples/parity/`; developer benchmarks live in `app/examples/bench/`.
The cycle replay example is `gxtb_scf_cycle_replay`, and its source file has the
same stem. The GPU lifecycle benchmark calls the existing host/device bridge
policy `bridge` and records it as `webgpu_bridge`.

`binary-audit-tests` selects released-binary acceptance tests.
`diagnostic-tests` selects investigation and exploratory tests. They continue
to enable distinct test sets even though both depend on `gxtb-audit`.
`slow-tests`, `periodic-tests`, `parity-tests`, and `finite-difference-tests`
retain their separate purposes.

Function names describe the assertion or operation. Recovery-plan IDs such as
`o11_6_` belong in historical provenance, outside active function identifiers.
Use `released` when a test compares against a released binary, and `reference`
when it compares with a reference implementation. Genuine restart-compatibility
checks and recovery from invalid input retain those terms.

## Numerical and format boundaries

CEH's distinct integral transforms use `*_ceh_layout`; their arithmetic and
parametrization-specific behavior remain separate from the shared transform.
Generic non-g-xTB shell-Coulomb predicates use `uses_generic_*` names.

Parity text writers use `write_parity_text`, `write_singlepoint_parity_text`,
and `write_singlepoint_parity_text_from_file`. Their output format remains the
existing parity key/value format. Diagnostic exchange labels use the current
combined/separate exchange terminology.

Captured fixtures, binary descriptor labels, scientific references, and paths
under `var/gxtb_recovery/` retain their evidence identity. Memory aliasing is a
mathematical or storage relationship and is independent of obsolete API synonyms.

## Migration and enforcement

The September 29, 2026 migration removes the `recovery-tools` and
`recovery-tests` feature names, the `audit::exchange_recovery` namespace, the
old `examples/recovery/` tool paths, and the long-form compatibility types.
Consumers must migrate directly to the names above; no old-name aliases are
provided. For example, `GxtbMfxOfxDenseFock` becomes `gxtb::exchange::Fock`,
`GxtbShellTbRuntime` becomes `gxtb::charge::Expansion`, and
`ScfGxtbScfPolicy` becomes `gxtb::scf::IterationPolicy`.

The source-text naming and repository-policy test targets were retired in
November 2026. Public interface compatibility is exercised by compiled API
integration tests and compile-fail examples. Workspace crate dependencies are
checked using Cargo metadata. Naming conventions remain documented here.

## September 29, 2026 verification

The migration removes 36 distinct obsolete compatibility type names, migrates
151 recovery-stage-prefixed functions, and moves seven source files. Canonical
SCF policy names and current diagnostic labels are migrated with their callers.
No forwarding aliases or deprecated-name shims were introduced. Existing
LAPACK allocator edits remain outside this change.

| Validation | Result |
| --- | --- |
| `tb`, `tb-cli`, and `stda`, all targets with CPU/WebGPU and the renamed opt-in features | Passed; final incremental check 6.077 s |
| Naming, repository policy, public API, shell-charge, exchange, and AES integration tests | 74 passed, 0 failed |
| CEH transforms, overlap kernels, Coulomb ownership, parity writers, invalid-element boundary | 43 passed, 0 failed |
| Library documentation tests | 5 passed; four compile-only examples and one executed example |
| Archive packaging and benchmark-record Python tests | 21 passed, 0 failed |
| Protected tracked files | 11,826 verified byte-identical |
| Migration diff whitespace check | Passed |
| Maintained WebGPU fast regression | Open: test-executable build exceeded the unchanged 30 s cap |

Both fast-gate attempts stopped before a test executable was available. The
first attempt compiled dependency artifacts; the final-source attempt had
cached dependencies and stopped while compiling `tb`. GPU runtime tests and
the fast gate's CPU complement did not execute. The 30 s build, 55 s serial,
30 s CPU, and 8 s per-test limits remain unchanged. The successful all-target
check establishes compilation, with GPU numerical and performance acceptance
still open.

Validation also corrected existing stale fixture callers, the current
fallible state-access assertion, a missing CLI test-fixture field, and two
source-policy checks that referenced previously removed H0 function names.
The existing invalid-element test exposed eager subtraction in
`element_index(0)`: the index helper now computes `atomic_number - 1` only
after validating the range, with a dedicated zero/out-of-range regression.
Valid-element calculations and scientific parameter tables are unchanged.
A numerical-literal comparison of the renaming snapshots found only the
removal of five unused CEH index locals. Captured fixtures and historical
migration reports retain their original evidence identities.

The configured vendor directory lacks four locked packages: `fixedbitset`,
`foldhash`, `hashbrown`, and `petgraph`. Validation used a local overlay at
`target/naming-cleanup/vendor`, restoring those versions from cached archives
only after checking their Cargo.lock SHA-256 values. The checked-in vendor
directory, lockfile, and Cargo configuration were left unchanged. Reproduce
Cargo validation with this additional configuration argument:

```text
--config 'source.vendored-sources.directory="target/naming-cleanup/vendor"'
```

Source snapshots, guarded migration manifests, and complete logs are under
`target/naming-cleanup/`. Final evidence includes `final-target-check.jsonl`,
`final-regression-tests.jsonl`, `layout-and-fixture-tests-fixed.jsonl`,
`doctests.jsonl`, `python-tests.log`, `change-summary.json`, and
`fast-regression-final.stdout.json`. The original cold-build timeout remains
separately recorded in `fast-regression.stdout.json`. Changes remain uncommitted.

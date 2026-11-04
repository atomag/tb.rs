# Method layout and visibility

GFN2-xTB and g-xTB use the same ownership vocabulary. `method.rs` owns the
geometry-independent configuration, `system.rs` owns prepared method data, and
`calculation.rs` owns a calculation session and its electronic state. The method
root is a small facade. Component-specific parameter binding stays with the
physical component; shared numerical kernels retain their existing owners.

The GFN2 public facade exports `Gfn2`, `Gfn2Calculation`, and `Gfn2Dispersion`.
Its `parameters`, `charge`, `repulsion`, and `scf` namespaces are crate-private.
The basis construction implementation is private. Public constructors attached
to shared numerical types remain available where existing consumers use them.
No GFN2 implementation namespace is made public solely to match g-xTB.

## GFN2 owners

```text
gfn2/
  mod.rs                    public method facade
  method.rs                 configuration
  calculation.rs            session lifecycle
  system.rs                 prepared-system ownership
  basis.rs                  basis construction
  charge.rs                 Coulomb and third-order parameter binding
  charge/shell.rs           shell energy and potential
  repulsion.rs              effective-repulsion parameter binding
  scf.rs                    prepared SCF Runtime and prepare_runtime
  parameters/
    mod.rs                  crate-private Parameters
    builtin.rs              built-in parameter assembly
    basis.rs                generated basis tables
    coulomb.rs              generated Coulomb tables
    h0.rs                   generated Hamiltonian tables
    repulsion.rs            single repulsion table owner
    tests.rs                parameter regressions
  tests.rs                  method reference regressions
```

`gfn2::scf::Runtime` replaces the former method-specific type in the generic SCF
runtime module. Its fields and lifecycle remain unchanged. The generic driver
uses the concrete method-owned type without an additional allocation or trait
object. g-xTB retains its distinct GPU, response, and binary-audit components.
Those capabilities do not require empty matching GFN2 modules.

## Source-level migration

`Gfn2Parameters` and its root re-export are removed. The maintained internal
name is `gfn2::parameters::Parameters`; downstream callers configure `Gfn2`
instead of constructing internal parameter storage. The old `gfn2_*_data`
root modules have moved under the crate-private parameter namespace.

The unused raw repulsion accessors, unused parameter convenience constructors,
and unused arbitrary-parameter Coulomb constructor are removed. Repulsion
parameter construction is internal. Shell-Coulomb entry points are now
`gfn2::charge::shell::{energy, potential}` and are crate-private. No old-name
forwarders or aliases are provided.

The two duplicate 86-element repulsion table pairs were checked for equal
values before being consolidated. Generated basis, Coulomb, and H0 tables were
moved without editing their contents. Numerical formulas, loop order, SCF
settings, and session state transitions are unchanged by this migration.

## Acceptance procedure

The GFN2 method root includes compile-fail examples that ensure downstream
code cannot import internal parameter storage or shell builders. Public API
integration tests and the Cargo-metadata workspace graph check cover supported
interfaces and package dependencies. Source-text naming/layout scans were
retired because they could pass without exercising any Rust API.

`benchmarks/method-layout-compare.py` compares two separately preserved release
binaries using identical build configuration and inputs. It alternates AB and
BA execution order, runs cases serially, records process peak RSS and first
calls separately, and checks every numerical output and iteration count.
The steady-call measurement excludes only the first call of each process.
Fresh mode rebuilds the session. Warm mode reuses prepared geometry and resets
electronic state before each SCF run; it does not benchmark converged-state
restart. Output collection is included in the Rust probe's timed region.

The recorded timing gate uses a paired bootstrap ratio upper bound with a
3% noninferiority margin. This is a finite measurement criterion for the
specified hardware and workloads. Build/check success alone does not establish
GPU runtime or performance acceptance.

## Verification: September 30, 2026

The baseline is the working tree at `ebaf8e737c5743a44f5537f625c31a1646d7fc92`,
including the pre-existing allocator work. Those unrelated sources are identical
in both builds. The optimized binaries use the same release profile
(`lto = false`, 16 codegen units), feature set, compiler, and benchmark source.
The host is Apple M4 Max running macOS on arm64.

| Check | Result |
| --- | --- |
| All targets of `tb`, `tb-cli`, and `stda`, including WebGPU and opt-in tests/tools | Passed on final source |
| GFN2 and shared-kernel unit regressions | 58 passed |
| Public API, repository ownership, naming/visibility regressions | 44 passed |
| Documentation tests | 7 passed, including 2 expected privacy-related compile failures |
| Benchmark harness unit tests | 4 passed |
| Retained numerical implementation blocks | 7 unchanged after exact rename/whitespace normalization |
| Generated basis/Coulomb/H0 tables and existing GFN2 method regression source | Byte-identical across the moves |
| Protected allocator, reference, fixture, vendor and dependency files | 11,174 unchanged |

The timing sample consists of 36 AB/BA pairs per scenario, with 84 pairs for
both periodic modes. Every process contains 96 calculations, or 24 for the
periodic case. All 1,056 processes and 77,184 calculations retained identical
numerical payloads and SCF iteration counts between builds.

| Workload | Fresh paired time change | Warm paired time change | Largest upper 95% bound |
| --- | ---: | ---: | ---: |
| GFN2 CO2 energy | +1.12% | -0.09% | +2.65% |
| GFN2 CO2 gradient | +0.82% | -0.37% | +1.50% |
| GFN2 open-shell H2O+ energy | -21.84% | +0.39% | +1.30% |
| GFN2 periodic TiO2 energy | -1.36% | +0.21% | +0.98% |
| GFN2 07-mb33 energy | +0.20% | +0.01% | +0.39% |
| g-xTB CO2 CPU control | +0.35% | +0.49% | +0.94% |

Positive values indicate slower measured execution. Paired changes are the
geometric means of within-pair timing ratios, rather than ratios of pooled
medians. All 12 scenario upper bounds are below the unchanged 3% margin.
These are nominal per-scenario bootstrap intervals; they are not simultaneous
confidence guarantees for every possible workload. First-call timings and RSS
are recorded separately in the full report. Maximum observed process RSS ranges
from 7.20 to 11.69 MiB before and from 7.17 to 11.59 MiB after the migration.

The initial 12-pair sample left three confidence intervals wider than the
margin. All scenarios received a fixed additional 24 pairs. Periodic fresh
preparation then retained high timing variance in both binaries, so both
periodic modes received 48 additional confirmation pairs. The initial and
extension observations remain in the final aggregate; none were discarded and
no acceptance margin was relaxed. The confirmation batch itself passed.

This verifies the measured CPU release workloads. GPU targets compile;
GPU execution and its previously open fast-build gate were not revalidated by
this CPU A/B experiment. No GPU performance claim is made here.

Exact commands, source hashes, immutable binaries, original sampling plans,
per-process logs, and the final aggregate are under `target/method-unification/`.
The principal records are `before-build.json`, `after-build.json`,
`final-target-check.summary.json`, `source-integrity.json`,
`final-source-hashes.json`, and `performance-final.json`. The raw benchmark
batches are `ab-first/`, `ab-extension/`, and `ab-periodic-confirmation/`.

The repository's vendor configuration remains unchanged. Validation used the
existing checksum-verified local overlay through the Cargo option
`--config 'source.vendored-sources.directory="target/naming-cleanup/vendor"'`
because the checked-in vendor directory lacks four locked packages. No
lockfile, dependency version, unrelated allocator source, or Git index change
is part of this migration. The changes remain uncommitted.

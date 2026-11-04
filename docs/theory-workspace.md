# Numerical theory workspace

## Scope and ownership

The public package remains `tb`. Existing `tb::xtb::{Gfn2, Gxtb, RevGxtb}` callers
and the prepared calculation APIs retain their types and numerical behavior.
Implementation crates are unpublished workspace packages with explicit owners.

| Package | Numerical owner | High-level code retained in `tb` |
|---|---|---|
| `tb-core` | Errors, Hamiltonian/coordination contracts, trace sink, algebra wrappers | Basis, electronic state and integral lifecycle |
| `tb-scf` | DIIS, mixers, convergence | SCF driver, accepted-state and method adapters |
| `tb-gfn2` | Canonical parameter assembly, Hamiltonian specification, coordination kernels | GFN2 preparation, charge/repulsion binding and sessions |
| `tb-gxtb` | Canonical parameter/basis tables, q-vSZP value types and repulsion kernels | Charge/exchange/multipole preparation, models and sessions |
| `tb-revgxtb` | RCCSD(T), staged AO-to-MO transforms, semilocal XC | Geometry/grid caches, native-anchor matching and orbital optimization |
| `tb-shaders` | WGSL validation, include expansion, shader registry and SPIR-V generation | Device allocation, dispatch, resident graphs and checkpoints |

The remaining coupled runtime stays in `tb`; `tb-runtime` and `tb-webgpu` have
not been extracted. New numerical work should use the implementation owners above.
Session changes continue to use the existing integration interfaces. This keeps
one scientific implementation per migrated component and avoids interface or
solver-policy changes during the structural migration.

## Dependency rules

Numerical owners do not depend on `tb`, another theory crate, or GPU libraries.
`tb-core` supplies shared type identity. Device compilation depends on the optional
`tb-shaders` package. CPU builds exclude both Naga and wgpu. `runtime-diagnostics`
forwards to the same trace sink across package boundaries. Revgxtb execution
counters are enabled by a dev dependency through `test-instrumentation`; normal
production dependencies leave them disabled.

Method-specific state adapters must stay above the numerical contracts. Avoid
adding a back edge to `tb` to obtain a convenient preparation or GPU helper.
Move a truly neutral contract down, or keep the adapter in the integration layer.

## Focused development

Run Cargo through Python from the repository root. Use the workspace vendor
configuration; this checkout also has the existing `target/revgxtb-vendor` overlay.

```python
import subprocess
base = ["cargo", "test", "--offline", "--locked", "--release"]
# Add --config 'source.vendored-sources.directory="target/revgxtb-vendor"'
# when using the existing local overlay.
subprocess.run([*base, "-p", "tb-gfn2", "--lib"], check=True)
subprocess.run([*base, "-p", "tb-gxtb", "--lib"], check=True)
subprocess.run([*base, "-p", "tb-revgxtb", "--lib"], check=True)
subprocess.run([*base, "-p", "tb-scf", "--lib"], check=True)
subprocess.run([*base, "-p", "tb-shaders", "--lib"], check=True)
```

Focused numerical tests complement the public integration tests. They do not
replace GFN2/g-xTB energy, gradient, periodic, restart, and CPU/GPU acceptance.
The maintained fast gate builds all six implementation test targets plus `tb` and
runs relocated tests within the original 30-second shared CPU-phase limit. Its
30-second build and 55-second serial limits are unchanged.

```python
import subprocess
subprocess.run(["python3", "scripts/check_theory_workspace.py"], check=True)
subprocess.run(["python3", "benchmarks/gxtb-fast-regression.py",
                "--profile", "release", "--evidence", "target/theory-gate.json"], check=True)
```

`binary-audit-tests` and `diagnostic-tests` forward to `tb-scf`. Run that package's
unit tests explicitly when working on DIIS replay audits. Production numerical
options, selected spaces, cutoffs and tolerances remain unchanged.

## Canonical data and shaders

The g-xTB extraction scripts now write `crates/tb-gxtb/src/data`. Their former
`tb/src/xtb/*_data.rs` paths are compatibility exports and must stay small. Keep
generated digits and source provenance intact. The q-vSZP table constructor also
belongs to `tb-gxtb`; its compatibility adapter moves the owned vector into the
existing public table type. It adds no basis-data clone or second allocation.
The generator and exhaustive 103-element source comparison cover this boundary.

Shader sources remain at their established paths. Edit the canonical WGSL or
Slang source; avoid editing generated files in `OUT_DIR`. Direct and precompiled
catalogs retain 274 and 278 entries respectively, including their existing D4
selection difference. The build script parses a module once for all entries,
validates resident portability, and writes generated files only when bytes change.
Naga's SPIR-V writer is enabled only by `precompiled-shaders`; direct-WGSL builds
use the parser and validator. The shader owner has no target-side Naga test dependency.

## Measurement

Distinguish a focused owner rebuild, a complete integration test rebuild, a
CPU-only clean build, and shader compilation. Compare unchanged feature sets and
profiles. Save compiler wall time and peak RSS separately from calculation wall
time, process RSS and GPU footprint. A smaller selected test command does not
establish a speedup for the complete suite.

Use `benchmarks/theory-build.py` on macOS for source-mtime-triggered release
rebuild probes. It disables `RUSTC_WRAPPER`, `RUSTC_WORKSPACE_WRAPPER`, and Rust
incremental compilation, while retaining external dependency artifacts. This is
important on machines with a user-level sccache configuration. A cached library
result does not measure compiler work.

On M4 Max, the measured focused numerical-owner rebuilds were 1.53 s (GFN2),
1.13 s (g-xTB), 0.47 s (revgxtb), and 0.82 s (SCF). These runs compile their
respective unit-test targets. The complete suite still requires 33.6–35.7 s,
exceeding the unchanged 30-second build gate. The production release profile
remains at 16 codegen units; an unsuccessful 32-unit trial was kept out of it.

This is the numerical-owner phase of the migration. The large integrated SCF,
method preparation, and device graph still reside in `tb`; separate runtime and
WebGPU crates require further dependency-boundary work. Avoid describing the
remaining integration crate as a thin facade.

Migration evidence is kept under `target/theory-migration`; preserved benchmark
executables and raw reversed-order numerical/time/RSS records identify their
source revision and hashes. Keep that evidence before cleaning the target tree.

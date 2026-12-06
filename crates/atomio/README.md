# Shared archives and density fields

These packages separate electronic-state producers from field analysis.
Coordinates use Bohr. Scalar arrays use C order. The final grid axis varies fastest.
Producers retain their AO order, normalization, spin channels, and k-point weights.

| Package | Responsibility |
| --- | --- |
| `atomio` | Archive codecs, input, grid geometry, and field contracts |
| `atomio-gaussian` | Normalized Gaussian product planning and CPU collocation |
| `atomio-fields` | Borrowed grids, CPU derivatives, ELF, and NCI fields |
| `atomio-device` | Accepted raw and compensated device density packets |
| `atomio-field-gpu` | Resident field analysis, direct Gaussian jets, reductions, and terminal reads |
| `atomio-qc` | QC basis normalization and molecular/periodic multigrid producer adapters |

The standalone field packages do not depend on molecular, periodic, or TB solvers.
QC depends on stable contracts, device packets, and Gaussian collocation.
The QC field adapter depends on the solvers and the shared analysis engine.
Applications select the adapter when they need QC field production.
The QC example `resident_density_cost` requires the `field-analysis` feature.

## Device contract

Each accepted real matrix channel has `2 * nao * nao` f32 words.
The first plane contains high words. The second plane contains low words.
Periodic packets also retain complex layout, source slots, weights, and Cartesian k points.
The device packet owns each retained buffer through an `Arc`.

Core fields contain rho, three Cartesian density gradients, and positive kinetic density.
Each spin channel stores five high planes followed by five low planes.
The analysis engine consumes these fields without downloading intermediate arrays.
ELF, Hessians, NCI, region selection, and reductions share reusable device buffers.
Only an explicit read operation synchronizes with the host.

For N grid points and S spin channels, core fields occupy `40 * N * S` bytes.
Optional ELF, Hessian, and NCI arrays occupy `8 * N`, `48 * N`, and `32 * N` bytes.
Terminal export buffers add `8 * N` bytes per distinct exported field.
Producer workspaces, region masks, reductions, and allocator reservations add separate storage.
A batched read transfers `8 * N * F + 4` bytes for F requested fields, including one status word.

CPU scalar derivatives preserve the existing ASE boundary convention.
CPU boundary gradients use first differences. CPU boundary curvature is zero along the boundary axis.
GPU Hessians differentiate analytic gradients with second-order open stencils or periodic wrapping.
Two-point GPU axes use first differences. One-point GPU axes have zero sampled derivatives.

## Archive updates

`field::write_fields` validates the complete batch before editing an archive.
One batch requires one calculator identity and distinct field kinds.
The writer copies the archive once and replaces the file atomically.
Restart state and unrequested fields remain in the archive.

## Build boundaries

CPU field changes rebuild `atomio-fields` and consumers, without rebuilding SCF solvers.
GPU analysis Rust changes rebuild `atomio-field-gpu` and consumers, without rebuilding SCF solvers.
Stable contract changes can rebuild producers.
Archive codec changes in `atomio` can rebuild existing QC archive consumers.
Native executables still require linking after library changes.

The shared GPU runtime remains in `qc.rs/crates/gpu`.
Its central shader registry still includes the two field shader files through compatibility links.
Changes to these shader files can rebuild the GPU runtime and its solver consumers.
Moving the shader build registry is a separate remaining build boundary.

## Focused verification

Run these commands from the ASE workspace root:

```sh
cargo test --offline -p atomio -p atomio-gaussian -p atomio-fields
cargo test --offline -p atomio-field-gpu --test analysis -- --test-threads=1
cargo test --offline -p ase --no-default-features --test analysis_pipeline
```

Run GPU tests serially. Separate compilation from timed chemistry execution.

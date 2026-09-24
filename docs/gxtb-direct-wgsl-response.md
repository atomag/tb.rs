# Direct WGSL periodic nuclear response

Validated on 2026-09-24 in `ctb.rs`, using the native WebGPU release test path. Scope is the restricted, bulk Gamma-point resident g-xTB response. The response graph consumes the accepted SCF buffers directly. Scalar geometry preparation shared with other execution policies remains host-owned.

## Production ownership

`gxtb_resident_scf.rs::gxtb_resident_nuclear_response` constructs and retains `ResidentNuclearResponse` with the accepted SCF graph. `response/geometry.rs::GeometryResponse` now defines source and output layouts only. The former `ResidentProgram` implementation is test-only. The production response no longer constructs CPU derivative coefficient programs, integral derivative matrices, `dCN/dR`, or `dq/dR`.

`gxtb_direct_response.rs` composes the accepted-state packing, repulsion, TB1/TB2/TB3, AES, D4 reference weights/C6/pair/ATM, H0/Pulay, internal/D4 CN, image-local anisotropy, and dual q-vSZP/EEQBC reverse stages. Endpoint reductions and final observable routing use integer incidence records. Floating-point atomics are absent.

The accepted atom and shell adapters use separate entry points so each stage fits eight storage-buffer bindings. Accepted quadrupoles retain `xx,xy,yy,xz,yz,zz` ordering. Quadrupole potential components keep their existing internal order; these two handoffs have independent regression inputs.

D4 reference data uploaded by `prepare_d4srev_resident_f32` contains immutable species/reference tables. Geometry-dependent reference weights, C6 derivatives and pair/ATM response are calculated on the device. The existing SCF energy preparation remains unchanged.

The EEQBC graph assembles the constrained primal system, performs pivoted LU, solves the primal state, supplies both normal and H0 q-vSZP atoms, and subsequently solves the transpose adjoint. The reverse stages contract geometry and CN contributions without materializing a charge Jacobian. H0 primitive normalization uses raw q-vSZP tables and these device descriptor atoms.

## Bounded execution and lifecycle

H0 shell/image pairs are expanded on device from ordered active-shell masks. Its complete numerical scratch is limited to 16 MiB, with a maximum of 1024 pairs and a capacity selected from the actual angular dimensions and device binding limit. TiO2 uses 384-pair windows. H0 spherical Jets are consumed by diatomic scaling before the normal-basis integral pass reuses the same allocation. The anisotropy-only pass omits unused H0 integrals and diatomic scaling. One-dimensional Gaussian moment recurrence values remain shared across the 19 operator channels. D4 expands windows of at most 4096 task records from compact 16-byte product groups and shared pair-image ranges. Its atom-to-group reduction map is retained once. Equal ordered CN/D4 image lists share one immutable slice. TB, repulsion and anisotropy endpoint records also use bounded scratch.

Native command buffers are limited to 128 response stages each. Queue ordering preserves scratch dependencies across submissions. The response has no intermediate host map or wait. Final observables and status are read at the terminal boundary. This replaces an earlier monolithic command buffer that caused device loss on the real TiO2 basis.

The graph is invalidated with geometry, lattice, image topology or the owning SCF graph. Reset/restart on the same geometry reuses device buffers and pipelines. The production test covers reset, restart, explicit public-state observation and a subsequent response. A separate full-graph test injects a nonfinite accepted source, requires terminal rejection, restores the source, and checks exact recovery without buffer or pipeline allocation.

After the retained-graph optimization, `gpu_response_storage_bytes` reports 21,443,620 bytes for the distorted six-atom TiO2 fixture and 227,424,388 bytes for the 192-atom / 1088-AO `4x4x2` fixture. The latter was previously 741,620,036 bytes. The counter still includes all retained response buffers; the reduction comes from changed ownership and representation. The 1088-AO benchmark enforces a 256 MiB ceiling and requires the retained size to remain identical across electronic reset/replay. Historical 68-AO measurements below precede this optimization.

## Corrected numerical defects

### H1 translated-self field adjoints

The forward static H1 matrix includes translated same-atom image blocks once. The previous field-adjoint path skipped those blocks. The missing contribution at Ti atom 0, z was `-3.520933498314298e-5`, exactly reproducing the isolated H1 scalar finite-difference discrepancy.

The CPU integral owner, independent response lowering and WGSL contraction now use one density block for a translated self image and both transpose-related density blocks for distinct atoms. Both field endpoints remain active when they refer to the same atom. The central onsite shell pass remains separate. The regression differentiates the exactly linear field-to-H1 matrix for all atom/component field directions and compares explicit-coordinate H1/EHT derivatives with scalar energies.

### Repulsion diagonal image multiplicity

The maintained repulsion matrix writes both symmetric destinations even for `i == j`:

\[
M_{ii}=2\sum_T K_{iT},\qquad
E=\tfrac12 Z^{\mathsf T}MZ,\qquad
E_{\mathrm{self},i}=Z_i^2\sum_T K_{iT}.
\]

Consequently, each self image has unit derivative weight. The former derivative used half weight for the strain and CN response. This explained the residual Ti/O finite-difference error after the H1 correction.

Production CPU and WGSL derivatives now use the energy-consistent unit weight. `GxtbRepulsionDerivativeConvention::HalfWeightedSelfImages`, selected through `repulsion_gradient_sigma_with_convention`, retains the historical geometry-derivative convention explicitly. The WGSL pair kernel exposes the corresponding mode 1. Mode 0 is the production energy-consistent route. The one-atom periodic regression checks all nine strain components with CN response and separately pins the historical half-weight result. Energy values are unchanged by selecting the CPU derivative convention.

### Precompiled shader compatibility

Naga 30.0.1's SPIR-V backend panicked when the EEQBC compensated strain accumulation passed dynamically indexed function-local array elements by pointer. The shader now copies the selected sum/error vectors into ordinary function-local variables for the helper call and writes them back afterward, preserving the arithmetic sequence. The build script adds shader-path and entry-point context to backend panics and still fails the build rather than emitting a partial module.

Both the normal `webgpu` package check and the `webgpu,precompiled-shaders` library check passed. The precompiled build emitted all 185 compute entry points. This is a precompiled build/translation check; native numerical acceptance uses the WGSL execution path.

## Numerical acceptance

The original scoped release acceptance run executed **69 tests: 69 passed, 0 failed, 0 ignored**. After the later compact-CN/q-vSZP capacity refactor, the decisive owner/wiring oracle and the complete six-atom CPU/GPU gradient/stress test were rerun. The wiring oracle passed with a maximum classical intermediate difference of `4.65764196471713e-6`; the full response comparison passed with gradient error `1.5214007280223672e-5` Eh/bohr and public-stress error `1.863829854741733e-7`.

The release acceptance run executed **69 tests: 69 passed, 0 failed, 0 ignored**. An additional existing `fixed_density` regression selection passed all five tests, with zero failures or ignored tests. The invocation includes all `direct_wgsl` tests, `direct_wiring` tests, repulsion regressions, the CPU coordinate-owner audit, full periodic gradient/stress/replay, geometry/image replacement, skew-lattice replacement and the full Cartesian finite-difference test.

The original gates were retained. All 18 Cartesian components of the distorted TiO2 structure were checked against independent tight f64 CPU SCF energy differences at `h = 2e-4` bohr:

| Measurement | Maximum absolute error |
|---|---:|
| GPU gradient versus independent energy finite difference | `3.42760148397403e-6` Eh/bohr |
| CPU analytic gradient versus energy finite difference | `2.652604887479204e-8` Eh/bohr |
| GPU versus tight CPU analytic gradient in the FD test | `3.401075435099238e-6` Eh/bohr |
| Production GPU versus default-convergence CPU gradient | `1.5221726519513111e-5` Eh/bohr |
| Production public stress comparison | `1.861349190794906e-7` |
| Geometry/image replacement gradient comparison | `8.763090383635645e-6` Eh/bohr |
| Lattice replacement gradient comparison | `3.097221465816688e-6` Eh/bohr |

The full-gradient finite-difference gate remains `3e-5` Eh/bohr. The production gradient and public stress gates remain `3e-5` and `1e-4`, respectively. Default CPU convergence and the tight independent reference are reported separately.

The warm reset+gradient telemetry reported zero device requests, pipeline compilations, buffer allocations and staging allocations. Total readback was 2708 bytes, below one `34 x 34` f32 AO matrix (4624 bytes). This telemetry includes the SCF lifecycle; it does not claim zero SCF checkpoints or zero uploads. Explicit public-state observation remains an opt-in AO-matrix materialization.

Public stress preserves the maintained pre-exchange gradient-to-sigma assignment. The direct kernels' physical affine-strain derivatives have separate independent tests. Passing the public CPU/GPU stress comparison does not establish that the public compatibility tensor equals the derivative with respect to arbitrary affine strain.

## Reproduction and evidence

Run from the repository root using Python:

```python
import subprocess

filters = [
    "direct_wgsl", "direct_wiring", "repulsion", "resident_response_h0",
    "local_centered", "periodic_resident_gradient_and_stress_match_cpu",
    "periodic_resident_response_geometry_and_image_invalidation",
    "periodic_resident_response_lattice_invalidation",
    "periodic_resident_response_matches_energy_finite_difference",
    "periodic_response_coordinate_owners_and_image_field_adjoints_match_energy",
]
subprocess.run([
    "cargo", "test", "--release", "--locked", "--offline", "--config",
    'source.vendored-sources.directory="var/periodic-response-vendor"',
    "-p", "tb", "--features", "webgpu", "--lib", "--",
    "--include-ignored", "--test-threads=1", "--nocapture", *filters,
], check=True)
```

The exact final invocation, test results, per-component finite differences and telemetry are recorded in `var/direct-response-acceptance/release-acceptance.log`. Feature-build and supplementary regression records are `webgpu-package.log`, `precompiled-library.log` and `fixed-density-regressions.log` in the same directory. The SCF/step-size and component-isolation diagnostic logs are stored in the same directory. The existing offline vendor directory is an environment prerequisite; no dependency or lockfile update is required by this change.

### Historical periodic scaling benchmark (before retained-graph optimization)

The benchmark runs CPU and GPU in separate child processes and excludes compilation. Default production convergence is used for timing. At 68 AO, correctness is gated against a separate converged CPU oracle with `1e-8` energy and `1e-6` density thresholds because the default CPU and GPU SCF stopping trajectories produce measurably different accepted densities. GPU versus this tighter CPU oracle gives maximum gradient error `2.7332799819033298e-5` Eh/bohr and public-stress error `2.7364421248919635e-8`, both within the established gates.

| System | Backend | Cold total | Warm gradient | Peak process RSS | Retained response storage |
|---|---|---:|---:|---:|---:|
| 12 atoms / 68 AO | CPU | `0.443435 s` | `0.276701 s` median of 5 | `20,250,624 B` | — |
| 12 atoms / 68 AO | GPU | `1.068261 s` | `0.925761 s` median of 5 | `925,761,536 B` | `28,523,572 B` |
| 192 atoms / 1088 AO | CPU | `43.313023 s` | `39.972123 s` | `640,794,624 B` | — |
| 192 atoms / 1088 AO | GPU | `21.017036 s` | `16.032963 s` | `2,694,234,112 B` | `741,620,036 B` |

At 1088 AO the GPU is `2.06085x` faster for the cold call and `2.49312x` faster for the warm reset+gradient call. GPU process RSS is `4.20452x` the CPU process RSS. Process RSS includes Metal/WebGPU driver state. `response_storage_bytes` is the retained response-graph buffer footprint; `gpu_buffer_bytes_cumulative` is allocation traffic and is not a peak-memory measurement. The 1088-AO GPU run completed after removing two >128 MiB CN-record bindings; the previous failing binding was 149,385,216 bytes against a 134,217,728-byte WebGPU storage-binding limit.

Warm benchmark telemetry covers reset+SCF+gradient, so its upload/readback counters include SCF lifecycle traffic. The derivative graph itself consumes the accepted device electronic state and performs no intermediate host materialization.

Evidence is `var/direct-response-acceptance/benchmark-1x1x2.json`, `benchmark-4x4x2-performance.json`, and the corresponding per-backend logs. These measurements precede the retained-graph optimization below.

## Retained-graph optimization acceptance

The 741.6 MB problem originated in construction-time materialization retained for the lifetime of the response graph. Small H0 batches each owned duplicate pair tables, generic scalar incidence indices, destination offsets and bind groups. Increasing the batch count amortized scheduling overhead, while increasing worst-case integral scratch. A label-by-label allocation audit showed additional repeated D4 endpoint ranges and CN/image lists. A bounded numerical workspace alone did not bound the retained metadata.

The final representation generates H0 pairs from compact atom/image groups with ordered shell-product masks. All H0 stages use the same 32-byte pair ABI, and the specialized endpoint gather reads ownership from that pair window instead of keeping an expanded scalar routing map. H0 and normal spherical Jets have disjoint lifetimes and share one allocation. The total scratch budget is chosen in bytes, retaining the same primitive screening and traversal multiplicities. D4 stores one 16-byte triple record plus shared atom-pair image ranges and a terminal ordinal sentinel, and shares one atom-to-group gather map across all windows. Ordered image-list interning removes redundant CN/q-vSZP and D4 coordinate copies. D4 packed group IDs now use checked multiplication rather than a shift-count check that did not detect high-bit loss.

The final native measurement used Apple M4 Max, 16 logical CPU cores and 128 GiB unified memory. Compilation was excluded. GPU peak RSS is from `wait4` for the exact child process. New warm timings are three electronic-reset + SCF + gradient calls on retained geometry/resources; the historical GPU baseline contains one warm sample.

| 192 atoms / 1088 AO | Original GPU | Optimized GPU |
|---|---:|---:|
| Retained response buffers | 741,620,036 B | 227,424,388 B |
| Peak process RSS | 2,694,234,112 B | 1,248,624,640 B |
| Cold prepare + SCF + gradient | 21.01703625 s | 6.915428458 s |
| Warm reset + SCF + gradient | 16.032963417 s | 5.422638667 s median |
| Warm dispatches | 149,721 | 66,719 |
| Warm submissions | 943 | 294 |
| Warm readback bytes | 73,076 B | 73,076 B |

Retained storage fell by 514,195,648 bytes (69.3341%), process RSS by 53.6557%, and the warm call is 2.95667 times faster than the original GPU baseline. The optimized warm samples are 5.412223709, 5.424292750 and 5.422638667 seconds. The retained physical graph accounts for 137,344,868 bytes; source/exchange, weighted-density, intermediate and final-response owners account for the remaining 90,079,520 bytes. These values are logical buffer sizes, separate from OS peak RSS and allocation traffic. They should not be summed into a dedicated-VRAM estimate on this unified-memory machine.

Commit-isolated validation from the exact Git index passed all 29 direct-WGSL kernel tests, the full six-atom CPU/GPU periodic gradient/stress replay test, the 1088-AO retained-memory benchmark, and the `webgpu,precompiled-shaders` release library check. The six-atom comparison gives maximum gradient error `1.5214007279890605e-5` Eh/bohr and public-stress error `1.863829854741733e-7`. Reset/replay reads back 2,708 bytes and allocates no new buffers or pipelines. The precompiled build contains 193 compute entries.

The commit-isolated 1088-AO benchmark passes its 256 MiB cap at `227,424,388` retained bytes, exact warm gradient/stress replay, zero new buffer/pipeline allocations and stable retained-size checks. The saved integration-tree before/after comparison records unchanged energy, maximum gradient change `1.536864183918768e-8` Eh/bohr and public-stress change `4.145320193212091e-12`. The commit-isolated run is used as a memory/correctness gate; its single warm sample is `11.670964667` seconds and is excluded from the historical performance re-baseline because the broader unstaged SCF performance work is outside this commit. Public compatibility stress and physical affine-strain response continue to be separate contracts.

Final evidence: `var/direct-response-acceptance/memory-final-1088.json` contains baseline and optimized observables, memory/RSS/timing comparisons, allocation labels, binary and source/input hashes. Its execution log is `memory-final-1088.log`. The nine-test log is `memory-final-validation.log`, and precompiled-build evidence is `memory-precompiled-check.log` in the same directory. The historical 69-test release selection above remains a separate earlier run.

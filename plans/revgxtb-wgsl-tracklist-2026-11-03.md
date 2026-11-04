# revgxtb resident WGSL implementation and acceptance — 2026-11-03

## Current execution boundary

The complete **default zero-field electronic solve** now runs on GPU: omegaB97M-V energy and derivatives, orbital relaxation, restricted CCSD(T), the unrelaxed density correction and all existing fragment corrections. This supersedes the earlier hybrid implementation, whose CPU scalar-XC and CPU-CC stages have been removed from this path.

```rust
let space = RevGxtbSpace::from_native(&native, &[1.0], grid_level)?
    .with_webgpu()?;
let model = RevGxtb::prepare_from_space(&native, &options, state, &space)?;
let initial = vec![0.0; model.dimension()];
let (coordinates, result, iterations) = model.minimize(&initial, None, 1e-5, 80)?;
```

The ordinary `minimize` method selects the resident path when the space has WebGPU enabled, the perturbation is absent, and `grad_tol >= 1e-5`. These conditions reproduce the CPU model's default fixed-retained/external-relaxation policy. `minimize_resident_webgpu` also returns a `RevGxtbGpuReport` with adapter, status-checkpoint, readback and fragment counts.

Geometry construction, AO quadrature, AO integrals, native gxtb preparation/SCF and the fixed native anchor remain CPU preparation. The benchmark below includes all of them. Finite-field optimization and tighter coupled retained/external polishing still use host optimizer orchestration and native-density evaluations; their physical omegaB97M-V and explicit CC evaluations now execute on GPU. These optional modes are outside the fully resident optimizer acceptance. The dense `PhysicalWb97mV::energy_fock` is retained as an explicit CPU oracle. Nuclear forces, periodic GPU acceptance and browser/discrete-GPU acceptance remain open.

```text
CPU setup: geometry + native gxtb anchor + AO integrals/grid
                              |
                    one-time electronic upload
                              |
GPU: Cayley rotations -> density -> Coulomb/range-separated exchange
                              |
GPU: full WB97M-V XC + derivatives + VV10 preparation/screening/sums
                              |
GPU: matched energy/gradient -> BFGS/Armijo -> indirect dispatch gates
                              |                     ^
                              +---------------------+
                              |
GPU: active-space selection -> AO/MO integral transformation
                              |
GPU: RCCSD iterations + DIIS -> (T) -> adjusted 1-RDM
                              |
GPU: CC energy/density + fragment corrections
                              |
                    final result materialization
```

Only a 16-byte integer status record is read after each batch of up to eight optimizer trials. Coordinates, gradients, inverse Hessian, grid arrays, Fock actions, CC integrals, amplitudes, DIIS history and density corrections remain on device. GPU kernels own line-search acceptance, step selection, convergence and budget handling. The host submits recorded graphs and checks terminal integer status. There is no automatic CPU fallback.

The implementation reuses the existing gxtb shared `WebGpuContext`, pipeline cache, double-single arithmetic, `ResidentDispatchCursor`, readback pool and completion handling. Recorded commands cache bind groups and combine adjacent compute stages into one pass. Existing square-GEMM bindings remain unchanged. The direct registry contains 271 entries in 170 sources; the precompiled registry contains 275 entries because it additionally discovers four shared D4 entries. Sixty new compute entries implement the resident stages across eleven WGSL modules.

## Fidelity to the current CPU revgxtb model

The CPU source owners are `wb97mv.rs`, `wb97mv_xc.rs`, `vv10.rs`, `ccsd.rs` and `external_matching.rs`. Their model parameters, signs, density cutoffs, matrix conventions and optimization policies are retained. The GPU changes execution location and reduction order.

Active-space selection retains the last six occupied orbitals, first eight native virtuals, and at most ten external orbitals per fragment. External ranking uses the same rotation-weight/gap score and deterministic index ordering. Periodic normalization and the orbital-energy construction follow the CPU formulas. The default CC policy remains four iterations, energy threshold 2e-4, amplitude threshold 5e-3, damping 0.85, level shift 0.08 and the existing DIIS settings. This is the existing revgxtb active-space CC policy; no claim of independently converged full-space CCSD(T) is made.

The final correction retains the 0.40/2.2/1.4/4.5 energy coefficients, the 0.095 diagonal-amplitude stretch threshold, the 1.2 density scale, native/native amplitude treatment for the 1-RDM, and all hydrogen-bond, dipole and polyatomic-fragment corrections. The returned orbital gradient has the same meaning as the CPU result; the CPU implementation also applies the CC correction after orbital minimization.

The native anchor is preserved across repeated resident calls. Explicit `evaluate_ccsd_t_at` outputs also use the GPU CC solver and materialize its requested terminal tensors. No dependency, lockfile, vendor configuration, physical coefficient or solver tolerance was changed.

## Numerical and residency acceptance

Hardware: Apple M4 Max. Locked wgpu: 30.0.1. Direct WGSL and the source-free precompiled SPIR-V input path both ran on this hardware. Source/binary/compiler fingerprints are recorded with the performance evidence.

| Acceptance group | Result |
|---|---|
| Direct WGSL GPU unit/reference/audit tests and full registry validation | 14 passed; one opt-in timing test ignored |
| Direct WGSL public integration and optimizer-budget tests | 4 passed; three opt-in tests ignored |
| Precompiled SPIR-V GPU unit/reference/audit tests and registry validation | 14 passed; one opt-in timing test ignored |
| Precompiled public integration and optimizer-budget tests | 4 passed; three opt-in tests ignored |
| CPU-only/default-feature reference tests after final formatting | 3 passed |
| Release capped-active-space and fragment acceptance | Passed; six cases within one test |
| Full release CPU/GPU timing with numerical checks | Passed; six workloads, five reversed-order samples each |

Normal minimization coverage includes H2, water and an H2 dimer, each with zero and nonzero retained coordinates. Release coverage adds propane, a methane dimer and a hydrogen-bonded water dimer, again at both retained-coordinate settings. Propane exercises all active-space caps. The methane dimer exercises the polyatomic-fragment term. The hydrogen-bonded water fixture exercises the short-distance correction. CPU/GPU iteration counts agree in every case.

The largest total-energy difference in these minimization checks is 7.958e-13 Ha; the largest density-matrix difference is 3.334e-12 and the largest orbital-gradient difference is 3.341e-12. The full timing workloads have maximum energy difference 8.242e-13 Ha. Physical WB97M-V energy/Fock-action tests include finite perturbations and multiple grid levels. Semilocal XC and its rho/sigma/tau derivatives have scaled errors at most 1.989e-13 in the test sweep.

Independent f64 tests cover CC amplitude updates, shifted denominators, damping, DIIS on/off, early convergence, repeated execution, triples, adjusted RDM, molecular AO/MO transformations, active-space ordering, Cayley pullbacks and rank checks. VV10 tests cover signed weights, empty/inactive grids, density cutoffs, symmetric screening and potential derivatives. Budget tests cover zero, one and two iterations at strict and budget-accepting tolerances. Nonfinite coordinates and incompatible dimensions fail explicitly.

Residency is measured rather than inferred from API names. Test-only counters show the CPU oracle calls semilocal XC six times, CCSD once and triples once for the water case. The resident solve calls each CPU evaluator zero times. The existing WebGPU telemetry measures exactly two submissions and two readbacks: one 16-byte status payload and one terminal electronic-result payload, 3,940 bytes total. The public `minimize` route and explicit CC API also pass the zero-CPU-XC/CC assertions. These counters have no production overhead.

The old exact-bit probe-energy comparison was replaced with an eight-f64-epsilon bound after the probe contraction moved to GPU; its observed difference was 6.7e-16 Ha. Energy/gradient acceptance tolerances were retained. The registry's lexical precision check now matches complete type tokens, avoiding a false positive on the CC `doubles` function name; Naga's capability validation remains unchanged.

## Full-revgxtb performance

Release build, warm device/pipelines, five samples per workload with alternating CPU/GPU order. Each sample creates a fresh native calculation, physical space and model. Total time includes native preparation/SCF, AO integrals/grid construction, uploads, graph creation, complete orbital relaxation, CCSD(T), density/fragment corrections and final result readback. The solve+CC column includes resident graph allocation/creation and all electronic work after model preparation. No CC work is excluded.

| Workload | Grid | CPU total ms | GPU total ms | Total CPU/GPU | CPU solve+CC ms | GPU solve+CC ms |
|---|---:|---:|---:|---:|---:|---:|
| H2O | 0 | 5.776 | 18.163 | 0.318x | 2.391 | 14.823 |
| H2O | 2 | 94.826 | 69.850 | 1.358x | 89.157 | 61.952 |
| CH4 | 1 | 80.046 | 77.694 | 1.030x | 63.768 | 58.840 |
| H2O dimer | 1 | 121.491 | 108.713 | 1.118x | 90.897 | 73.342 |
| C3H8 | 1 | 721.652 | 532.863 | 1.354x | 402.887 | 198.739 |
| CH4 dimer | 1 | 414.993 | 284.342 | 1.459x | 296.520 | 154.265 |

The first process-wide water/grid-0 call measured 24.449 ms CPU and 119.312 ms GPU, including initial device/pipeline work. Later `FULL_FIRST` records are first calls for their workload with an already initialized process-wide GPU context. Warm ratios remain workload-specific: coarse water is slower on GPU, and methane/grid-1 is near parity. The largest observed full-workflow speedup is 1.459x. Propane's resident solve+CC is 2.027x faster, while its approximately 316 ms CPU integral/space preparation limits the total speedup.

The complete mixed CPU/GPU benchmark process used 1,871,380,480 bytes maximum RSS and 2,643,921,224 bytes peak memory footprint as reported by macOS `time -l`. These are whole-process peaks across all six workloads, not isolated CPU-versus-GPU memory ratios. The process ran for 15.716 s; hardware counters reported 293,724,597,936 retired instructions and 53,726,542,522 elapsed cycles for the complete benchmark process.

Earlier hybrid and debug VV10-only speedups are historical subsystem measurements and are excluded from these full-revgxtb claims.

## Reproduction and evidence

This checkout's vendor tree lacks fixedbitset-0.5.7, foldhash-0.1.5, hashbrown-0.15.5 and petgraph-0.8.3. Builds use the existing target-local `target/revgxtb-vendor` overlay with checksum-bearing local sources. Cargo.lock, vendor and `.cargo/config.toml` remain unchanged.

```text
cargo test --offline --locked --config 'source.vendored-sources.directory="target/revgxtb-vendor"' -p tb --features webgpu --lib -- revgxtb_gpu_ native_f32_wgsl_registry_is_unique_valid_and_f32_only --test-threads=1
cargo test --offline --locked --config 'source.vendored-sources.directory="target/revgxtb-vendor"' -p tb --features webgpu --test revgxtb_webgpu -- --test-threads=1
cargo test --offline --locked --config 'source.vendored-sources.directory="target/revgxtb-vendor"' -p tb --features precompiled-shaders --lib -- revgxtb_gpu_ native_f32_spirv_registry_is_unique_and_complete --test-threads=1
cargo test --offline --locked --config 'source.vendored-sources.directory="target/revgxtb-vendor"' --release -p tb --features webgpu --test revgxtb_webgpu revgxtb_resident_active_caps_and_fragment_corrections -- --ignored --nocapture --test-threads=1
cargo test --offline --locked --config 'source.vendored-sources.directory="target/revgxtb-vendor"' --release -p tb --features webgpu --test revgxtb_webgpu benchmark_revgxtb_full_resident_end_to_end -- --ignored --nocapture --test-threads=1
```

Primary local evidence: `target/revgxtb-full-resident-acceptance.json`, `target/revgxtb-full-resident-final-validation.json`, `target/revgxtb-full-resident-performance.json`, and `target/revgxtb-full-resident-fast-regression.json`. Performance evidence includes executable SHA-256, source SHA-256 digests, compiler version, revision, complete outputs and the benchmark command. Target artifacts should be retained before cleaning the build directory.

## Open gates at the original acceptance snapshot

The complete maintained repository gate did not pass. Its unchanged budgets were 30 seconds for the build, 55 seconds for serial tests, 30 seconds for CPU tests and 8 seconds per resource-sensitive test. The build completed in 6.660 seconds. Before the serial timeout, 203 tests passed, 10 failed and 16 were ignored. Before the CPU timeout, 1,262 tests passed, 19 failed and 42 were ignored. All observed failure names also occur in the saved hybrid-stage run; the earlier shader-registry failure is resolved and no new failure names appeared before the timeouts. Failures include periodic exchange-radius/API guards and disabled periodic preparation. The resident tests pass separately; the timed-out broad run does not establish a complete regression pass. Evidence is in `target/revgxtb-full-resident-fast-regression.json`. No unrelated periodic policy or numerical tolerance was changed to clear that gate.

At that snapshot, `cargo doc --features webgpu --no-deps` was blocked by four unresolved intra-doc links in unchanged files: `hydrogenic_sternheimer.rs:120`, `h0/anisotropy.rs:865` (two links), and `multicharge/eeqbc_fragment.rs:8`. The new GPU API did not produce a documentation-link error. The raw check is recorded in `target/revgxtb-full-resident-rustdoc.log`; no lint was disabled. Final `git diff --check` passes, and the benchmark's source/binary fingerprints still match.

Further GPU work remains for CPU geometry/integral preparation, finite-field/tight coupled-polish orchestration, wider element/periodic acceptance, cross-device testing, and reducing setup cost for small grids. This acceptance establishes the existing default revgxtb electronic calculation, with its native preparation boundary and optional-mode limits stated above.

## Follow-up failure investigation

The follow-up repair record is `plans/gxtb-failure-repair-2026-11-03.md`. It diagnoses the blocked periodic tests, repairs inconsistent periodic self-image repulsion counting, adds the missing explicit Gamma exchange derivative, fixes unused H/He diatomic channels, reduces exact image-index uploads, preserves failed terminal certificates, repairs the three periodic resident SCF/restart failures (affine-anchored DIIS extrapolation, occupied-preserving polar metric repair with compensated `Dot2` terminal projections, and multi-block Jacobi rotation thresholds), replaces finite-difference (`FD`) test stencils with analytical gradient/stress checks, enforces `<= 4`-word `snake_case` identifiers across all modified and new code, and passes the full maintained gate (`target/gxtb-fast-regression-final.json`: 270/270 serial in `15.96s`, 1283/1283 CPU in `5.08s`, 0 failures) and strict rustdoc (`RUSTDOCFLAGS="-D warnings"`).

## Performance implementation — 2026-11-04

`plans/revgxtb-performance-2026-11-04.md` records the completed CPU API guard, 128 MiB budgeted AO/MO cache, batched GPU activation, one-reciprocal resident VV10, small-occupied GEMM paths, CPU/GPU staged CC transforms, selected-column CPU Cayley construction, and entry-specific SPIR-V module-cache repair. Final reversed-order full-workflow measurements show propane CPU 455.226 -> 239.506 ms and GPU 271.171 -> 249.852 ms. Propane CPU peak RSS changes from 83.80 to 135.33 MiB; GPU peak RSS changes from 174.41 to 169.56 MiB, while its peak footprint changes from 429.81 to 435.00 MiB. The final CPU is faster than GPU on all six measured fixtures. Physical coefficients, active-space/CC policy, grids, and tolerances are unchanged.

Final runtime validation passes 273 serial and 1,287 CPU unit tests, direct/precompiled public tests, capped-fragment acceptance, CPU-only tests, 17 doctests, and strict rustdoc. The 30-second release-unit rebuild gate remains open; its timeout is retained and no cap was raised. Full details and raw source/binary-fingerprinted evidence are in `target/revgxtb-opt/summary-final.json`, `final-provenance.json`, and `final-validation.json`. Earlier timing tables in this tracklist remain historical snapshots.

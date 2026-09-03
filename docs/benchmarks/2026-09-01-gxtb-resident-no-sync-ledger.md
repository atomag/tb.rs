# g-xTB resident WebGPU no-sync implementation ledger

Date: 2026-09-01

Persistent plan: `pl_4b865f77a95c9400aeb917b3`

## Acceptance target

For one warm, calculation-owned resident g-xTB SCF run:

```text
submissions                   = 1
hard_waits                    = 1
readback_calls                = 1
per_iteration_upload_bytes    = 0
per_iteration_readback_bytes  = 0
```

The returned energy, iteration count, density, orbital state, final potential, and final KFOCK shell-response handoff must satisfy the existing mixed-precision parity tolerances. The required resident policy remains fail-closed until every dynamic contribution required by the production calculation is device-resident.

## Phase 1 — dedicated resident driver boundary

Status: complete.

Implementation:

- `WebGpuF32ResidentScfRequired` is intercepted in `run_prepared_coulomb_scf` before construction of `GxtbScfHooks`.
- The policy is routed through `resident_gpu::run_gxtb_resident_scf`.
- Builds without native WebGPU support return an explicit error.
- `run_gxtb_resident_scf` remains fail-closed while the graph is under construction.
- Repository-policy coverage asserts that the dedicated executor cannot re-enter `scf_iterate_with_method_hooks`.

Validation:

| Gate | Result | Elapsed | Peak child RSS |
|---|---:|---:|---:|
| Generic-interface architecture test | 1 passed | 15.224 s | 225,476,608 B |
| Resident-targeted WebGPU tests | 22 passed, 3 ignored | 25.588 s | 3,275,292,672 B |

## Phase 2 — encode-only resident GPU stages

Status: complete.

Implementation:

- Added reusable encoder and shared-buffer interfaces for full-Fock DIIS, canonical spectral solve, density construction, energy-weighted density, Mulliken projection, potential evaluation, base-Fock lowering, KFOCK coefficient regeneration, complete KFOCK, and repulsion.
- Existing host-returning entry points remain thin test/compatibility wrappers.
- Repulsion pair evaluation and atom reduction now share one command encoder and one combined readback.
- Added a direct composition regression encoding DIIS, canonical spectral solve, density construction, and Mulliken projection into one command buffer.

Validation:

| Named gate | Result | Elapsed |
|---|---:|---:|
| `encode_only_diis_spectral_and_mulliken_share_one_submission` | 1 passed | 20.944 s including rebuild |
| `webgpu_resident_spectral_step_matches_one_shot_and_reuses_buffers` | 1 passed | 0.087 s |
| `webgpu_resident_full_fock_diis_matches_released_stage_schedule` | 1 passed | 0.070 s |
| `webgpu_resident_kfock_coefficients_match_released_charge_scaling` | 1 passed | 0.071 s |
| `resident_density_to_fock_graph_matches_host_packed_fused_path` | 1 passed | 0.074 s |
| `webgpu_gxtb_charge_pair_theory_matches_cpu_f32_on_metal` | 1 passed | 0.086 s |

Phase total: 6 passed, 0 failed; 21.415 s; peak child RSS 3,259,318,272 B.

Direct composition telemetry:

```text
submissions    = 1
hard_waits     = 1
readback_calls = 1
upload_calls   = 0
```

Repulsion-wrapper telemetry:

```text
submissions    = 1
dispatches     = 2
hard_waits     = 1
readback_calls = 1
```

## Phase 3 — canonical resident macrocycle

Status: complete.

Implementation:

- Added `GxtbResidentCanonicalMacrocycle`, which composes the exact restricted device dataflow: raw Fock, full-Fock DIIS, canonical generalized eigensolve, Aufbau occupation, density and energy-weighted density, Mulliken multipoles, potential/base-Fock lowering, resident KFOCK coefficient regeneration, complete KFOCK, and device copy of the generated Fock into the next-cycle DIIS input.
- The graph accepts prepared potential/Fock resources and validates their geometry signatures before every encoded cycle.
- Production g-xTB method hooks no longer expose `resident_orbital_step`, `restore_resident_final_fock`, or `begin_resident_fock_channels`.
- Repository-policy coverage rejects any occupied-subspace dependency in the production resident graph.

Validation:

| Gate | Result | Elapsed |
|---|---:|---:|
| Canonical macrocycle parity and telemetry | 1 passed | 21.016 s |
| Dedicated-driver and canonical-graph ownership policy | 1 passed | 15.760 s |
| Phase 2 one-submission regression | 1 passed | 0.115 s |

Phase total: 3 passed, 0 failed; 36.891 s; peak child RSS 3,218,489,344 B.

Canonical macrocycle telemetry:

```text
submissions    = 1
dispatches     = 25
hard_waits     = 1
readback_calls = 1
upload_calls   = 0
```

## Phase 4 — device energy, convergence, errors, and final state

Status: complete.

Implementation:

- Added a double-single compensated reduction for TB1–TB4 energy directly from the authoritative resident Mulliken shell/atom state and the packed static tables used by Fock construction.
- Added a compensated `Tr(P H0)` reduction using the FMA product residual, combined with exchange energy and four resident extra-energy slots reserved for later dynamic terms.
- Added a device control record with active/cycle/converged/error flags, independently latched released energy/density criteria, double-single current/prior energy, `delta_e`, and full-Fock DIIS RMSD.
- Matched the generic driver’s cycle-one semantics by comparing the first device energy to `energy_prev = 0`; density convergence remains active only from cycle two.
- Added fail-closed propagation for external device status, non-finite energy/residual, and DIIS-solve failure.
- Added device final-state buffers and captures for density, energy-weighted density, coefficients, orbital energies, occupations, mixed/raw Fock, shell/atom state, exchange response, total energy, and control metadata.
- Made the DIIS mixed-Fock buffer a legal device copy source.

Validation:

| Gate | Result | Elapsed |
|---|---:|---:|
| Compensated energy and complete final-state capture | 1 passed | 29.042 s including rebuild |
| Independent released energy/density latch sequence | 1 passed | 0.082 s |
| External error propagation and stop | 1 passed | 0.066 s |
| Phase 3 canonical macrocycle regression | 1 passed | 0.168 s |
| Existing CPU released-latch cross-check | 1 passed | 0.066 s |
| Device latch cross-check | 1 passed | 0.075 s |

Primary Phase 4 gate: 4 passed, 0 failed; 29.358 s; peak child RSS 3,442,655,232 B.

Controlled macrocycle telemetry:

```text
submissions    = 1
dispatches     = 28
hard_waits     = 1
readback_calls = 1
upload_calls   = 0
```

The CPU and GPU released-latch tests both passed. SymPy was unavailable in the prepared cluster Python environments, so the reduction was validated numerically against independently evaluated CPU TB1–TB4, `Tr(PH0)`, and exchange components.

## Phase 5 — Single-submission iteration budget

Status: complete.

Implementation:

- Added a common direct/indirect dispatch cursor and exact packed workgroup plans for DIIS, canonical spectral solve, Mulliken/potential/Fock lowering, device-side KFOCK coefficient regeneration, the complete 12-pass KFOCK graph, and both compensated energy reductions.
- Allocated one `STORAGE | INDIRECT` dispatch-argument buffer containing every physics and energy-reduction record for the configured SCF budget.
- Encoded every macrocycle into one command buffer. The convergence pass remains direct and, on convergence, max-cycle termination, or device error, zeros every later indirect record in place.
- Moved final-state capture after the encoded budget. Skipped cycles leave authoritative device state unchanged, so only one final matrix capture and terminal readback are required.
- Preserved direct wrappers and the Phase 3/4 execution order for focused component tests.

Validation:

| Gate | Result | Elapsed | Peak child RSS |
|---|---:|---:|---:|
| Release WebGPU compile gate before composition | passed | 15.051 s | 124,256,256 B |
| Focused indirect-budget execution and zeroing | 1 passed | 29.730 s including rebuild | 3,325,214,720 B |
| Complete resident-SCF graph regression | 5 passed | 0.161 s warm | 60,080,128 B |

Focused Phase 5 telemetry:

```text
submissions    = 1
hard_waits     = 1
readback_calls = 1
upload_calls   = 0
```

The device accepted the mixed `INDIRECT`/`STORAGE` buffer across ordered compute passes. With convergence forced at cycle two of a four-cycle budget, the final DIIS cycle remained two and every physics/reduction argument for cycles three and four was zero.

## Remaining phase

6. Complete resident dynamic physics: repulsion, D4, production driver integration, and end-to-end parity, telemetry, and caffeine benchmarks. Device-side KFOCK coefficient regeneration is already wired into the composed graph and covered by Phases 3–5.

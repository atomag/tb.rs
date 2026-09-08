# Resident g-xTB GPU implementation — 2026-09-06

Starting revision: d775cf491c55fb758788b862f4e71fad028be36c, with existing uncommitted KFOCK, response, algebra and documentation work preserved.

Scope: implement the eight requested improvements for native WebGPU g-xTB. The initial full-resident acceptance scope is finite, restricted, zero-temperature SCF. Existing unsupported physical features remain explicit errors until separately implemented and validated. No numerical tolerance is relaxed to obtain a performance result.

| Item | Work | Status | Acceptance evidence |
|---|---|---|---|
| 1 | Replace whole-matrix single-workgroup spectral solve with multi-workgroup GPU eigensolve | Integrated; isolated 1–1024 AO and generalized metric/projector tests pass; full-SCF parity and performance gates open | Generalized residual, orthogonality, spectral/projector parity, full-SCF convergence, paired timings |
| 2 | Retain calculation-owned geometry buffers and recurrence graph across calls | Same-geometry graph/reset reuse verified; in-place geometry updates remain open | Warm allocation/upload counts; restart, reset and geometry invalidation tests |
| 3 | Keep DIIS and convergence control on device | Device control retained; bounded four-cycle command batches eliminate public-run device loss; policy parity open | Per-cycle parity with released policy; no intermediate host matrix round trips; scalar control polling at command-batch boundaries |
| 4 | Build density on device and weighted density only when requested | Implemented; terminal-only allocation/dispatch/readback and numerical tests pass | Density/electron-count/weighted-density parity; no unused weighted-density dispatch or readback |
| 5 | Connect charge/multipole/potential/KFOCK/Fock producers through resident buffers | Integrated; caffeine same-density Fock error below 7e-7 Eh; larger-system validation running | Contribution parity and generation-consistent energy/Fock/charge state |
| 6 | Use validated device energy with lazy host materialization | Compensated total-energy regression fixed; authoritative energy/lazy state still pending | Full energy decomposition and host-reference parity; output-specific transfer counters |
| 7 | Connect GPU one-electron outputs directly to resident SCF | Pending | Integral/H0 parity, overlap preparation, no GPU→host→GPU static matrix round trip |
| 8 | Extend resident AO range and benchmark full execution | 1024-AO route enabled after isolated tests; molecular and paired performance validation running | 264/330/396/528/792/1024 AO coverage; baseline/candidate wall time, RSS, cycles, errors and telemetry |

## Verification record

- Initial and post-change registered `cargo check`: passed (exit 0), with existing warnings.
- Default workspace `cargo test`: passed (task `task_03f6de83b72a10d6`, exit 0). This feature set excludes GPU-specific tests.
- Five existing resident recurrence/control tests passed (`task_14684bd98b66650e`).
- All 97 registered WGSL kernels passed source identity, parsing, validation and f32-only checks (`task_250a7bd4b3922e3b`).
- New block-Jacobi known-spectrum test passed at 1, 7, 16, 17, 31, 32, 33, 66, 132, 264, 528 and 1024 AOs (`task_83235ffc604adea2`). At 1024 AOs, checked residual = 4.8175685e-6, checked orthogonality error = 1.8411897e-5, and maximum eigenvalue error = 1.2993813e-5. Larger-size residual/orthogonality checks sample six columns; all eigenvalues are checked. These isolated test wall times are not paired performance measurements.
- The original 250-cycle command buffer lost the GPU device, while 1-cycle and 16-cycle public runs succeeded. Bounded four-cycle batches now complete the full 250-cycle budget without device loss (`task_f6b40c4cc1d045d6`), retaining all electronic state on-device and reading only convergence control between batches.
- The integrated block-Jacobi generalized test passed (`task_58b44021172aae37`) at 7/33/66/264 AOs with a nontrivial dense metric; all eigenvalues, generalized residuals, metric orthogonality, density and weighted density were checked.
- Earlier failed caffeine checkpoint (superseded below). CPU reference: 14 cycles, -678.4818725989041 Eh. Batched old spectral route: 22 cycles, -678.481516850869 Eh. Block spectral route: 24 cycles, -678.4814839970159 Eh. These public runs converge but fail the numerical acceptance contract; no speedup is claimed.
- Earlier failed same-density diagnostic (`task_af22af5d22204efc`): shell charge error 1.3816e-6, atomic charge error 2.2642e-6, occupied metric diagonal error 2.4165e-6, maximum full-Fock discrepancy 7.2101e-3 Eh at AO (54,54). The next check separates base Fock and exchange. Device energy remains non-authoritative until its decomposition passes.
- Release-LTO baseline lifecycle binary built successfully in `target/gpu-eight-baseline`.
- Original public resident caffeine run failed before SCF: an empty `InteractionList` was passed as an active host owner. The entry fix passes `None` for an empty list; nonempty host interactions remain rejected. Public execution now reaches and completes SCF. A valid pre-eigensolver timing baseline must also include the bounded command-buffer fix.
- Source reads and registered project-task execution are available. Two Python/subprocess execution requests were blocked before reaching MCPX; no repository side effects occurred from those requests.

### Later verified checkpoints

- Eigenvector normalization preserves the isolated eigensolver/projector gates and reduced caffeine electron-count drift. With the total-energy fix, caffeine reaches 15 cycles and -678.4818704985437 Eh, about 2.10e-6 Eh from the 14-cycle CPU reference (`task_ab2dc45cbc7053c7`). Equal SCF cycle-count acceptance remains open.
- The isolated total-energy high/low test first failed with a discarded low component. Reusing the tested KFOCK rounding barriers fixed it: n=1/16/66/264 errors range from 9e-16 to 1.1e-12, with nonzero low components (`task_490b0435b6b10b78`).
- All seven recurrence/reset tests passed (`task_e6cb931ac557a084`). Repeated identical tiny graphs preserve control, DIIS history length, density and energy exactly, with zero warm allocations/recompilations and two input/control uploads.
- Public caffeine fresh-state reuse passed three times (`task_d2ade206d8f1bffd`), with identical energy and 15 cycles, zero warm buffer allocations and zero warm pipeline compilation. Warm wall times were 222–225 ms at this checkpoint; this is still slower than CPU and is not an accepted speedup.
- All eight recurrence tests, including terminal-only weighted density, passed (`task_a374d93db4ba93a3`). Energy-only SCF leaves W unallocated. A W request allocates one matrix, runs one dispatch and reads exactly that matrix; subsequent requests reuse capacity and match the independent contraction.
- An eight-sweep block-Jacobi budget passed the unchanged spectrum and generalized-projector tests through 1024 AOs (`task_7f188a40605024a6`); the 1024-AO known-spectrum case converged in six sweeps. The production resident driver now uses this budget and permits up to 1024 AOs; full molecular validation is separate.

## Measurement boundaries

- Host wait time includes outstanding GPU computation and synchronization. It is not a direct measurement of synchronization overhead. Stage timestamps and dependency tracing are required to separate these costs.
- API upload/readback byte counters measure payloads, not physical bus traffic.
- Report cold preparation, warm fresh-state, fixed restart, geometry-update, and terminal materialization separately.
- Preserve old numerical and performance results with their source/binary provenance; do not present them as measurements of the new implementation.

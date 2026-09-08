# Native resident g-xTB performance — 2026-09-08

## Closure

The requested finite, restricted, integer-occupation native-GPU cycle is complete
through 792 AOs. The corrected release-LTO pin is faster than the current single-thread
CPU path and remains below 2x CPU process peak RSS in every 792-AO lifecycle/order
measurement. 1024 AOs are outside this performance cycle.

Final binary SHA256:
`f93b4161c1799a14bbe57c12388422115fb3afa21254772b9249d21620723b52`.
Verified 857-file source archive SHA256:
`2c8e193beafbdc578dca295b4e68382a5af33b96b6d83923594c685383d54394`.

Report: `benchmarks/gxtb-native-performance-20260908-report.md`.

| ID | Work | Final status |
|---|---|---|
| P0 | Provenance | Complete. Corrected release binary and 857-file source archive are pinned, source-stable across build and rehashed. |
| P1 | Command residency/traffic | Complete. Four-cycle scalar checkpoints stop scheduling beyond accepted convergence and bound native command residency. |
| P2 | Eigensolver/DIIS work | Complete for this cycle. Cooperative compensated DIIS, tiled transforms and size-dependent local Jacobi work pass unchanged global gates. |
| P3 | Numerical convergence/state | Complete. Normalization/density/population rounding defects and incomplete Range-I terminal virtual orbitals have direct falsifying tests and downstream-consumer validation. |
| P4 | Lifecycle/memory | Complete at 792 AOs. All five lifecycle modes pass both orders; GPU/CPU RSS is 0.655–0.911 for prepared/restart/geometry modes and 0.805–0.840 for fresh-session setup. |
| P5 | Crossover | Complete. 66–396 AOs remain CPU-faster; the longer reversed 528-AO pair and both 792-AO pairs pass, locating the measured crossover between 396 and 528 AOs. |
| P6 | Regression runtime | Complete. Maintained 1,271-test library coverage is hard-capped: 50.610 s serialized resource tests + 7.794 s complementary CPU tests, with an 8 s/test critical limit on the serialized partition. |

## Final gates

At 792 AOs, prepared-fresh GPU/CPU time is 0.572–0.577 and RSS 0.900–0.907.
Geometry is 0.407–0.425, frozen restart 0.306–0.312, device restart 0.454–0.480,
and fresh-session setup 0.610. All ten lifecycle/order records pass physical, speed,
memory and independent CPU-energy gates.

The exact final binary passes all same-density 2e-5 gates: full residual 1.4502e-5,
mixed residual 1.2171e-5, metric error 3.6750e-6, projector error 1.1407e-7,
Fock error 3.4240e-7 and electron-count error 2.6294e-6. Same-density total-energy
error is 8.171e-6 Eh; runtime CPU/GPU error is 2.5928e-5 Eh against the unchanged
5e-5 Eh 792-AO gate.

`benchmarks/gxtb-fast-regression.py` enforces the maintained regression budget. Timeouts
are treated as defects. Benchmark-scale cubic or full finite-difference audits remain
opt-in/release acceptance rather than making normal validation multi-minute.

## Experiment disposition

Identity-rotation skipping, broad workgroup-zeroing exemptions and unusable timestamp
probes were measured and reverted. The failed globally-short local-Jacobi experiment
informed the retained size-dependent policy. Profiling-only stage and cycle tracing was
removed. Raw experiments remain ignored historical evidence; no failed probe is carried
as a production optimization claim.

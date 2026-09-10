# GPU/CPU overhead ablations — 2026-09-10

Baseline: clean main commit 667d70bc62657a324822aba6bee08b7d4ffc5008. Use the immutable canonical-final binary 19166bffaa05cad4b4a39d63421cc6840e3bef93ea95c179ea6a3ae60abfdc9a. Earlier failing canonical variants are historical context and are excluded as accuracy-equivalent controls.

A: register-block the compensated spectral matrix kernels (16x16 output tiles, 8x8 threads, four outputs/thread) while preserving each element's accumulation order and rounding boundaries. Measure kernels independently against the original shader, then whole lifecycles.

B: investigate terminal work duplication and fallback activation. Remove only work whose inputs and ownership prove it redundant; preserve full residual checks, live DIIS/secant history, reset semantics and explicit errors.

C: profile and optimize native CPU tridiagonal reduction and/or matrix operations. Keep the same Hamiltonian, stopping thresholds and thread controls. Use scalar/reference oracles, noncontiguous cases and whole-SCF checks.

Each accepted variant requires independent numerical validation, serialized reversed A/B measurements, source/binary/input hashes, cycles, wall latency, peak RSS and resource telemetry. Fresh state, restart, geometry and materialization are distinct outcomes. Report rejected variants and interaction effects. No threshold relaxation, silent CPU fallback, benchmark-baseline substitution or universal optimality claim.

Commands execute through workspace Python. Runtime source is frozen before timing. The independent canonical gate remains 2e-5, CPU energy gate 5e-5 Eh at 792/1024 AO, existing metric/projector gates and maintained test timeouts are unchanged.

# Resident g-xTB PBC implementation and acceptance

Starting revision: a9eb8026d2489f9eb1e6282bbb42d64173533310.

## Execution boundary

Implement the maintained real, restricted, zero-temperature Gamma-point periodic model in the calculation-owned resident SCF executor. Geometry-dependent explicit-image integrals, Ewald operators and dispersion constants are prepared once with the maintained f64 geometry producers and uploaded explicitly. All density-dependent SCF work (Mulliken populations, shell expansion, AES contraction, local exchange and its charge derivative, repulsion, D4 charge response, eigensolve, density, DIIS, convergence) remains on the GPU. This is an explicit periodic geometry bootstrap, with no per-cycle CPU fallback. Keep the existing finite native-f32 preparation unchanged. Non-Gamma sampling, unrestricted states, periodic nuclear response and unsupported solver policies remain explicit errors until independently implemented and verified.

## Missing boundaries and implementation order

1. Pin a non-vacuous failing TiO2 resident test before integration. Preserve CPU/PBC source and current error evidence.
2. Upload the image-complete periodic H0, overlap and multipole integrals from one prepared owner. Preserve lattice/geometry invalidation and host materialization.
3. Pack the maintained periodic AES Ewald operator, including reciprocal/self contributions and quadrupole ordering, into a geometry-static GPU contraction. Retain the periodic shell expansion kernel from its existing source-backed cache.
4. Lower the periodic local exchange coefficients with the same live shell-charge derivatives as the CPU periodic owner. Exclude the finite-only interatomic exchange terms.
5. Supply image-complete repulsion pair kernels and periodic ATM energy; keep D4 two-body charge response on the GPU.
6. Enable only verified periodic eligibility. Resolve automatic backend selection using physical capability, without conflating its legacy generation-pipeline threshold with resident performance.
7. Validate frozen-density potential/Fock/energy against independent CPU evaluation using nonzero charges and multipoles. Then test fresh, reset, restart, geometry and lattice updates, translation covariance, failed requests and cached public state. Extend AO size only after verifying every device extent.
8. Run the maintained library gate without changing time caps or numerical tolerances, relevant docs/tests, and serialized TiO2 unit/supercell benchmarks with immutable source/binary/input provenance. Retain finite caffeine regression coverage.

## Numerical provenance

Use the existing maintained CPU owners and their checked-in source/binary-boundary provenance: gxtb/model.rs explicit-image preparation; gxtb/multipole/electrostatics.rs periodic Ewald energy/potential; gxtb/exchange/kernel/dense_fock.rs periodic cluster-product construction and released get_gons fields; disp/d4 periodic pair/ATM owners; gxtb repulsion kernel. Reuse the original formulas and stopping thresholds. A same-backend reset test alone cannot establish physical correctness. Record acceptance and remaining scope separately.

## Status

Verified final release: freeze-v6, binary e0e67b2cb60ebec49961e3c8294792932f14897cc627e9d66d88a3f9da8c6598, source manifest 710221b45d29699a3d9ad991bf523febc6e120960466dd968f9b1b15980dc65d. Maintained gate: 1288 passed, zero failed, seven ignored; serialized 48.188 s, slowest 6.943 s, CPU partition 7.518 s. All three explicit PBC release tests and all five doctests pass. Both production feature checks and the frozen binary build have zero warnings. The pre-existing 19 lib-test warnings remain outside this task.

The final matrix has 23 accepted points, four accepted 8/16-thread CPU comparisons, and ten accepted exact-prefix canonical audits. At 1088 AO, steady fresh-state resident GPU is 2.883x faster than the one-thread CPU reference and 1.257x faster than the 16-thread comparison. Restart is 4.787x faster and geometry update including preparation is 1.509x faster than the one-thread reference. Small systems remain faster on CPU. The historical automatic policy remains capability-aware and conservative.

The geometry/canonical Jacobi alias, device-density retry ownership, stiff secant response and strict canonical arithmetic regression have isolated coverage. Full report, numerical maxima, provenance, CPU bootstrap boundary and retained unsuccessful candidates are in benchmarks/gpu-pbc-20260911/README.md, METHOD.md and summary.json. Periodic nuclear response, non-Gamma sampling, chain/slab and unrestricted support remain explicit exclusions. The authorized commit excludes the pre-existing AGENTS.md modification.

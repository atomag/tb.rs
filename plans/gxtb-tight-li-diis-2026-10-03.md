# Tight CPU Li DIIS duplicate-history repair — 2026-10-03

## Causal defect and scope

Fresh compressed public Li (the rotated/displaced POSCAR fixture, scale 0.9999) failed at CPU SCF cycle 6 with `solve_linear: LU decomposition failed` under energy/density tolerances 1e-10/1e-8. Cycle 5 already had full-Fock residual 3.5900328612129844e-16. Capturing the augmented Gram showed that histories 2 and 3 had exactly identical rows and columns, with diagonals 8.248535004537016e-30. The three-history system from cycle 5 had solved successfully.

The Fock-only solver now tries the unchanged ordinary LU path first. Only its explicit singular-LU numerical error permits an exact duplicate quotient. It retains the first identical row/column/RHS representative, solves that reduced system with the same LU, inserts zero coefficients for removed duplicates, and certifies every original equation, including the affine sum constraint, with a dimensionless backward-error bound. This is the same released augmented DIIS system, not a fitted correction or a new ridge term. The named existing released boundary is `released_mno2_diis_gram_uses_dgetrf_dgetrs_solution` in diis.rs.

Nonduplicate singular histories remain errors. Nonfinite and invalid inputs remain errors. Generic algebra, EEQ/TRAH solves, generic DIIS, SCC ridge guards, full-Fock residual definitions, occupations and physical acceptance tolerances are unchanged. No coefficient cap is bypassed: the existing full-Fock mixer had no such cap; the generic guarded SCC path is untouched.

## Red/green evidence

Directory: `target/public-li-certificate-20261002/`.

- Red CPU-only test: `tight-li-cpu-red-gram.json`, binary SHA256 2819ee72609dd852ceed9cb1098bd17459c80629affdd3ae59f9f0892e875f5f
- Focused green: `tight-cpu-green.json`, energy -15.106293892681558 Ha in 6 cycles; cycle 6 coefficients [-3.999999999999975, 4.999999999999975, 0, 0]
- Unit coverage: `quotient-unit.json`; exact captured Gram, zero histories, duplicate nonzero histories across Gram scales 1e-200 through 1e200, ordinary-LU identity, generic/nonduplicate singular rejection, invalid/nonfinite inputs, affine normalization and reset
- All available DIIS tests: `diis-all.json`, 8 passed
- Full-Fock tests: `fock-diis-all.json`, 15 passed, including six released trajectories and unmixed physical-Fock observer
- Green binary SHA256: 9fb14b8e37bc2ceedbef4ed0ebc3e4f9539ab48b170054b9c820d550c6d1279b; combined source build 26.4477s, below unchanged 30s cap

Final formatting affects only newly added blocks. The expanded CPU regression passes both fresh ±1e-4 and ±5e-5 strain stencils against the independent tight CPU center trace -0.19642548481184421 Ha. All four strained solves converge in 6 cycles. FD errors are 4.81559924e-8 and 1.90326220e-8 Ha, below the unchanged 2e-5 CPU physical-stress gate. Final evidence: `cpu-panel-final.json`, `diis-final.json` (8 passed), and `fock-diis-final.json` (15 passed). Final binary SHA256: 080f2ccc05bace7a6597b977b71fc8631ad274a50023e79e2da35e6dcb0781ec. Build completed in 26.3271s. `git diff --check` passed for touched Rust files. The narrow CPU duplicate-history repair is verified; the aggregate maintained gate is coordinated separately.

## Separate unresolved GPU acceptance

The repaired CPU solve lets the original self-energy finite-difference audit reach its next assertion. At h=1e-4, analytic GPU trace is -0.19643090665340424 Ha; tight CPU FD is -0.1964255329678366 (error 5.3736856e-6, passing 3e-4), while GPU self-energy FD is -0.1935187279400452 (error 2.9121787e-3, failing 3e-4). Evidence: `tight-li-self-fd-after-quotient.json`. The test stops before h=5e-5. This CPU repair does not establish GPU energy/stress acceptance.

The maintained gate must be refreshed on final source. No commit, push, dependency installation, installed-module replacement or cleanup performed.

# Fe3O4 SCF/DIIS Localization Design

## Objective

Identify the first non-dense algorithmic difference between native Rust g-xTB
and the named released x86_64 binary for periodic Fe3O4, fix it when the source
is not dense eigensolver rounding, and validate final energy, forces, stress,
charges, shell populations, orbitals, occupations, bond orders, and multipoles.

The final-product gate is relative L2 `<= 5e-3` or maximum absolute difference
`<= 5e-5`. Intermediate state is diagnostic only and is not a parity gate.

## Existing Evidence

- Cycles 1--4 and 8 match through raw Fock, mixed solve Fock, spectrum,
  density, and Mulliken state to numerical roundoff.
- At cycle 16, the source density already differs by `1.044e-8`; output density
  differs by `1.888e-7`.
- Replaying the exact released cycle-16 state reproduces the released raw Fock
  to `5.551e-16`, overlap to `1.110e-15`, eigenvalues to `1.110e-15`, and
  density to `6.062e-14`.
- The current native terminal failure is a cycle-164 DIIS excursion accepted by
  the released-style convergence latch. Cycle 163 charge passes the final gate;
  cycle 164 has coefficient L1 norm `10.978234` and moves the third Fe charge by
  `4.884352e-3`.
- Native cycle 10 is the first obvious high-gain event, with DIIS coefficient
  L1 norm `2464.580072`.

These facts exclude a static g-xTB Fock formula, Mulliken/quadrupole formula,
and one-shot generalized eigensolve defect through cycle 16. They do not yet
identify the first operation that branches between cycles 8 and 16.

## Diagnostic Panel

Use a minimal one-variable Fe3O4 family:

1. original symmetric cell, UHF 4;
2. one oxygen displaced by `0.01 Angstrom`, UHF 4;
3. uniformly expanded lattice and Cartesian coordinates by 2%, UHF 4;
4. uniformly compressed lattice and Cartesian coordinates by 2%, UHF 4;
5. original cell, UHF 0;
6. existing periodic MnO2 as a non-Fe magnetic control.

Rust runs natively on the pinned Mac host. Released g-xTB runs in the existing
x86_64 Docker/QEMU environment with `OMP_NUM_THREADS=1`; OMP4 is captured only
when a case shows endpoint sensitivity.

## Focused Boundaries

Do not capture complete trajectories by default. Capture cycles 1, 4, 8, the
first native high-gain DIIS neighborhood, and the accepted terminal state.
For the baseline, capture released cycles 9--11 and directly record:

- accepted source state;
- raw full Fock;
- DIIS history count and ordering;
- Pulay Gram matrix and constrained right-hand side;
- solved DIIS coefficients;
- mixed solve Fock;
- solved density and derived Mulliken state.

Compare the same released input with the Rust implementation at each stage.
The first differing stage selects the fix. Residual fitting is prohibited.

## Decision Rules

- If released and Rust Gram matrices differ first, fix history packing or dot
  reduction order from the named boundary capture.
- If Gram matrices match but coefficients differ, fix the pure-Rust small
  constrained solve using the named released boundary and checked-in LAPACK
  translations.
- If coefficients match but the mixed Fock differs, fix coefficient application
  order or Fock-history ownership.
- If all DIIS boundaries match and only solve-to-density rounding seeds a
  different basin, leave production code unchanged as requested.
- Never add a residual-derived correction, case-specific route, or fallback.

## Validation

After a non-dense fix, run the complete final-product gate for the diagnostic
panel, MnO2, UO2Cl2, and all 29 f elements. Confirm that cycle count does not
increase materially; fewer cycles are preferred but cycle parity is not
required. Retain Ce2O3 only as a conditional sentinel.

# g-xTB Exact Work Reduction Design

## Goal

Beat the released ARM64 g-xTB binary on the four-thread, end-to-end molecular
gradient benchmark by removing mathematically unnecessary work at three
algorithmic boundaries:

1. KFOCK matrix products over exact overlap support;
2. one block-sparse ACP projector reused by forward and derivative consumers;
3. a zero-temperature virtual-complement eigensolve for eligible intermediate
   SCF iterations.

The implementation must not change parameters, electronic temperature, mixer,
SCF convergence thresholds, integral cutoffs, or equations.

## Baseline and required gain

The primary benchmark is the 384-atom eugenol cluster (`960` AOs, `512`
occupied orbitals, `448` virtual orbitals) at four threads. A fresh five-run
baseline measured:

- Rust median wall time: `4.162987833 s`
- Rust median maximum RSS: `720.875 MiB`
- released ARM64 g-xTB median wall time: `3.932588291 s`
- released ARM64 g-xTB median maximum RSS: `545.296875 MiB`

Rust therefore needs at least a `5.54%` wall-time reduction, approximately
`230 ms`, to cross the reference median. The benchmark comparator is exactly:

`ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb`

with SHA-256
`874673d108e5d30c0989e972b3e3596ba2624395a159c8c6ee4d6248aa7979bf`.

## Evidence boundary

The virtual-complement identity is sourced from Ida-Marie Høyvik, *The spectrum
of the atomic orbital overlap matrix and the locality of the virtual electronic
density matrix*, Molecular Physics 118 (2020), DOI
`10.1080/00268976.2020.1765034`.

Checked-in evidence:

- `ref/papers/hoyvik-2020-virtual-density-matrix.pdf`
  - SHA-256:
    `ded8ae3828642c87837bf4a9e94f19d2bc8ad45e5552ae38e222c1cc2ca4c7d5`
- `ref/papers/evidence/hoyvik-2020-page-4.png`
  - rendered PDF page 4
  - Equation (5): `D_v = S^-1 - D_o`
  - Equation (6): `D_v = C_v C_v^T` for orthogonal virtual orbitals

Combining Equations (5) and (6) gives the exact unscaled occupied projector
`D_o = S^-1 - C_v C_v^T`. For a restricted closed-shell density with
occupation two, production uses
`P = 2 (S^-1 - C_v C_v^T)`.

This identity authorizes only the complement reconstruction. It does not
authorize a new cutoff, fitted coefficient, approximate projector, or
convergence rule.

## Design 1: exact-support KFOCK products

### Current waste

`GxtbExactAoBlocks::from_joint_support(density, overlap)` unions the support of
the dense density and overlap matrices. The density is normally dense, so this
collapses into one AO-wide component and the KFOCK path computes full dense
products for:

- `P S`;
- `S P S`;
- `S G`;
- `G' S`.

The overlap already has exact shell-block support in
`HamiltonianIntegrals.overlap_shells` and `ShellColumnIndex`. Re-discovering
support from the dense density destroys that information.

### New representation

Introduce a prepared exact-overlap product plan, built once from the existing
shell support. The plan stores only exact nonzero shell panels and their
contiguous AO ranges. It introduces no numerical cutoff.

The four products keep dense outputs, but accumulate them from supported
overlap panels:

- dense `P` times supported columns of `S`;
- supported rows/columns of `S` around the intermediate `P S`;
- supported rows of `S` times dense `G`;
- dense `G'` times supported columns of `S`.

The product plan is prepared with the SCF integral state and borrowed by every
KFOCK energy/Fock cycle. Production must not scan the density to infer product
support.

### Tests

Isolated kernel tests compare every support-aware product to the current dense
formula for:

- one full support block;
- multiple contiguous shell blocks;
- scattered support;
- nonsymmetric dense operands;
- empty supported off-diagonal blocks.

An ownership test pins that production receives exact overlap support and never
constructs a joint density/overlap component graph.

## Design 2: one block-sparse ACP projector

### Current waste

Finite ACP preparation materializes a dense AO-by-auxiliary overlap matrix.
Forward construction scales that dense matrix and performs a full dense product
to obtain the Hamiltonian. Final derivatives then compute another dense
`P * S_acp` before traversing the same screened shell/auxiliary relationships.

The measured eugenol cost is approximately `305 ms` before SCF and `397 ms`
during final derivatives.

### New representation

Build `AcpProjectorBlocks` directly during the existing screened AO/auxiliary
recurrence. Each block records:

- its AO range;
- its auxiliary range;
- contiguous overlap values;
- the existing auxiliary weights.

The screened recurrence and its cutoff remain unchanged. The same block owner
serves all consumers:

1. construct dense symmetric `H_acp` from supported weighted block rank-k
   updates, accumulating one triangle and reflecting once;
2. compute the projected density `P * S_acp` from dense density panels and the
   same supported overlap blocks;
3. feed that projected density into the existing Cartesian and q-vSZP
   derivative recurrence.

Dense AO-by-auxiliary materialization remains available only through an
explicit diagnostic/test method. There is no production dense fallback.

### Tests

Against the current dense formulas, pin:

- ACP Hamiltonian;
- `P * S_acp`;
- ACP energy;
- Cartesian gradient;
- q-vSZP basis derivative;
- finite/PBC capability behavior.

Tests include multiple blocks sharing AO and auxiliary ranges so accumulation
and symmetry errors cannot pass vacuously.

## Design 3: zero-temperature virtual-complement eigensolve

### Eligibility

Use the complement path only when all of these mathematical conditions hold:

- restricted closed shell;
- exactly zero electronic temperature;
- full-rank overlap in the existing generalized-eigensolver representation;
- at least one occupied and one virtual orbital;
- the requested virtual suffix is smaller than the full eigensystem.

Eligibility is explicit. An eligible complement solve that fails returns an
error. There is no silent full-solve fallback.

### SCF algorithm

The first SCF eigensolve remains full so the ordinary initialization semantics
and complete orbital state are unchanged.

For eligible intermediate cycles:

1. reduce the generalized symmetric problem with the existing prepared overlap
   factorization;
2. solve only the highest `n_virtual` eigenpairs;
3. back-transform the virtual coefficients `C_v`;
4. reconstruct the restricted density as
   `P = 2 (S^-1 - C_v C_v^T)`.

`S^-1` is materialized once from the already prepared overlap factorization and
retained with the eigensolver workspace.

When the intermediate density satisfies the ordinary convergence latch, run a
mandatory full canonical closure on that same final Fock, rebuild the density,
charges, and energy, and apply the unchanged convergence test. This is a
defined finalization stage, not a fallback. The returned orbital energies and
coefficients are therefore the standard complete canonical set required by
gradients and output.

### Pure-Rust eigensolver boundary

Extend the translated pure-Rust eigensolver stack with an explicit index-range
request:

- `dstemr`: requested tridiagonal eigenvalue/eigenvector indices;
- `dsyevd`/symmetric driver: suffix range propagated through tridiagonal
  reduction and back-transform;
- `sygvd`: generalized suffix solve using the existing overlap reduction.

No external LAPACK backend is introduced.

### Tests

Pin the identity and solver separately:

- random SPD generalized pencils: suffix eigenpairs equal the corresponding
  columns of a full solve;
- complement density equals the occupied-prefix density;
- `Tr(S P)` equals the electron count;
- generalized idempotency and Fock commutator hold;
- water, caffeine, and eugenol shadow runs compare every selected intermediate
  complement density against the full canonical density;
- final energy, gradient, virial, and stress remain within `1e-3` relative
  error, with unchanged normal convergence settings.

## Error handling

Dimension mismatches, non-finite data, invalid support ranges, rank deficiency,
unsupported occupation models, and suffix-solver failure are explicit errors.
No dense ACP fallback, full KFOCK fallback, or failed-suffix full eigensolve is
allowed in the selected production path.

## Implementation and benchmark order

Implement and measure each feature independently:

1. exact-support KFOCK;
2. block-sparse ACP;
3. virtual-complement eigensolve;
4. all three enabled together.

Each milestone uses test-driven development: first add a non-vacuous failing
test, observe the expected failure, implement the smallest production change,
then run focused and complete tests.

The final binary must use `release-lto` (`-O3`, fat LTO, one codegen unit,
panic abort). Benchmarks use four threads, one warm-up, alternating candidate
and reference order, and at least ten measured end-to-end energy-plus-gradient
runs. Report median wall time, maximum RSS, SCF iterations, energy, force, and
stress/virial parity.

Acceptance requires:

- eugenol median strictly below the exact released ARM64 median, with a useful
  margin rather than a timing tie;
- no regression on the caffeine fixture, where Rust is already faster;
- molecular energy and full-gradient relative error at or below `1e-3`;
- periodic energy, force, and stress/virial relative error at or below `1e-3`
  against stable accepted baselines.

The previously observed four-thread RhO2 release-binary run is not a valid
sole acceptance oracle because it completed only a minority of repetitions and
its force discrepancy already exceeded `1e-3`. RhO2 still remains a required
Rust-before/after PBC regression fixture.

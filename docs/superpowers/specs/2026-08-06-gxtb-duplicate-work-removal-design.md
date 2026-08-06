# g-xTB Duplicate Work Removal Design

## Goal

Remove confirmed duplicated state, repeated materialization, and phase-spanning
derivative storage from the production g-xTB path without changing equations,
parameters, SCF convergence behavior, electronic temperature, or the four-thread
benchmark cap.

## Constraints

- Preserve the existing finite and periodic g-xTB equations and source ownership.
- Keep energy, force, and stress relative error below `1e-3`; existing parity
  should remain much tighter.
- Use the `release-lto` profile: `-O3`, fat LTO, one codegen unit, panic abort.
- Do not introduce an external LAPACK dependency or a fallback implementation.
- Keep public diagnostic/replay surfaces when tests or recovery tooling consume
  their decomposed matrices. Compact only the normal production runtime owner.

## Design

### 1. Stream finite ACP derivatives after SCF

The forward ACP source will retain only the AO-auxiliary overlap, auxiliary
weights, and forward Hamiltonian. It will not retain Cartesian and q-vSZP
derivative blocks. After SCF, the existing weighted ACP derivative traversal
will compute each screened shell-pair derivative and immediately contract it
into Cartesian gradient, stress, and q-vSZP basis adjoints.

This preserves SI Eq. 78c and the current contraction order while removing the
large derivative tape and its pre-SCF write/post-SCF read traffic.

### 2. Give D4 geometry storage one owner

The single-point runtime will prepare the g-xTB D4 cache once. SCF will borrow
that cache rather than constructing a second geometry-dependent cache. Cache
ownership returns to the single-point runtime after SCF so the same geometry
state serves classical, SCF, and final derivative phases.

### 3. Separate production and diagnostic one-electron state

Normal runtime will retain the combined one-electron Hamiltonian needed by SCF,
the normal-basis integral bundle, and the forward ACP projector source needed by
derivatives. Component matrices and the H0-basis integral ledger remain
available only through explicit diagnostic/replay outputs.

The compact boundary will be introduced without changing the existing public
diagnostic types.

### 4. Replace matrix-valued cache identity

The released KFOCK cache will retain its expensive computed AO result, but it
will stop cloning overlap and density matrices merely to prove that the next
Fock build belongs to the immediately preceding energy evaluation. A
generation token owned by the SCF driver will establish that handoff. The cache
will be cleared after convergence so the next-cycle result is not retained
during gradients.

### 5. Avoid derivative-only full-matrix materialization

The q-vSZP runtime-fused path will validate and consume
`HamiltonianMatrixInput` views directly. Diagnostic density-channel and
wavefunction materialization will occur only in the diagnostic branch.

The adjusted energy-weighted density will be represented as the existing
matrix input plus the exchange overlap adjoint until a downstream kernel truly
requires a materialized matrix.

### 6. Share immutable shell-TB state and accumulate DIIS in place

The shell-TB runtime will share its immutable second-order Coulomb/Hubbard model
between energy and gradient owners while retaining separate mutable caches.
Fock-DIIS will accumulate coefficients into one preallocated flat buffer rather
than allocating a full AO vector for every history entry.

## Error handling

Existing dimension, finite-value, periodic-owner, and source-compatibility
errors remain in force. New compact or borrowed-state boundaries fail explicitly
if an expected owner or generation is missing. No fallback path is added.

## Testing

Each change follows a red-green cycle:

1. Add an ownership or allocation-shape regression test that fails on the
   current implementation.
2. Implement one ownership change.
3. Run its focused unit tests and the complete `tb` library suite.
4. Run molecular and periodic energy/gradient/stress parity checks.
5. Build `release-lto` and measure median wall time and maximum RSS at four
   threads on the 384-atom eugenol cluster, the larger caffeine fixture, and
   RhO2 PBC.

Performance acceptance is based on measured reduction without a parity or SCF
iteration regression, not on a fitted target.

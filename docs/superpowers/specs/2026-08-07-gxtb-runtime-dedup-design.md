# g-xTB Runtime Deduplication Design

## Goal

Remove five confirmed sources of duplicate work and retained matrix storage from
the production g-xTB energy-and-gradient path without changing equations,
parameters, screening, SCF convergence, contraction order, or diagnostic
capabilities.

## Source and behavior boundary

All changes are ownership, traversal-fusion, or exact algebraic-representation
changes. They introduce no correction term, coefficient, selector, damping
function, periodic-image weight, numerical cutoff, fallback, or external
linear-algebra backend. Existing paper/released-binary distinctions remain
separately named.

## Design

### 1. One internal-CN derivative bundle and live final-response owners

Derivative-capable g-xTB preparation computes the internal coordination values,
Cartesian derivatives, and lattice derivatives together and retains one shared
immutable bundle. SCF consumes its values. Repulsion, ACP, H0, shell-TB, and AES
final derivatives borrow the same bundle rather than traversing internal-CN
pairs again.

Final shell-TB and AES response consumes the already-live SCF runtime owners.
The explicit public diagnostic/replay helpers may construct independent owners,
but the production single-point path may not.

### 2. One periodic AES rank traversal

The periodic AES derivative kernel traverses direct-space and reciprocal-space
pair data once and accumulates the named paper/released rank channels in
parallel output buffers. The finite fused traversal remains unchanged.

Tests compare every fused channel against the existing isolated rank
calculation before the isolated production calls are removed.

### 3. Exclusive production exchange and KFOCK reuse

Production exchange state is represented by an exclusive enum: paper MFX/OFX
or released KFOCK. A separate explicitly named diagnostic variant may retain
decomposed terms. Released production therefore allocates no inactive MFX or OFX
AO matrices.

The final derivative replay borrows the live exchange owner from SCF. KFOCK
reuses the transpose of a symmetric product when the existing symmetry contract
permits it, and consumes a prepared exact-overlap support plan rather than
rediscovering support from dense density.

### 4. One block-sparse ACP projector

ACP preparation records exact screened AO/auxiliary blocks from the existing
recurrence. Forward Hamiltonian construction and final projected-density
contraction use the same blocks. Dense projector materialization is diagnostic
only.

After the combined one-electron Hamiltonian has been assembled, compact
production state drops the standalone ACP Hamiltonian. No production dense ACP
fallback is added.

### 5. Composite H0 inputs and recycled DIIS storage

`HamiltonianMatrixInput` represents the adjusted energy-weighted density as a
borrowed three-term composite, avoiding a derivative-only full AO
materialization. Restricted ACP density is borrowed directly; unrestricted
spin sums remain lazy where consumers support them.

Fock-DIIS owns fixed reusable flat buffers for packing, error construction,
history rotation, and mixed output. Every operation preserves the current
element and coefficient summation order. History rotation recycles storage
instead of dropping and reallocating it.

## Error handling

Missing production owners, invalid support plans, incompatible matrix
dimensions, and non-finite values remain explicit errors. Selected production
paths have no reconstruction or dense fallback.

## Verification

Each change starts with a non-vacuous failing ownership, allocation-shape, or
legacy-equivalence test. Focused tests are followed by the complete `tb` library
suite. Final verification includes formatting, `git diff --check`, molecular
and periodic energy/force/stress parity, and four-thread `release-lto`
wall-time/RSS measurements on representative fixtures.

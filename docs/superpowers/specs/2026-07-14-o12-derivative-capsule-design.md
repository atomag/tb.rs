# O12 Derivative-Capsule Recovery Design

## Objective

Finish periodic g-xTB energy, force, and lattice-gradient recovery without
deriving production behavior from residuals. Rust and the released x86 binary
must execute each periodic derivative writer from identical, complete inputs;
normal runtime and replay tests must share one implementation.

## Root cause of the stalled recovery

The existing NaCoO2 terminal fixture contains density, `qat`, `qsh`, `dpat`,
and `qpat`, but this is not a complete derivative state. The released H0 and
q-vSZP writers also consume the energy-weighted density and finalized potential
channels. Periodic writer reconstruction also depends on prepared descriptor,
translation, and neighbor-list state. As a result, the current O12.6b fixtures
prove x86 capture consistency but cannot replay the Rust derivative ladder from
identical inputs.

## Architecture

### One production executor

`compute_final_derivatives` remains the only derivative implementation. It
gains an optional typed recorder that snapshots cumulative gradient, raw sigma,
and H0 CN adjoint after each named periodic writer. Normal runtime supplies no
recorder. The fixed-state replay API prepares the normal runtime and calls the
same executor with an explicit finalized potential.

There is no diagnostic formula, selector, environment fallback, or second
derivative route.

### Complete derivative capsule

A capsule contains:

- binary/architecture/capture provenance;
- structure and translation/list hashes;
- density and energy-weighted-density channels;
- `qat`, `qsh`, `dpat`, and `qpat` channels;
- finalized `vat`, `vsh`, `vao`, `vdp`, and `vqp` potential channels;
- released writer-entry and writer-return gradient/raw-sigma arrays;
- named call PCs and symbols for binary-only owners.

Missing, stale, non-finite, or dimensionally inconsistent fields are hard
errors. Unrestricted capsules retain separate alpha/beta density and X channels
while charge-derived owners consume the normal shared charge channel.

### Diagnostic fixture

Use one deterministic, distorted triclinic two-atom NaCl cell as the primary
derivative microscope. It must converge quickly and make every targeted
Cartesian and lattice writer non-vacuous. NaCoO2 becomes the first asymmetric
release validation rather than the routine used for every discovery rerun.

### Reverse-engineering boundary

GDB captures arrays and mutations in one privileged Docker run. Rizin provides
function bounds/xrefs. Ghidra decompiles only the first named mismatching
function in one warmed batch. The rendered paper images and complete local
`ref/tblite` routines provide equation and ownership meaning. A mismatch may
localize work but cannot authorize a term, coefficient, sign, or weight.

## Gate order

1. Capsule schema rejects incomplete accepted state and accepts complete
   density/X/potential inputs.
2. Normal runtime and replay call the same derivative executor.
3. The distorted sentinel is non-vacuous and exact writer-by-writer.
4. NaCoO2 fixed-state raw sigma is exact, then its public lattice gradient is
   within relative L2 `1e-3`.
5. NaCl and diamond close without symmetry-vacuous discovery conclusions.
6. TiO2 and Fe3O4 close forward energy/charge/SCF before derivative work.
7. MnO2 and Ce2O3 close heavy/open-shell validation.
8. The five-cell and open-shell release panels pass from clean processes.

Cycle count remains diagnostic. Atomic force and lattice-gradient release
errors must each be within relative L2 `1e-3`. Exact component gates remain
exact where the released binary exposes an isolated boundary.

## Stop conditions

- Stop at the first mismatching writer.
- Do not decompile an upstream or downstream function while its boundary is
  exact.
- Reject a discovery fixture if the targeted writer delta is vacuous.
- After two experiments without new argument-level evidence, recapture or
  change the fixture; do not stack speculative fixes.
- Never cross five similar failed attempts without changing the fundamental
  method.

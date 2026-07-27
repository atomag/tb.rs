# g-xTB Transferable Safe Patch Adaptation Design

## Goal

Adapt the source-preserving performance ideas from
`/Users/boyu/Downloads/gxtb_transferable_safe.patch` to the current worktree.
Measure wall time and peak resident set size before and after the changes.

## Baseline

The current worktree contains uncommitted periodic g-xTB changes. Those changes
form the baseline. The adaptation must preserve them and avoid stale patch hunks
that conflict with their ownership or image-completeness rules.

Before source edits, copy the current release executable and record:

- the source revision and dirty diff checksum;
- the full benchmark commands and environment;
- energy, SCF convergence, and iteration count;
- wall time and peak resident set size from macOS `/usr/bin/time -lp`.

Use two warmups and five measured runs for each benchmark. Report medians and
ranges. Build time and compiler memory do not count as runtime measurements.

## Accepted Algorithm Ideas

### Property-aware finite ACP preparation

Finite g-xTB energy evaluation needs the ACP projector overlap, weights, and
Hamiltonian. Analytic nuclear derivatives also need the prepared projector
derivative products. Add an explicit preparation capability so energy-only
construction can omit those derivative buffers.

The derivative-ready capability remains a strict superset. A runtime that
receives an energy-only prepared graph must rebuild the graph before evaluating
derivatives. The legacy public `XtbCalculator::gxtb` constructor remains
derivative-ready so existing callers keep their current contract.

Use one centralized capability selector at the single-point runtime boundary.
CLI and fixture constructors may request energy-only preparation when their
operation cannot request derivatives.

### Shared prepared SCF storage

`GxtbPreparedPreScfComponents` already owns the integral bundle and one-electron
Hamiltonian. Store the prepared graph in an `Arc` and let `ScfGeometryCache`
borrow those immutable arrays through an owning storage enum. Ordinary xTB
paths keep their owned storage.

Tests must compare addresses and prove that g-xTB runtime construction does not
deep-copy the integral bundle or H0 matrix. Callers that need mutable matrices
must clone the dereferenced arrays at that boundary.

### Fused D4 scalar and atomwise energy

The D4 atomwise ledger sums to the scalar non-self-consistent energy. Add a
combined trait method with a compatibility default, then override it in D4 to
compute the atomwise ledger once and sum it. Route g-xTB classical preparation
through that method.

Tests must prove one D4 traversal and numerical identity with the existing
scalar and atomwise results. This change does not alter D4 equations,
multiplicities, damping, cutoffs, or periodic ownership.

## Patch Corrections

- Name the preparation state as a derivative capability because the same source
  products can serve Cartesian and lattice derivatives.
- Keep ACP derivative-presence inspection inside the crate test boundary.
- Preserve the legacy derivative-ready constructor.
- Rebuild an energy-only graph before derivative use.
- Avoid CLI-wide intent plumbing when the runtime can select the capability
  without changing public command semantics.
- Adapt all storage dereferences to the current periodic implementation instead
  of copying stale hunk context.

## Evidence Boundary

These changes alter allocation, ownership, and traversal count. They do not add
or modify a g-xTB correction formula. Existing paper equations, checked-in
`ref/tblite` translations, and named binary captures remain the numerical
sources.

Reject any proposed hunk that changes a coefficient, sign, damping expression,
periodic-image weight, selector, or fallback route without an approved source
and an isolated non-vacuous test.

## Tests

Add focused tests for:

- energy-only finite ACP preparation omitting derivative products;
- derivative-ready preparation preserving those products;
- identical forward ACP and one-electron values across capabilities;
- runtime upgrade before derivative evaluation;
- pointer sharing for prepared integrals and H0;
- one-traversal D4 scalar plus atomwise evaluation;
- equality between fused and legacy D4 energy values.

Run focused unit tests after each change. Finish with formatting, compilation,
g-xTB repository-policy tests, reference fixtures, finite and periodic
single-point tests, and the relevant crate test suite.

## Benchmark Matrix

Use a finite energy-only case large enough to expose ACP derivative storage, a
matching derivative case, and a periodic case that covers shared prepared
storage and D4. Keep the executable, inputs, options, thread count, and
environment fixed within each before/after comparison.

Compare numerical results and SCF iterations before interpreting time or RSS.
Reject an optimization that changes the converged state or exceeds existing
parity tolerances.

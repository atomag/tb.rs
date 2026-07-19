# g-xTB Occupied-Prefix and f64 Product-Reuse Design

## Goal

Ship only the convergence-safe g-xTB work: correct occupied-prefix
eigenvectors, exact baseline SCF iteration counts, and exact full-`f64`
`(P*S)^T = S*P` reuse. Do not include the mixed-precision GEMM or mixed KFOCK
experiment.

## Branch strategy

Start from `main` on a new branch. Cherry-pick the occupied-prefix integration,
the split-block selected-eigenvector repair, and the occupied-prefix iteration
gate. Reimplement the transpose reuse directly against the pre-mixed full-`f64`
KFOCK code instead of reverting mixed commits or rewriting the experimental
branch.

This keeps the pushed history free of mixed APIs while leaving the old local
experiment branch recoverable until the clean branch has been pushed.

## f64 KFOCK change

The accepted SCF density and overlap are symmetric within roundoff. Compute
`P*S` once and expose `S*P` as its transposed view when both inputs pass the
existing symmetry check. If either matrix is materially asymmetric, compute
both products independently. The downstream `0.5*S*P*S` product and source
assembly remain unchanged.

The test must prove both branches: one product and an exact transpose for
symmetric inputs, two independent products for asymmetric inputs.

## Validation

- Full algebra unit suite, including the water projector and deflated-block
  regressions.
- g-xTB exchange tests for exact f64 product reuse.
- Six finite molecular energy/charge cases with exact baseline iteration counts
  for occupied-prefix mode.
- Water force/stress parity with exact iteration count.
- Periodic NaCl stress/lattice-gradient gate under occupied-prefix mode.
- Stripped native and WASM caffeine6 timing and five-run peak RSS, comparing
  full f64 against occupied-prefix f64. Caffeine6 must keep 16 SCF iterations.
- Formatting, diff, and clean-worktree checks before push.

## Publishing

Push `agent/gxtb-occupied-prefix-f64-reuse` to `origin`. Do not push or delete
the old mixed-precision branch as part of this operation.

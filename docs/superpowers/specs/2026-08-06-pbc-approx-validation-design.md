# Approximate PBC Translation Validation Design

## Objective

Decide whether the non-roundoff Reynolds-projected translation-sector branch
meets the accepted `1e-3` relative error cap for total energy, atomic
gradients, and virial/stress on difficult periodic g-xTB systems.

## Scope

Test the Oracle clean-baseline patch in an isolated worktree. Use explicit
2x2x2 supercells of the checked-in Fe3O4 magnetite and LaCl3 crystal fixtures,
plus the supplied TiO2 4x4x2 exact-translation control. Run only one and four
threads. Do not alter SCF parameters, electronic temperature, accuracy,
mixing, or convergence thresholds.

## Classification

Each candidate log must record the selected translation subgroup, overlap
commutator, maximum Fock commutator, and roundoff gate.

- `roundoff_exact`: both overlap and every constrained Fock commutator are at
  or below the gate.
- `reynolds_projected`: either commutator exceeds the gate.
- `ineligible`: no nontrivial supported translation subgroup is discovered.

Only `reynolds_projected` cases answer the current question. Exact and
ineligible results remain controls and are not relabeled.

## Acceptance

For every converged approximate case:

- relative absolute energy error must be below `1e-3`;
- relative Frobenius gradient error must be below `1e-3`;
- relative Frobenius virial error must be below `1e-3`;
- no candidate may silently fall back before its final canonical audit;
- the final canonical audit must converge independently.

Record absolute maxima and RMS differences alongside relative norms. Preserve
failed, divergent, and rejected runs as evidence.

## Merge consequence

Passing cases authorize a separately named opt-in Reynolds-projected PBC mode
with its measured eligibility contract. They do not authorize automatic use
on unrelated crystals. Failing or ineligible cases leave only the exact
translation branch mergeable.

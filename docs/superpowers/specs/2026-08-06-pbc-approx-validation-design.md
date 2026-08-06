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

## Expanded evidence and activation decision

The initial six-case result was expanded before changing the default:

- 17 converged approximate systems were compared at both one and four threads
  (34 derivative comparisons). All passed the `1e-3` contract.
- The worst relative errors were `6.232e-11` for energy, `8.720e-4` for atomic
  gradients, and `2.036e-4` for virial/stress.
- Two larger approximate controls were added. LuF3 4x4x2 gave
  `2.316e-4` gradient and `2.127e-4` virial error; XeF2 4x4x2 gave
  `8.097e-6` and `8.766e-6`.
- After adding the sourced canonical seed, three interleaved four-thread
  repeats on LuF3 4x4x2 measured a median gradient/stress wall time of
  13.955 s canonical versus 10.429 s Reynolds: a 25.27% end-to-end reduction.
  Median RSS fell from 521.7 MB to 457.2 MB, a 12.37% reduction.
- Small cells are overhead-dominated: their aggregate four-thread reduction was
  only 4.0%, and a minority regressed slightly. No AO-size cutoff is introduced
  because that would be a tuned policy rather than an algorithmic contract.
- Most difficult Fe3O4, LaCl3, Ce2O3, NaCoO2, and CeCl3 cells that exhausted
  250 Reynolds cycles also exhausted 250 canonical cycles. One genuine
  counterexample was found: `CeCl3_molecular_2x1x1` converged canonically in
  219 cycles but exhausted 250 Reynolds cycles when Reynolds started at cycle
  one.

The checked-in `tblite` initialization boundary provides the recovery:
`ref/tblite/src/tblite/scf/iterator.f90::next_density` delegates the first
density to `solver%get_density`, and
`ref/tblite/src/tblite/scf/diag.f90::get_density` performs the ordinary full
generalized eigensolve and density construction. Exactly one such canonical
seed recovers the counterexample in 217 cycles, with relative energy, gradient,
and virial errors of `5.031e-12`, `7.090e-4`, and `5.685e-5`.

The complete 64-case activation sweep then had 17 remaining nonconvergences;
all 17 also exhausted 250 canonical cycles, so the paired regression count was
zero. The 17-case derivative panel at one and four threads passed all 34
comparisons, with worst relative errors of `6.232e-11` for energy, `8.720e-4`
for gradient, and `2.036e-4` for virial/stress. RhO2 passed separately at both
thread counts.

Approximate Reynolds therefore activates automatically. Structurally or
runtime-ineligible cases dispatch canonically before SCF; this is not a fallback
from a selected trajectory. `TB_DISABLE_GXTB_PBC_TRANSLATION_BLOCKS=1` is the
explicit canonical opt-out. `TB_ENABLE_GXTB_PBC_TRANSLATION_BLOCKS=1` retains
an explicit quiet selection for controlled runs, while
`TB_DIAG_GXTB_PBC_TRANSLATION_BLOCKS=1` force-selects the solver and emits the
detailed evidence trace. A selected trajectory always begins with the full
canonical seed and finishes with the independent full canonical convergence
audit.

The production equation is pinned to rendered pp. 7 and 9 of
`ref/de-klerk-sotirov-2009-exploiting-group-symmetry.pdf` (SHA-256
`5b84b1c4c18a0b9baaefdfe5fc577f6bbc422051b3f1335a3761504d551f792e`).
Those pages give the finite-group Reynolds projection onto the commutant and
the normalized Boolean-group character matrix used for simultaneous block
diagonalization.

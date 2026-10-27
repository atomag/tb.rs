# Periodic g-xTB exchange repair, 2026-10-12

Owner: this repair session. Scope: CPU-f64, current parameter version, existing
finite-BvK roots. Preserve all pre-existing working-tree changes.

## Required gates

1. Build an independent complex Bloch MFX reference using the complete
   two-momentum density P(k,k'). A diagonal P(k) comparison is admissible only
   after testing primitive-translation invariance. The current broken LiC6
   reference fails that invariance and needs the full representation.
2. Check the scalar four-index exchange energy, Fock, spin normalization,
   particle-conserving derivatives and full second response at identical WS
   support. Test nonzero complex phases and symmetry-broken density.
3. Separate MFX, BO and remaining live local corrections along the recorded
   LiC6 opposite-spin direction, preserving density-dependent shell responses.
4. Correct only a falsified implementation contract. Independently compare
   finite WS support with an image-resolved reference; representation equality
   alone is insufficient evidence for bulk accuracy.
5. Run affected regressions and a bounded physical-state test. Record exact
   commands, source hashes, executed test counts, numerical errors, and any
   remaining phase/sampling/free-energy/DFT gates. No voltage admission until
   all reaction endpoints are independently qualified and size-converged.

## Invariants

No parameter fit, screening-sign change, charge clamp, exchange deletion,
threshold relaxation, forced primitive-symmetry density projection, silent
fallback, commit, or deployment. Diagnostic owner energies must close against
combined KFOCK; auxiliary MFX/OFX entries must never be counted twice.

## Sources

Uploaded gxtb-si.pdf, rendered pages 75-77, SI148/149/153. SI151/152 and SI153
have differing printed prefactors; the existing spin-summed contract is fixed
by S=I: F=-gamma*P/2, E=-sum gamma*|P|^2/4.
PySCF pbc.tools.k2gamma official source fixes the unitary cell transform.
Sundararaman/Arias PRB87 165122 defines a finite WS interaction and explicitly
excludes zero-temperature metals from exponential k-convergence claims.

## Status

The independent two-momentum MFX/BO audit passed on the actual 504-AO broken
LiC6 determinant and both opposite-spin perturbation stencils. No finite-WS
MFX/BO energy or Fock construction error was found. The live local scalar
response was separately closed; a full independent complex local-Fock proof
remains outside this result. MFX supplies approximately 96% of the combined
KFOCK negative curvature on the measured direction.

Three synthetic two-k controls and the independent image-resolved 1D
half-filled metallic-band limit pass. The latter separates WS support error
from density sampling and does not qualify three-dimensional LiC6 or graphite.

Production root-recovery changes now pass eight focused controls. A verified
negative-mode seed can enter full-functional Newton recovery directly, including
RHF-to-UHF expansion. Previously, the separate Newton entry point could only
read the retained incumbent after an unsuccessful SCF trial. Bounded work now
returns an explicitly unqualified checkpoint with its trust radius; resuming
it cannot overwrite a qualified root without the original selection/SCF/restart
gates. Ordinary SCF defaults and the physical Hamiltonian are unchanged.

A pre-existing line-search error was reproduced in the actual material trace:
a noise-sized energy drop bypassed the gradient guard and accepted a worsening
gradient. Its new regression failed before the fix (7 pass, 1 fail) and passes
after disjoint resolved-energy/roundoff branches and protected radius growth.
The original noise bound and final convergence thresholds are unchanged.

Seven bounded Newton stages used 865 Hessian products and 21 accepted moves,
separate from the initial negative-mode search. The lower UHF state reached
-4252.500281156820 Ha with 225/225 electrons and orbital gradient 2.598e-11.
Ordinary SCF and independent restart each took two cycles; restart energy
error was zero. The unchanged strict root certificate and lower-energy gate
selected it only after the final stage. Partial checkpoints never replaced the
original -4252.496745741642-Ha RHF state.

Independent post-stability at 96 and 128 Hessian products returned positive
Ritz/scalar curvatures. The 128-product residual was 2.733e-6, above the unchanged
1e-6 target, so status remains Inconclusive. An audit-only 192-product request
was rejected by the existing 128-product production cap before Hessian search;
its failed log is retained. The panel now validates 96/128 before preparation.
No global stability or voltage admission follows.

Final scoped tests pass 40/40: recovery 8, stability controls 7, exchange 15,
and doctests 10. Ordinary CPU compilation without gxtb-audit also passes.
Software repair and independent finite-WS representation checks are complete.
The 1D metallic reference is a controlled limit; the full three-dimensional
material interaction/sampling convergence is still open.

Earlier monolithic recovery attempts reached the fixed 240-second limit and
remain recorded as failures. A checkpoint-test ownership compile error was
fixed and its failed log retained. No timeout or convergence threshold was
raised. Logs, source manifests and the single-case run.py are under
`benchmarks/gxtb-periodic-exchange-repair-20261012/`.

Final report: `docs/gxtb-periodic-exchange-repair-2026-10-12.md`.
Machine-readable evidence: `benchmarks/gxtb-periodic-exchange-repair-20261012/evidence.json`.

The remaining physical gates are ordered as follows: resolve the new UHF
root's remaining stability residual without weakening its threshold; separate
3D sampling from WS-support error for all reaction endpoints; compare the same
structures and charge/spin responses to independent periodic DFT; then qualify
geometry, free energy and voltage. None of these is marked complete or scheduled
for background execution. No commit, deployment, or fitted parameter change.

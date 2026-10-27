# revgxtb r3: complete residual and variational auxiliary relaxation

Goal: restore the four missing contributions while preserving the legacy g-xTB
Hamiltonian, its defaults and existing evidence. Chemical acceptance precedes
performance acceptance. No molecular validation energy or density may enter
coefficient selection, orbital-space construction or stopping rules.

## Fixed acceptance protocol

The retained molecular target is WB97M-V/def2-TZVP, density fitting, XC grid 2,
NLC grid 1. The six retained reaction-energy tests each require <=0.005 eV error
and the target sign. Li/Li+ are solved by the same algorithm as molecules; no
supplied atomic target energy is substituted. Full-space orbital stationarity,
electron number, metric and independent energy/Fock checks are separate gates.
Additional previously untested geometries are evaluated by the same algorithm.
No numerical tolerance is weakened after a failed test.

## Energy definition

Use a metric-preserving valence embedding L, L^T S_parent L = S_native.
For an arbitrary parent density D, define the linear pullback p = C D C^T,
C = S_native^-1 L^T S_parent. The optional native residual audit evaluates the
actual existing native energy/Fock on this same p. The full residual is
E_target[D] - E_native[p], with derivative
F_target - C^T F_native C. Adding it back to E_native[p] gives E_target[D].
This cancels native ACP, Coulomb, exchange and dispersion consistently. No
textbook Mulliken surrogate is substituted for the native energy owner.

Auxiliary parent-space degrees of freedom are optimized variationally together
with the retained orbitals. Both longitudinal and transverse directions are
available. The adaptive basis may grow; a fixed global rank is not assumed to
provide transferable precision. Missing core/valence relaxation must be visible
in the full-space residual.

## First implementation and cost honesty

Implement an explicit reference-backed generator/solver, with complete nonlinear
semilocal XC, full Hartree and the prescribed range-separated exchange. Use an
adaptive Galerkin orbital space, nonlinear inner SCF and a separately refreshed
VV10 potential. Each accepted outer state uses the full nonlinear target energy
and Fock. Frozen VV10 inside inner solves is an optimization model only.

The exact complete residual currently requires target operators. Every such call,
initial native SCF, grid/integral preparation, isolated-core construction and
output cost is recorded. This path cannot be called a TB-cost Hamiltonian solely
because its active orbital space is small. A 10x g-xTB gate stays independent
from the chemical gate and is reported honestly if it fails.

## Validation sequence

First validate metric embedding and the target energy/Fock separation against
the original provider. Then test LiH before the Li-benzene contact structures.
Use full-space residuals to decide basis enrichment and convergence, never a
reference energy. Keep the original r1/r2 result files unchanged.

Validate the baseline pullback chain rule and residual subtraction on actual
native and parent operators. Include off-equilibrium density derivatives and
nonzero auxiliary couplings. Check old response tests and legacy bitwise parity.
Use isolated serial reversed-order timings with fixed thread limits, hashes,
SCF iterations, peak RSS and explicit cold/warm scopes. Record rejected trials.

No commit, production-default promotion, fitted voltage shift or periodic voltage
admission is authorized by this investigation.

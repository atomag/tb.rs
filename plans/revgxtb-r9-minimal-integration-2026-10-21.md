# revgxtb R9 — minimal R6/R7/R8 integration contract (2026-10-21)

Status: R9 screened RI and an R6-controlled cached DF J/K experimental
adapter implemented, with all **16 electronic states and 9 reaction-energy
checks passing** the unchanged R6 full fine target. **No accepted independent
R9 single-loop solver**. The latest full-geometry ABBA has water 0.732s R9
versus 0.665s R6 and Li–benzene 2p8 51.092s R9 versus 55.054s R6
(two pairs; variable R6 timing), with ~486 MB cached RI storage.
Historical uncached R9 (water 0.947s; Li–benzene 155.352s) is superseded
as the R9 performance candidate but retained as immutable evidence.
Strict G2 remains unpassed and the <=40ms G4 performance gate fails.
Implementation and immutable evidence: `plans/revgxtb-r9-stage1-2026-10-21.md` and
`benchmarks/revgxtb-r9-20261021/README.md`. The ordered acceptance gates below are unchanged.
Source of truth remains R3 WB97M-V/def2-TZVP density fitting, XC grid 2,
NLC grid 1. The research target is <=40 ms for a fresh geometry plus a
complete independent electronic solve (all online setup and acceptance work
included), target orbital gradient <=1e-6, spin electrons <=1e-8, and
reaction-energy error <=0.005 eV. The existing frozen R6 chemical acceptance
remains the baseline. The R9 screened RI first passes a R6-converged-state
same-density parity test, but regresses 6–13% in observed RI runtime against
its dense variant on that state. See `plans/revgxtb-r9-stage1-2026-10-21.md`.
Do not modify R3/R6/R7/R8 historical evidence.

## Exact inheritance, not wholesale source copying

1. **R6 control/physics**: use `forcing.py`'s inexact residual idea,
   `multilevel.py`'s anchored scalar/gradient consistency, reject-on-target-
   energy-increase policy and fine target definitions. Reuse the validated
   Nyström VV10 scalar and chain-rule derivatives in `vv10_tensor.py`.
   Keep `CompleteTarget` / R6 fine checks as independent reference and
   experimental fallback, not as an automatically repeated online Fock.
   Its measured fine calls alone consumed ~19 s on Li-benzene; using those
   in a purported <=40 ms method invalidates the performance claim.

2. **R7 electronic geometry**: retain full spin occupied subspaces exactly;
   construct energy-weighted responses from current **actual** F*C and
   overlap S*C, preserve unstable/low-gap modes or fail if the budget is
   insufficient, use a small transported previous-response memory. Adopt
   R7 `moving_support.py` and `occupied_action.py` algebra/invariants,
   not the parent-Fock based seed implementation or projected SCF scheduling.
   A frozen R7 80D moving-support validation attained full-state gradient
   ~9.97e-7 only by using expensive online target operators (~114 s);
   this is representation evidence, not production timing evidence.

3. **R8 operator/data plane**: use original segmented parent Gaussian
   basis, `parent_ri.py` contraction-before-Coulomb-metric solve, orbital
   actions and five-descriptor XC/VV10 adjoints, same-geometry data
   recycling `U_new=U_old*A+Z*B`, and (conditionally) independent
   spin frames from `parent_spin_frame.py` with a single coupled scalar.
   Use R8 `parent_metric.py` for small Gram normalization and
   `parent_optimizer.py` trust/Armijo steps only when measured end-to-end
   operator calls are lower. Preserve coordinate/metric/staleness checks.
   These implementations are correctness kernels, NOT low-work kernels yet.

## New R9 interface: one outer optimization loop only

- `State`: two occupied coefficient matrices C_sigma in the **full parent
  orbital span**, paired S*C_sigma, energy and bounded search history.
  Native+atomic seed is an initial condition, not an additive energy term.
- `Operator.eval(state,level,needed)`: coherent (E, F*C, counters,
  derivative-error estimate) for one explicitly declared physical scalar.
  `needed` can be current occupied columns, a bounded set of fresh
  response columns, or one residual-certification probe. The approximate
  full and LR exchange kernels have distinct auxiliary products/screens.
- `Response.choose(state,residual,work_model)`: select low-gap-safe,
  preconditioned rank-revealed *molecular* response directions. Measure
  shell / primitive support and grid neighborhoods before selection;
  choose directions maximizing predicted relaxed-energy decrease per
  estimated **new primitive + quadrature work**, not largest residual alone.
- `Frame.extend(U,Z)`: generate density-independent
  `(hZ, SZ, A^P Z, AO_grid Z)` only where the block is required; transport
  previously accepted linear actions for old directions. No full
  `A^P_(mu nu)` cube, no parent Fock and no general-contracted replacement
  basis. New-geometry invalidates all molecular caches.
- `Optimize.step`: perform only as many inexpensive variational microsteps
  as justified by forcing; accept only decrease of a *single* consistent
  scalar. No extra tightly converged intermediate SCFs. Keep Hartree,
  range-separated K, semilocal meta-GGA rho/grad/tau and VV10 attached
  to the same energy derivative.
- `Check`: online cheap bound if independently justified; offline full
  R3/R6 provider audits for research accuracy. An offline audit is never
  presented as online 40 ms certification.

One loop:

    seed -> direct current E,F*C -> (residual + bound + work budget)
      -> select useful Z -> extend cached actions only on Z
      -> 1..few accepted microsteps -> reassess
      -> certify / explicit nonaccepted failure

No R6 full-Fock macro SCF nested inside R7/R8 frame microsteps, no ten
unconditional frame rebuilds, and no expensive diagnostic after the final
iteration unless it is required for real online certification.

## Mathematical invariants and certificates

For a metric-orthonormal occupied state, P_sigma=C_sigma C_sigma^T in
orthonormal AO coordinates, define g_sigma=2(I-P_sigma)F_sigma C_sigma.
The full target and cheap model obey

    ||g_target|| <= ||g_model|| + epsilon_dE

only if epsilon_dE is an **actual upper bound on derivative discrepancy**.
Scalar same-density energy parity does not bound derivative discrepancy.
Independently bound/prune each Hartree, full/LR exchange, MGGA gradient/tau
and VV10 contribution. Use unscreened validation to falsify screening masks;
a semilocal AO-pair cutoff cannot be transferred to nonlocal K.
Curvature/near-instability needs explicit low-gap retention and safeguarded
steps; a positive gap in a selected block is not a global KS stability proof.

For a stable local stationary point with Hessian H >= gamma I, orbital
relaxation energy can be bounded by ||g||^2/(2 gamma); no such bound may
be claimed without gamma. Reaction error <= sum_s |nu_s| epsilon_s;
for a three-endpoint comparison with conservative equal bounds, each
state needs roughly <=1.67 meV to guarantee <=5 meV absent cancellation.

R6 anchor identity:

    M_k(P) = E_c(P) + [E_f(Pk)-E_c(Pk)]
                    + <F_f(Pk)-F_c(Pk), P-Pk>

is retained as a *verified scalar/gradient identity* when the anchor is
available. Evaluating full E_f,F_f online at every anchor is prohibitively
expensive; cannot relabel it as offline, drop the cost, or claim <=40 ms.
R7 quadratic JK density-difference tangent likewise requires real
fine-minus-compressed data and is not magically free. Use cheap same-space
anchors only when their entire generation cost is counted.

## Eliminate wrong paths from the active dependency graph

| Prior branch | R9 status | Why |
|---|---|---|
| R6 parent AO cache on Li-benzene | OFF | Frozen contact showed 0 hits / 26 misses; R6 history remains immutable |
| R6 online fine Fock every macrostep | REFERENCE/FALLBACK | Fine-call time alone exceeds 40 ms by orders of magnitude |
| R7 parent 236-AO RI projection/seed full Fock at geometry | OFF | Preparation 2–4 s in old trials |
| R7 `local_grid.py` scalar AO cutoff | OFF | 64-column blocks did not screen; overhead increased |
| R7 unvalidated coarse XC grid 0 | OFF | Same-density XC discrepancy ~485 meV in a contact trial |
| R8 atom-local 123→141→171 AO multiplet expansion | OFF | Fixed source has proven occupied-projector representability floor |
| R8 general-contracted auxiliary bank as online engine | OFF | Primitive-contraction work proxy rose from 767 to 2374 |
| R8 three complete SCFs and final rectangular diagnostic | OFF | 18.31 s and target gradient 0.635 |
| R8 10 fixed parent-frame refreshes | OFF | 40.96 s, target gradient 0.009245 |
| R8 naive full-parent action every microstep | REFERENCE | 119.70 s; correct algebra but too much full-domain work |
| R8 `covariant_action.py` Pulay candidate | TEST ONLY | Li-benzene did not converge within 80 iterations |
| R8 transferable XC cubature / radial rules | TEST ONLY | LiH strict response error required dense refinement |
| R8 `parent_ri.py` contraction-first + incremental frame maps | KEEP CONDITIONALLY | Algebra correct; still computes full shell-pair domain on each fresh frame |
| R8 spin-separated variational frame | KEEP CONDITIONALLY | Reduced matrix cost, not yet an accuracy-matched faster solver |

Do not physically delete any frozen R6/R7/R8 files, failed result or
sha256 provenance. Quarantine experiments by **not importing them** in the
new thin R9 runner. The R9 runtime should depend only on explicitly
allowlisted algebra and validated physical kernels.

## Work-unit evidence required before any R9 construction

Previous R8 independent-spin 48D contact: 10 frames, total 40.95984 s,
including ~18.21915 s frame preparation (new RI/geometry/right action)
and ~19.04893 s frame microsteps, plus other preparation and work.
Raw three-center output 412,912,962 entries and parent AO grid row visits
3,489,888. This is not an accuracy-matched speedup over R6; full-target
gradient 0.009245 fails <=1e-6.

An eligible next kernel must remove **upstream** Gaussian integral
generation and real-space node evaluation, not simply downstream
materialization. For each candidate record

    W_total = W_native + W_geometry_prep
              + sum W_new_shell_products
              + sum W_grid_nodes
              + sum W_small_variational
              + W_online_check

and log observed wall, primitive shell-pairs, auxiliary metric RHS,
AO×response bytes, derivative discrepancy, accepted/rejected steps.
Any direction that has nearly global shell/grid support must either
pass a measured payback test or be rejected. Rank reduction alone is
not evidence of actual cost reduction.

## Ordered falsification gates, minimum tests only

G0. Immutable R6 R3 target and all 16 electronic/9 reaction checks are
    available as read-only acceptance reference. No production changes.
G1. One LiH nonzero-probe test: scalar/occupied-gradient equality and
    directional finite-difference, metric orthogonality and same-geometry
    invalidation; use existing R8 parity suites without rerunning full panels.
G2. One Li-benzene **fresh** primitive work A/B: prove screened/precontracted
    shell pairs and node visits fall in actual counts and wall time; no more
    total work from setup, residual checks, or repeated frames.
G3. Li-benzene full target stationary gradient <=1e-6, electron error <=1e-8,
    stable spin/occupation, actual full-target energy; only then expand to
    endpoints and held-out R6 reaction panel with <=5 meV signed errors.
G4. Only accuracy-matched, serial reversed A/B with full new-geometry
    preparation, final online certification and <=40 ms qualifies.
    Any incomplete derivative bound or missing chemistry remains FAIL.
G5. Rust product integration only after G2/G3 are proven; no PySCF Python
    prototype is represented as production performance.

Reference paths:
- `benchmarks/revgxtb-r6-20261015/forcing.py`,
  `multilevel.py`, `vv10_tensor.py`, `summary-release.json`.
- `benchmarks/revgxtb-r7-20261020/moving_support.py`,
  `occupied_action.py`, `operators.py`, `validate_moving.py`.
- `benchmarks/revgxtb-r8-20261020/parent_ri.py`,
  `parent_metric.py`, `parent_grid.py`, `parent_spin_frame.py`,
  `parent-response-acceptance-v1.json`.

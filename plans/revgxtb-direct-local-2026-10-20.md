# Direct-local assembly and transferable quadrature experiment

## Invariants

The numerical target remains R3 WB97M-V/def2-TZVP with its declared density-fitting
basis, XC grid 2 and NLC grid 1. Keep the full-target orbital-gradient gate 1e-6,
electron error 1e-8 and reaction error 0.005 eV. The cost target is 0.150 s for a
new geometry plus complete independent SCF. A warm kernel, atom-only calculation,
or saved molecular model cannot pass the contact gate. Preserve R3/R6/R7 evidence
and production. No commits or changes to production defaults.

## New construction

1. Build immutable element-only libraries from isolated spherical atoms. Store
   complete nested radial orbital and Coulomb-metric auxiliary transformations,
   keeping every magnetic component of a retained angular shell. No molecular
   geometry, molecular reference density, Fock, or reaction energy enters tables.
   Record atomic preprocessing separately and charge table loading online.
2. Construct a molecular contracted Gaussian basis directly from those tables.
   Compute small-basis overlap, one-electron integrals, and selected full/LR
   three-center integrals directly. Never create a complete molecular parent
   RI tensor or a parent-space seed Fock in this solver. Orthogonalization is
   confined to the directly assembled small space.
3. Build element-wise reusable radial quadrature rules. A frozen rule supplies
   both scalar energy and derivatives. Apply actual molecular partition weights
   online. A local embedded hierarchy checks energy, Fock and selected response
   actions; it can refine explicitly. Moment matching or nested differences
   alone are diagnostics, not a uniform full-target C2 certificate.
4. Use augmented-space variational SCF first, then enrich local orbital/auxiliary
   support when independent state diagnostics demand it. A fixed atomic support
   has no automatic full-space stationarity guarantee. No silent substitution of
   an atomic or frozen-core error correction.

## Minimum falsification

Check on LiH that direct contracted integrals equal independently projected
parent integrals in the same declared subspaces. Check scalar directional
first/second derivatives and quadrature masks on one small case. Then execute
one fresh Li-benzene contact with all preparation counted, and only afterward
perform a separate full-target state audit. Broaden only for a specific failure
or the three endpoints needed for the binding gate. Do not use target errors to
fit energies; preserve every rejected attempt.

## Mathematical ledger

If L is the orbital contraction and Q the auxiliary contraction, direct
three-center integrals are (ab|p)=sum_mu,nu,A L_mu,a L_nu,b Q_A,p (mu nu|A).
The metric is Q^T G Q; whitening this matrix is equivalent to an orthogonal
Coulomb-space projection of the original RI operator. Therefore the Hartree
remainder is nonnegative and measured by the squared residual in that metric.
Exchange, local-XC derivatives and orbital response require separate controls.
Elementwise rules are transferable constructions, not evidence of transferable
precision until independent geometries and spin/charge states pass.

## Official interfaces consulted 2026-10-20

PySCF gto.Mole.bas_ctr_coeff, general Gaussian contractions, AtomSphAverageRHF,
df.addons.make_auxbasis, df.incore.aux_e2/cholesky_eri, and NumInt.eval_xc_eff.

## Decision: measured work first (2026-10-20)

The automatic three-stage R8 response loop is rejected as a default algorithm.
The source-consistent 3-stage `incremental-ks-contact-v2` case took 18.313074 s,
including 13.344314 s in three complete SCFs, 3.755881 s in three omitted-shell
response evaluations, and 1.203978 s in preparation. Its full-target orbital
gradient was 0.635199, so this extra work did not purchase an accepted state.

The new default for `adaptive_response.py` is one directly assembled SCF
(`--steps 1`); its final rectangular omitted-space response action is omitted
unless `--check-external` is explicitly requested. Additional stages remain
reproducible only when requested with `--steps N`. Unchecked exterior
stationarity is recorded explicitly as `external_stationarity_checked=false`
and `model_external_stationarity_passed=false`. In particular, skipping a
diagnostic is never an accuracy certificate.

The single new-geometry Li-benzene `direct-once-v1` measurement, using the
same KS atomic bank, initial local contraction, XC grid, NLC grid, and VV10
rank as the old 3-stage case, took 3.957382 s, with 123 AO, 449 RI
functions, 0.642693 s preparation, and no exterior-response call. The result
has not passed the full-target state gate or 0.150 s budget; 26.38x further
acceleration is required. These are one-sample timings, not a performance
distribution.

`local_response.grid_external_actions` now evaluates omitted AO
value/gradients once per grid block and reuses them across both spins,
rather than evaluating the same external AO twice. LiH independent
parent-provider verification remained at 8.69e-15 Ha maximum per-spin
occupied action error and 1.08e-14 exterior-norm discrepancy. This is an
actual reduction in AO evaluations, without changing grids or RI.

A prototype direct-covariant `F*C` SCF matches LiH energy and occupied
action to 1e-14 Ha, but failed to converge on Li-benzene within 80 cycles
(residual 5.2339e-5). It is kept solely as an explicit experiment and is
not selected by any default solver. Do not increase its iteration budget or
claim a speedup without demonstrated new-geometry full-SCF improvement.

For every future candidate, record
`W_total=W_direct_assembly+W_inner+W_response+W_certification` with
fresh-geometry wall time, actual integral primitive work and Gaussian shell
counts, energy/Fock and full-target exterior residual. Reject any mode that
reduces declared AO or auxiliary rank but increases measured end-to-end work.
Do not spend extra full SCFs to tighten intermediate states, or construct
rectangular tensors after the final stage unless required for an explicit
verification. It remains necessary to improve the electronic state and reduce
the actual per-iteration XC/RI cost before the 0.150 s target can pass.

Evidence:
- `benchmarks/revgxtb-r8-20261020/response-runs/direct-once-v1/Li_benzene_2p8/result.json`
- `benchmarks/revgxtb-r8-20261020/response-runs/incremental-ks-contact-v2/Li_benzene_2p8/result.json`
- `benchmarks/revgxtb-r8-20261020/validation/fused-spin-v1/result.json`
- `benchmarks/revgxtb-r8-20261020/primitive-work-ledger-v1.json`

## Revised 40 ms fresh-geometry gate (2026-10-21)

The user has tightened the end-to-end contact target from 150 ms to **40 ms**.
The best currently tested direct-once Li-benzene run remains 3.957381584 s,
so a further 98.93x is required. Its observed preparation was 0.642692541 s,
including 0.360608416 s full/LR direct RI factors, 0.117672959 s AO grid
features, 0.072570625 s native bridge, and 0.046919792 s VV10 setup. The
inner SCF took 3.311606834 s. The 40 ms criterion includes all of them.

An independent, **post-solve** full R3 target audit of the archived
`direct-once-v1` density produced full orbital gradient 1.3153894002,
external gradient 1.3153885978, same-density operator energy error
-2.749581736 meV, and full-target state energy error +3613.813938 meV
(relative to the frozen R6/R3 converged state). Electron error was
-1.42108547e-14. It fails the 1e-6 stationarity gate by a very large margin.
This validates the model's representability failure; low same-density energy
error is not evidence of a converged physical electron state. The validation
was excluded from the online timing and read no molecular target state during
solving. The new source-hashed record is
`benchmarks/revgxtb-r8-20261020/state-audit-direct-once-v1.json`.

Next changes must reduce actual repeated **XC and VV10 dense occupied action**
and direct Gaussian primitive integral work while building correct response
directions at a bounded cost. Mere AO/rank reduction is not accepted. The
R7 moving 80D state experiment proves existence only with online full target
operators (114.36 s); it is not yet a cheap independent method. Preserve
separate numerical, physical, reaction, and 40 ms runtime gates.

## Fixed-space electronic relaxation failure, verified 2026-10-21

A read-only, validation-only projection of the frozen R3/R6 converged
Li-benzene occupied orbitals onto the independently assembled direct
R8 spaces gives irreducible **occupied-projector Frobenius distances**:

| AO support | alpha distance floor | beta distance floor | R8 model external gradient |
|---|---:|---:|---:|
| 123 | 0.2215737393 | 0.2208096592 | 1.314271522 |
| 141 | 0.1397027502 | 0.1385265822 | 0.952611467 |
| 171 | 0.1037408965 | 0.1024301718 | 0.635011146 |

These distances have no assumed energy/Hessian conversion. For an
S-orthonormalized allowed support U and occupied reference C*, the fixed
support minimum is exactly
`min ||CC^T-C*C*^T||_F^2=2(n-Tr(C*^T U U^T C*))`;
minimization is over orthonormal C constrained to range(U). Thus
tightening an internal SCF threshold **cannot** recover the target
occupied state in the fixed 123D basis.

The full target post-solve audit of the saved 123D state found 1.3153894
total orbital gradient, 1.3153886 exterior gradient, 3.613814 eV target
state-energy error, and only -2.74958 meV *same-density* operator energy
error. Electron count passes. This is a basis/response representability
failure, not evidence for a new charge/spin branch or an SCF iteration
tolerance error. The R8 model and true exterior gradient norms are
similar on the initial state, but similarity of scalar norms alone is
not a certified vector difference bound.

The largest frozen omitted-channel model residual weights were the six
C atoms' next radial p multiplets (18 AO), then six C d multiplets
(30 AO), then six H additional radial s functions. Whole atomic
multiplet additions consume cost even when only a smaller symmetry-
adapted molecular combination is needed. The rank-80 *moving*
R7 experiment recovered target stationarity using online full-fine
operators; it establishes representability of a moving small space, not
affordability.

**Repair gate:** Keep the occupied spin spaces exactly; use only
on-demand, metric-orthogonal omitted `F*C_occ` actions to propose
response directions, rank-reveal the joint two-spin response in the
overlap-complement metric, and retain a small conjugate-memory bank.
Use an explicit positive-curvature/regularized trust-region step on
the same scalar and defer tight SCF to final accepted support.
Do not preconstruct complete omitted*retained*auxiliary tensors or
repeat entire SCFs at each support enrichment. Future approximate
exterior residuals need an explicit **derivative** error bound
`||R_target|| <= ||R_model|| + epsilon_derivative`; energy parity
in meV is not sufficient. Every new candidate must demonstrate
actual reduction in full new-geometry work and meet the original
full-target stationarity and reaction energy gates before promotion.

## 2026-10-21 R8 repair results: implemented but rejected as completed physical method

Implemented the shell-streamed direct omitted `F*C_occ` and exact full-/LR-RI
adjoint; the independent LiH parent comparison is ~9e-15 Ha. Kept full
rectangular tensors only when a later incremental step explicitly reuses them.
Implemented a Grassmann safeguarded orbital L-BFGS, isometric transported
history, and rank-revealed shared-spin moving molecular Galerkin scalar;
LiH full-Fock parity and derivative checks pass.

Crucially, the *only* molecular-rank-80 Li-benzene contact attempt
(`moving-molecular80-contact-v1`) did not reduce work or fix the state:
18.480447 s fresh end-to-end; source Gaussian spaces 123 to 141 AO;
Galerkin projection preparation 0.543137 + 0.601230 s; final projected
optimizer 12.352329 s; full target gradient 0.9562136; full-target state
energy error +1556.0071 meV; same-density operator error +0.1230 meV.
The final rank-80 state did not converge on the complete direct-model
space; the run is explicitly labeled `research_partial_final`.

The 141D source still has a reference occupied-projector distance floor
of alpha 0.13970, beta 0.13853, independently measured in validation.
The molecular rank-80 subspace **cannot** overcome the truncated source
basis. Therefore the opt-in projected-response hypothesis fails both
physical and cost gates and **must not be used by default**.

Preserve the correct streamed response kernel and safeguarded mathematical
optimizer, but do not spend further cycles on 123/141/171D fixed Gaussian
spaces as a means of reaching target electronic stationarity. Future
work requires a directly assembled moving parent-derived response basis
and a reduction in *actual* AO primitive-product and real-space XC work,
not only declared AO/rank or intermediate SCF work.

Durable evidence and reproduction:
`benchmarks/revgxtb-r8-20261020/README.md`,
`validation/repair-whitened-final-v3/result.json`,
`validation/streamed-occupied-v1/result.json`,
`response-runs/moving-molecular80-contact-v1/Li_benzene_2p8/result.json`.
Full/LR auxiliary metric whiteners now reuse geometry- and kernel-owned
factors across omitted-space response checks; LiH demonstrates two cache
hits with unchanged orbital action. The contact's immutable measured
18.480447 s refers to the earlier source hash, not a post-cache rerun.
No 40ms, full-state or reaction-panel acceptance is claimed.

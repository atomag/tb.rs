# R8 parent-action structural repair, 2026-10-21

## Acceptance boundary

Keep original R3 WB97M-V/def2-TZVP DF numerical target, explicit XC/NLC grid and
VV10 approximation provenance, 1e-6 full-target stationarity, 5 meV reaction
error, and 40 ms fresh-geometry end-to-end gate. No molecular reference state
enters initialization, response directions or approximation selection. Preserve
all old experiments and production. No full parent Fock/RI/grid feature arrays
are allowed on the new solver path; one-electron overlap/core actions must also
use bounded shell blocks. Auxiliary metric matrices and occupied-column arrays
are allowed and counted. A successful numerical identity or partial-state
improvement does not pass the chemistry or runtime gates.

## Exact algebra and source of actual work reduction

For raw three-center integrals A_(mu,nu),P and occupied coefficients C,
form U_(mu,i),P = sum_nu A_(mu,nu),P C_(nu,i), then
T_(i,j),P = sum_mu C_(mu,i) U_(mu,j),P and q_P = sum_spin,i T_(i,i),P.
Solve the auxiliary metric only for q and T, rather than all AO pairs:
t=G^-1 q, V_(i,j)=G^-1 T_(i,j).
J*C = U*t, K*C_i = sum_j,P U_(mu,j),P V_(j,i),P.
E_J=q*t/2; E_x=-sum(T*V)/2 for each prescribed full/LR exchange kernel.
Symmetric shell-block integration updates both occupied-row contractions once.
No density fitting kernel, exchange fraction or singular-value tolerance changes.
The derivative is the exact occupied action of the same scalar.

For semilocal XC stream bounded AO value/gradient blocks, create rho/grad/tau
from occupied values, evaluate XC, and apply the adjoint straight to C. For
VV10 retain density descriptors, never all parent AO features. Exact/low-rank
VV10 must be separate declared modes. Every forward/backward pass is counted.

## Electronic coordinates

Use coefficients in the complete original segmented def2-TZVP basis. Keep
C^T S C=I using projected, preconditioned search directions and small Gram
retractions. Generate all parent response directions from the current exact
model F*C and S*C, without a prior atomic virtual cutoff. Reuse previous
search directions only after coordinate and metric consistency checks. Initial
core/native columns may be built atomwise with a fresh native calculation;
reference molecular densities/orbitals/energies are forbidden online.

## Work-first execution

Implement provider and invariants first, then one LiH independent same-state
energy/F*C and directional derivative test. Compare with ordinary DF provider
only in validation. One Li-benzene attempt must record preparation, every
operator call, line-search rejects, primitive shell-pair counts, metric RHS
counts, peak buffers, full-target post-solve audit and complete wall time.
Reject algorithms that merely move work into projection/setup or perform many
fully converged inner SCFs. Do not claim 40 ms or full-state success unless
actually measured. Performance comparisons require the same physics and state.

Official references consulted: pyscf.df.incore aux_e2/cholesky_eri;
pyscf.dft.numint eval_ao/eval_xc_eff/_vv10nlc; scipy.linalg.cho_solve.

## Implemented and measured

Implemented original segmented def2-TZVP occupied columns without the previous
123/141/171-AO source restriction. New files parent_ri.py, parent_metric.py,
parent_grid.py and parent_actions.py construct only requested occupied actions;
parent_optimizer.py provides metric-aware safeguarded orbital optimization.
The contraction-first RI algebra passed independent PySCF scalar/F*C and
finite-difference checks at ~1e-15 / ~1e-10 Ha. LiH exact-target stationarity
passed with a full reference gradient of 1.77e-8, in a historical 1.681 s run.

parent_frame.py recycles raw RI, h and grid right actions exactly under
U_new=U_old*A+Z*B. Only Z is generated. Fixed-frame microsteps produce zero
new raw three-center integrals, independently checked in LiH. Near-dependent
recycling now uses thin SVD followed by metric orthogonalization, preserving
the original reconstruction gate. parent_spin_frame.py gives independent
spin response spaces while keeping a single coupled Hartree/MGGA/VV10 scalar.
Both spins share raw integral and AO passes. No parent Fock/RI-pair/global
AO-grid array is generated online; parent-by-response and grid-by-response
arrays, atomic blocks and auxiliary metrics remain stored and fully charged.

One direct full-parent contact attempt took 119.702106 s, with final target
state energy error 2.444116 meV and gradient 0.045550. Contracted-action reuse
with an 80-column shared frame took 50.313155 s, state error 0.070968 meV,
gradient 0.007386. Separate 48-column spin frames took 40.959840 s, state
error 0.099405 meV, gradient 0.009245. The latter is **seconds, not ms**.
It reduced raw three-center output element counts (including repeated work)
from 1,726,726,932 to 412,912,962 and parent AO-grid rows from 9,818,088 to
3,489,888. The observed wall-time improvement is 2.92x within these exploratory
full-parent algorithms. Both contact runs fail stationarity; this is not a
matched-accuracy speed comparison against R6 or against the old truncated R8.

The larger 96-column/secant candidate took 57.197219 s with gradient 0.004981
and was not adopted as the faster route. Raw Gaussian parent shell-pair work
still remains at each response refresh. No primitive-domain screening or
certified XC quadrature hyper-reduction has yet reached TB costs. In the
40.960 s case, response construction/recycling took 18.219 s and small-frame
updates plus parent residual recovery took 19.049 s. This is the remaining
structural cost, not free preparation.

## Acceptance status and durable evidence

- Algebra/independent provider/derivative checks: passed.
- LiH exact-target stationarity: passed; 40 ms: failed.
- Li-benzene exact-target stationarity: failed (target <=1e-6).
- Full reaction panel: untested for this route.
- 40 ms fresh-geometry end-to-end gate: failed.
- Overall method acceptance: false; no production/default promotion or commit.

Results and complete source/dependency hashes:
benchmarks/revgxtb-r8-20261020/parent-response-acceptance-v1.json.
Algorithm and mathematical details:
benchmarks/revgxtb-r8-20261020/PARENT_RESPONSE.md.
Final current-source numerical tests:
validation/parent-operator-final-v2/result.json and
validation/parent-spin-frame-final-v2/result.json, under the R8 directory.
Final counters and small-molecule slab guard were independently retested;
existing contact times remain attributed to their recorded earlier hashes.

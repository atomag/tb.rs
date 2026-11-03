# Resident g-xTB GPU: executable tracklist — 2026-09-07

## Scope correction: Gamma-only g-xTB

Current repair evidence is maintained in `gxtb-gamma-only-pbc-repair.md`.
The October 29 CPU implementation requires explicit fixed Gamma exchange radii.
Energy-to-gradient upgrades, restart, and geometry changes retain those radii.
Bulk preparation without radii returns an error. The scoped CsCl checks pass:
432-to-686-atom shear changes by 1.67%, and 686-to-1024-atom bulk curvature
changes by 0.133%. Both meet the fixed 2% limit. The earlier 432-to-686 bulk
comparison fails at 2.70% and remains recorded.
Radius convergence, the 432-atom equilibrium checks, and halved-step checks pass.
DQ/QQ traversal removes noncontributing images while preserving both work limits.
Thirteen focused Rust tests and nineteen runner tests pass. Large-cell validation
uses the explicit full-spectrum CPU solver. The indexed solver's slow fallback,
full phonon/electronic stability, experimental accuracy, and GPU release gates
remain open. No periodic deployment has occurred.

The later integration stage exposes fixed radii in the Python and browser CPU
interfaces. It also fixes a bare-WASM clock panic in the translation solver.
Four Rust interface tests, 22 Python tests, seven optimized-WASM tests, and
65 settings/script/handoff tests pass. The Chromium Script/worker path passes
CsCl continuity, cubic stress, and two full-cell steps. These small-cell checks
do not extend the bulk-accuracy scope above. Published releases remain unchanged.

### Earlier nearest-image checkpoint

Periodic BO zero dispatch is integrated and focused regressions pass. The
default nearest-image MFX still fails full-SCF displacement and shear continuity.
The test-only lattice candidate passes numerical consistency but is rejected
because of excessive compression drive and negative CsCl shear curvature.
No accepted MFX replacement or periodic deployment exists at this checkpoint.

The user explicitly requires Gamma-only periodic g-xTB (k=0). K-point support
is out of scope. The sampled/Bloch implementation described below was an
incorrect expansion of the task and is not a prerequisite for the Gamma repair.
Its sampled CsCl lattice estimate is not Gamma-only acceptance evidence.
Module, method, calculation and ASE comments now state this contract; existing
local sampled entry points are marked experimental, not removed or disabled by
this documentation change. The default Gamma dispatch still uses nearest-image
WS exchange and retains the known image-boundary cusp. A focused rerun is
recorded in `target/gamma-only-status.log`. GPU bulk execution in this local
checkout remains guarded. No deployment or Gamma-only smoothness claim.
Focused rerun: 2 passed, 1 failed. Exchange primitive derivatives match FD to
1.1052e-12 and the finite-limit check is exact; MgO Gamma SCF inversion symmetry
passes. The explicit CsCl image-boundary gate fails: gradient jump tends to
1.2525433e-4 Ha/Bohr as displacement shrinks to 1e-6 Bohr. This fixed-density
test proves the default functional still has a cusp, not a full SCF error estimate.

## Translation-resolved periodic functional foundation — 2026-10-28

### Latest native implementation checkpoint (supersedes intermediate OPEN response notes below)

Continuation fixes and broader acceptance (2026-10-28):

- Latest full gate with resident Bloch exchange and both adjoints: **1267 CPU
  passed, 0 failed, 31 ignored; 245 serial/GPU passed, 8 failed, 17 ignored**.
  Cached build 0.075 s, serial 18.751 s, CPU 13.063 s.
  `target/periodic-fast-bloch-components.json`. Eight failures remain at guarded
  periodic preparation/SCF admission; no complete sampled GPU calculation yet.

- Added the first resident complex Bloch MFX kernel: primitive-sized complex
  matrix products, separable inverse/forward transforms and all four SI148b/153
  terms. Device buffers hold all intermediates; no supercell matrix or SCF
  readback. Gamma/3-point/3D comparisons against CPU Fock/energy pass at 2e-7
  (`target/periodic-gpu-bloch-exchange.log`, including shader registry).
  Changed-density execution passes (`target/periodic-gpu-bloch-reuse.log`), and
  WASM compilation passes (`target/periodic-wasm-bloch-check.log`). Converted
  the sequence into a reusable graph with retained buffers/bind groups/pipelines;
  same-graph density replacement validation passes
  (`target/periodic-gpu-bloch-resident.log`). No performance acceptance claimed.
  Added separately encoded analytic overlap-adjoint passes using the same
  convolution/products, with fresh-density products and no dependence on an
  earlier accepted Fock. CPU comparison and quadratic density-scaling checks
  pass (`target/periodic-gpu-bloch-overlap.log`).
  Added real-image interaction-coefficient adjoints from the same P/SP/PS/SPS
  products. CPU comparison and changed-density scaling pass
  (`target/periodic-gpu-bloch-kernel.log`, 2 passed including registry).
  WASM compilation passes (`target/periodic-wasm-kernel-check.log`).
  This is the exchange component only, not a complete GPU sampled SCF.

- Latest full gate after ACP response composition: **1267 CPU passed, zero
  failed, 31 ignored; 244 serial/GPU passed, 8 failed, 17 ignored**. Cached
  build 0.075 s, serial 18.576 s, CPU 13.082 s. All eight failures remain at
  disabled periodic GPU preparation/SCF admission. Separate rebuilt test library
  takes 32.15 s, still over the 30 s build gate.
  `target/periodic-fast-response-complete.json`, `periodic-response-final-build.log`.

- Final gate for this continuation after ACP integration: **1267 CPU passed,
  zero failed, 31 ignored; 243 serial/GPU passed, 8 failed, 17 ignored**.
  Cached build 0.085 s, serial 14.852 s, CPU 12.921 s.
  `target/periodic-fast-acp-complete.json`; remaining failures still stop at
  physical periodic GPU admission guards. Changes remain local and undeployed.

- WebGPU-enabled `wasm32-unknown-unknown` library check passes
  (`target/periodic-wasm-check.log`); no browser execution claim.
- GPU periodic ACP now sums translated Gaussian AO/projector overlaps before
  BWB^T. The finite wrapper supplies only the zero image. An isolated skew-cell
  test with frozen descriptors passes against the f64 periodic projector and
  verifies a nonzero image effect; existing molecular GPU ACP checks and shader
  registry pass (`target/periodic-gpu-acp-images.log`). Integrated periodic H0
  now includes this ACP matrix; full EHT/H1/ACP comparison passes alongside
  molecular ACP, periodic ACP and registry checks (4 passed,
  `target/periodic-gpu-acp-integrated.log`). WASM compilation after this shared
  kernel change passes (`target/periodic-wasm-acp-check.log`). The finite input
  lowering is reused through an extracted ACP-only helper; bulk state is not
  relabeled as molecular. The periodic Gamma ACP response is completed below;
  coupled Bloch GPU exchange/SCF remains OPEN and GPU admission remains disabled.
- Periodic ACP response implementation now retains the device projector B and
  weights, projects the live density on device, and contracts device Gaussian
  derivative tiles in batches of 32. Coordinate, strain, CN and normal-basis
  adjoints are included. Independent CPU analytic and coordinate-energy FD
  checks pass along with shader validation (`target/periodic-gpu-acp-response.log`).
  It is connected before CN/descriptor chain rules; assembled-graph validation
  now passes with maximum error 7.80672e-7 for nonzero moments and 3.40736e-7
  without moments, against the unchanged 1e-5 gate
  (`target/periodic-gpu-acp-response-integrated.log`: 2 passed). The earlier
  ~1.00052e-5 miss localized to composed DQ/QQ using symmetric strain while
  its CPU owner supplies full deformation. Matching the intermediate convention
  resolved the discrepancy; no tolerance was relaxed. WASM compilation passes
  after response integration (`target/periodic-wasm-response-check.log`).

- Latest full gate after AES operator completion: **1267 CPU passed, zero failed,
  31 ignored; 241 serial/GPU passed, 8 failed, 17 ignored**. Cached build 0.074 s,
  serial 14.929 s, CPU 12.973 s. Remaining failures are the still-disabled physical
  periodic GPU preparation/SCF path. `target/periodic-fast-aes-complete.json`.
  No admission guard was removed to obtain these results. No deployment.

- After the repairs below, the full maintained runtime selection has 1267 CPU
  passes/0 failures/31 ignored and 239 serial/GPU passes/10 failures/17 ignored.
  Cached build 0.074 s; serial 14.829 s; CPU 14.280 s. All ten remaining failures
  stop at explicit unsupported periodic-operator guards; no numerical failures
  remain in this run. `target/periodic-fast-runtime-repaired.json`.
  This is still a failed full gate and does not resolve the 32.86 s rebuild.
  Coordinate-owner audit passes (`target/periodic-coordinate-owners.log`).
- GPU AES Fock extension accepted on focused cases: packed per-pair operator expanded from
  18 to 72 scalars to include DQ18/QQ36, with device real-space generation and
  device potential contraction. CPU oracle packs the independent physical
  higher-rank tensors; orthogonal/skew and rutile matrix/potential checks pass.
  Max matrix errors: 3.16650e-8 (orthogonal), 2.37487e-8 (skew), 1.67638e-8
  (rutile). `target/periodic-gpu-aes-fock.log`: 3 passed including registry.
  The explicit guard on the obsolete 18-scalar test oracle is removed only
  after its full 72-scalar replacement passes these checks. Broad
  periodic GPU admission stays disabled until ACP/exchange and SCF are complete.

- Full WebGPU-enabled runtime diagnostic now completed: cached build 0.076 s,
  serial tests 10.334 s (230 pass/18 fail/17 ignored), CPU tests 13.102 s
  (1266 pass/1 fail/31 ignored). The separate rebuild took 32.86 s, almost
  entirely the tb test-library unit (32.81 s), exceeding the 30 s build gate.
  Receipts: `target/periodic-fast-runtime.json`, `periodic-webgpu-build-diagnostic.log`.
  Many periodic GPU tests fail at explicit unsupported-operator guards; guards
  remain intact. Actual AES mismatches localize to missing physical DQ/QQ terms.
- Repaired missing shared-D4 shader binding 6 in both response callers and the
  direct test harness. Dense revD4 does not read the compact-table slot; a valid
  read-only factor buffer is bound. Four independent pair/ATM/cutoff derivative
  checks pass. The broader classical wiring test now reaches its numerical AES
  mismatch instead of failing bind-group validation.
- A second stale Fe3O4 test now verifies rejected H0 image-list mismatch and
  physical ACP assembly. It exposed a real `CentralOnly` audit bug: that enum
  called the now-periodic default Hamiltonian. It now explicitly contracts the
  central overlap. No production default changed. Registry assertions include
  the six occupied-stationarity entries introduced by 6a255d7f.
  Receipt: `target/periodic-repair-validation.log` (8 passed).
- Added a GPU DQ/QQ analytic response kernel from SI116/117 and the existing
  CPU pair scalar, with coordinate/strain/CN and cutoff-window derivatives.
  Independent energy/coordinate-FD/strain/CN validation passes on a skew cell
  with nonzero multipoles and active radial window. Connected to the direct
  physical response graph with the CPU model's declared independent image
  support (80/10 Bohr default); host uploads geometry/tables only, device owns
  the analytic contraction. `target/periodic-gpu-higher.log`.
  The complete classical graph now passes its independent CPU comparison:
  max error 3.40736e-7 without moments and 9.89889e-6 with moments, unchanged
  1e-5 tolerance (`target/periodic-gpu-higher-wiring.log`). The latter is near
  the threshold, so this does not establish broad f32 accuracy.
  Lower-rank kernel audits now explicitly compare SD/DD/SQ; the composed graph
  compares all physical ranks. The EHT/H1 coordinate audit excludes ACP from
  its scalar, consistent with the audited derivative's actual ownership.
  Five focused response/registry checks pass; the coordinate audit's physical
  AES population derivative agrees with FD to 1.28331e-13 Ha/Bohr after including
  the higher-rank geometry/CN owner. Its exchange audit also omitted the explicit
  kernel derivative; the historical split API retains a zero bulk get_kgrad
  stub, so the current physical runtime derivative is used for that check.
  Final coordinate-owner validation is in progress.

- Resolved the Fe3O4 preparation comparison: the physical prepared ACP was being
  compared to `ZeroPeriodicContribution`. The fallback now explicitly uses the
  physical `SumOverlapThenContract`; the independent released-zero-stub audit
  still passes. No production formula or tolerance changed for this repair.
- Added cell-folding invariance for H2 and displaced CsCl, with both 2- and
  3-point primitive meshes versus a repeated-cell Gamma representation of the
  SAME density. Overlap/H0 agree below 1e-9 and energy/Fock below 1e-8; complex
  k points are exercised. This checks representation invariance beyond derivatives.
- Regular sampled preparation and geometry replacement now share an immutable
  `Arc<PreparedSystem>` with the Bloch objective. They no longer build the
  descriptors, bases and Gamma products twice. No wall-time speedup claim yet.
  Thermal/lifecycle/folding checks pass (`target/periodic-shared-preparation.log`);
  ASE energy/forces/stress/temperature/geometry checks pass
  (`target/periodic-ase-shared-preparation.log`).
- Displaced NaCl, MgO and Si in non-orthogonal primitive cells at 3^3 mesh and
  kT=0.001 Ha pass coordinate (1e-6 Ha/Bohr) and xx strain (2e-6 Ha) finite
  differences. `target/periodic-material-response.log`; these are derivative,
  not equilibrium/reference-accuracy certificates.
- At a=8.4623 Bohr, 12^3 sampled CsCl has positive local optical, shear and
  tetragonal curvatures: 0.00312389 Ha/Bohr^2, 0.0226308 Ha and 1.96014 Ha
  respectively, with displacement/strain step 0.002. This covers three local
  modes only, not the full phonon dispersion or competing phases.
  `target/periodic-cscl-stability.log`.
- Broader periodic selection after the Fe3O4 correction: 79 passed, 7 ignored,
  zero failures (`target/periodic-expanded-next.log`). Early input rejection
  checks and a later stability audit were added subsequently; final gate below.
- WebGPU maintained build gate again exceeded 30 s (30.0058 s); a separate
  unrestricted diagnostic build records compiler timings to distinguish build
  cost from runtime failures. It does not retroactively pass the capped build.

The restricted CPU path now includes a coupled sampled SCF at fixed electronic temperature,
analytic gradient/stress, transactional geometry replacement and reset, and
regular GxtbCalculation energy/gradient/optimization dispatch when explicitly
configured with `Gxtb::with_periodic_sampling(PeriodicSampling { mesh,
interaction_tail })`. `Gxtb::prepare_periodic` returns the lean standalone
session. Ordinary default preparation still selects the existing WS model.
Unsupported Gamma-only state/property operations reject sampled sessions.
ASE now has an explicit `TbCalculator::gxtb_periodic` constructor, including
fixed-temperature free energy, forces/stress and geometry replacement. GPU/browser
and Tako selection remain unintegrated and undeployed.

Thermal continuation (2026-10-28): accepted energy is F=E-kT*S with dimensionless
spin-summed entropy per cell. Pulay W remains sym(S^-1 Fock P); forces/stress
differentiate F at fixed temperature. SCF acceptance checks current-Fock global
occupations and the entropy contribution as well as commutator and energy change.
The Fermi function follows `ref/tblite/src/tblite/wavefunction/fermi.f90`, with
the actual mesh population replacing its rounded molecular HOMO target; the
molecular implementation is unchanged. A bracketed chemical-potential solve
handles fractional populations and empty/full bands explicitly.

The thermal regression exposed imaginary cancellation noise amplified by DIIS.
The separable DFT now preserves the exact real-image/conjugate-k subspace, like
a real FFT, only when input symmetry is exact. General complex transforms remain
complex. A direct-DFT comparison checks both paths; no tolerance was relaxed.
Thermal H2 passes coordinate/strain finite differences, dF/d(kT)=-S, invalid-input
checks, regular-calculator dispatch and warm-to-cold restart. Analytic flat-band
occupations/entropy pass fractional, empty and full population checks. ASE's
stretched-H2 test checks finite-temperature forces and cooling through its public API.
Receipts: `target/periodic-final-focused.log` (11 passed, 3 explicit audit skips),
`target/periodic-ase-thermal.log` (1 passed). Broad periodic selection: 77 passed,
1 failed, 5 ignored; the recorded Fe3O4 H_ACP comparison still fails by
1.19757212748 (`target/periodic-thermal-expanded.log`). This is not a clean broad gate.

Independent reference: CP2K 2026.2 c92cc08, PBE/GTH q9(Cs)/q7(Cl),
TZVP-MOLOPT-PBE-GTH from BASIS_MOLOPT_UZH_2026.2, GPW 800 Ry/relative 60 Ry,
EPS_SCF=1e-8, no dispersion. At 6^3 k points, pressures at 4.23/4.24 Angstrom
are +122.10255/-884.53342 bar, giving a local zero-pressure estimate 4.23121 A.
At 4.24 A, 6^3->8^3 changes pressure by 0.151 bar; at 4.2 A, 600->800 Ry
changes it by 0.018 bar. Basis/functional convergence is not established.
Inputs, outputs and JSON receipts: `target/periodic-reference/`.

Sampled g-xTB at 10^3: a=8.44/8.46/8.48 Bohr gives strain traces
-0.00862775087/-0.000757648617/+0.00672929122 Ha. At 8.46 Bohr,
12^3/14^3 give -0.000862242674/-0.000868161974 Ha and energy change
2.76680e-7 Ha/cell. Using the local 10^3 slope and 14^3 pressure estimates
a minimum near 4.47807 A, about 5.83% above this PBE reference. This is a
local interpolation, not a converged equation-of-state fit or structural-stability
certificate. Receipt: `target/periodic-equilibrium.log`. Derivative consistency
does not establish physical accuracy; default selection and deployment remain withheld.

Post-change acceptance: `target/periodic-final-response.log` has all three explicit
CsCl force/strain, periodic-water force/shear and CsCl optimization checks passing;
the optimizer remains 2 cycles/3 evaluations, max force 2.67607708e-7 Ha/Bohr.
`target/periodic-api-doctest.log` has one selected public API doctest passing.
The maintained WebGPU gate with unchanged caps stopped at build: 30.0066 s timeout
while compiling mctc/dftd3/dftd4/tb, before tests (`target/periodic-fast-gate.log`).
It is a failed gate, not evidence of device correctness or a passed regression.

Full response includes image-resolved EHT, ACP, overlap/multipole, exchange,
onsite overlap, Pulay W, static-vector-field geometry, TB1–4/AES/repulsion/D4,
and normal/H0 q-vSZP coefficient adjoints through EEQBC and CN chain rules.
Stress is projected onto symmetric strain consistently with the rotating
atom-centered basis; fixed Cartesian angular blocks have an antisymmetric
deformation contribution that is not physical stress. The p-shell water shear
test caught this convention mismatch. No finite differences run in the API.

Focused acceptance: displaced CsCl at 3^3 mesh gives force FD/analytic
2.7660001933e-4/2.7659999411e-4 Ha/Bohr (h=5e-4 Bohr), and strain FD/analytic
0.7466859667/0.7466855065 Ha. Hydrogen and p-shell periodic-water coordinate
and shear checks pass. The existing L-BFGS with the selected sampled API
relaxes displaced fixed-cell CsCl in 2 accepted steps/3 evaluations to max
force 2.67608e-7 Ha/Bohr. This is optimizer/derivative acceptance, not a
physical equilibrium-lattice reference. Log: `target/periodic-bloch-optimization.log`.

Displaced-CsCl mesh 12^3 -> 14^3 differences: energy 7.68259e-7 Ha/cell,
tested gradient 7.56625e-11 Ha/Bohr, xx strain 4.63840e-6 Ha. Tail bound
1e-12 is independent of sampling. The 10^3 E(V) points at a=7.5/8/8.5/9 Bohr
are -480.411616957716/-480.420617848821/-480.425734993160/-480.421911193581 Ha;
strain traces -0.198142/-0.135228/+0.0139679/+0.0884151 Ha. These bracket
a sampled minimum but do not establish a reference lattice or phase stability.

Performance remains OPEN, explicitly NOT zero overhead. Development timing
at 10^3, a=8 Bohr: preparation 185 ms, cold gradient 1140 ms, warm gradient
534 ms. Earlier unoptimized candidate was ~2667/2575/1993 ms. These are
single-order changing-source receipts, not immutable reversed A/B claims.
Optimizations: separable DFT instead of quadratic k convolution, residue
folding before integral transforms, rectangular ACP transforms, retained
SYGVD overlap/work, conjugate k reuse, image-class response weights. Further
work is needed on geometry preparation duplication and response caching.

Final delivery gates still OPEN: broader independent physical acceptance, broad
element/spin/temperature coverage, GPU/browser integration, default selection
and matched-accuracy performance acceptance. No commit or deployment yet.
Additional logs: `periodic-bloch-{cscl-response,water-response,session,
force-convergence,volume-timing-optimized3}.log` under target/.

Implementation continuation: a native restricted Bloch objective and coupled
SCF now exist in `exchange/bloch.rs`, with onsite scalar/charge response in
`bloch_onsite.rs`. They are callable without `gxtb-audit`, but are NOT selected
by GxtbCalculation, ASE, GPU or browser dispatch. Existing production remains
on WS exchange. This is an incomplete implementation, not a released fix.

Implemented and checked: capture translated multipole/vector-H0 and EHT
contributions in their existing integral traversals (ordinary callers have
monomorphized no-op sinks); phase ACP overlaps before BWB-dagger; primitive
Bloch population projection and its potential adjoint; four-term exchange
and overlap/kernel response; onsite exchange from the captured local scalar;
TB1–4, AES, current-charge repulsion and revD4 composition; global band
occupation, time-reversal reuse, and coupled physical-residual Fock DIIS.
The first full objective test found a quadrupole-order mistake, corrected to
the ElectronicState map [0,1,3,2,4,5] before SCF. Real k points use the existing
SYGVD; complex pencils use their equivalent doubled real representation and
overlap-metric independent complex columns. This replaced a complex solver
which failed the unchanged eigenpair residual gate on CsCl. W uses
sym(S^-1 F P), retaining fractional frontier occupations correctly.

Interaction coefficients are folded by mesh residue before their transform,
avoiding O(Nimages*Nk) phase work. The image extent is bounded using the
existing exponential-tail packing proof; this is a coefficient-tail bound,
not an energy or force error certificate. Preparation currently reconstructs
image products from a prepared ledger, and the band solver refactorizes its
pencil each cycle: duplicated work remains to remove before a speed claim.

Native release CsCl acceptance: 2x2x2 SCF with declared small image support
converges in 10 cycles at residual 2.86e-8; complete Fock/scalar density
derivative passes. With tail <=1e-12, the symmetric and +/-displaced full
SCFs preserve inversion; one-sided energy-slope differences are 3.37363e-5,
1.68671e-5, 8.43488e-6 Ha/Bohr for h=0.01,0.005,0.0025 Bohr. This removes
the cusp in the new SCF energy for this fixture. It is NOT an analytic-force
acceptance. The combined characterization took 2.23 s in release mode.

Crucial OPEN accuracy gate: mesh 2^3/3^3/4^3 energies at a=8 Bohr are
-482.848587697792/-480.957218851511/-480.551415524225 Ha per cell. Each is
unchanged at displayed precision when coefficient-tail tolerance changes
1e-10 to 1e-12, but electronic sampling is NOT converged. No equilibrium
lattice, physical crystal accuracy, or zero-overhead claim is justified.

Remaining: full analytic coordinate/strain/descriptor response, spin-general
integration, restart/geometry ownership, production CPU/GPU/browser dispatch,
mesh convergence and E(V), and performance against immutable matched-accuracy
baselines. No deployment. Logs: `target/periodic-{image-integrals,eht-images,
bloch-preparation,bloch-objective,bloch-onsite,bloch-cscl-scf,
bloch-cscl-sampling,bloch-focused,image-capture-focused}.log`.

Subsequent integration checks: primitive band solves now cache SYGVD overlap
preparation/workspaces; conjugate k partners reuse the same solution and
occupations. Complex doubled-real eigenvectors reject numerical duplicate
representatives by a rank test while preserving the 1e-9 physical eigenpair
residual gate. Exchange momentum convolution now uses separable DFTs with
retained work, O(Nk*(Nx+Ny+Nz)*nAO^2), verified against the dense oracle.
Mesh 6^3/8^3/10^3/12^3 CsCl energies are -480.427344068614,
-480.420930913541, -480.420617848821, -480.420602388140 Ha per cell.
The 10^3 -> 12^3 difference is 1.54607e-5 Ha/cell; force/stress convergence
and an independent physical reference remain unverified. These are changing
development binaries, not a valid A/B performance benchmark.

Analytic response components now checked individually: exchange image kernel
coordinate/strain contraction reuses density weights by mesh residue; onsite
overlap derivative; EHT image-density coordinate derivative; ACP Bloch
coordinate/shear/CN response; all ten normal-basis image multipole components
and shear. The multipole response initially swapped the recurrence's two
local-center derivative buffers; component finite differences identified it
and the corrected ordering passes. Full assembled forces, descriptor chain
rules, production selection, GPU implementation and deployment remain OPEN.

Production release check after the audit implementation: FAILED. The explicit
ignored gate `periodic::tests::production_cscl_exchange_image_boundary_is_smooth`
calls the production `periodic::mfx` dispatch without `gxtb-audit`, with a fixed
reciprocal density and S=I on CsCl geometry. Displacements 1e-3/1e-4/1e-5/1e-6
Bohr give gradient jumps 1.2524076e-4/1.2525299e-4/1.2525421e-4/1.2525433e-4
Ha/Bohr. The jump does not tend to zero; the exact-tie gradient is zero while
one-sided energy slopes remain nonzero. This is a necessary functional gate,
not a full SCF calculation or a measured physical CsCl force error. It is
explicitly ignored in routine suites while the defect remains, and was run
with `--ignored --nocapture`. Evidence:
`target/production-periodic-accuracy-gate.log` (17.38 s build, <0.01 s test).
Conditional deployment was not performed because this gate failed.

Status: audit implementation and fixed-density numerical acceptance only.
Production periodic SCF, CPU/GPU dispatch, and deployed packages still use
the existing model. The periodic cusp is NOT marked repaired in production.

`exchange/translation_functional.rs` extends the real restricted SI148b/153
functional to explicit integer translation blocks. Products are noncyclic
convolutions; missing blocks are zero. With A=SP and B=SPS, its per-cell
scalar is -1/8 sum_Rij gamma_Rij [A_Rij (PS)_Rij + P_Rij B_Rij].
Reverse differentiation returns reciprocal density/Fock, overlap and kernel
adjoints. Image geometry evaluates the recovered radial primitive directly
at R_j-R_i+L R, with central hardness only at the actual zero-image center.
The kernel adjoint gives coordinate and deformation derivatives. Integral
overlap response and the stationary Pulay term remain separate required
parts of a future complete SCF integration.

Five focused tests pass (0.58 s; build 5.43 s), recorded in
`target/translation-functional-tests.log`: independent unfolded four-index
scalar/Fock, all three variational derivatives, molecular limit and invalid
inputs, CsCl fixed-density image-crossing continuity plus coordinate/strain
finite differences, and an analytic half-filled 1D metallic-band limit.
The nonorthogonal oracle caught and corrected an intermediate SP-squared
expression: the correct scalar uses SP times PS. The CsCl fixture is an
off-stationary density test, not an equilibrium crystal prediction.

In the 1D band test with the recovered C-p kernel, k meshes 6/10/18/34/66
reduce per-cell exchange error from 0.0519432 to 0.0000622102 Ha; the fixed
interaction tail bound is 2.38e-29 Ha. Repeating an identical density at all
images gives 0.308267 Ha error. This distinguishes density sampling error
from interaction truncation; it does not establish a 3D material tolerance.

Theory correction: the recovered radial kernel is exponentially decaying
when beta=intercept+slope*R0 is negative (including the pinned C-p fixture).
It is not generally a 1/r kernel. An Ewald replacement cannot be justified
without checking this sign and the model convention. Likewise, coefficient
periodization is not intrinsically invalid: with a consistent finite k mesh
it can be a valid quadrature, but primitive Gamma alone aliases density
coherence and is not a converged bulk result.

Remaining integration gates: retain image-resolved S/H0 and derivatives
before Gamma folding; generate P(R) from a jointly coupled sampled SCF;
preserve onsite/charge terms, spin normalization and overlap Pulay response;
converge density sampling and interaction support independently; verify the
full CsCl energy/forces/stress and E(V), then native/browser performance.
No crystal accuracy, SCF integration, production repair or speed claim yet.

## Molecular force stationarity through occupied factors — 2026-10-28

The caffeine force discrepancy is an ordinary-SCF accuracy issue on both CPU
and resident GPU at default stopping tolerances. Independent CPU energy central
differences at 0.001/0.0005 Angstrom qualify the tight CPU reference; they do not
qualify the earlier default CPU force. The new maintained regression pins that
distinction and the displaced-geometry case.

Molecular GPU force calls now evaluate R=F C_o-S C_o(C_o^T F C_o) on the current
density's Fock in each macrocycle, and require its maximum entry <=1e-6 Ha
together with current energy and DIIS criteria. The existing iteration continues
until accepted: no separate terminal orbital correction is used for this path.
Metric maintenance occurs in the ordinary orbital update. The Pulay matrix is
formed as W=2 C_o(C_o^T F C_o)C_o^T without occupied/virtual canonicalization.
Occupied rank is exact; rectangular contractions use existing compensated f32
dot arithmetic, with f32 orbital storage. CPU restricted integer-occupation
forces use the same factor residual; other CPU occupation layouts retain the
commutator check. Energy-only controls remain unchanged.

Scope: this implements occupied-factor residuals and the invariant Pulay source.
It does not introduce incremental charge/energy differences, truncate orbital
rank, replace the DIIS algorithm, or certify arbitrarily tight f32 energy targets.

Focused validation: occupied kernel versus a noncanonical f64 matrix oracle,
CPU-default caffeine force, and displaced-caffeine resident force: all pass
(7.69 s combined, each below 8 s). Chromium caffeine lifecycle passes including
energy-to-force upgrade, geometry changes, reset and device loss; maximum force
error 8.39e-4 eV/Angstrom at the unchanged 2e-3 limit. Short ABBA timing (12 calls
per process) has resident energy changes -0.17% water/-0.55% caffeine, repeated
forces -11.61%/-18.33%. This is fixture-specific and does not certify geometry
timing or large-system scaling. Evidence is `target/gxtb-browser-20261028/occupied-
{tests.log,speed.json}` and Tako `target/gxtb-browser/occupied-caffeine-transition.json`.

## Browser execution checkpoint — 2026-10-28

TB now compiles its resident execution and analytical response path for wasm32.
The `tb_browser.yield_now` JSPI import suspends pending adapter/readback work;
native device sharing, blocking waits and device-limit negotiation are retained.
Canonical WGSL convergence decisions use uniform workgroup broadcasts, and the
Jacobi failure sentinel is runtime-dependent. No equations or SCF tolerances
changed. Tako no longer patches TB/ASE source for browser admission and can
package TB without QC precision or buffer-packing interception.

Chromium 149 / Apple Metal validates all 195 registered entry points verbatim.
The first 166-entry receipt missed 29 single-line registry declarations; the
corrected harness covers both forms. Runtime compensated-cancellation and NaN
sentinel probes pass. Full Tako water and caffeine energy/gradient comparisons
pass against CPU f64 at the existing 2e-5 Ha / 2e-3 eV/Angstrom limits. Water
also uses independent native-energy finite differences. Water reset, geometry,
invalid-input recovery, fresh sessions and device-loss rejection pass; repeated
warm calls allocate no new buffers. Caffeine geometry force acceptance remains
OPEN: the 0.01-Angstrom displaced benchmark can differ by about 0.02 eV/Angstrom
despite converged energy. Fresh geometry also exhibits it. The independent
native localization audit produces identical cold/warm/displaced energies,
cycles and force errors on original and candidate. This predates browser
support; scalar acceptance does not establish force accuracy.

Native performance uses original revision `b87791ecf3938185253badfc5bf62da035ecc335`
and identical extended benchmark drivers. Four reversed A/B process pairs per
case, 21 evaluations per process, one Rayon thread, include wall time, RSS,
cycles and GPU telemetry. Caffeine median changes: iterative energy +0.81%,
resident energy +0.49%, gradient -0.57%, reset +0.05%, geometry gradient -0.58%.
Water changes range from -5.03% to +0.89%. No material regression is observed
for these fixtures; this is not a universal performance claim.

Validation: 22 affected native GPU tests pass in 4.13 s, 15 doctests pass,
and the no-default-features CPU library check passes. The full maintained gate
remains OPEN: periodic response audit times out on both original and candidate
at the unchanged 8 s limit; two Fe3O4 tests fail on both original and candidate.
Do not raise time limits or report the whole gate as passing.

Evidence: `target/gxtb-browser-20261028/{speed-comparison.json,source-identity.json,
affected-native-tests-final.json,periodic-failure-localization.json,
gate-timeout-localization.json}`; browser receipts are in Tako's
`target/gxtb-browser/`. Changes remain local and uncommitted.

## Current verified repair — 2026-09-10: canonical accuracy and history ownership

Final binary: `target/gpu-native-memory-canonical-final`, SHA-256
`19166bffaa05cad4b4a39d63421cc6840e3bef93ea95c179ea6a3ae60abfdc9a`.
The source archive hash is
`d488f406842e6657598b0311df3a0598bcb3f7b76e82108f21e00a8ed6c9832a`.
All 1,289 archived runtime/configuration files match the integration source.

The original full-column physical-Fock residual gate is CLOSED for all 40
792/1024-AO physical observations and 24 separate exact-trajectory prefix audits.
Maximum residuals are 1.377457154e-5 and 1.116439938e-5 respectively, below the
unchanged 2e-5 limit. The repair guards live DIIS history, preserves the previous
secant step, refreshes S*C after coefficient changes, and canonicalizes equal-
occupation blocks with CPU/GPU Rayleigh-Ritz. An immediately reused current S*C
product removes one duplicate cubic multiplication per terminal correction.

The maintained gate passes 1,283 tests, zero failures and five existing ignores.
Five TB doctests, 123 sTDA tests and all-target/all-feature Cargo checks pass.
All 52 audited candidate warm persistent observations allocate zero new GPU
buffers, pipelines or devices. The full benchmark includes 128 GPU and 32 CPU
timing observations in reversed process orders. Accuracy and timing verdicts
are distinct: `correctness_accepted=true`, `universal_speedup=false`.

Fresh GPU medians are 1.812 s / 3.955 s at 792/1024 AOs, versus single-thread
CPU 3.899 s / 11.416 s. Device restart medians are 188.419 ms / 281.473 ms.
Geometry medians are 571.877 ms / 915.005 ms, which remain 17.31% / 16.20%
slower than the historical GPU baseline with the weaker canonical contract.
Complete six-update sequence overhead is 20.76–21.00% / 14.39–14.66%.
Uniform speed and RSS improvement remain OPEN; 792 geometry peak RSS increases
from 339.47 to 368.94 MiB, while 1024 decreases from 554.64 to 548.08 MiB.
Optional external OpenBLAS linking and cross-vendor GPU coverage remain outside
this native acceptance. The integration decision accepts the correctness fix
with these performance limitations recorded.

Current report, algorithm and evidence:
`benchmarks/gpu-canonical-20260910/REPORT.md`, `DESIGN.md`,
`verify_release.py` and versioned `final-evidence.json.gz`.
Superseded implementation experiments are no longer kept in the live tree; their accepted conclusions remain in the report/evidence and their source remains available through Git history.
The benchmark harness now rejects incomplete campaign coverage and inconsistent
binary, fixture, control or trajectory evidence.

## Historical checkpoint — superseded: stationarity verified, broader closure qualified

The current measured candidate is `target/gpu-native-memory-terminal-final2`,
SHA-256 `c187bc5dbc5b3ae79a261614435acb6cad79d551723299aef6d95fcedb83b3ea`.
Its source archive is `target/gpu-native-memory-terminal-final2.zip`, SHA-256
`2464f92a30208fa37eb7b8aa7a9ef8a1a963f4de1be502eeaccabc5c47c43f1c`.
All 18,742 archived files, binary/archive hashes, and retained acceptance records
were checked. The benchmarked runtime remains unchanged. Two exact post-freeze
consumer repairs are separately pinned: one integration-test f64 annotation and
one recovery-only historical D4 constructor callsite. No commit was made in this
continuation; observed HEAD is `916296d3a552ab42557b2cfe90b07406563c0b79`.

The compact two-dispatch occupied-virtual certificate and bounded GPU terminal
correction pass 40 independent f64 diagnostic observations across fresh, runtime
restart, device restart, and geometry replacement at 792/1024 AO. Maximum host
stationarity is 1.88553e-5; maximum device/f64 discrepancy is 4.32108e-8. The
internal correction trigger explicitly changes from 1.8e-5 to 1.9e-5; the
independent host stationarity bound remains 2e-5. Ordinary SCF energy/density
thresholds and solver sweep budgets are retained.

The original full-column canonical residual gate remains OPEN: seven diagnostic
observations exceed 2e-5, with a maximum of 5.60016e-5. Density stationarity and
canonical-orbital accuracy are separate contracts. Diagnostic parity forces
host-state materialization, so those independently audited trajectories are
separate from the energy-only timing trajectories.

Final timing coverage is 78 serialized processes / 342 observations, including
66/528 controls and a six-update, three-variant reversed comparison. CPU energy,
reverse-order identity, and residency checks pass. All 96 audited final2 warm
persistent observations allocate zero new GPU buffers/pipelines/devices.
At 1024 AO, runtime restart is 14.20% faster and device restart is 30.27% faster;
fresh-state execution is 3.65% slower. Five-mode peak RSS decreases in all ten
large cases. The longer six-update 792-AO sequence remains 14.74–15.01% slower
and reaches 364.83 MiB versus 359.20 MiB baseline. Thus uniform speed and uniform
RSS closure remain OPEN. The six-update 1024-AO sequence is 1.29–1.65% slower.

The maintained library gate passes 1,278 tests with five existing ignored audits;
five doctests and 123 sTDA tests pass, with three sTDA ignores. Full all-target /
all-feature checking passes after the two consumer repairs. The optional OpenBLAS
link/run remains unvalidated; its failed DSYEVD link attempt is preserved.

This superseded checkpoint is retained here only as a historical summary. Its standalone benchmark directory has been retired after the later canonical and overhead evidence bundles incorporated the relevant conclusions. The remaining priorities listed at that time were subsequently addressed by the newer checkpoints above.

All closure statements below are historical and apply to their named revisions.

## Historical result — 2026-09-08 native performance closure

Final release-LTO candidate
`f93b4161c1799a14bbe57c12388422115fb3afa21254772b9249d21620723b52`
is pinned by the 2026-09-08 final-v2 closure. Its verified 857-file source archive is
`2c8e193beafbdc578dca295b4e68382a5af33b96b6d83923594c685383d54394`.
Earlier candidates and the original baseline remain historical anchors.

At the requested 792-AO endpoint, prepared fresh, geometry update, frozen restart,
evolving device restart and fresh-session setup all pass physical, speed and memory
gates in both process orders. Prepared-fresh GPU time is 0.572–0.577x CPU and RSS is
0.900–0.907x CPU. All eleven same-density gates pass on the exact final binary.

Runtime-fresh characterization is numerically valid at 66/264/330/396/528/792 AOs.
The longer seven-observation 528-AO reversed pair passes both orders after a shorter
pair exposed timing noise, so the measured execution crossover lies between 396 and
528 AOs. The 66-AO fixed-overhead case remains explicitly non-accelerated.

Final maintained regression is bounded rather than multi-minute: all 1,271 listed tb
library tests are covered by `benchmarks/gxtb-fast-regression.py`; 1,266 pass and five
are ignored. Resource-sensitive tests take 50.610 s serialized with an 8 s/test limit;
the complementary CPU partition takes 7.794 s. `stda --all-features` passes 123 tests
with three ignored, all-target/all-feature consumers compile, and five tb doctests pass.

Report: `benchmarks/gxtb-native-performance-20260908-report.md`.
Historical failures and intermediate timings below remain evidence for their own
revisions only and are superseded for current status by this closure.

## Scope and acceptance rules

The accepted domain is finite, restricted, integer-occupation native WebGPU.
Unsupported physical features remain explicit errors. Preserve the physical model,
SCF policy, pre-existing working-tree changes and HEAD `d775cf491c55fb758788b862f4e71fad028be36c`.
CPU energy limits remain 2e-5 Eh through 528 AO and 5e-5 Eh at 792 AO.
Same-density full-state gates remain 2e-5. Numerical repairs require independent CPU
accuracy; performance-only changes retain exact-output gates. API transfer counts are
payloads, RSS is process peak, and host wait includes device execution.

## Tracklist

| ID | Area | Current verified result | Acceptance |
|---|---|---|---|
| T0 | Source/binary provenance | Final-v2 release binary and 857-file archive pinned/rehashed; build source-stable. | Complete |
| T1 | Generalized eigensolver | Compensated normalization and size-dependent local Jacobi work pass spectrum/every-column residual/metric/projector gates; 792 remains a release full-state gate rather than a cubic default test. | Complete |
| T2 | Calculation lifecycle | All five 792-AO lifecycle modes pass both orders. Compatible geometry algebra is reused; final updates still allocate 212–213 buffers and are not allocation-free. | Complete with explicit residual cost |
| T3 | Device DIIS/convergence | Cooperative compensated Gram reductions, symmetric reuse and bounded command scheduling pass maintained/reference gates. | Complete |
| T4 | Density/weighted density | Occupied-only compensated symmetric density passes f64 contraction, electron/projector and public-state gates. | Complete |
| T5 | Feedback/energy | Exact final 792-AO binary passes all eleven same-density gates and runtime CPU-energy acceptance. | Complete |
| T6 | Terminal state/restart | Range-I CPU terminal state now materializes every canonical orbital; state/restart consumers and downstream sTDA pass. 792 restart modes beat CPU. | Complete |
| T7 | One-electron handoff | Direct preparation/materialization/invalidation gates pass; benchmark-scale duplicate fixtures were removed from maintained tests. | Complete |
| T8 | Size/lifecycle matrix | 792 five-mode/two-order target passes; 66–792 characterization locates the measured crossover between 396 and 528 AOs. | Performance closure complete |

## Performance closure

The requested 792-AO endpoint is closed. GPU/CPU time ratios are 0.572–0.577 prepared
fresh, 0.407–0.425 geometry, 0.306–0.312 frozen restart, 0.454–0.480 evolving device
restart and 0.610 including fresh-session preparation. All corresponding RSS ratios
are below one. The maintained regression now has explicit build/partition/per-test hard
caps; timeout is a defect to localize, while exhaustive finite-difference/stress audits
remain opt-in. 1024 AOs are outside this performance closure.

## Historical pre-closure review queue

- AGENTS.md updated and read back: explicit MCP schema/actions, bounded tasks,
  fresh revision guards, receipt-based recovery and separate acceptance gates.
- Frozen baseline `24f464c4` remains the comparison anchor. The current review candidate
  `4c8c293176e1a0441409b4634e9cc23d4e121de0d98f8db7c0e259f8934bb7b3`
  contains the eight-cycle/four-buffer command batching change; final source pinning
  will be regenerated after acceptance edits.
- T8 runner now requires an explicit finite positive `--cpu-energy-atol` with `--cpu`;
  exceeded CPU error returns failure even when GPU A/B energy and cycles are identical.
  Strict types, finite values, RSS/telemetry, geometry sample counts and timeout handling
  pass seven fault-injection tests (`gxtb-acceptance-20260907-runner-tests.json`).
  The 66-AO AB geometry pair is bit-identical; candidate updates still allocate
  155 GPU buffers and require two readbacks, so geometry capacity reuse remains open.
- Reopen T1/T5 cross-backend convergence claims and T2 changed-geometry capacity
  claims. Same-backend bitwise parity cannot establish these separate properties.
- Full native-WebGPU library run `task_c3eb36fac9114942`: 1258 passed, two failed,
  five pre-existing ignored. Both failures were stale test contracts: raw versus
  traceless quadrupoles/component ordering, and an obsolete left-pass dispatch count.
  Corrected tests pass in `task_eefd29dee1af8297` and `task_b05bd2a73890d042` without
  tolerance changes. Current full-suite rerun `task_17beea021785ba15` passes:
  **1260 passed, 0 failed, 5 ignored**, with 846 source hashes unchanged.
  Evidence: `benchmarks/gxtb-acceptance-20260907-library.json`.
- `task_b6d4c87d5c85b33e`: three expanded spectral gates pass, checking every column
  and every orthogonality pair through 1024 AO. Generalized 1024-AO residual is
  1.148257e-5 and metric error 6.420204e-6 against unchanged 2e-5 gates.
- `task_41115b00820f87a8`: all-feature/all-target TB, STDA and CLI compilation passes.
- Eight-cycle command buffers with four buffers/submission preserve the 32-cycle
  submission bound. The expanded public lifecycle test passes 32/64-cycle boundaries.
  Fresh public gate `task_24942759c133a96f` passes on the live boundary-test revision
  (`benchmarks/gxtb-acceptance-20260907-public.json`). Reversed 264-AO pairs are 1288.554/1286.258 ms (AB) and 1289.669/1285.951 ms
  (BA) baseline/candidate with identical energy/cycles, so the old regression is closed.
- Timestamp probes are rejected and reverted: empty markers and actual work passes
  returned zeros on this host. Raw failures are preserved in pass-timestamps.json
  and stage-timestamps-v2.json (gxtb-review-20260907 prefix). Upstream wgpu issue
  https://github.com/gfx-rs/wgpu/issues/9414 describes the same Metal-counter symptom.
  No stage timing or synchronization-overhead claim is derived from these zeros.

## New acceptance findings — 12:03 UTC

- Maintained-feature doctests pass 5/5. `--all-features` additionally enables the
  optional OpenBLAS backend and fails to link without that external library;
  preserve that failure separately (`gxtb-acceptance-20260907-doctests*.json`).
- Production diagnostics now check all eigenvector columns, all metric entries,
  finite contractions and the density projector. At 1024 AO the metric, projector,
  Fock and mixed-eigensystem gates pass; same-density total energy initially missed
  the unchanged 2e-5 Hartree gate (2.0976e-5). This gate remains under investigation.
- Corrected the diagnostic total-energy partition: SCF already includes repulsion;
  the added classical part comprises atomic increments and D4 ATM. The former
  diagnostic double counted repulsion. Corrected 396-AO classical error is 1.55e-9.
- Component readback localizes the 1024-AO error to shell/AES energy; Tr(P H0)
  agrees to approximately 5e-12. The potential reduction lost compensation under
  backend reassociation: an isolated cancellation test returned 0 instead of 1.
  The existing total-energy kernel's protected TwoSum now passes that test exactly.
  Evidence: `gxtb-acceptance-20260907-potential-cancellation-{before,after}.json`.
- Fixed another reproduced defect: the standalone resident spectral API retained
  an old orthogonalizer at unchanged dimensions (eigenvalue -1 versus expected -0.25).
  It now refreshes both host inputs; two metric/reuse tests pass. Production
  device-owned recurrence is a separate API and keeps its direct device handoff.
- Terminal readback descriptors now cover 22 ranges including diagnostic energy
  components; alignment/order/overflow-rejection test passes.
- One wrapper for `cargo test ... scf::driver::resident_gpu::tests::` was explicitly
  blocked by the platform without an MCPX receipt. Current OpenAI MCP documentation
  was consulted. A smaller single-test invocation reached MCPX with policy allow
  (`task_5e6d7e830104236e`); no particular unsafe payload element was disclosed.

## Resumption after false halt — current work

- Incident and prevention recorded in `mcp-false-halt-incident-2026-09-07.md`;
  current session-scoped reads and Python tasks have verified delivery. The earlier
  public submission-boundary test actually passed; its existing evidence was recovered.
- Same-charge f64 evaluation falsifies the earlier dominant-static-parameter diagnosis.
  At 792 AO TB1 is -1.606233604646 Eh on device charges versus -1.606248952278 Eh
  after f64 Mulliken refresh. TB1 GPU on the identical charges is -1.606233643150 Eh.
  Total shell-TB charge-refresh shift is 1.8935062e-5 Eh. Evidence:
  `benchmarks/gxtb-precision-20260907-identical-charge-792.json`.
- An exact small-population test returned zero instead of -4.7683716e-7 before
  repair. Compensated product/sum low parts now survive reference subtraction;
  restricted/unrestricted charge tests and directed/traceless reference tests pass.
  Evidence: `gxtb-precision-20260907-mulliken-{before,after}.json` (benchmarks).
- Existing numerical gates remain fixed. A numerical repair can change energy/cycles
  relative to the defective baseline; report that change and require independent CPU
  accuracy. Bitwise A/B equality remains mandatory for performance-only comparisons.

## Final acceptance audit — resumed at 14:00 UTC

This subsection preserves an intermediate checkpoint; the current result at the top supersedes its timings and statuses.

- [x] Recover source/evidence and incident record. MCP reads and Python execution
  work on the existing session; AGENTS.md SHA is `5d1b0c96...`.
- [x] Corrected charge/repulsion arithmetic passes the 792-AO CPU energy gate:
  3.2437516e-5 Eh < 5e-5 Eh, 17 GPU/17 CPU cycles. The polynomial candidate
  `1c04a61b...` also passes all 1024-AO same-density matrix/charge/energy gates.
- [x] Reproduce repeated-geometry failure: five Jacobi sweeps exhausted with
  flags [2,0,5,0], off-diagonal norm 1.1983978e-5. Increasing the 33–96 AO
  budget to six preserves the 1e-6 stopping tolerance and passes three
  consecutive displacement steps, each in two SCF cycles. Eight-to-six scheduling
  pairs preserve bitwise outputs and reduce geometry-update time 103 to 89 ms.
  Evidence: `gxtb-final-20260907-scheduling-66-{ab,ba}.json`.
- [x] Public lifecycle gate passes (`gxtb-finish-20260907-public.json`): lazy state,
  device restart, 32/64-cycle submission boundaries and three geometry replacements.
  The old four-cycle restart prediction was empirical: measured device restarts
  take 2/5/3 cycles with energy changes inside 2e-5 Eh. Acceptance now requires
  convergence, physical accuracy, fewer cycles than fresh, and reuse/transfer gates.
  This contract revision is separate from the unchanged convergence policy.
- [x] Native-WebGPU library: 1265 passed, zero failed, five manual tests ignored
  (`task_f43ecdd6e7fc5ff5`), source unchanged. After eight-to-six budget tuning,
  the affected public lifecycle and all three block-Jacobi gates passed again.
- [x] Final pin `8ee69b0f...`, 856-file source archive `a7a3c8e1...`, manifest
  `benchmarks/gxtb-final-20260907-manifest.json`. Archive entries and binary verified.
- [x] Geometry reuse is measured in both orders: original baseline 167 allocations
  versus candidate 132 in the initial reuse comparison; roughly 39% fewer allocated
  bytes. Final small-geometry timings are 100.28/88.75 ms AB and 99.58/88.60 ms BA,
  with peak RSS about 109.7/97.0 MB. Geometry still allocates and uses two readbacks.
- [x] Complete AB/BA fresh/restart/geometry/cold matrix at 66/264/330/396/528/792/1024 AO.
  Closed by the current `gxtb-closure-*` pin: 56/56 cases pass. Historical status:
  16/56 cases complete at this checkpoint (66/264 AO, every mode/order), all CPU
  accuracy gates passed. Fresh 264 AO improves about 13%; fresh 66 AO regresses
  about 24% from 18 versus 14 SCF cycles. Fixed-state/geometry restart timing
  regressions at 264 AO are retained separately from numerical acceptance.
  CPU energy limits: 2e-5 Eh through 528 AO and 5e-5 Eh at 792/1024 AO.
  Same-density full-matrix diagnostics retain 2e-5 gates. Report all timing/RSS
  regressions separately from numerical acceptance; preserve prior failures.
- [x] Maintained doctests, all-target consumers and explicit device-restart telemetry
  verified on the closure pin. The report and final audit record results and limits.

## Matrix-discovered correction — 14:44 UTC

- The prior `gxtb-final-*` matrix passed 20 cases, then both original baseline and
  candidate failed the third 330-AO geometry update with orthogonalization error 5.
  Those records remain immutable historical evidence.
- The failed overlap decomposition stalled at off-diagonal 4.1279566e-7 versus
  the unchanged bound 4.1237066e-7 after 32 sweeps. Its antisymmetry was 8.239281e-7,
  proving a skew-roundoff floor. Evidence: `gxtb-final-20260907-lowdin-skew-330.json`.
- The existing norm pass now projects each pair onto its symmetric average using
  one upper-triangle owner; opposite invocations never access that pair. No extra
  dispatch, convergence-tolerance change or SCF-policy change is introduced.
- The strengthened spectrum test first reproduced unequal mirrored entries at n=7.
  All three corrected spectral gates now pass through 1024 AO, including exact
  transform symmetry, spectrum, full residual and metric/projector checks.
  Public lifecycle passes again: 17 fresh cycles, two device-restart cycles.
- A new `gxtb-closure-20260907-manifest.json` pins the correction. Its full matrix
  must be executed anew; earlier candidate results are not reused as acceptance.
- In numerical-fix mode, a broken historical baseline remains explicitly invalid
  and cannot support a timing/RSS ratio. Corrected candidate and independent CPU
  validation remain mandatory. Eleven runner fault-injection tests pass, including
  cases proving baseline failure cannot hide candidate or CPU failures.

## Pinned closure progress — 15:10 UTC

- Candidate `a19531ebce92da642ae7b86948739546ba39000c2aeff1f0692a4c7b4fb2cddf`
  and source archive `9486b09e7d66401fd67d4a1f5c536f91c0a8f720c9d1e849546d761a90fe4453`
  are pinned in `benchmarks/gxtb-closure-20260907-manifest.json`.
- 26/56 current-candidate matrix cases passed at this checkpoint: all 14 geometry
  cases plus every remaining lifecycle mode/order at 66 and 264 AOs. CPU energy
  limits remain 2e-5 Eh through 528 AO and 5e-5 Eh for 792/1024 AO.
- Original-baseline geometry runs fail at 330 and 1024 AO; corrected runs complete
  every displacement in both orders. These are numerical repairs, with no valid
  full-sequence baseline speed/RSS ratio at those two sizes.
- Current full-state diagnostics at 792 and 1024 AO each pass eleven unchanged
  gates: all columns, finite state, full raw/mixed residuals, metric, projector,
  electron count, same-density Fock/charge and total energy. Same-density total
  errors are 8.404e-6/6.140e-6 Eh; max Fock errors 3.368e-7/2.852e-7 Eh.
- Current small-geometry AB/BA medians are 98.917/82.960 and 99.652/83.796 ms
  (original/candidate). Fresh 264-AO medians improve approximately 13%.
  Fresh small-system and selected restart regressions remain explicitly recorded;
  numerical acceptance does not imply a speedup. The 792-AO baseline geometry
  timing spread prevents a firm speedup claim there.
- Current-pin regression evidence is recovered and verified: 1265 library tests
  passed, zero failed, five manual tests ignored; all-target/all-feature TB/STDA/CLI
  compilation and five maintained doctests passed. All 856 source hashes still
  match the pinned manifest. Evidence: `gxtb-closure-20260907-{library,consumers,doctests}.json`.
- Matrix checkpoint: 48/56 cases pass, including every mode/order through 528 AO,
  and all seven geometry/fixed-restart sizes in both orders. Remaining: fresh and
  cold sessions at 792/1024 AO in AB/BA order, then explicit device-only telemetry
  and final evidence audit. Binary and all 856 source-archive entries verified.
- Fixed-state restart improves at 330/792/1024 AO and regresses at 264/528 AO.
  At 528 AO it takes ten cycles versus three; both reversed cases retain the
  independent 2e-5 Eh gate. Fresh 66/396 AO costs increase with cycle count, while
  measured wall-time/cycle is unchanged or lower. Numerical acceptance is separate
  from performance acceptance; these regressions remain part of the final report.

## Execution order

1. T0: establish a current baseline and read affected owners/tests before editing.
2. Audit T1–T7 against actual code; reuse already-complete mechanisms and expose
   remaining gaps in this table. Prioritize a correctness failure before speed.
3. Implement local lifecycle/output/control/solver fixes in dependency order,
   test each change, and pair each performance change with the frozen baseline.
4. T8: complete the size/lifecycle matrix, rerun relevant integration gates,
   and report completed, failed, and remaining gates explicitly.

## Evidence recovered before new implementation

- `benchmarks/gxtb-four-interfaces-20260907-final.json` closes DIIS/spectral
  feedback, autonomous control, direct one-electron handoff and terminal
  authority for the supported resident domain. It is an earlier checkpoint.
- `benchmarks/gxtb-resident-20260907-jacobi-pairs-benchmark.json` records a later
  pair-rotation improvement: caffeine warm medians approximately 241 to 190 ms;
  caffeine6 approximately 2935 to 2453 ms; energies and iteration counts unchanged.
  Its caffeine12 run fails at the old 256-coupled-atom D4 limit. The current
  source already supports 1024 coupled atoms; the newly pinned 792-AO baseline
  completes with 17 cycles.
- `benchmarks/gxtb-resident-20260907-gram-cache.json` is a later checkpoint:
  caffeine6 warm medians about 2.31–2.32 s with 16 iterations and one host join.
- `benchmarks/gxtb-four-interfaces-20260907-lifecycle-ownership.json` contains
  successful caffeine geometry-update and fixed-restart executions; these alone
  do not establish allocation-free geometry updates.

## Work log

- Current maintained all-target/all-feature compilation passed in
  `task_dbab1f25c4498be9`; the source-level state API migration includes CLI,
  STDA adapters, tests and examples. Direct GFN2 access stays infallible.
- `task_39b5fb6380687143`: 20 lifecycle/ownership/geometry/session tests pass.
- `task_c04cab261c256285`: 20 resident numerical tests pass, covering three
  eigensolver gates through 1024 AO, two DIIS tests, ten recurrence tests,
  eligibility, 396-AO first-cycle parity and public terminal/geometry ownership.
- The release-LTO candidate `84a34662f57ebf05c9dc731d502a637739e16343c9c1b367ba18b1ea0a78ccd6`
  is pinned with source hashes in `gxtb-tracklist-20260907-candidate-manifest.json`.
  The benchmark runner executes isolated serial AB and BA processes, preserves
  raw records, checks binary/input hashes and rejects numerical parity failures.
- Initial current 66-AO AB pair: baseline/candidate 162.699/161.725 ms warm,
  106233856/108494848 bytes peak RSS; identical energies and 14 cycles.
  Energy-only readback falls from 42032 to 7184 bytes. Timing/RSS conclusions
  await the reversed pairs and larger cases.

- T0: `benchmarks/gxtb-tracklist-20260907-baseline-build.json` pins the source
  and release-LTO binary SHA-256
  `24f464c4b33c8fa65b549aa9629a9773e770ffd2d9ce12bcf32d3c0a7b08bd9f`.
  Source hashes were unchanged during the build. The baseline copy is
  `target/release-lto/gxtb-gpu-lifecycle-bench-tracklist-baseline`.
- The current 792-AO/288-atom baseline passes: warm median 6045.758 ms,
  17 cycles, energy -8141.820009822899 Eh, peak RSS 1156710400 bytes,
  zero warm GPU allocations, eight bounded submissions, one terminal wait and
  one readback. Conditions and full records are in
  `benchmarks/gxtb-tracklist-20260907-baseline-792.json`.
- T6: removed 12 duplicate terminal buffers, including four AO-square matrices,
  and their GPU copies. Accepted terminal getters borrow the frozen recurrence
  owners. Command submission now drains its Vec, retaining capacity.
- Validation initially exposed a pre-existing included-module `tests` name
  collision in `scf/driver/iteration_policy.rs`; the module is now named
  `iteration_policy_tests`. The initial error record is preserved in
  `benchmarks/gxtb-tracklist-20260907-terminal-validation.json`.
- Task `task_a6fe3eeff58559c7` passes all 10 resident recurrence tests, including
  terminal owner identity, compensated energy, distinct convergence latches,
  error propagation, inactive-cycle freezing, reset and terminal-only W reuse.
- T3: one indirect-dispatch schedule replaces the max-cycle replicated allocation
  and reset copies. Device convergence zeros this shared schedule. All 10
  recurrence tests pass in task `task_d1a18e318575fe2b`.
- T6: g-xTB and dispatched calculation `state()`/`state_mut()` now return
  `Result<Option<&...>>`, propagating GPU readback failures. Successful host state
  is cached once; private pending metadata owns no externally accessible stale
  matrix. Energy-only calls retain P/C on device. Geometry replacement materializes
  state before invalidating the old device graph. A failed device restart drops
  its pending state because the device generation may have been overwritten.
- Task `task_72612a20fbce9ddc` passes the expanded public caffeine test: energy and
  iteration parity, O(n) terminal transfers, exactly two AO-square planes on the
  first explicit state query, zero repeat readbacks, device restart without a P
  upload, and retained-density restart across a changed iteration budget.
- First small A/B measurement (`gxtb-tracklist-20260907-terminal-schedule-paired.json`):
  baseline/candidate warm medians 150.903208/149.058750 ms; explicit GPU allocations
  158/146; allocated bytes 1429336/1086408; process peak RSS 106250240/109346816 bytes.
  Energy and all 14-cycle results are identical. This intermediate pair precedes
  lazy state; the small timing difference and increased RSS require broader/reversed
  measurements. No process-memory improvement is claimed from this pair.

## Precision-aware GPU checkpoint — 2026-09-09

Implementation and fixed numerical gates pass for the measured large-system domain.
The main working tree now uses compensated Rayleigh projection, overlap-metric
refinement before density/frame rollover, same-generation explicit restart-frame
reuse, and nested device-controlled Jacobi work suppression. Native GPU arithmetic
remains f32; cancellation-sensitive contractions retain twofold components. Original
SCF thresholds and solver sweep budgets are preserved. No fitted energy correction,
external eigensolver or AO-limit expansion was introduced.

The 529..=1024-AO precision route is enabled after 792/1024 molecular validation.
The established route remains active through 528 AOs: an experimental promotion at
528 failed its stricter 20-microhartree energy gate. That limitation remains open.
Synthetic clustered spectra, repeated warm frames, metric replacement, standalone
cache ownership, nested parent-stop, nonfinite/exhaustion/reset and geometry-generation
invalidation are independently tested. All-column molecular terminal checks pass at
792/1024, including evolving device restarts.

Final binary: `target/gpu-precision-main-final-v1`, SHA256
`c58c70aff35835b9e4235f21b709459095be1ed246d651f62142c3d087fc260b`.
Final source: `target/gpu-precision-main-final-v1-source.zip`, SHA256
`9054f5c4478546a7aa2935b2cdd061782e77e04d12924d115806165dd45a1b99`.
All 1398 archive entries and current source hashes are verified. No commit made.

The final serial reversed matrix has 50 processes and 220 observations across five
lifecycles at both large sizes, with independent CPU energies. Fresh GPU timing falls
2402.964 -> 1711.663 ms at 792 and 5514.742 -> 3791.600 ms at 1024; cycles fall
20 -> 17 and 29 -> 23, matching the respective CPU counts. Frozen 1024 restart
improves 48.18%; evolving restart improves 45.14% at 792 and 4.95% at 1024.
All 60 audited warm non-session GPU observations allocate no new buffers/pipelines.
Additional reversed 66/528 controls preserve energies and cycles. The maintained
library gate passes 1271 tests with five explicit ignored audits, plus five doctests
and three affected sTDA consumer tests, under unchanged regression caps.

Performance acceptance remains qualified: frozen 792 restart regresses 4.62% and
792 geometry replacement regresses 6.70%; peak RSS is not uniformly reduced. Short
restart cycles still vary. Fresh absolute CPU energy differences increase within the
unchanged 50-microhartree gate (792: 25.928 -> 30.500; 1024: 12.436 -> 25.430).
A guaranteed two-cycle restart, promotion through 528, broad chemistry coverage and
cross-vendor validation remain open. Prior synthetic-six-sweep extrapolation and
blanket dispatch-count attribution are superseded by actual molecular measurements.

Report: `benchmarks/gpu-precision-20260909/REPORT.md`; design: `DESIGN.md` in that
directory. Final records: `main-matrix1-summary.json`, `main-v1-full-state-summary.json`,
`main-fast-regression-v6.json`, `small-main-v1-summary.json`, and `final-audit.json`.
The audit covers archive/binary/input hashes, reverse-order output identity, physical
and full-state gates, and residency. Rejected/intermediate variants remain evidence.

## GPU-native KFOCK/scratch checkpoint — 2026-09-10

The preceding precision checkpoint was the starting working tree, preserved and
revalidated. New changes shorten KFOCK scalar-response lifetimes and map ten
logical square temporaries to five physical buffers; fuse the large-matrix source
GEMM epilogue while preserving its f32 rounding boundary; and reuse spectral F*X /
sorted-vector and projected-matrix / metric-residual storage. Bootstrap energy
pass indexing is dynamic. No same-dispatch GEMM input/output alias is introduced.
The large route saves seven f32 square planes (28 MiB at 1024, 16.7498 MiB at 792)
and one KFOCK dispatch plus one square store/load pair per exchange evaluation.
This is explicit allocation/logical traffic reduction, not a DRAM-counter result.

The 56-process reversed-order matrix contains 216 observations with exact baseline /
candidate energy and cycle-sequence identity. All 72 audited warm non-session final
observations allocate no new GPU buffers/pipelines/devices. Prepared fresh medians
are 1715.119 -> 1710.234 ms at 792 and 3791.655 -> 3785.749 ms at 1024. All large
lifecycle timing changes are below 1%; no material new end-to-end speedup is claimed.
Peak RSS is not uniformly reduced: 1024 fresh is 515.688 -> 515.281 MiB, while the
maximum geometry process increases 521.406 -> 543.344 MiB. RSS remains unclosed.

The maintained gate passes 1273 tests with five existing ignored audits, plus five
doctests and three sTDA consumers. New tests exercise repeated poisoned KFOCK
storage, exact unaliased GPU parity, independent f64 contractions, bootstrap
energy skipping, and two-spin spectral workspace isolation. Fresh CPU energy
checks pass unchanged 20/50-microhartree gates; large GPU cycles match CPU at
17/23. Small controls still require extra cycles and are not a solved precision case.

The expanded all-column audit adds displaced geometry to prior fresh/device-restart
checks. Four of 14 candidate observations fail the unchanged raw-Fock residual gate
(2e-5): maxima 5.010e-5 at 792 and 5.125e-5 at 1024. Mixed-Fock residual, metric,
projector, energy, and other gates pass. Frozen baseline geometry diagnostics are
exactly identical. This is not a new memory regression, but invalidates an
unqualified all-lifecycle physical-acceptance claim. Terminal consistency between
F_mixed and rebuilt F[P] remains open; no tolerance was loosened to hide it.

Final binary: `target/gpu-native-memory-final`, SHA256
`94fbd98e508e32dea2c4498130b8e1eb46feae5ba2097f1377f4eeeac93eff5e`.
Source archive: `target/gpu-native-memory-final.zip`, SHA256
`3e8d1f42bdc44261082c95632aadbadbd186e8993d5f3a589eee1d0daa62154b`.
The 18734-file archive/current-source integrity audit passes. Only five production
files differ from the starting dirty snapshot; `changes.patch` isolates this work.
This historical memory checkpoint is retained only as a summary; its raw benchmark directory is not a maintained evidence surface. The later canonical/overhead bundles supersede it and retain the baseline records needed for comparison. Its strict full-physical gate was still false at this point in history.

## Canonical/overhead cleanup and final freeze — 2026-09-10

Final production cleanup removed the unconsumed `resident_subspace.rs` implementation,
the standalone resident predictor and terminal publish shaders, the obsolete metric
reference shader, the superseded `gpu-terminal` campaign, and canonical `history/`.
Live source/manifest searches found no production consumers for the retired entries.
`ResidentDispatch` remains as the dedicated production helper, and resident DIIS history
has a single production owner with geometry-predictor reuse removed.

Standard `webgpu` and `webgpu,gxtb-audit` production checks finish with zero warnings.
The final maintained gate lists 1,285 tests: 1,281 pass and four existing audits remain
ignored. The serialized partition completes in 50.997 s under its 55 s cap, with a
7.657 s slowest test under the 8 s hard limit; the CPU partition passes 1,116/1,116
in 7.758 s. One immediately preceding full run hit the hard time gate at 8.342 s;
the isolated test then completed in 7.589 s and the unchanged complete rerun passed.
No timeout or test threshold was adjusted.

The cleaned source tree was frozen with build-time source hashing unchanged. Final
binary `target/gpu-native-memory-overhead-freeze-clean` has SHA256
`44fc353c5f5b45edc1e05d4abb7373f18ffd5164217d8f5cb31268eef7e56d9a`;
its source archive has SHA256
`bdefa37768b5ce25f9f616695f4a636091011023d25d90c1ccc654e9141e4b2c`.

A fresh serialized reversed A/B matrix against the immutable canonical baseline covers
GPU and CPU, 792/1024 AO, and runtime-fresh/device-restart/geometry-update. All 12
clean-freeze timing rows improve. GPU changes are -4.95/-6.62/-15.21% at 792 and
-6.70/-8.11/-12.13% at 1024. CPU changes are -10.65/-8.02/-4.10% at 792 and
-11.63/-6.30/-6.03% at 1024. Every variant reproduces its own AB/BA energy-cycle
signature, warm resident measurements allocate no buffers/pipelines/devices, and the
maximum baseline/candidate energy difference is 1.601e-6 Eh against the unchanged
5e-5 Eh large-system gate. Summary hashes are
`412ebe8381b892c4056e0a21ea324f07a51743938cb66cbd6938d4fd55d3e6cc` (GPU) and
`b2ea93f17afd6240d2b97d1e29dd15e5fa5241910b651a818a76c6f4e00cb7e7` (CPU).
The committed compressed evidence surface `overhead-evidence.json.gz` includes both
summaries, the clean-freeze build and maintained records, and all final raw reversed
A/B records; its SHA256 is
`47bb5ec224ca9b8e06bf892adcfc1b3fe19fd307393aeb7b5bffbce54a18ffb5`.

The earlier 40 independent physical observations and 24 exact-prefix trajectory audits
retain provenance to the pre-cleanup `overhead-final` binary. The final clean-freeze
matrix supplies the post-cleanup binary/fixture/energy/performance provenance. Cleanup
did not alter numerical formulas, convergence thresholds, Jacobi budgets, or the
resident policy prohibiting silent CPU fallback.

## 2026-09-12: periodic prepared-owner and static-consumer repair

`benchmarks/periodic-owner-fix-20260912/README.md` records four reproduced defects
and their red/green regressions: non-idempotent canonical-coordinate comparison,
missing periodic TB planes in the fused consumer owner, a singular AES self term,
and stale offdiagonal H0 values after geometry-pool reuse. Prepared graph reuse is
now exact, fused consumers share the GPU-packed static owner, same-atom AES uses
exact zero displacement, and recycled H0 is cleared on device before accumulation.
All solver and physical thresholds remain unchanged.

The three explicit release acceptance tests pass, including 1088-AO repeated
geometry updates and independent canonical checks. Maintained regression passes
175 serialized plus 1118 complementary CPU tests, with seven existing opt-in tests
ignored: serial 51.490 s, slowest 7.038 s, CPU 6.819 s. Five doctests and fifteen
public geometry/state ownership tests pass. The W-only timing fixture now omits
an unused density-only response calculation; its numerical assertions and the
complete density-only case remain intact. Production binaries before/after this
test-only cleanup are byte-identical.

Eight frozen release-LTO reversed CPU/GPU benchmark points pass. Geometry-update
CPU/GPU medians are 2248.792/579.473 ms at 612 AO and 6875.904/1870.900 ms at
1088 AO (3.881x/3.675x). Maximum energy difference is 1.968e-5 Eh; independent
geometry-terminal raw Fock residuals are 3.085e-6 and 2.932e-6. Runtime-fresh GPU
medians are 301.483/1115.743 ms; the 1088-AO trajectory uses nine GPU cycles,
compared with seven in the historical release6 baseline. No steady-SCF improvement
is claimed from that historical comparison.

No repeated CPU one-electron dense rebuild appears in the measured resident logs.
Same-geometry warm runs allocate no buffers, pipelines, or devices. Compact-only
whole-update traffic remains open: the second and third 1088-AO updates still
record about 60.7 MB of host API initialization/upload payload, without per-buffer
attribution in this repair. Full raw timings, RSS, bytes, build/source/binary hashes,
and failed intermediate evidence are retained alongside the report. No commit
was made for this repair.

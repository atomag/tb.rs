# GPU-native precision-aware spectral SCF experiment

## Scope and provenance

The isolated workspace is `target/gpu-precision-20260909`. It starts from HEAD
`916296d3a552ab42557b2cfe90b07406563c0b79` plus 32 GPU-related working-tree files.
`source-origin.json` and `external-inputs.json` record the initial overlays and
compile-time reference inputs. One snapshot-only API compatibility repair restores
`binary_shell_hubbard_derivatives` against the pinned pre-refactor charge module.
The main working tree's concurrent charge refactor is preserved.

`baseline0.json` pins the complete baseline archive and binary. The isolated
baseline reproduces the prior 792/1024-AO energies bitwise and the 20/29 cycle
counts. Subsequent builds archive all source inputs and verify before/after hashes.
The runner's `passed` flag records execution validity; numerical acceptance is a
separate gate and cannot be inferred from convergence alone.

## Falsified hypotheses

The 1024-AO molecular trajectory uses 10-11 Jacobi sweeps per SCF cycle. The
six-sweep synthetic eigenproblem does not predict this molecular workload. Fenced
stage attribution gives approximately 49% spectral, 32% density/base-Fock, 13%
DIIS, and 5% exchange/reductions. Dispatch counts alone do not establish time share.
Fenced times include synchronization and are excluded from performance acceptance.

Raw intra-SCF orbital-basis reuse lowers late Jacobi work to one sweep and lowers
the traced run from 5757 to 3962 ms. It fails the 50-microhartree energy gate:
energy = -10197.061939597712 Eh; independent CPU = -10197.062264197086 Eh.
Full-state reconstruction localizes the failure: electron count 1143.999585262825
versus 1144; maximum metric error 9.965866e-6; same-density energy reconstruction
differs by only about 6.99 microhartree. This variant is rejected.

## Metric-reconditioned orbital reuse

Let C be the approximate complete eigenbasis and S the physical overlap matrix.
Compute E = C^T S C - I, then C_new = C (I - E/2). In exact arithmetic,
C_new^T S C_new - I = -3 E^2/4 + E^3/4. This local polar refinement preserves the
basis span and eliminates first-order metric drift without dividing by spectral
gaps. It is compatible with degenerate clusters because it acts on the whole
metric instead of assigning unique vectors within a degenerate eigenspace.

The recurrence is the first-degree member of the inverse-factor polynomial
refinement family in Habib, Finkelstein and Niklasson, arXiv:2404.19163,
Eqs. 12-15 (rendered page 3). Their paper tests a higher-degree member; our
first-degree specialization and its residual polynomial are stated explicitly.

SC and C^T SC-I use f32 high/low products and compensated accumulation. The
identity subtraction occurs inside the compensated contraction. The final small
correction is added to C with TwoSum. This uses f32 instructions exclusively,
including fused multiply-add; it does not require native f64, tensor cores,
external LAPACK, relaxed SCF thresholds or an energy correction.

Error-free transforms follow Ogita, Rump and Oishi, Accurate Sum and Dot Product,
SIAM J. Sci. Comput. 26 (2005), DOI 10.1137/030601818, Algorithms 3.1 and 3.5
(rendered pages 7-8). An opaque uniform zero XOR preserves the required rounding
boundaries under Metal compilation, matching established project kernels.

An independent dense f64 test covers 1,7,16,17,33,132 dimensions, nonidentity S,
column scaling/shear, tiled boundaries, low-part retention, every output entry,
and every metric entry. The initial metric defect is about 4e-4; one repair
reduces it below 2e-7. The n=1 product is exactly representable and is retained as
an exact-product control; dense cases require nonzero low components.

## Integrated precision route

The main-tree route for 529 through 1024 AOs combines metric-reconditioned orbital
reuse with a compensated Rayleigh projection. Both F B and B^T F B retain the
low product components until their next contraction. The corrected coefficients
feed both density formation and the next orbital frame. This is targeted twofold
f32 arithmetic; projected eigensystems, coefficients and density outputs remain
f32. The local residual polynomial above has a final f32 rounding floor and makes
no global-convergence claim for arbitrary defective frames.

The established spectral route remains active at 528 AOs and below. A 528-AO
trial missed the existing stricter 20-microhartree total-energy gate, so promotion
at that size was withheld. Large-system validation retains the 50-microhartree
CPU energy gate. Improved metric orthogonality does not imply monotonically
smaller absolute CPU/GPU total-energy error; those measurements remain separate.
Neither the physical energy functional nor the SCF stopping thresholds changed.

## Device-controlled Jacobi work

Three tightly packed indirect records describe rotation, tile transformation and
norm work. Parent-gated initialization restores them. The solver control clears
all records on convergence, nonfinite failure or exhausted budget. The retained
sweep budget supplies numerical headroom without launching full workgroups for
its completed remainder. CPU dispatch slots are still encoded. Initialization,
control and sorting remain under the outer SCF schedule. Tests cover failure,
reset and a disabled parent after successful solver completion.

## Restart and geometry ownership

Fresh state starts from X. Explicit host and device restarts can start in an
accepted repaired frame only while the geometry-owned composed graph survives.
A geometry-signature change removes that graph while retaining compatible algebra
storage. Buffer-capacity reuse alone never authorizes initial-frame reuse. The
12-to-16-sweep retry clears density and spectral restart flags. Optional timestamp
instrumentation uses the same numerical basis choice. A standalone spectral API
that accepts X without S rebuilds a cached graph carrying a physical S owner.

## Verification and measurement boundaries

The final main-tree library gate, five doctests and three affected sTDA consumers
pass. Independent dense f64 references cover compensated products, correction,
projectors, exact threefold spectral clusters, 24 successive warm solves and a
same-size metric replacement. The final binary passes complete 792/1024-column
molecular state checks, including evolving device restarts. Default regression
caps and physical tolerances remain unchanged.

Serial reversed A/B measurements separate prepared fresh state, fresh sessions,
frozen restart, evolving device restart and geometry replacement. Both restart
modes use six observations to expose their cycle variation. REPORT.md and the
JSON records retain complete results, short-lifecycle regressions and immutable
provenance. All chemistry families and cross-vendor GPU portability remain outside
these measurements. Rejected variants and their source/binary records are retained.

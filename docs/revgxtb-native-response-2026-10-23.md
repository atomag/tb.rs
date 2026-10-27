# revgxtb: live model-driven native electronic response

Date: 2026-10-23. Implementation: `crates/tb/src/xtb/revgxtb/native_response.rs`.
Tests: `crates/tb/tests/revgxtb_native_response.rs`.
Evidence: `benchmarks/revgxtb-native-response-20261023/`.

## Implemented scope

`NativeOrbitalResponse::prepare` evaluates the actual native g-xTB energy and
physical Fock at an explicitly supplied zero-temperature Slater determinant.
It constructs the coupled occupied-virtual orbital Hessian and makes its
PP/QP/QQ blocks available to `downfold_stable`. There are no training labels,
fitted response coefficients, neural networks, molecular lookup states or
large-basis reference-engine calls in this path.

The complete scalar is owned by `GxtbCalculation::evaluate_cpu_density`.
The complete physical Fock is rebuilt by `cpu_density_fock_evaluator` at each
perturbed density. This includes native charge, multipole, spin, exchange,
current-charge repulsion and revD4 responses. The implementation changes no
production coefficient or default SCF setting.

Only finite real-AO systems, native CPU-f64 execution, and zero-temperature
integer occupations are accepted. Metric consistency, density representation,
per-spin particle counts, duplicate/invalid modes, nonfinite values and work
budgets are checked. The response object borrows its calculation, preventing
geometry replacement while the response is active.

## Physical Hessian and numerical differentiation

With metric-orthonormal molecular orbitals C, integer occupations f, and a real
antisymmetric rotation generator K, use

\[
P=CfC^T,\qquad \delta P=C[K,f]C^T,
\]

\[
g_{ai}=2(f_i-f_a)(C^TFC)_{ai},
\]

\[
(Hx)_{ai}=2(f_i-f_a)
\left(C^T\delta F[\delta P]C+[C^TFC,K]\right)_{ai}.
\]

The moving-orbital commutator is retained along with the full induced Fock.
Mixed-spin Coulomb/XC response is included. Integer occupied-virtual rotations
avoid redundant occupied-occupied gauge directions.

The native density kernel is differentiated numerically with central steps h
and h/2 and Richardson extrapolation. The defaults are h=1e-3 and an absolute
step-change/asymmetry tolerance of 2e-7 Ha/rad^2. Both checks run before any
roundoff symmetrization. These are observed numerical diagnostics, with no
claim of a rigorous uniform error bound or analytic density differentiation.
One anchor Fock plus four Fock evaluations per selected mode is charged.

Provenance: existing `gxtb/root_search/real_stability.rs::Frame::action` and
independent total-energy tests in `gxtb_variational_theory_gate.rs`. The
orbital-gap plus induced-potential structure is also documented in the primary
PySCF `pyscf.soscf.newton_ah.gen_g_hop_rhf/uhf` implementation:
https://pyscf.org/_modules/pyscf/soscf/newton_ah.html . The present code uses the
complete native g-xTB response, with no transfer of PySCF's NLC approximations.

## Counting the same scalar once

The quadratic anchor contains the complete native scalar exactly once.
Schur elimination replaces this local quadratic objective with its reduced
form; it adds no new energy term to the underlying native functional.

For an external one-electron potential V, the only modification is

\[
E_V[P]=E_{g\text{-}xTB}[P]+\sum_\sigma\operatorname{Tr}(P_\sigma V_\sigma),
\qquad F_{V,\sigma}=F_\sigma+V_\sigma.
\]

`trial` applies a number-conserving Cayley rotation and evaluates this full
nonlinear scalar again. It never adds a Schur relaxation energy to that total.
Diagnostic MFX/OFX entries are never summed again over combined exchange.
The stored calculation state is untouched. Candidate charges and multipoles
are refreshed; canonical orbital energies are unset and weighted densities
empty because a trial has no SCF/restart certificate.

`solve_probe` forms the response to a small external field or fragment bias.
Forcing in Q is retained, including the eliminated-space constant. The
stationary linear system is H x=-b, where b is the orbital derivative of
Tr(P V). The relaxed curvature is b^T x. A uniform potential shift cS changes
only the scalar gauge and leaves induced density unchanged.

## Tests on actual native calculations

Final source-aligned integration and regression records are under
`validation-release-v5/`; the passing public API example is under `doctest-v2/`.
These records contain source hashes, commands, stdout and stderr. The four
related suites execute 14 passing tests; one opt-in prepared-kernel benchmark
remains ignored. The additional native-response doctest passes (1/1).
`rustfmt --check` passes for both new Rust files. This is a numerical acceptance
result, with no end-to-end speed claim. Earlier validation and failed doctest
artifacts remain preserved.

LiH uses positions (0,0,0) and (0.1,0.2,3.1) bohr. Water uses the explicitly
asymmetric three-atom fixture in the test source. All references below are
independent evaluations of the same native nonlinear scalar, without external
chemical reference data.

| Check | Observed error |
| --- | ---: |
| LiH Fock gradient versus scalar derivative | 8.88112e-13 Ha/rad |
| LiH Hessian curvature versus scalar derivative | 1.43228e-9 Ha/rad^2 |
| Water Fock gradient versus scalar derivative | 5.52588e-12 Ha/rad |
| Water Hessian curvature versus scalar derivative | 1.26810e-8 Ha/rad^2 |
| Mixed-spin LiH curvature versus scalar derivative | 6.69009e-10 Ha/rad^2 |
| Longitudinal finite-field density derivative | 1.23719e-10, max AO element |
| Transverse finite-field density derivative | 1.53522e-12, max AO element |
| Fragment-bias density derivative | 6.86939e-12, max AO element |

The transverse probe is V=x-(0.1/3.1)z, perpendicular to the LiH bond, in
atomic units; its direction has not been normalized to unit length. It gives
susceptibility 10.7635449244 and essentially zero net atomic charge derivative
(about 1e-14), demonstrating polarization distinct from net charge flow.
The longitudinal z probe gives susceptibility 4.5854831017.

The fragment probe is the Mulliken population operator
W_A=(Pi_A S+S Pi_A)/2, added as lambda W_A. It gives atomic charge derivatives
+3.262101165 and -3.262101165 electrons per Hartree of applied fragment bias.
This is a genuine nonzero interatomic redistribution with conserved total
charge. These numbers are properties of the selected native model/geometry;
they are not high-level accuracy claims.

Finite-field validation fully relaxes the native nonlinear scalar at both
signs of 1e-4 and 5e-5 field amplitudes, with a 2e-12 orbital-gradient threshold.
The central density derivatives converge quadratically and are Richardson
extrapolated. Alternative Schur retained sets reproduce the same response.

The initial one-amplitude check failed at a density derivative error 3.53475e-5.
Tightening reference stationarity left the discrepancy unchanged; halving the
field reduced it to 8.83677e-6, establishing the finite-field truncation source.
No physical error tolerance was loosened. Failed v1/v2 records are retained.
The public example also requires tight SCF convergence because a loosely mixed
stored density can fail the deliberate P=CfC^T consistency check.

## Remaining physical and performance boundary

P and Q currently partition rotations within the native AO space. This
restores the full coupled response of that space after reduction. It supplies
no additional hydrogen p or carbon d virtuals and leaves a fully converged
zero-field native energy unchanged. Genuine basis incompleteness requires a
new model-driven external-space Hamiltonian/kernel and a matched variational
energy; the existing finite native Fock alone does not specify those blocks.

The current provider stores a dense selected-mode Hessian and makes four
native Fock calls per direction. It is a validated correctness path, with no
matrix-free scaling or 40 ms fresh-geometry claim. Analytic density response,
explicit external-AO completion, nuclear derivatives, periodic/thermal
extensions, broad chemistry accuracy and matched-accuracy performance tests
remain separate tasks. No Git commit or default-model promotion was made.

# Source-Derived XsTDA/g-xTB RSH Design

## Decision

Add a separately named experimental `XsTdaGxtb` excitation route. It consumes
the accepted g-xTB single-point result without recomputing or modifying its
orbitals, density, or occupations. The adapter constructs one Cartesian overlap
and electric-dipole integral set from the calculator-owned q-vSZP basis, and the
XsTDA route reuses that set without rebuilding or changing it. The existing
`StdaGxtb` route remains unchanged as the legacy comparison, and the incomplete
native `GxtbTda` route remains unsupported.

The new response is a direct Rust translation of the checked-in `std2`
`-wB97MV` XsTDA TDA path. No residual-derived term, fitted coefficient,
symmetrization, fallback, or legacy K-shift is allowed.

## Scope

The first implementation supports finite, vacuum, restricted closed-shell
g-xTB calculations with integer occupations. This matches the initial neutral
organic valence-absorption experiment and gives one unambiguous source path.
Open-shell, periodic, solvation-response, and custom interaction-response
extensions are out of scope.

The public entry point is `compute_gxtb_xstda_spectrum`. The result method is
`ExcitationMethod::XsTdaGxtb`. The method remains experimental until accuracy
and runtime gates pass, but it is runnable and never falls back to
`StdaGxtb` or `GxtbTda`.

## Source boundaries

The implementation pins four distinct source boundaries:

1. `ref/stda/main.f`, the `-wB97MV` branch, sets the XsTDA RSH response values
   `RSH=0.30`, `RSH_ax=0.15`, and `RSH_beta=0.85`, sets
   `RSH_sub=.true.`, disables K-shift, and sets the configuration-screening
   values `ax=0.51`, `alpha=4.51`, `beta=8.0`.
2. `ref/stda/xstd.f90::two_elec_int`, `two_elec_int_RSH`, and
   `two_elec_int_RSH_SR` define the compact AO density-density kernels
   `U_full[mu,nu]=(mu mu|nu nu)`, the long-range erf kernel, and its
   short-range complement.
3. `ref/stda/stda.f` dispatches `RSH_sub=.true.` to
   `ref/stda/xstd.f90::Xstda_mat_RSH2`, which defines the TDA matrix

       A_ia,jb = delta_ij delta_ab (epsilon_a-epsilon_i)
                 + 2 q_ia^T U_full q_jb
                 - q_ij^T (0.15 U_full + 0.85 U_LR) q_ab,

   with AO product descriptors
   `q_pq[mu]=clow[mu,p] clow[mu,q]`, where
   `clow=S_cart^(1/2) C_cart` in the source Cartesian AO convention.
   Equivalently, the exchange kernel is
   `0.15 U_SR + 1.00 U_LR`; it is not the distinct
   `Xstda_mat_RSH` kernel `0.15 U_SR + 0.85 U_LR`.
4. The checked-in g-xTB implementation independently pins its ground-state
   MFX values at `alpha=0.15`, `omega=0.20`, and `beta=0.85`. The response
   route deliberately does not reuse that `omega`: it translates the separately
   named `std2 -wB97MV` XsTDA preset, whose checked-in source pins
   `alpha=0.15`, `omega=0.30`, and `beta=0.85`. Neither parameter set is
   inferred from spectral residuals, and tests keep the two theories distinct.

Each boundary receives an isolated, non-vacuous test before public wiring.

## Integral kernel

Create an XsTDA-specific pure-Rust translation of the density-density
electron-repulsion routines in `xstd.f90`. It computes exactly the
`(mu mu|nu nu)` subset requested by `two_elec_int*`; this is the checked-in
XsTDA source algorithm, not an additional approximation introduced here.
Contracted Cartesian Gaussian functions use the same q-vSZP shell exponents,
coefficients, Cartesian ordering, and spherical-to-Cartesian coefficient
conversion already used by the g-xTB STDA adapter.

The primitive implementation uses a Hermite-Gaussian Coulomb recurrence and
Boys functions. The long-range kernel uses the source/libcint erf interaction
with `omega=0.30`. The production `-wB97MV` route evaluates `U_full` and
`U_LR`, exactly matching `Xstda_mat_RSH2`; it does not evaluate or substitute
an `U_SR` matrix. The same operator implementation may expose the checked-in
negative-range `two_elec_int_RSH_SR` boundary for isolated source-parity tests,
but that operator is not wired into the `-wB97MV` matrix. The identity
`U_full = U_SR + U_LR` is validation only, not production response wiring.

The coefficient boundary follows `std2` exactly: build the source-ordered
Cartesian overlap, diagonalize it in double precision, form
`S_cart^(1/2) C_cart` in double precision, and only then form `REAL*4` AO
product descriptors. The spherical-to-Cartesian transform, libcint component
ordering, and d/f normalization factors are tested through f shells.

Kernel matrices, AO product descriptors, SGEMV intermediates, SDOT
accumulations, cast orbital-energy gaps, TDA matrix storage, eigenvalues, and
eigenvectors use `f32`, preserving the source `REAL*4` operation boundary and
order. The pure-Rust eigensolver is a single-precision symmetric solver with
the source `SSYEVR` semantics `JOBZ='V'`, `RANGE='V'`, `UPLO='U'`, value
interval `(0, 7 eV]`, and `ABSTOL=1e-6`; it replaces the external LAPACK
implementation but not its precision, root interval, or convergence tolerance.
Frozen std2 matrix and eigenpair fixtures pin the permitted algorithm-level
rounding difference before end-to-end wiring. Final public reporting converts
those results to the repository's `Real` precision.

Only the symmetric upper triangle is evaluated and then mirrored. The source
`two_elec_int*` routines do not screen nonzero primitive quartets, so initial
parity wiring does not apply an integral cutoff or bound. It may skip only
provably exact-zero contributions.

Reference tests cover analytic `(ss|ss)` full- and long-range values,
permutation symmetry, positivity of diagonal density self-interactions, the
`omega -> 0` and large-omega limits, and frozen `libcint` values generated by
the checked-in `std2` source for s, p, d, and f functions.

## Response assembly

Create a focused `xstda_gxtb` module rather than adding another theory branch
inside the already large legacy `tda.rs` implementation.

Configuration selection is also source-owned. The route uses the default
`std2` primary spectral limit of `7 eV`, computes
`deps = 2 * (1 + 0.8 * 0.51) * (7 eV in Hartree)`, takes active occupied MOs
with `epsilon_i > epsilon_LUMO - deps`, and active virtual MOs with
`epsilon_a < epsilon_HOMO + deps`. It forms atom-condensed charges

    q_A(pq) = sum_{mu on A} clow_mu,p clow_mu,q

and screens with the approximate sTDA diagonal

    D_ia = (epsilon_a-epsilon_i)
           - q_ii^T gamma_J q_aa
           + 2 q_ia^T gamma_K q_ia.

Primary CSFs have `D_ia <= 7 eV`; higher active-space CSFs are considered for
the source perturbative selection with `thrp=1e-4` and the default effectively
unbounded `fthr`. For a secondary `k=(i,a)` and primary `j=(j,b)`, the source
coupling and inclusion rule are

    V_kj = 2 q_ia^T gamma_K q_jb - q_ij^T gamma_J q_ab
    sum_j V_kj^2 / (D_k-D_j+1e-10) > 1e-4.

The charge/kernel contractions remain `f32`, while `D`, the perturbative
denominators, individual lowerings after the f32 coupling is promoted, and PT
sums remain `f64`, matching `stda.f`. The screening kernels use `ax=0.51`,
`alpha=4.51`, `beta=8.0`, singlet factor `2.0`, and no K-shift. These
atom-condensed `gamma_J/gamma_K` kernels are used only for selection. The final
AO-space `U_full/U_LR` kernels are separately named and constructed only after
selection for `Xstda_mat_RSH2`.

`ExcitationRequest.nstates` is only a public output cap. It does not truncate
the active orbitals, primary CSFs, perturbative candidates, or final matrix.
The solver first obtains every positive root through `7 eV`, then returns the
lowest `min(nstates, roots_in_range)` states. Thus request size cannot alter a
reported root.

The module:

1. validates the exact g-xTB closed-shell molecular boundary;
2. imports the existing `StdaGroundState` from the accepted single point;
3. builds `S_cart^(1/2) C_cart` once in the exact source Cartesian convention;
4. selects configurations with the complete source `-wB97MV` active-window,
   diagonal-screening, and PT rules, with no K-shift;
5. builds packed/cached AO product descriptors only for selected occupied and
   virtual pairs;
6. forms the reciprocal TDA matrix from the source equation;
7. uses the pinned single-precision symmetric solve and reuses the established
   transition-dipole reporting algebra with the adapter-produced dipoles.

The response caches the final AO-space `q_ia`, `q_ij`, and `q_ab` once.
Selection and final matrix assembly share `clow` but deliberately do not share
kernel matrices: selection owns atom-condensed `gamma_J/gamma_K`, while final
assembly owns AO-space `U_full/U_LR`. No SCC or Fock reconstruction is performed
per transition.

## Correctness and preservation tests

The test sequence is evidence-gated:

1. enum and request-validation tests distinguish `XsTdaGxtb`, `StdaGxtb`, and
   `GxtbTda`;
2. constant tests pin both the screening and final-response parameter sets;
3. integral tests pin the full/LR operators used by `Xstda_mat_RSH2`, plus the
   separately named SR source boundary if it is translated;
4. coefficient-boundary tests pin `S_cart^(1/2) C_cart`, component order, and
   d/f normalization against std2;
5. selection tests pin the 7 eV window, active-MO cutoffs, diagonal screening,
   `thrp=1e-4` PT selection, request-size independence, singlet factors, and
   absent K-shift;
6. a hand-sized matrix test compares factorized assembly with direct nested
   contractions of the `Xstda_mat_RSH2` equation;
7. frozen single-precision matrix/eigenpair tests pin the std2 numerical
   boundary and value-range solve;
8. reciprocity and orbital sign-covariance tests reject index or sign errors;
9. an end-to-end water test proves that the accepted g-xTB coefficients,
   density, and occupations are unchanged, and that one adapter-produced
   dipole set is reused across the call;
10. the public route proves it never invokes the legacy route or K-shift.

## Experimental comparison

Run the frozen C01 naphthalene, C03 tetracene, and H01 coumarin cases already
used by the g-xTB TDA audit. Report the first state with oscillator strength at
least `0.01`, its wavelength, energy, and oscillator strength for:

- experiment;
- unchanged legacy `StdaGxtb`;
- new source-derived `XsTdaGxtb`.

Report the three-case lowest-bright MAE, signed bias, every failed case, and a
root decomposition where useful. The three cases are evaluation data, not fit
data. No result changes the theory constants.

Measure optimized response time after the same accepted g-xTB ground state.
The production target is at most `2x` the current `StdaGxtb` response time.
Integral construction, descriptor construction, matrix assembly, and solve are
timed separately. A runtime failure is reported honestly and does not activate
a fallback.

## Acceptance

The implementation is correct when source constants and equations are pinned,
the TDA matrix is reciprocal, preservation tests pass, legacy behavior is
unchanged, and focused plus crate regression tests pass.

The model is promising only if its frozen experimental errors are reasonable
and it passes the `2x` runtime gate. Correctness does not depend on either
performance outcome, and an unfavorable experiment remains checked in as an
explicit result rather than being tuned away.

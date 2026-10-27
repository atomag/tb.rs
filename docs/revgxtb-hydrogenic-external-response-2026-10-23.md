# revgxtb: model-driven external polarization without a teacher table

Date: 2026-10-23. Scope: isolated one-electron point-Coulomb atoms only.
Implementation: `crates/tb/src/xtb/revgxtb/hydrogenic_sternheimer.rs`.
Independent test: `crates/tb/tests/revgxtb_hydrogenic_sternheimer.rs`.
This opt-in research path changes no g-xTB default, SCF, existing physical
parameter, model fit, periodic functional, or molecular energy.

## Scientific motivation and exact external-space construction

The published g-xTB basis omits p polarization functions on hydrogen.
The current `NativeOrbitalResponse` computes correct physical coupled
curvatures **within its existing AO space**, so those omitted radial/angular
responses cannot appear in its orbital-rotation matrix. An enlarged orbital
space must first be given a consistent Hamiltonian.

The simplest falsification system is a single Coulomb electron with

\[
H=-\tfrac12\nabla^2-Z/r,\quad
\psi_0=(Z^3/\pi)^{1/2}e^{-Zr},\quad E_0=-Z^2/2.
\]

The Dalgarno-Lewis / Sternheimer equation for each Cartesian component is

\[
(H-E_0)\chi_i=r_i\psi_0.
\]

It has the exact normalizable, parity-odd solution

\[
\chi_i=r_i\bigl(Z^{-2}+r/(2Z)\bigr)\psi_0.
\]

The three functions are external p-like response **orbitals**, beyond the
existing 1s space. They encode the complete first-order bound-plus-continuum
dipole response using one radial function per angular axis. This is an exact
single-electron *linear static* statement; it does not imply a complete
many-electron or nonlinear basis.

The analytic physical matrix elements are

\[
\langle\chi_i|\chi_j\rangle=\delta_{ij}\frac{43}{8Z^6},\qquad
\langle 0|r_i|\chi_j\rangle=\delta_{ij}\frac9{4Z^4},\qquad
\langle\chi_i|(H-E_0)|\chi_j\rangle=
\delta_{ij}\frac9{4Z^4}.
\]

For normalized \(u_i=\chi_i/\|\chi_i\|\), the Ritz gap is
\(\Delta=18Z^2/43\). Its difference from the discrete 1s-2p gap is
physical: the response orbital includes multiple spectral states.

With a one-electron external perturbation \(+\mathbf F\cdot\mathbf r\),
the legitimate occupied-to-virtual quadratic model has

\[
H_{ij}^{\rm rot}=2\Delta\delta_{ij},\qquad
g_i^{\rm rot}=2F_i\langle u_i|r_i|0\rangle.
\]

Elimination through the existing `RevGxtbResponse` and
`StableSchurDownfold` gives, without fitted coefficients,

\[
\Delta E^{(2)}=-\frac12\alpha|\mathbf F|^2,\qquad
\alpha=\frac9{2Z^4}\ a_0^3.
\]

The code also diagonalizes the finite-field Hamiltonian within
\(\{\psi_0,u_x,u_y,u_z\}\) analytically, with the stable shift

\[
\Delta E(F)=-\frac{(2d|F|)^2}
{2(\sqrt{\Delta^2+(2d|F|)^2}+\Delta)},\quad
d=\frac{9/(4Z^4)}{\sqrt{43/(8Z^6)}}.
\]

This supports an independent finite-field curvature check with its
finite-amplitude truncation kept explicit. The first-order wavefunction
\(\delta\psi=-\sum_iF_i\chi_i\) is exposed for independent
Schrodinger-operator residual checks.

## Numerical result (release Rust target)

The target's four independent tests cover absent 1s->p response in the
native hydrogen AO table, Schrödinger differential operator residual,
3D isotropic physical stiffness, Schur elimination/reconstruction,
stationarity and finite-field curvature for Z=1,2,3,8, as well as
invalid/soft response domains.

| Z | Analytic alpha (a0^3) | Independent finite-field curvature |
| ---: | ---: | ---: |
| 1 | 4.500000000000 | 4.499999996939 |
| 2 | 0.281250000000 | 0.281250000000 |
| 3 | 0.055555555556 | 0.055555555556 |
| 8 | 0.001098632812 | 0.001098632813 |

All four tests passed with locked/offline release Cargo against the
`target/response-vendor` overlay on the installed macOS Command Line Tools
selected *per process* via `DEVELOPER_DIR`. Exact tolerances were retained.
The first 0.01/0.005 field-pair test exposed expected finite-amplitude
fourth-order error; the corrected run used 0.003/0.0015. Finite-field
relaxation is evaluated directly to avoid cancellation when subtracting
large total atomic energies for larger Z. No tolerances were loosened.

For physical perspective, the hydrogen 1s->2p discrete bound transition
alone yields about 2.959621 a0^3; the full result is 4.5 a0^3.
Using a fitted 4.5 value as a correction coefficient would hide the
external space; here it follows from the differential equation and
physical matrix elements. The method is an exact first-order
model-driven response compression example.

## Boundary preventing an invalid molecular conclusion

The exposed `HydrogenicSternheimer` *does not* add its relaxation to
molecular g-xTB, because g-xTB's finite AO model already includes some
interatomic polarization, charge redistribution and response in EHT,
ACP, TB, exchange and revD4. Summing an isolated-atom polarizability into
the molecular scalar would create an unresolved double-counting problem.
The exact Coulomb atom response does not determine an effective molecular
polarization/CT kernel at another charge, spin or geometry.

Before a molecular promotion, construct the enlarged AO Hamiltonian from
explicit atom-centered kinetic, nuclear-attraction, Coulomb and
exchange/XC response operators in **one energy scalar**; partition the
existing g-xTB response from the new external response and use a
variational matching/subtraction to prevent double counting. The
external AO basis must carry the correct overlap metric, orthogonality,
complete angular multiplets and displacement derivatives. Coulombic
long-range terms require explicit treatment; soft electronic roots remain
variationally active. Validate forces, external-field density change,
charge transfer, non-Li systems, spin and fresh-geometry SCF cost.
A compact Tucker/TT table is an optional factorization of
these *derived operators* after physical error controls are proven.

## Physics provenance

Dalgarno-Lewis, Proc. R. Soc. A 223, 70 (1955);
Cohen and Themelis, J. Chem. Phys. 124, 134106 (2006),
DOI 10.1063/1.2185639 (one-electron inhomogeneous response);
NMSU Atomic Physics chapter 11.5 (analytic Lyman oscillator strengths);
Froitzheim et al. g-xTB main/SI (project-supplied theory and AO
polarization conventions). The implementation's formulas are verified
independently by a differential-operator residual and finite-field energy,
with every value in atomic units.

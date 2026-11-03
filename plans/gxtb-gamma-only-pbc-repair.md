# Gamma-only g-xTB PBC repair

Scope: one real Gamma electronic state, existing parameters and SCF tolerances.
No k-point support, fitted correction, force smoothing, or optimizer workaround.

## Final numerical results — 2026-10-29

The fixed-radius CPU implementation passes the scoped CsCl checks below.
Radii remain fixed through state changes, response upgrades, and optimization.
Invalid cells return an error. Bulk preparation requires explicit radii.

The accepted comparisons use native CPU f64 and the full-spectrum Sygvd option.
The production eigensolver default is unchanged. At a=8.5 bohr and Rd/Rc=19/21
bohr, the measured cell-size changes are:

| Quantity | Atom counts | Change | Limit |
| --- | --- | ---: | ---: |
| Energy | 432 to 686 | 4.87449e-6 Ha/formula | 5e-5 Ha/formula |
| Pressure | 432 to 686 | 3.07852e-8 Ha/bohr^3 | 1e-6 Ha/bohr^3 |
| Isochoric xy curvature | 432 to 686 | 1.67% | 2% |
| Tetragonal curvature | 432 to 686 | 0.617% | 2% |
| Optical curvature | 432 to 686 | 0.170% | 2% |
| Maximum optical force | 432 to 686 | 4.25605e-9 Ha/bohr | 2e-6 Ha/bohr |
| Bulk energy curvature | 686 to 1024 | 0.133% | 2% |

The 432-to-686 bulk-curvature comparison failed at 2.70%. The larger comparison
was required to close that gate. These results do not certify 432-atom bulk
curvature at 2%. The final bulk energy curvatures are 3.041898253 and
3.037860779 Ha/formula for 686 and 1024 atoms.

All five radius comparisons pass at 432 atoms for 19/21 versus 21/23 bohr.
The 432-atom model has a stationary lattice parameter a=8.462994204 bohr,
with pressure -9.90199e-9 Ha/bohr^3. Both independent homogeneous shear
responses, the bulk modulus, and the uniform optical response are positive.
All four halved-step comparisons pass at that geometry.

Verification passes nine Gamma integration tests, four image-filter tests,
and nineteen acceptance-runner tests. Binary and recorded source hashes match.
The DQ/QQ image traversal now removes provably noncontributing translations.
The existing image and pair-work limits remain unchanged.

Full phonon stability, electronic-Hessian stability, and agreement with
experimental crystal data remain unverified. GPU integration and release
acceptance were not performed. Browser CPU and Python integration were checked
in the later stage below. The indexed eigensolver's slow clustered-vector
fallback remains a separate limitation.

Exact inputs, checks, source hashes, and resource measurements are linked from
the [acceptance summary](../benchmarks/gxtb-gamma-truncation-20261029/acceptance-summary.json).
The following sections retain the mathematical derivation and earlier failed
configurations.

## Public interface integration — 2026-10-29

The published Tako and AtomLi builds still used the earlier nearest-image
operator. Their successful optimizations did not test the fixed-radius repair.
The local Python and browser interfaces now accept explicit Rd/Rc values in
angstrom. They convert each radius to bohr once before native preparation.
Periodic requests without radii return an error before SCF. Configuration,
geometry changes, optimization, reset, script export, and job handoff retain
the radii. A rejected native device change preserves the previous CPU state.

An exact CsCl supercell exposed an additional browser defect. The translation
solver called `std::time::Instant::now` for diagnostic timing. Bare WebAssembly
panicked because that clock is unavailable. The solver now uses the existing
`crate::time::Instant`. Native timing and all numerical equations are unchanged.

The local verification passes four Rust interface tests, 22 Python tests,
seven optimized-WASM tests, and 65 settings/script/handoff tests. The actual
Chromium Script and worker path also passes. At 16 atoms and Rd/Rc=6/8 bohr,
the symmetric CsCl maximum force is 7.52e-15 eV/angstrom. A 1e-6 angstrom
displacement gives -2.97e-7 eV/angstrom along the displaced coordinate. Two
full-cell steps reduce energy and preserve cubic symmetry to rounding error.

This small fixture tests integration and continuity. Its radii are not a bulk
accuracy recommendation. The larger-cell acceptance results above retain their
original scope. Metallic Li SCF convergence remains outside this integration
acceptance; a new 16-atom metallic fixture did not converge with default controls.
The Python stress checks use a gapped periodic water fixture and retain the
1e-4 GPa derivative tolerance. No new GPU admission, website deployment, or
PyPI publication was performed.

The artifact hashes and test receipts are recorded in
`tako/docs/releases/gamma-exchange-integration-2026-10-29.json`.

## Mathematical review — 2026-10-29

The candidate removes the nearest-image cusp. Its numerical acceptance applies
to the explicit resolution pairs above. Smoothness alone does not establish
physical accuracy.

The main error in the acceptance reasoning was treating C2 matching as control
of physical error. The Hermite construction matches value, slope, and curvature
at its endpoints. It does not bound any of these quantities inside the interval.
For width w = Rc-Rd, its derivatives contain terms of order gamma(Rd)/w and
gamma(Rd)/w^2. Rejecting negative polynomial values does not bound this distortion.

The CsCl nearest-neighbor distance at a=8.5 bohr is 7.361215932 bohr.
It lies inside the tested interval Rd=6, Rc=8. The actual Cs-Cl tables give
R0=5.433354726 bohr and beta=-0.1954704809 per bohr. For the p-p shell pair:

| Quantity at the nearest-neighbor distance | Molecular radial kernel | Hermite kernel, Rd=6, Rc=8 |
| --- | ---: | ---: |
| gamma, Ha | 0.09231217521 | 0.01903093346 |
| gamma', Ha/bohr | -0.01208829140 | -0.07160794284 |
| gamma'', Ha/bohr^2 | 0.00142963484 | 0.12236609067 |

This interval removes about 79% of the interaction and multiplies its second
radial derivative by about 86. It modifies important neighbors, not only a
distant tail. The other five Cs-Cl shell channels show the same mechanism.
The independent scalar calculation is in `target/gamma-math-review-radial.json`.
It reads the checked-in hardness, averaging, radius, and angular-scale tables.
Its execution limit was 10 seconds; it runs no SCF calculations.

For the existing isochoric shear F(t)=exp(t A), with A_xy=A_yx=1, a CsCl
nearest-neighbor vector obeys r'=+/-2r/3 and r''=8r/9 at t=0. Therefore

    d^2 g(r(t))/dt^2 = (4/9) r^2 g''(r) + (8/9) r g'(r).

For the p-p channel, this radial coefficient changes from -0.04466698 Ha to
+2.47843088 Ha. In the orthogonal exchange limit, the energy weight is negative,
so this change reverses the corresponding shear contribution. This establishes
a concrete mechanism. It does not decompose the complete nonorthogonal,
self-consistent CsCl shear response.

The reviewed four-term Fock contraction and Gamma reduction have no identified
factor or differentiation error. At fixed symmetric density P and overlap S,

    E_x = -1/8 sum_ij gamma_ij [(SP)_ij (PS)_ij + P_ij (SPS)_ij].

Its density derivative gives the existing four contractions. With S=I, it gives
E_x=-1/4 sum_ij gamma_ij P_ij^2. No missing image normalization follows from this
derivation. The implemented coordinate and strain finite differences confirm
derivatives of the chosen approximation. They do not confirm its bulk accuracy.

Interaction truncation and density sampling remain distinct approximations.
For a fixed periodic Hamiltonian, discrete Fourier reconstruction aliases the
density blocks: P_L(R)=sum_T P_infinity(R+T), where T runs over supercell
translations. A finite interaction domain suppresses some repeated coherence.
It does not reconstruct the missing density Fourier components. Changing the
cell and radii together can conceal cancellation between these errors.
For the exponentially decaying molecular kernel, the raw image sum and truncated
construction should share a bulk limit under suitable joint convergence and a
stable electronic branch. The primitive-cell raw-sum failure does not disprove
that limit.

The earlier test named `gamma_truncated_cscl_convergence` only recorded measurements.
It did not compare successive cases against accuracy thresholds. The 54-atom Rd=6,
Rc=8 case reports -0.1418580052 Ha/formula of isochoric curvature and still passes.
At fixed Rd=12, Rc=16, curvature changes from 0.05947601785 to 0.05034313897
Ha/formula between 128 and 250 atoms. This change is about 15%.
Changing the 250-atom radii to Rd=16, Rc=20 gives 0.04711609259 Ha/formula,
another change of about 6.4%. These are unresolved convergence errors.

The exponential shear path correctly preserves volume. Its positive curvature
tests one constrained direction at the tested volume. It does not establish
full cubic stability. Equilibrium pressure, the tetragonal strain direction,
and internal displacement stability remain unverified. Zero forces and cubic
stress symmetry can also occur at an unstable stationary point.

The next mathematical gate must bound the operator error using its density
weights. At fixed P and S, delta E=sum_ij W_ij delta gamma_ij exactly, with W
given by the scalar above. Explicit force and strain errors involve delta g'.
The radial shear error also involves delta g''. Electronic and overlap response
must then be included. This component analysis must precede another default
change or a bulk-accuracy claim. Do not select radii merely because the shear
becomes positive or the lattice constant looks plausible.

## Error bounds and acceptance gates — 2026-10-29

The existing Hermite operator remains the candidate. No replacement switch was
introduced to obtain a preferred shear sign. The new audit diagnostic evaluates
its radial error with the actual restricted or unrestricted density weights.
For symmetric P and S, W=-spin_scale/4 times [(SP)_ij (SP)_ji + P_ij (SPS)_ij].
The spin scale is 1/2 for the total restricted density and one for each
unrestricted channel. Shell-block sums use the same coefficient for all AOs.

The reference is the molecular radial value at each nearest-image distance.
The diagnostic returns the exact frozen-density energy change and triangle
bounds for the radial energy, atomic gradient norms, and deformation derivative.
For symmetric A with spectral norm at most one, F(t)=exp(t A) gives
|r'|<=r and 0<=r''<=2r. Thus the radial curvature change is bounded by
sum_pairs |W| [r^2 |delta g''| + 2r |delta g'|].
These bounds exclude overlap response, electronic relaxation, density sampling,
and the reference image-boundary cusp. They are not bulk error certificates.
Two dense products per density channel are required only when the audit is called.
Production SCF iterations retain their existing matrix products.

Independent Fock-energy, coordinate, strain, and shear calculations verify these
bounds for restricted and unrestricted densities. All nine focused tests pass.
They include energy-to-gradient upgrades, disk restart, geometry-rebuild guards,
and two accepted optimization steps with a changing cell. The final optimizer
energy, forces, and strain agree with fresh preparation using the same radii.

At a=8.5 bohr, the density-weighted radial diagnostics give:

| Atoms | Rd, Rc (bohr) | Energy bound (Ha/formula) | Maximum radial gradient bound (Ha/bohr) | Radial strain-curvature bound (Ha/formula) |
| --- | --- | ---: | ---: | ---: |
| 16 | 6, 8 | 2.09952e-3 | 1.52289e-3 | 1.86909e-1 |
| 128 | 12, 16 | 9.69045e-5 | 7.00033e-5 | 5.66091e-3 |
| 250 | 16, 20 | 4.88458e-6 | 1.99289e-6 | 6.48937e-4 |

The largest energy-change contributions occur at 8.5, 14.0957, and 18.5253 bohr,
respectively. This supports checking larger cells at fixed Rd=16, Rc=20.
It does not establish cell-size convergence.

`benchmarks/gxtb-gamma-truncation-20261029/acceptance.json` fixes the next gates
before the larger-cell comparison. Energy changes must be <=5e-5 Ha/formula.
Pressure changes must be <=1e-6 Ha/bohr^3. Force changes must be <=2e-6 Ha/bohr.
Strain curvature changes must be <=2%, with an absolute floor of 5e-4 Ha/formula.
Optical curvature uses a 2e-5 Ha/bohr^2 absolute floor. The equilibrium pressure
limit is 1e-7 Ha/bohr^3. Thresholds must not be loosened to obtain acceptance.

The new runner keeps each SCF probe, binary checksum, restart checksum, numerical
budget, and result separate. It compares cell size at fixed radii and radii at
fixed cell size. Mechanical checks require both isochoric strain directions,
positive bulk modulus, and restoring optical forces. The known bad 6/8-bohr
fixture is rejected by the radial-error and shear gates. Complete phonon stability
and agreement with experimental crystal data remain outside those checks.

### Larger-cell comparison

The 250-atom cell at a=8.5 bohr passes the selected mechanical checks for both
16/20-bohr and 19/21-bohr radii. The two radius settings pass all five comparison
modes. This result includes the relaxed electronic and overlap response.
It does not establish cell-size convergence.

At fixed Rd=19 and Rc=21 bohr, the 250-to-432-atom comparison gives:

| Quantity | 250 atoms | 432 atoms | Absolute change | Gate |
| --- | ---: | ---: | ---: | --- |
| Energy, Ha/formula | -480.4257118312 | -480.4257316554 | 1.98242e-5 | Pass, <=5e-5 |
| Pressure, Ha/bohr^3 | -8.46670714e-6 | -7.61096774e-6 | 8.55739e-7 | Pass, <=1e-6 |
| Isochoric xy curvature, Ha/formula | 0.04703893090 | 0.05018990480 | 0.00315097390 | Fail, limit 0.00100379810 |

The shear change is 6.28% of the larger result. Positive curvature does not
satisfy the separate convergence requirement. Increasing the radii in the
250-atom cell changes this curvature by only 5.50e-5 Ha/formula.
The observed cell-size sensitivity therefore requires further checks at fixed
radii. No physical acceptance follows from the completed energy and pressure
comparisons.

The 432-atom case passes the radial bounds at 19/21 bohr: energy 1.31991e-6
Ha/formula, maximum atomic gradient 1.07696e-7 Ha/bohr, and strain curvature
4.02714e-4 Ha/formula. Its 16/20-bohr gradient bound is 2.30605e-6 Ha/bohr and
fails the fixed 2e-6 limit. The radii remain independent convergence controls.

The runner now checks binary identity, electronic settings, and perturbation
steps. It rejects identical cells or radii as convergence evidence. Sixteen
runner tests cover rejected data and failed physical gates. The mechanical
assessment also checks cubic stress symmetry. For logarithmic isotropic strain,
it uses B=P+kappa/(9v), with v the volume per formula unit.
The new `step` comparison tests curvature at fixed geometry and radii.
Force values at different displacement amplitudes are not compared directly.
A positive orbital gap is a diagnostic. It does not establish a positive
electronic Hessian. Restart continuation also does not prove electronic-root
stability. Neither claim follows from the selected mechanical checks.

The public CPU API retains fixed radii through energy-to-gradient upgrades,
restart, and geometry replacement. Bulk preparation without explicit radii
returns an error. The CLI exposes `--gxtb-exchange-radii RD_BOHR RC_BOHR`.
GPU bulk execution remains unsupported. No deployment has occurred.

Reports and fixed policy are under
`benchmarks/gxtb-gamma-truncation-20261029/`.
The execution budget uses the recorded single-thread PySCF reference timing.
Each native calculation has a separate 3600-second resource limit.
These execution times are diagnostic measurements, not performance acceptance.

### Large-cell eigensolver limitation

The indexed-solver 686-atom run was stopped after 2143.77 seconds without an
SCF result. Peak RSS was 7,248,805,888 bytes. This was a diagnostic interruption,
not a timing timeout or a numerical failure. A two-second process sample placed
all 1514 active-thread samples in selected eigenvector recovery.
The active branch was `clustered_inverse_iteration_vector`.

That routine can try every coordinate seed, seven shifts, and eight inverse
iterations for each requested eigenvector. Each trial orthogonalizes against
previous cluster vectors. The worst-case work exceeds the simple cubic model.
This source path explains a possible large runtime cost. The short sample does
not measure the complete run's cost distribution.

The acceptance probe now exposes the existing
`ScfOptions.execution.range_i_enabled=false` option through `--full-spectrum`.
This selects the native full-spectrum divide-and-conquer solve. It leaves the
physical model, precision, and SCF thresholds unchanged. Production solver code
and defaults remain unchanged. Reports identify the selected solver policy.
Cell, radius, and stability comparisons reject mixed solver policies.

An independent small-cell check compares both solver policies with the same
compiled program. Energy agrees to printed precision. Pressure differs by
1.50e-16 Ha/bohr^3, optical curvature by 5.70e-10 Ha/bohr^2, and optical forces
by 1.14e-12 Ha/bohr. Solver comparisons use separate numerical-agreement limits.
The curvature limit follows from the derivative limit divided by the step size.
The 250-atom solver comparison also passes. Its energy agrees to printed
precision, and its xy curvature differs by 1.19e-5 Ha/formula.
The full-spectrum 250-to-432-atom curvature difference remains 0.00313903
Ha/formula and fails the same 2% limit. The solver choice does not explain it.

The full-spectrum 686-atom base calculation converges in eleven SCF cycles.
Its returned physical residual is 6.11e-14. The 432-to-686-atom energy difference
is 4.87449e-6 Ha/formula, and the pressure difference is 3.07852e-8 Ha/bohr^3.
Both pass. The 686-atom radial bounds also pass: energy 1.26101e-6 Ha/formula,
maximum gradient 9.56163e-8 Ha/bohr, and curvature 4.08601e-4 Ha/formula.
The 432-to-686-atom xy curvature changes by 0.000836921 Ha/formula, or 1.67%.
That passes the fixed 2% gate. Tetragonal curvature and optical force/curvature
comparisons also pass. Bulk curvature changes from 3.125975859 to 3.041647788
Ha/formula, a 2.70% change. This fails the same 2% gate.
Independent scalar-energy differences reproduce that discrepancy. Their
finite-step differences from analytic curvature are 0.000381 and 0.000251
Ha/formula, much smaller than the 0.084328 cell-size change.
These failed resolution pairs remain recorded. The later 686-to-1024 scalar
energy comparison closes the bulk-convergence gate at the larger resolution.

At fixed 19/21-bohr radii, pressure Newton and secant steps locate the 432-atom
equilibrium at a=8.462994204 bohr. The final pressure is -9.90199e-9 Ha/bohr^3,
within the fixed 1e-7 limit. All selected equilibrium mechanical checks pass.
All four halved-step comparisons pass. The xy and tetragonal curvatures are
0.090364615 and 0.825975692 Ha/formula. The bulk modulus is 0.000601022265
Ha/bohr^3. The optical curvature is 0.00311814987 Ha/bohr^2 per formula unit.
These geometry steps change no model parameters.
Optical checks compare both mean and maximum forces and reject force nonuniformity
above the existing force tolerance.

All five 432-atom radius comparisons also pass for 19/21 versus 21/23 bohr.
The remaining bulk cell-size check now uses scalar energies for 686 and 1024
atoms. Each geometry is an independent energy calculation with the unchanged
3600-second execution limit and identical SCF thresholds. The central energy
curvature is [E(+h)+E(-h)-2E(0)]/h^2 at h=0.001. This avoids force products
that are unnecessary for the remaining scalar check. The same estimator and
compiled program apply to both cell sizes. Three additional tests verify the
estimator, sign convention, and rejection of incompatible or unconverged data.
The full mechanical proof and experimental model-transferability questions
remain outside the measured panel.

### DQ/QQ image-work correction

The first 1024-atom energy points reached the existing DQ/QQ image/pair guard.
The guard estimated 729 images and 382,579,200 unordered pair checks. The
repetition helper would return 343 images, including many that cannot contribute.
The physical cutoff and all resource limits remain unchanged.

Let D be the diagonal length of the atomic bounding box. Every atomic separation
has norm at most D. Therefore |T| > Rcut+D implies |Rj-Ri+T| > Rcut for every
pair. The image producer now applies this bound before the pair traversal.
It uses the existing bounded lattice helper and a conservative rounding margin.
The helper preserves retained-image order. Removed terms and their geometry
derivatives are zero outside the physical support, so no bounding-radius
derivative is required.

The 1024-atom case retains 81 images and performs 42,508,800 candidate pair
checks. The generation limit remains 2,000,000 images. The pair-work limit
remains 200,000,000 and now applies to the retained traversal. A denser test
cell still exceeds that limit and is rejected. Cached pair-tensor storage
keeps the same quadratic shape. No wall-time speedup is claimed from these
concurrent accuracy checks.

Four focused tests pass: exact contributing-image lists for cubic, skew,
elongated, and unwrapped geometries; resource admission and rejection;
nonzero DQ/QQ coordinate and strain finite differences; and a contribution
within one floating-point step of the cutoff boundary. The nine Gamma tests
also pass after this change. Independent review found no remaining blocking
issue in the bound or resource accounting.

The initial scalar-energy 686-atom curvature agrees with the earlier energy
differences by 3.41e-7 Ha/formula. All three 686-atom scalar energies remain
identical after the image filter. Fresh 686- and 1024-atom points use the same
repaired binary. Their bulk-curvature change is 0.133%, below the unchanged 2%
limit. Their energy and pressure changes also pass the fixed limits.
The 1024-atom points each converge in fourteen SCF cycles. Their diagnostic
execution times are 1192 to 1218 seconds, within the unchanged 3600-second limit.
Peak process RSS is 12.24 to 12.81 GiB. These concurrent measurements do not
establish an isolated performance comparison.

1. Restore the released periodic BO contract in the shared coefficient/derivative
   owner. Provenance: `gxtb_bocorr_periodic_kmatrix`, captured x64
   `get_bocorr_kmatrix -> get_gbocorr_3d` zero-result branch. Check bulk zero
   coefficients/derivatives and retain the molecular branch unchanged.
2. Establish a Gamma-only MFX coefficient from SI149 with SI153 unchanged.
   The rendered SI pp.75–77 specify the radial kernel, energy and Fock but do
   not specify nearest-image selection or periodic nuclear gradients. Compare
   a converged lattice-periodized coefficient against explicit image enumeration
   and test its effect on the full Gamma SCF before any production selection.
   A smooth scalar alone does not establish a physically acceptable extension.
3. Require CsCl coordinate continuity, cubic stress symmetry, coordinate and
   strain finite differences, skew-cell wrapping invariance and molecular limit.
   Run through ordinary `Gxtb::prepare`, with no sampled APIs.
4. Check Gamma energy-volume trends, stability and preparation/runtime costs.
   Compare identical builds and physical settings; the earlier sampled CsCl
   minimum is not a Gamma accuracy reference.
5. Integrate an accepted functional consistently across callers/backends. Keep
   unsupported paths explicit; deploy only after the physical release gates pass.

Starting evidence: default nearest-image exchange has a fixed-density CsCl
gradient jump 1.2525433e-4 Ha/Bohr at h=1e-6 Bohr. The full released observation
is approximately +/-0.01316 eV/Angstrom at +/-1e-8 Angstrom. These are different
fixtures. Gamma BO development dispatch differs from the captured release inputs.

## Executed evidence — 2026-10-28

The shared periodic BO owner now returns the captured zero coefficient and zero
coordinate/strain response. A nonvacuous test verifies installation in the dense
exchange scales and unchanged nonzero molecular BO. This restores the requested
released-build contract; it is not a derivation of a new periodic BO model.

The lattice MFX candidate remains test-only and is **rejected for production**.
Ordinary `Gxtb::default().prepare` with one real Gamma density gives:

| Cubic CsCl a (bohr) | Candidate total energy (Ha) | Each diagonal strain derivative (Ha) |
| --- | --- | --- |
| 8.0 | -502.786557252081 | 23.5981059192 |
| 8.5 | -498.922310326486 | 18.9059590378 |
| 9.0 | -495.886547153329 | see candidate log |

The 6.900010098752 Ha energy rise on expansion and large compression drive are
incompatible with accepting this as the primitive-CsCl repair. Smoothness is not
acceptance. These data alone do not reject the lattice sum as a Gamma quadrature
of the extended screened model; its finite-cell error must be distinguished from
the model's converged bulk behavior (see the source-based proposal below).
The numerical implementation itself passes independent integer-cube enumeration
(24 versus 28 shells in each integer direction), a four-index SI153 Fock
contraction, density finite differences, skew-cell wrapping of coefficient,
gradient and strain, and the exact dilute molecular limit. Primitive coordinate
and strain FD error is 9.16e-11. Full SCF force and xx strain FD pass 2e-6.
The fixed-density force difference decreases by tenfold per tenfold displacement,
from 1.39946e-8 to 1.39946e-11 Ha/bohr. Full SCF gradients similarly approach zero.
These checks reject an image enumeration or dense-contraction implementation bug
as the explanation for this candidate's volume behavior in the tested fixtures.

The default remains nearest-image MFX. With the BO correction, its full Gamma
SCF gradients at a=8.5 bohr are +/-1.41066e-4, +/-1.33867e-4, and +/-1.33147e-4
Ha/bohr at displacements 1e-3, 1e-4 and 1e-5 bohr. The continuity release gate
correctly fails. At the exactly centered a=8.0 and 8.5 cells, forces and shear
stress vanish numerically and the diagonal stresses agree. Exact-center cubic
symmetry alone is therefore insufficient to diagnose relaxation shear.

A full Gamma SCF symmetric xy-shear sequence now reproduces a stress cusp too.
For strains +/-1e-3, +/-1e-4, +/-1e-5, +/-1e-6, the derivatives with respect to
that scalar strain are +/-0.0019713065, +/-0.0012150896, +/-0.0011394721,
and +/-0.0011319103 Ha. Opposite-strain energies agree to printed precision.
The jump remains finite while centered stress is cubic. This identifies a
nonsmooth shear direction in the default functional, without claiming it is
the entire cause of the released relaxation trajectory. The explicit gate
fails as intended; see `target/gamma-shear-validation.log`.

Logs: `target/gamma-lattice-candidate.log` (initial candidate),
`target/gamma-functional-validation.log` (3 passed / 1 expected default failure).
The latter predates the corrected DEFAULT versus LATTICE_CANDIDATE log labels;
its first CsCl section is the default, identified by its test name.

Source constraint: `benchmarks/gxtb-cpu-gamma-20261009/exchange-reference.md`
records a zero-filling `get_gmulliken_3d` upstream boundary but no top-level
periodic execution establishing it as a supported physical model. Neither that
stub nor SI149/153 specifies an accepted replacement interaction domain. Do not
zero MFX, fit a normalization, or install a smooth nearest-image interpolation
to make these tests pass. The next functional needs an independently justified
Gamma interaction domain and matching scalar/Fock/geometry derivation.

No MFX production switch, GPU admission, deployment, physical lattice accuracy
claim, or performance acceptance has occurred.

Final focused regression: `target/gamma-bo-molecular-regression.log`, 5 passed,
0 failed. Includes the released curated water KFOCK reference, MgO inversion,
periodic BO/molecular isolation, exchange derivatives/finite limit, and candidate
shear continuity. The candidate shear derivative approaches zero linearly but
has negative curvature: at +/-1e-4, dE/dshear is -/+0.0038953831 Ha. This linear
deformation has det(F)=1-h^2, so its curvature includes hydrostatic work and
cannot by itself establish a constant-volume shear instability. The subsequent
isochoric check below supplies that distinction. No tolerances were loosened.

Remaining blocker: a justified Gamma-only exchange interaction-domain model.
The nearest-image default has coordinate and shear cusps; the unnormalized
periodized finite radial kernel has unacceptable volume and shear behavior.
The available g-xTB SI and static binary evidence do not select a validated third
construction. The periodic DFTB source below supplies a candidate construction,
whose adaptation to g-xTB remains unvalidated. This task is incomplete; do not
report the periodic repair as implemented or infer physical acceptance from the
passing consistency checks.

## Theory, source-based proposal and cost — 2026-10-28

The previous suggestion that keeping explicit cell indices would necessarily
fix the raw Gamma lattice sum was too strong. Let A[R] be a real reciprocal AO
block from cell 0 to R. Using the current restricted density convention, the
Mulliken scalar before Gamma reduction is

    E_x/cell = -1/8 sum_(R,mu,nu) gamma[R]_(mu,nu)
                 { (SP)[R]_(mu,nu) (PS)[R]_(mu,nu)
                   + P[R]_(mu,nu) (SPS)[R]_(mu,nu) },
    (AB)[R] = sum_T A[T] B[R-T].

The existing audit `translation_functional::evaluate` implements this scalar
and its density, overlap and kernel adjoints. It preserves the molecular
runtime convention instead of choosing between the discrepant printed SI151
and SI153 prefactors. At one Gamma point, the inverse quadrature is
P[R]=P_Gamma for every R. Then SP[R]=S_Gamma P_Gamma and
SPS[R]=S_Gamma P_Gamma S_Gamma; the scalar reduces exactly to the existing
dense four-term expression with gamma_bar=sum_R gamma[R]. This is not a
missing normalization factor. Explicit cell indices alone will reproduce it.

In the orthogonal limit, E_x/cell=-1/4 sum_(R,mu,nu)
gamma[R]_(mu,nu) |P[R]_(mu,nu)|^2. A small-cell Gamma quadrature repeats
coherence at every replica. With the captured exponentially decaying radial
kernel this sum is finite, but can be very large. In the regime where many
images contribute, a channel's sum is approximately
4*pi/V * integral_0^infinity r^2 gamma(r) dr. The resulting negative exchange
term can drive compression. This is a mechanism, not a quantitative partition
of the observed total CsCl pressure; fixed-density component isolation and
supercell convergence are still required. The molecular g-xTB parameters'
bulk transferability remains unresolved.

The nearest-image default replaces this by gamma(min_R distance). At a face,
the two one-sided distance derivatives differ. Unless the radial derivative or
its energy weight vanishes, the energy has a cusp. Tie averaging only assigns
a center value. This is an implementation-level domain approximation and does
not follow from Gamma-only electronic sampling.

### Source that supplies a Gamma-only algorithm

T. van der Heide et al., Phys. Rev. Materials 7, 063802 (2023),
https://doi.org/10.1103/PhysRevMaterials.7.063802,
https://arxiv.org/html/2302.12771, Sec. III B and Appendix B, Eqs. 62-66:
truncate the interaction, pre-sum its images, and evaluate Gamma exchange with
the same four dense matrix terms. Its DFTB delta-density and radial kernel are
not g-xTB's: retain g-xTB's full valence density, shell parameters, molecular
kernel, onsite terms, and pinned runtime spin factors.

DFTB+ source inspected at commit 811d3a9e134d8ef3d162672902c8d0a47cace12f:
https://github.com/dftbplus/dftbplus/blob/811d3a9e134d8ef3d162672902c8d0a47cace12f/src/dftbp/dftb/hybridxc.F90
Relevant routines: updateCoords_gamma, getCamGammaGSum,
getLrTruncatedAndDampedGammaValue, getdLrTruncatedAndDampedGammaValue, poly5zero.
The latter constructs the unique degree-five Hermite polynomial matching
value/first/second derivatives at Rd and zero value/first/second derivatives at
Rc. The source provides an algorithmic precedent, not g-xTB physical validation
or permission to import DFTB's parameters/reference-density convention.

Proposed g-xTB interaction:

    g_ab(r;Rd,Rc) = gamma_ab(r),                 r <= Rd
                   Hermite5(gamma,gamma',gamma'' at Rd; 0,0,0 at Rc), Rd<r<Rc
                   0,                           r >= Rc
    gamma_bar_ab = sum_T g_ab(|R_a-R_b+T|;Rd,Rc).

Both radii are explicit fixed numerical controls for a geometry optimization,
with 0<Rd<Rc<0.5*min_(T!=0)|T| throughout the admitted cell range. Do not silently
reset Rc from the instantaneous shortest lattice vector during optimization;
that changes the functional and introduces an extra, potentially nonsmooth
cell derivative. A fixed cutoff is checked against every new cell. If its domain
becomes invalid, report it explicitly and require a new convergence setup.

Inside the supported domain there is at most one nonzero image per endpoint
pair. At any nearest-image tie, both radii are outside Rc, so the coefficient
and its first two derivatives are zero. This removes the branch cusp by a
defined interaction operator. It does not average forces. A hard cutoff alone
would create a new discontinuity and is unsuitable.

Implement value/first/second radial derivatives in the shared molecular kernel
owner, precompute Hermite coefficients per shell pair, and build the periodic
coefficient plus its adjoint response in `exchange/periodic.rs`. Keep the dense
Fock algebra. For fixed radii the explicit response is the usual radial term
sum_(ab,T) W_ab g'_ab(r) v/r, and strain term
sum_(ab,T) W_ab g'_ab(r) (v tensor v)/r. Add existing overlap, Pulay, descriptor
and other-model responses through their current owners. No k-point API required.

This changes finite-cell periodic physics and must be treated as an explicitly
converged approximation. At CsCl a=8.5 bohr, R_nn=sqrt(3)*a/2=7.3612 bohr,
whereas the primitive-cell safe cutoff is below 4.25 bohr. It would remove every
Cs-Cl MFX endpoint coupling. Therefore primitive-cell smoothness is not accuracy
acceptance. A 2x2x2 real Gamma supercell permits Rc<8.5 bohr and can include
the nearest unlike neighbors, but is only a starting convergence case. Increase
cell size, Rd and Rc together and require per-formula energy, forces, pressure
and constant-volume shear convergence. Do not tune radii to a desired lattice.

### Cost model, not measured acceptance

Let N be AO count, M shell count, I the number of candidate images searched per
pair, and K the SCF iteration count. At fixed N, cached coefficients preserve
the same O(N^3) dense SCF work and O(N^2) matrix memory. Building coefficients
and contracting their geometry adjoints is O(M^2 I) with a simple bounded
image enumeration; atom-pair geometry is shared across shells. With the above
cutoff bound there is at most one retained image per pair. Polynomial
evaluation adds constant work only in the boundary interval. Streaming the
adjoint avoids storing all coordinate derivatives. No added dense GEMM per SCF
iteration is required. Changes in K and end-to-end timing must be measured.

For an explicitly replicated cell with m times as many atoms/AOs, dense matrix
memory scales approximately as m^2 and dense products/diagonalization as m^3.
CsCl 2x2x2: 16 atoms, m=8, factors 64 (matrix storage) and 512 (cubic work).
CsCl 3x3x3: 54 atoms, m=27, factors 729 and 19683. These are arithmetic scaling
ratios, not wall-clock forecasts or required final sizes. Existing overhead and
hardware efficiency affect actual timings. Accuracy-driven supercell size can
dominate the cost even when the coefficient change is inexpensive.

### Pressure-corrected shear evidence

New opt-in `gamma_lattice_candidate_cscl_isochoric_shear` uses
F(t)=exp(t A), A_xy=A_yx=1 and all other entries zero. det(F)=1 exactly;
the tensor contraction uses dF/dt * F^-1. At h=1e-4 the candidate derivatives
are -/+1.14191237e-4 Ha, corresponding to curvature -1.14191237 Ha, while
the earlier linear path gave -38.9538307 Ha. The difference equals twice the
center diagonal deformation derivative (2*18.9059590 Ha) to numerical accuracy.
The negative curvature persists at fixed volume, but most of the earlier
magnitude was pressure work. This is at a non-equilibrium volume, not an
equilibrium elastic constant. Log: `target/gamma-isochoric-shear.log`, 1 passed.

Next implementation should be a test-only truncated-kernel candidate with
explicit Rd/Rc. Acceptance requires independent indexed scalar/Fock checks,
boundary and wrapping continuity, analytic coordinate/strain derivatives,
Gamma supercell/radius convergence, stable CsCl energy-volume and isochoric
shear behavior, unchanged molecular references, then measured preparation,
SCF and response costs. None of those new candidate acceptance claims is made
here, and the default MFX remains unchanged.

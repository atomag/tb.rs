# g-xTB exchange diagnosis from theory and source

## Finding

A reference executable is unnecessary for this diagnosis. The current raw Gamma
exchange approximation repeats the finite-cell density coherently over an
infinite interaction lattice. This creates a large self-image alias term and
an artificial preference for p-shell occupation. This is a demonstrated
finite-sampling/physical-approximation failure, distinct from a proven typo in
the dense multiplication or image multiplicity.

The new tests are in `crates/tb/tests/gxtb_exchange_theory.rs`. Three mathematical
characterization tests pass. An opt-in exact localized-band physical gate fails
by 15.0826706063 Ha per carbon atom in the specified orthogonal limiting model.
No production Hamiltonian coefficient or kernel is changed in this audit.

## Source chain

`exchange/periodic.rs::mfx` sums gamma(R) over all images to construct a single
shell-pair coefficient. `exchange/kernel/handoff.rs` lines 570-586 installs this
coefficient in `gxtb_kfock_default_parameter_table`. Its lines 638-695 lower the
AO coefficients into the density plane. The dense MFX formula is implemented in
`exchange/mulliken.rs::mfx_fock_matrix_compact` (line 1337), and the combined
exchange uses the same parameter table through `exchange/kernel/dense_fock.rs`.
All source paths are relative to `crates/tb/src/xtb/gxtb/`.

The finite shell-diagonal and image-summed coefficients are physically distinct.
For example, the graphite p coefficient is 0.2334688252 Ha centrally and
14.6034514698 Ha after image summation. Its extra image term is 14.3699826446 Ha.
The s-shell image term is only 0.7126879617 Ha. Lithium has image terms of
0.2120838440 Ha for s and 18.2577925560 Ha for p.

## Analytic localized-band test

Take the orthogonal tight-binding limit S=I and a spin-summed density P.
Equation 153 gives F_MFX=-gamma o P/2, and E_MFX=Tr(P F_MFX)/2.
Consequently E_MFX=-sum_ab gamma_ab |P_ab|^2/4.

For an exactly localized occupied band in the infinite crystal,
P_ab(R)=p_a delta_ab delta_R0. Its exchange per cell contains gamma_aa(0) only.
At raw Gamma sampling the inverse discrete transform repeats P coherently over
supercell translations. With the infinite image-summed interaction, the extra
energy per cell is exactly

    delta E_alias = -1/4 sum_a p_a^2 sum_(L != 0) gamma_aa(L).

This term exists before any SCF iterations. It vanishes only after sufficient
sampling or a justified locality/finite-size treatment of the exchange.
The test uses the actual Li/C kernel coefficients and verifies the scalar
identity against the implemented MFX matrix formula to 1e-11 Ha.

Two neutral carbon densities are compared: occupations (s,p1,p2,p3)=(2,2,0,0)
and (0,2,2,0), in the orthogonal limiting model. Both are valid spin-summed
Slater densities with four electrons per atom. Their additional alias energies
are -15.0826706063 and -28.7399652892 Ha/atom. The extra image-induced s-to-p
promotion bias is therefore -13.6572946829 Ha/atom. This number is an MFX-only
limiting-model diagnostic, not an actual graphite promotion energy.

For lithium, the spin-unpolarized ensemble densities (1,0,0,0) and (0,1,0,0)
give an additional s-to-p bias of -4.5114271780 Ha/atom. Particle counts and Pauli
occupation bounds remain valid; conserving electrons does not prevent this
energetic error.

The local curvature of the alias term with respect to an orbital occupation is
-Delta gamma_aa/2. Large p-shell coefficients therefore reward concentrated
p occupation. This supplies a direct mechanism consistent with the saved
lower graphite state having essentially empty s orbitals and approximately
(1,2,1) p occupations per carbon. The saved primitive LiC6 state has about
0.0286 Lowdin s electrons on Li and about 4.389 p electrons. These saved
population observations are evidence of shell redistribution; the limiting
test alone does not prove the complete self-consistent bulk ground state.

## What the image-convolution check excludes

An independent three-cell, two-AO, nonorthogonal test evaluates every translation
index in SP and SPS using explicit circular convolution, then assembles all four
Eq.153 terms. It agrees with the dense supercell MFX formula to
5.5511151231e-17. The oracle never calls the dense multiplication to form its
image convolutions.

Thus folding is valid for the tested finite Born-von Karman algebra. A blanket
claim that image summation before the MFX contraction is always an indexing
error would be false. The physical failure comes from treating the resulting
coherent finite-grid density as an adequate infinite-crystal density. The new
check covers MFX; it does not prove all charge-dependent onsite/RI/BO terms of
combined KFOCK.

The earlier coherent replication tests likewise check a stated representation
identity. They do not establish localized-band accuracy or convergence of the
physical phase energies.

## Screening contract inconsistency

The rendered SI equation 149 on page 75 uses

    gamma(R) = [alpha+(1-alpha) erf(omega R)] / [R+exp(-beta R)/U],
    beta = k1+k2 R0.

The accompanying prose describes exponentially decreasing screening, and page
76 names a long-range exchange contribution. That intended asymptote is
R gamma(R) -> 1 when the screening length vanishes at large R.

The actual recovered defaults use k1=-0.2960502355 and
k2=+0.018511538388678535. For the C-C and Li-Li reference radii, beta is
-0.1942428843 and -0.1664311435 Bohr^-1. With the implemented minus sign,
exp(-beta R)/U grows; gamma instead tends to U exp(-|beta| R), and
R gamma(R) -> 0. The compiled tests give R gamma(100 Bohr)=1.03157e-6 for C
and 1.77760e-5 for Li.

This is a paper-intent versus recovered-parameter contract conflict. Existing
static-source recovery explicitly records the negative parameter convention;
see `docs/gxtb-cpu-gamma-exchange-populations-2026-10-09.md` lines 121-145.
The printed formula accepts negative beta, so these facts alone do not prove
which literal is a transcription error. The parameter mapping, published
model version, and intended physical asymptote must be reconciled before a
sign change. Making gamma Coulomb-like while retaining the current unweighted
Gamma image sum would make that sum divergent in three dimensions.

The same rendered SI has a factor discrepancy between indexed and symmetric
matrix exchange formulas. Density/spin normalization must be derived explicitly;
copying one printed coefficient is insufficient. The present limit test states
its spin-summed SI153 convention throughout.

## Consequences for the voltage

The saved full phase decomposition attributes -1457.195892 V of the primitive
-1478.047093 V overall result to KFOCK, including -1262.577250 V from image
coefficients. The new analytic test explains a mechanism by which the coarse
exchange objective can produce wrong shells, charge transfer, and large root
energy separations. A lower stationary root can exploit that objective more
strongly; smaller SCF residuals do not remove the alias term.

The separately repaired DQ/QQ electrostatics contribute only -0.132144 V at the
saved fixed primitive densities. Their repair does not remove the exchange
problem. No new relaxed phase or voltage calculation was run in this audit.

## Required repair

The immediate physical target is a defined Gamma exchange locality or finite-size
scheme, derived at the orbital-pair interaction level. A minimum-image or
Wigner-Seitz-truncated construction is a possible CPU-only route; another is
explicit real-space density blocks with verified decay and convolution. These
choices need their own variational energy/Fock, force/strain and convergence
contracts. They must be tested against the exact localized-band limit, finite
molecular limit, image-origin covariance, exchange bilinear symmetry and the
appropriate spin normalization. Full physical combined-KFOCK acceptance also
needs its onsite and charge response terms in the same derivation.

Simply subtracting all image energies, dividing by the number of cells, flipping
the screening sign, or clamping Li charge would change the model without solving
that derivation. Likewise, small relative tail error of the kernel sum certifies
summation accuracy only; it does not bound the coherent-density sampling error.

The order is: fix or define the exchange finite-size/locality treatment and
resolve its asymptote contract; qualify the resulting electronic roots; then
relax structures/cells and converge reaction-energy differences. A reference
binary is optional for these mathematical acceptance tests.

## Evidence and execution

Logs and command manifests: `benchmarks/gxtb-theory-audit-20261010/`.
`theory-controls.json`: Cargo exit 0; three tests pass.
`localized-band-gate.json`: Cargo exit 101; the declared physical limit fails.
`theory-evidence.json`: compact results and source SHA-256 values.
The test source SHA-256 is
`d9da8abf8aecebe84e25265e890b5cf87bf33fd44cdbbdd88b94d32d421be59b`.

Primary paper inputs: checked-in g-xTB SI PDF SHA-256
`a148c1ff2cdb90882bcffb54e4e447d0a3cdb6e13845236797805f763ef083d0`,
rendered pages 75-77; Tymczak et al., J. Chem. Phys. 122, 124105 (2005),
DOI 10.1063/1.1869470, periodic exchange and MIC Gamma construction;
Wang, Lewis and Valeev, J. Chem. Phys. 153, 124116 (2020),
DOI 10.1063/5.0016856, periodic image-resolved exchange.

No native executable, experimental fitting, production code change, complete
workspace test claim or admitted voltage prediction is part of this audit.

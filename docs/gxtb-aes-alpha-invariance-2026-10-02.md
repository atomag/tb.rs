# Physical g-xTB AES reciprocal-rank correction (2026-10-02)

## Defect

At the saved stalled LiC6 geometry, the default Ewald parameter search changes
from alpha=0.3125 to 0.21875 on a positive isotropic strain as small as 6.25e-6.
Wigner-Seitz image membership is unchanged. With identical frozen charges,
dipoles, and quadrupoles, the AES energy jumps by about 0.008922 Hartree, driving
an approximately 0.006725-Hartree SCF total-energy jump. This is a scalar-kernel
defect, not selection of a lower electronic root.

The inherited reciprocal charge-dipole (SD) matrix contained an extra factor of
two. The charge-quadrupole (SQ) matrix had the wrong sign and factor. The
dipole-dipole (DD) coefficient was correct. These coefficients matched the
checked-in historical tblite scalar code, so agreement with that implementation
did not establish the physical Ewald invariant.

## Source and conventions

Primary Ewald source, visually inspected as a rendered PDF:
[Stamm et al., arXiv:1805.10363v2, Eqs. (6)-(7), printed pages 6-7](https://arxiv.org/pdf/1805.10363).
Its reciprocal multipole operator is
M0 + 2*pi*i*M1.m - (2*pi)^2*M2:mm.
Use G=2*pi*m and alpha_paper=alpha_native^2.

Primary g-xTB source, visually inspected as a rendered PDF:
[Official supporting information](https://www.cambridge.org/engage/api-gateway/coe/assets/orp/resource/item/68555709c1cb1ecda0061157/original/supporting-information.pdf).
Relevant printed pages:
- 58, Eq. (110): first and second derivatives of 1/r
- 59, Eq. (113b): traceless quadrupole definition
- 61, Eq. (116): multipole energy contractions
- 62, Eq. (117): damping and long-range limits k3/k5

The browser source was not hashed; no byte identity with the repository PDF is
claimed. Native direct-kernel conventions are additionally pinned by
`ref/tblite/src/tblite/coulomb/multipole.f90:646-695` and the Rust direct helper.
They define B_alpha=erfc(alpha*r)/r and the differential operators

- SD = -gradient B_alpha
- DD = -Hessian B_alpha
- SQ = Hessian B_alpha / 3

The full nonzero-G scalar is
K_alpha=(4*pi/V) sum exp(-G^2/(4*alpha^2))*cos(G.r)/G^2.
Applying the same operators gives spectral coefficients

- SD: +G*sin(G.r), once
- DD: +G*G*cos(G.r)
- SQ: -G*G*cos(G.r)/3

The code uses a full positive/negative reciprocal grid, not a half-grid.
The existing ordered SD/SQ and half-weighted DD energy contractions are preserved.
The native periodic matrix displacement is source minus target. No global dipole
sign or moment convention is changed.

The self matrices are already correct:
DD=-4*alpha^3/(3*sqrt(pi))*I and SQ=+4*alpha^3/(9*sqrt(pi))*I.
Alpha-independent volume/surface constants are a separate boundary convention;
they cannot cancel an alpha-dependent error and are unchanged by this patch.

## Implementation scope

- `coulomb/multipole.rs`: new physical g-xTB reciprocal wrapper, selected by the
  existing Variational convention, scales only nonzero-G SD by 1/2 and SQ by -1/3
- The physical matrix builder receives the caller's convention
- Both weighted and rank-resolved Cartesian/stress reciprocal derivative owners
  apply the same rank factors
- `gxtb/multipole/electrostatics.rs` forwards the existing explicit convention
- Historical released and GFN2 scalar helpers are preserved
- The GPU owner mirrors the same physical spectral correction and retains its
  explicit historical mode

Physical g-xTB real/reciprocal support uses a 1e-12 convergence criterion.
The historical/GFN2 criterion remains unchanged. The convention-aware geometry
owner is used by CPU scalar/derivative paths and resident GPU geometry sources.
No Ewald alpha is frozen, no SCF threshold or iteration limit is loosened, and no
physical temperature is changed.

## Independent regression evidence

`coulomb/multipole_alpha_tests.rs` contains two nonignored independent checks:

1. Fixed skew-cell pair and self terms at alpha=0.21875 and 0.3125, using large
   symmetric direct and reciprocal boxes. Enlarging both boxes verifies that
   omitted tails do not explain the result.
2. Finite differences of an independently summed scalar reciprocal Coulomb
   potential verify SD, DD, and SQ separately, with their packed off-diagonal
   quadrupole multiplicities.

Before correction:
- SD alpha dependence: maximum 0.020719149133068243
- SQ alpha dependence: maximum 0.011145028083749248
- DD alpha dependence: at most 2.78e-17
- Enlarging the support changed nothing at reported precision

After correction:
- Pair alpha dependence: at most 5.56e-17
- Self alpha dependence: at most 4.69e-17
- Support-expansion difference: at most 8.48e-21
- Independent reciprocal scalar derivative test passes

CPU command:
```text
cargo test --locked --offline --config 'source.vendored-sources.directory="target/response-vendor"' -j1 --release -p tb --features periodic-tests --lib periodic_multipole -- --nocapture --test-threads=1
```

Result: 2 selected tests passed. The built CPU test executable also passed all
26 `coulomb::multipole::tblite_impl::tests::` cases and all 15
`xtb::gxtb::multipole::electrostatics::tests::` cases, including existing
finite-difference and released-boundary checks. These are focused gates, not a
full-suite or material-stability claim.

## Finite-support convergence

The coefficient-only correction left a 3.75e-9-Hartree fixed-moment AES jump at
the saved LiC6 alpha transition because the inherited support criterion was
approximately 1.5e-6. Tightening only the physical Ewald domain criterion to 1e-12
removes that numerical boundary.

A third nonignored test,
`physical_gxtb_ewald_support_converges_across_alpha_switch`, uses the actual saved
LiC6 lattice, crosses its automatic alpha transition, compares the physical
domain against a stricter 1e-15 domain, and proves that the historical loose
domain is detectably inaccurate. Alpha selection itself is unchanged.
The final Ewald-filtered CPU run selected 8 tests and all passed; the broader
26+15 AES tests also passed after this change.

## Material verification

Pre-fix material evidence:
`benchmarks/gxtb-stress-consistency-20261002/cold-scf-strain-frozen-ledger.json`.
All prior LiC6 SCF branch energies are pre-correction measurements and must not
be used as references for the corrected physical kernel.

Final native material evidence:
`benchmarks/gxtb-stress-consistency-20261002/final-aes-strain-frozen-ledger.json`.

Across isotropic h=2.5e-5 down to 7.8125e-7, the frozen AES energy second difference
shrinks quadratically from -3.6942e-11 to -3.6061e-14 Hartree, instead of approaching
a finite jump. Its secant is stable to about 2.5e-11 Hartree. The total energy can
still contain the separately investigated revD4 cutoff discontinuities.

The saved-geometry default cold SCF now converges in 126 cycles at unchanged
0-K/250-cycle/1e-11-Hartree/1e-9 settings, with a three-cycle fresh restart at
identical energy. The dedicated nonignored LiC6 regression passes, 0.91 seconds.

Final thermal diagnostic executable:
`benchmarks/gxtb-stress-consistency-20261002/bin/1fa360a89d230b7e/gxtb_thermal_controlled`,
SHA-256 `1fa360a89d230b7e838f871eb6f42c71652029ace01b5a32d64421a2002807c9`.

GPU end-to-end checks, other SCF initial conditions, optimization, and material
stability remain separate gates owned by their respective investigations.
A correct scalar kernel does not guarantee a global electronic ground state
or structural stability.

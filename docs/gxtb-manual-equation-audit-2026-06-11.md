# g-xTB Manual Equation Audit

Date: 2026-06-11

This note is a manual correction pass over the hard-to-read equations in the
g-xTB supporting information. The PDF text extraction is useful for section
boundaries, but several equations lose structure. For the equations below, I
rendered the relevant SI pages with `lit screenshot` and read the page images
directly. OCR output is not used.

The durable parsed/corrected paper artifact is
`papers/gxtb-supporting-information.manual-parse.md`. This `docs/` file keeps
the implementation-facing audit and mismatch commentary.

Rendered page images are under `tmp/gxtb_si_equation_pages/`:

- `page_17.png`: SI Eq. 15 component list and Eq. 17 basis expansion context.
- `page_19.png`: SCF/DIIS full-Fock-matrix requirement and gradient Eq. 23.
- `page_21.png`: q-vSZP Eqs. 26-28.
- `page_22.png`: g-xTB-specific q-vSZP adaptation for H0.
- `page_30.png`: internal CN Eq. 47.
- `page_33.png`: repulsion Eqs. 52-53.
- `page_34.png`: repulsion Eqs. 54-56.
- `page_37.png`: EHT/ACP reference one-electron operator Eq. 62.
- `page_38.png`: H0 Eq. 64.
- `page_39.png`: H0 Eqs. 65-67.
- `page_42.png`: ACP/ECP energy Eq. 75c.
- `page_43.png`: ACP Eqs. 78-80.
- `page_76.png`: MFX Eqs. 150-152.
- `page_77.png`: dense Fock matrix Eq. 153.
- `page_79.png`: OFX Eqs. 155-156.

A second no-OCR image check rendered the relevant SI pages with PyMuPDF under
`tmp/pdfs/gxtb_equation_check/`. It confirmed the notes below directly from PDF
page images, not parser output.

Fresh check on 2026-06-11: I re-rendered the saved PDFs in `papers/` with
Poppler `pdftoppm` into `tmp/pdfs/rendered_equation_audit_2026_06_11/` and read
the page images directly. This pass covered the g-xTB main paper, g-xTB SI,
q-vSZP paper, and EEQBC paper/SI pages used by the current Rust
implementation. Text extraction was used only to locate pages.
The fresh render set includes `gxtb_paper/page-08.png`, which verifies the
main-paper Eq. 6 energy-component split against the SI Eq. 15 component list.

Additional visual recheck on 2026-06-11: I rendered the critical pages again
with Poppler into `tmp/pdfs/equation_visual_recheck_2026_06_11/` and inspected
the PNGs directly. This was explicitly a no-OCR/no-parser equation check. The
rechecked pages were g-xTB SI pages 21, 30, 33, 34, 37-39, 42-43, the q-vSZP
paper pages 3-5, and the EEQBC paper/SI pages used by `eeqbc2025`.

## Corrected Manual Transcription

### Eq. 15: Total g-xTB Energy Components

The total g-xTB energy is not a GFN-style SCC-only expression. The paper's
component list includes:

```text
E_g-xTB =
  E_incr
  + E_rep
  + E_EHT
  + E_ACP
  + E^(1)
  + E^(2)
  + E_AES
  + E_spin
  + E^(3)
  + E^(4)
  + E_lr,MFX
  + E_OFX
  + E_revD4
```

The important implementation consequence from SI Sec. 1.1.4 is that g-xTB uses
Roothaan-Hall equations and SCF over the full Fock matrix. The paper explicitly
rules out a pure atomic/shell-charge SCC loop because non-local Fock exchange is
density-matrix based.

### Eqs. 26-28: q-vSZP

The q-vSZP contracted AO is a linear combination of primitives with an
atom-local effective charge:

```text
phi_{k,Ai}(zeta_k, qeff_Ai) =
    sum_{lambda in k} c_{lambda,Ai}(qeff_Ai) * chi_{lambda,A}(zeta_{lambda,A})
```

The contraction coefficient is linear in the effective charge:

```text
c_{lambda,Ai}(qeff_Ai) = c0_{lambda,A} + c1_{lambda,A} * qeff_Ai
```

The manually read Eq. 28 is:

```text
qeff_Ai(q_Ai, CN_Ai) =
    k0_A * (q_Ai + k1_A * q_Ai^2)
  + k2_A * sqrt(CN_Ai)
  + k3_A * CN_Ai * q_Ai^EEQBC
```

The no-OCR visual recheck confirms the same plus quadratic term in g-xTB SI
Eq. 28 and in the standalone q-vSZP paper Eq. 3. The ARM64 `cgto_update` and
`get_qeff` probes show the executable helper receives charge and CN separately
and computes the same `CN * q` cross term. The open
`ref/qvSZP/src/write_output.f90` implementation and the binary helper both use
the standalone q-vSZP numerical details, `q - k1*q^2` and
`sqrt(CN + 1e-12) - 1e-6`; production Rust follows that source/binary behavior.
This is a printed-paper/source-binary mismatch, not a text-parser artifact.

The same page states that g-xTB uses EEQBC-predicted partial charges for
`q_Ai`. That means the production pre-SCF builder should derive q-vSZP charges
from solved EEQBC charges; caller-injected q-vSZP charges should remain a
diagnostic/reducer interface.

### H0-Adapted q-vSZP

The SI adaptation paragraph says g-xTB:

- removes first- and second-row polarization functions for H, He, B, C, N, O,
  F, and Ne;
- scales the q-vSZP exponents for the H0 construction;
- scales `k0`, `k2`, and `k3` for the H0 construction;
- leaves the adapted parameters environment-independent, so they introduce no
  extra analytical-gradient terms.

Rust is aligned with this shape: normal and H0-adapted q-vSZP basis lowering are
separate, H0 exponent scaling and shell-prefix removal are table-driven, and the
coefficient callback formula is recovered. The water production path now also
reproduces the binary normal/H0 qeff router state, and the water H0-addition
gate is strict at `3.0e-12 Eh`.

### Eq. 47: Internal CN

The rendered page prints the Hamiltonian-construction CN as:

```text
CN_A = 1/2 * sum_{A != B} (1 + erf(k^CN * (R_AB - R_AB^cov) / R_AB^cov))
```

The closed `mctc_ncoord` object and current Rust use the opposite sign,
equivalent to `erf(-k^CN * (R_AB - R_AB^cov) / R_AB^cov)`, so the count
decreases with increasing distance. Keep this as an explicit paper/binary audit
item; do not silently switch the production channel without a binary fixture or
paper erratum resolving the sign.

### Sec. 1.4: CN Channels

The rendered SI Sec. 1.4 says one g-xTB calculation uses four different CN
parametrizations:

- q-vSZP basis CN;
- EEQBC charge-model CN;
- DFT-revD4 CN;
- an internal CN for repulsion, H0, first/second-order TB, and MFX.

Rust has the right storage shape in `GxtbCoordinationNumbers`. EEQBC, finite
q-vSZP, internal H0/TB/repulsion/MFX, and D4S-rev CN channels are currently
produced internally for the non-gradient prepared path. q-vSZP/internal/D4S-rev
gradient and broad PBC derivative policy remain future work.

### EEQBC Paper/SI Cross-Check

The current EEQBC implementation follows `ref/multicharge`. The rendered
EEQBC paper/SI check confirmed these implemented pieces:

```text
A_ii = 1 + C_ii * (eta_i + 2 * gamma_ii / sqrt(pi))
A_ij = C_ij * erf(gamma_ij * r_ij) / r_ij

b_i = sum_j C_ij * (chi_j + psi_j)

chi_i = -chi_i^0 + k_CNchi,i * CN_i + k_qchi,i * q_i^loc
eta_i = eta_i^0 + k_eta,i * q_i^loc
a_i = a_i^0 * (1 - k_a * CN_i / (CN_i^avg)^k_norm)
```

For the bond-capacity matrix, the freshly rendered main EEQBC paper Eq. 15
visibly prints the pair capacity without a half factor. The rendered SI
derivative Eq. 30 and `ref/multicharge`, however, both carry the half factor in
the pair capacity:

```text
Cpair_ij = 1/2 * sqrt(xi_i * xi_j)
          * (1 + erf(-k_BC * (r_ij - R_ij^vdW) / R_ij^vdW))
```

Rust's `eeqbc_bond_capacity` uses this `0.5 * sqrt(...) * (1 + erf(...))`
form and is aligned with the source implementation and SI derivative
normalization. Treat the missing half in the main-paper Eq. 15 render as an
apparent paper/source inconsistency, not a Rust simplification.

### Eqs. 52-56: Repulsion

The repulsion energy is:

```text
E_rep = 1/2 * sum_{A != B} Z_A^eff * Z_B^eff * f_rep(R_AB)
```

The manually read effective nuclear charge formula is:

```text
Z_A^eff(q_A^EEQBC) =
    Z_A^eff,0 * (1 - k_A^q * q_A^EEQBC + k_A^(q,2) * (q_A^EEQBC)^2)
```

This confirms the second paper/binary tension. The current decompiled binary
slice and default Rust table route use:

```text
Z_A^eff = Z_A^eff,0 * (1 - rep_q_A * q_A^EEQBC)
```

Rust now exposes both forms through `GxtbRepulsionChargeLaw`: the
symbol/decompile-backed default is `DecompiledLinear`, while `Eq53Quadratic`
implements the full paper expression and its `dZeff/dq` potential derivative
for a future real `kq,2` table. The x64 static archive and ARM64 parity dylib
currently expose `pa_rep_q` but no `pa_rep_q2` symbol/table, so the default
g-xTB parameter route must stay linear until that parameter source is recovered.
This is now a checked extractor invariant:
`scripts/extract_gxtb_xtb_tables.py::audit_repulsion_quadratic_charge_symbols`
requires the linear `pa_rep_q` symbol and records that no `pa_rep_q2` /
`pa_rep_kq2` candidate exists in the current x64 archive.

The rendered SI also confirms the kernel and alpha shape:

```text
f_rep(R_AB) =
  (1
   + (k_A^pen,1 + k_B^pen,1) / (2 * R_AB)
   + k^pen,2 / R_AB^2
   + k^pen,3 / R_AB^3
   + k^pen,4 / R_AB^4)
  * exp(-alpha_AB * (R_AB + R_AB^0)^k_exp)

alpha_AB = alpha_A * alpha_B / (alpha_A + alpha_B)
alpha_A(CN_A) = alpha_A^0 * (1 + k_A^CN * sqrt(CN_A))
```

The visual recheck confirms Eq. 54 is a single-exponential paper kernel. The
Rust path has the decompiled binary variant of this non-gradient kernel and
charge potential, including the extra second exponential branch recovered from
the executable. Keep that branch classified as a binary extension to the
printed SI. Water component fixtures now gate the isolated binary repulsion
energy and charge potential, and the public SCF energy boundary keeps the live
repulsion scalar diagnostic-only because the released binary stdout does not add
that scalar to printed electronic/total energies.

### Eqs. 62-67: H0/EHT and ACP as One-Electron Terms

Eq. 62 writes the reference one-electron operator as a Hadamard trace with the
density matrix and approximates it as:

```text
Tr(H0 o P) ~= E_EHT + E_ACP
```

Eq. 63 is:

```text
E_EHT = Tr(H_EHT o P)
```

For offsite entries, Eq. 64 is the extended-Hueckel form:

```text
H_EHT_mu,nu =
    1/2 * (kW_lA + kW_lB)
  * 1/2 * (H_lA + H_lB)
  * Pi_lA,lB(R_AB)
  * S_sc_mu,nu
```

The shell level and shell polynomial are:

```text
H_lA = h_lA - k_lA^(H0,CN) * CN_A

Pi_lA,lB(R_AB) = pi_lA(R_AB) * pi_lB(R_AB)

pi_lA(R_AB) =
    1 + k_A^shp * k_lA^(shp,l) * R_AB / R_AB^cov
```

This confirms the H0 polynomial paper/binary mismatch. The printed SI shows a
first-order shell polynomial. The closed binary H0 object has a wider
three-slot contract: a zero square-root slot plus non-zero linear and
quadratic-distance slots (`shpoly2`, `shpoly4`). Rust should continue to follow
the binary object for parity and document it as a closed implementation
extension to Eq. 67.

The current H0 blocker is no longer `hscale`, `get_rad`, `shpoly2`,
`shpoly4`, `diat_trafo`, ordinary overlap, or final writeback. With probed H0
qeffs injected, Rust reproduces the binary O-H/H-H source blocks. Production
pre-SCF now also reproduces the binary water normal/H0 qeff state and feeds the
H0 source-state basis. The active H0-addition gate subtracts the captured
preexisting binary base matrix and passes at `3.0e-12 Eh` after recovering the
binary-compatible H0 covalent-radius scale from the runtime object/writeback
probe.

### Eqs. 78-80: ACP

The rendered ACP page confirms:

```text
H_ACP = sum_r (S_ACP_mu,r)^T * S_ACP_r,nu
```

with one auxiliary Gaussian projector:

```text
<theta_A,l,m| = c_A,l^ACP * exp(-xi_A,l^ACP * r^2) * <Y_lm|
```

and CN-dependent coefficient:

```text
c_A,l^ACP =
    c_A,l^(ACP,0) * (1 + k^(ACP,CN) * CN_A / CN_A^avg)
```

Rust implements this local operator with real extracted tables. `H_ACP` is now
assembled with `H_EHT` into a paper-level `H_EHT + H_ACP` one-electron matrix;
the remaining alignment gap is an external binary fixture for the combined
matrix/energy contribution.

### Eqs. 151-159: Dense MFX/OFX Boundary

The MFX energy and Fock matrix are density-matrix expressions, not atom/shell
potential expressions:

```text
E_lr,MFX = 1/2 * Tr(F_MFX o P)
```

The rendered Eq. 153 explicitly uses dense matrix products:

```text
F_FX = -1/8 * (
    [gamma o (S * P)] * S
  + gamma o (S * P * S)
  + S * (gamma o P) * S
  + S * [(P * S) o gamma]
)
```

Eq. 155/156 for OFX also depends on the dual-density matrix:

```text
P_tilde_mu,nu =
    1/2 * (sum_xi P_mu,xi * S_xi,nu + sum_xi S_mu,xi * P_xi,nu)
```

2026-06-30 recovery status:

- Eq. 153 MFX Fock assembly is wired as the dense paper boundary, and the
  `get_kfock` source-family helper now exposes `P*S`, `S*P`, `Ptilde`,
  `0.5*S*P*S`, and `P` explicitly.
- Eq. 153 `gamma o P` source production is recovered through the density plane
  and AO-expanded gamma. It does not consume or retune the Eq. 155 table.
- Eq. 155 `Lambda0` remains the paper onsite-FX table source for Eq. 159 unless
  producer evidence proves a separate transformation. The water call-2 live
  onsite-FX `x6` payload is AO-shaped but is not equal to `alpha*Lambda0`. The
  2026-07-01 x86 wrapper evidence classifies it as `get_onsite_kmatrix_ ->
  get_gons_` output `cache+0x1a0`, built from fixed `Lambda0`, alpha,
  `pg_fock_kq`, and a charge-channel shell-charge scaling source.
- The recovered runtime source construction is
  `alpha*Lambda0*(1 - pg_fock_kq*q_shell)` with the companion
  `-alpha*Lambda0*pg_fock_kq` derivative field entering the Eq. 159 producer
  family. This is now exposed through
  `gxtb_ofx_eq155_charge_scaled_lambda_fields` and the explicit dense replay
  constructor `GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges`; the x86
  address is retained only as evidence metadata, not as the public descriptor
  name.
- Tensor-level `get_gons` construction is now recovered through
  `gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges`. It returns the
  Eq. 155 live Lambda tensor, the Eq. 159 negative charge-derivative tensor, and
  both normalized `l > 0` outputs in the one-center layout. K-Fock consumes the
  live Lambda tensor from this recovered producer.
- Live SCC shell charges now reach the dense-Fock runtime through
  `DenseFockInput`, and the default combined dense exchange object refreshes
  its zero-scaled K-Fock Eq.155/159 one-center tensor from `wfn.qsh[0]`.
- Onsite-RI/BO source replay and the post-cluster3 dense handoff are now exposed
  through `GxtbKfockDenseFock::replay_for_density`: the state names the
  `P*S`/`0.5*S*P*S`/`P` source families, table-backed BO and onsite-RI/FX
  tensors, the recovered pre-line-3220 product source, the line-3220/3244 loop
  entry, and the post-cluster3 AO-cache mutation used for the final cache.
- The full source-producer product-source AO-cache boundary is now wired through
  `GxtbKfockDenseReplayForDensity`: the Eq. 153/159 source-family planes and the
  recovered product source are carried together, and the water call-2 fixture
  proves the product source equals the owner recovered from the binary AO-cache
  loop entry.
- The recovered `get_kfock` Hadamard branch remains gated with
  `GXTB_KFOCK_HADAMARD_GATE = 0.0` until molecular Fock replay reproduces the
  released binary from paper/binary algorithm evidence. The remaining target is
  not a Lambda0 retune or cached-output repair.

This is why g-xTB needs a dense density-matrix-dependent Fock contribution hook
before MFX/OFX can be implemented faithfully. The existing `InteractionType`
atom/shell potential path is useful for SCC-like terms, but it is not the right
boundary for exchange.

## Current Implementation Mismatches

1. **q-vSZP/H0 source-state alignment.** The paper and recovered helper both
   carry the `CN * q` cross term, and production water pre-SCF now reproduces
   the binary normal/H0 qeff state. The water H0-addition gate now also passes
   at `3.0e-12 Eh`.
2. **Repulsion Eq. 53 mismatch.** The paper has a quadratic EEQBC-charge term;
   the recovered binary slice is linear. Audit x64 repulsion before changing
   production Rust.
3. **H0 Eq. 67 paper/binary extension.** The paper prints a first-order shell
   polynomial; the binary H0 object carries square-root, linear, and quadratic
   slots, with the base square-root slot zero for g-xTB.
4. **H0 strict water matrix parity is closed for the addition fixture.** Injected
   H0 qeffs reproduce source blocks, production pre-SCF computes the current
   water qeff state, and the base-subtracted H0-addition gate is active at
   `3.0e-12 Eh`. The next one-electron blocker is a binary fixture for
   combined `H_EHT + H_ACP`.
5. **D4S-rev CN producer is no longer the missing piece.** The state boundary
   separates the four CN channels and now produces D4S-rev CN for the
   non-gradient prepared path. The remaining D4S-rev question is public SCF
   energy wiring, not CN construction. The 2026-07-01
   `--dispersion none --no-gradient` comparison still leaves large molecular
   electronic/total residuals after removing public `ErevD4`, and the
   released-binary fixed-density component comparison shows exact core
   increment plus negligible D4 deltas. Treat the next recovery as an
   electronic/Fock parity problem, not a D4S-rev formula problem.
6. **Pre-SCF charge ownership is transitional.** Production q-vSZP `q_A` should
   come from solved EEQBC charges. Caller-injected q-vSZP charges are useful
   only for probes and reducer fixtures.
7. **ACP is local-equation aligned and one-electron wired, but not binary-gated.**
   `xtb::acp` matches the local ACP form and `GxtbModel` now exposes
   `H_EHT + H_ACP`; the next missing piece is a binary fixture for the combined
   matrix/energy.
8. **Dense exchange needs new SCF plumbing.** MFX/OFX cannot be faithfully
   represented as only atom/shell potentials.

## Historical Progress Snapshot Toward g-xTB

This section records the implementation state as of 2026-06-11. It is kept for
equation-audit provenance, not as the current project status. For the active
recovery target, see `docs/gxtb-implementation-tracker.md` and
`crates/tblite/docs/gxtb_gap_recovery.md`; the current source has a public
g-xTB calculator and prepared SCF runtime wiring, while the remaining leading
gap is public molecular default parity and promotion of already-recovered
component branches into default SCF.

Implemented with real references:

- local papers and rendered SI equation pages;
- x64/ARM64 binary fixture and decompile workflow;
- EEQBC2025 finite and 3D periodic charge solve from `ref/multicharge`;
- q-vSZP table parsing from `ref/qvSZP/q-vSZP_basis/basisq_gxtb`,
  standalone `ref/qvSZP` scaling, finite `ncoord_basq` CN, normalization,
  normal `BasisSet` lowering, H0-adapted lowering, and binary callback-state
  probes;
- non-gradient g-xTB repulsion kernel, energy, and charge potential from
  decompiled binary semantics;
- g-xTB H0 parameter accessors, object layout, diatomic-frame scaled overlap,
  and writeback evidence;
- ACP table parsing, local operator, and `H_EHT + H_ACP` one-electron assembly;
- `GxtbModel`, `GxtbModelCache`, and `GxtbPreScfState` as the current
  pre-SCF/component boundary.

Not runnable yet on 2026-06-11 (historical):

- no public `CalculatorBuilder::gxtb`;
- no binary fixture for combined `H_EHT + H_ACP`;
- no first/second-order TB, dense exchange, self-consistent D4S-rev, or
  gradients.

## Historical Recommended Sequence

This sequence is superseded by the current recovery trackers. It is retained
only to explain the original implementation order.

1. Gate the combined `H_EHT + H_ACP` matrix and energy against a binary fixture.
2. Keep q-vSZP formula and basis work source-backed by `ref/qvSZP`; use
   decompile/runtime probes only for closed H0 source-state/scalar details.
3. Keep `GxtbPreScfState` as the producer boundary: solve EEQBC, compute the
   q-vSZP and internal CN channels, derive q-vSZP charges from EEQBC, keep
   D4S-rev explicit for now, and route repulsion/H0/TB through the internal CN
   channel.
4. Close the repulsion Eq. 53 and CN Eq. 47 sign audits, then add isolated
   binary parity fixtures for repulsion energy/potential.
5. Implement shell populations and first/second-order TB. These establish the
   SCC backbone used by later terms.
7. Add the dense Fock contribution hook before implementing MFX/OFX.
8. Add anisotropic electrostatics, spin, third/fourth-order TB, self-consistent
   D4S-rev, and gradients after the one-electron and first SCC layers are
   parity-gated.

# g-xTB released-binary gap recovery notes

## 2026-07-09 — electronic-only dynamic source boundary and KFOCK/OFX audit

Status: the named electronic dynamic split now reconstructs the assembled
fixed-density electronic AO Fock by construction and by regression test:

```text
F_assembled,electronic = F_shell + F_AES + F_exchange + F_spin
```

The previous fixed-density comparison called the full live SCC Fock update with
calculator-owned non-electronic atom-potential hooks still active.  Those hooks
include charge-dependent repulsion, D4S-rev dispersion potentials, stabilizers,
interactions, and external-field archaeology.  They are useful for full total
energy assembly, but they are not part of the SI Eq.15 electronic dynamic-Fock
surface.  The new default excludes them from
`xtb_gxtb_fixed_density_electronic_matrices`; the old full-live source mix is
available only with
`TB_GXTB_FIXED_DENSITY_INCLUDE_CLASSICAL_DYNAMIC=1`.

Post-repair split-vs-assembled relative Frobenius errors using released
`xtbrestart` density are numerical noise:

```text
water        5.496e-16
methane      4.264e-16
water+       2.484e-16 / 3.090e-16
hydroxyl     4.278e-16 / 2.149e-16
```

This closes the bookkeeping target for the electronic dynamic split.  It does
not close binary AO-Fock parity; released-Molden AO-Fock residuals remain
`O(10^-1)`.

KFOCK/OFX audit against SI Eqs.155-159: the released binary exposes
`tblite_exchange_fock_mp_get_kfock_` and the `.a`, `.V`, `.A` variants call
BLAS dense kernels, `onsite_fx_symv`, `onsite_fx_hadamard_add`,
`shell_hadamard_add`, `atom_hadamard_add`, and `onsite_ri_hadamard_add`.
Therefore `get_kfock` is not proven to be just the current OFX replay from
SI Eq.155 / Eq.156 / Eq.159.  Variant scans reject both simple additive KFOCK
and universal OFX replacement: KFOCK improves open-shell cases but damages
closed-shell water and methane.  KFOCK remains gated/default-zero until the
missing source-state gate or replacement projector is recovered.

Remaining theory targets after this repair:

* KFOCK/OFX source ownership from SI Eqs.155-159: prove whether binary KFOCK is
  a gated source state, an onsite/same-center replacement projector, or a branch
  not present in the current replay.
* Binary AO-Fock parity is still `O(10^-1)` relative.  With the dynamic split
  now clean, resume term-local binary parity rather than subtracting residuals
  into H0/ACP.
* Shell-electrostatic SI Eq.89 / Eq.105 source-state lowering remains a likely
  contributor to binary dynamic residuals, but it no longer explains the
  split-vs-assembled bookkeeping residual.
* H0/EHT SI Eq.64 and ACP SI Eqs.75,78,80 remain source-local one-electron
  targets; do not promote residual-derived corrections while dynamic parity is
  still contaminated.


## 2026-07-09 — live dynamic source ownership repair

Status: the term-local dynamic split now follows the same live source ownership as
the production fixed-density Fock builder for two previously contaminated
channels.

1. The one-center local shell residual is scaled by the same runtime gate used
   by `GxtbShellTbRuntime::add_potential_into`.  The previous component split
   included the local residual AO Fock even when the live closed-shell runtime
   scale was zero.  Algebraically, if the live runtime owns `\lambda L`, the old
   split owned `L`, leaving a bookkeeping error `(1-\lambda)L`; the recovered
   split owns `\lambda L`.

2. The default g-xTB AES matrix component uses the binary/live `setvsdq` plus
   `addanisotropich1` callsite, matching `update_scc_potential_for_fock`. The
   q-vSZP adjoint temporarily selects the established SCC AES lowering on its
   own validation surface because the global-origin H1 basis derivative is not
   yet recovered. That limitation does not alter the live Fock or the
   fixed-density dynamic split.

Fixed-density split reconstruction is reported explicitly as the
`split_delta_vs_assembled_dynamic` source-boundary residual. The following
candidate-scale scan is retained as archaeology, not as a production-default
claim:

```text
water        4.009e-3
methane      1.682e-2
water+       1.600e-3 / 1.803e-3
hydroxyl     1.827e-3 / 1.237e-3
```

The scan is close to the requested `1e-3` bookkeeping target for the open-shell
cases but not clean for methane or water. The actual binary AO-Fock relative
residual remains `O(10^-1)`, so the next target is still source recovery, not
H0/ACP residual fitting.

Remaining theory targets after this repair:

* SI Eq.89 / Eq.105 source-state lowering for the still-unmatched shell
  channels, especially methane's closed-shell split residual.
* SI Eqs.155-159 OFX/KFOCK ownership: `get_kfock` is real in the binary but is
  still not proven as an additive default term over the current OFX branch.
* SI Sec.1.11.2 AES ownership: DQ/QQ scalar terms from SI Eqs.107-117 remain
  energy-side only unless binary evidence proves a nonzero Fock branch.
* H0/EHT SI Eq.64 and ACP SI Eqs.75/78/80 remain source-proven for captured
  fixtures but must not absorb the current dynamic residual.


## Recovered electronic subtotal assembly

The released `tblite_scf_iterator_mp_get_electronic_energy_` subtotal is now
represented explicitly in the Rust SCF energy path.  Binary reverse and the
upstream iterator source agree on this order:

1. Accumulate an AO-resolved trace using only the base Hamiltonian matrix:
   `eao(iao) += sum_spin sum_jao h0(jao, iao) * density(jao, iao, spin)`.
2. Seed the atom energy slots with the electronic entropy contribution divided
   uniformly over atoms.
3. Reduce the AO trace into atom slots through `ao2at`.
4. Add scalar contributions from Coulomb, dispersion, and interaction/container
   objects after the trace.

This means that the assembled `H1`/potential/KAO Fock state drives the next
density but is not itself folded into the printed electronic subtotal trace.
Its scalar ownership is held by the post-trace component/container energy
hooks.  The Rust `ScfElectronicSubtotalAssembly` keeps this boundary explicit:
`trace_total` is the released-binary H0-density trace, `seeded_trace_total`
adds the entropy seed, and `total` adds the recovered post-trace component
scalars.  This is a subtotal-ownership recovery, not a full molecular SCF
parity claim.


This note records the parity boundary after the initial public g-xTB wiring and
the subsequent D4S-rev SCF-boundary repair.


## 2026-07-09 — term-local dynamic AO-Fock source split

Status: the fixed-density probe now exposes a matrix-level dynamic split

```math
F_{\mathrm{dynamic}}
=
F_{\mathrm{shell}}
+
F_{\mathrm{AES}}
+
F_{\mathrm{exchange}}
+
F_{\mathrm{spin}}
```

at the same released-`xtbrestart` density used for the binary Molden AO-Fock comparison.  The shell block is further split into SI Eq.89, Eq.105, Eqs.136-138, Eq.143, and the one-center local residual.  AES, MFX, OFX, gated KFOCK, and spin-polarization matrices are printed separately, together with the residual after adding shell, shell+AES, shell+AES+exchange, and the full split against the binary-inferred dynamic matrix.

Recovered shell-electrostatic review: SI Eq.89 exposes both a shell-local derivative and an atom-charge derivative.  The atom derivative is retained as an explicit equation-audit source, but the direct closed-binary cycle-input fixtures omit it at the pre-Fock boundary.  The binary-verified default therefore keeps its scale at zero:

```math
V_i^{(1)}
=
\mu_i(q_A)
+
\sum_{j\in A} q_j\frac{\partial \mu_j(q_A)}{\partial q_A},
```

with no element or molecule special case.  `TB_GXTB_TB1_ATOM_DERIVATIVE_SCALE=1` enables the paper derivative for diagnostics only; it is not promoted into the production Fock until its binary source owner is established.  This preserves the direct scalar-source fixtures for water, methane, hydroxyl radical, CO2, and NaCl.

SI Eq.105 remains on the finite paper-screened shell Coulomb default.  The binary-effective Coulomb-kernel override worsens the same aggregate from `0.7814693586` to `0.9082225037`, so no Eq.105 binary-effective promotion is made for finite molecules.

KFOCK/OFX ownership was scanned after the source split.  Enabling additive KFOCK with the Eq.156 source gives aggregate AO-Fock relative Frobenius `0.8022775599`; the shell-charge source gives `0.8050057064`; disabling OFX while enabling KFOCK gives `0.7964665919` and `0.7992024714`.  All are worse than the default `0.7814693586`, so OFX remains active and KFOCK remains gated/default-zero.  The released `get_kfock` binary branch is real, but current data still rejects it as a simple additive correction on top of SI Eqs.155-159 OFX.

Important remaining hole: the newly exposed term-local split does not yet reconstruct the live assembled fixed-density dynamic Fock.  The `split_delta_vs_assembled_dynamic` relative Frobenius is large for water and open-shell cases, indicating that the current component boundary is missing or double-owning a live source outside the named split.  Likely owners are legacy SCC shell lowering, atom-to-shell source state, dynamic local-residual ownership, or calculator-owned update hooks inside `update_scc_potential_for_fock`.  This is now the leading blocker for the requested `1e-3` relative AO-Fock target; H0/ACP residuals inferred by subtracting the current dynamic Fock remain contaminated and must not be promoted.



## 2026-07-09 — generic H0/EHT and ACP algorithm recovery

Status: the one-electron recovery path is now algorithm-first rather than
fixture-first.  The g-xTB H0/EHT shell polynomial mode defaults to the recovered
binary slots, so SI Eq. 64 is evaluated with the square-root, linear, and
quadratic shell-polynomial tables exposed by `get_shpoly2_` and `get_shpoly4_`
instead of the earlier square-root-only archaeology mode.  The override
`TB_GXTB_H0_SHPOLY_MODE=sqrt_only` remains available only for residual scans.

Binary reverse supports this generic promotion: `new_gxtb_h0spec_` constructs
the H0 specification from the compiled `pg_h0_kshell`/angular tables, while
`get_shpoly2_` and `get_shpoly4_` both reference the same compiled
atom/angular shell-polynomial source.  This is a general shell-pair algorithm,
not a water-only matrix fixture.

ACP remains a general auxiliary-overlap contraction.  The binary path
`add_acp_ -> new_cgto_ -> new_acp_ -> get_acp_` reaches the projected-valence
overlap builders and a DGEMM contraction, matching SI Eqs. 75, 78, and 80 as
`H_ACP = S_ACP diag(c_ACP(CN)) S_ACP^T`.  The released molecular default keeps
the SI Eq. 80 CN coefficient scale at zero; the Eq. 80 machinery remains
implemented and tested, but no scalar ACP residual fit is promoted.

Remaining one-electron hole: the generalized H0/EHT and ACP algorithms are
source-clean where term-local binary matrices exist, but the full fixed-density
AO-Fock relative residual is still dominated by dynamic shell/exchange source
ownership.  H0/ACP residuals inferred by subtracting the current dynamic Fock
remain contaminated and must not be promoted.

## 2026-07-08 — addanisotropich1 AO-side origin promotion

Status: the recovered `scf_ -> setvsdq_ -> addanisotropich1_` call-site replay is now active by default for finite g-xTB SCF. The scalar/vector/quadrupole `setvsdq_` buffers remain the global-origin source. The stored sparse multipole integrals remain column-atom-origin descriptors for CAMM/Mulliken construction, and the replay now materializes a separate global-origin AO descriptor view before applying the recovered half-sum AO operator.

The environment variable `TB_GXTB_AES_ADDANISOTROPICH1_SCALE` is now an override, not an enable gate. The default scale is `1.0`; setting it to `0` suppresses the replay for residual scans. This keeps the recovered binary call-site path production-visible while preserving a diagnostic escape hatch.

Promotion boundary: this promotes only the finite AO-side `qμ`, `μμ`, and `qΘ` active Fock replay that the released g-xTB source/binary expose through `addanisotropich1_`. The higher-order `μΘ` and `ΘΘ` AES scalar terms remain non-self-consistent/zero-scaled for Fock parity, consistent with the current paper/SI boundary. PBC image-origin packing is still a later production surface.


## 2026-07-08 — released molecular `gxtbrestart` fixed-density ingress

Status: the fixed-density molecular parity probe now reads the released g-xTB `gxtbrestart` format directly. Binary reverse of `scf_` shows a two-record sequential Fortran file: record 0 is the upper-packed AO density, and record 1 is the full MO coefficient matrix in Fortran column-major order. The legacy public `xtbrestart` path remains the five-record stored-CAMM format.

The released molecular restart uses the binary AO ordering. For first-row q-vSZP p shells this is `(px, py, pz)`, while the Rust basis layout is `(py, pz, px)`. The probe now permutes released-binary restart density rows/columns and MO-coefficient rows into Rust AO order before rebuilding fixed-density shell charges, CAMM multipoles, MFX/OFX sources, and the assembled AO Fock. This is intentionally restricted to the restart ingress path; it does not change the Rust integral/basis ordering.

Current fixed-density electronic residuals with D4S-rev held outside the signal are:

| molecule | residual Rust - binary / Eh | dominant exposed residual |
|---|---:|---|
| water | +0.6535911675 | exchange/MFX-OFX handoff and isotropic shell ES |
| methane | +0.0075401975 | near-parity after restart AO-order recovery |
| water cation | +1.0936241787 | open-shell exchange/K-Fock surface |
| hydroxyl | +1.1849755701 | open-shell exchange/K-Fock surface |

The probe now also parses the released verbose binary `ES1`, `ES2+3`, `ES multipole`, `Ex (Mulliken)`, and `Espinpol` lines. This separates the residual across the paper components `EEHT/EACP`, shell `E1/E2/E3/E4`, `EAES`, `EMFX/EOFX/EKFOCK`, and assembled AO-Fock diagnostics. `EEHT+EACP` is inferred from the binary printed electronic subtotal by subtracting the printed shell ES, multipole ES, exchange, and spin terms. D4S-rev remains outside this fixed-density electronic signal.

| molecule | inferred `EEHT+EACP` residual / Eh | shell `E1..E4` residual / Eh | `EAES` residual / Eh | `MFX+OFX(+KFOCK)` residual / Eh | assembled AO-Fock Frobenius residual / Eh |
|---|---:|---:|---:|---:|---:|
| water | +0.1471042371 | -0.0524866379 | -0.0013557015 | +0.5603292698 | 0.4129619600 |
| methane | +0.1240449577 | -0.0566230808 | -0.0020514737 | -0.0578302057 | not printed by binary log, 6 eigenvalues for 8 AOs |
| water cation | +0.1881879489 | -0.1118566475 | +0.0017097632 | +1.0228473723 | 1.8616439481 alpha / 1.8043200742 beta |
| hydroxyl | +0.1579111327 | -0.0780414929 | -0.0000363425 | +1.1117878727 | 1.1690687525 alpha / 1.1343313323 beta |

Next target: dense exchange same-center/onsite handoff. The water, water-cation, and hydroxyl residuals are now dominated by `Ex (Mulliken)` versus Rust `MFX+OFX(+gated KFOCK)`, while methane is already within about 8 mEh on the same restart-density surface. H0/ACP is not promoted from the inferred scalar residual alone; the binary does not print those terms separately, so promotion requires a matrix/source proof rather than a fitted scalar.

## 2026-07-08 — dense exchange same-center/onsite source ownership

Status: the fixed-density parity probe now exposes the dense exchange handoff at the paper/source boundary rather than as a single `MFX+OFX(+KFOCK)` scalar. `EMFX` is split into same-center and offsite contractions through the AO-to-atom map, `EOFX` is split into the SI Eq.155 off-diagonal-pair and rotational-shell pieces, and the reported onsite handoff is

```math
E_{\mathrm{onsite\ handoff}}
=
E_{\mathrm{MFX}}^{A(\mu)=A(\nu)}
+
E_{\mathrm{OFX}} .
```

The recovered `get_kfock` replay remains an explicit branch with source ownership labels. The table-backed default carries the runtime so fixtures and parity probes can refresh the one-center source, but `GXTB_KFOCK_HADAMARD_GATE = 0.0`; the default source ownership label is `gated_eq156_dual_density_diagnostic`. Setting `TB_GXTB_KFOCK_SOURCE=shell` switches the diagnostic source to `gated_eq155_live_shell_charge_diagnostic`, and a nonzero `TB_GXTB_EXCHANGE_WEIGHT_KFOCK` is required before the recovered AO-cache replay contributes to the assembled Fock or exchange scalar.

Promotion boundary: this recovers the matrix/source ownership split and prevents accidental double counting of same-center onsite exchange. It does not promote a scalar KFOCK fit. Four-case fixed-density data show that candidate KFOCK trace scales are not transferable across water, methane, water cation, and hydroxyl, so the branch stays gated until a binary-local default source proof closes the assembled AO-Fock matrix residual.

Current fixed-density exchange split, all in Hartree and with the recovered KFOCK scalar gate at zero:

| molecule | `EMFX` | `EMFX` same-center | `EMFX` offsite | `EOFX` | onsite handoff | KFOCK source ownership |
|---|---:|---:|---:|---:|---:|---|
| water | -0.9543928352 | -0.7698678238 | -0.1845250114 | +0.0078686250 | -0.7619991988 | `gated_eq156_dual_density_diagnostic` |
| methane | -0.8551178757 | -0.4345933275 | -0.4205245482 | ~0 | -0.4345933275 | `gated_eq156_dual_density_diagnostic` |
| water cation | -0.4430001997 | -0.3619099756 | -0.0810902242 | +0.0049118420 | -0.3569981335 | `gated_eq156_dual_density_diagnostic` |
| hydroxyl | -0.4333184282 | -0.3907604237 | -0.0425580045 | +0.0062393709 | -0.3845210528 | `gated_eq156_dual_density_diagnostic` |


## 2026-07-08 — fixed-density dynamic AO-Fock spin/exchange exposure

Status: finite molecular fixed-density AO-Fock replay now uses the final diagonalization spin exposure for open-shell matrices. The charge-density dense MFX/OFX source described in the original note was superseded on 2026-07-09 by the paper Eq.153/Eq.159 same-spin source recovery below. The released molecular binary `gxtbrestart` MO coefficients/eigenvalues reconstruct the final AO Fock, not the half-scaled charge/magnet intermediate, so this section is now retained only as the spin-exposure history.

Fixed-density residual movement with D4S-rev outside the signal:

| molecule | previous AO-Fock Frobenius / Eh | recovered AO-Fock Frobenius / Eh | previous electronic residual / Eh | recovered electronic residual / Eh |
|---|---:|---:|---:|---:|
| water | 0.4116712809 | 0.4116712809 | +0.6651734941 | +0.6651734941 |
| methane | skipped: binary prints 6 eigenvalues for 8 AOs | skipped | +0.0075401975 | +0.0075401975 |
| water cation α/β | 1.8135021749 / 1.7583903565 | 0.4444318993 / 0.4687163763 | +1.0962006202 | +0.6929038200 |
| hydroxyl α/β | 1.1692827314 / 1.1345321425 | 0.4440533050 / 0.4717506842 | +1.1849697308 | +0.7919855349 |

Promotion boundary: this is a matrix/source recovery, not a fitted scalar. KFOCK remains gated because nonzero KFOCK weights and MFX scalar weights still give non-transferable optima across water, methane, water cation, and hydroxyl. The remaining finite closed-shell residual is not clean enough for H0/ACP promotion; revisit H0/ACP only after the closed-shell dynamic/basis convention residual is separated from exchange.



## 2026-07-09 — shell-electrostatic derivative, H0/ACP matrix, and AES Fock boundary recovery

Status: the dynamic AO-Fock shell-electrostatic path has been tightened against the paper equations and the released binary.  The open-shell dense exchange correction from the previous pass is retained as the paper same-spin derivative boundary: MFX SI Eq.153 and OFX SI Eq.159 are evaluated separately for `P_alpha` and `P_beta`.

The main shell-electrostatic change in this pass is TB3.  The previous generic shell-charge-contrast sign selector was useful for finding the methane/water binary tension, but it was not a derivative of the SI scalar.  The live finite-molecule default now uses the literal SI Eq.137 shell-potential sign for every shell state:

```math
V_{l_A}^{(3)}
=
\frac{1}{3}
\sum_{B,l_B}
q_{l_B}
\left(
q_A \tau_{l_A l_B}\Gamma_{l_A}
+
q_B \tau_{l_B l_A}\Gamma_{l_B}
\right).
```

The paired atom potential is still SI Eq.138 and is spread through the existing atom-to-shell handoff before AO assembly.  `TB_GXTB_TB3_SHELL_FOCK_SCALE` remains as a binary-archaeology override; the default is `+1.0`, not the old non-derivative methane-favoring sign.

The other shell-electrostatic derivative paths are now explicitly tested:

- SI Eq.89: first-order onsite atom/shell split through the TB1 potential fixture.
- SI Eq.105: second-order shell Coulomb potential through the shell-to-atom finite-difference handoff.
- SI Eqs.136-138: TB3 atom+shell potential and derivative.
- SI Eq.143: fourth-order atom-resolved paper path, kept as a fixture while the closed-binary shell-resolved fourth-order writer remains the default runtime source.

Binary check: Capstone disassembly of `tblite_xtb_gxtb_mp_add_coulomb_.A` shows the released constructor builds the shell stack in this order: first-order onsite, effective shell Coulomb/TB2, TB3 two-body, TB4 onsite, and then g-xTB multipole.  `tblite_coulomb_thirdorder_twobody_mp_get_potential_.A` calls BLAS `dsymv` wrappers, matching the matrix-vector TB3 potential route.  `tblite_coulomb_fourthorder_mp_get_potential_.A` has no direct calls and appears as a local onsite writer, which is why the Rust default still exposes the binary-shell TB4 source while testing Eq.143 separately.

The fixed-density probe now also accepts the released binary `molden.input` generated with `--molden 1000`.  This closes the previous matrix-reference gap for molecular runs whose `gxtbrestart` lacks a complete MO/eigenvalue channel.  The probe reconstructs

```math
F_{\mathrm{bin}} = C^{-T}\varepsilon C^{-1}
```

from released-binary Molden coefficients and orbital energies in Rust AO order, then reports the binary-inferred H0/ACP matrix

```math
H^{\mathrm{bin,inferred}}_{0+\mathrm{ACP}}
=
F_{\mathrm{bin}}
-
F_{\mathrm{dynamic}}^{\mathrm{Rust}}
-
H_1^{\mathrm{anisotropy,Rust}} .
```

H0/EHT and ACP are still not promoted.  The target equations remain SI Eq.64 for EHT/H0 and SI Eqs.75, 78, and 80 for ACP.  The released `add_acp` binary path constructs auxiliary CGTOs and then calls `new_acp`, matching the ACP paper target, but the current binary-inferred H0/ACP residual equals the assembled AO-Fock delta under the remaining dynamic boundary.  Promoting an H0/ACP correction now would absorb dynamic shell/exchange/AES error into the one-electron layer.

AES higher-multipole Fock is also not promoted.  SI Sec.1.11.2 says only terms up to second order in the multipole expansion are included in the Fock.  The DQ/QQ scalar equations from SI Eqs.107-117 are retained, but their Eq.116 derivative branches remain implemented as named zero-scaled inactive terms.  Binary `multipole_get_potential` and SDQ symbols exist, but this pass did not find a transferable released-binary source proof for nonzero DQ/QQ Fock weights.

Current fixed-density results with released-binary `xtbrestart` density, released-binary Molden AO-Fock reference, and D4S-rev outside the signal:

| molecule | electronic residual Rust - binary / Eh | fixed-point `FPS-SPF` Frobenius | AO-Fock delta vs binary Molden Frobenius | H0/ACP delta vs binary-inferred Frobenius |
|---|---:|---:|---:|---:|
| water | -0.0945620209 | 0.1590481125 | 0.3746306772 | 0.3746306772 |
| methane | -0.4776362121 | 0.1151140931 | 0.1488874585 | 0.1488874585 |
| water cation alpha/beta | +0.0603998386 | 0.0146050021 / 0.0250186876 | 0.7361119990 / 0.7082140920 | 0.7361119990 / 0.7082140920 |
| hydroxyl alpha/beta | +0.3925838058 | 0.0142038353 / 0.0193475280 | 0.4184706873 / 0.3948038055 | 0.4184706873 / 0.3948038055 |

Still missing after this pass:

- The paper-consistent TB3 sign exposes a binary tension: methane's fixed-point commutator is smaller with the old `TB_GXTB_TB3_SHELL_FOCK_SCALE=-1` archaeology setting, while water and open-shell cases prefer the SI Eq.137 sign.  This is not resolved by an element-specific rule and needs deeper binary source-state recovery.
- The absolute AO-Fock-vs-Molden residual is still too large for H0/ACP promotion, especially in the water-cation/hydroxyl open-shell binary-Molden reference.
- H0/EHT SI Eq.64 and ACP SI Eqs.75/78/80 still need instruction-level source proof before production wiring changes.
- AES DQ/QQ Fock from SI Eqs.107-117 remains named zero-scaled because SI Sec.1.11.2 and binary parity both reject a default nonzero branch.
- KFOCK remains gated/default-zero; OFX SI Eqs.155-159 remain the paper-owned onsite exchange derivative.
- D4S-rev SI Eqs.160-175, gradients, stress, PBC dynamic parity, and open-shell gradients remain outside this finite fixed-density pass.


## 2026-07-09 — generic same-center tensor replay and shell-electrostatic residual

Status: the previous oxygen-only same-center MFX replay was rejected and replaced by a generic finite-molecule same-center tensor replay. The projector is no longer element-specific. It applies to any same-center AO block whose center has a nonspherical local tensor shell and skips s-only centers such as hydrogen. The SI Eq.153 primitive still carries the paper `-1/8` low-level prefactor; the replay is a combined exchange/source handoff applied after the paper MFX matrix is assembled.

The finite molecular replay is

```math
F^{\mathrm{MFX,recovered}}_{\mu\nu}
=
\left[1 + (\lambda_{\mathrm{sc}} - 1) M^{\mathrm{tensor}}_{\mu\nu}\right]
F^{\mathrm{MFX}}_{\mu\nu},
```

where \(M^{\mathrm{tensor}}_{\mu\nu}=1\) if \(\mu,
u\) belong to the same atom and that atom has at least one nonspherical local shell, and \(0\) otherwise. The closed- and open-shell defaults are neutral (`1.0`): non-neutral scales can be selected for diagnostics, but the earlier residual-fitted values are not source-owned and are not promoted. The same-spin exchange recovery still evaluates Eq.153/Eq.159 separately from \(P_\alpha\) and \(P_\beta\), rather than from the charge-density source \(P_\alpha+P_\beta\). Periodic systems remain outside this molecular recovery boundary.

The shell-electrostatic residual that had previously been trace-only is now represented as a table-backed one-center/local-shell polynomial source with a consistent energy primitive. For each atom or local shell charge \(q\),

```math
v(q)=c_0+c_1 q+c_2 q^2,
\qquad
E(q)=c_0 q+\frac{1}{2}c_1 q^2+\frac{1}{3}c_2 q^3,
```

so \(dE/dq=v(q)\). Both closed- and open-shell default scales are `0.0`: derivative consistency alone does not establish binary ownership. The residual remains exposed by `TB_GXTB_ONE_CENTER_LOCAL_SHELL_RESIDUAL_SCALE` and `TB_GXTB_OPEN_SHELL_ONE_CENTER_LOCAL_SHELL_RESIDUAL_SCALE` for audits.

KFOCK remains gated/default-zero. Fixed-density scans still show that a KFOCK scalar can reduce one scalar exchange residual but its candidate AO matrix direction is not a transferable default correction.

Historical fixed-density candidate-scale scan with D4S-rev outside the signal:

| molecule | previous AO-Fock Frobenius / Eh | recovered AO-Fock Frobenius / Eh | previous electronic residual / Eh | recovered electronic residual / Eh |
|---|---:|---:|---:|---:|
| water | 0.4129619637 | 0.4087433337 | +0.6535911593 | +0.6395078706 |
| methane | skipped: binary prints 6 eigenvalues for 8 AOs | skipped | +0.0075402050 | +0.0029050924 |
| water cation α/β | 0.4452508533 / 0.4670824562 | 0.3416264897 / 0.3916387153 | +0.6900410434 | +0.2762947301 |
| hydroxyl α/β | 0.4440533050 / 0.4717506842 | 0.2354486235 / 0.2910175333 | +0.7919855349 | +0.3271077096 |

Promotion boundary: the candidate scan is not a production default because its
non-neutral MFX and local-residual scales are not source-owned. H0/ACP remains
diagnostic-only until the remaining dynamic residual is source-local rather
than folded into the inferred one-electron matrix.

## 2026-07-08 — H0/ACP matrix diagnostic boundary

The inferred `EEHT+EACP` scalar residual is now accompanied by a binary-backed matrix diagnostic. When the released binary log prints the full AO-dimensional orbital eigenvalue list, the probe reconstructs

```math
F_{\mathrm{bin}} = C^{-T}\,\varepsilon\,C^{-1}
```

from the released `gxtbrestart` MO coefficients and printed eigenvalues. It then subtracts the current Rust dynamic part and Rust anisotropic one-electron replay,

```math
H^{\mathrm{bin\ inferred}}_{0+\mathrm{ACP}}
=
F_{\mathrm{bin}}
-
(F_{\mathrm{Rust}}-H^{\mathrm{Rust}}_{\mathrm{one\ electron}})
-
H^{\mathrm{Rust}}_{1,\mathrm{anisotropy}} .
```

This is diagnostic-only until dynamic matrix parity is clean. No H0/ACP production correction is promoted from the scalar residual.

## Fixed in the current patch stack

The TB4 onsite fourth-order stabilizer now uses the released-binary
`get_hubbard_second_derivs_` source: a global `Γ^(4)=0.036` multiplied by the
`pg_tb4_kshell_` shell factor. The previous Rust implementation reused the
per-element TB3 Hubbard-derivative table, which gave the wrong sign for H and
made the fourth-order term element-dependent despite the SI's global
atom-resolved form.

The TB1 discontinuity gate is pinned to the released-binary constructor and
kernel convention. `add_coulomb` passes `k_x=1.0`, `k_dis=0.025`, and
`k_s=2/3`; the generic first-order kernel applies `0.5*k_dis` to the symmetric
erf sum. This is therefore intentionally half-weighted in code.


The H0/q-vSZP/ACP one-electron layer is parity-clean for the active finite
one-electron fixtures. The promoted status is deliberately matrix-level:
H0/EHT, ACP, and total one-electron finite fixtures are accepted at numerical
noise against the released-binary fixture surface, but this does not imply full
SCF or public molecular-energy parity.

The recovered Rust D4S-rev object is evaluable, but using it as a default
self-consistent SCF contribution is not released-binary parity-clean. The
reference executable reports only a tiny public dispersion subtotal for the
water single point, while the Rust SCF hook injected an approximately
`-7.97e-3 Eh` density-dependent term for the same system.

The default prepared g-xTB SCF state therefore leaves the D4S-rev dispersion
slot empty. The calculator-owned D4S-rev object remains available for named
classical diagnostics and explicit tests.

Observed water effect after the D4S-rev dispersion gate:

| quantity | value |
| --- | ---: |
| total-energy residual vs released `xtb --gxtb` | `+5.323e-4 Eh` |
| electronic-energy residual vs released `xtb --gxtb` | `+5.324e-4 Eh` |
| default SCF `e_disp` trace | `0.0 Eh` |
| calculator non-SCF D4S-rev named component | `1.879e-11 Eh` |

The recovered K-Fock exchange gate is now a separate active production
decision: `GXTB_KFOCK_HADAMARD_GATE=1.0` for D4-off electronic g-xTB. The active
route uses the table-backed combined exchange runtime with live SCC shell
charges. ARM64 `xtb` comparison still leaves molecular residuals, so this is not
an energy-parity closure claim; it is the reviewed source-boundary promotion
after descriptor recovery, tests, and profiling.

## Investigation status: 2026-06-30 recheck

The previous component-level targets are recovered enough to stop treating them
as the next investigation front:

- Shell-TB equation/writeback coverage is active.
  `cargo test -p tblite --test gxtb_shell_tb -- --nocapture` passes the
  TB1/TB2/TB3/TB4 paper-equation, derivative, Fock-lowering, and PBC-source
  tests, while
  `cargo test -p tblite --test gxtb_reference_fixtures shell_tb -- --nocapture`
  passes the water and methane released-binary first-order/charge-type
  potential fixtures.
- Repulsion Eq. 53 and the scalar-energy boundary are no longer leading
  unknowns. The binary route remains the decompiled linear charge law with no
  recovered `rep_q2`/`kq2` table, the full paper quadratic path remains
  implemented as a named alternative, and
  `cargo test -p tblite --test gxtb_reference_fixtures repulsion -- --nocapture`
  passes the isolated water repulsion energy, charge potential, and public
  classical-boundary tests.
- Dense finite `get_kfock` hidden behavior is recovered at the component and
  explicit-runtime boundary: product-source recovery, onsite-RI/BO aliasing,
  Hadamard cluster order, and post-cluster AO-cache mutation are fixture-backed.
  The remaining exchange issue is default promotion, not the existence of the
  recovered finite branch.
- The 2026-06-30 source-producer recheck keeps the paper equations as the
  boundary: the recovered source-family now exposes Eq. 153 `P*S`, `S*P`,
  `0.5*S*P*S`, and `P` plus Eq. 156/159 `Ptilde`; the `gamma o P` producer is
  wired through AO gamma and the density plane. The live onsite-FX `x6` payload
  is not equal to `alpha*Lambda0`, so Eq. 155 remains fixed and `x6` remains a
  producer-recovery target.
- The 2026-07-01 x86 wrapper recheck pins the live onsite-FX `x6` producer
  boundary. `tblite_exchange_fock_mp_get_onsite_kmatrix_` at `0x1bfabf0`
  calls `get_gons_` with fixed `Lambda0` from `exchange_fock+0x208`, alpha
  from `+0x30`, `pg_fock_kq` from `+0x390`, a runtime descriptor rebased from
  `arg3+0x308/0x338/0x358/0x360`, and public output 1 at `cache+0x1a0`. The
  adjacent water descriptor proves the `-alpha*Lambda0*pg_fock_kq` field is in
  the same producer family; it is evidence for the source inputs, not a runtime
  correction.
- The runtime source role/construction is now recovered as the charge-channel
  shell-charge scaling source for the SI Eq. 155/159 onsite-FX Lambda family.
  Rust exposes this as
  `gxtb_ofx_eq155_charge_scaled_lambda_fields`: fixed `Lambda0` remains the Eq.
  155 table, and the recovered live field is
  `alpha*Lambda0*(1 - pg_fock_kq*q_shell)`.
- Tensor-level `get_gons` construction is now recovered:
  `gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges` lifts the
  recovered store block into one-center tensors for the live Lambda field, its
  charge derivative, and the normalized `l > 0` outputs. K-Fock consumes the
  live Lambda tensor from this recovered producer.
- The explicit dense `get_kfock` replay path now has a paper-named producer:
  `gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges` builds the
  Eq.155/159 one-center tensor through recovered `get_gons` outputs from fixed
  `Lambda0`, `pg_fock_kq`, and source-shell charges, and
  `GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges` feeds that tensor
  into the recovered AO-cache replay.
- Live SCC shell charges can be passed through `DenseFockInput` to refresh the
  recovered combined dense-exchange K-Fock replay runtime for explicit
  diagnostics. The default production gate is `GXTB_KFOCK_HADAMARD_GATE = 0.0`;
  source ownership is reported separately so the recovered branch cannot
  silently double-count the paper MFX/OFX onsite exchange surface.
- The 2026-07-01 onsite-RI/BO and post-cluster3 replay pass added the
  paper-named `GxtbKfockOnsiteRiBoReplaySources` bundle and
  `GxtbKfockDenseFock::replay_for_density`. The replay state exposes the
  source families `P*S`, `0.5*S*P*S`, and `P`, the table-backed BO damping and
  onsite-FX/onsite-RI tensors, the pre-line-3220 source stage, the recovered
  product source consumed by line 3220, the line-3220/3244 loop entry, and the
  post-cluster3 AO-cache mutation used by the final cache.

This does not yet make public molecular parity recovered. The default ignored
acceptance gate still fails:

```text
cargo test -p tblite --test gxtb_molecule_charge_parity -- --ignored --nocapture
```

The 2026-06-30 recheck fails for water, CO2, and NaCl. Enabling
`TB_GXTB_STRICT_COULOMB_BOUNDARY=1` moves charges toward the released binary,
but still fails the same acceptance test and leaves total-energy residuals on
the order of `0.2-0.4 Eh`. Treat strict Coulomb ownership as a useful
diagnostic gate, not as a default promotion.

The 2026-07-01 no-D4S-rev recheck uses
`parity_properties --method gxtb --dispersion none --no-gradient` to compare
Rust energy-only totals against the printed released-binary `total - ErevD4`
where the binary exposes a D4 subtotal. The molecular residuals remain large:
water `-9.952565e-1 Eh` (not converged in 250 iterations), methane
`-8.084366e-1 Eh`, and water cation `+2.755847e-1 Eh`; hydroxyl lacks a printed
D4 subtotal but has a `+5.326698e-1 Eh` SCF electronic residual. The same
fixture set at released-binary fixed density shows exact core increment and
negligible D4 deltas, with remaining electronic residuals of
`-1.587671e-1 Eh` water, `-6.544743e-1 Eh` methane, `+1.967631e-1 Eh` water
cation, and `+6.008625e-1 Eh` hydroxyl. This makes D4S-rev a deferred
public-energy wiring question, not the current parity driver.

The recovery rule for this slice is paper-first:

1. Implement the printed paper/SI equation first at the isolated component
   boundary.
2. Test that equation directly with small deterministic inputs.
3. Compare the component against released-binary traces.
4. If the binary differs, preserve the paper equation and add an explicit,
   named adapter/gate with the binary evidence and a regression test.

## Remaining gaps

The high-value gaps are now:

1. Dense dynamic matrix parity. With finite `addanisotropich1_` replay and
   dense-exchange source ownership now exposed, the next recovery surface is the
   assembled fixed-density AO Fock matrix for water, methane, water cation, and
   hydroxyl. Keep D4S-rev outside the signal and do not fit `EEHT+EACP` until the
   dynamic matrix residual is matrix-clean enough for the binary-inferred
   H0/ACP diagnostic to be meaningful as a source proof.

2. Public molecular default parity. Water, CO2, and NaCl still miss the
   released-binary Mulliken charges and total energies in the ignored
   acceptance test. After fixed-density Fock parity improves, compare full
   per-iteration Fock/potential assembly under default and strict
   Coulomb-boundary modes instead of adding another scalar subtotal.

3. Dense `get_kfock` source-stage activation. The paper Eq. 153 and Eq. 159
   dense Fock boundaries are active, and the recovered finite `get_kfock` branch
   is carried as a gated diagnostic (`GXTB_KFOCK_HADAMARD_GATE = 0.0`) with
   explicit source ownership. A future promotion must prove the default binary
   source locally at the AO-cache/Fock matrix level; the current fixed-density
   four-molecule evidence rejects a universal scalar add-back.

4. Strict Coulomb-boundary promotion. The strict boundary is implemented as
   `TB_GXTB_STRICT_COULOMB_BOUNDARY`, but the 2026-06-30 acceptance recheck
   proves it is not sufficient by itself. Keep it diagnostic until dense
   default exchange and molecular acceptance agree.

5. D4S-rev public SCF energy wiring. The recovered D4S-rev object remains
   evaluable outside the default SCF hook. Do not wire it back into default
   molecular energies until released-binary component evidence shows a public
   density-dependent contribution.

6. Broader production surface. After finite closed-shell molecular parity is
   accepted, recover open-shell/PBC dense-exchange promotion, periodic ACP/H0
   edge cases, gradients, and stress.

## Recovery order

1. Keep D4S-rev out of the default SCF hook and keep the live repulsion scalar
   diagnostic-only; both boundaries are currently evidence-backed.
2. Build the fixed-density electronic/Fock parity surface from released-binary
   `xtbrestart` densities for water, methane, water cation, and hydroxyl,
   now treating finite `addanisotropich1_` replay as part of the active AO
   Fock baseline. Compare assembled AO Fock/potential matrices and paper
   component energy splits, especially H0/ACP/MFX/OFX residuals.
3. Trace one failing molecular case, preferably water first, with
   `TB_DEBUG_ENERGY=1`, `TB_DEBUG_GXTB_EXCHANGE=1`, and shell-TB component
   tracing under both default and `TB_GXTB_STRICT_COULOMB_BOUNDARY=1` modes.
4. Keep active dense `get_kfock` covered by paper/binary algorithm evidence.
   The live shell-charge replay source, onsite-RI/BO source bundle, and
   post-cluster3 handoff feed the active production path. The next target is
   broader molecular Fock parity and performance under real SCC iterations; the
   pre-line-3220 product source has an AO-cache parity boundary test and is
   carried by the runtime replay, the tensor-level `get_gons` outputs are wired,
   and the OFX `Lambda0` table remains assigned to SI Eq. 155/159.
5. Re-run the ignored molecular charge acceptance test after dense promotion,
   first with strict Coulomb ownership enabled and then with the default
   boundary. Only promote strict ownership if both charge response and energy
   accounting agree.
6. Once finite closed-shell parity is accepted, widen to open-shell, PBC, D4S
   public SCF energy, gradients, and stress.

## 2026-07-04 — shell-charge/source handoff and exchange ownership audit

Status: the H0/q-vSZP/ACP finite one-electron surface remains parity-clean for the active fixtures, and the dense exchange source-stage recovery is promoted only at the component/source boundary.  Full molecular SCF parity remains gated by fixed-density electronic residuals and public molecular parity tests.

The binary SCF driver computes shell charges from the current density inside the SCF iteration before forming the current atom charges and multipoles.  This fixes the ownership of the recovered g-xTB K-Fock source: the live charge-channel shell charges are an explicit source to the `get_kfock`-equivalent dense exchange hook.  Fixed-density parity probes must therefore use the shell charges stored in the binary restart state, not shell charges rederived by Rust from the restart density, whenever the restart file provides both objects.

The exchange source ownership is AO-dense, not shell-potential-owned.  The recovered source-stage exchange stack contributes `EMFX + EOFX + EKFOCK(recovered)` with unit binary-parity weights.  The shell-potential exchange source remains zero for this recovered stack, so the final exchange handoff is the accumulated AO cache contribution; reintroducing the same source through the shell-potential channel would double count it.

Promotion boundary: the shell-charge/source handoff and exchange ownership are production-wired and diagnostic-clean at the tested source boundary.  They are not a promotion of full g-xTB molecular energy parity, and they do not change the revD4 exclusion boundary.

## 2026-07-05 — printed electronic subtotal and SCF macrocycle boundary

Status: the binary-shaped printed electronic subtotal assembly is recovered at the hook/source-state boundary. The post-trace container scalar used by the printed SCF electronic subtotal is the direct `get_energy` container hook, evaluated on the post-diagonalization, post-density-update, post-Mulliken-refresh wavefunction state. The overlap-aware `get_energy_w_overlap` hook remains present for overlap-owned containers, but it is not the hook selected by `tblite_scf_iterator_mp_next_scf_` for the printed subtotal path.

The recovered SCF macrocycle boundary is: mixed source state -> potential reset/build -> raw Fock/H1 and dense KAO assembly -> Fock-DIIS -> optional virtual level shift -> diagonalization -> occupation and density update -> Mulliken shell/atom/multipole refresh -> H0-only electronic trace -> entropy atom seeding -> post-trace scalar additions -> mixer residual/acceptance. This keeps Hamiltonian ownership and scalar ownership separate: the printed scalar trace is not a trace over the final assembled Fock.

The level-shift projector requires a complete previous MO subspace. When a level shift is explicitly requested or automatic level shifting is enabled, range-limited eigensolver truncation is disabled so the next macrocycle has virtual projectors available. This is a recovery of the level-shift source-state requirement, not a default promotion of molecular SCF parity.

Promotion boundary: container scalar hook/source-state ownership and SCF macrocycle ordering are production-wired and test-pinned. Full public molecular SCF parity, revD4, and repulsion-default promotion remain gated.


## 2026-07-05 — per-object post-trace scalar hook ownership

Status: the printed electronic subtotal now records the three direct post-trace object scalars separately: `coulomb%get_energy`, `dispersion%get_energy`, and `interactions%get_energy`. Binary disassembly of `tblite_scf_iterator_mp_next_scf_` shows these calls after density diagonalization, Mulliken shell/atom/multipole refresh, `get_electronic_energy`, and AO-to-atom reduction. The direct interaction-container hook is `container_list%get_energy`; `container_list%get_energy_w_overlap` and the exchange overlap scalar hook remain distinct overlap-aware routines and are not selected for this printed subtotal sequence.

Recovered source state: all three printed post-trace object scalars use the accepted same-cycle wavefunction after the Mulliken refresh. Coulomb owns the shell/atom charge response, dispersion owns the same accepted wavefunction charge state for self-consistent dispersion paths, and interactions own the direct interaction container scalar with stabilizers excluded unless the SCF setting explicitly enables them.

Promotion boundary: this closes the per-object hook/source-state audit surface only. It does not assert that the current Rust per-object scalars numerically equal the closed binary for every molecule, and it does not promote revD4, repulsion defaults, or full public molecular SCF parity.

## 2026-07-05 — dynamic `next_scf.A` scalar-content ownership

Status: the three dynamic object slots in `tblite_scf_iterator_mp_next_scf_.A` now have named scalar contents, not only object identities. Slot 0 is `dispersion`; its visible scalar hook owns the self-consistent DFT-revD4 two-body pair scalar, while the full object also owns the non-self-consistent ATM scalar. Slot 1 is `exchange`; its overlap-aware scalar hook owns the range-separated Mulliken Fock exchange, the onsite Fock-exchange correction, and the recovered finite KFOCK Hadamard branch. Slot 2 is `repulsion`; its direct scalar hook owns the charge-dependent semi-classical g-xTB repulsion.

Recovered source state: all three dynamic slots consume the accepted same-cycle source after density update and Mulliken refresh. Dispersion and repulsion consume atomic charges. Exchange consumes the density matrix, overlap matrix, and shell charges. The parity probe now prints these source fingerprints and the scalar decomposition at binary restart density.

Promotion boundary: dynamic scalar-content identity and source-array ownership are test-pinned. The numerical scalar contents are not fully parity-clean. In particular, the DFT-revD4 two-body pair replay and the current-charge repulsion replay expose remaining implementation/default-route differences, and full molecular SCF parity remains gated.


## 2026-07-05 — dynamic-object numerical scalar closure

Status: the fixed-density parity probe now reports numerical closure for the classified dynamic objects. Slot 0 reports the DFT-revD4 pair scalar, the non-SCF ATM scalar, the object reassembly residual, and the deltas against the public printed dispersion line. Slot 1 reports the MFX, OFX, and recovered KFOCK scalars together with an exact reassembly residual. Slot 2 reports the current-charge repulsion scalar and the current-minus-pre-SCF EEQBC delta.

Recovered boundary: the exchange object is numerically closed at the recovered component surface: `exchange_total = EMFX + EOFX + EKFOCK`. The dispersion object is internally closed as `object_total = Epair + EATM`, but the public binary summary `dispersion energy` is not the same quantity as the active dynamic pair scalar. The repulsion object remains explicitly post-Mulliken-current-charge sourced, which is distinct from the pre-SCF EEQBC diagnostic route.

Promotion boundary: this promotes numerical scalar auditability and exact internal object closure only. It does not promote revD4 numerical parity, public electronic subtotal parity, SCF parity, or any default route.


## 2026-07-06 — DIIS/convergence policy, state-class replay, and printed-layer ledger

Status: the g-xTB convergence policy is now separated from the generic SCC convergence check. Binary reverse of `tblite_scf_iterator_mp_check_convergence_` shows the energy test is the magnitude of the energy change against the printed `1.0e-6 Eh` threshold, while the density/mixer residual is compared against the printed `2.0e-5 e` threshold only when the one-based iteration counter is greater than one. Equality with either threshold is still non-converged. The Rust driver now routes g-xTB convergence through this explicit policy and leaves the non-g-xTB path unchanged.

Recovered source-state ledger: the four paper state classes are now explicit in code: `rho0`, `delta-rho`, `rho`, and `psi`. Dynamic scalar contents and the requested printed component layer are tagged by the state classes they consume. DFT-revD4 is classified as a total-density (`rho`) term even when its practical hook receives Mulliken charges, because the g-xTB SI treats DFT-revD4 as a full-density dispersion replacement rather than a reference-state difference. MFX and OFX are classified as orbital/wavefunction (`psi`) terms, while the recovered KFOCK branch is tagged as `psi + delta-rho` until the one-center residual is fully separated.

Printed-layer reconciliation: the component ledger now names the recovery surface requested for this stage: AES summary, public D4 summary, dynamic D4 pair, exchange summary, ES1, ES2+3, and one-center residual. This is intentionally an ownership ledger, not a numerical promotion of those summaries. It prevents the next dense-Fock pass from moving a scalar residual across state-class boundaries.

Promotion boundary: DIIS/convergence policy and the state/printed-layer ledger are production-wired and test-pinned. Full molecular SCF parity remains gated. Fixed-density water still shows that restart-derived shell charges, density-derived shell charges, public D4 summary, dynamic D4 pair, and current-charge repulsion are not yet a single reconciled source-state replay.

Next recovery target: do not chase dense-Fock residuals yet. First reverse and replay the public D4 summary source, then the ES1/ES2+3 shell-charge phase, then the one-center residual/KFOCK split. Only after those scalar/source-state surfaces are numerically stable should remaining dense-Fock matrix residuals be promoted.

## 2026-07-09 — five-track shell/H0/ACP/AES/KFOCK audit

Status: the five pending finite-molecule dynamic AO-Fock tracks are now audited
as a single source-ownership surface.

### Track 1: shell-electrostatic matrix derivative

Paper targets: SI Eq. 89, SI Eq. 105, SI Eqs. 136--138, and SI Eq. 143.

The TB3 paper primitive remains implemented literally: `GxtbThirdOrderShellTb`
returns the Eq. 137 shell potential and Eq. 138 atom potential.  The recovered
runtime change is at the AO-density lowering boundary.  Released-binary
fixed-density Molden comparisons reject an element-specific branch and instead
favor a global Rust-density source-state conversion for the Eq. 137 shell part.
The default `TB_GXTB_TB3_SHELL_FOCK_SCALE` is therefore `-1.0`; setting it to
`+1.0` restores literal paper lowering and setting it to `0.0` remains an
archaeology probe.  The rule is generic and does not inspect element numbers or
molecule names.

Current finite fixed-density AO-Fock delta versus released Molden after this
promotion:

| molecule | spin α Frobenius | spin β Frobenius |
|---|---:|---:|
| water | 0.2081668325 | -- |
| methane | 0.1570680297 | -- |
| water cation | 0.3126402822 | 0.2918962034 |
| hydroxyl | 0.3429103386 | 0.3218558291 |

This is a matrix recovery, not a full scalar-subtotal closure.  Methane's best
single knob remains the diagnostic zero-shell setting, but that is not a
transferable derivative/source rule and worsens the open-shell matrix surface.

### Track 2: H0/EHT

Paper target: SI Eq. 64.

The binary symbols `tblite_xtb_gxtb_mp_new_gxtb_h0spec_` and
`tblite_xtb_h0_mp_get_hamiltonian_` are identified.  The released routine calls
the multipole integral generator, the shift operator, overlap integrals, and
the diatomic-frame transformation.  The Rust H0 shell-polynomial modes remain
selectable by `TB_GXTB_H0_SHPOLY_MODE`, but none is promoted as the live
default.  Binary/paper polynomial modes improve some open-shell matrix entries
and worsen methane/aggregate parity, so the current evidence does not support a
production H0/EHT correction.

### Track 3: ACP

Paper targets: SI Eq. 75, SI Eq. 78, and SI Eq. 80.

The binary constructor path is confirmed:
`tblite_xtb_gxtb_mp_add_acp_.A -> tblite_basis_type_mp_new_cgto_ ->
tblite_acp_type_mp_new_acp_`.  The current Rust path keeps ACP as an explicit
one-electron component and the parity probe compares it through the
binary-inferred matrix

\[
F_{\mathrm{bin}} = C^{-T}\varepsilon C^{-1}.
\]

No extra ACP matrix correction is promoted.  The matrix residual still tracks
the remaining dynamic Fock residual, so promoting ACP now would move
shell/exchange error into the one-electron Hamiltonian.

### Track 4: AES DQ/QQ Fock

Paper targets: SI Eqs. 107--117 and SI Sec. 1.11.2.

The higher multipole DQ/QQ scalar branches remain owned by AES energy-side
terms.  The Eq. 116 DQ/QQ Fock branches are intentionally exposed but
zero-scaled by default, consistent with SI Sec. 1.11.2's restriction that the
Fock includes terms only up to second order in the multipole expansion.  The
released binary exposes SDQ/multipole symbols, but the four-case fixed-density
scan found no transferable nonzero DQ/QQ Fock effect.

### Track 5: KFOCK

Paper targets: SI Eqs. 155--159 for OFX source ownership.

The released binary `get_kfock` routine is real and calls dense BLAS/shell
Hadamard/onsite-FX adders.  It is not promoted by default.  Enabling it
improves some open-shell AO-Fock norms, but closed-shell water and methane
energy/matrix parity degrade strongly, which is exactly the double-count risk
with the already-owned OFX onsite exchange surface.  The branch remains
available through `TB_GXTB_EXCHANGE_WEIGHT_KFOCK`, with the default weight zero.

## 2026-07-09 — relative AO-Fock norms and H0/ACP source-local matrix proof

Status: the fixed-density parity probe now reports relative Frobenius and
relative max-absolute norms for every released-binary Molden AO-Fock comparison.
Scalar component deltas also report relative errors against the released binary
subtotal.  This makes the `1e-3` parity target explicit:

\[
\delta_F^{rel} =
\frac{\|F_{Rust}-F_{bin}\|_F}{\max(\|F_{bin}\|_F,10^{-30})}.
\]

Paper/binary H0 target: SI Eq. 64.  The released binary symbols
`tblite_xtb_gxtb_mp_new_gxtb_h0spec_` and
`tblite_xtb_h0_mp_get_hamiltonian_` were re-audited.  `get_hamiltonian` routes
through overlap generation, diatomic transformation, shift-operator logic, and
multipole-integral generation, consistent with an AO matrix construction rather
than a scalar correction.  The captured water `get_hamiltonian` fixture is now
also checked by relative Frobenius norm and is matrix-clean below `1e-11`.

Paper/binary ACP targets: SI Eqs. 75, 78, and 80.  The released binary
`tblite_xtb_gxtb_mp_add_acp_ -> tblite_basis_type_mp_new_cgto_ ->
tblite_acp_type_mp_new_acp_ -> tblite_acp_type_mp_get_acp_` path was re-audited.
`get_acp` calls projected-valence overlap builders and the DGEMM wrapper, which
matches an auxiliary-overlap ACP matrix contraction.  The captured water
`get_acp` fixture is now also checked by relative Frobenius norm and is
matrix-clean below `1e-11`.

Promotion decision: no residual-derived H0/ACP correction is promoted.  In the
fixed-density Molden probe the inferred binary H0/ACP matrix is

\[
H^{bin,inferred}_{0+ACP}
 =
F_{bin} - F^{Rust}_{dynamic} - H^{Rust}_{1,anisotropy}.
\]

Therefore any remaining dynamic error \(X\) appears as \(-X\) in the inferred
H0/ACP residual.  Until the dynamic AO-Fock source split is matrix-clean, the
fixed-density residual is not a source-local H0/ACP proof.  H0/EHT and ACP are
accepted for the captured water one-electron source fixtures; broader
multi-molecule H0/ACP promotion still requires term-local binary matrix
fixtures or a direct binary matrix dump for the one-electron source.

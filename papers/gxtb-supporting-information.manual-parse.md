# g-xTB Supporting Information Parsed and Corrected Equations

Date: 2026-06-11

Source files:

- `papers/gxtb-paper.pdf`
- `papers/gxtb-supporting-information.pdf`
- `papers/gxtb-paper.txt`
- `papers/gxtb-supporting-information.txt`
- re-rendered no-OCR equation-check images under `tmp/pdfs/gxtb_equation_check/`
- fresh Poppler-rendered no-OCR equation-check images under
  `tmp/pdfs/rendered_equation_audit_2026_06_11/`

This file is the durable parsed and corrected result for the g-xTB equations
that were not reliable in plain PDF text extraction. The surrounding text was
located with `lit`/PDF text output, but the equations below were manually
transcribed and corrected from rendered page images. OCR was not used for the
corrected formulas.

Parsing rules for this artifact:

- preserve the paper formula as printed, even when binary decompilation shows a
  different executable path;
- keep binary/parity observations in implementation notes, separated from the
  transcribed equations;
- use rendered page images as the correction source for equations, superscripts,
  products, and matrix notation;
- do not use OCR output as evidence for corrected formulas.

Additional 2026-06-11 image check: the equations below were rechecked from
rendered PDF pages. The check confirmed the printed q-vSZP Eq. 28 plus sign,
repulsion Eq. 53 quadratic charge term, H0 Eq. 65 CN shift, first-order printed
H0 Eq. 67 shell polynomial, and ACP Eqs. 75c/78c/79/80. It also exposed an
internal-CN sign tension: rendered Eq. 47 prints `erf(k*(R - Rcov)/Rcov)`,
while the closed executable/Rust path uses the opposite sign so the count
decreases with distance. A fresh Poppler render from the saved PDFs also checked
the g-xTB main paper, q-vSZP paper, and EEQBC paper/SI pages used by current
Rust implementation. That pass found an EEQBC paper/source tension: the
rendered EEQBC main-paper Eq. 15 prints the pair capacity without the half
factor, while rendered EEQBC SI Eq. 30 and `ref/multicharge` include the half
factor used by Rust.

Rendered page evidence currently lives in `tmp/gxtb_si_equation_pages/`. Pages
visually checked in this pass:

- `tmp/pdfs/rendered_equation_audit_2026_06_11/gxtb_paper/page-08.png`:
  main-paper Eq. 6 energy-component split.
- `page_17.png`: SI Eq. 15 and basis-expansion context.
- `page_19.png`: SCF/DIIS full-Fock-matrix requirement and gradient Eq. 23.
- `page_21.png`: q-vSZP Eqs. 26-28 and EEQBC charge sentence.
- `page_22.png`: H0-adapted q-vSZP text.
- `page_30.png`: internal CN Eq. 47.
- `page_33.png`: repulsion Eqs. 52-53, including the quadratic charge term.
- `page_34.png`: repulsion Eqs. 54-56.
- `page_37.png`: one-electron reference operator Eq. 62.
- `page_38.png`: H0 Eq. 64.
- `page_39.png`: H0 Eqs. 65-67.
- `page_42.png`: ACP/ECP energy Eq. 75c.
- `page_43.png`: ACP Eqs. 78a-80.
- `page_76.png`: MFX Eqs. 150-152.
- `page_77.png`: dense Fock matrix Eq. 153.
- `page_79.png`: OFX Eqs. 155-156.

## SI Eq. 15: Energy Components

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

Implementation note: g-xTB is a full-Fock-matrix SCF method. The dense
Mulliken-Fock and onsite Fock exchange terms cannot be represented as only
atom/shell scalar potentials.

## SI Eqs. 26-28: q-vSZP

```text
phi_{k,Ai}(zeta_k, qeff_Ai) =
    sum_{lambda in k} c_{lambda,Ai}(qeff_Ai)
      * chi_{lambda,A}(zeta_{lambda,A})

c_{lambda,Ai}(qeff_Ai) =
    c0_{lambda,A} + c1_{lambda,A} * qeff_Ai

qeff_Ai(q_Ai, CN_Ai) =
    k_A^(q-vSZP,0) * (q_Ai + k_A^(q-vSZP,1) * q_Ai^2)
  + k_A^(q-vSZP,2) * sqrt(CN_Ai)
  + k_A^(q-vSZP,3) * CN_Ai * q_Ai^EEQBC
```

Implementation note: the ARM64 `cgto_update` and `get_qeff` probes now show the
binary receives charge and CN separately and computes the same `CN * q` cross
term as the paper. The executable helper differs in two local numerical details:
it uses the standalone q-vSZP quadratic sign convention `q - k1*q^2`, and it
evaluates the square-root term as `sqrt(CN + 1e-12) - 1e-6`.

The SI also says the q-vSZP charge input is predicted by EEQBC. Production
pre-SCF should derive normal q-vSZP charges from solved EEQBC charges; injected
q-vSZP charges are diagnostic state.

## H0-Adapted q-vSZP

The SI H0-adaptation paragraph states that g-xTB:

- removes first- and second-row polarization functions for H, He, B, C, N, O,
  F, and Ne;
- scales q-vSZP exponents for H0 construction;
- scales `k0`, `k2`, and `k3` for H0 construction;
- leaves these adapted parameters environment-independent.

Implementation note: Rust has separate normal and H0-adapted q-vSZP lowering.
Production water pre-SCF now reproduces the binary normal/H0 qeff router state;
the water H0-addition fixture now passes at `3.0e-12 Eh`. The remaining
one-electron gap is a binary fixture for combined `H_EHT + H_ACP`, not exponent
scaling or the q-vSZP callback formula.

## Related EEQBC Paper/SI Equations

The current EEQBC Rust path is source-backed by `ref/multicharge`. The rendered
main EEQBC paper confirms the implemented matrix equations:

```text
A_ii = 1 + C_ii * (eta_i + 2 * gamma_ii / sqrt(pi))
A_ij = C_ij * erf(gamma_ij * r_ij) / r_ij

b_i = sum_j C_ij * (chi_j + psi_j)

chi_i = -chi_i^0 + k_CNchi,i * CN_i + k_qchi,i * q_i^loc
eta_i = eta_i^0 + k_eta,i * q_i^loc
a_i = a_i^0 * (1 - k_a * CN_i / (CN_i^avg)^k_norm)
gamma_ij = 1 / sqrt(a_i^2 + a_j^2)
```

The bond-capacity factor has a paper/source inconsistency. The rendered
main-paper Eq. 15 omits the half factor, while rendered SI derivative Eq. 30
and `ref/multicharge::get_cpair` include it:

```text
Cpair_ij = 1/2 * sqrt(xi_i * xi_j)
          * (1 + erf(-k_BC * (r_ij - R_ij^vdW) / R_ij^vdW))
```

Implementation note: Rust keeps the `0.5` because EEQBC parity is gated against
`ref/multicharge` and the SI derivative normalization, not the apparent
main-paper Eq. 15 omission.

## SI Sec. 1.4: Coordination Numbers

One g-xTB calculation uses four CN parametrizations:

- q-vSZP basis CN;
- EEQBC charge-model CN;
- DFT-revD4 CN;
- internal CN for repulsion, H0, first-/second-order TB, and MFX.

Implementation note: `GxtbCoordinationNumbers` has this shape. EEQBC, finite
q-vSZP, and internal H0/TB/repulsion/MFX CN providers are implemented; D4S-rev
remains caller-fed.

## SI Eqs. 52-56: Repulsion

```text
E_rep = 1/2 * sum_{A != B} Z_A^eff * Z_B^eff * f_rep(R_AB)

Z_A^eff(q_A^EEQBC) =
    Z_A^eff,0 * (1 - k_A^q * q_A^EEQBC
                    + k_A^(q,2) * (q_A^EEQBC)^2)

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

Implementation note: the recovered binary path uses
`Zeff,0 * (1 - rep_q * q_EEQBC)` and no visible quadratic table. Keep the
binary-linear production path for parity until x64 call-site/table evidence
locates or excludes the printed quadratic term.

## SI Eqs. 62-67: EHT/H0

```text
Tr(H0 o P) ~= E_EHT + E_ACP

E_EHT = Tr(H_EHT o P)

H_EHT_mu,nu =
    1/2 * (kW_lA + kW_lB)
  * 1/2 * (H_lA + H_lB)
  * Pi_lA,lB(R_AB)
  * S_tilde^sc_mu,nu
  with mu in l_A, nu in l_B

H_lA = h_lA - k_lA^(H0,CN) * CN_A

Pi_lA,lB(R_AB) = pi_lA(R_AB) * pi_lB(R_AB)

pi_lA(R_AB) =
    1 + k_A^shp * k_lA^(shp,l) * R_AB / R_AB^cov
```

Implementation note: the printed SI shows a first-order shell polynomial, but
the closed binary H0 object has three slots: zero square-root/base slot,
non-zero linear slot (`shpoly2`), and non-zero quadratic-distance slot
(`shpoly4`). Rust should preserve the binary object contract and document it as
a closed implementation extension to SI Eq. 67.

## SI Eqs. 78a-80: ACP

```text
H_ACP_mu,nu =
    sum_A sum_l sum_m
      <phi_mu | theta_A,l,m> * <theta_A,l,m | phi_nu>

H_ACP_mu,nu =
    sum_r (S_ACP_mu,r)^T * S_ACP_r,nu
  with N_aux = sum_A L_A

<theta_A,l,m| =
    c_A,l^ACP * exp(-xi_A,l^ACP * r^2) * <Y_lm|

where c_A,l^ACP = sqrt(c_A,l^NL)
  and xi_A,l^ACP = xi_A,l^NL / 2 for the single Gaussian projector.

c_A,l^ACP =
    c_A,l^(ACP,0) * (1 + k^(ACP,CN) * CN_A / CN_A^avg)
```

Implementation note: Rust implements the table-driven local ACP operator and
now exposes a paper-level `H_EHT + H_ACP` one-electron matrix. The remaining
work is a molecule-level binary fixture for the combined matrix/energy.

## SI Eqs. 150-156: Dense MFX/OFX Boundary

```text
f_avg(X, Y, xi) =
    2^(xi - 1) * (X * Y)^(xi / 2) / (X + Y)^(xi - 1)

E_lr,MFX =
    -1/8 * sum_mu,nu P_mu,nu
      * sum_kappa,lambda S_mu,lambda * P_lambda,kappa * S_kappa,nu
      * (gamma_mu,kappa^MFX + gamma_mu,nu^MFX
         + gamma_lambda,kappa^MFX + gamma_lambda,nu^MFX)

E_lr,MFX = 1/2 * Tr(F_MFX o P)

F_lr,MFX_mu,nu =
    -1/4 * sum_kappa,lambda S_mu,lambda * P_lambda,kappa * S_kappa,nu
      * (gamma_mu,kappa^MFX + gamma_mu,nu^MFX
         + gamma_lambda,kappa^MFX + gamma_lambda,nu^MFX)

F_FX = -1/8 * (
    [gamma o (S * P)] * S
  + gamma o (S * P * S)
  + S * (gamma o P) * S
  + S * [(P * S) o gamma]
)

E_OFX =
    sum_A sum_{kappa,lambda in A; kappa != lambda}
      P_tilde_kappa,lambda * Lambda_A,kappa,lambda * P_tilde_kappa,lambda
  + sum_A sum_{l_A in {p,d,f}} sum_{kappa,lambda in l_A}
      ((2*l_A + 1) * delta_kappa,lambda - 1) / (2*l_A + 1)
      * P_tilde_kappa,kappa * Lambda_A,kappa,lambda * P_tilde_lambda,lambda

P_tilde_mu,nu =
    1/2 * (sum_xi P_mu,xi * S_xi,nu
         + sum_xi S_mu,xi * P_xi,nu)
```

Implementation note: MFX/OFX requires a dense density-matrix-dependent Fock
contribution hook. The existing atom/shell-potential interaction interface is
not enough for faithful exchange.

# g-xTB Supporting Information Manual Parse

Date: 2026-06-11

Source files:

- `papers/gxtb-paper.pdf`
- `papers/gxtb-supporting-information.pdf`
- `papers/gxtb-paper.txt`
- `papers/gxtb-supporting-information.txt`

This file is the durable corrected parse for the g-xTB equations that were not
reliable in plain PDF text extraction. The surrounding text was located with
`lit`/PDF text output, but the equations below were corrected by manually
inspecting rendered page images. OCR was not used for the corrected formulas.

Rendered page evidence currently lives in `tmp/gxtb_si_equation_pages/`:

- `page_17.png`: SI Eq. 15 and basis-expansion context.
- `page_19.png`: SCF/DIIS full-Fock-matrix requirement and gradient Eq. 23.
- `page_21.png`: q-vSZP Eqs. 26-28.
- `page_22.png`: H0-adapted q-vSZP text.
- `page_33.png`: repulsion Eqs. 52-53.
- `page_34.png`: repulsion Eqs. 54-56.
- `page_37.png`: one-electron reference operator Eq. 62.
- `page_39.png`: H0 Eqs. 65-67.
- `page_43.png`: ACP Eqs. 78-80.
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
    k0_A * (q_Ai + k1_A * q_Ai^2)
  + k2_A * sqrt(CN_Ai)
  + k3_A * CN_Ai * q_Ai^EEQBC
```

Implementation note: the decompiled g-xTB `qvszp_get_qeff` helper currently
shows the last term as `k3 * q_EEQBC`, without an explicit `CN` factor. Do not
change production Rust until the call site proves whether the binary omits that
factor or passes a pre-multiplied `CN * q_EEQBC` descriptor.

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
The remaining H0 gap is the binary producer/router for the path-specific H0
qeff values, not the exponent scaling or callback formula.

## SI Sec. 1.4: Coordination Numbers

One g-xTB calculation uses four CN parametrizations:

- q-vSZP basis CN;
- EEQBC charge-model CN;
- DFT-revD4 CN;
- internal CN for repulsion, H0, first-/second-order TB, and MFX.

Implementation note: `GxtbCoordinationNumbers` has this shape, but production
providers are still missing outside the EEQBC channel.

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
  * S_sc_mu,nu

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

## SI Eqs. 78-80: ACP

```text
H_ACP = sum_r (S_ACP_mu,r)^T * S_ACP_r,nu

<theta_A,l,m| =
    c_A,l^ACP * exp(-xi_A,l^ACP * r^2) * <Y_lm|

c_A,l^ACP =
    c_A,l^(ACP,0) * (1 + k^(ACP,CN) * CN_A / CN_A^avg)
```

Implementation note: Rust implements the table-driven local ACP operator. The
remaining work is one-electron calculator wiring and a molecule-level
`H_EHT + H_ACP` fixture.

## SI Eqs. 151-156: Dense MFX/OFX Boundary

```text
E_lr,MFX = 1/2 * Tr(F_MFX o P)

F_FX = -1/8 * (
    [gamma o (S * P)] * S
  + gamma o (S * P * S)
  + S * (gamma o P) * S
  + S * [(P * S) o gamma]
)

P_tilde_mu,nu =
    1/2 * (sum_xi P_mu,xi * S_xi,nu
         + sum_xi S_mu,xi * P_xi,nu)
```

Implementation note: MFX/OFX requires a dense density-matrix-dependent Fock
contribution hook. The existing atom/shell-potential interaction interface is
not enough for faithful exchange.

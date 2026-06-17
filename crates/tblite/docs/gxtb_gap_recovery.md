# g-xTB released-binary gap recovery notes

This note records the parity boundary after the initial public g-xTB wiring and
the subsequent D4S-rev SCF-boundary repair.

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

The recovered Rust D4S-rev object is evaluable, but using it as a default
self-consistent SCF contribution is not released-binary parity-clean. The
reference executable reports only a tiny public dispersion subtotal for the
water single point, while the Rust SCF hook injected an approximately
`-7.97e-3 Eh` density-dependent term for the same system.

The default prepared g-xTB SCF state therefore leaves the D4S-rev dispersion
slot empty. The calculator-owned D4S-rev object remains available for named
classical diagnostics and explicit tests.

Observed water effect after the gate:

| quantity | value |
| --- | ---: |
| total-energy residual vs released `xtb --gxtb` | `+5.323e-4 Eh` |
| electronic-energy residual vs released `xtb --gxtb` | `+5.324e-4 Eh` |
| default SCF `e_disp` trace | `0.0 Eh` |
| calculator non-SCF D4S-rev named component | `1.879e-11 Eh` |

## Remaining gaps

The remaining residual is not the D4S-rev SCF hook. The high-value gaps are:

1. One-center/local-shell parity. Single atoms and ions still carry large
   electronic residuals, for example H (`+0.1418 Eh`), H+ (`+0.1125 Eh`),
   H- (`+0.4936 Eh`), O triplet (`+0.9764 Eh`), and Cl- (`+0.9357 Eh`).
   This isolates first-order TB, shell reference occupations, diagonal H0,
   spin-polarization, and onsite Fock-exchange accounting.

2. Molecular SCF charge/Fock parity. Water is now total-energy close, but its
   Mulliken charge state is still not reference-clean. CO2 and NaCl remain
   strongly under-polarized and have large total-energy residuals. This points
   to Fock/writeback parity rather than a missing scalar energy subtotal.

3. Dense MFX/OFX and TB1/TB2/TB3/TB4 writeback parity. TB1 and TB4 now have
   explicit binary-source regression coverage; TB2/TB3 and the potential
   writeback path still require matrix-level comparison against the released
   executable path, not just scalar totals.

4. Legacy Coulomb boundary. The current calculator still constructs g-xTB with
   the inherited effective Coulomb plumbing and the SCF energy path still emits
   a legacy `e_coul` subtotal. A no-legacy experiment improves some polar
   charges but destabilizes methane, so this must be recovered from
   `tblite_xtb_gxtb_mp_add_coulomb_`, `new_effective_coulomb_`, and the
   prepared-potential writeback path rather than toggled globally.

## Recovery order

1. Keep D4S-rev out of the default SCF hook until the released executable's
   public energy wiring is recovered at component level.
2. Repair one-center cases before tuning molecule-level residuals.
3. Use `TB_DEBUG_ENERGY=1` or the parity probe's component tracing to collect
   both `DBG_SCF_ENERGY` and `DBG_GXTB_SHELL_TB`; the latter splits TB1 onsite,
   TB1 offsite, TB2, TB3, and TB4 at every SCF iteration.
4. Add matrix/component traces for EHT+ACP, MFX/OFX, spin, AES, and the
   Coulomb/TB potential writeback path, then compare against released-binary
   snapshots.
5. Promote the ignored one-center and molecular charge acceptance tests only
   after those isolated component comparisons pass.

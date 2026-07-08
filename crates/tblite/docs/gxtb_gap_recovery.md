# g-xTB released-binary gap recovery notes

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
- Live SCC shell charges are now passed through `DenseFockInput` and refresh
  the default combined dense-exchange K-Fock replay runtime each iteration.
  `GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges` keeps the
  Eq.155/159 source tensor synchronized with `wfn.qsh[0]`; this is the active
  D4-off production source behind `GXTB_KFOCK_HADAMARD_GATE = 1.0`.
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

1. Broader fixed-density electronic/Fock parity surface. The next recovery
   surface should compare water, methane, water cation, and hydroxyl at the
   released-binary `xtbrestart` density across the full paper component set
   `EEHT + EACP + E1 + E2 + Espin + E3 + E4 + EMFX + EOFX` plus the assembled
   AO Fock/potential matrices. This is broad enough to measure molecular
   parity while keeping SCF charge drift and D4S-rev out of the signal.

2. Public molecular default parity. Water, CO2, and NaCl still miss the
   released-binary Mulliken charges and total energies in the ignored
   acceptance test. After fixed-density Fock parity improves, compare full
   per-iteration Fock/potential assembly under default and strict
   Coulomb-boundary modes instead of adding another scalar subtotal.

3. Dense `get_kfock` source-stage activation. The paper Eq. 153 and Eq. 159
   dense Fock boundaries are active, and the recovered finite `get_kfock` branch
   enters default D4-off SCF through `GXTB_KFOCK_HADAMARD_GATE = 1.0` with live
   shell-charge source refresh. The promoted boundary is source-stage/dense-Fock
   handoff parity: the x86 `get_onsite_kmatrix_ -> get_gons_` producer, the
   charge-channel shell-charge Lambda source, pre-line-3220 AO-cache
   product-source parity, onsite-RI/BO replay sources, and post-cluster3 dense
   handoff are wired. The fixed table-derived water replay still misses AO
   `F(0,0)` by `-6.143850659936501e-4 Eh` (`expected - actual`); that residual
   remains diagnostic and must not be added back into Rust output.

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
   including the assembled AO Fock/potential matrices and paper component
   energy split.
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

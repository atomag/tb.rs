# Full g-xTB Ownership Closure Implementation Plan

> **For agentic workers:** REQUIRED: Use `superpowers:executing-plans`. The root agent implements directly under `AGENTS.md`; subagents may review completed milestones only. Checkboxes are the authoritative execution state.

**Goal:** Finish the released g-xTB level of theory by closing exact source ownership, runtime exclusivity, energy/Fock consistency, finite/open-shell parity, analytic derivatives, and PBC stress for the equation families already implemented in Rust.

**Architecture:** Do not restart from paper equations. Freeze a released-binary density, capture the final Fock and each producer boundary, and close owners in binary call order. Only after fixed-density Fock and energy are exact may work proceed to live SCF, gradients, PBC, properties, or performance.

**Evidence prohibition:** Never create or tune a production correction from a
residual. Every term, coefficient, sign, damping law, image weight, and runtime
route must cite a rendered paper/SI equation, checked-in `./ref/tblite` source,
or a named x86 static/dynamic capture. A residual localizes the next boundary;
it is not formula evidence. When paper and binary differ, keep the paper
equation and binary-only callback separately named and separately gated.

**Tech Stack:** Rust, `ndarray`, pure-Rust translated LAPACK, ARM64 LLDB,
symbol-rich x86 Ghidra/Rizin/GDB analysis, and Cargo tests. The preferred x86
runtime is the dedicated Colima `gxtb-x86` profile (`x86_64`, QEMU backend)
with the `gxtb-o12-x86-native` container privileged, `SYS_PTRACE` enabled,
seccomp/AppArmor unconfined, SELinux labels disabled, and the host PID namespace
shared. Docker Desktop qemu-user remains a secondary capture route. `rr` is
installed in both workflows but is usable only when the host/VM exposes a
hardware PMU; neither Docker Desktop LinuxKit nor Colima QEMU TCG does, so
frozen boundary replay plus native GDB software breakpoints is authoritative on
this machine. Paper/SI evidence comes only from rendered PDF page images.

**Scope boundary:** TRAH/AutoTRAH is a separate experimental opt-in path. It
is not a g-xTB recovery owner, oracle, acceptance gate, or active development
track here. Do not enable, disable, repair, annotate, or otherwise change TRAH
while executing O0–O13 unless the user explicitly opens a separate TRAH task.

---

## Optimal x86 recovery route

Docker is only the amd64 execution and reverse-engineering host. All Rust
implementation, tests, fixtures, and documentation stay in the shared working
tree. Reuse one tools container with `/work` bound to the repository; create it
with `--platform linux/amd64 --privileged --cap-add=SYS_PTRACE
--security-opt seccomp=unconfined --security-opt apparmor=unconfined
--security-opt label=disable` and keep
Ghidra, Rizin, binutils, qemu-user, and gdb-multiarch installed there.

For each concrete missing owner, use this shortest-evidence sequence:

1. Start from the first failing exact Rust owner/duality gate. Do not decompile
   a stage that already has boundary parity.
2. Use x86 `nm`/`readelf` and Rizin first to identify symbols, callers,
   descriptor offsets, store sites, and the smallest relevant function slice.
3. Use targeted Ghidra headless analysis when Rizin's slice cannot resolve an
   object layout, indirect call, or nontrivial control/data-flow decision.
4. Run the x86 executable with `OMP_NUM_THREADS=1` under
   `qemu-x86_64 -g PORT`; attach `gdb-multiarch` from the same container. This
   remote path is the default because direct Docker Desktop amd64 ptrace can
   execute the binary but has failed to expose registers reliably.
5. Capture entry/return descriptors and then perform the smallest causal
   mutation that distinguishes candidate owners. Persist scripts, transcript
   hashes, shapes, invocation index, restart/density provenance, and values.
6. Convert the capture into one exact non-vacuous fixture test, implement the
   single proven owner, run its focused test, then run the complete upstream
   ledger. Keep discovery enumerations and rejected candidates out of release
   gates.

O8.1 begins with the Rust runtime inventory and therefore requires no new
binary capture. Resume x86 analysis only for the first inventory row whose
producer, route, or energy/Fock duality cannot be proven locally.

---

## Definition of done and reporting

Overall states:

- `THEORY-PRESENT`: all released finite equation families exist, but active ownership is not exact.
- `FIXED-DENSITY-PARITY`: final/component Fock and electronic energy match at released densities.
- `FINITE-SCF-PARITY`: converged finite closed/open-shell results match.
- `FINITE-GRADIENT-PARITY`: finite energy, properties, and gradients match.
- `FULL-PARITY`: finite plus PBC energy/forces/stress match and recovery switches are gone.

Every status report must give: overall state; current ticket; completed tickets; first failing gate; exact command/result; next ticket and exit threshold.

`COMPLETE` means all five columns are closed:

| Column | Required evidence |
|---|---|
| Formula | Paper-shaped energy and analytic density derivative exist. Paper/SI is read from rendered images only. |
| Owner | Released producer, input descriptor, convention, sign, and writeback location are binary-backed. |
| Runtime | Exactly one owner is active in normal execution; no theory selector or fitted scale chooses the result. |
| Derivative | Coordinate/CN/lattice derivatives come from the same primitive and pass central differences. |
| Parity | Declared finite/open-shell/PBC fixtures pass their numerical threshold. |

## CPU WS exchange implementation — 2026-10-10

The [implemented WS point-kernel](../../gxtb-ws-exchange-repair-2026-10-10.md)
closes the preceding localized-band gate: all eight Li/C energy/Fock controls
now have zero observed error. Exact skew-cell nearest images, independent
four-index exchange, complete density derivatives and all 24 graphite geometry
stencils pass. WS support is cell-dependent, so its finite-size change is
checked against independent SI153 algebra instead of the obsolete coherent
energy equality. All other component covariance tolerances remain unchanged.
Finite molecular controls, plain CPU compilation and 10 doctests pass.

Production uses the new coefficient and matching derivative with no added
SCF matrix or density transform. The old all-image kernel is audit-only.
Preparation becomes much cheaper; repeated same-binary warm-writer medians
change by -2.780% to +0.151% across four fixtures. No full-SCF speed guarantee
or GPU/installed-Python delivery is claimed.

The same-policy original-cell 2x2x2 voltage changes from -368.314419 to
-34.878229 V. Matching C12 host cells and a 3x3x3 Li-metal reference yields
-2.807543 V, with the correct direction of Li charge donation in the tested
accepted states. That voltage remains unphysical and unconverged. Primitive
LiC12 and the larger matched graphite case remain qualification failures.
The next gates are stable roots, actual phase relaxation and matched physical
sampling converged to 10-20 mV. The recovered screening asymptote remains an
explicit unresolved model-definition issue; no sign flip was applied.

## Theory-derived exchange acceptance — 2026-10-10

The [theory audit](../../gxtb-exchange-theory-diagnosis-2026-10-10.md) executes an
independent MFX image convolution and an exact localized-band limit with no
reference executable. The finite BvK algebra passes to 5.55e-17; the physical
localized-band gate fails by 15.0826706063 Ha/C. Raw Gamma self-image aliasing
introduces a large p-occupation preference. This updates the repair priority:
derive a consistent exchange locality or finite-size construction, resolve the
paper/recovered-kernel asymptote contract, then qualify electronic roots and
phase relaxations. Neither arbitrary coefficient changes nor a blanket claim
of incorrect finite BvK folding is supported. Production Hamiltonian is unchanged
by these tests. Three controls pass; the ignored physical gate is explicitly run
and retained with Cargo exit 101. Physical voltage admission remains open.

## Physical periodic Hamiltonian follow-on — 2026-10-09

**Status:** the physical CPU AES DQ/QQ omission is repaired and its scoped
energy/Fock/geometry gates pass. Bulk exchange-model accuracy, ground-state
selection, geometry relaxation and battery-voltage convergence remain open.
See [the implementation and evidence report](../../gxtb-periodic-hamiltonian-repair-2026-10-09.md).

**Closed gate:** `gxtb_model_limit::neutral_periodic_isolation_limit` now passes
at the unchanged 2e-5 Ha scalar tolerance. At 320 Bohr the Li2/LiH total errors
are 1.314e-10/2.300e-7 Ha. Physical high ranks use rendered SI 116/117 and a
smooth, convergible radial window. Both moment Fock and geometry/CN derivatives
come from the same interaction. The historical zero-rank replay stays separate.
All 24 frozen graphite geometry stencils pass after a source-backed conversion
from the full affine high-rank covector to the normal symmetric-strain writer.

**Dominant open issue:** at the selected primitive densities, KFOCK contributes
-1457.195892 V to -1478.047093 V overall, including -1262.577250 V from noncentral
gamma images. Independent scalar lattice sums agree within 9.34e-12 Ha in the
tested Li channels. This excludes a simple multiplicity error in that kernel
sum, without proving the full periodic density-product/exchange contractions.
The new DQ/QQ contribution is -0.132144 V at fixed densities and cannot explain
the kilovolt failure.

**Measured sampling:** the same-source, same-policy, zero-spin even-copy panels
give overall diagnostic voltages -663.390386 V at 2x2x1 and -368.314419 V at
2x2x2. All twelve phase energies are numerically qualified; none is physically
admitted for voltage. Primitive and denser panels have different stated root
policies and spin sectors. Earlier certificates and selected roots are not
transferred to the changed Hamiltonian.

**Next falsifying gate:** retain lattice-image indices through SP/SPS and
exchange contraction in an independent small-cell reference, compare with the
folded production operator, then qualify complete coupled electronic roots and
three-dimensional sampling. A kernel-only count, internal derivative identity,
or positive frontier probe cannot prove this gate. Stable relaxed phase
energies and the requested 10-20 mV voltage convergence remain the exit criteria.

## Four-workstream CPU follow-on — 2026-10-09

**Overall:** existing finite-reference acceptance is preserved; physical bulk
and battery-voltage admission remain open. This is a later checkpoint than
the Gamma investigation recorded below. See
[the executed repair report](../../gxtb-cpu-four-spot-repair-2026-10-09.md).

**Implemented:** one complete CPU density/source/energy/Fock evaluator with
canonical lazy geometry and explicit unsupported-feature errors; opt-in
all-phase root comparison and geodesic exploration; read-only translation
checks; guarded first atomic descent and final-state reprobes; independent
native Li2/LiH/methane SCF fixtures; source-isolated voltage-effect reporting.
Three density tests, ten phase/helper controls, nine reporting-policy tests,
finite reference comparisons and existing graphite/LiC density gates pass.

**Measured:** eight phase cases at primitive and doubled Gamma; seven roots
qualify. Primitive graphite and lithium metal find substantially lower roots;
Li/C populations remain pathological. The formal overall primitive voltage
moves by -1115.366583 V from root selection and +0.153283 V from initial atomic
steps. This is diagnostic failure evidence, with no admitted prediction.

**Current failing model gate:**
`cargo --config 'source.vendored-sources.directory="target/response-vendor"' test --offline --locked --release -p tb --features gxtb-audit --test gxtb_model_limit neutral_periodic_isolation_limit -- --exact --ignored --nocapture`.
Cargo exits 101: at 320 Bohr, Li2/LiH periodic-minus-finite energies retain
-0.00133511/-0.000456549 Ha, above the unchanged 2e-5 Ha gate. Rank-resolved
records localize this to the intentional periodic AES DQ/QQ zero channels.
A physical-model completion must preserve the separately named released
contract and include scalar/Fock/CN/force/strain responses from the same
lattice primitive. Residual-based coefficients remain prohibited.

**Other open gates:** doubled graphite remains SCF-unqualified; full coupled
stability is absent for the larger Li phases; one atomic step does not relax
any lattice; successive-mesh voltage convergence is absent. Native periodic
graphite and LiC12 attempts failed, so the successful finite reference tests
cannot be extended into a native bulk-voltage claim.

**Next exit criteria:** resolve the periodic physical AES definition and
missing-rank response consistently, independently validate bulk KFOCK and Li/C
charge transfer, extend reliable coupled root/continuation selection, then
relax structures and cells and establish the requested 10-20 mV phase-energy
difference convergence. Do not transfer old certificates to a modified model.

## CPU Γ follow-on checkpoint — 2026-10-09

**Overall:** `FINITE-SCF-PARITY` remains the audited level; physical bulk
admission is open. This checkpoint adds CPU-only O11/O12 evidence and does
not close O12/O13 or claim a released periodic functional.

**Current ticket:** consistent per-phase CPU root, geometry and Γ-supercell
admission. See
[the detailed checkpoint](../../gxtb-cpu-gamma-exchange-populations-2026-10-09.md)
and `benchmarks/gxtb-cpu-gamma-20261009/cpu-phase-root-and-sampling-plan.md`.

**Completed evidence:** source-backed physical repulsion self-image repair
and symmetric-strain anisotropy boundary repair; complete graphite and
noncommuting Li/C density/replication/response gates; exact balanced R/U
identity; full-metric population audits; absolute finite-carbon reference
panels and Li/C table transcription audit. The lower graphite state has no
resolved negative mode in complete 71/142-dimensional real fixed-spectrum
restricted/UHF Hessians; unresolved tiny modes and scope limits are explicit.
All 24 frozen geometry stencils pass with unchanged tolerances.

**First failing gates:** four continued-SCF doubled-graphite derivative
stencils have an unqualified side; the previously qualified shear now passes
at 8.57e-8 Ha. Exact continued-SCF command:
`cargo --config 'source.vendored-sources.directory="target/response-vendor"' test --offline --locked --release -p tb --features gxtb-audit --test gxtb_graphite_gamma_density gxtb_graphite_gamma_force_stress_density_consistency -- --exact --ignored --nocapture`.
Cargo exited 101 and retains the four failures in
`graphite-force-stress-symmetric-boundary-after-20261009T040405847893Z.*`.
The final phase panel also retains one unqualified LiC12 stacking case;
baseline saddles, forces, stress and spin/sampling differences block voltage.

**Final-source diagnostic rerun:** twelve cases, eleven numerically
qualified; source
`ccd886625af5560de6d981882fd0526f39992bc2f3d986544722d8563f1bd702`.
All cross-cohort energy/population and source guards pass. Two complete
formal voltage cohorts remain diagnostic; admitted voltage is null.
The new graphite branch is not mixed into their phase cohort.

**Next ticket and exit thresholds:** implement/validate scalable complete
physical-Hessian actions against the dense references and an actual
negative mode, integrate bounded per-phase root comparison with consistent
spin sectors, then qualify relaxed geometry and successive Γ sampling.
Dense-audit caps, physical tolerances and independent reference requirements
remain unchanged. Positive partial-subspace Ritz values do not certify
unvisited directions. Finite-model periodic extension tests do not close
released or physical bulk-model parity.

## Audited status — 2026-07-13

**Overall:** `FINITE-SCF-PARITY`.

The finite formulas and their normal-runtime ownership are closed through live
SCF. The first open scientific surface is the coordinate derivative inventory
and its component response gates in O11; PBC and release closure remain O12 and
O13.

| Surface | Formula | Owner/runtime status | Derivative status | Sharp remaining defect |
|---|---|---|---|---|
| Geometry/q-vSZP/overlap | Present | Closed for finite SCF descriptor basis | Local qeff response present; Cartesian basis response incomplete | Extend water-only overlap proof to the closure panel only after Fock oracle exists. |
| EEQBC2025/CN | Present | Finite and PBC production tables wired | EEQBC coordinate/lattice adjoint absent | Not a current fixed-density Fock owner; defer until gradients. |
| H0/EHT | Present | Released H0 return is proven to be `H_EHT + H_H1_static`; recovered local-centered x7 contraction is unconditional; all-six parity passes | H0/basis response incomplete | Classify both later dynamic AES writebacks without merging them into static H0. |
| ACP | Present | Isolated released matrices and all-six Rust parity pass with full s/p/d/f channels | SI CN response exists; overlap/CN Cartesian derivative assembly incomplete | Defer assembled Cartesian response to O11; keep O2 matrix gate immutable. |
| Increment/repulsion | Present | Increment and released current-charge repulsion have one unconditional runtime owner; selectors and alternate normal wiring are deleted | Finite response is component-gated; periodic image response remains | Reuse the finite owner in O12. |
| TB1 | Present | Released finite atom/shell owner closed on water/SO2/SF6; binary `0.5` convention is unconditional and its selector is deleted | Finite explicit derivative passes density gates | Finite ownership is closed; periodic image ownership remains O12-only. |
| TB2 | Present | Finite paper-screened owner is unconditional; selector deleted; finite/PBC dispatch is geometry-owned | Finite/PBC primitives exist | Finite ownership is closed; periodic image-list/cutoff parity remains O12-only. |
| TB3 | Present | Released finite shell-only owner closed on water/SO2/SF6; selector deleted | Finite analytic derivative passes central difference | Finite ownership is closed; exact 3D dispatcher remains O12-only. |
| TB4 | Present | Released finite shell-only owner closed on water/SO2/SF6; paper-atom runtime selector deleted | Finite density derivative passes | Finite ownership is closed; periodic ownership remains O12-only. |
| Local shell residual | Diagnostic primitive retained | Released writer-chain capture proves no finite producer; all runtime insertions/scales are deleted | Diagnostic calculus test only | No finite work remains; do not reactivate it during residual fitting. |
| AES | Full Eq. 116/117 present | Exact source, five matrices, directed AO lowering, and one generic runtime owner | Finite coordinate response is gated rank by rank | Periodic image/lattice response remains O12. |
| Exchange | MFX/OFX/KFOCK theory present | Scalar source, invariant product source, ten dense matrices, assembly, and live-`qsh` ownership are exact | Direct get-kgrad, AO-overlap, and shell-potential/H0 finite responses are separately gated | Periodic exchange response remains O12. |
| Spin | Present | Released W0, signed qsh, energy/Fock channels, and finite alpha/beta overlap response are closed | Finite spin coordinate response passes on water+/OH | Periodic spin validation remains O12. |
| D4S-rev | Present | Pair and ATM scalar/derivative owners are exclusive | Raw-screened ATM plus pair/CN/charge finite responses are gated | Periodic D4 image/lattice response remains O12. |
| Fixed-density ledger | Present | Electronic/classical matrices, energies, and all 14 finite derivative owners are exclusive | Finite total gradient/sigma central difference passes | Extend the same typed owners to O12; no finite fallback. |
| SCF/energy | Released Fock-mixer route present | Six-case live raw Fock, DIIS output, direct solved-state handoff, terminal cycle count, energy, and charge gates pass | N/A | Generic SCC state mixing is bypassed for g-xTB; preserve the one-mixer contract while adding derivatives. |
| PBC/stress | Many primitives present | No complete production ownership proof | Incomplete assembled stress | Explicitly deferred until finite gradient parity. |

## Closure panel and fixed thresholds

Use two panels for different purposes:

- Owner panel: water, methane, water cation, hydroxyl, SO2, SF6. All have released restart/electronic evidence and cover closed/open shell plus second-row/hypervalent behavior.
- Final SCF panel: water, CO2, NaCl, H2S, SO2, SF6 from `gxtb_molecule_charge_parity.rs`.

Unless a binary producer is noisier and the fixture documents why, use:

- descriptor/vector max absolute error: `1e-12`;
- AO component/final Fock relative Frobenius error: `1e-10` after reporting, but not silently applying, the best overlap-gauge diagnostic;
- fixed-density component energy absolute error: `1e-10 Eh`;
- converged total energy: `2e-4 Eh` and atomic charge RMS `2e-4 e` (existing acceptance contract);
- analytic gradient vs central difference: `2e-6 Eh/bohr` per Cartesian component;
- released gradient/stress: tolerance fixed in the fixture before implementation.

## Strict execution sequence

Ticket transition rule: a checkbox records one concrete artifact or assertion,
not general progress. A ticket closes only when its named gate command passes
from a clean invocation and the tracker records the measured maximum error.
Fixture provenance/recomposition never substitutes for a Rust
implementation-to-binary comparison. When a gate fails, work returns to the
first writer in released call order whose isolated output exceeds its threshold.

Every open ticket must specify all five of the following before implementation:

1. one named production owner or released boundary;
2. one immutable input fixture, including density and invocation hashes;
3. one named non-ignored test;
4. one exact command and numerical threshold; and
5. one failure-routing rule naming the immediately preceding producer.

A ticket containing “recover,” “wire,” “validate,” or “close” without those five
items is not executable and must be split before work starts. A RED-test ticket
closes when the intended failure is observed and recorded; the corresponding
production ticket remains open until that same test passes without changing its
fixture or tolerance.

### O0 — Freeze the final-Fock oracle for the six owner fixtures

**Why first:** Energy residuals cannot select an owner. Every later ticket needs the exact matrix at an identical density.

**Files:** `scripts/gxtb_h0_lldb_dump.py`, `scripts/test_gxtb_h0_lldb_dump.py`, `app/examples/recovery/gxtb_parity_probe.rs`, `crates/tb/tests/fixtures/gxtb/*/solve_fock.json`.

- [x] Capture the `get_density` entry descriptors that own the solve Fock (`x1`), overlap (`x2`), and accepted input density (`x5`). H0/H1 producer partitioning belongs to O2–O7, not this handoff ticket.
- [x] Write restricted/unrestricted descriptor-shape, exact-extent, finite-value, and per-spin symmetry tests before accepting captures.
- [x] Preserve CLI invocation semantics, including the released binary's non-equivalence between omitted state flags and explicit `--chrg 0 --uhf 0`.
- [x] Freeze accepted-density call 1 for water (`6x6x1`), methane (`8x8x1`), water+ (`6x6x2`), OH (`5x5x2`), SO2 (`17x17x2`), and SF6 (`33x33x2`).
- [x] Validate atom order, binary/geometry/restart SHA-256, `nao`, spin count, column-major extents, symmetry, finite values, and restart-density equality (`<=1e-12`).
- [x] Make `gxtb_parity_probe --binary-fock-capture` reject uncurated multi-call input and emit every cumulative Rust component row against every final binary spin channel.

**Gate O0:** `python3 -m unittest scripts.test_gxtb_h0_lldb_dump` passes; six `solve_fock.json` fixtures validate; Rust replay density differs from fixture density by at most `1e-12` max absolute. No chemistry implementation changes in this ticket.

**O0 evidence (passed 2026-07-13):** 70 Python probe tests pass; the six-case `owner_panel_solve_fock_fixtures_match_frozen_restart_densities` Rust gate passes; all six fixed-density ledger runs exit 0 with replay/reference spin counts equal. Final cumulative Rust-vs-binary Fock relative errors are deliberately still failing: water `2.153e-1`, methane `1.721e-1`, water+ `1.237e-1..1.247e-1`, OH `2.398e-1..2.467e-1`, SO2 `5.154e-1`, SF6 `3.358e-1`.

### O1 — Partition released final Fock into pre-exchange and KFOCK

**Why now:** Exchange is active and large. Subtracting the exact released KFOCK delta prevents it from contaminating earlier owner decisions.

**Files:** same probe files, `crates/tb/tests/fixtures/gxtb/*/kfock.json`, `crates/tb/tests/gxtb_component_boundary.rs`.

- [x] O1.1 Add a failing curated-KFOCK schema test requiring owner-fixture name, invocation-state hash, accepted-density SHA-256, `nao`, `nspin`, matching SCF call, exact AO extent, symmetry, and finite values.
- [x] O1.2 Capture water `get_kfock` entry/return calls and prove which KFOCK call feeds O0 accepted-density solve call 1; do not infer the match from ordinal equality.
- [x] O1.3 Reconcile the matched water delta with `mfx_get_kfock_call2.json` at `<=1e-12` max absolute or document why that historical capture belongs to a different solve call.
- [x] O1.4 Capture matched KFOCK deltas for methane, water+, OH, SO2, and SF6, preserving both spin channels wherever O0 has two.
- [x] O1.5 Materialize `F_pre_exchange_binary = F_final_binary - delta_F_kfock_binary` only in curated fixtures/tests; require exact shape, symmetry `<=1e-12`, and subtraction reconstruction `<=1e-12` max absolute.
- [x] O1.6 Feed the pre-exchange oracle into the existing cumulative ledger without changing production chemistry ownership.

**Gate O1:** all six pre-exchange matrices exist and reconstruct final Fock at `<=1e-12`; unrestricted fixtures contain both spin channels; every legacy KFOCK fixture either matches at `<=1e-12` or has a passing density-mismatch test that excludes it from the oracle.

**O1 evidence (passed 2026-07-13 with documented historical exception):** `get_kfock` call 1 density matches O0 call 1 exactly for all fixtures/spins. Rank-3 KFOCK density/cache descriptors are captured at exact extent; one schema-v2 file per spin stores the matched delta and reconstructed pre-exchange Fock. The owner-panel Rust reconstruction gate passes at `<=1e-12`. Historical `mfx_get_kfock_call2.json` is explicitly not the same state: its water density differs from O0 by `0.7631` max absolute and its delta differs from the matched oracle by `0.1418`; it remains historical evidence, not an O1 oracle. Repeated per-spin `--binary-kfock-delta` ledger inputs pass for all six cases.

### O2 — Close one-electron ownership: H0 return, ACP, and anisotropic H1

**Why before Coulomb:** These density-independent matrices are directly separable and must be removed from the residual first.

**Files:** `scripts/gxtb_h0_lldb_dump.py`,
`scripts/test_gxtb_h0_lldb_dump.py`, `crates/tb/src/xtb/h0.rs`,
`crates/tb/src/xtb/gxtb.rs`, `crates/tb/src/xtb/acp.rs`,
`crates/tb/tests/gxtb_one_electron.rs`,
`crates/tb/tests/gxtb_component_boundary.rs`, and
`crates/tb/tests/fixtures/gxtb/*/{h0_return,acp_isolated,one_electron}.json`.

- [x] **O2.1 — Freeze corrected fixture semantics.** Require O0 invocation and
  density hashes, `[3,Nat]` `binary_lattr`, `h0_return`, `h_acp`, and
  `h0_return_plus_acp`. Reject the old claim that `h0_return == H_EHT`.
- [x] **O2.2 — Capture all six owners.** Curate exact H0 entry/return and
  isolated ACP captures for water, methane, water+, OH, SO2, and SF6; preserve
  omitted versus explicit-zero CLI state and exact descriptor extents.
- [x] **O2.3a — Recover the static H0 writer.** Pin the local-centered formula
  `0.5*(F_col·D_col + F_row·(D_col + (R_col-R_row)S))` with a unit test and
  make it the unconditional `H_H1_static` owner. Water H0-return/ACP parity is
  the first implementation gate.
- [x] **O2.3b — Prove all-six Rust matrix parity.** Generalize the water test to
  a table-driven owner panel using the exact structure, total charge, unpaired
  count, invocation-specific EEQBC/q-vSZP route, and ACP basis. For every case
  assert `H_EHT+H_H1_static == h0_return`, `H_ACP == h_acp`, and total equality,
  each at relative Frobenius `<=1e-10`. Report case and maximum `(row,col)` on
  failure.
- [x] **O2.4a — Capture dipole rank.** Break at current ARM64
  `tblite_scf_potential::add_pot_to_h1+0x410` (`0x100151258` file address), the
  first `add_vmp_to_h1` call. On water and water+ persist the 3-component
  source/integral descriptors (`+0x110/+0xb0`), packed H1 before/after, density
  hash, call-site PC, sign, and per-spin block deltas.
- [x] **O2.4b — Capture quadrupole rank.** Repeat at
  `add_pot_to_h1+0x438` (`0x100151280`) for the 6-component descriptors
  (`+0x180/+0x120`). Vary only accepted density; classify each rank as dynamic
  only when its source or AO delta changes while geometry/invocation remain
  fixed. The two calls are multipole ranks, not spin blocks.
- [x] **O2.5a — Remove static-owner selection.** Delete
  `TB_GXTB_H0_H1_ANISOTROPY_SCALE`; normal runtime always includes the recovered
  static H0 term exactly once.
- [x] **O2.5b — Eliminate semantic traps.** Remove or quarantine every obsolete
  `h0_eht.json` artifact; rename water tests and comments that call the raw H0
  return pure EHT; add a source-policy test rejecting the deleted selector.

**Gate O2:** the following pass: full Python probe suite;
`cargo test -p tb --test gxtb_component_boundary owner_panel_one_electron_fixtures_are_provenance_bound_and_exactly_recompose -- --exact`;
`cargo test -p tb --test gxtb_component_boundary water_dynamic_h1_rank_fixtures_are_o0_bound_ordered_and_spin_exact -- --exact`;
the all-six `gxtb_one_electron` implementation-parity test; and an
`rg 'TB_GXTB_H0_H1_ANISOTROPY_SCALE|h0_eht.json' crates/tb/src crates/tb/tests/fixtures/gxtb`
policy check with no live source/curated-fixture matches. Each of the three per-owner matrix errors is
`<=1e-10`; both later dynamic rank writers have accepted provenance records. O1
fixtures are immutable during O2.

### O3 — Close scalar shell-potential owners in released call order

**Why before AES:** TB1/TB2/TB3/TB4 lower through shared `vat/vsh` descriptors and can be compared without multipole AO lowering.

**Files:** `scripts/gxtb_h0_lldb_dump.py`, `crates/tb/src/xtb/gxtb_shell_tb.rs`, `crates/tb/tests/gxtb_shell_tb.rs`, `gxtb_component_boundary.rs`.

- [x] **O3.1 — Freeze writer order.** On water, SO2, and SF6, capture before/after
  `vat` and `vsh` for the actual released sequence TB1 → TB2 → AES-scalar →
  TB3 → TB4 → D4S-rev → exchange-with-overlap → repulsion → spin →
  `add_pot_to_h1`, with call-site PC and descriptor hashes. Reject a capture
  unless consecutive deltas recompose the final scalar source at `<=1e-12`
  max absolute. AES formula parity remains O4-owned; O3 pins its interleaved
  scalar boundary so TB adjacency is not inferred incorrectly.
- [x] **O3.2 — Close TB1.** Repeat the TB1 boundary on SO2 and SF6; assert the
  atom derivative factor is exactly `0.5` for H/O/S/F, then delete
  `TB_GXTB_TB1_ATOM_DERIVATIVE_SCALE` and add a source-policy test.
- [x] **O3.3 — Close finite TB2.** Compare the finite Rust source vectors and
  AO-lowered matrix with water/SO2/SF6 captures (`1e-12` vectors, `1e-10`
  matrix). Replace `TB_GXTB_TB2_KERNEL` with a geometry-owned finite/PBC
  dispatch enum whose finite branch is not user-selectable.
- [x] **O3.4a — Close TB3 water formula.** Finite tau, shell-only
  energy/potential, and analytic derivative are exact on water.
- [x] **O3.4b — Close TB3 element coverage.** Pass the same source-vector,
  AO-matrix, and `dE/dqsh` gates on SO2 and SF6, then delete TB3 mode/Fock-scale
  selectors while retaining paper equations as direct APIs.
- [x] **O3.5 — Select TB4 owner.** Capture TB4-only `vat/vsh` deltas for the
  three cases; compare binary-shell and paper-atom implementations separately;
  make the unique matching route production and delete `TB_GXTB_TB4_MODE`.
- [x] **O3.6 — Dispose of local residual.** Snapshot and, on any mismatch,
  hardware-watch `vat/vsh` between TB4 exit and `add_pot_to_h1` entry (AES is
  earlier, between TB2 and TB3). If no writer exists on all three cases, delete the
  runtime residual; otherwise persist the exact producer inputs and implement
  its delta. Remove both residual scale variables in either outcome.
- [x] **O3.7 — Prove AO lowering once.** Feed each accepted `vat/vsh` delta into
  the shared Rust lowerer and compare its isolated AO delta, reporting the
  largest `(row,col)` and source family.

**Gate O3:** one non-ignored owner-panel scalar-writer test passes with source
errors `<=1e-12`, isolated AO errors `<=1e-10`, and numerical `dE/dq` errors
`<=1e-10`. `rg 'TB_GXTB_(TB1|TB2|TB3|TB4|.*RESIDUAL).*(MODE|SCALE|KERNEL)' crates/tb/src`
has no production match. Any failure routes to the earliest failing O3 writer;
O4 is forbidden until this gate passes.

O3 passed on 2026-07-13. The three schema-v2 chains have zero writer-adjacency
error and recomposition errors no larger than `1.39e-17`; the final scalar
writer and Fock boundary are bit-identical. `tb3_onsite`, `interaction_list`,
and `local_residual` are absent. Both residual scale selectors and every live
potential/energy/component-set insertion were deleted; the polynomial remains
only as a direct diagnostic primitive. TB1's largest isolated AO error is
`5.55e-17` at water `(1,1)`; TB2/TB3/TB4 remain below `1e-10`. The 18-test
shell-TB derivative suite, 18-test component-boundary suite, 13-test
one-electron suite, 115 Python recovery tests, and selector-policy scan pass.

### O4 — Close AES source and AO-lowering ownership

**Why after scalar terms:** AES is the remaining pre-exchange multipole owner and currently contains the highest-risk inferred all-element adapter.

**Files:** `crates/tb/src/xtb/gxtb_aes.rs`, `crates/tb/src/xtb/gxtb.rs`, `crates/tb/src/scf/scc_potential.rs`, `crates/tb/tests/gxtb_aes.rs`.

- [x] **O4.1a — Freeze H/C/O/S/F AES source descriptors.** Capture accepted
  charges, dipoles, quadrupoles, `vat/vdp/vqp`, and dynamic rank AO records for
  water, methane, SO2, and SF6. Require exact extents, finite values, and
  accepted-density hashes.
- [x] **O4.1b — Add Na/Cl ownership evidence.** Create a provenance-bound NaCl
  accepted-density AES source fixture and its dipole/quadrupole AO rank record.
  Reject the fixture unless its invocation, density, atom order, `nat`, `nao`,
  `nspin`, and every descriptor extent are validated. This is the only missing
  elemental source capture; do not infer Na/Cl behavior from the table alone.
- [x] **O4.2 — Recover the table use site.** Trace the operation consuming
  `pa_aes_dip_scale` on ARM64; if its inputs remain ambiguous, use the
  symbol-rich x86 binary. Recover one operation and its table extent—never fit
  element coefficients from output residuals.
- [x] **O4.3a — Replace the affine adapter.** Add an all-element table/use-site
  test over `Z=1..103`, replace the H/O-derived transform with
  `1 + p_Z*(sqrt(CN_internal + 1e-12) - 1e-6)`, and wire the pre-SCF internal
  CN owner into every model/runtime constructor.
- [x] **O4.3b — Finish elemental source parity.** Compare `vat/vdp/vqp` for
  NaCl at `<=1e-12`; H/C/O/S/F already pass at `<=1.95e-17`.
- [x] **O4.4a — Recover AO lowering.** Prove the released dynamic operation is
  `-0.5*(V_B I_mu,nu + V_A I_nu,mu)` and replay water dipole/quadrupole AO
  deltas at `<=5e-17` max absolute.
- [x] **O4.4b — Close owner-panel AO lowering.** Move methane, SO2, and SF6
  dynamic-rank records from recovery output into curated fixtures, add NaCl,
  and run one table-driven test over every captured spin/rank. Require exact
  source-block ownership and AO relative Frobenius `<=1e-10`; unrestricted
  zero blocks must remain zero and must not be charge-channel broadcasts.
- [x] **O4.5 — Prove all five active branches.** The released five-matrix cache
  contains SD, DD, SQ, DQ, and QQ, and H/C/O/S/F source parity requires DQ/QQ.
  The quadrupole trace gauge is binary-backed and unit-tested; no inactive
  high-order branch remains.
- [x] **O4.6 — Remove route selection.** Production now has one source:
  atom-centered full-Eq.-116 moment derivatives folded into the generic SCC
  potential and lowered by the directed multipole rank calls. Delete
  `TB_GXTB_AES_LEGACY_SCC_PATH`, the fitted transform, replay scratch, and the
  separate AES writeback route. Keep `setvsdq` only as a rejected audit test.
- [x] **O4.7 — Close the density derivative contract.** On the curated owner
  panel, central-difference every independent density element against the AES
  energy using the same fixed multipole-integral bundle and internal CN. Require
  `dE/dP` versus AES Fock `<=1e-10`, reporting case/spin/AO index on failure.

Superseded wording retained for history: the earlier plan proposed a
`setvsdq -> addanisotropich1` production route and inactive DQ/QQ channels.
Binary source and cache evidence disproved both hypotheses; they are forbidden
as implementation assumptions.

<!--
- [ ] **O4.3 — Replace the affine adapter.** Add all-element table/use-site unit
  tests over `Z=1..103`, replace the H/O-derived affine transform, and compare
  `vdp/vqp` on H/C/O/Na/S/Cl/F at `<=1e-12`.
- [ ] **O4.4 — Close AO lowering.** Reuse O2.4 call-site records to reproduce
  each dynamic `addanisotropich1` delta and its spin broadcast at AO relative
  Frobenius `<=1e-10`.
- [ ] **O4.5 — Close absent branches.** Watch DQ/QQ destinations through one
  accepted SCF iteration for water+, SO2, and SF6. If unwritten, exclude them
  from production and retain only direct paper-equation tests.
- [ ] **O4.6 — Remove route selection.** Make
  `setvsdq -> addanisotropich1` the sole production path and delete
  `TB_GXTB_AES_LEGACY_SCC_PATH` plus any fitted AES transform switches.
-->

**Gate O4:** `cargo test -p tb --test gxtb_aes` and the AES library filter
pass from a clean invocation; H/C/O/Na/S/Cl/F `vat/vdp/vqp` errors are
`<=1e-12`; every curated spin/rank AO delta has relative Frobenius `<=1e-10`;
and `dE/dP` agrees with AES Fock at `<=1e-10`. The production-source scan has
no AES route selector, fitted affine transform, replay scratch, or production
`setvsdq` call. O5 is the only permitted next ticket.

**O4 passed 2026-07-13.** Exact source maximum errors are water
`6.94e-18`, methane `1.39e-17`, SO2 `1.73e-18`, and SF6 `1.95e-17` after
Fortran quadrupole packing conversion; NaCl is `3.47e-18`. Across water,
water+, methane, SO2, SF6, and NaCl, the worst dynamic-rank AO relative
Frobenius error is `5.94e-14`. Across water, methane, water+, OH, SO2, SF6,
and NaCl, every independent symmetric density derivative agrees with AES Fock;
the worst absolute error is `5.60e-14`. The six-test integration suite,
11-test AES library suite, `cargo check`, and source-exclusivity scan pass.
The full reference suite now has one downstream failure: water convergence
(O10). The methane named-vs-assembled dynamic Fock mismatch was closed in O5 by
separating H0-adapted and normal-SCF integral ownership.

### O5 — Re-ledger and prove pre-exchange closure

**Files:** `app/examples/recovery/gxtb_parity_probe.rs`, `crates/tb/tests/gxtb_component_boundary.rs`, `var/gxtb_recovery/` generated reports.

- [x] **O5.1 — Emit a fixed ledger.** For every O0 density/spin, expose immutable
  production checkpoints for normal q-vSZP overlap, one-electron H0/ACP,
  SCC/pre-exchange Fock, dense exchange, and final Fock. Gate their exact
  recomposition against the named component surface.
- [x] **O5.2 — Localize the residual.** Compare every cumulative row with the
  corresponding released writer boundary and report case, spin, component,
  `(row,col)`, absolute error, and relative Frobenius error.
- [x] **O5.2a — Correct integral ownership.** Keep H0-adapted integrals solely
  for EHT/H0. Add a separately named normal q-vSZP `scf_integrals` bundle and
  route every fixed-density charge/multipole/exchange consumer through it.
- [ ] **O5.3 — Freeze full pre-exchange closure after O7/O10.** Compare the
  complete released scalar tail plus electronic and classical terms with O1
  `pre_exchange_fock` for every spin. O6 proved exchange assembly but the full
  boundary still consumes unrestricted-spin and current-charge repulsion/D4
  owners; do not pull those dependencies back into O6.

**Gate O5 (passed 2026-07-13):** all ten owner/spin matrices recompose from the
named production stages at `<=1e-12`; overlap and one-electron checkpoints are
exact. The released-oracle residual is localized after the closed O2–O4
writers: electronic-only pre-exchange relative error is `1.25e-2..5.63e-2`,
and enabling D4/repulsion changes it only marginally. The first absent binary
writer is `post_d4_with_overlap`; proceed only to O6 exchange ownership.

### O6 — Close released exchange source ownership

**Why only now:** O5 proves all earlier named sources and AO lowering recompose
exactly. Exchange can now be split into its scalar `get_potential_w_overlap`
source and dense KFOCK cache without compensating O2–O4 errors.

**Files:** `crates/tb/src/xtb/gxtb_exchange/`, especially `dense_fock.rs`,
`get_gons.rs`, and `kfock/`; `scripts/gxtb_kfock_worker_gdb.py`;
`scripts/test_gxtb_kfock_worker_gdb.py`;
`crates/tb/tests/gxtb_dual_exchange_ledger.rs`;
`crates/tb/tests/fixtures/gxtb/water/exchange_scalar_worker.json`.

- [x] **O6.0a — Prove the released scalar call owner.** The symbol-rich x86
  call graph must show `get_potential_w_overlap -> get_onsite_kmatrix ->
  get_gons`, followed by `get_kfock`, and identify the exact exchange object,
  vtable slots, and cache descriptor offsets. Record addresses and the Docker
  invocation in `docs/gxtb-exchange-decision-log.md`.
- [x] **O6.0b — Freeze four scalar-source fixtures.** Extend
  `scalar_writer_chain.json` to water, methane, SO2, and SF6. Each fixture must
  contain invocation/density/source hashes, `qsh`, exact shell/spin extents,
  `vsh_before`, `vsh_after`, and `delta_vsh` at the
  `post_d4_with_overlap` return. Assert exact descriptor extents, zero
  non-charge spin channels, and `after-before=delta` at `<=1e-15`.
- [x] **O6.0c — Pin the cache-to-potential mapping.** Break immediately after
  x86 `get_onsite_kmatrix` and after `get_kfock`; identify the exact descriptor,
  shape/order, writer boundary, and potential destination. Add a fixture test
  equating the final descriptor to captured `delta_vsh` at `<=1e-12`.
- [x] **O6.0d — Observe the four-case RED formula gate.**
  `owner_panel_released_exchange_scalar_cache_matches_production_source` uses
  the frozen O0 density and scalar-writer `qsh`, calls the normal production
  source generator, and reports every case rather than stopping at the first.
  The unchanged test fails because production returns zero: water
  `3.0311265454653347e-2`, methane `1.0210612150540673e-2`, SO2
  `3.0259857316171368e-2`, and SF6 `4.0436068646546031e-2` maximum absolute.
- [x] **O6.0e — Locate the exact scalar-response stores.** In the ptrace-enabled
  x86 run, force the `.A` worker at `0x1bd2412`; identify every instruction that
  writes rank-2 `cache+0x428`. Record each store PC, loop index meaning,
  destination shell/spin ordering, and every read descriptor/offset in
  `docs/gxtb-exchange-decision-log.md`. Gate: a software breakpoint hits each
  listed store on water, no unlisted store changes `cache+0x428`, and the final
  dump matches `exchange_scalar_cache.json` at `<=1e-12`.
  Execute this as three atomic steps:
  1. create `scripts/gxtb_kfock_worker_gdb.py` plus unit tests that reject a
     missing store PC, descriptor offset, shell/spin index, or final cache dump;
  2. start qemu in the existing all-guards-off container from a clean run
     directory with
     `docker exec gxtb-o6-x86 sh -lc 'rm -rf /tmp/o6-water && mkdir /tmp/o6-water && cd /tmp/o6-water && OMP_NUM_THREADS=1 qemu-x86_64 -g 1234 /work/ref/xtb-gxtb/gxtb_x64/bin/xtb --gxtb --sp --molden 0.0 /work/crates/tb/tests/fixtures/gxtb/water/water.xyz'`;
  3. attach with
     `docker exec gxtb-o6-x86 gdb-multiarch -q -x /work/var/gxtb_recovery/o6_exchange_scalar_cache/o6_0e_store_map.gdb /work/ref/xtb-gxtb/gxtb_x64/bin/xtb`,
     then run `python3 -m unittest scripts.test_gxtb_kfock_worker_gdb` and
     `cargo test -p tb --test gxtb_component_boundary water_exchange_scalar_worker_store_map_is_complete -- --exact --nocapture`.
  The Docker precondition is itself checked with
  `docker inspect gxtb-o6-x86 --format '{{json .HostConfig.CapAdd}} {{json .HostConfig.SecurityOpt}} {{.HostConfig.Privileged}}'`;
  it must report `CAP_SYS_PTRACE`, `seccomp=unconfined`,
  `apparmor=unconfined`, and `true`.
- [x] **O6.0f — Prove scalar-term causality by mutation.** At the O6.0e worker
  entry, zero one candidate input descriptor at a time—starting with
  `cache+0x218` and `cache+0x2f0`—and capture the resulting `cache+0x428` delta.
  Persist descriptor hashes, the mutation, and output vector in a water worker
  fixture. Gate: the accepted contributing set reconstructs the unmodified
  output at `<=1e-12`; a rejected input changes it by `<=1e-14`. If the effects
  are non-additive, capture the smallest interacting pair instead of fitting a
  coefficient.
- [x] **O6.0g — Translate the scalar worker into a pure replay.** Implement a
  test-only, side-effect-free Rust replay using only O6.0e/O6.0f-proven inputs,
  including restricted spin scale `0.5`. Gate:
  `water_exchange_scalar_worker_replay_matches_released_cache` passes with
  vector max-absolute `<=1e-12`; finite-difference energy probing is diagnostic
  only and cannot be the production formula.
- [x] **O6.1 — Freeze the dense-delta baseline.** Compare Rust KFOCK alone with
  the density-matched O1 delta on every owner/spin matrix and report the worst
  AO element; current relative error is `0.440..0.518`.
- [x] **O6.2 — Close the source element domain before production wiring.**
  Capture live source descriptors for C/S/F and a NaCl probe at the same worker
  boundary used for H/O. Recover the parameter-table extent from the x86 object
  and add `gxtb_exchange_source_tables_cover_supported_elements`. Gate: the
  constructor succeeds for every `Z=1..103`, each row is finite and mapped to
  the released index, and no H/O-only match or `unsupported Z` branch remains
  under `crates/tb/src/xtb/gxtb_exchange/`.
- [x] **O6.3 — Implement the scalar owner on all four fixtures.** Move the
  O6.0g replay into the selected source object, populate `vsh_exchange`, and
  lower it exactly once through the shared overlap lowerer. Gate: the unchanged
  O6.0d test turns GREEN with source max-absolute `<=1e-12`; a new isolated AO
  comparison is `<=1e-10` relative Frobenius; symmetric-density duality is
  `<=1e-10`. Any source failure returns to O6.0g; any AO-only failure returns to
  the shared overlap lowerer, not the scalar formula.
- [x] **O6.4a — Freeze the released product-source handoff.** Capture public
  `get_kfock` call 1 after restoring each fixture's exact `xtbrestart`; at
  `0x1bd19b5`, serialize the rank-2 line-3220 product source for every one of
  the ten O0-bound spin matrices. Bind each transcript to binary, invocation,
  restart, density, and matrix hashes in
  `dense_product_source_handoff.json`. Gate:
  `python3 -m unittest scripts.test_gxtb_kfock_worker_gdb` must execute eight
  tests and reject a missing spin, wrong extent, or changed transcript hash.
- [x] **O6.4b — Reject the current shared constructor.** At each O0 density,
  construct the normal AO-gamma product source used by both the Eq.156 and
  live-shell selectors and compare it directly with the O6.4a matrix. Gate:
  `cargo test -p tb --test gxtb_dual_exchange_ledger o6_4_released_product_source_rejects_current_shared_route_candidate -- --exact --nocapture`
  passes only by observing a mismatch `>1e-12` on all ten matrices and
  reporting every maximum; currently `6.31e-4..8.12e-3`.
- [x] **O6.4c — Localize the defect before changing production.** In a
  diagnostic-only solver, express each released handoff in the existing
  three-plane family `(P*S, 0.5*S*P*S, P)`. Gate: all ten recompositions are
  `<=1e-12` (observed worst `4.13e-13`). This proves downstream lowering is
  sufficient; recovered per-state coefficients are forbidden in production.
- [x] **O6.4d — Map rendered Eq.153 onto the handoff fields (discovery only).** Read Eq.153 only
  from `tmp/pdfs/gxtb_si_render/page-077.png`. In
  `o6_4_eq153_handoff_candidates_are_exhaustive`, compare the released matrix
  against the unfitted candidates `gamma∘P`, `gamma∘(SP)`,
  `gamma∘(PS)`, `gamma∘(SPS)`, and the exact sums implied by the four
  rendered terms after factoring the existing handoff. Gate: the test prints
  all ten per-candidate maxima and either finds one state-independent candidate
  at `<=1e-12` on all ten matrices or records that every candidate fails. A
  per-state fit or scale is an automatic failure. This exhaustive inverse-based
  search is an ignored recovery diagnostic, not a release gate; it must also
  print the forward residual `||S X S - Eq153Bracket||`.
- [x] **O6.4e — Recover the upstream writer sequence.** Water x86 capture pins
  the shell, onsite-FX, onsite-RI, and non-writing DAXPY stages. The ten-matrix
  Rust replay test is named `o6_4_writer_sequence_is_exact_on_ten_matrices` and
  claims only exact writer-sequence reconstruction against frozen binary
  handoffs. It does not claim ten-matrix binary mutation causality. O6.4f
  closes the source; no further coefficient fitting, mutation experiments, or
  alternate Eq.153 candidates are permitted unless O6.6 disproves the binary
  handoff identity.
- [x] **O6.4f — Implement one invariant product-source constructor.** Write a
  failing ten-matrix test named
  `o6_4_invariant_product_source_matches_released_handoff`, implement only the
  state-independent Eq.153/O6.4e constructor, and leave all route selectors
  unchanged until it passes. Gate: max absolute `<=1e-12` for all ten matrices,
  exact shapes/order, no fixture values read by production, and no molecule,
  element-combination, charge, spin, or density-hash branch.
- [x] **O6.5a — Wire the invariant constructor into one explicit runtime path.**
  The normal KFOCK owner requires charge-channel `qsh` and refreshes from each
  accepted density. Its exact named gate must prove: `qsh` comes from that
  density; unrestricted alpha/beta share charge `qsh` but retain separate
  density matrices; no `qsh` survives a later call; missing `qsh` is an error;
  fixed/Eq.156 diagnostic constructors remain callable but are not fallbacks.
  Environment selectors already deleted during recovery remain deleted.
- [x] **O6.6 — Close isolated dense KFOCK.** Run
  `o6_6_owner_panel_isolated_dense_kfock_matches_released` over each of the ten
  owner/spin matrices. Require Rust KFOCK relative Frobenius `<=1e-10`, maximum
  absolute element `<=1e-10`, symmetry `<=1e-12`, and exact zero in
  binary-zero spin blocks. Record the worst owner/spin/index in the tracker;
  source failures route to O6.4f and AO-only failures to the dense handoff.
- [x] **O6.7 — Close exchange assembly.** Run
  `o6_7_owner_panel_exchange_assembly_matches_released` after O5 recomposition
  and O6.3 scalar gates. Require, on all ten matrices: binary pre-exchange plus
  Rust KFOCK equals binary final; production pre-exchange plus Rust KFOCK equals
  production final; and production final-minus-pre equals Rust KFOCK, each at
  `<=1e-10`, with named recomposition `<=1e-12`. Full production pre-exchange
  comparison is a dependency diagnostic routed to O7/O10.
- [x] **O6.5b — Delete remaining alternate normal-runtime wiring.** Only after
  O6.7 passes, remove stale normal-path aliases or alternate wiring. Keep
  explicit diagnostic constructors callable. Require the source/weight/scale
  policy scan to remain empty; do not recreate a selector to test cleanup.

**Gate command O6:**

```text
cargo test -p tb --test gxtb_dual_exchange_ledger o6_4_invariant_product_source_matches_released_handoff -- --exact --nocapture
cargo test -p tb --test gxtb_dual_exchange_ledger o6_5a_runtime_qsh_is_density_bound_spin_shared_and_fresh -- --exact --nocapture
cargo test -p tb --test gxtb_dual_exchange_ledger o6_6_owner_panel_isolated_dense_kfock_matches_released -- --exact --nocapture
cargo test -p tb --test gxtb_dual_exchange_ledger o6_7_owner_panel_exchange_assembly_matches_released -- --exact --nocapture
cargo test -p tb --test gxtb_dual_exchange_ledger -- --nocapture
```

Each exact command must visibly report `running 1 test`; a zero-test filter is
an automatic failure. The full ledger intentionally excludes the ignored
O6.4d discovery and full-pre-exchange dependency diagnostics. O6 passes only
when scalar-source/cache errors are `<=1e-12`, isolated KFOCK and exchange
assembly errors are `<=1e-10`, and this policy scan is empty:

```text
rg 'TB_GXTB_(KFOCK_SOURCE|EXCHANGE_WEIGHT|.*EXCHANGE.*SCALE)' crates/tb/src
```

**O6 closure (2026-07-13):** the ten isolated matrices pass at worst relative
`1.1872695394649688e-15` and maximum absolute
`1.2212453270876722e-15`. Binary exchange assembly passes at worst
`1.3322676295501878e-15`; both production recomposition checks pass at worst
`8.8817841970012523e-16`. The full ledger reports 11 passed and three ignored
diagnostics. The 302-test exchange suite reports 301 passed and one ignored O11
derivative obligation.

### O7 — Close unrestricted spin ownership

**Files:** `crates/tb/src/xtb/gxtb_spin.rs`, `crates/tb/src/scf/fock.rs`, water+/OH fixtures and tests.

- [x] **O7.1 — Freeze two unrestricted boundary fixtures.** At the O0 water+
  and OH densities capture W0 table indices/values, shell magnetization,
  magnetization-channel shell potential, charge/magnetization matrices before
  conversion, and released alpha/beta AO deltas. Bind every array to density,
  geometry, basis, and invocation hashes.
- [x] **O7.2 — Close W0 and shell potential.** Reproduce every W0 lookup and
  shell potential value at max-absolute `<=1e-12`; reject any atom-vs-shell or
  packed-spin ambiguity with explicit shape tests.
- [x] **O7.3 — Close spin energy/Fock duality.** For every independent
  alpha/beta symmetric density element, require central `dE_spin/dP` to match
  isolated spin Fock at `<=1e-10`; separately pin the energy prefactor and sign.
- [x] **O7.4 — Close channel conversion.** Test the charge/magnetization to
  alpha/beta transformation elementwise, including exact binary-zero blocks,
  then compare isolated alpha and beta AO deltas at relative `<=1e-10`.
- [x] **O7.5 — Re-run the complete owner panel.** O6's ten pre/final matrices
  must remain `<=1e-10`; restricted fixtures must be bitwise unchanged.

**Gate command O7:**

```text
cargo test -p tb --test gxtb_dual_exchange_ledger o7_owner_panel_unrestricted_spin_is_exact_and_dual -- --exact --nocapture
```

O7 passes when water+/OH alpha and beta AO errors and spin duality errors are
each `<=1e-10`, integrated magnetization differs from requested unpaired count
by `<=1e-10`, and the full O6 command still passes.

**O7 closure (2026-07-13):** the two provenance-bound fixtures reproduce the
released W0 table with zero error and shell spin potential at worst
`2.1684043449710089e-19`. Rebound spin energies agree at worst
`7.2858385991025898e-16 Eh`; independent symmetric alpha/beta density
perturbations close energy/Fock duality at `9.5765062546604440e-12`; and the
causal writer-reset experiment reproduces released alpha/beta AO deltas at
worst `2.7755575615628914e-16`. The released qsh magnetization convention
integrates to `-1`. Rizin/GDB prove `add_pot_to_h1_.A` calls
`updown_to_magnet_3` at `0x122fd20`, so the dual potential map uses full
sum/difference. O6's ledger and 302-test exchange suite remain unchanged.

### O8 — Close fixed-density electronic energy accounting

**Files:** `crates/tb/src/xtb/gxtb.rs`, `app/examples/recovery/gxtb_parity_probe.rs`, component tests.

- [x] **O8.1 — Generate the runtime owner inventory.** The fixed-density ledger
  enumerates exactly one energy and one Fock producer for combined H0/ACP,
  TB1–TB4, AES, released exchange, and spin. Released exchange has two Fock
  channels (scalar overlap response and dense KFOCK cache) under one energy
  owner. The gate rejects duplicate/missing rows or producers, zero-weight or
  unnamed contributions, empty Fock channels, and diagnostic fallbacks.
- [x] **O8.2 — Close owner duality one row at a time.** Run symmetric density
  perturbations for every independent AO element on water, methane, water+,
  OH, SO2, and SF6. Each named owner must satisfy `|dE/dP-F|<=1e-10` before the
  next owner is enabled in the subtotal.
- [x] **O8.3 — Freeze and match the released electronic subtotal.** At each
  exact O0 density, capture the released writer sequence. Because D4 and
  repulsion are interleaved with electronic writers, construct the electronic
  oracle from the exact H0/ACP, TB1, TB2, AES, TB3, TB4, exchange, and spin
  writer deltas; exclude entropy, D4, repulsion, and interactions. Require each
  named component, their sum, and the reported Rust electronic subtotal to
  match `<=1e-10 Eh`.
- [x] **O8.4 — Delete accounting scaffolding.** Remove duplicate diagnostic
  additions and runtime zero-weight metadata; paper-only alternatives remain
  direct APIs/tests and cannot appear in the owner inventory.

**Gate command O8:**

```text
cargo test -p tb --test gxtb_component_boundary o8_owner_panel_fixed_density_electronic_energy_is_exactly_owned_and_dual -- --exact --nocapture
```

O8 passes only when all owner dualities and six electronic subtotals are
`<=1e-10`, named energies sum exactly to the reported subtotal, and O6/O7
remain green.

**O8.2 closure (2026-07-13):** the six-owner, 1,557-perturbation gates close
combined H0/ACP at `5.27e-12`; TB1–TB4 at `1.76e-11`, `6.44e-12`,
`1.53e-11`, and `7.33e-12`; and joint scalar+dense released exchange at
`9.21e-11`. Existing AES and spin gates remain `<=1.05e-13` and `9.58e-12`.
The exchange RED exposed and fixed two real runtime ownership defects:
`vsh_exchange` was omitted from the named/normal AO Fock, and unrestricted
scalar response incorrectly contracted the summed density with restricted
scale `0.5`. It now sums the released scale-1 worker replay separately over
alpha and beta and converts charge/magnetization scalar sources to physical
alpha/beta Focks before adding the already spin-resolved dense cache. No new
binary coefficients or selectors were introduced.

**O8.3/O8.4 closure (2026-07-13):** fixed-density x86 replay restores and
verifies each exact O0 density after `next_density`, then records the complete
released writer chain. All six full chains recompose exactly. Rust matches all
48 electronic owner components at worst `2.84e-14 Eh` and all six electronic
subtotals at worst `2.13e-14 Eh`. The row comparison exposed a real ownership
split hidden by an already-correct total: released TB1 owns first-order onsite,
whereas released TB2 owns first-order fixed-reference offsite plus second-order
quadratic response. Production and isolated surfaces now use that split.
Electronic-only and full fixed-density ledgers are explicit APIs; the
`TB_GXTB_FIXED_DENSITY_INCLUDE_CLASSICAL_DYNAMIC` selector is deleted.

### O9 — Close live electronic SCF state transitions

**Why before repulsion/D4 ownership:** O8 closes every electronic producer at a
fixed density. O9 now isolates eigensolve, occupation, density, projection, and
mixer semantics while feeding any not-yet-owned classical writeback from frozen
released cycle records. O10 replaces those frozen inputs with Rust producers.

**Known first O9 transition:** activating the O8.2 variational scalar+dense
exchange owner changes the public water trajectory from the former dense-only
heuristic: Rust now converges in 23 iterations versus the released 9. Do not
relax the old `<=10` cycle-difference assertion or remove the scalar response.
The test is an explicit ignored O9 obligation until O9.1 cycle records identify
the first eigensolve/occupation/density/mixer divergence.

**Files:** `crates/tb/src/scf/`, `crates/tb/src/xtb/singlepoint.rs`,
`crates/tb/tests/gxtb_fsolve.rs`, cycle fixtures.

- [x] **O9.1 — Freeze electronic cycle records.** For water, CO2, NaCl, H2S,
  SO2, and SF6 capture cycles 1–3 and final: input Fock/overlap, occupations,
  orbital energies, output density, qat/qsh, mixer input/output, residual norms,
  convergence flags, and any classical potential as a separately hashed frozen
  input. Gate: a schema test rejects missing cycles, mismatched hashes, or
  non-symmetric density/Fock blocks.

  **Capture substatus (2026-07-13):** the exact RED schema gate executes one
  test. Symbol-rich x86 capture is complete for all six exact final-panel
  geometries, with terminal cycles `9/8/9/7/8/8`. Every cycle records source
  state, solve Fock/overlap, eigensolve outputs, density, `qat`, `qsh`, and the
  returned convergence residuals/booleans. Before curating fixtures, derive
  the separately hashed frozen classical Fock as
  `F_released - F_O8-electronic`; the gate rejects using the aggregate released
  Fock or an empty placeholder as a classical oracle.
- [x] **O9.2 — Close cycle 1 eigensolve through projection.** Starting from the
  frozen cycle-1 Fock and overlap, compare orbital energies `<=1e-10`,
  occupations `<=1e-12`, density `<=1e-10`, and qat/qsh `<=1e-10`, in that
  order. Stop at the first failing field and change only its producer.
- [x] **O9.3 — Close the mixer and convergence predicate.** Feed the frozen
  pre-mix state; compare residual vector, mixed state, every scalar norm, and
  each boolean convergence condition exactly. No tolerance or damping change
  is allowed while an upstream numeric field fails.
- [x] **O9.4 — Close transitions 1→2 and 2→3.** Replay each transition using
  O8 electronic owners plus the frozen classical input. Require every O9.2 and
  O9.3 threshold on both transitions.
- [x] **O9.5 — Close final electronic-only trajectories.** Replay to the frozen
  terminal cycle and match iteration count, convergence reason, density, and
  charges. This is a solver/state gate, not total-energy acceptance.

**Gate command O9:**

```text
cargo test -p tb --lib scf::fock_diis::tests::o9_5_six_case_released_staged_fock_mixer_trajectories_match -- --exact --nocapture
cargo test -p tb --test gxtb_fsolve o9_5_six_case_terminal_electronic_trajectories_match -- --exact --nocapture
```

O9 passes only when all six trajectories meet the field thresholds above with
classical inputs clearly marked `frozen_oracle`; no O10 production owner may be
silently enabled.

**O9 closure (2026-07-13):** x86 live dispatch is cycle-1 identity, cycles 2--3
simple full-Fock damping by `0.2`, and constrained Pulay DIIS from cycle 4 with
seven raw-Fock vectors and history beginning at cycle 3. The convergence vector
is exactly `F_raw(c)-F_mixed(c-1)`. Schema v3 records all cycles and defines the
frozen classical input at the correct pre-mixer boundary. Production staged
mixing matches at `6.40e-15`; terminal all-cycle eigensolve/projection closes at
`9.46e-11` density and `8.45e-11` qsh/qat. O10.1 is next.

### O10 — Close classical ownership and full finite SCF acceptance

**Files:** `crates/tb/src/xtb/calculator.rs`, `gxtb.rs`, D4 model,
`crates/tb/src/xtb/singlepoint.rs`, `gxtb_molecule_charge_parity.rs`.

- [x] **O10.1 — Freeze fixed-density classical boundaries.** At each O0 density
  capture atomic increment, repulsion energy/potential, D4 energy, and every D4
  writeback with before/after values and hashes. Gate: writer deltas recompose
  each return at `<=1e-12`.
- [x] **O10.2 — Classify D4 self-consistency.** Perturb one independent density
  element while holding geometry fixed. A D4 Fock owner is active only if the
  released writeback changes above `1e-12` and analytic `dE/dP` matches it at
  `<=1e-10`; otherwise production must not write a D4 density potential.
- [x] **O10.3 — Select the repulsion owner.** Compare released linear and paper
  quadratic routes independently against O10.1. The unique route meeting both
  energy and potential `<=1e-10` becomes unconditional; delete its selector.
- [x] **O10.4 — Replace O9 frozen classical inputs.** Enable one accepted Rust
  classical producer at a time and rerun the O9 cycle gate. The Rust value must
  match the formerly frozen field at `<=1e-10` before enabling the next owner.
- [x] **O10.5 — Prove exactly-once total accounting.** Add named classical
  energies once to the O8 electronic subtotal; an inventory test rejects any
  duplicate in calculator/singlepoint reporting.
- [x] **O10.6 — Close and unignore finite acceptance.** Match final density,
  charges, total energy, convergence reason, and iteration count; then remove
  `#[ignore]` and rerun the ordinary six-case command unchanged.

**Gate command O10:**

```text
cargo test -p tb --test gxtb_classical -- --nocapture
cargo test -p tb --lib scf::driver::tests::o10_6_live_six_case_driver_matches_raw_diis_state_and_handoff_trajectories -- --exact --nocapture
cargo test -p tb --test gxtb_molecule_charge_parity o10_six_case_full_finite_scf_matches_released -- --exact --nocapture
```

All six cases must run unignored with every O10.1 fixed-density classical value
and active duality `<=1e-10`, total-energy error `<=2e-4 Eh`, atomic charge RMS
`<=2e-4 e`, and frozen convergence/iteration semantics. Passing O10 advances
to both `FIXED-DENSITY-PARITY` and `FINITE-SCF-PARITY`.

**O10 closure (2026-07-13):** the fixed-density classical gates close at
`1.450e-15` for the full classical Fock, `2.304e-15 Eh` for D4 pair energy,
`5.421e-19` for its potential, and `4.662e-18 Eh` for non-SC ATM. The normal
runtime owns atomic increment plus ATM pre-SCF and current-charge repulsion plus
D4 pair in the SCF ledger; no selector or alternate normal route remains.

The live six-case causal gate separates four contracts and executes exactly one
test: raw Fock, released staged Fock mixing, eigensolve output density, and
solved-state handoff. Its worst raw/DIIS Fock errors are both `1.165e-11`, its
worst density error is `9.355e-11`, and adjacent-cycle handoff is exact within
`1e-14`. The released terminal counts are exactly `9/8/9/7/8/8`. Public finite
acceptance is unignored; worst total-energy and atomic-charge RMS errors are
`1.033482e-8 Eh` and `3.383763e-7 e`.

No DIIS regularizer or portability fallback was added. x86 recovery and live
instrumentation localized the apparent cycle-4 DIIS defect to inconsistent
redundant-triangle ownership: trace snapshots were canonicalized while the
production mixer consumed noncanonical storage. Canonicalizing once before
both trace and DIIS restores the released coefficients. A second live defect
was the unrelated range-I eigensolver dropping an occupied AO at cycle 6;
g-xTB now uses the released full generalized eigensolve. The generic SCC state
mixer is bypassed, so the sole g-xTB SCF mixer is the recovered full-Fock
identity/damping/DIIS route and the solved state is handed directly to the next
cycle.

### O11 — Assemble finite analytic gradients

**Files:** EEQBC/q-vSZP derivative modules, ACP, shell-TB, AES, exchange, repulsion/D4, `singlepoint.rs`, gradient tests.

- [x] **O11.1 — Freeze the gradient inventory.** Generate the active O2–O10
  owner list from runtime assembly and fail if an owner lacks one named
  coordinate derivative or if an inactive owner contributes.
- [x] **O11.2 — Close pre-SCF response.** Execute these gates in order; a
  focused mathematical proof does not substitute for the immutable owner
  panel.
  - [x] **O11.2a — Focused EEQBC/q-vSZP response.** Separate the normal SCF
    descriptor basis/integrals from the H0-adapted basis/integrals and
    differentiate the normal-basis Pulay, static-H1, ACP, TB/AES, and
    live-`qsh` KFOCK overlap channels through the same fixed-density scalar.
    The water Cartesian chain passes at `1.665e-10 Eh/bohr` gradient and
    `1.404e-10` sigma; the larger descriptor-adjoint fixture passes at
    `4.679e-10` maximum error.
  - [x] **O11.2b — Six-owner EEQBC/q-vSZP gate.** Bind water, methane, water+,
    OH, SO2, and SF6 to their O0 accepted densities. First create the missing
    integration test `crates/tb/tests/gxtb_gradient.rs` with the exact name
    `o11_2_eeqbc_qvszp_geometry_matches_central_difference`; the gate does not
    exist until `cargo test ... -- --exact --nocapture` visibly reports
    `running 1 test`. Report all six cases and require gradient and sigma
    component error `<=2e-6`. A failure routes first to EEQBC/CN, then q-vSZP
    descriptor derivatives, then AO-integral response.
    The exact gate now runs one test over all six accepted densities. Worst
    gradient/sigma errors are `2.670e-9`/`3.201e-9` (SF6). A focused
    derivative-integral gate found and fixed the AO response convention:
    q-vSZP coefficient derivatives now use the same column-centered forward
    multipole kernel as runtime construction; overlap, dipole, and quadrupole
    derivative errors are `2.776e-11`, `2.087e-11`, and `3.835e-11`.
  - [x] **O11.2c — Recover the released H0/ACP call contract.** From the
    completed x86 Ghidra program, export the `.A` implementations of
    `get_acp_gradient`, `get_pv_overlap_deriv_0d`,
    `get_hamiltonian_gradient`, and `get_anisotropy_gradient`. At their live
    water call sites record argument descriptors, shapes, and accumulation
    targets. The released order is ACP overlap -> H0 Hamiltonian -> H0
    anisotropy; no combined generic Rust row is evidence of parity.
    Live before/after capture proves that all three writers receive the same
    rank-2 `3 x 3` gradient/sigma descriptors. ACP and H0 mutate both targets;
    anisotropy mutates gradient only and leaves all nine sigma values exactly
    unchanged. The released water anisotropy maximum is `2.686e-4`.
  - [x] **O11.2d — Gate H0/static-H1/ACP subowners.** Central-difference six
    separately reported chains on the same six densities: EHT scaled overlap,
    shell-distance polynomial, CN shell energies, q-vSZP basis adaptation, ACP
    auxiliary overlap, and ACP CN coefficient response. Report static
    local-centered H1/anisotropy separately if O11.2c proves that owner.
    Require every Cartesian component `<=2e-6`; only then promote the combined
    `H0Acp` inventory row.
    The exact six-density H0/ACP gate passes with worst gradient/sigma errors
    `1.069e-9`/`4.390e-9`. It exposed and fixed a shared factor-of-two defect in
    the CN shell-energy response: the derivative of
    `0.5*(epsilon_i+epsilon_j)` must retain the half before symmetric density
    contraction. ACP overlap is within `1.616e-9`; the released ACP CN scale
    makes its coefficient response an analytic zero. The separate static-H1
    field writer passes all six cases at `3.821e-13`, reproduces the released
    water `2.686e-4` maximum, and has exact-zero sigma. Normal runtime now
    accumulates ACP -> H0 -> anisotropy in the released order.
- [x] **O11.3 — Close electronic response in binary order.**
  - [x] **O11.3a — TB/AES component gates.** Central-difference TB1–TB4 and
    all five AES ranks independently on the six O0 densities before enabling
    any total-gradient assembly.
  - [x] **O11.3b — Recover the released exchange-gradient contract.** Ghidra
    and live x86 prove that `get_gradient_w_overlap` invokes both
    `get_gmulliken_derivs_0d` and `get_gbocorr_derivs_0d`. Decompile their `.A`
    implementations and identify whether the complete released exchange
    response includes, recomputes, or omits coordinate response of `gamma`,
    live `cache+0x1a0`, and same-shell `cache+0x290`. Do not infer this from
    symbol names or the old product table.
  - [x] **O11.3c — Replace and gate released exchange response.** Delete the
    stale product-table derivative only after O11.3b supplies the exact owner
    map. Gate Mulliken, BO correction, overlap/Pulay, and any recovered live
    cache response separately, then require their exactly-once sum to match a
    fixed-density central difference at `<=2e-6`.
  - [x] **O11.3d — Resolve spin response.** Run the same breakpoint spine on
    water+ and OH. Rendered SI Eq. 121 already proves the element-only spin
    constant has exact zero explicit coordinate response. Prove that the
    nonzero overlap response of shell magnetization in Eqs. 122-123 enters once
    through the final-potential/H0 Pulay assembly, prove no separate
    spin-gradient writer exists, then gate alpha/beta response separately.
- [x] **O11.4 — Close classical response in released order.** The live x86
  route executes D4S-rev 3b/2b before exchange and g-xTB repulsion after
  exchange. Gate D4 2b pair, CN, and accepted-charge chains; repair and gate
  D4 3b raw-`rdamp`; then gate repulsion distance, CN, and accepted-charge
  chains. The atomic increment remains an analytic zero. Add each owner once.
- [x] **O11.5 — Assemble total gradients only after component gates pass.** Sum
  the already-gated named derivatives once and compare central differences on
  water, methane, water+, OH, SO2, and SF6.
- [x] **O11.6 — Match released gradients and invariants.** Freeze released
  gradients before implementation changes; compare the six cases and enforce
  translation/rotation sum rules with thresholds declared in the fixture.

**Gate commands O11:**

1. `cargo test -p tb --test gxtb_gradient -- --nocapture` — all 11
   component/ledger tests must pass.
2. `cargo test -p tb --lib xtb::singlepoint::runtime_guard_tests::o11_6_runtime_qvszp_adjoint_vectors_match_x86_water_writer_sequence -- --exact --nocapture`
   — must report `running 1 test` and match the x86 CN/charge vectors at
   `<=1e-7`.
3. `cargo test -p tb --lib xtb::singlepoint::runtime_guard_tests::o11_6_live_water_gradient_matches_relaxed_energy_central_difference -- --exact --nocapture`
   — must report `running 1 test`, match the released water gradient at
   `<=1e-8`, and the relaxed energy derivative at `<=2e-6`.

O11 passed on 2026-07-13. The 14-owner total central difference is
`2.601e-9` gradient and `4.951e-9` sigma; the x86 q-vSZP vector error is
`7.678e-8`; released water and relaxed finite-difference gates pass. This
advances to `FINITE-GRADIENT-PARITY`.

**O11.1/O11.2b closure (2026-07-13):**
`gxtb_finite_derivative_owner_inventory` freezes 14 active rows in runtime
order, maps all eight O8 electronic owners exactly once, and names the
derivative producer, normal route, component gate, readiness, and open
obligation for every row. Its exact unit test executes once and rejects missing,
duplicate, inactive, or unnamed owners. The numerical parity validator is now
green: the element-only atomic increment is an analytic zero and every other
row is `ComponentParityPassed`. O11.2a proves the focused EEQBC/q-vSZP response
mathematics, including the all-atom onsite-FX KFOCK overlap derivative, but the
row is now `ComponentParityPassed`: the six immutable O0 densities pass with
worst gradient/sigma errors `2.670e-9`/`3.201e-9`. The finalized-potential,
KFOCK shell-potential, fixed-field H0, spin, and raw-screened D4S-rev response
obligations are closed by the O11.3–O11.6 gates above.

**O11 x86 ownership evidence (2026-07-13):** a normal water
`--gxtb --grad` run under QEMU/GDB hit EEQBC `get_xvec_derivs` before the g-xTB
singlepoint, then D4S-rev 3b/2b, exchange Mulliken, exchange BO correction,
g-xTB repulsion, ACP overlap, H0 Hamiltonian, and H0 anisotropy derivative
owners. The run terminated at `-76.432502146434 Eh` with gradient norm
`0.097592284534 Eh/a0`. Rizin xrefs confirm the ISA-specific facade chain.
Rendered SI pages 37-43 define the H0/ACP response dependencies; pages 76-79
show the MFX/OFX equations. Although the printed MFX subsection says gradients
were future work, the live released executable proves these derivative calls
are active, so binary call/argument recovery is authoritative for O11.

### O12 — Close PBC energy, force, and stress

**Files:** periodic pre-SCF, TB/AES/exchange explicit-image paths, `stress.rs`, PBC fixtures/tests.

- [x] **O12.1 — Freeze seven PBC oracles and tolerances.** The successful
  released-x86 panel is NaCl, diamond Si, Fe3O4 (`--uhf 4`), layered NaCoO2,
  rutile TiO2, MnO2 (`--uhf 6`), and A-type Ce2O3 (`--uhf 2`). It persists
  lattice, atom order, state flags, energy, accepted qat/qsh, atomic gradients,
  and raw lattice gradients. Released LaCl3 is a separate negative fixture
  because the unmodified x86 route stops at exactly 250 unconverged SCF
  cycles; it is forbidden as a normal oracle.
- [x] **O12.2 — Freeze image and 3D-dispatch ownership before formulas.** For each cell capture
  image vectors, central-cell inclusion, neighbor ordering, cutoff values, and
  pair counts. Rust must reproduce these discrete arrays exactly. The released
  exchange derivative dispatch is already frozen separately: periodic
  Mulliken leaves atomic gradients unchanged and assigns sigma from the first
  three atom-gradient vectors; periodic BO repeats that assignment. The
  periodic ACP forward/derivative owner is the recovered exact zero stub.
  NaCl's accepted translation list, exchange 3D assignment, ACP zero writer,
  q-vSZP/EEQBC state, periodic shell-TB zero owner, shared KFOCK constructor,
  and H0 fused traversal are frozen. The seven-oracle provenance gate validates
  every raw input/output SHA and the heavy/open-shell extension semantics; no
  numerical fitting is permitted.
- [x] **O12.3a — Close the periodic forward Fock at accepted states.** The
  released H0 producer is the fused integral/Hamiltonian traversal, not the
  split overlap-then-H0 traversal. The old split route missed NaCl H_EHT by
  `3.8358985639e-4`; the sole normal periodic owner now matches the isolated
  H_EHT gate at `5.5511e-16`. All 15 frozen NaCl source states reproduce the
  released raw full Fock with worst max-absolute error `5.9397e-15`; overlap
  is `9.9920e-16` and joint exchange is `2.0817e-17`.
- [x] **O12.3b — Prove the live periodic SCF trajectory.** Run unmodified Rust
  NaCl from its normal initial state and compare, in order, accepted source
  state, raw Fock, staged Fock mixer, solve input, solved density/qsh/qat,
  adjacent-cycle handoff, terminal cycle, energy, and charge. Diagnose only
  the first failing boundary. Exit when every finite array is causal, raw Fock
  remains `<=1e-10`, and the declared energy/charge tolerances pass. The live
  route matches all 15 released cycles; its largest transient DIIS/state error
  is about `2.6e-12`. Native-x86 scalar-writer capture localized the only final
  energy discrepancy to the periodic TB2 scalar row. Rendered SI Eq. 86 and
  the writer prove central-cell `A != B` fixed-reference ownership, excluding
  the folded kernel's complete same-atom block. The exact cycle-1 TB2 gate
  passes at `4.6074e-15 Eh`, and normal Rust terminates at cycle 15 with
  `-619.291072836069 Ha`, matching the released total at displayed precision.
- [x] **O12.3c — Close every isolated periodic derivative writer.** The
  accepted NaCl cycle-15 gates are supplemented by a complete distorted
  triclinic capsule using the shared production/replay executor. The exact
  capsule gate visibly runs one test and matches the final x86 gradient at
  `2.4285e-11` and raw sigma at `7.4945e-9`; all defined cumulative writer
  boundaries pass. Each focused command must visibly report `running 1 test`.
  The dependency order is:
  - [x] **O12.3c-1 — AES explicit-Ewald atomic gradient.** Exact to
    `8.295e-16` against the post-Ewald native-x86 boundary.
  - [x] **O12.3c-2 — AES explicit-Ewald raw sigma.** Native-x86 GDB plus the
    Ghidra direct-kernel decompile prove the released DD derivative has two
    dipole roles: radial/damping terms use screened `(mi, mj)`, while the
    oriented Ewald third-derivative tensor contracts raw response `ri` against
    screened `mj`. The exact named test runs one test and passes with
    `1.9463e-13` maximum absolute raw-sigma error; no fitted residual or
    candidate selector remains.
  - [x] **O12.3c-3 — Exact two-element `dEdr`.** The released direct-plus-self
    endpoint owner (with no reciprocal response-scale adjoint) matches
    `[0.14342286986436498, 0.018186829952772068]` to `4.882e-13`.
  - [x] **O12.3c-4 — CN Cartesian contraction.** Match the captured
    post-Cartesian-CN writer delta. NaCl's expected delta is exact zero, so
    retain the later asymmetric-cell validation against symmetry vacuity; the
    exact NaCl gate is `2.605e-20`.
  - [x] **O12.3c-5 — CN lattice contraction.** The captured raw-sigma delta
    `-0.01250238697885895 I` matches to `3.970e-14` without stress conversion.
  - [x] **O12.3c-6 — Complete AES writer delta.** Entry → Ewald → Cartesian
    CN → lattice CN matches at `8.299e-16` gradient and `1.587e-13` sigma.
  - [x] **O12.3c-7 — TB1/TB2 raw sigma.** Released ownership is TB1 onsite-CN
    only and TB2 quadratic shell Coulomb plus half the fixed-reference cross
    derivative. The exact errors are `2.970e-15` and `1.640e-14`.
  - [x] **O12.3c-8 — Complete Coulomb writer after TB4.** The accepted-moment
    owner recomposes TB1 → TB2 → AES → TB3 → TB4 at `8.272e-16` gradient and
    `1.743e-13` raw sigma.
  - [x] **O12.3c-9 — D4, exchange, and repulsion ledger.** D4 live ownership
    excludes the pre-SCF ATM derivative; exchange matches on every defined
    two-atom source value. Checked-in tblite source applies a `0.5` same-atom
    periodic-image weight to both scalar and derivative. Ghidra proves the
    released matrix worker instead performs two unconditional symmetric writes
    to the same diagonal (`0x1d4347a`, `0x1d434cf`), while its derivative
    worker retains the source `0.5` branch (`0x1d49962`, `0x1d49af6`). The two
    contracts are separately named and tested; their Ghidra C artifact hashes
    are `7c50156d...bbc0e33` and `03bec1f9...28e43d`. Runtime formulas are unchanged.
    Other writer errors are at most `2.443e-15`.
  - [x] **O12.3c-10 — Fused H0/q-vSZP writer.** H0 stays downstream until the
    complete pre-H0 ledger is exact. Close it through these non-overlapping
    proof gates, in order:
    - [x] **O12.3c-10a — Callback ownership and equation map.** Bind the x86
      H0-gradient caller, exact `get_coeff_derivs` arguments/returns, and
      callback count/order to rendered SI Eqs. 26–28 and 68. Replace the old
      mislabeled `get_coeffs` capture; no production edit is allowed from that
      artifact.
    - [x] **O12.3c-10b — q-vSZP coefficient derivative primitive.** Reproduce
      one Na and one Cl callback from the accepted cycle-15 state exactly,
      including normalization and H0-adapted basis state, in one named test.
    - [x] **O12.3c-10c — Same-atom periodic-image traversal.** Prove whether
      nonzero images with `iat == jat` are visited and the exact gradient,
      CN-adjoint, and raw-sigma weight. The fixture must distinguish central
      self exclusion from periodic self-image inclusion.
    - [x] **O12.3c-10d — Explicit fused H0 derivative.** Recompose the rendered
      Eq. 68 scaled-overlap, shell-polynomial, CN-shell-energy, and coefficient-
      response subowners on the released traversal, without a second normal-
      runtime q-vSZP route.
    - [x] **O12.3c-10e — Released writer delta.** Entry-to-return atomic
      gradient and raw sigma must match the native-x86 H0 boundary in one exact
      named test before advancing to c11. This proof currently covers the
      initial `s/p/d` shell path; 10f supplies the separate `l=3` closure.
    - [x] **O12.3c-10f — General `f`-shell H0 derivative path.** Rendered SI
      Eqs. 33, 38, 39, and 68 make `l=3` part of the released theory. The binary
      `NSHELL` table activates it for all `Z=58..71` and `Z=89..103`; no
      element-specific branch is allowed. Execute these gates in order:
      - [x] **10f-0 — All-element structural extent.** The exact named test
        `o12_3c_10f_0_all_103_h0_descriptors_have_binary_structural_extent`
        visibly runs one test and passes in `0.23 s`. It materializes H0 q-vSZP
        descriptors for `Z=1..103` and proves binary `NSHELL`, sequential shell
        angular momenta, finite exponent/coefficient data, maximum production
        `l=3`, and exactly the 29 `f` elements above.
      - [x] **10f-1 — First external `f` primitive.** In privileged x86 Docker,
        capture the first nonzero-distance H0-adapted `overlap_grad_cgto` call
        containing `l=3`, including both CGTOs, `r2`, displacement, `intcut`,
        returned overlap, and returned gradient. The provenance-bound Ce(f)-
        Ce(s) fixture captures the accepted cycle-62 call, both live q-vSZP
        coefficient states, and all returned arrays. The exact named test
        `o12_3c_10f_1_x86_h0_f_overlap_grad_cgto_primitive_parity` visibly runs
        one test and passes: the Rust constructor, normalization derivative,
        materialized coefficients, overlap, and Cartesian gradient all match
        x86. No recurrence repair is justified.
      - [x] **10f-2 — Generic caller root-cause branch.** Ce2O3 is only the
        first released divergence amplifier. It may select a failing boundary,
        but it may not select an element-specific implementation. If 10f-1
        differs, repair only the shared generic recurrence/Cartesian-to-
        spherical transform using the complete local tblite routine and x86
        output. If it is exact, compare the same raw block before/after
        `diat_trafo_grad`; Eq. 38 requires every `f`-containing unscaled block
        to reduce to the raw result. If that is exact, localize the generic H0
        caller accumulator before changing production code.
        - [x] **10f-2a — Branch selection.** 10f-1 is exact, selecting the
          caller/ownership branch rather than a primitive repair.
        - [x] **10f-2b — Unscaled transform.** The exact named test
          `o12_3c_10f_2_h0_f_s_diatomic_block_is_unscaled` visibly runs one
          test and proves the full `spdf` block and all three derivative blocks
          are unchanged even when non-unit s/p/d scale factors are supplied.
          This matches rendered Eq. 38 and local/released tblite behavior.
        - [x] **10f-2c0 — Pair-state provenance freeze.** The original fixture
          is a complete central-image Ce-Ce atom-pair delta after every shell
          block; it merely contains the selected f-s primitive and is not an
          isolated f-s oracle. Bind a replacement schema to the exact H0-entry
          density, energy-weighted density, every final potential component,
          captured AO weights, accepted cycle, live atom/image loop indices,
          and capture-script/input/binary digests. Reject a capture when any
          descriptor extent or SHA differs from the parent derivative capsule.
          The schema-v2 fixture and exact named test
          `o12_3c_10f_2c0_h0_pair_capture_binds_exact_entry_state` now bind all
          seven state descriptors, both selected AO orientations, and live
          add/subtract atom offsets. A fresh named-x86 capture reproduced every
          parent-capsule SHA exactly.
        - [x] **10f-2c1 — Whole-pair linear split.** At the same pre-reduction
          boundary, capture x86 baseline, zero-density (pure X), and zero-X
          (density/potential) modes and require exact linear recomposition in
          both x86 and Rust. Raw sigma is derived from this pair vector and is
          not an independent localization oracle.
          The provenance-bound three-mode fixture recomposes x86 within
          `1.6e-14`; Rust also recomposes. Direct cross-language comparison
          closes pure X at `1.4211e-14` and localizes the entire
          `1.4631208358e-3` pair mismatch to density/potential ownership.
        - [x] **10f-2c2 — Shell-pair isolation.** The three exact named gates
          `o12_3c_10f_2c2a_x86_h0_pair_density_potential_modes_are_bound`,
          `o12_3c_10f_2c2b_x86_h0_pair_row_shell_h0_modes_recompose`, and
          `o12_3c_10f_2c2c_x86_h0_pair_p_row_column_shell_modes_recompose`
          bind the complete density/potential split, row-shell modes, and
          p-row/column controls. Non-f blocks are green and the mismatch is
          confined to an `f`-containing derivative path.
        - [x] **10f-2c3 — Pre-store weighted contraction.** The provenance-
          bound p-p primitive/diatomic-transform and shell-scalar gates close
          the non-f weighted contraction. A released-binary `form_product`
          boundary capture then identifies the generic `l=3` defect: for the
          degree-five output the released executable preserves the supplied
          `d[5]` seed and accumulates the two cross products, whereas checked-in
          tblite source overwrites that seed. Rust retains the source routine
          and implements the binary behavior only in the separately named
          `form_product_released_gxtb` path. The same caller evidence selects
          directed density for the static-field contraction and the released
          overlap-only kernel for the overlap-only H0 block. No residual chose
          a sign, coefficient, or formula.
        - [x] **10f-2c4 — Reduction writeback contingency rejected.** Rust and
          x86 both add the exact pre-store vector to one atom, subtract it from
          the other, and form sigma from that vector. The evidence proves this
          branch unnecessary; no alternate writeback was implemented.
      - [x] **10f-3 — Normal-basis multipole boundary.**
        - [x] **10f-3a — Raw primitive.** The exact named test
          `o12_3c_10f_3_x86_normal_f_multipole_grad_cgto_primitive_parity`
          matches one nonzero-distance released `l=3` primitive, including
          overlap, dipole, quadrupole, and all center derivatives. This closes
          only the raw primitive.
        - [x] **10f-3b — H0 caller contraction.** The captured weighted
          normal-basis multipole pairs cover `l=3` against partners `l=0..3`
          and both AO orientations. Their pre-store vectors match x86, and the
          Ce2O3 dipole, quadrupole, scalar, and static-field component gates are
          exact before the complete H0 writer is compared.
      - [x] **10f-4 — All-heavy-element q-vSZP coefficient response.** Prove
        `get_coeff_derivs` for every generated primitive in both normal and
        H0-adapted descriptors for every released f element, `Z=58..71` and
        `Z=89..103`. Add independent provenance-bound x86 callbacks from at
        least one lanthanide and one actinide; no Ce-only coefficient gate can
        close this task. The all-29 table gate checks every generated primitive
        in normal and H0-adapted modes, and the provenance-bound UO2Cl2 callback
        capture independently closes the actinide normal/H0 `f` response.
      - [x] **10f-5 — Generic verification matrix and integration.** After the
        single source-backed root fix:
        - [x] verify `s-f`, `p-f`, `d-f`, and `f-f` calls in both orientations
          and both basis modes;
        - [x] run a table-driven all-29-element gate using each element's real
          descriptors/materialized coefficients and analytic integral
          derivatives, with finite-difference checks used only as validation;
        - [x] pass the Ce2O3 fixed-state ledger as the lanthanide amplifier and
          a newly captured independent actinide fixed-state derivative ledger;
        - [x] rerun the finite O10/O11 gates and the complete O12 periodic panel.
          The new provenance-bound UO2Cl2 H0 derivative capsule closes the
          independent actinide writer at `3.61e-16` gradient and `2.44e-15`
          raw sigma; it is distinct from the older forward/onsite fixture.
  - [x] **O12.3c-11 — Post-H0 q-vSZP and final NaCl ledger.** The previous
    final-ledger claim compared against the H0-return sigma and is withdrawn.
    Native-x86 GDB proves the following sharp subgates in released order:
    - [x] **O12.3c-11a — Ordinary H0 CN contraction.** The H0 tail vector is
      `[0.0592041840073965, -0.38812653788528795]`; Rust reproduces it to
      `8.6e-15` and must contract it through both `dcndr` and `dcndL` once.
    - [x] **O12.3c-11b — q-vSZP callback owner and tail semantics.** Privileged
      Docker/QEMU GDB resolves the wrapper's indirect target to
      `mctc_ncoord_type_mp_add_coordination_number_derivs_`. H0 argument 15 is
      therefore the q-vSZP **CN adjoint**
      `[0.02353481830101603, 0.002547429590274879]`; argument 16 is the
      **charge/EEQBC adjoint**
      `[0.06455846109842481, 0.0049501428474274765]`. The wrapper contracts
      argument 15 through q-vSZP `dcndr`/`dcndL`, then adds argument 16 to the
      outer charge accumulator. Do not reverse these labels again.
    - [x] **O12.3c-11c — Direct q-vSZP CN writer.** The decompiled worker has
      two coefficient-response owners: the released offsite traversal excludes
      every `iat == jat` image, while a separate zero-translation onsite
      shell-pair contraction owns the missing multipole coefficient response.
      The isolated dipole-plus-quadrupole adjoint matches x86 to
      `2.6e-13`/`3.3e-14` for Na/Cl; the complete live CN/charge tails are
      within `1.3e-7` before contraction. Make the H0 traversal emit
      the exact q-vSZP CN adjoint and contract it once through the existing
      q-vSZP coordination-number derivative owner. Match its Cartesian and
      raw-lattice entry-to-return delta; NaCl's Cartesian zero is
      non-probative, so retain NaCoO2 as the first asymmetric validation.
    - [x] **O12.3c-11d — Analytic periodic EEQBC charge response.** Add the H0
      charge adjoint to the outer EEQBC accumulator exactly once, then
      contract it through an analytic periodic EEQBC response translated into
      the existing Rust multicharge/tblite structures. A finite-cluster
      response or reconstructed full electronic Lagrangian is not an allowed
      normal-runtime fallback. The exact named primitive gate visibly runs one
      test and matches the periodic forward assembly at `1.348e-11`
      Cartesian and `7.362e-11` strain error, with charge conservation.
    - [x] **O12.3c-11e — True final NaCl gradient/raw sigma.** Recompose every
      isolated writer at the accepted state and compare with the singlepoint
      return, not the H0 return, in one exact named test. The corrected final
      capture passes at `1.343e-9` gradient and `9.641e-8` raw sigma.
- [x] **O12.4 — Prove normal-driver force ownership.** The released driver
  must invoke every O12.3c writer exactly once, in released order, and match
  the total atomic gradient. No separate fitted periodic formula is allowed.
  NaCl normal runtime reaches the singlepoint-return writer ledger once and
  matches the final atomic gradient at `1.343e-9` maximum absolute.
- [x] **O12.5 — Close raw lattice and public stress conventions.** First match
  the accumulated raw lattice derivative, then compare volume, sign,
  symmetrization, and unit conversion separately. Component raw sigma and
  accumulated pre-H0/final raw sigma are O12.3c concepts; public stress is not.
  In Rust's public row grouping, released conversion is exactly
  `grad_lattice = inverse(L) * transpose(sigma)`, with no sign, volume,
  symmetrization, or unit factor. The asymmetric NaCoO2 capture proves the
  convention at `5.684e-14` maximum absolute; the independent NaCl gate is
  `7.495e-10`.
- [x] **O12.6a — Close asymmetric NaCoO2 fixed-state H0/Fock.** Rendered SI
  Eq. 64 contains no vector correction. The released x86 binary separately
  calls `get_anisotropy`, whose captured `(3,nat)` output is consumed by
  `get_hamiltonian`. Ghidra/objdump prove the producer visits central-cell
  `jat < iat` pairs only and updates `field_i -= value`, `field_j += value`;
  it has no lattice or image input. The producer gate matches x86 to
  `6.939e-18`. The consumer workers subtract the local-centered dipole
  contraction per explicit H0 image. Reusing the existing tblite fused
  multipole traversal closes H0 to `1.554e-15` and cycle-1 full Fock to
  `3.442e-15`. No paper term, coefficient, or residual-fitted adapter was
  introduced.
- [x] **O12.6b — Prove NaCoO2 live causality and frozen-state derivatives.**
  The subgates are strictly ordered:
  - [x] **O12.6b-1:** repair the selected `.V` x86 capture and require exactly
    eight labels on all 90 cycles. Curate cycles 1--4 and 90 into a compact,
    hash-bound fixture.
  - [x] **O12.6b-2:** replay the captured post-mixer states through the Rust
    physical ledger. Raw full-Fock maxima on cycles 1--4 are `3.442e-15`,
    `6.217e-15`, `4.885e-15`, and `3.553e-15`.
  - [x] **O12.6b-3:** replay captured raw Focks through the recovered mixer.
    Solve-Fock maxima are `0`, `1.110e-16`, `1.110e-16`, and `8.882e-16`.
  - [x] **O12.6b-4:** solve the captured generalized eigenproblems and rebuild
    density with captured occupations. Eigenvalues are within `4.441e-15` and
    densities within `2.331e-14` through cycle 4.
  - [x] **O12.6b-5:** compare the live trajectory boundary-by-boundary. The
    first `>1e-10` crossings are density cycle 12, source cycle 13, raw Fock
    cycle 16, and solve Fock cycle 18. Treat this as roundoff amplification,
    not permission to change any green owner.
  - [x] **O12.6b-6:** install the terminal x86 accepted density, qat, qsh,
    dpat, and qpat and compare each atomic-gradient writer boundary in released
    order. Stop at the first writer mismatch.
  - [x] **O12.6b-7:** on the same frozen state, compare each raw-lattice writer
    boundary. Only after all component writers are exact compare the complete
    raw sigma and public lattice conversion.
  - [x] **O12.6b-8:** rerun normal live NaCoO2. Cycle count is diagnostic;
    energy, accepted charges, force, and public lattice-gradient each pass when
    final energy/force/lattice relative error is `<=1e-3` or maximum absolute
    error is `<=1e-6`; accepted charge passes when relative error is `<=1e-3`
    or maximum absolute error is `<=1e-9`.
- [x] **O12.6c — Close the remaining released five-cell panel by first failing
  boundary.** All five cells converge and meet the enforced live gates. Fe3O4 closes
  at 170/166 Rust/x86 cycles with energy `3.535e-10`, charge `1.603e-3`
  relative, gradient `3.762e-4`, and lattice `4.812e-4`; its charge result is a
  retained released OMP sensitivity diagnostic, not a component-owner failure.
  NaCoO2 closes at 96/91 cycles with energy `5.515e-13`, charge `1.238e-5`,
  gradient `1.650e-6`, and lattice `3.280e-7`. NaCl and diamond Si are
  effectively exact. The provenance-bound TiO2 OMP4 oracle closes at 86/83
  cycles with charge `3.810e-4` and gradient `4.327e-4`.
- [x] **O12.6d — Close heavy/open-shell and high-angular-momentum coverage.**
  MnO2 pyrolusite (`UHF=6`) closes at 37/37 cycles with energy `7.16e-13`,
  charge `9.73e-5`, gradient `2.159e-4`, and lattice `1.788e-5`. A-type Ce2O3
  (`UHF=2`) closes at 62/62 cycles with energy `2.57e-14`, charge `2.68e-6`,
  gradient `3.387e-6`, and lattice `7.14e-7`. Ce2O3 remains only a lanthanide
  divergence amplifier; the generic all-29 gate and independent UO2Cl2
  callback/fixed-state derivative captures prove the actinide path. LaCl3 is
  retained as the explicit 250-cycle negative fixture.

**Gate command O12:**
`cargo test -p tb --test gxtb_pbc o12_five_cell_energy_force_stress_matches_release -- --exact --nocapture`. Every
frozen cell must converge; cycle count is diagnostic. Total energy, atomic
gradient, and public lattice gradient each pass when relative error is
`<=1e-3` or absolute/max-absolute error is `<=1e-6`; accepted charge passes at
relative error `<=1e-3` or maximum absolute error `<=1e-9`. A charge may be
diagnostic only when a provenance-bound manifest records that released x86
thread variants themselves exceed both charge limits; Fe3O4 is the sole such
case. Fixed-state
writer gates retain their exact component tolerances. The finite O10/O11 gates remain unchanged;
an inventory test finds no active finite-only owner in PBC runtime.

### O13 — Properties, cleanup, and performance

**Files:** public calculator/CLI, property modules, benchmarks, policy tests.

- [x] **O13.1 — Freeze and close public properties.** Before changing property
  code, freeze charges, shell/spin
  populations, multipoles, WBO, occupations, and orbital energies on the finite
  owner/final-SCF panels and all O12 cells with property-specific frozen
  tolerances.
- [ ] **O13.2 — Delete recovery runtime control.** Remove recovery-only theory
  environment switches, obsolete fixtures, stale alternate owners, and dead
  audit code; retain binary evidence under clearly historical names.
- [ ] **O13.3 — Run the release gate from clean processes.** Run complete tblite/app, gradient,
  PBC, property, and doc/policy suites plus formatting and diff checks; record
  exact commands and results in the tracker.
- [ ] **O13.4 — Align operation topology, then profile on the same host.** Follow
  `docs/superpowers/plans/2026-07-15-gxtb-runtime-alignment.md`. The first proven
  mismatch is `diat_trafo_grad`: Rust performs a four-index/quartic contraction,
  while checked-in Fortran and the released `.V` worker use staged GEMMs. Close
  that isolated boundary first, then remove inactive zero-weight MFX/OFX work,
  and only then select another owner by call-count, dimension, complexity, or
  boundary evidence. Benchmark on the same pinned x86 host with parity gates
  running. Do not introduce external LAPACK.

**Gate command O13:** run, in order, `cargo test -p tb -- --skip
scf::driver::tests::gxtb_water_trah_builds_ao_basis_sigma_response --skip
scf::driver::tests::gxtb_fe3o4_pbc_autotrah_orbital_update_smoke`, `cargo test
-p tb`, the exact O10/O11/O12 commands above,
`cargo test -p tb --test gxtb_properties o13_public_properties_match_frozen_oracles -- --exact --nocapture`,
`cargo fmt --all -- --check`, and `git diff --check`. Every command must execute
at least one test where applicable and exit zero. The scan
`rg 'TB_GXTB_.*(MODE|SCALE|WEIGHT|SOURCE|KERNEL)' crates/tb/src` must return
no matches; benchmark commands, hardware, and deltas must be recorded. Only
then advance to `FULL-PARITY`.

## Current execution pointer

**Overall:** `FINITE-GRADIENT-PARITY`.

**Current ticket:** O13 cleanup, algorithm/runtime alignment, and the full clean
release gate. O12 and O13.1 are complete. The shared runtime/replay executor
matches every frozen periodic writer, the five-cell panel is green, MnO2 and
Ce2O3 close the magnetic/heavy live extensions, and UO2Cl2 independently closes
the actinide `f`-derivative boundary. The implementation is generic across all
29 released `f` elements (`Z=58..71`, `Z=89..103`); Ce2O3 is only a
divergence amplifier.

Ghidra and native-x86 GDB identified the algorithm differences rather than a
new theory term. The released `l=3` derivative product preserves and accumulates
the degree-five seed where checked-in tblite overwrites it; Rust keeps source
and released behavior separately named. The released H0 overlap-only block
calls `overlap_grad_cgto`, while the earlier Rust replay evaluated the complete
multipole kernel and discarded dipole/quadrupole results. Routing that block to
the evidence-bound overlap-only kernel reduced optimized FusedH0 replay from
about `0.98--1.10 s` to `0.82--0.84 s` without changing parity. The previously
reported `482 s` replay was a debug, multi-pass diagnostic and is not a normal-
runtime algorithm comparison; the released full SCF-plus-gradient run under
x86 QEMU/OMP1 is about `18.1 s` and includes substantially more work. A new
source/binary comparison now pinpoints the next algorithm difference: Rust
`diat_trafo_grad_tblite_source` directly contracts both transform indices for
every output entry (`Theta(d^4)`), whereas checked-in Fortran and the released
`.V` worker use ordered two-GEMM stages (`Theta(d^3)`). Sampling places this
routine at about half of active Ce2O3 H0 replay samples. This generic
angular-momentum boundary, not Ce chemistry, is the first O13.4 target.

**Completed:** O0 through O12, including finite density/Fock ownership, live
finite SCF, fourteen finite derivative owners, periodic forward/SCF/image
ownership, all periodic derivative writers, raw-lattice conversion, the seven
provenance-bound periodic oracles, and generic normal/H0 `f`-shell coefficient,
integral, caller, lanthanide, and actinide gates.

**First action / first failing gate:** Execute Task 1 through Task 4 of
`2026-07-15-gxtb-runtime-alignment.md`: move the three multi-pass decomposition
tests to explicit discovery-only status, freeze one complete UO2Cl2 `spdf`
transform-gradient topology capture, and translate the released/source staged
GEMM sequence in pure Rust. Then prove and remove inactive zero-weight MFX/OFX
work, delete only recovery-only controls and dead audit routes, and run the
complete one-pass tblite/app, gradient, PBC, property, formatting, diff, and
policy gates. Do not conflate the separately tested released repulsion
matrix/derivative split or released `form_product` behavior with paper/source
theory.

**O13.1 evidence (passed 2026-07-15):** the 19-case public-property oracle gate
passes, including finite closed/open-shell cases, periodic NaCl/Si, TiO2,
MnO2, NaCoO2, Fe3O4 portability envelopes, and the conditional Ce2O3
high-angular-momentum amplifier. This property panel is validation; generic
heavy-element ownership remains pinned by the all-29 and independent UO2Cl2
gates.

**O6.0b evidence (passed 2026-07-13):** methane now has a density/provenance-
matched `scalar_writer_chain.json`; water, methane, SO2, and SF6 pass
`owner_panel_scalar_writer_chains_are_o0_bound_complete_and_exactly_recompose`.
The writer is atom-zero and charge-channel-only, all extents are exact, and the
worst `entry + delta - return` error is `1.39e-17`.

**O6.0c evidence (passed 2026-07-13):** `cache+0x428` is rank-2 `[4,1]`
and maps to `potential+0x68` (`vsh`). Its post-onsite water values miss the
writer by `3.03e-2`; after `get_kfock` they match at `3.47e-17`. The distinct
`cache+0x3b0` descriptor is rank-3 `[6,6,1]` dense AO exchange. The non-ignored
`water_exchange_scalar_cache_is_dense_kfock_owned_and_matches_writer_delta`
gate passes.

**O6.0d evidence (RED artifact passed 2026-07-13):**
`owner_panel_released_exchange_scalar_cache_matches_production_source` fails on
all four frozen cases because normal production still returns zero. Maximum
absolute errors are water `3.0311265454653347e-2`, methane
`1.0210612150540673e-2`, SO2 `3.0259857316171368e-2`, and SF6
`4.0436068646546031e-2`. A water-only live-shell energy derivative recovers
`[0.021786748904961684, 0.018812368218767972, 0, 0]`, still missing
`8.524516549691663e-3`; therefore source selection alone is not O6.3-ready.

**O6.0e evidence (passed 2026-07-13):** the `.A` worker at `0x1bd2412`
writes rank-2 `[nsh,nspin]` `cache+0x428` only at `0x1bd3637`, `0x1bd366c`,
and `0x1bd3678`. The final water invocation is call 10 with
`OMP_NUM_THREADS=1`; its vector is
`[0.030311265454653936, 0.026149043538208089, 0, 0]`, within `9.58e-16` of
the frozen cache. `cache+0x218` is `[2,2,4]` Lambda charge response,
`cache+0x2f0` is `[2,4]` rotational same-shell response, `cache+0x3b0` is
`[6,6,1]` half-`SPS` at worker entry and later the dense AO cache; offsets
`+0x3f0..+0x420` are fields of that descriptor, not independent descriptors.

**O6.0f evidence (passed 2026-07-13):** zeroing `cache+0x218` yields
`[0,-0.0022513042883609362,0,0]`; zeroing `cache+0x2f0` yields
`[0.030311265454653936,0.028400347826569024,0,0]`; zeroing both yields zero.
The two isolated contributions recompose the baseline exactly.

**O6.0g evidence (passed 2026-07-13):** a side-effect-free diagnostic replay
implements the rendered-SI pages 79--82 scalar worker using `A=S*P`, `B=S*P*S`,
`H=B/2`, and restricted spin scale `s=0.5`. Its water vector max-absolute error
is `9.47e-16`. O6.3 subsequently promoted this replay into production.

**O6.2 evidence (passed 2026-07-13):** the released one-center source table is
`103 x 10`; `gxtb_exchange_source_tables_cover_supported_elements` constructs
finite one-center and Eq.153 AO-gamma source tables for every `Z=1..103` using
the released shell index. The old H/O default and `unsupported Z` rejection are
removed from runtime; the water-fitted rule table remains an explicit historical
oracle only. Live x86 worker captures pin C/H, S/O, S/F, and Na/Cl maps and
descriptor shapes in `exchange_element_domain.json`; six Python transcript
gates pass.

**O6.3 evidence (passed 2026-07-13):** production now owns the scalar response
with the binary closure: summed density, scalar `0.5`, charge-channel-only
writeback, and atom-local differentiated-shell windows. The d-shell rotational
term uses `A[mu,nu]A[nu,mu]`, which the water-only square could not distinguish.
Worst four-case source and isolated AO errors are `7.63e-17`; worst source/AO
duality error is `6.78e-21`.

**O6.4a--c historical localization evidence:** restart-bound x86 public `get_kfock` call 1 pins
the line-3220 `.A` handoff at `0x1bd19b5` for all ten owner/spin matrices. The
Eq.156 and live-shell selectors currently share the same AO-gamma product
source, and that source is rejected on every matrix: max-absolute errors range
from `6.31e-4` to `8.12e-3`. Per-state diagnostic three-plane recovery
recomposes each released matrix at worst `4.13e-13`, proving the missing owner
is upstream coefficient construction, not the downstream handoff. These fits
are diagnostic only and are forbidden from production. O6.4d--f subsequently
closed the invariant constructor as recorded below.

**O6.4d--O6.5a closure evidence (passed 2026-07-13):** rendered SI page 77 was
read visually. Eight unfitted candidates were compared on all ten matrices;
`gamma∘P` was best everywhere but still missed by `6.31e-4..8.12e-3`, while
the exact full-Eq.153 handoff preimage missed by `2.86..9.42`. Live x86 stage
water x86 captures then proved `iStack_920` starts at zero, is written in order by
shell-Hadamard, onsite-FX, and onsite-RI, and is unchanged by the late DAXPY.
The invariant constructor
`gamma∘P + 0.5*(cache+0x1a0∘P) - 2*(cache+0x290_same_shell∘P)` matches all
ten line-3220 matrices at worst `2.22e-16`. Normal runtime now owns that
live-shell constructor through one explicit normal path; source/weight/scale
environment controls are deleted and the policy scan is empty. The ten-matrix
writer claim is a Rust replay against frozen handoffs, not ten independent
binary mutation captures.

**O6.6--O6.7/O6.5b closure evidence (passed 2026-07-13):** native amd64 x86
capture proves cluster-1 shell, atom-BO, and onsite-RI use `S*P`, while
onsite-FX uses `P*S`; the onsite-FX constructor must span every atom. Rizin
confirmed the call sequence and Ghidra 12.1.2 produced the targeted decompile
inside the single privileged `gxtb-o6-x86` container. The exact O6.6 gate runs
one test and closes all ten matrices at worst relative
`1.1872695394649688e-15` and maximum absolute
`1.2212453270876722e-15`. O6.7 closes binary exchange assembly at
`1.3322676295501878e-15` and production recomposition/delta at
`8.8817841970012523e-16`. O6.5b removes stale normal aliases; the policy scan
is empty. The full-pre-exchange diagnostic remains ignored because its
current-charge repulsion/D4 and spin dependencies belong to O7/O10. The KFOCK
coordinate derivative remains an explicit ignored O11 obligation.

**Closed O5 defect:** methane named-vs-assembled dynamic Fock is now
`~3.5e-16` absolute. The cause was using H0-adapted integrals for dynamic
fixed-density components; the normal q-vSZP SCF overlap differs by `0.1211`
Frobenius. The API now owns both bundles explicitly.

**Known failing acceptance command:**

```text
cargo test -p tb --test gxtb_molecule_charge_parity -- --ignored --nocapture
```

Observed 2026-07-13: fails all six cases; largest total-energy error is SO2 `+7.173833 Eh`, and SO2 charges have the wrong qualitative distribution. This is a downstream acceptance signal, not a license to tune a component.

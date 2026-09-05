# Five-item implementation closure — 2026-09-05

This record supersedes the current-status statements in the earlier architecture
continuation report. Historical test and performance records remain associated
with their own recorded source and binary revisions.

## 1. Periodic response and reference provenance

The first review reproduced a geometry representation error: translating the same
water molecule by 30 Bohr in a 120-Bohr slab cell changed the ground-state energy
by 0.13215330341010656 Hartree. The lattice-image producer bounded the norm of the
translation vector itself, discarding an image that connects atoms across a cell
face. The checked-in `ref/tblite/src/tblite/cutoff.f90` repetition box and
`ref/tblite/src/tblite/adjlist.f90::generate` instead bound the actual atom-pair
separation `R_i - R_j - T`.

The first implementation retained the complete source repetition box. A second
review hoisted the source adjacency predicate over each image and eliminated
images with no qualifying atom pair. This preserves source order, keeps the
single-atom skew-cell cutoff regression, and avoids carrying unused images into
all descriptor producers. The isolated cross-cell test requires the zero image
and both 120-Bohr images for a two-atom separation of two Bohr across a cell face.
Chain, slab and bulk ground-state energies now agree exactly before and after the
30-Bohr translation for the tested geometry.

The third review separated the ground-state and response reference boundaries.
The old roots `[8.3070876482, 8.9630302973, 11.7782080531]` were introduced as a Rust
self-regression by `5144f35fefc8ecaf4922cb4cc70a54a432ee0a89`. They remain in
`crates/stda/tests/fixtures/gxtb/periodic_water_std2/provenance.json` for audit.
They have been superseded for response validation by an independent Fortran std2
calculation on the same frozen native ground-state orbitals. The complete input,
raw `tda.dat`, command and binary/input/output hashes are stored in that directory.
The `periodic_boundary` Rust example reproduces the native export boundary.

This cross-check also exposed an interoperability defect: the Molden `[Atoms]`
atomic-number field contained valence electron counts. std2 uses this field to
index its element hardness table, so oxygen was treated as carbon. The exporter
now emits nuclear atomic numbers and emits `[5D]` only when a d shell is present.
Basis coefficients, MO coefficients, orbital energies and occupations are
unchanged. The released export fixture is preserved, and its orbital/basis parity
is checked separately from this corrected format metadata. The format contract is
specified at <https://www.theochem.ru.nl/molden/molden_format.html> and used by
`ref/stda/readbasmold.f::readmold` and `ref/stda/stda-rw.f`.

All eight independent std2 roots and electric oscillator strengths pass for
Chain, Slab and Bulk, both at the original geometry and after a 30-Bohr translation
along each Cartesian direction. External comparisons use the approved relative
criterion `1e-3`; absolute floors reflect the printed units and precision
(5e-5 eV for roots, 1e-6 for oscillator strengths). Cell-representation invariance
retains its stricter absolute 2e-8 criterion. Convergence and finite values remain
separate requirements. The CO2 response test also passes under the approved
relative contract with its existing near-zero absolute tolerance.

This validates the response on frozen native periodic orbitals. It does not claim
that the released periodic ACP and exchange conventions satisfy the molecular
large-cell ground-state limit. The pre-existing explicitly ignored diagnostic
for that separate model-scope question is unchanged.

### Verified first-item matrix

| Target | Result |
|---|---|
| tb/stda/tb-cli all-feature, all-target offline compilation | Passed |
| tb library with webgpu and gxtb-audit | 1,279 passed; 5 pre-existing ignored |
| STDA library | 81 passed; 2 pre-existing ignored |
| STDA public input and prepared-response integration | 4 + 4 passed |
| STDA excitation integration including periodic std2 comparison | 33 passed; 1 pre-existing ignored |
| mctc library | 104 passed |
| Molden CLI integration | 1 passed |
| Periodic ground-state representation and fixed-density diagnostic | 2 passed |
| Strict repository architecture and orphan-source checks | 29 passed; zero orphans |
| Migrated session regressions | 6 passed |
| Independent D3/D4/revD4 library and model regressions | 15 + 39 + 3 + 5 passed |
| AST rules, including snapshots | 50 passed |
| Patch whitespace check | Passed |

The initial validation failures and successful corrected rerun are in
`benchmarks/five-item-20260905-phase1-validation.json` and
`benchmarks/five-item-20260905-phase1-followup.json`. Each record contains the
individual command, exit code, elapsed time and full output. Orchestrators return
failure when any command fails.

This checkpoint also incorporates the previously verified, uncommitted independent
D3/shared-lattice migration, physical orphan retirement, session-level GPU
telemetry and immutable uniforms, and the canonical STDA input/preparation
foundations. The original working tree was backed up before new changes.

## 2. Ownership and response memory traffic

V1 fuses packed response-operator copying and the frequency shift into a single
contiguous pass, preserving the original f32 multiply/subtract sequence. After a
successful A-B inversion, the unused original A-B allocation is released. For an
active-space dimension n this removes 4*n*(n+1)/2 retained bytes. The isolated
comparison remains bit-identical to the original packed response algorithm.

V2 caches the static tensor and at most eight dynamic 3x3 tensors. Keys are the
actual squared f32 angular frequencies used by the operator, and results retain
the caller's original frequency labels. Repeated frequencies avoid factorization;
new frequencies still use the established packed solver. The tests exercise
repetition, eviction, nonfinite/overflow rejection and fresh-response equality.
The original eight-request test drops from 17 to 10 factorizations. All request
frequencies are validated before inverse preparation can mutate retained state.

V3 retains RHS backing Vec capacity across active-space shape changes and avoids
scratch preparation on cache hits. A 7/3/6/2/7 size sequence retains identical
factor, pivot and RHS allocation addresses. ResponseWorkStats separately reports
scratch capacity and retained packed matrix capacity. This is application-owned
storage accounting, separate from process peak RSS.

The SCF configuration slot now transfers its pre-SCF owner into the method
runtime; it no longer mirrors that runtime. Integral and H0 storage are represented
by one geometry lifetime pin, preserving ScfProblem's borrowed interface. The
isolated prepared-system test drops from five strong references to three, with
unchanged integral and Hamiltonian addresses. GFN2's integral/H0 pair uses one
shared allocation for its owner metadata. Owned CN input is moved directly, and
atomic-number validation no longer allocates an intermediate Vec. Failed runtime
preparation preserves the incoming pre-SCF graph for a corrected retry.

Post-review verification: all-feature/all-target compilation passed; TB has 1,280
passing library tests and five existing ignored tests; STDA has 82 library and
4+4+33 integration tests passing, with three existing ignored tests. Periodic
boundary tests (2), session regressions (6) and strict architecture checks (29,
zero orphans) also passed. The initial test-consumer compilation errors and their
successful migration to borrowed ScfProblem are preserved in
`benchmarks/five-item-20260905-phase2-v3.json` and
`benchmarks/five-item-20260905-phase2-v3-followup.json`.

The correctness-equivalent caffeine baseline is frozen from commit
`2eb5c01dbe502bcb04e9a565361409c1f6d94a24`, binary SHA-256
`80a1ddb675a350a794060436f25887702ecccd0b2fda777ab2a6cb2e23500ee5`.
End-to-end timing and RSS remain subject to the separate paired benchmark item.

## Remaining item ledger

| Item | Acceptance still required |
|---|---|
| 3. Caffeine ladder | Complete paired CPU/GPU and standalone-response measurements for 1/2/4/8 monomers on correctness-equivalent binaries |
| 4. Final validation and rereview | Repeat the applicable full matrix after all production edits; inspect remaining dead paths and feature combinations |
| 5. Documentation and Git consolidation | Update current documentation, preserve and review unique old worktree contents, push commits, remove redundant branches/worktrees and verify clean main |

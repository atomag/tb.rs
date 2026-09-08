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

## 3. Caffeine workload and final performance implementation

V1 verifies the checked-in caffeine fixture's SHA-256 before construction, checks
minimum intermonomer separation, and tests the deterministic 1/2/4/8 ladder.
The harness rejects missing roots and nonfinite oscillator strengths. It records
actual response matrix capacity separately from factor/pivot/RHS scratch.

V2 incorporates the useful uncommitted Fock-completion work from the old performance
worktree into the current backend owners. A complete generation ticket overwrites
the final f64 Fock directly. The GPU combination kernel writes the redundant
triangle from canonical upper inputs, preserving the existing DIIS handoff while
removing host zeroing, destination rereading and symmetry passes. Partial tickets
retain additive semantics. An independent GPU test poisons lower inputs with NaN
and checks the precise upper expression and exact output symmetry. Shell-potential
readback converts directly into its final f64 Vec, adopted by Array1 without a
second allocation. API payload byte counts can remain unchanged even though
host matrix passes have been removed; physical bus traffic is not measured.

V3 ports the useful theory-worktree ownership changes into the maintained concrete
sessions. Gfn2System owns Coulomb, repulsion and halogen data. GxtbSystem constructs
none of these inactive GFN2 objects, and its SCF/fixed-density paths no longer
clone or enable a dummy Coulomb model. The shared execution boundary borrows the
actual optional GFN2 owner and reports errors when required GFN2 data is absent.
A direct model-owner test verifies pointer identity and the method separation.
The old monolithic calculator enum was intentionally not restored. Test-only empty
Coulomb controls remain available to isolated routing tests, with no production
constructor. Existing live resident-D4 preparation was retained after a call-site
review showed that the old worktree's deletion would remove active functionality.

These changes were committed and pushed as
`778b48e2e349bd3a2d0ac8774367feae37ba1d88`. The final candidate binary SHA-256 is
`0a2567987575e76c92a9c6c84f74217df9182659240af798ca4be1b73e2d3115`.
The final benchmark record also pins 833 actual source/input document hashes.
The earlier partially measured candidate is explicitly marked superseded and its
original results remain intact. The completed raw A/B records are
`benchmarks/five-item-20260905-caffeine-final-paired.json` for sizes 1/2/4 and
`benchmarks/five-item-20260905-caffeine-final-eight.json` for size 8. The compact
combined audit is `benchmarks/five-item-20260905-caffeine-final-summary.json`.
The 1/2/4 record was measured before the final implementation commit and therefore
labels its candidate source as `8010bd88`; rebuilding the benchmark at final HEAD
`778b48e2` produces the identical binary SHA-256
`0a2567987575e76c92a9c6c84f74217df9182659240af798ca4be1b73e2d3115`, so those
measurements and the final 8-copy completion share the same executable boundary.

Each size/route uses two isolated serial processes per variant, with reversed A/B
order in the second batch and three lifecycle repetitions inside each process.
The table reports the arithmetic mean process wall time and external peak RSS;
negative percentages are reductions from the frozen `2eb5c01d` baseline.

| copies | CPU time / RSS | WebGPU pipeline time / RSS | xtb time / RSS |
|---:|---|---|---|
| 1 | 0.739→0.890 s (+20.32%); 51.5→49.6 MiB (-3.63%) | 0.797→0.757 s (-5.02%); 80.7→78.8 MiB (-2.43%) | 3.429→2.993 s (-12.69%); 119.5→111.5 MiB (-6.68%) |
| 2 | 18.628→16.577 s (-11.01%); 458.1→431.2 MiB (-5.87%) | 19.767→16.821 s (-14.90%); 492.9→461.2 MiB (-6.43%) | 27.693→24.799 s (-10.45%); 590.1→551.9 MiB (-6.47%) |
| 4 | 42.026→38.127 s (-9.28%); 777.7→749.7 MiB (-3.61%) | 40.768→39.170 s (-3.92%); 842.8→794.2 MiB (-5.77%) | 46.239→43.446 s (-6.04%); 761.2→731.5 MiB (-3.91%) |
| 8 | 228.529→229.996 s (+0.64%); 856.0→886.7 MiB (+3.59%) | 225.396→230.912 s (+2.45%); 936.9→938.6 MiB (+0.18%) | 450.914→446.199 s (-1.05%); 928.5→919.2 MiB (-1.00%) |

Every A/B pair is bit-identical for the selected physical outputs: SCF convergence,
energies and iteration counts, excitation roots and oscillator strengths, and SOS
and linear-response tensors. The response-work counter drops from seven to four
factorizations after the third request for both CPU and WebGPU g-xTB routes. At
8 copies the first spectrum and first dynamic response dominate the process wall
time, so eliminating the later factorizations is visible in the warm linear calls
but does not reduce end-to-end wall time. The 1-copy CPU process timing is likewise
dominated by startup variance. No end-to-end speedup is claimed for those cells.

The CPU-f64 versus WebGPU-f32 response comparison retains the existing relative
`1e-3` gate unchanged. Size 1 passes all checked response quantities. Size 2 fails
for one oscillator strength (4.74e-3 relative, 2.29e-6 absolute), SOS at 1.16 eV
(1.10e-3), and the 1.16 eV linear tensor (5.12e-3). Size 4 fails only the per-root
oscillator gate (3.16e-3 relative, 2.14e-6 absolute). At size 8 the largest root
error remains within the gate at 9.43e-4, while the worst per-root oscillator error
is 0.723 relative (5.34e-3 absolute); the sum over all 64 oscillator strengths is
much more stable at 7.88e-5 relative. The largest oscillator redistribution occurs
among very close states: CPU roots 40 and 41 are separated by 1.97e-3 eV and their
combined oscillator strength differs by only 1.42e-4 relative. The strict per-root
gate is still reported as failed; this aggregation is diagnostic evidence only.
The size-8 dynamic failures are SOS at 0.65 eV (3.44e-3), SOS at 1.16 eV
(2.86e-3), and linear response at 1.16 eV (1.78e-3). The 0.65 eV request lies only
4.01e-3 eV from the nearest CPU excitation pole.

The raw route-decomposition record is
`benchmarks/five-item-20260905-response-precision.json`. A targeted dimer
decomposition keeps the same STDA response solver while selecting ground-state
precision independently. WebGPU-f32 H0 with CPU-f64 SCF gives a
3.44e-3 worst 1.16 eV linear-response error; CPU-f64 H0 with WebGPU-f32 SCF gives
1.11e-3; the composed WebGPU path gives 5.12e-3. Thus both f32 ground-state stages
contribute independently and their perturbations are amplified by the response
problem. An artificial tighter-SCF probe does not provide a valid workaround: the
CPU path completes while the WebGPU path fails the explicitly restored restart
convergence step. Production convergence settings, response equations and the
`1e-3` gate remain unchanged. Work item 3 is therefore closed as a measured
performance/precision audit with an explicit cross-backend response limitation,
not as a claim of `1e-3` WebGPU response parity.

## 4. Final validation and code review

The maintained offline workspace default test matrix passes 2,024 tests across
57 test harness summaries, with five pre-existing ignored tests. Counts from
other feature matrices are reported separately and overlap the default tests.
The final native webgpu/gxtb-audit TB library has 1,283 passes and five existing
ignored tests. STDA's slow-test matrix has 123 passes (82 library, 4+4 public
input/preparation, 33 excitation integration), with three existing ignored tests.
The scientific feature checks additionally pass six molecular/one-center parity
tests, eight periodic dispersion/workflow tests and six finite-difference AES
gradient tests. The Molden CLI integration passes. Strict repository policy has
29 passes and zero orphan files; all 50 AST tests including snapshots pass.

The source-derived architecture report was refreshed after the ownership changes
and passes its unchanged check. All-feature/all-target tb/stda/CLI compilation,
workspace default all-target compilation and workspace all-feature library,
binary and example compilation pass. The final source is rustfmt-clean.
Three separate Rustdoc trees pass -D warnings and validate the xtb/electronic
public entries, the private SCF entry, and the absence of the removed calculation
entry. The executable standalone response example runs successfully. Workspace
documentation tests report 18 passes and two pre-existing ignored examples.

Clippy passes for all workspace production libraries/binaries/examples with all
features, and for every tb/stda/CLI target with all features. The exploratory
workspace-wide Clippy --all-targets invocation also forces upstream hdf5-lite
library test code, even though its existing manifest declares lib.test=false.
That upstream test code requires external tempfile/hdf5 development dependencies
outside the maintained offline target set. Its seven unresolved imports remain in
the original log; no source test was deleted or newly ignored. The maintained
hdf5-lite read-util tests, production features and complete default workspace
matrix pass. Existing Clippy advisory warnings are not represented as zero warnings.

Code rereview covered failed preparation and retry, lifetime pins, input/geometry
invalidation, cache eviction, f32 operator keys, source checksums, complete versus
partial GPU Fock ownership, and scalar readback allocation. Historical unused
accessors were removed; range-solver reference entry points used only by tests
are compiled only for those tests. Sympy 1.14.0, obtained from the existing offline
cache, verified the shifted-operator identity and packed f32 storage formula.
No new numerical correction, fixture-fitting term, fallback, relaxed convergence
criterion or ignored regression was introduced.

Full records are in the five-item final-matrix, final-scientific-matrix, Rustdoc
and final-build-validation JSON files. Original failed attempts remain available;
`five-item-20260905-validation-summary.json` distinguishes each command's real
exit code and avoids adding together overlapping feature-matrix test counts.

## Remaining item ledger

| Item | Acceptance still required |
|---|---|
| 5. Documentation and Git consolidation | Update current documentation, preserve and review unique old worktree contents, push commits, remove redundant branches/worktrees and verify clean main |

# Fe3O4 DIIS Localization and Recovery Implementation Plan

> **Outcome (2026-07-16):** Tasks 1--4 localized the first material branch to
> platform dense arithmetic in an ill-conditioned cycle-10 Pulay system. Final
> Fe3O4 energy, force, stress, and wavefunction-derived gates pass the revised
> `5e-3` relative or `5e-5` absolute contract; scalar charge alone remains the
> explicitly reported dense-sensitive caveat. Per the user's final-product-only
> rule, the perturbation panel and further intermediate alignment below are
> superseded; production DIIS remains unchanged.

> **For agentic workers:** REQUIRED: The primary agent executes this plan directly with `superpowers:executing-plans`; project policy forbids implementation delegation. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Identify and fix the first non-dense SCF/DIIS algorithm difference that sends native Rust Fe3O4 to a different final state, or leave production code unchanged if only dense solve-to-density rounding remains.

**Architecture:** Add a focused `.A`-variant released-boundary microscope and a deterministic Fe3O4 perturbation panel. Compare source state, raw Fock, Pulay history/Gram/coefficients, mixed Fock, and solved density in order; permit a production change only at the first named released boundary that differs.

**Tech Stack:** Rust/ndarray, pure-Rust translated LAPACK in `crates/algebra`, Python `unittest`, GDB Python against the named x86_64 binary in Docker/QEMU, Cargo integration tests.

---

### Task 1: Variant-aware focused released capture

**Files:**
- Create: `scripts/test_gxtb_fe3o4_diis_capture.py`
- Create: `var/gxtb_recovery/o12_periodic/capture_fe3o4_diis_A.gdb`
- Reference: `var/gxtb_recovery/o9_cycles/capture_cycles.gdb`

- [ ] **Step 1: Write the failing static contract test**

Test that the new script names the released `.A` entry/source, post-mixer,
raw-Fock, solve-input, output-state, mixer-error, and convergence boundaries;
requires `O12_FE3O4_CAPTURE_PATH` and selected cycles; and records the `.A`
wavefunction/info registers (`r12`/`r15`).

- [ ] **Step 2: Run the test and verify RED**

Run: `python3 -m unittest scripts.test_gxtb_fe3o4_diis_capture -v`

Expected: FAIL because `capture_fe3o4_diis_A.gdb` does not exist.

- [ ] **Step 3: Implement the minimal focused GDB script**

Reuse the descriptor readers from `capture_cycles.gdb`, but capture only:

```text
source_state       0x1223c30, object rcx
post_mixer_state   0x1224368, object r12
raw_fock           0x1224635, object r12, info r15
solve_input        tblite_scf_diag_mp_get_density_
output_state       0x12247b9, object r12
mixer_error        tblite_scf_iterator_mp_check_convergence_ boundary
convergence        tblite_scf_iterator_mp_check_convergence_ return boundary
```

Stop after the configured maximum cycle. Do not change the shared O9 capture
or invalidate existing fixture hashes.

- [ ] **Step 4: Run the test and verify GREEN**

Run: `python3 -m unittest scripts.test_gxtb_fe3o4_diis_capture -v`

Expected: PASS.

### Task 2: Capture and localize cycles 8--11

**Files:**
- Create: `var/gxtb_recovery/o12_periodic/fe3o4_cycles8_11_x86_A.jsonl`
- Create: `scripts/test_analyze_gxtb_fe3o4_diis.py`
- Create: `scripts/analyze_gxtb_fe3o4_diis.py`
- Reference: `var/gxtb_recovery/o12_periodic/fe3o4_cycles1_16_rust_full_fock.jsonl`

- [ ] **Step 1: Run the focused x86 capture**

Start the named binary under `qemu-x86_64 -g` in `gxtb-o13-qemu` with
`OMP_NUM_THREADS=1`, `--gxtb --grad --norestart --uhf 4`, selected cycles
`8,9,10,11`, and maximum cycle 11. Attach `gdb-multiarch` with the new script.

Expected: four complete selected-cycle records with the named binary SHA.

- [ ] **Step 2: Write the failing analyzer test**

Use small synthetic JSONL records to require maximum-absolute and relative-L2
comparisons for source density, raw Fock, solve Fock, output density, charges,
orbital energies, and occupations. Require the report to name the first cycle
and boundary exceeding a supplied diagnostic threshold.

- [ ] **Step 3: Run the analyzer test and verify RED**

Run: `python3 -m unittest scripts.test_analyze_gxtb_fe3o4_diis -v`

Expected: FAIL because the analyzer is absent.

- [ ] **Step 4: Implement the minimal analyzer**

Decode released descriptor values and Rust channel-major trace arrays, compare
identically ordered spin channels, and emit JSON. Do not define a production
parity threshold for intermediate state.

- [ ] **Step 5: Run the analyzer test and verify GREEN**

Run: `python3 -m unittest scripts.test_analyze_gxtb_fe3o4_diis -v`

Expected: PASS.

- [ ] **Step 6: Analyze the real capture**

Run the analyzer against released cycles 8--11 and native cycles 1--16.

Expected: identify whether the first material difference enters source state,
raw Fock, DIIS solve Fock, or solve-to-density.

### Task 3: Pin the DIIS Gram and coefficient boundary

**Files:**
- Modify: `var/gxtb_recovery/o12_periodic/capture_fe3o4_diis_A.gdb`
- Modify: `scripts/test_gxtb_fe3o4_diis_capture.py`
- Modify: `crates/tb/src/scf/info.rs`
- Modify: `crates/tb/src/scf/driver.rs`
- Test: `crates/tb/src/scf/driver.rs`

- [ ] **Step 1: Use Ghidra/Rizin and dynamic call tracing to identify the named released Fock-DIIS Gram/solve boundary**

Record the released function, program counter, dimensions, history count, Gram
layout, constrained RHS, coefficients, and Fock-history order. Do not infer any
field from residual fitting.

- [ ] **Step 2: Write failing tests for the new capture fields and Rust trace fields**

Require the GDB script to emit `diis_history_count`, `gram`, `rhs`, and
`coefficients`. Add a Rust unit test that a high-gain seven-vector DIIS event
retains the Gram and coefficient vectors when trace collection is enabled.

- [ ] **Step 3: Verify RED**

Run:

```bash
python3 -m unittest scripts.test_gxtb_fe3o4_diis_capture -v
cargo test -p tb scf::driver::tests::gxtb_macrocycle_trace_records_diis_gram -- --exact
```

Expected: both fail because the fields are absent.

- [ ] **Step 4: Implement diagnostic-only capture fields**

Add optional trace storage without changing normal SCF arithmetic. Extend the
named GDB capture with the statically and dynamically verified offsets.

- [ ] **Step 5: Verify GREEN and capture cycle 10**

Run the two focused tests, then repeat the released capture for cycle 10.

Expected: tests pass and both sides expose same-dimension Gram/RHS/coefficient
records.

- [ ] **Step 6: Compare in sequence**

Compare history vectors, Gram, RHS, coefficient solution, and coefficient
application separately. State one root-cause hypothesis from the first mismatch.

### Task 4: Implement a non-dense fix only if proven

**Files:**
- Modify conditionally: `crates/tb/src/scf/fock_diis.rs`
- Modify conditionally: `crates/tb/src/scf/diis.rs`
- Modify conditionally: `crates/tb/src/scf/driver.rs`
- Test: colocated unit tests in the first differing owner
- Fixture: a minimal isolated released Gram/history capsule

- [ ] **Step 1: Write one failing non-vacuous regression test**

Pin the exact named released input and expected output at the first differing
boundary. The test must fail with the current implementation for the observed
reason.

- [ ] **Step 2: Verify RED**

Run the exact new Rust test and record the mismatching value/dimension.

- [ ] **Step 3: Implement the smallest evidence-backed fix**

Permitted fixes are history ownership/order, dot-reduction order, constrained
small solve translation, or coefficient application order. Use checked-in
pure-Rust LAPACK translations if the constrained solve differs. Add no
case selector, fitted coefficient, fallback, or external LAPACK dependency.

- [ ] **Step 4: Verify GREEN and rerun Fe3O4**

The boundary regression must pass. Rerun native Fe3O4 and require final charge
and quadrupole parity under the final gate.

- [ ] **Step 5: Dense-only stop rule**

If Task 3 proves all DIIS stages match and the first difference is solely the
generalized eigensolve/density rounding boundary, make no production fix and
document that result.

### Task 5: Deterministic Fe3O4 perturbation panel

**Files:**
- Create: `scripts/test_generate_gxtb_fe3o4_panel.py`
- Create: `scripts/generate_gxtb_fe3o4_panel.py`
- Create: `tests/parity_systems/gxtb_fe3o4_panel/*.poscar`
- Create: `crates/tb/tests/fixtures/gxtb/fe3o4_diagnostic_panel/released.json`
- Create: `crates/tb/tests/gxtb_fe3o4_diagnostic_panel.rs`

- [ ] **Step 1: Write failing generator tests**

Require exact atom counts/species, unchanged baseline, one `0.01 Angstrom`
oxygen displacement, exact 0.98/1.02 lattice and Cartesian scaling, and stable
SHA-256 outputs.

- [ ] **Step 2: Verify RED**

Run: `python3 -m unittest scripts.test_generate_gxtb_fe3o4_panel -v`

Expected: FAIL because the generator is absent.

- [ ] **Step 3: Implement and generate the panel**

Parse and render the existing POSCAR deterministically. Encode UHF 4/UHF 0 in
the fixture manifest, not in geometry comments.

- [ ] **Step 4: Verify GREEN**

Run the generator tests and rerun generation with `git diff --exit-code` for
idempotence.

- [ ] **Step 5: Capture released final products and write the failing parity test**

Capture Docker/x86 OMP1 final energy, gradient, lattice gradient, charge/spin,
shell populations, orbitals/occupations, WBO, dipoles, and quadrupoles. Write a
test using relative `5e-3` or absolute `5e-5`.

- [ ] **Step 6: Verify the test exposes the baseline before a fix and passes after a proven fix**

The panel is diagnostic evidence, not authority for a formula.

### Task 6: Full final-product and performance validation

**Files:**
- Modify: `docs/gxtb-implementation-tracker.md`
- Modify: `docs/gxtb-exchange-decision-log.md`

- [ ] **Step 1: Run focused tests**

```bash
python3 -m unittest scripts.test_gxtb_fe3o4_diis_capture scripts.test_analyze_gxtb_fe3o4_diis scripts.test_generate_gxtb_fe3o4_panel -v
cargo test -p tb --test gxtb_fe3o4_diagnostic_panel -- --nocapture
```

- [ ] **Step 2: Run required final-product gates**

```bash
cargo test -p tb --test gxtb_properties -- --nocapture
cargo test -p tb --test gxtb_heavy_final_products -- --nocapture
```

Confirm MnO2, UO2Cl2, all 29 f elements, and the Fe3O4 panel. Ce2O3 remains
conditional.

- [ ] **Step 3: Compare pinned-host performance**

Run native Rust and Docker/x86 released binary on the same pinned host. Report
cycles and wall time; fewer cycles are preferred, cycle parity is not required.

- [ ] **Step 4: Update evidence documents**

Record the exact first mismatch, named binary boundary, source for any fix,
final-product results, performance, and dense-only caveat if applicable.

- [ ] **Step 5: Run final verification**

```bash
cargo fmt --all -- --check
git diff --check
```

Expected: all selected tests and formatting checks pass.

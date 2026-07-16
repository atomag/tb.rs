# O12 Derivative-Capsule Recovery Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish O12 periodic g-xTB force and lattice-gradient parity using a complete fixed-state derivative capsule and one shared normal-runtime/replay executor.

**Architecture:** Add typed boundary recording to the existing production derivative ladder, then replay complete x86 density/X/potential capsules through that same ladder. Use one fast asymmetric sentinel for discovery and reserve larger release cells for validation. Only the first named mismatching writer may trigger targeted decompilation or implementation changes.

**Tech Stack:** Rust/ndarray/cargo tests; Python fixture curators; privileged x86 Docker under Colima/QEMU; GDB, Rizin, Ghidra; rendered paper images; local `ref/tblite`.

---

### Task 1: Correct O12 status and define the capsule contract

**Files:**
- Modify: `docs/gxtb-implementation-tracker.md`
- Modify: `docs/superpowers/plans/2026-07-13-full-gxtb-theory-recovery.md`
- Create: `docs/superpowers/specs/2026-07-14-o12-derivative-capsule-design.md`

- [x] Record that O12.6b-1 through b-5 are exact.
- [x] Record that b-6 is blocked by missing X/potential replay inputs, not a
  missing equation.
- [x] Make NaCoO2 raw sigma the first failing derivative release boundary.
- [x] Keep NaCl closures explicitly NaCl-specific.

### Task 2: Add typed derivative boundary recording

**Files:**
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Test: `crates/tb/src/xtb/singlepoint.rs`

- [x] Write an exact test requiring all nine periodic writer snapshots from a
  normal NaCl call, including finite gradient/raw-sigma arrays and strict order.
- [x] Run the exact test and verify it fails because no typed trace is exposed.
- [x] Add public read-only writer/boundary/trace types and an optional internal
  recorder to `compute_final_derivatives`.
- [x] Pass no recorder from normal runtime and validate the existing exactly-once
  writer order unchanged.
- [x] Rerun the exact test and existing O12 NaCl ownership gates. The new exact
  trace gate passes as one test; the focused legacy ownership gates remain to
  be rerun after capsule wiring.

### Task 3: Add the complete replay input and hard validation

**Files:**
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Test: `crates/tb/tests/gxtb_pbc.rs`

- [x] Write a failing test showing density/charge/multipoles without `xmat` and
  finalized potential are rejected.
- [x] Add `GxtbPeriodicDerivativeReplayInput` containing a compatible
  `Wavefunction` and finalized `Potential`.
- [x] Validate spin count, all dimensions, finiteness, non-stale X channels,
  and potential dimensions; missing inputs are hard errors.
- [x] Add `xtb_gxtb_replay_periodic_derivative_ledger`, which prepares normal
  runtime and invokes the shared executor with the explicit potential.
- [x] Prove a complete live-Rust capsule replay matches the normal call exactly.

### Task 4: Freeze a fast non-vacuous asymmetric capsule

**Files:**
- Create: `crates/tb/tests/fixtures/gxtb/pbc_o12/nacl_triclinic_probe/NaCl.poscar`
- Create: `var/gxtb_recovery/o12_periodic/capture_derivative_capsule.gdb`
- Create: `scripts/curate_gxtb_pbc_derivative_capsule.py`
- Create: `crates/tb/tests/fixtures/gxtb/pbc_o12/nacl_triclinic_probe/derivative_capsule.json`
- Test: `crates/tb/tests/gxtb_pbc.rs`

- [x] Create one deterministic shear/displacement from the frozen NaCl cell.
- [x] Capture density, X/wdensity, all accepted multipoles/charges, finalized
  potentials, writer boundaries, PCs, and translation/list provenance in one
  x86 run.
- [x] Curate a small hash-bound capsule and require every targeted writer to
  have a nonzero diagnostic norm.
- [x] Make exactly one capsule-completeness test run and pass.

### Task 5: Close the first fixed-state raw-sigma mismatch

**Files:**
- Modify only the source file owning the first proven mismatch.
- Test: `crates/tb/tests/gxtb_pbc.rs`

- [x] Replay the sentinel capsule through Rust and stop at the first writer
  mismatch.
- [x] Capture the exact arguments/returns of only that x86 writer.
- [x] Read the corresponding rendered paper image and/or complete local
  `ref/tblite` routine.
- [x] Write a failing isolated component test.
- [x] Implement only the evidence-backed formula or wiring correction.
- [x] Pass the isolated writer and sentinel ledger. The focused PBC suite is a
  Task 8 release gate because it includes heavy live systems.

### Task 6: Close NaCoO2 fixed-state stress and live release

**Files:**
- Modify: `var/gxtb_recovery/o12_periodic/capture_final_state.gdb`
- Modify: `scripts/curate_gxtb_pbc_derivative_boundaries.py`
- Modify: `crates/tb/tests/fixtures/gxtb/pbc_o12/nacoo2_layered/`
- Test: `crates/tb/tests/gxtb_pbc.rs`

- [ ] Extend the terminal capture with exact X/wdensity and finalized potential.
- [ ] Replay raw-sigma writers in released order and close the first mismatch.
- [ ] Match complete raw sigma and public lattice conversion.
- [ ] Run live NaCoO2; force and lattice relative L2 errors must each be
  `<=1e-3`, with cycle count diagnostic.

### Task 7: Close the remaining release systems by dependency

**Files:**
- Modify: `crates/tb/tests/fixtures/gxtb/pbc_o12/`
- Test: `crates/tb/tests/gxtb_pbc.rs`

- [ ] Close NaCl stress generalization and diamond force using non-vacuous
  asymmetric diagnostics without relaxing the release tolerance.
- [ ] Close TiO2 energy/charge/SCF before derivatives.
- [ ] Close Fe3O4 unrestricted energy/charge/SCF before derivatives.
- [ ] Close every five-cell force/lattice relative L2 gate at `1e-3`.

### Task 8: Heavy/open-shell and O12 release closure

**Files:**
- Create/modify: `crates/tb/tests/fixtures/gxtb/pbc_o12/mno2_pyrolusite/`
- Create/modify: `crates/tb/tests/fixtures/gxtb/pbc_o12/ce2o3_a_type/`
- Modify: `docs/gxtb-implementation-tracker.md`

- [ ] Freeze complete MnO2 (`UHF=6`) and Ce2O3 (`UHF=2`) capsules.
- [ ] Pass forward, force, and lattice gates for both.
- [ ] Run focused exact tests, full `gxtb_pbc`, five-cell release gate, policy
  scans, formatting, and `git diff --check`.
- [ ] Mark O12 complete only when all required commands visibly execute and
  pass.

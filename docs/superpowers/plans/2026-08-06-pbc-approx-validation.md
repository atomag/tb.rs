# Approximate PBC Translation Validation Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure whether Oracle's approximate periodic Reynolds projection satisfies the accepted `1e-3` energy, force, and stress contract.

**Architecture:** Apply the hashed Oracle patch only in this isolated worktree. Generate deterministic explicit supercells from checked-in POSCAR fixtures, run canonical and candidate workflows with unchanged numerical settings, and produce a machine-readable comparison report that classifies exact versus approximate runs from diagnostic logs.

**Tech Stack:** Rust workspace, `tb` release CLI, POSCAR fixtures, Node.js experiment harness, JSON/tagged-output evidence.

---

### Task 1: Prepare the isolated candidate

**Files:**
- Apply: `.oracle/downloads/gxtb-pbc-polished-2026-08-06/polished/gxtb_pbc_translation_polished_vs_clean.patch`
- Verify: Oracle patch SHA-256 and clean baseline manifest

- [ ] Verify the patch hash and baseline identity.
- [ ] Apply the patch in the isolated worktree.
- [ ] Build `tb` offline in release mode.
- [ ] Run the Oracle regression suites.

### Task 2: Generate difficult explicit supercells

**Files:**
- Create: `scripts/generate_poscar_supercell.mjs`
- Create: `bench_data/pbc_supercells/Fe3O4_2x2x2.poscar`
- Create: `bench_data/pbc_supercells/LaCl3_2x2x2.poscar`

- [ ] Write a deterministic POSCAR replication script.
- [ ] Validate atom counts, lattice scaling, species ordering, and fractional-coordinate bounds.
- [ ] Generate Fe3O4 and LaCl3 2x2x2 fixtures from checked-in primitive cells.
- [ ] Confirm ordinary canonical energy runs converge.

### Task 3: Run classification probes

**Files:**
- Create: `.oracle/experiments/pbc-approx-2026-08-06/classification.json`
- Preserve: candidate diagnostic logs

- [ ] Run one-thread candidates for TiO2, Fe3O4, and LaCl3.
- [ ] Parse subgroup order, overlap/Fock commutators, gate, cycles, and fallback markers.
- [ ] Classify each run as exact, approximate, ineligible, or failed.
- [ ] Select only genuinely approximate converged systems for derivative comparison.

### Task 4: Compare energy, forces, and stress

**Files:**
- Create: `scripts/measure_pbc_translation_accuracy.mjs`
- Create: `.oracle/experiments/pbc-approx-2026-08-06/summary.json`
- Preserve: baseline/candidate tagged outputs and logs

- [ ] Run canonical and candidate tagged gradient/virial workflows at one thread.
- [ ] Repeat at four threads without changing any numerical parameter.
- [ ] Compute relative energy, gradient Frobenius, and virial Frobenius errors.
- [ ] Record absolute maximum, RMS, convergence, cycles, and wall time.
- [ ] Fail the acceptance report if any approximate result reaches `1e-3`.

### Task 5: Decide merge eligibility

**Files:**
- Update: `docs/superpowers/specs/2026-08-06-pbc-approx-validation-design.md`

- [ ] Summarize retained successes, failures, and ineligible structures.
- [ ] State precisely which PBC activation contract the evidence supports.
- [ ] Do not merge production code until the measured result is reported.

# PBC Reynolds Default-On Evaluation

**Goal:** Decide whether the validated periodic Reynolds translation-sector SCF
path can safely be enabled by default while preserving canonical behavior
elsewhere and the final full canonical audit.

**Outcome:** Enable the canonical-seeded Reynolds path automatically when its
existing runtime and geometry eligibility checks pass, with
`TB_DISABLE_GXTB_PBC_TRANSLATION_BLOCKS=1` as the explicit opt-out. The first
paired convergence sweep found one real regression:
`CeCl3_molecular_2x1x1` converged canonically in 219 cycles while a Reynolds
trajectory started from cycle one exhausted 250 cycles. The sourced canonical
seed recovers it in 217 cycles.

**Approved recovery:** Preserve the existing Reynolds projection and sector
solver unchanged, but use this sourced phase sequence:

1. one ordinary full canonical eigensolve and density construction;
2. Reynolds-constrained intermediate SCF cycles;
3. one or more mandatory ordinary full canonical validation cycles.

The canonical seed follows the checked-in reference boundary at
`ref/tblite/src/tblite/scf/iterator.f90` (`solver%get_density`) and
`ref/tblite/src/tblite/scf/diag.f90` (`self%solve`, occupation, and full density
construction). It is a semantic initialization phase, not a fitted warm-up
count.

**Evidence:** The checked-in Reynolds equation and isolated algebra tests remain
the formula source. The August 6 validation corpus establishes a `1e-3`
energy/force/stress acceptance boundary, including a repeated LuF3 4x4x2
four-thread gradient benchmark with a 25.27% median wall-time reduction and a
12.37% median peak-RSS reduction after adding the canonical seed.

---

### Task 1: Pin activation semantics

**Files:**
- Modify: `crates/tb/src/scf/periodic_translation_blocks.rs`

- [x] Add pure policy parsing for automatic, explicit enable, forced diagnostic,
      disabled, and conflicting environment states.
- [x] Add a focused unit test for those four states.
- [x] Add automatic construction that returns `None` only when no supported
      nontrivial translation subgroup exists.

### Task 2: Wire one dispatch decision through SCF and KFOCK

**Files:**
- Modify: `crates/tb/src/scf/driver.rs`
- Modify: `crates/tb/src/scf/dense_fock.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/dense_fock.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs`

- [x] Select automatic Reynolds only for periodic, zero-temperature g-xTB using
      the full SYGVD path and no conflicting SCF experiment.
- [x] Preserve force-on validation errors and canonical dispatch for
      ineligibility.
- [x] Propagate the selected state into KFOCK without global mutable state.
- [x] Keep default execution quiet; retain detailed diagnostics for force-on.

### Task 3: Update measurement ownership and decision record

**Files:**
- Modify: `scripts/measure_pbc_translation_accuracy.mjs`
- Modify: `docs/superpowers/specs/2026-08-06-pbc-approx-validation-design.md`

- [x] Keep baseline mode explicitly opted out for unambiguous same-binary
      comparisons.
- [x] Record the expanded accuracy envelope, repeated timing, and automatic
      eligibility contract.

### Task 4: Verify

- [x] Run focused activation and Reynolds algebra tests.
- [x] Build the optimized release-LTO binary.
- [x] Verify an ineligible primitive PBC case remains canonical.
- [x] Verify an eligible approximate case activates automatically, stays below
      `1e-3`, and its opt-out baseline remains available.
- [x] Re-run the four-thread LuF3 4x4x2 gradient benchmark and inspect time/RSS.
- [x] Pair every observed nonconverged projected case with canonical execution;
      identify the one canonical-success/Reynolds-failure case that motivates
      the canonical seed.

### Task 5: Add the sourced canonical initialization phase

**Files:**
- Modify: `crates/tb/src/scf/periodic_translation_blocks.rs`
- Modify: `crates/tb/src/scf/driver.rs`

- [x] Pin the state sequence with focused coverage:
      `CanonicalSeed -> Constrained -> CanonicalValidation`.
- [x] Run exactly one ordinary full canonical density construction before the
      first constrained cycle.
- [x] Reset convergence evidence after the seed so only the changed trajectory
      can trigger the final audit.
- [x] Retain the mandatory full canonical validation and no-fallback behavior.
- [x] Report canonical seed, constrained, and validation cycle counts.

### Task 6: Re-evaluate default-on with opt-out

- [x] Re-run the known CeCl3 convergence counterexample at one and four threads.
- [x] Pair the complete observed nonconvergence panel against canonical runs.
- [x] Re-run the energy/gradient/virial corpus at one and four threads.
- [x] Re-run the large four-thread timing and RSS controls.
- [x] Require zero canonical-success/Reynolds-failure cases and every jointly
      converged relative energy/gradient/virial difference below `1e-3`.
- [x] If and only if those gates pass, make automatic activation the default
      and preserve `TB_DISABLE_GXTB_PBC_TRANSLATION_BLOCKS=1` as the opt-out.

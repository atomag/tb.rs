# g-xTB Initial Magnetic Moments Implementation Plan

> **For agentic workers:** REQUIRED: Execute directly in the root agent. The project policy prohibits implementation delegation and planning review subagents.

**Goal:** Add source-backed atom-resolved initial magnetic moments to g-xTB and wire them through stateful `ase.rs` workflows without changing default g-xTB or GFN2 results.

**Architecture:** `AccuracySettings` carries an optional atom vector. A focused SCF guess helper validates it, converts ASE spin populations to tblite partial-charge magnetization, and reuses the checked-in generic shell partition. `ase.rs` forwards atom metadata only for cold g-xTB guesses, includes it in cache identity, and reports final moments from the converged wavefunction.

**Tech Stack:** Rust, ndarray, tb.rs SCF and wavefunction modules, ase.rs calculator/cache infrastructure, Cargo tests, released ARM64 xTB 6.7.1.

---

## Ten-step implementation and acceptance checklist

### Step 1: Pin the evidence boundary

- [x] Read the g-xTB SI equations for the magnetization channel.
- [x] Verify the released xTB 6.7.1 normal SCF interface exposes global UHF,
  but no atom-resolved initial-moment input.
- [x] Pin the atom-to-shell mapping to checked-in tblite `shell_partition`.

### Step 2: Pin the low-level input contract

**Files:**
- Modify: `crates/tb/src/scf/guess.rs`
- Modify: `crates/tb/src/scf/types.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`

- [x] Write failing tests for vector length, non-finite values, total-spin mismatch, and zero-total AFM activation.
- [x] Run the focused tests and verify each fails because the API is absent.
- [x] Add the minimal optional input type and validation helper.
- [x] Run the focused tests and verify they pass.

### Step 3: Seed atom and shell magnetization

**Files:**
- Modify: `crates/tb/src/scf/guess.rs`
- Modify: `crates/tb/src/scf/driver.rs`

- [x] Write a failing multi-shell test that expects `q_A^mag = -m_A` and exact `shell_partition` output.
- [x] Run it and verify the moment channel remains zero.
- [x] Install the validated moment vector after the normal g-xTB EEQBC charge seed.
- [x] Keep the no-input path equivalent and reject the input for non-g-xTB calculators.
- [x] Run focused SCF guess and driver tests.

### Step 4: Activate unrestricted AFM guesses

- [x] Make a nonzero local moment vector request two spin channels even when
  its total and global UHF are zero.
- [x] Test the zero-total antiferromagnetic case independently.

### Step 5: Wire the normal ASE input and cache identity

**Files:**
- Modify: `../ase.rs/src/cache.rs`
- Modify: `../ase.rs/src/calculator.rs`
- Test: `../ase.rs/tests/gxtb_calculator.rs`

- [x] Write failing tests showing moment changes invalidate results and nonzero zero-total moments enable unrestricted g-xTB.
- [x] Run the tests and verify the expected failures.
- [x] Add moment bits to the appropriate cache identity and forward the vector into per-run accuracy settings.
- [x] Preserve compatible converged geometry warm starts and prevent reuse after unconverged SCF.
- [x] Run the focused ASE tests.

### Step 6: Enforce cold-seed and warm-state semantics

- [x] Apply atom moments only when g-xTB constructs a cold guess.
- [x] Never overwrite an explicit file restart or compatible initialized
  in-memory wavefunction.
- [x] Never retain an unconverged wavefunction and never run a hidden fallback
  calculation.

### Step 7: Report converged moments

**Files:**
- Modify: `../ase.rs/src/calculator.rs`
- Test: `../ase.rs/tests/gxtb_calculator.rs`

- [x] Write a failing test for final physical moments equal to the negative tblite atomic magnetization-charge channel.
- [x] Expose final moments through the ASE-style calculator getter without
  overwriting the initial moments stored on `Atoms`.
- [x] Run the focused test and related population-analysis tests.

### Step 8: Validate repeated ASE workflows

- [x] Test exact result caching, compatible warm starts, and independent
  displaced calculations.
- [x] Exercise optimization, MD, vibrations, phonons, and NEB with g-xTB.

### Step 9: Validate default g-xTB and GFN2 parity

- [x] Run default no-moment g-xTB against the released ARM binary.
- [x] Run focused and broad GFN2 regressions.
- [x] Confirm no default electronic-temperature behavior changed.

### Step 10: Validate Fe3O4 and audit the result physically

**Files:**
- Reuse: `app/tests/fixtures/gxtb/fe3o4_pbc/Fe3O4.poscar`
- Reuse: released ARM64 g-xTB package under `ref/xtb-gxtb/`

- [x] Run the 7-atom Fe3O4 cell at `OMP_NUM_THREADS=1`, UHF 4, zero final
  electronic temperature, and the ferrimagnetic seed.
- [x] Run the harder 14-atom cell at one thread and UHF 8.
- [x] Record convergence, iterations, total energy, final atom moments, and whether independent cold repeats agree.
- [x] Reject the annealed 14-atom endpoint because it loses the ferrimagnetic
  Fe sign pattern; do not wire annealing into the example or production path.
- [x] Confirm every production mapping is cited to the SI or checked-in tblite source.
- [x] Confirm no Fe-specific coefficient, selector, correction, or fallback entered production.
- [x] Inspect both repository diffs and preserve unrelated existing edits.
- [x] Run formatting, build, and final relevant test suites before reporting completion.

## Recorded final evidence

- Released ARM xTB 6.7.1 GFN2 water: `-5.065772968305 Eh`; Rust:
  `-5.065772971579 Eh` (absolute delta `3.27e-9 Eh`).
- Released ARM g-xTB Fe3O4 capture, no atom seed: `-4077.023822700914 Eh`;
  Rust no-seed result: `-4077.023823945362 Eh` (absolute delta
  `1.24e-6 Eh`).
- Rust seeded 7-atom Fe3O4, one core and zero electronic temperature:
  converged in 158 iterations at `-4077.024060280284 Eh`. Independent cold
  repeats were identical. Final physical moments were
  `[-3.8681927148, 4.5699000718, 4.8423959563, 1.3201798369,
  -2.0956082374, -2.1615334122, 1.3928584994]`, summing to 4.
- The 14-atom zero-temperature case remained unconverged. Temperature
  annealing reached a zero-temperature endpoint only by losing the
  ferrimagnetic Fe sign pattern, so that route was rejected.

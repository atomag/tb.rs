# g-xTB Runtime Deduplication Implementation Plan

> **For agentic workers:** Execute directly in the root agent because this
> repository's `AGENTS.md` forbids delegated implementation and debugging.

**Goal:** Remove the requested duplicate traversals and retained allocations
while preserving exact production behavior.

**Architecture:** Geometry-dependent derivative data and expensive SCF
subsystems have one live owner. Periodic rank work is fused at its traversal
boundary. Production-only representations are compact; diagnostic materializers
remain explicit. Lazy matrix inputs and reusable workspaces prevent
derivative/mixer temporaries.

**Tech Stack:** Rust, ndarray, Rayon, existing pure-Rust algebra kernels, Cargo
tests, `release-lto`, macOS `/usr/bin/time -l`.

---

### Task 1: Internal-CN bundle and live shell-TB/AES owners

**Files:**
- Modify: `crates/tb/src/xtb/gxtb.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Modify: `crates/tb/src/scf/runtime.rs`
- Test: the same modules

- [ ] Add failing tests that derivative preparation owns one CN bundle and
  production final response performs no CN or owner reconstruction.
- [ ] Introduce the shared bundle and route every final consumer through it.
- [ ] Borrow live shell-TB/AES owners for production final response.
- [ ] Run focused tests and `cargo test -p tb --lib`.

### Task 2: Fuse periodic AES rank traversal

**Files:**
- Modify: `crates/tb/src/coulomb/multipole.rs`
- Modify: `crates/tb/src/xtb/gxtb_aes.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Test: `crates/tb/src/xtb/gxtb_aes.rs`

- [ ] Add a failing periodic fixture test comparing fused named channels with
  isolated legacy rank calls and pin one traversal.
- [ ] Implement direct/reciprocal fused accumulation without changing term
  weights or contraction order within a channel.
- [ ] Wire the production final response to the fused kernel.
- [ ] Run focused periodic derivative/stress tests and the full library suite.

### Task 3: Compact production exchange and KFOCK work

**Files:**
- Modify: `crates/tb/src/xtb/gxtb_exchange/dense_fock.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/kfock/source_field.rs`
- Modify: `crates/tb/src/scf/dense_fock.rs`
- Modify: `crates/tb/src/scf/runtime.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Test: exchange modules and single-point runtime tests

- [ ] Add failing tests for exclusive released ownership, live final replay,
  symmetric reverse-product reuse, and exact-support-plan use.
- [ ] Implement the production enum while retaining explicit diagnostic state.
- [ ] Reuse the live owner and transpose/support products under existing exact
  contracts.
- [ ] Run exchange parity tests and the full library suite.

### Task 4: Block-sparse ACP and compact lifetime

**Files:**
- Modify: `crates/tb/src/xtb/acp.rs`
- Modify: `crates/tb/src/xtb/gxtb.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Test: ACP and component ownership tests

- [ ] Add failing dense-equivalence and compact-owner tests.
- [ ] Record exact screened projector blocks during the existing recurrence.
- [ ] Use blocks for Hamiltonian and projected-density contractions.
- [ ] Remove retained production ACP Hamiltonian after H0 assembly.
- [ ] Run ACP energy/gradient/q-vSZP and full library tests.

### Task 5: Composite H0 inputs and DIIS workspace recycling

**Files:**
- Modify: `crates/tb/src/xtb/h0.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Modify: `crates/tb/src/scf/fock_diis.rs`
- Test: the same modules

- [ ] Add failing composite-input and stable-workspace tests that pin numerical
  order and storage reuse.
- [ ] Add borrowed three-term H0 input variants and remove adjusted-X/density
  materializations.
- [ ] Replace DIIS transient vectors/history shifting with reusable buffers.
- [ ] Run focused H0/DIIS tests and the full library suite.

### Task 6: Final verification

- [ ] Run `cargo fmt --check` and `git diff --check`.
- [ ] Run `cargo test -p tb --lib`.
- [ ] Build `cargo build --profile release-lto -p tb-cli --bin tb`.
- [ ] Run representative molecular and periodic parity fixtures.
- [ ] Measure four-thread wall time and maximum RSS and record work/traffic
  counters or ownership-shape evidence alongside timing.
- [ ] Re-read repository policy and anti-slop law point by point; confirm this
  non-UI change introduced no interface issue and review the final diff for
  equations, fallback paths, cutoffs, allocations, and ownership.

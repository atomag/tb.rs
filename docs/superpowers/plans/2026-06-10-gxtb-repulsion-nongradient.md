# g-xTB Repulsion Non-Gradient Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the decompiled non-gradient g-xTB repulsion matrix/cache, energy, and charge-potential path.

**Architecture:** Keep generated/decompiled references under `tmp/c2rust/` and expose idiomatic safe Rust from `crates/tblite/src/repulsion/gxtb.rs`. The Rust API uses explicit parameter/cache structs and accepts positions, element type indices, translations, EEQBC charges, and output buffers so it can later plug into the full `gxtb` calculator without public `new_gxtb` naming.

**Tech Stack:** Rust 2021, `ndarray`, local `mctc::env::Real`, Rizin/rz-ghidra evidence, c2rust-generated reference snippets.

---

### Task 1: Matrix Cache and Update

**Files:**
- Modify: `crates/tblite/src/repulsion/gxtb.rs`
- Optional generated reference: `tmp/c2rust/gxtb_repulsion_matrix.c`
- Optional generated reference: `tmp/c2rust/gxtb_repulsion_matrix.rs`

- [x] **Step 1: Write the failing test**

Add a unit test that constructs a two-atom synthetic system with one translation, explicit pair parameters, and precomputed scaled effective charges. The test must call the new cache update API and assert:

```rust
cache.matrix[[0, 1]] == kernel;
cache.matrix[[1, 0]] == kernel;
cache.matrix[[0, 0]] == 0.0;
cache.matrix[[1, 1]] == 0.0;
```

- [x] **Step 2: Run test to verify it fails**

Run:

```sh
cargo test -p tblite repulsion::gxtb::tests::repulsion_cache_update_fills_symmetric_matrix
```

Expected: FAIL because cache/update types do not exist.

- [x] **Step 3: Implement minimal matrix/cache API**

Add `GxtbRepulsionParameters`, `GxtbRepulsionCache`, and `update_repulsion_cache`. The matrix update must follow `get_repulsion_matrix._omp_fn.0`:

```text
if r2 <= cutoff^2 and r2 >= 1e-12:
    alpha_ij = harmonic(scaled_zeff_i, scaled_zeff_j)
    matrix_ij += repulsion_pair_kernel(r, pair(type_i, type_j), alpha_ij)
    matrix_ji += same
```

The scalar kernel already implements the decompiled inverse/damping expression.

- [x] **Step 4: Run test to verify it passes**

Run:

```sh
cargo test -p tblite repulsion::gxtb::tests::repulsion_cache_update_fills_symmetric_matrix
```

Expected: PASS.

### Task 2: Energy and Charge Potential

**Files:**
- Modify: `crates/tblite/src/repulsion/gxtb.rs`

- [x] **Step 1: Write the failing test**

Add a unit test using the cache from Task 1 and asserting decompiled `get_energy`/`get_potential` semantics:

```text
matvec = matrix * scaled_zeff
energy_i = 0.5 * scaled_zeff_i * matvec_i
potential_i -= rep_zeff(Z_i) * rep_q(Z_i) * matvec_i
```

- [x] **Step 2: Run test to verify it fails**

Run:

```sh
cargo test -p tblite repulsion::gxtb::tests::repulsion_energy_and_charge_potential_match_decompiled_path
```

Expected: FAIL because the energy/potential helpers do not exist.

- [x] **Step 3: Implement energy/potential helpers**

Add `repulsion_energy_atomwise`, `repulsion_energy`, and `repulsion_charge_potential`. Use alpha `0.5` for the energy matvec and alpha `1.0` for the potential matvec, matching the `wrap_dsymv` calls in `get_energy` and `get_potential`.

- [x] **Step 4: Run test to verify it passes**

Run:

```sh
cargo test -p tblite repulsion::gxtb::tests::repulsion_energy_and_charge_potential_match_decompiled_path
```

Expected: PASS.

### Task 3: Tracker and Verification

**Files:**
- Modify: `docs/gxtb-implementation-tracker.md`
- Modify: `docs/gxtb-binary-and-theory-analysis.md`

- [x] **Step 1: Update docs**

Record that non-gradient `update`, `get_energy`, and `get_potential` are now represented in Rust, with gradient still pending.

- [x] **Step 2: Run focused verification**

Run:

```sh
cargo fmt
cargo test -p tblite repulsion::gxtb
cargo test -p tblite --test gxtb_reference_fixtures
```

Expected: all pass.

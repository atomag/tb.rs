# g-xTB Exact Work Reduction Implementation Plan

> Execute all implementation and experiments in the root agent. Repository
> policy forbids delegating implementation, debugging, or experimentation.

**Goal:** Implement exact-support KFOCK products, one block-sparse ACP
projector, and a zero-temperature virtual-complement eigensolve, then beat the
released ARM64 g-xTB four-thread molecular benchmark without parameter changes.

**Design:** Preserve dense externally visible AO results while replacing dense
internal work with source-owned exact support. The eigensolver returns a full
canonical final wavefunction, but eligible intermediate cycles reconstruct the
occupied density from a smaller virtual suffix using the checked-in
`D_v = S^-1 - D_o` identity.

**Toolchain:** Rust, ndarray, existing pure-Rust BLAS/LAPACK translations,
Cargo tests, `release-lto`, macOS `/usr/bin/time -l`.

---

### Task 1: Add exact overlap-panel matrix products

**Files:**

- Modify: `crates/tb/src/xtb/gxtb_exchange/mod.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/source_field.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/kfock/dense_fock.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/kfock/handoff.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/dense_fock.rs`
- Modify: `crates/tb/src/scf/runtime.rs`
- Test: `crates/tb/src/xtb/gxtb_exchange/tests.rs`

- [ ] Add failing tests for exact sparse-left and sparse-right overlap products
  over contiguous, scattered, nonsymmetric, empty-off-block, and full support.
- [ ] Add a failing ownership test requiring the auto-installed production
  KFOCK runtime to carry support from `HamiltonianIntegrals.overlap_shells`.
- [ ] Implement `GxtbExactOverlapProductPlan` from copied
  `AoShellBlockSpan` entries.
- [ ] Implement `dense * S`, `S * dense`, and scaled accumulation with
  block-panel GEMM updates.
- [ ] Route `P*S`, `S*P*S`, `S*G`, and `G'*S` through the plan in production.
- [ ] Keep joint-support connected components only in explicitly named
  diagnostic/replay constructors.
- [ ] Run focused exchange tests and `cargo test -p tb --lib`.
- [ ] Build `release-lto`; measure isolated eugenol/caffeine wall time and RSS.

### Task 2: Replace dense ACP overlap ownership with projector channels

**Files:**

- Modify: `crates/tb/src/xtb/acp.rs`
- Modify: `crates/tb/src/xtb/gxtb.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Test: `crates/tb/src/xtb/acp.rs`
- Test: `crates/tb/src/xtb/gxtb.rs`

- [ ] Add failing tests that materialized block channels reproduce the existing
  AO-by-auxiliary overlap, Hamiltonian, and `P*S_acp`.
- [ ] Add failing derivative tests with multiple AO blocks per auxiliary
  channel, pinning cross-block Hamiltonian terms, Cartesian gradient, CN
  response, and q-vSZP basis response.
- [ ] Introduce `AcpProjectorChannel` containing one auxiliary channel and all
  exact screened AO-shell overlap blocks.
- [ ] Build channels directly in the existing overlap recurrence.
- [ ] Form dense `H_acp` from all supported block pairs belonging to each
  auxiliary channel, accumulating one triangle and reflecting it.
- [ ] Form only the supported rows of `P*S_acp` needed by the derivative
  recurrence and CN contraction.
- [ ] Change `AcpProjectorSource` to own channels, weights, and the dense final
  Hamiltonian; provide explicit diagnostic dense materialization.
- [ ] Route the fused Cartesian/q-vSZP derivative through channel-local
  projected values and remove production dense AO-by-auxiliary storage.
- [ ] Keep PBC binary-stub ownership unchanged.
- [ ] Run focused ACP/g-xTB tests and `cargo test -p tb --lib`.
- [ ] Build `release-lto`; measure isolated eugenol/caffeine wall time and RSS.

### Task 3: Add an explicit suffix eigensolver

**Files:**

- Modify: `crates/algebra/src/lapack/dstemr.rs`
- Modify: `crates/algebra/src/lapack/dsyevd.rs`
- Modify: `crates/algebra/src/lapack/sygvd.rs`
- Modify: `crates/algebra/src/lapack.rs`
- Modify: `crates/tb/src/lapack/mod.rs`
- Modify: `crates/tb/src/scf/solver.rs`
- Test: the same algebra modules

- [ ] Add failing `dstemr`/`dsyevd` tests selecting a non-prefix index range,
  including clustered and deflated spectra.
- [ ] Add failing generalized SPD tests that compare a suffix solve with the
  corresponding columns of a full SYGVD solve.
- [ ] Generalize selected-vector recovery from `0..count` to an explicit
  zero-based half-open `start..end` while retaining LAPACK-compatible public
  one-based validation at the tridiagonal boundary.
- [ ] Back-transform only the selected compact columns and place them in the
  leading columns of the caller-owned work matrix.
- [ ] Expose `solve_values_range_prepared_in_place(start, end)` through
  algebra, tb LAPACK, and SCF solver wrappers.
- [ ] Add a tested `prepared_overlap_inverse()` using the existing
  `X = U^-1` cache and `S^-1 = X X^T`.
- [ ] Run `cargo test -p algebra` and the tb LAPACK/solver tests.

### Task 4: Wire the virtual-complement SCF state machine

**Files:**

- Modify: `crates/tb/src/scf/driver.rs`
- Modify: `crates/tb/src/wavefunction/type.rs` only if a focused density setter
  is needed
- Test: `crates/tb/src/scf/driver.rs`

- [ ] Add failing algebraic tests for
  `P = 2(S^-1 - C_v C_v^T)`, electron count, generalized idempotency, and
  Fock commutator.
- [ ] Add failing eligibility tests for temperature, spin, fractional
  occupation, rank, eigensolver, diagnostics, and orbital-controller states.
- [ ] Add a test hook that shadows intermediate complement density against a
  full canonical solve on water and a replicated molecular fixture.
- [ ] Prepare `S^-1` once from the existing overlap solver.
- [ ] Keep cycle 1 canonical; use the virtual suffix on eligible intermediate
  cycles and write the reconstructed density directly.
- [ ] Preserve the overwritten Fock for a mandatory canonical closure when the
  ordinary convergence latch first accepts a complement cycle.
- [ ] Rebuild occupations, density, Mulliken channels, energy, and convergence
  from the full closure. Use a distinct dense-Fock generation and clear stale
  transient cache state before reevaluation.
- [ ] Return an explicit error on an eligible suffix failure; do not silently
  rerun the full eigensolver.
- [ ] Run SCF driver tests and `cargo test -p tb --lib`.
- [ ] Build `release-lto`; measure isolated and combined molecular timing.

### Task 5: Full numerical and performance acceptance

**Files:**

- Create:
  `.oracle/measurements/gxtb-exact-work-reduction-2026-08-06/benchmark.mjs`
- Create:
  `.oracle/measurements/gxtb-exact-work-reduction-2026-08-06/results.json`
- Create:
  `.oracle/measurements/gxtb-exact-work-reduction-2026-08-06/README.md`

- [ ] Run `cargo fmt --check`, `git diff --check`,
  `cargo test -p algebra`, and `cargo test -p tb --lib`.
- [ ] Build with `cargo build --locked --offline --profile release-lto -p
  tb-cli --bin tb`.
- [ ] Confirm the profile is `-O3`, fat LTO, one codegen unit, panic abort.
- [ ] Run one warm-up and at least ten alternating measured repetitions at
  four threads against the exact released ARM64 g-xTB binary.
- [ ] Report median wall time, maximum RSS, SCF iterations, and binary hashes
  for eugenol and caffeine.
- [ ] Check energy and full-gradient relative error at or below `1e-3`.
- [ ] Run RhO2 PBC before/after energy, force, and stress/virial regression;
  report the known released-binary comparator caveat separately.
- [ ] Re-read the complete diff for equation-source, no-fallback, no-parameter,
  no-external-LAPACK, and exact-support compliance.

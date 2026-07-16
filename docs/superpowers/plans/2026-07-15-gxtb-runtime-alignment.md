# g-xTB Runtime and Replay Alignment Implementation Plan

> **For agentic workers:** REQUIRED: Use `superpowers:executing-plans` and
> `superpowers:test-driven-development`. The root agent implements directly
> under `AGENTS.md`; do not delegate implementation, debugging, experiments, or
> problem solving. Do not commit the existing dirty worktree unless the user
> explicitly requests it.

**Goal:** Align the Rust g-xTB operation topology with checked-in Fortran and
the released x86 binary, beginning with the proven H0 transform-gradient
complexity mismatch, then remove inactive exchange work and close performance
and parity on a small generic heavy-element panel.

**Architecture:** Use a strict evidence funnel: one profile-selected boundary,
one GDB call/descriptor capture, one targeted Ghidra/source comparison, one
isolated RED test, one minimal correction, and one small sentinel panel. Keep
normal runtime and fixed-state replay as separate measurement lanes. Run the
full suite once at closure, not after every discovery experiment.

**Evidence sources:**

- released x86 binary SHA-256
  `1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26`;
- `ref/tblite/src/tblite/integral/diat_trafo.f90`;
- existing released decompile and captures under
  `var/gxtb_recovery/o12_periodic/ghidra_diat_trafo/`;
- existing GDB `d`/`spdf` H0 captures under
  `var/gxtb_recovery/o12_periodic/`;
- design record
  `docs/superpowers/specs/2026-07-15-gxtb-runtime-alignment-design.md`.

**Non-goals:** No formula recovery from residuals, fitted correction, element
selector, Ce-specific path, fallback route, external LAPACK/BLAS, TRAH work, or
whole-binary decompilation.

**Execution note (2026-07-15):** The user's ordered seven-item track controls
execution where it differs from the original task numbering below. The user
also clarified the performance criterion: a cycle-count difference is valid
when both programs converge reproducibly to the same value, and fewer cycles
is better. Cycle count is therefore reported as an efficiency metric rather
than a reason to discard a same-basin wall-time comparison.

---

### Task 1: Remove exhaustive discovery replays from the default feedback loop

**Files:**

- Modify: `crates/tb/tests/gxtb_pbc.rs`
- Modify: `crates/tb/tests/gxtb_repo_policy.rs`
- Modify: `docs/gxtb-implementation-tracker.md`

- [x] Add a RED policy test that names the three multi-pass decomposition tests
  and requires each to carry an explicit discovery-only `#[ignore = ...]`
  reason. The same policy test must require the one-pass triclinic, NaCoO2,
  selected `f`-pair, UO2Cl2, and live five-cell gates to remain non-ignored.
- [x] Run
  `cargo test -p tb --test gxtb_repo_policy discovery_replays_are_ignored_but_closure_capsules_are_live -- --exact --nocapture`
  and record the intended failure.
- [x] Mark only these tests ignored:
  `o12_6b_nacoo2_fused_h0_linear_components_localize_first_mismatch`,
  `o12_6d_ce2o3_fused_h0_linear_components_localize_first_mismatch`, and
  `o12_3c_10f_3b_ce2o3_density_h0_components_localize_first_mismatch`.
- [x] Run the policy test again and run each ignored test explicitly under
  `cargo test --release -p tb --test gxtb_pbc <name> -- --exact --ignored --nocapture`.
- [x] Record optimized elapsed time for each. Do not use those multi-replay
  elapsed times as released/Rust performance ratios.

**Gate:** The default package suite cannot enter any multi-pass decomposition
replay, while every one-pass closure capsule remains live and all three
discovery tests still pass when explicitly requested in release mode.

### Task 2: Freeze the released `diat_trafo_grad` operation topology

**Files:**

- Create: `var/gxtb_recovery/o13_alignment/capture_diat_trafo_grad_topology.gdb`
- Create: `var/gxtb_recovery/o13_alignment/diat_trafo_grad_uo2cl2.raw.jsonl`
- Create: `scripts/curate_gxtb_alignment_capture.py`
- Create: `scripts/test_curate_gxtb_alignment_capture.py`
- Create: `crates/tb/tests/fixtures/gxtb/component_boundary/uo2cl2_diat_trafo_grad.json`
- Reuse input:
  `crates/tb/tests/fixtures/gxtb/uo2cl2_shell_class_panel/uo2cl2.xyz`
- Reuse, do not regenerate broadly:
  `var/gxtb_recovery/o12_periodic/ghidra_diat_trafo/`

- [x] Write curator tests first. They must reject the wrong binary hash, caller,
  rank, shape, non-finite data, missing entry/return hashes, missing GEMM call,
  or inconsistent `alpha`/`beta` accumulation sequence.
- [x] Run
  `python3 -m unittest scripts.test_curate_gxtb_alignment_capture` and record the
  intended missing-capture failure.
- [x] In the native x86 ptrace container, stop at the first UO2Cl2 H0
  `tblite_integral_diat_trafo_mp_diat_trafo_grad_` invocation with complete
  square 16x16 caller work arrays and the active 16x4 `spdf` window. Until its
  return, record every
  `tblite_blas_level3_mp_wrap_dgemm_` call: caller PC, operand/result shapes,
  transpose flags, `alpha`, `beta`, and input/output SHA-256. Capture the full
  overlap and three derivative matrices at function entry and return.
- [x] Do not time the GDB run. Breakpoints are for topology and values only.
- [x] Bind the capture to binary, GDB script, UO2Cl2 input, XTBPATH, OMP thread,
  symbol variant, and caller hashes.
- [x] Curate one compact fixture and verify its call-site sequence against the
  existing Ghidra `.V` export and the four stages in checked-in
  `diat_trafo.f90`.
- [x] Run the curator tests green. If released topology differs from the
  checked-in source, preserve two separately named fixtures; do not relabel
  binary-only behavior as source theory.

**Gate:** One released UO2Cl2 `spdf` call has complete entry, GEMM-stage, and
return evidence. This is the sole new high-`l` capture for the transform task.

### Task 3: Write the RED Rust topology and full-boundary tests

**Files:**

- Modify: `crates/tb/src/ceh/diat_trafo.rs`
- Modify: `crates/tb/tests/gxtb_repo_policy.rs`

- [x] Add
  `test_spdf_diat_trafo_gradient_matches_released_uo2cl2_full_boundary`, which
  replays every overlap and derivative entry from the Task 2 fixture and
  reports maximum absolute error by `s/p/d/f` block.
- [x] Add
  `test_diat_trafo_gradient_gemm_stage_sequence_matches_released_topology`.
  It must observe the ordered Rust matrix-product stages, shapes, transpose
  flags, and `alpha`/`beta` values without enabling a production trace in normal
  builds.
- [x] Add a policy assertion that the checked-in-source gradient entry calls a
  staged matrix-product implementation and that g-xTB still calls the
  separately named source/released transform entry rather than CEH
  compatibility behavior.
- [x] Run
  `cargo test -p tb test_diat_trafo_gradient_gemm_stage_sequence_matches_released_topology -- --nocapture`
  and record the intended failure: the Rust implementation has no staged GEMM
  topology and performs the four-index contraction.
- [x] Run the full-boundary test before implementation and record its per-block
  numerical baseline. A numerically close final matrix does not make the
  topology test vacuous.

**Gate:** The failing assertion identifies operation topology, not elapsed time
or a terminal chemistry residual.

### Task 4: Translate the exact staged-GEMM gradient algorithm

**Files:**

- Modify: `crates/tb/src/ceh/diat_trafo.rs`
- Reuse: `crates/tb/src/blas/level3.rs`
- Reuse: `crates/algebra/src/blas_backend.rs`

- [x] Replace the `(a,b,k,l)` contractions in
  `diat_trafo_grad_tblite_source` with the exact checked-in Fortran stage order:
  `interm_oso`, `interm_doso`, `interm_osdo`, `interm_odso`, independent
  scaling, then ordered back-transforms.
- [x] Use existing pure-Rust `gemm2` calls with the same transpose and
  `alpha`/`beta` values as the released/source trace. Do not introduce external
  BLAS/LAPACK, a feature flag, or an alternate runtime selector.
- [x] Preserve `d_harmtr`, `scale_diatomic_frame`, `harmtr_ceh_compatibility`,
  `harmtr`, and `harmtr_released_gxtb_accumulation` as separately named
  evidence boundaries.
- [x] Keep the `maxl=0` scalar branch source-exact and allocation-free.
- [x] Make the Task 3 topology test green, then the full UO2Cl2 boundary test
  green. The full overlap/gradient maximum absolute error must be no worse than
  the pre-change baseline and must remain within the fixture's frozen
  source/binary tolerance.
- [x] Run existing transform tests:
  `cargo test -p tb ceh::diat_trafo::tests -- --nocapture`.
- [x] Run one-pass H0 gates:
  `cargo test -p tb --test gxtb_pbc o12_3c_10f_3b_x86_f_shell_multipole_weighted_pairs_match_rust -- --exact --nocapture`
  and
  `cargo test -p tb --test gxtb_pbc o12_3c_10f_5_uo2cl2_actinide_fixed_state_h0_derivative_matches_x86 -- --exact --nocapture`.

**Gate:** Rust and the released/source routine have the same staged operation
topology; the quartic contraction is gone; all selected matrix and derivative
boundaries remain green.

### Task 5: Measure the transform correction generically

**Files:**

- Create: `scripts/gxtb_alignment_cases.json`
- Create: `scripts/profile_gxtb_alignment.py`
- Create: `scripts/test_profile_gxtb_alignment.py`
- Create/update: `reports/gxtb_runtime_alignment.md`
- Modify only if a narrow timing field is absent:
  `crates/tb/src/xtb/h0.rs`

- [ ] Write parser/manifest tests before the harness. Reject comparisons across
  architectures, CPU identities, thread counts, executable hashes, requested
  work, fixed-state hashes, or mismatched SCF cycles/basins.
- [ ] Define only two transform measurements: a deterministic 9x9 `d` kernel
  replay and the frozen 16x16 UO2Cl2 `spdf` kernel replay. Use warmups plus at
  least nine measured repetitions and emit median/MAD.
- [ ] Add environment-gated observational counts/timing only if the existing H0
  timing cannot report transform call count, dimension, and elapsed time. It
  must be absent by default and value-neutral when enabled.
- [ ] Measure the before/after release builds with identical toolchain, target,
  profile, host, and environment, while recording both executable hashes.
  Acceptance is: staged call topology is exact, the selected transform median
  improves by more than `max(3 * combined_MAD, 5%)`, and the 9x9 sentinel does
  not regress by more than the same noise rule.
- [x] Run the generic heavy gates:
  `cargo test -p tb --test gxtb_qvszp o12_3c_10f_4_all_29_f_elements_have_generic_coefficient_and_integral_response -- --exact --nocapture`
  and
  `cargo test -p tb --test gxtb_qvszp o12_3c_10f_4_uo2cl2_actinide_f_coefficient_callbacks_match_released_x86 -- --exact --nocapture`.
- [x] Apply the explicit Ce2O3 condition. The generic all-29 and independent
  UO2Cl2 gates stayed green, so Ce2O3 was not selected for this lane.

**Gate:** Improvement is tied to the source-backed transform phase and generic
`d`/`f` coverage, not to a single Ce wall time.

### Task 6: Pin a same-host x86 normal-runtime baseline

**Files:**

- Create: `scripts/gxtb_alignment/Dockerfile.x86`
- Create: `scripts/gxtb_alignment/build_x86_release.sh`
- Modify: `scripts/gxtb_alignment_cases.json`
- Modify: `scripts/profile_gxtb_alignment.py`
- Modify: `scripts/test_profile_gxtb_alignment.py`
- Modify: `reports/gxtb_runtime_alignment.md`

- [x] Test provenance validation first: mutable image tags, missing image
  digest, missing Rust/Cargo versions, missing Cargo.lock SHA, or a non-x86 ELF
  must make the harness fail.
- [x] Pin an x86 builder image by digest and record the exact Rust toolchain
  rather than relying on the repository's mutable `nightly` channel.
- [x] Build `tb` in release mode inside the native-x86 Colima VM. Record builder
  digest, `rustc -Vv`, `cargo -V`, target triple, Cargo.lock SHA, binary SHA,
  CPU, and release profile.
- [x] Define the small normal panel: water, TiO2, and MnO2. Add UO2Cl2 only as a
  fixed-state derivative/kernel lane; do not require a full UO2Cl2 performance
  run.
- [x] Run released and Rust programs with identical OMP thread count and
  requested work. Require reproducible convergence to the same energy basin;
  record differing cycle counts separately and treat fewer cycles as better.
- [x] Record warmups, repetitions, median/MAD, peak RSS, cycle count, executable
  hashes, and machine-readable provenance. Do not compare ARM native to x86 VM
  or QEMU to native as acceptance evidence.

**Gate:** The report contains a reproducible same-host baseline. A ratio is
valid only for reproducible same-value convergence; cycles remain a separate
efficiency metric.

### Task 7: Prove and remove inactive exchange work

**Files:**

- Create: `var/gxtb_recovery/o13_alignment/capture_exchange_call_topology.gdb`
- Create: `crates/tb/tests/fixtures/gxtb/component_boundary/released_exchange_call_topology.json`
- Modify: `scripts/curate_gxtb_alignment_capture.py`
- Modify: `scripts/test_curate_gxtb_alignment_capture.py`
- Modify: `crates/tb/src/xtb/gxtb_exchange/dense_fock.rs`
- Modify: `crates/tb/src/xtb/gxtb_exchange/tests.rs`
- Modify: `crates/tb/src/scf/runtime.rs`
- Modify: `crates/tb/src/scf/driver.rs`

- [x] Capture released water and TiO2 counts/order for `next_scf`,
  `get_potential_w_overlap`, `get_energy_w_overlap`, and every `get_kfock`
  variant. Record caller and descriptor shapes; do not time under GDB.
- [x] Use the existing environment-gated exchange trace to distinguish source
  and energy calls and confirm that the default owner is released KFOCK.
- [x] Write the RED test
  `binary_defaults_execute_only_released_exchange_owner`. Under
  `binary_parity_defaults`, require zero MFX builds, zero OFX builds, and the
  expected KFOCK add/energy count. The current source and energy paths should
  fail this test because they compute the paper owners and multiply by zero.
- [x] Add companion tests proving `mfx_ofx_only()` still computes the paper
  matrices/energies and remains numerically unchanged.
- [x] Short-circuit each inactive owner before its AO matrix or energy is built.
  Preserve typed zero outputs where downstream shape contracts require them;
  do not delete the separately named paper implementations.
- [x] Re-run exchange unit/integration tests, fixed-density reconstruction,
  water,
  TiO2, and MnO2. Every Fock/energy/property value and cycle count must remain
  within its existing frozen gate.
- [x] Re-run the same-host profile and retain only same-value comparisons. The
  remaining open-shell per-cycle difference selected one named KFOCK call-count
  ticket; no broad performance sweep was opened.

**Gate:** Released-default runtime performs only its proven KFOCK owner, while
paper MFX/OFX remain explicit, tested diagnostics and all numerical gates are
unchanged.

### Task 8: Select any remaining divergence by call topology, not case sweep

**Files (observational first):**

- Modify: `crates/tb/src/scf/runtime.rs`
- Modify: `crates/tb/src/scf/driver.rs`
- Modify: `scripts/profile_gxtb_alignment.py`
- Modify: `reports/gxtb_runtime_alignment.md`
- Create only for the selected owner:
  `var/gxtb_recovery/o13_alignment/capture_<owner>.gdb`

- [x] Re-profile water, TiO2, and MnO2 after Tasks 4 and 7.
- [x] Compare released/Rust call order and counts at the selected exchange
  boundary in the checked-in Fortran SCF
  sequence: mixer, potential owners, AO lowering, density solve, Mulliken
  refresh, mixer difference, electronic energy/reduction, component energies.
- [x] Select the first mismatch by count/dimension/complexity: MnO2 Rust executes
  62 KFOCK source+energy calls for 31 cycles, while released executes 38 for 37
  cycles (`cycles + 1`). The selected owner is energy-to-following-potential
  KFOCK cache reuse.
- [ ] If the first mismatch is pre-SCF, count H0/integral/preparation calls and
  descriptor dimensions. If it is SCF, select the first mismatching owner in
  the sequence above. If counts and dimensions match, profile the selected
  inner kernel for complexity or allocation differences.
- [ ] Export/decompile only that named function with the existing Ghidra
  scripts. Write one isolated RED boundary test before any production edit.
- [ ] If no call-count, dimension, complexity, or boundary discrepancy exists,
  make no code change and record the candidate as rejected.
- [ ] Apply the same evidence and sentinel gates as Tasks 4 or 7. Never add a
  residual-derived correction or broaden to a chemistry matrix.

**Gate:** Complete for selection: the evidence-backed owner ticket is released
KFOCK cache identity/reuse. Its implementation remains a separate RED-test
task and cannot become an open-ended decompilation sweep.

### Task 9: Run the one-pass closure matrix and update recovery status

**Files:**

- Modify: `docs/gxtb-implementation-tracker.md`
- Modify: `docs/superpowers/plans/2026-07-13-full-gxtb-theory-recovery.md`
- Finalize: `reports/gxtb_runtime_alignment.md`

- [ ] Run the transform, exchange, policy, one-center, component-boundary,
  all-29, UO2Cl2, O10/O11, five-cell, heavy/open-shell, and O13 property gates
  from fresh processes.
- [ ] Run the g-xTB package closure suite with the two explicitly out-of-scope
  TRAH tests skipped by full name:
  `cargo test -p tb -- --skip scf::driver::tests::gxtb_water_trah_builds_ao_basis_sigma_response --skip scf::driver::tests::gxtb_fe3o4_pbc_autotrah_orbital_update_smoke`.
- [ ] Confirm the three multi-pass decomposition tests are reported ignored,
  not executed, and all one-pass closure gates execute.
- [ ] Run `cargo test -p tb`.
- [ ] Run
  `cargo test -p tb --test gxtb_properties o13_public_properties_match_frozen_oracles -- --exact --nocapture`.
- [ ] Run
  `cargo test -p tb --test gxtb_pbc o12_five_cell_energy_force_stress_matches_release -- --exact --nocapture`.
- [ ] Run `cargo fmt --all -- --check` and `git diff --check`.
- [ ] Run policy scans for recovery mode/scale/weight/source/kernel selectors,
  residual correction tables, element/fixture dispatch, and fallback routes.
- [ ] Update the tracker with exact commands, executed test counts, numerical
  maxima, same-host median/MAD, executable hashes, and any rejected candidates.
- [ ] Mark O13.3/O13.4 complete only when every required command visibly runs
  and exits zero. Do not claim `FULL-PARITY` from focused tests alone.

**Gate:** One clean, one-pass closure run is green; performance evidence is
same-host and phase-matched; no formula, selector, fallback, or Ce-specific path
was introduced.

# Source-Derived XsTDA/g-xTB RSH Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a separately named, runnable g-xTB/XsTDA excitation route that translates the checked-in `std2 -wB97MV` TDA theory and reports its frozen accuracy and response cost without fitting or fallback.

**Architecture:** Keep the accepted g-xTB wavefunction boundary in `gxtb.rs`, extract the already implemented source-Cartesian/Lowdin boundary into a shared module, and place the new exact density-density ERIs and XsTDA response in focused modules. Preserve std2's `f32` response boundary, use a reusable pure-Rust single-precision symmetric solve, and reuse only the established dipole/state-reporting algebra. Project policy requires the root agent to execute every implementation and debugging step directly; subagents may review only after milestones.

**Tech Stack:** Rust 2021, `ndarray`, existing `nalgebra`, pure-Rust algebra crate, checked-in `ref/stda` Fortran/libcint source, `cargo test`, ignored release experiments.

---

## File map

- Create `crates/stda/src/cartesian.rs`: one owner for source-ordered Cartesian shells, overlap, spherical-to-Cartesian coefficients, `S_cart^(1/2)`, and `clow`.
- Create `crates/stda/src/xstda_integrals.rs`: pure-Rust full/erf density-density `(mu mu|nu nu)` integral translation and frozen libcint fixtures.
- Create `crates/stda/src/xstda_gxtb.rs`: source constants, std2 active-space/CSF selection, `Xstda_mat_RSH2` assembly, timings, and public spectrum orchestration.
- Create `crates/stda/tests/fixtures/gxtb/xstda_libcint.json`: values generated from the checked-in std2/libcint boundary for s/p/d/f and full/LR operators.
- Create `crates/stda/tests/fixtures/gxtb/xstda_std2_boundary.json`: frozen small matrix/eigenpair boundary from checked-in std2.
- Modify `crates/stda/src/tda.rs`: consume `cartesian.rs` and expose a theory-neutral state-reporting helper without changing legacy behavior.
- Modify `crates/stda/src/gxtb.rs`: import one accepted g-xTB state for either legacy STDA or XsTDA method identity.
- Modify `crates/stda/src/lib.rs`: validate and expose `compute_gxtb_xstda_spectrum` with no fallback.
- Modify `crates/tb/src/properties.rs`: add `ExcitationMethod::XsTdaGxtb`.
- Modify `crates/algebra/src/lapack.rs`: add a focused `f32` symmetric value-range eigensolver API.
- Modify `crates/stda/tests/stda_excitations.rs`: public-route regression and preservation tests.
- Create `crates/stda/examples/xstda_gxtb_probe.rs`: frozen C01/C03/H01 accuracy and timing comparison.
- Modify `docs/gxtb-tda-theory-audit-2026-07-19.md`: append the source-derived XsTDA result, limitations, and runtime verdict.

### Task 1: Pin method identity, source constants, and strict request boundary

**Files:**
- Modify: `crates/tb/src/properties.rs`
- Modify: `crates/stda/src/lib.rs`
- Create: `crates/stda/src/xstda_gxtb.rs`

- [ ] **Step 1: Write failing identity and constant tests**

Add tests that require `ExcitationMethod::XsTdaGxtb` to differ from `StdaGxtb` and `GxtbTda`, and pin these separately named values:

```rust
assert_eq!(STD2_WB97MV.alpha_sr, 0.15_f32);
assert_eq!(STD2_WB97MV.omega, 0.30);
assert_eq!(STD2_WB97MV.beta_lr, 0.85_f32);
assert!(STD2_WB97MV.rsh_sub);
assert!(!STD2_WB97MV.k_shift);
assert_eq!(
    tb::xtb::gxtb_exchange::GxtbMfxKernelParameters::gxtb_2025_defaults()
        .range_separation,
    0.20,
);
```

Add validation tests for zero states, wrong method, non-g-xTB calculator, PBC, fractional charge, open shell, fractional occupations, solvation/interactions, and unconverged SCF.

- [ ] **Step 2: Run the focused tests and observe the intended compile/test failure**

Run: `cargo test -p tb properties::tests --lib && cargo test -p stda xstda --lib`

Expected: FAIL because `XsTdaGxtb` and the new module/function do not exist.

- [ ] **Step 3: Add the enum, exact constants, and shared strict validator**

Factor the existing native g-xTB TDA molecular validator into a method/label-parameterized private function so `GxtbTda` and `XsTdaGxtb` share boundary checks without sharing response theory. Add a temporary test-visible XsTDA entry that validates and returns a clearly named unsupported error until the response is wired. Do not call `compute_gxtb_spectrum`.

- [ ] **Step 4: Run focused tests**

Run: `cargo test -p tb properties::tests --lib && cargo test -p stda xstda --lib`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/tb/src/properties.rs crates/stda/src/lib.rs crates/stda/src/xstda_gxtb.rs
git commit -m "feat(stda): define source XsTDA g-xTB route"
```

### Task 2: Extract and pin the exact std2 Cartesian/Lowdin coefficient boundary

**Files:**
- Create: `crates/stda/src/cartesian.rs`
- Modify: `crates/stda/src/lib.rs`
- Modify: `crates/stda/src/tda.rs`
- Test: `crates/stda/src/cartesian.rs`

- [ ] **Step 1: Add failing tests for source order and `clow`**

Move or reproduce as tests the existing p/d/f component-order assertions, then add a non-identity overlap fixture proving the returned coefficients equal `S_cart^(1/2) C_cart`, not raw `C_cart`. Include an f-shell transform case and a norm check matching `std2`'s `1e-2` boundary.

- [ ] **Step 2: Run the tests and verify the new API is missing**

Run: `cargo test -p stda cartesian --lib`

Expected: FAIL because `source_cartesian_context` and `source_lowdin_coefficients` do not exist.

- [ ] **Step 3: Extract one shared implementation**

Move `CartesianAoBasis`, source p permutation, Cartesian overlap construction, spherical-to-Cartesian conversion, `lowdin_factor`, and `lowdin_coefficients` from `tda.rs` into `cartesian.rs`. Preserve every current legacy call and test result. Expose one context that holds the source-ordered Cartesian basis and overlap square root so XsTDA computes `clow` once.

- [ ] **Step 4: Prove the extraction is behavior-neutral**

Run: `cargo test -p stda cartesian --lib && cargo test -p stda --lib`

Expected: all tests PASS, including all pre-existing legacy STDA tests.

- [ ] **Step 5: Commit**

```bash
git add crates/stda/src/cartesian.rs crates/stda/src/lib.rs crates/stda/src/tda.rs
git commit -m "refactor(stda): share std2 Cartesian Lowdin boundary"
```

### Task 3: Translate the full and long-range density-density ERIs

**Files:**
- Create: `crates/stda/src/xstda_integrals.rs`
- Create: `crates/stda/tests/fixtures/gxtb/xstda_libcint.json`
- Modify: `crates/stda/src/lib.rs`

- [ ] **Step 1: Generate and inspect the source oracle**

Use the checked-in `/Users/boyu/code/ctb.rs/ref/stda/build_openblas/subprojects/libcint/libcint.dylib` with std2-compatible ATM/BAS/ENV arrays to evaluate `cint2e_cart` at `env[8]=0.0`, `0.30`, and `-0.30`. Freeze selected `(m,m,o,o)` values for contracted s/p/d/f shells, including std2's `orb_cart` permutation and normalization factors. Record the dylib path/build identity and generation command next to the fixture; do not make libcint a runtime dependency.

- [ ] **Step 2: Write failing analytic and fixture tests**

Require full-range `(ss|ss)` to match

```text
2*pi^(5/2)/(p*q*sqrt(p+q)) * F0(p*q/(p+q) * |P-Q|^2)
```

before contraction, require the erf operator's omega limits, permutation symmetry, positive density self-interactions, source `f32` casts, and frozen s/p/d/f values. If the SR test helper is retained, test it separately and never use it in the production response.

- [ ] **Step 3: Run the integral tests and verify failure**

Run: `cargo test -p stda xstda_integrals --lib`

Expected: FAIL because the recurrence/operator implementation is absent.

- [ ] **Step 4: Implement the source integral translation**

Implement same-center Gaussian-pair Hermite coefficients, Boys functions through the required angular order, full Coulomb auxiliary recurrence, and libcint-compatible erf range separation. Contract all primitives without a nonzero screening cutoff. Build symmetric `f32` `U_full` and `U_LR` matrices in std2 Cartesian order; compute the upper triangle and mirror it. Keep the optional negative-omega/SR path separately named and test-only unless another source route later needs it.

- [ ] **Step 5: Run integral tests**

Run: `cargo test -p stda xstda_integrals --lib`

Expected: PASS for analytic and every frozen libcint s/p/d/f value.

- [ ] **Step 6: Commit**

```bash
git add crates/stda/src/xstda_integrals.rs crates/stda/src/lib.rs crates/stda/tests/fixtures/gxtb/xstda_libcint.json
git commit -m "feat(stda): translate std2 XsTDA density integrals"
```

### Task 4: Translate std2's complete 7 eV configuration selection

**Files:**
- Modify: `crates/stda/src/xstda_gxtb.rs`
- Modify: `crates/stda/src/tda.rs` only for theory-neutral shared helpers

- [ ] **Step 1: Add failing selection-oracle tests**

Pin:

```rust
let deps = 2.0 * (1.0 + 0.8 * 0.51) * 7.0 / 27.211_385_050;
```

and exact `othr/vthr` membership, occupied/virtual thresholds `1.990/0.010`, primary `diagonal <= 7 eV`, secondary/PT membership, `thrp=1e-4`, singlet K factor `2`, f32 dot order, f64 diagonal/PT accumulation, and absent K-shift. Pin the literal source equations `q_A(pq)=sum_mu_on_A clow_mu,p*clow_mu,q`, `D_ia=gap-q_ii^T gamma_J q_aa+2 q_ia^T gamma_K q_ia`, and `V_ia,jb=2 q_ia^T gamma_K q_jb-q_ij^T gamma_J q_ab`. Call selection with public request caps of 1 and 20 and require identical configuration lists; root independence is tested only after Tasks 5 and 6 provide matrix assembly and solve.

- [ ] **Step 2: Run and verify failure**

Run: `cargo test -p stda xstda_gxtb::tests::selection --lib`

Expected: FAIL because source selection is not implemented.

- [ ] **Step 3: Implement the selection as a separate source-owned path**

Build atom-condensed Lowdin charges from the shared `clow`, construct source gamma matrices with `ax=0.51`, `alpha=4.51`, `beta=8.0`, form charge/kernel contractions and couplings in `f32`, promote each coupling into the source `f64` diagonal/denominator/lowering/PT-sum path, sort primary CSFs by diagonal, apply `sum_j V_kj^2/(D_k-D_j+1e-10)>1e-4`, apply source primary PT2 lowering, and retain original MO indices for reporting. Selection owns only atom-condensed `gamma_J/gamma_K`; final assembly separately owns AO-space `U_full/U_LR`, with `clow` as their only shared numerical input. Do not call legacy `selected_closed_transitions`, `keep_lowest_transitions`, or `k_shift_to_diagonal`.

- [ ] **Step 4: Run selection and legacy tests**

Run: `cargo test -p stda xstda_gxtb::tests::selection --lib && cargo test -p stda --lib`

Expected: PASS with no legacy snapshot changes.

- [ ] **Step 5: Commit**

```bash
git add crates/stda/src/xstda_gxtb.rs crates/stda/src/tda.rs
git commit -m "feat(stda): translate std2 XsTDA CSF selection"
```

### Task 5: Translate `Xstda_mat_RSH2` with f32 operation order

**Files:**
- Modify: `crates/stda/src/xstda_gxtb.rs`
- Create: `crates/stda/tests/fixtures/gxtb/xstda_std2_boundary.json`

- [ ] **Step 1: Generate a non-vacuous std2 matrix/eigenpair oracle**

Use the frozen checked-in `/Users/boyu/code/ctb.rs/ref/stda/tests/water_sto3g.molden` input and `/Users/boyu/code/ctb.rs/ref/stda/build_openblas/std2`. Add temporary source-level instrumentation to a disposable build of the checked-in `ref/stda` source at the boundaries immediately after `Xstda_mat_RSH2` fills `hci` and after `SSYEVR` returns. Run the exact equivalent of:

```bash
std2 -f water_sto3g.molden -wB97MV
```

Capture active MO order, `iconf`, every column-major `REAL*4 hci` value, selected `REAL*4` eigenvalues/eigenvectors, executable SHA-256, `ref/stda` commit, compiler/build configuration, instrumentation diff, working directory, and command. Store those provenance fields with the fixture. The fixture must be generated before any Rust matrix implementation and must never be regenerated from Rust output.

- [ ] **Step 2: Add failing equation tests**

On a hand-sized `clow`, compare cached/factorized assembly against literal nested `f32` loops for

```text
A_ia,jb = delta * f32(epsilon_a-epsilon_i)
          + 2.0f32 * q_ia^T U_full q_jb
          - q_ij^T (0.15f32 U_full + 0.85f32 U_LR) q_ab.
```

Add a negative test showing `0.15 U_SR + 0.85 U_LR` gives a different matrix, plus reciprocity, MO-sign covariance, descriptor/SGEMV/SDOT rounding, and frozen std2 small-matrix assertions.

- [ ] **Step 3: Run and verify failure**

Run: `cargo test -p stda xstda_gxtb::tests::matrix --lib`

Expected: FAIL because matrix assembly is absent.

- [ ] **Step 4: Implement exact cached assembly**

Create each needed `q_ia`, packed `q_ij`, and packed `q_ab` row once from `clow` with an immediate `f32` cast. Reproduce source SGEMV orientation and scalar accumulation in `f32`; assemble only one triangle and copy the source-identical value to its reciprocal element. Use `U_full` for the direct term and exactly `.15 * U_full + .85 * U_LR` for exchange. Do not add K-shift, diagonal symmetrization, damping, or fitted terms.

- [ ] **Step 5: Run matrix tests**

Run: `cargo test -p stda xstda_gxtb::tests::matrix --lib`

Expected: PASS including the deliberately distinguishing RSH-vs-RSH2 test.

- [ ] **Step 6: Commit**

```bash
git add crates/stda/src/xstda_gxtb.rs crates/stda/tests/fixtures/gxtb/xstda_std2_boundary.json
git commit -m "feat(stda): translate std2 Xstda_mat_RSH2"
```

### Task 6: Add the source-precision value-range eigensolve and reporting bridge

**Files:**
- Modify: `crates/algebra/src/lapack.rs`
- Modify: `crates/stda/src/tda.rs`
- Modify: `crates/stda/src/xstda_gxtb.rs`

- [ ] **Step 1: Add failing f32 eigensolver and reporting tests**

Test a known symmetric `f32` matrix with eigenvalues below zero, inside `(0, 7 eV]`, and above the upper bound. Require ascending roots, orthonormal `f32` eigenvectors, small residuals, `ABSTOL=1e-6`, and the frozen std2 eigenpair tolerance. Add a reporting test that solves one fixed selected space with public request caps of 1 and 20, proving the first root is identical and `nstates` only truncates returned roots after the solve.

- [ ] **Step 2: Run and verify failure**

Run: `cargo test -p algebra symmetric_eigenpairs_upper_f32 --lib && cargo test -p stda xstda_gxtb::tests::solve --lib`

Expected: FAIL because the f32 value-range API is missing.

- [ ] **Step 3: Implement the pure-Rust f32 solve**

Add a focused algebra API using the existing pure-Rust `nalgebra` dependency's single-precision symmetric eigensolver, consuming only the upper triangle, using `1e-6` as the convergence/absolute-tolerance boundary, sorting ascending, and filtering `(vl, vu]`. Keep all matrix/eigenvector arithmetic in `f32`. In `tda.rs`, remove `#[cfg(test)]` from or replace `closed_spectrum_from_external_tda` with a theory-neutral reporting helper that accepts already solved roots/vectors; do not make it re-solve in `f64`.

- [ ] **Step 4: Run solver and reporting tests**

Run: `cargo test -p algebra symmetric_eigenpairs_upper_f32 --lib && cargo test -p stda xstda_gxtb::tests::solve --lib`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/algebra/src/lapack.rs crates/stda/src/tda.rs crates/stda/src/xstda_gxtb.rs
git commit -m "feat(algebra): add f32 symmetric value-range solve"
```

### Task 7: Wire the public route and prove ground-state preservation

**Files:**
- Modify: `crates/stda/src/gxtb.rs`
- Modify: `crates/stda/src/lib.rs`
- Modify: `crates/stda/src/xstda_gxtb.rs`
- Modify: `crates/stda/tests/stda_excitations.rs`

- [ ] **Step 1: Add failing end-to-end and preservation tests**

Run a converged finite restricted g-xTB water case, deep-copy coefficient, energy, occupation, and density arrays, invoke `compute_gxtb_xstda_spectrum`, and compare every accepted-wavefunction value bitwise afterward. Instrument or structure the adapter so the test proves one Cartesian overlap/dipole construction is passed through, not reconstructed in the XsTDA module. Require result method `XsTdaGxtb`, finite positive states, and no legacy/native route invocation.

- [ ] **Step 2: Run and verify failure**

Run: `cargo test -p stda xstda_gxtb --lib`

Run: `cargo test -p stda --features slow-tests --test stda_excitations xstda_gxtb`

Expected: FAIL because the public function still returns unsupported.

- [ ] **Step 3: Wire validation, import, response, solve, and reporting**

Allow `ground_state_from_gxtb` to receive the caller-owned method identity while retaining exact calculator/basis checks. Build the Cartesian context once, select configurations, build full/LR kernels, assemble/solve the f32 matrix, cap output roots, and reuse the adapter-produced electric dipole matrix for oscillator strengths. Keep `GxtbTda` unsupported and leave `compute_gxtb_spectrum` unchanged.

- [ ] **Step 4: Run focused and crate regression tests**

Run: `cargo test -p stda xstda_gxtb --lib && cargo test -p stda --lib`

Run: `cargo test -p stda --features slow-tests --test stda_excitations xstda_gxtb`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/stda/src/gxtb.rs crates/stda/src/lib.rs crates/stda/src/xstda_gxtb.rs crates/stda/tests/stda_excitations.rs
git commit -m "feat(stda): enable source XsTDA on g-xTB states"
```

### Task 8: Run the frozen accuracy and 2x runtime experiment

**Files:**
- Create: `crates/stda/examples/xstda_gxtb_probe.rs`
- Modify: `docs/gxtb-tda-theory-audit-2026-07-19.md`

- [ ] **Step 1: Add a failing ignored experiment assertion surface**

Build a probe over frozen `validation/stda_gxtb_color/structures/C01.xyz`, `C03.xyz`, and `H01.xyz`. For experiment, legacy `StdaGxtb`, and new `XsTdaGxtb`, print the first state with `f >= 0.01`, energy, wavelength, oscillator strength, per-case signed/absolute error, three-case MAE/bias, and failures. Time only response work after the same accepted g-xTB single point and split Cartesian/integral, selection, matrix, solve/report stages.

- [ ] **Step 2: Run the probe in release mode**

Run: `cargo run --release -p stda --example xstda_gxtb_probe`

Expected: all three cases complete or are explicitly reported as failures; no fitted values or fallbacks are activated.

- [ ] **Step 3: Repeat timings and compute the gate**

Run enough warm repetitions to report median response times and `XsTdaGxtb / StdaGxtb` ratios. Expected acceptance target: ratio `<= 2.0`; if it fails, retain the correct implementation and report the measured failure without theory changes.

- [ ] **Step 4: Record the exact results and limitations**

Append a dated XsTDA section to the audit with the corrected `RSH2` equation, all three numerical results, MAE/bias, timing breakdown, gate verdict, and supported scope. State separately that g-xTB ground-state `omega=.20` and std2 response `omega=.30` are intentionally different.

- [ ] **Step 5: Commit**

```bash
git add crates/stda/examples/xstda_gxtb_probe.rs docs/gxtb-tda-theory-audit-2026-07-19.md
git commit -m "test(stda): benchmark XsTDA g-xTB accuracy"
```

### Task 9: Full verification, review, merge, and worktree cleanup

**Files:**
- Review every changed file and the two fixture provenance notes.

- [ ] **Step 1: Read and follow `superpowers:verification-before-completion`**

Run all commands fresh; do not rely on earlier output.

- [ ] **Step 2: Run formatting and compile checks**

Run: `cargo fmt --all -- --check`

Run: `cargo check -p algebra -p tb -p stda --all-targets`

Expected: PASS.

- [ ] **Step 3: Run focused and regression tests**

Run: `cargo test -p algebra --lib`

Run: `cargo test -p tb properties::tests --lib`

Run: `cargo test -p stda --lib`

Run: `cargo test -p stda --features slow-tests --test stda_excitations`

Expected: PASS with no ignored experiment silently counted as validation.

- [ ] **Step 4: Re-run the release experiment and save exact output**

Run: `cargo run --release -p stda --example xstda_gxtb_probe`

Expected: output matches the committed audit within documented timing variability.

- [ ] **Step 5: Request review-only independent verification**

Ask one review agent to inspect source parity, formula/index order, test non-vacuity, preservation, and duplication. Root agent fixes every confirmed issue directly and reruns affected tests.

- [ ] **Step 6: Re-check repository policy point by point**

Verify no residual-derived production term, no fallback, no external LAPACK, no implementation delegation, no non-source integral screening, no UI changes, and no unrelated user edits. Verify `GxtbTda` remains unsupported and legacy `StdaGxtb` results remain unchanged.

- [ ] **Step 7: Merge and remove the worktree**

From `/Users/boyu/code/ctb.rs`, fast-forward or merge `feature/xstda-gxtb-rsh` only after all checks pass, then remove `/Users/boyu/code/ctb.rs/.worktrees/xstda-gxtb-rsh` with `git worktree remove` and delete the merged feature branch. Confirm `git worktree list` and main-repo status.

Require `git status --short` to be empty in both the feature worktree before merge and the main checkout after merge. The design and plan documents are committed before implementation, so no planning artifact may remain untracked and block cleanup.

- [ ] **Step 8: Report only evidence-backed results**

Report the exact equation translated, tests run, C01/C03/H01 energies and errors, aggregate MAE/bias, timing ratio, gate verdict, and limitations. If the method is accurate but slower than 2x, say so directly; if inaccurate, keep the theory-correct result and identify the remaining source/theory limitation without fitting.

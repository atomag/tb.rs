# g-xTB Response Kernel Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the legacy sTDA kernel on g-xTB orbitals with a separately named, source-derived finite-molecule g-xTB TDA kernel, validate its theory term by term, and keep end-to-end runtime below twice the current `StdaGxtb` route.

**Architecture:** The new route consumes the accepted normal g-xTB wavefunction but does not call TRAH or perturb the SCF. A `GxtbResponseKernel` owns occupied/virtual transition descriptors and applies the g-xTB particle-hole operator from checked-in paper/binary-backed interaction tables. The first production milestone is restricted closed-shell molecular TDA; legacy `StdaGxtb` remains available as an explicit comparison method. Dense equation-level matrices are test-only oracles, while production uses cached descriptor contractions and the existing pure-Rust symmetric eigensolver until matrix-free crossover data justifies a generic Davidson extraction.

**Tech Stack:** Rust, ndarray, existing pure-Rust algebra/LAPACK translations, checked-in g-xTB SI equations and recovered g-xTB tables, Cargo tests and release benchmarks.

---

## Source and scope contract

- SI Eqs. 83-143: TB1-TB4 charge energies and potentials.
- SI Eqs. 116-117: AES multipole energy and damping.
- SI Eqs. 145-153: range-separated Mulliken exchange.
- SI Eqs. 154-159: onsite exchange correction.
- Checked-in released KFOCK source/binary boundary remains separately named from paper MFX/OFX.
- Initial production scope: finite, restricted, integer-occupation, closed-shell molecules without calculator-owned interactions or solvation.
- Explicitly unsupported initially: periodic response, unrestricted response, fractional occupations, solvent/container response, and any response requiring TRAH.
- No residual-derived coefficient, shift, damping function, selector, or fallback.

## File structure

- Create `crates/stda/src/gxtb_kernel.rs`: response-space construction, source-derived transition descriptors, TDA assembly, and equation-level tests.
- Modify `crates/stda/src/gxtb.rs`: validated import of the accepted g-xTB response boundary and normal-basis overlap.
- Modify `crates/stda/src/lib.rs`: public `compute_gxtb_tda_spectrum` route and strict scope validation.
- Modify `crates/stda/src/tda.rs`: share state-to-spectrum/dipole conversion without sharing the legacy interaction kernel.
- Modify `crates/tb/src/properties.rs`: add separately named `GxtbTda` method.
- Modify `app/src/main.rs`: select `GxtbTda` for normal g-xTB excitation requests while retaining an explicit legacy comparison route where the CLI supports method selection.
- Modify `crates/stda/tests/stda_excitations.rs`: end-to-end correctness, method identity, and legacy separation.
- Add focused benchmark/report code only under `crates/stda/examples/` or `scripts/`; do not make chemistry residuals unit-test constants.

### Task 1: Public method identity and strict scope

- [ ] Write failing tests proving `GxtbTda` is distinct from `StdaGxtb` and rejects PBC, unrestricted, fractional-occupation, solvation, and interaction-bearing inputs.
- [ ] Run the focused tests and confirm failures are caused by the missing method and validation.
- [ ] Add `ExcitationMethod::GxtbTda` and the public entry point without changing legacy output.
- [ ] Run focused and existing property/STDA tests.
- [ ] Commit the red-green change.

### Task 2: Response-space and shell Mulliken descriptors

- [ ] Write failing tests for shell-resolved symmetrized MO-pair descriptors
  `q[p,q,s] = sum(mu in s) [C(mu,p)(S Cq)(mu) + C(mu,q)(S Cp)(mu)]`.
- [ ] Verify descriptor conservation, symmetry in `(p,q)`, occupied/virtual gauge covariance, and equivalence to an explicit AO loop.
- [ ] Implement the descriptor cache using the accepted g-xTB AO overlap and basis shell map.
- [ ] Run focused tests, then the STDA suite.
- [ ] Commit.

### Task 3: Source-exact MFX Eq. 153 exchange block

- [ ] Write a failing equation test comparing the four dense Eq. 153 AO terms projected into the MO particle-hole space against `-1/8 q_ij^T gamma_MFX q_ab` for independent synthetic symmetric overlap, coefficients, and shell-constant gamma.
- [ ] Confirm the test fails before the factorized implementation exists.
- [ ] Build the MFX shell gamma from the existing g-xTB table-backed kernel and implement the factorized occupied-pair/virtual-pair contraction.
- [ ] Pin all spin and closed-shell prefactors with an independent two-orbital explicit-density test.
- [ ] Run equation, g-xTB exchange, and STDA tests.
- [ ] Commit.

### Task 4: Direct TB/AES response block

- [ ] Write failing tests that differentiate the checked-in TB1-TB4 and AES energies in descriptor space on water and compare with a separately assembled analytic descriptor Hessian.
- [ ] Confirm TB1 linear pieces produce zero Hessian while charge-dependent first-order pieces remain active.
- [ ] Implement exact shell/atom charge Hessians for TB1-TB4 at the accepted charge state.
- [ ] Implement AES charge/dipole/quadrupole Hessian application from the existing five source matrices and response scales.
- [ ] Project descriptor Hessians into particle-hole space and add the closed-shell direct spin factor.
- [ ] Run component duality, AES, shell-TB, and STDA tests.
- [ ] Commit.

### Task 5: Onsite OFX and released exchange boundary

- [ ] Write failing tests comparing SI Eq. 155/159 explicit AO response elements with atom-local factorized contractions.
- [ ] Implement OFX using existing one-center Lambda tables and atom-local AO blocks.
- [ ] Inventory released KFOCK terms against the existing source-generator families. Add a test that fails if a released active source has no named response owner.
- [ ] Lower each binary-only active KFOCK source to the same MO-pair descriptor interface. Keep paper MFX/OFX and binary-only response fields separately named.
- [ ] Compare the analytic response Fock against central differences of the exact fixed-density released Fock on water, methane, SO2, and SF6.
- [ ] Commit only after every active source is covered exactly once.

### Task 6: Repulsion, D4, and spin response inventory

- [ ] Write failing descriptor-Hessian tests for accepted-charge repulsion and D4 potential response.
- [ ] Reuse the source-backed atom-charge response primitives; do not duplicate D4 interpolation or repulsion tables.
- [ ] Add restricted spin as an explicit analytic-zero owner and tests proving it is not silently omitted.
- [ ] Add a complete finite response-owner inventory test rejecting missing, duplicate, unnamed, or fallback owners.
- [ ] Commit.

### Task 7: TDA assembly and solver

- [ ] Write failing tests for the full closed-shell matrix
  `A(ia,jb) = delta(ij)delta(ab)(epsilon_a-epsilon_i) + K_gxtb(ia,jb)`.
- [ ] Compare factorized assembly with an explicit dense small-system oracle and assert symmetry.
- [ ] Do not use legacy `response_gamma`, `K_SHIFT`, SOMO shifts, or legacy PT selection.
- [ ] Initially solve the complete orbital-energy-window space with the existing symmetric eigensolver.
- [ ] Add a measured crossover test before introducing matrix-free Davidson. If required, extract a generic tested symmetric Davidson into `crates/algebra`; do not call TRAH code.
- [ ] Reuse existing transition-dipole and state formatting code after the roots and vectors are produced.
- [ ] Commit.

### Task 8: Physical invariants and end-to-end route

- [ ] Add tests for occupied/virtual gauge invariance, separated-fragment size consistency, transition-charge conservation, finite energies, and absence of negative/NaN roots on stable fixtures.
- [ ] Add an application test proving normal g-xTB excitation requests choose `GxtbTda`, while explicit legacy comparison still reports `StdaGxtb`.
- [ ] Reject unsupported scopes rather than falling back.
- [ ] Run the full relevant workspace tests.
- [ ] Commit.

### Task 9: Experimental accuracy and speed report

- [ ] Freeze the current `StdaGxtb` baseline command, hardware, state count, transition count, and wall time.
- [ ] Run water, tetracene, pentacene, Coumarin 6, and the existing color panel with both legacy and `GxtbTda`.
- [ ] Report orbital gap, direct-kernel shift, exchange shift, final excitation, oscillator strength, and reference residual separately.
- [ ] Benchmark response-only and ground-plus-response times in release mode.
- [ ] Hard gate: new end-to-end median time no greater than 2.0 times legacy. Preferred target is 1.3 times.
- [ ] If performance fails, profile and factorize. Do not remove theory terms or introduce empirical screening.
- [ ] Record limitations without fitting.

### Task 10: Verification, integration, and cleanup

- [ ] Run `cargo fmt --all -- --check`.
- [ ] Run focused g-xTB kernel tests, `cargo test -p stda --lib --tests`, relevant `tb` component tests, and application tests.
- [ ] Run release chemistry and timing commands fresh and save the report under `docs/`.
- [ ] Inspect `git diff --check`, `git status`, and the complete diff for accidental TRAH, fallback, or residual-derived code.
- [ ] Merge the feature branch into `main` only after all gates pass.
- [ ] Remove the feature worktree and confirm `git worktree list` contains only the main workspace.

# STDA g-xTB Core Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an experimental in-memory `StdaGxtb` spectrum and response route over accepted g-xTB ground states, including f shells, open shells, and Gamma-point periodic inputs.

**Architecture:** The `stda` crate imports a concrete `XtbCalculator` and `SinglePointResult`, validates that they are a converged g-xTB pair, converts their basis and orbitals into the existing response state, and reuses the unchanged sTDA kernel. The application orchestrates the ground-state run because `tb` cannot depend on `stda` without a crate cycle.

**Tech Stack:** Rust 2021, ndarray, existing pure-Rust integral/LAPACK paths, released g-xTB Molden fixtures, checked-in `std2` reference.

---

## File map

- Modify `crates/tb/src/properties.rs`: add explicitly named g-xTB STDA method variants.
- Modify `crates/tb/src/integral/overlap.rs`: expose the checked-in tblite spherical-coefficient transform.
- Modify `crates/stda/src/basis.rs`: import a response basis from `BasisSet`.
- Modify `crates/stda/src/ground.rs`: carry method identity and expose response-state construction helpers.
- Create `crates/stda/src/gxtb.rs`: validate/import accepted g-xTB calculator results.
- Modify `crates/stda/src/tda.rs`: support method propagation and f-shell Lowdin charges.
- Modify `crates/stda/src/lib.rs`: expose public g-xTB spectrum/response adapters.
- Modify `app/src/main.rs`: route `property --method gxtb --kind excitations` through one g-xTB single point and the adapter.
- Create `crates/stda/tests/fixtures/gxtb/water_std2.json`: released water boundary metadata and parsed roots.
- Create `crates/stda/tests/fixtures/gxtb/uo2cl2_f_shell.json`: released f-shell boundary metadata and the observed `std2` normalization stop.
- Modify `crates/stda/tests/stda_excitations.rs`: integration, spin, periodic, and boundary tests.

### Task 1: Add method identities without changing legacy output

- [ ] Add failing tests in `crates/tb/src/properties.rs` and `crates/stda/src/tda.rs` showing `StdaGxtb`, `StdaGxtbSos`, and `StdaGxtbLinearResponse` propagate to results while legacy variants remain unchanged.
- [ ] Run `cargo test -p tb properties::tests -q` and `cargo test -p stda tda::tests::gxtb_method -q`; verify compile/test failure because variants and propagation do not exist.
- [ ] Add the three enum variants and store `ExcitationMethod` on `StdaGroundState`.
- [ ] Replace hard-coded output methods with the request/ground method and map SOS to the matching spectrum method.
- [ ] Run both focused commands and all `cargo test -p stda --lib`; verify green.
- [ ] Commit `feat(stda): add explicit gxtb response method identities`.

### Task 2: Expose the source-exact coefficient transform through f shells

- [ ] Add failing tests in `crates/tb/src/integral/overlap.rs` for a d-shell vector and all seven unit f-shell spherical vectors transformed into the ten Cartesian coefficients.
- [ ] Run `cargo test -p tb integral::overlap::tests::spherical_coefficients -q`; verify failure because the helper is absent.
- [ ] Add `spherical_coefficients_to_cartesian(angular, spherical, cartesian)` using the transpose of the existing `D_TRAFO`, `F_TRAFO`, and `G_TRAFO`, with identity for s/p and explicit shape/angular validation.
- [ ] Cite `ref/tblite/src/tblite/integral/trafo.f90` beside the helper; do not add matrices or coefficients.
- [ ] Run focused overlap tests and `cargo test -p tb --lib`; verify green.
- [ ] Commit `feat(integrals): expose source-exact spherical coefficient transform`.

### Task 3: Import the g-xTB response basis

- [ ] Add failing unit tests in `crates/stda/src/basis.rs` that import water and UO2Cl2 q-vSZP `BasisSet`s, preserve shell/AO/atom maps, and include the uranium f shell.
- [ ] Run `cargo test -p stda basis::tests::imports_gxtb -q`; verify failure because the constructor is absent.
- [ ] Add `StdaBasis::from_basis_set`, copying only response metadata and validating every global shell mapping and AO offset.
- [ ] Keep ground-state shell level/type data optional and make legacy-only callers require it explicitly.
- [ ] Run focused and full `stda` library tests; verify existing basis behavior is unchanged.
- [ ] Commit `feat(stda): import gxtb response bases`.

### Task 4: Import converged restricted and unrestricted g-xTB states

- [ ] Create `crates/stda/src/gxtb.rs` with failing tests for: non-g-xTB calculator rejection, unconverged result rejection, restricted occupation summation, unrestricted alpha/beta preservation, restricted odd-electron rejection, and malformed dimensions/non-finite values.
- [ ] Run `cargo test -p stda gxtb::tests -q`; verify failure because the module/API is absent.
- [ ] Implement `ground_state_from_gxtb`, computing overlap/dipole from the imported basis and converting raw wavefunction channels into existing `StdaOrbitals` conventions without energy shifts.
- [ ] Include explicit source comments naming the released g-xTB water, hydroxyl/FeCl2, and UO2Cl2 captures.
- [ ] Run focused and full `stda` library tests; verify green.
- [ ] Commit `feat(stda): import accepted gxtb ground states`.

### Task 5: Extend Lowdin atom-pair charges through f shells

- [ ] Add failing `tda.rs` tests comparing the existing manual s/p/d coefficient conversion against the new source-exact helper and checking an f-shell MO remains normalized after Cartesian Lowdin conversion.
- [ ] Run `cargo test -p stda tda::tests::gxtb_f_shell -q`; verify the current `l > 2` rejection.
- [ ] Replace the manual per-angular conversion with the source-exact helper plus the existing std2 Cartesian ordering permutation; allow `l <= 3` and reject higher shells.
- [ ] Pin a non-zero uranium f-shell atom-pair charge from the released Molden input, independent of Rust response roots.
- [ ] Run all `stda` tests and ensure existing water/FeCl2 std2 parity tests remain green.
- [ ] Commit `feat(stda): support f-shell response charges`.

### Task 6: Expose and wire the public adapters

- [ ] Add failing public API tests for `compute_gxtb_spectrum` and `compute_gxtb_transition_response`, including method mismatch and the expected unrestricted linear-response error.
- [ ] Run `cargo test -p stda gxtb_public -q`; verify missing API failure.
- [ ] Implement public validation and calls through the imported response state.
- [ ] Add failing application tests proving `--method gxtb --kind excitations` selects `StdaGxtb`, rejects custom legacy parameters, and does not use `Calculator::compute_property`.
- [ ] Run `cargo test -p tb-cli property_gxtb -q`; verify failure, then implement the orchestration in `app/src/main.rs`.
- [ ] Run focused CLI and library tests; verify green.
- [ ] Commit `feat(cli): run STDA on accepted gxtb ground states`.

### Task 7: Pin released boundaries and full C-scope behavior

- [ ] Add the water released-boundary fixture with binary hash `874673d108e5d30c0989e972b3e3596ba2624395a159c8c6ee4d6248aa7979bf`, Molden hash `0474580272158ab84a050dae7f6d559a4e9962d341bd4841aa09057ada41c0bd`, command provenance, and `std2` roots headed by 16.081 eV / 0.0042.
- [ ] Add the UO2Cl2 f-shell fixture with the same binary identity, command provenance, shell/MO counts, and observed `STOP internal MO norm error` status.
- [ ] Add failing slow tests for water released-boundary spectrum parity, hydroxyl/FeCl2 unrestricted spectrum and SOS, unrestricted LR rejection, UO2Cl2 f-shell execution, and molecular/1D/2D/3D large-cell limits.
- [ ] Run each focused slow test and verify it fails for the missing behavior before completing the minimum implementation.
- [ ] Run `cargo test -p stda --features slow-tests --test stda_excitations -- --nocapture` and `cargo test -p tb-cli`; verify green or preserve explicit evidence-backed tolerance failures for investigation.
- [ ] Commit `test(stda): pin gxtb spectrum and response boundaries`.

### Task 8: Core verification

- [ ] Run `cargo fmt --all -- --check`.
- [ ] Run `cargo test -p stda --lib`.
- [ ] Run `cargo test -p stda --features slow-tests --test stda_excitations`.
- [ ] Run `cargo test -p tb --lib`.
- [ ] Run `cargo test -p tb-cli`.
- [ ] Run `cargo clippy -p stda -p tb-cli --all-targets -- -D warnings`, separating pre-existing `tb` dead-code warnings from new warnings.
- [ ] Record exact parity and experimental failures before starting the chemistry benchmark.


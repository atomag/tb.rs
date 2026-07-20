# Native HDF5 Wavefunction Implementation Plan

> **For agentic workers:** REQUIRED: Execute directly in the current worktree. Project policy keeps implementation with the root agent; do not delegate implementation.

**Goal:** Make a rich, pure-Rust HDF5 archive the default ctb.rs wavefunction format while retaining explicit NPZ and JSON compatibility.

**Architecture:** Import qc.rs's localized `hdf5-lite` implementation into the ctb.rs workspace, put HDF5 schema code in a focused wavefunction archive module, and dispatch through the existing restart API by extension. Write conventional orbital datasets and a versioned, restart-complete ctb.rs tree; load only the versioned exact tree after validating every required shape.

**Tech Stack:** Rust 2021/2024, ndarray 0.17, localized pure-Rust hdf5-lite, clap, Cargo offline vendoring.

---

### Task 1: Native format selection and CLI defaults

**Files:**
- Modify: `crates/tb/src/wavefunction/tests/mod.rs`
- Modify: `crates/tb/src/wavefunction/restart.rs`
- Modify: `app/src/main.rs`

- [ ] Add a unit test asserting `.h5`, `.hdf5`, `.hdf`, unknown extensions, and extensionless paths select `RestartFormat::Hdf5`, while `.npz` and `.json` stay explicit legacy formats.
- [ ] Change the existing CLI default tests to expect `tblite-restart.h5` for bare `--wfn` and `--restart`.
- [ ] Run `cargo test -p tb wavefunction::tests::test_native_restart_format_selection` and the focused app default tests; confirm the failures are caused by missing HDF5 dispatch and old defaults.
- [ ] Add `RestartFormat::Hdf5`, make it the default branch, and change the two clap default paths.
- [ ] Re-run the focused tests and confirm they pass before proceeding.

### Task 2: Portable pure-Rust HDF5 dependency

**Files:**
- Create: `crates/hdf5-lite/**`
- Modify: `Cargo.toml`
- Modify: `crates/tb/Cargo.toml`
- Modify: `Cargo.lock`
- Create or update: `vendor/byteorder-*/**` if required for the offline dependency closure

- [ ] Add a test that saves a minimal valid wavefunction to `.h5` and asserts the first eight bytes are the HDF5 signature; run it and confirm the old non-JSON path fails for the expected missing native writer.
- [ ] Mechanically import the checked-in qc.rs `hdf5-lite` crate, preserving its license and upstream provenance file.
- [ ] Register it as a workspace dependency with `writer`, `read`, and `checksum` features, and ensure every transitive crate is available through ctb.rs's vendored offline source configuration.
- [ ] Add the smallest HDF5 writer needed to emit the signature from a valid archive.
- [ ] Run the signature test with `cargo test --offline -p tb <test-name>` and confirm it passes.

### Task 3: Rich conventional and native datasets

**Files:**
- Create: `crates/tb/src/wavefunction/hdf5.rs`
- Modify: `crates/tb/src/wavefunction/mod.rs`
- Modify: `crates/tb/src/wavefunction/restart.rs`
- Modify: `crates/tb/src/wavefunction/tests/mod.rs`
- Modify: `crates/tb/src/xtb/artifacts.rs`

- [ ] Add a restricted-wavefunction test that opens the generated archive with `hdf5_lite::File` and checks the shapes and values of `scf/mo_energy`, `scf/mo_occ`, `scf/mo_coeff`, the required `tb/wavefunction/*` datasets, and schema identifiers.
- [ ] Run the test and confirm it fails because the datasets do not exist.
- [ ] Implement channel validation and row-major flattening helpers, the versioned group tree, exact restart tensors, and restricted spin-axis collapse only for `scf/*` datasets.
- [ ] Change `save_wavefunction` to accept `&BasisSet` and update the artifact writer and existing test call sites.
- [ ] Run the restricted test and existing NPZ/JSON writer tests until green.
- [ ] Add an unrestricted test asserting the leading spin axis and alpha/beta occupation values; run it red, implement only the missing unrestricted behavior, then run it green.
- [ ] Add a structure/basis metadata test checking atomic numbers, Bohr coordinates, charge/spin, periodic lattice data, AO/shell mappings, angular momenta, primitive offsets, exponents, and contraction coefficients; run it red, add the metadata tree, then run it green.

### Task 4: Native HDF5 restart loading

**Files:**
- Modify: `crates/tb/src/wavefunction/hdf5.rs`
- Modify: `crates/tb/src/wavefunction/restart.rs`
- Modify: `crates/tb/src/wavefunction/tests/mod.rs`

- [ ] Add a save/load round-trip test that compares every restart-bearing scalar, vector, and matrix for a nontrivial unrestricted wavefunction.
- [ ] Run it and confirm dispatch fails because HDF5 loading is absent.
- [ ] Implement schema-version checks, named dataset reads, rank/shape validation, checked integer conversion, and reconstruction through `Wavefunction::new`.
- [ ] Re-run the round-trip test and keep changes minimal until it passes.
- [ ] Add isolated malformed-schema and malformed-shape tests; observe each expected failure, implement explicit diagnostic errors, and run them green.
- [ ] Re-run all wavefunction restart tests, including explicit NPZ and JSON cases.

### Task 5: CLI and artifact integration

**Files:**
- Modify: `app/src/main.rs`
- Modify: `crates/tb/src/xtb/artifacts.rs`
- Modify: relevant app and artifact tests

- [ ] Add or update a focused artifact test proving a requested `.h5` path receives the calculator basis and produces a readable native archive.
- [ ] Run it red if integration is incomplete, wire the basis through the existing artifact request, and run it green.
- [ ] Run the CLI parsing tests for explicit `.npz` paths and bare defaults.
- [ ] Build the app offline and run a small end-to-end `tb run ... --wfn` command; inspect the emitted default `.h5` with the native reader.

### Task 6: Verification and commit

**Files:**
- Review all touched files and generated dependency metadata

- [ ] Run `cargo fmt --all -- --check`.
- [ ] Run `cargo check --offline --workspace --all-targets`.
- [ ] Run focused wavefunction, artifact, and CLI tests.
- [ ] Run the complete `cargo test --offline --workspace` suite, or report any pre-existing/feature-gated limitation with the exact command and output.
- [ ] Run `git diff --check`, inspect `git diff --stat`, and confirm no sibling-repository path is present in Cargo metadata.
- [ ] Re-read `AGENTS.md` point by point, confirm the change does not touch g-xTB recovery formulas or external LAPACK, and perform the promised UI-law check (not applicable to this non-UI change except for clear user-facing CLI copy).
- [ ] Commit the implementation with an intentional message and report commit hashes plus verification evidence.


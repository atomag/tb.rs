# tb Crate Rename and Lean Offline Package Implementation Plan

> **For agentic workers:** REQUIRED: Execute this plan in the current recovery worktree. The root agent owns implementation; subagents may review only after the implementation milestone.

**Goal:** Rename the Rust `tblite` library crate to `tb`, keep the product executable named `tb`, remove recovery fixtures and tools from the offline source artifact, and keep recovery programs outside default build targets.

**Architecture:** The library package and directory become `tb` / `crates/tb`; the CLI package becomes `tb-cli` while its single default binary remains `tb`. AST-aware rewrites change Rust crate paths only, preserving prose and identifiers that intentionally describe the upstream Fortran tblite implementation. The offline archive contains manifests, production sources, vendored registry sources, and the small data required by its named smoke tests, but excludes recovery fixtures, integration panels, benchmarks, and recovery examples.

**Tech Stack:** Rust/Cargo workspace, ast-grep Rust codemods, Python archive builder, GitHub Actions, vendored Cargo sources.

---

### Task 1: Pin the package and target contract

**Files:**
- Modify: `scripts/make_debug_tb_archive.py`
- Modify: `.github/workflows/debug-tb-package.yml`
- Modify: `crates/tb/tests/gxtb_repo_policy.rs` (renamed during Task 2)

- [ ] Add repository-policy assertions for package names, the single default `tb` binary, and opt-in recovery examples.
- [ ] Change archive validation so any `tests/fixtures/gxtb/`, `benches/`, or recovery-example entry is rejected.
- [ ] Remove recovery fixture/test files from `REQUIRED_ENTRIES`; require production g-xTB source files instead.
- [ ] Run the policy test and archive check to observe the old layout fail.

### Task 2: Rename the library crate without renaming upstream tblite evidence

**Files:**
- Move: `crates/tb/` to `crates/tb/`
- Modify: `Cargo.toml`
- Modify: `crates/tb/Cargo.toml`
- Modify: `crates/stda/Cargo.toml`
- Modify: `app/Cargo.toml`
- Modify: `Cargo.lock`
- Modify: Rust files under `app/`, `crates/tb/`, and `crates/stda/`

- [ ] Use `git mv crates/tb crates/tb`.
- [ ] Rename the library package/dependency key from `tblite` to `tb` and rename the CLI package from `tb` to `tb-cli`; retain `[[bin]] name = "tb"`.
- [ ] Run a narrow ast-grep query for `tblite::$A` and record the matched Rust path shape.
- [ ] Use ast-grep to rewrite Rust path roots from `tblite` to `tb` across `app/` and `crates/`.
- [ ] Run the same ast-grep query and require zero remaining Rust crate-path matches.
- [ ] Update non-Rust build paths with targeted edits; preserve names for `ref/tblite`, upstream source functions, theory labels, and prose about Fortran tblite.
- [ ] Regenerate `Cargo.lock` offline and run `cargo metadata --no-deps` to verify packages `tb` and `tb-cli` are unique.

### Task 3: Move recovery executables out of default products

**Files:**
- Move: maintained files from `app/src/bin/` to `app/examples/recovery/`
- Modify: `app/Cargo.toml`
- Modify: scripts that build or locate `parity_properties`, `gxtb_parity_probe`, or `gxtb_o9_cycle_replay`

- [ ] Keep only `app/src/main.rs` as the default binary source.
- [ ] Declare maintained recovery programs as explicit examples behind `parity-tools` or `recovery-tools` features.
- [ ] Move remaining historical/debug programs into `app/examples/recovery/` without making them default targets.
- [ ] Update validation scripts to use `cargo build --example ...` and `target/{profile}/examples/...`.
- [ ] Run `cargo check -p tb-cli --bin tb` and checks for each declared example with its required feature.

### Task 4: Remove package weight that is not needed to build or smoke-test tb

**Files:**
- Modify: `scripts/make_debug_tb_archive.py`
- Modify: `app/Cargo.toml`
- Modify: `docs/offline-build.md`
- Modify: `.github/workflows/debug-tb-package.yml`

- [ ] Remove the unused direct `dftd4` dependency from the CLI package; retain D4 through the `tb` library.
- [ ] Replace the broad `app/` and `crates/` archive prefixes with production-manifest/source allowlists.
- [ ] Exclude all g-xTB fixtures, integration-test panels, benchmark crates, recovery examples, reports, and plans.
- [ ] Keep vendored crates required by Cargo's locked offline resolver; do not remove a registry source merely because its feature is inactive.
- [ ] Update offline documentation to state the focused contract: full workspace build plus named GFN2 and g-xTB library regressions.
- [ ] Rebuild the archive and report compressed size and SHA-256.

### Task 5: Verify from a clean extraction

**Files:**
- Test: current workspace and a fresh archive extraction

- [ ] Run `cargo fmt --all -- --check`.
- [ ] Run the package/layout repository policy tests.
- [ ] Run the H0/q-vSZP fused derivative regressions.
- [ ] Run the default `tb` library unit suite, confirming recovery-only tests are ignored.
- [ ] Build the full workspace with `CARGO_NET_OFFLINE=true cargo +nightly build --workspace --locked --offline`.
- [ ] Confirm the archive contains no path under `tests/fixtures/gxtb`, `benches`, or `app/examples/recovery`.
- [ ] Extract the archive to a new temporary directory and repeat the offline workspace build plus named GFN2 and g-xTB regressions.
- [ ] Review the final diff, commit intentionally, and push the current branch to `origin`.

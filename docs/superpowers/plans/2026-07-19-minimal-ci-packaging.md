# Minimal CI Packaging and Compilation Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep source artifacts, compilation, Rustdoc, and Pages deployment while removing CI test execution from both repositories.

**Architecture:** Simplify the existing ctb.rs package-validation workflow by deleting only its test steps. Extend the existing ase.rs Rustdoc build job with a tracked-source ZIP artifact and a locked default-package build, leaving its Pages deployment job intact.

**Tech Stack:** GitHub Actions YAML, Cargo, Git archives, SHA-256, GitHub Actions artifacts, Rustdoc, GitHub Pages

---

### Task 1: Simplify ctb.rs package CI

**Files:**
- Modify: `.github/workflows/debug-tb-package.yml`

- [ ] Remove both packaged `cargo test` steps.
- [ ] Retain ZIP construction, checksum, archive validation, and locked offline workspace compilation.
- [ ] Confirm `rg -n "cargo .*test|Run packaged" .github/workflows` returns no matches.

### Task 2: Add ase.rs source packaging and compilation

**Files:**
- Modify: `../ase.rs/.github/workflows/rustdoc-pages.yml`

- [ ] Add `cargo build -p ase --locked` after dependency checkout and Rust installation.
- [ ] Check out `materialscloud-org/seekpath` at the pinned `ref/seekpath` gitlink revision so compile-time HPKOT data exists.
- [ ] Create `ase.rs.zip` with `git archive --prefix=ase.rs/`, add only the required SeeK-path HPKOT data, write `ase.rs.zip.sha256`, and upload both files.
- [ ] Preserve Rustdoc generation, Pages artifact preparation, and the existing deploy job.
- [ ] Confirm the workflow has no test command.

### Task 3: Verify, merge, and push

**Files:**
- Verify: both workflow files and both repositories

- [ ] Parse both workflow YAML files.
- [ ] Run locked compilation for ctb.rs and ase.rs.
- [ ] Run the affected mctc, tb, and ASE g-xTB tests locally.
- [ ] Commit workflow changes in their respective repositories.
- [ ] Merge each feature branch into local `main`, preserving unrelated ASE changes.
- [ ] Repeat compilation and focused tests on the merged `main` checkouts.
- [ ] Push both `main` branches to `origin`.

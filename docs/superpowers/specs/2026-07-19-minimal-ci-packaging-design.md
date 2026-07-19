# Minimal CI Packaging and Compilation Design

## Goal

Reduce GitHub Actions time in `ctb.rs` and `ase.rs` while preserving the artifacts and documentation the repositories require.

## ctb.rs

Keep the existing `tb.rs.zip` source-package job, checksum, archive-content checks, reproducibility check, and locked offline workspace compilation. Remove the two packaged regression-test steps. The workflow must contain no `cargo test` invocation.

## ase.rs

Keep Rustdoc generation and GitHub Pages deployment. In the existing build job, create a tracked-source archive with `git archive`, add the pinned SeeK-path HPKOT data required by Rust `include_str!`, record its checksum, upload both files as an Actions artifact, and compile the default `ase` package with the lockfile. The workflow must contain no test step. Reuse the dependency checkouts already required by the path-based Cargo manifest and explicitly check out the required public SeeK-path data at the repository's pinned gitlink revision.

## Verification

Validate both YAML files structurally, assert that neither contains a test command, build both repositories locally with locked dependencies, and run the g-xTB regression suites locally before pushing. Local tests remain the pre-push safety gate even though CI no longer runs them.

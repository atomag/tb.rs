# Offline Build

This workspace vendors crates.io package sources under `vendor/` and configures Cargo in
`.cargo/config.toml` to resolve crates.io from that local directory.

The vendor tree is intentionally pruned to the registry packages present in `Cargo.lock`. Unused
manifest dependencies should be removed from the workspace first; after the lockfile is refreshed,
the prune script drops stale package sources from `vendor/`.

## Lean Default

The default `tb` build is the fast, lean runtime profile. It intentionally excludes:

- app JSON output (`json-output`)
- QCSchema JSON structure I/O (`qcschema`)
- tblite parameter TOML/JSON I/O (`tblite/param-io`, pulled by `tblite/api`)
- fixture/parity tooling (`parity-tools`)
- fat LTO (`release-lto`)

Fast one-core release build without network access:

```sh
CARGO_BUILD_JOBS=1 cargo build --locked --offline --release -p tb --bin tb
```

Fast one-core debug build without network access:

```sh
CARGO_BUILD_JOBS=1 cargo build --locked --offline -p tb --bin tb
```

Do not use `--all-features` for the lean runtime binary; it pulls feature-only JSON/TOML/parity
dependencies back into the graph.

## Feature Builds

Build with `tb run --json` support:

```sh
cargo build --locked --offline --release -p tb --bin tb --features json-output
```

Build with QCSchema JSON structure I/O support:

```sh
cargo build --locked --offline --release -p tb --bin tb --features qcschema
```

Build with both app JSON output and QCSchema:

```sh
cargo build --locked --offline --release -p tb --bin tb --features json-output,qcschema
```

Build with the opt-in fat-LTO release profile when comparing maximum runtime performance:

```sh
cargo build --locked --offline --profile release-lto -p tb --bin tb
```

Run the focused CLI tests without network access:

```sh
cargo test --locked --offline -p tb run_
```

Run the JSON-output CLI tests:

```sh
cargo test --locked --offline -p tb --features json-output json_
```

## Vendor Modes

Use the checked-in `vendor/` tree for the full workspace, tests, optional features, and development.
This is the safe default when you are not trying to minimize an offline runtime build image.

For a generated runtime vendor tree, copy `vendor/` and prune anything not present in
`Cargo.lock`:

```sh
scripts/runtime_vendor.sh
cargo build --locked --offline --config 'source.vendored-sources.directory="vendor-runtime"' --release -p tb --bin tb
```

Cargo's offline resolver still needs sources for optional dependencies declared by workspace and
registry manifests even when the default build does not compile them. For that reason,
`vendor-runtime/` is lockfile-pruned source, not an activated-feature-only source tree. It is valid
for default and feature runtime builds:

```sh
cargo build --locked --offline --config 'source.vendored-sources.directory="vendor-runtime"' --release -p tb --bin tb --features json-output,qcschema
```

`vendor-runtime/` is intentionally ignored by git. Regenerate it from `vendor/` instead of committing
it.

## Refreshing Vendor

When `Cargo.lock` changes, refresh the vendor tree from a networked machine and commit both the
lockfile and `vendor/` changes. Run Cargo's vendor step first, then prune stale packages that are
not present in the lockfile:

```sh
cargo vendor --locked --versioned-dirs vendor
scripts/prune_vendor.sh
```

Adding a new optional feature, benchmark dependency, or test dependency requires refreshing
`Cargo.lock` before pruning, otherwise Cargo's offline resolver will not have the needed source.

The Rust toolchain and platform toolchain still need to be installed on the build machine, but
Cargo package source resolution does not require internet access after checkout.

# Offline Build

This workspace vendors the crates.io package sources needed for the normal offline build under
`vendor/` and configures Cargo in `.cargo/config.toml` to resolve crates.io from that local
directory.

The vendor tree is intentionally pruned to the registry packages present in `Cargo.lock`. Unused
manifest dependencies should be removed from the workspace first; after the lockfile is refreshed,
the prune script drops stale package sources from `vendor/`.

Build without network access:

```sh
cargo build --locked --offline -p tb --bin tb
```

Build the release binary without network access:

```sh
cargo build --locked --offline --release -p tb --bin tb
```

Build with QCSchema JSON structure I/O support:

```sh
cargo build --locked --offline --release -p tb --bin tb --features qcschema
```

Build with the opt-in fat-LTO release profile when comparing maximum runtime performance:

```sh
cargo build --locked --offline --profile release-lto -p tb --bin tb
```

Run the focused CLI tests without network access:

```sh
cargo test --locked --offline -p tb run_
```

When `Cargo.lock` changes, refresh the vendor tree from a networked machine and commit both the
lockfile and `vendor/` changes. Run Cargo's vendor step first, then prune stale packages that are
not present in the lockfile:

```sh
cargo vendor --locked --versioned-dirs vendor
scripts/prune_vendor_for_offline_build.sh
```

Adding a new optional feature, benchmark dependency, or test dependency requires refreshing
`Cargo.lock` before pruning, otherwise Cargo's offline resolver will not have the needed source.

The Rust toolchain and platform toolchain still need to be installed on the build machine, but
Cargo package source resolution does not require internet access after checkout.

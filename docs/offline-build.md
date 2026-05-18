# Offline Build

This workspace vendors all crates.io package sources under `vendor/` and configures Cargo in
`.cargo/config.toml` to resolve crates.io from that local directory.

Build without network access:

```sh
cargo build --locked --offline -p ctb --bin ctb
```

Run the focused CLI tests without network access:

```sh
cargo test --locked --offline -p ctb run_
```

When `Cargo.lock` changes, refresh the vendor tree from a networked machine and commit both the
lockfile and `vendor/` changes:

```sh
cargo vendor --locked --versioned-dirs vendor
```

The Rust toolchain and platform toolchain still need to be installed on the build machine, but
Cargo package source resolution does not require internet access after checkout.

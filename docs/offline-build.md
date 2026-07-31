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
- tb parameter TOML/JSON I/O (`tb/param-io`, pulled by `tb/api`)
- fixture/parity tooling (`parity-tools`)
- fat LTO (`release-lto`)

Fast one-core release build without network access:

```sh
CARGO_BUILD_JOBS=1 cargo build --locked --offline --release -p tb-cli --bin tb
```

Fast one-core debug build without network access:

```sh
CARGO_BUILD_JOBS=1 cargo build --locked --offline -p tb-cli --bin tb
```

Do not use `--all-features` for the lean runtime binary; it pulls feature-only JSON/TOML/parity
dependencies back into the graph.

## Feature Builds

Build with `tb run --json` support:

```sh
cargo build --locked --offline --release -p tb-cli --bin tb --features json-output
```

Build with QCSchema JSON structure I/O support:

```sh
cargo build --locked --offline --release -p tb-cli --bin tb --features qcschema
```

Build with both app JSON output and QCSchema:

```sh
cargo build --locked --offline --release -p tb-cli --bin tb --features json-output,qcschema
```

Build the opt-in maximum-runtime profile:

```sh
cargo build --locked --offline --profile release-lto -p tb-cli --bin tb
```

`release-lto` uses `opt-level = 3`, fat LTO, one codegen unit,
`panic = "abort"`, no debug information or release assertions, and strips the
symbol table. The normal `release` profile deliberately keeps LTO disabled and
multiple codegen units for faster development builds.

For a binary dedicated to the build host, enable the host's x86 features and
avoid requesting extra unwind tables:

```sh
RUSTFLAGS='-C target-cpu=native -C force-unwind-tables=no' \
  cargo build --locked --offline --profile release-lto -p tb-cli --bin tb
```

Keep platform selection compiler-owned. Use `target-cpu=native` only for a
binary dedicated to the build host; omit it for a portable distribution build.
The numerical kernels use portable SIMD and do not require a separate
Linux-specific implementation.

`strip = "symbols"` removes symbol/debug names, not live strings used by CLI
help and error reporting. Removing those strings changes application behavior
and is not a linker-strip operation.

Run the focused CLI tests without network access:

```sh
cargo test --locked --offline -p tb-cli run_
```

Run the focused g-xTB H0/q-vSZP fused-derivative regression:

```sh
cargo test --locked --offline -p tb released_qvszp_h0_adjoint_matches_per_atom_matrix_replay --lib
```

Exhaustive 29-f-element and 103-element table sweeps, the 20-case
released-property panel, six-case central-difference audits, the five-cell
periodic aggregate, conditional Ce2O3 full-SCF sentinel, saved binary/LAPACK
replays, and unfinished TRAH/intermediate-boundary diagnostics are separated
behind `slow-tests`, `binary-audit-tests`, and `recovery-tests` so normal
offline verification remains short and self-contained. Small MnO2 and UO2Cl2
heavy-element sentinels remain live. Run the relevant opt-in feature when
changing recovered element tables, shell-domain logic, or derivative owners:

```sh
cargo test --locked --offline --release -p tb --features slow-tests \
  o13_all_29_f_elements_match_released_final_products -- --nocapture
```

Run the JSON-output CLI tests:

```sh
cargo test --locked --offline -p tb-cli --features json-output json_
```

## Vendor Modes

Use the checked-in `vendor/` tree for the full workspace, tests, optional features, and development.
This is the safe default when you are not trying to minimize an offline runtime build image.

For a generated runtime vendor tree, copy `vendor/` and prune anything not present in
`Cargo.lock`:

```sh
scripts/runtime_vendor.sh
cargo build --locked --offline --config 'source.vendored-sources.directory="vendor-runtime"' --release -p tb-cli --bin tb
```

Cargo's offline resolver still needs sources for optional dependencies declared by workspace and
registry manifests even when the default build does not compile them. For that reason,
`vendor-runtime/` is lockfile-pruned source, not an activated-feature-only source tree. It is valid
for default and feature runtime builds:

```sh
cargo build --locked --offline --config 'source.vendored-sources.directory="vendor-runtime"' --release -p tb-cli --bin tb --features json-output,qcschema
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

## Offline Source Package

The checked-in archive builder packages the staged production source tree,
vendored crates, and g-xTB implementation without recovery fixtures,
integration panels, benchmarks, recovery examples, reference binaries, or
local reverse-engineering workspaces:

```sh
python3 scripts/make_debug_tb_archive.py
# writes release/tb.rs.zip (release/ is gitignored)
```

CI still builds with an explicit workspace-root path:

```sh
python3 scripts/make_debug_tb_archive.py --output tb.rs.zip
```

The package contract is a complete offline workspace build. Exhaustive recovery
tests remain available from a full repository checkout, not from this source
artifact. The push workflow rebuilds the archive, verifies its checksum and
production g-xTB entries, then compiles the extracted package offline. It does
not run `cargo test`.

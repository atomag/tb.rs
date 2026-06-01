# tblite Benchmarks

Criterion benchmarks are isolated from the root workspace so normal builds,
tests, lockfile refreshes, and vendor pruning do not pull the Criterion report
stack into the production build graph.

Run them explicitly:

```sh
cargo bench --manifest-path crates/tblite/benches/Cargo.toml
```

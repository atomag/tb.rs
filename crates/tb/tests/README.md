# tb test tiers

The integration suite is partitioned by cost and provenance so the default inner loop stays focused while expensive and recovery-specific checks remain explicit.

| Tier | Cargo feature | Purpose | Example command |
| --- | --- | --- | --- |
| Fast/default | none beyond crate defaults | ordinary unit and integration regression | `cargo test -p tb` |
| Parity | `parity-tests` | source/reference parity and property oracles | `cargo test -p tb --features parity-tests` |
| Periodic | `periodic-tests` | PBC/Ewald/translation workflow regressions | `cargo test -p tb --features periodic-tests` |
| Finite difference | `finite-difference-tests` | expensive analytical-vs-numerical derivative checks | `cargo test -p tb --features finite-difference-tests` |
| Slow | `slow-tests` | long-running gradient, heavy-element, and solvation integration tests | `cargo test -p tb --features slow-tests` |
| Recovery | `diagnostic-tests` | reverse-engineering fixtures and recovered-boundary diagnostics; enables `gxtb-audit` | `cargo test -p tb --features diagnostic-tests` |
| Binary audit | `binary-audit-tests` | opt-in bitwise/released-binary audit tests | `cargo test -p tb --features binary-audit-tests` |

Features can be combined when a change crosses boundaries, for example `--features parity-tests,periodic-tests`. Binary/recovery support is excluded from ordinary production compilation.

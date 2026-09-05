# g-xTB Transferable Safe Patch Adaptation Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port three source-preserving g-xTB performance ideas to the current dirty worktree and quantify their effect on wall time and peak RSS.

**Architecture:** Add derivative-capability-aware ACP preparation, retain the prepared g-xTB graph through shared immutable SCF storage, and fuse D4 scalar plus atomwise energy evaluation. Keep all numerical equations and existing periodic ownership unchanged.

**Tech Stack:** Rust, Cargo, ndarray, macOS `/usr/bin/time -lp`, existing g-xTB fixtures.

---

### Task 1: Freeze and Measure the Current Baseline

**Files:**
- Create: ignored benchmark artifacts under `tmp/gxtb_transferable_safe/`
- Inspect: `app/src/main.rs`
- Inspect: `scripts/run_parity_heavy_perf_matrix.py`

- [x] **Step 1: Record repository and environment provenance**

Record `git rev-parse HEAD`, a checksum of `git diff --binary`, Rust version,
machine architecture, thread environment, and benchmark commands.

- [x] **Step 2: Build and preserve the release baseline executable**

Run: `cargo build --release -p tb-cli`

Copy the resulting executable to the ignored benchmark directory without
modifying tracked source.

- [x] **Step 3: Select finite energy, finite derivative, and periodic cases**

Confirm each command converges and reports stable energy and iteration count.

- [x] **Step 4: Measure baseline wall time and peak RSS**

Run two warmups and five `/usr/bin/time -lp` measurements per case. Store raw
stdout, stderr, and time output.

### Task 2: Add Derivative-Capability Tests

**Files:**
- Modify: `crates/tb/src/xtb/acp.rs`
- Modify: `crates/tb/src/xtb/gxtb.rs`
- Modify: `crates/tb/src/xtb/calculator.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`

- [x] **Step 1: Write a failing preparation-capability test**

The test must require energy preparation to omit ACP derivative products while
derivative-ready preparation retains them. It must compare forward ACP and H0
values.

- [x] **Step 2: Run the focused test and confirm the expected failure**

Run the exact library test filter and verify that the missing capability API
causes the failure.

- [x] **Step 3: Write a failing runtime-upgrade test**

Build an energy-only calculator, request derivatives, and require the runtime to
hold a derivative-ready graph.

- [x] **Step 4: Run the runtime test and confirm the expected failure**

Verify that it fails because the runtime reuses an insufficient graph.

### Task 3: Implement Derivative-Capability Preparation

**Files:**
- Modify: `app/src/main.rs`
- Modify: `crates/tb/src/calculator.rs`
- Modify: `crates/tb/src/xtb/acp.rs`
- Modify: `crates/tb/src/xtb/calculator.rs`
- Modify: `crates/tb/src/xtb/fixture.rs`
- Modify: `crates/tb/src/xtb/gxtb.rs`
- Modify: `crates/tb/src/xtb/mod.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`

- [x] **Step 1: Add the minimal capability enum and preparation branch**

Keep legacy constructors derivative-ready. Select the lighter source producer
only for finite energy preparation.

- [x] **Step 2: Add capability-aware prepared-graph reuse**

Return a prepared graph only when its capability serves the request. Rebuild
before derivative use.

- [x] **Step 3: Run focused tests**

All red tests from Task 2 must pass. Existing finite g-xTB energy and gradient
tests must remain green.

- [x] **Step 4: Refactor names and visibility**

Keep derivative-presence inspection at crate scope and remove unused capability
helpers.

### Task 4: Add Shared-Storage Tests and Implementation

**Files:**
- Modify: `crates/tb/src/scf/geometry.rs`
- Modify: `crates/tb/src/scf/runtime.rs`
- Modify: `crates/tb/src/xtb/calculator.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`
- Modify tests that clone `ScfGeometryCache` matrices.

- [x] **Step 1: Write a failing pointer-identity test**

Require g-xTB SCF geometry to point to the prepared graph's integral bundle and
one-electron Hamiltonian.

- [x] **Step 2: Run the focused test and confirm it fails on deep copies**

The assertion must fail because current runtime construction clones arrays.

- [x] **Step 3: Add owning storage enums and shared prepared ownership**

Implement `Deref` to preserve read-only call sites. Clone arrays only where a
caller needs mutation or ownership.

- [x] **Step 4: Run SCF and g-xTB focused tests**

Verify pointer identity, matrix values, and existing solver behavior.

### Task 5: Add Fused D4 Tests and Implementation

**Files:**
- Modify: `crates/tb/src/disp/correction/mod.rs`
- Modify: `crates/tb/src/disp/d4/mod.rs`
- Modify: `crates/tb/src/xtb/singlepoint.rs`

- [x] **Step 1: Write a failing one-traversal test**

Require a combined scalar and atomwise call to increment the D4 atomwise
traversal counter once and return a scalar equal to the atomwise sum.

- [x] **Step 2: Run the focused test and confirm the missing API failure**

Confirm the test fails before adding the trait method.

- [x] **Step 3: Add the compatibility default and D4 override**

The default calls the existing split methods. D4 computes the ledger once and
sums it.

- [x] **Step 4: Route g-xTB classical preparation through the combined call**

Do not alter D4 formulas, cutoffs, or periodic multiplicities.

- [x] **Step 5: Run D4 and g-xTB focused tests**

Compare fused results against both legacy calls.

### Task 6: Verify and Benchmark the Adaptation

**Files:**
- Update: `docs/superpowers/plans/2026-07-27-gxtb-transferable-safe-adaptation.md`
- Create: ignored raw benchmark artifacts under `tmp/gxtb_transferable_safe/`

- [x] **Step 1: Run formatting and compile checks**

Run `cargo fmt --all -- --check` and the relevant `cargo check` commands.

- [x] **Step 2: Run focused and broad test suites**

Run g-xTB policy, reference, finite, periodic, SCF runtime, and D4 tests. Run the
full relevant crate suite if focused suites pass.

- [x] **Step 3: Build and preserve the adapted release executable**

Use the same Cargo profile and feature set as the baseline.

- [x] **Step 4: Measure post-change wall time and peak RSS**

Repeat the same warmups and five measured commands under the same environment.

- [x] **Step 5: Compare results**

Report medians, ranges, percentage changes, numerical output, SCF iterations,
and any rejected patch hunk.

- [x] **Step 6: Audit the final diff**

## Completion Results

The current dirty worktree was preserved as the benchmark baseline at commit
`93402f7ce31e7a30881a5bf66ede152eacc60d75`. Its pre-adaptation diff checksum
was `82f93ed4a105993c1e332b7c5edec32d0c6dfa8199b01309924fab75915c941d`.
Both binaries were built with `cargo build --release -p tb-cli --bin tb` and
run single-threaded on the same Apple arm64 host. Each case used two warmups
followed by five `/usr/bin/time -lp` measurements.

| Case | Wall baseline | Wall adapted | Change | RSS baseline | RSS adapted | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| caffeine6 energy | 0.93 s | 0.84 s | -9.7% | 242.02 MiB | 135.20 MiB | -44.1% |
| caffeine6 gradient | 1.46 s | 1.40 s | -4.1% | 237.06 MiB | 160.73 MiB | -32.2% |
| TiO2 energy | 0.19 s | 0.16 s | -15.8% | 15.47 MiB | 15.09 MiB | -2.4% |

Every measured energy and SCF iteration count matched the baseline exactly.
The caffeine gradient artifact was byte-identical, with SHA-256
`6f8766b9d6e964814376b2e0ce710d8ad8eae7a3915412969731f65c5f345e0b`.
Raw measurements are kept in the ignored
`tmp/gxtb_transferable_safe/{baseline,adapted}/measurements/` directories.

The patch hunk that made the generic `CalculatorBuilder::gxtb` constructor
energy-only was rejected. Generic library callers can request derivatives after
construction, so that constructor retains the derivative-ready contract.
Only CLI and fixture paths with a known operation request the lighter
capability, and the runtime upgrades an insufficient graph before derivative
evaluation.

Run `git diff --check`, inspect every changed hunk, and confirm that no
unsupported g-xTB formula, selector, or fallback entered production.

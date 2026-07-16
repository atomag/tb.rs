# g-xTB Chemical Validation Panel Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a report-only panel that compares native Rust and released Docker g-xTB on rigid scans, periodic response, reactions, charges, forces, stress, and derived chemical trends.

**Architecture:** A standalone Python harness owns geometry generation, process isolation, parsing, numerical comparison, and report/plot emission. Production Rust theory code remains untouched. Small pure functions are unit-tested before live native and Docker integration runs.

**Tech Stack:** Python 3 standard library, native Rust `tb`, Docker/QEMU released g-xTB, SVG/Markdown/JSON/CSV artifacts.

---

## File map

- Create `scripts/run_gxtb_chemical_validation.py`: deterministic experiment definitions,
  geometry generation, command execution, parsers, comparison math, derived chemistry,
  SVG plots, and report emission.
- Create `scripts/test_run_gxtb_chemical_validation.py`: unit tests for scan definitions,
  parsers, parity math, quadratic fits, reaction arithmetic, and reporting.
- Create `reports/gxtb_chemical_validation.md`: generated final report.
- Create `reports/gxtb_chemical_validation/`: generated manifest, raw results, plots, and logs.

### Task 1: Freeze deterministic experiment definitions

- [ ] Write failing tests asserting the exact HF, CO, UO2Cl2, and Fe3O4 grids and reaction stoichiometry.
- [ ] Run `python3 -m unittest scripts/test_run_gxtb_chemical_validation.py -v` and verify failures.
- [ ] Implement immutable experiment definitions and XYZ/POSCAR geometry helpers.
- [ ] Re-run the focused tests and verify they pass.

### Task 2: Parse final-product outputs

- [ ] Add failing fixtures/tests for native JSON/text and released `energy`, `.engrad`,
  `gradient`, `gradlatt`, `charges`, and `wbo` formats.
- [ ] Run parser tests and verify failures name the missing parsers.
- [ ] Implement format-specific parsers with explicit units and missing-field results.
- [ ] Run all harness tests and verify parser coverage passes.

### Task 3: Compute parity and chemical summaries

- [ ] Add failing tests for the `5e-3 relative L2 OR 5e-5 maximum absolute` rule,
  local three-point quadratic fits, diatomic frequency conversion, smoothness metrics,
  stress/finite-difference consistency, and reaction stoichiometry.
- [ ] Run tests and verify failures.
- [ ] Implement the smallest pure numerical functions needed by the tests.
- [ ] Run all harness tests and verify they pass.

### Task 4: Integrate isolated native and Docker runners

- [ ] Add command-construction and dry-run tests proving Rust uses a host executable and
  released g-xTB uses Docker with the same copied geometry and settings.
- [ ] Implement per-point work directories, timeouts, stdout/stderr capture, hashing,
  convergence/cycle parsing, and continue-on-error behavior.
- [ ] Build native Rust with `cargo build --release -p tb-cli --features json-output`.
- [ ] Run one HF point through both backends and inspect every parsed final product.
- [ ] Adapt only evidence-backed parsers or invocation flags found by this smoke test.

### Task 5: Execute package B

- [ ] Run all HF, CO, and UO2Cl2 rigid-scan points.
- [ ] Run all five Fe3O4 volume points with UHF=4.
- [ ] Optimize H2, F2, HF, CO, H2O, and CO2 with released Docker g-xTB; retain visible failures without fallback.
- [ ] Evaluate both backends on each successful optimized geometry.
- [ ] Preserve every command, input, output, property file, hash, and elapsed time.

### Task 6: Generate the report and visuals

- [ ] Add snapshot-style tests for report sections and valid standalone SVG output.
- [ ] Generate `manifest.json`, `points.json`, `points.csv`, `summary.json`, SVG plots,
  and `reports/gxtb_chemical_validation.md`.
- [ ] Clearly separate final-product parity, chemical trend agreement, experimental NIST
  context, and non-like-for-like thermochemistry caveats.
- [ ] Publish the generated plots to the existing local visual companion bound to `0.0.0.0`.

### Task 7: Verify before reporting

- [ ] Run `python3 -m unittest scripts/test_run_gxtb_chemical_validation.py -v` fresh.
- [ ] Validate every JSON artifact with `python3 -m json.tool`.
- [ ] Recompute a sample reaction and sample parity metric independently from `points.json`.
- [ ] Confirm no production Rust source was changed by this experiment.
- [ ] Report results and caveats only after fresh evidence is captured.

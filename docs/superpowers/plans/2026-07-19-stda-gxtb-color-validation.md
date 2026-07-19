# STDA g-xTB Color Validation Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a provenance-complete report comparing experimental absorption and normalized transmission colors with `StdaGxtb` predictions, without fitting or changing theory.

**Architecture:** A Python standard-library harness owns frozen data validation, CLI execution, spectral broadening, colorimetry, metrics, and deterministic artifacts. Production Rust is treated as an external executable, and every failed calculation remains a report row.

**Tech Stack:** Python 3 standard library, Rust `tb` CLI, Deep4Chem/comparative UV/Vis records, PhotochemCAD spectra, official CIE D65 and 1931 2-degree tables, JSON/CSV/SVG/Markdown.

---

## File map

- Create `scripts/run_stda_gxtb_color_validation.py`: data models, runner, spectrum/color math, metrics, and reports.
- Create `scripts/test_run_stda_gxtb_color_validation.py`: pure-function and deterministic-report tests.
- Create `validation/stda_gxtb_color/manifest.json`: frozen case definitions and provenance.
- Create `validation/stda_gxtb_color/structures/`: source-backed molecular structures.
- Create `validation/stda_gxtb_color/spectra/`: full measured spectra for color cases.
- Create `validation/stda_gxtb_color/cie/`: official CIE tables plus provenance and hashes.
- Create `reports/stda_gxtb_color_validation.md`: final answer-first report.
- Create `reports/stda_gxtb_color_validation/`: machine-readable results and SVG figures.

### Task 1: Freeze and validate the data contract

- [ ] Add failing tests for case IDs, neutral-form/solvent/source fields, SHA-256 validation, at least 20 absorption cases, at least eight full-spectrum cases, and rejection of ambiguous/fallback records.
- [ ] Run `python3 -m unittest scripts/test_run_stda_gxtb_color_validation.py -v`; verify missing implementation failure.
- [ ] Implement immutable manifest parsing/validation and deterministic structure/spectrum loaders.
- [ ] Curate records meeting the design criteria and store exact URLs, record IDs, retrieval dates, solvents, molecular forms, and hashes.
- [ ] Re-run tests; verify green.

### Task 2: Implement source-backed spectrum and color math

- [ ] Add failing tests for eV/nm conversion, the `std2/g_spec` 0.20 eV half-width-at-1/e Gaussian, 0.10/0.30 sensitivity widths, peak normalization, transmittance, XYZ white normalization, Lab, sRGB clipping, and CIEDE2000 published examples.
- [ ] Vendor official CIE D65 and 1931 2-degree tables with source metadata and hashes.
- [ ] Implement the smallest pure functions needed by the tests, citing `ref/stda/g_spec/g_spec.f` for broadening and official CIE sources for colorimetry.
- [ ] Run the full Python test suite; verify green.

### Task 3: Run and parse `StdaGxtb` predictions

- [ ] Add failing command-construction/parser tests proving every case invokes `tb property --method gxtb --kind excitations` with the frozen charge/spin settings and preserves failures.
- [ ] Implement isolated per-case work directories, timeouts, stdout/stderr capture, executable/input hashes, and excitation parsing.
- [ ] Build `cargo build --release -p tb-cli` and run two smoke cases before the full panel.
- [ ] Reject parser or convergence errors visibly; do not substitute a legacy STDA result.

### Task 4: Compute spectroscopy and color metrics

- [ ] Add failing tests for bright-state matching, signed/absolute peak error, UV/visible classification, normalized spectral cosine similarity, and aggregate statistics with failed rows excluded but counted.
- [ ] Implement metrics and width-sensitivity summaries.
- [ ] Compute normalized experimental/predicted transmission swatches and Delta E 2000 only for full-spectrum cases.
- [ ] Run unit tests and independently recompute one case from emitted JSON.

### Task 5: Execute and report the experimental panel

- [ ] Run all frozen cases with the release binary and preserve raw outputs.
- [ ] Generate `manifest.json`, `cases.json`, `cases.csv`, `summary.json`, SVG spectra/swatches, and `reports/stda_gxtb_color_validation.md`.
- [ ] Report exact attempted/succeeded/failed counts, median/mean absolute peak errors, UV/visible classification, spectrum similarities, Delta E 2000, and width sensitivity.
- [ ] State whether the experimental route is useful, marginal, or unsuitable based on observed results without fitting a correction.

### Task 6: Validation verification

- [ ] Run `python3 -m unittest scripts/test_run_stda_gxtb_color_validation.py -v` fresh.
- [ ] Validate every JSON file with `python3 -m json.tool`.
- [ ] Verify every structure/spectrum/CIE hash against the manifest.
- [ ] Confirm `git diff` contains no theory changes made in response to benchmark residuals.
- [ ] Commit the harness, frozen data, and report with the exact experimental outcome in the commit message body.


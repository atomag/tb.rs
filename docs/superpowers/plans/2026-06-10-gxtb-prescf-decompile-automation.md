# g-xTB Pre-SCF Decompile Automation Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build repeatable tooling to extract, decompile, preprocess, and generate Rust-reference artifacts for g-xTB pre-SCF state functions.

**Architecture:** Keep raw binary/decompiler output under `tmp/decomp/`. Use host-side archive extraction and manifest generation, Docker rev.ng for selected per-function C, host-side slice preprocessing, and generated Rust-reference stubs under `tmp/c2rust/` or `tmp/decomp/rust/`. Production Rust ports remain manual, safe, and tested against generated/decompiled references.

**Tech Stack:** Python 3 standard library, Rizin/binutils, rev.ng Docker container, host `c2rust` where C inputs are small enough, existing `scripts/preprocess_revng_gxtb_slice.py`.

---

### Task 1: Archive Object Extraction And Manifest

**Files:**
- Create: `scripts/gxtb_prescf_pipeline.py`
- Test: `scripts/test_gxtb_prescf_pipeline.py`
- Create: `tmp/decomp/revng/prescf/gxtb_x64_prescf_targets.tsv`

- [ ] Write tests for listing required archive members and parsing `nm` symbols.
- [ ] Implement object extraction using `/opt/homebrew/opt/llvm/bin/llvm-ar` when available, with `ar` as the secondary local tool.
- [ ] Implement manifest generation with columns `group`, `input`, `address`, `name`.
- [ ] Verify dry-run/list mode without invoking rev.ng.

### Task 2: Per-Function Decompile Driver

**Files:**
- Modify: `scripts/gxtb_prescf_pipeline.py`
- Generated output: `tmp/decomp/revng/prescf/per_function/`

- [ ] Add a `decompile` command that groups selected manifest rows by input object.
- [ ] Invoke rev.ng per target with one function per run by default.
- [ ] Convert `.ptml` to plain `.revng.c`.
- [ ] Keep labels deterministic: `<group>_<safe_name>`.

### Task 3: Slice And Rust Reference Generation

**Files:**
- Create: `scripts/generate_gxtb_rust_refs.py`
- Test: `scripts/test_generate_gxtb_rust_refs.py`
- Generated output: `tmp/decomp/rust/gxtb_prescf/`

- [ ] Read slice JSON reports from `scripts/preprocess_revng_gxtb_slice.py`.
- [ ] Emit Rust-reference files containing safe stubs and recognized formula functions only.
- [ ] Include source metadata pointing back to raw C and slice JSON.
- [ ] Do not emit production crate code from generated references.

### Task 4: Run First Pre-SCF Batch

**Targets:**
- EEQBC: `get_xvec`, `get_cmat_0d`, `get_amat_0d`, `update`, `get_eeqbc_charges`, `solve`
- CN/q-vSZP: `add_ncoord`, `get_qeff`, `get_qvszp_parameters`, `new_qvszp_basis`, `basis_update`, `get_coeffs`

- [ ] Start with small q-vSZP `get_qeff` and EEQBC `get_xvec` targets.
- [ ] If rev.ng OOMs on an object, switch that function to the Rizin/Ghidra route and still run the same slice/Rust-reference generator.
- [ ] Record artifacts and status in `docs/gxtb-implementation-tracker.md`.

### Task 5: Verification

- [ ] Run Python unit tests for the new scripts.
- [ ] Run the existing preprocessor unit tests.
- [ ] Run focused Rust tests touched by module wiring.
- [ ] Update docs with exact artifact paths and any blocked targets.

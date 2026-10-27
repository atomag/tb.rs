# g-xTB GPU physical stress repair — 2026-10-02

## Outcome

The production periodic WebGPU response now accumulates the physical strain derivatives of the implemented scalar energy. The final maintained library gate passes on Apple M4 Max: 230 resource-sensitive/GPU tests and 1137 complementary CPU tests, zero failures. The existing 13 resource-sensitive and 1 CPU opt-in tests remain ignored.

No installed Python module was replaced, and no commit, push, dependency installation, or repository cleanup was performed. Existing unrelated dirty changes were preserved. CPU physical-stress fixes were coordinated separately and are prerequisites of the CPU oracle used here.

## Production corrections

- `gxtb_direct_response.rs`: retain TB1/TB2/TB3 and AES virial records; remove the unrelated atomic-gradient-column contribution from final sigma
- `gxtb_direct_cn_response.rs`: retain internal pre/post and D4 CN strain contributions, including translated self images
- `gxtb_direct_d4_response.rs`: reduce pair and ATM virial records exactly once per record, independently of repeated endpoint IDs
- `gxtb_direct_anisotropy_response.rs`: select the existing physical image-strain mode and retain the H0 field virial. Integral response and field response are separate product-rule terms
- `gxtb_response_aes.wgsl`: variational mode differentiates reciprocal projections and the volume-dependent DD/SQ constants. Its tensor uses symmetric strain, matching the CPU variational owner. Full frozen-Cartesian affine mode and explicit historical mode remain distinct
- `disp/d4/mod.rs` and the response handoff: carry CN from the exact D4 scalar cache. The previous response mistakenly used the EN-weighted diagnostic CN in prepared state, while the D4S-rev scalar uses unweighted erf CN. This mismatch affected both C6 values and their CN response
- `gxtb_response_dense_lu.wgsl` and `gxtb_direct_descriptor_response.rs`: an explicitly validated KKT mode subtracts a common atomic RHS and restores it to the multiplier after the solve. For A=[B,1;1^T,0], this is the exact identity A(0,...,0,c)^T=(c,...,c,0)^T, also for A^T. Original matrix/RHS, pivot limits, residual normalization and residual threshold are unchanged; generic nonsymmetric LU remains supported

The current periodic exchange scalar is onsite-only in its explicit geometry dependence. Existing overlap, shell-charge and basis-response paths remain intact; no invented exchange virial was added.

## Numerical evidence

Independent kernel checks, with raw geometry and f64 energy finite differences:

- AES rank-resolved and mixed-rank affine/symmetric strain, Cartesian and CN derivatives: maximum absolute error 6.68e-10
- Variational AES CPU tensor agreement: 1.44e-9
- Directed TB3 energy/CN/self-image strain: 1.80e-10
- CN self-image strain: 1.78e-7
- H0 anisotropy field affine strain: 3.98e-8
- D4 pair and ATM derivative checks: 9.99e-8 and 2.73e-8
- Whole production wiring, including nonzero electronic moments, reset/recovery and cache replay: worst error 1.50e-6

Public API checks on supported restricted states:

| Cell | GPU/CPU energy error (Ha) | Gradient max error (Ha/bohr) | Deformation derivative max error (Ha) | GPU trace vs energy FD (Ha) |
| --- | ---: | ---: | ---: | ---: |
| Two-atom bcc Li | 1.42e-9 | 1.45e-9 | 2.07e-6 | <=5.39e-6 |
| LiC12 2x1x1, 26 atoms | 3.48e-6 | 5.36e-7 | 3.09e-6 | <=8.12e-6 |

Energy strain steps were 1e-4 and 5e-5. The Li cell has essentially zero atomic force but a nonzero virial, so the stress test cannot pass through the former gradient-column substitution. The primitive 13-atom LiC12 state has an odd electron count and is explicitly rejected by the restricted GPU SCF backend; doubling the cell supplies a supported even-electron test without changing that restriction.

The KKT cancellation regression was captured red before the fix: a constant transpose RHS produced charges of order 1e-8 and constraint-row relative residual 1, with status 32. After the exact gauge change, the constant case has residual 0 and perturbed cases are around 1e-7. Normal/transpose, nonsymmetric B, nonzero constraint, invalid KKT structure, singular/nonfinite rejection and recovery all pass.

## Maintained gate

Command: `python3 benchmarks/gxtb-fast-regression.py --profile release --cargo-config 'source.vendored-sources.directory="target/response-vendor"' --evidence target/gxtb-gpu-stress-20261002-fast-accepted.json`

- Final source rebuild: 25.44s; warm gate build: 0.069s
- Resource-sensitive serial gate: 16.77s, 230 passed, 13 ignored
- Complementary CPU gate: 0.34s, 1137 passed, 1 ignored
- Longest test: 7.871s, below the unchanged 8s limit
- Total gate: 17.65s; all original 30/55/30s phase limits retained
- `git diff --check` passed for the recorded files

The first cold WebGPU dependency build exceeded the 30s gate; it was localized to uncached dependencies, not counted as a passing build. Subsequent source builds completed below 30s. Test-harness repairs preserved numerical coverage: stale registry counts now include 192 entries/154 sources; mutable/readback KKT test buffers request the correct copy usages; the identical unperturbed 18-component H0 field audit runs once while both displaced-atom finite-difference cases remain.

These are bounded regression acceptance results, not a controlled production throughput benchmark.

## Provenance

- Repository: /Users/boyu/code/ctb.rs
- Git HEAD: ebaf8e737c5743a44f5537f625c31a1646d7fc92, with the existing dirty working tree
- Exact accepted test executable: target/release/build/tb/d7208e881ccb0c87/out/tb-d7208e881ccb0c87
- Executable SHA256: ff8d77e59d6dea12439b41af297e81eb34d178c727793249820fb738f0ad2c4c
- Gate JSON: target/gxtb-gpu-stress-20261002-fast-accepted.json
- Gate JSON SHA256: 38b852a43f2e73984176a367a6bbd4e511dda86fd420456637f2861a5b73c85d
- Source/binary manifest: target/gxtb-gpu-stress-20261002-provenance.json
- Manifest SHA256: 53ad7346fd80db759fc92c443dfb5ac21830b746831bc8da13215955383a75b8

Key execution receipts: initial focused kernels task_fa69d6c4d48b474c; KKT red task_5f86f03300eef094; KKT/wiring/Li green task_745af7b22ed9e75e; doubled-LiC12 task_2901722de06952db; final rebuild task_a4b50baf3711e333; accepted full gate task_79efddc5bbefbc04.

The separately staged Python module was built by the CPU integration owner. Its CPU public verification and installed-module status are reported separately; the native Rust/Metal results above should not be relabeled as installed-plugin GPU verification.

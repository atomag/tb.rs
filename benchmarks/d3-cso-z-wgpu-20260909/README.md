# D3 CSO/Z WebGPU validation — 2026-09-09

## Result

CSO and Z damping now execute in the existing GPU-resident molecular and periodic D3 graphs. The implementation is directly authored f32 WGSL and uses tagged simple-dftd3 v1.6.0 formulas (revision `6004cfd62ad2a248ad32167392bd08c674da6161`). No CPU dispersion fallback or intermediate readback is used.

On Apple M4 Max / Metal, periodic TiO2-192 with 25/50/25-Bohr CN/pair/ATM cutoffs passed direct comparison against the fresh v1.6.0 Fortran component references:

| Scheme | Metric | Energy rel | Gradient L2 rel | Gradient Linf rel | Virial L2 rel | Virial Linf rel |
|---|---|---:|---:|---:|---:|---:|
| PBE-CSO | GPU / Fortran | 1.70699e-7 | 8.29204e-6 | 2.86875e-5 | 1.75776e-7 | 1.96478e-7 |
| Z | GPU / Fortran | 1.17725e-7 | 1.59079e-5 | 3.34653e-5 | 1.99617e-7 | 2.13408e-7 |

Maximum absolute component errors were 3.01808e-9 Eh/bohr for the CSO gradient and 5.54469e-7 Eh for the CSO virial; Z was smaller in absolute terms. Both are well inside the established 1e-3 GPU acceptance threshold.

All eight tagged v1.6.0 named CSO presets (`BP`, `BLYP`, `PBE`, `B3LYP`, `TPSS`, `PBE0`, `PW6B95`, `B2PLYP`) passed molecular GPU/CPU hardware checks, including PW6B95's negative `a1`. Z is explicit-parameter only because tagged v1.6.0 contains no named Z records. The validation Z parameters are `s6=s8=s9=1`, `a1=200770`, `alp=14`.

## A100 residency and PCIe-sensitive timing

The exact current D3 source was transferred to the isolated Mango workspace and validated on an NVIDIA A100-PCIE-40GB, Vulkan, driver 580.178.04, PCI bus `0000:81:00.0`. GPU 0 reported 0% utilization immediately before the campaign; another idle context already held about 5.45 GiB on that device. The production WGSL and Rust source hashes matched the local tree before timing.

Periodic TiO2-192, 25/50/25-Bohr CN/pair/ATM cutoffs, milliseconds per full energy+gradient+virial evaluation:

| Scheme | D3-private resident buffers | External GPU positions/cell | Submit + CPU wait each eval | Full host readback each eval |
|---|---:|---:|---:|---:|
| PBE-CSO | 7.0805 | 7.1054 | 7.3597 | 7.3771 |
| Z | 7.0692 | 7.0939 | 7.3534 | 7.3798 |

`resident` encodes 32 complete D3 graphs into one command stream and synchronizes only after the batch. No result buffer is copied or mapped in the timed region. `external` feeds D3 from separate GPU-resident position and cell buffers through `encode_from_buffers`; the only added movement is device-to-device copying of the resident inputs. Its overhead is 0.35% for both CSO and Z. A CPU/GPU wait on every evaluation costs about 4.0%, while downloading the complete 6,224-byte D3 result every evaluation costs about 4.2-4.4% relative to the batched resident path.

This confirms the production path is fully GPU-resident after setup. `GpuPeriodicD3::encode` allocates no buffers, performs no host upload/readback, builds periodic neighbors on the GPU, and leaves energy/gradient/virial/CN/C6 data in device storage. `encode_from_buffers` accepts geometry and lattice produced by another GPU stage and adds only device copies. `update_geometry` remains the explicit host-upload convenience path and should not be used inside a fully resident SCF loop.

The A100 hardware test `hardware_periodic_gpu_producer_consumer` additionally passed a GPU producer -> D3 -> GPU consumer chain in one submission, with no intermediate CPU readback. Context creation is comparatively expensive on this discrete Vulkan stack: median values were about 356-362 ms; model/buffer initialization was about 8.3 ms. Persistent context/model reuse is therefore part of the intended integration contract.

Direct A100 GPU/Fortran TiO2-192 errors were also clean: PBE-CSO energy `7.34e-8`, gradient L2 `1.09e-5`, virial L2 `6.87e-8`; Z energy `8.99e-8`, gradient L2 `1.70e-5`, virial L2 `1.47e-6`. Raw four-round timings are in `a100-residency.json` and `a100-external.json`.

## WGSL design

The common pair kernel now returns three values: two-body energy factor, radial gradient factor, and the derivative of the complete pair energy with respect to C6. The third value is essential for Z because its damping denominator itself contains C6; it feeds the existing GPU CN chain-rule stage. Linear damping families simply return `-energy_factor` in that lane.

CSO evaluates `1/(r^6+r0^6)` using a common squared-distance scale instead of forming large sixth powers independently. Its logistic scale factor uses the existing stable sigmoid implementation. This mirrors the CPU algebra while keeping f32 intermediates bounded.

Z uses the already-uploaded zero-based first-occurrence species ID (`Atom.info.x`) and adds one for each atom, reproducing the CPU/source one-based species identity. Its sixth- and eighth-order denominators are normalized by `max(r^n, q_n)` before inversion, and the nonlinear dE/dC6 term is evaluated analytically.

The internal uniform now has an explicit `flags: vec4<u32>` field: `flags.x` is damping scheme 0..5 and `flags.y` is the periodic v1.2.1 Cartesian-compatibility flag. This grows the private uniform layout from 64 to 80 bytes and avoids encoding control state in floating-point parameter lanes. TiO2-192 persistent allocation increases by only 32 bytes (two config buffers), to 52,747,408 bytes.

Periodic construction selects source-version semantics automatically: the v1.2.1 families use `ReferenceV121`; CSO/Z use the corrected v1.6 energy-derivative ATM multiplicity. Explicit convention selection remains available.

## Validation

- Naga validates both molecular and combined periodic WGSL with optional capabilities disabled.
- Final WebGPU-enabled release library suite: 47 passed, 0 failed, 14 explicit hardware/performance tests ignored by the default run.
- Final molecular hardware test covers zero, modified-zero, optimized-power, all eight CSO presets, and explicit Z.
- Final periodic TiO2-192 hardware test compares CSO/Z against CPU f64 and directly against all 576 Fortran gradient components plus all nine virial components.
- Existing seven-fixture BJ periodic GPU/Fortran acceptance still passes after the uniform-layout change.
- The explicit periodic energy-derivative finite-difference/convention test still passes.
- Strict dftd3 Clippy passes with only the established baseline lint allowlist; doctest, rustfmt check, and `git diff --check` pass.

Relevant local MCP tasks: `task_68b54452f39df859` (WGSL validation), `task_ceca8a8e070f895d` (legacy BJ periodic acceptance), `task_addef4403f3a6454` (full suite), `task_dd2f7a7b1c6d64d4` (all CSO/Z molecular hardware), `task_acb43e063ed07869` (TiO2-192 direct CPU/Fortran hardware), `task_a4db17b43b587335` (explicit periodic convention), `task_0e1b115671a91817` (Clippy), `task_f09af3f27d09db16` (doctest), `task_c972ed82961b4f78` (final hashes/hygiene). Mango/A100 tasks: `task_5ae2425ec2cb0040` (direct CPU/Fortran accuracy), `task_6737c050c40609c6` (resident/latency/readback timing), `task_e76b0b1d00dde123` (external GPU-buffer timing), and `task_7b4b3f2c2d704326` (producer -> D3 -> consumer).

## Provenance

The A100 campaign was run from committed base HEAD `32ec126a1d93c1fdbd455d6446b4a068ac13fc3f` plus the exact current D3 working-tree snapshot. The transferred archive SHA-256 was `a6360ddc4fdc774f7c30b7a8edd3b1044e773de5646ab69efec35093e4898fc5`. The resident/latency/readback benchmark executable SHA-256 was `d380f17d4aff0da64a31d1660c6e28da2df7503b156ad570d2bc03e4a8ed26fa`; after adding the external-buffer benchmark mode, the rebuilt executable SHA-256 was `c453d56c5963a4f04fa5b7db0206e81f09d0a403897fbfe611111c06e447a0b5` and the harness source SHA-256 was `fbde076104c239d933fcd3225c6724d3f10b8821b0f020f96d7ec98966ddb77e`.

Final SHA-256:

- `crates/dftd3/src/webgpu/mod.rs`: `50b77cc239b8d837da22011580bb04970f778cbd46444249916e9df8c90f8432`
- `crates/dftd3/src/webgpu/periodic.rs`: `11d007f20b353fa57faf8f5efd753418cef5bb111d03b8b0ae0747586a04fe46`
- `crates/dftd3/src/webgpu/d3.wgsl`: `ac3592df1825e7e87d5cb727d14e9e056c332140a8f30bae3cd305555c637205`
- `crates/dftd3/src/webgpu/periodic.wgsl`: `e8866890729acdbf988789c879909d0588a8e9caf32dd09c58f1a9a58a989df5`
- CSO Fortran reference: `4395f03a59b4c3bc5b9d4c7b2e5b122fc4941bdefa1aa7f02968be1e0e75928b`
- Z Fortran reference: `6fee171cafb521ecb4bc78cdf3e6c3f05db5dee6707998b37a3e85c94d21190d`
- TiO2-192 input: `487d16c35eb2dbde515d2e7c8d6e1c00fbbfd4a860f7b0ce6b323b96021c8ecd`

Unrelated existing working-tree changes were not modified.

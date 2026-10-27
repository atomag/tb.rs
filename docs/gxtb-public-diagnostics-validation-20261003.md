# Staged public g-xTB diagnostics validation, 2026-10-03

## Outcome

The final isolated Python plugin passes 49 public diagnostics assertions across
CPU Li, GPU Li, and finite GPU caffeine. It also reproduces the complete prior
public CPU/GPU physical panel records exactly. This validates the new observational
API and preserves the tested physical behavior; it does not resolve the retained
LiC12/LiC6 SCF or GPU energy finite-difference limitations.

No installed plugin was replaced. No commit, push, cleanup, package upgrade, or
network dependency resolution was performed. Existing dirty repository changes
were preserved.

## Frozen producer and integration repairs

Plugin:
`/Users/boyu/code/ase.rs/target/gxtb-diagnostics-plugin-20261003/a0af7fc48f6e747e/atomli_tb.abi3.so`

SHA256: `a0af7fc48f6e747e2586575ecb766fc89dff29ed29c3ea550a099e9af309d213`.

The actual extension build exposed and repaired two integration omissions:

1. ASE's existing dirty Cargo.lock lacked the newly activated `serde` dependency
   under package `tb`. Its complete prior contents were preserved, and a guarded
   edit added exactly that one dependency line. No package versions or checksums
   changed. The subsequent `--locked` build verified the resulting lockfile.
2. The pinned PyO3 version supports `downcast_into`, not `cast_into`. The source
   owner corrected that one call in `py_calculators/electronic.rs`.

Final build command, in `/Users/boyu/code/ase.rs`:

```text
cargo build --offline --locked -j 1 --profile fast -p atomli-tb
```

Explicit environment overrides from the current documented extension build:

```text
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1
PYO3_BUILD_EXTENSION_MODULE=1
RUSTFLAGS=-C link-arg=-undefined -C link-arg=dynamic_lookup
```

This is a newly recorded producer, not a claim of bitwise reproduction of a
historical build environment. The final incremental command took 3.4897 s under
the unchanged 30 s build cap. Task: `task_3cc8b2becbb25bf3`.
The prior failed locked build and pinned-PyO3 compile are retained as separate
receipts, rather than overwritten or counted as passes.

The 9316 recorded Rust, WGSL, Cargo manifest/lock, and Cargo configuration file
hashes were identical before and after the final build. Source snapshot SHA256:
`b1d36470fd7373374b34271d88c73bbf2c7353c57de9f63c97bb51f08eaef5ae`.
Final ASE lockfile SHA256:
`0bbaa582402d78ccb30f54d247ac18eaa685b043699a307941ef12942327fb5f`.

## Public diagnostics coverage

The probe directly loads the pinned `.so` as `atomli_tb`, then uses the public
`atomli.Atoms` and `atomli.calculators.XTB` classes. It does not install the plugin
or call native-only SCF controls.

All three cases verify `None` before solving, including an explicit atoms
argument; repeated reads do not change the cached result. CPU returns `None`
after solving. Both GPU cases return the versioned dictionary, retain the same
solve generation across reads, identify the historical input Fock RMS and its
normalization, and return `None` for a mismatched geometry without altering the
original result or retained diagnostic dictionary.

GPU finite caffeine has `terminal=None`, as required for this small finite route
that has no physical terminal certificate. Its historical Fock RMS is 6.0203274e-6 Ha at macrocycle 14.

Public-default GPU Li has two terminal corrections at macrocycle 5. Its physical
checks report:

| Check | Value | Device limit |
|---|---:|---:|
| Occupation-block stationarity | 2.7036554e-6 Ha | f32(1.8e-5) Ha |
| Maximum absolute metric defect | 5.9754043e-8 | f32(1e-6) |
| Absolute electron-count error | 1.4519426e-7 electrons | f32(5e-5) electrons |

All three checks pass and include value, limit, passed, unit, and norm.
`canonical_residual=None` confirms that no orbital publication certificate is
fabricated by the read. Limits are checked against the exact promoted device
f32 values, not rounded decimal display text. The historical input Fock RMS is
1.5846870e-5 Ha; it is a separate quantity from the returned-state stationarity.

Public `XTB` has no tight-SCF option. Therefore the requested tight periodic
zero-correction case is not claimed as public Python coverage. Its absent metric
and electron-count semantics remain a separate native focused-regression check.
Exact native evidence is `ctb.rs/target/gpu-returned-contract-20261003/metadata-focused.json`,
case `periodic-tight`, from immutable binary SHA256
`c7dd81260e1833aea83174ef66efb1573ab041df5e019de82e4dc52afe9666f4`.
The explicitly selected ignored test
`scf::driver::resident_gpu::pbc_resident_tests::physical_stress_tests::resident_returned_state_contract_probe`
reports 37 macrocycles, zero corrections, `metric=None`, and
`electron_count=None`; the separate decoder regression explicitly asserts those
absence semantics. These are native receipts, not an extra public-Python run.
The public accessor checks do not claim direct GPU-dispatch telemetry coverage;
that invariant is checked by the native tests described in the API report.

Process durations: CPU diagnostics 0.6010 s, GPU Li 0.3151 s, GPU caffeine
0.7556 s. Each had an 8 s cap. All 49 assertions passed, without skips.

## Refreshed physical panel and limits

The existing `benchmarks/validate-atomli-gxtb-stress.py` ran unchanged with fresh
independent calculators for the center and each strained sample. CPU completed
in 2.2538 s and GPU in 3.1042 s, each below an 8 s cap. Every recorded phase
record compares exactly equal to the earlier pinned CPU `ba4024a7339d9349` and
GPU `78dd2f5343db54a0` producer checkpoints respectively.

For h = 1e-4, 5e-5, 1.25e-5, and 6.25e-6:

| Phase / device | Stress versus energy-FD error, GPa |
|---|---|
| Li CPU | 5.012285e-6 / 1.991018e-6 / 1.036819e-6 / 9.672648e-7 |
| Graphite CPU | 0.04422286 / 0.00029300 / 0.00030923 / 0.00031056 |
| Li GPU | 0.30996758 / 1.03068109 / 0.76225102 / 6.47975928 |
| Graphite GPU | 0.08463803 / 0.93155970 / 1.27700250 / 3.57208205 |

The GPU Li center and all eight fresh strains compute successfully; certificate
acceptance does not remove the displayed GPU energy-FD discrepancies.
CPU original LiC12 and LiC6 fixture centers still fail the 250-cycle cold SCF.
Their primitive odd-electron fixtures are explicitly unsupported by the restricted
GPU route. Standalone public D4 parity passes against the installed reference.
No phonon or thermal-accuracy admission is made. A zero diagnostic-process exit
records completion of these outcomes, not overall physical acceptance.

The unchanged stress script's older `get_scf_diagnostics()` property remains
unavailable for these methods; the new `get_gxtb_scf_diagnostics()` accessor is
validated separately above.

## Evidence and reproducibility

All files below are in
`/Users/boyu/code/ase.rs/target/gxtb-diagnostics-plugin-20261003/`:

- `manifest.json`, `build-final.json`, `sources-final-before.json`, and
  `sources-final-after.json`: exact producer and stable final source hashes
- `Cargo.lock.before-serde`, `lock-serde.patch`: preserved dirty lock and sole delta
- `build.json`, `build-locked.json`: retained pre-repair failures
- `validate-public-diagnostics.py`: full executable public API regression probe
- `diagnostics-{cpu,li,caffeine}.json` and corresponding `-run.json`: all assertions,
  returned dictionaries, exact commands, process results, and installed hashes
- `public-{cpu,gpu}-verification.json` and `public-{cpu,gpu}-run.json`: refreshed
  physical outcomes and exact commands
- `validation-run-summary.json`, `validation-summary.json`: process timings,
  count of assertions, prior-panel equality checks, and receipt hashes

The interpreter was the existing
`/Users/boyu/code/ase.rs/target/atomli-venv/bin/python`.
Fixtures: `/Users/boyu/code/qc.rs-evidence/battery-completion-20261002/fixtures.json`,
SHA256 `928a67cf329139557c99e77708f8004ba1b49ba2cc0fe7c3bf6de8694d989a29`.
The caffeine fixture was `ctb.rs/bench_data/caffeine.xyz`.
Validation task: `task_a91375a26896f8c2`; summary task: `task_3c51a901e1162384`.

Installed extension SHA256 was unchanged before and after every process:
`44981bb86502ee7f2de4744e17cae839fad456b7b084a775f968a589e3d75da8`.
CPU physical receipt SHA256:
`36919034b9d3f0c9b0c591dd061ca751dc34dde27bd578498869f1b3360fc085`.
GPU physical receipt SHA256:
`8ab2e5c1f76f1aa9aa0a71200af3f128b4c195d90fb962872bb177c5686eee62`.

See [API semantics](gxtb-resident-scf-diagnostics.md) and
[overall validation checkpoints](gxtb-final-public-validation-2026-10-02.md).

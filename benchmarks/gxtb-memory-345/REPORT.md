# Memory phases 3–5: implementation and measured acceptance

Repository: `~/code/ctb.rs`. Base Git revision: `88e76344bc42f1a05b42e78b93c6e107f71d603a`. The phase-2 source snapshot already contains the previously accepted host decoding, CPU DIIS, compact GPU records and packed GPU histories; phase 3 here denotes the remaining block-sparse integral pipeline. The measured source snapshot predates only a `#[cfg(test)]` assertion that pins the default eigensolver to SYGVD.

## Verdict

Phases 3, 4 and both parts of phase 5 are implemented in production paths. Actual allocation payloads meet the structural targets. The final maintained numerical/timing gate passes with unchanged limits. Adjacent-phase release comparisons cover 40 isolated processes and 448 complete energy/gradient calculations. Warm median changes range from -4.917% to +0.747%; small positive changes remain visible below. These measurements establish no reproducible material end-to-end slowdown in the tested cases. They provide no universal performance guarantee or statistical noninferiority bound.

## Default routing

The reduced representations are selected by normal production code. Phase 3 automatically creates integral tiles for sufficiently large sparse GPU integral support when the tiled payload saves at least 25%; small or high-occupancy cases retain the smaller/faster dense record layout. Phase 4 uses `ScfEigensolver::Sygvd` as the public default and the parallel unrestricted driver forks the prepared transform owner instead of rebuilding it. Periodic GFN2 construction creates the packed phase-5a pair operator directly. D4S-rev `update` creates phase-5b factors directly and clears the expanded reference-pair owners. `TB_MEMORY_LAYOUT` appears only in test/measurement code. Dense phase-4/5 constructions therefore remain reference or benchmark oracles rather than production switches.

## Actual memory payloads

MiB means 2^20 bytes. Phase-3/4 dimensions are atomic orbitals; phase-5 dimensions are atoms. Different owners and lifetimes must not be added into a whole-application peak.

| Owner | Dimension | Before MiB | After MiB | Saved MiB | Reduction |
|---|---:|---:|---:|---:|---:|
| Separated six-caffeine GPU integrals | 396 | 5.982056 | 1.418457 | 4.563599 | 76.288% |
| Synthetic sparse GPU integrals | 1024 | 40.000000 | 1.871147 | 38.128853 | 95.322% |
| Shared X and transpose matrices | 1024 | 48.000000 | 16.000000 | 32.000000 | 66.667% |
| Released Cholesky preparation matrices | 1024 | 24.000000 | 0.000000 | 24.000000 | 100.000% |
| Periodic GFN2 AES channels | 256 | 9.000000 | 3.764648 | 5.235352 | 58.171% |
| D4S-rev factors and charge parameters | 256 | 35.000000 | 1.507812 | 33.492188 | 95.692% |

Phase 3 stores 16-by-16 directed ten-component integral tiles. The measured size is 40*(256*active_tiles)+directory_bytes. For the real 396-AO separated cluster there are 145 live tiles and 2560 header bytes. The 1024-AO oracle has 190 tiles and 16440 header bytes. Dense six-caffeine geometry retains the 6,272,640-byte dense layout because tiling would not yield the required 25% storage margin. Small systems below 256 AOs also retain dense storage. The layout choice changes representation only. A conservative bound on the existing primitive integral cutoff controls support; no density or energy truncation was introduced. Dense overlap, Hamiltonian and solver matrices remain dense.

Phase 4 shares the immutable X/X-transpose preparation via Arc while keeping concurrent solve workspaces independent. At 1024 AOs the proposed transform saving is exactly 32 MiB. Releasing three setup-only Cholesky matrices removes another 24 MiB, giving 72 to 16 MiB for these measured owners. Geometry changes detach without copying the old matrices. Failed preparation invalidates the prepared state.

Phase 5a changes 144*a*a bytes of periodic AES channels into 60*a*(a+1) bytes. Each canonical atom pair stores SD[3], symmetric DD[6] and SQ[6], including self pairs. Pair inversion recovers odd SD and even DD/SQ. Ewald images, reciprocal contributions, self corrections and damping are retained. Production contractions consume packed records directly; explicit diagnostic consumers can materialize dense channels. The molecular five-scalar pair representation is unchanged.

Phase 5b constructs D4S-rev factors directly from species-compressed reference weights. The reference-pair tensor and expanded atom-coupled weight arrays are absent from normal preparation and SCF. Three double-precision atom-pair matrices are deliberately retained for the SCF kernel, C6 and its CN derivative, plus four charge parameters per atom: 24*a*a+32*a bytes. This is larger than a single 8*a*a SCF kernel and preserves efficient gradients/ATM evaluation. At 256 atoms with seven references, the measured old tensor-plus-weight payload is 35 MiB and the new retained factor payload is 1.5078125 MiB. Caller-thread construction allocation peak falls from 36,703,160 to 1,726,464 bytes. Explicit diagnostic source-window requests may still materialize their requested expanded data.

## Release end-to-end timing

Each row compares the previous phase against that phase, using immutable binaries, identical input hashes and TB_THREADS=4. The final phase-5 rows use the final production executable after adding the test-only force oracle. Every process performs one initial calculation plus eight warm calculations, except the small FeCl2 case with thirty warm calculations. Every warm calculation resets the electronic state, so it executes a full SCF; geometry/workspace preparation is reused. Requested gradient/stress construction is included. Compilation and JSON printing are excluded.

| Phase | Workload | AOs | Before warm ms | After warm ms | Change |
|---|---|---:|---:|---:|---:|
| 3 | g-xTB GPU caffeine energy | 66 | 45.6760 | 45.5613 | -0.251% |
| 3 | g-xTB GPU dense six-caffeine energy | 396 | 329.8430 | 331.0782 | +0.374% |
| 3 | g-xTB GPU separated six-caffeine energy | 396 | 313.7625 | 311.5281 | -0.712% |
| 4 | GFN2 periodic Fe3O4 energy | 172 | 168.1451 | 167.6804 | -0.276% |
| 4 | g-xTB unrestricted FeCl2 gradient | 27 | 2.0110 | 2.0260 | +0.747% |
| 5 | g-xTB CPU caffeine gradient | 66 | 17.6425 | 16.7751 | -4.917% |
| 5 | GFN2 periodic Fe3O4 gradient | 172 | 260.3937 | 258.2072 | -0.840% |
| 5 | GFN2 periodic Fe3O4 energy | 172 | 182.2228 | 181.9160 | -0.168% |
| 5 | g-xTB GPU caffeine energy | 66 | 45.6105 | 45.4532 | -0.345% |
| 5 | g-xTB GPU dense six-caffeine energy | 396 | 329.9354 | 329.9971 | +0.019% |

A negative change is faster. The 0.747% positive FeCl2 result is approximately 15 microseconds; an earlier reversed comparison measured -1.182% on the same case. Dense phase-3 GPU timing changed +0.374%, and the final phase-5 dense GPU case changed +0.019%. Raw process medians and within-run ranges are retained; no zero-regression threshold was invented.

### First-call cost and process RSS

First-call timings include method preparation and may include GPU pipeline startup. They are separated from warm SCF timings. GPU startup has outliers; the large first-call difference for phase-5 caffeine is not claimed as a method speedup.

| Phase | Case | Before first-call ms | After first-call ms | Before RSS MiB | After RSS MiB |
|---|---|---:|---:|---:|---:|
| 3 | gpu_caffeine | 89.774 | 87.630 | 45.539 | 45.328 |
| 3 | gpu_dense396 | 430.524 | 430.541 | 107.656 | 108.672 |
| 3 | gpu_sparse396 | 381.178 | 374.039 | 96.227 | 96.219 |
| 4 | gfn2_fe3o4 | 314.006 | 316.486 | 37.344 | 34.383 |
| 4 | gxtb_fecl2_grad | 3.928 | 3.713 | 13.367 | 13.352 |
| 5 | cpu_caffeine_grad | 28.421 | 27.316 | 16.492 | 16.398 |
| 5 | gfn2_bulk_grad | 452.140 | 446.226 | 38.961 | 41.484 |
| 5 | gfn2_fe3o4 | 329.820 | 327.251 | 34.672 | 37.117 |
| 5 | gpu_caffeine | 379.986 | 84.661 | 45.141 | 44.398 |
| 5 | gpu_dense396 | 441.576 | 422.185 | 106.133 | 100.055 |

Process RSS is the macOS high-water including setup, allocations outside the optimized owners and driver/runtime residency. Some end-to-end RSS values are flat or increase despite smaller individual payloads. These small cases therefore do not establish a corresponding percentage decrease in whole-calculation peak memory. The sparse-vs-dense oracle holds both representations for comparison; its process RSS is not an isolated before/after application measurement.

## Numerical acceptance

Phase-3 dense-versus-tiled tests compare producer outputs, directed multipoles, Fock, Mulliken populations and host decoding, including partial tiles and cutoff boundaries. The tested phase-3 end-to-end energies and cycle counts are identical. Phase-4 concurrent prepared-solver outputs match independent solves and verify overlap metric/residuals, geometry detachment and error handling. Tested end-to-end phase-4 energy/force/stress outputs are unchanged.

Phase-5 g-xTB caffeine energies are unchanged, with maximum force differences 4.64e-15 and stress differences 1.81e-14 in atomic units. The periodic GFN2 Fe3O4 case has a real default-SCF rounding sensitivity: energy changes by 7.70e-9 Hartree and maximum force by 6.08e-6 atomic units, with both calculations taking 60 cycles. An added independent original-dense-versus-packed full-gradient oracle tightens the test SCF thresholds from energy=1e-6,density=2e-5 to energy=1e-10,density=2e-8. The energy difference becomes zero and the maximum force difference contracts to 2.30e-9; both paths take 95 cycles. Production SCF thresholds remain unchanged. Algebraic storage equivalence does not imply bitwise identical SCF trajectories on every system.

Final maintained gate after pinning the default route: 1309 passed, zero failed, 14 ignored. Serial subset 54.874 s against 55 s, CPU subset 16.859 s against 30 s. Slowest serial test 7.749 s against 8 s. Timing headroom is narrow. Five public doctests and the separate algebra sharing oracle pass. The opt-in force oracle passes in release mode. Production release compilation and git diff --check pass. Release-test compilation reports existing unused-code warnings in unrelated test modules; they were left unchanged.

The original debug force-oracle attempt exceeded its 45-second budget and remains recorded. The same experiment was run successfully in optimized release mode without raising that budget. A preliminary seven-atom Fe3O4 gradient benchmark failed baseline SCF convergence after 400 cycles and is excluded from speed claims. The accepted periodic gradient case is the separate 28-atom supercell. Historical failed builds, timeouts and early timing outliers remain in raw evidence.

## Main implementation owners

`crates/tb/src/xtb/gxtb/backend/webgpu/integral_tiles.rs` and `integral_tiles_tests.rs`, finite/periodic integral producers, Fock/Mulliken consumers and their WGSL modules implement phase 3. `crates/algebra/src/lapack/sygvd.rs` and the SCF solver/driver wrappers implement phase 4. `crates/tb/src/coulomb/multipole_periodic_packed.rs` and `multipole.rs` implement phase 5a. `crates/tb/src/disp/d4/rev_factor.rs`, `mod.rs` and `runtime.rs` implement phase 5b. Equations and reference-code provenance are retained at the relevant implementation owners.

## Reproduction and provenance

Run from the repository root, choosing a new campaign name for each run. The harness refuses to overwrite existing evidence. Preserved executables are local workspace artifacts; source snapshots and their hashes are retained under var/memory-345.

```text
python3 benchmarks/gxtb-memory-345.py 3 gpu_sparse396 --campaign repeat-3 --repetitions 9
python3 benchmarks/gxtb-memory-345.py 4 gfn2_fe3o4 --campaign repeat-4 --repetitions 9
python3 benchmarks/gxtb-memory-345.py 5 cpu_caffeine_grad --campaign repeat-5 --repetitions 9 --binary-dir var/memory-345/continuation-final
```

Build with `cargo build --offline --config 'source.vendored-sources.directory="var/memory-123/vendor"' --release -p tb --features webgpu,serde_json --bin memory-phases-bench`. The offline vendor overlay is unchanged. Cargo.toml, Cargo.lock and .cargo/config.toml remain unchanged. The exact memory probe commands and environment variables are in the raw JSON records.

The final production executable SHA-256 is `112584fa7eff882abc9c597afd70a0fae716656963532a241ce5957e187b0c28`. `summary.json` contains exact byte counts, timings and numerical deltas. `manifest.json` pins source, build/input and executable hashes. `evidence.json.gz` includes raw per-phase measurements and all saved JSON campaigns, including preliminary failures. `implementation.patch` is relative to the saved phase-2 snapshot, separating this work from the earlier accepted memory changes. `final-source.zip` preserves the measured implementation and harness source.

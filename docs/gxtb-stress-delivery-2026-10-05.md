# g-xTB stress: root cause and repaired runtime delivery

## Result

The large CPU stress discrepancy in the October 5 battery probe came from an old installed TB extension. The physical strain-response repairs already existed in the current ctb.rs checkout and in an isolated October 3 plugin. The battery interpreter still loaded the pre-repair native library. This investigation verified the source, reproduced the installed failure, rebuilt the current plugin, and installed the verified result into the project virtual environment.

No new empirical correction, strain rescaling, tolerance relaxation, or duplicate Rust physics patch was introduced. The existing source fixes are described in [the original causal report](gxtb-stress-consistency-2026-10-02.md). The previously reported 13--53 GPa errors describe the old installed producer. They do not describe the present source checkout.

## Actual dependency and producer

The public path is `atomli.calculators.XTB -> atomli_tb -> ase::TbCalculator -> ctb.rs/crates/tb`. The ase.rs Cargo manifest aliases package `tb` as `tblite` and points to ctb.rs. The sibling tb.rs repository is outside this execution path.

The old installed extension SHA256 was:

    44981bb86502ee7f2de4744e17cae839fad456b7b084a775f968a589e3d75da8

The rebuilt and now installed extension SHA256 is:

    a0af7fc48f6e747e2586575ecb766fc89dff29ed29c3ea550a099e9af309d213

Both report Atomli 0.1.7. The package version alone cannot distinguish these builds.

Installation completed at 2026-10-05T08:19:36.647635+00:00, using the maintained `ase.rs/scripts/install-atomli-engine.py` atomic installer. The target is:

    /Users/boyu/code/ase.rs/target/atomli-venv/lib/python3.14/site-packages/atomli_tb/atomli_tb.abi3.so

The prior binary is backed up under `ase.rs-evidence/engine-installs/`. Hashes of the installed DFT and MLIP extensions, the Atomli core, and the TB package initializer are unchanged. The current plugin build completed successfully with all 1,131 recorded source-file hashes unchanged. It reproduced the already staged October 3 plugin hash exactly.

## Physical defects in the old strain path

The raw deformation derivative is Sigma_ab = dE/d epsilon_ab; physical stress is Sigma_ab/V. Cell vectors and Cartesian coordinates must undergo the same deformation, preserving fractional coordinates.

The old exchange writer copied atomic gradients into the 3-by-3 strain accumulator. This lost previously accumulated classical, TB, anisotropic electrostatic, and dispersion contributions and mixed Cartesian-gradient units with strain-derivative units. Current `crates/tb/src/xtb/singlepoint/final_derivatives.rs` preserves those accumulated contributions and retains exchange overlap and shell-potential response through their existing derivative paths. The historical writer remains isolated for binary audits.

The TB3 term also lacked translated pair virials and coordination-number lattice response. Its radial contribution requires the full displacement `r_i - r_j - T`. A self-image can contribute stress while its atomic force is zero. Current charge response uses `third_order_sigma`, including the coordination-number strain chain.

The H0 anisotropy descriptor had a separate missing geometry-dependent field response. Current periodic assembly includes its translated field strain derivative as well as the fixed-field integral response.

Reciprocal anisotropic electrostatics differentiated the Ewald kernel while omitting derivatives of projections such as k dot mu and k Q k. Reciprocal vectors transform with the inverse-transpose deformation. Current weighted and rank-resolved derivatives include these terms. Constant reciprocal zero-mode and vacuum-surface energies proportional to 1/V also contribute minus that energy to each diagonal strain component; these volume derivatives are present in the repaired source.

Six freshly executed native controls verify lithium fresh-SCF and tensor derivatives, graphite tensor derivatives, neutral and charged/polarized fixed-moment TB/AES derivatives, H0 field strain derivatives, and the TB3 self-image plus coordination chain. Every selected test passed within its eight-second execution limit.

## Same-fixture public verification

The retained four-phase fixture hash is `928a67cf329139557c99e77708f8004ba1b49ba2cc0fe7c3bf6de8694d989a29`. New validation uses a fresh calculator at the center and at every strained point. Strain h scales positions and cell by 1 +/- h; the denominator uses the center volume.

| Phase | h | Old reported stress-trace error, GPa | Repaired normal-import error, GPa |
| --- | ---: | ---: | ---: |
| BCC Li | 0.0001 | 13.18793465 | 0.000005012285 |
| BCC Li | 0.00005 | 13.18793767 | 0.000001991018 |
| Graphite | 0.0001 | 53.08019210 | 0.044222860 |
| Graphite | 0.00005 | 53.12417483 | 0.000292997 |

The lithium center energy remains -411.06373266803143 eV. At h=0.00005, its analytical trace changes from -0.20987785088588656 to -0.12756520580515088 eV/A^3; the energy derivative is -0.12756521823210737 eV/A^3. The original two-strain record reused its calculator; the new regression independently reproduces the old lithium failure with fresh calculators. The graphite comparison therefore includes a change in state initialization policy.

Graphite retains finite-step sensitivity: at h=0.0000125 and 0.00000625 its public errors are 0.000309234 and 0.000310563 GPa. The h=0.0001 result is retained as a failed coarse step. Tight native tensor tests pass separately; public default-SCF evidence is kept distinct.

Original primitive LiC12 and LiC6 cold calculations now explicitly fail SCF convergence after 250 iterations. Their old stresses and phonons are excluded from present physical acceptance. This remains a separate solver/state-selection task. GPU energy-strain accuracy and finite-temperature battery-voltage acceptance are outside this CPU repair gate.

## Regression and delivery changes

`atomli/tests/test_gxtb_periodic_stress.py` adds five public tests. They cover a nonzero-pressure two-atom cell, a skew cell with nonzero shear, seven symmetric strain directions, two strain amplitudes, energy-first/stress-first property requests, geometry-cache invalidation, and reset. Four cases fail with approximately 13 GPa errors on the old engine; all five pass with the repaired engine at the unchanged 0.0001 GPa limit.

The maintained `benchmarks/validate-atomli-gxtb-stress.py` now accepts mutually exclusive `--installed` and `--plugin` selections. `--expect-plugin-sha256` rejects an unexpected loaded native producer before physical calculations. Fresh installed and staged panels agree exactly. A wrong-hash test fails before fixture calculation or output creation.

Verification totals are six focused native tests, 31 normal-import public tests (five stress and 26 GFN2/D4 checks), and three validator-path controls. Test-process exit zero is kept distinct from the per-phase blocked LiC12/LiC6 outcomes.

## Temperature correction to the earlier interpretation

`crates/tb/src/xtb/singlepoint/options.rs` resolves the method-default electronic temperature to zero for g-xTB and 300 K for GFN2. The public g-xTB constructor selects that method default. Thus identical E and F at this g-xTB setting is expected; it does not demonstrate a missing finite-temperature entropy implementation. The previous blanket statement that both methods used 300 K occupations was incorrect. The public controls needed to request a matched 293.15 K electronic calculation remain a separate interface issue.

## Evidence and continuation

Build, installation, source snapshots, public red/green tests, and compatibility results are under `ase.rs-evidence/gxtb-stress-fix-20261005/`. The installer backup and receipt are under `ase.rs-evidence/engine-installs/`. Native test build and component logs are under `ctb.rs/benchmarks/gxtb-stress-consistency-20261005/`. The installed four-phase panel and producer-guard checks are under `qc.rs-evidence/gxtb-stress-fix-20261005/`.

New Python processes in the project virtual environment load the repaired engine. Existing processes can retain the previously loaded extension and must be restarted before new comparisons. Retain old results and caches with their original hashes; never relabel them as results from the new producer. No commit, push, or cache deletion was performed.

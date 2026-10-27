# g-xTB shell-repair integration checkpoint, 2026-10-02

## Reviewed diagnostics and staged public checkpoint, 2026-10-03 02:50 UTC

The optional Rust and Python g-xTB diagnostics accessors now distinguish historical intercycle Fock RMS/latch status from current terminal orbital, metric, population, and canonical checks. Each carries its actual threshold and evaluation status; unevaluated checks are absent. They preserve solver behavior and existing constructible result structs. Python only reads a matching cached calculation and never starts SCF. Readback is 64/112 bytes of scalar payload plus synchronization, with no dense AO transfer. Four finite/periodic default/tight controls did not reproduce GPU false acceptance; exact high-f32 operator equality is not a physical accuracy guarantee. No requested tolerance was relaxed.

Exact-source review, six focused native cases, ordinary default/no-default Rust feature checks, and the actual staged ASE/PyO3 build passed. The newly staged plugin SHA256 is `a0af7fc48f6e747e2586575ecb766fc89dff29ed29c3ea550a099e9af309d213`; 49 public API assertions passed. Public CPU/GPU phase records exactly match their earlier numerical checkpoints, including the unresolved GPU energy-FD precision limits and unqualified cold LiC12/LiC6 fixtures. Public tight-threshold controls are unavailable, so the tight/zero-correction case is covered only by the native test. Installed plugin remains unchanged. See [public validation](gxtb-public-diagnostics-validation-20261003.md).

Final maintained gate: 1429 listed; 244 resource-sensitive/GPU passed, 1 known restricted LiC12 cold-SCF failure, 17 ignored; 1166 CPU passed, 0 failed, 1 ignored. Resource run 17.30 s, CPU run 1.42 s, slowest passing test 7.41 s. Cached build verification took 0.076 s; this same immutable producer's fresh build took 25.94 s. All original caps remain unchanged. Recorded source hashes were stable. This is a partial gate, not physical LiC12 acceptance.

Immutable producer: `target/gxtb-diagnostics-final-20261003/c7dd81260e1833ae/tb-tests`, SHA256 `c7dd81260e1833aea83174ef66efb1573ab041df5e019de82e4dc52afe9666f4`. Gate: `target/gxtb-diagnostics-final-regression-20261003.json`, SHA256 `e6075b64e9218f528657a23eefd846ec3d8c4c905425406162bc377f489e5f3d`. Source snapshot and adjacent manifest are retained; tasks `task_8743858c868eca78`, `task_93476590a09a0210`.

The next useful battery experiment is independent qualification of graphite, an even-formula LiC6 cell, and bulk Li under consistent model/settings, followed by the average endmember insertion voltage. That does not establish the LiC12 staging plateau. Preserve branch/occupation identity and fresh-restart consistency, then validate derivatives before phonons. Do not reuse falsely accepted or nonconverged states; keep added strict projector diagnostics distinct from the public stopping contract.

## Returned-state guard checkpoint, 2026-10-03 02:19 UTC

A fresh ordinary CPU-f64 restart exposed a real output-generation bug: reported convergence used the previous input-map Fock residual (1.18824e-9), while the returned density's full physical Fock differed from its solved mixed operator by 1.31094e-7, exceeding the requested 1e-8 limit. Energy already matched the returned density. The independently reviewed candidate-only guard now checks that returned state at the same threshold; the three-cycle reproducer correctly reports nonconvergence. Historical input residual still controls internal solver policy. Explicit scope excludes orbital optimizers, level shifts, resident GPU, and other unproven generation owners.

Focused final-source tests passed: red-to-green reproducer, bitwise four-plus-four-cycle continuation/cache parity, and 266 available host tests. See [solver report](gxtb-lic12-scf-diagnosis-20261002.md) and its returned-guard manifest. No force/stress stencil was run from the previously false center.

The maintained gate lists 1426 tests: 242 resource-sensitive/GPU passed, 1 known restricted-LiC12 cold-SCF failure, 16 ignored; 1166 CPU passed, 0 failed, 1 ignored. Build 26.64 s, resource run 16.96 s, CPU run 1.44 s, slowest passing test 7.46 s. Original limits remain unchanged. Recorded Rust, WGSL, and Cargo input hashes stayed unchanged during the run. This remains a partial gate because LiC12 physical convergence is unresolved.

Immutable producer: `target/gxtb-returned-guard-final-20261003/07084640570ba366/tb-tests`, SHA256 `07084640570ba3667e16a9c467380d1a6b1e2fea8aac1105d5768862cbe6bbea`. Gate: `target/gxtb-returned-guard-final-regression-20261003.json`, SHA256 `ecd33a585de2d66981bad444aed1085fac719c93efb71e5a11595899b0a63f73`. Source snapshot and adjacent manifest are retained. Tasks `task_14103b555347e152`, `task_638f74276a79a23c`.

A separate GPU contract audit is ongoing: historical DIIS residual reporting and current-state orbital certification are different quantities. This CPU fix makes no claim about the GPU requested-accuracy contract.

## Previous exact-group native checkpoint, 2026-10-03 01:53 UTC

After the independently tested exact-occupation canonicalization grouping fix, the maintained gate lists 1424 tests: 241 resource-sensitive/GPU passed, 1 known restricted-LiC12 cold-SCF failure, 16 ignored; 1165 CPU passed, 0 failed, 1 ignored. Build 25.53 s, resource run 16.96 s, CPU run 1.43 s, slowest passing test 7.47 s. All limits are unchanged and sources remained stable throughout execution. Grouping repair preserves exact-equal gauge blocks and prevents rotations of nearly equal but unequal occupations; the retained LiC12 root already had exact groups, so this does not explain or resolve its remaining precision boundary.

Immutable producer: `target/gxtb-exact-groups-final-20261003/ad761bb716b852c7/tb-tests`, SHA256 `ad761bb716b852c738f53cdc7fac41984b83db3bea2f36ab343de4ddda7d9449`. Gate: `target/gxtb-exact-groups-final-regression-20261003.json`, SHA256 `49c6b27b207cbd1eb4e330e28a288d5cb4097c70699085b2d0764e95d8658fc0`; source snapshot and adjacent manifest are retained. Task `task_6dd7cbc7f601f7be`.

## Previous reviewed native checkpoint, 2026-10-03 01:32 UTC

The maintained gate after the reviewed actual-density energy-difference implementation lists 1422 tests: 241 resource-sensitive/GPU passed, 1 failed, 16 ignored; 1163 CPU passed, 0 failed, 1 ignored. The only failed test remains `periodic_resident_lic12_closed_shell_stress_matches_cpu_and_energy_fd`, because its restricted cold SCF does not converge. This is a partial gate, not overall acceptance. Build 26.16 s, resource run 17.04 s, CPU run 1.45 s, slowest passing test 7.50 s; all original limits remain unchanged. No source changed during the build/run.

Immutable binary: `target/gxtb-final-reviewed-20261003/5d609a971cb1ea2e/tb-tests`, SHA256 `5d609a971cb1ea2e719cb6da25d14d4f71784cfa1f1d8c4589f1d1d6af06fcc8`. Evidence: `target/gxtb-final-reviewed-regression-20261003.json`, `target/gxtb-final-reviewed-sources-20261003.json`, and adjacent binary `manifest.json`. Tasks: `task_93a5a6f5ff49ebee`, `task_5e1467a3392dd2d4`.

The unrestricted CPU LiC12 experiment remains below physical acceptance after the latest bounded recheck. Its small commutator does not imply the separate projector certificate because the frontier gap is approximately 1.44e-5 Ha. Public full-Fock RMS, explicit TRAH gradient, and added diagnostic projector tolerances are distinct; none was relaxed. See [complete solver evidence](gxtb-lic12-scf-diagnosis-20261002.md). The plugin below predates the later opt-in CPU energy-difference implementation; its public-default GPU validation is preserved as its own exact producer checkpoint.

## Updated public checkpoint, 2026-10-03 00:43 UTC

The actual isolated Python GPU producer now computes the Li center and all eight fresh strain samples without certificate rejection. It uses the stable orthogonal-coordinate correction and two bounded physical polar passes, with unchanged certificate tolerances and 16-correction cap. This closes the previously reproduced public Li certificate failure for the tested panel; it does not establish energy-derivative or thermal accuracy.

New plugin: `/Users/boyu/code/ase.rs/target/gxtb-validated-plugin-20261003/78dd2f5343db54a0/atomli_tb.abi3.so`, SHA256 `78dd2f5343db54a0d5ffe81ccea70d1001957c87ff49cd933385a73502709f85`. Build task `task_d484a3628bf0f20d` took 10.93 s with no source changes during the build. Public test task `task_de914f380cd4df84` completed in 3.49 s. Raw evidence is `ase.rs/target/gxtb-validated-plugin-20261003/public-gpu-verification.json`; the installed plugin was not replaced.

The energy-FD mismatch remains explicit. At h=1e-4, 5e-5, 1.25e-5 and 6.25e-6, Li mismatch is 0.310, 1.031, 0.762 and 6.480 GPa; graphite is 0.0846, 0.932, 1.277 and 3.572 GPa. GPU total energy already uses a split high/low reconstruction, so these errors cannot be assigned solely to a final scalar f32 cast. Component/operator precision is under investigation. Primitive odd-electron LiC12 and LiC6 remain explicitly unsupported by the restricted GPU route.

A separate fresh tight-CPU Li failure was traced to exactly duplicated Fock-DIIS history. Its exact constrained quotient repair passes both +/-1e-4 and +/-5e-5 CPU stencils at unchanged criteria, with strain derivative errors 4.82e-8 and 1.90e-8 Ha. See [CPU DIIS repair](../plans/gxtb-tight-li-diis-2026-10-03.md). The following older records remain historical producer checkpoints.

## Historical status at 2026-10-02 22:40 UTC

The shell-support repair passes its focused CPU scalar, cache/rebuild, and saved-LiC6 derivative gates. The final native WebGPU gate remains partial because doubled LiC12 cold SCF does not converge. The rebuilt public Python plugin additionally exposes a fresh compressed-Li GPU terminal-certificate failure. Physical phonon/thermal admission remains closed.

## Native Metal/CPU gate

Task `task_38ee11135adfd2df`, built in 25.813 s within the unchanged 30 s limit:
- 234 resource-sensitive tests passed, 1 failed, 13 ignored (16.261 s)
- 1148 complementary CPU tests passed, 0 failed, 1 ignored (0.338 s)
- Longest passing test 7.422 s, below unchanged 8 s gate
- Sole failure: doubled LiC12 cold SCF; CPU failed 250 cycles, GPU refused unconverged response

Immutable binary: `target/gxtb-shell-final-20261002/5fb516cad60e3995/tb-tests`
SHA256: `5fb516cad60e39957139d1d548d7969c7a623693fd3ab389a36bea3e7d82584e`.
Evidence: `target/gxtb-shell-final-regression-20261002.json` and adjacent binary manifest.
The source snapshot is `target/gxtb-shell-final-sources-20261002.json`. Only the ignored `diagnostic-tests` LiC12 probe changed during execution; that feature was disabled in this WebGPU gate. No production source changed.

## Isolated public Python plugin

Built with the documented PyO3 extension environment, fast profile, one job, no install, in 22.019 s. Source hashes were stable throughout the build.

Plugin: `/Users/boyu/code/ase.rs/target/gxtb-final-plugin-20261002/ba4024a7339d9349/atomli_tb.abi3.so`
SHA256: `ba4024a7339d934980e63457e569ba485cf533ff4355ddef62513e44f7a0644d`.
Build task: `task_072c66a6a8bf67b4`.
Probe: `benchmarks/validate-atomli-gxtb-stress.py`, with fresh independent calculators for center and each strained sample. `--device` selects CPU or GPU explicitly; CPU remains default.

### CPU public-default results

Task `task_99410289ad9237dd`, raw `ase.rs/target/gxtb-final-plugin-20261002/public-cpu-verification.json`:
- Li strain stress mismatch ranges 5.0123e-6 to 9.6726e-7 GPa for h=1e-4 through 6.25e-6
- Graphite mismatch 0.04422 GPa at h=1e-4, then approximately 0.000293 to 0.000311 GPa at smaller steps
- Original LiC12 and LiC6 fixture centers fail the 250-cycle cold SCF and are explicitly blocked
- Public standalone D4 parity against the installed reference passes
- Installed engine hashes unchanged

These original fixture geometries differ from the saved LiC6 path geometry that passes the repaired native cold/restart regression. Public default controls do not expose the tight native SCF/restart controls; the two tests are not interchangeable.

### Actual public GPU results

Task `task_89255d9b2ca08f73`, raw `ase.rs/target/gxtb-final-plugin-20261002/public-gpu-verification.json`:
- Unstrained Li center computes energy, forces and stress; first compressed h=1e-4 sample fails its terminal certificate after 6 cycles
- Flags `[1,16,0,3]`, residuals `[6.688587e-5,3.5239707e-5,0,1]`; this new discrepancy is under targeted investigation
- Graphite fresh-calculator strain mismatch is 0.08464, 0.93156, 1.27700 and 3.57208 GPa as h shrinks. This does not establish a converged derivative or phonon accuracy; floating-point/scf errors are amplified by the small finite-difference denominator, but the owner is not yet proven
- Primitive LiC12 and LiC6 explicitly reject restricted closed-shell GPU admission because their electronic states are unsupported by that route
- Installed engine remains unchanged

A successful diagnostic-process exit records all phase outcomes; it is not a numerical acceptance result. No CPU fallback, threshold relaxation or successful-thermal claim is made.

## Remaining work

Diagnose fresh public Li GPU certificate failure against native controls; retain graphite finite-difference noise and default-SCF limitations. Doubled LiC12 solver robustness is separately tested with full energy/Fock and orbital-derivative gates. No installed plugin replacement, commit or push occurred.

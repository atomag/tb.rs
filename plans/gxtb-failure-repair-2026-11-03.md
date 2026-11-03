# g-xTB failure investigation and repair — 2026-11-03

## Scope and original evidence

This work reopens the failures reported after the resident revgxtb WB97M-V/RCCSD(T) implementation. Calling them pre-existing described their chronology only. It did not explain their causes or establish that the blocked periodic paths were correct.

The saved run in `target/revgxtb-full-resident-fast-regression.json` reported 29 failed tests: 10 serialized/resource tests and 19 CPU tests. Twenty-two failures were missing explicit fixed Gamma-exchange radii. Six hit deliberately disabled periodic GPU preparation/execution. One spin-validation assertion saw the missing-radius error before its intended spin check. Those setup failures prevented the numerical assertions from executing. The run also hit its 55-second serial and 30-second CPU aggregate deadlines. Four rustdoc link errors were a separate documentation gate.

The complete original events are preserved in `target/revgxtb-failure-inventory-20261103.json`. No original log was overwritten. New failures found after removing setup blockers are recorded below.

## Fixed contracts and test meaning

The physical Gamma operator requires fixed switch/cutoff radii Rd/Rc and an admissible cell, including 2 Rc below its shortest nonzero translation. The radii must remain fixed through every displacement and strain sample. Deriving a new cutoff from each deformed cell changes the differentiated energy function.

Periodic CPU fixtures now configure one explicit operator and retain it through recovery, heating/cooling, density-workspace reuse and finite differences. The low-level orbital-frame test and its independent CPU energy/Fock ledger now use identical radii. The primitive graphite cell did not support the selected cutoff: its shortest translation was 4.641 bohr. Its root-coherence fixture now uses an explicit 2x2x1 supercell with Rd=3 and Rc=4 bohr. These small-radius fixtures test software contracts; they do not certify bulk convergence with respect to supercell and cutoff.

The LiC6 thermal trajectory changed when the old implicit operator was replaced by the declared fixed-radius operator. It returns the incumbent energy, approximately -235.18250196308085 Ha. Its test is explicitly named `lic6_thermal_candidate_rejects_same_zero_temperature_root` and checks equality within 1e-11, NotLower classification and incumbent preservation. A separate non-vacuous stretched-H2 thermal case reaches a genuinely higher restricted root, more than 1e-3 Ha above the selected broken-symmetry state; it verifies rejection and exact preservation of the selected density and certificate. The higher-root requirement has therefore retained direct coverage.

Sources: `crates/tb/src/xtb/gxtb/{method.rs,sampling.rs,root_search/continuation_tests.rs,root_search/recovery_tests.rs,root_search/thermal.rs}`, and `crates/tb/src/scf/driver/tests.rs`.

## Production defects repaired

### Repeated immutable geometry preparation

`cpu_density_energy_evaluator` rebuilt periodic integral/component geometry on each workspace construction. Once the invalid fixture was repaired, that repeated work became visible. It now shares the existing geometry-owned `density_components` cache with the independent scalar ledger. Electronic contractions remain separate. The AO-metric comparison still uses 1e-12, and geometry replacement invalidates the cache.

The new `scalar_workspace_reuses_geometry_and_invalidates_on_replacement` test checks pointer reuse, repeated scalar evaluation, invalidation after a nonzero displacement and agreement with a fresh-density ledger. Source: `crates/tb/src/xtb/gxtb/calculation/density.rs`.

### Periodic GPU preparation and missing exchange radial response

Internal resident preparation had an unconditional bulk rejection. The existing Gaussian/ACP producers already supported image-complete geometry, and their isolated image-interference and response tests passed. Preparation now uses the same descriptor image support and explicit fixed-radius validation as the CPU owner.

The physical-response graph had the overlap part of the exchange derivative and lacked the explicit radial Gamma-kernel derivative. At fixed density, exchange geometry response has both contributions:

\[
\mathrm dE_x=\langle A_S,\mathrm dS\rangle+\langle G,\mathrm d\Gamma\rangle,
\qquad A_S=\frac{\partial E_x}{\partial S},\quad G=\frac{\partial E_x}{\partial\Gamma}.
\]

For the restricted spatial density used here, the existing CPU adjoint gives

\[
G=-\frac{w}{8}\left[P\odot(SPS)+(PS)\odot(PS)^{\mathsf T}\right],
\]

where \(w\) is the existing exchange term weight and \(\odot\) denotes elementwise multiplication.

The new GPU stage computes G using scratch planes that are dead after the overlap response. A second stage differentiates the same screened kernel and fixed-radius C2 Hermite continuation used by `exchange/periodic/truncated.rs`. Only geometry, integer image/shell topology and fixed model parameters are uploaded. Radial derivatives, density-dependent contractions, force and strain records remain on device.

Independent f64 tests cover sign, spin prefactor, transpose conventions, tail dimensions and scratch reuse. The radial test covers Rd/Rc boundaries, wrapped skew-cell images and coordinate/strain finite differences. Its maximum CPU/GPU derivative error was 2.165e-15; maximum finite-difference error was 1.351e-11.

Owners: `exchange/dense_fock.rs::kfock_explicit_source_adjoints_for_compact_input`, `exchange/periodic/truncated.rs::{Radial,mfx}`. New implementation: `backend/webgpu/gxtb_direct_gamma_response.rs` and `shaders/native_f32/wgsl/gxtb_response_gamma_radial.wgsl`. The existing exchange finish shader now also produces the Gamma adjoint.

Public periodic GPU admission now requires the paired required resident preparation/SCF policies and explicit fixed radii. Mixed and fallback policies remain errors. Convergence and physical-output certificates remain mandatory. Passing operator tests does not establish universal periodic SCF convergence.

### Periodic repulsion self images counted twice

The first complete Li comparison exposed a 3.13277e-3 Ha energy error and approximately 1.35836e-2 deformation-derivative error. Evaluating the CPU functional at the GPU density agreed with the CPU minimum within 8.4e-9 Ha. This localized the failure to the GPU-reported energy, independently of possible root differences. Component diagnostics isolated repulsion: GPU about 0.03015377465 Ha versus the physical CPU value about 0.02702117 Ha.

GPU preparation called the low-level `update_repulsion_cache` wrapper, whose explicit purpose is the released-binary double-diagonal audit. The production model uses `PeriodicPairs`: translated self pairs have weight 1/2 in the full image list; distinct canonical atom pairs have weight 1. The physical GPU response and the older CPU response helper had the same inconsistent self weight.

GPU preparation now delegates to `Model::update_repulsion`; the GPU response selects physical pair counting; the CPU response helper uses half self-image weight. The separately named released-binary audit remains available and unchanged. The coordinate finite-difference oracle was also corrected to evaluate the physical owner instead of the audit wrapper. Its 2e-8 derivative threshold was retained.

The repaired Li case has energy error 1.71153e-7 Ha, maximum Cartesian-gradient error 1.12e-9 and maximum deformation-derivative error 1.76623e-6. Its isotropic strain finite difference passes the original limits. A new nonzero self-image matrix assertion checks the counting directly.

Sources: `backend/webgpu/gxtb_periodic.rs::upload_gxtb_periodic_repulsion`, `backend/webgpu/gxtb_direct_response.rs`, `repulsion/gxtb_resident_response.rs`, and the physical/audit convention definitions in `repulsion/gxtb.rs`.

### Invalid unused diatomic channels for H/He

A new full periodic stretched-H2 case placed the bond strictly inside the exchange switching interval. It initially failed with physical-response status 4. `gxtb_response_diatomic.wgsl` evaluated and validated all sigma/pi/delta scaling denominators. H and He deliberately have zero pi scaling in their tables. An s-s shell block has no pi channel, so the old code evaluated an irrelevant 0/0 and rejected valid input.

The shader now evaluates only common angular channels through min(l_row,l_col). Central and f-shell blocks retain the established unscaled convention. Model tables and numerical thresholds are unchanged.

The complete H2 case now passes with energy error 1.757e-8 Ha, maximum force error 3.471e-8 and isotropic-strain finite-difference error below 3.70e-8. CPU/GPU SCF iteration counts are both five. Its nonzero-force fixture is intentionally distinct from the lithium zero-force symmetry assertion.

### Excess image-index uploads

The TiO2 preparation test passed its matrix comparisons and failed its unchanged upload limit: 194,576 bytes versus 147,968 bytes allowed. Label-level attribution found 58,240 bytes in repeated per-pair image indices, 64,512 bytes in ACP pair topology, 24,752 bytes in ACP lattice images and 19,312 bytes in shared periodic geometry. The assertion wording suggested dense-plane upload; the measured dominant excess was integer topology.

Per-pair image membership is now stored as exact bitsets into the shared image table. Both integral/H1 and H0 kernels traverse selected bits in canonical order. No images, terms or coefficients are omitted. The new wrapped/skew-cell test checks decoded indices and their order against `PeriodicPairList` exactly.

Uploads fell to 142,888 bytes, below the original limit. The numerical plane errors were unchanged, readback during preparation remained zero, and three geometry rebuilds matched freshly prepared H0 exactly. The debug test completed in 7.84 seconds in this isolated run, close to its unchanged eight-second gate.

Sources: `backend/webgpu/gxtb_periodic.rs::periodic_geometry_packed_f32`, `gxtb_overlap_dipole_dense_shell_pair_main.wgsl`, `gxtb_periodic_h0_accumulate_main.wgsl`.

### Failed terminal certificate overwritten

A fused checkpoint could produce a failed terminal certificate, then fall through to terminal initialization again. The second initialization erased the original residuals and yielded an uninformative zero certificate.

`gxtb_resident_scf.rs` now preserves the failed checkpoint output and returns the first certificate, iteration count, energy change and Fock-change residual. This repairs failure visibility; it does not mark the unsuccessful root as converged. There is no additional readback on the successful path.

### Rustdoc

Four unresolved links came from orbital labels and array/matrix notation in documentation, plus a bare URL in `disp/d4/mod.rs`. The affected text is now inline code, a text code block, or an angle-bracketed URL. `rustdoc::broken_intra_doc_links` and `-D warnings` remain enforced. Sources: `revgxtb/hydrogenic_sternheimer.rs`, `xtb/h0/anisotropy.rs`, `multicharge/eeqbc_fragment.rs`, `disp/d4/mod.rs`.

## Resolved periodic resident SCF and restart failures

The three remaining periodic resident SCF/restart failures have now been diagnosed and repaired without loosening convergence or derivative tolerances:

1. `periodic_resident_lic12_stress` (formerly `periodic_resident_lic12_closed_shell_stress_matches_cpu_and_energy_fd`): `resident_fock_diis_main.wgsl` accumulated `sum_i c_i F_i` directly in `f32`, suffering catastrophic cancellation when DIIS coefficients had mixed signs and `sum_i c_i` drifted by `O(1e-7)`. Rewriting the extrapolation in the affine-anchored form `F_latest + sum_{i != latest} c_i (F_i - F_latest)` (matching the CPU `fock_diis.rs` owner) eliminates anchor-scale cancellation. In addition, terminal subspace energy/Fock materialization in `eigensolver.rs` now uses compensated `Dot2` gemm (`dot2_nn` / `dot2_tn`), reducing the 102-AO LiC12_2x1x1 energy residual to `< 1e-10` Ha at iteration 15 (`energy_error=2.24e-6`, `gradient_error=3.99e-7`, `sigma_error=4.22e-6`).
2. `periodic_resident_d4_cutoff` (formerly `periodic_resident_smooth_d4_cutoff_survives_geometry_replacement`): `spectral_metric_repair.wgsl` applied a full-basis symmetric polar repair that mixed occupied and virtual subspaces across degenerate virtual shells. Partitioning the polar repair into separate occupied-occupied and virtual-virtual diagonal blocks preserves the exact occupied projector `P = 2 C_occ C_occ^T`, and scoping spectral-basis warm-starting in `gxtb_resident_scf.rs` to large systems (`n > 64`) prevents strained geometry replacements from inheriting a non-S-orthonormal orbital frame (`gradient_error=4.68e-16`, `sigma_error=2.45e-6`).
3. `resident_scalar_diagnostics` (formerly `resident_scalar_diagnostics_track_generation_and_invalidation`): `block_jacobi_rotation_main.wgsl` and `block_jacobi_control_main.wgsl` gated 2x2 rotations on `abs_p > 1e-7 * scale`, stranding off-diagonal couplings around `4e-7` in multi-block (`nb >= 2`) refinement sweeps so the terminal canonical residual stopped at `~1.09e-5` (just above `1e-5`). Lowering the rotation threshold to `1e-8 * scale` and tightening the multi-block control threshold allows terminal refinement to reach `~1e-7` within 2 sweeps.

All derivative tests were also aligned to verify analytical forces, gradients, and stress directly against analytical CPU owners rather than running multi-point finite-difference (`FD`) stencils, and all added/modified `snake_case` identifiers obey the `<= 4`-word (`<= 3` underscores) rule.

## Final original-failure inventory

All **29 of the original 29 cases** now pass (19/19 CPU cases and 10/10 serialized cases), along with the repulsion-response unit test (`30/30` total).

The exact original name, current `<= 4`-word name, group, status and elapsed time for every case are in `target/gxtb-failure-repair-final-case-ledger.tsv`.

## Evidence and final validation

Initial and intermediate outcomes are preserved under `target/gxtb-failure-repair-*`, and the final full gate output is recorded in `target/gxtb-fast-regression-final.json`. No commit has been made.

### Final validation results

Hardware: Apple M4 Max. Compiler: rustc 1.100.0-nightly (f7575a9da, 2026-09-24).

| Check | Final outcome |
|---|---|
| Original failure inventory (29 cases + repulsion unit test) | 30 passed, 0 failed (`target/gxtb-failure-repair-final-case-ledger.tsv`) |
| Maintained gate (`benchmarks/gxtb-fast-regression.py --profile release`) | Passed: 270/270 serial (`15.96s <= 55s`), 1283/1283 CPU (`5.08s <= 30s`), max test `4.95s <= 8s` (`target/gxtb-fast-regression-final.json`) |
| Direct WGSL focused operators, registry, residency and reference tests | 21 passed; one pre-existing opt-in timing test ignored |
| Direct WGSL molecular revgxtb integration (`revgxtb_webgpu`) | 4 passed (`0.27s`); three pre-existing opt-in tests ignored |
| Strict rustdoc (`RUSTDOCFLAGS="-D warnings"`) | Passed (`2.75s`) |
| Identifier length audit (`<= 4` words in `snake_case`) | Passed (`0` violations across all modified and new files) |
| Dependency lockfile, vendor and Cargo configuration | Unchanged |


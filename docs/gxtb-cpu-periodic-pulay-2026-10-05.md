# CPU g-xTB convergence: explicit periodic full-Fock Pulay

## Outcome

An explicit CPU solver option now converges the 26-atom, spin-broken LiC12 case that the legacy full-Fock iteration fails at the same settings. Six independent cold repeats converge in 242 cycles; six matched legacy repeats exhaust 250 cycles. Both arms use zero electronic temperature, energy threshold 1e-11 Hartree, full-Fock threshold 1e-12, the same geometry, and the same declared alternating +0.2/-0.2 initial magnetic moments. The moments are initial guesses, without a material-specific automatic retry or fixed spin-order constraint.

The converged energy is -885.8571181533031 Hartree. A separately prepared restart using the legacy solver converges in three cycles at the same energy. Independent physical-Fock commutators and Aufbau-projector checks pass. Two strain finite differences agree with the analytical derivative. This qualifies one electronic root. It does not establish a global electronic minimum, nuclear minimum, phonon stability, or battery voltage.

The default solver is unchanged. The new option remains explicit because it can be slower or fail on cases where ordinary DIIS succeeds. No GPU execution, Hamiltonian modification, occupation rounding, electronic-temperature change, tolerance relaxation, commit, push, or installed Python-plugin replacement occurred.

## Theory and causal interpretation

The checked-in g-xTB paper, papers/gxtb-paper.pdf section 2.1, specifies generalized Roothaan-Hall diagonalization, Aufbau occupations, and full-Fock DIIS. The nonlocal exchange dependence makes the full density/Fock state relevant; changing generic charge-mixer damping alone does not control this g-xTB iteration.

At fixed geometry let M be the mixed Fock input, P(M) the density from its occupied generalized eigenvectors, and F[P] the complete physical Fock. The fixed-point residual is R(M) = F[P(M)] - M. Small occupied/virtual gaps amplify orbital response, while changes of occupied subspace make an extrapolated local fixed-point model unreliable. A restricted stationary determinant can also have an energy-lowering opposite-spin direction. A mixing change cannot prove that a restricted electronic state is physically stable.

The existing energy/Fock directional tests, healthy overlap condition, and previous spin-curvature diagnostics do not justify changing the energy functional. This investigation targets the iteration. Constant damped extrapolation, commutator-based DIIS, increased history capacity, and a bounded restricted level-shift continuation did not provide a general accepted improvement. Their binaries and results are retained in the evidence directory.

The accepted option applies periodic Pulay to the full-Fock fixed-point map. It retains the released startup and seven-vector history. At interval three, intervening steps use M_next = M + alpha R with alpha = 0.2. Pulay steps use the affine form

    M_next = sum_i c_i [F_i - (1-alpha) R_i],   sum_i c_i = 1,

where the existing coefficient solver minimizes the residual combination. This is the affine-history form of Banerjee, Suryanarayana and Pask, Chemical Physics Letters 647 (2016), 31-35, equations (2)-(5), DOI 10.1016/j.cplett.2016.01.033, arXiv:1512.01604v2. The rendered equations were checked before implementation.

This update leaves the physical fixed point unchanged. It uses the existing stored Fock matrices and residuals, with no additional AO-sized history allocation or Fock/Hessian evaluation for the mixing update. The physical returned-state convergence guard remains active. Legacy None and the identity policy interval=1, mixing=1 have bitwise-equivalent mixer trajectories in the new unit regression.

## Root and derivative qualification

| Check | Result |
| --- | ---: |
| Cold periodic-Pulay iterations | 242 |
| Fresh legacy-solver restart iterations | 3 |
| Total energy, Hartree | -885.8571181533031 |
| Alpha physical commutator maximum | 4.24466e-12 |
| Beta physical commutator maximum | 5.53393e-12 |
| Alpha metric Aufbau-projector error | 5.44413e-10 |
| Beta metric Aufbau-projector error | 5.76006e-10 |
| Physical commutator/projector test bound | 1e-8 |
| Strain-derivative error at h=1.25e-5, Hartree | 1.85485e-7 |
| Strain-derivative error at h=6.25e-6, Hartree | 3.35552e-7 |
| Unchanged strain-derivative test bound, Hartree | 2e-5 |

The two spin populations remain approximately 48.999999999351 electrons each. Tests compare against the retained native populations; they do not force integer normalization. Every strained point uses a fresh preparation and the same converged electronic-state seed, preserving branch identity. This is a same-branch derivative test, without a claim that independent cold strain starts always find that branch.

## Performance

The strict difficult-case experiment uses the same final algorithm binary for both options, in serial ABBA order, with three cold solves per process. Median preparation-plus-SCF time is 0.813054 seconds for the failed legacy attempts and 0.781008 seconds for the converged periodic-Pulay attempts, approximately 3.94% less. The legacy attempts produce no accepted root, so this ratio is an attempted-work comparison rather than a finite time-to-convergence ratio.

Independent physical checks and the successful-arm restart are outside the measured preparation-plus-SCF region. Whole-process time and RSS are retained, but the successful arm performs that additional restart. Its whole-process RSS is therefore not a like-for-like mixer-allocation comparison.

The frozen pre-change versus candidate default-path ABBA panel has 28 cold solves per case, with the first timing in each seven-solve process excluded from its median. Recorded energies, cycle counts, and complete retained trajectories agree exactly.

| Default case | Baseline median, seconds | Candidate median, seconds | Change |
| --- | ---: | ---: | ---: |
| BCC Li | 0.0175233 | 0.0174924 | -0.18% |
| Graphite | 0.0471147 | 0.0459124 | -2.55% |
| LiC6 | 0.1205743 | 0.1183830 | -1.82% |
| LiC12, first ABBA panel | 0.3407860 | 0.3588634 | +5.30% |
| LiC12, separate reversed BAAB panel | 0.3531316 | 0.3376505 | -4.38% |

The follow-up retained nine solves per process and again excluded each first timing from the median. It reversed the apparent LiC12 slowdown. No repeatable default-path slowdown was established; the host measurements do not establish a sub-percent performance bound. Both panels, including the slower candidate samples, remain in the record. There is no basis for claiming a universal speedup or a universal absence of arbitrarily small overhead.

## API and implementation

The public Rust configuration is:

```rust
use tb::{scf::ScfGxtbPeriodicPulay, xtb::ScfOptions};

let options = ScfOptions {
    gxtb_periodic_pulay: Some(ScfGxtbPeriodicPulay::new(3, 0.2).unwrap()),
    ..ScfOptions::default()
};
```

For the demonstrated LiC12 root, also supply the explicitly recorded initial magnetic moments and strict thresholds. The option itself does not change spin or select a magnetic pattern.

ScfOptions and ScfSettings carry the option to the CPU driver. The constructor rejects zero intervals and nonfinite/out-of-range mixing. Unsupported GFN2, nonzero-temperature, annealing, resident-SCF, orbital-optimizer, and level-shift combinations are rejected at the applicable execution boundary. Changing a mixer policy clears its prior extrapolation history; reset preserves the selected policy.

Production changes are in scf/types.rs, scf/mod.rs, scf/fock_diis.rs, scf/driver/state_machine.rs, xtb/singlepoint/options.rs and xtb/singlepoint/scf_execution.rs. New tests are scf/fock_diis_periodic_tests.rs and tests/gxtb_periodic_pulay.rs. The opt-in reproducible experiment is scf/driver/robust_fock_probe.rs. Paths are relative to crates/tb/src except the integration test.

The installed Atomli Python constructor does not yet expose this option. The existing stress-repaired installed plugin remains separate from this native Rust implementation. Public Python SCF-control/restart wiring is a remaining integration task.

## Verification and limits

Final checks pass 22 available Fock-DIIS tests, two nonignored physical/API integration tests, and eight doctests. Default and no-default-feature CPU builds pass. A broad CPU SCF comparison has 266 passing tests before and 270 after. The same six optional released-capture tests fail in both snapshots because their required capture files are unavailable; there are no new failing tests. Those six failures are retained, rather than represented as a complete green suite.

Final build times are 22.61 seconds for the library-test target and 15.24 seconds for the physical target. Final physical tests take 3.80 seconds, within the unchanged eight-second limit. One earlier combined-target build hit the 30-second cap; the failure receipt is retained and the separate target builds use the original cap. New Rust files pass rustfmt checking. All 813 recorded source/manifest/fixture hashes are unchanged during final verification.

The restricted doubled-cell root, broad geometry/initial-state robustness, global electronic-state ordering, and general finite-temperature support remain open. The interval-three option fails some primitive-cell experiments that ordinary DIIS solves, so it is deliberately absent from default ScfOptions. It supplies a verified additional CPU solver, without a material-specific automatic fallback.

## Evidence

All experiment files are under benchmarks/gxtb-cpu-robustness-20261005/.

The critical records are strict-root-abba/report.json; default-abba/report.json; default-baab-lic12/report.json; scf-suite-comparison.json; api-compatibility-checks.json; and final-validation.json. The before/after source manifests, command logs, failed variant panels, exact original fixture conversions, and frozen executables are retained beside them.

Final library-test binary SHA256: 545e8367ad306c412f3c6b521dd18c146e74c388db7e3b0013b4b0ba559002b2.
Final physical-test binary SHA256: 8d30d99a60a43f4b0f0c149cf85c127f8a416b646db17d72a944e60d1f80facd.

No new phonon, QHA, configurational, phase-hull, or voltage acceptance follows from this electronic-root qualification.

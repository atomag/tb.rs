# CPU g-xTB global-default evaluation — 2026-10-06

## Decision and merge scope

Keep ordinary full-Fock DIIS as the default. Retain the explicit period-three, alpha=0.2 Pulay option. The fixed schedule and three adaptive candidates fail the CPU global-default promotion gate. This evaluation supplies a screening guard, a real higher-root regression fixture, and this report. It introduces no automatic solver switch, Hamiltonian change, spin initialization change, temperature change, or relaxed convergence threshold.

The rejected adaptive implementations were compiled only under cfg(test). Their source and executables remain in the experiment evidence. Their hooks were removed after evaluation. The restored library-test executable reproduces the pre-evaluation SHA256 exactly: `545e8367ad306c412f3c6b521dd18c146e74c388db7e3b0013b4b0ba559002b2`. Existing CPU physics repairs and unrelated working-tree edits are preserved.

## First-principles analysis

Let M be the mixed Fock matrix, P(M) the occupied generalized-eigenvector density at fixed overlap S, and T(M)=F[P(M)] the complete physical Fock. SCF seeks R(M)=T(M)-M=0. For unrestricted calculations these objects contain both logical spin channels, while the raw occupation arrays retain separate alpha and beta populations.

Near a differentiable fixed point, the linear mixing update

\[
M_{n+1}=M_n+\alpha R(M_n)
\]

has linearized error operator I+alpha(J-I), where J is the Jacobian of T. An eigenmode with real eigenvalue lambda therefore has factor 1+alpha(lambda-1). Negative oscillatory feedback can be stabilized by a suitable positive alpha. A mode with lambda>1 remains expansive under every positive underrelaxation factor. Multiple modes and nonnormality also prevent one directional secant from certifying the full response.

For fixed occupations and a nonzero occupied/virtual gap, orbital response contains denominators epsilon_i-epsilon_a. A small gap amplifies the density response; occupation changes invalidate a smooth local approximation across that step. These statements explain why scalar residual trends can look similar in an eventually converging trajectory and in a failing one. They do not establish the spectrum of J for every tested geometry.

Periodic Pulay alternates linear updates with an affine extrapolation

\[
M_{n+1}=\sum_i c_i\{F_i-(1-\alpha)R_i\},\qquad \sum_i c_i=1.
\]

The schedule follows Banerjee, Suryanarayana and Pask, Chemical Physics Letters 647 (2016), 31–35, DOI 10.1016/j.cplett.2016.01.033, equations (2)–(5). The paper demonstrates useful robustness improvements for tested systems. It provides no uniform speed or root-ordering guarantee for this g-xTB map. The inspected primary source is https://arxiv.org/abs/1512.01604v2; the equation pages were rendered during the investigation.

A further distinction matters: the DIIS surrogate sum(c_i R_i) is an affine history estimate. It is not generally the actual residual R(M_new) at the extrapolated-and-damped matrix M_new. A controller based on a ratio of these norms is heuristic unless the prediction and evaluated point are made consistent.

Finally, self-consistency, Aufbau consistency, and successful restart do not identify the lowest electronic root. The strict LiC6 counterexample below demonstrates this directly. The lower of two verified roots is itself only the lowest verified root in that comparison; no global electronic-ground-state proof is claimed.

## Falsifying CPU panel

All rows retain the same method and geometry within a comparison, zero electronic temperature, and maximum 250 macrocycles. Ordinary rows use energy 1e-10 Ha and full-Fock 1e-8. The doubled LiC12 row uses energy 1e-11 Ha and full-Fock 1e-12, with the same explicitly declared alternating +0.2/-0.2 initial moments in every arm. No material-specific retry or spin-pattern selection is part of a candidate.

The numbers below are solver-reported cycles. A cycle count alone is excluded from physical qualification. In particular, some ordinary-threshold converged rows fail the stricter independent 1e-8 projector check; the separate strict LiC6 experiment resolves the higher-root comparison.

| Case | Ordinary DIIS | Fixed period 3 | Residual-stagnation switch | Residual-model ratio switch | Directional-Jacobian switch |
|---|---:|---:|---:|---:|---:|
| BCC Li | 6 | 8 | 6 | 6 | 6 |
| Graphite | 7 | 10 | 7 | 7 | 7 |
| Primitive LiC6 | 53 | fails at 250 | 52 | 236, higher root | 37, higher root |
| Primitive LiC12 | 220 | fails at 250 | fails at 250 | fails at 250 | fails at 250 |
| Doubled LiC12, declared spin-broken start | fails at 250 | 242 | fails at 250 | fails at 250 | fails at 250 |

The molecular caffeine holdout converges in 16 cycles under ordinary DIIS and both the second and third adaptive candidates. That single holdout does not establish broad molecular coverage.

The first adaptive trial activated periodic mixing after two full history turnovers without a new minimum residual and returned to ordinary DIIS after a two-decade decrease. It harmed primitive LiC12 and failed to recover the doubled-cell root.

The second trial compared observed squared-residual reduction with the affine DIIS surrogate, using 0.25/0.75 switching bands. It was reversible, yet selected a higher LiC6 root and failed both LiC12 cases. Its surrogate is subject to the prediction-point limitation above.

The third trial estimated a directional Jacobian response from existing histories: s=delta M=delta F-delta R and lambda_hat=(s dot delta F)/(s dot s), with the full packed Frobenius metric. It damped negative feedback below -1 for three steps, using alpha=min(0.2,1/(1-lambda_hat)). It reduced LiC6 iteration count while finding a higher root; both LiC12 cases remained failures. The scalar secant does not determine the full Jacobian or an electronic basin.

## Strict LiC6 root regression

Both policies were rerun at energy 1e-11 Ha, full-Fock residual 1e-12, 0 K, the same initial guess, identical retained electron populations, and the same 250-cycle cap. Serial A1/B1/B2/A2 order used three independent cold solves per process, giving six solves for each policy. Each process independently checked its final solve's full physical Fock, Aufbau projector, particle count, and prepared restart. All repeated energies and cycle counts within each policy are identical.

| Quantity | Ordinary DIIS | Directional-Jacobian candidate |
|---|---:|---:|
| Cold iterations | 61 | 46 |
| Total energy, Ha/input cell | -224.78443808762162 | -224.71741214590156 |
| Maximum physical commutator | 1.41607e-12 | 6.34270e-13 |
| Maximum Aufbau-projector error | 1.17539e-11 | 2.13997e-10 |
| Fresh restart cycles | 2 | 2 |
| Restart energy difference, Ha | 0 | 0 |
| Median preparation plus SCF, seconds | 0.1242239795 | 0.1220597500 |

The candidate is higher by 0.06702594172006116 Ha, or 1.8238687886456653 eV per LiC6 input cell. Both roots pass the 1e-8 physical commutator/projector limits. This is a reproducible branch-selection regression, rather than an unconverged-energy comparison.

The roughly 1.74% lower preparation-plus-SCF median is descriptive. These screening measurements do not establish a general speed or peak-RSS bound. Complete paired performance acceptance is unnecessary for rejecting an already demonstrated physical regression. The preserved ordinary production path is restored byte-for-byte.

The checked-in compact fixture is `benchmarks/fixtures/gxtb-default-root-regression.json`. Its raw reports and immutable binary are identified by hashes. The LiC6 POSCAR hash is `6ea7cc5cfbfcd8cef954f8863fe3a3937511dc5ca56fee1a6e56b2502877648d`, verified against the preceding October 5 source/fixture manifest. The two source reports retained in the compact fixture each contain three cold solves and their final-state physical check; the other ABBA blocks remain in the full evidence directory.

## Required improvements before promotion

A deployable automatic policy needs separate iteration control and electronic-root selection. Reducing residuals alone cannot prevent the higher-root result. The default benchmark must preserve existing successful cases, compare qualified roots at fixed physical controls, and retain candidate failures. Spin hypotheses must remain explicit rather than being inferred from the chemical formula or hard-coded atom count.

The next controller should evaluate the actual physical residual at the actual proposed state. When an extrapolation fails its acceptance check, rollback must restore the density, raw occupations, mixed operator, method caches, and history generation together. The next ordinary Fock evaluation can supply the check; rejected trial work still counts toward the budget. This suggests a route to small fast-path overhead, not a demonstrated implementation result.

History restarts or rank filtering should be justified by independent secant directions and numerical conditioning. A single Rayleigh quotient, a small gap, or a fixed number of stagnant iterations cannot establish which solver reaches the appropriate basin. Safeguarded Anderson convergence results require their stated operator assumptions; those assumptions have not been proved for this occupation-changing g-xTB map. See Garstka, Cannon and Goulart, arXiv:2208.02847, https://arxiv.org/abs/2208.02847.

The promotion panel must next include held-out geometries, strain/displacement perturbations, spin and charge starts, easy molecular cases, and periodic systems beyond this battery fixture. It must check physical residuals, occupied projectors, particle number, restart, and force/stress agreement on the same qualified branch. Timing needs source-pinned reversed A/B order, preparation/SCF separation, and peak RSS; unchanged easy cases should stay on the unmodified fast path. The existing explicit method is currently restricted to 0-K CPU execution, so finite-temperature scope is another separate gate.

Neither the fixed schedule nor these failed selectors should be made a global default while those regressions remain. The explicit period-three option remains useful for the previously qualified doubled LiC12 root. Its qualified-state energy is -885.8571181533031 Ha; its independent restart and strain tests are retained.

## Tooling, verification, and retained evidence

`benchmarks/gxtb_default_promotion.py` reads matched native probe records augmented with producer/input identity. It rejects lost convergence, invalid or missing physical evidence, particle-count and restart failures, changed physical controls, and a higher independently qualified root. The result is a screening decision, with broader coverage, derivative, API and performance requirements explicitly left separate. The raw alpha/beta electron convention is handled for both restricted and unrestricted logical channels.

`benchmarks/test_gxtb_default_promotion.py` includes the strict real LiC6 counterexample and failure-path controls. Its synthetic controls are explicitly synthetic; the compact real-result fixture retains the source-report and executable hashes.

All new measurements are CPU-only. Full trial evidence is under `benchmarks/gxtb-global-default-20261006/`, including `adaptive-v1-panel.json`, `adaptive-v2-panel.json`, `adaptive-v3-panel.json`, `strict-lic6-abba.json`, and `promotion-screen.json`. Frozen binaries retain their build logs and SHA256 identities. Final-source restoration is recorded separately from the failed experiments.

The available restored Fock-DIIS tests pass 22/22. The initial unfiltered run also encountered the known unavailable `fe3o4_cycles1_11_diis_x86_A.jsonl` optional capture; that failure is retained and excluded explicitly in the available-test run. No unavailable capture is represented as a pass. No installed Python plugin is replaced by this evaluation.

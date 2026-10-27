# CPU g-xTB: protected root selection and explicit recovery

## Result and scope

The native Rust implementation now preserves a qualified electronic incumbent while independent candidates are solved. A candidate replaces the incumbent only after qualification and a resolved energy decrease at the same geometry, method, temperature and population sector. The real LiC6 higher-root regression is rejected; the reverse operation adopts the verified lower root and retains matching forces and stress. A failed doubled-LiC12 primary can explicitly recover the previously qualified root from its original cold guess with periodic Pulay.

The implementation is `crates/tb/src/xtb/gxtb/root_search.rs`, with independent qualification in `root_search/qualify.rs`. Public types are re-exported from `tb::xtb::gxtb`. The existing SCF iteration, Hamiltonian, default options and installed Python plugin are unchanged. This is a fixed-geometry, zero-electronic-temperature CPU API. It supplies protected selection among tested qualified roots. It establishes neither a global electronic ground state nor orbital-Hessian stability, structural stability or a battery voltage.

## First-principles distinction

For a density P in a nonorthogonal basis, SCF seeks stationarity through the full physical Fock F[P]. The independent commutator check is

\[
R_P=F[P]PS-SPF[P].
\]

A vanishing commutator, Aufbau consistency and restart reproducibility can hold for several distinct roots. The LiC6 counterexample demonstrates that two such roots differ by 1.82386878865 eV per input cell. A mixer that minimizes a residual cannot infer their energy ordering without finding and comparing them.

Energy extrapolation also has a restricted information domain. EDIIS uses a quadratic interpolation model. ADIIS uses an augmented Roothaan-Hall approximation around retained densities. Neither local history model certifies the minimum over electronic states outside its sampled subspace. A lowest-energy-seen scalar cannot protect a lower basin that the trajectory never visited. Conversely, an unconverged density with a low energy cannot be promoted to a qualified electronic root.

Algorithm sources inspected for this investigation include Hu and Yang, J. Chem. Phys. 132, 054109 (2010), the Q-Chem ADIIS manual equation 4.43, and Banerjee, Suryanarayana and Pask, Chem. Phys. Lett. 647 (2016), 31–35, arXiv:1512.01604, equations 2–5. The distinct roles of orbital stationarity and electronic-state selection are also discussed in the TRAH work, arXiv:2012.08306. This implementation changes selection and execution ownership; it introduces no new empirical electronic-energy term.

## Algorithms evaluated

Every comparison retained the physical method, declared initial states, zero electronic temperature, energy threshold 1e-11 Hartree, full-Fock threshold 1e-12 and a 250-cycle cap per original solve. The declared doubled-LiC12 seed was alternating +0.2/-0.2 initial moments. Failed variants are archived, with their exact source and executable identities. No rejected variant remains connected to the production solver.

| CPU algorithm | Observed result |
| --- | --- |
| EDIIS | Improved Li/graphite cycle counts; failed LiC6 and both LiC12 cases at 250 cycles |
| ADIIS | Improved Li/graphite cycle counts; failed the same difficult cases |
| 30-cycle EDIIS warmup, then ordinary DIIS | Primitive LiC12 converged in 197 cycles, versus 242 for the strict baseline; LiC6 and doubled LiC12 still failed |
| 30-cycle ADIIS warmup, then ordinary DIIS | Primitive LiC12 converged in 247 cycles; LiC6 and doubled LiC12 still failed |
| Independent charge/spin DIIS | Failed the difficult-case panel |
| Charge DIIS with periodic-Pulay spin mixing | Failed the difficult-case panel |
| Periodic Pulay continued from the failed doubled-LiC12 density | Failed its 250-cycle additional solve |
| Periodic Pulay restarted from the original cold guess | Converged in 242 additional solve cycles to the qualified doubled-LiC12 root |

These failures concern the declared implementations and controls. They do not disprove those algorithm families for other cases or settings. The cold-versus-failed-state comparison identifies electronic-state history as material to this case's recovery.

## Selection invariant and implementation

Let Q contain the independently qualified roots already considered at one frozen physical context. Starting from a qualified incumbent, selection uses the conservative rule

\[
E_{\mathrm{new}} < E_{\mathrm{incumbent}}-\varepsilon_E,
\]

where epsilon_E is the unchanged requested energy threshold. Qualification is required before this comparison can commit a competitive candidate. Thus the recorded selected energy never increases. Candidates within the energy resolution retain the incumbent. The invariant is about the tested qualified set and recorded numerical energies; it is not a global-minimum or rigorous floating-point interval certificate.

The API separates work explicitly:

```text
ordinary primary SCF, unchanged
  |-- success --> retain raw solver result; perform no exploration
  |                explicit qualify_current() --> cached physical certificate
  |
  `-- failure --> explicit extra budget --> independent cold candidate

qualified incumbent remains intact
  |-- failed / invalid / tied / higher candidate --> retain incumbent
  `-- lower candidate + physical certificate --> move complete candidate session
```

The selected session is immutable through the owner. A candidate has independent geometry, state and method caches. On acceptance, the complete candidate calculation moves into the owner; moving only a density would leave generation-dependent state vulnerable to stale caches. Error and rejection paths preserve the incumbent's density, raw occupations, coefficients, multipoles, energy and certificate. Consuming `into_calculation()` explicitly ends this protection for later geometry/property workflows.

`solve_primary()` follows the original energy path and caches its result. `recover_if_needed()` performs no retry when the primary succeeds and no explicit physical-qualification failure has been observed. `qualify_current()` pays for and caches the stronger certificate. `try_candidate()` requires a qualified incumbent or an explicitly observed qualification failure, keeps all physical controls fixed, and reports attempted work. A cached qualification failure cannot silently become acceptance on a repeated read.

A raw SCF-converged result remains distinct from a physical certificate. This distinction is tested directly with a case that passes its supplied SCF stopping criteria and fails the unchanged independent projector gate.

## Unchanged physical qualification

The declared strict runs use energy 1e-11 Hartree and returned-state full-Fock RMS 1e-12. Qualification does not edit these settings. It evaluates both the proposed state and a separate ordinary-DIIS restart against their complete physical Focks.

Required checks include maximum physical commutator below 1e-8, metric Aufbau-projector and density-representation errors below 1e-8, particle-number error below 1e-10, simultaneous terminal restart energy/Fock criteria, identical retained raw occupations/populations, and metric density change below 1e-8 on restart. No near-integer population is rounded. Restricted logical densities are compared against the sum of raw alpha and beta counts.

The independent restart has an eight-cycle reserve within each explicitly allocated candidate budget. Competitive candidates that fail this check are rejected. Higher-energy candidates are rejected before paying for extra certificate work. A certificate is privately constructed and cannot be injected into the owner from an external record.

## Real two-root regression

The ordinary LiC6 initial guess reaches -224.78443808762162 Ha. A zero-charge initial guess independently reproduces the previously observed higher state at -224.71741214590156 Ha. Both pass the strict physical and restart gates. Their difference is

\[
\Delta E=0.06702594172006116\ \mathrm{Ha}=1.8238687886456653\ \mathrm{eV/cell}.
\]

The new test submits the actual higher state to the lower incumbent. It is rejected, with bit-identical incumbent state and no extra candidate certification. In reverse, the lower candidate is independently qualified, then the complete session is adopted. The resulting energy, forces and stress agree with an independently retained lower-root calculation.

## Doubled LiC12 recovery

The primary ordinary solve still fails at 250 cycles. With a separately declared additional budget of 250 cycles, the cold periodic-Pulay solve receives at most 242 cycles and uses 242. Its ordinary-DIIS qualification restart uses three cycles. Total additional completed work is 245 cycles; normal primary-plus-recovery work is 495 cycles. A deliberate one-cycle failed-recovery test is separately recorded and excluded from that normal total. No claim of convergence within the original 250-cycle primary budget is made.

Recovered energy is -885.8571181533031 Ha. Original-state physical commutators are approximately 4.24e-12 and 5.53e-12; metric projector errors are 5.44e-10 and 5.76e-10. The independent restart changes the metric density by approximately 6.41e-10, has zero recorded total-energy difference, and reports terminal full-Fock RMS approximately 2.29e-13.

Fresh same-branch strain calculations pass the unchanged 2e-5-Hartree derivative bound. Errors are 1.85502209149e-7 Ha at h=1.25e-5 and 3.35568834942e-7 Ha at h=6.25e-6. This remains an electronic/derivative qualification on the input geometry, without a nuclear-minimum or phonon-stability claim.

## Performance: what is and is not established

Successful primary solves add zero SCF iterations, zero physical-Fock certificate evaluations, zero independent restart preparations and zero electronic-state clones in the root owner. Existing solver source files are byte-identical to the initial snapshot. A small amount of owner metadata and one-time control work remains. Cross-crate inlining is enabled for the small fast-path operations.

Literal zero wall-time overhead is not established. The final frozen-binary comparison contains 280 cold solves across five cases, serial ABBA and BAAB order, seven solves per process and the first timing excluded from each process median. Every direct/protected energy and cycle count agrees exactly.

| Case | Protected time change, ABBA | Protected time change, BAAB |
| --- | ---: | ---: |
| BCC Li | +0.918% | +2.620% |
| Graphite | +0.681% | +0.261% |
| LiC6 | -0.182% | -0.441% |
| LiC12 | +0.131% | +0.089% |
| Caffeine | +0.394% | -0.428% |

The Li difference corresponds to approximately 0.15–0.44 ms per prepare-and-solve. A separate phase-instrumented BCC Li panel found no additional preparation/solve work and did not reproduce the penalty, but it does not erase the whole-operation timing observations. Peak process RSS is retained in the paired report and includes allocator/process variation. No universal zero-overhead or zero-memory-cost claim is made.

Certificate construction and exploring a previously unvisited root necessarily require additional work in this implementation. That work is lazy, explicit and counted. Protecting an already qualified incumbent is a cheap ordering/ownership operation; discovering a missing lower root remains a separate search problem. A successful primary is never called a proven global minimum.

## Verification and delivery

Final checks passed seven nonignored native integration cases and the explicitly selected four-seed comparison probe, 22 available Fock-DIIS tests, one root-ordering unit test, ten doctests including immutable-owner compile failure, default and no-default-feature CPU checks, and new-file formatting. The known unavailable historical Fe3O4 DIIS capture was explicitly excluded from the available-test run. It was not counted as passed. Per-target build and per-selected-case test caps remained 30 and 8 seconds.

Primary source is unchanged in `scf/driver/state_machine.rs`, `scf/fock_diis.rs`, `scf/driver/robust_fock_probe.rs`, `xtb/gxtb/calculation.rs`, `xtb/singlepoint/scf_execution.rs`, `xtb/singlepoint/options.rs` and `scf/types.rs`. Added integration and benchmark targets are in `crates/tb/tests/gxtb_root_protection*.rs`. The Cargo and g-xTB module edits only register these additions.

Exact source/executable identities, rejected algorithms, build/test receipts, root outcomes, timings and RSS are under `benchmarks/gxtb-root-protection-20261006/`. The consolidated record is `verification-summary.json`; complete paired data are `fast-path-final/report.json`. Previous timing and failed compile/prototype receipts are retained. No installed Python extension, SCF default, physical equation, accuracy threshold, commit or push was changed by this implementation task.

Remaining work includes broader held-out root searches, orbital-Hessian stability, fixed-context protection across geometry workflows after requalification, finite-temperature semantics, Python exposure, and elimination or firm bounding of the measured small wrapper overhead. These boundaries remain explicit.

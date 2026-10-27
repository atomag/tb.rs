# 2026-10-12: EEQBC fragments and lithium–carbon model acceptance

This plan follows the executed, immutable evidence under
`benchmarks/gxtb-molecular-vs-periodic-20261012/results-v1.json`
and the scientific report `docs/gxtb-molecular-periodic-model-diagnosis-2026-10-12.md`.

## Defined incident and baseline

At 160–640 Å, the existing finite g-xTB EEQBC `amat/cmat` cross-fragment atomic
blocks are zero. A *shared* Lagrange multiplier for total charge still transfers
charge between disjoint fragments; a second, independent `Q/N_all` local-charge
shift changes the charged-fragment descriptors of atoms belonging to a neutral
fragment. The source and released finite binary agree. The error changes the
q-vSZP, EHT, ACP and overlap. Rebuilding isolated-fragment charge sources makes
the associated matrix blocks exactly isolated in audit replay, while leaving
SCF and production Hamiltonian unchanged.

Independent finite DFT `omegaB97M-V/def2-SVP` at fixed Li-benzene geometry:
-0.137364 eV; finite g-xTB: +0.340719 eV. PBE0/def2-TZVP counterpoise:
-0.141804 eV. These references must not be used to fit an arbitrary voltage shift.

## Repair tasks and stop criteria

1. **Prove the source contract.** Compare finite EEQBC2025 `coordination_state`,
   `assemble_validated` and `get_xvec` with the pinned released binary
   and original multicharge EEQBC source. Record all `chi, eta, C, A, x, lambda`
   entries for Li0/Li+ with 160/640 Å separation. The two-fragment oracle
   already proves block-diagonal matrices plus one global constraint cause
   artificial transfer. Preserve the original mathematical rules as a named
   legacy mode for parity, without quietly changing behavior.
2. **Specify a physically justified fragment partition.** Define a smooth,
   differentiable exchange-of-charge/connectivity measure from the EEQBC bond
   capacity graph (or prove another energy-consistent criterion). A simple
   fixed distance or unrestricted manual fragment charge clamp is not acceptable.
   Preserve legitimate charge transfer and reactive bonding at contact; specify
   how integer asymptotic charge sectors enter molecular redox calculations.
3. **Audit-only complete corrected SCF first.** Build new pre-SCF descriptors,
   q-vSZP basis, H0, ACP, EHT, overlap and all density-dependent terms from the
   *same* selected fragment-charge source. Solve full UHF/RHF root with invariant
   electron count; test restart, energy/Fock variationality, gradients,
   charged atomic limits, spin instabilities, geometry optimization and size
   consistency. Never mix an old electronic density with a new AO metric
   as though it were an accepted SCF result.
4. **Quantitative physical gates.** Require neutral separated PAH+Li fixed-charge
   energy to converge to the sum of identical neutral fragment energies; verify
   each fragment charge within 1e-9 and one-electron blocks within 1e-10 in
   natural matrix units. For charged separation, control the Coulomb 1/R tail
   separately. Evaluate benzene, naphthalene, coronene, Li2 and LiH, both neutral
   and ionic controls, multiple adsorption positions and geometries. Keep
   `omegaB97M-V` integration/VV10 grid, PBE0/def2-TZVP counterpoise and
   a larger-basis check independent of the Rust backend. Do not introduce
   empirical offsets to force a single observed adsorption energy.
5. **Periodicity and battery endpoint gate.** Only after finite-model acceptance
   compare image-resolved exchange, WS domain, finite k density/occupation,
   fermionic temperature and magnetic/charge-order branches on physically
   matched graphite, Li, LiC12 and LiC6 cells. Re-evaluate stress/geometry,
   interval energies and the full reference chemical potential. Independently
   benchmark with periodic DFT. Quantify each endpoint error before opening
   the physical-voltage acceptance gate.

## Verified scope of the 2026-10-12 diagnosis

The completed session passed 8/8 new opt-in molecular tests, 15/15 independent
Bloch/WS/metal exchange tests and 2/2 released finite / dilute-periodic
isolation checks: **25/25**. The original production Hamiltonian,
exchange parameters and charge model have not been changed. The previously
reported formal voltage remains **unqualified**; `admitted_voltage_V=null`.
No deploy, commit, performance claim, or complete GPU/workspace regression.

## 2026-10-13 executed EEQBC-Fragment prototype

The separately selected prototype is implemented. The default EEQBC2025
compatibility path remains available. Detailed equations and source contracts
are in [the model specification](../docs/gxtb-eeqbc-fragment-model-2026-10-13.md);
executed results and acceptance limits are in
[the repair report](../docs/gxtb-eeqbc-fragment-repair-results-2026-10-13.md).

| Work item | Executed status |
|---|---|
| Remote shared charge constraint | Replaced by the continuous capacity-sector saddle solve; specified isolated charges recovered |
| Global Q/N local descriptor | Replaced by the graph-smoothed sector source; neutral remote descriptors restored |
| q-vSZP, overlap, EHT, ACP and SCF source ownership | One retained model selection through preparation, density energy/Fock, restart and geometry response |
| Charge and full SCF derivatives | Finite/PBC charge and strain response, adjoints, full nuclear gradients, electronic and nuclear directional-curvature tests passed |
| Contact transfer | Nonzero transfer preserved; original 2.2 Å Li-benzene binding changes by -0.775244 meV; reference accuracy remains open |
| Targeted validation | 24/24 selected nonempty cases passed; no failures or ignored cases; WebGPU feature compilation passed |
| Periodic matched endpoints | 16/16 A/B/B/A endpoint executions passed stationary/derivative-root gates, with identical repeated energies |
| Corrected LiC6 sampled electronic stability | 40 real-orbital Hessian products; lowest sampled curvature +0.0509531 Ha/rad², residual 3.24636e-7; no resolved negative mode |
| Physical equilibrium voltage | Remains unqualified; admitted_voltage_V=null |

Matched C12-host 2x2x1 / bcc-Li 3x3x3 CPU-f64, fixed-geometry, zero-temperature
results: mean formal voltage 0.813133780499 -> 0.813168513781 V
(**+0.0347333 mV**); complete-panel mean time 61.32636 -> 63.33553 s
(**+3.276%**); peak RSS 134.156 -> 134.016 MiB. Timing uses two serial runs
per mode; the raw spread and hardware counters are retained.

Final evidence is under
[benchmarks/gxtb-eeqbc-fragment-20261013](../benchmarks/gxtb-eeqbc-fragment-20261013/),
particularly validation-final.json, comparison-abba.json,
fragment-lic6-stability40.json, webgpu-feature-check.json and
final-production-provenance.json. All 12 measured production Rust sources
match the final implementation.

The broader molecular/DFT transferability panel, dense periodic grids, full
electronic-branch competition, geometry/strain acceptance, physical voltage
accuracy, complete analytic nuclear Hessian and GPU Fragment response remain
future gates. Declared asymptotic sectors require a specified atom partition;
breaking a sector internally requires its product sectors to be defined
before the scan. The SCF occupation policy continues to determine the final
electronic branch.

## 2026-10-13 minimal Li–benzene ωB97M-V discrepancy audit

With **2 new opt-in Rust tests, 2 new independent PySCF UKS/ωB97M-V
singlepoints and 1 released-native check**, the corrected neutral Li–benzene
2.2/2.8/3.6 Å binding-energy errors are **+0.477308 / +0.328703 /
+0.270462 eV**. All 5 selected calculations passed or converged. At
3.6 Å, legacy repulsion contributes only +0.005394 eV whereas the
binding-energy discrepancy remains +0.270462 eV; a pure short-range
repulsion explanation fails. The independently computed Li Mulliken
charges remain within 0.012 e at each of these distances. The 2.8 Å
released binary matches the original Rust implementation to
1.0553e-10 Ha; the corrected 2.8 Å doublet yielded no negative real
orbital Hessian direction in a converged 40-product search. This is a
bounded local check, not a global stability certificate.

The exact reference settings, owner ledgers, provenance and future
model-physics gates are documented in
[the minimal molecular diagnosis](../docs/gxtb-li-benzene-energy-error-minimal-audit-2026-10-13.md)
and [its raw JSON](../benchmarks/gxtb-lipah-minimal-20261013/comparison.json).
No production code/parameters or battery voltage acceptance changed.

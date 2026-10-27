# LiC6 cold-SCF diagnosis and repair (2026-10-02)

## Current result

The original saved-geometry default cold-SCF failure is repaired by the
source-derived physical AES reciprocal-rank correction and converged Ewald
summation support. The final native CPU run uses the unchanged default initial
guess, 0-K electronic temperature, maximum 250 cycles, energy threshold
1e-11 Hartree and density threshold 1e-9.

- Cold SCF converges in 126 cycles
- Terminal energy change: 3.5527e-15 Hartree
- Terminal residual: 8.4383e-10
- Both convergence criteria pass simultaneously
- Total energy: -226.95184045699534 Hartree
- Fresh prepared-state restart converges in 3 cycles at identical energy
- Force maximum is about 0.0294465 Hartree/Bohr; the structure is not relaxed

The coefficient-only intermediate build converged in 110 cycles. The final
support-converged result above supersedes that intermediate measurement.

The root cause and rendered primary-source derivation are documented in
[the AES correction report](gxtb-aes-alpha-invariance-2026-10-02.md).

## Why the initial investigation needed revision

Before the AES defect was isolated, the saved geometry showed strong
initial-state dependence. Default cold SCF failed; a zero-charge guess converged
to a higher-energy root; explicit carbon-AFM initialization or continuation from
the original fixture reached the optimizer's root.

That evidence established magnetic-basin sensitivity, but did not rule out an
independent Hamiltonian error. Frozen-moment strain diagnostics subsequently
found an approximately 0.008922-Hartree AES scalar jump when the automatically
chosen Ewald alpha changed. Correcting reciprocal SD/SQ coefficients removed the
large jump. Tightening only the physical Ewald support from the historical
approximately 1.5e-6 charge criterion to 1e-12 removed a residual 3.75e-9-Hartree
jump. No alpha was frozen, and no SCF cap, threshold, or temperature was changed.

Pre-correction results are retained only as historical evidence:

| Guess at saved geometry | SCF | Cycles | Pre-correction energy (Hartree) |
| --- | --- | ---: | ---: |
| Default | failed | 250 | -226.96708323895948 |
| Zero | converged | 120 | -226.96810995651240 |
| Carbon AFM | converged | 30 | -227.02335905913034 |
| Opposite carbon AFM | converged | 31 | -227.02052600968042 |

These energies must not be compared as physical branch energies against the
corrected kernel. The source geometry and old optimizer energy remain explicitly
labeled in the fixture provenance.

## Electronic roots still require explicit interpretation

The corrected physical kernel also has multiple self-consistent magnetic roots.
The coefficient-corrected pre-support-tightening panel found:

| Guess | Cycles | Energy (Hartree) |
| --- | ---: | ---: |
| Default | 110 | -226.95184046086400 |
| Zero | 101 | -226.95306976392519 |
| Carbon AFM | 31 | -227.00833419157698 |
| Opposite carbon AFM | 29 | -227.00661030210938 |

All four passed the simultaneous terminal criteria and a fresh restart.
The final support change shifts these energies by only a few nanohartree, but the
iteration trajectory may change. The regression's energy comparison tolerance
is distinct from its unchanged strict SCF convergence requirements.

Physical initial spin populations in Li,C1,...,C6 order:
- Carbon AFM: [1,-1,1,-1,1,-1,1]
- Opposite carbon AFM: [1,1,-1,1,-1,1,-1]

Both sum to one unpaired electron (13 alpha, 12 beta). These are initial guesses,
not constraints during SCF. A lowest tested root is not a certified global
electronic ground state.

The original unrelaxed LiC6 fixture illustrates the remaining robustness limit:
its corrected-kernel default cold guess failed in the initial 250-cycle control,
while either declared AFM seed converged in 13 cycles under the same thresholds.
The zero guess converged in 55 cycles to a higher root. Generalized initialization
robustness and other cells remain separate solver investigations.

## Practical bounded multistart guidance

Use the existing `ScfOptions.initial_magnetic_moments` for an explicit
physically motivated spin-order hypothesis. For difficult cases:

1. Declare a finite panel of independent initial states at the same target
   temperature, thresholds and cycle budget
2. Retain failed attempts in the report and never select an unconverged energy
3. Check both terminal criteria simultaneously and repeat every candidate in a
   fresh preparation from its saved state
4. Compare energy, gradients and magnetization, and label the minimum as the
   lowest verified root among the tested candidates
5. During optimization continue accepted states and perform independent
   same-branch cold checks at checkpoints

No material-specific automatic AFM retry or default spin order was added.

## Regression and evidence

Nonignored regression:
`saved_lic6_cold_scf_and_explicit_spin_roots_restart`, in
`crates/tb/tests/gxtb_lic6_scf_probe.rs`.

It exercises the formerly failing unseeded cold solve and two explicit roots,
their strict simultaneous convergence, temperature/electron counts, fresh
prepared-state restart, nonempty Cartesian/cell derivatives, and restart
agreement. A nonzero force floor prevents treating the fixture as a minimum.
The independent scalar/alpha/support tests, rather than merely golden energies,
establish the corrected AES equations.

Verified final result: 1 passed, 0 failed, 1 intentionally ignored diagnostic,
0.91 seconds test runtime. Final test binary:
`benchmarks/gxtb-stress-consistency-20261002/bin/ea4295ad456b6092/gxtb_lic6_scf_probe`,
SHA-256 `ea4295ad456b60927af41a6281015f8aac33ce46122affc38becd495e33a6e0b`.

Command:
```text
cargo test --locked --offline --config 'source.vendored-sources.directory="target/response-vendor"' -j1 --release -p tb --features periodic-tests --test gxtb_lic6_scf_probe -- --test-threads=1
```

Portable geometry:
`crates/tb/tests/fixtures/gxtb/battery_derivatives/lic6_stalled_scf.json`.
Original source report SHA-256:
`15f7009268e2005cc3c57281f21b39fdde3d285d4548a50ce0d4c274a2843141`.

Final acceptance artifacts:
- `benchmarks/gxtb-stress-consistency-20261002/final-aes-cold-scf-baseline.json`
- `benchmarks/gxtb-stress-consistency-20261002/final-aes-strain-frozen-ledger.json`

Historical diagnosis:
- `cold-scf-*.json` and `cold-scf-v2-*.json`: before the reciprocal correction
- `corrected-aes-scf-*.json`: corrected coefficients, before support tightening
- `corrected-aes-input-scf-*.json`: original unrelaxed-fixture branch controls

The opt-in diagnostic `saved_lic6_scf_diagnostic` takes
`GXTBTB_SAVED_REPORT`, `GXTBTB_OUTPUT`, and `GXTBTB_SCF_MODE`.
Modes include baseline, full, zero, sad, restart, warm_fixture, seed_li,
seed_uniform, seed_afm, seed_afm_opposite, temperature:T_HARTREE and warm:T_HARTREE.
Every accepted result retains the requested target temperature.

## Remaining acceptance boundaries

The fixed-moment AES discontinuity and the specified saved-geometry cold failure
are resolved. Structural relaxation, global electronic stability, phonon/thermal
stability, sampling convergence, other SCF starting geometries and the independent
revD4 cutoff behavior are not proved by these tests.

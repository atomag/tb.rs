# sTDA Production Integration Design

## Goal

Keep the experimentally stronger standalone sTDA-xTB path as Tako's accuracy-first default, make the existing sTDA/g-xTB path available end to end as an explicit faster choice, and remove the rejected XsTDA/g-xTB production experiment.

## Evidence and decision

The frozen `validation/stda_gxtb_color` panel was run with 40 roots for both production candidates without fallback, fitting, geometry changes, or parameter changes.

| Metric | sTDA-xTB (GFN2) | sTDA/g-xTB |
|---|---:|---:|
| Successful listed-band cases | 20/20 | 20/20 |
| Assigned-band MAE | 0.221 eV | 0.380 eV |
| Assigned-band case wins | 13/20 | 7/20 |
| Full spectra completed | 8/8 | 8/8 |
| Mean spectrum cosine | 0.496 | 0.536 |
| Mean CIEDE2000 | 22.68 | 14.60 |
| Paired runtime geometric mean | 4.7x slower | baseline |

XsTDA/g-xTB was already measured at 0.498 eV first-bright MAE on the three pinned comparison molecules versus 0.212 eV for the legacy sTDA/g-xTB kernel. It therefore cannot replace either production method.

The benchmark is mixed by observable. The larger 20-case band panel supports retaining GFN2/sTDA-xTB as the default. The g-xTB route earns an explicit fast option because it is faster on all 20 cases and has better aggregate color metrics on the smaller eight-spectrum subset. There will be no automatic per-molecule switching because that would hide theory selection and act as an unsupported fallback.

## ctb.rs boundary

- Mechanically remove the merged XsTDA branch from the production tree, including its public enum variant, APIs, implementation modules, probes, fixtures, solver-only additions, and superseded design/plan documents.
- Keep `StdaXtb`, `StdaGxtb`, and the independently source-audited native g-xTB TDA research boundary distinct.
- Refactor the g-xTB ground-state importer to accept a borrowed converged `Wavefunction` internally.
- Add a narrowly named public adapter for callers that already own a verified converged g-xTB wavefunction. The existing `SinglePointResult` API remains and continues to check its convergence flag.
- Pin equivalence of the two adapters and bitwise preservation of coefficients, energies, occupations, and density-owned wavefunction state.

## ase.rs boundary

- `TbCalculator::supports_stda()` returns true for GFN2 and g-xTB.
- GFN2 continues to call standalone `stda::compute_spectrum` with `StdaXtb`.
- g-xTB first calls `calculate_ref` to obtain the accepted converged calculator-owned wavefunction, then passes that exact borrowed wavefunction and the same `XtbCalculator` into the new ctb.rs adapter with `StdaGxtb`.
- The sTDA request method is selected by the calculator, not supplied as a contradictory hard-coded value by the generic API.
- `StdaResult.method` is derived from the returned spectrum and reports `stdaXtb` or `stdaGxtb`.
- No new ground-state calculation, wavefunction reconstruction, density replacement, correction, or fallback is allowed.

## Tako boundary

- `tako.stda` remains the only script operation. There is no `xstda` operation.
- GFN2 and g-xTB both advertise `stda`; MLIP and DFT remain unsupported.
- The existing sTDA setup uses the normal tight-binding selector. GFN2 remains the default for a newly created sTDA calculation, while a user's explicit g-xTB selection is preserved.
- WASM constructs the selected calculator and returns truthful `engine`, `level_of_theory`, `method`, and nested `excitations.method` fields.
- Script types, API documentation, generated documentation sources, unit tests, WASM tests, and the focused browser flow are updated together.
- The UI adds concise method guidance inside the existing setup rather than a second product surface: GFN2 is the accuracy-first default; g-xTB is the faster experimental alternative. It will not add decorative UI or motion.

## Validation

- ctb.rs: focused unit/integration tests, formatting, clippy/check, and the frozen g-xTB benchmark.
- ase.rs: method-aware capability, result identity, accepted-wavefunction preservation, evaluation-count, and g-xTB water spectrum tests.
- Tako: Rust WASM tests for both methods, TypeScript capability/type/docs tests, build/typecheck, and a real browser click-through for both selector choices.
- The known periodic g-xTB convergence failure remains separately reported and is not treated as introduced by this molecular integration.


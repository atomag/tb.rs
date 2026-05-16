# Solvation Fortran Parity Execution Plan

## Summary

This plan tracks only the remaining solvation parity work under `tblite/src/tblite/solvation`.

- `todo.txt` is the persistent status board.
- This document is the canonical execution spec.
- The runtime task list must always mirror the current active slice from `todo.txt`.
- No work outside solvation is in scope except the minimum Rust/xTB plumbing needed to prove solvation parity.

## Tracking Rules

Use one status source and one execution spec:

- `todo.txt`: persistent state of each upstream file and explicit parity blockers
- this document: current state, missing behavior, dependencies, proof gates, and definition of done

Runtime task-list rules:

- Keep at most 5 active tasks in the session task list.
- Every active task must map directly to one `todo.txt` item.
- Close a task only after its proof command passes and `todo.txt` is updated.
- Do not introduce fallback behavior to make a task green.

Standard proof commands:

- `cargo test -p tblite solvation -- --nocapture`
- `cargo test -p tblite --test solvation_integration -- --nocapture`
- `cargo test -p tblite --test solvation_parity -- --nocapture`

Standard parity tolerances:

- energies and component energies: `<= 1e-8 Ha`
- radii, areas, scalar solver outputs: `<= 1e-8`
- gradients: `<= 1e-6 Ha/Bohr`
- neutral-system summed gradient norm: `<= 1e-10`

## Execution Order

Work in this fixed order:

1. Parity harness expansion
2. GFN2 ALPB/Born/data parity
3. Shared surface and derivative parity cleanup
4. GFN2 CDS/data parity
5. `cpcm_dd.f90` Rust port
6. `cpcm.f90` rewrite around ddCOSMO backend
7. `data.f90` schema and alias completion
8. `solvation.f90` final assembly parity
9. GFN1 branches on the same stack
10. Flip strict parity gates from ignored to required

## Task Matrix

### `solvation/type.f90`

- Rust target: `crates/tblite/src/solvation/type.rs`
- Current state: module exists and is in use
- Missing work: verify lifecycle/state semantics against upstream component contract
- Dependencies: none
- Proof: solvation unit tests plus fixture-backed replay through `solvation_parity`
- Done when: component/state behavior matches upstream and no caller-visible divergence remains

### `solvation/input.f90`

- Rust target: `crates/tblite/src/solvation/input.rs`
- Current state: module exists and is in use
- Missing work: verify canonical input assembly, method/flavor mapping, and unsupported-case errors
- Dependencies: `type.f90`
- Proof: builder/integration coverage in solvation tests and parity replay
- Done when: Rust input assembly matches upstream selection semantics with no hidden fallback

### `solvation/shift.f90`

- Rust target: `crates/tblite/src/solvation/shift.rs`
- Current state: translated and integrated
- Missing work: fixture-proof the state handling and standard-state correction behavior
- Dependencies: `input.f90`, `data/shift.f90`
- Proof: parity fixtures that include shift-bearing cases
- Done when: shift terms and solution-state handling are fixture-proven

### `solvation/data/shift.f90`

- Rust target: `crates/tblite/src/solvation/shift.rs`, `crates/tblite/src/solvation/data.rs`
- Current state: Rust tables exist
- Missing work: verify full solvent and state coverage against upstream data
- Dependencies: none
- Proof: shift-bearing fixtures across ALPB and GBSA families
- Done when: all referenced upstream shift entries are loaded without substitution

### `solvation/data/alpb.f90`

- Rust target: `crates/tblite/src/solvation/data.rs`, `crates/tblite/src/solvation/alpb.rs`, `crates/tblite/src/solvation/born.rs`
- Current state: partial table coverage is present
- Missing work: exact alias coverage, GFN2 and GFN1 table selection, radius-source parity, and parameter loading parity
- Dependencies: none
- Proof: ALPB and GBSA fixtures across neutral, charged, and extended-solvent cases
- Done when: all upstream ALPB/GBSA solvent entries map 1:1 and no heuristic radius fallback remains in the canonical path

### `solvation/born.f90`

- Rust target: `crates/tblite/src/solvation/born.rs`
- Current state: translated core exists
- Missing work: exact descreening, scaling, offset, and cache-state parity; fixture-proof direct vs cached behavior
- Dependencies: `data/alpb.f90`
- Proof: ALPB/GBSA parity fixtures and cached-vs-direct gradient checks
- Done when: Born radii and related derivatives meet fixture tolerances

### `solvation/alpb.f90`

- Rust target: `crates/tblite/src/solvation/alpb.rs`
- Current state: translated core exists
- Missing work: exact energy, shape term, and cached-gradient parity across supported flavors
- Dependencies: `born.f90`, `data/alpb.f90`
- Proof: GFN2 neutral and charged ALPB/GBSA fixtures
- Done when: electrostatic component energies and gradients hit strict parity thresholds

### `solvation/surface.f90`

- Rust target: `crates/tblite/src/solvation/surface.rs`, `crates/tblite/src/solvation/gradient.rs`, `crates/tblite/src/solvation/lebedev.rs`
- Current state: translated surface core exists; parity shortcuts remain
- Missing work: eliminate simplified derivative helpers and remove the Lebedev order-65 fallback from canonical execution
- Dependencies: none
- Proof: CDS/C-PCM fixtures plus translational-invariance checks
- Done when: surface state is reused consistently by CDS and C-PCM, unsupported grids error explicitly, and no simplified derivative path remains

### `solvation/data/cds.f90`

- Rust target: `crates/tblite/src/solvation/cds.rs`, `crates/tblite/src/solvation/data.rs`
- Current state: GFN2 ALPB-only coverage is wired
- Missing work: GFN2 GBSA tables, GFN1 tables, full solvent alias coverage, and exact parameter loading semantics
- Dependencies: `surface.f90`
- Proof: CDS-heavy fixtures across ALPB and GBSA families
- Done when: CDS parameter selection matches upstream for all supported method/flavor pairs

### `solvation/cds.f90`

- Rust target: `crates/tblite/src/solvation/cds.rs`, `crates/tblite/src/solvation/gradient.rs`
- Current state: partially translated
- Missing work: full SCF-coupled CDS behavior, potential contribution, and geometry gradients from translated cached state
- Dependencies: `surface.f90`, `data/cds.f90`, `cm5.f90`
- Proof: CDS fixture matrix and strict parity replay
- Done when: CDS energy/potential/gradient behavior is fixture-proven and no simplified gradient helper remains on the canonical path

### `solvation/cm5.f90`

- Rust target: `crates/tblite/src/solvation/cm5.rs`
- Current state: translated and integrated
- Missing work: prove charge-correction behavior in the full solvation stack, especially where CDS depends on it
- Dependencies: none
- Proof: charged CDS fixtures and integration tests
- Done when: CM5-coupled solvation behavior matches upstream for supported method families

### `solvation/cpcm_dd.f90`

- Rust target: `crates/tblite/src/solvation/cpcm_dd.rs`
- Current state: partial Rust port with translated domain-decomposition state, geometry update, cavity weighting, direct solve, adjoint solve, derivative, zeta paths, and debug spherical dumps; upstream names `new_domain_decomposition`, `ddupdate`, `wghpot`, `prtsph`, `solve_cosmo_direct`, `solve_cosmo_adjoint`, `jacobi_diis`, `adjrhs`, `fdoka`, `fdokb`, and `fdoga` are exposed.
- Missing work: fixture-proof full solver state against upstream rather than only internal fixed-point behavior.
- Dependencies: `surface.f90`
- Proof: C-PCM fixtures must compare solver state and energy/gradient outputs, not just total energies
- Done when: a dedicated Rust ddCOSMO backend exists and is used by the canonical C-PCM path

### `solvation/cpcm.f90`

- Rust target: `crates/tblite/src/solvation/cpcm.rs`
- Current state: translated C-PCM input/constructor, ddCOSMO-backed runtime cache, energy, potential, gradient, and upstream helper names `get_coulomb_matrix`, `get_psi`, `get_phi`, and `efld` are wired into the canonical path.
- Missing work: fixture-proof full C-PCM/ddCOSMO solver state against upstream and tighten any remaining gradient parity gaps.
- Dependencies: `cpcm_dd.f90`, `surface.f90`, `data.f90`
- Proof: neutral and charged C-PCM parity fixtures plus solver-state comparisons
- Done when: energy, potential, and gradient all come from the translated ddCOSMO path and match fixtures within tolerance

### `solvation/data.f90`

- Rust target: `crates/tblite/src/solvation/data.rs`
- Current state: partial schema/table support exists
- Missing work: exact upstream solvent-data schema, alias handling, and method/flavor availability
- Dependencies: `data/alpb.f90`, `data/cds.f90`, `data/shift.f90`
- Proof: solvent lookup tests and parity fixtures using extended solvents such as `dioxane` or `woctanol`
- Done when: the Rust data layer reflects upstream solvent coverage and rejects unsupported combinations explicitly

### `solvation/solvation.f90`

- Rust target: `crates/tblite/src/solvation/mod.rs`, `crates/tblite/src/xtb/calculator.rs`, `crates/tblite/src/xtb/singlepoint.rs`
- Current state: Rust assembly exists but still reflects partially translated component behavior
- Missing work: final component composition order, result accumulation semantics, and end-to-end parity once all submodules are complete
- Dependencies: all solvation component files
- Proof: strict parity fixtures and integration tests across ALPB, GBSA, C-PCM, CDS, and shift combinations
- Done when: the full Rust solvation stack reproduces upstream assembly behavior without special cases

## Fixture Requirements

The checked-in fixture set must cover, at minimum:

- neutral ALPB: `H2O`, `CH3OH`, `CH4`
- charged electrostatics: `NH4+`, `NO3-`
- CDS-heavy organics: `benzene`, `acetone`, `hexane`
- one extended solvent: `dioxane` or `woctanol`
- one shift-bearing standard-state case

Each fixture must record:

- total solvation energy
- per-component energies
- Born radii
- surface areas
- ASC or ddCOSMO state sufficient to prove the solver path
- Cartesian gradients where upstream exposes them

## Completion Rule

The solvation task is complete only when all of these are true:

- every file task above is marked done in `todo.txt`
- the strict parity test is no longer `#[ignore]`
- `cargo test -p tblite solvation -- --nocapture` passes
- `cargo test -p tblite --test solvation_integration -- --nocapture` passes
- `cargo test -p tblite --test solvation_parity -- --nocapture` passes
- no fallback or simplified path remains in the canonical solvation execution route

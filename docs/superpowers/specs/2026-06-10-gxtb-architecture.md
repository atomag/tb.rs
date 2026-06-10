# g-xTB Architecture Spec

Date: 2026-06-10

## Goal

Build g-xTB as its own model stack while reusing existing Rust infrastructure where
the data flow actually matches. The implementation source of truth is:

1. `ref/xtb-gxtb` binary behavior and decompiled code.
2. Clean C references generated from decompiled findings.
3. `c2rust` output as an intermediate translation check.
4. Safe, idiomatic Rust ports using existing `tblite` infrastructure,
   `ndarray`, and `nalgebra`.
5. The paper/SI for naming, decomposition, and sanity checks.

## Integration Boundary

g-xTB is not a GFN2 parameter variant. The current `XtbCalculator.repulsion:
EffectiveRepulsion` path only sees `Structure`, but the decompiled g-xTB repulsion
path depends on EEQBC charges and g-xTB coordination numbers:

```text
scaled_zeff(i) = rep_zeff(Z_i) * (1 - rep_q(Z_i) * q_eeqbc(i))
alpha_i = rep_alpha(Z_i) * (1 + rep_cn(Z_i) * (sqrt(CN_i + 1e-12) - 1e-6))
```

Therefore g-xTB components must be wired through a g-xTB runtime state, not through
GFN-only structure callbacks or Mulliken-charge substitutions.

The first code boundary is `crates/tblite/src/xtb/gxtb.rs`:

- `GxtbAtomMap`: fixed atom/element indexing for a structure.
- `Eeqbc2025Model`: fixed atom/element boundary for the decompiled EEQBC2025
  `xvec`/`amat`/`cmat` charge-equilibration path.
- `GxtbRepulsionModel`: owns decompiled repulsion parameter tables.
- `GxtbRepulsionInput`: explicit geometry, translations, CN, and EEQBC charges.
- `GxtbModelCache`: geometry-sized EEQBC2025 and component caches.
- `GxtbModel`: validates state and routes to the safe repulsion port.

This is not yet `CalculatorBuilder::gxtb`. It is the safe insertion point for the
decompiled EEQBC, CN, q-vSZP, and parameter-extraction work that must happen before
a complete calculator can run.

## Missing Components

The missing pieces fall into five dependency layers:

1. Parameter source

   `export_gxtb_param` or rodata extraction must recover real g-xTB tables. No
   production g-xTB component should use guessed constants.

2. Descriptor and basis state

   EEQBC2025 charges, multiple g-xTB CN models, q-vSZP basis construction, and
   charge/CN-dependent basis descriptors are prerequisites for most other terms.

3. One-electron assembly

   Core increment, g-xTB H0, and ACPs must feed the existing matrix/basis assembly
   path where possible. CEH diatomic-frame utilities are candidates for reuse, but
   parity decides reuse.

4. SCF charge-potential terms

   Repulsion, D4S-rev, shell-resolved first/second/third-order TB, fourth-order
   onsite TB, and g-xTB multipole terms should use the existing interaction/cache
   style when their interface is atom/shell potential based.

5. Dense Fock terms

   Range-separated Mulliken Fock exchange and onsite exchange correction need a
   new SCF hook that can add full density-matrix-dependent Fock contributions each
   iteration. `InteractionType` atom/shell potentials are not enough.

## Required Pipeline

Every missing component follows this path:

1. Identify symbols and call graph with `rz-bin`, `rizin`, and strings.
2. Save targeted decompiler output under `tmp/decomp/gxtb/`.
3. Write a cleaned C reference under `tmp/c2rust/gxtb_<component>.c`.
4. Compile the C reference with `clang`.
5. Transpile with `c2rust` and compile generated Rust as a standalone check.
6. Port to safe Rust in the matching crate module.
7. Add red tests before implementation, then parity tests against binary fixtures.
8. Update `docs/gxtb-implementation-tracker.md` and
   `docs/gxtb-binary-and-theory-analysis.md`.

## Next Order

1. Extract real g-xTB parameter tables or prove `export_gxtb_param` is not callable.
2. Decompile/port EEQBC2025 charge model.
3. Decompile/port the g-xTB CN variants needed by repulsion and q-vSZP.
4. Replace synthetic repulsion unit-test tables with extracted binary tables.
5. Add the first Rust-vs-binary repulsion fixture that uses recovered EEQBC/CN.
6. Port q-vSZP basis and g-xTB H0 enough to build a single-point skeleton.
7. Add dense Fock SCF plumbing before implementing exchange.

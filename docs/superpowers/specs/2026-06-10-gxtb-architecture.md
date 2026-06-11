# g-xTB Architecture Spec

Date: 2026-06-10

## Goal

Build g-xTB as its own model stack while reusing existing Rust infrastructure where
the data flow actually matches. The implementation source of truth is:

1. Open references where available, especially `ref/qvSZP`,
   `ref/qvSZP/q-vSZP_basis/basisq_gxtb`, `ref/multicharge`, `ref/tblite`, and
   `ref/ptb`.
2. `ref/xtb-gxtb` binary behavior and decompiled code for closed g-xTB state,
   routing, and parameter tables that are not present in the open references.
3. Clean C references generated from decompiled findings.
4. `c2rust` output as an intermediate translation check.
5. Safe, idiomatic Rust ports using existing `tblite` infrastructure,
   `ndarray`, and `nalgebra`.
6. The paper/SI for naming, decomposition, and sanity checks.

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
- `GxtbCoordinationNumbers`: one owned array per g-xTB SI Sec. 1.4 CN channel.
- `GxtbPreScfState`: explicit geometry, translations, EEQBC/q-vSZP charges,
  q-vSZP effective charges, and the named CN channels that feed q-vSZP, H0,
  repulsion, D4S-rev, TB, and Mulliken-Fock terms.
- `GxtbRepulsionInput`: explicit geometry, translations, internal CN, and
  EEQBC charges.
- `GxtbModelCache`: geometry-sized EEQBC2025 and component caches.
- `GxtbModel`: validates state and routes to the safe repulsion port.

This is not yet `CalculatorBuilder::gxtb`. It is the safe insertion point for the
source-backed q-vSZP/EEQBC/CN work and the decompiled parameter/routing work that
must happen before a complete calculator can run. q-vSZP should not go through
the decompile pipeline except to validate closed g-xTB caller state around it.

## Current Paper Alignment

The staged Rust implementation is now a real pre-SCF/component foundation, but
not a runnable g-xTB calculator. Compared with the g-xTB SI Eq. 15 decomposition:

- **Implemented with source/decompile backing:** EEQBC2025 finite/PBC charge
  solves, q-vSZP table parsing/effective charges/normalization/`BasisSet`
  lowering, the separate H0-adapted q-vSZP lowering, non-gradient
  charge-dependent repulsion energy and charge potential, extracted
  H0/ACP/repulsion parameter tables, the ACP local operator, and the x64
  semantic g-xTB H0 object shape. First-order onsite/offsite shell TB and the
  screened second-order shell Coulomb/TB kernel are implemented from SI
  Sec. 1.9/1.10 plus x64/ARM64 binary fixtures. ARM64 runtime probes currently
  confirm the H0 object register plus self-energy, CN-shift, `shpoly2`,
  `shpoly4`, `hscale`, radius, sigma/pi/delta, `diat_trafo`, and final
  writeback views.
- **Partially aligned:** H0 uses the SI Sec. 1.3 diatomic-frame scaled overlap,
  the SI Sec. 1.7 Wolfsberg form, and recovered binary H0 slots
  `shpoly = 0`, `shpoly2`, `shpoly4`, and `rad`. The ignored water full-H0 gate
  still fails at the shell-pair scalar level: O(s)-H(s) is nearly matched,
  O(p)-H(s) is too strong, and H-H is too weak. This is no longer an AO
  orientation, ordinary-overlap, diatomic-transform, H0 table, or final
  writeback issue; the active gap is the H0-specific source block and state
  fed into the transform/writeback path.
- **Known paper/binary tension:** SI Eq. 67 presents a first-order shell
  polynomial, but the closed generic H0 object carries separate square-root,
  linear, and quadratic-distance slots. The binary vtable sets the base
  square-root slot to zero and supplies non-zero `shpoly2`/`shpoly4`; production
  Rust must follow that binary contract while documenting it as a closed
  implementation extension to the printed equation.
- **Still missing from Eq. 15:** atomic increment wiring, full one-electron
  `HEHT + HACP` calculator assembly, broader shell-TB molecule parity,
  third/fourth-order shell TB, anisotropic electrostatics, spin polarization, range-separated
  Mulliken-Fock exchange, onsite Fock exchange correction, self-consistent
  D4S-rev, gradients, and the public `CalculatorBuilder::gxtb`.
- **Main architecture gap:** the existing SCF potential machinery is not enough
  for g-xTB exchange. The paper explicitly requires full Fock-matrix DIIS
  because the non-local exchange terms are density-matrix based.

## Missing Components

The missing pieces fall into five dependency layers:

1. Parameter source

   Many real g-xTB tables have been recovered from rodata/object extraction:
   EEQBC, q-vSZP/H0-adjacent values, ACP, and repulsion. Remaining components
   still need the same treatment. No production g-xTB component should use
   guessed constants.

2. Descriptor and basis state

   EEQBC2025 charges, normal q-vSZP basis construction, and H0-adapted q-vSZP
   basis construction exist, and the pre-SCF state can hold distinct CN
   channels. The missing work is production CN providers for q-vSZP,
   H0/internal TB/repulsion/MFX, and D4S-rev, plus binary source-block parity
   for the H0-adapted basis path.

3. One-electron assembly

   Core increment, g-xTB H0, and ACPs must feed the existing matrix/basis
   assembly path where possible. H0 and ACP local pieces exist, but H0
   full-matrix parity and calculator-level `HEHT + HACP` assembly are not
   finished. The generic H0 gradient path is not a valid g-xTB gradient path yet
   because it still uses the legacy one-slot shell polynomial metadata rather
   than the recovered `shpoly`/`shpoly2`/`shpoly4` H0 object shape.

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

## Current Next Order

1. Finish H0 matrix parity before broadening the calculator surface. The current
   implementation has real q-vSZP shell metadata, recovered scalar H0 tables,
   exact `get_rad`/`get_shpoly2`/`get_shpoly4` accessors, recovered
   `new_gxtb_h0spec`/`get_hscale`, CEH-style diatomic-frame scaled overlap, and
   a separate H0-adapted q-vSZP basis path. The x64 generic H0 semantic slot
   layout is recovered and mirrored, and ARM64 runtime probes rule out
   self-energy, CN-shift, `shpoly2`, `shpoly4`, `hscale`, radius,
   sigma/pi/delta scales, `diat_trafo`, and final symmetric writeback as the
   current water mismatch. The remaining blocker is the binary source-block and
   shell-pair scalar state before writeback: post-adaptation shell levels,
   H0-adapted q-vSZP integral/source construction, polynomial factors if any
   are still missing, and same-center/offsite branch rules.
2. Extend molecule-level H0 fixture extraction from the g-xTB binary. The
   current LLDB helper reproduces the water overlap/H0 wrapper matrices and
   identifies the ARM64 descriptors as `stack0 -> overlap` and
   `stack3 -> hamiltonian`. More fixtures and deeper breakpoints are still
   needed for shell descriptors, shell energies, and intermediate
   `S^sc`/scalar data.
3. Turn the typed pre-SCF boundary into a real producer boundary for all g-xTB
   CN channels and make its normal/H0-adapted q-vSZP basis paths the only
   production basis sources for g-xTB components. EEQBC finite/PBC charges are
   implemented, but q-vSZP, H0/internal TB/repulsion/MFX, and D4S-rev CN
   channels are still supplied by tests or explicit callers.
4. Wire `HEHT + HACP` as the first one-electron g-xTB matrix once H0 parity is
   fixed. ACP tables and the local operator exist; the calculator/cache layer
   still needs to add them to the one-electron matrix and validate the combined
   contribution against binary fixtures.
5. Broaden first- and second-order shell TB parity beyond water. Their
   shell-potential machinery now exists; third/fourth-order, spin, and
   dispersion terms should build on that verified shape.
6. Add anisotropic electrostatics and then dense exchange plumbing. Existing
   `InteractionType` atom/shell potentials are not enough for range-separated
   Mulliken Fock exchange; the SCF loop needs a density-matrix-dependent dense
   Fock contribution hook.
7. Add D4S-rev after charge/Fock plumbing is stable, then expose
   `CalculatorBuilder::gxtb` only after the one-electron and first SCC terms are
   parity-gated.

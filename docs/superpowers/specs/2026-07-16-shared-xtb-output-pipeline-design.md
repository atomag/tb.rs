# Shared GFN2/g-xTB Output Pipeline Design

## Goal

Make GFN2-xTB and g-xTB use one maintained execution and artifact pipeline for
electronic-temperature control, staged annealing, wavefunction restart files,
density archives, Molden files, and Gaussian cube files. GFN1-xTB and
IPEA1-xTB remain outside this migration until their theory implementations are
recovered to the same standard.

## Scope

The first supported methods are GFN2-xTB and g-xTB. Both methods expose:

- method-default or explicitly requested electronic temperature;
- optional staged electronic-temperature annealing ending at the requested
  target temperature;
- final wavefunction/restart NPZ output;
- AO density/basis NPZ output;
- Molden atoms, spherical GTO basis, orbital energies, occupations, spins, and
  coefficients;
- total-density, spin-density, and selected-orbital Gaussian cube files.

The existing energy, gradient, stress, charge, and wavefunction-derived results
remain owned by the normal single-point calculation. Artifact writing consumes
the accepted final wavefunction and must not recompute or alter the result.

## Shared execution boundary

`xtb::execution` owns the method-aware run boundary. It accepts an
`XtbCalculator`, structure, and `AccuracySettings`, and returns a single result
bundle containing the `SinglepointResult` and final `Wavefunction`. The basis
remains calculator-owned and is borrowed by artifact writers. The command-line
application must no longer assemble a parallel g-xTB result path.

The execution boundary explicitly supports GFN2-xTB and g-xTB. Requests for
advanced execution/artifact behavior on GFN1-xTB or IPEA1-xTB return a clear
unsupported-method error rather than silently using their current naive path.

## Electronic-temperature policy

Electronic temperature has two sources:

1. `MethodDefault`: 300 K in Hartree for GFN2-xTB and zero for g-xTB, retaining
   existing default behavior and parity.
2. `Explicit(kT)`: a finite, non-negative Hartree value supplied through the
   API or `--electronic-temperature`; it is honored by both GFN2-xTB and g-xTB.

Annealing resolves its final target once, then gives every bootstrap and final
SCF stage an explicit temperature. No method-specific override may replace an
annealing-stage temperature. The final wavefunction records the final target
in `Wavefunction::kt`; bootstrap states are only warm starts.

## Artifact model

`xtb::artifacts` receives a completed execution result plus one declarative
request. It validates method support, output path collisions, wavefunction and
basis dimensions, spin/orbital selectors, and grid definitions before opening
output files. It then writes:

- restart/wavefunction NPZ through the existing wavefunction restart module;
- density/basis NPZ through a shared library writer moved out of the CLI;
- Molden through `io::molden`;
- cube outputs through `io::cube`.

The request may contain multiple orbital cubes. A failure identifies the
artifact and path that failed. Existing unrelated output files are never used
as fallbacks.

## Molden format

The Molden writer is stream-based and deterministic. It emits `[Molden
Format]`, `[Title]`, `[Atoms] AU`, `[GTO]`, spherical-shell markers such as
`[5D]`, and `[MO]`. It validates basis shell coverage and wavefunction shapes.
Restricted occupations are written as Molden alpha occupations on the 0--2
scale. Unrestricted alpha and beta orbitals are emitted separately on the 0--1
scale. AO coefficients are reordered only by an explicitly tested mapping from
the internal spherical AO convention to Molden convention.

The checked-in released g-xTB Molden fixtures provide format and ordering
evidence; numerical validation reconstructs orbital normalization in the
internal overlap metric rather than depending on arbitrary orbital signs.

## Cube formats

Cube evaluation supports:

- total density, summing all density channels;
- spin density, alpha minus beta, rejected for restricted wavefunctions;
- one selected molecular orbital from a requested spin channel.

Finite systems use a padded orthogonal bounding box. Periodic systems use the
structure lattice vectors and cover one unit cell with spacing-derived grid
dimensions. The library API uses zero-based spin/orbital indices; the CLI uses
`alpha`/`beta` and one-based integer or frontier selectors (`homo`, `lumo`, and
offsets).

## CLI migration

`tb run` maps flags into one `XtbArtifactRequest`:

- existing `--restart`, `--wfn`, `--density`, and `--cube`;
- `--molden [FILE]`;
- `--spin-density-cube [FILE]`;
- repeatable `--orbital-cube SPIN:SELECTOR:FILE`.

The CLI remains responsible for parsing and user-facing error context. It does
not own scientific serialization or grid evaluation.

## Verification

Tests are written before each behavior. Coverage includes method-default and
explicit temperatures, actual elevated g-xTB annealing stages, final target
restoration, GFN2 and g-xTB result bundles, restart round trips, restricted and
unrestricted Molden files, total/spin/orbital cubes, periodic grids, selector
validation, path collisions, and end-to-end CLI output. Existing g-xTB final
energy/force/stress/charge/wavefunction parity tests remain mandatory.

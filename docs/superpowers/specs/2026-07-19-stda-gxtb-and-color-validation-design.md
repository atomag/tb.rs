# STDA on g-xTB and Color Validation Design

## Objective

Add an explicitly experimental sTDA response route that consumes the accepted
g-xTB basis and wavefunction in memory. Support molecular and Gamma-point
periodic structures, restricted and unrestricted orbitals, excitation spectra,
sum-over-states response, and the existing closed-shell real undamped linear
response. Validate the wiring against released g-xTB and `std2` boundaries, then
produce a report-only comparison against measured absorption and color data.

This feature is named `StdaGxtb`. It means the existing sTDA-xTB response kernel
evaluated on g-xTB orbitals. It does not claim that upstream `std2` or the g-xTB
paper defines an official g-xTB excited-state method.

## Non-goals

- Do not add or fit a g-xTB correction, coefficient, damping function, energy
  shift, selector, periodic-image weight, or fallback route.
- Do not rename generic Molden interoperability as official upstream support.
- Do not implement XsTDA or the `std2 -wB97MV` range-separated kernel in this
  feature.
- Do not claim a periodic optical theory beyond the current Gamma-point,
  minimum-image molecular sTDA kernel.
- Do not use chemical residuals to change production formulas.
- Do not present normalized transmission swatches as predictions of a specific
  experimental concentration.
- Do not add an external LAPACK dependency.

## Evidence boundary

The production route reuses the existing sTDA constants and equations without
modification. The new wiring is pinned by named released-binary boundary
captures:

1. released g-xTB orbital, occupation, basis, and Molden output for a
   closed-shell molecule containing only s/p shells;
2. released g-xTB output for a molecule containing an f shell;
3. released g-xTB unrestricted output for an open-shell molecule; and
4. `std2` results from the s/p/d-only Molden files with the existing sTDA-xTB
   parameters stated explicitly: `-ax 0.5 -al 2.0 -be 4.0 -kshift`.

The released g-xTB UO2Cl2 Molden capture contains an f shell and 42 spherical
MOs, but the checked-in `std2` build stops on its internal MO-normalization
check after parsing that file. Therefore `std2` is not used as an f-shell
oracle. The f-shell gate instead combines the released g-xTB Molden boundary,
the checked-in tblite source-exact transform, and direct normalization and
atom-pair-charge tests. The incompatibility is retained as provenance rather
than bypassed with a fallback input style.

Each capture records executable SHA-256, host architecture, full command,
input geometry, charge/spin, Molden threshold, and output hashes. Small parsed
fixtures live under `crates/stda/tests/fixtures/gxtb/`; raw scratch directories
remain outside the repository. No result is copied from a residual or inferred
from the Rust implementation.

The spherical-to-Cartesian coefficient transform through f shells comes from
the checked-in tblite transform already translated in
`crates/tb/src/integral/overlap.rs`. A focused test pins the coefficient
transform independently before STDA uses it.

## Library architecture

### Public adapter

`stda` exposes two new functions:

```rust
pub fn compute_gxtb_spectrum(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    request: ExcitationRequest,
) -> Result<PropertyResult>;

pub fn compute_gxtb_transition_response(
    structure: &Structure,
    calculator: &XtbCalculator,
    ground_state: &SinglePointResult,
    request: TransitionResponseRequest,
) -> Result<PropertyResult>;
```

The adapter verifies that `calculator` is the g-xTB model and uses its accepted
basis. The caller owns the ground-state run. This keeps the STDA crate dependent on
`tb` without introducing a cyclic `tb -> stda -> tb` dependency. It also makes
the accepted final wavefunction, basis, convergence state, and SCF settings
visible at the boundary.

The property enums gain `ExcitationMethod::StdaGxtb`,
`TransitionResponseMethod::StdaGxtbSos`, and
`TransitionResponseMethod::StdaGxtbLinearResponse`. Existing `StdaXtb` behavior
and output remain unchanged.

### Imported response state

`ground.rs` converts the calculator's `BasisSet` plus accepted
`SinglePointResult` into the
internal response state without recomputing a ground state:

- copy each global shell's contracted Gaussian descriptor and atom mapping;
- validate AO, MO, energy, occupation, shell, atom, and spin dimensions;
- compute overlap and electric-dipole matrices using the imported basis and the
  current molecular or periodic lattice;
- for restricted closed shells, sum raw alpha and beta occupations into the
  existing 0-to-2 closed-shell convention;
- for unrestricted calculations, preserve separate alpha and beta coefficient,
  energy, and occupation arrays and use the integral `nuhf` value;
- reject restricted odd-electron inputs because one coefficient/energy channel
  cannot represent the open-shell response expected by `std2`; the caller must
  run g-xTB with spin polarization;
- reject an unconverged result or malformed wavefunction before response
  construction.

No orbital energy shift is applied. The g-xTB MO energies are consumed exactly
as returned by the accepted SCF result.

### Basis and f-shell support

The existing response-basis type gains a constructor from `BasisSet`. Response
code uses only shell CGTOs, angular momenta, atom maps, and AO offsets from an
imported basis. Ground-state-only metadata remains confined to the legacy
xtb4stda constructor.

The Lowdin atom-pair charge path continues to use a Cartesian overlap basis for
`std2` parity. Its spherical MO coefficients are transformed through f shells
using the tblite source-exact Cartesian-to-spherical matrix transpose. The
current s/p/d values must remain bitwise or tightly numerically equivalent to
their existing implementation. Angular momenta above f are rejected explicitly
because the released `std2` reader does not provide the required reference
boundary for this feature.

### Method propagation

The internal response state stores whether it came from `StdaXtb` or
`StdaGxtb`. Spectrum and response outputs propagate that method rather than
hard-coding `StdaXtb`. SOS internally asks for the matching spectrum method.
The real undamped linear-response lane remains closed-shell only for both
ground-state sources.

## Application data flow

For `tb property --method gxtb --kind excitations`:

1. construct the concrete g-xTB calculator;
2. run one ground-state single point;
3. fail if the SCF result is not converged;
4. pass `calculator.basis` and `result.wfn` to
   `stda::compute_gxtb_spectrum`;
5. format the ordinary `PropertyResult::Excitations` output.

Other methods keep the existing standalone `StdaXtb` route. Custom
`--stda-param-vtb` and `--stda-param-xtb` files remain valid only for the
standalone legacy route; the g-xTB adapter rejects them because they describe a
different ground-state model.

The `tb` calculator capability flags remain false for excitations and transition
response. Calling `Calculator::compute_property` cannot invoke `stda` without a
crate cycle, so the public in-memory adapter and application orchestration are
the supported boundaries.

## Periodic and spin semantics

- Molecular, 1D, 2D, and 3D structures reuse the current lattice validation and
  minimum-image response gamma construction.
- A large-cell molecular-limit test pins each periodicity class.
- Periodic results are labeled Gamma-point experimental response and are not
  included in the molecular color benchmark.
- Restricted even-electron and unrestricted open-shell spectra and SOS are
  supported.
- Linear response returns the existing clear closed-shell-only error for
  unrestricted input.

## Spectroscopy and color validation

The comparison is a standalone Python standard-library harness. It never edits
or imports private Rust theory code. It invokes the built CLI, parses excitation
energies and oscillator strengths, computes report metrics, and writes JSON,
CSV, SVG, and Markdown artifacts.

### Data selection

Freeze at least 20 molecular absorption cases with:

- a named experimental source and stable record identifier;
- an explicit neutral molecular form, solvent, and measured absorption maximum;
- a source-backed structure matching that molecular form;
- a visible-valence or near-visible transition rather than a water-like diffuse
  Rydberg target;
- elements covered by the current g-xTB implementation;
- no unresolved aggregation, pH-dependent protonation, or tautomer ambiguity.

Use Deep4Chem or the published comparative UV/Vis dataset for absorption maxima.
Freeze at least eight of those cases with full measured spectra from
PhotochemCAD or another named primary spectral database for the color analysis.
Every downloaded record stores URL, retrieval date, record ID, solvent,
structure source, and SHA-256.

### Spectrum comparison

Report per case and in aggregate:

- lowest bright-state and dominant-band energy in eV and nm;
- signed and absolute absorption-maximum error;
- oscillator-strength rank of the matched dominant band;
- UV/visible classification agreement;
- normalized spectral cosine similarity for full-spectrum cases.

The predicted stick spectrum is broadened only for visualization and shape
comparison using the source `std2/g_spec` Gaussian convention: width 0.20 eV is
the half-width at `1/e` maximum. The report also includes 0.10 and 0.30 eV
sensitivity views. These are named visualization widths, not fitted correction
parameters, and they never alter excitation energies.

### Color comparison

For full-spectrum cases, interpolate experimental and predicted absorbance onto
the same 380-to-780 nm grid. Normalize each spectrum to peak absorbance 1.0 to
compare spectral shape independently of unknown concentration. Convert
`T(lambda) = 10^(-A(lambda))` under CIE standard illuminant D65 and the CIE 1931
2-degree observer to XYZ, CIELAB, and display sRGB. Report CIEDE2000 difference
and side-by-side swatches. Vendor the official CIE tables with source URLs and
hashes; do not synthesize color-matching data.

The report labels these as normalized transmission colors. It does not claim a
specific solution concentration, path length, fluorescence color, solid-state
appearance, or periodic material color.

## Error handling

- Dimension, spin, occupation, non-finite value, missing virtual-space, and
  unsupported angular-momentum errors name the failing boundary.
- An unconverged g-xTB ground state never enters STDA.
- Missing experimental data remains a visible unavailable field; no neighboring
  molecule or solvent is substituted.
- A failed molecule remains a failed report row while independent cases
  continue.
- Benchmark discovery, candidate rejection, and sensitivity sweeps cannot
  authorize production code.

## Test strategy

1. Unit-test method enum propagation and request validation.
2. Unit-test restricted and unrestricted wavefunction import, including
   occupation conversion and malformed dimensions.
3. Unit-test the source-exact s/p/d/f spherical-to-Cartesian coefficient
   transform before using it in response charges.
4. Pin released g-xTB and `std2` closed-shell s/p/d boundary fixtures with
   non-vacuous energy, oscillator-strength, and atom-pair-charge assertions.
   Pin f shells separately with released g-xTB normalization and direct
   atom-pair-charge assertions, and retain the observed `std2` normalization
   failure as provenance rather than an expected production route.
5. Test open-shell spectra and SOS plus the expected linear-response rejection.
6. Test molecular translation/rotation invariants and all periodic large-cell
   limits.
7. Test the CLI g-xTB route performs one accepted ground-state calculation and
   reports `StdaGxtb` results.
8. Unit-test spectral broadening, wavelength/energy conversion, XYZ/Lab/sRGB,
   CIEDE2000, record validation, and deterministic report generation against
   small hand-checkable fixtures.
9. Run the full frozen benchmark as a report job, not as a hard numerical unit
   test.

## Acceptance

Core support is complete when all focused and regression tests pass, the named
released boundaries are reproducible, s/p/d behavior is unchanged, f-shell
inputs execute, open-shell and periodic contracts are pinned, and the CLI emits
an explicitly experimental `StdaGxtb` spectrum without disk interchange.

The comparison is complete when at least 20 absorption cases and eight
full-spectrum color cases have been attempted, provenance is machine-readable,
all failures remain visible, the report separates engineering parity from
chemical accuracy, and no benchmark residual has changed production theory.

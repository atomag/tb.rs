# g-xTB Chemical Validation Panel Design

## Objective

Determine whether the recovered Rust g-xTB implementation reproduces useful chemical
information, not merely isolated scalar energies. Run native Rust and the released x86
g-xTB binary on identical geometries, compare final observables, and report chemically
meaningful trends without adding a new production gate or changing theory code.

## Non-goals

- No fitting, residual correction, fallback geometry, or production formula change.
- No cycle-by-cycle SCF parity requirement.
- No external LAPACK substitution.
- No claim that an electronic reaction energy is an experimental 298 K enthalpy.
- No interpolation over failed or nonconverged points.

## Experiment matrix

### Molecular rigid scans

1. HF: 0.70 through 1.30 Angstrom in 0.05 Angstrom steps, then 1.50,
   2.00, 2.50, and 3.00 Angstrom.
2. CO: 0.85 through 1.45 Angstrom in 0.05 Angstrom steps, then 1.60,
   2.00, and 2.50 Angstrom.
3. UO2Cl2: symmetrically scale both U-O vectors by 0.88, 0.91, 0.94,
   0.97, 1.00, 1.03, 1.06, 1.09, and 1.12 while holding U-Cl fixed.

### Periodic response

Fe3O4 magnetite primitive cell at V/V0 of 0.94, 0.97, 1.00, 1.03,
and 1.06. Scale the lattice by `(V/V0)^(1/3)`, preserve fractional
coordinates, and use the established UHF=4 setting.

### Reaction panel

1. H2 + F2 -> 2 HF.
2. CO + H2O -> CO2 + H2.

Optimize each molecular species with the named released g-xTB binary in Docker once,
then evaluate both implementations on that exact final geometry. This deliberately
keeps geometry-optimizer behavior outside the Rust theory comparison. If the released
optimization does not converge, report the failure and do not substitute another geometry.

## Execution architecture

`scripts/run_gxtb_chemical_validation.py` is a thin orchestration and reporting layer.
It creates deterministic input geometries, invokes native `target/release/tb`, invokes
the released g-xTB binary inside the configured Docker/QEMU container, parses final
files and standard output, computes comparisons, and writes machine-readable and human
readable artifacts. It does not import or modify calculator internals.

Every point receives its own work directory. Native Rust always runs on the host. The
released binary always runs in Docker. Both receive the same coordinate file, charge,
spin, and periodic lattice.

## Recorded observables

For every available point:

- convergence state and SCF cycle count;
- total energy;
- Cartesian gradient or force;
- atomic charges;
- Wiberg bond orders when emitted consistently by both executables;
- periodic lattice gradient/stress for Fe3O4;
- elapsed wall time and command provenance.

Parity is evaluated only on final products. Each field passes when relative L2 error is
at most `5e-3` or maximum absolute error is at most `5e-5`. Results are reported by
field and point; this experiment introduces no hard repository gate.

## Derived chemical information

- Shift each scan curve to its own minimum and compare shape.
- Fit a local quadratic only to the three points around a discrete minimum. Report the
  fitted equilibrium coordinate and curvature; reject boundary or non-convex fits.
- Convert diatomic curvature to an approximate harmonic wavenumber with the physical
  reduced mass.
- Report charge and WBO smoothness and the largest adjacent-point discontinuity.
- For Fe3O4, report the energy minimum region, stress sign change, and agreement between
  numerical `dE/dV` and reported stress. Do not force an equation-of-state fit.
- Report reaction electronic Delta E from each implementation. Show NIST experimental
  thermochemistry only as separately labeled context because ZPE and thermal corrections
  are absent from the electronic Delta E.

## Reference and provenance policy

Experimental constants come only from named NIST Chemistry WebBook or CCCBDB pages and
are stored with URL, quantity, units, and retrieval date in the report manifest. Binary
comparisons record executable hashes, container identity, host architecture, commands,
input hashes, thread settings, and elapsed times.

## Error handling

- A command timeout, parser failure, or nonconvergence remains a visible failed point.
- Derived quantities omit incomplete neighborhoods rather than interpolating.
- Missing released properties are labeled unavailable, never copied from Rust.
- The harness continues independent points so one failure does not erase the panel.

## Artifacts

The run writes under `reports/gxtb_chemical_validation/`:

- `manifest.json` with provenance and experiment definitions;
- `points.json` and `points.csv` with raw and comparison data;
- `summary.json` with derived quantities;
- SVG plots for all scans and reaction comparison;
- per-point stdout, stderr, inputs, and emitted property files.

It also writes `reports/gxtb_chemical_validation.md`, an answer-first report linking
the raw artifacts and separating parity evidence from experimental context.

## Acceptance

The work is complete when the harness unit tests pass, all selected points have been
attempted on the correct native/Docker split, artifacts are reproducible from the
manifest, and the report plainly states which final observables agree, which do not,
where chemical trends agree, and all caveats. No result is hidden by a global gate.

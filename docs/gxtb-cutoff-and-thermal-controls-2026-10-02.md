# g-xTB cutoff and controlled thermal probes, 2026-10-02

## Scope and status

This continues the [initial stress-response repair](gxtb-stress-consistency-2026-10-02.md).
Subsequent experiments exposed two further numerical issues: a hard revD4 pair
cutoff and an AES Ewald-partition inconsistency. The AES repair is tracked
separately by its owner. Physical g-xTB battery thermal admission remains closed;
the observations below are implementation and numerical-control evidence.

The explicit CPU revD4 cutoff policy passes five regression tests, including
pair-only SCF-policy propagation. Default radii and zero switching widths are
unchanged. The original isolated Python module with hash starting 4b505b4a
predates these follow-on changes and is not the final g-xTB producer.

## Causal localization

At the saved LiC12 geometry, tight SCF and a cloned center state gave isotropic
strain errors of roughly 3.4e-4 Ha. A refined strain ladder exposed electronic
energy jumps of -8.5351e-9 and -2.9032e-9 Ha on compressed geometries. Frozen
density/moment tests excluded H0, overlap, TB and AES as the owners. The frozen
charge revD4 two-body energy reproduced both jumps; ATM remained smooth.

The released numerical truncation drops a nonzero pair tail at 50 Bohr.
An analytic derivative inside a fixed pair list cannot differentiate an energy
jump when that list changes. Tightening the SCF or selecting only a favorable
finite-difference step does not repair that boundary.

The separate LiC6 experiment exposed a much larger AES jump when automatic
Ewald alpha changed. That issue is not attributed to revD4, SCF basin selection,
or a physical phase instability. Correcting its reciprocal tensor coefficients
removed the large jump. Tightened physical-only AES support then restored the
expected quadratic central energy difference down to a strain of 7.8125e-7.
A separate remaining frozen TB scalar jump of approximately -7.31e-10 Ha is now
localized at the same saved LiC6 geometry; the AES fix must not be credited with
closing that distinct support gate. All old scalar energies retain their source
identity.

## Explicit numerical policy

The native builder is:

    Gxtb::default().with_dispersion_cutoff(
        tb::disp::d4::RealspaceCutoff {
            cn: 30.0,
            disp2: 120.0,
            disp3: 70.0,
        },
        [5.0, 5.0],
    )?

All radii and widths are in Bohr. Positive widths opt into a numerical
truncation policy; they do not fit physical parameters or experimental voltage.
Widths above a radius are clamped to that radius. Invalid/nonfinite values and
combination with disabled dispersion or D3 are rejected. Geometry replacement
and native optimization retain the selected policy.

The switch is the existing DFT-D4 quintic Hermite function. For
x=(cutoff-r)/width inside the switching interval,
S=10x^3-15x^4+6x^5 and S'=-30x^2(1-x)^2/width.
It is one below the interval and zero at/above the cutoff, with vanishing first
and second derivatives at both endpoints.
Source: [official DFT-D4 smooth_cutoff](https://dftd4.github.io/dftd4/proc/smooth_cutoff.html).
The default width is zero in the [DFT-D4 cutoff contract](https://dftd4.github.io/dftd4/module/dftd4_cutoff.html);
this work does not silently replace hard-cutoff defaults.

Corrections:
- The factorized revD4 pair kernel now carries S into energy and charge response
- Existing analytic radial and CN paths use the same S and its product derivative
- Pair/ATM widths are retained by rebuilt_for_geometry
- The explicit Gxtb policy is retained across preparation and replacement
- GPU width handoff carries effective, clamped widths
- The resident GPU SCF handoff now selects the configured D4 owner instead of a
  freshly constructed default, retaining a single external cache owner
- GPU finite ATM and switch-boundary work is independently tested by its owner

The shared handoff correction must not be described as changing CPU scalar
behavior: seven pinned CPU cutoff cases were bit-identical before/after it,
and pair-only settings already changed CPU electronic energy. The confirmed
mismatch was the resident GPU path.

## Regression evidence

crates/tb/tests/gxtb_dispersion_cutoff.rs covers:
1. A nonzero historical pair-energy jump across 50 Bohr
2. Smooth pair energy/gradient endpoints and charge-potential finite differences
3. Nonzero pair, ATM and CN responses, including widths larger than a radius
4. Periodic self-image virial with zero atomic pair force
5. Public native Gxtb policy, pair-only electronic-energy nonvacuity, invalid
   inputs, and retained-geometry versus fresh-calculator identity

No test tolerance was loosened. The three smooth cases were recorded red before
the implementation. The final five cases pass. Owned test rustfmt and patch
whitespace checks pass.

The subsequent maintained GPU gate passes 233 resource-sensitive and 1,145 CPU
tests, with 14 explicitly ignored cases. Its sole failure is doubled LiC12 SCF;
all numerical tolerances and build/test time limits remain unchanged. This is a
partial gate, not a global pass. See
[GPU cutoff/AES report](../plans/gxtb-gpu-cutoff-and-aes-2026-10-02.md).

## Saved-cell numerical observations

Using the corrected AES scalar and explicit radii 50/25 with widths [5,5],
the saved LiC12 cell has maximum force finite-difference error
7.6808e-9 Ha/Bohr and maximum raw strain error 4.0699e-7 Ha across isotropic
and all six symmetric directions. Strain steps are 1.25e-5 and 6.25e-6;
force steps are 0.001 and 0.0005 Bohr. The hard-cutoff control reaches
3.4615e-4 Ha on the same producer.

After tightening physical AES support, immutable runner 1fa360a89d230b7e gives
LiC12 force/strain errors of 7.6739e-9 Ha/Bohr and 4.0812e-7 Ha. The analogous
LiC6 errors are 1.5836e-7 Ha/Bohr and 5.8474e-5 Ha. The latter strain error exceeds
the unchanged 2e-5 Ha gate and is under investigation as the independently
localized frozen TB support discontinuity. These measurements use explicit
smooth 50/25 Bohr D4 radii and [5,5] widths.

This is an unrelaxed diagnostic geometry, not an equilibrium or phonon claim.
The SCF controls are energy_threshold=1e-11 Ha, density_threshold=1e-9,
max_iterations=250 and method-default T=0. A fresh center is converged and each
trial gets an independent clone of that state. Cross-producer saved-energy
differences are explicitly labeled historical comparisons, not branch tests.

At that same LiC12 geometry, the total energy change from smooth 50/25 to
120/70 Bohr is about -2.364 meV per LiC12 cell. Independent final increments are:

| Change | Energy change, meV/cell | Maximum gradient change, Ha/Bohr |
|---|---:|---:|
| pair 100 to 120, ATM fixed 60 | -0.473341 | 5.1174e-7 |
| ATM 60 to 70, pair fixed 120 | +0.108581 | 9.6362e-8 |
| pair 120 to 140, ATM fixed 70 | -0.238782 | 2.5795e-7 |
| ATM 70 to 80, pair fixed 120 | +0.058669 | 5.3641e-8 |
| widths 5 to 10 at 120/70 | +0.008494 | 3.2185e-8 |

CN remains 30 Bohr. These independent increments avoid disguising pair/ATM
cancellation as convergence. CN30/pair120/ATM70/widths[5,5] is a conservative
pointwise reference for further controlled work on this cell, not a universal
force-cell, free-energy, voltage, or thermodynamic-limit error bound. Smooth
50/25 is an inexpensive exploratory setting but is not substituted for this
range check.

## Scientific controls and limits

The opt-in runner is crates/tb/tests/gxtb_thermal_controlled.rs.
It records actual SCF convergence/cycles, raw energies and derivatives, exact
geometry and input hashes, compiled source and executable hashes, state policy,
cutoff policy, and raw unsymmetrized finite-force Hessians. It does not apply
the acoustic sum rule or replace negative curvature by real frequencies.

The initial own-model relaxation stage preceded the AES follow-on correction:
Li converged, while graphite/LiC12/LiC6 did not reach geometry thresholds.
Li's input-cell Hessian passed stencil and direct energy-curvature controls,
but the doubled cell was not force-stationary under its changed Gamma sampling.
Those observations explain the need for the subsequent diagnosis; they must not
be presented as predictions of the fully corrected model. The two-atom Li input
is the conventional bcc cell, not a one-atom primitive cell.

A successful Rust test process for an opt-in experiment does not mean physical
acceptance. Read scientific_outcome/outcome in its JSON. The runner stops phonon
admission on unconverged geometry, nonfinite values, cold-state discrepancies,
or non-stationary repeated cells. No zero-point or thermal result is transferred
from MLIP to g-xTB.

## Reproduction and immutable evidence

Build the targeted tests with one job and the existing offline vendor overlay:

    cargo test --locked --offline \
      --config 'source.vendored-sources.directory="target/response-vendor"' \
      -j1 --release -p tb --features periodic-tests \
      --test gxtb_thermal_controlled --test gxtb_dispersion_cutoff --no-run

Set RAYON_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and
VECLIB_MAXIMUM_THREADS to 1. Scientific probes use the ignored
stalled_geometry_derivative_control case, GXTBTB_SAVED_REPORT and a fresh
GXTBTB_OUTPUT. Cutoff controls are GXTBTB_D4_PAIR_RADIUS,
GXTBTB_D4_ATM_RADIUS, GXTBTB_D4_PAIR_WIDTH and GXTBTB_D4_ATM_WIDTH.
GXTBTB_POLICY_CENTER_ONLY=1 measures a fixed geometry without optimization.

Evidence directory: benchmarks/gxtb-stress-consistency-20261002/
- revd4-cutoff-red.json, revd4-cutoff-green.json
- final-policy-cutoff-tests.json, final-policy-probes-build.json
- applied-cutoff-convergence-summary.json
- applied-cutoff-tail-summary.json
- applied-cutoff-independent-increments.json
- policy-format-check.json
- thermal-lic12-stalled-d4-ledger-branch.json (causal frozen-pair evidence)

Pinned scientific runner used for the range comparisons:
bin/9ffc7bce5f3981c2/gxtb_thermal_controlled,
SHA256 9ffc7bce5f3981c251ea2a5a8a34b5bd30085d41afa2beecff861e2d40792c7e.

The frozen-ledger and range tests have their own captured producer identities.
Further Ewald-support changes require a new pinned revalidation; do not mix
their outputs under the same cache identity. No installed plugin was replaced,
and no commit, push, dependency installation or cleanup was performed.

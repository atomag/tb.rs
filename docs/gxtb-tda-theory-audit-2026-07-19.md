# g-xTB TDA Theory Audit, 2026-07-19

## Decision

Do not enable `ExcitationMethod::GxtbTda` yet.

The source-derived paper MFX+OFX TDA operator is reciprocal and numerically
stable, but its spectra are severely blue-shifted on the frozen molecular
absorption panel. The active released KFOCK owner has a reciprocal physical
`A+B` response, but neither its oriented final-cache response nor the captured
pre-symmetry workspace defines a reciprocal TDA `A`. No residual-derived split,
symmetrization, fitted shift, or fallback is authorized.

## Pinned theory boundaries

- Paper MFX: rendered `papers/gxtb-supporting-information.pdf`, PDF pages 74-77,
  Eqs. 145-153.
- Paper OFX: the same rendered SI, PDF pages 79-82, Eqs. 155-159.
- Released KFOCK: the named released-x64 `get_kfock` AO-cache captures and
  checked-in `fcn.0801667b` final symmetric-worker contract.
- Direct non-exchange response: the complete accepted fixed-density g-xTB Fock
  before the exclusive dense-exchange owner. A batched boundary is proven
  equivalent to independent full ledgers at `2e-12 Ha`.

Paper and released exchange behavior remain separately named. The paper
operator is never substituted for released KFOCK.

## Equation and reciprocity results

Water equation tests give:

- paper MFX `A` asymmetry: `3.47e-18 Ha`;
- paper MFX+OFX `A+B` asymmetry: `2.17e-17 Ha`;
- direct non-exchange response asymmetry: `5.75e-12 Ha`;
- released KFOCK physical `A+B` asymmetry: `4.36e-12 Ha`;
- oriented released-cache `A` candidate asymmetry: `7.54e-3 Ha`;
- maximum released versus paper `A+B` difference: `2.0566e-1 Ha`.

The separately attempted real/imaginary orbital-Hessian continuation also
failed the reciprocity gate: released `A-B` was asymmetric by `5.07e-3 Ha` and
the reconstructed `A` by `2.53e-3 Ha`. That failed path was removed rather than
retained as a second response implementation.

## Spectral experiment

The report-only tests use the checked-in frozen PhotochemCAD/PubChem panel.
"Lowest bright" below means the first reported state with oscillator strength
at least `0.01`; this threshold is only a reporting rule and does not modify the
Hamiltonian.

| Case | Experiment | Paper g-xTB TDA | Legacy sTDA/g-xTB |
|---|---:|---:|---:|
| C01 naphthalene | 275.00 nm / 4.509 eV | 153.38 nm / 8.084 eV | 259.18 nm / 4.784 eV |
| C03 tetracene | 475.00 nm / 2.610 eV | 186.35 nm / 6.653 eV | 422.12 nm / 2.937 eV |
| H01 coumarin | 275.00 nm / 4.509 eV | 160.10 nm / 7.744 eV | 277.16 nm / 4.473 eV |

On these three cases, the paper-TDA lowest-bright MAE is `3.618 eV`; the legacy
sTDA/g-xTB comparison is `0.212 eV`. These are diagnostic results, not fit data.

The decomposition shows why parameter fitting must not start yet. For
naphthalene, the raw g-xTB minimum gap is `9.184 eV`, the direct response raises
the first root to `10.102 eV`, paper exchange alone lowers it to `7.130 eV`, and
the complete paper TDA root is `8.084 eV`. Water behaves similarly: a `20.062 eV`
raw gap becomes `18.781 eV` after the complete paper response. The missing
released exchange permutation is therefore a theory-level owner gap, not a
small calibratable residual.

## Runtime result

Optimized C01 timings on the same test process were:

- paper matrix build: `1.089 s` for 552 transitions;
- paper eigensolve/reporting: `0.043 s`;
- legacy sTDA/g-xTB response: `0.059 s`.

The correctness oracle is about `19x` the legacy response on C01 and therefore
fails the `2x` production gate. C03 required `26.315 s` for 1722 transitions.
The batched fixed-density boundary removed repeated geometry, integral, and
table preparation, but the remaining full SCC rebuild per transition is still
not a production algorithm.

## Required next evidence

Native released g-xTB TDA can proceed only if one of these is recovered from an
allowed source:

1. a paper or checked-in source equation that explicitly assigns the released
   KFOCK TDA `A` permutation; or
2. a named released-binary response capture that independently determines
   `A-B`, so `A = ((A+B) + (A-B))/2` is non-ambiguous.

After that theory boundary is pinned, the implementation must lower the direct
and exchange kernels into cached transition descriptors and re-run the frozen
accuracy panel and `2x` runtime gate. Until then, `GxtbTda` remains visibly
unsupported and legacy `StdaGxtb` remains the only runnable comparison route.

## Source XsTDA/g-xTB translation, 2026-07-20

The separate `XsTdaGxtb` route now translates the checked-in std2
`-wB97MV` response rather than enabling the unresolved native `GxtbTda`
operator. It preserves the accepted g-xTB orbitals, density, occupations, and
electric dipoles. The source response constants are `alpha = 0.15`,
`omega = 0.30`, and `beta = 0.85`; the legacy K-shift is disabled. The matrix
implemented from `ref/stda/xstd.f90::Xstda_mat_RSH2` is

`A_ia,jb = delta_ij delta_ab (epsilon_a - epsilon_i)
           + 2 (ia|jb)_full
           - 0.15 (ij|ab)_full
           - 0.85 (ij|ab)_LR`.

The full and long-range AO density kernels are evaluated over one shared upper
triangle. Their contractions remain independently accumulated in source order,
and each AO pair is evaluated by one worker, matching the source routine's
OpenMP-independent pair ownership. This removes duplicate shell/primitive
walks without changing the integral values. The RSH2 matrix uses cached unique
MO-pair descriptors rather than rebuilding them for matrix elements.

The fixed probe is `cargo run --release -p stda --example
xstda_gxtb_probe`. It uses one converged g-xTB ground state per molecule, eight
requested roots, the first state with `f >= 0.01`, one warm response, and the
median of three measured responses. SCF time is excluded. There are no retries,
method substitutions, fitted terms, or fallbacks.

| Case | Experiment | Legacy sTDA/g-xTB | XsTDA/g-xTB | Legacy response | XsTDA response | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| C01 naphthalene | 4.509 eV / 275.00 nm | 4.784 eV / 259.18 nm | 5.042 eV / 245.91 nm | 0.0614 s | 0.0797 s | 1.297x |
| C03 tetracene | 2.610 eV / 475.00 nm | 2.937 eV / 422.12 nm | 3.088 eV / 401.52 nm | 0.9863 s | 0.2625 s | 0.266x |
| H01 coumarin | 4.509 eV / 275.00 nm | 4.473 eV / 277.16 nm | 4.026 eV / 307.99 nm | 0.0760 s | 0.0891 s | 1.173x |

The XsTDA stage medians were:

| Case | Ground import | Cartesian/Lowdin | Selection | Full/LR ERIs | RSH2 matrix | Solve/report |
|---|---:|---:|---:|---:|---:|---:|
| C01 | 0.0032 s | 0.0018 s | 0.0001 s | 0.0732 s | 0.0008 s | 0.0006 s |
| C03 | 0.0079 s | 0.0047 s | 0.0012 s | 0.2280 s | 0.0103 s | 0.0106 s |
| H01 | 0.0033 s | 0.0018 s | 0.0001 s | 0.0804 s | 0.0017 s | 0.0018 s |

All three cases completed without a failure. The median response ratio is
`1.173x`, so this run passes the `2x` wall-time
gate. The source translation does not pass the accuracy comparison: legacy
sTDA/g-xTB has `0.212 eV` MAE and `+0.189 eV` bias, while XsTDA/g-xTB has
`0.498 eV` MAE and `+0.176 eV` bias. These three points are validation data,
not fit data.

The result does not establish XsTDA/g-xTB as a better color predictor. The
most important model limitation is that the `-wB97MV` response parameters were
selected for the std2 route but are being applied to an unchanged g-xTB ground
state. In particular, the accepted g-xTB MFX state uses range separation
`0.20`, whereas the response kernel deliberately uses the source value `0.30`.
The frozen source matrix/eigenpair oracle rules out the previously suspected
full-versus-short-range implementation mismatch, but it cannot establish that
the mixed ground-state/response model is calibrated. Broader state-assigned
experimental validation is required before any parameter work; residuals from
this three-case first-bright comparison do not authorize a correction.

Current support is deliberately limited to finite, vacuum, restricted
closed-shell g-xTB states whose accepted occupations are within `1e-8` of zero
or two. The internal std2 selection still uses its exact `> 1.990` and `< 0.010`
classification after that public boundary. Periodic systems, solvation
response, calculator-owned interaction kernels, open shells, and fractional
occupations are rejected rather than approximated. The f32 value-range solve
reproduces the std2 precision, upper-triangle ownership, `(0, 7 eV]` range, and
`1e-6` absolute tolerance at the tested boundary; its Rust backend performs a
full symmetric decomposition and filters the requested range rather than
translating SSYEVR's internal tridiagonal algorithm.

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

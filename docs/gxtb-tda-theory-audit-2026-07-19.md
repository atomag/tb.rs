# g-xTB TDA Theory Audit, 2026-07-19

> **Invalidated 2026-07-20:** The paper-TDA spectral, response-amplitude, and
> runtime results below, including the `3.618 eV` three-case MAE and `8.084 eV`
> naphthalene root, are superseded and must not be used as evidence. The
> oriented MFX block was built from the half-strength symmetric Eq. 153
> contraction instead of unsymmetrized Eq. 152, and the OFX A block omitted the
> restricted response factor when deriving its permutation from Eq. 155. The
> qualitative released KFOCK ownership findings remain valid. Corrected no-fit
> results are recorded in the 2026-07-20 addendum after the original audit.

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

## 2026-07-20 corrected Eq. 152/Eq. 155 addendum

No parameter, damping function, shift, selector, or production method changed
in this rerun.

### Corrected theory boundary

- MFX A is the direct projection of unsymmetrized SI Eq. 152 on
  `D_jb = C_j C_b^T`, with the source `-1/4` coefficient. MFX B is the
  independent projection on `D_jb^T`. Their sum equals twice the restricted
  Eq. 153 response on `D_jb + D_jb^T`.
- OFX A and B are the two independent derivatives of the literal Eq. 155
  product `P_tilde[k,l] Lambda[k,l] P_tilde[k,l]`. The same-index order is
  pinned by a nonsymmetric dual-density bilinear test that rejects a
  transposed second factor. A+B reconstructs Eq. 159 on the symmetric physical
  direction and the mixed second derivative of the Eq. 155 energy.
- The converged restricted g-xTB density is spin-summed. Consequently the OFX
  A and B projections each carry the closed-shell factor two. MFX Eq. 152
  already supplies the corresponding twice-Eq.153 restricted response.

The corrected water equation gate reports paper A asymmetry `6.94e-18 Ha`,
paper A+B asymmetry `4.34e-17 Ha`, and released-versus-paper A+B difference
`6.6165e-2 Ha`. The independently built A-only benchmark block is identical to
the full A/B validation build within `2e-15 Ha`.

### Corrected frozen three-case experiment

"Lowest bright" retains the predeclared `f >= 0.01` reporting threshold.

| Case | Experiment | Corrected paper g-xTB TDA | Error | Legacy sTDA/g-xTB |
|---|---:|---:|---:|---:|
| C01 naphthalene | 275.00 nm / 4.509 eV | 206.22 nm / 6.012 eV | +1.504 eV | 259.18 nm / 4.784 eV |
| C03 tetracene | 475.00 nm / 2.610 eV | 254.76 nm / 4.867 eV | +2.256 eV | 422.12 nm / 2.937 eV |
| H01 coumarin | 275.00 nm / 4.509 eV | 211.20 nm / 5.870 eV | +1.362 eV | 277.16 nm / 4.473 eV |

The corrected no-fit paper-TDA MAE is `1.707 eV`. This is materially better
than the invalid `3.618 eV` result, but remains far worse than the `0.212 eV`
legacy comparison. All reported roots are positive; the failure is a large,
systematic blue shift rather than the earlier permutation artifact alone.

First-root decompositions in eV are:

| Case | Gap | Gap + direct | Gap + exchange | Full |
|---|---:|---:|---:|---:|
| C01 | 9.184 | 10.102 | 5.034 | 6.012 |
| C03 | 7.484 | 7.880 | 4.136 | 4.689 |
| H01 | 8.929 | 8.929 | 4.963 | 5.059 |

### Corrected runtime and production guard

The A-only path no longer computes validation-only B and A+B matrices. Even
after that cleanup, optimized response timings are:

| Case | Paper matrix + solve | Legacy response | Ratio |
|---|---:|---:|---:|
| C01 | 0.715 s | 0.064 s | 11.2x |
| C03 | 17.727 s | 0.975 s | 18.2x |
| H01 | 0.870 s | 0.079 s | 11.0x |

The corrected route therefore fails the `2x` gate by a wide margin. A dense
20-case paper-TDA/color run is not a valid next experiment: larger transition
spaces make this all-transition finite-difference oracle prohibitively slow,
and the accuracy and runtime rejection conditions are already both satisfied.

The unchanged production `StdaGxtb` route was nevertheless rerun over the full
frozen panel as a regression guard. It completed 20/20 listed-band cases and
8/8 full spectra. Excluding elapsed-time fields, all predicted roots and
aggregate metrics are identical to the checked-in baseline: assigned-band MAE
`34.06 nm`, mean spectral cosine `0.536`, and mean CIEDE2000 `14.60`.

### Decision after correction

`GxtbTda` remains unsupported. Eq. 152/Eq. 155 response algebra is now pinned,
but the source-paper Hamiltonian still fails the no-fit accuracy and runtime
gates. Parameters must not be fitted against this residual. The next theory
work, if pursued, is to identify the missing response physics or a released
source owner and to lower the direct response into cached descriptors before
another experimental gate.

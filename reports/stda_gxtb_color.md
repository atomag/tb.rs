# STDA/g-xTB absorption and color validation

Generated: 2026-07-19T09:04:57.409152+00:00

This is a report-only experimental benchmark. Its residuals did not authorize or produce any production correction.

## Outcome

- Absorption maxima: 20/20 calculations succeeded; 0 failed.
- Full spectra and color: 8/8 succeeded.
- Assigned-band error: MAE 34.06 nm, median absolute 21.02 nm, RMSE 50.15 nm, signed mean -29.76 nm.
- Unassigned dominant-stick stress metric: MAE 93.13 nm, median absolute 55.40 nm, signed mean -92.11 nm.
- At 0.20 eV broadening: mean spectral cosine 0.536, mean CIEDE2000 14.60, median CIEDE2000 7.11.
- Chromatic diagnostic: 5 spectra are at least 2.0 Delta E00 from white experimentally; their mean prediction error is 23.10 and median is 20.44.
- Experimental verdict: mixed-to-poor overall. Several simple UV bands are reasonable, but extended visible chromophores are systematically too blue and the workflow is not a quantitatively reliable general color predictor.

## Frozen protocol

- One neutral closed-shell PubChem 3D geometry per CAS record; no optimization and no geometry fallback.
- `tb property --method gxtb --kind excitations --states 40`.
- Band assignment: nearest predicted transition with `f >= 0.001` in 190-780 nm to the specific PhotochemCAD-listed band. The globally strongest stick and lowest bright state are reported separately so assignment cannot hide other spectral behavior.
- Gaussian: `exp(-((E-E_i)/w)^2)`, `w=0.20` eV; sensitivity at 0.10, 0.20, 0.30 eV.
- Color: negative measured baseline noise is clipped to zero, then each measured or predicted absorbance spectrum is peak-normalized to A=1, converted with T=10^(-A), and integrated from 380-780 nm using CIE 1931 2-degree functions and D65. Missing measured support is declared zero absorption.

## Per-compound results

| ID | Compound | Solvent | Exp. nm | Assigned nm | Error nm | Assigned f | Dominant nm | Lowest bright nm | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| A13 | Benzaldehyde | cyclohexane | 242.00 | 256.51 | +14.51 | 0.0298 | 224.93 | 256.51 | ok |
| A15 | Acetophenone | ethanol | 241.00 | 228.57 | -12.43 | 0.382 | 228.57 | 256.01 | ok |
| A21 | Nitrobenzene | ethanol | 258.00 | 258.95 | +0.95 | 0.3403 | 258.95 | 273.42 | ok |
| A35 | trans-Chalcone | cyclohexane | 302.00 | 269.42 | -32.58 | 0.9921 | 269.42 | 269.42 | ok |
| A36 | Benzophenone | ethanol | 252.00 | 259.06 | +7.06 | 0.02069 | 261.32 | 312.16 | ok |
| C01 | Naphthalene | cyclohexane | 275.00 | 271.82 | -3.18 | 0.002712 | 259.18 | 271.82 | ok |
| C02 | Anthracene | cyclohexane | 356.25 | 339.88 | -16.37 | 0.1846 | 213.97 | 339.88 | ok |
| C03 | Tetracene | benzene | 475.00 | 422.12 | -52.88 | 0.1967 | 237.01 | 422.12 | ok |
| C04 | Pentacene | dimethylformamide | 578.00 | 502.08 | -75.92 | 0.2018 | 256.92 | 502.08 | ok |
| C05 | Phenanthrene | cyclohexane | 252.00 | 270.35 | +18.35 | 0.1903 | 217.76 | 270.35 | ok |
| C06 | Pyrene | cyclohexane | 241.00 | 233.84 | -7.16 | 0.6436 | 203.34 | 318.01 | ok |
| C08 | 9,10-Diphenylanthracene | cyclohexane | 372.50 | 358.78 | -13.72 | 0.3652 | 221.22 | 358.78 | ok |
| C10 | Rubrene | benzene | 303.00 | 279.30 | -23.70 | 0.002447 | 239.33 | 442.88 | ok |
| D03 | trans-Stilbene | hexane | 293.75 | 261.24 | -32.51 | 1.278 | 261.24 | 261.24 | ok |
| D06 | 1,6-Diphenylhexatriene | cyclohexane | 353.25 | 306.12 | -47.13 | 2.466 | 306.12 | 306.12 | ok |
| H01 | Coumarin | ethanol | 275.00 | 277.16 | +2.16 | 0.1343 | 197.78 | 296.65 | ok |
| H03 | 7-Hydroxycoumarin | ethanol | 326.00 | 294.07 | -31.93 | 0.0011 | 200.05 | 294.07 | ok |
| H07 | Coumarin 6 | ethanol | 459.25 | 296.97 | -162.28 | 0.8301 | 296.97 | 296.97 | ok |
| J01 | Azobenzene | benzene | 319.00 | 245.06 | -73.94 | 0.003698 | 198.42 | 245.06 | ok |
| M01 | Perylene | cyclohexane | 435.75 | 383.29 | -52.46 | 0.7797 | 215.14 | 383.29 | ok |

## Full-spectrum and color results

| ID | Compound | cosine 0.20 eV | predicted sRGB | experimental sRGB | Delta E00 | width sensitivity Delta E00 (0.10 / 0.20 / 0.30) |
|---|---|---:|---|---|---:|---|
| C02 | Anthracene | 0.955 | `(255, 255, 255)` | `(255, 255, 254)` | 0.56 | 0.62 / 0.56 / 0.29 |
| C03 | Tetracene | 0.657 | `(250, 255, 172)` | `(252, 254, 167)` | 2.48 | 10.99 / 2.48 / 5.97 |
| C04 | Pentacene | 0.477 | `(255, 158, 208)` | `(247, 175, 156)` | 20.44 | 19.12 / 20.44 / 21.51 |
| C06 | Pyrene | 0.485 | `(255, 255, 255)` | `(255, 255, 255)` | 0.23 | 0.25 / 0.23 / 0.10 |
| C08 | 9,10-Diphenylanthracene | 0.754 | `(255, 255, 255)` | `(255, 255, 254)` | 0.51 | 0.78 / 0.51 / 2.31 |
| C10 | Rubrene | 0.395 | `(255, 255, 111)` | `(255, 171, 178)` | 52.36 | 47.82 / 52.36 / 47.57 |
| H07 | Coumarin 6 | 0.029 | `(255, 255, 255)` | `(255, 255, 90)` | 28.45 | 28.46 / 28.45 / 28.42 |
| M01 | Perylene | 0.536 | `(254, 255, 249)` | `(251, 255, 219)` | 11.74 | 14.78 / 11.74 / 3.02 |

## Interpretation boundary

These values measure the current gas-phase vertical STDA/g-xTB workflow against solution spectra on unoptimized database conformers. They combine electronic-structure, geometry, solvent, vibronic, broadening, and peak-assignment effects. They are chemistry validation results, not a parity oracle and not evidence for a correction term.

## Sources

- Experimental peak metadata and full spectra: PhotochemCAD Common Compounds database; per-record URLs are pinned in the manifest.
- Geometries and identities: PubChem PUG REST 3D records; per-CID URLs are pinned in the manifest.
- Color matching: official CIE 1931 2-degree and standard illuminant D65 CSV files, with URLs and hashes pinned in the manifest.
- Broadening equation: checked-in `ref/stda/g_spec/g_spec.f`; default width: checked-in `ref/stda/stda.f`.

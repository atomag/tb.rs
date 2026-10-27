# revgxtb R9 stage-one implementation record — 2026-10-21

## Status

The pre-generation screened RI kernel is implemented in
`benchmarks/revgxtb-r9-20261021/screened_ri.py`.
The **latest cached** coarse J/K backend (`cached_df.py`) removes repeated
three-center Gaussian generation and old custom full K reconstruction.
Independent matrix/geometry tests pass, all 16 R3 electronic states and
all 9 chemical reaction observables pass with the exact R6 fine target.
The historical un-cached R9 was 2.993x slower on Li–benzene and 1.449x
slower on water; latest cached Li–benzene median is 7.2% below paired R6,
water remains 10.2% slower. The **strict R9 acceptance is NOT PASSED**:
G2 and 40 ms G4 remain open, as do the independent R9 electronic loop and
Rust production integration.

## Changed implementation

- New geometry-owned full/LR providers retain the original Gaussian bases.
- A common immutable symmetric shell mask is selected before 3c generation.
- Zero budget drops only coefficient-exact zero pairs. Positive budgets use
  coefficient-weighted, whole-auxiliary-vector Coulomb Schwarz omission.
- Accepted rectangles coalesce adjacent shell ranges. Combined integral
  environment and orbital-only `cintopt` are reused.
- RI E, JC, KC and whitened-right-action omission bounds are implemented.
- Read-only action views bind provider/mask/coefficients/storage generation.
  Mixed caches and stale geometry are rejected.
- The benchmark charges all provider setup and bound evaluation. Native seed
  preparation is measured once and explicitly charged to each same-state case.

The stage-one RI kernel imports validated R8 RI algebra and seed/metric helpers.
The new complete-SCF adapter connects to the unmodified R6 controller and its
original exact fine target; only coarse J/K uses R9 screening. No R3/R6/R7/R8
historical source file was edited.
No production default was changed and no commit was made.

## Final source and immutable evidence

Kernel SHA256:
`93450c9af3e4cc61fa7b3bd43dbb753cfac23d60e3b28c357ab6a95722f096b5`.

| Record | Scope |
| --- | --- |
| `benchmarks/revgxtb-r9-20261021/validation/lih-screen-v4/result.json` | Final source LiH full/LR parity, derivative and invalidation tests |
| `benchmarks/revgxtb-r9-20261021/runs/li-benzene-zero-v2/result.json` | Final source coefficient-exact screening, A/B and B/A |
| `benchmarks/revgxtb-r9-20261021/runs/li-benzene-schwarz-v2/result.json` | Final source budget 1e-10, A/B and B/A |

Earlier labeled validation and zero-budget experiments remain preserved.
Every result records its own source provenance. The R8 baseline is the
current `ParentRI` hash 206903a0bc10e43cfbc91b9fb85fbef317eaec3f37575e4179a34c758dd97723.
The historical 40.95984 s complete solver is a different source/scope and
was not used as this kernel benchmark's denominator.

## Numerical evidence

LiH dense RI discrepancy against independent PySCF DF matrix contraction:
full 2.4839e-15, LR 5.5040e-15.
Fixed-mask orbital finite-difference errors:
full 1.1907e-10, LR 1.3720e-11.
Nonzero omitted action, E/J/K bounds, zero budget without Schwarz setup,
changed-coefficient bound recomputation, empty beta, immutable masks,
invalid input and stale/mixed cached actions are covered.

The nonzero LiH test uses budget 0.03 to make errors observable. It does
not meet a molecular electronic-state acceptance gate.

For Li_benzene_2p8 at budget 1e-10, RI energy discrepancy is 2.7285e-12 Ha;
largest spin RI action discrepancy is 1.8791e-10.
Analytic omission bounds are 1.50795e-8 Ha and 2.16404e-8.
These are exact-arithmetic screening bounds evaluated in floating point.
Roundoff/libcint truncation are not rigorously certified.

## Work and timing evidence

| Quantity, full plus LR | Current R8 | R9, budget 1e-10 | Change |
| --- | ---: | ---: | ---: |
| Dispatched shell triples | 2,175,754 | 1,945,349 | -10.59% |
| Submitted primitive candidates | 8,675,250 | 7,159,166 | -17.48% |
| Returned 3c values | 37,537,542 | 26,989,053 | -28.10% |
| Integral dispatch calls | 20 | 570 | +550 |
| Fresh RI seconds, A/B | 1.121931 | 1.032181 | -8.00% |
| Fresh RI seconds, B/A | 1.045333 | 1.036189 | -0.87% |

R9 mask planning including Schwarz setup costs about 42 ms; the numerical
RI omission-bound evaluation costs about 40.5–41.3 ms. Both are already in
the reported RI total, together with final hybrid output assembly.
Schwarz setup adds 9,702 shell self-quartets and 263,282 four-center primitive
candidates; these cannot be subtracted as equal-cost three-center work.
The common fresh geometry/Native seed preparation costs 45.00 ms and is
separately charged to each case. R9 seed-plus-RI totals are 1.077178 and
1.081186 seconds. The earlier positive-budget v1 record had 3.44%/6.59%
provider-only timing reductions; every record is preserved. This spread
with order and repetition prevents a robust general speedup claim.

This is a single same-state kernel experiment in each ordered direction.
It cannot establish complete-solver speed, chemical accuracy or a broad
performance distribution. No grid or electronic optimization was run.

## R6 baseline override and falsification

R6 is the reference for complete accuracy-matched runtime: frozen 16-state,
9-reaction acceptance PASS; Li_benzene_2p8 full solve median 44.388479 s
and final full gradient 4.388592e-7. At that historical R9 stage there was
no whole-solver controlled benchmark; the cached-RI experiment below now
reproduces the complete R6 solver with one changed coarse JK provider.
See `benchmarks/revgxtb-r9-20261021/compare_r6_checkpoint.py` and
`comparisons/r6-density-v1/result.json` for same-geometry/same-R6-final-
density operator verification. Dense R9 reproduces R6 Hartree/exchange to
roundoff. However screened R9 on the R6 converged density is 12.73% slower
on A/B and 6.25% slower on B/A than dense R9, despite 15.63% fewer
three-center primitive candidates dispatched. Integral calls rise 38 to 440.
This falsifies a useful net screening gain at the accuracy-matched state.
R8 remains an operator-specific historical diagnostic only.

## Archived uncached R9: R6/R9 full solver regression (measured)

Reproducible drivers:
`benchmarks/revgxtb-r9-20261021/{scf_ri.py,run_r6_solver.py,paired_full_solver.py,validate_scf_ri.py}`.
Immutable reversed serial paired records:
`benchmarks/revgxtb-r9-20261021/paired-full/{water-apple-v1,li-benzene-apple-v1}.json`.
Same original R6 forcing controller, grids, Native seed, DF full target, VV10,
DIIS and convergence policy; only R9 coarse screened RI J/K differs.
The unchanged R6 fine target certifies both variants.

| System | R6 full solver | R9 full solver | Ratio |
| --- | ---: | ---: | ---: |
| water | 0.653547 s | 0.947165 s | 1.4493x slower |
| Li_benzene_2p8 | 51.905984 s | 155.352064 s | 2.9930x slower |

Both R9 Li–benzene runs use 4 accepted outer stages, 5 exact fine calls,
122 actual screened J/K calls, 0 fallback and attain full-gradient
4.388607e-7, electron error 2.8422e-14 and final energy
-239.69991126608227 Ha. Difference from R6 6.8212e-13 Ha.
The fully materialized coarse R9 J/K path repeats Gaussian 3c work and is
not competitive: 105–113 s spent in the R9 J/K bridge alone per Li–benzene
solve. At the time of this **archived uncached run**, no nine-reaction
panel had been executed; the current cached DF path's 16-state / 9-reaction
panel is documented in the latest section below.

## R9 geometry-owned DF cache: full 16-state/9-reaction validation

**Latest implemented R9 coarse RI backend:** `cached_df.py`, replacing
the historical repeatedly-generated `scf_ri.py` inside the same unmodified
R6 `ForcingTarget`/exact fine operator. `validate_cached_df.py` passes
8 independent full/LR and RKS/UKS J/K tests, maximum individual-matrix
error 3.330669e-16 Ha; sparse unoccupied-Hartree-J counterexample,
exchange-mask growth, repeated-state caching, invalid geometry,
negative-density fallback and memory cap are tested. Historical failed
`J` pair screening was repaired: full-space Hartree materializes every
shell pair once, while exchange-only LR screens via a monotonically
expanding certified mask. No repeated Gaussian 3c generation for a
previously cached pair; PySCF optimized occupied-space DF-K replaces
the bespoke full exchange reconstruction.

Source and all immutable result provenance:

- `benchmarks/revgxtb-r9-20261021/validation/cached-df-lih-v2/result.json`
- `benchmarks/revgxtb-r9-20261021/paired-full/cached-water-v1.json`
- `benchmarks/revgxtb-r9-20261021/paired-full/cached-li-benzene-v1.json`
- `benchmarks/revgxtb-r9-20261021/chemistry/r9-cached-chemistry-v1/manifest.json`
- `benchmarks/revgxtb-r9-20261021/acceptance/r9-cached-v1.json`

| Real fresh-geometry whole solver, R6/R9/R9/R6 | R6 median | Cached R9 median | Status |
| --- | ---: | ---: | --- |
| water | 0.664592 s | 0.732383 s | R9 10.2% slower |
| Li_benzene_2p8 | 55.054134 s | 51.092488 s | R9 median 7.2% lower; R6 sample spread considerable |

Li–benzene final total E differs from R6 by 2.2737e-13 Ha in the paired
study; 4 accepted R6 macrosteps, 5 fine calls and 122 screened J/K calls.
Cached R9 generates **252** three-center Gaussian dispatches in the
whole calculation, down from 39,480 for its historical uncached
version (including a separately repeated 12,883-dispatch Hartree pass).
117 J/K requests reused integral data, with 30 exact density-response
hits; 0 unscreened fallback. Cache 486.2 MB, process RSS 2.89–2.99 GB,
compared with R6 2.37 GB. This is a genuine memory-for-computation
trade-off, with an unfavorable water result and no robust universal
speedup proof from two repeats.

`chemical_panel.py` independently solves each of 16 R3 geometries from
the original native seed with the *unchanged R6 fine precision provider*.
All 16 are converged with full-gradient <=1e-6 and spin electron error
<=1e-8. All 6 retained and 3 independent held-out reaction-energy
observables pass absolute 5 meV and sign gates, with maximum error
4.940393261e-6 meV. Maximum electronic gradient 9.340297534e-7,
maximum electron count error 2.842170943e-14; 640 Bohr interaction
1.029820665e-7 eV. Largest absolute final energy difference against
16 preserved R6 reference results is 6.252776075e-13 Ha.
`audit_cached_r9.py` rechecked source and output SHAs, physical
thresholds, ABBA samples and absence of DF fallbacks. Its result
records `strict_R9_accepted=false` because the remaining gates are
not met; the historical R6 source files remain untouched.

The R6-controlled **RI and chemical acceptance passes**, but the
independent one-loop R9 electronic solver is not implemented.
Native executed primitive recurrences and grid pre-generation savings
are uninstrumented (G2 incomplete). Fresh complete-solver
40 ms goal fails by >10x even for water, and the independent Rust
integration and production acceptance (G5) remain open.

## Gate decisions

| Gate | Decision |
| --- | --- |
| G0 historical chemical evidence | R6 frozen historical results preserved; R9 independent 16-state panel completed |
| G1 changed RI kernel subtests | PASS: 8 independent RKS/UKS full/LR cached J/K parity tests and geometry/mask invalidation |
| G2 lower upstream shell dispatch | Cached 3c dispatch 252 versus historical uncached R9 39,480; full Hartree pairs generated once, LR exchange screened; grid work not reduced |
| G2 final acceptance | **NOT PASSED**: native executed recurrence counters absent; grid/response work outside this experiment |
| G3 target gradient/electrons/reactions | **PASS on R6-controlled path**: 16/16 electronic states and 9/9 reactions; independent R9 single-loop **NOT IMPLEMENTED** |
| G4 complete online <=40 ms | Measured cached R9 full solver, **FAIL**: water 0.732 s, Li–benzene 51.092 s; repeated ABBA R6 water 0.665 s, Li–benzene 55.054 s |
| G5 Rust product integration | NOT STARTED, pending G2/G3 |

The normalized initial spin electron counts are 23.0 and
21.999999999999993. This checks seed normalization only.
No stationary gradient, electronic stability or reaction-energy result
is inferred from the same-density RI agreement.

## Next implementation boundary

Next instrument native libcint primitive recurrences after internal
screening and measure XC/VV10 grid pre-generation savings. The cached
three-center batch dispatcher removed the previous 39,480-call burden,
while consuming an extra ~486 MB for raw+whitened packed RI storage.
Address this memory trade-off and full-space AO-Fock rebuilding through an
independent single-loop electronic action solver; re-run the same 16-state,
9-reaction and fresh-geometry ABBA gates. Rust integration remains blocked
until G2, complete architecture G3 and G4 are qualified.

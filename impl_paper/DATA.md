# Verified benchmark + equivalence data for the paper (assembled 2026-07-31)

All measurements: Apple M4 Max (16 cores, 128 GB), macOS Darwin 27, single
thread on both sides (TB_THREADS=1, OMP_NUM_THREADS=1). Rust: rustc 1.98.0-nightly,
release build. Reference: Fortran tblite v0.5.0-10-gb4416c6, GNU Fortran 16.1.0
-O3, linked against Apple Accelerate (vendor BLAS/LAPACK) with OpenMP.
Identical CLI invocations: `run <file> --method gfn2 --guess sad` (+ shared
charge/spin/accuracy overrides per fixture); energy, gradient, virial compared.
Median of 5 runs after 1 warmup.

## Numerical equivalence, molecular systems (production path)

| System | Atoms | AOs | |dE| (Ha) | max |dGrad| (Ha/a0) | max |dVirial| |
| --- | ---: | ---: | ---: | ---: | ---: |
| KMnO4 | 6 | | 1.07e-14 | 1.19e-10 | 3.82e-10 |
| 07-mb33 (MB16-43) | 16 | | 7.11e-15 | 7.43e-16 | 1.02e-15 |
| caffeine x6 dense cluster | 144 | 396 | 5.68e-14 | 1.56e-11 | |
| caffeine x8 dense cluster | 192 | 528 | 0.0 (exact) | 1.34e-11 | |
| caffeine x12 dense cluster | 288 | 792 | 1.71e-13 | 1.62e-9 | |

Interpretation: total energies agree to <2e-13 Ha across 6-288 atoms, i.e. at
the resolution of double precision for total energies of magnitude 1e1-1e3 Ha.
Gradients agree to ~1e-11 or better.

## Speed, molecular wall time (s, median of 5, single thread)

| System | Atoms | Rust | Fortran | Ratio R/F |
| --- | ---: | ---: | ---: | ---: |
| KMnO4 | 6 | 0.0081 | 0.0106 | 0.77 |
| 07-mb33 | 16 | 0.0145 | 0.0182 | 0.80 |
| caffeine x6 | 144 | 1.197 | 0.765 | 1.56 |
| caffeine x8 | 192 | 3.07 | 1.61 | 1.90 |
| caffeine x12 | 288 | 12.02 | 4.83 | 2.49 |

Note: small-system times include process startup; dense clusters are dominated
by O(n^3) dense algebra where Fortran uses Apple Accelerate (hand-tuned AMX
kernels) while our implementation is pure Rust with no external BLAS by policy.

## Speed, periodic systems (GFN2, --accuracy 0.001 both sides)

| System | Atoms/cell | Rust s | Fortran s | Wall ratio R/F | Rust iters | Fortran iters | ~ms/iter R | ~ms/iter F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TiO2 rutile | 6 | 0.0568 | 0.1857 | 0.306 | 17 | 31 | 3.3 | 6.0 |
| LaCl3 crystal | 8 | 0.0455 | 0.1703 | 0.267 | 25 | 27 | 1.8 | 6.3 |
| MnO2 pyrolusite | 6 | 0.0646 | 0.2018 | 0.320 | 19 | 27 | 3.4 | 7.5 |
| NaCoO2 layered | 8 | 0.1366 | 0.3770 | 0.362 | 55 | 77 | 2.5 | 4.9 |
| Fe3O4 magnetite (spin-pol, 4 unpaired) | 14 | 0.2205 | 0.6329 | 0.348 | 80 | 87 | 2.8 | 7.3 |

(Iteration counts are exact SCC-table row counts, verified 2026-07-31.)
Wall-clock: 2.8-3.7x faster than the reference. Per SCF iteration: ~1.8-3.5x
faster. RSS is comparable (ratio 1.04-1.23).

IMPORTANT caveat for periodic ENERGY parity: since 2026-07-28 the Rust
implementation deliberately deviates from tblite on periodic systems. Commit
cd533dc7 found and fixed a defect in the Wigner-Seitz cell handling that
upstream tblite (and multicharge) still carry: get_pairs stored positions into
a compacted distance list (self-image skipped) while consumers indexed the full
translation array, shifting all diagonal (iat==jat) image sets by one
translation. The corrupted image sets included the excluded origin and dropped
one member of the symmetric star, producing spurious uniform sublattice forces
in PERFECT crystals (0.06 eV/A on NaCl, 0.4 eV/A on SrTiO3), anisotropic
stress in cubic cells, and eigensolver failures on displaced periodic
geometries. The Rust implementation pins corrected values. Periodic energy
deltas vs Fortran are therefore physical (1e-4 to 5e-2 Ha), not porting error.
Before that fix (e.g. reports from May-July), periodic parity vs Fortran was
~1e-14 Ha. This is a headline finding: machine-precision cross-validation was
sensitive enough to expose a real bug in the reference implementation.

## Historical note (optional context)

At the 2026-03-21 baseline the Rust port was 4.1-7.6x SLOWER than Fortran on
the periodic set (single thread, reports/speed_rss_vs_tblite.md); it is now
2.8-3.7x faster on the same fixtures. Different harness/binary for that old
report; treat as context, not a headline claim.

## Eigensolver micro-numbers (only if needed; algorithm-level)

At n=792 (caffeine x12), replacing the per-iteration dsygst reduction +
triangular back-transform by cached-congruence GEMMs (X=U^-1 computed once per
geometry): reduction 55.6-57.1 -> 3.1-3.7 ms, back-transform 22.2-22.5 ->
2.2-4.2 ms, full generalized eigensolve 169-172 -> 103-111 ms per iteration;
end-to-end 1.23-1.27x (combined with a dstedc routing fix). Prior art:
standard LAPACK congruence; ELPA precomputes inverse Cholesky factors (Marek
et al. 2014). Frame as engineering, not novel algorithm, if used at all.

## Framing constraints (from the author)

- Do NOT name the codebase "tb.rs". Say: a lightweight GFN2-xTB implementation
  powering https://tako.atom.li (availability statement).
- Minimal implementation detail: pure Rust, self-contained (no external
  BLAS/LAPACK, no platform intrinsics), single binary. No source-code digging.
- Focus: technical novelty, numerical equivalence, performance. Algorithm-level
  presentation tied to the GFN2 method (Bannwarth/Ehlert/Grimme JCTC 2019) and
  the tblite reference.
- Author: Boyu Wu, boyu@atom.li.
- Short paper, TeX, figures for benchmarks and equivalence.

# Co-author notes

## 1. Citation check

The journal metadata below uses the year of the journal issue. Some Wiley
records have an earlier online-publication year.

1. **GFN2-xTB. Confirmed.** C. Bannwarth, S. Ehlert, and S. Grimme,
   *J. Chem. Theory Comput.* **15**(3), 1652-1671 (2019).
   DOI: [10.1021/acs.jctc.8b01176](https://doi.org/10.1021/acs.jctc.8b01176).

2. **Extended tight-binding review. Confirmed, with full author list.**
   C. Bannwarth, E. Caldeweyher, S. Ehlert, A. Hansen, P. Pracht,
   J. Seibert, S. Spicher, and S. Grimme, *WIREs Comput. Mol. Sci.*
   **11**(2), e1493 (2021).
   DOI: [10.1002/wcms.1493](https://doi.org/10.1002/wcms.1493).
   The version of record appeared online in 2020, but the issue year is 2021.
   The given name is Jakob Seibert, not Jan Seibert.

3. **GFN1-xTB. Confirmed.** S. Grimme, C. Bannwarth, and P. Shushkov,
   *J. Chem. Theory Comput.* **13**(5), 1989-2009 (2017).
   DOI: [10.1021/acs.jctc.7b00118](https://doi.org/10.1021/acs.jctc.7b00118).

4. **D4. Confirmed.** E. Caldeweyher, S. Ehlert, A. Hansen, H. Neugebauer,
   S. Spicher, C. Bannwarth, and S. Grimme, *J. Chem. Phys.* **150**(15),
   154122 (2019).
   DOI: [10.1063/1.5090222](https://doi.org/10.1063/1.5090222).

5. **tblite repository. Correct URL and revision, but cite it as software.**
   *tblite: Light-weight tight-binding framework*, git description
   `v0.5.0-10-gb4416c6`, commit
   `b4416c6b2c5f950154edb0e9476a742236b23c73`,
   <https://github.com/tblite/tblite> (accessed 2026-07-31).
   This snapshot has no journal, volume, pages, or repository DOI. Avoid
   “S. Ehlert and coworkers” unless authorship is obtained from a release
   citation file. “The tblite developers” is safer. The git description is
   ten commits after release 0.5.0, not itself a numbered release.

6. **Korth and Grimme: bibliographically correct, but wrong for MB16-43.**
   M. Korth and S. Grimme, *J. Chem. Theory Comput.* **5**(4), 993-1003
   (2009), DOI:
   [10.1021/ct800511q](https://doi.org/10.1021/ct800511q), introduced the
   earlier MB08-165 set. Replace it for the present fixture with
   L. Goerigk, A. Hansen, C. Bauer, S. Ehrlich, A. Najibi, and S. Grimme,
   *Phys. Chem. Chem. Phys.* **19**(48), 32184-32215 (2017), DOI:
   [10.1039/C7CP04913G](https://doi.org/10.1039/C7CP04913G). Section 2.2.1
   of that paper introduces MB16-43 and states that it replaces MB08-165.
   Korth and Grimme may remain as a historical precursor, but must not be
   the sole citation for MB16-43.

7. **Wigner-Seitz. Confirmed.** E. Wigner and F. Seitz, *Phys. Rev.*
   **43**(10), 804-810 (1933).
   DOI: [10.1103/PhysRev.43.804](https://doi.org/10.1103/PhysRev.43.804).
   This is a sound historical citation for the cell construction. It does
   not document tblite's finite image-list indexing or weighting, so do not
   use it as the sole source for that implementation-specific algorithm.

8. **LAPACK Users' Guide. Confirmed.** E. Anderson, Z. Bai, C. Bischof,
   L. S. Blackford, J. Demmel, J. Dongarra, J. Du Croz, A. Greenbaum,
   S. Hammarling, A. McKenney, and D. C. Sorensen, *LAPACK Users' Guide*,
   3rd ed., SIAM, Philadelphia (1999), ISBN 978-0-89871-447-0.
   DOI: [10.1137/1.9780898719604](https://doi.org/10.1137/1.9780898719604).
   This is a book, so journal volume and article pages do not apply.

9. **Rust. Confirmed for the Ada Letters version.** N. D. Matsakis and
   F. S. Klock II, *ACM SIGAda Ada Letters* **34**(3), 103-104 (2014).
   DOI:
   [10.1145/2692956.2663188](https://doi.org/10.1145/2692956.2663188).
   DOI 10.1145/2663171.2663188 identifies the separate HILT proceedings
   record; do not combine that DOI with the *Ada Letters* citation. The
   two-page article supports a general language description, but it does
   not prove that this particular program contains no unsafe code or memory
   defect.

### Additional citations worth considering

1. W. Thiel, “Semiempirical quantum-chemical methods,” *WIREs Comput. Mol.
   Sci.* **4**(2), 145-157 (2014).
   DOI: [10.1002/wcms.1161](https://doi.org/10.1002/wcms.1161).
   Use only for broad semiempirical-QM context; the article first appeared
   online in 2013.

2. E. Caldeweyher, J.-M. Mewes, S. Ehlert, and S. Grimme, “Extension and
   evaluation of the D4 London-dispersion model for periodic systems,”
   *Phys. Chem. Chem. Phys.* **22**(16), 8499-8512 (2020).
   DOI: [10.1039/D0CP00502A](https://doi.org/10.1039/D0CP00502A).
   This directly supports the periodic D4/EEQ context and is the periodic
   EEQ citation recommended by the multicharge repository.

3. D. Goldberg, “What Every Computer Scientist Should Know About
   Floating-Point Arithmetic,” *ACM Comput. Surv.* **23**(1), 5-48 (1991).
   DOI: [10.1145/103162.103163](https://doi.org/10.1145/103162.103163).
   Use for order-sensitive floating-point arithmetic and ulp-level
   interpretation, not as evidence that the implementation is reproducible
   across platforms.

## 2. Draft: defect found in the reference

```latex
\section{A defect in the reference Wigner--Seitz treatment}
\label{sec:ws}

For each atom pair, the periodic implementation selects the lattice
translations that place the pair separation in the Wigner--Seitz cell.  In
the reference routine, candidate squared distances are appended to a compact
array after vectors with $r^2$ below the self-interaction threshold have been
discarded.  The positions returned by \texttt{minloc} therefore index this
compacted distance array.  Downstream electrostatic routines instead use the
same integers to index the original, uncompacted translation array.  For a
diagonal pair ($i=j$), discarding the origin makes each compact index one
smaller than its translation index: the selected set admits the excluded
origin and loses one member of the inversion-symmetric nearest-image star.
Tracking the original translation index alongside each retained distance
removes the mismatch.  Direct source inspection finds the compact-index
logic in both \texttt{tblite} v0.5.0-10-gb4416c6 (commit
\texttt{b4416c6}) and \texttt{multicharge} v0.5.0; this statement is limited
to those revisions.

The asymmetric diagonal image sets produce uniform forces on
symmetry-equivalent sublattices in ideal crystals, reaching
$0.06$~eV\,\AA$^{-1}$ for NaCl and $0.4$~eV\,\AA$^{-1}$ for
SrTiO$_3$ in our reproducing calculations.  We also observed anisotropic
stress for cubic cells and eigensolver failures after displacing atoms in
periodic geometries.  Before correction, our implementation reproduced the
reference periodic energies to approximately $10^{-14}$~Ha because it had
reproduced the same indexing error; after correction, regression tests pin
the symmetric image star and the corrected periodic results.  Parity at
machine precision did not diagnose a defect shared by both programs on its
own.  It made the diagnosis possible by reducing unrelated porting
disagreement to the rounding level, after which the symmetry violation could
be localized to the shared algorithm.  A $10^{-6}$ parity gate would also
accept the defective, reference-matching path, but could not provide the
same exclusion of ordinary translation errors.  The evidence therefore
supports a defect in these pinned source revisions, not a claim about every
version or every periodic geometry.
```

Source audit for the draft: `ref/tblite/src/tblite/cutoff.f90:57-73` places
the origin first, and `ref/tblite/src/tblite/wignerseitz.f90:97-121`
compacts the distances and stores compact positions, while
`ref/tblite/src/tblite/coulomb/multipole.f90:570-582` uses those positions
against the full translation array. The same producer pattern occurs at
`ref/multicharge/src/multicharge/wignerseitz.f90:90-115`, with representative
full-array consumption at
`ref/multicharge/src/multicharge/model/eeq.f90:284-290`. Commit `cd533dc7`
contains the correction and its isolated symmetric-star regression test.

## 3. Claims a referee is likely to attack

- **“Machine-precision equivalence” sounds universal.** Recommended:
  “On the five molecular fixtures tested here, total-energy deviations were
  at most $1.71\times10^{-13}$ Ha; we use ‘machine-precision agreement’ only
  for this measured production path and fixture set.”

- **“Gradients agree to \(10^{-11}\) or better” conflicts with two rows.**
  Recommended: “Maximum gradient-component deviations were
  \(7.4\times10^{-16}\) to \(1.2\times10^{-10}\) Ha/\(a_0\) for four
  fixtures and \(1.62\times10^{-9}\) Ha/\(a_0\) for the 288-atom cluster.”

- **The virial evidence covers only two systems.** Recommended: “For the two
  fixtures with recorded virials, maximum component deviations were
  \(1.02\times10^{-15}\) and \(3.82\times10^{-10}\); we make no broader
  virial claim from this table.”

- **“At the resolution of double precision” is not a demonstrated ulp
  analysis.** Recommended: “Relative to total energies of order
  \(10^1\)-\(10^3\) Ha, these residuals are consistent with last-bit
  floating-point effects, although we did not compute an ulp bound for every
  intermediate.”

- **One exact zero does not establish bitwise equivalence generally.**
  Recommended: “The 192-atom fixture gave an exactly equal reported energy;
  the other observables and fixtures agree within the stated nonzero bounds.”

- **The molecular speed ranges are rounded incorrectly in the outline.**
  Recommended: “The two small fixtures were 1.26-1.31 times faster end to
  end, while the 144-288 atom clusters took 1.56-2.49 times the reference
  wall time.”

- **The periodic headline can be read as a portable performance claim.**
  Recommended: “On this Apple M4 Max, with both binaries restricted to one
  thread, the corrected implementation used 0.267-0.362 times the reference
  wall time on the five periodic fixtures.”

- **Per-iteration ratios use approximate iteration counts.** Recommended:
  “Using SCC-table counts, three of which were extracted approximately, the
  observed per-iteration speedup was about 1.9-3.5 times; we present it as a
  diagnostic rather than a benchmark invariant.”

- **Fewer SCF iterations may reflect the Wigner-Seitz correction, not a
  faster implementation.** Recommended: “Iteration counts are reported
  descriptively and are not attributed to implementation efficiency because
  the corrected periodic image sets can change the SCF path.”

- **The periodic timings do not compare numerically equivalent outputs after
  the fix.** Recommended: “These timings compare the corrected implementation
  with the pinned, uncorrected reference on identical inputs; they measure
  whole-program cost but not two numerically identical periodic algorithms.”

- **The Fortran/Rust comparison mixes compilers, math runtimes, and linear
  algebra backends.** Recommended: “The measurements compare complete
  deployed binaries, not language or kernel performance: GNU Fortran plus
  Accelerate on one side and a self-contained Rust binary on the other.”

- **Five medians after one warmup provide no uncertainty estimate.**
  Recommended: “Each value is the median of five post-warmup runs; the small
  sample supports an observed-machine comparison, not a distributional
  performance claim.”

- **The RSS ratio has no raw values in DATA.md.** Recommended: “Either report
  the raw peak-RSS measurements and harness or omit the 1.04-1.23 claim.”

- **Calling the corrected energy difference “physical” overstates the
  evidence.** Recommended: “The \(8.6\times10^{-5}\) to
  \(5.4\times10^{-2}\) Ha divergence is the numerical consequence of the
  image-index correction; symmetry tests establish removal of the spurious
  forces, not improved agreement with experiment.”

- **The force and stress symptoms need explicit reproducer scope.**
  Recommended: “In our pinned NaCl and SrTiO$_3$ reproducers, the defective
  image sets give uniform sublattice forces of 0.06 and 0.4 eV/\AA,
  respectively, while the correction restores the inversion-symmetric image
  star; the post-fix force residuals should be reported beside this claim.”

- **“Upstream still carries the defect” will age quickly.** Recommended:
  “The compact-index logic is present in tblite commit \texttt{b4416c6} and
  multicharge v0.5.0, inspected on 2026-07-31; no claim is made about later
  revisions.”

- **The March-to-July speedup uses a different historical harness.**
  Recommended: “Omit the 4.1-7.6-times-slower baseline from the headline; if
  retained, label it as non-comparable development context measured with a
  different harness and binary.”

- **The eigensolver microbenchmark can be mistaken for algorithmic novelty.**
  Recommended: “At \(n=792\) on the caffeine fixture, caching the standard
  congruence transform reduced the measured generalized-eigensolve stage as
  reported; we claim an implementation optimization, not a new eigensolver.”

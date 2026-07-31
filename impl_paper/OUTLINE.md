# Paper outline and constraints (for drafting agents)

Deliverable: `impl_paper/main.tex`, a short (4-5 page, single column or
two-column article class) paper compiled with pdflatex. Figures exist as PDFs
in `impl_paper/figures/` (fig_equivalence.pdf, fig_molecular_scaling.pdf,
fig_periodic.pdf, fig_ws_defect.pdf). All numbers come from `impl_paper/DATA.md`
(final c12 numbers in the figure-script output; do not invent numbers).

Title (working): "A Lightweight Pure-Rust Implementation of GFN2-xTB:
Machine-Precision Equivalence, Single-Core Performance, and a Defect Found in
the Reference"

Author: Boyu Wu (boyu@atom.li). Availability: a working deployment of the
implementation is available at https://tako.atom.li. Never call the code
"tb.rs"; refer to it as "our implementation" / "a lightweight GFN2-xTB
implementation powering Tako (https://tako.atom.li)".

Register: algorithm/method level, engineering-report tone, no source-code
internals beyond "pure Rust, memory-safe, self-contained (no external
BLAS/LAPACK, no platform intrinsics), single static binary". No marketing.

Sections:
1. Introduction. GFN2-xTB in production use; why an independent, self-contained
   reimplementation (deployability incl. WebAssembly-class portability,
   memory safety, auditability); the equivalence-first methodology: the port is
   held to machine-precision agreement with the reference tblite on energies,
   gradients, and virials, which turns validation into a pass/fail oracle.
2. Method summary (brief, cite equations rather than reproduce all): GFN2
   Hamiltonian ingredients (2nd/3rd-order self-consistent multipole
   electrostatics, D4 dispersion, EEQ-free SAD guess as used), periodic
   treatment via Wigner-Seitz cells; implementation constraints (pure Rust,
   translated LAPACK subset, order-preserving summation policy so parity holds).
3. Numerical equivalence (Fig 1, Fig 4 story split: Fig 1 molecular). Energies
   <2e-13 Ha over 6-288 atoms, gradients <2e-11, virials ~1e-10..1e-15.
4. Performance (Fig 2 molecular scaling, Fig 3 periodic). Headlines: periodic
   GFN2 2.8-3.7x faster wall-clock than the reference (1.9-2.6x per SCF
   iteration), single thread; small molecules ~1.25x faster end-to-end; dense
   144-288-atom clusters within 1.6-2.4x of the reference despite the
   reference using Apple Accelerate and our implementation using no external
   BLAS at all. State comparisons-are-whole-binaries caveat.
5. A defect found in the reference (Fig 4). The Wigner-Seitz self-image
   indexing defect in tblite/multicharge: compacted distance list vs full
   translation-array indexing shifts all diagonal image sets by one
   translation; consequences (spurious uniform sublattice forces in perfect
   crystals: 0.06 eV/A NaCl, 0.4 eV/A SrTiO3; anisotropic stress in cubic
   cells; eigensolver failures on displaced periodic geometries). Our
   implementation tracked the reference at 1e-14 Ha until the fix, then pins
   corrected values (Fig 4 shows the deliberate divergence). Point: only
   machine-precision cross-validation makes such defects visible; a 1e-6
   tolerance would have hidden it.
6. Conclusion + availability + data statement.

Citations (verify plausibility, format consistently, bibliography inline
thebibliography is fine):
- Bannwarth, Ehlert, Grimme, J. Chem. Theory Comput. 15, 1652 (2019) [GFN2]
- Bannwarth et al., WIREs Comput. Mol. Sci. 11, e1493 (2021) [xtb package]
- Grimme, Bannwarth, Shushkov, J. Chem. Theory Comput. 13, 1989 (2017) [GFN1]
- Caldeweyher et al., J. Chem. Phys. 150, 154122 (2019) [D4]
- tblite, https://github.com/tblite/tblite (v0.5.0-10-gb4416c6) [reference]
- Korth, Grimme, J. Chem. Theory Comput. 5, 993 (2009) [MB16-43 mindless set]
- Wigner, Seitz, Phys. Rev. 43, 804 (1933) [Wigner-Seitz cell]
- Anderson et al., LAPACK Users' Guide, 3rd ed., SIAM (1999)
- Matsakis, Klock, Ada Lett. 34(3), 103 (2014) [Rust]
Do not add citations you cannot verify exist.

Style rules (binding):
- No em dashes. No "It is worth noting", "plays a crucial role", "Notably".
- No enumeration reflex ("Three observations follow. First...").
- Discourse markers ("Note that") fine in moderation; methods passive fine.
- Every claim tied to a number from DATA.md or explicitly qualified.
- Single-machine, single-thread scope stated once, plainly.
- Tables: booktabs. Figures referenced in text. Keep total under ~5 pages.

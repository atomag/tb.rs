# Independent fact-check of `impl_paper/main.tex`

Scope: bibliography, citation fit, and the requested algorithm claims only. Benchmark and parity numbers were not assessed.

1. **VERDICT: OK - `gfn2` bibliography.** Item: Bannwarth, Ehlert, and Grimme, *J. Chem. Theory Comput.* **15**, 1652-1671 (2019), DOI 10.1021/acs.jctc.8b01176, is real; the authors, title, journal, volume, first page, and year in the manuscript are correct. Recommended correction: None.

2. **VERDICT: OK - `xtb` bibliography.** Item: Bannwarth, Caldeweyher, Ehlert, Hansen, Pracht, Seibert, Spicher, and Grimme, *WIREs Comput. Mol. Sci.* **11**, e1493 (2021), DOI 10.1002/wcms.1493, is real and correctly cited. Recommended correction: None.

3. **VERDICT: OK - `gfn1` bibliography.** Item: Grimme, Bannwarth, and Shushkov, *J. Chem. Theory Comput.* **13**, 1989-2009 (2017), DOI 10.1021/acs.jctc.7b00118, is real and correctly cited. Recommended correction: None.

4. **VERDICT: OK - `d4` bibliography.** Item: Caldeweyher, Ehlert, Hansen, Neugebauer, Spicher, Bannwarth, and Grimme, *J. Chem. Phys.* **150**, 154122 (2019), DOI 10.1063/1.5090222, is real and correctly cited. Recommended correction: None.

5. **VERDICT: DOUBTFUL - `tblite` bibliography.** Item: The repository, title, commit `b4416c6`, and description `v0.5.0-10-gb4416c6` are real and match the checked-in reference, but this is a software snapshot, not a publication, and “The tblite developers” is an informal group author. Recommended correction: Keep it explicitly typed as software; for archival bibliographic metadata, cite a released archive/DOI and its named creators if one is available, while retaining the exact commit pin.

6. **VERDICT: OK - `gmtkn55` bibliography.** Item: Goerigk, Hansen, Bauer, Ehrlich, Najibi, and Grimme, *Phys. Chem. Chem. Phys.* **19**, 32184-32215 (2017), DOI 10.1039/C7CP04913G, is real and correctly cited. Recommended correction: None.

7. **VERDICT: OK - `mindless` bibliography.** Item: Korth and Grimme, *J. Chem. Theory Comput.* **5**, 993-1003 (2009), DOI 10.1021/ct800511q, is real and correctly cited. Recommended correction: None.

8. **VERDICT: OK - `wignerseitz` bibliography.** Item: Wigner and Seitz, *Phys. Rev.* **43**, 804-810 (1933), DOI 10.1103/PhysRev.43.804, is real and correctly cited. Recommended correction: None.

9. **VERDICT: OK - `elpa` bibliography.** Item: Marek, Blum, Johanni, Havu, Lang, Auckenthaler, Heinecke, Bungartz, and Lederer, *J. Phys.: Condens. Matter* **26**, 213201 (2014), DOI 10.1088/0953-8984/26/21/213201, is real and correctly cited. Recommended correction: None.

10. **VERDICT: OK - `goldberg` bibliography.** Item: Goldberg, *ACM Comput. Surv.* **23**(1), 5-48 (1991), DOI 10.1145/103162.103163, is real; the manuscript gives the correct first page and other metadata. Recommended correction: None.

11. **VERDICT: DOUBTFUL - MB16-43 provenance.** Item: The GMTKN55 paper directly introduces MB16-43 as 43 artificial 16-atom systems. Korth and Grimme (2009) introduced “mindless” benchmarking and MB08-165, not MB16-43. A joint citation can suggest that both papers define MB16-43. Recommended correction: Cite `gmtkn55` for the MB16-43 set; cite `mindless` separately only when explaining the earlier mindless-benchmarking concept or MB08-165.

12. **VERDICT: OK - Wigner-Seitz citation context.** Item: Wigner and Seitz (1933) is an appropriate foundational citation for constructing the primitive cell from points closer to one lattice site than to any other. It is not evidence for the program-specific indexing algorithm, but the manuscript does not use it that way. Recommended correction: None.

13. **VERDICT: OK - ELPA citation context.** Item: Marek et al. explicitly describe forming and storing the inverse Cholesky factor and state that it can be precomputed once for repeated SCF iterations when the overlap is fixed. This directly supports the prior-art sentence. Recommended correction: None.

14. **VERDICT: WRONG - Goldberg citation context.** Item: Goldberg explains why IEEE arithmetic does not require elementary transcendental functions to be correctly rounded and discusses the table-maker’s dilemma. It does not establish that the particular Rust and Fortran runtimes used here implement `exp`, `erf`, and `powf` non-correctly, nor that those calls caused the observed residuals. Recommended correction: Say that cross-runtime last-bit differences are plausible because these functions lack the relevant correctly-rounded guarantee; retain the stronger causal claim only with direct tests or implementation-specific documentation.

15. **VERDICT: OK - GFN2 expansion and SCC description.** Item: Bannwarth et al. formulate GFN2-xTB as an SCC method with a minimal valence basis and retained terms through third order in the density fluctuation; solving a generalized eigenproblem and updating charges/multipoles is consistent with the paper. Recommended correction: For maximum precision, say that the retained third-order contribution is the onsite shell-charge term, not an unrestricted third-order functional.

16. **VERDICT: WRONG - claimed feature separating GFN2 from GFN1.** Item: “The feature that separates GFN2-xTB from GFN1-xTB is its second-order electrostatics” is false as written. GFN1/DFTB already contain isotropic second-order monopole ES/XC terms. GFN2’s novelty is the anisotropic multipole extension through quadrupoles for ES/XC, together with charge-dependent self-consistent D4 dispersion and other changes. Recommended correction: Replace the sentence with that narrower distinction.

17. **VERDICT: DOUBTFUL - schematic second-order equation.** Item: The listed charge-charge, charge-dipole, charge-quadrupole, and dipole-dipole interaction families agree schematically with Eq. 25 of Bannwarth et al., and the following shell-resolution caveat is valid. However, labeling the displayed sum as all of \(E^{(2)}\) conflates the shellwise isotropic ES/XC term (Eq. 20) with anisotropic electrostatics, omits the onsite anisotropic XC contribution (Eq. 31) and density-dependent dispersion part of Eq. 6, and writes the charge-quadrupole kernel as a bold vector despite a rank-2 contraction. Recommended correction: Label it explicitly as a schematic ES contribution, use a rank-2 kernel for \(q\Theta\), and state separately that total second order also contains AXC and dispersion terms.

18. **VERDICT: OK - schematic third-order equation.** Item: \(E^{(3)}=\frac13\sum_A\sum_l\Gamma_{A,l}q_{A,l}^3\) matches Eqs. 7 and 20 of Bannwarth et al.; the shellwise onsite form and charged-state stabilization statement are supported. Recommended correction: None.

19. **VERDICT: OK - self-consistent D4 description.** Item: The GFN2 paper explicitly incorporates the D4-type, charge-dependent dispersion energy self-consistently. Recommended correction: Cite `gfn2` alongside `d4` at this sentence so the method-specific self-consistent wiring is sourced as well as the general D4 model.

20. **VERDICT: OK - cached-congruence algebra.** Item: With \(S=U^{T}U\), \(X=U^{-1}\), and \(C=XZ\), left multiplication by \(X^T\) gives \(\widetilde H=X^THX\), \(\widetilde HZ=ZE\), and \(C=XZ\). The transformed eigenvectors satisfy both \(HC=SCE\) and \(C^TSC=I\). Recommended correction: None.

21. **VERDICT: OK - equivalence to the `dsygst` route.** Item: For the upper-triangular, type-1 generalized symmetric problem, LAPACK’s reduction is \(A\leftarrow\mathrm{inv}(U^T)A\mathrm{inv}(U)=X^TAX\), followed by \(UC=Z\). The cached form is mathematically the same congruence and back-transform, with the explicit inverse reused. The repository’s isolated `test_congruence_reduction_matches_dsygst` pins this equivalence. Recommended correction: None.

22. **VERDICT: DOUBTFUL - “sequential” characterization.** Item: The standard blocked reduction and triangular solve have outer block dependencies, and this repository’s `dsygst` path has a serial block traversal, so the contrast with reusable GEMM panels is directionally sound. “The reduction and back-transform carry a sequential dependence” can nevertheless be read as saying the whole operations are sequential; blocked `dsygst` already contains BLAS-3 work, and triangular solves expose parallelism within panels or across right-hand sides. Recommended correction: Say that their outer block traversal is dependency-ordered and that this implementation exposes less GEMM-dominated work, rather than calling the complete stages inherently sequential.

23. **VERDICT: DOUBTFUL - “halves the arithmetic” panel claim.** Item: An ideal multiplication by an exactly triangular \(X\) has about half the nonzero products of a dense-square multiplication, but the implemented fixed-width panels retain a zero wedge at panel boundaries. Thus “halves” is asymptotic shorthand, not an exact operation count; the upper-triangle-only second congruence product also has a different count from the full back-transform. Recommended correction: Use “avoids most zero-triangle work and approaches the triangular-multiply count” or provide separate finite-\(n\), panel-width-aware flop counts for reduction and back-transform.

24. **VERDICT: OK - Wigner-Seitz defect mechanism in the checked-in Fortran.** Item: `wignerseitz.f90:get_pairs` skips \(r^2<\mathrm{thr}\), compacts surviving distances into `dist(img)`, then stores compact positions `pos` in `tridx`. For a diagonal pair, the skipped entry is the origin, which `cutoff.f90` emits first. `multipole.f90` later applies those compact positions directly to the uncompressed `wsc%trans` array. Every selected diagonal index is therefore one translation early, reintroducing the origin and dropping a selected image; inversion symmetry can be broken. Recommended correction: None to the mechanism; naming `cutoff.f90` as the source of the origin-first ordering would make the explanation self-contained.

25. **VERDICT: OK - consumer and correction description.** Item: `multipole.f90` uses `wsc%trans(:,wsc%tridx(...))` in both the multipole interaction construction and gradient/stress paths. Recording the original translation index beside each compacted distance is the correct repair and is exactly what commit `cd533dc7` implements. That commit also adds a non-vacuous cubic diagonal-star test requiring six nearest images, no origin, and zero vector sum. Recommended correction: None.

26. **VERDICT: DOUBTFUL - scope of the Wigner-Seitz consequences.** Item: Loss of inversion symmetry can produce uncancelled force and anisotropic stress contributions, but “a perfect crystal, where symmetry requires all forces to vanish” is too broad: periodicity alone does not place every atom at a force-free symmetry site. Likewise, “for an off-diagonal pair, nothing goes wrong” assumes no atom pair is a periodic duplicate that also triggers the distance skip. Recommended correction: Say “for the tested high-symmetry crystals” and qualify the off-diagonal statement with “for non-duplicate atomic sites.”

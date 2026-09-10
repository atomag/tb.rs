# Occupation-preserving canonicalization with AO-row residual certification

## Scope

The GPU implementation retains the established finite, restricted, integer-occupation precision route at 529–1024 atomic orbitals. GPU arithmetic uses f32, with compensated twofold intermediates in cancellation-sensitive contractions. The CPU canonicalizer uses native f64 and supports contiguous equal-occupation blocks, including fractional occupations and two spin channels. Neither implementation changes the Hamiltonian, the original SCF energy/density stopping thresholds, or the original macrocycle/Jacobi budgets.

## A distinct implementation defect: speculative checkpoint ownership

A terminal checkpoint could previously be encoded before the GPU had converged. The former unconditional buffer copy placed the current density into the first DIIS error-history plane during those speculative checkpoints. That plane was still live and subsequently consumed by DIIS, and a populated-history regression reproduced the corruption. The intermediate repair gated a standalone predictor-snapshot dispatch on terminal device state. The final production cleanup removes geometry-predictor reuse of DIIS history entirely and retires that standalone shader. Current resident SCF therefore gives the DIIS history planes a single live owner; no predictor checkpoint kernel can modify them during a generation. The populated-history regression remains as coverage of the original ownership failure.

## Density and canonical orbitals have separate invariants

For a complete real orbital frame,

\[
C^{\mathsf T}SC=I,\qquad D=\operatorname{diag}(I_{n_o},0),\qquad
P=2CDC^{\mathsf T},\qquad H=C^{\mathsf T}F[P]C.
\]

Let \(U=\operatorname{diag}(U_o,U_v)\) be an orthogonal rotation inside the two equally occupied blocks. Since \(UDU^{\mathsf T}=D\), replacing \(C\) by \(CU\) preserves the density in exact arithmetic. The accepted GPU density buffer and persistent restart-basis buffer are therefore left entirely untouched by canonical publication. Independent projector and overlap-metric checks bound the difference between the stored density and that reconstructed from rounded output coefficients.

The physical canonical-orbital requirement remains

\[
\max_{\mu i}\left|F[P]C-SC\operatorname{diag}(\varepsilon)\right|_{\mu i}
\le 2\times10^{-5}.
\]

The previous entrywise maximum of \(H_{ov}\) depends on orbital gauge. An actual molecular counterexample passed that entrywise test and failed the full AO residual after block canonicalization. An experimental global Frobenius test was also rejected: it exhausted four terminal corrections while the canonical AO residual was already only \(5.60\times10^{-6}\). Both failed candidates remain recorded.

## Tight gauge-invariant certificate

Define \(H_{\mathrm{off}}\) to retain only occupied–virtual and virtual–occupied couplings, and form

\[
B=SC H_{\mathrm{off}},\qquad
b=\max_{\mu,\,q\in\{o,v\}}\left(\sum_{i\in q} B_{\mu i}^2\right)^{1/2}.
\]

Under an independent occupation-block rotation,

\[
C'=CU,\quad H'_{\mathrm{off}}=U^{\mathsf T}H_{\mathrm{off}}U,
\quad B'=BU.
\]

Consequently each occupation-block AO-row Euclidean norm, and hence \(b\), is invariant. Keeping occupied and virtual columns separate tightens the previous whole-row bound without changing the componentwise output requirement. Once the two diagonal blocks have been diagonalized, completeness and exact metric orthogonality imply

\[
F[P]C'-SC'\operatorname{diag}(\varepsilon)=BU.
\]

Every entry of the canonical residual is bounded by its corresponding occupation-block row norm. This yields a substantially tighter bound than summing coupling errors over the entire molecule. Finite arithmetic adds projection, metric and diagonalization defects, so the implementation reserves a margin with \(b\le1.8\times10^{-5}\), then independently evaluates the actual full AO residual at the unchanged \(2\times10^{-5}\) gate. The bound is a correction decision, and the actual residual is the final publication test.

The initial calculation forms only \(FC_v\) and \(C_o^{\mathsf T}FC_v\). Existing scratch then holds a freshly computed \(SC\) for the current corrected coefficients, and a tiled contraction forms separate occupied/virtual row partials of \(SC H_{\mathrm{off}}\). Occupation-block structure skips products known to vanish. A row reduction emits the squared bound, and the device controller applies its square root. All AO-square storage is reused from the completed spectral stage. After a density-changing terminal correction, the physical Fock is rebuilt and the same bound is recomputed. The four-correction cap remains unchanged.

## Live secant state and metric-product ownership

The retained-SC experiment reused `sorted_vectors` for the low half of a saved metric product. The secant kernel still needed this allocation as its previous accepted tangent, so certification overwrote live nonlinear-solver history. The saved metric product also preceded coefficient retraction. Both invalid assumptions are removed: certification refreshes S*C from the current C, uses only dead Jacobi-vector storage for row partials, and leaves secant history bitwise unchanged. A nonidentity-metric f64 oracle starts with populated history and NaN scratch and tests both compact and full projection paths.

The refreshed S*C remains live after the row reduction. `encode_terminal_quality_from_stationarity` consumes it immediately after diagonal publication, eliminating a duplicate cubic product without extending a stale product across coefficient changes. The same regression checks the downstream metric and particle-count reductions. The caller's indirect schedule removes exactly one matrix dispatch per terminal correction; initial certification and the correction cap are unchanged.

## Block Rayleigh–Ritz publication

For each equal-occupation block \(b\), the CPU evaluates

\[
H_b=C_b^{\mathsf T}(FC_b),\qquad H_bU_b=U_b\varepsilon_b,
\qquad C_b'=C_bU_b.
\]

The revised CPU path avoids the former full rotation matrix, generalized eigensolve against an identity metric, and second full Fock projection used solely to recover energies. It returns the block eigenvalues directly and handles singleton blocks without an eigensolve. Tests cover clustered levels, a nonidentity overlap metric, fractional occupations, both spin channels, density preservation and invalid values.

The GPU performs the same block operation through tiled twofold-f32 contractions and the existing device-controlled block-Jacobi solver. Occupied and virtual blocks execute serially over shared full-SCF matrix/vector scratch. Small solver schedules, local rotations, norm partials and eigenvalue storage are retained for reuse. There is no new full-size dense matrix allocation. Canonicalization runs when an explicit orbital state is requested; energy-only calculations retain the resident subspace frame.

Publication validates full residual, metric, particle count, finite eigenvalues and level order. Failed or exhausted block solves propagate an error. A subsequent state request reuses the cached host state. A new SCF generation invalidates the canonical-state marker before recurrence starts.

## Numerical and execution validation

`physical.py` requires full-column residual, compensated device/f64 residual agreement, overlap metric, density projector, electron count, same-density total energy, Fock, shell and atom consistency. Its materializing diagnostic runs are explicitly distinct from energy-only trajectories.

`campaign.py --audit` additionally repeats each device-only/geometry prefix and requests canonical state only after its last energy operation. The complete preceding energy/cycle signature must match the corresponding uninstrumented prefix exactly. A separate CPU preparation then rebuilds the fixed-density Fock and overlap in f64 and checks the returned canonical orbitals. This closes the earlier observational gap where diagnostic materialization could alter restart behavior.

The targeted tests also require a genuine nonzero DIIS history before testing checkpoint preservation, and reject nonfinite values, metric failure, particle-count failure, unsorted levels, inherited errors and incomplete convergence. Performance is measured separately from numerical acceptance, with isolated reversed process orders, complete geometry-sequence totals, per-call medians, CPU energy references, peak RSS and allocation telemetry. Empirical f32 accuracy remains qualified by the tested adapter and physical cases; twofold contractions are not a claim of universally exact binary64 arithmetic.

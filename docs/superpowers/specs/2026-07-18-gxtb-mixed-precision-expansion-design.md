# g-xTB Mixed-Precision Expansion Experiment Design

Date: 2026-07-18

## Objective

Find the largest real WASM work reduction that can be obtained by widening the
existing opt-in mixed-precision experiment without exceeding a `1e-3` relative
error in final single-point energy, atomic charges, forces, or stress.

The experiment may change numerical kernels and eliminate algebraically
redundant work. It must not change g-xTB equations, coefficients, selectors,
damping, ownership, or topology. Persistent model and SCF state, convergence
tests, and reported results remain `f64`.

## Acceptance contract

Each candidate is compared with the full-`f64` path from the same executable,
input, and settings. A candidate passes only when:

- every baseline-converged case also converges;
- total energy relative error is at most `1e-3`;
- atomic-charge vector relative L2 error is at most `1e-3`;
- Cartesian-force vector relative L2 error is at most `1e-3`;
- periodic stress-tensor relative Frobenius error is at most `1e-3`.

For a vector or tensor `x`, relative error is
`norm(mixed - reference) / max(norm(reference), 1e-12)`. Iteration drift is
reported exactly but is not itself a rejection unless it erases the runtime
gain or prevents convergence.

Intermediate matrices do not have a production acceptance gate. Diagnostic
intermediate comparisons are localization evidence only. The final-observable
contract authorizes numerical-kernel selection, not a new theory term.

## Candidate families

### A. Existing mixed GEMM overhead

Measure packing, validation, zero-fill, allocation, multiplication, widening,
and output-write work separately. Test changes one at a time:

1. skip redundant full-buffer zeroing when logical rows/columns overwrite it;
2. use contiguous-slice conversion and output access where available;
3. reuse output storage and mixed scratch across KFOCK calls;
4. pack invariant overlap once and changing density once per KFOCK call;
5. retain mixed product output for a following mixed product instead of
   narrowing the just-widened output again;
6. sweep row/column tiles `8x4`, `8x8`, `12x4`, and `16x4`;
7. compare 32-depth chunked accumulation with a full-depth `f32` dot;
8. test relaxed multiply-add only if the toolchain emits a released WASM
   instruction accepted by the installed Wasmtime.

All variants still reject non-finite input/output and dimension mismatches.

### B. KFOCK work elimination and fusion

For matrices proven exactly symmetric at runtime, test deriving `S*P` from the
transpose of `P*S`. Non-symmetric diagnostic inputs continue to compute both
products. This is an algebraic identity, not an inferred correction.

Test fusing the existing constant scale and destination addition into product
output writes to avoid temporary arrays and extra full-matrix passes. Preserve
the exact-zero block topology.

### C. Additional SCF products

Test independently:

- density reconstruction from coefficients and occupations;
- Mulliken/charge matrix products and contractions;
- force- and stress-only dense contractions;
- ACP and other one-time pre-SCF dense products;
- cubic eigensolver transforms and eigenvector backtransforms.

The eigensolver factorization, eigenvalues, overlap factorization, convergence
metrics, and residual checks remain `f64`. An eigensolver mixed candidate must
perform an `f64` residual/orthogonality check and explicit refinement; rejection
is an error, not a silent rerun through the full solver.

## Selection and no-fallback behavior

Experimental candidates use separate private environment controls so failures
can be attributed. A cumulative mode enables only candidates that passed in
isolation. Unsupported topology or derivative combinations return a clear
error. A granular experiment that leaves an unselected subsystem in its
documented default `f64` mode is not a fallback; a selected mixed subsystem may
not silently rerun in `f64`.

The normal default remains full `f64` throughout this work.

## Validation corpus

Use:

- the six released finite molecular charge-parity cases;
- 144-atom, 396-AO `bench_data/caffeine6_dense.xyz`;
- charged open-shell caffeine;
- available finite heavy-element g-xTB cases;
- at least one converged finite analytic-force case;
- at least one converged periodic stress case.

Record energy, charge, force, stress, convergence, iterations, wall time, KFOCK
sub-buckets, SCF buckets, peak RSS, and stripped artifact size.

## Decision rule

Rank candidates by measured end-to-end WASM time saved, not isolated kernel
throughput. Retain a production experiment only when it passes every applicable
final-output gate and produces a repeatable improvement after warmup. Combine
passing candidates greedily, then rerun the complete corpus. Native regressions
are reported and prevent native default enablement.


# g-xTB WebGPU expectation-driven performance protocol

Every GPU experiment starts with a written prediction. Measurements are interpreted only after the expected direction, structural counters, numerical tolerances, and rejection criteria are fixed.

## Experiment record

Each experiment records:

1. **Invariant:** scientific and trajectory semantics that must remain unchanged.
2. **Intervention:** the exact ownership or scheduling edge being changed.
3. **Structural prediction:** expected submissions, hard waits, matrix readbacks, upload/readback bytes, and allocations per SCF cycle.
4. **Timing prediction:** a bounded estimate derived from the current stage timings.
5. **Numerical prediction:** allowed energy, density, orbital, DIIS, gradient, and iteration-count deviations.
6. **Falsifier:** an observation that rejects the implementation hypothesis.
7. **Diagnosis:** the dependency or cost model that explains a rejected prediction.
8. **Decision:** retain, revise, or revert.

## Required structural gates

| Pipeline | Hard waits/cycle | Submissions/cycle | Full-matrix readbacks/cycle |
|---|---:|---:|---:|
| Bridge baseline | 3 | 6 | 3 |
| Fused hybrid | 1 | 2 | 1 |
| Resident | 0 | 1 | 0 |
| Resident chunked by C cycles | 0 | 1/C | 0 |

A stage is accepted only when its measured counters satisfy the declared phase contract. Timing improvements alone cannot compensate for a structural regression.

## Required numerical gates

Compare cycle by cycle whenever the two trajectories have the same cycle count:

\[
E_k,\quad \Delta E_k,\quad
\lVert P_k-P_{k-1}\rVert_{\mathrm{RMS}},\quad
\lVert F_k-F_{k-1}^{\mathrm{mixed}}\rVert_{\mathrm{RMS}},
\]

\[
\operatorname{Tr}(P_kS),\quad
\lVert C_k^{T}SC_k-I\rVert,\quad
\varepsilon_{\mathrm{HOMO}},\quad
\varepsilon_{\mathrm{LUMO}}.
\]

Also compare DIIS coefficients, DIIS history length, SCF iteration count, final energy, analytical gradient, net force, and open-shell magnetization.

## Interpretation rule

Given predicted interval \([L,U]\) and observation \(x\):

- `matched` when \(L\le x\le U\);
- `better_than_expected` when the optimization objective is lower and \(x<L\);
- `worse_than_expected` when \(x>U\);
- `invalid` when a scientific or structural gate fails.

Unexpected results trigger diagnosis before the next optimization. The next intervention must state which assumption of the previous cost or dependency model was wrong.

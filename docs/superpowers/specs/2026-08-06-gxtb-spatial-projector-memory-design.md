# g-xTB Spatial Projector Memory Design

## Goal

Reduce the confirmed PF-SCF RSS overhead without changing the fragment graph,
occupations, SCF policy, convergence thresholds, electronic temperature, or
the mandatory final canonical validation.

## Design

The local control-variate state will retain only the Fock-dependent projector
component. For a fixed local overlap,

```text
P_D(F_k) - P_D(F_(k-1))
  = -2 [C_v(F_k) C_v(F_k)^T - C_v(F_(k-1)) C_v(F_(k-1))^T].
```

The constant `2 S_D^-1` therefore will not be materialized or retained by each
local problem. This removes one square matrix and its setup GEMM per problem
while preserving the assembled density update exactly.

The projector will also stop cloning the full global overlap. The SCF driver
already owns that immutable matrix and will pass a borrow to the electron-count
diagnostic when the approximate density is advanced.

After validating those changes independently, per-problem execution buffers
will be considered for worker ownership. That second step is accepted only if
the existing local solve, deterministic assembly, and state commit ordering can
be preserved without a global-density race or an additional full-size worker
accumulator.

## Validation

- A focused unit test pins the overlap-constant-free local projector state and
  its exact control-variate difference.
- The complete `tb` library suite must pass.
- `release-lto` uses `-O3`, fat LTO, one codegen unit, and panic abort.
- Caffeine6/8/12 are compared against canonical SCF at one and four threads.
- Energy, gradient, and virial relative errors must remain below `1e-3`.
- Paired wall time and peak RSS are reported; no parameter tuning or fallback
  path is permitted.

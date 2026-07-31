# Density and D4 Scaling Design

## Goal

Remove two large-system serial costs without adding another thread control or
changing the g-xTB numerical model:

1. send dense density/X projector products through the existing
   `algebra::blas::gemm_into` backend;
2. evaluate D4S-rev reference weights once per `(atom, partner species)` and
   copy them to atoms of that species.

## Density projector

`Wavefunction::fill_projector_from_scaled_columns` already forms the dense
product

```text
target = scratch[:, 0:norb] * coeff[:, 0:norb]^T
```

but calls `ndarray::linalg::general_mat_mul` directly. Replace only that call
with `algebra::blas::gemm_into`. The existing backend owns the crossover,
worker selection, persistent cohort, output tiling, and the sole `TB_THREADS`
control. Empty-prefix handling remains unchanged.

The result is bitwise compatible with the current backend contract: the
parallel backend partitions output elements, never the contraction dimension.

## D4S-rev reference weights

For a fixed center atom `iat`, every quantity in
`weight_references` depends on the coupled atom `jat` only through
`jzp = element_indices[jat]`, specifically `wf[izp][jzp]`. Repeated atoms of
the same element therefore repeat identical normalization, Gaussian weighting,
charge scaling, and derivative work.

For each center atom:

1. compute charge scaling once per reference;
2. compute CN weights once for every partner species;
3. store those small results in reusable `nid * mref` scratch arrays;
4. make one contiguous partner-atom pass that copies the selected species row
   into `gwvec`, `gwdcn`, and `gwdq`.

Single-reference species are independent of partner species and are computed
once per center atom. No equation, coefficient, damping, selector, or fallback
changes. The checked-in equations and released-binary reference tests remain
the authority.

## Verification

- A wavefunction unit test pins that dense density and X assembly enter the
  algebra GEMM route.
- D4S-rev unit tests pin the reduced evaluation count and exact equality
  between equal-species partner slices, with and without derivatives.
- Existing released-binary D4S-rev fixtures and wavefunction formula tests
  protect numerical behavior.
- Release end-to-end benchmarks compare the same dirty-tree baseline and
  optimized binaries on caffeine6 and caffeine12 at `TB_THREADS=1` and `11`,
  reporting median wall time and peak RSS.

# g-xTB KFOCK Mixed-Precision Experiment Design

Date: 2026-07-18

## Objective

Test whether the released finite g-xTB KFOCK AO products can use materially
less WASM work through packed `f32` SIMD multiplication with chunked `f64`
accumulation while remaining within a `1e-3` relative parity envelope against
the current full-`f64` implementation.

This is an opt-in experiment. The default g-xTB path remains full `f64` until
accuracy, convergence, and performance evidence support a separate decision to
change the default.

## Scope and invariants

The experiment changes only the numerical backend used by the five dense AO
products in the released finite KFOCK cache construction. It does not alter:

- any paper, SI, or released-binary equation;
- KFOCK coefficients, signs, damping, selectors, block topology, or ownership;
- persistent density, overlap, Fock, coefficient, occupation, charge, or energy
  storage, which remains `f64`;
- the eigensolver, mixer, convergence checks, gradients, or reported values;
- exact-zero AO block discovery or scattering.

There is no automatic fallback. When mixed precision is explicitly selected,
the mixed kernel either completes or returns an error. It never silently runs
the full-`f64` product instead.

## Precision selection

Introduce a private KFOCK product-precision policy with two modes:

- `FullF64`, the unchanged default;
- `MixedF32Chunked`, enabled for whole-process experiments by
  `TB_GXTB_KFOCK_MIXED_PRECISION=1`.

The KFOCK runtime captures the selected policy during construction. Invalid
environment values return an input error. Tests use an explicit constructor or
test helper rather than mutating process environment inside parallel unit tests.
The first experiment supports only the released finite, non-periodic KFOCK
topology described below. Explicit mixed selection for a periodic calculation
returns an unsupported-mode error instead of silently taking the existing
full-`f64` periodic route.

## Mixed product kernel

Add an algebra-layer kernel specialized for `C = A * B` with `f64` inputs and
output:

1. Validate matrix dimensions and logical layout.
2. Convert the logical input blocks into reusable contiguous `f32` scratch
   buffers. Conversion is `O(n^2)` around an `O(n^3)` product.
3. Traverse output columns in four-lane `Simd<f32, 4>` vectors. On
   `wasm32` with `+simd128`, each multiply/add operates on four values.
4. Accumulate at most 32 depth terms in each `f32` lane.
5. Widen each 32-term partial sum to `f64` and accumulate the partials in
   `f64` before writing the final `Array2<f64>`.
6. Handle one-to-three tail columns with the same 32-term chunk boundary so
   vector and tail results follow the same numerical policy.

Input quantization and short `f32` partial sums provide the throughput gain.
Periodic widening bounds accumulation error more tightly than a full-length
`f32` dot product. The chunk size is a named experimental constant and is not
tuned from residuals.

The kernel uses reusable scratch storage so repeated KFOCK products do not add
per-call allocation churn. It does not use `matrixmultiply::sgemm`, because the
current `wasm32` dependency selects its scalar fallback and would not prove a
SIMD work reduction.

## KFOCK integration

Extend the exact AO block product helper with an explicit precision argument.
The existing `FullF64` branch remains byte-for-byte equivalent to the current
`ndarray::dot` route. The mixed branch calls the new algebra kernel separately
for every exact connected block, then scatters results through the existing
logic.

All five products in
`production_cache_and_scalar_response_with_nspin_and_exact_blocks` use the
same selected precision:

- `P * S`;
- `S * P`;
- `(S * P) * S`;
- `S * product_source`;
- `source_accumulator * S`.

Intermediate KFOCK matrices are widened back to `f64` after every product.
Hadamard operations, onsite fields, DAXPY operations, worker updates, scalar
response, energy contraction, and cache handoff remain `f64`.

## Validation

### Algebra kernel tests

Compare mixed output against the full-`f64` product for deterministic matrices
covering:

- dimensions around vector and chunk boundaries: 1, 3, 4, 5, 31, 32, 33;
- the production-scale 396-by-396 shape;
- non-contiguous logical views and disconnected exact-zero blocks;
- cancellation, mixed signs, and wide but finite magnitudes;
- dimension errors and non-finite output detection.

Require finite output, exact preservation of structurally skipped zero blocks,
and relative Frobenius error at or below `1e-3`.

### g-xTB component tests

Run full-`f64` and mixed KFOCK instances from identical captured inputs. Compare:

- each of the five AO products;
- final KFOCK AO cache;
- scalar response and exchange energy;
- energy-to-Fock cache handoff;
- restricted, open-shell, and disconnected-block cases;
- existing directional-derivative and finite-difference relationships with
  mixed-specific tolerances.

The full-`f64` strict reference tests remain unchanged. Mixed-specific checks
use relative Frobenius error no greater than `1e-3`, with a small absolute floor
only to define behavior for a zero reference norm.

### End-to-end cases

Compare default and mixed runs for:

- the six released molecular charge-parity cases;
- charged and open-shell cases;
- finite heavy-element cases already present in the g-xTB suite;
- `bench_data/caffeine6_dense.xyz` as the 144-atom, 396-AO benchmark.

One periodic rejection test pins the no-fallback contract. Periodic mixed
precision is outside this first experiment.

Require:

- finite outputs and successful convergence whenever the baseline converges;
- relative total-energy, SCF-energy, and charge-vector errors at or below
  `1e-3`;
- no unexpected loss of exact disconnected blocks;
- iteration drift reported explicitly rather than hidden by a tolerance.

Gradients and stress are measured and reported separately. Passing energy and
charge gates does not authorize mixed precision for derivative production use.

## Performance and work evidence

Build the same stripped `-O3`, fat-LTO, one-codegen-unit WASI artifact with
`+simd128`. Compare full `f64` and mixed modes from that single binary.

Collect:

- at least seven warm end-to-end runs after two warmups;
- KFOCK product and total sub-buckets;
- peak RSS;
- convergence iterations and output deltas;
- WASM code inspection or guest profiling that demonstrates packed `f32` SIMD
  instructions in the selected kernel;
- counters showing that the five full-`f64` GEMM calls are absent in mixed mode
  and replaced by mixed calls plus only `O(n^2)` conversions.

The experiment is successful only if it both passes the `1e-3` relative parity
gate and produces a statistically clear runtime reduction. Merely reducing
storage or changing types without executing packed `f32` arithmetic is a failed
experiment.

## Decision after the experiment

Do not make mixed precision the default as part of this work. Report accuracy,
convergence, derivative behavior, runtime, RSS, and instruction evidence. A
separate decision can then choose among leaving it experimental, adding
full-precision SCF polishing, narrowing its supported calculation types, or
making it the WASM default.

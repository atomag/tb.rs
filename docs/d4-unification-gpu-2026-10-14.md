# Unified D4/revD4 and independent GPU pass

Date: 2026-10-14. Base HEAD: `8447ea628e8224bea75a1e1aed503b1cb0572a2f`.
Changes remain uncommitted. Existing unrelated working-tree edits were preserved.

## Delivered scope

`dftd4` is now the shared numerical owner for standard D4, D4S, and revD4.
`Model::{D4,D4S,D4SRev}` provides concrete model selection through the existing
`DispersionModel` contract. The revD4 implementation and H–Lr reference tables
live in `crates/dftd4/src/model/{rev,rev_data}.rs`. The `revd4` package retains
type-identical compatibility reexports. TB depends directly on `dftd4`.

Canonical reference interpolation/C6, pair/ATM response, and the specialized
factorized revD4 SCF shaders live in `crates/dftd4/src/shaders`. TB's runtime
registry and its SPIR-V build consume those sources. The old duplicate shader
files and separate revD4 model/data files are absent. The repository ownership
tests enforce those boundaries.

The independent `dftd4::webgpu::GpuD4` pass is implemented for finite molecules
and all three model variants. It evaluates CN, live/neutral C6, pair and ATM
energies, atom energies, fixed-charge Cartesian gradients, raw strain tensors,
and charge/CN potentials on the GPU. It requires explicit supplied charges.
The existing CPU standard-D4 energy convenience API is unchanged.

## API and ownership

`GpuD4Context::request` requests a hardware GPU. `from_device` shares an existing
device and queue. The context retains six compute pipelines and their layouts;
individual `GpuD4` objects retain independent input, factor, output, and staging
buffers. No `tb` or SCF dependency is introduced into the independent pass.

`GpuD4::from_device_inputs` directly binds caller-owned N*16-byte coordinate and
N*4-byte charge buffers. The replay test deliberately omits COPY_SRC usage, so
successful execution demonstrates direct binding. Producer updates, encoding,
and downstream consumption follow the caller's queue order. The pass validates
shapes/usage on the host and numerical input on the device. Nonzero terminal
status rejects the result; it does not trigger a CPU fallback.

`encode` records six dispatches in one compute pass, without D4-managed buffer
or pipeline creation, input copies, submission, host waits, or readback. Existing
outputs remain device-resident. `evaluate` combines computation and terminal
readback into one native submission. The host `update_inputs` convenience route
still packs and uploads inputs. Driver command encoding and synchronization
have finite costs; the implementation makes no zero-total-overhead claim.

Gradient units are Hartree/Bohr. The strain tensor is an unnormalized derivative
in Hartree. Supplied charges remain fixed in both derivatives. A charge-model
caller applies its own response chain using the returned dE/dq. Neutral ATM
charges preserve the self-consistent TB convention; the explicit Provided
policy includes ATM charge derivatives. Damping, widths, radii, and charge
policy are independent options with unchanged existing defaults.

## Specialized SCF path

The existing revD4 fixed-geometry factorization is preserved:

\[
N_i(q_i)=a_i+b_i\tanh(c_iq_i+d_i),\qquad
E_{2}=\tfrac12 N^{\mathsf T}KN,\qquad
\frac{\partial E_2}{\partial q_i}=N_i'(q_i)(KN)_i.
\]

Its geometry-only reference contraction stays outside repeated SCF iterations.
Standard D4's reference-dependent exponential charge scaling retains the full
reference-weight/C6 path. The model variants keep their distinct equations.
The independent pass recomputes geometry-dependent quantities and is useful
without a TB ground-state calculation.

## Paired-f32 precision

Native F32 response accumulation and compensated high/low accumulation are
explicit modes. C6 contractions use protected accumulation in both modes.
The default compensated response path uses magnitude-ordered FastTwoSum
residuals with a separate low sum (Neumaier accumulation). A runtime-zero
integer bitcast/XOR boundary prevents the tested compiler path from removing
the residual arithmetic. The mask words remain internal immutable zero values.

The initial unprotected implementation failed the exact hardware cancellation
case 16777216 + 1 - 16777216: both modes returned zero. The final implementation
returns zero in native mode and one in compensated mode. An intermediate full
TwoSum/renormalization implementation passed that isolated check but failed the
full molecular chain. Explicit compute-pass boundaries did not repair it.
The simpler final accumulator passes both checks; the intermediate compiler/
resource failure was localized to the response stage without a proven root cause.

Coordinates, packed references, individual interaction terms, and elementary
functions remain f32. This is compensated accumulation, not complete binary64
emulation. Physical error does not improve in every fixture: for the 65-carbon
D4 benchmark it changes from 2.02e-8 to 3.48e-8 Hartree; for revD4 it improves
from 3.88e-8 to 1.65e-8 Hartree. The exact cancellation test separately proves
that the low component works. No general f64-accuracy claim is made.

## Measured resident performance

Apple M4 Max, Metal, release binary SHA256
`3f0f3bcad552fb24d1f80f26a6373c8b1c4821b55466adbb9beed21cb7ab0a8e`.
Each row uses five samples of eight resident evaluations, alternating precision
order. Nonzero ATM is included. Compilation is excluded. Radii are 12/6 Bohr,
widths 2/1 Bohr, and the exact carbon-grid inputs are in the benchmark source.
Resident time is amortized wall time including encoding, submission, and final
wait for the batch. It is distinct from a GPU timestamp or one-call latency.

| Model | Atoms | F32 resident ms | Compensated ms | Compensated evaluate + readback ms | Owned bytes |
|---|---:|---:|---:|---:|---:|
| D4 | 65 | 0.4402 | 0.5256 | 0.6739 | 204016 |
| revD4 | 65 | 0.4470 | 0.5323 | 0.6756 | 204016 |
| D4 | 256 | 2.1642 | 2.6678 | 2.8337 | 2364608 |
| revD4 | 256 | 2.2171 | 2.7073 | 2.9315 | 2364608 |

Compensation adds approximately 19–23% to these resident measurements. Encoding
is approximately 12–23 microseconds/evaluation. The resident batch has zero
input-copy and readback bytes; host-result materialization is measured separately.
Retained buffer size and result-buffer identity remain unchanged during replay.
The molecular representation stores O(N^2) pair factors rather than O(N^3)
triple records. Dense triple traversal still has cubic worst-case arithmetic.
No CPU speedup or cross-device performance claim is inferred from these data.

## Validation and limits

The unified package gate passed 43 unit tests, 3 GPU integration tests, 5 legacy
revD4 reference tests, and 1 doctest. The optimized benchmark binary separately
passed all three normal GPU tests. Four explicit benchmark cases passed. Six
model/ATM configurations in the small molecular fixture give maximum energy
error 4.67e-10 Hartree, gradient error 3.35e-10 Hartree/Bohr, and raw strain
error 9.98e-10 Hartree against the f64 scalar/finite-difference oracle. The oracle
uses the existing CPU reference/CN model and independently expressed geometry
and damping scalar formulas; it is not an independent parameter dataset.

The existing TB D4 selection passed 47 tests and failed one full periodic g-xTB
admission test. The latter is explicitly rejected by `xtb/gxtb/method.rs` because
physical periodic GPU ACP/exchange response is unvalidated. That guard was not
changed. Direct D4 kernel, cutoff, factorization, charge-response, and periodic
fixed-charge derivative tests passed. All four ownership/dependency tests pass.
The TB precompiled-shader check passes. The first TB test build exceeded the
30-second cap; recovery completed in 6.07 seconds under the unchanged cap. The
standalone release build took 21.90 seconds; no gate limits were increased.

The independent constructor currently rejects periodic systems and accepts
1..=1024 atoms subject to documented numerical/device limits. Existing TB
periodic adapters remain separate and do not establish public periodic g-xTB
admission. Actual GPU execution was validated on M4 Max/Metal; other backends
and browser execution are unverified. The full unrelated SCF suite was not run.

## Evidence

`target/d4-unification-provenance.json` contains 69 source/configuration hashes,
the exact release binary, gate hashes, and benchmark records. All recorded
standalone source files predate the measured executable. Scoped `git diff
--check` passes. Tests are in `crates/dftd4/tests/gpu.rs`, its `support/benchmark.rs`,
and `crates/dftd4/src/webgpu/reduction_test.rs`. The canonical package and public
README files document the API. Records under `target/d4-*` retain failed
precision attempts, successful corrections, raw samples, and the TB guard failure.

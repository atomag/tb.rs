# dftd4

The shared Rust owner of DFT-D4, D4S, and revD4 reference models, charge scaling,
reference tables, and canonical GPU equations. The crate has no dependency on
`tb`. `revd4` is a compatibility import package; new callers use
`dftd4::RevD4Model` and the concrete `dftd4::Model` enum.

The existing standard-D4 CPU energy convenience API is retained. The shared
`DispersionModel` interface exposes reference weights, polarizabilities, C6/C8,
and charge/CN derivatives for all three model variants.

```rust
use dftd4::{
    compute_dispersion_energy, D4Model, D4QMod, Element, Point3, RationalDampingParameters,
    RealspaceCutoff, Structure,
};

let structure = Structure::new(
    vec![Element::Hydrogen, Element::Hydrogen],
    vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
)?;
let model = D4Model::new(&structure, D4QMod::Eeq);
let energy = compute_dispersion_energy(
    &structure,
    &model,
    &RationalDampingParameters::GFN2_XTB,
    &RealspaceCutoff::default(),
);
assert!(energy.total.is_finite());
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Independent GPU pass

Enable `dftd4/webgpu`. `GpuD4` supports molecules, chains, slabs, and bulk cells
with explicit atomic charges. The former 1024-atom gate is removed; pair-buffer,
image-buffer, shader-index and device dispatch capacities bound the size.
The standalone periodic path and the existing `tb` adapter share the canonical
reference and pair/ATM equations. `EeqGpuD4` provides the default CPU-f64
EEQ2019 charge/adjoint route for molecules and 3D bulk Ewald, plus an explicitly
selected molecular GPU-f32 charge/adjoint mode.

```rust,no_run
# #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
# async fn example() -> Result<(), Box<dyn std::error::Error>> {
use dftd4::{Element, Model, Point3, RevD4Model, Structure};
use dftd4::webgpu::{GpuD4, GpuD4Context, Options};

let molecule = Structure::new(
    vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
    vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.43, 0.0, 1.11),
         Point3::new(-1.43, 0.0, 1.11)],
)?;
let model = Model::from(RevD4Model::new(&molecule));
let context = GpuD4Context::request().await?;
let mut pass = GpuD4::new(context, &molecule, &model, Options::gxtb(),
                         &[-0.6, 0.3, 0.3])?;
let result = pass.evaluate()?;
assert!(result.energy.is_finite());
# Ok(())
# }
```

`GpuD4Context` retains the device, queue, layouts, and six pipelines. Use
`from_device` to share an existing device/queue. `GpuD4` retains geometry and
response storage. `from_device_inputs` binds caller-owned coordinate and charge
buffers directly. `encode` records six dispatches in one compute pass without
input copies, D4 buffer/pipeline creation, submission, host wait, or readback.
The caller can append downstream device consumers to the same command encoder.
`result_buffer`, `c6_buffer`, and `status_buffer` expose the resident outputs;
a nonzero status requires rejection. Queue ordering and result lifetimes remain
explicit. `evaluate` is a native convenience route with one submission and one
terminal readback. On wasm32, `evaluate_async().await` submits the same pass and
yields during terminal mapping; it rejects device status/nonfinite results and
unmaps when the future is dropped. The browser caller must keep its event loop
running and bound the task lifetime. `update_inputs` is the separate host upload
route. Tako's `tako_dispersion_webgpu` adapter exposes supplied-charge D4/revD4
and explicitly combines CPU-f64 EEQ2019 charge/adjoint response with this GPU
pass. Browser acceptance covers PBE/r2SCAN D4 and G-xTB revD4 on molecular and
bulk fixtures against independent CPU image sums and finite differences.

Reference weights and direct molecular response records share one scratch
allocation because their lifetimes do not overlap. The pass owns 16 persistent
GPU buffers, or 14 when inputs are caller-owned; `allocated_buffer_count` and
`allocated_bytes` expose those quantities. Workgroup reduction scratch is 10 KiB.
The live `c6_buffer` plane is always present. A neutral plane is stored only for
active neutral-charge ATM (including single-atom periodic cells); use `c6_plane_count` before
indexing a second plane. Standard D4 weights use one coupling slot per atom.
Host updates pack directly into wgpu staging and avoid temporary packing vectors;
native wgpu staging allocations still occur. The direct device-input path avoids
those uploads. Measurements and precision limits are recorded in
`docs/d4-dedup-2026-10-14.md` at the repository root.

For `GpuD4`, coordinates are in Bohr; energies are Hartree per input cell.
Gradients are Hartree/Bohr and hold the supplied charges fixed. The raw strain tensor is in Hartree with no
volume normalization. `charge_potential` returns dE/dq so an EEQ or electronic
caller can supply its own charge-response chain. No EEQ solve or CPU fallback
is inserted. `AtmCharges::Neutral` preserves the self-consistent TB convention;
`Provided` includes charge-dependent ATM coefficients and derivatives.

The default `Precision::Compensated` uses protected f32 high/low accumulation
for C6 contractions and response reductions. `F32` selects native response
accumulation. The protected arithmetic is checked against an exact cancellation
case on hardware. Coordinates, reference packing, individual pair terms, and
transcendental functions remain f32; this is not full binary64 emulation.
Damping, cutoff radii, switch widths, ATM charge policy, and precision are
explicit options. Changing the reference model never replaces these options.

## Automatic charges and periodic replay

On native targets, `EeqGpuD4::d4(context, &structure, options)` selects standard
D4/EEQ reference data, computes atomic charges from `structure.total_charge`,
and returns complete derivatives through `evaluate()`. The retained CPU-f64 LU
factorization serves both the charge solve and an adjoint charge-response solve.
The GPU computes dispersion. EEQ self-energy is excluded from the correction.
For a finite molecule, `EeqGpuD4::d4_gpu(...)` or `new_gpu(...)` explicitly
selects the GPU-f32 projected-CG EEQ charge model. The GPU path uses a fused
single-workgroup solver for small systems and a multi-workgroup matvec with
GPU-controlled zero-work indirect dispatch after convergence for larger systems.
A convergence certificate is checked before accepting the charge and response.
A D4 terminal `dE/dq` buffer feeds the EEQ adjoint directly on the GPU. D4,
adjoint and Cartesian/strain contractions share one encoded submission with
terminal readback only. Preparation and geometry updates still read back the
charges for the public host API; this is an explicit remaining cost. For GPU
mode the timing field `gpu_and_readback_seconds` includes the entire GPU chain;
`charge_response_seconds` is zero because that stage is fused.

For independent molecular D4 with an active ATM correction and at least 256
atoms, a GPU-resident neighbor bitset accelerates the three-body common-neighbor
intersection. It is rebuilt entirely on the device for each geometry evaluation
and uses a disjoint tail of the existing reference/response scratch allocation;
there is no extra buffer allocation or neighbor-list upload. Periodic geometries
and small molecules retain the original dense reference traversal.

`EeqGpuD4::new_gpu_low_memory` explicitly chooses molecular standard-D4
feature-compressed C6 coefficients for at least 256 atoms, retaining O(N*M)
atomic reference weights and contracting C6 on demand instead of allocating
N-by-N C6 planes (M is the maximum reference count). `new_gpu` automatically
uses this policy for standard D4 at 2048 or more atoms, whereas
`new_gpu_dense` explicitly retains dense C6 for benchmarks or higher-throughput
workloads. Smaller default GPU calculations retain dense coefficients. This
compression preserves D4's reference formula, adds pair-local arithmetic and
may slow the warm evaluation; the public standalone `GpuD4::c6_buffer` ABI is
unchanged. Unsupported explicit low-memory models or small systems return an
error. Geometry replacement preserves the selected policy.

The internal D4/EEQ chain now uses one host-visible final staging map/wait for
both final outputs and a single GPU submission, with no intermediate host
charge-potential round trip. Its initial EEQ charge staging is reduced to the
charge vector plus convergence certificate. Standalone GPU EEQ retains the
full response staging contract. Accuracy of the optional f32 GPU path is
size-dependent: on the tested 2048-atom reference, both dense and compact GPU
C6 paths exceed the existing 2e-5 Hartree total-energy error gate against
CPU-f64 EEQ, although they agree with each other within 3.3e-9 Hartree.
The gate is unchanged; scientifically strict callers should choose CPU-f64.

For bulk periodic EEQ, the default CPU-f64 path retains one Ewald descriptor
between charge matrix assembly and the charge-response contraction. Reciprocal
phase factors are reused. Real-space pair gradient and virial tensors are
lazily cached for repeated responses with the same geometry for up to 256 atoms;
larger systems compute these tensors on demand. A geometry update replaces the
Ewald state and invalidates its cache. These optimizations preserve the existing
3D Ewald electrostatics and reference precision policy.
`EeqGpuD4::new` also accepts explicit D4S/revD4 reference models; revD4 + EEQ2019
is a distinct charge-model choice from native g-xTB electronic charges.

`GpuD4::update_inputs` and `EeqGpuD4::update_geometry` reuse GPU allocations for
new coordinates in the same cell. Changing the cell requires a new low-level
pass or `EeqGpuD4::replace_geometry`; replacement is transactional and reuses the
context pipelines. Host periodic coordinates are canonicalized. Caller-owned
GPU coordinates must already have active fractional coordinates wrapped into
one cell and then share a common centering origin. Device-input construction
reads the topology and lattice, with no hidden coordinate upload.

Chain/slab dispersion accepts external charges. Automatic EEQ for these lower-
dimensional electrostatic boundaries returns an explicit error; a 3D Ewald
charge model is never substituted. Existing f32 coordinate/charge-domain limits
still apply, and compensated accumulation does not emulate all f64 operations.
See `docs/d4-gpu-neighbor-compact-memory-2026-10-14.md` for the neighbor
bitset, C6 feature compression, memory-movement benchmarks and accuracy gates.
See `docs/d4-eeq-cg-ewald-optimization-2026-10-14.md` for GPU crossing-point
measurements and this stage's changes. See
`docs/d4-independent-periodic-eeq-2026-10-14.md` for prior acceptance, stage timing,
process RSS, logical matrix/buffer accounting, and the remaining limits.

## License

LGPL-3.0-or-later. See `COPYING` and `COPYING.LESSER`.

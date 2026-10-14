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

Enable `dftd4/webgpu`. The standalone API currently supports finite molecules
with 1..=1024 atoms and explicit atomic charges. Periodic image handling remains
in the existing `tb` adapter, which consumes the same canonical reference,
pair/ATM, and factorized revD4 SCF shaders.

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
terminal readback. `update_inputs` is the separate host upload route.

Reference weights and direct molecular response records share one scratch
allocation because their lifetimes do not overlap. The pass owns 16 persistent
GPU buffers, or 14 when inputs are caller-owned; `allocated_buffer_count` and
`allocated_bytes` expose those quantities. Workgroup reduction scratch is 10 KiB.
The live `c6_buffer` plane is always present. A neutral plane is stored only for
active neutral-charge ATM with at least three atoms; use `c6_plane_count` before
indexing a second plane. Standard D4 weights use one coupling slot per atom.
Host updates pack directly into wgpu staging and avoid temporary packing vectors;
native wgpu staging allocations still occur. The direct device-input path avoids
those uploads. Measurements and precision limits are recorded in
`docs/d4-dedup-2026-10-14.md` at the repository root.

Coordinates are in Bohr; energies are Hartree. Gradients are Hartree/Bohr and
hold the supplied charges fixed. The raw strain tensor is in Hartree with no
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

## License

LGPL-3.0-or-later. See `COPYING` and `COPYING.LESSER`.

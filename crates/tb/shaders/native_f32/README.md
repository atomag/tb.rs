# Native-f32 shaders

The files under `slang/` are the canonical shader sources. Generated WGSL under
`generated/wgsl/` is checked in so ordinary native and WebAssembly Cargo builds
remain offline and do not require the Slang compiler.

The kernel inventory, canonical source module, generated file, and workgroup size
are defined once in `manifest.txt`. The `tb` build script converts that manifest
into the Rust runtime registry.

Use the pinned Slang 2026.13 toolchain:

```text
cargo xtask shaders generate
cargo xtask shaders check
cargo xtask shaders validate
```

`generate` compiles one WGSL module per compute entry point and validates every
module with Naga. `check` recompiles into a temporary directory and rejects stale
checked-in output. `validate` checks the committed WGSL without invoking Slang.
Set `SLANGC=/path/to/slangc` when the compiler is outside `PATH`.

Resource bindings use explicit `[[vk::binding(binding, 0)]]` annotations in Slang.
The annotations provide stable unified binding identifiers for WGSL and Vulkan.
The manifest is the mapping boundary for future Direct3D and Metal runtimes.
Related electronic channels remain packed in
four-vector structures to keep each WebGPU entry point within the portable limit
of eight storage buffers per shader stage.

The first dedicated g-xTB theory module currently covers the onsite shell spin
energy/potential and atom-resolved fourth-order charge confinement. Every listed
entry has a native-f32 CPU oracle and is executed through WebGPU in the Metal
correctness gate.
The second dedicated g-xTB theory slice covers released-finite TB1–TB4 shell
energies and variational potentials, the error-function coordination number,
the charge-dependent two-exponential repulsion, and all five finite-system AES
pair ranks. The portable error-function approximation is shared exactly by the
Rust and Slang paths.

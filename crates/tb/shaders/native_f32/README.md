# Native-f32 shaders

Native WebGPU builds use Slang 2026.13 by default. This includes workspace builds with `--features tb/webgpu`.
Set `SLANGC=/path/to/slangc` if the compiler is outside `PATH`.
CPU-only builds of `tb` do not require Slang.

The shared build helper in `crates/tb-shaders/native.rs` compiles each Slang module once.
It emits SPIR-V directly with the `spirv_1_4` profile and `-fvk-use-entrypoint-name`.
SPIR-V 1.4 permits Slang's scalar `OpSelect` conditions for vector results.
This profile applies to the compiler output. For Vulkan, wgpu uses Naga to emit SPIR-V for the device's Vulkan version.
With `-O2 -fp-mode precise`, Slang reuses the orbital count across the two density loops.
This avoids a temporary pointer that Naga cannot store in a local variable.
Before Naga reads SPIR-V, `loop_exits.rs` removes Slang's default-only switches that intercept loop exits.
It preserves branch destinations and phi predecessors. The build rejects any remaining intercepted loop exit.
Naga validates the module before the build registers its compute entries.
On Metal, the TB and dispersion loaders parse each SPIR-V module once with Naga.
The shared helper in `crates/tb-shaders/metal.rs` keeps loop updates in scope with their input values.
This prevents the Metal writer from expanding shared expressions at each use.
wgpu validates the resulting Naga IR and generates Metal Shading Language for the selected pipeline.
The native Slang path does not use WGSL.

WebAssembly builds use checked-in WGSL. Set `TB_SHADER_TARGET=wgsl` for the same portable path on native targets.
A missing or incompatible compiler stops a native build. The build does not switch targets automatically.

| Manifest | Slang source | Portable WGSL output | WGSL file contents |
| --- | --- | --- | --- |
| `manifest.txt` | `slang/` | `generated/wgsl/` | One entry point |
| `gxtb.txt` | `slang/gxtb/` | `wgsl/` | One module with all its entry points |

The `wgsl/` directory also contains hand-written SCF and matrix kernels for both targets.
Four g-xTB modules still include the algebra crate's rounded FloatFloat functions.
The `tb-shaders` build script expands these includes and registers the compute entries.

The direct catalog contains 248 entries. The `precompiled-shaders` feature packages 252 entries as SPIR-V without shader source text.
Naga emits each separate pack entry from validated multi-entry modules and converts the remaining WGSL.
The `external-shader-pack` feature loads `tb-shaders.spvpack` from `ATOMLI_TB_SHADER_DIR` or `TB_SHADER_PACK_DIR`.
Set `TB_SHADER_PACK_EXPORT_DIR` during a precompiled build to export the pack.
The reader checks the `TBSPVPK1` count, ordered compute names and workgroup sizes before it returns any entry.
The TB and dispersion `DSPVPK01` readers also check every module for captured loop exits before use.
They reject loops whose only exit is Naga's safety counter.
The TB reader rejects previous 253-entry packs because the terminal solver no longer uses a separate frame metric kernel.
Binding 4 of `gxtb_resident_mulliken_indexed_main` contains indexed AO lists for shells and atoms.
The entry name distinguishes this layout from older packs that stored one owner pair per AO.

## Portable WGSL maintenance

Edit the Slang sources. Commit the generated WGSL with each source change.
Use Slang 2026.13 for generation and comparison.

```text
cargo xtask shaders generate
cargo xtask shaders check
cargo xtask shaders validate
```

`generate` compiles the TB and dispersion manifests and validates each module with Naga.
`check` reports stale output. `validate` checks the generated WGSL without running Slang.

Use `[[vk::binding(binding, 0)]]` to preserve the host buffer layout.
Use `uint3 grid : NUM_WORKGROUPS` for two-dimensional dispatch.
The generator maps this input to the WGSL `num_workgroups` builtin.
The native helper maps the location-zero input to SPIR-V `BuiltIn NumWorkgroups`.
Naga maps this builtin to Metal `threadgroups_per_grid`.
The resident g-xTB runtime requests the device limits.
Some Fock kernels require more than eight storage buffers.

## Kernel coverage

The first dedicated g-xTB theory module currently covers the onsite shell spin
energy/potential and atom-resolved fourth-order charge confinement. Every listed
entry has a native-f32 CPU oracle and is executed through WebGPU in the Metal
correctness gate.
The second dedicated g-xTB theory slice covers released-finite TB1–TB4 shell
energies and variational potentials, the error-function coordination number,
the charge-dependent two-exponential repulsion, and all five finite-system AES
pair ranks. The portable error-function approximation is shared exactly by the
Rust and Slang paths.

The g-xTB Slang kernels evaluate the maintained offsite EHT/H0
shell-pair scalar, the complete cumulative s/p/d/f diatomic-frame scaled
overlap block, and the final AO-block multiplication by local shell factors.
The EHT scalar includes the binary-recovered square-root, linear, and quadratic
shell-polynomial slots with explicit radial/internal-CN sensitivities. The
overlap kernel follows SI Sec. 1.3, preserves the separately named released
d-column accumulation boundary, and leaves f channels unscaled.

The ACP path evaluates SI Eq. 80 signed CN-scaled projector levels
and their CN derivatives, then forms the maintained finite released operator
`H_ACP = S_ACP diag(c_ACP) S_ACP^T`. A resident finite route now prepares the
q-vSZP AO roots, combines them with normalized one-primitive s/p/d/f ACP
projectors, constructs the AO-by-auxiliary overlap, and contracts the signed
levels with no intermediate host readback.

Direct q-vSZP preparation now evaluates the source/binary effective-charge
formula, contracted self-overlap square root, normalization derivative, and
normalized primitive coefficient response for normal and H0-adapted shells.
A fused Gaussian shell-pair kernel evaluates overlap, dipole, and quadrupole
blocks in one primitive traversal through s/p/d/f shells, followed by the
source-exact spherical transform and traceless quadrupole projection. A separate
overlap-only shell-pair kernel omits dipole/quadrupole recurrence work for H0.
The resident offsite H0 route chains q-vSZP roots, cumulative overlap packing,
diatomic scaling, EHT shell factors, and AO multiplication with no intermediate
host readback. Host code still owns element-table selection, lattice-image
enumeration, and global AO placement.

The static H1 path follows the released binary. A deterministic CSR adjacency kernel evaluates the recovered
`0.5 * scale * (1 + erf(-1.5 * (R - R0)))` atom field without floating-point
atomics. Two AO kernels then reproduce the local-origin directed dipole lowering
`-0.5 * (F_col . D_col + F_row . D_row)` and the final symmetric half-sum.
Element-table lookup and image-list construction remain host-prepared boundaries.

The final kernel combines the one-electron terms in the production order `(H_EHT + H_H1_anisotropy) + H_ACP`.

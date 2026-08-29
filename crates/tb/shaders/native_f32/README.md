# Native-f32 shaders

The established kernels retain canonical sources under `slang/`, with checked-in
WGSL under `generated/wgsl/`. New kernels may be authored directly as canonical
WGSL under `wgsl/`. Ordinary native and WebAssembly Cargo builds remain offline
and do not require the Slang compiler.

The Slang-generated inventory, canonical source module, generated file, and
workgroup size are defined in `manifest.txt`; the `tb` build script converts that
manifest into Rust entries. Canonical direct-WGSL entries are registered beside
that generated inventory in `src/scf/f32_native/mod.rs`.

Use the pinned Slang 2026.13 toolchain:

```text
cargo xtask shaders generate
cargo xtask shaders check
cargo xtask shaders validate
```

`generate` compiles each manifest-listed Slang entry and validates it with Naga.
`check` rejects stale generated output. `validate` checks the committed generated
WGSL without invoking Slang. Direct WGSL is parsed and validated by the Rust
kernel-registry test and by WebGPU pipeline creation. Set `SLANGC=/path/to/slangc`
when the compiler is outside `PATH`.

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

Canonical direct-WGSL g-xTB slices now evaluate the maintained offsite EHT/H0
shell-pair scalar, the complete cumulative s/p/d/f diatomic-frame scaled
overlap block, and the final AO-block multiplication by local shell factors.
The EHT scalar includes the binary-recovered square-root, linear, and quadratic
shell-polynomial slots with explicit radial/internal-CN sensitivities. The
overlap kernel follows SI Sec. 1.3, preserves the separately named released
d-column accumulation boundary, and leaves f channels unscaled.

The direct-WGSL ACP path evaluates SI Eq. 80 signed CN-scaled projector levels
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

The static H1 direct-WGSL path is separately named released-binary behavior,
not paper theory. A deterministic CSR adjacency kernel evaluates the recovered
`0.5 * scale * (1 + erf(-1.5 * (R - R0)))` atom field without floating-point
atomics. Two AO kernels then reproduce the local-origin directed dipole lowering
`-0.5 * (F_col . D_col + F_row . D_row)` and the final symmetric half-sum.
Element-table lookup and image-list construction remain host-prepared boundaries.

A final direct-WGSL recomposition kernel closes the prepared one-electron owner
with the production addition order `(H_EHT + H_H1_anisotropy) + H_ACP`.

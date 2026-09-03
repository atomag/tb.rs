// Canonical source: crates/tb/shaders/native_f32/wgsl/gxtb_scf_shell_combine_main.wgsl
// wgsl/gxtb_scf_shell_combine_main.wgsl
struct PackParams {
    shell_count: u32,
    atom_count: u32,
    third_active: u32,
    spin_active: u32,
};

@group(0) @binding(0) var<uniform> params: PackParams;
@group(0) @binding(1) var<storage, read> shell_to_atom: array<u32>;
@group(0) @binding(2) var<storage, read> cpu_shell: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> method_shell: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> aes_scalar: array<f32>;
@group(0) @binding(5) var<storage, read_write> packed_shell: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_scf_shell_combine_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let shell = gid.x;
    if (shell >= params.shell_count) {
        return;
    }
    let atom = shell_to_atom[shell];
    let residual = cpu_shell[shell];
    let method = method_shell[shell];
    packed_shell[shell] = vec4<f32>(
        residual.x + method.x + aes_scalar[atom],
        residual.y + method.y,
        0.0,
        0.0,
    );
}

// Canonical source: crates/tb/shaders/native_f32/wgsl/gxtb_scf_method_shell_pack_main.wgsl
// wgsl/gxtb_scf_method_shell_pack_main.wgsl
struct PackParams {
    shell_count: u32,
    atom_count: u32,
    third_active: u32,
    spin_active: u32,
};

@group(0) @binding(0) var<uniform> params: PackParams;
@group(0) @binding(1) var<storage, read> shell_to_atom: array<u32>;
@group(0) @binding(2) var<storage, read> tb1_shell: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> tb1_atom: array<f32>;
@group(0) @binding(4) var<storage, read> tb2: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> tb3: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> tb4: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read> spin: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> method_shell: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_scf_method_shell_pack_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let shell = gid.x;
    if (shell >= params.shell_count) {
        return;
    }
    let atom = shell_to_atom[shell];
    var charge = tb1_shell[shell].y + tb1_atom[atom] + tb2[shell].y + tb4[shell].y;
    if (params.third_active != 0u) {
        charge += tb3[shell].y;
    }
    var magnet = 0.0;
    if (params.spin_active != 0u) {
        magnet = spin[shell].y;
    }
    method_shell[shell] = vec4<f32>(charge, magnet, 0.0, 0.0);
}

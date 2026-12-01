// Three one-center AO vectors from the prepared live Lambda matrix.
struct KfockParams {
    n: u32,
    shell_count: u32,
    atom_count: u32,
    nspin: u32,
    spin_scale: f32,
    r0: f32,
    r1: f32,
    r2: f32,
};
@group(0) @binding(0) var<uniform> params: KfockParams;
@group(0) @binding(1) var<storage, read> onsite_lambda: array<f32>;
@group(0) @binding(2) var<storage, read> source_vectors: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> onsite_vectors: array<vec4<f32>>;
struct ShellMeta {
    owner_local: vec2<u32>, ao_range: vec2<u32>, angular_pad: vec2<u32>, reserved: vec2<u32>,
};
@group(0) @binding(4) var<storage, read> shells: array<ShellMeta>;
@group(0) @binding(5) var<storage, read> shell_scales: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> source_shells: array<u32>;
@group(0) @binding(7) var<storage, read> density: array<f32>;
@group(0) @binding(8) var<storage, read> ps: array<f32>;
@group(0) @binding(9) var<storage, read> ps_transpose_s: array<f32>;

// All target AOs in a shell have the same one-center coefficient.
@compute @workgroup_size(64)
fn gxtb_kfock_onsite_shell_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let shell = gid.x;
    if shell >= params.shell_count { return; }
    var value = vec3<f32>(0.0);
    for (var k = source_shells[shell]; k < source_shells[shell + 1u]; k++) {
        let source = source_shells[k];
        let lambda = shell_scales[shell * params.shell_count + source].y;
        if lambda == 0.0 { continue; }
        let range = shells[source].ao_range;
        for (var ao = range.x; ao < range.x + range.y; ao++) {
            let ii = ao * (params.n + 1u);
            // The diagonal of (PS)^T S contains the overlap-weighted column sums.
            let terms = vec3<f32>(density[ii], ps[ii], ps_transpose_s[ii]);
            value = fma(vec3<f32>(lambda), terms, value);
        }
    }
    let range = shells[shell].ao_range;
    for (var ao = range.x; ao < range.x + range.y; ao++) {
        onsite_vectors[ao] = vec4<f32>(value, 0.0);
    }
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_kfock_onsite_vectors_direct_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let target_ao = gid.x;
    if (target_ao >= params.n) {
        return;
    }
    var value = vec3<f32>(0.0);
    for (var source = 0u; source < params.n; source = source + 1u) {
        value = fma(
            vec3<f32>(onsite_lambda[target_ao * params.n + source]),
            source_vectors[source].xyz,
            value,
        );
    }
    onsite_vectors[target_ao] = vec4<f32>(value, 0.0);
}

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

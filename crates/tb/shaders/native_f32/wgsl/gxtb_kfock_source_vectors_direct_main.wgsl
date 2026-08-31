// Per-AO source vectors from P, S, and P*S for finite g-xTB KFOCK.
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
@group(0) @binding(1) var<storage, read> density: array<f32>;
@group(0) @binding(2) var<storage, read> overlap: array<f32>;
@group(0) @binding(3) var<storage, read> density_overlap: array<f32>;
@group(0) @binding(4) var<storage, read_write> source_vectors: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_kfock_source_vectors_direct_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= params.n) {
        return;
    }
    var product_row_sum = 0.0;
    for (var row = 0u; row < params.n; row = row + 1u) {
        let index = row * params.n + col;
        product_row_sum = fma(density_overlap[index], overlap[index], product_row_sum);
    }
    source_vectors[col] = vec4<f32>(
        density[col * params.n + col],
        density_overlap[col * params.n + col],
        product_row_sum,
        0.0,
    );
}

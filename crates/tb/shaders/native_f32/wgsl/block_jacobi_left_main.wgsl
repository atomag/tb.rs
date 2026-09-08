// Canonical source: crates/tb/shaders/native_f32/wgsl/block_jacobi_left_main.wgsl
// Ordered after A*U: each workgroup owns 32 pivot rows and 16 columns of U^T*A.
struct Params {
    n: u32, blocks: u32, pairs: u32, round: u32,
    tolerance: f32, local_sweeps: u32, max_sweeps: u32, reserved: u32,
};
struct State { flags: vec4<u32>, norms: vec4<f32> };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> matrix: array<f32>;
@group(0) @binding(2) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> rotations: array<f32>;
@group(0) @binding(4) var<storage, read> state: State;
var<workgroup> a: array<f32, 512>;
var<workgroup> u: array<f32, 1024>;
fn row_index(pair: vec2<u32>, k: u32) -> u32 {
    return select(pair.y * 16u + k - 16u, pair.x * 16u + k, k < 16u);
}
@compute @workgroup_size(128, 1, 1)
fn block_jacobi_left_main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    if state.flags.y == 0u { return; }
    let pair = pairs[params.round * params.pairs + group.x];
    let lane = local.x;
    for (var i = lane; i < 512u; i += 128u) {
        let row = row_index(pair, i / 16u);
        let col = group.y * 16u + i % 16u;
        var value = 0.0;
        if row < params.n && col < params.n { value = matrix[row * params.n + col]; }
        a[i] = value;
    }
    for (var i = lane; i < 1024u; i += 128u) { u[i] = rotations[group.x * 1024u + i]; }
    workgroupBarrier();
    // Reuse each matrix element across four independent output rows.
    let r = lane / 16u;
    let c = lane % 16u;
    let col = group.y * 16u + c;
    var value = vec4<f32>(0.0);
    for (var k = 0u; k < 32u; k += 1u) {
        let index = k * 32u + r;
        let rotation = vec4<f32>(u[index], u[index + 8u], u[index + 16u], u[index + 24u]);
        value = fma(rotation, vec4<f32>(a[k * 16u + c]), value);
    }
    for (var j = 0u; j < 4u; j += 1u) {
        let row = row_index(pair, r + j * 8u);
        if row < params.n && col < params.n { matrix[row * params.n + col] = value[j]; }
    }
}

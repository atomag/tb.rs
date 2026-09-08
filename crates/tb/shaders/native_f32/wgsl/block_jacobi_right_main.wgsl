// Canonical source: crates/tb/shaders/native_f32/wgsl/block_jacobi_right_main.wgsl
// Each workgroup owns one 32x32 pivot-pair tile. It forms A*U_col in
// workgroup memory, then U_row^T*(A*U_col), and applies V*U_col in parallel.
// This preserves the two f32 dot-product boundaries while removing the global
// intermediate matrix write/read and the separate left-transform dispatch.
struct Params {
    n: u32, blocks: u32, pairs: u32, round: u32,
    tolerance: f32, local_sweeps: u32, max_sweeps: u32, reserved: u32,
};
struct State { flags: vec4<u32>, norms: vec4<f32> };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> matrix: array<f32>;
@group(0) @binding(2) var<storage, read_write> vectors: array<f32>;
@group(0) @binding(3) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> rotations: array<f32>;
@group(0) @binding(5) var<storage, read> state: State;
var<workgroup> a: array<f32, 1024>;
var<workgroup> v: array<f32, 1024>;
var<workgroup> u_row: array<f32, 1024>;
var<workgroup> u_col: array<f32, 1024>;

fn global_index(pair: vec2<u32>, k: u32) -> u32 {
    return select(pair.y * 16u + k - 16u, pair.x * 16u + k, k < 16u);
}

@compute @workgroup_size(128, 1, 1)
fn block_jacobi_right_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    if state.flags.y == 0u { return; }
    let lane = local.x;
    let row_pair = pairs[params.round * params.pairs + group.y];
    let col_pair = pairs[params.round * params.pairs + group.x];

    for (var index = lane; index < 1024u; index += 128u) {
        let row = index / 32u;
        let col = index % 32u;
        let gr = global_index(row_pair, row);
        let gc = global_index(col_pair, col);
        if gr < params.n && gc < params.n {
            a[index] = matrix[gr * params.n + gc];
            v[index] = vectors[gr * params.n + gc];
        } else {
            a[index] = 0.0;
            v[index] = 0.0;
        }
        u_row[index] = rotations[group.y * 1024u + index];
        u_col[index] = rotations[group.x * 1024u + index];
    }
    workgroupBarrier();

    let r = lane / 32u;
    let c = lane % 32u;
    var ar0 = vec4<f32>(0.0);
    var ar1 = vec4<f32>(0.0);
    var vr0 = vec4<f32>(0.0);
    var vr1 = vec4<f32>(0.0);
    for (var k = 0u; k < 32u; k += 1u) {
        let ukc = vec4<f32>(u_col[k * 32u + c]);
        ar0 = fma(vec4<f32>(
            a[(r + 0u) * 32u + k], a[(r + 4u) * 32u + k],
            a[(r + 8u) * 32u + k], a[(r + 12u) * 32u + k]), ukc, ar0);
        ar1 = fma(vec4<f32>(
            a[(r + 16u) * 32u + k], a[(r + 20u) * 32u + k],
            a[(r + 24u) * 32u + k], a[(r + 28u) * 32u + k]), ukc, ar1);
        vr0 = fma(vec4<f32>(
            v[(r + 0u) * 32u + k], v[(r + 4u) * 32u + k],
            v[(r + 8u) * 32u + k], v[(r + 12u) * 32u + k]), ukc, vr0);
        vr1 = fma(vec4<f32>(
            v[(r + 16u) * 32u + k], v[(r + 20u) * 32u + k],
            v[(r + 24u) * 32u + k], v[(r + 28u) * 32u + k]), ukc, vr1);
    }

    workgroupBarrier();
    for (var j = 0u; j < 4u; j += 1u) {
        let row0 = r + 4u * j;
        let row1 = row0 + 16u;
        a[row0 * 32u + c] = ar0[j];
        a[row1 * 32u + c] = ar1[j];
        let gr0 = global_index(row_pair, row0);
        let gr1 = global_index(row_pair, row1);
        let gc = global_index(col_pair, c);
        if gc < params.n {
            if gr0 < params.n { vectors[gr0 * params.n + gc] = vr0[j]; }
            if gr1 < params.n { vectors[gr1 * params.n + gc] = vr1[j]; }
        }
    }
    workgroupBarrier();

    var out0 = vec4<f32>(0.0);
    var out1 = vec4<f32>(0.0);
    for (var k = 0u; k < 32u; k += 1u) {
        let av = vec4<f32>(a[k * 32u + c]);
        out0 = fma(vec4<f32>(
            u_row[k * 32u + r + 0u], u_row[k * 32u + r + 4u],
            u_row[k * 32u + r + 8u], u_row[k * 32u + r + 12u]), av, out0);
        out1 = fma(vec4<f32>(
            u_row[k * 32u + r + 16u], u_row[k * 32u + r + 20u],
            u_row[k * 32u + r + 24u], u_row[k * 32u + r + 28u]), av, out1);
    }
    for (var j = 0u; j < 4u; j += 1u) {
        let row0 = r + 4u * j;
        let row1 = row0 + 16u;
        let gr0 = global_index(row_pair, row0);
        let gr1 = global_index(row_pair, row1);
        let gc = global_index(col_pair, c);
        if gc < params.n {
            if gr0 < params.n { matrix[gr0 * params.n + gc] = out0[j]; }
            if gr1 < params.n { matrix[gr1 * params.n + gc] = out1[j]; }
        }
    }
}

// C = A^T B. Cooperative loads transpose A in shared memory, retaining depth-order FMA.
struct MatrixParams {
    n: u32, m: u32, inner: u32, cols: u32,
    diagonal_floor: f32, reserved0: f32, reserved1: f32, reserved2: f32,
};
@group(0) @binding(0) var<uniform> params: MatrixParams;
@group(0) @binding(1) var<storage, read> left: array<f32>;
@group(0) @binding(2) var<storage, read> right: array<f32>;
@group(0) @binding(7) var<storage, read_write> output: array<f32>;
var<workgroup> left_tile: array<f32, 256>;
var<workgroup> right_tile: array<f32, 256>;

@compute @workgroup_size(8, 8, 1)
fn transpose_left_matmul_tiled_main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let local_index = local_id.y * 8u + local_id.x;
    let row0 = group_id.y * 16u + local_id.y * 2u;
    let row1 = row0 + 1u;
    let col0 = group_id.x * 16u + local_id.x * 2u;
    let col1 = col0 + 1u;
    let tile_count = (params.n + 15u) / 16u;
    var value00 = 0.0;
    var value01 = 0.0;
    var value10 = 0.0;
    var value11 = 0.0;
    for (var tile = 0u; tile < tile_count; tile = tile + 1u) {
        for (var slot = 0u; slot < 4u; slot = slot + 1u) {
            let index = local_index + slot * 64u;
            let depth = index / 16u;
            let column = index - depth * 16u;
            let source_row = tile * 16u + depth;
            let left_col = group_id.y * 16u + column;
            let right_col = group_id.x * 16u + column;
            if (source_row < params.n && left_col < params.n) {
                left_tile[column * 16u + depth] = left[source_row * params.n + left_col];
            } else {
                left_tile[column * 16u + depth] = 0.0;
            }
            if (source_row < params.n && right_col < params.n) {
                right_tile[index] = right[source_row * params.n + right_col];
            } else {
                right_tile[index] = 0.0;
            }
        }
        workgroupBarrier();
        let depth_count = min(16u, params.n - tile * 16u);
        for (var k = 0u; k < depth_count; k = k + 1u) {
            let a0 = left_tile[local_id.y * 32u + k];
            let a1 = left_tile[local_id.y * 32u + 16u + k];
            let b0 = right_tile[k * 16u + local_id.x * 2u];
            let b1 = right_tile[k * 16u + local_id.x * 2u + 1u];
            value00 = fma(a0, b0, value00);
            value01 = fma(a0, b1, value01);
            value10 = fma(a1, b0, value10);
            value11 = fma(a1, b1, value11);
        }
        workgroupBarrier();
    }
    if (row0 < params.n && col0 < params.n) { output[row0 * params.n + col0] = value00; }
    if (row0 < params.n && col1 < params.n) { output[row0 * params.n + col1] = value01; }
    if (row1 < params.n && col0 < params.n) { output[row1 * params.n + col0] = value10; }
    if (row1 < params.n && col1 < params.n) { output[row1 * params.n + col1] = value11; }
}

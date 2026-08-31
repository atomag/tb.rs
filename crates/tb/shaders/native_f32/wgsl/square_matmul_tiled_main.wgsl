// Canonical direct WGSL source: square_matmul_tiled_main.wgsl
// Portable 16x16 workgroup-tiled square matrix multiplication.
struct MatrixParams {
    n: u32,
    m: u32,
    inner: u32,
    cols: u32,
    diagonal_floor: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
};

@group(0) @binding(0) var<uniform> params: MatrixParams;
@group(0) @binding(1) var<storage, read> left: array<f32>;
@group(0) @binding(2) var<storage, read> right: array<f32>;
@group(0) @binding(7) var<storage, read_write> output: array<f32>;

var<workgroup> left_tile: array<f32, 256>;
var<workgroup> right_tile: array<f32, 256>;

@compute @workgroup_size(8, 8, 1)
fn square_matmul_tiled_main(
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
        for (var load_slot = 0u; load_slot < 4u; load_slot = load_slot + 1u) {
            let tile_index = local_index + load_slot * 64u;
            let tile_row = tile_index / 16u;
            let tile_col = tile_index - tile_row * 16u;
            let left_row = group_id.y * 16u + tile_row;
            let left_col = tile * 16u + tile_col;
            let right_row = tile * 16u + tile_row;
            let right_col = group_id.x * 16u + tile_col;
            if (left_row < params.n && left_col < params.n) {
                left_tile[tile_index] = left[left_row * params.n + left_col];
            } else {
                left_tile[tile_index] = 0.0;
            }
            if (right_row < params.n && right_col < params.n) {
                right_tile[tile_index] = right[right_row * params.n + right_col];
            } else {
                right_tile[tile_index] = 0.0;
            }
        }
        workgroupBarrier();

        for (var k = 0u; k < 16u; k = k + 1u) {
            let left0 = left_tile[local_id.y * 32u + k];
            let left1 = left_tile[local_id.y * 32u + 16u + k];
            let right0 = right_tile[k * 16u + local_id.x * 2u];
            let right1 = right_tile[k * 16u + local_id.x * 2u + 1u];
            value00 = fma(left0, right0, value00);
            value01 = fma(left0, right1, value01);
            value10 = fma(left1, right0, value10);
            value11 = fma(left1, right1, value11);
        }
        workgroupBarrier();
    }

    if (row0 < params.n && col0 < params.n) {
        output[row0 * params.n + col0] = value00;
    }
    if (row0 < params.n && col1 < params.n) {
        output[row0 * params.n + col1] = value01;
    }
    if (row1 < params.n && col0 < params.n) {
        output[row1 * params.n + col0] = value10;
    }
    if (row1 < params.n && col1 < params.n) {
        output[row1 * params.n + col1] = value11;
    }
}

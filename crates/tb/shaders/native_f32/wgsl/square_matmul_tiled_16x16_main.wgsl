// Dimension specialization: 16x16 tile, 256 threads, one output/thread.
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

@compute @workgroup_size(16, 16, 1)
fn square_matmul_tiled_16x16_main(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let local_index = local_id.y * 16u + local_id.x;
    let row = group_id.y * 16u + local_id.y;
    let col = group_id.x * 16u + local_id.x;
    let tile_count = (params.n + 15u) / 16u;
    var value = 0.0;

    for (var tile = 0u; tile < tile_count; tile = tile + 1u) {
        let left_col = tile * 16u + local_id.x;
        let right_row = tile * 16u + local_id.y;
        left_tile[local_index] = select(
            0.0,
            left[row * params.n + left_col],
            row < params.n && left_col < params.n,
        );
        right_tile[local_index] = select(
            0.0,
            right[right_row * params.n + col],
            right_row < params.n && col < params.n,
        );
        workgroupBarrier();

        for (var k = 0u; k < 16u; k = k + 1u) {
            value = fma(left_tile[local_id.y * 16u + k], right_tile[k * 16u + local_id.x], value);
        }
        workgroupBarrier();
    }

    if (row < params.n && col < params.n) {
        output[row * params.n + col] = value;
    }
}

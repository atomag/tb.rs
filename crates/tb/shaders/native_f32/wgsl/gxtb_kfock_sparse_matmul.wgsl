// Exact 16x16 overlap support. Inner tiles remain in increasing index order.
// Each workgroup writes its complete output tile, including an empty support row.
struct MatrixParams {
    n: u32, m: u32, inner: u32, cols: u32,
    diagonal_floor: f32, reserved0: f32, reserved1: f32, reserved2: f32,
};
@group(0) @binding(0) var<uniform> params: MatrixParams;
@group(0) @binding(1) var<storage, read> left: array<f32>;
@group(0) @binding(2) var<storage, read> right: array<f32>;
@group(0) @binding(3) var<storage, read> overlap_density_terms: array<f32>;
@group(0) @binding(4) var<storage, read> onsite: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> support: array<u32>;
@group(0) @binding(7) var<storage, read_write> output: array<f32>;
var<workgroup> left_tile: array<f32, 256>;
var<workgroup> right_tile: array<f32, 256>;
var<workgroup> support_span: vec2<u32>;

fn sparse_product(group_id: vec3<u32>, local_id: vec3<u32>, transpose_left: bool, sparse_left: bool) -> vec4<f32> {
    let local_index = local_id.y * 8u + local_id.x;
    let tile_count = (params.n + 15u) / 16u;
    if (local_index == 0u) {
        let offset = select(group_id.x, tile_count + 1u + group_id.y, sparse_left);
        support_span = vec2<u32>(support[offset], support[offset + 1u]);
    }
    // Storage data are broadcast explicitly so loop bounds are workgroup-uniform.
    let span = workgroupUniformLoad(&support_span);
    var value00 = 0.0;
    var value01 = 0.0;
    var value10 = 0.0;
    var value11 = 0.0;
    for (var position = span.x; position < span.y; position = position + 1u) {
        let tile = support[position];
        for (var slot = 0u; slot < 4u; slot = slot + 1u) {
            let index = local_index + slot * 64u;
            let tile_row = index / 16u;
            let tile_col = index - tile_row * 16u;
            let left_row = group_id.y * 16u + tile_row;
            let left_col = tile * 16u + tile_col;
            let right_row = tile * 16u + tile_row;
            let right_col = group_id.x * 16u + tile_col;
            if (left_row < params.n && left_col < params.n) {
                if (transpose_left) {
                    left_tile[index] = left[left_col * params.n + left_row];
                } else {
                    left_tile[index] = left[left_row * params.n + left_col];
                }
            } else { left_tile[index] = 0.0; }
            if (right_row < params.n && right_col < params.n) {
                right_tile[index] = right[right_row * params.n + right_col];
            } else { right_tile[index] = 0.0; }
        }
        workgroupBarrier();
        for (var k = 0u; k < 16u; k = k + 1u) {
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
    return vec4<f32>(value00, value01, value10, value11);
}

fn store_product(values: vec4<f32>, row: u32, col: u32) {
    if (row < params.n && col < params.n) { output[row * params.n + col] = values.x; }
    if (row < params.n && col + 1u < params.n) { output[row * params.n + col + 1u] = values.y; }
    if (row + 1u < params.n && col < params.n) { output[(row + 1u) * params.n + col] = values.z; }
    if (row + 1u < params.n && col + 1u < params.n) { output[(row + 1u) * params.n + col + 1u] = values.w; }
}

fn source_epilogue(value: f32, row: u32, col: u32) -> f32 {
    let index = row * params.n + col;
    let rounded = bitcast<f32>(bitcast<u32>(value) ^ bitcast<u32>(params.reserved0));
    return overlap_density_terms[index] + 0.5 * rounded + 0.25 * onsite[col].x * left[index];
}

@compute @workgroup_size(8, 8, 1)
fn gxtb_kfock_sparse_right_main(@builtin(workgroup_id) group_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    let values = sparse_product(group_id, local_id, false, false);
    store_product(values, group_id.y * 16u + local_id.y * 2u, group_id.x * 16u + local_id.x * 2u);
}

@compute @workgroup_size(8, 8, 1)
fn gxtb_kfock_sparse_transpose_right_main(@builtin(workgroup_id) group_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    let values = sparse_product(group_id, local_id, true, false);
    store_product(values, group_id.y * 16u + local_id.y * 2u, group_id.x * 16u + local_id.x * 2u);
}

@compute @workgroup_size(8, 8, 1)
fn gxtb_kfock_sparse_source_main(@builtin(workgroup_id) group_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    let values = sparse_product(group_id, local_id, false, true);
    let row = group_id.y * 16u + local_id.y * 2u;
    let col = group_id.x * 16u + local_id.x * 2u;
    if (row < params.n && col < params.n) { output[row * params.n + col] = source_epilogue(values.x, row, col); }
    if (row < params.n && col + 1u < params.n) { output[row * params.n + col + 1u] = source_epilogue(values.y, row, col + 1u); }
    if (row + 1u < params.n && col < params.n) { output[(row + 1u) * params.n + col] = source_epilogue(values.z, row + 1u, col); }
    if (row + 1u < params.n && col + 1u < params.n) { output[(row + 1u) * params.n + col + 1u] = source_epilogue(values.w, row + 1u, col + 1u); }
}

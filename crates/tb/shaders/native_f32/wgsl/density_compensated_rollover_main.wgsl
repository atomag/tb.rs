// Resident P = C diag(f) C^T plus exact coefficient rollover for the next
// canonical eigensolve.  The upper-triangle tile owns both orientations of
// each coefficient pair, so the full nonsymmetric C matrix is copied once.
struct MatrixParams {
    n: u32, m: u32, inner: u32, cols: u32,
    diagonal_floor: f32, reserved0: f32, reserved1: f32, reserved2: f32,
};
@group(0) @binding(0) var<uniform> params: MatrixParams;
@group(0) @binding(1) var<storage, read> coefficients: array<f32>;
@group(0) @binding(4) var<storage, read> occupations: array<f32>;
@group(0) @binding(10) var<storage, read_write> density: array<f32>;
@group(0) @binding(11) var<storage, read_write> next_basis: array<f32>;
var<workgroup> left_tile: array<vec2<f32>, 256>;
var<workgroup> right_tile: array<f32, 256>;

fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ bitcast<u32>(params.reserved0));
}
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    return vec2<f32>(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}
fn add_ds(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}
fn mul_scalar(a: vec2<f32>, b: f32) -> vec2<f32> {
    let product = rounded(a.x * b);
    return two_sum(product, rounded(fma(a.x, b, -product) + a.y * b));
}
fn store_pair(row: u32, col: u32, value: vec2<f32>) {
    if row < params.n && col < params.n && row <= col {
        let result = value.x + value.y;
        density[row * params.n + col] = result;
        if row != col { density[col * params.n + row] = result; }
    }
}
fn rollover_pair(row: u32, col: u32) {
    if row < params.n && col < params.n && row <= col {
        next_basis[row * params.n + col] = coefficients[row * params.m + col];
        if row != col {
            next_basis[col * params.n + row] = coefficients[col * params.m + row];
        }
    }
}

@compute @workgroup_size(8, 8, 1)
fn density_compensated_rollover_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    if group.y > group.x { return; }
    let lane = local.y * 8u + local.x;
    let row = group.y * 16u + local.y * 2u;
    let col = group.x * 16u + local.x * 2u;
    let occupied = min(params.inner, params.m);
    var value00 = vec2<f32>(0.0);
    var value01 = vec2<f32>(0.0);
    var value10 = vec2<f32>(0.0);
    var value11 = vec2<f32>(0.0);
    for (var start = 0u; start < occupied; start += 16u) {
        for (var slot = 0u; slot < 4u; slot += 1u) {
            let index = lane + slot * 64u;
            let ao = index / 16u;
            let orbital = start + index % 16u;
            let left_row = group.y * 16u + ao;
            let right_row = group.x * 16u + ao;
            var left = vec2<f32>(0.0);
            var right = 0.0;
            if orbital < occupied {
                if left_row < params.n {
                    left = mul_scalar(
                        vec2<f32>(coefficients[left_row * params.m + orbital], 0.0),
                        occupations[orbital],
                    );
                }
                if right_row < params.n {
                    right = coefficients[right_row * params.m + orbital];
                }
            }
            left_tile[index] = left;
            right_tile[index] = right;
        }
        workgroupBarrier();
        for (var k = 0u; k < 16u; k += 1u) {
            let left0 = left_tile[local.y * 32u + k];
            let left1 = left_tile[local.y * 32u + 16u + k];
            let right0 = right_tile[local.x * 32u + k];
            let right1 = right_tile[local.x * 32u + 16u + k];
            value00 = add_ds(value00, mul_scalar(left0, right0));
            value01 = add_ds(value01, mul_scalar(left0, right1));
            value10 = add_ds(value10, mul_scalar(left1, right0));
            value11 = add_ds(value11, mul_scalar(left1, right1));
        }
        workgroupBarrier();
    }
    store_pair(row, col, value00);
    store_pair(row, col + 1u, value01);
    store_pair(row + 1u, col, value10);
    store_pair(row + 1u, col + 1u, value11);
    rollover_pair(row, col);
    rollover_pair(row, col + 1u);
    rollover_pair(row + 1u, col);
    rollover_pair(row + 1u, col + 1u);
}

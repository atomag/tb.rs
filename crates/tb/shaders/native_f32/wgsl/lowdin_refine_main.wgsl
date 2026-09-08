// X <- X + X(I - X^T S X)/2. For M = I + D, the new metric is
// I - 3 D^2/4 + D^3/4, so the linear metric error cancels.
struct Params {
    n: u32, m: u32, inner: u32, cols: u32,
    diagonal_floor: f32, reserved0: f32, reserved1: f32, reserved2: f32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> orthogonalizer: array<f32>;
@group(0) @binding(2) var<storage, read> metric: array<f32>;
@group(0) @binding(3) var<storage, read> status: array<u32>;
@group(0) @binding(7) var<storage, read_write> output: array<f32>;

fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ bitcast<u32>(params.reserved0));
}
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let hi = rounded(a + b);
    let part = rounded(hi - a);
    return vec2<f32>(hi, rounded(rounded(a - rounded(hi - part)) + rounded(b - part)));
}

@compute @workgroup_size(8, 8, 1)
fn lowdin_refine_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.y;
    let col = id.x;
    if row >= params.n || col >= params.n { return; }
    let index = row * params.n + col;
    if status[0] != 0u {
        output[index] = 0.0;
        return;
    }
    var sum = vec2<f32>(0.0);
    for (var k = 0u; k < params.n; k += 1u) {
        let a = orthogonalizer[row * params.n + k];
        let b = rounded(select(0.0, 1.0, k == col) - metric[k * params.n + col]);
        let product = rounded(a * b);
        let low = fma(a, b, -product);
        let next = two_sum(sum.x, product);
        sum = two_sum(next.x, rounded(rounded(next.y + sum.y) + low));
    }
    let next = two_sum(orthogonalizer[index], rounded(0.5 * sum.x));
    output[index] = rounded(next.x + rounded(next.y + 0.5 * sum.y));
}

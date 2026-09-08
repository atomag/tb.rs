struct Params {
    n: u32, m: u32, inner: u32, cols: u32,
    diagonal_floor: f32, reserved0: f32, reserved1: f32, reserved2: f32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> vectors: array<f32>;
@group(0) @binding(2) var<storage, read> eigenvalues: array<f32>;
@group(0) @binding(3) var<storage, read> spectral_state: array<u32>;
@group(0) @binding(4) var<storage, read_write> orthogonalizer: array<f32>;
@group(0) @binding(5) var<storage, read_write> status: array<u32>;

fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ bitcast<u32>(params.reserved0));
}
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let hi = rounded(a + b);
    let part = rounded(hi - a);
    return vec2<f32>(hi, rounded(rounded(a - rounded(hi - part)) + rounded(b - part)));
}

@compute @workgroup_size(8, 8, 1)
fn lowdin_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x;
    let col = id.y;
    if row >= params.n || col > row { return; }
    var sum = vec2<f32>(0.0);
    var error = select(0u, 5u, spectral_state[0] != 0u || spectral_state[1] != 0u);
    var rank = 0u;
    for (var k = 0u; k < params.n; k += 1u) {
        let value = eigenvalues[k];
        if !(value > params.diagonal_floor && value <= 3.402823466e38) {
            error = 5u;
            continue;
        }
        rank += 1u;
        let a = vectors[row * params.n + k];
        let b = vectors[col * params.n + k];
        let scale = inverseSqrt(value);
        let product = rounded(a * b);
        let product_low = fma(a, b, -product);
        let high = rounded(product * scale);
        let low = rounded(fma(product, scale, -high) + product_low * scale);
        let next = two_sum(sum.x, high);
        sum = two_sum(next.x, rounded(rounded(next.y + sum.y) + low));
    }
    let value = select(0.0, sum.x + sum.y, error == 0u);
    orthogonalizer[row * params.n + col] = value;
    orthogonalizer[col * params.n + row] = value;
    if row == 0u && col == 0u {
        status[0] = error;
        status[1] = rank;
    }
}

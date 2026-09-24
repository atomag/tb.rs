// Canonical direct WGSL source: gxtb_response_exchange_combine_main.wgsl
// A = C + S*D. Each invocation updates its own element after the matrix pass.
struct Params { n: u32, rounding_mask: u32, scale: f32, reserved: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> product: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> accumulator: array<vec2<f32>>;
fn rounded(value: f32) -> f32 { return bitcast<f32>(bitcast<u32>(value) ^ params.rounding_mask); }
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let sum = rounded(a + b); let part = rounded(sum - a);
    return vec2<f32>(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}
fn add_ds(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}
@compute @workgroup_size(64, 1, 1)
fn gxtb_response_exchange_combine_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i < params.n * params.n { accumulator[i] = add_ds(accumulator[i], product[i]); }
}

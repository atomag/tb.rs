struct Params { n: u32, rounding_mask: u32, scale: f32, reserved: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> left: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> right: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<vec2<f32>>;
var<workgroup> tile_left: array<vec2<f32>, 64>;
var<workgroup> tile_right: array<vec2<f32>, 64>;
fn rounded(value: f32) -> f32 { return bitcast<f32>(bitcast<u32>(value) ^ params.rounding_mask); }
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let sum = rounded(a + b); let part = rounded(sum - a);
    return vec2<f32>(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}
fn add_ds(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}
fn mul_scalar(a: vec2<f32>, b: f32) -> vec2<f32> {
    let product = rounded(a.x * b);
    return two_sum(product, rounded(fma(a.x, b, -product) + rounded(a.y * b)));
}
fn mul_ds(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return add_ds(mul_scalar(a, b.x), mul_scalar(a, b.y));
}

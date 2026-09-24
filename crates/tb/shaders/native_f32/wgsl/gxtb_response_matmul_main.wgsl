// Canonical direct WGSL source: gxtb_response_matmul_main.wgsl
// Row-major double-single matrix product. Tail lanes participate in every barrier.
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
@compute @workgroup_size(8, 8, 1)
fn gxtb_response_matmul_main(@builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = gid.y; let col = gid.x; let lane = lid.y * 8u + lid.x;
    var sum = vec2<f32>(0.0);
    for (var base = 0u; base < params.n; base += 8u) {
        var a = vec2<f32>(0.0); var b = vec2<f32>(0.0);
        if row < params.n && base + lid.x < params.n { a = left[row * params.n + base + lid.x]; }
        if col < params.n && base + lid.y < params.n { b = right[(base + lid.y) * params.n + col]; }
        tile_left[lane] = a; tile_right[lane] = b;
        workgroupBarrier();
        for (var k = 0u; k < 8u; k += 1u) {
            sum = add_ds(sum, mul_ds(tile_left[lid.y * 8u + k], tile_right[k * 8u + lid.x]));
        }
        workgroupBarrier();
    }
    if row < params.n && col < params.n { output[row * params.n + col] = sum; }
}

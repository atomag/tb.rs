// Canonical direct WGSL source: gxtb_response_exchange_sources_main.wgsl
// Bulk Gamma-point derivative: kernel/dense_fock.rs local product and cluster-1.
// local_scales = [Gamma - 2*g (same shell), 0.5*lambda (same atom)].
// Gamma is the configured periodic fixed-radius table; periodic BO is zero.
// Both scales are borrowed from the accepted forward-Fock generation.
struct Params { n: u32, rounding_mask: u32, scale: f32, reserved: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> density: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> density_overlap: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> local_scales: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> onsite_lambda: array<f32>;
@group(0) @binding(5) var<storage, read_write> density_source: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> product_source: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> onsite: array<vec4<f32>>;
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
@compute @workgroup_size(64, 1, 1)
fn gxtb_response_exchange_sources_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.n * params.n { return; }
    let row = i / params.n; let col = i % params.n; let scales = local_scales[i];
    density_source[i] = add_ds(mul_scalar(density[i], scales.y), mul_scalar(density[i], scales.x));
    product_source[i] = add_ds(mul_scalar(density_overlap[i], scales.y),
        mul_scalar(density_overlap[col * params.n + row], scales.x));
    if i < params.n {
        var p = vec2<f32>(0.0); var ps = vec2<f32>(0.0);
        for (var k = 0u; k < params.n; k += 1u) {
            let lambda = onsite_lambda[i * params.n + k];
            p = add_ds(p, mul_scalar(density[k * params.n + k], lambda));
            ps = add_ds(ps, mul_scalar(density_overlap[k * params.n + k], lambda));
        }
        onsite[i] = vec4<f32>(p, ps);
    }
}

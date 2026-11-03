// Canonical direct WGSL source: gxtb_response_exchange_finish_main.wgsl
// dense_fock.rs::kfock_overlap_handoff_adjoint_for_compact_input:
// B = P*A + 0.5*P*diag(Lambda*diag(PS)) + 0.5*PS*diag(Lambda*diag(P)).
// Adjoint = (B+B^T)*(0.25*spin_scale*exchange_weight); scale is 0.125 for RKS.
struct Params { n: u32, rounding_mask: u32, scale: f32, reserved: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> density: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> density_overlap: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> product: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> onsite: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> adjoint: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> status: atomic<u32>;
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
// Source: dense_fock.rs::kfock_explicit_source_adjoints_for_compact_input.
// For symmetric restricted P/S, spin_scale=1/2:
// dE/dGamma = -weight/8 * [P .* (S*P*S) + (P*S) .* (P*S)^T].
// Here product contains S*P*S; the ordinary finish entry uses its original P*A.
@compute @workgroup_size(64, 1, 1)
fn gxtb_exchange_gamma_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.n * params.n { return; }
    let transpose = (i % params.n) * params.n + i / params.n;
    let value = mul_scalar(add_ds(mul_ds(density[i], product[i]),
        mul_ds(density_overlap[i], density_overlap[transpose])), -params.scale);
    adjoint[i] = value;
    if any((bitcast<vec2<u32>>(value) & vec2<u32>(0x7f800000u)) == vec2<u32>(0x7f800000u)) {
        atomicOr(&status, 8u);
    }
}
fn destination(row: u32, col: u32) -> vec2<f32> {
    let index = row * params.n + col;
    let seed = add_ds(mul_ds(density[index], onsite[col].zw),
        mul_ds(density_overlap[index], onsite[col].xy));
    return add_ds(product[index], mul_scalar(seed, 0.5));
}
@compute @workgroup_size(64, 1, 1)
fn gxtb_response_exchange_finish_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.n * params.n { return; }
    let row = i / params.n; let col = i % params.n;
    if row > col { return; }
    let value = mul_scalar(add_ds(destination(row, col), destination(col, row)), params.scale);
    adjoint[i] = value;
    if row != col { adjoint[col * params.n + row] = value; }
    if any((bitcast<vec2<u32>>(value) & vec2<u32>(0x7f800000u)) == vec2<u32>(0x7f800000u)) {
        atomicOr(&status, 8u);
    }
}

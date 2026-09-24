// Canonical direct WGSL source: gxtb_response_matrix_sources_main.wgsl
// Source ownership: final_derivatives.rs charge_xmat.plus(overlap adjoint).
// The accepted P and W remain read-only. Every source slot has one writer.
struct Params {
    counts: vec4<u32>, // nao, nsh, nat, source count
    offsets0: vec4<u32>, // P, W, scalar potential, dipole potential
    offsets1: vec4<u32>, // quadrupole potential, qsh, qsh^2, switched qsh
    offsets2: vec4<u32>, // qat, dipole, quadrupole, repulsion factor
    offsets3: vec4<u32>, // reserved repulsion CN, D4 factor, reserved D4 CN, zero mask
    switch_values: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> density: array<f32>;
@group(0) @binding(2) var<storage, read> weighted_density: array<f32>;
@group(0) @binding(3) var<storage, read> overlap_adjoint: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> sources: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> status: atomic<u32>;
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.offsets3.w);
}
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    return vec2<f32>(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}
fn finite(value: vec2<f32>) -> bool {
    return all((bitcast<vec2<u32>>(value) & vec2<u32>(0x7f800000u)) != vec2<u32>(0x7f800000u));
}
@compute @workgroup_size(64, 1, 1)
fn gxtb_response_matrix_sources_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if index >= params.counts.x * params.counts.x { return; }
    let p = vec2<f32>(density[index], 0.0);
    let adjoint = overlap_adjoint[index];
    let hi = two_sum(weighted_density[index], adjoint.x);
    let w = two_sum(hi.x, rounded(hi.y + adjoint.y));
    sources[params.offsets0.x + index] = p;
    sources[params.offsets0.y + index] = w;
    if !finite(p) || !finite(w) { atomicOr(&status, 1u); }
}

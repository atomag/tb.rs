// Canonical direct WGSL source: gxtb_resident_response_contract_main.wgsl
// Analytical geometry coefficients contracted with resident electronic sources.
// One workgroup owns one output row: no floating-point atomics or host reduction.
struct Params { rows: u32, accumulate: u32, source_count: u32, rounding_mask: u32, };
struct Term { sources: vec2<u32>, coefficient: vec2<f32>, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> terms: array<Term>;
@group(0) @binding(3) var<storage, read> sources: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> result: array<vec2<f32>>;
var<workgroup> partial: array<vec2<f32>, 64>;

// Same opaque-zero rounding barriers as the maintained resident energy owner.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.rounding_mask);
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
fn mul_ds(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return add_ds(mul_scalar(a, b.x), mul_scalar(a, b.y));
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_resident_response_contract_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = group.x;
    if row >= params.rows { return; }
    var sum = vec2<f32>(0.0);
    for (var index = offsets[row] + lane; index < offsets[row + 1u]; index += 64u) {
        let term = terms[index];
        sum = add_ds(sum, mul_ds(term.coefficient,
            mul_ds(sources[term.sources.x], sources[term.sources.y])));
    }
    partial[lane] = sum;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if stride == 0u { break; }
        if lane < stride { partial[lane] = add_ds(partial[lane], partial[lane + stride]); }
        workgroupBarrier();
        stride /= 2u;
    }
    if lane == 0u {
        if params.accumulate == 0u { result[row] = partial[0]; }
        else { result[row] = add_ds(result[row], partial[0]); }
    }
}

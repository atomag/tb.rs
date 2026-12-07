// Canonical source: crates/tb/shaders/native_f32/wgsl/block_jacobi_sort_main.wgsl
// Stable ranks give each eigenpair a unique output column, including exact ties.
struct Params {
    n: u32, blocks: u32, pairs: u32, round: u32,
    tolerance: f32, local_sweeps: u32, max_sweeps: u32, reserved: u32,
};
struct State { flags: vec4<u32>, norms: vec4<f32> };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> matrix: array<f32>;
@group(0) @binding(2) var<storage, read> vectors: array<f32>;
@group(0) @binding(3) var<storage, read_write> sorted_vectors: array<f32>;
@group(0) @binding(4) var<storage, read_write> eigenvalues: array<f32>;
@group(0) @binding(5) var<storage, read> state: State;
var<workgroup> ranks: array<u32, 128>;
var<workgroup> norms: array<vec2<f32>, 128>;
var<workgroup> normalization: vec2<f32>;

// Match the protected TwoSum used by the resident scalar-energy kernels.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.reserved);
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
@compute @workgroup_size(128, 1, 1)
fn block_jacobi_sort_main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let col = group.x;
    let lane = local.x;
    if state.flags.x != 0u {
        if lane == 0u { eigenvalues[col] = bitcast<f32>(0x7fc00000u ^ params.reserved); }
        for (var row = lane; row < params.n; row += 128u) {
            sorted_vectors[row * params.n + col] = select(0.0, 1.0, row == col);
        }
        return;
    }
    let value = matrix[col * params.n + col];
    var rank = 0u;
    for (var k = lane; k < params.n; k += 128u) {
        let other = matrix[k * params.n + k];
        rank += select(0u, 1u, other < value || (other == value && k < col));
    }
    ranks[lane] = rank;
    var norm = vec2<f32>(0.0);
    for (var row = lane; row < params.n; row += 128u) {
        let component = vectors[row * params.n + col];
        norm = add_ds(norm, mul_scalar(vec2<f32>(component, 0.0), component));
    }
    norms[lane] = norm;
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride /= 2u) {
        if lane < stride {
            ranks[lane] += ranks[lane + stride];
            norms[lane] = add_ds(norms[lane], norms[lane + stride]);
        }
        workgroupBarrier();
    }
    let destination = ranks[0];
    if lane == 0u {
        // Refine r = 1/sqrt(norm) once as r + r*(1-norm*r*r)/2, retaining
        // the correction through multiplication by each component. Computing
        // sqrt(norm) in f32 first loses normalization near the unit-norm boundary.
        let inverse = rounded(1.0 / sqrt(norms[0].x));
        let defect = add_ds(vec2<f32>(1.0, 0.0),
            -mul_scalar(mul_scalar(norms[0], inverse), inverse));
        normalization = two_sum(inverse, 0.5 * inverse * (defect.x + defect.y));
        // Matrix and vectors share the accumulated block rotations, which are
        // orthogonal only to f32 rounding, so the diagonal is v^T A v for the
        // unnormalized v. Its Rayleigh quotient divides by v^T v; the raw
        // diagonal drifts by about sweeps * n * eps on dense cold solves.
        eigenvalues[destination] = value / (norms[0].x + norms[0].y);
    }
    workgroupBarrier();
    for (var row = lane; row < params.n; row += 128u) {
        let normalized = mul_scalar(normalization, vectors[row * params.n + col]);
        sorted_vectors[row * params.n + destination] = normalized.x + normalized.y;
    }
}

// Canonical direct WGSL source: gxtb_h0_onsite_main.wgsl
// Released ___tblite_xtb_h0_MOD_get_hamiltonian / h0-entry-return,
// tests/fixtures/gxtb/water/one_electron.json: SI Eq. 64 diagonal level.
// H_mu,mu = epsilon_l - k_CN,l * CN_A. High/low input parts retain the
// maintained table precision before the final f32 matrix rounding.
struct Params {
    nao: u32,
    shell_count: u32,
    rounding_barrier: u32,
    reserved: u32,
};
struct Onsite {
    level: vec2<f32>,
    coefficient: vec2<f32>,
    coordination: vec2<f32>,
    ao_range: vec2<u32>,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> onsite: array<Onsite>;
@group(0) @binding(2) var<storage, read_write> h0: array<f32>;

fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.rounding_barrier);
}
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    let a_error = rounded(a - rounded(sum - part));
    let b_error = rounded(b - part);
    return vec2<f32>(sum, rounded(a_error + b_error));
}
fn add_ds(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}
fn add_product(value: vec2<f32>, a: f32, b: f32) -> vec2<f32> {
    let product = rounded(a * b);
    return add_ds(value, vec2<f32>(product, fma(a, b, -product)));
}

@compute @workgroup_size(64)
fn gxtb_h0_onsite_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let shell = gid.x;
    if shell >= params.shell_count {
        return;
    }
    let input = onsite[shell];
    var shift = vec2<f32>(0.0);
    shift = add_product(shift, input.coefficient.x, input.coordination.x);
    shift = add_product(shift, input.coefficient.x, input.coordination.y);
    shift = add_product(shift, input.coefficient.y, input.coordination.x);
    shift = add_product(shift, input.coefficient.y, input.coordination.y);
    let shifted = add_ds(input.level, -shift);
    let value = rounded(shifted.x + shifted.y);
    for (var ao = input.ao_range.x; ao < input.ao_range.x + input.ao_range.y; ao += 1u) {
        h0[ao * params.nao + ao] = value;
    }
}

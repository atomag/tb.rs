// 0.5 Tr(K o P), with high/low output kept through the host f64 energy boundary.
// TwoSum and FMA product residual: Ogita, Rump, Oishi, DOI 10.1137/030601818.
struct KfockParams {
    n: u32, shell_count: u32, atom_count: u32, nspin: u32,
    spin_scale: f32, r0: f32, r1: f32, r2: f32,
};
@group(0) @binding(0) var<uniform> params: KfockParams;
@group(0) @binding(1) var<storage, read> fock: array<f32>;
@group(0) @binding(2) var<storage, read> density: array<f32>;
@group(0) @binding(3) var<storage, read_write> energy: array<f32>;
var<workgroup> partial: array<vec2<f32>, 256>;

// The host supplies r0=0. A uniform-dependent bit operation materializes each
// rounding boundary; Metal fast-math otherwise cancels the error-free transform.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ bitcast<u32>(params.r0));
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    let a_error = rounded(a - rounded(sum - part));
    let b_error = rounded(b - part);
    return vec2<f32>(sum, rounded(a_error + b_error));
}

fn add_pair(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}

@compute @workgroup_size(256, 1, 1)
fn gxtb_kfock_energy_pair_main(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lane = local_id.x;
    let square = params.n * params.n;
    var value = vec2<f32>(0.0);
    for (var index = lane; index < square; index = index + 256u) {
        let left = 0.5 * fock[index];
        let right = density[index];
        let product = rounded(left * right);
        value = add_pair(value, vec2<f32>(product, fma(left, right, -product)));
    }
    partial[lane] = value;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride / 2u) {
        if (lane < stride) {
            partial[lane] = add_pair(partial[lane], partial[lane + stride]);
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        var result = partial[0];
        if (params.r1 != 0.0) {
            result = add_pair(vec2<f32>(energy[0], energy[1]), result);
        }
        energy[0] = result.x;
        energy[1] = result.y;
    }
}

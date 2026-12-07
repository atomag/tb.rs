// Canonical source: crates/tb/shaders/native_f32/wgsl/block_jacobi_norm_main.wgsl
// Orthogonal similarity preserves symmetry. Remove skew roundoff after each
// sweep; otherwise local symmetric rotations cannot eliminate its residual floor.
struct Params {
    n: u32, blocks: u32, pairs: u32, round: u32,
    tolerance: f32, local_sweeps: u32, max_sweeps: u32, reserved: u32,
};
struct State { flags: vec4<u32>, norms: vec4<f32> };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> matrix: array<f32>;
@group(0) @binding(2) var<storage, read_write> partials: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> state: State;
var<workgroup> values: array<vec4<f32>, 128>;
@compute @workgroup_size(128, 1, 1)
fn block_jacobi_norm_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    if state.flags.y == 0u { return; }
    let lane = local.x;
    let linear = group.y * groups.x + group.x;
    let index = linear * 128u + lane;
    var value = vec4<f32>(0.0);
    if index < params.n * params.n {
        let row = index / params.n;
        let col = index % params.n;
        // Only the upper-triangle owner reads and writes this pair. The mirrored
        // invocation touches neither entry, including across workgroups.
        if row <= col {
            let transpose = col * params.n + row;
            let a = matrix[index];
            let b = matrix[transpose];
            if !(abs(a) <= 3.402823466e+38 && abs(b) <= 3.402823466e+38) {
                value.z = 1.0;
            } else if row == col {
                value.y = abs(a);
            } else {
                let symmetric = 0.5 * a + 0.5 * b;
                matrix[index] = symmetric;
                matrix[transpose] = symmetric;
                value.x = abs(symmetric);
            }
        }
    }
    values[lane] = value;
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride /= 2u) {
        if lane < stride { values[lane] = max(values[lane], values[lane + stride]); }
        workgroupBarrier();
    }
    if lane == 0u && linear < arrayLength(&partials) { partials[linear] = values[0]; }
}

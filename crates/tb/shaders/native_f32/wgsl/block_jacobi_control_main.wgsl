// Canonical source: crates/tb/shaders/native_f32/wgsl/block_jacobi_control_main.wgsl
// Preserve the full-matrix off-diagonal stopping test; exhausted sweeps are errors.
struct Params {
    n: u32, blocks: u32, pairs: u32, round: u32,
    tolerance: f32, local_sweeps: u32, max_sweeps: u32, reserved: u32,
};
struct State { flags: vec4<u32>, norms: vec4<f32> };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> partials: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> state: State;
@group(0) @binding(3) var<storage, read_write> work: array<u32>;
var<workgroup> values: array<vec4<f32>, 128>;
var<workgroup> active_shared: u32;
@compute @workgroup_size(128, 1, 1)
fn block_jacobi_control_main(@builtin(local_invocation_id) local: vec3<u32>) {
    if local.x == 0u { active_shared = state.flags.y; }
    if workgroupUniformLoad(&active_shared) == 0u { return; }
    let lane = local.x;
    var value = vec4<f32>(0.0);
    for (var i = lane; i < arrayLength(&partials); i += 128u) { value = max(value, partials[i]); }
    values[lane] = value;
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride /= 2u) {
        if lane < stride { values[lane] = max(values[lane], values[lane + stride]); }
        workgroupBarrier();
    }
    if lane == 0u {
        state.flags.z += 1u;
        state.norms = values[0];
        let early_tol = select(params.tolerance, max(0.125 * params.tolerance, 1.0e-7), params.pairs > 1u);
        let tol = select(early_tol, params.tolerance, state.flags.z >= params.max_sweeps);
        if values[0].z != 0.0 {
            state.flags.x = 1u;
            state.flags.y = 0u;
        } else if values[0].x <= tol * (1.0 + values[0].y) {
            state.flags.w = 1u;
            state.flags.y = 0u;
        } else if state.flags.z >= params.max_sweeps {
            state.flags.x = 2u;
            state.flags.y = 0u;
        }
        // Control uses the parent dispatch record; it never reads its own
        // writable argument buffer as INDIRECT in the same dispatch.
        if state.flags.y == 0u {
            for(var i=0u;i<9u;i+=1u) { work[i]=0u; }
        }
    }
}

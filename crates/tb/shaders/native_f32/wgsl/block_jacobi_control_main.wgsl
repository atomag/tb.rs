// Canonical source: crates/tb/shaders/native_f32/wgsl/block_jacobi_control_main.wgsl
// Full-matrix off-diagonal stopping test. Fixed-tolerance solves treat an
// exhausted budget as an error; adaptive SCF solves end unconverged and the
// SCF controller refuses to accept that cycle.
struct Params {
    n: u32, blocks: u32, pairs: u32, round: u32,
    tolerance: f32, local_sweeps: u32, max_sweeps: u32, reserved: u32,
};
struct State { flags: vec4<u32>, norms: vec4<f32>, limits: vec4<u32> };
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
    let count = (params.n * params.n + 127u) / 128u;
    for (var i = lane; i < count; i += 128u) { value = max(value, partials[i]); }
    values[lane] = value;
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride /= 2u) {
        if lane < stride { values[lane] = max(values[lane], values[lane + stride]); }
        workgroupBarrier();
    }
    if lane == 0u {
        state.flags.z += 1u;
        let adaptive = state.limits.y != 0u;
        let exhausted = state.flags.z >= state.limits.x;
        let early_tol = state.norms.w;
        var tol = select(early_tol, params.tolerance, exhausted);
        if adaptive && exhausted { tol = max(early_tol, params.tolerance); }
        state.norms = vec4<f32>(values[0].xyz, early_tol);
        if values[0].z != 0.0 {
            state.flags.x = 1u;
            state.flags.y = 0u;
        } else if values[0].x <= tol * (1.0 + values[0].y) {
            state.flags.w = 1u;
            state.flags.y = 0u;
        } else if exhausted {
            state.flags.x = select(2u, 0u, adaptive);
            state.flags.y = 0u;
        }
        // Control is a direct dispatch; it never reads this argument buffer
        // as INDIRECT in the same dispatch.
        if state.flags.y == 0u {
            for(var i=0u;i<9u;i+=1u) { work[i]=0u; }
        }
    }
}

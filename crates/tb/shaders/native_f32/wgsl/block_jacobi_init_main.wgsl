// Canonical source: crates/tb/shaders/native_f32/wgsl/block_jacobi_init_main.wgsl
// Each upper-triangle owner initializes both symmetric entries exactly once.
// Adaptive solves read the SCF DIIS residual and stop once the off-diagonal
// norm is a fraction of it: an inexact warm eigensolve is refined by the next
// cycle, so tight f32 sweeps are spent only near SCF convergence.
struct Params {
    n: u32, blocks: u32, pairs: u32, round: u32,
    tolerance: f32, local_sweeps: u32, max_sweeps: u32, extended_sweeps: u32,
    adaptive_scale: f32, adaptive_cap: f32, reserved1: u32, reserved2: u32,
};
// flags: [error, active, sweeps, converged]; norms: [off, diagonal,
// nonfinite, effective tolerance]; limits: [sweep budget, adaptive,
// previous residual bits, 0].
struct State { flags: vec4<u32>, norms: vec4<f32>, limits: vec4<u32> };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> matrix: array<f32>;
@group(0) @binding(2) var<storage, read_write> vectors: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: State;
// Three tightly packed dispatch records: rotation, tile update, norm.
@group(0) @binding(4) var<storage, read_write> work: array<u32>;
// DIIS state: [cycle, history, head, flags, error_rmsd, ...].
@group(0) @binding(5) var<storage, read> residual: array<u32>;
@compute @workgroup_size(128, 1, 1)
fn block_jacobi_init_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let index = (group.y * groups.x + group.x) * 128u + local.x;
    if index == 0u {
        let fixed = select(params.tolerance, max(0.125 * params.tolerance, 1.0e-7), params.pairs > 1u);
        var tolerance = fixed;
        let adaptive = params.adaptive_scale > 0.0;
        // limits.z keeps the previous cycle's residual (+inf before one exists).
        var previous = 0x7f800000u;
        if adaptive {
            let error = bitcast<f32>(residual[4]);
            // The first SCF cycle has no residual: its density only seeds the
            // next warm basis, so the loose cap applies.
            var bound = params.adaptive_cap;
            if residual[0] > 1u && error == error && error < 3.0e38 {
                bound = min(params.adaptive_cap, params.adaptive_scale * error);
                // A solve that skips every pivot leaves the density, and so the
                // residual, unchanged up to f32 drift. Such a residual gets a tight
                // solve instead of stalling the SCF.
                if abs(error - bitcast<f32>(state.limits.z)) <= 1.0e-5 * error { bound = 0.0; }
                previous = bitcast<u32>(error);
            }
            tolerance = max(fixed, bound);
        }
        // A solve that ended unconverged leaves a poor warm basis: grant the
        // extended budget (0 disables it) until a solve converges.
        var budget = params.max_sweeps;
        if params.extended_sweeps > 0u && state.flags.z > 0u && state.flags.w == 0u {
            budget = params.extended_sweeps;
        }
        state.flags = vec4<u32>(0u, 1u, 0u, 0u);
        state.norms = vec4<f32>(0.0, 0.0, 0.0, tolerance);
        state.limits = vec4<u32>(budget, select(0u, 1u, adaptive), previous, 0u);
        work[0]=params.pairs; work[1]=1u; work[2]=1u;
        work[3]=params.pairs; work[4]=params.pairs; work[5]=1u;
        // Element passes fold their group count into two dimensions.
        let count = (params.n * params.n + 127u) / 128u;
        let x = min(count, 65535u);
        work[6]=x; work[7]=(count + x - 1u) / x; work[8]=1u;
    }
    if index >= params.n * params.n { return; }
    let row = index / params.n;
    let col = index % params.n;
    vectors[index] = select(0.0, 1.0, row == col);
    if row < col {
        let value = 0.5 * (matrix[index] + matrix[col * params.n + row]);
        matrix[index] = value;
        matrix[col * params.n + row] = value;
    }
}

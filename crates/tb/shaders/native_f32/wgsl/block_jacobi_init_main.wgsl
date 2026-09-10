// Canonical source: crates/tb/shaders/native_f32/wgsl/block_jacobi_init_main.wgsl
// Each upper-triangle owner initializes both symmetric entries exactly once.
struct Params {
    n: u32, blocks: u32, pairs: u32, round: u32,
    tolerance: f32, local_sweeps: u32, max_sweeps: u32, reserved: u32,
};
struct State { flags: vec4<u32>, norms: vec4<f32> };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> matrix: array<f32>;
@group(0) @binding(2) var<storage, read_write> vectors: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: State;
// Three tightly packed dispatch records: rotation, tile update, norm.
@group(0) @binding(4) var<storage, read_write> work: array<u32>;
@compute @workgroup_size(128, 1, 1)
fn block_jacobi_init_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index == 0u {
        state.flags = vec4<u32>(0u, 1u, 0u, 0u);
        state.norms = vec4<f32>(0.0);
        work[0]=params.pairs; work[1]=1u; work[2]=1u;
        work[3]=params.pairs; work[4]=params.pairs; work[5]=1u;
        work[6]=(params.n*params.n+127u)/128u; work[7]=1u; work[8]=1u;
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

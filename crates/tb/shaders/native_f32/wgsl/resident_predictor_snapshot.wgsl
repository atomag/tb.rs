// Speculative checkpoints leave DIIS history live until device convergence.
struct Control { flags: vec4<u32>, latch: vec4<u32>, energy: vec4<f32>, diagnostics: vec4<f32> };
@group(0) @binding(0) var<storage, read> control: Control;
@group(0) @binding(1) var<storage, read> density: array<f32>;
@group(0) @binding(2) var<storage, read_write> history: array<f32>;
@compute @workgroup_size(256)
fn resident_predictor_snapshot_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if control.flags.x != 0u || control.flags.y == 0u || control.flags.z == 0u || control.flags.w != 0u { return; }
    if id.x < arrayLength(&density) { history[id.x] = density[id.x]; }
}

// Canonical direct WGSL source: gxtb_response_exchange_copy_main.wgsl
// Capture accepted electronic input on the device; never modify the SCF owners.
struct Params { n: u32, rounding_mask: u32, scale: f32, reserved: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> density: array<f32>;
@group(0) @binding(2) var<storage, read> overlap: array<f32>;
@group(0) @binding(3) var<storage, read_write> packed_density: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> packed_overlap: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> status: atomic<u32>;
@compute @workgroup_size(64, 1, 1)
fn gxtb_response_exchange_copy_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.n * params.n { return; }
    let values = vec2<f32>(density[i], overlap[i]);
    packed_density[i] = vec2<f32>(values.x, 0.0);
    packed_overlap[i] = vec2<f32>(values.y, 0.0);
    if any((bitcast<vec2<u32>>(values) & vec2<u32>(0x7f800000u)) == vec2<u32>(0x7f800000u)) {
        atomicOr(&status, 4u);
    }
}

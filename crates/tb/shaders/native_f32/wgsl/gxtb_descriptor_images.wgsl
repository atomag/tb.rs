// @include ../../../../algebra/shaders/float_float_rounded.wgslinc
@group(0) @binding(0) var<uniform> shape: vec4<u32>;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> shifts: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> indices: array<vec4<i32>>;
@group(0) @binding(4) var<storage, read_write> selected_shifts: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> selected_indices: array<vec4<i32>>;
var<workgroup> included: atomic<u32>;
fn rounding_mask() -> u32 { return shape.w; }

@compute @workgroup_size(64)
fn gxtb_descriptor_images_main(@builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let image = group.x + group.y * grid.x;
    if image >= shape.y { return; }
    let high = shifts[2u * image];
    let low = shifts[2u * image + 1u];
    let cutoff = number(bitcast<f32>(shape.z));
    if lane == 0u {
        var square = number(0.0);
        for (var axis = 0u; axis < 3u; axis++) {
            square = add_ff(square, square_ff(FloatFloat(high[axis], low[axis])));
        }
        atomicStore(&included, select(1u, 0u, greater_ff(square, cutoff)));
    }
    workgroupBarrier();
    let atoms = shape.x;
    for (var pair = lane; pair < atoms * atoms; pair += 64u) {
        if atomicLoad(&included) != 0u { break; }
        let left = 1u + atoms + 2u * (pair / atoms);
        let right = 1u + atoms + 2u * (pair % atoms);
        var square = number(0.0);
        for (var axis = 0u; axis < 3u; axis++) {
            let delta = sub_ff(FloatFloat(positions[left][axis], positions[left+1u][axis]),
                               FloatFloat(positions[right][axis], positions[right+1u][axis]));
            square = add_ff(square, square_ff(sub_ff(delta, FloatFloat(high[axis], low[axis]))));
        }
        if !greater_ff(square, cutoff) { atomicStore(&included, 1u); }
    }
    workgroupBarrier();
    if lane == 0u {
        let flag = select(-1, 0, atomicLoad(&included) != 0u);
        selected_indices[image] = vec4<i32>(indices[image].xyz, flag);
        selected_shifts[2u * image] = vec4<f32>(high.xyz, f32(flag));
        selected_shifts[2u * image + 1u] = low;
    }
}

@group(0) @binding(6) var<storage, read> source: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> destination: array<vec4<u32>>;
@compute @workgroup_size(64)
fn gxtb_descriptor_image_copy_main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let index = id.x + id.y * grid.x * 64u;
    if index < shape.x { destination[shape.y + index] = source[shape.z * index]; }
}

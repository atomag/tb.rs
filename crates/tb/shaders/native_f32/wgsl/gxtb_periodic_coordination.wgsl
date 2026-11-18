struct Params { atoms: u32, images: u32, zero: u32, reserved: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> radius: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> shifts: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> geometry: array<f32>;
@group(0) @binding(4) var<storage, read_write> basis_cn: array<vec2<f32>>;
var<workgroup> partial: array<vec4<f32>, 64>;

fn coordinate(offset: u32) -> vec3<f32> {
    return vec3<f32>(geometry[offset], geometry[offset+1u], geometry[offset+2u]);
}
fn rounded(value: vec2<f32>) -> vec2<f32> {
    return bitcast<vec2<f32>>(bitcast<vec2<u32>>(value) ^ vec2<u32>(params.zero));
}
fn add_pair(left: vec4<f32>, right: vec4<f32>) -> vec4<f32> {
    let high = rounded(left.xy + right.xy);
    let shift = rounded(high - left.xy);
    let low = rounded((left.xy - rounded(high - shift)) + (right.xy - shift)) + left.zw + right.zw;
    let result = rounded(high + low);
    return vec4<f32>(result, low - rounded(result - high));
}
fn counts(argument: vec2<f32>) -> vec2<f32> {
    let magnitude = abs(argument);
    let t = 1.0 / (1.0 + 0.3275911 * magnitude);
    let polynomial = t * (0.254829592 + t * (-0.284496736 + t *
        (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let tail = 0.5 * polynomial * exp(-magnitude * magnitude);
    return select(tail, 1.0 - tail, argument >= vec2<f32>(0.0));
}
@compute @workgroup_size(64)
fn gxtb_periodic_coordination_main(@builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let atom = group.x + grid.x * group.y;
    if atom >= params.atoms { return; }
    let base = 4u * (1u + params.atoms);
    var sum = vec4<f32>(0.0);
    for (var other = 0u; other < params.atoms; other++) {
        let first = base + 8u * max(atom, other);
        let second = base + 8u * min(atom, other);
        let high = coordinate(first) - coordinate(second);
        let low = coordinate(first+4u) - coordinate(second+4u);
        let pair_radius = radius[atom] + radius[other];
        for (var image = lane; image < params.images; image += 64u) {
            if shifts[2u * image].w < 0.0 { continue; }
            let delta = (high - shifts[2u*image].xyz) + (low - shifts[2u*image+1u].xyz);
            let squared = dot(delta, delta);
            if squared < 1.0e-12 { continue; }
            var count = counts(vec2<f32>(-2.068, -3.75) * (sqrt(squared) - pair_radius) / pair_radius);
            if squared > 625.0 { count.x = 0.0; }
            sum = add_pair(sum, vec4<f32>(count, 0.0, 0.0));
        }
    }
    partial[lane] = sum;
    workgroupBarrier();
    for (var stride = 32u; stride != 0u; stride /= 2u) {
        if lane < stride { partial[lane] = add_pair(partial[lane], partial[lane+stride]); }
        workgroupBarrier();
    }
    if lane == 0u {
        let result = partial[0];
        geometry[base+8u*atom+3u] = result.x;
        geometry[base+8u*atom+7u] = result.z;
        basis_cn[atom] = result.yw;
    }
}

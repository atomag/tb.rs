// Finite get_repulsion_matrix_.V boundary: symmetric off-diagonal writes,
// cutoff^2 exclusion and r^2 < 1e-12 exclusion. The pair kernel is unchanged.
// Released capture SHA256: 7c50156d6a8622d9908bedbe876400adc8365ae7e1a69dd01b3a5f4d5bbc0e33.
struct Params {
    atom_count: u32,
    pair_count: u32,
    cutoff_squared: f32,
    minimum_squared: f32,
};
struct PairOutput {
    energy_charge: vec4<f32>,
    kernel_data: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> pair_output: array<PairOutput>;
@group(0) @binding(4) var<storage, read_write> matrix: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_repulsion_matrix_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.pair_count { return; }
    let pair = pairs[id.x];
    let displacement = positions[pair.x].xyz - positions[pair.y].xyz;
    let r2 = dot(displacement, displacement);
    var value = 0.0;
    if r2 >= params.minimum_squared && r2 <= params.cutoff_squared {
        value = pair_output[id.x].kernel_data.x;
    }
    matrix[pair.x * params.atom_count + pair.y] = value;
    matrix[pair.y * params.atom_count + pair.x] = value;
}

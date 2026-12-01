// Regenerate the charge-dependent released get_gons/KFOCK coefficient fields
// directly from the resident Mulliken shell charges.

struct Params {
    n: u32,
    shell_count: u32,
    reserved0: u32,
    reserved1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> shell_state: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> pair_base_sp: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> pair_prefactor: array<f32>;
@group(0) @binding(4) var<storage, read> coefficients: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> invariant_scale: array<f32>;
@group(0) @binding(6) var<storage, read_write> shell_scales: array<vec2<f32>>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_kfock_coefficients_resident_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let index = (group.x + group.y * 65535u) * 64u + lane;
    let square = params.shell_count * params.shell_count;
    if index >= square {
        return;
    }
    let row_shell = index / params.shell_count;
    let col_shell = index % params.shell_count;
    let row = coefficients[row_shell];
    let col = coefficients[col_shell];
    let row_charge = shell_state[row_shell].x;
    let col_charge = shell_state[col_shell].x;
    let fixed = pair_base_sp[index];
    let lambda = pair_prefactor[index] * (
        1.0 - 0.5 * (
            row.x * row_charge
            + col.x * col_charge
        )
    );
    var invariant = fixed.x + 0.5 * lambda;
    var sp_scale = fixed.y;
    if row_shell == col_shell {
        let rotational = lambda * row.y;
        invariant = invariant - 2.0 * rotational;
        sp_scale = sp_scale - 2.0 * rotational;
    }
    invariant_scale[index] = invariant;
    shell_scales[index] = vec2<f32>(sp_scale, lambda);
}

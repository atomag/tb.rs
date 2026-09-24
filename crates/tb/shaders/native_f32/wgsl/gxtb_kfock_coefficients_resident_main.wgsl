// Regenerate the charge-dependent released get_gons/KFOCK coefficient fields
// directly from the resident Mulliken shell charges.

struct Params {
    n: u32,
    shell_count: u32,
    reserved0: u32,
    reserved1: u32,
};

struct AoStatic {
    shell_pad: vec4<u32>,
    coefficients: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> shell_state: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> pair_base_sp: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> pair_prefactor: array<f32>;
@group(0) @binding(4) var<storage, read> ao_static: array<AoStatic>;
@group(0) @binding(5) var<storage, read_write> invariant_scale: array<f32>;
@group(0) @binding(6) var<storage, read_write> local_correction_scale_fields: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> onsite_lambda: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_kfock_coefficients_resident_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let index = gid.x;
    let square = params.n * params.n;
    if index >= square {
        return;
    }
    let mu = index / params.n;
    let nu = index - mu * params.n;
    let row = ao_static[mu];
    let col = ao_static[nu];
    let row_shell = row.shell_pad.x;
    let col_shell = col.shell_pad.x;
    let row_charge = shell_state[row_shell].x;
    let col_charge = shell_state[col_shell].x;
    let pair_index = row_shell * params.shell_count + col_shell;
    let fixed = pair_base_sp[pair_index];
    let lambda = pair_prefactor[pair_index] * (
        1.0 - 0.5 * (
            row.coefficients.x * row_charge
            + col.coefficients.x * col_charge
        )
    );
    var invariant = fixed.x + 0.5 * lambda;
    var sp_scale = fixed.y;
    var ps_scale = 0.5 * lambda;
    if row_shell == col_shell {
        let rotational = lambda * row.coefficients.y;
        invariant = invariant - 2.0 * rotational;
        sp_scale = sp_scale - 2.0 * rotational;
    }
    invariant_scale[index] = invariant;
    local_correction_scale_fields[index] = vec2<f32>(sp_scale, ps_scale);
    onsite_lambda[index] = lambda;
}

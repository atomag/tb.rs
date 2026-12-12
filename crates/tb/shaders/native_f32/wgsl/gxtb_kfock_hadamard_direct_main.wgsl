// Generated from Slang source `gxtb_kfock_hadamard_direct_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct KfockParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) shell_count_0 : u32,
    @align(8) atom_count_0 : u32,
    @align(4) nspin_0 : u32,
    @align(16) spin_scale_0 : f32,
    @align(4) r0_0 : f32,
    @align(8) r1_0 : f32,
    @align(4) r2_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : KfockParams_std140_0;
@binding(5) @group(0) var<storage, read> local_correction_scale_fields_0 : array<f32>;

@binding(9) @group(0) var<storage, read> onsite_lambda_0 : array<f32>;

@binding(4) @group(0) var<storage, read> invariant_scale_0 : array<f32>;

@binding(6) @group(0) var<storage, read_write> product_source_0 : array<f32>;

@binding(1) @group(0) var<storage, read> density_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> overlap_density_terms_0 : array<f32>;

@binding(2) @group(0) var<storage, read> density_overlap_0 : array<f32>;

@binding(8) @group(0) var<storage, read_write> sandwiched_density_terms_0 : array<f32>;

@binding(3) @group(0) var<storage, read> overlap_density_overlap_0 : array<f32>;

@binding(10) @group(0) var<storage, read> ao_shell_0 : array<u32>;

@binding(11) @group(0) var<storage, read> shell_scales_0 : array<vec2<f32>>;

fn apply_pair_0( index_0 : u32,  reverse_0 : u32,  coefficient_0 : u32,  scales_0 : vec2<f32>)
{
    var _S1 : f32 = invariant_scale_0[coefficient_0];
    product_source_0[index_0] = _S1 * density_0[index_0];
    overlap_density_terms_0[index_0] = scales_0.x * density_overlap_0[reverse_0] + 0.5f * scales_0.y * density_overlap_0[index_0];
    sandwiched_density_terms_0[index_0] = 0.5f * _S1 * overlap_density_overlap_0[index_0];
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_hadamard_direct_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S2 : u32 = (group_0.x + group_0.y * u32(65535)) * u32(64) + lane_0;
    if(_S2 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S3 : u32 = _S2 / params_0.n_0;
    apply_pair_0(_S2, (_S2 - _S3 * params_0.n_0) * params_0.n_0 + _S3, _S2, vec2<f32>(local_correction_scale_fields_0[_S2], onsite_lambda_0[_S2]));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_hadamard_shell_main(@builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var _S4 : u32 = (group_1.x + group_1.y * u32(65535)) * u32(64) + lane_1;
    if(_S4 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S5 : u32 = _S4 / params_0.n_0;
    var _S6 : u32 = _S4 % params_0.n_0;
    var _S7 : u32 = ao_shell_0[_S5] * params_0.shell_count_0 + ao_shell_0[_S6];
    apply_pair_0(_S4, _S6 * params_0.n_0 + _S5, _S7, shell_scales_0[_S7]);
    return;
}
